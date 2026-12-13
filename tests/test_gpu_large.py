"""GPU runs at large unit counts, on simulated data with a known signal.

Skipped without CUDA. Sizes come from the environment so the same file serves a quick
check and the full-size run:

    PSN_GPU_NSMALL   units for the GPU-vs-CPU comparison       (default 1000)
    PSN_GPU_NLARGE   units for the large runs                  (default 10000)
    PSN_GPU_NCONDS   conditions for the large runs             (default 2000)
    PSN_GPU_REPORT   path of a JSON file to append timings to  (optional)
"""

import json
import os
import sys
import time

import numpy as np
import pytest

torch = pytest.importorskip('torch')
if not torch.cuda.is_available():
    pytest.skip('needs CUDA', allow_module_level=True)

from psn import psn  # noqa: E402

psn_module = sys.modules['psn.psn']   # the module; the package attribute psn.psn is the function

NSMALL = int(os.environ.get('PSN_GPU_NSMALL', 1000))
NLARGE = int(os.environ.get('PSN_GPU_NLARGE', 10000))
NCONDS = int(os.environ.get('PSN_GPU_NCONDS', 2000))
REPORT = os.environ.get('PSN_GPU_REPORT')
CELLS = [('shrinkage', 'snr'), ('shrinkage', 'signal'), ('truncation', 'snr'), ('truncation', 'signal')]
BUDGET = 0.05


def simulate(nunits, nconds, ntrials=3, rank=300, snr=0.3, seed=0):
    """Known signal with a 1/i spectrum over <rank> dimensions; noise with <rank> shared
    dimensions (1/sqrt(i) spectrum) plus independent noise in every unit. Returns data and
    the centered signal."""
    rng = np.random.default_rng(seed)
    rank = min(rank, nunits)
    A = rng.standard_normal((nunits, rank)) / np.sqrt(nunits) * np.arange(1, rank + 1) ** -1.0
    signal = A @ rng.standard_normal((rank, nconds))
    s = signal - signal.mean(1, keepdims=True)
    B = rng.standard_normal((nunits, rank)) / np.sqrt(nunits) * np.arange(1, rank + 1) ** -0.5
    data = np.empty((nunits, nconds, ntrials))
    shared_var = (B ** 2).sum() / nunits
    scale = np.sqrt((s ** 2).mean() / snr / (2 * shared_var))
    for trial in range(ntrials):
        data[:, :, trial] = signal + scale * (B @ rng.standard_normal((rank, nconds))
                                              + np.sqrt(shared_var) * rng.standard_normal((nunits, nconds)))
    return data, s


def true_outcomes(results, data, s):
    """From the known signal, for one estimator (the denoiser fitted to all conditions): its
    signal distortion and the error it removes. Also the error removed by the cross-fitted
    output, which is what the cross-validated estimate describes."""
    D = results['denoiser'].T
    distortion = float(((D @ s - s) ** 2).sum() / (s ** 2).sum())
    avg = data.mean(2)
    avg = avg - avg.mean(1, keepdims=True)
    base = ((avg - s) ** 2).sum()

    def removed(x):
        return float(1 - ((x - x.mean(1, keepdims=True) - s) ** 2).sum() / base)

    return distortion, removed(results['denoiseddata_fullfit']), removed(results['denoiseddata_crossfit'])


def timed_psn(monkeypatch, data, **kwargs):
    """Run psn and return (results, seconds per stage, peak GPU memory in GB)."""
    spent = {'gsn': 0.0, 'basis': 0.0}

    def wrap(name, fn):
        def inner(*a, **k):
            t0 = time.time()
            out = fn(*a, **k)
            torch.cuda.synchronize()
            spent[name] += time.time() - t0
            return out
        return inner

    monkeypatch.setattr(psn_module, 'perform_gsn', wrap('gsn', psn_module.perform_gsn))
    monkeypatch.setattr(psn_module, 'fit_basis', wrap('basis', psn_module.fit_basis))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    results = psn(data, wantverbose=False, wantfig=False, **kwargs)
    spent['total'] = time.time() - t0
    spent['other'] = spent['total'] - spent['gsn'] - spent['basis']
    return results, spent, torch.cuda.max_memory_allocated() / 1e9


def report(**row):
    print('\n[gpu test] ' + json.dumps(row))
    if REPORT:
        with open(REPORT, 'a') as f:
            f.write(json.dumps(row) + '\n')


@pytest.mark.parametrize('method,basis', CELLS)
def test_gpu_matches_cpu(method, basis, monkeypatch):
    """The same data through device='cuda' and device='cpu' give the same knob, the same
    denoised data and the same distortion estimates."""
    data, _ = simulate(NSMALL, max(NSMALL // 2, 200), seed=1)
    gpu, spent, mem = timed_psn(monkeypatch, data, method=method, basis=basis, device='cuda')
    monkeypatch.undo()
    t0 = time.time()
    cpu = psn(data, method=method, basis=basis, device='cpu', wantverbose=False, wantfig=False)
    cpu_seconds = time.time() - t0
    scale = np.abs(cpu['denoiseddata']).max()
    diff = float(np.abs(gpu['denoiseddata'] - cpu['denoiseddata']).max() / scale)
    report(test='gpu_matches_cpu', method=method, basis=basis, nunits=NSMALL, nconds=data.shape[1],
           knob_gpu=float(gpu['knob']), knob_cpu=float(cpu['knob']), max_rel_diff=diff,
           gpu_seconds=spent, cpu_seconds=cpu_seconds, gpu_mem_gb=mem)
    assert gpu['knob'] == pytest.approx(cpu['knob'], rel=1e-6, abs=1e-6)
    assert diff < 1e-6
    for key in ('distortion', 'error_removed'):
        assert gpu['operating_point']['crossval'][key] == pytest.approx(
            cpu['operating_point']['crossval'][key], abs=1e-6)


def test_gpu_matches_cpu_for_the_best_of_four(monkeypatch):
    """The default (best of the four denoisers, measured on shared folds) picks the same
    denoiser and gives the same output on the GPU and on the CPU."""
    data, _ = simulate(NSMALL, max(NSMALL // 2, 200), seed=3)
    gpu, spent, mem = timed_psn(monkeypatch, data, compare=True, device='cuda')
    monkeypatch.undo()
    cpu = psn(data, compare=True, device='cpu', wantverbose=False, wantfig=False)
    scale = np.abs(cpu['denoiseddata']).max()
    diff = float(np.abs(gpu['denoiseddata'] - cpu['denoiseddata']).max() / scale)
    report(test='gpu_matches_cpu_best', nunits=NSMALL, method=gpu['method'],
           basis=gpu['opt_used']['basis'], selection=gpu['selection'], max_rel_diff=diff,
           gpu_seconds=spent, gpu_mem_gb=mem)
    assert (gpu['method'], gpu['opt_used']['basis']) == (cpu['method'], cpu['opt_used']['basis'])
    assert diff < 1e-6
    for key, val in cpu['selection'].items():
        assert gpu['selection'][key] == pytest.approx(val, abs=1e-6)


@pytest.mark.parametrize('method,basis', CELLS)
def test_large_gpu_run_delivers_the_budget(method, basis, monkeypatch):
    """At the large size, device='cuda' returns finite output of the right shape, the true
    distortion (from the known signal) is close to the 5% budget and to the held-out
    estimate, and denoising removes error."""
    data, s = simulate(NLARGE, NCONDS, seed=2)
    results, spent, mem = timed_psn(monkeypatch, data, method=method, basis=basis,
                                    distortion=BUDGET, device='cuda')
    distortion, removed, removed_crossfit = true_outcomes(results, data, s)
    op = results['operating_point']
    est = op['crossval']
    report(test='large_gpu', method=method, basis=basis, nunits=NLARGE, nconds=NCONDS,
           knob=float(results['knob']), source=op['source'], true_distortion=distortion,
           est_distortion=est['distortion'], est_se=(op['crossval_se'] or {}).get('distortion'),
           true_error_removed_fullfit=removed, true_error_removed_crossfit=removed_crossfit,
           est_error_removed=est['error_removed'], output=results['output'],
           gpu_seconds=spent, gpu_mem_gb=mem)
    assert results['denoiseddata'].shape == data.shape[:2]
    assert np.isfinite(results['denoiseddata']).all()
    assert op['source'] == 'crossval'
    assert distortion <= 1.5 * BUDGET
    assert abs(distortion - est['distortion']) <= 0.02
    assert removed > 0 and removed_crossfit > 0
    assert results['output'] == 'crossfit'
    assert abs(removed_crossfit - est['error_removed']) <= 0.05      # the estimate describes the cross-fitted output
