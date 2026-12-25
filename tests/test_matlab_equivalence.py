"""Numerical equivalence of the Python and MATLAB implementations of psn.

Runs every case in both languages on the same data and compares the denoiser, the
denoised data, the knob and the tradeoff estimates. Skipped when MATLAB is not found
(set PSN_MATLAB to the matlab executable, or put it on the PATH).

One thing is not determined mathematically and is therefore not compared: when GSN's
signal covariance is rank-deficient (it clips negative eigenvalues to zero), the basis
vectors inside its null space are arbitrary, so the truncation curves at K that split
that null space differ between LAPACK builds. The 'clean' dataset has a full-rank signal
covariance in every fold and is compared everywhere; for the other datasets the
truncation curves are skipped (the denoiser, knob and operating point are still compared).
"""

import glob
import json
import os
import shutil
import subprocess
import warnings

import numpy as np
import pytest
import scipy.io

from psn import psn

TOL = 1e-7
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ('distortion', 'tuning', 'gain', 'noise_left', 'error_removed')


def _matlab():
    found = os.environ.get('PSN_MATLAB') or shutil.which('matlab')
    if not found:
        apps = sorted(glob.glob('/Applications/MATLAB_R*.app/bin/matlab'))
        found = apps[-1] if apps else None
    return found


def _data(nunits, nconds, ntrials, noise, seed):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((nunits, nunits)) * np.linspace(2, 1, nunits)
    signal = A @ rng.standard_normal((nunits, nconds))
    B = rng.standard_normal((nunits, nunits)) / np.sqrt(nunits)
    return signal[:, :, None] + noise * np.einsum(
        'uv,vct->uct', B, rng.standard_normal((nunits, nconds, ntrials)))


def _cases():
    cases = []
    for method in ('shrinkage', 'truncation'):
        for basis in ('snr', 'signal'):
            for data in ('clean', 'noisy'):
                for extra in ({}, {'distortion_metric': 'tuning', 'distortion': 0.02},
                              {'calibrate': 'analytic'}, {'distortion': None},
                              {'calibrate_folds': 3, 'distortion': 0.01}):
                    cases.append({'data': data, 'method': method, 'opt': {'basis': basis, **extra}})
            knob = {'blend': 0.4} if method == 'shrinkage' else {'ndims': 5}
            cases.append({'data': 'noisy', 'method': method, 'opt': {'basis': basis, **knob}})
        cases.append({'data': 'noisy', 'method': method, 'opt': {'basis': '@B', 'distortion': 0.95}})
        cases.append({'data': 'noisy', 'method': method, 'opt': {'basis': '@B', 'distortion': None}})
        cases.append({'data': 'withnans', 'method': method, 'opt': {}})
        cases.append({'data': 'tiny', 'method': method, 'opt': {}})        # unreliable estimate -> trial average
    for data in ('clean', 'noisy', 'withnans', 'tiny'):                     # the default: best of four
        cases.append({'data': data, 'method': 'best', 'opt': {}})
    cases.append({'data': 'noisy', 'method': 'best', 'opt': {'distortion': 0.02, 'distortion_metric': 'tuning'}})
    for method in ('shrinkage', 'truncation'):                              # folds as a proportion; plain output
        cases.append({'data': 'clean', 'method': method, 'opt': {'calibrate_folds': 0.25}})
        cases.append({'data': 'clean', 'method': method, 'opt': {'calibrate_folds': 0.4}})      # 2.5 folds -> 3 in both
        cases.append({'data': 'noisy', 'method': method, 'opt': {'calibrate_folds': 0.1, 'crossfit': False}})
    return cases


@pytest.mark.skipif(_matlab() is None, reason='MATLAB not found')
def test_python_matches_matlab(tmp_path):
    inputs = {'clean': _data(12, 200, 4, 0.5, 0), 'noisy': _data(15, 60, 3, 4.0, 1),
              'B': np.linalg.qr(np.random.default_rng(2).standard_normal((15, 6)))[0]}
    inputs['withnans'] = inputs['noisy'].copy()
    rng = np.random.default_rng(1)
    inputs['tiny'] = (0.6 * rng.standard_normal((3, 20)))[:, :, None] + rng.standard_normal((3, 20, 3))
    inputs['withnans'][:, ::7, 2] = np.nan
    cases = _cases()
    scipy.io.savemat(tmp_path / 'inputs.mat', inputs)
    (tmp_path / 'cases.json').write_text(json.dumps(cases))
    run = subprocess.run([_matlab(), '-batch',
                          f"addpath('{ROOT}/matlab/tests'); run_equivalence('{tmp_path}')"],
                         capture_output=True, text=True, timeout=1800)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    mat = scipy.io.loadmat(tmp_path / 'matlab_results.mat', squeeze_me=True,
                           struct_as_record=False)

    worst = 0.0
    for i, case in enumerate(cases, start=1):
        opt = dict(case['opt'])
        if opt.get('basis') == '@B':
            opt['basis'] = inputs['B']
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = psn(inputs[case['data']], case['method'], opt, wantfig=False, wantverbose=False)
        m = mat[f'case{i}']
        label = f"case {i}: {case}"
        assert m.source == r['operating_point']['source'], label
        pb = r['opt_used']['basis']
        assert m.method == r['method'] and m.basis == (pb if isinstance(pb, str) else 'custom'), label
        pairs = [(r['knob'], m.knob), (r['denoiser'], m.denoiser),
                 (r['denoiseddata'], m.denoiseddata), (r['weights'], m.weights)]
        assert (r['denoiseddata_crossfit'] is None) == (not hasattr(m, 'crossfit')), label
        assert m.output == r['output'], label
        pairs.append((r['denoiseddata_fullfit'], m.fullfit))
        if r['denoiseddata_crossfit'] is not None:
            pairs.append((r['denoiseddata_crossfit'], m.crossfit))
        for name in ('analytic', 'crossval'):
            if r['tradeoff'][name] is None:
                continue
            if r['method'] == 'shrinkage' or case['data'] == 'clean':
                pairs.append((np.column_stack([r['tradeoff'][name][k] for k in KEYS]),
                              getattr(m, f'curve_{name}')))
            pairs.append((np.array([r['operating_point'][name][k] for k in KEYS]),
                          getattr(m, f'point_{name}')))
        if r['tradeoff']['crossval_se'] is not None:
            if r['method'] == 'shrinkage' or case['data'] == 'clean':
                pairs.append((np.column_stack([r['tradeoff']['crossval_se'][k] for k in KEYS]), m.curve_se))
            pairs.append((np.array([r['operating_point']['crossval_se'][k] for k in KEYS]), m.point_se))
        else:
            assert not hasattr(m, 'curve_se'), label
        for key, entry in (r['comparison'] or {}).items():   # the four-method comparison
            pt = entry['operating_point']
            assert (pt['knob'] is None) == (not hasattr(m, f'cmp_knob_{key}')), f'{label} {key}'
            if pt['knob'] is None:
                continue
            pairs.append((pt['knob'], getattr(m, f'cmp_knob_{key}')))
            for name in ('crossval', 'analytic'):
                if pt[name] is not None:
                    pairs.append((np.array([pt[name][k] for k in KEYS]),
                                  getattr(m, f'cmp_{name}_{key}')))
        for py, ml in pairs:
            py, ml = np.asarray(py, float), np.asarray(ml, float)
            assert py.shape == ml.shape, label
            diff = np.max(np.abs(py - ml) / (1 + np.abs(py))) if py.size else 0.0
            worst = max(worst, diff)
            assert diff < TOL, f'{label}: max difference {diff:.2e}'
    print(f'{len(cases)} cases, worst relative difference {worst:.2e}')
