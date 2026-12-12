"""Tests for calibrate='crossval': meeting a requested signal-variance budget with a held-out estimate of the signal lost."""

import numpy as np
import pytest

from psn import PSN, psn
from psn.utilities.calibrate import crossval_signal_lost, knob_for_budget, wiener_lost

QUIET = {'wantfig': False, 'wantverbose': False, 'skip_split_half': True}


def simulate(nunits=20, nconds=120, ntrials=4, snr=1.0, seed=0):
    """Low-rank signal plus correlated noise; returns (data, true signal S [nunits x nconds])."""
    rng = np.random.default_rng(seed)
    U = np.linalg.qr(rng.standard_normal((nunits, nunits)))[0]
    S = U[:, :6] @ (rng.standard_normal((6, nconds)) * np.array([3, 2, 1.5, 1, .7, .5])[:, None])
    L = rng.standard_normal((nunits, nunits)) / np.sqrt(nunits) + np.eye(nunits)
    noise = np.einsum('uv,vct->uct', L, rng.standard_normal((nunits, nconds, ntrials)))
    noise *= np.sqrt((S.var(1).sum() / snr) / noise.var(axis=(1, 2)).sum())
    return S[:, :, None] + noise, S


def true_lost(D_applied, S, metric='bias'):
    Sc = S - S.mean(1, keepdims=True)
    if metric == 'variance':
        return float(1 - ((D_applied @ Sc) ** 2).sum() / (Sc ** 2).sum())
    return float((((D_applied - np.eye(len(S))) @ Sc) ** 2).sum() / (Sc ** 2).sum())


# ----------------------------------------------------------------------------------------------------------------- knob rule
def test_knob_for_budget_truncation_walks_from_full():
    lost = np.array([1.0, .5, .2, .08, .03, .0])
    assert knob_for_budget('truncation', lost, 0.05) == 4
    assert knob_for_budget('truncation', lost, 0.10) == 3
    assert knob_for_budget('truncation', lost, 0.0) == 5
    assert knob_for_budget('truncation', lost, 1.0) == 0


def test_knob_for_budget_truncation_stops_at_first_exceedance():
    lost = np.array([1.0, .02, .2, .03, 0.0])                         # non-monotone estimate: stop at K=3
    assert knob_for_budget('truncation', lost, 0.05) == 3


def test_knob_for_budget_wiener_closed_form():
    c, o = 0.7, 0.6                                                     # full filter: bias 0.2, variance lost 0.4
    assert wiener_lost(1.0, c, o, 'bias') == pytest.approx(0.2) and wiener_lost(1.0, c, o) == pytest.approx(0.4)
    assert knob_for_budget('wiener', (c, o), 0.05, 'bias') == pytest.approx(0.5)
    a = knob_for_budget('wiener', (c, o), 0.05, 'variance')
    assert 0 < a < 1 and wiener_lost(a, c, o, 'variance') == pytest.approx(0.05)
    assert knob_for_budget('wiener', (c, o), 0.5, 'variance') == 1.0   # full filter already within budget
    assert knob_for_budget('wiener', (1.0, 1.0), 0.05) == 1.0           # the identity loses nothing


# ----------------------------------------------------------------------------------------------------------------- estimator
def test_knob_for_budget_wiener_negative_full_filter_bias():
    # noisy estimates can imply a slightly negative bias at a = 1; the loss is then convex, not linear
    a = knob_for_budget('wiener', (0.964223, 0.926502), 0.05)
    assert wiener_lost(a, 0.964223, 0.926502) == pytest.approx(0.05)


def test_estimator_tracks_truth_better_than_plugin():
    """Averaged over datasets, the held-out estimate of the loss at a fixed K is close to the truth."""
    errs = []
    for seed in range(6):
        data, S = simulate(seed=seed, ntrials=3, snr=0.5)
        full = psn(data, 'conservative', QUIET)
        B = full['fullbasis']
        cv = crossval_signal_lost(data, 'truncation', nfolds=5, seed=seed)['lost']
        for K in (2, 4):
            errs.append(cv[K] - true_lost(B[:, :K] @ B[:, :K].T, S))
    assert abs(np.mean(errs)) < 0.03


def test_estimator_shapes_and_folds():
    data, _ = simulate()
    t = crossval_signal_lost(data, 'truncation', nfolds=4, seed=1)
    assert t['lost'].shape == (data.shape[0] + 1,) and t['lost'][-1] == pytest.approx(0, abs=1e-9) and t['lost'][0] == pytest.approx(1)
    assert sorted(np.concatenate(t['folds']).tolist()) == list(range(data.shape[1]))
    w = crossval_signal_lost(data, 'wiener', nfolds=4, seed=1)
    assert isinstance(w['lost'], float) and 0 < w['lost'] < 1
    assert w['lost'] == pytest.approx(wiener_lost(1.0, w['cross'], w['out'], 'bias'))


def test_estimator_input_errors():
    data, _ = simulate(nconds=6)
    with pytest.raises(ValueError, match='conditions per fold'):
        crossval_signal_lost(data, 'truncation', nfolds=5)
    d2, _ = simulate()
    d2[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match='NaN'):
        crossval_signal_lost(d2, 'truncation')
    with pytest.raises(ValueError, match='family'):
        crossval_signal_lost(simulate()[0], 'pca')


# ----------------------------------------------------------------------------------------------------------------- psn() wiring
def test_default_behaviour_unchanged():
    data, _ = simulate(seed=3)
    a = psn(data, 'conservative', QUIET)
    b = psn(data, 'conservative', {**QUIET, 'calibrate': 'analytic'})
    assert np.array_equal(a['denoiser'], b['denoiser'])
    sl = a['signal_lost']
    assert sl['variance']['crossval'] is None and sl['calibrate'] == 'analytic' and sl['metric'] == 'variance'
    assert sl['variance']['analytic'] <= 0.01 + 1e-12                  # 'conservative' = 99% retained, analytically
    assert sl['bias']['analytic'] == pytest.approx(sl['variance']['analytic'])   # equal for a projection


def test_crossval_truncation_meets_budget_on_its_estimate():
    data, _ = simulate(seed=4)
    r = psn(data, {**QUIET, 'criterion': 'variance', 'variance_threshold': 0.95, 'calibrate': 'crossval'})
    sl = r['signal_lost']
    assert sl['budget'] == pytest.approx(0.05) and sl['calibrate'] == 'crossval'
    assert sl['variance']['crossval'] <= 0.05 + 1e-12
    K = int(r['best_threshold'])
    B = r['fullbasis']
    assert np.allclose(r['denoiser'], B[:, :K] @ B[:, :K].T)          # the deployed denoiser is the full-data fit at that K


def test_crossval_fold_fits_ignore_cached_full_data_eigvecs():
    data, _ = simulate(seed=4)
    opt = {**QUIET, 'criterion': 'variance', 'variance_threshold': 0.95, 'calibrate': 'crossval'}
    r = psn(data, opt)
    g = dict(r['gsn_result'])
    lam, V = np.linalg.eigh(g['cSb'])
    g['eigvecs_signal'], g['eigvals_signal'] = V[:, ::-1], lam[::-1]   # cached full-data basis
    rc = psn(data, {**opt, 'gsn_result': g})
    assert rc['signal_lost']['variance']['crossval'] == pytest.approx(r['signal_lost']['variance']['crossval'])
    assert int(rc['best_threshold']) == int(r['best_threshold'])


def test_crossval_ignored_without_a_budget():
    data, _ = simulate(seed=5)
    a = psn(data, QUIET)                                   # max-tradeoff: an analytic operating point
    b = psn(data, {**QUIET, 'calibrate': 'crossval'})
    assert np.array_equal(a['denoiser'], b['denoiser']) and b['signal_lost']['variance']['crossval'] is None
    w = psn(data, 'wiener', {**QUIET, 'calibrate': 'crossval'})               # full Wiener filter: no budget
    assert w['wiener_blend'] is None and np.allclose(w['denoiser'], psn(data, 'wiener', QUIET)['denoiser'])


def test_wiener_budget_analytic_and_crossval():
    data, _ = simulate(seed=6, snr=0.5)
    full = psn(data, 'wiener', QUIET)
    for metric in ('variance', 'bias'):
        an = psn(data, 'wiener', {**QUIET, 'variance_threshold': 0.97, 'budget_metric': metric})
        a = an['wiener_blend']['a']
        assert 0 < a < 1 and an['signal_lost'][metric]['analytic'] == pytest.approx(0.03, rel=1e-6)
        assert np.allclose(an['denoiser'], (1 - a) * np.eye(len(full['denoiser'])) + a * full['denoiser'])
        cv = psn(data, 'wiener', {**QUIET, 'variance_threshold': 0.97, 'calibrate': 'crossval', 'budget_metric': metric})
        b = cv['wiener_blend']['a']
        assert b == 1.0 or cv['signal_lost'][metric]['crossval'] == pytest.approx(0.03, rel=1e-6)
    v = psn(data, 'wiener', {**QUIET, 'variance_threshold': 0.97})
    bb = psn(data, 'wiener', {**QUIET, 'variance_threshold': 0.97, 'budget_metric': 'bias'})
    assert v['wiener_blend']['a'] < bb['wiener_blend']['a']           # a variance budget shrinks less far


def test_crossval_rejects_unsupported_requests():
    data, _ = simulate(seed=7)
    for extra in ({'threshold_method': 'hybrid'}, {'alpha': 0.3}, {'allowable_thresholds': [3, 4]},
                  {'criterion': 'variance_eigenvalues'}, {'basis': 'pca'}):
        opt = {**QUIET, 'criterion': 'variance', 'variance_threshold': 0.95, 'calibrate': 'crossval', **extra}
        with pytest.raises(ValueError, match='crossval'):
            psn(data, opt)


def test_option_validation():
    data, _ = simulate()
    with pytest.raises(ValueError, match='calibrate must be'):
        psn(data, {**QUIET, 'calibrate': 'yes'})
    with pytest.raises(ValueError, match='calibrate_folds'):
        psn(data, {**QUIET, 'calibrate_folds': 1})
    with pytest.raises(ValueError, match='budget_metric'):
        psn(data, {**QUIET, 'budget_metric': 'amplitude'})


def test_sklearn_passthrough():
    data, _ = simulate(seed=8)
    m = PSN(mode='conservative', variance_threshold=0.95, calibrate='crossval', calibrate_folds=4, wantverbose=False).fit(data)
    assert m.signal_lost_['calibrate'] == 'crossval' and m.signal_lost_['variance']['crossval'] <= 0.05 + 1e-12


def test_calibration_delivers_budget_better_than_analytic():
    """Across simulated datasets, the true loss at the cross-validated knob is closer to the budget than at the analytic one."""
    budget = 0.05
    d_cv, d_an = [], []
    for seed in range(8):
        data, S = simulate(seed=10 + seed, ntrials=3, snr=0.3, nconds=150)
        for cal, dst in (('crossval', d_cv), ('analytic', d_an)):
            r = psn(data, {**QUIET, 'criterion': 'variance', 'variance_threshold': 1 - budget, 'calibrate': cal})
            dst.append(true_lost(r['denoiser'].T, S))
    assert abs(np.mean(d_cv) - budget) < abs(np.mean(d_an) - budget)


def test_wiener_variance_budget_delivered_on_average():
    """Across datasets, the true signal variance lost by the cross-validated shrinkage is near the budget."""
    budget = 0.10
    got = []
    for seed in range(8):
        data, S = simulate(seed=30 + seed, ntrials=3, snr=0.5, nconds=150)
        r = psn(data, 'wiener', {**QUIET, 'variance_threshold': 1 - budget, 'calibrate': 'crossval'})
        got.append(true_lost(r['denoiser'].T, S, 'variance'))
    assert abs(np.mean(got) - budget) < 0.03
