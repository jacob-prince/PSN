"""Tests of psn(): two methods, two bases, one signal distortion budget."""

import warnings

import numpy as np
import pytest

from psn import PSN, psn
from psn.utilities.tradeoff import curves, knob_for_budget, make_folds

Q = {'wantfig': False, 'wantverbose': False}


def simulate(nunits=20, nconds=120, ntrials=4, noise=1.0, seed=0, rank=5):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((nunits, rank)) * np.linspace(2, 0.5, rank)
    signal = A @ rng.standard_normal((rank, nconds))
    B = rng.standard_normal((nunits, nunits)) / np.sqrt(nunits)
    data = signal[:, :, None] + noise * np.einsum('uv,vct->uct', B,
                                                  rng.standard_normal((nunits, nconds, ntrials)))
    return data, signal - signal.mean(1, keepdims=True)


def true_distortion(results, s):
    D = results['denoiser'].T
    Ds = D @ s
    ss = (s ** 2).sum()
    return ((Ds - s) ** 2).sum() / ss, 1 - (Ds * s).sum() ** 2 / ((Ds ** 2).sum() * ss)


DATA, SIGNAL = simulate()
CELLS = [(m, b) for m in ('shrinkage', 'truncation') for b in ('generalized', 'signal')]


# ---- API ----

def test_default_is_shrinkage_toward_wiener_with_budget():
    r = psn(DATA, **Q)
    assert r['method'] == 'shrinkage' and r['opt_used']['basis'] == 'generalized'
    op = r['operating_point']
    assert op['budget'] == 0.05 and op['metric'] == 'total' and op['source'] == 'crossval'
    assert op['crossval']['distortion'] <= 0.05 + 1e-12


def test_call_forms_agree():
    a = psn(DATA, 'truncation', {'distortion': 0.02, **Q})
    b = psn(DATA, 'truncation', distortion=0.02, **Q)
    c = psn(DATA, {'method': 'truncation', 'distortion': 0.02, **Q})
    d = psn(DATA, method='truncation', opt={'distortion': 0.02}, **Q)
    for other in (b, c, d):
        np.testing.assert_array_equal(a['denoiseddata'], other['denoiseddata'])


@pytest.mark.parametrize('bad', [
    dict(method='standard'), dict(criterion='prediction'), dict(basis='difference'),
    dict(distortion=-0.1), dict(distortion_metric='variance'), dict(calibrate='magic'),
    dict(calibrate_folds=1), dict(blend=1.5), dict(ndims=3), dict(method='truncation', blend=0.5),
    dict(method='truncation', ndims=2.5), dict(method='truncation', ndims=99)])
def test_bad_options_raise(bad):
    with pytest.raises(ValueError):
        psn(DATA, **bad, **Q)


def test_old_mode_names_raise():
    for mode in ('conservative', 'standard', 'aggressive', 'compare', 'wiener'):
        with pytest.raises(ValueError, match='shrinkage'):
            psn(DATA, mode, **Q)


# ---- the four denoisers ----

@pytest.mark.parametrize('method,basis', CELLS)
def test_denoiser_is_basis_times_weights(method, basis):
    r = psn(DATA, method, basis=basis, **Q)
    D = (r['fullbasis'] * r['weights']) @ r['fullbasis_dual']
    np.testing.assert_allclose(r['denoiser'].T, D, atol=1e-8)
    avg = DATA.mean(2)
    m = r['unit_means'][:, None]
    np.testing.assert_allclose(r['denoiseddata'], r['denoiser'].T @ (avg - m) + m, atol=1e-12)
    np.testing.assert_allclose(r['residuals'], DATA - r['denoiseddata'][:, :, None])


def test_full_generalized_shrinkage_is_the_wiener_filter():
    r = psn(DATA, distortion=None, **Q)
    g = r['gsn_result']
    wiener = g['cSb'] @ np.linalg.inv(g['cSb'] + g['cNb'] / DATA.shape[2])
    assert r['knob'] == 1.0
    np.testing.assert_allclose(r['denoiser'].T, wiener, atol=1e-6)


def test_signal_basis_is_orthonormal_and_generalized_is_not():
    rs = psn(DATA, 'truncation', basis='signal', **Q)
    rg = psn(DATA, 'truncation', basis='generalized', **Q)
    V = rs['fullbasis']
    np.testing.assert_allclose(V.T @ V, np.eye(V.shape[1]), atol=1e-10)
    np.testing.assert_allclose(rs['denoiser'], rs['denoiser'].T, atol=1e-12)
    Vg = rg['fullbasis']
    np.testing.assert_allclose(rg['fullbasis_dual'] @ Vg, np.eye(Vg.shape[1]), atol=1e-6)
    assert np.abs(Vg.T @ Vg - np.diag(np.diag(Vg.T @ Vg))).max() > 1e-3


def test_generalized_truncation_keeps_the_most_reliable_components():
    r = psn(DATA, 'truncation', basis='generalized', ndims=3, calibrate='analytic', **Q)
    g = r['gsn_result']
    t = DATA.shape[2]
    ratio = r['signalvar'] / (r['signalvar'] + r['noisevar'] / t)
    assert np.all(np.diff(ratio) <= 1e-9)
    D = r['denoiser'].T
    np.testing.assert_allclose(D @ D, D, atol=1e-8)            # an (oblique) projection
    np.testing.assert_allclose(D @ r['fullbasis'][:, :3], r['fullbasis'][:, :3], atol=1e-8)
    assert g['cSb'].shape == (20, 20)


def test_custom_basis():
    B = np.linalg.qr(np.random.default_rng(1).standard_normal((20, 6)))[0]
    r = psn(DATA, 'truncation', basis=B, ndims=4, **Q)
    assert r['fullbasis'].shape == (20, 6) and r['signalsubspace'].shape == (20, 4)
    assert np.all(np.diff(r['signalvar']) <= 0)
    assert r['dimreduce'].shape == (4, DATA.shape[1])


# ---- the knob ----

def test_direct_knobs():
    r = psn(DATA, blend=0.3, **Q)
    full = psn(DATA, blend=1, **Q)['denoiser']
    np.testing.assert_allclose(r['denoiser'], 0.7 * np.eye(20) + 0.3 * full, atol=1e-12)
    np.testing.assert_allclose(psn(DATA, blend=0, **Q)['denoiseddata'], DATA.mean(2), atol=1e-12)
    assert psn(DATA, 'truncation', ndims=7, **Q)['knob'] == 7
    assert np.allclose(psn(DATA, 'truncation', ndims=0, **Q)['denoiser'], 0)


def test_knob_rules():
    terms = (0.3, 0.35, 1.0, 0.0, 0.0)
    a = knob_for_budget('shrinkage', terms, 0.05, 'total')
    assert abs(curves('shrinkage', terms, [a])['distortion'][0] - 0.05) < 1e-12
    a = knob_for_budget('shrinkage', terms, 0.05, 'tuning')
    assert abs(curves('shrinkage', terms, [a])['tuning'][0] - 0.05) < 1e-12
    grid = np.linspace(0, 1, 100001)
    brute = grid[np.argmax(curves('shrinkage', terms, grid)['tuning'] > 0.05) - 1]
    assert abs(a - brute) < 1e-4
    assert knob_for_budget('shrinkage', terms, 0.9, 'total') == 1.0
    assert knob_for_budget('shrinkage', terms, 0.0, 'tuning') == 0.0
    c = np.array([0, .5, .8, .96, 1.0])
    trunc = (c, c, np.zeros(5), 1.0)
    assert knob_for_budget('truncation', trunc, 0.05) == 3
    c = np.array([0, .5, .99, .8, 1.0])
    assert knob_for_budget('truncation', (c, c, np.zeros(5), 1.0), 0.05) == 4   # first exceedance


def test_tighter_budget_denoises_less():
    knobs = [psn(DATA, distortion=d, **Q)['knob'] for d in (0.001, 0.01, 0.05)]
    assert knobs[0] < knobs[1] <= knobs[2]
    ks = [psn(DATA, 'truncation', distortion=d, **Q)['knob'] for d in (0.0, 0.05, None)]
    assert ks[0] >= ks[1] >= ks[2]


def test_tuning_budget_allows_at_least_as_much_as_total():
    noisy, _ = simulate(noise=4.0)
    a_total = psn(noisy, distortion=0.02, **Q)['knob']
    a_tuning = psn(noisy, distortion=0.02, distortion_metric='tuning', **Q)['knob']
    assert a_tuning >= a_total and a_total < 1


# ---- the estimates ----

def test_tradeoff_curves():
    r = psn(DATA, **Q)
    tr = r['tradeoff']
    assert tr['knob'][0] == 0 and tr['knob'][-1] == 1 and len(tr['knob']) == 101
    for name in ('crossval', 'analytic'):
        cv = tr[name]
        assert abs(cv['distortion'][0]) < 1e-12 and abs(cv['error_removed'][0]) < 1e-12
        np.testing.assert_allclose(cv['tuning'] + cv['gain'], cv['distortion'])
    rt = psn(DATA, 'truncation', **Q)
    assert list(rt['tradeoff']['knob'][[0, -1]]) == [20, 0]
    assert abs(rt['tradeoff']['crossval']['distortion'][0]) < 1e-9
    np.testing.assert_allclose(rt['tradeoff']['crossval']['gain'], 0, atol=1e-9)  # a projection


@pytest.mark.parametrize('method,basis', CELLS)
def test_crossval_tracks_true_distortion(method, basis):
    err = {'crossval': [], 'analytic': []}
    for seed in range(6):
        data, s = simulate(nunits=20, nconds=150, ntrials=3, noise=3.0, seed=seed)
        for cal in err:
            knob = {'blend': 1.0} if method == 'shrinkage' else {'ndims': 3}
            r = psn(data, method, basis=basis, calibrate=cal, **knob, **Q)
            est = r['operating_point'][cal]['distortion']
            err[cal].append(est - true_distortion(r, s)[0])
    assert abs(np.mean(err['crossval'])) < 0.05
    assert abs(np.mean(err['crossval'])) <= abs(np.mean(err['analytic'])) + 0.02


def test_error_removed_tracks_truth():
    est, true = [], []
    for seed in range(6):
        data, s = simulate(noise=3.0, seed=seed)
        r = psn(data, **Q)
        avg = data.mean(2)
        e0 = ((avg - avg.mean(1, keepdims=True) - s) ** 2).sum()
        den = r['denoiseddata'] - r['unit_means'][:, None]
        true.append(1 - ((den - s) ** 2).sum() / e0)
        est.append(r['operating_point']['crossval']['error_removed'])
    assert abs(np.mean(est) - np.mean(true)) < 0.05


def test_folds():
    np.testing.assert_array_equal(make_folds(7, 3), [0, 1, 2, 0, 1, 2, 0])
    labels = np.repeat([0, 1, 2], 40)
    a = psn(DATA, calibrate_folds=labels, **Q)
    b = psn(DATA, calibrate_folds=3, **Q)
    assert a['operating_point']['crossval']['distortion'] != b['operating_point']['crossval']['distortion']
    with pytest.raises(ValueError):
        psn(DATA, calibrate_folds=np.zeros(5), **Q)


# ---- fallbacks and caches ----

def test_nans_fall_back_to_analytic():
    d = DATA.copy()
    d[:, 0, 0] = np.nan
    with pytest.warns(UserWarning, match='NaN'):
        r = psn(d, **Q)
    assert r['operating_point']['source'] == 'analytic' and r['tradeoff']['crossval'] is None
    assert not np.isnan(r['denoiseddata']).any() and np.isnan(r['residuals'][:, 0, 0]).all()


def test_analytic_matches_crossval_free_path():
    r = psn(DATA, calibrate='analytic', **Q)
    assert r['operating_point']['source'] == 'analytic' and r['tradeoff']['crossval'] is None
    assert r['operating_point']['analytic']['distortion'] <= 0.05 + 1e-12


def test_gsn_result_cache(tmp_path):
    first = psn(DATA, **Q)
    again = psn(DATA, gsn_result=first['gsn_result'], **Q)
    np.testing.assert_array_equal(first['denoiseddata'], again['denoiseddata'])
    path = tmp_path / 'gsn.npz'
    np.savez(path, cSb=first['gsn_result']['cSb'], cNb=first['gsn_result']['cNb'])
    np.testing.assert_array_equal(psn(DATA, gsn_result=str(path), **Q)['denoiseddata'],
                                  first['denoiseddata'])


def test_figure(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    path = tmp_path / 'tradeoff.png'
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        psn(DATA, wantverbose=False, figurepath=str(path))
        psn(DATA, 'truncation', wantverbose=False, figurepath=str(path))
    assert path.exists()


# ---- sklearn wrapper ----

def test_sklearn_wrapper():
    from sklearn.base import clone
    model = PSN('truncation', distortion=0.02, wantverbose=False)
    out = model.fit_transform(DATA)
    ref = psn(DATA, 'truncation', distortion=0.02, **Q)
    np.testing.assert_array_equal(out, ref['denoiseddata'])
    np.testing.assert_allclose(model.transform(DATA), out, atol=1e-12)
    np.testing.assert_allclose(model.transform(DATA.mean(2)), out, atol=1e-12)
    assert clone(model).get_params()['distortion'] == 0.02
    with pytest.raises(RuntimeError):
        PSN().transform(DATA)
    with pytest.raises(ValueError):
        model.transform(DATA[:5])
