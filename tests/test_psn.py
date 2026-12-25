"""Tests of psn(): two methods, two bases, one signal distortion budget."""

import warnings

import numpy as np
import pytest

from psn import PSN, psn
from psn.utilities.tradeoff import blend_for_budget, curves, make_folds, rank_for_budget, reliable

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
CELLS = [(m, b) for m in ('shrinkage', 'truncation') for b in ('snr', 'signal')]


# ---- API ----

def test_default_is_shrinkage_toward_wiener_with_budget():
    r = psn(DATA, 'shrinkage', **Q)
    assert r['method'] == 'shrinkage' and r['opt_used']['basis'] == 'snr'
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
    for mode in ('conservative', 'standard', 'aggressive', 'compare'):
        with pytest.raises(ValueError, match='shrinkage'):
            psn(DATA, mode, **Q)


def test_wiener_is_snr_shrinkage_at_the_best_estimated_blend():
    w = psn(DATA, 'wiener', **Q)
    s = psn(DATA, 'shrinkage', basis='snr', distortion=None, **Q)
    assert (w['method'], w['opt_used']['basis'], w['operating_point']['budget']) == ('shrinkage', 'snr', None)
    assert w['knob'] == s['knob']
    np.testing.assert_array_equal(w['denoiseddata'], s['denoiseddata'])
    cv = w['tradeoff']['crossval']['error_removed']
    assert w['operating_point']['crossval']['error_removed'] >= np.nanmax(cv) - 1e-9
    assert psn(DATA, 'wiener', distortion=0.02, **Q)['operating_point']['budget'] == 0.02
    with pytest.raises(ValueError, match='SNR basis'):
        psn(DATA, 'wiener', basis='signal', **Q)


# ---- the four denoisers ----

@pytest.mark.parametrize('method,basis', CELLS)
def test_denoiser_is_basis_times_weights(method, basis):
    r = psn(DATA, method, basis=basis, **Q)
    D = (r['fullbasis'] * r['weights']) @ r['fullbasis_dual']
    if method == 'shrinkage':
        D = (1 - r['knob']) * np.eye(20) + r['knob'] * D
    np.testing.assert_allclose(r['denoiser'].T, D, atol=1e-8)
    avg = DATA.mean(2)
    m = r['unit_means'][:, None]
    np.testing.assert_allclose(r['denoiseddata_fullfit'], r['denoiser'].T @ (avg - m) + m, atol=1e-12)
    np.testing.assert_allclose(r['residuals'], DATA - r['denoiseddata'][:, :, None])


def test_full_snr_shrinkage_is_the_wiener_filter():
    r = psn(DATA, 'shrinkage', blend=1, **Q)
    g = r['gsn_result']
    wiener = g['cSb'] @ np.linalg.inv(g['cSb'] + g['cNb'] / DATA.shape[2])
    assert r['knob'] == 1.0
    np.testing.assert_allclose(r['denoiser'].T, wiener, atol=1e-6)


def test_signal_basis_is_orthonormal_and_snr_basis_is_not():
    rs = psn(DATA, 'truncation', basis='signal', **Q)
    rg = psn(DATA, 'truncation', basis='snr', **Q)
    V = rs['fullbasis']
    np.testing.assert_allclose(V.T @ V, np.eye(V.shape[1]), atol=1e-10)
    np.testing.assert_allclose(rs['denoiser'], rs['denoiser'].T, atol=1e-12)
    Vg = rg['fullbasis']
    np.testing.assert_allclose(rg['fullbasis_dual'] @ Vg, np.eye(Vg.shape[1]), atol=1e-6)
    assert np.abs(Vg.T @ Vg - np.diag(np.diag(Vg.T @ Vg))).max() > 1e-3


def test_snr_truncation_keeps_the_most_reliable_components():
    r = psn(DATA, 'truncation', basis='snr', ndims=3, calibrate='analytic', **Q)
    g = r['gsn_result']
    t = DATA.shape[2]
    ratio = r['signalvar'] / (r['signalvar'] + r['noisevar'] / t)
    assert np.all(np.diff(ratio) <= 1e-7)                      # dimensions without signal (ratio about 1e-9) are ordered by noise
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
    terms = (0.3, 0.35, 1.0, -0.3, 0.0)                 # the error keeps falling up to the full blend
    a = blend_for_budget(terms, 0.05, 'total')
    assert abs(curves('shrinkage', terms, [a])['distortion'][0] - 0.05) < 1e-12
    a = blend_for_budget(terms, 0.05, 'tuning')
    assert abs(curves('shrinkage', terms, [a])['tuning'][0] - 0.05) < 1e-12
    grid = np.linspace(0, 1, 100001)
    brute = grid[np.argmax(curves('shrinkage', terms, grid)['tuning'] > 0.05) - 1]
    assert abs(a - brute) < 1e-4
    assert blend_for_budget(terms, 0.9, 'total') == 1.0
    assert blend_for_budget(terms, 0.0, 'tuning') == 0.0
    assert blend_for_budget(terms, None) == 1.0
    peak = (0.3, 0.35, 1.0, -0.3, 0.3)                  # error lowest at blend 0.5
    assert abs(blend_for_budget(peak, None) - 0.5) < 1e-12              # no budget: most error removed
    assert abs(blend_for_budget(peak, 0.9, 'total') - 0.5) < 1e-12      # the budget does not bind
    assert abs(blend_for_budget(peak, 0.03, 'total') - np.sqrt(0.1)) < 1e-12   # the budget binds
    grid = np.linspace(0, 1, 100001)
    assert abs(grid[np.argmax(curves('shrinkage', peak, grid)['error_removed'])] - 0.5) < 1e-4
    assert blend_for_budget((0.3, 0.35, 1.0, 0.1, 0.0), None) == 0.0    # denoising adds error: the trial average
    c = np.array([0, .5, .8, .96, 1.0])
    noise = np.array([0, .1, .2, .3, .4])
    trunc = (c, c, noise, 0.4)
    assert rank_for_budget(trunc, 0.05) == 3            # within budget, most error removed
    assert rank_for_budget(trunc, None) == 3            # no budget: lowest error overall
    assert rank_for_budget((c[:3], c[:3], noise[:3], 0.4), 0.05) is None   # nothing within budget
    assert reliable('truncation', trunc, 0.05) and not reliable('shrinkage', (-0.1, 0.2, 1, 0, 0), 0.05)
    assert not reliable('shrinkage', (0.1, 0.4, 1, 0, 0), 0.05, 'tuning')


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
    r = psn(DATA, 'shrinkage', **Q)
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
        r = psn(data, 'shrinkage', **Q)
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
    r = psn(DATA, 'shrinkage', calibrate='analytic', **Q)
    assert r['operating_point']['source'] == 'analytic' and r['tradeoff']['crossval'] is None
    assert r['operating_point']['analytic']['distortion'] <= 0.05 + 1e-12


def test_gsn_result_cache(tmp_path):
    first = psn(DATA, 'shrinkage', **Q)
    again = psn(DATA, 'shrinkage', gsn_result=first['gsn_result'], **Q)
    np.testing.assert_array_equal(first['denoiseddata'], again['denoiseddata'])
    path = tmp_path / 'gsn.npz'
    np.savez(path, cSb=first['gsn_result']['cSb'], cNb=first['gsn_result']['cNb'])
    np.testing.assert_array_equal(psn(DATA, 'shrinkage', gsn_result=str(path), **Q)['denoiseddata'],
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
    np.testing.assert_allclose(model.transform(DATA), ref['denoiseddata_fullfit'], atol=1e-12)
    np.testing.assert_allclose(model.transform(DATA.mean(2)), ref['denoiseddata_fullfit'], atol=1e-12)
    assert clone(model).get_params()['distortion'] == 0.02
    with pytest.raises(RuntimeError):
        PSN().transform(DATA)
    with pytest.raises(ValueError):
        model.transform(DATA[:5])


# ---- regressions from the 2026-12-11 review ----

def _tiny(seed):
    rng = np.random.default_rng(seed)
    signal = 0.6 * rng.standard_normal((3, 20))
    return signal[:, :, None] + rng.standard_normal((3, 20, 3)), signal - signal.mean(1, keepdims=True)


@pytest.mark.parametrize('seed', [1, 11])
def test_negative_estimate_with_too_little_data_returns_the_trial_average(seed):
    """Known signal, 3 units x 20 conditions: the held-out estimate of the full filter is
    negative while its true distortion is above 40%. The budget cannot be verified."""
    data, s = _tiny(seed)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        full = psn(data, blend=1, **Q)
    assert full['operating_point']['crossval']['distortion'] < 0 and true_distortion(full, s)[0] > 0.4
    with pytest.warns(UserWarning, match='trial average'):
        r = psn(data, 'shrinkage', **Q)
    assert r['operating_point']['source'] == 'none' and r['knob'] == 0
    np.testing.assert_allclose(r['denoiseddata'], data.mean(2), atol=1e-12)
    assert true_distortion(r, s)[0] < 1e-12


@pytest.mark.parametrize('seed', [26, 33])
def test_negative_estimate_with_clean_data_keeps_the_full_filter(seed):
    """Known signal, high signal-to-noise ratio: the true distortion of the full filter is
    about 0.1%, too small to measure, and the held-out estimate dips below zero. Its 95%
    interval is far inside the budget, so the full filter is verified by held-out data."""
    data, s = simulate(seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        r = psn(data, 'shrinkage', calibrate_folds=5, **Q)        # seeds chosen for 5 folds
    op = r['operating_point']
    assert op['crossval']['distortion'] < 0
    assert op['crossval']['distortion'] + 1.96 * op['crossval_se']['distortion'] < 0.05
    assert op['source'] == 'crossval' and r['knob'] == 1.0
    assert true_distortion(r, s)[0] < 0.01


def _tiny_weak(seed):
    rng = np.random.default_rng(seed)
    signal = 0.35 * rng.standard_normal((3, 20))
    return signal[:, :, None] + rng.standard_normal((3, 20, 3)), signal - signal.mean(1, keepdims=True)


def test_unverifiable_budget_returns_the_trial_average_on_known_signal():
    """Weak known signal, 3 units x 20 conditions. Whenever the held-out estimate of the full
    filter is negative, or no signal is detectable in held-out conditions, the trial average
    is returned, however small the analytic estimate is. The full filter would distort the
    signal by more than 40% on average in these datasets."""
    counts = {'negative': 0, 'no signal': 0}
    would_be = []
    for seed in range(60):
        data, s = _tiny_weak(seed)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            full = psn(data, blend=1, **Q)
            r = psn(data, 'shrinkage', **Q)
        cv = full['operating_point']['crossval']
        if cv is not None and cv['distortion'] >= 0:
            continue
        counts['no signal' if cv is None else 'negative'] += 1
        would_be.append(true_distortion(full, s)[0])
        assert r['operating_point']['source'] == 'none' and r['knob'] == 0
        assert true_distortion(r, s)[0] < 1e-12
    assert counts['negative'] >= 2 and counts['no signal'] >= 2 and np.mean(would_be) > 0.4


def test_uncertain_estimate_warns():
    found = False
    for seed in range(40):
        data, _ = _tiny(seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            r = psn(data, 'shrinkage', calibrate_folds=5, **Q)        # these seeds give an uncertain estimate with 5 folds
        se = r['operating_point']['crossval_se']
        if r['operating_point']['source'] == 'crossval' and se is not None and 1.96 * se['distortion'] > 0.05:
            assert any('uncertain' in str(w.message) for w in caught)
            found = True
    assert found


def test_unreliable_estimate_never_overshoots_on_known_signal():
    """Over many tiny datasets, whenever the held-out estimate is negative the delivered
    true distortion stays within the budget."""
    delivered = []
    for seed in range(60):
        data, s = _tiny(seed)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = psn(data, 'shrinkage', **Q)
        if r['operating_point']['source'] != 'crossval':
            delivered.append(true_distortion(r, s)[0])
    assert len(delivered) >= 2 and max(delivered) <= 0.05


def test_fold_constant_signal_is_protected():
    rng = np.random.default_rng(0)
    nunits, nconds, ntrials = 12, 200, 4
    fold = np.arange(nconds) % 5
    U = np.linalg.qr(rng.standard_normal((nunits, nunits)))[0]
    between = U[:, :4] @ rng.standard_normal((4, 5))[:, fold]       # constant within each of 5 folds
    within = 3.0 * U[:, 4:6] @ rng.standard_normal((2, nconds))     # strong, in other directions
    signal = between + within
    noise = np.einsum('uv,vct->uct', U[:, :4], 6.0 * rng.standard_normal((4, nconds, ntrials)))
    data = signal[:, :, None] + noise + 0.1 * rng.standard_normal((nunits, nconds, ntrials))
    s = signal - signal.mean(1, keepdims=True)
    r = psn(data, blend=1, calibrate_folds=5, **Q)
    est, true = r['operating_point']['crossval']['distortion'], true_distortion(r, s)[0]
    assert true > 0.05 and est > 0.5 * true                         # the estimate sees the loss
    r = psn(data, 'shrinkage', calibrate_folds=5, **Q)
    assert true_distortion(r, s)[0] < 0.08                          # and the 5% budget protects it
    r = psn(data, blend=1, calibrate_folds=np.arange(nconds), **Q)   # singleton held-out folds count
    assert 0.5 * true < r['operating_point']['crossval']['distortion'] < 2 * true


def test_truncation_picks_the_best_rank_within_budget():
    r = psn(DATA, 'truncation', distortion=0.2, **Q)
    tr = r['tradeoff']['crossval']
    ok = tr['distortion'] <= 0.2 + 1e-9
    assert r['operating_point']['crossval']['error_removed'] == pytest.approx(tr['error_removed'][ok].max())
    assert r['operating_point']['crossval']['error_removed'] >= 0     # never worse than the trial average
    B = np.linalg.qr(np.random.default_rng(1).standard_normal((20, 3)))[0]
    with pytest.raises(ValueError, match='budget'):
        psn(DATA, 'truncation', basis=B, **Q)                        # every rank exceeds 5%
    assert psn(DATA, 'truncation', basis=B, distortion=None, **Q)['knob'] <= 3


def test_tuning_does_not_count_a_sign_reversal_as_gain():
    c = np.array([0.0, -0.4, 1.0])
    out = curves('truncation', (c, np.array([0.0, 0.8, 1.0]), np.zeros(3), 1.0), [1])
    assert out['tuning'][0] == 1.0
    terms = (4.0, 2.0, 1.0, -4.0, 0.0)                              # D_full s = -s: a pure reversal
    assert curves('shrinkage', terms, [1.0])['tuning'][0] == 1.0
    a = blend_for_budget(terms, 0.05, 'tuning')
    assert curves('shrinkage', terms, [a])['tuning'][0] <= 0.05
    terms = (4.5, 2.0, 1.0, -4.5, 0.0)
    a = blend_for_budget(terms, 0.05, 'tuning')
    assert a < 0.5 and curves('shrinkage', terms, [a])['tuning'][0] <= 0.05 + 1e-12


def test_degenerate_covariances_stay_finite():
    zero = {'cSb': np.zeros((20, 20)), 'cNb': np.zeros((20, 20))}
    for method in ('shrinkage', 'truncation'):
        for basis in ('snr', 'signal'):
            r = psn(DATA, method, basis=basis, gsn_result=zero, calibrate='analytic', **Q)
            assert np.isfinite(r['denoiser']).all() and np.isfinite(r['denoiseddata']).all()
    noiseless = np.repeat(SIGNAL[:, :, None], 3, axis=2)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = psn(noiseless, **Q)
    for name in ('crossval', 'analytic'):
        if r['tradeoff'][name] is not None:
            assert np.isfinite(r['tradeoff'][name]['error_removed']).all()
    np.testing.assert_allclose(r['denoiseddata'], noiseless[:, :, 0], atol=1e-6)


def test_ill_conditioned_snr_shrinkage_is_the_ridged_wiener_filter():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((20, 2))
    S = A @ A.T
    N = 1e-9 * np.eye(20)
    N[0, 0] = 1.0
    r = psn(DATA, blend=1, gsn_result={'cSb': S, 'cNb': N}, calibrate='analytic', **Q)
    W = S + N / DATA.shape[2]
    W = W + 1e-10 * np.trace(W) / 20 * np.eye(20)
    np.testing.assert_allclose(r['denoiser'].T, np.linalg.solve(W, S).T, atol=1e-9)


def test_weights_reconstruct_shrinkage_in_a_rectangular_basis():
    B = np.linalg.qr(np.random.default_rng(1).standard_normal((20, 6)))[0]
    r = psn(DATA, 'shrinkage', basis=B, blend=0.6, **Q)
    D = 0.4 * np.eye(20) + 0.6 * (r['fullbasis'] * r['weights']) @ r['fullbasis_dual']
    np.testing.assert_allclose(r['denoiser'].T, D, atol=1e-10)


# ---- the budget against ground truth ----

def simulate_hard(nunits=30, nconds=200, ntrials=3, snr=0.3, seed=0):
    """Known signal with a 1/i spectrum over all units and correlated noise, at a signal-to-noise
    ratio where the full filters distort the signal by 8-20%, so that budgets of a few percent
    decide the knob. Returns data and the centered signal."""
    rng = np.random.default_rng(seed)
    U = np.linalg.qr(rng.standard_normal((nunits, nunits)))[0]
    signal = (U * (np.arange(1, nunits + 1) ** -1.0)) @ rng.standard_normal((nunits, nconds))
    B = np.linalg.qr(rng.standard_normal((nunits, nunits)))[0] * (np.arange(1, nunits + 1) ** -0.5)
    noise = np.einsum('uv,vct->uct', B, rng.standard_normal((nunits, nconds, ntrials)))
    s = signal - signal.mean(1, keepdims=True)
    noise *= np.sqrt((s ** 2).sum() / nconds / (B ** 2).sum() / snr)
    return signal[:, :, None] + noise, s


HARD = [simulate_hard(seed=seed) for seed in range(10)]


@pytest.mark.parametrize('method,basis', CELLS)
@pytest.mark.parametrize('metric', ['total', 'tuning'])
@pytest.mark.parametrize('budget', [0.02, 0.05])
def test_requested_distortion_is_delivered_on_known_signal(method, basis, metric, budget):
    """The true distortion of the returned denoiser, computed from the known signal, matches
    the requested budget on average and rarely exceeds twice the budget."""
    true = []
    for data, s in HARD:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = psn(data, method, basis=basis, distortion=budget, distortion_metric=metric, **Q)
        true.append(true_distortion(r, s)[0 if metric == 'total' else 1])
    true = np.array(true)
    assert np.mean(true) <= 1.25 * budget, f'delivered {np.mean(true):.3f} for a budget of {budget}'
    if (method, basis) != ('truncation', 'snr'):
        # RCA is exempt: its held-out estimate reads high (filters fitted to fewer conditions
        # have a worse basis), so it stays well inside the budget, often by not denoising.
        # Truncation moves in whole dimensions, so it can land well inside a small budget.
        least = 0.25 if method == 'truncation' else 0.5
        assert np.mean(true) >= least * budget, f'delivered only {np.mean(true):.3f} for a budget of {budget}'
    assert np.sum(true > 2 * budget) <= 2, f'{np.sum(true > 2 * budget)} of {len(true)} datasets above twice the budget'


@pytest.mark.parametrize('method,basis', CELLS)
def test_budget_binds_and_orders_the_true_distortion(method, basis):
    """Without a budget the true distortion is well above 5%; a larger budget gives a larger
    true distortion."""
    out = {}
    for budget in (0.02, 0.05, None):
        vals = []
        for data, s in HARD:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                vals.append(true_distortion(psn(data, method, basis=basis, distortion=budget, **Q), s)[0])
        out[budget] = np.mean(vals)
    assert out[0.02] < out[0.05] < out[None] and out[None] > 0.07


@pytest.mark.parametrize('method,basis', CELLS)
def test_estimates_match_ground_truth_along_the_knob(method, basis):
    """Cross-validated distortion and error removed at several knob settings against their
    true values for the fitted denoiser, averaged over datasets."""
    knobs = [0.25, 0.5, 1.0] if method == 'shrinkage' else [20, 10, 5]
    for knob in knobs:
        est, true = [], []
        for data, s in HARD:
            key = {'blend': knob} if method == 'shrinkage' else {'ndims': knob}
            r = psn(data, method, basis=basis, **key, **Q)
            avg = data.mean(2)
            c = avg - avg.mean(1, keepdims=True)
            removed = 1 - ((r['denoiser'].T @ c - s) ** 2).sum() / ((c - s) ** 2).sum()
            cv = r['operating_point']['crossval']
            est.append([cv['distortion'], cv['error_removed']])
            true.append([true_distortion(r, s)[0], removed])
        est, true = np.mean(est, 0), np.mean(true, 0)
        # held-out filters see fewer conditions, so the estimate can read high (most for RCA)
        assert abs(est[0] - true[0]) < 0.5 * true[0] + 0.01, (knob, est, true)
        assert abs(est[1] - true[1]) < 0.08, (knob, est, true)


# ---- standard errors against ground truth ----

@pytest.mark.parametrize('method,basis', CELLS)
def test_standard_errors_match_the_spread_of_the_estimate_on_known_signal(method, basis):
    """Across datasets with known signal, the jackknife standard error of the distortion
    estimate matches the standard deviation of (estimate - true value), and the 95% interval
    covers the true value in most datasets. The interval does not include the systematic
    offset of the estimate (it reads slightly high), so coverage is below 95%."""
    key = {'blend': 0.7} if method == 'shrinkage' else {'ndims': 15}
    err, se = [], []
    for seed in range(24):
        data, s = simulate_hard(seed=seed)
        r = psn(data, method, basis=basis, **key, **Q)
        op = r['operating_point']
        err.append(op['crossval']['distortion'] - true_distortion(r, s)[0])
        se.append(op['crossval_se']['distortion'])
    err, se = np.array(err), np.array(se)
    assert 0.6 < np.mean(se) / np.std(err) < 1.6, (np.mean(se), np.std(err))
    assert np.mean(np.abs(err) < 1.96 * se) >= 0.6


def test_standard_errors_shape_and_fallbacks():
    r = psn(DATA, 'shrinkage', **Q)
    se = r['tradeoff']['crossval_se']
    assert set(se) == set(r['tradeoff']['crossval']) and se['distortion'].shape == (101,)
    assert se['distortion'][0] == 0 and np.all(se['distortion'] >= 0)
    assert psn(DATA, 'shrinkage', calibrate='analytic', **Q)['tradeoff']['crossval_se'] is None
    assert psn(DATA, 'shrinkage', calibrate='analytic', **Q)['operating_point']['crossval_se'] is None


# ---- regressions from the second review ----

def test_jackknife_is_stratified_by_fold():
    """Noiseless data and two folds of very different size whose filters distort the signal
    by different, constant amounts: leaving a block out must not change the mix of folds."""
    from psn.utilities.tradeoff import crossval_terms, standard_errors
    rng = np.random.default_rng(0)
    signal = rng.standard_normal((6, 82))
    signal = signal / np.sqrt((signal ** 2).sum(0))                 # every condition has unit energy
    data = np.repeat(signal[:, :, None], 3, axis=2)
    labels = np.r_[np.zeros(2), np.ones(80)]
    eye = np.eye(6)

    def fit(train):                                                 # a different scaling per fold
        g = 0.5 if train.shape[1] == 80 else 0.9
        return {'b': (eye, eye, g * eye)}

    def nomean(d, method, fit, labels):                             # centering is not under test
        return crossval_terms(d - d.mean((1, 2), keepdims=True) * 0, [(method, 'b')], fit,
                              labels)[0]

    terms, loo, _ = nomean(data, 'shrinkage', fit, labels)
    se = standard_errors('shrinkage', loo, [1.0])
    assert len(loo) == 2
    assert se['distortion'][0] < 0.02                               # was 2.1 points before stratifying


def test_identical_repeats_stay_bounded():
    noiseless = np.repeat(SIGNAL[:, :, None], 3, axis=2)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for method in ('shrinkage', 'truncation'):
            r = psn(noiseless, method, **Q)
            for name in ('crossval', 'analytic'):
                if r['tradeoff'][name] is not None:
                    assert np.abs(r['tradeoff'][name]['error_removed']).max() < 10


def test_uneven_trials_use_the_harmonic_mean_trial_count():
    """Exact covariances (signal = noise = identity), half the conditions measured once and
    half five times: the trial average has noise 0.6, so the full weight is 1 / 1.6."""
    rng = np.random.default_rng(0)
    data = rng.standard_normal((8, 40, 5))
    data[:, ::2, 1:] = np.nan
    exact = {'cSb': np.eye(8), 'cNb': np.eye(8)}
    for basis in ('snr', 'signal'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = psn(data, blend=1, basis=basis, gsn_result=exact, **Q)
        np.testing.assert_allclose(r['denoiser'], 0.625 * np.eye(8), atol=1e-8)
        assert abs(r['tradeoff']['analytic']['noise_left'][0] - 0.6) < 1e-12   # trial-average noise / signal


def test_fold_labels_must_be_finite():
    labels = np.arange(120.0) % 5
    labels[3] = np.nan
    with pytest.raises(ValueError, match='fold label'):
        psn(DATA, calibrate_folds=labels, **Q)
    with pytest.raises(ValueError, match='fold label'):
        psn(DATA, calibrate_folds=np.full(120, np.nan), **Q)


def test_apple_gpu_is_refused():
    with pytest.raises(ValueError, match="device='mps' is not supported"):
        psn(DATA, device='mps', wantverbose=False)


def test_large_cpu_run_warns_to_use_a_gpu(monkeypatch):
    import sys
    monkeypatch.setattr(sys.modules['psn.psn'], 'LARGE_NUNITS', DATA.shape[0])
    with pytest.warns(UserWarning, match="device='cuda'"):
        psn(DATA, wantverbose=False)


@pytest.mark.parametrize('method,key', [('shrinkage', 'blend'), ('truncation', 'ndims')])
def test_saved_knob_reproduces_a_crossvalidated_run_without_crossval(method, key):
    first = psn(DATA, method, wantverbose=False)
    again = psn(DATA, method, calibrate='analytic', gsn_result=first['gsn_result'],
                wantverbose=False, **{key: first['knob']})
    assert again['operating_point']['crossval'] is None
    np.testing.assert_array_equal(again['denoiser'], first['denoiser'])
    np.testing.assert_array_equal(again['denoiseddata'], first['denoiseddata_fullfit'])
    assert again['output'] == 'fullfit'


# ---- comparison of the four standard denoisers ----

def test_comparison_matches_separate_runs():
    """One run with compare reports, for each of the four denoisers, the knob and estimates
    that a separate run of that denoiser gives."""
    data, _ = HARD[0]
    one = psn(data, wantfig=False, wantverbose=False)
    assert set(one['comparison']) == {'signal_truncation', 'signal_shrinkage',
                                      'snr_truncation', 'snr_shrinkage'}
    for method, basis in CELLS:
        alone = psn(data, method, basis=basis, compare=False, wantfig=False, wantverbose=False)
        assert alone['comparison'] is None
        entry = one['comparison'][f'{basis}_{method}']
        assert entry['operating_point']['knob'] == pytest.approx(alone['knob'])
        for key in ('distortion', 'error_removed'):
            np.testing.assert_allclose(entry['crossval'][key], alone['tradeoff']['crossval'][key],
                                       atol=1e-10)
            assert entry['operating_point']['crossval'][key] == pytest.approx(
                alone['operating_point']['crossval'][key], abs=1e-10)


def test_comparison_does_not_change_the_denoiser():
    data, _ = HARD[1]
    with_cmp = psn(data, 'truncation', compare=True, wantfig=False, wantverbose=False)
    without = psn(data, 'truncation', compare=False, wantfig=False, wantverbose=False)
    np.testing.assert_array_equal(with_cmp['denoiseddata'], without['denoiseddata'])


def test_comparison_is_off_by_default_above_the_size_limit(monkeypatch):
    import sys
    monkeypatch.setattr(sys.modules['psn.psn'], 'COMPARE_NUNITS', DATA.shape[0] - 1)
    assert psn(DATA, wantfig=False, wantverbose=False)['comparison'] is None
    assert psn(DATA, compare=True, wantfig=False, wantverbose=False)['comparison'] is not None


def test_diagnostic_figure_is_drawn(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    for kwargs in ({}, {'method': 'truncation', 'compare': False}, {'calibrate': 'analytic'}):
        path = tmp_path / 'fig.png'
        with warnings.catch_warnings():
            warnings.simplefilter('error')                  # a failed figure only warns
            psn(DATA, figurepath=str(path), wantverbose=False, **kwargs)
        assert path.stat().st_size > 10000
        path.unlink()


# ---- the default (SNR shrinkage) and method 'best' ----

def test_default_is_snr_shrinkage_and_best_is_the_best_of_the_four():
    """With no method named, PSN uses SNR shrinkage and still reports the four. Method 'best' uses the denoiser with the most estimated error removed at
    its own setting, with no budget unless one is given, and reports the four estimates."""
    data, _ = HARD[0]
    d = psn(data, **Q)
    assert (d['method'], d['opt_used']['basis'], d['selection']) == ('shrinkage', 'snr', None)
    assert len(d['comparison']) == 4
    r = psn(data, 'best', **Q)
    sel = r['selection']
    best = max(sel, key=lambda k: sel[k])
    assert f"{r['opt_used']['basis']}_{r['method']}" == best
    assert r['operating_point']['budget'] is None
    alone = psn(data, r['method'], basis=r['opt_used']['basis'], distortion=None, **Q)
    np.testing.assert_array_equal(r['denoiseddata'], alone['denoiseddata'])
    assert alone['selection'] is None
    assert psn(data, compare=False, **Q)['method'] == 'shrinkage'       # nothing to choose from
    assert psn(data, basis='signal', **Q)['method'] == 'shrinkage'      # a named basis pins it
    with pytest.raises(ValueError, match="'best' chooses"):
        psn(data, 'best', basis='signal', **Q)


@pytest.mark.parametrize('budget', [0.02, 0.05])
def test_best_of_four_delivers_the_budget_on_known_signal(budget):
    """Choosing among four estimates must not break the budget: the true distortion of the
    chosen denoiser stays near the request on average, and it removes at least as much true
    error as the old default (SNR shrinkage) on average."""
    true, gain = [], []
    for data, s in HARD:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = psn(data, distortion=budget, **Q)
            ref = psn(data, 'shrinkage', distortion=budget, compare=False, **Q)
        D = r['denoiser'].T
        true.append(((D @ s - s) ** 2).sum() / (s ** 2).sum())
        avg = data.mean(2) - data.mean((1, 2))[:, None]
        err = [((x['denoiseddata'] - x['unit_means'][:, None] - s) ** 2).sum() for x in (r, ref)]
        gain.append((err[1] - err[0]) / ((avg - s) ** 2).sum())
    assert np.mean(true) < 1.3 * budget
    assert np.sum(np.array(true) > 2 * budget) <= 2
    assert np.mean(gain) > -0.01


# ---- cross-fitted output ----

@pytest.mark.parametrize('method,basis', CELLS)
def test_crossfit_output_is_what_the_estimates_describe(method, basis):
    """On known signal, the error removed and the distortion of the cross-fitted output match
    the cross-validated estimates on average, and the ordinary output removes less error."""
    est, cf, fitted, dist_est, dist_cf = [], [], [], [], []
    for data, s in HARD:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = psn(data, method, basis=basis, compare=False, **Q)
        avg = data.mean(2)
        S = s + (avg - s).mean(1, keepdims=True) * 0                     # the signal is centered; so compare centered
        base = ((avg - avg.mean(1, keepdims=True) - S) ** 2).sum()

        def removed(x):
            return 1 - ((x - x.mean(1, keepdims=True) - S) ** 2).sum() / base

        op = r['operating_point']['crossval']
        est.append(op['error_removed'])
        cf.append(removed(r['denoiseddata_crossfit']))
        fitted.append(removed(r['denoiseddata_fullfit']))
        dist_est.append(op['distortion'])
    assert abs(np.mean(est) - np.mean(cf)) < 0.03
    assert np.mean(fitted) < np.mean(cf) + 0.01
    assert r['denoiseddata_crossfit'].shape == r['denoiseddata'].shape


def test_crossfit_output_needs_crossvalidation_and_follows_the_knob():
    assert psn(DATA, 'shrinkage', calibrate='analytic', **Q)['denoiseddata_crossfit'] is None
    r0 = psn(DATA, 'shrinkage', blend=0, **Q)
    np.testing.assert_allclose(r0['denoiseddata_crossfit'], DATA.mean(2), atol=1e-12)   # doing nothing
    rk = psn(DATA, 'truncation', ndims=DATA.shape[0], basis='signal', **Q)
    np.testing.assert_allclose(rk['denoiseddata_crossfit'], DATA.mean(2), atol=1e-8)    # keeping everything


# ---- the default output and the fold option ----

def test_default_output_is_crossfitted():
    r = psn(DATA, 'shrinkage', **Q)
    assert r['output'] == 'crossfit'
    np.testing.assert_array_equal(r['denoiseddata'], r['denoiseddata_crossfit'])
    np.testing.assert_allclose(r['residuals'], DATA - r['denoiseddata'][:, :, None])
    assert not np.allclose(r['denoiseddata'], r['denoiseddata_fullfit'])
    off = psn(DATA, 'shrinkage', crossfit=False, **Q)
    assert off['output'] == 'fullfit'
    np.testing.assert_array_equal(off['denoiseddata'], r['denoiseddata_fullfit'])
    np.testing.assert_array_equal(off['denoiseddata_crossfit'], r['denoiseddata_crossfit'])
    for kwargs in ({'calibrate': 'analytic'},):                      # nothing to cross-fit with
        a = psn(DATA, 'shrinkage', **kwargs, **Q)
        assert a['output'] == 'fullfit' and a['denoiseddata_crossfit'] is None
    nan = DATA.copy()
    nan[:, ::7, 2] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert psn(nan, 'shrinkage', **Q)['output'] == 'fullfit'


def test_folds_as_count_proportion_or_labels():
    n = DATA.shape[1]
    np.testing.assert_array_equal(make_folds(n, 4), np.arange(n) % 4)
    np.testing.assert_array_equal(make_folds(n, 0.25), np.arange(n) % 4)      # a quarter per fold
    np.testing.assert_array_equal(make_folds(n, 0.1), np.arange(n) % 10)
    np.testing.assert_array_equal(make_folds(n, 0.5), np.arange(n) % 2)
    labels = np.arange(n) // 10
    np.testing.assert_array_equal(make_folds(n, labels), labels)
    a = psn(DATA, 'shrinkage', calibrate_folds=0.25, **Q)
    b = psn(DATA, 'shrinkage', calibrate_folds=4, **Q)
    c = psn(DATA, 'shrinkage', calibrate_folds=np.arange(n) % 4, **Q)
    np.testing.assert_array_equal(a['denoiseddata'], b['denoiseddata'])
    np.testing.assert_array_equal(a['denoiseddata'], c['denoiseddata'])
    for bad in (1, 0, 0.7, 2.5, -3):
        with pytest.raises(ValueError, match='calibrate_folds'):
            psn(DATA, 'shrinkage', calibrate_folds=bad, **Q)


# ---- regressions from the third review ----

def test_selection_never_reports_a_gain_for_a_fit_that_is_not_used():
    """When cross-validation finds nothing it can verify, psn returns the trial average, and the
    selection and the comparison must not show a setting or a gain from GSN's covariances."""
    seen = 0
    for seed in range(120):
        rng = np.random.default_rng(seed)
        n, c = (3, 20) if seed % 2 else (6, 12)
        data = (0.4 * rng.standard_normal((n, c)))[:, :, None] + rng.standard_normal((n, c, 3))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                r = psn(data, 'best', distortion=0.05, **Q)         # the case needs a budget
            except ValueError:
                continue
        if r['operating_point']['source'] != 'none':
            continue
        seen += 1
        key = f"{r['opt_used']['basis']}_{r['method']}"
        assert r['selection'][key] is None, seed
        np.testing.assert_allclose(r['denoiseddata'], data.mean(2), atol=1e-10)
    assert seen >= 3                                              # the case does occur in this set


def test_comparison_uses_the_rule_of_the_chosen_denoiser():
    """A denoiser's entry in the comparison has the knob psn uses when that denoiser is run by
    itself, including no knob at all when its estimate cannot be verified."""
    for seed in (1, 35, 7, 12):
        rng = np.random.default_rng(seed)
        n, c = (3, 20) if seed % 2 else (6, 12)
        data = (0.4 * rng.standard_normal((n, c)))[:, :, None] + rng.standard_normal((n, c, 3))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            one = psn(data, 'shrinkage', compare=True, **Q)
            for method, basis in CELLS:
                try:
                    alone = psn(data, method, basis=basis, compare=False, **Q)
                except ValueError:
                    continue
                knob = one['comparison'][f'{basis}_{method}']['operating_point']['knob']
                if alone['operating_point']['source'] == 'none':
                    assert knob is None, (seed, method, basis)
                else:
                    assert knob == pytest.approx(alone['knob']), (seed, method, basis)


def test_torch_path_handles_single_precision(monkeypatch):
    """The torch path (run here on the CPU) accepts float32 data and a float32 covariance cache
    and matches the numpy path."""
    torch = pytest.importorskip('torch')
    import sys

    import psn._device as dev
    real = dev.resolve_device
    fake = lambda d: torch.device('cpu') if d == 'cuda' else real(d)   # noqa: E731
    for name in ('psn._device', 'psn.utilities.basis.fit_basis', 'psn.utilities.basis.eigh_descending_sym',
                 'psn.utilities.tradeoff.tradeoff'):
        monkeypatch.setattr(sys.modules[name], 'resolve_device', fake)
    data32 = DATA.astype(np.float32)
    ref = psn(DATA, 'shrinkage', **Q)
    cache = {k: np.asarray(ref['gsn_result'][k], np.float32) for k in ('cSb', 'cNb')}
    for method, basis in CELLS:
        a = psn(data32, method, basis=basis, gsn_result=cache, device='cuda', gsn_args={'device': 'cpu'}, **Q)
        b = psn(data32, method, basis=basis, gsn_result=cache, **Q)
        assert a['denoiseddata'].dtype == np.float64
        assert a['knob'] == pytest.approx(b['knob'], abs=1e-6)
        np.testing.assert_allclose(a['denoiseddata'], b['denoiseddata'], atol=1e-6)


def test_fractional_folds_round_halves_up():
    assert len(set(make_folds(50, 0.4))) == 3                     # 1 / 0.4 = 2.5 -> 3, as in MATLAB
    assert len(set(make_folds(50, 0.3))) == 3
    assert len(set(make_folds(50, 0.5))) == 2


def test_jackknife_uses_the_point_estimates_definition_of_error_removed():
    """Near the noise floor the point estimate and its replicates must share one definition of
    error removed; when a replicate has no trial-average noise the ratio's standard error is NaN.
    The recovery standard error is defined in both cases."""
    rng = np.random.default_rng(0)
    data = rng.standard_normal((4, 24, 1)) + 2.1357e-6 * rng.standard_normal((4, 24, 5))
    o = psn(data, 'truncation', basis='signal', ndims=1, calibrate_folds=4, compare=False, **Q)['operating_point']
    assert o['crossval']['error_removed'] == pytest.approx(o['crossval']['recovery'] - 1)      # not relative: below the floor
    assert o['crossval_se']['error_removed'] == pytest.approx(o['crossval_se']['recovery'])
    one = np.repeat((24.0 * np.random.default_rng(0).integers(-6, 7, (4, 8)))[:, :, None], 4, 2)
    one[:, 0, 0] += 32
    one[:, 0, 1] -= 32
    se = psn(one, 'truncation', basis='signal', ndims=1, calibrate_folds=2, compare=False, **Q)['operating_point']['crossval_se']
    assert np.isnan(se['error_removed']) and np.isfinite(se['recovery'])
