"""Cross-validated estimates of how much signal a denoiser D removes, along its knob.

Two measures, both as fractions of the signal variance ||S||^2 (S: the true signal, centred per
unit across conditions):

    variance lost  1 - ||D S||^2 / ||S||^2      (the signal variance that does not come out)
    bias           ||(D - I) S||^2 / ||S||^2    (this dataset's squared bias: the signal distorted)

For a truncation (a projection) the two are equal. For shrinkage they differ: scaling the signal
by 0.9 loses 19% of its variance but only 1% to squared bias. PSN's analytic estimates plug GSN's
signal covariance into these formulas, which misses when that covariance is noisy (few trials,
few conditions, low SNR). The estimates here never score data the denoiser was fitted on:

  1. Split the conditions into folds. For each fold, fit PSN (GSN included) on the other
     conditions.
  2. On the held-out conditions, centre each trial across those conditions. Noise is
     independent across trials, so for trials i != j, E<A y_i, B y_j> = <A s, B s> for any
     fixed A, B: the noise cancels in cross-products of different trials, and the denoiser
     never saw those conditions. With A, B in {I, D}: <y_i, y_j> estimates ||s||^2,
     <D y_i, y_j> estimates <D s, s> and <D y_i, D y_j> estimates ||D s||^2.
  3. Pool the sums over folds and divide by the first.

The knob costs nothing extra. Truncation keeps the first K basis vectors, so one set of basis
coefficients gives both measures for every K (a cumulative sum). On the shrinkage path
D(a) = (1 - a) I + a D_W both measures are quadratics in a with coefficients from the three
sums at a = 1, so the knob for a budget has a closed form. One fit per fold covers the whole
path; no search over the knob is needed.
"""

import numpy as np

_FOLD_FIT_OPT = {'wantfig': False, 'wantverbose': False, 'skip_split_half': True,
                 '_skip_recovery_tradeoff': True}


def _folds(nconds, nfolds, seed):
    """Random partition of the conditions into near-equal folds (local RNG: no global state)."""
    order = np.random.default_rng(seed).permutation(nconds)
    return [np.sort(f) for f in np.array_split(order, nfolds)]


def _pair_sum(R):
    """Sum over trial pairs i != j of <R_i, R_j> for R [dims x conds x trials]."""
    return float((R.sum(2) ** 2).sum() - (R ** 2).sum())


def crossval_signal_lost(data, family, fit_opt=None, nfolds=5, seed=0):
    """Cross-validated signal variance lost along a denoiser's knob.

    Parameters
    ----------
    data : ndarray [nunits x nconds x ntrials], no NaNs, ntrials >= 2.
    family : 'truncation' (global truncation in a PSN basis; knob K = dimensions kept) or
        'wiener' (the shrinkage path (1 - a) I + a D_W; knob a in [0, 1]).
    fit_opt : dict of PSN options for the fold fits; only basis, basis_ordering, gsn_args
        and device are used.
    nfolds : number of condition folds (each condition is held out exactly once).
    seed : seed for the fold assignment.

    Returns
    -------
    dict with
      'lost' : truncation -> array [ndims + 1], variance lost (= bias) for K = 0 .. ndims kept;
               wiener     -> float, the bias of the full filter (a = 1).
               None if 'signal_ss' <= 0 (no signal detectable in the held-out data) or, for
               wiener, if the estimates are impossible (outside [0, 1]: too little signal).
      'cross', 'out' : wiener only: <D_W s, s> / ||s||^2 and ||D_W s||^2 / ||s||^2, from which
               wiener_lost() gives either measure at any a.
      'signal_ss' : the pooled cross-trial estimate of ||s||^2 (the denominator).
      'nfolds', 'folds' : the fold assignment used.
    """
    from psn import psn  # deferred: psn() imports this module

    data = np.asarray(data, dtype=float)
    if np.isnan(data).any():
        raise ValueError('calibrate: data with NaNs (uneven trials) are not supported yet')
    nunits, nconds, ntrials = data.shape
    if ntrials < 2:
        raise ValueError('calibrate: needs at least 2 trials')
    nfolds = int(nfolds)
    if nfolds < 2 or nconds // nfolds < 2:
        raise ValueError(f'calibrate: need nfolds >= 2 and at least 2 conditions per fold '
                         f'({nconds} conditions, {nfolds} folds)')
    if family not in ('truncation', 'wiener'):
        raise ValueError(f"calibrate: family must be 'truncation' or 'wiener', got {family!r}")

    keep = ('basis', 'basis_ordering', 'gsn_args', 'device') if family == 'truncation' \
        else ('gsn_args', 'device')
    base = {k: v for k, v in (fit_opt or {}).items() if k in keep}
    folds = _folds(nconds, nfolds, seed)
    num = None
    den = 0.0
    cross = out = 0.0
    for test in folds:
        train = np.setdiff1d(np.arange(nconds), test)
        Y = data[:, test, :]
        Y = Y - Y.mean(1, keepdims=True)                  # each trial centred on held-out conds
        total = _pair_sum(Y)
        den += total
        if family == 'truncation':
            fit = psn(data[:, train, :], {**base, 'criterion': 'variance', **_FOLD_FIT_OPT})
            C = np.einsum('ud,uct->dct', fit['fullbasis'], Y)  # coefficients, PSN's ordering
            g = (C.sum(2) ** 2).sum(1) - (C ** 2).sum((1, 2))  # per-dimension pair sums
            n_f = total - np.concatenate([[0.0], np.cumsum(g)])  # (I - P_K) for K = 0..ndims
        else:
            fit = psn(data[:, train, :], 'wiener', {**base, **_FOLD_FIT_OPT})
            DY = np.einsum('uv,vct->uct', fit['denoiser'].T, Y)  # PSN applies denoiser.T
            cross += float((DY.sum(2) * Y.sum(2)).sum() - (DY * Y).sum())  # <D y_i, y_j>
            out += _pair_sum(DY)                                           # <D y_i, D y_j>
            continue
        num = n_f if num is None else num + n_f
    if den <= 0:
        return {'lost': None, 'cross': None, 'out': None, 'signal_ss': den, 'nfolds': nfolds,
                'folds': folds}
    if family == 'truncation':
        return {'lost': num / den, 'signal_ss': den, 'nfolds': nfolds, 'folds': folds}
    c, o = cross / den, out / den
    if not (0 <= c <= 1 and 0 <= o <= 1):  # impossible values: too little signal to estimate
        return {'lost': None, 'cross': None, 'out': None, 'signal_ss': den, 'nfolds': nfolds,
                'folds': folds}
    return {'lost': wiener_lost(1.0, c, o, 'bias'), 'cross': c, 'out': o, 'signal_ss': den,
            'nfolds': nfolds, 'folds': folds}


def wiener_lost(a, cross, out, metric='variance'):
    """Variance lost or bias of D(a) = (1 - a) I + a D_W, from cross = <D_W s, s> / ||s||^2 and
    out = ||D_W s||^2 / ||s||^2: ||D(a) s||^2 / ||s||^2 = (1-a)^2 + 2a(1-a) cross + a^2 out."""
    if metric == 'bias':
        return float(a ** 2 * (1 - 2 * cross + out))
    return float(1 - ((1 - a) ** 2 + 2 * a * (1 - a) * cross + a ** 2 * out))


def knob_for_budget(family, est, budget, metric='variance'):
    """The least conservative knob whose estimated loss stays within the budget.

    truncation: est is the loss for K = 0 .. ndims. Walk from all dimensions kept (no loss)
                toward fewer and return the last K before the estimate first exceeds the
                budget (robust to a non-monotone estimate). Both metrics are the same.
    wiener:     est is (cross, out) at a = 1 (see crossval_signal_lost). The largest a in
                [0, 1] whose loss stays within the budget, in closed form: bias is
                a^2 (1 - 2 cross + out); variance lost is 2a (1 - cross) - a^2 (1 - 2 cross + out).
    """
    if family == 'truncation':
        est = np.asarray(est, float)
        K = len(est) - 1
        while K > 0 and est[K - 1] <= budget:
            K -= 1
        return int(K)
    cross, out = est
    p = 1 - 2 * cross + out                               # bias of the full filter
    if metric == 'bias':
        return 1.0 if p <= budget else float(np.sqrt(budget / p))
    q = 1 - cross
    if wiener_lost(1.0, cross, out) <= budget or q <= 0:
        return 1.0
    if abs(p) <= 1e-12:                                   # loss linear in a
        return float(min(1.0, budget / (2 * q)))
    disc = q * q - p * budget
    if disc < 0:                                          # the loss never reaches the budget
        return 1.0
    return float(min(1.0, (q - np.sqrt(disc)) / p))
