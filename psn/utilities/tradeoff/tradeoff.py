"""Signal distortion and noise remaining along a denoiser's knob, and the knob for a budget.

Everything is a fraction of the signal variance ||s||^2 (s: the signal, centered per unit):

    distortion  ||(D - I) s||^2 / ||s||^2   total signal distortion
    tuning      1 - <D s, s>^2 / (||D s||^2 ||s||^2)   the part no overall rescaling removes
    gain        distortion - tuning
    noise       noise variance left in the denoised trial average
    error_removed   1 - (distortion + noise) / (noise in the trial average)

Two knobs. Shrinkage: D(a) = (1 - a) I + a D_full, a in [0, 1]. Truncation: D_K keeps the
first K basis dimensions. Each is summarized by "terms" from which every curve follows:

    shrinkage   (p, q, n0, n1, n2) with E = D_full - I:
                p = ||E s||^2, q = -<E s, s>, n0, n1, n2 = noise in <y, y>, <E y, y>, <E y, E y>
    truncation  (c, o, noise, n0): <D_K s, s>, ||D_K s||^2 and the noise left, for
                K = 0 .. ndims, and the trial-average noise n0

The terms come from GSN's covariances (analytic_terms) or from held-out conditions
(crossval_terms), where products of different trials estimate signal and products of the
same trial estimate signal plus noise.
"""

import numpy as np


def make_folds(nconds, folds):
    """Fold label per condition. <folds> is a count (condition i goes to fold i mod count)
    or a vector of labels, one per condition."""
    if np.ndim(folds) == 0:
        return np.arange(nconds) % int(folds)
    labels = np.asarray(folds).ravel()
    if labels.size != nconds:
        raise ValueError(f'calibrate_folds has {labels.size} labels for {nconds} conditions')
    return labels


def _sums(A, B):
    """(cross, same): sums of <A_i, B_j> over trials i != j and i == j. A, B [.. x trials]."""
    same = float((A * B).sum())
    return float((A.sum(-1) * B.sum(-1)).sum()) - same, same


def _noise(cross, same, t):
    """Noise in a t-trial average, from cross-trial and same-trial sums."""
    return (same / t - cross / (t * (t - 1))) / t


def _leading(H):
    """Sum of each leading K x K block of H, for K = 0 .. ndims."""
    return np.concatenate([[0.0], np.diag(np.cumsum(np.cumsum(H, 0), 1))])


def _cum(x):
    return np.concatenate([[0.0], np.cumsum(x)])


def crossval_terms(data, method, fit, labels):
    """Terms from held-out conditions, pooled over folds, or None if no signal is detectable.

    fit(train_data) returns (V, Vinv, w): basis vectors (columns), their dual (rows) and the
    full shrinkage weights, fitted to the training conditions.
    """
    t = data.shape[2]
    acc = None
    for f in np.unique(labels):
        test = labels == f
        Y = data[:, test, :]
        Y = Y - Y.mean(1, keepdims=True)
        V, Vinv, w = fit(data[:, ~test, :])
        if method == 'shrinkage':
            E = np.einsum('uv,vct->uct', (V * w) @ Vinv, Y) - Y
            part = [*_sums(Y, Y), *_sums(E, Y), *_sums(E, E)]
        else:
            C = np.einsum('du,uct->dct', Vinv, Y)        # coefficients
            B = np.einsum('ud,uct->dct', V, Y)
            Cs = C.sum(2)
            c_same = (C * B).sum((1, 2))
            c_cross = (Cs * B.sum(2)).sum(1) - c_same
            G = V.T @ V
            X_same = C.reshape(C.shape[0], -1) @ C.reshape(C.shape[0], -1).T
            X_cross = Cs @ Cs.T - X_same
            part = [*_sums(Y, Y), _cum(c_cross), _leading(G * X_cross), _leading(G * X_same)]
        acc = part if acc is None else [a + b for a, b in zip(acc, part)]
    sig = acc[0] / (t * (t - 1))
    if sig <= 0:
        return None
    n0 = _noise(acc[0], acc[1], t) / sig
    if method == 'shrinkage':
        return (acc[4] / acc[0], -acc[2] / acc[0], n0,
                _noise(acc[2], acc[3], t) / sig, _noise(acc[4], acc[5], t) / sig)
    return acc[2] / acc[0], acc[3] / acc[0], _noise(acc[3], acc[4], t) / sig, n0


def analytic_terms(method, cSb, cNb, t, V, Vinv, w):
    """The same terms from GSN's covariances (no held-out data), or None if tr(cSb) <= 0."""
    trS = float(np.trace(cSb))
    if trS <= 0:
        return None
    n0 = float(np.trace(cNb)) / t / trS
    if method == 'shrinkage':
        E = (V * w) @ Vinv - np.eye(V.shape[0])
        return (float(np.sum((E @ cSb) * E)) / trS, -float(np.sum(E * cSb)) / trS, n0,
                float(np.sum(E * cNb)) / t / trS, float(np.sum((E @ cNb) * E)) / t / trS)
    G = V.T @ V
    return (_cum(np.sum((Vinv @ cSb) * V.T, 1)) / trS, _leading(G * (Vinv @ cSb @ Vinv.T)) / trS,
            _leading(G * (Vinv @ cNb @ Vinv.T)) / t / trS, n0)


def curves(method, terms, knob):
    """Distortion, tuning, gain, noise and error removed at each knob value."""
    knob = np.asarray(knob, float)
    if method == 'shrinkage':
        p, q, n0, n1, n2 = terms
        c = 1 - knob * q
        o = 1 - 2 * knob * q + knob ** 2 * p
        noise = n0 + 2 * knob * n1 + knob ** 2 * n2
    else:
        k = knob.astype(int)
        c, o, noise, n0 = terms[0][k], terms[1][k], terms[2][k], terms[3]
    total = 1 - 2 * c + o
    with np.errstate(divide='ignore', invalid='ignore'):
        tuning = np.where(o > 0, 1 - c ** 2 / o, 1.0)
        removed = 1 - (total + noise) / n0
    return {'distortion': total, 'tuning': tuning, 'gain': total - tuning, 'noise': noise,
            'error_removed': removed}


def knob_for_budget(method, terms, budget, metric='total'):
    """The strongest denoising whose estimated distortion stays within the budget.

    shrinkage: the largest a in [0, 1], in closed form. Total distortion is a^2 p; tuning
    distortion is a^2 (p - q^2) / (1 - 2 a q + a^2 p).
    truncation: walk from all dimensions kept toward fewer and return the last K before the
    distortion first exceeds the budget.
    """
    if method == 'truncation':
        K = len(terms[0]) - 1
        lost = curves(method, terms, np.arange(K + 1))['distortion' if metric == 'total' else 'tuning']
        while K > 0 and lost[K - 1] <= budget:
            K -= 1
        return int(K)
    p, q = terms[0], terms[1]
    if metric == 'total':
        return 1.0 if p <= budget else float(np.sqrt(budget / p))
    if budget >= 1 or p - q * q <= 0:
        return 1.0
    if budget <= 0:
        return 0.0
    denom = budget * q + np.sqrt(budget * (1 - budget) * (p - q * q))
    return 1.0 if denom <= budget else float(budget / denom)
