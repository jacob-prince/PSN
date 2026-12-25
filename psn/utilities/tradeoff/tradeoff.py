"""Signal distortion and noise remaining along a denoiser's knob, and the knob for a budget.

Everything is a fraction of the signal variance ||s||^2 (s: the signal, centered per unit):

    distortion  ||(D - I) s||^2 / ||s||^2   total signal distortion
    tuning      1 - max(<D s, s>, 0)^2 / (||D s||^2 ||s||^2)   the part that no positive
                overall rescaling of D s removes (a sign reversal is not a gain change)
    gain        distortion - tuning
    noise_left  noise variance left in the denoised trial average
    error_removed   1 - (distortion + noise_left) / (noise in the trial average); if the trial
                average has no estimated noise (below 1e-12 of the signal variance),
                -(distortion + noise_left)
    recovery    1 - (distortion + noise_left): the R^2 of the denoised trial average with the
                signal
    trial_average_recovery   the recovery of the trial average itself, 1 - (its noise); the same
                at every knob value

Two knobs. Shrinkage: D(a) = (1 - a) I + a D_full, a in [0, 1]. Truncation: D_K keeps the
first K basis dimensions. Each is summarized by "terms" from which every curve follows:

    shrinkage   (p, q, n0, n1, n2) with E = D_full - I:
                p = ||E s||^2, q = -<E s, s>, n0, n1, n2 = noise in <y, y>, <E y, y>, <E y, E y>
    truncation  (c, o, noise, n0): <D_K s, s>, ||D_K s||^2 and the noise left, for
                K = 0 .. ndims, and the trial-average noise n0

The terms come from GSN's covariances (analytic_terms) or from held-out conditions
(crossval_terms), where products of different trials estimate signal and products of the
same trial estimate signal plus noise. This assumes noise that is independent across
trials and across conditions; noise shared between training and held-out conditions
(e.g. run effects) is counted as signal.
"""

import numpy as np

from psn._device import from_device, matmul, resolve_device
from psn._device import to_device64 as to_device


def make_folds(nconds, folds):
    """Fold label per condition. <folds> is a count of folds (condition i goes to fold
    i mod count), a proportion of conditions per fold below 1 (1 / proportion folds, rounded),
    or a vector of labels, one per condition."""
    if np.ndim(folds) == 0:
        count = max(2, int(np.floor(1 / folds + 0.5))) if 0 < folds < 1 else int(folds)   # halves round up
        return np.arange(nconds) % count
    labels = np.asarray(folds).ravel()
    if labels.size != nconds:
        raise ValueError(f'calibrate_folds has {labels.size} labels for {nconds} conditions')
    if not np.issubdtype(labels.dtype, np.number) or not np.all(np.isfinite(labels)):
        raise ValueError('calibrate_folds must give every condition a finite numeric fold label')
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


NBLOCKS = 4   # held-out conditions of each fold are split into this many jackknife blocks
NOISE_FLOOR = 1e-12   # trial-average noise below this fraction of signal variance counts as none


def crossval_terms(data, specs, fit, labels, device='cpu'):
    """Terms from held-out conditions, pooled over folds, and the same terms with each block
    of held-out conditions left out (for jackknife standard errors), for one or more
    denoisers that share the folds.

    <specs> is a list of (method, basis key). fit(train_data) returns a dict that maps each
    basis key to (V, Vinv, Dfull): basis vectors (columns), their dual (rows) and the full
    shrinkage filter, fitted to the training conditions. The held-out conditions of each
    fold are split into up to NBLOCKS blocks (by position, i mod NBLOCKS).

    Returns one (terms, leave_one_out, folds) per spec: terms is None if no signal is detectable;
    leave_one_out has, for each fold with at least two blocks, the list of terms with each
    of its blocks left out. The fold's remaining blocks are scaled up to the fold's size, so
    that leaving a block out does not change how much each fold (each fitted filter) counts.
    Empty if no fold has two blocks or a block cannot be left out. folds holds what
    crossfit() needs to denoise every condition with the filter fitted to the other folds.
    The products with the held-out data run on <device>.
    """
    t = data.shape[2]
    dev = resolve_device(device)
    parts, fold_of, size = [[] for _ in specs], [], []
    kept = [[] for _ in specs]
    for f in np.unique(labels):
        test = np.flatnonzero(labels == f)
        train = data[:, labels != f, :]
        fits = fit(train)
        mu = train.mean((1, 2), keepdims=True)                 # centered as new data would be
        nb = min(NBLOCKS, test.size)
        blocks = [data[:, test[np.arange(test.size) % nb == b], :] - mu for b in range(nb)]
        ybar = to_device((data[:, test, :] - mu).mean(2), dev)   # held-out trial average, training mean removed
        fold_of += [f] * nb
        size += [Y.shape[1] for Y in blocks]
        for k, (method, key) in enumerate(specs):
            V, Vinv, Dfull = fits[key]
            if method == 'shrinkage':
                Dfull = to_device(Dfull, dev)
                kept[k].append((test, mu[:, 0, 0], from_device(Dfull @ ybar)))
            else:
                kept[k].append((test, mu[:, 0, 0], V, from_device(to_device(Vinv, dev) @ ybar)))
                V, Vinv = to_device(V, dev), to_device(Vinv, dev)
                G = from_device(V.T @ V)
            for Y in blocks:
                Y = to_device(Y, dev)
                Y2 = Y.reshape(Y.shape[0], -1)
                if method == 'shrinkage':
                    E = (Dfull @ Y2).reshape(Y.shape) - Y
                    part = [*_sums(Y, Y), *_sums(E, Y), *_sums(E, E)]
                else:
                    C2 = Vinv @ Y2                               # coefficients
                    C = C2.reshape(-1, *Y.shape[1:])
                    B = (V.T @ Y2).reshape(C.shape)
                    Cs = C.sum(2)
                    c_same = from_device((C * B).sum((1, 2)))
                    c_cross = from_device((Cs * B.sum(2)).sum(1)) - c_same
                    X_same = from_device(C2 @ C2.T)
                    X_cross = from_device(Cs @ Cs.T) - X_same
                    part = [*_sums(Y, Y), _cum(c_cross), _leading(G * X_cross),
                            _leading(G * X_same)]
                parts[k].append(part)
    return [(*_pool(method, parts[k], fold_of, size, t), kept[k]) for k, (method, _) in enumerate(specs)]


def crossfit(method, folds, knob, average):
    """The trial average [units x conditions] with every condition denoised by the filter fitted
    to the other folds, at one knob value. <folds> comes from crossval_terms."""
    out = np.empty_like(average, dtype=float)
    for test, mu, *fitted in folds:
        if method == 'shrinkage':
            out[:, test] = (1 - knob) * (average[:, test] - mu[:, None]) + knob * fitted[0]
        else:
            V, coef = fitted
            out[:, test] = V[:, :int(knob)] @ coef[:int(knob)]
        out[:, test] += mu[:, None]
    return out


def _pool(method, parts, fold_of, size, t):
    """(terms, leave_one_out) from the per-block sums of one denoiser."""
    def finish(acc):
        sig = acc[0] / (t * (t - 1))
        if sig <= 0:
            return None
        n0 = _noise(acc[0], acc[1], t) / sig
        if method == 'shrinkage':
            return (acc[4] / acc[0], -acc[2] / acc[0], n0,
                    _noise(acc[2], acc[3], t) / sig, _noise(acc[4], acc[5], t) / sig)
        return acc[2] / acc[0], acc[3] / acc[0], _noise(acc[3], acc[4], t) / sig, n0

    total = [sum(p[k] for p in parts) for k in range(len(parts[0]))]
    terms = finish(total)
    loo = []
    for f in np.unique(fold_of):
        idx = [i for i in range(len(parts)) if fold_of[i] == f]
        if len(idx) < 2:
            continue
        n_f = sum(size[i] for i in idx)
        fold_sum = [sum(parts[i][k] for i in idx) for k in range(len(total))]
        reps = []
        for i in idx:                                   # leave block i out, keep the fold's weight
            scale = n_f / (n_f - size[i])
            reps.append(finish([tot - fs + (fs - p) * scale
                                for tot, fs, p in zip(total, fold_sum, parts[i])]))
        loo.append(reps)
    if terms is None or any(x is None for reps in loo for x in reps):
        loo = []
    return terms, loo


def standard_errors(method, leave_one_out, knob, terms=None):
    """Jackknife standard error of every curve at each knob value, from the terms with each
    block of held-out conditions left out, stratified by fold (variances add over folds). It
    reflects the sampling of held-out conditions and trials for the filters as fitted, not
    the variability of the fits or differences between folds. None without blocks.
    <terms>: the terms of the point estimate, so that every replicate uses the point's
    definition of error removed (relative to the trial-average noise, or not). The standard
    error of a relative error removed is NaN (unavailable) when a replicate has no
    trial-average noise to divide by. Recovery has no such denominator."""
    if not leave_one_out:
        return None
    var = None
    # One definition of error removed for every replicate (replicates can straddle the noise floor)
    i0 = 2 if method == 'shrinkage' else 3
    n0s = [tm[i0] for fold in leave_one_out for tm in fold]
    relative = (np.mean(n0s) if terms is None else terms[i0]) > NOISE_FLOOR
    for fold in leave_one_out:
        reps = [curves(method, tm, knob, relative) for tm in fold]
        n = len(reps)
        part = {key: (n - 1) / n * np.sum((np.array([r[key] for r in reps])
                                           - np.mean([r[key] for r in reps], 0)) ** 2, 0)
                for key in reps[0]}
        var = part if var is None else {key: var[key] + part[key] for key in var}
    se = {key: np.sqrt(val) for key, val in var.items()}
    if relative and min(n0s) <= NOISE_FLOOR:
        se['error_removed'] = np.full(np.shape(se['error_removed']), np.nan)
    return se


def analytic_terms(method, cSb, cNb, t, V, Vinv, Dfull, device='cpu'):
    """The same terms from GSN's covariances (no held-out data), or None if tr(cSb) <= 0."""
    trS = float(np.trace(cSb))
    if trS <= 0:
        return None
    n0 = float(np.trace(cNb)) / t / trS
    if method == 'shrinkage':
        E = Dfull - np.eye(Dfull.shape[0])
        return (float(np.sum(matmul(device, E, cSb) * E)) / trS, -float(np.sum(E * cSb)) / trS, n0,
                float(np.sum(E * cNb)) / t / trS, float(np.sum(matmul(device, E, cNb) * E)) / t / trS)
    G = matmul(device, V.T, V)
    VS = matmul(device, Vinv, cSb)
    return (_cum(np.sum(VS * V.T, 1)) / trS, _leading(G * matmul(device, VS, Vinv.T)) / trS,
            _leading(G * matmul(device, Vinv, cNb, Vinv.T)) / t / trS, n0)


def curves(method, terms, knob, relative=None):
    """Distortion, tuning, gain, noise left, error removed and recovery at each knob value.
    <relative>: whether error removed is relative to the trial-average noise; None decides
    from these terms (their trial-average noise against NOISE_FLOOR)."""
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
        tuning = np.where(o > 0, 1 - np.maximum(c, 0) ** 2 / o, 1.0)
        if relative is None:
            relative = n0 > NOISE_FLOOR
        removed = 1 - (total + noise) / n0 if relative else -(total + noise)
    return {'distortion': total, 'tuning': tuning, 'gain': total - tuning, 'noise_left': noise,
            'error_removed': removed, 'recovery': 1 - (total + noise),
            'trial_average_recovery': np.full(np.shape(total), 1 - n0)}


def reliable(method, terms, budget, metric='total'):
    """Whether estimated terms can set the knob for a budget. Distortion and noise are
    non-negative, so an estimate that is negative by more than the budget can resolve
    (shrinkage: at all) says the estimate is too noisy to trust."""
    if terms is None:
        return False
    if method == 'shrinkage':
        p, q, n0 = terms[0], terms[1], terms[2]
        return bool(p > 0 and n0 >= 0 and (metric == 'total' or p - q * q > 0))
    lost = curves(method, terms, np.arange(len(terms[0])))['distortion' if metric == 'total' else 'tuning']
    return bool(terms[3] >= 0 and lost.min() >= -budget)


def blend_for_budget(terms, budget, metric='total'):
    """Shrinkage: among the blends a in [0, 1] whose estimated distortion is within the budget
    (all of them if budget is None), the one with the most estimated error removed."""
    hi = 1.0 if budget is None else _largest_blend(terms, budget, metric)
    p, n1, n2 = terms[0], terms[3], terms[4]
    if p + n2 > 0:                           # error(a) = n0 + 2 a n1 + a^2 (p + n2) has its minimum at -n1 / (p + n2)
        a = min(max(-n1 / (p + n2), 0.0), hi)
        return hi if a > hi - 1e-9 else float(a)
    return hi if 2 * hi * n1 + hi ** 2 * (p + n2) < 0 else 0.0


def _largest_blend(terms, budget, metric='total'):
    """The largest blend a in [0, 1] whose estimated distortion stays within the budget, in
    closed form. Total distortion is a^2 p. Tuning distortion is
    a^2 (p - q^2) / (1 - 2 a q + a^2 p) while <D(a) s, s> = 1 - a q is positive, and 1 beyond.
    """
    p, q = terms[0], terms[1]
    if metric == 'total':
        return 1.0 if p <= budget else float(np.sqrt(budget / p))
    if budget >= 1:
        return 1.0
    if p - q * q <= 0:                       # a pure rescaling of the signal ...
        return 1.0 if q < 1 else 0.0         # ... unless the full filter reverses its sign
    if budget <= 0:
        return 0.0
    denom = budget * q + np.sqrt(budget * (1 - budget) * (p - q * q))
    return 1.0 if denom <= budget else float(budget / denom)


def rank_for_budget(terms, budget, metric='total'):
    """Truncation: among the K whose estimated distortion is within the budget (all K if
    budget is None), the K with the most estimated error removed. None if no K qualifies."""
    cv = curves('truncation', terms, np.arange(len(terms[0])))
    removed = cv['error_removed'].copy()
    if budget is not None:
        removed[cv['distortion' if metric == 'total' else 'tuning'] > budget + 1e-9] = -np.inf
    K = int(np.argmax(removed))
    return K if np.isfinite(removed[K]) else None
