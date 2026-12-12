"""Basis, dual basis and shrinkage weights for a PSN denoiser."""

import numpy as np

from .eigh_descending_sym import eigh_descending_sym
from .normalize_orthonormalize_basis import normalize_orthonormalize_basis


def fit_basis(cSb, cNb, t, basis='signal', device='cpu'):
    """Every PSN denoiser is D = V @ diag(weights) @ Vinv.

    <basis> is 'signal' (eigenvectors of the signal covariance cSb), 'generalized'
    (generalized eigenvectors of cSb against cSb + cNb/t, the directions ordered by
    signal-to-noise ratio) or a [nunits x d] matrix with orthonormal columns.

    Returns V [nunits x d] (columns, ordered by signal variance), Vinv [d x nunits],
    w [d] (the full shrinkage weights, signal / (signal + noise/t) in each dimension),
    and the signal and noise variance of each dimension.
    """
    if isinstance(basis, str) and basis == 'generalized':
        n = cSb.shape[0]
        W = cSb + cNb / t
        W = W + (1e-10 * np.trace(W) / n) * np.eye(n)
        e, Q = np.linalg.eigh((W + W.T) / 2)
        Wh = (Q * np.sqrt(e)) @ Q.T
        Wih = (Q / np.sqrt(e)) @ Q.T
        _, U = eigh_descending_sym(Wih @ cSb @ Wih, do_symmetrize=True, device=device)
        V, Vinv = Wh @ U, U.T @ Wih
    else:
        if isinstance(basis, str):
            _, V = eigh_descending_sym(cSb, device=device)
        else:
            V = normalize_orthonormalize_basis(np.asarray(basis, dtype=float))
        Vinv = V.T
    s = np.sum((Vinv @ cSb) * Vinv, 1)
    n = np.sum((Vinv @ cNb) * Vinv, 1)
    if not isinstance(basis, str):
        order = np.argsort(-s, kind='stable')
        V, Vinv, s, n = V[:, order], Vinv[order], s[order], n[order]
    sp = np.maximum(s, 0)
    den = sp + n / t
    w = np.divide(sp, den, out=np.zeros_like(sp), where=den > 0)
    return V, Vinv, w, s, n
