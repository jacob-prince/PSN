"""Basis, dual basis and shrinkage weights for a PSN denoiser."""

import numpy as np

from psn._device import from_device, is_cpu, matmul, resolve_device, to_device

from .eigh_descending_sym import eigh_descending_sym
from .normalize_orthonormalize_basis import normalize_orthonormalize_basis


def fit_basis(cSb, cNb, t, basis='signal', device='cpu'):
    """Every PSN denoiser is D = V @ diag(weights) @ Vinv.

    <basis> is 'signal' (eigenvectors of the signal covariance cSb), 'snr'
    (generalized eigenvectors of cSb against cSb + cNb/t, the directions ordered by
    signal-to-noise ratio) or a [nunits x d] matrix with orthonormal columns.

    Returns V [nunits x d] (columns, ordered by signal variance), Vinv [d x nunits],
    w [d] (the full shrinkage weights, signal / (signal + noise/t) in each dimension),
    the signal and noise variance of each dimension, and the full shrinkage filter
    Dfull = V diag(w) Vinv [nunits x nunits].

    The SNR eigenbasis whitens with W = cSb + cNb/t plus a small ridge
    (1e-10 x its mean eigenvalue); its weights are the eigenvalues of the whitened
    signal covariance, so V diag(w) Vinv = cSb W^-1, the Wiener filter. Dfull is
    computed by a direct solve, which stays accurate when W is ill-conditioned (the
    basis vectors themselves are then poorly determined). If W is zero the signal
    basis is used.

    On a GPU <device> every eigendecomposition, matrix product and solve runs there.
    """
    lam = Dfull = None
    dev = resolve_device(device)
    if isinstance(basis, str) and basis == 'snr' and np.trace(cSb + cNb / t) > 0:
        n = cSb.shape[0]
        W = cSb + cNb / t
        ridge = 1e-10 * np.trace(W) / n
        W = (W + W.T) / 2 + ridge * np.eye(n)
        if is_cpu(dev):
            e, Q = np.linalg.eigh(W)
            e = np.maximum(e, ridge)
            Wh = (Q * np.sqrt(e)) @ Q.T
            Wih = (Q / np.sqrt(e)) @ Q.T
            lam, U = eigh_descending_sym(Wih @ cSb @ Wih, do_symmetrize=True, device=device)
            V, Vinv = Wh @ U, U.T @ Wih
            Dfull = np.linalg.solve(W, cSb).T
        else:
            import torch
            W, S = to_device(W, dev, dtype=torch.float64), to_device(cSb, dev, dtype=torch.float64)
            e, Q = torch.linalg.eigh(W)
            e = torch.clamp(e, min=ridge)
            Wh = (Q * torch.sqrt(e)) @ Q.T
            Wih = (Q / torch.sqrt(e)) @ Q.T
            lam, U = eigh_descending_sym(from_device(Wih @ S @ Wih), do_symmetrize=True,
                                         device=device)
            Ut = to_device(U, dev, dtype=torch.float64)
            V, Vinv = from_device(Wh @ Ut), from_device(Ut.T @ Wih)
            Dfull = from_device(torch.linalg.solve(W, S)).T
            del W, S, Q, Wh, Wih, Ut
    else:
        if isinstance(basis, str):
            _, V = eigh_descending_sym(cSb, device=device)
        else:
            V = normalize_orthonormalize_basis(np.asarray(basis, dtype=float))
        Vinv = V.T
    s = np.sum(matmul(device, Vinv, cSb) * Vinv, 1)
    n = np.sum(matmul(device, Vinv, cNb) * Vinv, 1)
    if not isinstance(basis, str):
        order = np.argsort(-s, kind='stable')
        V, Vinv, s, n = V[:, order], Vinv[order], s[order], n[order]
    if lam is not None:
        return V, Vinv, np.clip(lam, 0, 1), s, n, Dfull
    sp = np.maximum(s, 0)
    den = sp + n / t
    w = np.divide(sp, den, out=np.zeros_like(sp), where=den > 0)
    return V, Vinv, w, s, n, matmul(device, V * w, Vinv)
