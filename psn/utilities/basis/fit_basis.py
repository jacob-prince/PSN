"""Basis, dual basis and shrinkage weights for a PSN denoiser."""

import numpy as np

from psn._device import from_device, is_cpu, matmul, resolve_device, to_device

from .eigh_descending_sym import eigh_descending_sym
from .normalize_orthonormalize_basis import normalize_orthonormalize_basis


NULL_TOL = 1e-8        # GSN floors the eigenvalues of its signal covariance at about 1e-10 of the largest


def _nnull(evals):
    """How many eigenvalues count as no signal: at most NULL_TOL of the largest."""
    return int(np.sum(evals <= NULL_TOL * max(float(np.max(evals)), 0.0)))


def _order_null(nnull, U, quad):
    """Rotate the last <nnull> columns of U (the dimensions without signal) so that they
    diagonalize quad(U0) = U0' A U0, ascending."""
    null = np.arange(U.shape[1] - nnull, U.shape[1])
    if null.size > 1:
        B = quad(U[:, null])
        _, R = np.linalg.eigh((B + B.T) / 2)
        U = U.copy()
        U[:, null] = U[:, null] @ R
    return U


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

    Dimensions without signal (as many as cSb has eigenvalues at most NULL_TOL of its largest;
    in the SNR basis, the ones with the lowest signal-to-noise ratio) have no order of
    their own, so they are given one: least noise first. In the signal basis that is their
    noise variance; in the SNR basis, where every such dimension has the same noise after
    whitening, it is the variance they carry in the units' own space.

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
            U = _order_null(_nnull(np.linalg.eigvalsh(cSb)), U, lambda U0: U0.T @ W @ U0)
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
            U = _order_null(_nnull(from_device(torch.linalg.eigvalsh(S))), U, lambda U0: from_device(
                to_device(U0, dev, dtype=torch.float64).T @ W @ to_device(U0, dev, dtype=torch.float64)))
            Ut = to_device(U, dev, dtype=torch.float64)
            V, Vinv = from_device(Wh @ Ut), from_device(Ut.T @ Wih)
            Dfull = from_device(torch.linalg.solve(W, S)).T
            del W, S, Q, Wh, Wih, Ut
    else:
        if isinstance(basis, str):
            ev, V = eigh_descending_sym(cSb, device=device)
            V = _order_null(_nnull(ev), V, lambda U0: matmul(device, U0.T, cNb, U0))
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
