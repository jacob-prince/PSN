"""Scikit-learn-style estimator for PSN (Partitioning Signal and Noise).

:class:`PSN` wraps :func:`psn` behind ``fit`` / ``transform`` / ``fit_transform``. It is
not a drop-in for scikit-learn's model selection: the data are ``[nunits, nconds,
ntrials]`` with units on axis 0, so the default splitters would partition units. To
cross-validate, fit on a subset of conditions and call ``transform`` on the rest.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .psn import psn


class PSN(BaseEstimator, TransformerMixin):
    """Scikit-learn estimator for PSN denoising.

    Parameters
    ----------
    method : {'shrinkage', 'truncation'}
        See :func:`psn`. Default: 'shrinkage'.
    basis, distortion, distortion_metric, calibrate, calibrate_folds, crossfit, compare, blend,
    ndims, gsn_result, gsn_args, device : optional
        Options of :func:`psn`; None uses its default. Because None means "default"
        here, request no distortion budget with ``distortion=float('inf')``.
    wantverbose : bool
        Print progress. Default: True.
    wantfig : bool
        Draw the diagnostic figure during ``fit``. Default: False.

    Attributes
    ----------
    results_ : dict
        Everything :func:`psn` returned for the training data.
    denoiser_, unit_means_, denoiseddata_ : ndarray
        Shortcuts into ``results_``. The denoiser is applied as ``denoiser_.T @ x``.
    """

    _PASSTHROUGH = ('basis', 'distortion', 'distortion_metric', 'calibrate', 'calibrate_folds',
                    'crossfit', 'compare', 'blend', 'ndims', 'gsn_result', 'gsn_args', 'device')

    def __init__(self, method='shrinkage', *, basis=None, distortion=None,
                 distortion_metric=None, calibrate=None, calibrate_folds=None, crossfit=None, compare=None,
                 blend=None, ndims=None, gsn_result=None, gsn_args=None, device=None,
                 wantverbose=True, wantfig=False):
        self.method = method
        self.basis = basis
        self.distortion = distortion
        self.distortion_metric = distortion_metric
        self.calibrate = calibrate
        self.calibrate_folds = calibrate_folds
        self.crossfit = crossfit
        self.compare = compare
        self.blend = blend
        self.ndims = ndims
        self.gsn_result = gsn_result
        self.gsn_args = gsn_args
        self.device = device
        self.wantverbose = wantverbose
        self.wantfig = wantfig

    def __sklearn_is_fitted__(self):
        return hasattr(self, 'denoiser_')

    def fit(self, X, y=None):
        """Learn the denoiser from ``X`` [nunits x nconds x ntrials]."""
        opt = {k: getattr(self, k) for k in self._PASSTHROUGH if getattr(self, k) is not None}
        self.results_ = psn(X, self.method, opt, wantverbose=self.wantverbose,
                            wantfig=self.wantfig)
        self.denoiser_ = self.results_['denoiser']
        self.unit_means_ = self.results_['unit_means']
        self.denoiseddata_ = self.results_['denoiseddata']
        return self

    def transform(self, X):
        """Apply the learned denoiser to ``X``: [nunits x nconds x ntrials] (trial-averaged
        first) or [nunits x nconds]."""
        if not self.__sklearn_is_fitted__():
            raise RuntimeError('PSN must be fitted before calling transform().')
        X = np.asarray(X)
        if X.ndim not in (2, 3):
            raise ValueError(f'Data must be 2D or 3D, got {X.ndim}D array.')
        if X.shape[0] != self.denoiser_.shape[0]:
            raise ValueError(f'Data has {X.shape[0]} units, but the model was fitted with '
                             f'{self.denoiser_.shape[0]} units.')
        avg = np.nanmean(X, axis=2) if X.ndim == 3 else X
        means = self.unit_means_[:, None]
        return self.denoiser_.T @ (avg - means) + means

    def fit_transform(self, X, y=None):
        """Fit, then return the denoised trial-averaged training data: cross-fitted by
        default (see psn), so it differs from ``fit(X).transform(X)``, which applies the
        one denoiser fitted to all of ``X``."""
        return self.fit(X).denoiseddata_

    def plot_tradeoff(self, **kwargs):
        """The tradeoff figure for the fitted data (see psn.plot_tradeoff)."""
        from .utilities.plotting.plot_tradeoff import plot_tradeoff
        return plot_tradeoff(self.results_, **kwargs)
