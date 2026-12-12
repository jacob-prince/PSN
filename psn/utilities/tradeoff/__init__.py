"""Signal distortion and noise along a denoiser's knob."""

from .tradeoff import analytic_terms, crossval_terms, curves, knob_for_budget, make_folds

__all__ = ['analytic_terms', 'crossval_terms', 'curves', 'knob_for_budget', 'make_folds']
