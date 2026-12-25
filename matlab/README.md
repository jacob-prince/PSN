# PSN MATLAB Implementation

MATLAB implementation of **Partitioning Signal and Noise (PSN)**, a method for
denoising multi-trial neural data. See the [main README](../README.md) for how the
method works and the table of options.

> The MATLAB and Python implementations give the same numbers
> (`tests/test_matlab_equivalence.py`). Python-only conveniences: GPU acceleration
> (`device`), the scikit-learn `PSN` estimator, and keyword arguments.

---

## Installation

Clone with submodules to include the GSN dependency:

```bash
git clone --recurse-submodules https://github.com/jacob-prince/PSN.git
```

If you've already cloned without submodules:
```bash
cd PSN && git submodule update --init --recursive
```

Verify by running the test suite:

```matlab
addpath('path/to/PSN/matlab/tests')
test_psn
```

---

## Quick Start

```matlab
addpath('path/to/PSN/matlab')
data = randn(50, 100, 5);                          % [n_units x n_conditions x n_trials]

results = psn(data);                               % SNR shrinkage, 5% distortion
results = psn(data, 'shrinkage');                  % shrinkage toward the Wiener filter, 5% distortion
results = psn(data, 'truncation');                 % keep the top signal dimensions, 5% distortion
results = psn(data, struct('distortion', 0.02));   % a tighter budget: denoise less
results = psn(data, 'wiener');                     % no budget: the blend toward the Wiener filter with the best estimated recovery
results = psn(data, struct('blend', 1));           % the full Wiener filter
results = psn(data, 'best');                       % best estimated recovery among the four denoisers (no budget)

denoised = results.denoiseddata;                   % [n_units x n_conditions]
```

## Options

Options go in a struct, `psn(data, method, opt)`:

```matlab
opt = struct();
opt.basis = 'snr';            % 'signal', 'snr', or an orthonormal matrix
opt.distortion = 0.05;                % budget; [] or Inf for none
opt.distortion_metric = 'total';      % or 'tuning'
opt.calibrate = 'crossval';           % or 'analytic'
opt.calibrate_folds = 20;             % number of folds; or a proportion per fold (e.g. 0.1); or one fold label per condition
opt.crossfit = true;                  % denoiseddata is cross-fitted (each condition denoised by the other folds' filter)
opt.compare = true;                   % also measure all four denoisers (default up to 500 units)
opt.wantfig = false;
results = psn(data, 'truncation', opt);   % SNR truncation (RCA-style)
```

`opt.blend` (shrinkage) and `opt.ndims` (truncation) set the knob directly.
`opt.gsn_result = results.gsn_result` reuses GSN's covariances from an earlier call.

To repeat a cross-validated run without cross-validating again, pass its knob back with
`opt.calibrate = 'analytic'`: `opt.blend = results.knob` (shrinkage) or `opt.ndims = results.knob`
(truncation), plus `opt.gsn_result = results.gsn_result`. The denoiser is identical; the denoised data
are the first run's `denoiseddata_fullfit`, because cross-fitting needs the fold fits.

Conditions that share noise (same run or session) must share a fold: pass the run or session of each
condition as `opt.calibrate_folds`. Otherwise the estimates are too optimistic.

#### NaN handling

```matlab
data = randn(10, 50, 5);
data(:, 1, 4:5) = NaN;   % condition 1 has only 3 trials
results = psn(data);     % the knob is then set from GSN's covariances (analytic)
```

Each condition must have at least one trial with valid data across all units.

---

## Output Structure

```matlab
results.denoiseddata       % [n_units x n_conditions] - the denoised trial average (cross-fitted by default)
results.denoiseddata_crossfit   % each condition denoised by the filter fitted to the other folds
results.denoiseddata_fullfit    % each condition denoised by the one filter fitted to all the data
results.output             % 'crossfit' or 'fullfit': which of the two denoiseddata is
results.residuals          % [n_units x n_conditions x n_trials] - data minus denoised
results.denoiser           % [n_units x n_units] - applied as denoiser' * (x - means) + means
results.unit_means         % [n_units x 1]
results.method, results.knob   % the method; the blend or the dimensions kept
results.fullbasis          % [n_units x d] - basis vectors, ordered
results.fullbasis_dual     % [d x n_units] - dual basis
results.weights            % [d x 1] - weight per dimension (shrinkage: of the full filter, before blending)
results.signalvar, results.noisevar   % [d x 1] - per dimension
results.tradeoff           % distortion, tuning, gain, noise, error_removed along the knob
results.operating_point    % the same at the chosen knob, with budget, metric, source
results.gsn_result         % GSN output struct (.cSb, .cNb, ...) for caching
```

By default `psn` draws a diagnostic figure in three rows (covariances, eigenspectra and
distributions; signal fraction per dimension, the tradeoff of recovery against signal
distortion, and the four standard denoisers; the denoiser, the data before and after, and
what was removed). `results.tradeoff` holds the estimates along the knob as fractions of
signal variance: `.distortion`, `.noise_left` and `.recovery` = 1 - (distortion + noise_left),
the R^2 of the denoised trial average with the signal. With `opt.compare`,
`results.comparison` holds the curves and the setting for each of the four denoisers, and
the tradeoff panel draws all four. `plot_tradeoff(results)` draws the tradeoff alone
(recovery against signal distortion).

---

## Troubleshooting

- **"performgsn not found"**: Run `git submodule update --init --recursive` to fetch
  the GSN dependency, then restart MATLAB.
- **Path issues**: `psn.m` adds its own `utilities/` and GSN to the path.

---

## See Also

- [Main README](../README.md) — overview, Python usage, options
- [scikit-learn API](../SKLEARN_API.md) — Python estimator docs
- [Examples](../examples/) — Python demos
