# PSN: Partitioning Signal and Noise

**PSN** denoises multi-trial neural data. It estimates the signal and noise covariances
of the units ([GSN](https://github.com/cvnlab/GSN)), builds a linear denoiser from them,
and sets its strength so that the estimated distortion of the signal stays within a budget.

> **Note:** PSN is under active development. The API and functionality are subject to change.

| Clean (ground truth) | Single noisy trial | PSN denoised |
|:---:|:---:|:---:|
| ![clean](examples/sunset_clean.jpg) | ![noisy](examples/sunset_noisy.jpg) | ![denoised](examples/sunset_denoised.jpg) |

---

## Installation

### Python

```bash
git clone https://github.com/jacob-prince/PSN.git
cd PSN
pip install -e .
```

### MATLAB

```bash
git clone --recurse-submodules https://github.com/jacob-prince/PSN.git
```

If you've already cloned without submodules:
```bash
cd PSN && git submodule update --init --recursive
```

---

## Quick start

Data are `(n_units, n_conditions, n_trials)` with at least 2 trials. Missing trials can be
NaN, as long as every condition has one trial that is valid for all units.

### Python

```python
from psn import psn

results  = psn(data)                               # default: SNR shrinkage, 5% distortion budget
denoised = results['denoiseddata']                 # (n_units, n_conditions)
```

**For the best estimated recovery**, ask for `'best'`:

```python
results = psn(data, 'best')
```

This applies no distortion budget and returns the denoiser and setting whose denoised output
is estimated to be closest to the signal (highest cross-validated R^2). It distorts the signal more than the
default does; `results['operating_point']['crossval']` reports the estimated `recovery` and
`distortion` of what you got.

Other common calls:

```python
psn(data, distortion=0.02)                         # a tighter budget: denoise less
psn(data, 'wiener')                                # no budget: the blend toward the Wiener filter with the best estimated recovery
psn(data, 'shrinkage', blend=1)                    # the full Wiener filter
psn(data, 'truncation')                            # keep the top signal dimensions, 5% budget
psn(data, 'truncation', basis='snr')               # RCA-style truncation with GSN covariances
```

Apply the fitted denoiser to new data (units x conditions):

```python
mu  = results['unit_means'][:, None]
new = results['denoiser'].T @ (new_avg - mu) + mu
```

### MATLAB

```matlab
addpath('path/to/PSN/matlab')
results = psn(data);                                    % default: SNR shrinkage, 5% distortion budget
results = psn(data, 'best');                            % best estimated recovery
results = psn(data, struct('distortion', 0.02));        % a tighter budget
```

Python and MATLAB give the same numbers (`tests/test_matlab_equivalence.py`). GPU support
(`device`), the scikit-learn `PSN` estimator and keyword arguments are Python only. See
[matlab/README.md](matlab/README.md).

---

## How it works

Every PSN denoiser is a basis with one weight per dimension.

| | `basis='signal'` | `basis='snr'` |
|---|---|---|
| **`'truncation'`** (weights 1 or 0; knob = dimensions kept) | Signal-PC truncation *(default for truncation)* | SNR truncation (RCA-style) |
| **`'shrinkage'`** (continuous weights; knob = blend with the identity) | Signal-PC shrinkage | SNR shrinkage, toward the Wiener filter *(default)* |

- The **signal basis** is the eigenvectors of the signal covariance, ordered by signal variance.
- The **SNR basis** is the generalized eigenvectors of the signal covariance against the
  covariance of the trial average, ordered by signal-to-noise ratio (not orthogonal in general).
- **Shrinkage** weights each dimension by signal / (signal + noise / n_trials) and blends the
  result with the identity. A blend of 1 in the SNR basis is the Wiener filter.
- **Truncation** keeps the first K dimensions.

### Distortion, noise left and recovery

PSN estimates three quantities for any denoiser, each as a fraction of signal variance:

- `distortion`: how much the denoiser changes the signal.
- `noise_left`: the noise that survives in the denoised trial average.
- `recovery` = 1 - (`distortion` + `noise_left`): the R^2 of the denoised trial average with
  the signal.

They are estimated by cross-validation over conditions. On held-out conditions, products of
different trials estimate signal, because independent noise cancels.
`results['tradeoff']` holds the estimates along the whole knob, and
`results['operating_point']` at the chosen setting, each with a jackknife standard error
(`crossval_se`).

The **budget** (`distortion`, 5% by default) caps the estimated distortion. Each method
uses the setting within it (blend or K) with the best estimated recovery. `distortion=None`
removes the cap.

Things to know:

- The budget limits an estimate. In simulations with known signal the delivered distortion
  matches the request on average, with spread between datasets. PSN warns when the 95%
  interval at the chosen setting is wider than the budget.
- The estimates assume noise that is independent across trials and conditions.
  **Conditions that share noise (a run, a session) must share a fold**: pass one fold label
  per condition as `calibrate_folds`. Otherwise shared noise counts as signal and the
  estimates read far too high.
- If no signal is detectable in the held-out conditions, PSN returns the trial average
  unchanged, with a warning (`results['operating_point']['source']` is `'none'`).
- `calibrate='analytic'` skips cross-validation and uses GSN's covariances. It is fast but
  optimistic when the covariances are noisy. Data with NaNs use it automatically.

### The output is cross-fitted

By default every condition in `results['denoiseddata']` is denoised by a filter fitted to the
other folds of conditions. A filter applied to the conditions it was fitted on partly fits
their noise and delivers less than estimated, most of all when units outnumber conditions.
`results['denoiseddata_fullfit']` is the output of the single filter fitted to all the data
(`results['denoiser']`, the one to apply to new data); `crossfit=False` makes it the default.

### Comparing the four denoisers

PSN also measures all four denoisers on the same folds (`compare`, on by default up to 500
units) and reports them in `results['comparison']`. The data are still denoised with the
method you chose, unless the method is `'best'`, which uses the one with the highest
estimated recovery at its own setting (`results['selection']`). `'best'` applies no budget
unless you pass `distortion`. On small
datasets the estimates are noisy, so `'best'` can favor a denoiser whose estimate happened
to come out high.

### Figures

The diagnostic figure (`wantfig`, on by default) has three rows:

1. GSN's signal and noise covariances, their eigenspectra, and the two distributions in the
   plane of the first two principal components.
2. The signal fraction and weight of each dimension, recovery against distortion for the four
   denoisers with the chosen setting marked, and their recovery and distortion at their own
   settings.
3. The denoiser, the trial-averaged data, the denoised data, and what was removed.

`plot_tradeoff(results)` draws recovery against distortion alone.

---

## Options

| Option | Values | Default |
|---|---|---|
| `method` | `'shrinkage'`, `'truncation'`, `'best'`, `'wiener'` (SNR shrinkage, no budget) | `'shrinkage'` |
| `basis` | `'signal'`, `'snr'`, or an orthonormal `(n_units, d)` matrix | `'snr'` for shrinkage, `'signal'` for truncation |
| `distortion` | budget as a fraction of signal variance; `None` / `[]` / `inf` for none | `0.05`; none for `'best'` |
| `distortion_metric` | `'total'`, or `'tuning'` (the part no positive overall rescaling removes) | `'total'` |
| `calibrate` | `'crossval'` or `'analytic'` | `'crossval'` |
| `calibrate_folds` | number of folds, proportion of conditions per fold in (0, 0.5], or one label per condition | `20` |
| `crossfit` | whether `denoiseddata` is the cross-fitted output | `True` |
| `compare` | also measure all four denoisers | `True` up to 500 units |
| `blend`, `ndims` | set the knob directly (shrinkage, truncation) | none |
| `gsn_result`, `gsn_args` | reuse GSN covariances from an earlier call; options passed to GSN | none |
| `device` | Python only: `'cpu'` or `'cuda'` | `'cpu'` |
| `wantfig`, `figurepath`, `wantverbose` | figure and printing | `True`, none, `True` |

Cross-validation costs one GSN fit per fold. To avoid repeating it, reuse an earlier result:

```python
first = psn(data)
other = psn(data, 'truncation', gsn_result=first['gsn_result'])   # reuses the fit to all the data
again = psn(data, 'shrinkage', blend=first['knob'], calibrate='analytic', compare=False,
            gsn_result=first['gsn_result'])                       # same denoiser, no refitting
```

The scikit-learn estimator is `from psn import PSN; PSN().fit_transform(data)`
(see [SKLEARN_API.md](SKLEARN_API.md)).

## Output

```python
results['denoiseddata']           # (n_units, n_conditions), cross-fitted by default
results['denoiseddata_fullfit']   # denoised by the one filter fitted to all the data
results['output']                 # 'crossfit' or 'fullfit': which one denoiseddata is
results['denoiser']               # (n_units, n_units); apply as denoiser.T @ (x - means) + means
results['unit_means']             # (n_units,)
results['method'], results['knob']   # method used; blend or dimensions kept
results['fullbasis'], results['fullbasis_dual']   # basis vectors and their dual
results['weights'], results['signalvar'], results['noisevar']   # per dimension
results['tradeoff']               # distortion, noise_left, recovery, ... along the knob
results['operating_point']        # the same at the chosen knob, with budget and source
results['comparison']             # curves and setting for each of the four denoisers
results['selection']              # with 'best': the estimate for each of the four
results['residuals']              # (n_units, n_conditions, n_trials), data minus denoised
results['gsn_result']             # GSN output, for reuse
```

## Upgrading from 0.2

Old calls raise an error that names the new options.

| 0.2 | 0.3 |
|---|---|
| `psn(data, 'wiener')` (the full filter) | `psn(data, 'shrinkage', blend=1)`; `'wiener'` now stops at the blend with the best estimated recovery |
| `psn(data, 'conservative')` | `psn(data, 'truncation', distortion=0.01)` |
| `allowable_thresholds=K` | `psn(data, 'truncation', ndims=K)` |
| `results['best_threshold']` | `results['knob']` |
| `'aggressive'`, `'compare'`, `'standard'`, `alpha`, `criterion`, the difference basis | removed |

## Image example

The images at the top come from `generate_data`, which simulates noisy trials from an image:

```python
img = np.array(Image.open('examples/sunset_clean.jpg')) / 255.0
data, _, gt = generate_data(true_signal=img, ntrial=3, noise_multiplier=100.0, random_seed=42)
denoised = psn(data, 'shrinkage', blend=1)['denoiseddata'].reshape(img.shape)
```

## Citation

```
[Citation information will be added upon publication]
```

## License

MIT. See [LICENSE](LICENSE).

## Contributing

Feedback, bug reports, and contributions are welcome; please open an issue or pull request on GitHub.
