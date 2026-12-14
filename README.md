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

## Data Format

Both Python and MATLAB expect `(n_units, n_conditions, n_trials)` with `n_trials >= 2`.

**NaN handling**: PSN supports uneven trials across conditions. Missing trials can be
indicated with NaNs. Each condition must have at least one trial with valid data across
all units.

---

## Quick Start

### Python

```python
import numpy as np
from psn import psn, generate_data

# Synthetic train and test sets: (n_units, n_conditions, n_trials)
train_data, test_data, ground_truth = generate_data(
    nvox=50, ncond=200, ntrial=5, random_seed=42
)

results = psn(train_data)                          # the best of the four denoisers, 5% distortion
results = psn(train_data, 'shrinkage')             # shrinkage toward the Wiener filter, 5% distortion
results = psn(train_data, 'truncation')            # keep the top signal dimensions, 5% distortion
results = psn(train_data, distortion=0.02)         # a tighter budget: denoise less
results = psn(train_data, 'shrinkage', distortion=None)   # no budget: the full Wiener filter

denoised = results['denoiseddata']                 # (n_units, n_conditions)

# Apply the fitted denoiser to held-out test data
denoiser   = results['denoiser']                   # (n_units, n_units)
unit_means = results['unit_means'][:, None]
test_avg   = np.nanmean(test_data, axis=2)
denoised_test = denoiser.T @ (test_avg - unit_means) + unit_means
```

### MATLAB

```matlab
addpath('path/to/PSN/matlab')
data = randn(50, 100, 5);                          % [n_units x n_conditions x n_trials]

results = psn(data);                               % the best of the four denoisers, 5% distortion
results = psn(data, 'shrinkage');                  % shrinkage toward the Wiener filter, 5% distortion
results = psn(data, 'truncation');                 % keep the top signal dimensions, 5% distortion
results = psn(data, struct('distortion', 0.02));   % a tighter budget: denoise less
results = psn(data, struct('distortion', []));     % no budget: the full Wiener filter
```

> The MATLAB and Python implementations give the same numbers
> (`tests/test_matlab_equivalence.py`). Python-only conveniences: GPU acceleration
> (`device`), the scikit-learn `PSN` estimator, and keyword arguments.
> See [matlab/README.md](matlab/README.md) for MATLAB details.

---

## How it works

Every PSN denoiser is a basis with one weight per dimension. Two choices define it.

| | `basis='signal'` (signal-PC basis) | `basis='snr'` (SNR eigenbasis) |
|---|---|---|
| **`'truncation'`** (weights 1 or 0; knob = dimensions kept) | Signal-PC truncation *(default for truncation)* | SNR truncation: RCA-style truncation with GSN covariances |
| **`'shrinkage'`** (continuous weights; knob = blend with doing nothing) | Signal-PC shrinkage | SNR shrinkage: shrinkage toward the Wiener filter *(default for shrinkage)* |

The two axes are how the components are defined (the basis) and how they are weighted
(the method).

- The **signal-PC basis** is the eigenvectors of the estimated signal covariance, ordered
  by signal variance (orthonormal).
- The **SNR eigenbasis** is the generalized eigenvectors of the signal covariance against
  the covariance of the trial average: the directions ordered by signal-to-noise ratio.
  They are not orthogonal in general. Full SNR shrinkage is the Wiener filter.
- **Shrinkage** weights each dimension by signal / (signal + noise / n_trials) and blends
  the result with the identity, `D(a) = (1 - a) I + a D_full`.
- **Truncation** keeps the first K dimensions and drops the rest.

### The distortion budget

Denoising removes noise but also changes the signal. PSN measures the change as
**signal distortion**, `||(D - I) s||^2 / ||s||^2` for the signal `s`, and keeps its
estimate within a budget (`distortion`, 5% by default). Shrinkage uses the largest blend
within the budget. Truncation uses, among the K within the budget, the one with the lowest
estimated error, and raises an error if no K qualifies.

The distortion is estimated by cross-validation: PSN is fitted on all but one fold of
conditions, and on the held-out conditions products of *different* trials estimate signal
(the noise cancels) while products of the *same* trial estimate signal plus noise. This
costs one extra GSN fit per fold. `calibrate='analytic'` uses GSN's covariances instead,
which is free but optimistic when the covariances are noisy.

The budget limits an estimate, not the true distortion. In simulations with known signal
(`tests/test_psn.py`) the delivered distortion matches the request on average, with spread
between datasets. Three things to keep in mind:

- The estimate assumes noise that is independent across trials and conditions. Noise shared
  across conditions (for example run effects) is counted as signal.
- It describes filters fitted to all but one fold of conditions; the returned filter is
  fitted to all of them.
- The held-out estimate can come out negative, which is impossible for a distortion. PSN
  then uses the strongest setting only if the upper end of its held-out 95% interval is
  within the budget (clean data, where the distortion is too small to measure). Otherwise,
  and whenever no signal is detectable in the held-out conditions, it returns the trial
  average unchanged, with a warning, and `results['operating_point']['source']` is `'none'`.
- The budget is applied to the point estimate, not to its interval. When the 95% interval
  at the chosen setting is wider than the budget, PSN warns that the true distortion may
  exceed it.

`results['tradeoff']` holds the estimates along the whole knob. The diagnostic figure
(`wantfig`, drawn by default) has eight panels: GSN's signal and noise covariances, the
signal and noise variance in each basis dimension with the weight the denoiser applies,
the tradeoff (estimated error removed against estimated signal distortion, with the
chosen operating point marked), the trial-averaged data, the denoised data, what was
removed, and the denoiser. `plot_tradeoff(results)` draws the tradeoff panel alone.

#### The output is cross-fitted

By default `results['denoiseddata']` is cross-fitted: every condition is denoised by the
denoiser fitted to the other folds of conditions, with the chosen method and knob. A filter
fitted to a dataset partly fits that dataset's noise, so applied to the same conditions it
removes less error than estimated: a few points with several conditions per unit, and
far more when units outnumber conditions (in simulations with known signal, 44% estimated
against 28% delivered at 0.2 conditions per unit). The cross-fitted output delivers what
the estimates say (44% in the same simulations) and has better tuning and geometry.

- `results['denoiseddata_fullfit']` is the other output: every condition denoised by the one
  denoiser fitted to all the data (`results['denoiser']`, the one to apply to new data).
- `crossfit=False` makes it the default output; so does anything that skips
  cross-validation (`calibrate='analytic'`, data with NaNs). `results['output']` says which
  one `denoiseddata` is.

#### Folds

`calibrate_folds` sets how conditions are split:

| Value | Meaning |
|---|---|
| integer >= 2 | that many folds (condition i goes to fold i mod count); default 5 |
| number in (0, 0.5] | the proportion of conditions in each fold, e.g. `0.1` for ten folds |
| vector | one fold label per condition |

More folds mean each filter is fitted to more of the data, at the cost of one GSN fit per
fold. **Conditions that share noise must share a fold.** If conditions of one run or session
have correlated noise, pass the run or session of each condition as the vector. With folds
that split runs, the estimates read far too high (13 to 30 points in simulations with 30%
of the noise shared within runs) and the cross-fitted output loses its advantage.

#### Comparing the four denoisers

With `compare=True`, PSN also measures the tradeoff of all four standard denoisers
(truncation and shrinkage in the signal and SNR bases) on the same folds. The data are
still denoised with the method and basis you chose. `results['comparison']` then holds,
for each of the four, its curves and the setting it would use for the same budget, and
the tradeoff panel draws all four. The GSN fits are shared, so this costs about half as
much again as one method. It is on by default up to 500 units and off above.

When no method is named, PSN uses `'best'`: the one of the four with the most estimated
error removed at its own setting for the budget (`results['selection']` lists the four
estimates). Above 500 units, or with `compare=False`, there is nothing to choose from
and the default is SNR shrinkage. Name a method to pin it.

A denoiser is eligible only if PSN would run it: when cross-validation ran, a denoiser
whose held-out estimate cannot be verified has no setting and no reported gain, in
`selection`, in `comparison` and in the output alike. The method and its setting are
chosen with the same held-out scores that are then reported, so the reported score of the
winner could be optimistic. In simulations with known signal (396 datasets, 50 to 10,000
units) it was not: the winner's estimate was 0.5 points below the ground truth for new
conditions on average, and at most 8 points above it in a single dataset.

Every cross-validated estimate comes with a standard error (`crossval_se` in
`results['tradeoff']` and `results['operating_point']`), from a jackknife over blocks of
held-out conditions. The figure shows it as a 95% band along the curve and as bars at the
operating point. The jackknife is stratified by fold, so it measures the random error from
the sampling of held-out conditions and trials for the filters as fitted; it does not
include the estimate's small systematic offset or differences between folds.

With missing trials (NaNs), noise in the trial average is computed with the harmonic mean
of the number of valid trials per condition.

### Options

| Option | Values | Default |
|---|---|---|
| `basis` | `'signal'`, `'snr'`, or an orthonormal `(n_units, d)` matrix | `'snr'` for shrinkage, `'signal'` for truncation |
| `distortion` | budget as a fraction of signal variance; `None` / `[]` / `inf` for no budget | `0.05` |
| `distortion_metric` | `'total'`, or `'tuning'` (the part no positive overall rescaling removes) | `'total'` |
| `calibrate` | `'crossval'` or `'analytic'` | `'crossval'` |
| `calibrate_folds` | number of folds, proportion of conditions per fold, or one fold label per condition | `5` |
| `crossfit` | whether `denoiseddata` is the cross-fitted output | `True` |
| `compare` | also measure all four standard denoisers on the same folds | `True` up to 500 units |
| `blend` | shrinkage: set the blend in [0, 1] directly | none |
| `ndims` | truncation: set the number of dimensions directly | none |
| `gsn_result` | reuse GSN covariances from an earlier call (dict/struct or file) | none |
| `gsn_args` | options passed to GSN | none |
| `device` | Python only: `'cpu'` or `'cuda'` (`'mps'` is refused: Apple GPUs lack double precision). A CPU run with 5,000 or more units warns that a GPU is faster | `'cpu'` |
| `wantfig`, `figurepath`, `wantverbose` | figure and printing | `True`, none, `True` |

Data with NaNs (uneven trials) use `calibrate='analytic'` automatically.

### Upgrading from 0.2

Version 0.3 replaces the named modes and their options. Old calls raise an error that
names the new options.

| 0.2 | 0.3 |
|---|---|
| `psn(data, 'wiener')` | `psn(data, 'shrinkage', distortion=None)` |
| `psn(data, 'conservative')` (99% of signal variance) | `psn(data, 'truncation', distortion=0.01)` |
| `psn(data, 'aggressive')`, `'compare'`, `'standard'`, `alpha`, `criterion`, the difference basis, hybrid thresholds | removed |
| `allowable_thresholds=K` | `psn(data, 'truncation', ndims=K)` |
| `results['best_threshold']` | `results['knob']` |

---

## Image Denoising Example

`generate_data` can simulate noisy multi-trial measurements from an image.
PSN denoises the trial-averaged data, recovering the clean image:

```python
import numpy as np
from PIL import Image
from psn import psn, generate_data

img = np.array(Image.open('examples/sunset_clean.jpg')) / 255.0
H, W, C = img.shape
train_data, _, gt = generate_data(
    true_signal=img, ntrial=3, noise_multiplier=100.0, random_seed=42
)
# train_data shape: (400, 1200, 3) -> (n_units, n_conditions, n_trials)

results = psn(train_data, 'shrinkage', distortion=None)   # the full Wiener filter

clean    = np.clip(gt['signal'].T.reshape(H, W, C), 0, 1)
noisy    = np.clip(train_data[:, :, 0].reshape(H, W, C), 0, 1)
denoised = np.clip(results['denoiseddata'].reshape(H, W, C), 0, 1)
```

---

## More

#### Caching GSN across calls

```python
first = psn(data)
other = psn(data, 'truncation', gsn_result=first['gsn_result'])
```

The cache covers the fit to all the data; cross-validation still fits GSN on each fold.

#### Skipping cross-validation

`calibrate='analytic'` sets the knob from GSN's covariances with no extra fits:

```python
quick = psn(data, calibrate='analytic')
```

To repeat an earlier cross-validated run without paying for cross-validation again, pass its
knob back (`blend` for shrinkage, `ndims` for truncation) together with its GSN result. The
denoiser is identical to the first run's. The denoised data are the first run's
`denoiseddata_fullfit`, because cross-fitting needs the fold fits:

```python
first = psn(data)                                    # cross-validates once
knob = 'blend' if first['method'] == 'shrinkage' else 'ndims'
again = psn(data, first['method'], basis=first['opt_used']['basis'], **{knob: first['knob']},
            calibrate='analytic', compare=False,
            gsn_result=first['gsn_result'])          # no cross-validation, no GSN fit
```

The knob is a property of the dataset it was chosen on. Carried to other data it still
defines a denoiser, but the distortion there is no longer verified.

#### GPU acceleration (Python only)

```python
results = psn(train_data, device='cuda')
```

#### scikit-learn estimator (Python only)

```python
from psn import PSN
denoised = PSN().fit_transform(train_data)
```

See [SKLEARN_API.md](SKLEARN_API.md).

---

## Output Structure

`psn` returns a dictionary (Python) or struct (MATLAB):

```python
results['denoiseddata']      # (n_units, n_conditions) - the denoised trial average (cross-fitted by default)
results['denoiseddata_crossfit']  # each condition denoised by the filter fitted to the other folds
results['denoiseddata_fullfit']   # each condition denoised by the one filter fitted to all the data
results['output']            # 'crossfit' or 'fullfit': which of the two denoiseddata is
results['residuals']         # (n_units, n_conditions, n_trials) - data minus denoised
results['denoiser']          # (n_units, n_units) - applied as denoiser.T @ (x - means) + means
results['unit_means']        # (n_units,)
results['method']            # 'shrinkage' or 'truncation'
results['knob']              # the blend (shrinkage) or the dimensions kept (truncation)
results['fullbasis']         # (n_units, d) - basis vectors, ordered
results['fullbasis_dual']    # (d, n_units) - dual basis
results['weights']           # (d,) - weight per dimension (shrinkage: of the full filter, before blending)
results['signalvar']         # (d,) - signal variance per dimension
results['noisevar']          # (d,) - noise variance per dimension
results['tradeoff']          # distortion, tuning, gain, noise, error_removed along the knob
results['operating_point']   # the same quantities at the chosen knob, budget, metric, source
results['comparison']        # with compare: curves and setting for each of the four denoisers
results['gsn_result']        # GSN output (cSb, cNb, ...) for caching
```

---

## Citation

```
[Citation information will be added upon publication]
```

## License

MIT. See [LICENSE](LICENSE).

## Contributing

Feedback, bug reports, and contributions are welcome; please open an issue or pull request on GitHub.
