# PSN scikit-learn API (Python)

`PSN` wraps the functional `psn()` behind `fit` / `transform` / `fit_transform`, with
`get_params` / `set_params` / `clone`, so it can be a step in a `Pipeline`.

## Quick start

```python
from psn import PSN

model = PSN(wantverbose=False)                 # shrinkage toward the Wiener filter, 5% distortion
denoised = model.fit_transform(train)          # train: [nunits x nconds x ntrials] -> [nunits x nconds]
denoised_test = model.transform(test)          # apply the learned denoiser to held-out data
```

`fit_transform` returns the cross-fitted output (each training condition denoised by the
filter fitted to the other folds; see `psn`). `fit(X).transform(X)` applies the one denoiser
fitted to all of `X`, so the two differ. Pass `crossfit=False` to make them the same.

## Parameters

`PSN(method='shrinkage', *, basis, distortion, distortion_metric, calibrate,
calibrate_folds, crossfit, compare, blend, ndims, gsn_result, gsn_args, device, wantverbose=True,
wantfig=False)`

The options are those of `psn()` (see the [README](README.md)); `None` means "use the
default". Because `None` means default here, ask for no distortion budget with
`distortion=float('inf')`.

```python
PSN('truncation', distortion=0.02)                    # signal-basis truncation, 2% budget
PSN('truncation', basis='snr')                        # SNR truncation (RCA-style)
PSN(distortion=float('inf'))                          # the full Wiener filter
```

## Fitted attributes

- `results_`: everything `psn()` returned for the training data (tradeoff curves,
  operating point, basis, GSN covariances, ...).
- `denoiser_`, `unit_means_`, `denoiseddata_`: shortcuts. The denoiser is applied as
  `denoiser_.T @ (x - means) + means`.

`model.plot_tradeoff()` draws the tradeoff figure for the fitted data.

## Cross-validation and model selection

`PSN` is not wired for `GridSearchCV` / `cross_val_score`: the data are
`[nunits, nconds, ntrials]` with units on axis 0, so scikit-learn's splitters would
partition units, and PSN has no `score`. To evaluate on held-out data, split the
conditions yourself:

```python
model = PSN(wantverbose=False).fit(data[:, train_conditions, :])
held_out = model.transform(data[:, test_conditions, :])
```
