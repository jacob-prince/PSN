"""PSN (Partitioning Signal and Noise): denoise trial-averaged neural responses."""

import time
import warnings

import numpy as np

from ._device import matmul, report_device_status, select_pipeline_device
from .utilities.basis.fit_basis import fit_basis
from .utilities.input.load_gsn_result import load_gsn_result
from .utilities.input.parse_inputs import parse_inputs
from .utilities.input.validate_data import validate_data
from .utilities.tradeoff import (
    analytic_terms,
    blend_for_budget,
    crossfit,
    crossval_terms,
    curves,
    make_folds,
    rank_for_budget,
    reliable,
    standard_errors,
)
from .utils import perform_gsn

LARGE_NUNITS = 5000   # at or above this many units, a CPU run warns that a GPU is faster
COMPARE_NUNITS = 500  # up to this many units, all four standard denoisers are measured by default
FOUR = [(b, m) for b in ('signal', 'snr') for m in ('truncation', 'shrinkage')]
_NAMES = {'signal_truncation': 'Signal-PC truncation', 'signal_shrinkage': 'Signal-PC shrinkage',
          'snr_truncation': 'SNR truncation', 'snr_shrinkage': 'SNR shrinkage'}


def psn(*args, **kwargs):
    """PSN  Denoise neural data using PSN (Partitioning Signal and Noise).

    -------------------------------------------------------------------------
    Algorithm:
    -------------------------------------------------------------------------

    PSN estimates the signal and noise covariances of the units with GSN, builds a
    units x units denoiser D from them, and applies it to the trial-averaged data:

        D @ (trial average - unit means) + unit means

    By default the returned data are cross-fitted: each condition is denoised by the denoiser
    fitted to the other folds of conditions (same method and knob), so that no condition is
    denoised by a filter that saw its own noise. The returned 'denoiser' is the one fitted
    to all the data, for use on new data.

    Every denoiser is a basis with one weight per dimension, D = V @ diag(weights) @ Vinv.
    Two choices define it:

      <method>  'shrinkage'  -> continuous weights, signal / (signal + noise/ntrials) in
                                each dimension, blended with doing nothing:
                                D(a) = (1 - a) I + a D_full. The knob is the blend a.
                'truncation' -> weights of 1 for the first K dimensions and 0 for the
                                rest. The knob is K.

      <basis>   'signal' -> the signal-PC basis: eigenvectors of the signal covariance,
                            ordered by signal variance (orthonormal).
                'snr'    -> the SNR eigenbasis: generalized eigenvectors of the signal
                            covariance against the covariance of the trial average,
                            i.e. the directions ordered by signal-to-noise ratio (not
                            orthogonal in general).

                             'signal'                    'snr'
        'truncation'   signal-PC truncation         SNR truncation (RCA-style
                       (default for truncation)     truncation with GSN covariances)
        'shrinkage'    signal-PC shrinkage          SNR shrinkage: shrinkage toward the
                                                    Wiener filter, which is its full
                                                    setting (default for shrinkage)

    Denoising removes noise but also distorts the signal. PSN sets the knob so that the
    estimated signal distortion stays within a budget (<distortion>, 5% by default).
    Each method uses, among the settings within the budget (blends for shrinkage, K for
    truncation), the one with the lowest estimated error. Signal distortion is
    ||(D - I) s||^2 / ||s||^2 for the signal s; it is estimated on held-out conditions
    from products of different trials, in which the noise cancels (<calibrate>).

    The budget limits an estimate, not the true distortion. The estimate is for filters
    fitted to all but one fold of conditions, while the returned filter is fitted to all
    of them, and it assumes noise that is independent across trials and conditions.

    If the held-out estimate is impossible (negative), it cannot set the knob. PSN then
    checks the strongest setting (the full filter, or the K with the lowest estimated
    error) against the held-out data alone: it is used only if the upper end of the 95%
    interval of its distortion is within the budget. This is the case of clean data,
    where the distortion is too small to measure. Otherwise, and whenever no signal is
    detectable in the held-out conditions, PSN returns the trial average unchanged, with
    a warning. PSN also warns when the 95% interval of the chosen setting's distortion is
    wider than the budget itself.

    -------------------------------------------------------------------------
    Usage:
    -------------------------------------------------------------------------

    results = psn(data)                      SNR shrinkage, 5% distortion
    results = psn(data, 'shrinkage')         shrinkage toward the Wiener filter, 5% distortion
    results = psn(data, 'truncation')        truncation in the signal basis, 5% distortion
    results = psn(data, method, opt)         options as a dict ...
    results = psn(data, method, distortion=0.02, basis='signal')     ... or as keywords

    -------------------------------------------------------------------------
    Inputs:
    -------------------------------------------------------------------------

    <data> - [nunits x nconds x ntrials]. Measured responses. Requires ntrials >= 2.
      Missing trials can be NaN (data[:, i, j] = NaN); each condition needs at least one
      trial valid across all units. With NaNs the knob is set from GSN's covariances
      (calibrate='analytic'), and the denoised output contains no NaNs.

    <method> (optional) - 'shrinkage', 'truncation', 'best' or 'wiener'. 'wiener' is shrinkage
      in the SNR basis with no distortion budget unless <distortion> is given: the blend
      toward the Wiener filter with the lowest estimated error. 'best' measures the four
      standard denoisers (see <compare>) and uses the one with the most estimated error
      removed at its own setting, with no distortion budget unless <distortion> is given;
      results['selection'] has the four estimates. Default: 'shrinkage' (in the SNR basis); with <compare> the other three
      standard denoisers are still measured and reported.

    <opt> (optional) - dict of options; each can also be given as a keyword argument.

      <basis> - 'signal', 'snr', or a [nunits x d] matrix with orthonormal
        columns. Default: 'snr' for shrinkage, 'signal' for truncation.
        A matrix is treated as fixed: if it was computed from the same data (e.g. its
        principal components), the cross-validated estimates are optimistic.

      <distortion> - the signal distortion budget, as a fraction of signal variance.
        None (or inf) means no budget: the blend or the K with the lowest estimated error
        (blend=1 gives the full shrinkage filter). Truncation raises an error if no K is within the budget (possible
        with a custom basis that does not span the units). Default: 0.05.

      <distortion_metric> - what the budget limits:
          'total'  -> ||(D - I) s||^2 / ||s||^2, every change to the signal.
          'tuning' -> the part that no positive overall rescaling of the denoised data
                      removes. Read it together with the gain part (total - tuning): a
                      filter that only scales the data down has none.
        Default: 'total'.

      <calibrate> - how distortion and noise are estimated along the knob:
          'crossval' -> fit on all but one fold of conditions and measure on the held-out
                        fold. Costs one extra GSN fit per fold.
          'analytic' -> GSN's covariances plugged into the formulas. Free, but optimistic
                        when the covariances are noisy.
        Default: 'crossval'.

      <calibrate_folds> - how conditions are split into folds:
          an integer >= 2      -> that many folds (condition i goes to fold i mod count)
          a number in (0, 0.5] -> the proportion of conditions in each fold
                                  (round(1 / proportion) folds, assigned the same way)
          a vector             -> one fold label per condition. Use this when conditions
                                  share noise (same run or session): give them the same
                                  label, otherwise the estimates are too optimistic.
        Default: 20.

      <crossfit> - whether 'denoiseddata' is the cross-fitted output (see 'denoiseddata'
        below). Default: True.

      <compare> - whether to also measure the tradeoff of all four standard denoisers
        (truncation and shrinkage in the signal and SNR bases) on the same folds, for
        results['comparison'] and the figure. The data are still denoised with <method>
        and <basis> only. The GSN fits are shared, so this costs about half as much again
        as one method. Default: True up to 500 units, False above.

      <blend> - shrinkage only: set the blend a in [0, 1] directly (ignores <distortion>).

      <ndims> - truncation only: set the number of dimensions K directly.

      <gsn_result> - dict with 'cSb' and 'cNb' (e.g. results['gsn_result'] of an earlier
        call on the same data), or a path to an .npz file with them. Skips GSN for the
        fit to all the data.

      <gsn_args> - dict of options passed to GSN (perform_gsn).

      <device> - 'cpu' (default) or 'cuda'.

      <wantfig> - whether to draw the diagnostic figure (covariances, variance per
        dimension, tradeoff, data before and after, denoiser). Default: True.
      <figurepath> - where to save the figure. Default: None (not saved).
      <wantverbose> - whether to print progress. Default: True.

    -------------------------------------------------------------------------
    Returns:
    -------------------------------------------------------------------------

    <results> - dict with:

      'denoiseddata' - [nunits x nconds]. The denoised trial average: PSN's signal estimate.
                       It is 'denoiseddata_crossfit' when that exists and <crossfit> is True,
                       and 'denoiseddata_fullfit' otherwise; 'output' says which ('crossfit'
                       or 'fullfit').
      'denoiseddata_crossfit' - [nunits x nconds], or None without cross-validation. Every
                       condition is denoised by the filter fitted to the other folds of
                       conditions, with the chosen method and knob. The cross-validated
                       estimates (error removed, distortion) describe this output.
      'denoiseddata_fullfit' - [nunits x nconds]. Every condition is denoised by the returned
                       'denoiser', which was fitted to all conditions including this one.
                       Less noise is removed than estimated, markedly so when conditions
                       are few relative to units.
      'residuals'    - [nunits x nconds x ntrials]. data minus denoiseddata.
      'unit_means'   - [nunits]. Removed before denoising and added back afterwards.
      'denoiser'     - [nunits x nunits]. Applied as denoiser.T @ (x - means) + means.
      'method', 'knob' - the method, and the blend a (shrinkage) or K (truncation) used.
      'fullbasis'    - [nunits x d]. Basis vectors V (columns), ordered.
      'fullbasis_dual' - [d x nunits]. Vinv; coordinates of x are Vinv @ x.
      'weights'      - [d]. Weight of each dimension. Truncation: 1 for kept dimensions,
                       0 otherwise, and D = V diag(weights) Vinv. Shrinkage: the weights of
                       the full filter, and D = (1 - knob) I + knob V diag(weights) Vinv.
      'signalvar', 'noisevar' - [d]. Signal and noise variance of each dimension (GSN).
      'signalsubspace', 'dimreduce' - truncation only: the K retained basis vectors, and
                       the [K x nconds] coordinates of the trial average in them.
      'tradeoff'     - dict: 'knob' (grid from doing nothing to the strongest denoising),
                       and 'crossval' and 'analytic', each None or a dict of arrays along
                       the grid, as fractions of signal variance: 'distortion' (total),
                       'tuning', 'gain', 'noise_left' (noise left in the denoised trial
                       average), 'error_removed' (1 - (distortion + noise_left) / noise in
                       the trial average), 'recovery' (1 - (distortion + noise_left), the R^2 of
                       the denoised trial average with the signal) and 'trial_average_recovery'
                       (the recovery of the trial average). 'crossval_se' has the standard error of each
                       cross-validated curve: a jackknife over blocks of held-out
                       conditions (4 per fold). It reflects the sampling of held-out
                       conditions and trials for the filters as fitted.
      'operating_point' - dict: 'knob', 'budget', 'metric', 'source' (which estimate set
                       the knob: 'crossval', 'analytic', or 'none' when the trial average
                       was returned because no estimate could be trusted) and 'crossval'
                       / 'analytic' with the same quantities at the chosen knob, and
                       'crossval_se' with their standard errors.
      'selection'    - None, or (method 'best') the estimated error removed of each of the
                       four denoisers at its own setting (None if it has no setting).
      'comparison'   - None, or (with <compare>) a dict with keys 'signal_truncation',
                       'signal_shrinkage', 'snr_truncation' and 'snr_shrinkage'. Each has
                       'knob', 'crossval', 'analytic' and 'crossval_se' as in 'tradeoff',
                       and 'operating_point': the knob that method would use for the same
                       budget ('knob', None if its estimate cannot set one) with
                       'crossval', 'analytic' and 'crossval_se' there.
      'gsn_result'   - GSN's output ('cSb', 'cNb', ...).
      'opt_used', 'runtime'
    """
    t_start = time.time()
    data, method, opt = parse_inputs(*args, **kwargs)
    nunits, nconds, ntrials, t, has_nans = validate_data(data)
    data = np.asarray(data, dtype=np.float64)          # one precision throughout (float32 inputs, GPU)
    opt['device'] = select_pipeline_device(opt['device'])
    if opt['device'] == 'mps':                         # PSN computes in float64, which MPS lacks
        raise ValueError("PSN: device='mps' is not supported (PSN needs double precision, which "
                         "Apple GPUs do not provide). Use device='cpu' or 'cuda'.")
    report_device_status(opt)
    if opt['device'] == 'cpu' and nunits >= LARGE_NUNITS:
        warnings.warn(f"PSN: {nunits} units on the CPU will be slow (the cost grows with the cube of "
                      f"the number of units). Pass device='cuda' to run on a GPU.")

    def log(msg):
        if opt['wantverbose']:
            print(f'[PSN] {msg}')

    compare = nunits <= COMPARE_NUNITS if opt['compare'] is None else bool(opt['compare'])
    auto = method == 'best' and compare
    if method == 'best' and not compare:       # nothing to choose from without the comparison
        method, opt['basis'] = 'shrinkage', 'snr'
    log(f'{nunits} units x {nconds} conditions x {ntrials} trials; ' + (
        'best of four denoisers' if auto else
        f"{method}, basis={opt['basis'] if isinstance(opt['basis'], str) else 'custom'}"))

    trial_avg = np.nanmean(data, axis=2) if has_nans else np.mean(data, axis=2)
    unit_means = np.mean(trial_avg, axis=1)

    gsn_opt = {'wantverbose': False, 'wantshrinkage': True, 'device': opt['device'],
               **(opt['gsn_args'] or {})}
    if opt['gsn_result'] is not None:
        gsn_result = load_gsn_result(opt['gsn_result'], nunits)
    else:
        gsn_result = perform_gsn(data, gsn_opt)
    cSb, cNb = gsn_result['cSb'], gsn_result['cNb']

    # The denoisers to measure: the chosen one, and with <compare> the standard four
    chosen = opt['basis'] if isinstance(opt['basis'], str) else 'custom'
    specs = [] if auto else [(method, chosen)]
    if compare:
        specs += [(m, b) for b, m in FOUR if (m, b) not in specs]
    bases = {key: (opt['basis'] if key == chosen else key) for _, key in specs}
    full = {key: fit_basis(cSb, cNb, t, basis, opt['device']) for key, basis in bases.items()}
    analytic = [analytic_terms(m, cSb, cNb, t, full[b][0], full[b][1], full[b][5], opt['device'])
                for m, b in specs]

    # Distortion and noise along the knob, on held-out conditions
    cv = [(None, [], None)] * len(specs)
    ran = False
    if opt['calibrate'] == 'crossval':
        labels = make_folds(nconds, opt['calibrate_folds'])
        if has_nans:
            warnings.warn("PSN: calibrate='crossval' does not support NaNs; using 'analytic'")
        elif len(np.unique(labels)) < 2 or min(np.sum(labels != f) for f in np.unique(labels)) < 2:
            warnings.warn("PSN: too few conditions for calibrate='crossval'; using 'analytic'")
        else:
            log(f'cross-validating over {len(np.unique(labels))} folds of conditions')

            def fit(train):
                g = perform_gsn(train, gsn_opt)
                out = {}
                for key, basis in bases.items():
                    fb = fit_basis(g['cSb'], g['cNb'], t, basis, opt['device'])
                    out[key] = (fb[0], fb[1], fb[5])
                return out

            cv = crossval_terms(data, specs, fit, labels, opt['device'])
            ran = True
    budget = opt['distortion']
    if budget is not None and not np.isfinite(budget):
        budget = None
    metric = opt['distortion_metric']

    # Method 'best': the denoiser with the most estimated error removed at its own setting
    selection = None
    if auto:
        selection = {}
        for i, (m, b) in enumerate(specs):
            tm = cv[i][0] if ran else analytic[i]
            kn = _eligible_knob(m, cv[i][0], cv[i][1], analytic[i], ran, budget, metric)
            selection[f'{b}_{m}'] = None if kn is None else _at(m, tm, kn)['error_removed']
        valid = [k for k, v in selection.items() if v is not None and np.isfinite(v)]
        best = max(valid, key=lambda k: selection[k]) if valid else 'snr_shrinkage'
        chosen, method = best.split('_')
        opt['basis'] = chosen
        log(f"best of four: {_NAMES[best]}" + (
            '' if valid else ' (no estimate could choose; the default)'))
    this = specs.index((method, chosen))
    V, Vinv, w, signalvar, noisevar, Dfull = full[chosen]
    ndims = V.shape[1]
    grid = np.arange(101) / 100 if method == 'shrinkage' else np.arange(ndims, -1, -1)
    terms = {'analytic': analytic[this], 'crossval': cv[this][0]}
    loo = cv[this][1]
    unverified = ran and terms['crossval'] is None    # no signal found in held-out conditions

    # The knob
    direct = opt['blend'] if method == 'shrinkage' else opt['ndims']
    key = 'distortion' if metric == 'total' else 'tuning'
    source = 'crossval' if terms['crossval'] is not None else 'analytic'
    strongest = None       # set when the held-out interval alone verifies the strongest setting
    if direct is None and budget is not None:
        if unverified:
            warnings.warn('PSN: no signal detectable in held-out conditions, so the budget cannot '
                          'be verified; returning the trial average. Set blend / ndims to '
                          'denoise anyway.')
            source = 'none'
        elif source == 'crossval' and not reliable(method, terms['crossval'], budget, metric):
            # A negative estimate cannot set the knob. Clean data can still be verified: the
            # strongest setting is used if the upper end of its 95% interval is within budget.
            ks = 1.0 if method == 'shrinkage' else rank_for_budget(terms['crossval'], None, metric)
            se = standard_errors(method, loo, [ks], terms['crossval'])
            upper = None if se is None else (curves(method, terms['crossval'], [ks])[key][0]
                                             + 1.96 * se[key][0])
            if upper is not None and upper <= budget:
                strongest = ks
            else:
                warnings.warn('PSN: the cross-validated distortion estimate is unreliable '
                              '(negative: too little data or signal) and the budget cannot be '
                              'verified; returning the trial average. Set blend / ndims to '
                              'denoise anyway.')
                source = 'none'
    use = terms.get(source)
    if method == 'shrinkage':
        if opt['blend'] is not None:
            knob = float(opt['blend'])
        elif source == 'none':
            knob = 0.0
        elif strongest is not None or use is None:
            knob = 1.0
        else:
            knob = blend_for_budget(use, budget, metric)
        weights = w
        D = (1 - knob) * np.eye(nunits) + knob * Dfull
    else:
        if opt['ndims'] is not None:
            knob = int(opt['ndims'])
            if knob > ndims:
                raise ValueError(f'ndims={knob} exceeds the {ndims} basis dimensions')
        elif source == 'none':
            if ndims < nunits:
                raise ValueError('PSN: the cross-validated distortion estimate is unreliable and '
                                 'this basis does not span the units, so the trial average cannot '
                                 'be returned. Set ndims directly.')
            knob = ndims
        elif strongest is not None:
            knob = int(strongest)
        elif use is None:
            knob = 0
        else:
            knob = rank_for_budget(use, budget, metric)
            if knob is None:
                raise ValueError(
                    f'PSN: no number of dimensions keeps the estimated {metric} distortion '
                    f'within the budget of {budget:g} (the basis has {ndims} dimensions for '
                    f'{nunits} units). Raise the distortion budget, set ndims, or use a basis '
                    f'that spans the units.')
        weights = (np.arange(ndims) < knob).astype(float)
        D = matmul(opt['device'], V[:, :knob], Vinv[:knob])

    centered = trial_avg - unit_means[:, None]
    fullfit = matmul(opt['device'], D, centered) + unit_means[:, None]
    crossfitted = None if cv[this][2] is None else crossfit(method, cv[this][2], knob, trial_avg)
    use_crossfit = opt['crossfit'] and crossfitted is not None
    denoiseddata = crossfitted if use_crossfit else fullfit

    def at(tm, k):
        return _at(method, tm, k)

    se_at = standard_errors(method, loo, [knob], terms['crossval'])
    if se_at is not None:
        se_at = {key: float(val[0]) for key, val in se_at.items()}

    results = {
        'denoiseddata': denoiseddata,
        'denoiseddata_crossfit': crossfitted,
        'denoiseddata_fullfit': fullfit,
        'output': 'crossfit' if use_crossfit else 'fullfit',
        'residuals': data - denoiseddata[:, :, None],
        'unit_means': unit_means,
        'denoiser': D.T,
        'method': method,
        'knob': knob,
        'fullbasis': V,
        'fullbasis_dual': Vinv,
        'weights': weights,
        'signalvar': signalvar,
        'noisevar': noisevar,
        'tradeoff': {'knob': grid, **{k: None if v is None else curves(method, v, grid)
                                      for k, v in terms.items()},
                     'crossval_se': standard_errors(method, loo, grid, terms['crossval'])},
        'operating_point': {'knob': knob, 'budget': budget, 'metric': metric,
                            'source': source, 'crossval': at(terms['crossval'], knob),
                            'analytic': at(terms['analytic'], knob), 'crossval_se': se_at},
        'comparison': None,
        'selection': selection,
        'gsn_result': gsn_result,
        'opt_used': opt,
    }
    if compare:
        results['comparison'] = {}
        for b, m in FOUR:
            if (m, b) == (method, chosen):
                entry = {**results['tradeoff'],
                         'operating_point': {k: (None if source == 'none' else results['operating_point'][k])
                                             for k in ('knob', 'crossval', 'analytic', 'crossval_se')}}
            else:
                tm_cv, loo_c = cv[specs.index((m, b))][:2]
                tm_an = analytic[specs.index((m, b))]
                gr = (np.arange(101) / 100 if m == 'shrinkage'
                      else np.arange(full[b][0].shape[1], -1, -1))
                kc = _eligible_knob(m, tm_cv, loo_c, tm_an, ran, budget, metric)
                se_c = None if kc is None else standard_errors(m, loo_c, [kc], tm_cv)
                entry = {'knob': gr,
                         'crossval': None if tm_cv is None else curves(m, tm_cv, gr),
                         'analytic': None if tm_an is None else curves(m, tm_an, gr),
                         'crossval_se': standard_errors(m, loo_c, gr, tm_cv),
                         'operating_point': {
                             'knob': kc,
                             'crossval': None if kc is None else _at(m, tm_cv, kc),
                             'analytic': None if kc is None else _at(m, tm_an, kc),
                             'crossval_se': None if se_c is None else
                             {k: float(v[0]) for k, v in se_c.items()}}}
            results['comparison'][f'{b}_{m}'] = entry
    if method == 'truncation':
        results['signalsubspace'] = V[:, :knob]
        results['dimreduce'] = Vinv[:knob] @ centered

    est = results['operating_point'].get(source)
    if (source == 'crossval' and direct is None and budget is not None and strongest is None
            and budget > 0 and se_at is not None and 1.96 * se_at[key] > budget):
        warnings.warn(f"PSN: the distortion estimate at the chosen setting is uncertain "
                      f"({est[key]:.1%} +/- {1.96 * se_at[key]:.1%}, 95% interval), wider than the "
                      f"budget of {budget:.1%}; the true distortion may exceed the budget")
    if est is not None:
        log(f"{'blend' if method == 'shrinkage' else 'dimensions kept'} = {knob:.3g}; "
            f"{source} estimates: signal distortion {est['distortion']:.1%} "
            f"(tuning {est['tuning']:.1%}), error removed {est['error_removed']:.1%}")

    if opt['wantfig']:
        from .utilities.plotting.plot_diagnostic import plot_diagnostic
        try:
            plot_diagnostic(results, figurepath=opt['figurepath'])
        except Exception as err:   # a figure failure must not lose the results
            warnings.warn(f'PSN: the diagnostic figure failed ({type(err).__name__}: {err})')

    results['runtime'] = time.time() - t_start
    log(f"output: {'cross-fitted' if use_crossfit else 'full fit'}; done in {results['runtime']:.2f} s")
    return results


def _at(method, terms, knob):
    """Every curve at one knob value, as floats; None without terms."""
    return None if terms is None else {key: float(val[0]) for key, val in
                                       curves(method, terms, [knob]).items()}


def _eligible_knob(method, cv_terms, loo, an_terms, ran, budget, metric):
    """The knob a denoiser would be run at for the budget, or None if psn would not denoise
    with it. The rule is the one applied to the chosen denoiser: when cross-validation ran,
    only its estimate counts (no signal detected -> None; an unreliable estimate -> the
    strongest setting if the upper end of its 95% interval is within budget, else None);
    the estimate from GSN's covariances is used only when cross-validation did not run."""
    terms = cv_terms if ran else an_terms
    if terms is None:
        return None
    if ran and budget is not None and not reliable(method, terms, budget, metric):
        ks = 1.0 if method == 'shrinkage' else rank_for_budget(terms, None, metric)
        se = standard_errors(method, loo, [ks], cv_terms)
        key = 'distortion' if metric == 'total' else 'tuning'
        if se is None or curves(method, terms, [ks])[key][0] + 1.96 * se[key][0] > budget:
            return None
        return ks
    if method == 'shrinkage':
        return blend_for_budget(terms, budget, metric)
    return rank_for_budget(terms, budget, metric)
