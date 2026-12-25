function results = psn(varargin)
% PSN  Denoise neural data using PSN (Partitioning Signal and Noise).
%
% -------------------------------------------------------------------------
% Algorithm:
% -------------------------------------------------------------------------
%
% PSN estimates the signal and noise covariances of the units with GSN, builds a
% units x units denoiser D from them, and applies it to the trial-averaged data:
%
%     D * (trial average - unit means) + unit means
%
% By default the returned data are cross-fitted: each condition is denoised by the denoiser
% fitted to the other folds of conditions (same method and knob), so that no condition is
% denoised by a filter that saw its own noise. The returned .denoiser is the one fitted to
% all the data, for use on new data.
%
% Every denoiser is a basis with one weight per dimension, D = V * diag(weights) * Vinv.
% Two choices define it:
%
%   <method>  'shrinkage'  -> continuous weights, signal / (signal + noise/ntrials) in
%                             each dimension, blended with doing nothing:
%                             D(a) = (1 - a) I + a D_full. The knob is the blend a.
%             'truncation' -> weights of 1 for the first K dimensions and 0 for the
%                             rest. The knob is K.
%
%   <basis>   'signal' -> the signal-PC basis: eigenvectors of the signal covariance,
%                         ordered by signal variance (orthonormal).
%             'snr'    -> the SNR eigenbasis: generalized eigenvectors of the signal
%                         covariance against the covariance of the trial average,
%                         i.e. the directions ordered by signal-to-noise ratio (not
%                         orthogonal in general).
%
%                          'signal'                    'snr'
%     'truncation'   signal-PC truncation         SNR truncation (RCA-style
%                    (default for truncation)     truncation with GSN covariances)
%     'shrinkage'    signal-PC shrinkage          SNR shrinkage: shrinkage toward the
%                                                 Wiener filter, which is its full
%                                                 setting (default for shrinkage)
%
% Denoising removes noise but also distorts the signal. PSN sets the knob so that the
% estimated signal distortion stays within a budget (<distortion>, 5% by default).
% Each method uses, among the settings within the budget (blends for shrinkage, K for
% truncation), the one with the lowest estimated error. Signal distortion is
% ||(D - I) s||^2 / ||s||^2 for the signal s; it is estimated on held-out conditions
% from products of different trials, in which the noise cancels (<calibrate>).
%
% The budget limits an estimate, not the true distortion. The estimate is for filters
% fitted to all but one fold of conditions, while the returned filter is fitted to all
% of them, and it assumes noise that is independent across trials and conditions.
%
% If the held-out estimate is impossible (negative), it cannot set the knob. PSN then
% checks the strongest setting (the full filter, or the K with the lowest estimated
% error) against the held-out data alone: it is used only if the upper end of the 95%
% interval of its distortion is within the budget. This is the case of clean data,
% where the distortion is too small to measure. Otherwise, and whenever no signal is
% detectable in the held-out conditions, PSN returns the trial average unchanged, with
% a warning. PSN also warns when the 95% interval of the chosen setting's distortion is
% wider than the budget itself.
%
% -------------------------------------------------------------------------
% Usage:
% -------------------------------------------------------------------------
%
% results = psn(data)                  SNR shrinkage, 5% distortion
% results = psn(data, 'shrinkage')     shrinkage toward the Wiener filter, 5% distortion
% results = psn(data, 'truncation')    truncation in the signal basis, 5% distortion
% results = psn(data, method, opt)     with a struct of options
% results = psn(data, opt)             method from opt.method, else 'shrinkage'
%
% -------------------------------------------------------------------------
% Inputs:
% -------------------------------------------------------------------------
%
% <data> - [nunits x nconds x ntrials]. Measured responses. Requires ntrials >= 2.
%   Missing trials can be NaN (data(:, i, j) = NaN); each condition needs at least one
%   trial valid across all units. With NaNs the knob is set from GSN's covariances
%   (calibrate = 'analytic'), and the denoised output contains no NaNs.
%
% <method> (optional) - 'shrinkage', 'truncation', 'best' or 'wiener'. 'wiener' is shrinkage
%   in the SNR basis with no distortion budget unless opt.distortion is given: the blend
%   toward the Wiener filter with the lowest estimated error. 'best' measures the four
%   standard denoisers (see <compare>) and uses the one with the most estimated error
%   removed at its own setting, with no distortion budget unless opt.distortion is given;
%   results.selection has the four estimates.
%   Default: 'shrinkage' (in the SNR basis); with <compare> the other three standard
%   denoisers are still measured and reported.
%
% <opt> (optional) - struct with the following optional fields:
%
%   <basis> - 'signal', 'snr', or a [nunits x d] matrix with orthonormal
%     columns. Default: 'snr' for shrinkage, 'signal' for truncation.
%     A matrix is treated as fixed: if it was computed from the same data (e.g. its
%     principal components), the cross-validated estimates are optimistic.
%
%   <distortion> - the signal distortion budget, as a fraction of signal variance.
%     [] (or Inf) means no budget: the blend or the K with the lowest estimated error
%     (blend = 1 gives the full shrinkage filter). Truncation raises an error if no K is within the budget (possible
%     with a custom basis that does not span the units). Default: 0.05.
%
%   <distortion_metric> - what the budget limits:
%       'total'  -> ||(D - I) s||^2 / ||s||^2, every change to the signal.
%       'tuning' -> the part that no positive overall rescaling of the denoised data
%                   removes. Read it together with the gain part (total - tuning): a
%                   filter that only scales the data down has none.
%     Default: 'total'.
%
%   <calibrate> - how distortion and noise are estimated along the knob:
%       'crossval' -> fit on all but one fold of conditions and measure on the held-out
%                     fold. Costs one extra GSN fit per fold.
%       'analytic' -> GSN's covariances plugged into the formulas. Free, but optimistic
%                     when the covariances are noisy.
%     Default: 'crossval'.
%
%   <calibrate_folds> - how conditions are split into folds:
%       an integer >= 2      -> that many folds (condition i, counting from 0, goes to fold
%                               mod(i, count))
%       a number in (0, 0.5] -> the proportion of conditions in each fold
%                               (round(1 / proportion) folds, assigned the same way)
%       a vector             -> one fold label per condition. Use this when conditions share
%                               noise (same run or session): give them the same label,
%                               otherwise the estimates are too optimistic.
%     Default: 20.
%
%   <crossfit> - whether .denoiseddata is the cross-fitted output (see .denoiseddata
%     below). Default: true.
%
%   <compare> - whether to also measure the tradeoff of all four standard denoisers
%     (truncation and shrinkage in the signal and SNR bases) on the same folds, for
%     results.comparison and the figure. The data are still denoised with <method> and
%     <basis> only. The GSN fits are shared, so this costs about half as much again as
%     one method. Default: true up to 500 units, false above.
%
%   <blend> - shrinkage only: set the blend a in [0, 1] directly (ignores <distortion>).
%
%   <ndims> - truncation only: set the number of dimensions K directly.
%
%   <gsn_result> - struct with .cSb and .cNb (e.g. results.gsn_result of an earlier
%     call on the same data), or a path to a .mat file with them. Skips GSN for the
%     fit to all the data.
%
%   <gsn_args> - struct of options passed to GSN (performgsn.m).
%
%   <wantfig> - whether to draw the diagnostic figure (covariances, variance per
%     dimension, tradeoff, data before and after, denoiser). Default: true.
%   <figurepath> - where to save the figure. Default: [] (not saved).
%   <wantverbose> - whether to print progress. Default: true.
%
% -------------------------------------------------------------------------
% Returns:
% -------------------------------------------------------------------------
%
% <results> - struct with:
%
%   .denoiseddata - [nunits x nconds]. The denoised trial average: PSN's signal estimate.
%                   It is .denoiseddata_crossfit when that exists and <crossfit> is true,
%                   and .denoiseddata_fullfit otherwise; .output says which ('crossfit' or
%                   'fullfit').
%   .denoiseddata_crossfit - [nunits x nconds], or [] without cross-validation. Every
%                   condition is denoised by the filter fitted to the other folds of
%                   conditions, with the chosen method and knob. The cross-validated
%                   estimates (error removed, distortion) describe this output.
%   .denoiseddata_fullfit - [nunits x nconds]. Every condition is denoised by the returned
%                   .denoiser, which was fitted to all conditions including this one. Less
%                   noise is removed than estimated, markedly so when conditions are few
%                   relative to units.
%   .residuals    - [nunits x nconds x ntrials]. data minus denoiseddata.
%   .unit_means   - [nunits x 1]. Removed before denoising and added back afterwards.
%   .denoiser     - [nunits x nunits]. Applied as denoiser' * (x - means) + means.
%   .method, .knob - the method, and the blend a (shrinkage) or K (truncation) used.
%   .fullbasis    - [nunits x d]. Basis vectors V (columns), ordered.
%   .fullbasis_dual - [d x nunits]. Vinv; coordinates of x are Vinv * x.
%   .weights      - [d x 1]. Weight of each dimension. Truncation: 1 for kept dimensions,
%                   0 otherwise, and D = V * diag(weights) * Vinv. Shrinkage: the weights
%                   of the full filter, and D = (1 - knob) * I + knob * V * diag(weights) * Vinv.
%   .signalvar, .noisevar - [d x 1]. Signal and noise variance of each dimension (GSN).
%   .signalsubspace, .dimreduce - truncation only: the K retained basis vectors, and
%                   the [K x nconds] coordinates of the trial average in them.
%   .tradeoff     - struct: .knob (grid from doing nothing to the strongest denoising),
%                   and .crossval and .analytic, each [] or a struct of columns along
%                   the grid, as fractions of signal variance: .distortion (total),
%                   .tuning, .gain, .noise_left (noise left in the denoised trial average),
%                   .error_removed (1 - (distortion + noise_left) / noise in the trial
%                   average), .recovery (1 - (distortion + noise_left), the R^2 of the
%                   denoised trial average with the signal) and .trial_average_recovery
%                   (the recovery of the trial average). .crossval_se has the standard error of each
%                   cross-validated curve: a jackknife over blocks of held-out
%                   conditions (4 per fold). It reflects the sampling of held-out
%                   conditions and trials for the filters as fitted.
%   .operating_point - struct: .knob, .budget, .metric, .source (which estimate set
%                   the knob: 'crossval', 'analytic', or 'none' when the trial average
%                   was returned because no estimate could be trusted) and .crossval /
%                   .analytic with the same quantities at the chosen knob, and
%                   .crossval_se with their standard errors.
%   .selection    - [], or (method 'best') the estimated error removed of each of the
%                   four denoisers at its own setting ([] if it has no setting).
%   .comparison   - [], or (with <compare>) a struct with fields signal_truncation,
%                   signal_shrinkage, snr_truncation and snr_shrinkage. Each has .knob,
%                   .crossval, .analytic and .crossval_se as in .tradeoff, and
%                   .operating_point: the knob that method would use for the same budget
%                   (.knob, [] if its estimate cannot set one) with .crossval, .analytic
%                   and .crossval_se there.
%   .gsn_result   - GSN's output (.cSb, .cNb, ...).
%   .opt_used, .runtime

    here = fileparts(mfilename('fullpath'));
    addpath(genpath(fullfile(here, 'utilities')));
    gsn_path = fullfile(fileparts(here), 'external', 'gsn', 'matlab');
    if exist(fullfile(gsn_path, 'performgsn.m'), 'file')
        addpath(gsn_path);
        addpath(fullfile(gsn_path, 'utilities'));
    elseif ~exist('performgsn', 'file')
        error(['GSN dependency not found (performgsn.m missing). Initialize the submodule:\n' ...
               '  git submodule update --init --recursive']);
    end

    t_start = tic;
    [data, method, opt] = parse_inputs(varargin{:});
    [nunits, nconds, ntrials, t, has_nans] = validate_data(data);
    data = double(data);
    if isempty(opt.compare), compare = nunits <= 500; else, compare = logical(opt.compare); end
    auto = strcmp(method, 'best') && compare;
    if strcmp(method, 'best') && ~compare      % nothing to choose from without the comparison
        method = 'shrinkage'; opt.basis = 'snr';
    end
    if auto
        bname = '';
        vlog(opt, '%d units x %d conditions x %d trials; best of four denoisers', nunits, nconds, ntrials);
    else
        if ischar(opt.basis), bname = opt.basis; else, bname = 'custom'; end
        vlog(opt, '%d units x %d conditions x %d trials; %s, basis=%s', nunits, nconds, ntrials, ...
             method, bname);
    end

    if has_nans
        trial_avg = mean(data, 3, 'omitnan');
    else
        trial_avg = mean(data, 3);
    end
    unit_means = mean(trial_avg, 2);

    gsn_opt = opt.gsn_args;
    if ~isfield(gsn_opt, 'wantverbose'), gsn_opt.wantverbose = 0; end
    if ~isfield(gsn_opt, 'wantshrinkage'), gsn_opt.wantshrinkage = 1; end
    if ~isempty(opt.gsn_result)
        gsn_result = load_gsn_result(opt.gsn_result, nunits);
    else
        gsn_result = performgsn(data, gsn_opt);
    end
    cSb = gsn_result.cSb;
    cNb = gsn_result.cNb;

    % The denoisers to measure: the chosen one, and with <compare> the standard four
    four = {{'truncation', 'signal'}, {'shrinkage', 'signal'}, {'truncation', 'snr'}, {'shrinkage', 'snr'}};
    is_spec = @(sp, m, b) strcmp(sp{1}, m) && strcmp(sp{2}, b);
    if auto, specs = {}; else, specs = {{method, bname}}; end
    if compare
        for i = 1:4
            if ~any(cellfun(@(sp) is_spec(sp, four{i}{1}, four{i}{2}), specs)), specs{end + 1} = four{i}; end %#ok<AGROW>
        end
    end
    bases = struct();
    for i = 1:numel(specs)
        if strcmp(specs{i}{2}, bname), bases.(bname) = opt.basis; else, bases.(specs{i}{2}) = specs{i}{2}; end
    end
    full = struct();
    keys = fieldnames(bases);
    for i = 1:numel(keys)
        [Vc, Vic, wc, sc, nc, Dc] = fit_basis(cSb, cNb, t, bases.(keys{i}));
        full.(keys{i}) = struct('V', Vc, 'Vinv', Vic, 'w', wc, 's', sc, 'n', nc, 'Dfull', Dc);
    end
    an_terms = cell(1, numel(specs));
    for i = 1:numel(specs)
        fb = full.(specs{i}{2});
        an_terms{i} = analytic_terms(specs{i}{1}, cSb, cNb, t, fb.V, fb.Vinv, fb.Dfull);
    end

    % Distortion and noise along the knob, on held-out conditions
    cv_terms = cell(1, numel(specs)); cv_loo = repmat({{}}, 1, numel(specs)); cv_kept = {};
    ran = false;
    if strcmp(opt.calibrate, 'crossval')
        labels = make_folds(nconds, opt.calibrate_folds);
        folds = unique(labels);
        ntrain = arrayfun(@(f) sum(labels ~= f), folds);
        if has_nans
            warning('PSN:calibrate', 'PSN: calibrate=''crossval'' does not support NaNs; using ''analytic''');
        elseif numel(folds) < 2 || min(ntrain) < 2
            warning('PSN:calibrate', 'PSN: too few conditions for calibrate=''crossval''; using ''analytic''');
        else
            vlog(opt, 'cross-validating over %d folds of conditions', numel(folds));
            [cv_terms, cv_loo, cv_kept] = crossval_terms(data, specs, ...
                @(train) fit_fold(train, gsn_opt, t, bases), labels);
            ran = true;
        end
    end
    budget = opt.distortion;
    if ~isempty(budget) && ~isfinite(budget), budget = []; end
    metric = opt.distortion_metric;

    % Method 'best': the denoiser with the most estimated error removed at its own setting
    selection = [];
    if auto
        best = ''; best_val = -inf;
        for i = 1:numel(specs)
            m = specs{i}{1};
            if ran, tm = cv_terms{i}; else, tm = an_terms{i}; end
            kn = eligible_knob(m, cv_terms{i}, cv_loo{i}, an_terms{i}, ran, budget, metric);
            name = [specs{i}{2} '_' m];
            val = [];
            if ~isempty(kn)
                at = tradeoff_curves(m, tm, kn);
                val = at.error_removed;
            end
            selection.(name) = val;
            if ~isempty(val) && isfinite(val) && val > best_val, best = name; best_val = val; end
        end
        if isempty(best)
            best = 'snr_shrinkage';
            vlog(opt, 'best of four: no estimate could choose; using the default');
        end
        parts = strsplit(best, '_');
        bname = parts{1}; method = parts{2};
        opt.basis = bname;
        vlog(opt, 'best of four: %s %s', bname, method);
    end
    shrink = strcmp(method, 'shrinkage');
    this = find(cellfun(@(sp) is_spec(sp, method, bname), specs));
    fb = full.(bname);
    V = fb.V; Vinv = fb.Vinv; w = fb.w; signalvar = fb.s; noisevar = fb.n; Dfull = fb.Dfull;
    ndims_ = size(V, 2);
    if shrink, grid = (0:100)' / 100; else, grid = (ndims_:-1:0)'; end
    terms.analytic = an_terms{this};
    terms.crossval = cv_terms{this};
    loo = cv_loo{this};
    unverified = ran && isempty(terms.crossval);    % no signal found in held-out conditions

    % The knob
    if shrink, direct = opt.blend; else, direct = opt.ndims; end
    if strcmp(metric, 'total'), key = 'distortion'; else, key = 'tuning'; end
    if ~isempty(terms.crossval), source = 'crossval'; else, source = 'analytic'; end
    strongest = [];        % set when the held-out interval alone verifies the strongest setting
    if isempty(direct) && ~isempty(budget)
        if unverified
            warning('PSN:calibrate', ['PSN: no signal detectable in held-out conditions, so the budget ' ...
                    'cannot be verified; returning the trial average. Set blend / ndims to denoise anyway.']);
            source = 'none';
        elseif strcmp(source, 'crossval') && ~tradeoff_reliable(method, terms.crossval, budget, metric)
            % A negative estimate cannot set the knob. Clean data can still be verified: the
            % strongest setting is used if the upper end of its 95% interval is within budget.
            if shrink, ks = 1; else, ks = rank_for_budget(terms.crossval, [], metric); end
            se = standard_errors(method, loo, ks, terms.crossval);
            upper = [];
            if ~isempty(se)
                cvk = tradeoff_curves(method, terms.crossval, ks);
                upper = cvk.(key) + 1.96 * se.(key);
            end
            if ~isempty(upper) && upper <= budget
                strongest = ks;
            else
                warning('PSN:calibrate', ['PSN: the cross-validated distortion estimate is unreliable ' ...
                        '(negative: too little data or signal) and the budget cannot be verified; ' ...
                        'returning the trial average. Set blend / ndims to denoise anyway.']);
                source = 'none';
            end
        end
    end
    if strcmp(source, 'none'), use = []; else, use = terms.(source); end
    if shrink
        if ~isempty(opt.blend)
            knob = double(opt.blend);
        elseif strcmp(source, 'none')
            knob = 0;
        elseif ~isempty(strongest) || isempty(use)
            knob = 1;
        else
            knob = blend_for_budget(use, budget, metric);
        end
        weights = w;
        D = (1 - knob) * eye(nunits) + knob * Dfull;
    else
        if ~isempty(opt.ndims)
            knob = double(opt.ndims);
            if knob > ndims_
                error('ndims=%d exceeds the %d basis dimensions', knob, ndims_);
            end
        elseif strcmp(source, 'none')
            if ndims_ < nunits
                error(['PSN: the cross-validated distortion estimate is unreliable and this basis ' ...
                       'does not span the units, so the trial average cannot be returned. ' ...
                       'Set ndims directly.']);
            end
            knob = ndims_;
        elseif ~isempty(strongest)
            knob = strongest;
        elseif isempty(use)
            knob = 0;
        else
            knob = rank_for_budget(use, budget, metric);
            if isempty(knob)
                error(['PSN: no number of dimensions keeps the estimated %s distortion within ' ...
                       'the budget of %g (the basis has %d dimensions for %d units). Raise the ' ...
                       'distortion budget, set ndims, or use a basis that spans the units.'], ...
                      metric, budget, ndims_, nunits);
            end
        end
        weights = double((1:ndims_)' <= knob);
        D = V(:, 1:knob) * Vinv(1:knob, :);
    end

    centered = trial_avg - unit_means;
    fullfit = D * centered + unit_means;
    crossfitted = [];
    if ~isempty(cv_kept), crossfitted = crossfit(method, cv_kept{this}, knob, trial_avg); end
    use_crossfit = logical(opt.crossfit) && ~isempty(crossfitted);
    if use_crossfit, denoiseddata = crossfitted; else, denoiseddata = fullfit; end

    results = struct();
    results.denoiseddata = denoiseddata;
    results.denoiseddata_crossfit = crossfitted;
    results.denoiseddata_fullfit = fullfit;
    if use_crossfit, results.output = 'crossfit'; else, results.output = 'fullfit'; end
    results.residuals = data - denoiseddata;
    results.unit_means = unit_means;
    results.denoiser = D';
    results.method = method;
    results.knob = knob;
    results.fullbasis = V;
    results.fullbasis_dual = Vinv;
    results.weights = weights;
    results.signalvar = signalvar;
    results.noisevar = noisevar;
    results.tradeoff = struct('knob', grid, 'analytic', along(method, terms.analytic, grid), ...
                              'crossval', along(method, terms.crossval, grid), ...
                              'crossval_se', standard_errors(method, loo, grid, terms.crossval));
    results.operating_point = struct('knob', knob, 'budget', budget, ...
        'metric', metric, 'source', source, ...
        'crossval', along(method, terms.crossval, knob), ...
        'analytic', along(method, terms.analytic, knob), ...
        'crossval_se', standard_errors(method, loo, knob, terms.crossval));
    results.selection = selection;
    results.comparison = [];
    if compare
        for i = 1:4
            m = four{i}{1}; b = four{i}{2};
            if strcmp(m, method) && strcmp(b, bname)
                entry = results.tradeoff;
                op = results.operating_point;
                if strcmp(source, 'none')                 % the trial average was returned: no setting
                    entry.operating_point = struct('knob', [], 'crossval', [], 'analytic', [], 'crossval_se', []);
                else
                    entry.operating_point = struct('knob', op.knob, 'crossval', op.crossval, ...
                        'analytic', op.analytic, 'crossval_se', op.crossval_se);
                end
            else
                k = find(cellfun(@(sp) is_spec(sp, m, b), specs));
                tm_cv = cv_terms{k}; loo_c = cv_loo{k};
                tm_an = an_terms{k};
                if strcmp(m, 'shrinkage'), gr = (0:100)' / 100; else, gr = (size(full.(b).V, 2):-1:0)'; end
                kc = eligible_knob(m, tm_cv, loo_c, tm_an, ran, budget, metric);
                entry = struct('knob', gr, 'analytic', along(m, tm_an, gr), ...
                               'crossval', along(m, tm_cv, gr), ...
                               'crossval_se', standard_errors(m, loo_c, gr, tm_cv));
                if isempty(kc)
                    entry.operating_point = struct('knob', [], 'crossval', [], 'analytic', [], ...
                                                   'crossval_se', []);
                else
                    entry.operating_point = struct('knob', kc, 'crossval', along(m, tm_cv, kc), ...
                        'analytic', along(m, tm_an, kc), 'crossval_se', standard_errors(m, loo_c, kc, tm_cv));
                end
            end
            results.comparison.([b '_' m]) = entry;
        end
    end
    results.gsn_result = gsn_result;
    results.opt_used = opt;
    if ~shrink
        results.signalsubspace = V(:, 1:knob);
        results.dimreduce = Vinv(1:knob, :) * centered;
    end

    est = [];
    if ~strcmp(source, 'none'), est = results.operating_point.(source); end
    se_at = results.operating_point.crossval_se;
    if strcmp(source, 'crossval') && isempty(direct) && ~isempty(budget) && isempty(strongest) ...
            && budget > 0 && ~isempty(se_at) && 1.96 * se_at.(key) > budget
        warning('PSN:uncertain', ['PSN: the distortion estimate at the chosen setting is uncertain ' ...
                '(%.1f%% +/- %.1f%%, 95%% interval), wider than the budget of %.1f%%; the true ' ...
                'distortion may exceed the budget'], 100 * est.(key), 196 * se_at.(key), 100 * budget);
    end
    if ~isempty(est)
        if shrink, kname = 'blend'; else, kname = 'dimensions kept'; end
        vlog(opt, ['%s = %.3g; %s estimates: signal distortion %.1f%% (tuning %.1f%%), ' ...
                   'error removed %.1f%%'], kname, knob, source, 100 * est.distortion, ...
             100 * est.tuning, 100 * est.error_removed);
    end

    if opt.wantfig
        try
            plot_diagnostic(results, opt.figurepath);
        catch err   % a figure failure must not lose the results
            warning('PSN:figure', 'PSN: the diagnostic figure failed (%s)', err.message);
        end
    end

    results.runtime = toc(t_start);
    if use_crossfit, oname = 'cross-fitted'; else, oname = 'full fit'; end
    vlog(opt, 'output: %s; done in %.2f s', oname, results.runtime);
end

function fits = fit_fold(train, gsn_opt, t, bases)
    g = performgsn(train, gsn_opt);
    keys = fieldnames(bases);
    for i = 1:numel(keys)
        [V, Vinv, ~, ~, ~, Dfull] = fit_basis(g.cSb, g.cNb, t, bases.(keys{i}));
        fits.(keys{i}) = struct('V', V, 'Vinv', Vinv, 'Dfull', Dfull);
    end
end

function knob = eligible_knob(method, cv_terms, loo, an_terms, ran, budget, metric)
% The knob a denoiser would be run at for the budget, or [] if psn would not denoise with it.
% The rule is the one applied to the chosen denoiser: when cross-validation ran, only its
% estimate counts (no signal detected -> []; an unreliable estimate -> the strongest setting if
% the upper end of its 95% interval is within budget, else []); the estimate from GSN's
% covariances is used only when cross-validation did not run.
    knob = [];
    if ran, terms = cv_terms; else, terms = an_terms; end
    if isempty(terms), return; end
    shrink = strcmp(method, 'shrinkage');
    if ran && ~isempty(budget) && ~tradeoff_reliable(method, terms, budget, metric)
        if shrink, ks = 1; else, ks = rank_for_budget(terms, [], metric); end
        se = standard_errors(method, loo, ks, cv_terms);
        if strcmp(metric, 'total'), key = 'distortion'; else, key = 'tuning'; end
        if isempty(se), return; end
        cvk = tradeoff_curves(method, terms, ks);
        if cvk.(key) + 1.96 * se.(key) <= budget, knob = ks; end
        return;
    end
    if shrink
        knob = blend_for_budget(terms, budget, metric);
    else
        knob = rank_for_budget(terms, budget, metric);
    end
end

function out = along(method, terms, knob)
    if isempty(terms), out = []; else, out = tradeoff_curves(method, terms, knob); end
end

function vlog(opt, varargin)
    if opt.wantverbose
        fprintf('[PSN] %s\n', sprintf(varargin{:}));
    end
end
