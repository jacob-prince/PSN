function se = standard_errors(method, loo, knob, terms)
% STANDARD_ERRORS  Jackknife standard error of every tradeoff curve.
%
%   se = standard_errors(method, loo, knob)
%   se = standard_errors(method, loo, knob, terms)
%
% <loo> is the cell of leave-one-block-out terms from crossval_terms, one cell per fold.
% The jackknife is stratified by fold (variances add over folds). Returns a struct with
% the fields of tradeoff_curves, each the standard error at each knob value, or []
% without blocks. It reflects the sampling of held-out conditions and trials for the
% filters as fitted, not the variability of the fits or differences between folds.
% <terms> (optional): the terms of the point estimate, so that every replicate uses the
% point's definition of error removed (relative to the trial-average noise, or not). The
% standard error of a relative error removed is NaN (unavailable) when a replicate has no
% trial-average noise to divide by. Recovery has no such denominator.

    se = [];
    if isempty(loo), return; end
    v = [];
    % One definition of error removed for every replicate (replicates can straddle the noise floor)
    n0 = cellfun(@(fold) cellfun(@(tm) tm.n0, fold(:)'), loo(:)', 'UniformOutput', false);
    n0 = [n0{:}];
    if nargin < 4 || isempty(terms), relative = mean(n0) > 1e-12; else, relative = terms.n0 > 1e-12; end
    for f = 1:numel(loo)
        reps = cellfun(@(tm) tradeoff_curves(method, tm, knob, relative), loo{f});
        n = numel(reps);
        names = fieldnames(reps);
        for i = 1:numel(names)
            M = [reps.(names{i})];                       % knob values x blocks
            part = (n - 1) / n * sum((M - mean(M, 2)) .^ 2, 2);
            if isfield(v, names{i}), v.(names{i}) = v.(names{i}) + part; else, v.(names{i}) = part; end
        end
    end
    names = fieldnames(v);
    for i = 1:numel(names)
        se.(names{i}) = sqrt(v.(names{i}));
    end
    if relative && min(n0) <= 1e-12
        se.error_removed = nan(size(se.error_removed));
    end
end
