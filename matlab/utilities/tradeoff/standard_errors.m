function se = standard_errors(method, loo, knob)
% STANDARD_ERRORS  Jackknife standard error of every tradeoff curve.
%
%   se = standard_errors(method, loo, knob)
%
% <loo> is the cell of leave-one-block-out terms from crossval_terms, one cell per fold.
% The jackknife is stratified by fold (variances add over folds). Returns a struct with
% the fields of tradeoff_curves, each the standard error at each knob value, or []
% without blocks. It reflects the sampling of held-out conditions and trials for the
% filters as fitted, not the variability of the fits or differences between folds.

    se = [];
    if isempty(loo), return; end
    v = [];
    for f = 1:numel(loo)
        reps = cellfun(@(tm) tradeoff_curves(method, tm, knob), loo{f});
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
end
