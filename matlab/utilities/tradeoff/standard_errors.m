function se = standard_errors(method, loo, knob)
% STANDARD_ERRORS  Jackknife standard error of every tradeoff curve.
%
%   se = standard_errors(method, loo, knob)
%
% <loo> is the cell of leave-one-block-out terms from crossval_terms. Returns a struct
% with the fields of tradeoff_curves, each the standard error at each knob value, or []
% without blocks. It reflects the sampling of held-out conditions and trials for the
% filters as fitted, not the variability of the fits.

    se = [];
    n = numel(loo);
    if n == 0, return; end
    reps = cellfun(@(tm) tradeoff_curves(method, tm, knob), loo);
    names = fieldnames(reps);
    for i = 1:numel(names)
        M = [reps.(names{i})];                       % knob values x blocks
        se.(names{i}) = sqrt((n - 1) / n * sum((M - mean(M, 2)) .^ 2, 2));
    end
end
