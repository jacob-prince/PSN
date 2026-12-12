function K = rank_for_budget(terms, budget, metric)
% RANK_FOR_BUDGET  Truncation: the best number of dimensions within a distortion budget.
%
%   K = rank_for_budget(terms, budget, metric)
%
% Among the K whose estimated distortion is within the budget (all K if budget is []),
% the K with the most estimated error removed. [] if no K qualifies.
% <metric> is 'total' (default) or 'tuning'.

    if nargin < 3, metric = 'total'; end
    cv = tradeoff_curves('truncation', terms, (0:numel(terms.c) - 1)');
    removed = cv.error_removed;
    if ~isempty(budget)
        if strcmp(metric, 'total'), lost = cv.distortion; else, lost = cv.tuning; end
        removed(lost > budget + 1e-9) = -Inf;
    end
    [best, i] = max(removed);
    if isfinite(best), K = i - 1; else, K = []; end
end
