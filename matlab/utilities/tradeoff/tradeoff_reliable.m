function tf = tradeoff_reliable(method, terms, budget, metric)
% TRADEOFF_RELIABLE  Whether estimated terms can set the knob for a budget.
%
%   tf = tradeoff_reliable(method, terms, budget, metric)
%
% Distortion and noise are non-negative, so an estimate that is negative by more than
% the budget can resolve (shrinkage: at all) says the estimate is too noisy to trust.

    if nargin < 4, metric = 'total'; end
    if isempty(terms)
        tf = false;
    elseif strcmp(method, 'shrinkage')
        tf = terms.p > 0 && terms.n0 >= 0 && ...
             (strcmp(metric, 'total') || terms.p - terms.q ^ 2 > 0);
    else
        cv = tradeoff_curves(method, terms, (0:numel(terms.c) - 1)');
        if strcmp(metric, 'total'), lost = cv.distortion; else, lost = cv.tuning; end
        tf = terms.n0 >= 0 && min(lost) >= -budget;
    end
end
