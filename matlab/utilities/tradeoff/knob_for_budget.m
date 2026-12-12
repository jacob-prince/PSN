function knob = knob_for_budget(method, terms, budget, metric)
% KNOB_FOR_BUDGET  The strongest denoising whose estimated distortion stays within budget.
%
%   knob = knob_for_budget(method, terms, budget, metric)
%
% shrinkage: the largest a in [0, 1], in closed form. Total distortion is a^2 p; tuning
% distortion is a^2 (p - q^2) / (1 - 2 a q + a^2 p).
% truncation: walk from all dimensions kept toward fewer and return the last K before
% the distortion first exceeds the budget.
% <metric> is 'total' (default) or 'tuning'.

    if nargin < 4, metric = 'total'; end
    if strcmp(method, 'truncation')
        K = numel(terms.c) - 1;
        cv = tradeoff_curves(method, terms, (0:K)');
        if strcmp(metric, 'total'), lost = cv.distortion; else, lost = cv.tuning; end
        while K > 0 && lost(K) <= budget          % lost(K) is the value at K - 1
            K = K - 1;
        end
        knob = K;
        return;
    end
    p = terms.p; q = terms.q;
    if strcmp(metric, 'total')
        if p <= budget, knob = 1; else, knob = sqrt(budget / p); end
        return;
    end
    if budget >= 1 || p - q * q <= 0
        knob = 1;
    elseif budget <= 0
        knob = 0;
    else
        denom = budget * q + sqrt(budget * (1 - budget) * (p - q * q));
        if denom <= budget, knob = 1; else, knob = budget / denom; end
    end
end
