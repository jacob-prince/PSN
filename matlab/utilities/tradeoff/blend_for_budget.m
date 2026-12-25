function a = blend_for_budget(terms, budget, metric)
% BLEND_FOR_BUDGET  Shrinkage: the blend with the most estimated error removed within a budget.
%
%   a = blend_for_budget(terms, budget, metric)
%
% Among the blends a in [0, 1] whose estimated distortion is within the budget (all of
% them if budget is []), the one with the most estimated error removed. <metric> is
% 'total' (default) or 'tuning'.

    if nargin < 3, metric = 'total'; end
    if isempty(budget), hi = 1; else, hi = largest_blend(terms, budget, metric); end
    p = terms.p; n1 = terms.n1; n2 = terms.n2;
    if p + n2 > 0                         % error(a) = n0 + 2 a n1 + a^2 (p + n2) has its minimum at -n1 / (p + n2)
        a = min(max(-n1 / (p + n2), 0), hi);
        if a > hi - 1e-9, a = hi; end
    elseif 2 * hi * n1 + hi ^ 2 * (p + n2) < 0
        a = hi;
    else
        a = 0;
    end
end


function a = largest_blend(terms, budget, metric)
% The largest a in [0, 1] whose estimated distortion stays within the budget, in closed
% form. Total distortion is a^2 p. Tuning distortion is
% a^2 (p - q^2) / (1 - 2 a q + a^2 p) while <D(a) s, s> = 1 - a q is positive, and 1 beyond.
    p = terms.p; q = terms.q;
    if strcmp(metric, 'total')
        if p <= budget, a = 1; else, a = sqrt(budget / p); end
    elseif budget >= 1
        a = 1;
    elseif p - q * q <= 0                 % a pure rescaling of the signal ...
        a = double(q < 1);                % ... unless the full filter reverses its sign
    elseif budget <= 0
        a = 0;
    else
        denom = budget * q + sqrt(budget * (1 - budget) * (p - q * q));
        if denom <= budget, a = 1; else, a = budget / denom; end
    end
end
