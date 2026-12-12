function a = blend_for_budget(terms, budget, metric)
% BLEND_FOR_BUDGET  Shrinkage: the largest blend within a distortion budget.
%
%   a = blend_for_budget(terms, budget, metric)
%
% The largest a in [0, 1] whose estimated distortion stays within the budget, in closed
% form. Total distortion is a^2 p. Tuning distortion is
% a^2 (p - q^2) / (1 - 2 a q + a^2 p) while <D(a) s, s> = 1 - a q is positive, and 1
% beyond. <metric> is 'total' (default) or 'tuning'.

    if nargin < 3, metric = 'total'; end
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
