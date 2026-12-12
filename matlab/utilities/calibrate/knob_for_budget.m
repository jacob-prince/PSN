function k = knob_for_budget(family, est, budget, metric)
% KNOB_FOR_BUDGET  The least conservative knob whose estimated loss stays within the budget.
%
%   k = knob_for_budget('truncation', lost, budget) with lost the loss for
%   K = 0 .. ndims kept: walk from all dimensions kept toward fewer and return
%   the last K before the estimate first exceeds the budget (robust to a
%   non-monotone estimate). Both metrics are the same for truncation.
%
%   a = knob_for_budget('wiener', [cross, out], budget, metric): the largest a
%   in [0, 1] whose loss stays within the budget, in closed form. Bias is
%   a^2 (1 - 2 cross + out); variance lost is 2a (1 - cross) - a^2 (1 - 2 cross + out).
%   Mirrors psn/utilities/calibrate/crossval_signal_lost.py.

    if nargin < 4 || isempty(metric), metric = 'variance'; end
    if strcmp(family, 'truncation')
        K = numel(est) - 1;
        while K > 0 && est(K) <= budget          % est(K) is the loss at K-1 kept
            K = K - 1;
        end
        k = K;
        return;
    end
    cross = est(1); out = est(2);
    p = 1 - 2 * cross + out;                     % bias of the full filter
    if strcmp(metric, 'bias')
        if p <= budget, k = 1; else, k = sqrt(budget / p); end
        return;
    end
    q = 1 - cross;
    if wiener_lost(1, cross, out) <= budget || q <= 0
        k = 1; return;
    end
    if abs(p) <= 1e-12                           % loss linear in a
        k = min(1, budget / (2 * q)); return;
    end
    disc = q * q - p * budget;
    if disc < 0                                  % the loss never reaches the budget
        k = 1; return;
    end
    k = min(1, (q - sqrt(disc)) / p);
end
