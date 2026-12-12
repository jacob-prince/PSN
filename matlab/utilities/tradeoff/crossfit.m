function out = crossfit(method, folds, knob, average)
% CROSSFIT  The trial average with every condition denoised by the filter fitted to the other folds.
%
%   out = crossfit(method, folds, knob, average)
%
% <average> is the trial average [units x conditions], <knob> the blend (shrinkage) or the
% number of dimensions (truncation), and <folds> the third output of crossval_terms for
% this denoiser.

    out = zeros(size(average));
    for i = 1:numel(folds)
        f = folds{i};
        if strcmp(method, 'shrinkage')
            out(:, f.test) = (1 - knob) * (average(:, f.test) - f.mu) + knob * f.full;
        else
            out(:, f.test) = f.V(:, 1:knob) * f.coef(1:knob, :);
        end
        out(:, f.test) = out(:, f.test) + f.mu;
    end
end
