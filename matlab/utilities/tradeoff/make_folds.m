function labels = make_folds(nconds, folds)
% MAKE_FOLDS  Fold label per condition (row vector).
%
% <folds> is a count of folds (condition i, counting from 0, goes to fold mod(i, count)),
% a proportion of conditions per fold below 1 (round(1 / proportion) folds), or a vector
% of labels, one per condition.

    if isscalar(folds)
        if folds > 0 && folds < 1, folds = max(2, floor(1 / folds + 0.5)); end   % halves round up
        labels = mod(0:nconds - 1, folds);
    else
        labels = folds(:)';
        if numel(labels) ~= nconds
            error('calibrate_folds has %d labels for %d conditions', numel(labels), nconds);
        end
        if ~isnumeric(labels) || ~all(isfinite(labels))
            error('calibrate_folds must give every condition a finite numeric fold label');
        end
    end
end
