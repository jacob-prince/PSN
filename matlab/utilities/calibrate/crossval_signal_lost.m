function cv = crossval_signal_lost(data, family, fit_opt, nfolds, seed)
% CROSSVAL_SIGNAL_LOST  Cross-validated signal variance lost along a denoiser's knob.
%
%   cv = crossval_signal_lost(data, family, fit_opt, nfolds, seed) estimates,
%   without scoring data the denoiser was fit on, how much signal a denoiser D
%   removes. Mirrors psn/utilities/calibrate/crossval_signal_lost.py. Two
%   measures, as fractions of the signal variance ||S||^2 (S: the true signal,
%   centred per unit across conditions):
%
%     variance lost  1 - ||D S||^2 / ||S||^2
%     bias           ||(D - I) S||^2 / ||S||^2
%
%   They are equal for a truncation (a projection) and differ for shrinkage.
%
%   Procedure: split the conditions into folds; for each fold, fit PSN (GSN
%   included) on the other conditions. On the held-out conditions, centre each
%   trial across those conditions and sum products of DIFFERENT trials,
%   <y_i, y_j>, <D y_i, y_j> and <D y_i, D y_j>, in which the noise cancels in
%   expectation. Pool the sums over folds and divide by the first. One fit per
%   fold gives the estimate for every knob: truncation keeps the first K basis
%   vectors (a cumulative sum), and on the shrinkage path
%   D(a) = (1 - a) I + a D_W both measures are quadratics in a.
%
% -------------------------------------------------------------------------
% Inputs:
% -------------------------------------------------------------------------
%
% <data> - [nunits x nconds x ntrials], no NaNs, ntrials >= 2.
%
% <family> - 'truncation' (global truncation in a PSN basis; knob K =
%   dimensions kept) or 'wiener' (the shrinkage path; knob a in [0, 1]).
%
% <fit_opt> (optional) - struct of PSN options for the fold fits; only basis,
%   basis_ordering and gsn_args are used (gsn_args only for 'wiener').
%   Default: struct().
%
% <nfolds> (optional) - number of condition folds. Default: 5.
%
% <seed> (optional) - seed of the fold assignment (a local random stream;
%   the global RNG is untouched). Default: 0. The folds differ from Python's
%   for the same seed.
%
% -------------------------------------------------------------------------
% Returns:
% -------------------------------------------------------------------------
%
% <cv> - struct with
%   .lost      - truncation: [ndims+1 x 1], variance lost (= bias) for
%                K = 0 .. ndims kept; wiener: the bias of the full filter
%                (a = 1). Empty if no signal is detectable in the held-out
%                data or, for wiener, if the estimates are impossible.
%   .cross,.out - wiener only: <D_W s, s> / ||s||^2 and ||D_W s||^2 / ||s||^2,
%                from which wiener_lost gives either measure at any a.
%   .signal_ss - the pooled cross-trial estimate of ||s||^2.
%   .nfolds,.folds - the fold assignment used (cell of condition indices).

    if nargin < 3 || isempty(fit_opt), fit_opt = struct(); end
    if nargin < 4 || isempty(nfolds), nfolds = 5; end
    if nargin < 5 || isempty(seed), seed = 0; end

    data = double(data);
    if any(isnan(data(:)))
        error('calibrate: data with NaNs (uneven trials) are not supported yet');
    end
    [~, nconds, ntrials] = size(data);
    if ntrials < 2
        error('calibrate: needs at least 2 trials');
    end
    if nfolds < 2 || floor(nconds / nfolds) < 2
        error('calibrate: need nfolds >= 2 and at least 2 conditions per fold (%d conditions, %d folds)', ...
              nconds, nfolds);
    end
    if ~ismember(family, {'truncation', 'wiener'})
        error('calibrate: family must be ''truncation'' or ''wiener''');
    end

    if strcmp(family, 'truncation')
        keep = {'basis', 'basis_ordering', 'gsn_args'};
    else
        keep = {'gsn_args'};
    end
    base = struct('wantfig', 0, 'wantverbose', 0, 'skip_recovery_tradeoff', true);
    for i = 1:numel(keep)
        if isfield(fit_opt, keep{i}), base.(keep{i}) = fit_opt.(keep{i}); end
    end

    folds = make_folds(nconds, nfolds, seed);
    num = []; den = 0; cross = 0; out = 0;
    for f = 1:nfolds
        test = folds{f};
        train = setdiff(1:nconds, test);
        Y = data(:, test, :);
        Y = Y - mean(Y, 2);                               % each trial centred on held-out conds
        total = pair_sum(Y);
        den = den + total;
        if strcmp(family, 'truncation')
            o = base; o.criterion = 'variance';
            fit = psn(data(:, train, :), o);
            B = fit.fullbasis;                            % PSN's ordering
            C = reshape(B' * reshape(Y, size(Y, 1), []), size(B, 2), numel(test), ntrials);
            g = sum(sum(C, 3) .^ 2, 2) - sum(sum(C .^ 2, 3), 2);   % per-dimension pair sums
            n_f = total - [0; cumsum(g)];                 % (I - P_K) for K = 0..ndims
            if isempty(num), num = n_f; else, num = num + n_f; end
        else
            o = base; o.criterion = 'wiener';
            fit = psn(data(:, train, :), o);
            Dw = fit.denoiser';                           % PSN applies denoiser'
            DY = reshape(Dw * reshape(Y, size(Y, 1), []), size(Y));
            cross = cross + sum(sum(sum(DY, 3) .* sum(Y, 3))) - sum(DY(:) .* Y(:));  % <D y_i, y_j>
            out = out + pair_sum(DY);                                              % <D y_i, D y_j>
        end
    end

    cv = struct('lost', [], 'cross', [], 'out', [], 'signal_ss', den, 'nfolds', nfolds);
    cv.folds = folds;
    if den <= 0
        return;
    end
    if strcmp(family, 'truncation')
        cv.lost = num / den;
        return;
    end
    c = cross / den; o = out / den;
    if ~(c >= 0 && c <= 1 && o >= 0 && o <= 1)        % impossible values: too little signal
        return;
    end
    cv.lost = wiener_lost(1, c, o, 'bias');
    cv.cross = c; cv.out = o;
end

function folds = make_folds(nconds, nfolds, seed)
% Random partition into near-equal folds; the first mod(nconds, nfolds) folds get one extra.
    order = randperm(RandStream('mt19937ar', 'Seed', seed), nconds);
    sizes = repmat(floor(nconds / nfolds), 1, nfolds);
    sizes(1:mod(nconds, nfolds)) = sizes(1:mod(nconds, nfolds)) + 1;
    edges = [0, cumsum(sizes)];
    folds = cell(1, nfolds);
    for f = 1:nfolds
        folds{f} = sort(order(edges(f) + 1:edges(f + 1)));
    end
end

function s = pair_sum(R)
% Sum over trial pairs i ~= j of <R_i, R_j> for R [dims x conds x trials].
    s = sum(sum(R, 3) .^ 2, 'all') - sum(R .^ 2, 'all');
end
