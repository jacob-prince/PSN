function [terms, loo, kept] = crossval_terms(data, specs, fit, labels)
% CROSSVAL_TERMS  Terms of the distortion and noise curves from held-out conditions.
%
%   [terms, loo, kept] = crossval_terms(data, specs, fit, labels)
%
% Measures one or more denoisers on the same folds. <specs> is a cell array of
% {method, basis key} pairs. For each fold of conditions, fits = fit(training data) is a
% struct with one field per basis key, each a struct with V (basis columns), Vinv (its
% dual, rows) and Dfull (the full shrinkage filter). The held-out conditions are
% centered by the training mean of each unit, as new data would be. Products of
% different trials then estimate signal and products of the same trial estimate signal
% plus noise. The sums are pooled over folds. This assumes noise that is independent
% across trials and conditions; noise shared between training and held-out conditions
% (e.g. run effects) is counted as signal.
%
% Returns cell arrays with one entry per spec: <terms>, a struct (see tradeoff_curves), or
% [] if no signal is detectable, and <loo>, for jackknife standard errors: one cell per fold with at least two blocks
% (up to 4 blocks per fold, by position), holding the same struct computed with each of
% the fold's blocks left out. The fold's remaining blocks are scaled up to the fold's
% size, so that leaving a block out does not change how much each fold (each fitted
% filter) counts. <loo> is empty if no fold has two blocks or a block cannot be left out.

    t = size(data, 3);
    nblocks = 4;       % held-out conditions of each fold are split into this many blocks
    nspec = numel(specs);
    kept = repmat({{}}, 1, nspec);     % per spec and fold: what crossfit needs (see crossfit.m)
    allparts = repmat({{}}, 1, nspec); fold_of = []; sz = [];
    folds = unique(labels);
    for f = folds(:)'
        test = find(labels == f);
        train = data(:, labels ~= f, :);
        fits = fit(train);
        mu = mean(train, [2 3]);                         % centered as new data would be
        nb = min(nblocks, numel(test));
        blocks = cell(1, nb);
        for b = 0:nb - 1
            blocks{b + 1} = data(:, test(mod(0:numel(test) - 1, nb) == b), :) - mu;
            fold_of(end + 1) = f; %#ok<AGROW>
            sz(end + 1) = size(blocks{b + 1}, 2); %#ok<AGROW>
        end
        ybar = mean(data(:, test, :) - mu, 3);           % held-out trial average, training mean removed
        for k = 1:nspec
            method = specs{k}{1};
            fb = fits.(specs{k}{2});
            V = fb.V; Vinv = fb.Vinv; Dfull = fb.Dfull;
            if strcmp(method, 'shrinkage')
                kept{k}{end + 1} = struct('test', test, 'mu', mu, 'full', Dfull * ybar);
            else
                kept{k}{end + 1} = struct('test', test, 'mu', mu, 'V', V, 'coef', Vinv * ybar);
                G = V' * V;
            end
            for b = 1:nb
                Y = blocks{b};
                [yy_cross, yy_same] = sums(Y, Y);
                if strcmp(method, 'shrinkage')
                    E = apply(Dfull, Y) - Y;
                    [ey_cross, ey_same] = sums(E, Y);
                    [ee_cross, ee_same] = sums(E, E);
                    part = {yy_cross, yy_same, ey_cross, ey_same, ee_cross, ee_same};
                else
                    C = apply(Vinv, Y);                      % coefficients
                    B = apply(V', Y);
                    Cs = sum(C, 3);
                    c_same = sum(sum(C .* B, 3), 2);
                    c_cross = sum(Cs .* sum(B, 3), 2) - c_same;
                    C2 = reshape(C, size(C, 1), []);
                    X_same = C2 * C2';
                    X_cross = Cs * Cs' - X_same;
                    part = {yy_cross, yy_same, [0; cumsum(c_cross)], leading(G .* X_cross), ...
                            leading(G .* X_same)};
                end
                allparts{k}{end + 1} = part;
            end
        end
    end
    terms = cell(1, nspec); loo = cell(1, nspec);
    for k = 1:nspec
        [terms{k}, loo{k}] = pool(specs{k}{1}, allparts{k}, fold_of, sz, folds, t);
    end
end

function [terms, loo] = pool(method, parts, fold_of, sz, folds, t)
% Terms and leave-one-block-out terms from the per-block sums of one denoiser
    total = parts{1};
    for i = 2:numel(parts)
        total = cellfun(@plus, total, parts{i}, 'UniformOutput', false);
    end
    terms = finish(total, method, t);
    loo = {};
    if isempty(terms), return; end
    plus_ = @(a, b) cellfun(@plus, a, b, 'UniformOutput', false);
    for f = folds(:)'
        idx = find(fold_of == f);
        if numel(idx) < 2, continue; end
        n_f = sum(sz(idx));
        fold_sum = parts{idx(1)};
        for i = idx(2:end), fold_sum = plus_(fold_sum, parts{i}); end
        reps = cell(1, numel(idx));
        for k = 1:numel(idx)                 % leave block k out, keep the fold's weight
            scale = n_f / (n_f - sz(idx(k)));
            acc = cellfun(@(tot, fs, p) tot - fs + (fs - p) * scale, total, fold_sum, parts{idx(k)}, ...
                          'UniformOutput', false);
            reps{k} = finish(acc, method, t);
            if isempty(reps{k}), loo = {}; return; end
        end
        loo{end + 1} = reps; %#ok<AGROW>
    end
end

function terms = finish(acc, method, t)
    sig = acc{1} / (t * (t - 1));
    if sig <= 0
        terms = [];
        return;
    end
    noise = @(cross, same) (same / t - cross / (t * (t - 1))) / t;
    terms.n0 = noise(acc{1}, acc{2}) / sig;
    if strcmp(method, 'shrinkage')
        terms.p = acc{5} / acc{1};
        terms.q = -acc{3} / acc{1};
        terms.n1 = noise(acc{3}, acc{4}) / sig;
        terms.n2 = noise(acc{5}, acc{6}) / sig;
    else
        terms.c = acc{3} / acc{1};
        terms.o = acc{4} / acc{1};
        terms.noise = noise(acc{4}, acc{5}) / sig;
    end
end

function Z = apply(M, Y)
% M * each trial of Y
    Z = reshape(M * reshape(Y, size(Y, 1), []), size(M, 1), size(Y, 2), size(Y, 3));
end

function [cross, same] = sums(A, B)
% Sums of <A_i, B_j> over trials i ~= j and i == j
    same = sum(A(:) .* B(:));
    cross = sum(sum(sum(A, 3) .* sum(B, 3))) - same;
end

function v = leading(H)
% Sum of each leading K x K block of H, for K = 0 .. ndims
    v = [0; diag(cumsum(cumsum(H, 1), 2))];
end
