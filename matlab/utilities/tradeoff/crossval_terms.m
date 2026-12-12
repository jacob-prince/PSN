function terms = crossval_terms(data, method, fit, labels)
% CROSSVAL_TERMS  Terms of the distortion and noise curves from held-out conditions.
%
%   terms = crossval_terms(data, method, fit, labels)
%
% For each fold of conditions, [V, Vinv, w] = fit(training data) gives the basis
% (columns), its dual (rows) and the full shrinkage weights. On the held-out
% conditions, products of different trials estimate signal and products of the same
% trial estimate signal plus noise. The sums are pooled over folds.
%
% Returns a struct (see tradeoff_curves), or [] if no signal is detectable.

    t = size(data, 3);
    acc = [];
    folds = unique(labels);
    for f = folds(:)'
        test = labels == f;
        Y = data(:, test, :);
        Y = Y - mean(Y, 2);
        [V, Vinv, w] = fit(data(:, ~test, :));
        [yy_cross, yy_same] = sums(Y, Y);
        if strcmp(method, 'shrinkage')
            E = apply(((V .* w') * Vinv), Y) - Y;
            [ey_cross, ey_same] = sums(E, Y);
            [ee_cross, ee_same] = sums(E, E);
            part = {yy_cross, yy_same, ey_cross, ey_same, ee_cross, ee_same};
        else
            C = apply(Vinv, Y);                      % coefficients
            B = apply(V', Y);
            Cs = sum(C, 3);
            c_same = sum(sum(C .* B, 3), 2);
            c_cross = sum(Cs .* sum(B, 3), 2) - c_same;
            G = V' * V;
            C2 = reshape(C, size(C, 1), []);
            X_same = C2 * C2';
            X_cross = Cs * Cs' - X_same;
            part = {yy_cross, yy_same, [0; cumsum(c_cross)], leading(G .* X_cross), ...
                    leading(G .* X_same)};
        end
        if isempty(acc)
            acc = part;
        else
            acc = cellfun(@plus, acc, part, 'UniformOutput', false);
        end
    end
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
