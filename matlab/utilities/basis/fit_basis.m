function [V, Vinv, w, s, n, Dfull] = fit_basis(cSb, cNb, t, basis)
% FIT_BASIS  Basis, dual basis and shrinkage weights for a PSN denoiser.
%
%   [V, Vinv, w, s, n, Dfull] = fit_basis(cSb, cNb, t, basis)
%
% Every PSN denoiser is D = V * diag(weights) * Vinv.
%
% <basis> is 'signal' (eigenvectors of the signal covariance cSb), 'snr'
% (generalized eigenvectors of cSb against cSb + cNb/t, the directions ordered by
% signal-to-noise ratio) or a [nunits x d] matrix with orthonormal columns.
%
% Returns V [nunits x d] (columns, ordered by signal variance), Vinv [d x nunits],
% w [d x 1] (the full shrinkage weights, signal / (signal + noise/t) in each
% dimension), the signal and noise variance of each dimension, s and n [d x 1], and
% the full shrinkage filter Dfull = V * diag(w) * Vinv [nunits x nunits].
%
% The SNR eigenbasis whitens with W = cSb + cNb/t plus a small ridge (1e-10 x its
% mean eigenvalue); its weights are the eigenvalues of the whitened signal covariance,
% so V * diag(w) * Vinv = cSb / W, the Wiener filter. Dfull is computed by a direct
% solve, which stays accurate when W is ill-conditioned (the basis vectors themselves
% are then poorly determined). If W is zero the signal basis is used.
%
% Dimensions without signal (as many as cSb has eigenvalues at most 1e-8 of its largest;
% in the SNR basis, the ones with the lowest signal-to-noise ratio) have no order of
% their own, so they are given one: least noise first. In the signal basis that is their
% noise variance; in the SNR basis, where every such dimension has the same noise after
% whitening, it is the variance they carry in the units' own space.

    lam = [];
    if ischar(basis) && strcmp(basis, 'snr') && trace(cSb + cNb / t) > 0
        nu = size(cSb, 1);
        W = cSb + cNb / t;
        ridge = 1e-10 * trace(W) / nu;
        Wr = (W + W') / 2 + ridge * eye(nu);
        [Q, e] = eig(Wr, 'vector');
        e = max(e, ridge);
        Wh = (Q .* sqrt(e)') * Q';
        Wih = (Q ./ sqrt(e)') * Q';
        [lam, U] = eigh_descending_sym(Wih * cSb * Wih, true);
        U = order_null(nnull(eig((cSb + cSb') / 2)), U, Wr);
        V = Wh * U;
        Vinv = U' * Wih;
        Dfull = (Wr \ cSb)';
    else
        if ischar(basis)
            [ev, V] = eigh_descending_sym(cSb);
            V = order_null(nnull(ev), V, cNb);
        else
            V = normalize_orthonormalize_basis(double(basis));
        end
        Vinv = V';
    end
    s = sum((Vinv * cSb) .* Vinv, 2);
    n = sum((Vinv * cNb) .* Vinv, 2);
    if ~ischar(basis)
        [~, order] = sort(-s);          % stable, like numpy's kind='stable'
        V = V(:, order); Vinv = Vinv(order, :); s = s(order); n = n(order);
    end
    if ~isempty(lam)
        w = min(max(lam, 0), 1);
        return;
    end
    sp = max(s, 0);
    den = sp + n / t;
    w = zeros(size(sp));
    w(den > 0) = sp(den > 0) ./ den(den > 0);
    Dfull = (V .* w') * Vinv;
end

function k = nnull(evals)
% How many eigenvalues count as no signal: at most 1e-8 of the largest (GSN floors the
% eigenvalues of its signal covariance near 1e-10 of the largest).
    k = sum(evals <= 1e-8 * max(max(evals), 0));
end

function U = order_null(k, U, A)
% Rotate the last k columns of U (the dimensions without signal) so that they diagonalize
% U0' * A * U0, ascending.
    null = size(U, 2) - k + 1:size(U, 2);
    if numel(null) > 1
        B = U(:, null)' * A * U(:, null);
        [R, d] = eig((B + B') / 2, 'vector');
        [~, o] = sort(d);
        U(:, null) = U(:, null) * R(:, o);
    end
end
