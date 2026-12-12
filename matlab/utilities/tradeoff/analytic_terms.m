function terms = analytic_terms(method, cSb, cNb, t, V, Vinv, w)
% ANALYTIC_TERMS  Terms of the distortion and noise curves from GSN's covariances.
%
% The same struct as crossval_terms, with no held-out data. [] if trace(cSb) <= 0.

    trS = trace(cSb);
    if trS <= 0
        terms = [];
        return;
    end
    terms.n0 = trace(cNb) / t / trS;
    if strcmp(method, 'shrinkage')
        E = (V .* w') * Vinv - eye(size(V, 1));
        terms.p = sum(sum((E * cSb) .* E)) / trS;
        terms.q = -sum(sum(E .* cSb)) / trS;
        terms.n1 = sum(sum(E .* cNb)) / t / trS;
        terms.n2 = sum(sum((E * cNb) .* E)) / t / trS;
    else
        G = V' * V;
        leading = @(H) [0; diag(cumsum(cumsum(H, 1), 2))];
        terms.c = [0; cumsum(sum((Vinv * cSb) .* V', 2))] / trS;
        terms.o = leading(G .* (Vinv * cSb * Vinv')) / trS;
        terms.noise = leading(G .* (Vinv * cNb * Vinv')) / t / trS;
    end
end
