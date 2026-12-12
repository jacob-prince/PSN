function out = tradeoff_curves(method, terms, knob)
% TRADEOFF_CURVES  Distortion, tuning, gain, noise and error removed at each knob value.
%
%   out = tradeoff_curves(method, terms, knob)
%
% Everything is a fraction of the signal variance ||s||^2:
%   .distortion     ||(D - I) s||^2 / ||s||^2
%   .tuning         1 - max(<D s, s>, 0)^2 / (||D s||^2 ||s||^2), the part that no
%                   positive overall rescaling of D s removes (a sign reversal is not a
%                   gain change)
%   .gain           distortion - tuning
%   .noise          noise variance left in the denoised trial average
%   .error_removed  1 - (distortion + noise) / (noise in the trial average); if the
%                   trial average has no estimated noise (below 1e-12 of the signal
%                   variance), -(distortion + noise)
%
% <terms> for 'shrinkage', D(a) = (1 - a) I + a D_full with E = D_full - I:
%   .p = ||E s||^2, .q = -<E s, s>, .n0 .n1 .n2 = noise in <y, y>, <E y, y>, <E y, E y>
% <terms> for 'truncation', D_K keeping the first K dimensions, K = 0 .. ndims:
%   .c = <D_K s, s>, .o = ||D_K s||^2, .noise, and .n0 the trial-average noise
% <knob> is a column of blends a, or of dimension counts K.

    knob = knob(:);
    if strcmp(method, 'shrinkage')
        c = 1 - knob * terms.q;
        o = 1 - 2 * knob * terms.q + knob .^ 2 * terms.p;
        noise = terms.n0 + 2 * knob * terms.n1 + knob .^ 2 * terms.n2;
    else
        c = terms.c(knob + 1);
        o = terms.o(knob + 1);
        noise = terms.noise(knob + 1);
    end
    out.distortion = 1 - 2 * c + o;
    out.tuning = ones(size(o));
    out.tuning(o > 0) = 1 - max(c(o > 0), 0) .^ 2 ./ o(o > 0);
    out.gain = out.distortion - out.tuning;
    out.noise = noise;
    if terms.n0 > 1e-12      % below this fraction of signal variance counts as no noise
        out.error_removed = 1 - (out.distortion + noise) / terms.n0;
    else
        out.error_removed = -(out.distortion + noise);
    end
end
