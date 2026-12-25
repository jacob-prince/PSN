function t = psn_ticks(lo, hi, nmax)
% PSN_TICKS  At most nmax round tick values in [lo, hi].
%
%   t = psn_ticks(lo, hi, nmax)
%
% Steps of 1, 2 or 5 times a power of ten. The Python figures use the same rule
% (style.ticks), so both draw the same ticks.

    if ~(isfinite(lo) && isfinite(hi) && hi > lo), t = lo; return; end
    p = 10 ^ floor(log10((hi - lo) / nmax));
    for m = [1 2 5 10 20 50]
        step = m * p;
        first = ceil(lo / step - 1e-9); last = floor(hi / step + 1e-9);
        if last - first + 1 <= nmax, break; end
    end
    t = round((first:last) * step, 12) + 0;      % + 0: no negative zero
end
