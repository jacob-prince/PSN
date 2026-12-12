function v = wiener_lost(a, cross, out, metric)
% WIENER_LOST  Variance lost or squared bias of D(a) = (1 - a) I + a D_W.
%
%   v = wiener_lost(a, cross, out, metric) with cross = <D_W s, s> / ||s||^2 and
%   out = ||D_W s||^2 / ||s||^2, using
%   ||D(a) s||^2 / ||s||^2 = (1-a)^2 + 2a(1-a) cross + a^2 out.
%   <metric> is 'variance' (signal variance lost, the default) or 'bias'.
%   Mirrors psn/utilities/calibrate/crossval_signal_lost.py.

    if nargin < 4 || isempty(metric), metric = 'variance'; end
    if strcmp(metric, 'bias')
        v = a ^ 2 * (1 - 2 * cross + out);
    else
        v = 1 - ((1 - a) ^ 2 + 2 * a * (1 - a) * cross + a ^ 2 * out);
    end
end
