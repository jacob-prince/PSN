function ax = plot_tradeoff(results, figurepath)
% PLOT_TRADEOFF  Estimated signal distortion against estimated error removed.
%
%   ax = plot_tradeoff(results, figurepath)
%
% Plots error removed (y) against signal distortion (x) along the knob, both in
% percent, with the chosen operating point marked. The trial average sits at (0, 0).
% The solid line is the cross-validated estimate when available; the dashed line is
% the analytic estimate from GSN's covariances. The shaded band is the 95% interval
% (1.96 standard errors) of the cross-validated distortion along the curve, and the
% bars at the operating point are the 95% intervals of both estimates. If <figurepath>
% is given the figure is saved there and closed.

    if nargin < 2, figurepath = []; end
    tr = results.tradeoff;
    op = results.operating_point;
    if isempty(figurepath)
        fig = figure('Color', 'w');
    else
        fig = figure('Color', 'w', 'Visible', 'off');
    end
    ax = axes(fig); hold(ax, 'on');
    names = {'crossval', 'analytic'};
    styles = {'-', '--'};
    labels = {'Cross-validated', 'Analytic (GSN)'};
    h = []; leg = {}; ys = 0;
    est = [];
    if ~strcmp(op.source, 'none'), est = op.(op.source); end
    xmax = 10;
    if ~isempty(est), xmax = max(4 * 100 * est.distortion, 10); end
    for i = 1:2
        c = tr.(names{i});
        if isempty(c), continue; end
        col = 0.6 * [1 1 1];
        if strcmp(names{i}, op.source), col = 0.2 * [1 1 1]; end
        h(end + 1) = plot(ax, 100 * c.distortion, 100 * c.error_removed, styles{i}, ...
                          'Color', col, 'LineWidth', 1.5); %#ok<AGROW>
        leg{end + 1} = labels{i}; %#ok<AGROW>
        y = 100 * c.error_removed(100 * c.distortion <= xmax);
        ys = [ys; y(isfinite(y))]; %#ok<AGROW>
    end
    if ~isempty(tr.crossval) && ~isempty(tr.crossval_se)
        x = 100 * tr.crossval.distortion; y = 100 * tr.crossval.error_removed;
        w = 196 * tr.crossval_se.distortion;
        ok = isfinite(x) & isfinite(y) & isfinite(w);
        hb = fill(ax, [x(ok) - w(ok); flipud(x(ok) + w(ok))], [y(ok); flipud(y(ok))], 0.2 * [1 1 1], ...
                  'FaceAlpha', 0.15, 'EdgeColor', 'none');
        uistack(hb, 'bottom');
        h(end + 1) = hb; leg{end + 1} = '95% interval';
    end
    h(end + 1) = plot(ax, 0, 0, 'o', 'Color', 0.5 * [1 1 1], 'MarkerFaceColor', 0.5 * [1 1 1]);
    leg{end + 1} = 'Trial average';
    if ~isempty(est)
        if strcmp(results.method, 'shrinkage')
            kl = sprintf('blend %.2f', results.knob);
        else
            kl = sprintf('%d dims', results.knob);
        end
        red = [0.84 0.15 0.16];
        if strcmp(op.source, 'crossval') && ~isempty(op.crossval_se)
            errorbar(ax, 100 * est.distortion, 100 * est.error_removed, ...
                     196 * op.crossval_se.error_removed, 196 * op.crossval_se.error_removed, ...
                     196 * op.crossval_se.distortion, 196 * op.crossval_se.distortion, ...
                     'LineStyle', 'none', 'Color', red, 'LineWidth', 1.2, 'CapSize', 4);
        end
        h(end + 1) = plot(ax, 100 * est.distortion, 100 * est.error_removed, 'o', ...
                          'Color', red, 'MarkerFaceColor', red, 'MarkerSize', 8);
        bl = 'Custom-basis';
        if ischar(results.opt_used.basis)
            if strcmp(results.opt_used.basis, 'snr'), bl = 'SNR'; else, bl = 'Signal-PC'; end
        end
        leg{end + 1} = sprintf('%s %s (%s)', bl, results.method, kl);
        xlim(ax, [-0.02 * xmax, xmax]);
        ylim(ax, [min(ys) - 5, max(ys) + 5]);
    end
    xlabel(ax, 'Signal distortion (% of signal variance)');
    ylabel(ax, 'Error removed (% of trial-average error)');
    legend(ax, h, leg, 'Box', 'off', 'Location', 'best');
    box(ax, 'off');
    if ~isempty(figurepath)
        exportgraphics(fig, figurepath, 'Resolution', 200);
        close(fig);
    end
end
