function ax = plot_tradeoff(results, figurepath)
% PLOT_TRADEOFF  Estimated signal distortion against estimated error removed.
%
%   ax = plot_tradeoff(results, figurepath)
%
% Plots error removed (y) against signal distortion (x) along the knob, both in
% percent, with the chosen operating point marked. The trial average sits at (0, 0).
% The solid line is the cross-validated estimate when available; the dashed line is
% the analytic estimate from GSN's covariances. If <figurepath> is given the figure
% is saved there and closed.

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
    h(end + 1) = plot(ax, 0, 0, 'o', 'Color', 0.5 * [1 1 1], 'MarkerFaceColor', 0.5 * [1 1 1]);
    leg{end + 1} = 'Trial average';
    if ~isempty(est)
        if strcmp(results.method, 'shrinkage')
            kl = sprintf('blend %.2f', results.knob);
        else
            kl = sprintf('%d dims', results.knob);
        end
        red = [0.84 0.15 0.16];
        h(end + 1) = plot(ax, 100 * est.distortion, 100 * est.error_removed, 'o', ...
                          'Color', red, 'MarkerFaceColor', red, 'MarkerSize', 8);
        leg{end + 1} = sprintf('PSN %s (%s)', results.method, kl);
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
