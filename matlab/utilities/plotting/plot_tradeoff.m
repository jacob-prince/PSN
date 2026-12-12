function ax = plot_tradeoff(results, figurepath, ax)
% PLOT_TRADEOFF  Estimated signal distortion against estimated error removed.
%
%   ax = plot_tradeoff(results, figurepath, ax)
%
% Plots error removed (y) against signal distortion (x) along the knob, both in
% percent, with the chosen operating point marked. The trial average sits at (0, 0).
% The thick solid line is the chosen denoiser: the cross-validated estimate when
% available, with the analytic estimate from GSN's covariances dashed. The shaded band
% is the 95% interval (1.96 standard errors) of the cross-validated distortion along the
% curve, and the bars at the operating point are the 95% intervals of both estimates.
% With results.comparison, the other standard denoisers are drawn as thin lines with the
% setting each would use for the same budget. If <figurepath> is given the figure is
% saved there and closed. <ax> (optional) draws into existing axes instead.

    if nargin < 2, figurepath = []; end
    own = nargin < 3 || isempty(ax);
    tr = results.tradeoff;
    op = results.operating_point;
    if own
        if isempty(figurepath)
            fig = figure('Color', 'w');
        else
            fig = figure('Color', 'w', 'Visible', 'off');
        end
        ax = axes(fig);
    end
    hold(ax, 'on');
    keys = {'signal_truncation', 'signal_shrinkage', 'snr_truncation', 'snr_shrinkage'};
    names = {'Signal-PC truncation', 'Signal-PC shrinkage', 'SNR truncation', 'SNR shrinkage'};
    colors = [0.12 0.47 0.71; 0.17 0.63 0.17; 1.00 0.50 0.05; 0.84 0.15 0.16];
    mine = '';
    color = [0 0 0];
    if ischar(results.opt_used.basis)
        mine = [results.opt_used.basis '_' results.method];
        color = colors(strcmp(keys, mine), :);
    end
    est = [];
    if ~strcmp(op.source, 'none'), est = op.(op.source); end
    xmax = 10;
    if ~isempty(est), xmax = max(4 * 100 * est.distortion, 10); end
    main = [];
    if ~strcmp(op.source, 'none'), main = tr.(op.source);
    elseif ~isempty(tr.crossval), main = tr.crossval;
    else, main = tr.analytic; end

    h = gobjects(0); leg = {}; ys = 0;
    for i = 1:4
        if strcmp(keys{i}, mine)
            if isempty(main), continue; end
            h(end + 1) = plot(ax, 100 * main.distortion, 100 * main.error_removed, '-', ...
                              'Color', color, 'LineWidth', 2.2); %#ok<AGROW>
            leg{end + 1} = sprintf('%s (%s)', names{i}, knob_text(results.method, results.knob)); %#ok<AGROW>
            ys = [ys; visible(main, xmax)]; %#ok<AGROW>
            continue;
        end
        if isempty(results.comparison), continue; end
        entry = results.comparison.(keys{i});
        c = entry.crossval;
        if isempty(c), c = entry.analytic; end
        if isempty(c), continue; end
        h(end + 1) = plot(ax, 100 * c.distortion, 100 * c.error_removed, '-', ...
                          'Color', colors(i, :), 'LineWidth', 1); %#ok<AGROW>
        label = names{i};
        pt = entry.operating_point;
        if ~isempty(pt.knob)
            at = pt.crossval;
            if isempty(at), at = pt.analytic; end
            plot(ax, 100 * at.distortion, 100 * at.error_removed, 'o', 'Color', colors(i, :), ...
                 'MarkerFaceColor', colors(i, :), 'MarkerSize', 4.5);
            parts = strsplit(keys{i}, '_');
            label = sprintf('%s (%s)', label, knob_text(parts{2}, pt.knob));
        end
        leg{end + 1} = label; %#ok<AGROW>
        ys = [ys; visible(c, xmax)]; %#ok<AGROW>
    end
    if isempty(mine) && ~isempty(main)                   % custom basis
        h(end + 1) = plot(ax, 100 * main.distortion, 100 * main.error_removed, '-', ...
                          'Color', color, 'LineWidth', 2.2);
        leg{end + 1} = sprintf('Custom-basis %s (%s)', results.method, knob_text(results.method, results.knob));
        ys = [ys; visible(main, xmax)];
    end
    if ~isempty(tr.analytic) && ~strcmp(op.source, 'analytic') && ~isempty(tr.crossval)
        h(end + 1) = plot(ax, 100 * tr.analytic.distortion, 100 * tr.analytic.error_removed, '--', ...
                          'Color', color, 'LineWidth', 1);
        leg{end + 1} = 'Analytic estimate (GSN)';
        ys = [ys; visible(tr.analytic, xmax)];
    end
    if ~isempty(tr.crossval) && ~isempty(tr.crossval_se)
        x = 100 * tr.crossval.distortion; y = 100 * tr.crossval.error_removed;
        w = 196 * tr.crossval_se.distortion;
        ok = isfinite(x) & isfinite(y) & isfinite(w);
        hb = fill(ax, [x(ok) - w(ok); flipud(x(ok) + w(ok))], [y(ok); flipud(y(ok))], color, ...
                  'FaceAlpha', 0.15, 'EdgeColor', 'none');
        uistack(hb, 'bottom');
        h(end + 1) = hb; leg{end + 1} = '95% interval';
    end
    h(end + 1) = plot(ax, 0, 0, 'o', 'Color', 0.5 * [1 1 1], 'MarkerFaceColor', 0.5 * [1 1 1]);
    leg{end + 1} = 'Trial average';
    if ~isempty(est)
        if strcmp(op.source, 'crossval') && ~isempty(op.crossval_se)
            errorbar(ax, 100 * est.distortion, 100 * est.error_removed, ...
                     196 * op.crossval_se.error_removed, 196 * op.crossval_se.error_removed, ...
                     196 * op.crossval_se.distortion, 196 * op.crossval_se.distortion, ...
                     'LineStyle', 'none', 'Color', color, 'LineWidth', 1.2, 'CapSize', 4);
        end
        plot(ax, 100 * est.distortion, 100 * est.error_removed, 'o', 'Color', 'w', ...
             'MarkerFaceColor', color, 'MarkerSize', 9);
    end
    if ~isempty(op.budget) && strcmp(op.metric, 'total')
        xline(ax, 100 * op.budget, ':', 'Color', 0.5 * [1 1 1]);
    end
    lo = min(ys) - 5; hi = max(ys) + 5;
    xlim(ax, [-0.02 * xmax, xmax]);
    ylim(ax, [lo - 0.55 * (hi - lo), hi]);               % room for the legend under the curves
    yt = yticks(ax); yticks(ax, yt(yt >= lo & yt <= hi));
    xlabel(ax, 'Signal distortion (% of signal variance)');
    ylabel(ax, 'Error removed (% of trial-average error)');
    legend(ax, h, leg, 'Box', 'off', 'Location', 'southeast', 'FontSize', 7);
    box(ax, 'off');
    if own && ~isempty(figurepath)
        exportgraphics(fig, figurepath, 'Resolution', 200);
        close(fig);
    end
end

function y = visible(c, xmax)
    y = 100 * c.error_removed(100 * c.distortion <= xmax);
    y = y(isfinite(y));
end

function s = knob_text(method, knob)
    if strcmp(method, 'shrinkage'), s = sprintf('blend %.2f', knob); else, s = sprintf('%d dims', knob); end
end
