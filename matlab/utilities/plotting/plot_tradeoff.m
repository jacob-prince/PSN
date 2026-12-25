function ax = plot_tradeoff(results, figurepath, ax)
% PLOT_TRADEOFF  Estimated recovery against estimated signal distortion.
%
%   ax = plot_tradeoff(results, figurepath, ax)
%
% Plots recovery (y: the R^2 of the denoised trial average with the signal,
% 1 - (distortion + noise left)) against signal distortion (x, in percent of signal
% variance) along the knob, with the chosen operating point marked. The trial average
% sits at zero distortion, at its own recovery.
% The thick solid line is the chosen denoiser: the cross-validated estimate when
% available, with the analytic estimate from GSN's covariances dashed, and a shaded 95%
% interval (1.96 standard errors) of the cross-validated distortion along the curve. With
% results.comparison, the other standard denoisers are drawn as thin lines. Every
% denoiser has a marker at the setting it would use for the budget, with bars for the 95%
% intervals of both estimates there. If <figurepath> is given the figure is saved there
% and closed. <ax> (optional) draws into existing axes. The legend sits inside the axes,
% in a band below the curves that is kept clear of them.

    if nargin < 2, figurepath = []; end
    own = nargin < 3 || isempty(ax);
    st = psn_style();
    tr = results.tradeoff;
    op = results.operating_point;
    if own
        vis = 'on';
        if ~isempty(figurepath), vis = 'off'; end
        fig = figure('Color', 'w', 'Visible', vis, 'Units', 'centimeters', 'Position', [2 2 11 8]);
        ax = axes(fig, 'Position', [0.12 0.14 0.84 0.8]);
    end
    hold(ax, 'on');
    keys = fieldnames(st.colors);
    mine = '';
    color = st.custom;
    if ischar(results.opt_used.basis)
        mine = [results.opt_used.basis '_' results.method];
        color = st.colors.(mine);
    end
    est = [];
    if ~strcmp(op.source, 'none'), est = op.(op.source); end
    xmax = 10;
    if ~isempty(est), xmax = max(4 * 100 * est.distortion, 10); end
    if ~strcmp(op.source, 'none'), main = tr.(op.source);
    elseif ~isempty(tr.crossval), main = tr.crossval;
    else, main = tr.analytic; end
    mainname = sprintf('%s (%s)', method_name(results, st), knob_text(results.method, results.knob));

    h = gobjects(0); leg = {}; ys = []; avg = [];             % avg: recovery of the trial average (the same for every denoiser)
    for i = 1:numel(keys)
        if strcmp(keys{i}, mine)
            if isempty(main), continue; end
            h(end + 1) = plot(ax, 100 * main.distortion, main.recovery, '-', ...
                              'Color', color, 'LineWidth', 2); %#ok<AGROW>
            leg{end + 1} = mainname; %#ok<AGROW>
            if isempty(avg), avg = main.trial_average_recovery(1); end
            ys = [ys; visible(main, xmax)]; %#ok<AGROW>
            continue;
        end
        if isempty(results.comparison), continue; end
        entry = results.comparison.(keys{i});
        c = entry.crossval;
        if isempty(c), c = entry.analytic; end
        if isempty(c), continue; end
        col = st.colors.(keys{i});
        h(end + 1) = plot(ax, 100 * c.distortion, c.recovery, '-', 'Color', col, 'LineWidth', 1); %#ok<AGROW>
        if isempty(avg), avg = c.trial_average_recovery(1); end
        label = st.names.(keys{i});
        pt = entry.operating_point;
        if ~isempty(pt.knob)
            at = pt.crossval; se = pt.crossval_se;
            if isempty(at), at = pt.analytic; se = []; end
            point(ax, at, se, col, 4);
            parts = strsplit(keys{i}, '_');
            label = sprintf('%s (%s)', label, knob_text(parts{2}, pt.knob));
        end
        leg{end + 1} = label; %#ok<AGROW>
        ys = [ys; visible(c, xmax)]; %#ok<AGROW>
    end
    if isempty(mine) && ~isempty(main)                   % custom basis
        h(end + 1) = plot(ax, 100 * main.distortion, main.recovery, '-', 'Color', color, 'LineWidth', 2);
        leg{end + 1} = mainname;
        if isempty(avg), avg = main.trial_average_recovery(1); end
        ys = [ys; visible(main, xmax)];
    end
    if ~isempty(tr.analytic) && ~isempty(tr.crossval) && strcmp(op.source, 'crossval')
        h(end + 1) = plot(ax, 100 * tr.analytic.distortion, tr.analytic.recovery, ':', ...
                          'Color', color, 'LineWidth', 1);
        leg{end + 1} = 'Analytic estimate (GSN)';
        ys = [ys; visible(tr.analytic, xmax)];
    end
    if ~isempty(tr.crossval) && ~isempty(tr.crossval_se)
        x = 100 * tr.crossval.distortion; y = tr.crossval.recovery;
        w = 196 * tr.crossval_se.distortion;
        ok = isfinite(x) & isfinite(y) & isfinite(w);
        hb = fill(ax, [x(ok) - w(ok); flipud(x(ok) + w(ok))], [y(ok); flipud(y(ok))], color, ...
                  'FaceAlpha', 0.18, 'EdgeColor', 'none');
        uistack(hb, 'bottom');
        h(end + 1) = hb; leg{end + 1} = '95% interval';
    end
    if ~isempty(avg)
        h(end + 1) = plot(ax, 0, avg, 's', 'Color', 0.3 * [1 1 1], 'MarkerFaceColor', st.trial_average, 'MarkerSize', 5);
        leg{end + 1} = 'Trial average';
        ys = [ys; avg];
    else
        ys = [ys; 1];
    end
    if ~isempty(est)
        se = [];
        if strcmp(op.source, 'crossval'), se = op.crossval_se; end
        point(ax, est, se, color, 6);
    end
    room = 0.36;                                         % share of the height kept free below the curves for the legend
    pad = 0.05 * max(max(ys) - min(ys), 0.1);
    lo = min(ys) - pad; hi = max(ys) + pad;
    if ~isempty(op.budget) && strcmp(op.metric, 'total')
        h(end + 1) = plot(ax, 100 * op.budget * [1 1], [lo hi], ':', 'Color', 0.5 * [1 1 1], 'LineWidth', 0.6);
        leg{end + 1} = sprintf('Distortion budget (%g%%)', 100 * op.budget);
    end
    if lo < 0, plot(ax, [-0.03 * xmax, xmax], [0 0], '-', 'Color', 0.7 * [1 1 1], 'LineWidth', 0.5); end
    xlim(ax, [-0.03 * xmax, xmax]);
    ylim(ax, [lo - (hi - lo) * room / (1 - room), hi]);
    yticks(ax, psn_ticks(lo, hi, 6));
    step = max(1, round(xmax / 4 / 5) * 5);
    if xmax <= 12, step = 2; end
    xticks(ax, 0:step:xmax);
    psn_style(ax);
    ax.YGrid = 'on';
    xlabel(ax, 'Signal distortion (% of signal variance)', 'FontSize', st.fs_label);
    ylabel(ax, 'Recovery (R^2)', 'FontSize', st.fs_label);
    lg = legend(ax, h, leg, 'Box', 'off', 'FontSize', st.fs_legend, 'AutoUpdate', 'off', ...
                'NumColumns', 2, 'Location', 'south');
    lg.ItemTokenSize = [12 6];
    if own && ~isempty(figurepath)
        exportgraphics(fig, figurepath, 'Resolution', 300);
        close(fig);
    end
end

function point(ax, at, se, col, sz)
    if ~isempty(se)
        errorbar(ax, 100 * at.distortion, at.recovery, ...
                 1.96 * se.recovery, 1.96 * se.recovery, 196 * se.distortion, 196 * se.distortion, ...
                 'LineStyle', 'none', 'Color', col, 'LineWidth', 0.8, 'CapSize', 3);
    end
    plot(ax, 100 * at.distortion, at.recovery, 'o', 'Color', 'w', ...
         'MarkerFaceColor', col, 'MarkerSize', sz, 'LineWidth', 0.6);
end

function y = visible(c, xmax)
    y = c.recovery(100 * c.distortion <= xmax);
    y = y(isfinite(y));
end

function s = knob_text(method, knob)
    if strcmp(method, 'shrinkage'), s = sprintf('blend %.2f', knob); else, s = sprintf('%d dims', knob); end
end

function s = method_name(results, st)
    if ischar(results.opt_used.basis)
        s = st.names.([results.opt_used.basis '_' results.method]);
    else
        s = ['Custom-basis ' results.method];
    end
end
