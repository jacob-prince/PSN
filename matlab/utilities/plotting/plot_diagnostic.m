function fig = plot_diagnostic(results, figurepath)
% PLOT_DIAGNOSTIC  The PSN diagnostic figure.
%
%   fig = plot_diagnostic(results, figurepath)
%
% Draws eight panels from a psn result. Top row: GSN's signal and noise covariances (one
% color scale); the signal and trial-average noise variance in each basis dimension with
% the weight the denoiser applies to it; the tradeoff between signal distortion and error
% removed (see plot_tradeoff). Bottom row: the trial-averaged data, the denoised data and
% their difference (unit means removed, one color scale), and the denoiser matrix. If
% <figurepath> is given the figure is saved there and closed.

    if nargin < 2, figurepath = []; end
    st = psn_style();
    g = results.gsn_result;
    denoised = results.denoiseddata - results.unit_means;
    removed = mean(results.residuals, 3, 'omitnan');     % trial average - denoised
    average = denoised + removed;
    [nunits, nconds] = size(average);
    t = size(results.residuals, 3);
    shrink = strcmp(results.method, 'shrinkage');
    bl = 'Custom-basis';
    if ischar(results.opt_used.basis)
        if strcmp(results.opt_used.basis, 'snr'), bl = 'SNR'; else, bl = 'Signal-PC'; end
    end
    if shrink, kl = sprintf('blend %.2f', results.knob); else, kl = sprintf('%d dims', results.knob); end
    setting = sprintf('%s %s, %s', bl, results.method, kl);

    vis = 'on';
    if ~isempty(figurepath), vis = 'off'; end
    W = 180; H = 108;                                    % figure size in mm; panels are placed in mm
    fig = figure('Color', 'w', 'Visible', vis, 'Units', 'centimeters', 'Position', [2 2 W / 10 H / 10]);
    mm = @(x, y, w, h) [x / W, y / H, w / W, h / H];

    % Top row: two square covariances, the spectrum and the tradeoff
    clim_ = limit([g.cSb(:); g.cNb(:)]);
    ax = image_panel(fig, mm(11, 66, 27, 27), g.cSb, 'covariance', clim_, 'Units', false, st);
    ylabel(ax, 'Units', 'FontSize', st.fs_label);
    titles(ax, 'Signal covariance', 'GSN estimate', st);
    ax = image_panel(fig, mm(46, 66, 27, 27), g.cNb, 'covariance', clim_, 'Units', true, st);
    titles(ax, 'Noise covariance', 'GSN estimate, single trial', st);

    pos = mm(93, 66, 31, 27);
    ax = axes(fig, 'Position', pos);
    dims = (1:numel(results.signalvar))';
    hi = max([max(results.signalvar), max(results.noisevar) / t, 1e-12]);
    floor_ = hi * 1e-4;                                  % smaller variances are drawn at the floor
    yyaxis(ax, 'left');
    loglog(ax, dims, max(results.signalvar, floor_), '-', 'Color', st.signal, 'LineWidth', 1.5);
    hold(ax, 'on');
    loglog(ax, dims, max(results.noisevar / t, floor_), '-', 'Color', st.noise, 'LineWidth', 1.5);
    ylim(ax, [floor_, hi * 2]);
    ylabel(ax, 'Variance', 'FontSize', st.fs_label);
    yyaxis(ax, 'right');
    if shrink, applied = 1 - results.knob + results.knob * results.weights; else, applied = results.weights; end
    stairs(ax, dims, applied, '-', 'Color', st.weight, 'LineWidth', 1);
    ylim(ax, [-0.03, 1.03]);
    ylabel(ax, 'Denoiser weight', 'FontSize', st.fs_label);
    psn_style(ax);
    set(ax, 'XScale', 'log', 'YGrid', 'on', 'XMinorTick', 'off', 'YMinorGrid', 'off', 'XGrid', 'off', ...
            'XMinorGrid', 'off', 'XTick', 10 .^ (0:6));
    ax.YAxis(1).Color = 'k'; ax.YAxis(2).Color = 'k';
    xlim(ax, [0.8, numel(dims) * 1.2]);
    xlabel(ax, sprintf('%s dimension', bl), 'FontSize', st.fs_label);
    key = sprintf('{\\color[rgb]{%g %g %g}Signal}   {\\color[rgb]{%g %g %g}Noise / %d trials}   {\\color[rgb]{%g %g %g}Weight}', ...
                  st.signal, st.noise, t, st.weight);
    titles(ax, 'Variance per dimension', key, st);
    ax.Position = pos;

    pos = mm(146, 66, 31, 27);
    ax = axes(fig, 'Position', pos);
    plot_tradeoff(results, [], ax, true);
    xlabel(ax, 'Signal distortion (%)', 'FontSize', st.fs_label);
    ylabel(ax, 'Error removed (%)', 'FontSize', st.fs_label);
    op = results.operating_point;
    if isempty(op.budget), sub = 'No distortion budget';
    else, sub = sprintf('%g%% %s distortion budget', 100 * op.budget, op.metric); end
    titles(ax, 'Distortion tradeoff', sub, st);
    lg = ax.Legend;                                      % one strip between the rows
    set(lg, 'Orientation', 'horizontal', 'NumColumns', 4, 'Units', 'normalized');
    lg.ItemTokenSize = [12 6];
    ax.Position = pos;
    lg.Position(1:2) = [0.5 - lg.Position(3) / 2, 53.5 / H - lg.Position(4) / 2];
    ax.Position = pos;

    % Bottom row: the data before and after, what was removed, and the square denoiser
    dlim = limit(average(:), 0.90);      % tight, so that what was removed is visible on the shared scale
    ax = image_panel(fig, mm(11, 9.5, 30, 30), average, 'data', dlim, 'Conditions', false, st);
    ylabel(ax, 'Units', 'FontSize', st.fs_label);
    titles(ax, 'Trial-averaged data', 'Unit means removed', st);
    ax = image_panel(fig, mm(49, 9.5, 30, 30), denoised, 'data', dlim, 'Conditions', false, st);
    titles(ax, 'Denoised data', setting, st);
    ax = image_panel(fig, mm(87, 9.5, 30, 30), removed, 'data', dlim, 'Conditions', true, st);
    titles(ax, 'Removed', 'Trial average minus denoised', st);
    D = results.denoiser';
    off = D - diag(diag(D));
    ax = image_panel(fig, mm(137, 9.5, 30, 30), D, 'denoiser', limit(off(:)), 'Units', true, st);
    ylabel(ax, 'Units', 'FontSize', st.fs_label);
    titles(ax, 'Denoiser', setting, st);

    annotation(fig, 'textbox', [0 0.935 1 0.05], 'String', ...
               sprintf('PSN denoising, %d units \\times %d conditions \\times %d trials', nunits, nconds, t), ...
               'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', 'EdgeColor', 'none', ...
               'FontName', st.font, 'FontSize', st.fs_fig);
    if ~isempty(figurepath)
        exportgraphics(fig, figurepath, 'Resolution', 300);
        close(fig);
    end
end

function ax = image_panel(fig, pos, M, kind, lim, xl, bar, st)
    maxshow = 1000;                                      % larger matrices are subsampled for display
    [nr, nc] = size(M);
    M = M(1:ceil(nr / maxshow):end, 1:ceil(nc / maxshow):end);
    ax = axes(fig, 'Position', pos);
    imagesc(ax, [0 nc], [0 nr], M, [-lim lim]);
    anchors = st.cmaps.(kind);
    colormap(ax, interp1(linspace(0, 1, size(anchors, 1)), anchors, linspace(0, 1, 256)));
    psn_style(ax);
    line(ax, [0 nc nc], [0 0 nr], 'Color', 'k', 'LineWidth', 0.8, 'Clipping', 'off');   % top and right edges
    xlabel(ax, xl, 'FontSize', st.fs_label);
    if bar
        cb = colorbar(ax, 'Position', [pos(1) + pos(3) + 1.2 / 180, pos(2), 1.3 / 180, pos(4)]);
        cb.FontSize = st.fs_tick; cb.LineWidth = 0.5; cb.TickLength = 0.02;
        ax.Position = pos;
    end
end

function titles(ax, line1, line2, st)
% Title with a smaller second row; the blank third row keeps the text off the axes
    title(ax, line1, 'FontWeight', 'normal', 'FontSize', st.fs_title, 'FontName', st.font);
    subtitle(ax, {line2, '\fontsize{3} '}, 'FontSize', st.fs_sub, 'FontName', st.font);
end

function lim = limit(v, q)
    if nargin < 2, q = 0.99; end
    v = sort(abs(v(isfinite(v))));
    lim = v(max(1, round(q * numel(v))));
    if lim == 0, lim = 1; end
end
