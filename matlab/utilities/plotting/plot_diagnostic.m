function fig = plot_diagnostic(results, figurepath)
% PLOT_DIAGNOSTIC  The PSN diagnostic figure.
%
%   fig = plot_diagnostic(results, figurepath)
%
% Draws eight panels from a psn result. Top row: GSN's signal and noise covariances (one
% color scale) and the denoiser matrix. Middle row: the signal and trial-average noise
% variance in each basis dimension with the weight the denoiser applies to it, and the
% tradeoff between signal distortion and error removed (see plot_tradeoff). Bottom row: the
% trial-averaged data, the denoised data and their difference (unit means removed, one color
% scale). If <figurepath> is given the figure is saved there and closed.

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

    vis = 'on';
    if ~isempty(figurepath), vis = 'off'; end
    W = 180; H = 166;                                    % figure size in mm; panels are placed in mm
    fig = figure('Color', 'w', 'Visible', vis, 'Units', 'centimeters', 'Position', [2 2 W / 10 H / 10]);
    mm = @(x, y, w, h) [x / W, y / H, w / W, h / H];

    % Top row: three square matrices
    clim_ = limit([g.cSb(:); g.cNb(:)]);
    image_panel(fig, mm(13, 115, 38, 38), g.cSb, 'covariance', clim_, 'Units', false, 'Signal covariance', st);
    image_panel(fig, mm(64, 115, 38, 38), g.cNb, 'covariance', clim_, 'Units', true, 'Noise covariance', st);
    D = results.denoiser';
    off = D - diag(diag(D));
    image_panel(fig, mm(127, 115, 38, 38), D, 'denoiser', limit(off(:)), 'Units', true, 'Denoiser, fitted to all conditions', st);

    % Middle row: the spectrum and the tradeoff, each with its legend inside
    pos = mm(13, 60, 66, 40);
    ax = axes(fig, 'Position', pos);
    dims = (1:numel(results.signalvar))';
    hi = max([max(results.signalvar), max(results.noisevar) / t, 1e-12]);
    floor_ = hi * 1e-4;                                  % smaller variances are drawn at the floor
    room = 0.22;                                         % share of the height kept free for the legend
    decades = log10(2 * hi / floor_);
    yyaxis(ax, 'left');
    h1 = loglog(ax, dims, max(results.signalvar, floor_), '-', 'Color', st.signal, 'LineWidth', 1.5);
    hold(ax, 'on');
    h2 = loglog(ax, dims, max(results.noisevar / t, floor_), '-', 'Color', st.noise, 'LineWidth', 1.5);
    ylim(ax, [floor_ / 10 ^ (decades * room / (1 - room)), hi * 2]);
    yt = 10 .^ (-30:30);
    yticks(ax, yt(yt >= floor_ * 0.99 & yt <= hi * 2));
    ylabel(ax, 'Variance', 'FontSize', st.fs_label);
    yyaxis(ax, 'right');
    if shrink, applied = 1 - results.knob + results.knob * results.weights; else, applied = results.weights; end
    h3 = stairs(ax, dims, applied, '-', 'Color', st.weight, 'LineWidth', 1);
    ylim(ax, [-1.03 * room / (1 - room) - 0.03, 1.03]);
    yticks(ax, 0:0.25:1);
    ylabel(ax, 'Denoiser weight', 'FontSize', st.fs_label);
    psn_style(ax);
    set(ax, 'XScale', 'log', 'YGrid', 'on', 'XMinorTick', 'off', 'YMinorTick', 'off', 'YMinorGrid', 'off', ...
            'XGrid', 'off', 'XMinorGrid', 'off', 'XTick', 10 .^ (0:6));
    ax.YAxis(1).Color = 'k'; ax.YAxis(2).Color = 'k';
    ax.YAxis(1).MinorTick = 'off';
    xlim(ax, [0.8, numel(dims) * 1.2]);
    xlabel(ax, sprintf('%s dimension', bl), 'FontSize', st.fs_label);
    title(ax, 'Variance per dimension', 'FontWeight', 'normal', 'FontSize', st.fs_title, 'FontName', st.font);
    lg = legend(ax, [h1 h2 h3], {'Signal', sprintf('Noise / %d trials', t), 'Denoiser weight'}, 'Box', 'off', ...
                'Orientation', 'horizontal', 'FontSize', st.fs_legend, 'Location', 'south');
    lg.ItemTokenSize = [12 6];
    ax.Position = pos;

    pos = mm(108, 60, 66, 40);
    ax = axes(fig, 'Position', pos);
    plot_tradeoff(results, [], ax);
    xlabel(ax, 'Signal distortion (%)', 'FontSize', st.fs_label);
    ylabel(ax, 'Error removed (%)', 'FontSize', st.fs_label);
    title(ax, 'Distortion tradeoff', 'FontWeight', 'normal', 'FontSize', st.fs_title, 'FontName', st.font);
    ax.Position = pos;

    % Bottom row: the data before and after, and what was removed
    dlim = limit(average(:), 0.90);      % tight, so that what was removed is visible on the shared scale
    image_panel(fig, mm(13, 11, 44, 32), average, 'data', dlim, 'Conditions', false, 'Trial-averaged data', st);
    if strcmp(results.output, 'crossfit'), fitname = 'cross-fitted'; else, fitname = 'fitted to all conditions'; end
    image_panel(fig, mm(69, 11, 44, 32), denoised, 'data', dlim, 'Conditions', false, ['Denoised data, ' fitname], st);
    image_panel(fig, mm(125, 11, 44, 32), removed, 'data', dlim, 'Conditions', true, ...
                'Removed (trial average - denoised)', st);

    annotation(fig, 'textbox', [0 (H - 7) / H 1 6 / H], 'String', ...
               sprintf('PSN denoising, %s %s (%s): %d units \\times %d conditions \\times %d trials', ...
                       bl, results.method, kl, nunits, nconds, t), ...
               'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', 'EdgeColor', 'none', ...
               'FontName', st.font, 'FontSize', st.fs_fig);
    if ~isempty(figurepath)
        exportgraphics(fig, figurepath, 'Resolution', 300);
        close(fig);
    end
end

function ax = image_panel(fig, pos, M, kind, lim, xl, bar, name, st)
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
    ylabel(ax, 'Units', 'FontSize', st.fs_label);
    title(ax, name, 'FontWeight', 'normal', 'FontSize', st.fs_title, 'FontName', st.font);
    if bar
        cb = colorbar(ax, 'Position', [pos(1) + pos(3) + 1.2 / 180, pos(2), 1.3 / 180, pos(4)]);
        cb.FontSize = st.fs_tick; cb.LineWidth = 0.5; cb.TickLength = 0.02;
        ax.Position = pos;
    end
end

function lim = limit(v, q)
    if nargin < 2, q = 0.99; end
    v = sort(abs(v(isfinite(v))));
    lim = v(max(1, round(q * numel(v))));
    if lim == 0, lim = 1; end
end
