function fig = plot_diagnostic(results, figurepath)
% PLOT_DIAGNOSTIC  The PSN diagnostic figure.
%
%   fig = plot_diagnostic(results, figurepath)
%
% Draws eight panels from a psn result. Top row: GSN's signal and noise covariances; the
% signal and trial-average noise variance in each basis dimension with the weight the
% denoiser applies to it; the tradeoff between signal distortion and error removed (see
% plot_tradeoff). Bottom row: the trial-averaged data, the denoised data and their
% difference (unit means removed, one color scale), and the denoiser matrix. If
% <figurepath> is given the figure is saved there and closed.

    if nargin < 2, figurepath = []; end
    g = results.gsn_result;
    denoised = results.denoiseddata - results.unit_means;
    removed = mean(results.residuals, 3, 'omitnan');     % trial average - denoised
    average = denoised + removed;
    t = size(results.residuals, 3);
    shrink = strcmp(results.method, 'shrinkage');
    bl = 'Custom-basis';
    if ischar(results.opt_used.basis)
        if strcmp(results.opt_used.basis, 'snr'), bl = 'SNR'; else, bl = 'Signal-PC'; end
    end
    if shrink, kl = sprintf('blend %.2f', results.knob); else, kl = sprintf('%d dims', results.knob); end

    vis = 'on';
    if ~isempty(figurepath), vis = 'off'; end
    fig = figure('Color', 'w', 'Visible', vis, 'Position', [50 50 1600 740]);
    tl = tiledlayout(fig, 2, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
    title(tl, sprintf('%d units x %d conditions x %d trials   |   %s %s (%s)', size(average, 1), ...
                      size(average, 2), t, bl, results.method, kl));

    clim_ = limit([g.cSb(:); g.cNb(:)]);
    image_panel(nexttile(tl), g.cSb, 'Signal covariance', clim_, 'Units', 'Units');
    image_panel(nexttile(tl), g.cNb, 'Noise covariance', clim_, 'Units', 'Units');

    ax = nexttile(tl);
    dims = (1:numel(results.signalvar))';
    top = max([max(results.signalvar), max(results.noisevar) / t, 1e-12]);
    floor_ = top * 1e-4;                                 % smaller variances are drawn at the floor
    yyaxis(ax, 'left');
    h1 = loglog(ax, dims, max(results.signalvar, floor_), '-', 'Color', [0.12 0.47 0.71], 'LineWidth', 1.5);
    hold(ax, 'on');
    h2 = loglog(ax, dims, max(results.noisevar / t, floor_), '-', 'Color', [1.00 0.50 0.05], 'LineWidth', 1.5);
    ylim(ax, [floor_, top * 2]);
    ylabel(ax, 'Variance');
    ax.YColor = 'k';
    yyaxis(ax, 'right');
    if shrink, applied = 1 - results.knob + results.knob * results.weights; else, applied = results.weights; end
    h3 = stairs(ax, dims, applied, '-', 'Color', [0.84 0.15 0.16], 'LineWidth', 1.5);
    ylim(ax, [-0.03, 1.03]);
    ylabel(ax, 'Denoiser weight');
    ax.YColor = [0.84 0.15 0.16];
    set(ax, 'XScale', 'log');
    xlabel(ax, sprintf('%s dimension', bl));
    title(ax, 'Variance per dimension', 'FontWeight', 'normal');
    legend(ax, [h1 h2 h3], {'Signal', sprintf('Noise / %d trials', t), 'Denoiser weight'}, ...
           'Box', 'off', 'Location', 'southwest');

    ax = nexttile(tl);
    plot_tradeoff(results, [], ax);
    title(ax, 'Distortion tradeoff', 'FontWeight', 'normal');

    dlim = limit(average(:));
    image_panel(nexttile(tl), average, 'Trial-averaged data', dlim, 'Conditions', 'Units');
    image_panel(nexttile(tl), denoised, 'Denoised data', dlim, 'Conditions', 'Units');
    image_panel(nexttile(tl), removed, 'Removed (average - denoised)', dlim, 'Conditions', 'Units');
    D = results.denoiser';
    off = D - diag(diag(D));
    image_panel(nexttile(tl), D, 'Denoiser', limit(off(:)), 'Units', 'Units');

    if ~isempty(figurepath)
        exportgraphics(fig, figurepath, 'Resolution', 150);
        close(fig);
    end
end

function image_panel(ax, M, name, lim, xl, yl)
    maxshow = 1000;                                      % larger matrices are subsampled for display
    [nr, nc] = size(M);
    M = M(1:ceil(nr / maxshow):end, 1:ceil(nc / maxshow):end);
    imagesc(ax, [0 nc], [0 nr], M, [-lim lim]);
    colormap(ax, redblue_map());
    colorbar(ax);
    title(ax, name, 'FontWeight', 'normal');
    xlabel(ax, xl); ylabel(ax, yl);
end

function lim = limit(v)
    v = sort(abs(v(isfinite(v))));
    lim = v(max(1, round(0.99 * numel(v))));
    if lim == 0, lim = 1; end
end

function cmap = redblue_map()
% Blue - white - red
    n = 128;
    up = linspace(0, 1, n)';
    cmap = [[up, up, ones(n, 1)]; [ones(n, 1), flipud(up), flipud(up)]];
end
