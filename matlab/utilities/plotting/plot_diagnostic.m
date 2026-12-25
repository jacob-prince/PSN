function fig = plot_diagnostic(results, figurepath)
% PLOT_DIAGNOSTIC  The PSN diagnostic figure.
%
%   fig = plot_diagnostic(results, figurepath)
%
% Draws the diagnostic figure from a psn result; the same panels, from the same numbers, as
% the Python figure (psn/utilities/plotting/plot_diagnostic.py).
%
% Under the title: where the setting came from, with the 95% interval of its distortion
% estimate (red when the budget is not verified). Top row, what GSN estimated: the signal
% and noise covariances (one color scale), their eigenvalues, and both as 1.6 SD ellipses in
% the plane of the first two principal components of the data (trial-average covariance,
% signal + noise / trials). The two black lines are the denoiser's basis computed within
% that plane: in the signal basis the axes of the signal ellipse, in the SNR basis the two
% generalized eigenvectors, each as long as its shrinkage weight (a weight of 1 reaches the
% long axis of the data ellipse). Middle row, how the denoiser was chosen: the signal share of
% each basis dimension with the weight the denoiser applies to it; recovery against
% distortion along every measured denoiser's setting, with a diamond at the highest signal
% R^2 any of them reaches (past a break in the x-axis when it lies beyond the range drawn;
% its tick is its distortion); and the recovery and distortion of the four standard
% denoisers at their own settings. Bottom row, the result: the denoiser
% matrix (fitted to all conditions, as are the signal shares), the trial-averaged data, the
% denoised data and their difference (unit means removed, one color scale). A dashed
% tradeoff curve is the analytic estimate from GSN's covariances, not cross-validated.
%
% Units and conditions are in the order of the data. Pointed colorbar ends mark
% values beyond the color range. Bars are approximate 95% intervals (1.96 jackknife standard
% errors) with the fitted filters and the setting held fixed. If <figurepath> is given the
% figure is saved there and closed; otherwise the window is enlarged to fit the screen.

    if nargin < 2, figurepath = []; end
    st = psn_style();
    WARN = [201 42 42] / 255; SECOND = [11 114 133] / 255; GREY3 = 0.3 * [1 1 1];
    maxshow = 1000;                                      % larger matrices are subsampled for display
    g = results.gsn_result;
    denoised = results.denoiseddata - results.unit_means(:);
    removed = mean(results.residuals, 3, 'omitnan');     % trial average - denoised
    average = denoised + removed;
    [nunits, nconds] = size(average);
    ntrials = size(results.residuals, 3);
    nv = sum(all(isfinite(results.residuals), 1), 3); nv = nv(nv > 0);
    t = numel(nv) / sum(1 ./ nv);                        % effective trials: harmonic mean of valid trials per condition
    shrink = strcmp(results.method, 'shrinkage');
    mine = '';
    if ischar(results.opt_used.basis), mine = [results.opt_used.basis '_' results.method]; end
    if isempty(mine)
        name = ['Custom-basis ' results.method]; color = st.custom; bl = 'Custom-basis';
    else
        name = strrep(st.names.(mine), 'SNR ', 'SNR basis '); color = st.colors.(mine);
        if strcmp(results.opt_used.basis, 'snr'), bl = 'SNR basis'; else, bl = 'Signal-PC'; end
    end
    tr = results.tradeoff; op = results.operating_point;
    if strcmp(op.metric, 'total'), key = 'distortion'; kname = 'signal'; else, key = 'tuning'; kname = 'tuning'; end
    budget = []; if ~isempty(op.budget), budget = 100 * op.budget; end
    comp = results.comparison;
    keys = {};
    if ~isempty(comp)
        all4 = fieldnames(st.names);
        keys = all4(isfield(comp, all4))';
    end

    % Larger matrices are subsampled for display; units and conditions stay in the order of the data
    ou = 1:ceil(nunits / maxshow):nunits;
    oc = 1:ceil(nconds / maxshow):nconds;
    su = ou;

    % Which curve can be drawn. The y-axis is recovery: 1 - (distortion + noise left)
    which = '';
    if any(strcmp(op.source, {'crossval', 'analytic'})) && ~isempty(tr.(op.source))
        which = op.source;
    elseif ~isempty(tr.crossval), which = 'crossval';
    elseif ~isempty(tr.analytic), which = 'analytic';
    end
    curve = []; if ~isempty(which), curve = tr.(which); end
    avg = [];
    if ~isempty(curve)
        if isfield(curve, 'trial_average_recovery')
            avg = curve.trial_average_recovery(1);
        else                                             % older results: the undenoised end of a curve, if there is one
            ends = {tr};
            for k = 1:numel(keys), ends{end + 1} = comp.(keys{k}); end %#ok<AGROW>
            for k = 1:numel(ends)
                e = ends{k};
                if ~isempty(e.(which)) && ((numel(e.knob) == 101 && e.knob(1) == 0) || e.knob(1) == nunits)
                    r = r2(e.(which)); avg = r(1); break;
                end
            end
        end
    end
    [stext, scol, pinned] = status_line(results, key, kname, shrink, WARN, GREY3);

    W = 180; H = 186;                                    % figure size in mm; panels are placed in mm
    fig = figure('Color', 'w', 'Visible', 'off', ...            % shown once it is complete
                  'Units', 'centimeters', 'Position', [2 2 W / 10 H / 10], ...
                 'PaperUnits', 'centimeters', 'PaperPosition', [0 0 W / 10 H / 10], 'PaperSize', [W / 10 H / 10], ...
                 'InvertHardcopy', 'off');
    bg = axes(fig, 'Position', [0 0 1 1], 'Visible', 'off', 'XLim', [0 1], 'YLim', [0 1], 'HitTest', 'off');
    hold(bg, 'on');
    mm = @(x, y, w, h) [x / W, y / H, w / W, h / H];

    % Top row: what GSN estimated, from the fit to all conditions
    clim_ = limit([g.cSb(:); g.cNb(:)], 0.99);
    image_panel(fig, bg, mm(13, 126, 38, 38), g.cSb(ou, ou), 'covariance', clim_, 'Units', {}, 'Signal covariance', true, st, W, H);
    image_panel(fig, bg, mm(56, 126, 38, 38), g.cNb(ou, ou), 'covariance', clim_, 'Units', {g.cSb(ou, ou), g.cNb(ou, ou)}, ...
                'Noise covariance', false, st, W, H);
    % The eigenvalues of the two covariances (of the units shown), noise as it enters the trial average
    pos = mm(113, 126, 29, 38);
    ax = axes(fig, 'Position', pos); hold(ax, 'on'); psn_style(ax);
    Ss = g.cSb(su, su); Ns = g.cNb(su, su) / t;
    es = sort(eig((Ss + Ss') / 2), 'descend'); en = sort(eig((Ns + Ns') / 2), 'descend');
    top = max([es(1), en(1), 1e-300]);
    rank_ = (1:numel(es))';
    h1 = plot(ax, rank_, es, '-', 'Color', st.signal, 'LineWidth', 1.5);
    h2 = plot(ax, rank_, en, '-', 'Color', st.noise, 'LineWidth', 1.5);
    xt = psn_ticks(0, numel(es), 5); yt = psn_ticks(0, 1.05 * top, 5);                     % linear axes
    set(ax, 'XLim', [0, numel(es) + 1], 'YLim', [-0.03 * top, 1.05 * top], 'XTick', xt, 'XTickLabel', gl(xt), ...
            'YTick', yt, 'YTickLabel', gl(yt), 'YGrid', 'on', 'XGrid', 'off');
    lg = legend(ax, [h1 h2], {'Signal', sprintf('Noise / %.3g trials', t)}, 'Box', 'off', 'FontSize', st.fs_legend, ...
                'Location', 'northeast');
    lg.ItemTokenSize = [12 6];
    xlabel(ax, 'Dimension', 'FontSize', st.fs_label);
    ylabel(ax, 'Variance', 'FontSize', st.fs_label);
    ax.Position = pos;
    titles(bg, pos, 'Eigenspectra', st, H);
    % Inset: the same two spectra on log-log axes (eigenvalues below 1e-4 of the largest are drawn at that floor)
    ipos = mm(125, 133.5, 15.5, 17.5);
    axi = axes(fig, 'Position', ipos); hold(axi, 'on'); psn_style(axi);
    floor_ = top * 1e-4;
    plot(axi, rank_, max(es, floor_), '-', 'Color', st.signal, 'LineWidth', 1);
    plot(axi, rank_, max(en, floor_), '-', 'Color', st.noise, 'LineWidth', 1);
    set(axi, 'XScale', 'log', 'YScale', 'log', 'XLim', [0.8, numel(es) * 1.25], 'YLim', [floor_ / 2, top * 2], ...
             'XTick', 10 .^ (0:floor(log10(numel(es)))), 'YTick', 10 .^ (ceil(log10(floor_)):2:floor(log10(top * 2))), ...
             'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'XMinorGrid', 'off', 'YMinorGrid', 'off', ...
             'FontSize', 5, 'TickLength', [0.04 0.04]);
    axi.Position = ipos;
    axes(fig, 'Position', ipos, 'Color', 'none', 'XTick', [], 'YTick', [], 'Box', 'on', 'LineWidth', axi.LineWidth, ...
              'XColor', axi.XColor, 'YColor', axi.YColor, 'HitTest', 'off');   % the inset sits in a box (no ticks on top or right)

    % The two covariances as ellipses in the plane of the first two principal components of the data
    pos = mm(152, 126, 25, 38);
    ax = axes(fig, 'Position', pos); hold(ax, 'on'); psn_style(ax);
    [P, w] = eig((Ss + Ns + (Ss + Ns)') / 2); [w, o] = sort(diag(w), 'descend');
    if size(P, 2) > 1, P = P(:, o(1:2)); else, P = [P P]; end
    for j = 1:2, [~, i] = max(abs(P(:, j))); if P(i, j) < 0, P(:, j) = -P(:, j); end, end   % largest entry of each PC positive
    th = linspace(0, 2 * pi, 200); circle = [cos(th); sin(th)];
    S2 = P' * Ss * P; N2 = P' * Ns * P;
    e = ellipse(S2 + N2, circle); h1 = fill(ax, e(1, :), e(2, :), 0.85 * [1 1 1], 'EdgeColor', 'none');
    e = ellipse(N2, circle); h2 = plot(ax, e(1, :), e(2, :), '-', 'Color', st.noise, 'LineWidth', 1.2);
    e = ellipse(S2, circle); h3 = plot(ax, e(1, :), e(2, :), '-', 'Color', st.signal, 'LineWidth', 1.5);
    r = 1.6 * sqrt(max(w(1), 1e-300)) * 1.08; ylo = r - 2 * r * 38 / 25;   % equal scale on both axes (panel is 25 x 38 mm); legend below
    % The denoiser's basis within this plane: signal eigenvectors, or generalized eigenvectors with their weights
    hb = gobjects(1, 0); names = {};
    if ~isempty(mine)
        if strcmp(results.opt_used.basis, 'signal')
            [Q, ev] = eig((S2 + S2') / 2); [ev, o] = sort(diag(ev), 'descend');
            B = Q(:, o) * diag(1.6 * sqrt(max(ev, 0)));  % the axes of the signal ellipse
        else
            [Q, ev] = eig((S2 + N2 + (S2 + N2)') / 2); ev = max(diag(ev), 1e-300);
            Wh = Q * diag(sqrt(ev)) * Q'; Wih = Q * diag(1 ./ sqrt(ev)) * Q';
            M = Wih * S2 * Wih; [U, lam] = eig((M + M') / 2); [lam, o] = sort(diag(lam), 'descend');
            B = Wh * U(:, o);
            B = B ./ max(sqrt(sum(B .^ 2, 1)), 1e-300) .* min(max(lam', 0), 1) * (r / 1.08);
        end
        dash = {'-', '--'};
        if strcmp(results.opt_used.basis, 'snr'), dimname = 'SNR'; else, dimname = 'Signal'; end
        for j = 1:2
            hb(j) = plot(ax, [-B(1, j) B(1, j)], [-B(2, j) B(2, j)], dash{j}, 'Color', st.weight, 'LineWidth', 0.8);
            names{j} = sprintf('%s dim %d', dimname, j);
        end
    end
    xt = psn_ticks(-r, r, 3); yt = psn_ticks(ylo, r, 5);
    set(ax, 'XLim', [-r r], 'YLim', [ylo r], 'XTick', xt, 'XTickLabel', gl(xt), 'YTick', yt, 'YTickLabel', gl(yt));
    xlabel(ax, 'Data PC1', 'FontSize', st.fs_label);
    ylabel(ax, 'Data PC2', 'FontSize', st.fs_label);
    lg = legend(ax, [h1 h2 h3 hb], [{'Data', sprintf('Noise / %.3g trials', t), 'Signal'}, names], 'Box', 'off', ...
                'FontSize', st.fs_legend, 'Location', 'south');
    lg.ItemTokenSize = [10 6];
    ax.Position = pos;
    drawnow; lg.Position(2) = pos(2) - 0.5 / H;          % at the bottom of the panel, clear of the ellipses
    titles(bg, pos, 'Distributions', st, H);

    % Middle left: signal share and denoiser weight per dimension (full fit)
    pos = mm(13, 66, 38, 40);
    ax = axes(fig, 'Position', pos); hold(ax, 'on');
    nd = numel(results.signalvar);
    dims = (1:nd)';
    s = max(results.signalvar(:), 0); n = max(results.noisevar(:), 0) / t;
    share = s ./ max(s + n, 1e-300);
    if shrink, applied = 1 - results.knob + results.knob * results.weights(:); else, applied = results.weights(:); end
    room = 0.22;
    if nd > 1                                            % steps midway between dimensions, for both lines
        mid = (dims(1:end - 1) + dims(2:end)) / 2;
        xs = [dims(1); repelem(mid, 2); dims(end)]; ys = repelem(applied, 2); ss = repelem(share, 2);
    else
        xs = dims; ys = applied; ss = share;
    end
    h1 = plot(ax, xs, ss, '-', 'Color', st.signal, 'LineWidth', 1.5);
    h2 = plot(ax, xs, ys, '-', 'Color', st.weight, 'LineWidth', 1);
    psn_style(ax);
    if nd >= 20
        set(ax, 'XScale', 'log', 'XLim', [0.8, nd * 1.25], 'XTick', 10 .^ (0:floor(log10(nd))), 'XMinorTick', 'off');
    else
        set(ax, 'XLim', [0.5, nd + 0.5], 'XTick', 1:max(1, ceil(nd / 5)):nd);
    end
    [lo, hi] = span({share, applied, [0 1]}, [], 0.03);
    ylim(ax, [lo - (hi - lo) * room / (1 - room), hi]);
    set(ax, 'YTick', 0:0.25:1, 'YTickLabel', {'0', '0.25', '0.5', '0.75', '1'}, 'YGrid', 'on', 'XGrid', 'off', ...
            'XMinorGrid', 'off', 'YMinorGrid', 'off');
    xlabel(ax, sprintf('%s dimension', bl), 'FontSize', st.fs_label);
    ylabel(ax, 'Fraction', 'FontSize', st.fs_label);
    lg = legend(ax, [h1 h2], {'Signal / (signal + noise)', sprintf('Weight (%s)', knob_text(shrink, results.knob))}, 'Box', 'off', ...
                'FontSize', st.fs_legend, 'Location', 'southwest');
    lg.ItemTokenSize = [12 6];
    ax.Position = pos;
    titles(bg, pos, 'Signal fraction per dimension', st, H);

    % Middle: recovery against distortion along every denoiser's setting, on the configured distortion metric
    pos = mm(67, 66, 37, 40);
    ax = axes(fig, 'Position', pos); hold(ax, 'on');
    psn_style(ax);
    if isempty(curve)
        set(ax, 'XLim', [0 1], 'YLim', [0 1]);
        text(ax, 0.5, 0.5, {'No signal detected:', 'no tradeoff estimate'}, ...
             'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', 'FontSize', st.fs_label, ...
             'FontName', st.font, 'Color', 0.4 * [1 1 1]);
        set(ax, 'XTick', [], 'YTick', []);
        titles(bg, pos, 'Distortion tradeoff', st, H);
    else
        cv = strcmp(which, 'crossval');
        if cv, ls = '-'; r2name = 'Cross-validated recovery (R^2)'; else, ls = '--'; r2name = 'Recovery (R^2), analytic'; end
        x = 100 * curve.(key)(:); y = r2(curve);
        est = op.(which);
        se = []; if cv, se = op.crossval_se; end
        pts_x = 0; pts_y = avg;
        if ~isempty(est)
            ex = 100 * est.(key); ey = r2(est);
            if ~isempty(se), bx = 196 * se.(key); by = 1.96 * r2_se(se); else, bx = 0; by = 0; end
            pts_x = [pts_x, ex - bx, ex + bx]; pts_y = [pts_y, ey - by, ey + by];
        end
        for k = 1:numel(keys)                            % every operating point drawn must be in view
            e = comp.(keys{k}); pt = e.operating_point;
            if ~strcmp(keys{k}, mine) && ~isempty(e.(which)) && ~isempty(pt.knob) && ~isempty(pt.(which))
                q = 0; if cv && ~isempty(pt.crossval_se), q = 196 * pt.crossval_se.(key); end
                pts_x(end + 1) = 100 * pt.(which).(key) + q; %#ok<AGROW>
            end
        end
        if ~isempty(budget) && budget > 0, xhi = 3 * budget; else, xhi = 15; end
        xhi = max(xhi, 1.08 * max(pts_x));
        inview = isfinite(x) & isfinite(y) & x <= xhi;
        others_x = {}; others_y = {};
        best = [-Inf, 0]; bestc = color;                 % the highest recovery on any curve: [recovery, distortion] and its color
        cands = {x, y, color};
        for k = 1:numel(keys)
            kk = keys{k}; e = comp.(kk);
            if strcmp(kk, mine) || isempty(e.(which)), continue; end
            cands(end + 1, :) = {100 * e.(which).(key)(:), r2(e.(which)), st.colors.(kk)}; %#ok<AGROW>
        end
        for k = 1:size(cands, 1)
            xb = cands{k, 1}; yb = cands{k, 2}; okb = isfinite(xb) & isfinite(yb);
            xb = xb(okb); yb = yb(okb);
            if ~isempty(yb) && max(yb) > best(1), [m, i] = max(yb); best = [m, xb(i)]; bestc = cands{k, 3}; end
        end
        showbest = isfinite(best(1)) && (isempty(est) || best(1) > ey);
        far = showbest && best(2) > xhi;                 % drawn past a break in the x-axis
        if showbest, pts_y(end + 1) = best(1); end
        h0 = plot(ax, [0 0], [-1e6 1e6], '-', 'Color', 0.7 * [1 1 1], 'LineWidth', 0.5);
        if ~isempty(budget)
            plot(ax, [budget budget], [-1e6 1e6], ':', 'Color', 0.5 * [1 1 1], 'LineWidth', 0.6);
        end
        for k = 1:numel(keys)                            % the other standard denoisers, thin, same estimate
            kk = keys{k}; e = comp.(kk);
            if strcmp(kk, mine) || isempty(e.(which)), continue; end
            xo = 100 * e.(which).(key)(:); yo = r2(e.(which));
            ok = isfinite(xo) & isfinite(yo) & xo <= xhi;
            others_x{end + 1} = xo(ok); others_y{end + 1} = yo(ok); %#ok<AGROW>
            [cx, cy] = cut_at(xo, yo, xhi);
            plot(ax, cx, cy, ls, 'Color', st.colors.(kk), 'LineWidth', 0.9);
        end
        for k = 1:numel(keys)
            kk = keys{k}; e = comp.(kk); pt = e.operating_point;
            if strcmp(kk, mine) || isempty(e.(which)) || isempty(pt.knob) || isempty(pt.(which)), continue; end
            px = 100 * pt.(which).(key); py = r2(pt.(which));
            qx = 0; qy = 0;
            if cv && ~isempty(pt.crossval_se), qx = 196 * pt.crossval_se.(key); qy = 1.96 * r2_se(pt.crossval_se); end
            point(ax, px, py, qx, qy, st.colors.(kk), 4, 0.7, 3);
            others_x{end + 1} = [px - qx, px + qx]; others_y{end + 1} = [py - qy, py + qy]; %#ok<AGROW>
        end
        [cx, cy] = cut_at(x, y, xhi);
        plot(ax, cx, cy, ls, 'Color', color, 'LineWidth', 1.8);
        if ~isempty(avg)
            plot(ax, 0, avg, 's', 'MarkerSize', 5, 'MarkerFaceColor', st.trial_average, 'MarkerEdgeColor', GREY3, 'LineWidth', 0.6);
        end
        if ~isempty(est), point(ax, ex, ey, bx, by, color, 6, 0.8, 4); end
        xlo = span([{x(inview), pts_x}, others_x], [0 xhi], 0.04);
        xlim(ax, [xlo, xhi + far * 0.24 * (xhi - xlo)]);
        [lo, hi] = span([{y(inview), pts_y}, others_y], [], 0.06);
        ylim(ax, [lo, hi]);
        xt = psn_ticks(xlo, xhi, 5); yt = psn_ticks(lo, hi, 7);
        xtl = gl(xt);
        if showbest
            if far, xb = xhi + 0.15 * (xhi - xlo); else, xb = best(2); end
            plot(ax, xb, best(1), 'd', 'MarkerSize', 5, 'MarkerFaceColor', 'w', 'MarkerEdgeColor', bestc, 'LineWidth', 1.2);
        end
        if far                                           % its tick is its distortion; slashes mark the break
            xt(end + 1) = xb;
            if best(2) >= 10, xtl{end + 1} = sprintf('%.0f', best(2)); else, xtl{end + 1} = sprintf('%.1f', best(2)); end
            fx = @(v) pos(1) + pos(3) * (v - xlo) / (1.24 * (xhi - xlo));
            for o = [-0.012 0.012]
                c = xhi + (0.06 + o) * (xhi - xlo);
                plot(bg, fx([c - 0.008 * (xhi - xlo), c + 0.008 * (xhi - xlo)]), pos(2) + [-0.02 0.02] * pos(4), 'k-', 'LineWidth', 0.8);
            end
        end
        set(ax, 'XTick', xt, 'XTickLabel', xtl, 'YTick', yt, 'YTickLabel', gl(yt), 'YGrid', 'on', 'XGrid', 'off');
        if ~isempty(budget)
            text(ax, budget, hi, sprintf('%g%% budget ', budget), 'HorizontalAlignment', 'right', 'VerticalAlignment', 'top', ...
                 'FontSize', st.fs_tick, 'FontName', st.font, 'Color', 0.4 * [1 1 1]);
        end
        uistack(h0, 'bottom');
        xlabel(ax, sprintf('%s%s distortion (%%)', upper(kname(1)), kname(2:end)), 'FontSize', st.fs_label);
        ylabel(ax, r2name, 'FontSize', st.fs_label);
        if ~isempty(avg) && 1 - avg > 1e-12              % the same curves as error removed relative to the trial average
            n0 = 1 - avg;
            f = @(v) 100 * (1 - (1 - v) / n0);
            yyaxis(ax, 'right');
            ylim(ax, [f(lo), f(hi)]);
            rt = psn_ticks(f(lo), f(hi), 6);
            set(ax, 'YTick', rt, 'YTickLabel', gl(rt));
            ylabel(ax, 'Error removed vs. trial avg. (%)', 'FontSize', st.fs_label, 'Color', SECOND);
            ax.YAxis(2).Color = SECOND; ax.YAxis(1).Color = 'k';
            yyaxis(ax, 'left');
        end
        ax.Position = pos;
        titles(bg, pos, 'Distortion tradeoff', st, H);
    end

    % Middle right: the four standard denoisers, each at its own setting
    if ~isempty(keys)
        nk = numel(keys);
        pe = mm(137, 66, 17, 40); pd = mm(160, 66, 17, 40);
        axe = axes(fig, 'Position', pe); hold(axe, 'on'); psn_style(axe);
        axd = axes(fig, 'Position', pd); hold(axd, 'on'); psn_style(axd);
        xe = avg; xd = [0, budget];
        labels = cell(1, nk);
        for i = 1:nk
            kk = keys{i}; pt = comp.(kk).operating_point;
            nm = regexp(strrep(st.names.(kk), 'SNR ', 'SNR basis '), '^(.*) (\S+)$', 'tokens', 'once');
            at = [];
            if ~isempty(pt.knob)
                if ~isempty(pt.crossval), at = pt.crossval; else, at = pt.analytic; end
            end
            if isempty(at)
                if strcmp(kk, mine) && ~strcmp(op.source, 'none')   % psn ran this denoiser although nothing estimates it
                    labels{i} = [nm, {knob_text(shrink, results.knob), 'no estimate'}];
                else
                    labels{i} = [nm, {'no setting'}];
                end
                continue;
            end
            labels{i} = [nm, {knob_text(~isempty(strfind(kk, 'shrinkage')), pt.knob)}]; %#ok<STREMP>
            if strcmp(kk, mine) && pinned, labels{i}{end + 1} = 'set by user'; end
            e = []; if ~isempty(pt.crossval), e = pt.crossval_se; end
            vals = [r2(at), 100 * at.(key)];
            if ~isempty(e), bars = [1.96 * r2_se(e), 196 * e.(key)]; else, bars = [0 0]; end
            xe = [xe, vals(1) - bars(1), vals(1) + bars(1)]; %#ok<AGROW>
            xd = [xd, vals(2) - bars(2), vals(2) + bars(2)]; %#ok<AGROW>
            axs = [axe axd];
            for j = 1:2                                  % the chosen denoiser is a hollow ring, so a short interval shows inside it
                c = st.colors.(kk);
                if strcmp(kk, mine)
                    plot(axs(j), vals(j), i - 1, 'o', 'MarkerSize', 7, 'MarkerFaceColor', 'w', 'MarkerEdgeColor', c, 'LineWidth', 1.3);
                    if bars(j) > 0, hbar(axs(j), vals(j), i - 1, bars(j), c); end
                else
                    if bars(j) > 0, hbar(axs(j), vals(j), i - 1, bars(j), c); end
                    plot(axs(j), vals(j), i - 1, 'o', 'MarkerSize', 4, 'MarkerFaceColor', c, 'MarkerEdgeColor', 'w', 'LineWidth', 0.6);
                end
            end
        end
        lims = {xe, xd}; axs = [axe axd];
        for j = 1:2
            [lo, hi] = span(lims(j), [], 0.12);
            xt = psn_ticks(lo, hi, 3);
            set(axs(j), 'YDir', 'reverse', 'YLim', [-0.5, nk - 0.5], 'XLim', [lo hi], 'XTick', xt, 'XTickLabel', gl(xt), ...
                        'YTick', 0:nk - 1, 'YTickLabel', {}, 'XGrid', 'on', 'YGrid', 'off');
        end
        hz = plot(axd, [0 0], [-0.5, nk - 0.5], '-', 'Color', 0.7 * [1 1 1], 'LineWidth', 0.5); uistack(hz, 'bottom');
        if ~isempty(avg)
            hz = plot(axe, [avg avg], [-0.5, nk - 0.5], '-', 'Color', st.trial_average, 'LineWidth', 1.2); uistack(hz, 'bottom');
        end
        if ~isempty(budget)
            hz = plot(axd, [budget budget], [-0.5, nk - 0.5], ':', 'Color', 0.5 * [1 1 1], 'LineWidth', 0.6); uistack(hz, 'bottom');
        end
        for i = 1:nk                                     % row labels in each denoiser's color
            text(bg, pe(1) - 0.12 * pe(3), pe(2) + pe(4) * (1 - (i - 0.5) / nk), labels{i}, 'HorizontalAlignment', 'right', ...
                 'VerticalAlignment', 'middle', 'FontSize', st.fs_tick, 'FontName', st.font, 'Color', st.colors.(keys{i}));
        end
        xlabel(axe, 'Recovery (R^2)', 'FontSize', st.fs_label);
        if strcmp(key, 'distortion'), xlabel(axd, 'Distortion (%)', 'FontSize', st.fs_label);
        else, xlabel(axd, 'Tuning dist. (%)', 'FontSize', st.fs_label); end
        axe.Position = pe; axd.Position = pd;
        titles(bg, mm(137, 66, 40, 40), 'Denoiser comparison', st, H);
    end

    % Bottom row: the denoiser that results, the data before and after, and what was removed
    D = results.denoiser';
    off = D - diag(diag(D));
    image_panel(fig, bg, mm(13, 11, 32, 32), D(ou, ou), 'covariance', limit(off(:), 0.99), 'Units', {D(ou, ou)}, 'Denoiser', true, st, W, H);
    dlim = limit(average(:), 0.90);      % tight, so that what was removed is visible on the shared scale
    A = average(ou, oc); Dn = denoised(ou, oc); R = removed(ou, oc);
    image_panel(fig, bg, mm(66, 11, 31, 32), A, 'data', dlim, 'Conditions', {}, 'Trial average', true, st, W, H);
    image_panel(fig, bg, mm(102, 11, 31, 32), Dn, 'data', dlim, 'Conditions', {}, 'Denoised signal estimate', false, st, W, H);
    image_panel(fig, bg, mm(138, 11, 31, 32), R, 'data', dlim, 'Conditions', {A, Dn, R}, 'Residual (noise)', false, st, W, H);

    if abs(t - ntrials) < 1e-9, trials = sprintf('%d trials', ntrials); else, trials = sprintf('%d trials (%.3g effective)', ntrials, t); end
    header = @(y, str, fs, col) text(bg, 0.5, y, str, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
                                     'FontName', st.font, 'FontSize', fs, 'Color', col);
    header((H - 4) / H, sprintf('PSN denoising, \\color[rgb]{%g %g %g}%s\\color{black}: %d units \\times %d conditions \\times %s', ...
                                color, name, nunits, nconds, trials), st.fs_fig, 'k');
    if ~isempty(results.selection)                       % method 'best': say how the method came about
        if ~isempty(mine) && isfield(results.selection, mine) && ~isempty(results.selection.(mine))
            stext = [stext '; best of four'];
        else
            stext = [stext '; fallback, no usable estimate'];
        end
    end
    header((H - 9) / H, stext, st.fs_label, scol);
    if ~isempty(figurepath)
        print(fig, figurepath, '-dpng', '-r300');
        close(fig);
    else
        enlarge(fig);
        fig.Visible = 'on';
    end
end

function enlarge(fig)
% On screen, grow the window to most of the screen height and scale text, lines and markers with it.
    fig.Units = 'pixels'; p = fig.Position; scr = get(0, 'ScreenSize');
    z = 0.88 * scr(4) / p(4);
    if z <= 1, return; end
    for prop = {'FontSize', 'LineWidth', 'MarkerSize', 'CapSize'}
        h = findall(fig, '-property', prop{1});
        v = get(h, prop(1));                             % read all first: an axes passes its font size on
        for i = 1:numel(h), set(h(i), prop{1}, v{i} * z); end
    end
    lg = findall(fig, 'Type', 'legend');
    for i = 1:numel(lg), lg(i).ItemTokenSize = lg(i).ItemTokenSize * z; end
    fig.Position = [(scr(3) - p(3) * z) / 2, (scr(4) - p(4) * z) / 2, p(3) * z, p(4) * z];
    fig.PaperPosition = fig.PaperPosition * z; fig.PaperSize = fig.PaperSize * z;
end

function e = ellipse(M, circle)
% The 1.6 SD ellipse of the 2 x 2 covariance M.
    [Q, ev] = eig((M + M') / 2);
    e = 1.6 * Q * diag(sqrt(max(diag(ev), 0))) * Q' * circle;
end

function [xs, ys] = cut_at(x, y, xhi)
% The curve (x, y) up to x = xhi: points beyond it become NaN and each crossing gets a point on the line x = xhi.
    xs = []; ys = [];
    for i = 1:numel(x)
        if x(i) <= xhi, xs(end + 1) = x(i); ys(end + 1) = y(i); else, xs(end + 1) = NaN; ys(end + 1) = NaN; end %#ok<AGROW>
        if i < numel(x) && all(isfinite([x(i) y(i) x(i + 1) y(i + 1)])) && (x(i) - xhi) * (x(i + 1) - xhi) < 0
            xs(end + 1) = xhi; ys(end + 1) = y(i) + (xhi - x(i)) / (x(i + 1) - x(i)) * (y(i + 1) - y(i)); %#ok<AGROW>
        end
    end
end

function r = r2(e)
% Recovery of an estimate.
    r = e.recovery(:);
end

function s = r2_se(se)
% psn's direct jackknife.
    if isfield(se, 'recovery'), s = se.recovery; else, s = 0; end
end

function s = knob_text(shrink, knob)
    if shrink, s = sprintf('blend %.2f', knob); else, s = sprintf('%d dims', knob); end
end

function c = gl(t)
    c = arrayfun(@(v) sprintf('%g', v), t, 'UniformOutput', false);
end

function [lo, hi] = span(values, include, pad)
% Axis limits that contain every finite value and every value in <include>.
    v = cellfun(@(x) x(:)', values, 'UniformOutput', false);
    v = [v{:}, include(:)'];
    v = v(isfinite(v));
    if isempty(v), lo = 0; hi = 1; else, lo = min(v); hi = max(v); end
    if hi - lo < 1e-9, lo = lo - 1; hi = hi + 1; end
    d = hi - lo; lo = lo - pad * d; hi = hi + pad * d;
end

function point(ax, x, y, bx, by, c, ms, lw, cap)
% A filled marker with a white edge and its 95% bars.
    if bx > 0, errorbar(ax, x, y, bx, 'horizontal', 'LineStyle', 'none', 'Color', c, 'LineWidth', lw, 'CapSize', cap); end
    if by > 0, errorbar(ax, x, y, by, 'vertical', 'LineStyle', 'none', 'Color', c, 'LineWidth', lw, 'CapSize', cap); end
    plot(ax, x, y, 'o', 'MarkerSize', ms, 'MarkerFaceColor', c, 'MarkerEdgeColor', 'w', 'LineWidth', 0.6);
end

function hbar(ax, x, y, b, c)
    errorbar(ax, x, y, b, 'horizontal', 'LineStyle', 'none', 'Color', c, 'LineWidth', 0.8, 'CapSize', 3);
end

function titles(bg, pos, line1, st, H)
% Centered panel title, drawn in figure coordinates 2 points above the panel at <pos>.
    pt = 25.4 / 72 / H;                                  % one point as a fraction of the figure height
    text(bg, pos(1) + pos(3) / 2, pos(2) + pos(4) + 2 * pt, line1, 'HorizontalAlignment', 'center', ...
         'VerticalAlignment', 'bottom', 'FontSize', st.fs_title, 'FontName', st.font);
end

function [text_, col, pinned] = status_line(results, key, kname, shrink, WARN, GREY3)
% A few words on where the setting came from; red when the budget is not verified.
    op = results.operating_point; opt = results.opt_used;
    budget = op.budget;
    if shrink, pinned = isfield(opt, 'blend') && ~isempty(opt.blend); else, pinned = isfield(opt, 'ndims') && ~isempty(opt.ndims); end
    if pinned
        text_ = 'Set by user'; col = GREY3;
        if ~isempty(budget), text_ = [text_ '; budget not applied']; col = WARN; end
        return;
    end
    if strcmp(op.source, 'none')
        if isempty(results.tradeoff.crossval), why = 'no signal in held-out data'; else, why = 'distortion estimate unreliable'; end
        text_ = ['Trial average returned: ' why]; col = WARN;
        return;
    end
    cv = strcmp(op.source, 'crossval');
    est = op.(op.source);
    se = []; if cv, se = op.crossval_se; end
    if isempty(est), text_ = 'No signal estimate'; col = WARN; return; end
    text_ = sprintf('%s%s distortion %.1f%%', upper(kname(1)), kname(2:end), 100 * est.(key));
    if ~isempty(se), text_ = sprintf('%s \\pm %.1f%%', text_, 196 * se.(key)); end
    notes = {};
    if ~cv, notes{end + 1} = 'analytic'; end
    if ~isempty(budget), notes{end + 1} = sprintf('budget %g%%', 100 * budget); end
    if ~isempty(notes), text_ = sprintf('%s (%s)', text_, strjoin(notes, '; ')); end
    nose = cv && isempty(se);                            % one held-out condition per fold: nothing to jackknife
    if nose, text_ = [text_ '; no interval']; end
    col = GREY3; if nose, col = WARN; end
    if isempty(budget)                                   % nothing was chosen against a budget
        if shrink, what = 'full blend'; else, what = 'most error removed'; end
        text_ = sprintf('No budget: %s; %s', what, text_);
        return;
    end
    if ~isempty(se) && est.(key) + 1.96 * se.(key) > budget, col = WARN; end   % the interval reaches past the budget
end

function ax = image_panel(fig, bg, pos, M, kind, lim, xl, shown, line1, yl, st, W, H)
% A matrix on a diverging color scale. <shown>: every matrix drawn on this scale; when given,
% a colorbar is drawn whose pointed ends mark clipping in any of them.
    ax = axes(fig, 'Position', pos);
    imagesc(ax, M, [-lim lim]);
    anchors = st.cmaps.(kind);
    cmap = interp1(linspace(0, 1, size(anchors, 1)), anchors, linspace(0, 1, 256));
    colormap(ax, cmap);
    psn_style(ax);
    set(ax, 'XTick', [], 'YTick', [], 'Box', 'on', 'Layer', 'top');
    xlabel(ax, xl, 'FontSize', st.fs_label);
    if yl, ylabel(ax, 'Units', 'FontSize', st.fs_label); end
    titles(bg, pos, line1, st, H);
    if ~isempty(shown)
        over = max(cellfun(@(m) max(m(:)), shown)) > lim;        % pointed ends mark clipped values
        under = min(cellfun(@(m) min(m(:)), shown)) < -lim;
        x0 = pos(1) + pos(3) + 1.2 / W; w0 = 1.3 / W;
        body = pos(4) / (1 + 0.05 * (over + under)); tri = 0.05 * body;
        y0 = pos(2) + under * tri;
        cb = axes(fig, 'Position', [x0, y0, w0, body]);
        imagesc(cb, [0 1], [-lim lim], linspace(-lim, lim, 256)');
        colormap(cb, cmap);
        tk = psn_ticks(-lim, lim, 5);
        set(cb, 'YDir', 'normal', 'XTick', [], 'YAxisLocation', 'right', 'YTick', tk, 'YTickLabel', ...
                arrayfun(@(v) sprintf('%g', v), tk, 'UniformOutput', false), 'FontName', st.font, 'FontSize', st.fs_tick, ...
                'LineWidth', 0.5, 'TickDir', 'out', 'TickLength', [0.02 0.02] * (pos(4) / body), 'Box', 'on', 'Layer', 'top');
        if over
            patch(bg, [x0, x0 + w0, x0 + w0 / 2], [y0 + body, y0 + body, y0 + body + tri], cmap(end, :), 'EdgeColor', 'k', 'LineWidth', 0.5);
        end
        if under
            patch(bg, [x0, x0 + w0, x0 + w0 / 2], [y0, y0, y0 - tri], cmap(1, :), 'EdgeColor', 'k', 'LineWidth', 0.5);
        end
    end
end

function lim = limit(v, q)
% The q-th quantile of |v| (linear interpolation between order statistics, as numpy.percentile).
    v = sort(abs(v(isfinite(v))));
    if isempty(v), lim = 1; return; end
    h = (numel(v) - 1) * q + 1;
    lo = floor(h); hi = min(lo + 1, numel(v));
    lim = v(lo) + (h - lo) * (v(hi) - v(lo));
    if lim == 0, lim = 1; end
end
