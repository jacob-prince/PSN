"""The PSN diagnostic figure: covariances, signal share per dimension, the tradeoff of every
measured denoiser, and the data before and after denoising. The MATLAB figure
(matlab/utilities/plotting/plot_diagnostic.m) draws the same panels from the same numbers."""

import numpy as np

from . import style

MAXSHOW = 1000
W, H_MM = 180.0, 186.0
WARN = '#C92A2A'
SECOND = '#0B7285'   # the second y-axis of the tradeoff panel


def effective_trials(residuals):
    """Harmonic mean over conditions of the number of valid trials (psn's trial count for the noise in the trial average)."""
    n = np.all(np.isfinite(residuals), axis=0).sum(1)
    n = n[n > 0]
    return float(len(n) / np.sum(1.0 / n))


def span(values, include=(), pad=0.06):
    """Axis limits that contain every finite value and every value in <include>."""
    v = np.concatenate([np.ravel(np.asarray(x, float)) for x in (*values, include)])
    v = v[np.isfinite(v)]
    lo, hi = (float(v.min()), float(v.max())) if v.size else (0.0, 1.0)
    if hi - lo < 1e-9:
        lo, hi = lo - 1, hi + 1
    return lo - pad * (hi - lo), hi + pad * (hi - lo)


def cut_at(x, y, xhi):
    """The curve (x, y) up to x = xhi: points beyond it become NaN and each crossing gets a point on the line x = xhi."""
    xs, ys = [], []
    for i in range(len(x)):
        keep = x[i] <= xhi
        xs.append(x[i] if keep else np.nan); ys.append(y[i] if keep else np.nan)
        if i + 1 < len(x) and np.isfinite([x[i], y[i], x[i + 1], y[i + 1]]).all() and (x[i] - xhi) * (x[i + 1] - xhi) < 0:
            xs.append(xhi); ys.append(y[i] + (xhi - x[i]) / (x[i + 1] - x[i]) * (y[i + 1] - y[i]))
    return np.array(xs), np.array(ys)


def status(results, key, kname):
    """(text, color, pinned): a few words on where the setting came from; red when the budget is not verified."""
    op, opt = results['operating_point'], results['opt_used']
    budget = op['budget']
    pinned = (opt.get('blend') if results['method'] == 'shrinkage' else opt.get('ndims')) is not None
    if pinned:
        return ('Set by user' + ('' if budget is None else '; budget not applied'), WARN if budget is not None else '0.3', True)
    if op['source'] == 'none':
        why = 'no signal in held-out data' if results['tradeoff']['crossval'] is None else 'distortion estimate unreliable'
        return f'Trial average returned: {why}', WARN, False
    est, se = op.get(op['source']), op.get('crossval_se') if op['source'] == 'crossval' else None
    if est is None:
        return 'No signal estimate', WARN, False
    cv = op['source'] == 'crossval'
    value = f"{kname.capitalize()} distortion {100 * est[key]:.1f}%" + (f' $\\pm$ {196 * se[key]:.1f}%' if se is not None else '')
    notes = ([] if cv else ['analytic']) + ([] if budget is None else [f'budget {100 * budget:g}%'])
    text = value + (f" ({'; '.join(notes)})" if notes else '')
    nose = cv and se is None                                         # one held-out condition per fold: nothing to jackknife
    if nose:
        text += '; no interval'
    if budget is None:                                               # nothing was chosen against a budget
        return ('No budget: ' + ('full blend' if results['method'] == 'shrinkage' else 'most error removed') + '; ' + text,
                WARN if nose else '0.3', False)
    over = se is not None and est[key] + 1.96 * se[key] > budget     # the interval reaches past the budget
    return text, WARN if over or nose else '0.3', False


def plot_diagnostic(results, figurepath=None):
    """Draw the diagnostic figure from a psn() result and return the matplotlib figure.

    Under the title: where the setting came from, with the 95% interval of its distortion
    estimate (red when the budget is not verified). Top row, what GSN estimated: the signal
    and noise covariances (one color scale), their eigenvalues, and both as 1.6 SD ellipses
    in the plane of the first two principal components of the data (trial-average
    covariance, signal + noise / trials). The two black lines are the denoiser's basis
    computed within that plane: in the signal basis the axes of the signal ellipse, in
    the SNR basis the two generalized eigenvectors, each as long as its shrinkage weight
    (a weight of 1 reaches the long axis of the data ellipse). Middle row, how the
    denoiser was chosen: the signal share of each basis dimension with the weight the
    denoiser applies to it; recovery against distortion along every measured
    denoiser's setting, with a diamond at the highest recovery any of them
    reaches (past a break in the x-axis when it lies beyond the range drawn; its tick is
    its distortion); and the recovery and distortion of the four standard denoisers at
    their own settings. Bottom row, the result: the denoiser matrix (fitted to all
    conditions, as are the signal shares), the trial-averaged data, the denoised data and
    their difference (unit means removed, one color scale). A dashed tradeoff curve is the
    analytic estimate from GSN's covariances, not cross-validated.

    Units and conditions are in the order of the data. Pointed colorbar ends
    mark values beyond the color range. Bars are approximate 95% intervals (1.96 jackknife
    standard errors) with the fitted filters and the setting held fixed.
    """
    import matplotlib.pyplot as plt

    g = results['gsn_result']
    denoised = results['denoiseddata'] - results['unit_means'][:, None]
    removed = np.nanmean(results['residuals'], axis=2)
    average = denoised + removed
    nunits, nconds = average.shape
    ntrials = results['residuals'].shape[2]
    t = effective_trials(results['residuals'])
    basis = results['opt_used']['basis']
    mine = f"{basis}_{results['method']}" if isinstance(basis, str) else None
    name = style.NAMES.get(mine, f"Custom-basis {results['method']}").replace('SNR ', 'SNR basis ')
    bl = style.basis_label(results).replace('SNR', 'SNR basis')
    color = style.COLORS.get(mine, style.CUSTOM)
    tr, op = results['tradeoff'], results['operating_point']
    key = 'distortion' if op['metric'] == 'total' else 'tuning'
    kname = 'signal' if key == 'distortion' else 'tuning'
    budget = None if op['budget'] is None else 100 * op['budget']

    # Larger matrices are subsampled for display; units and conditions stay in the order of the data
    ou = np.arange(0, nunits, max(1, -(-nunits // MAXSHOW)))
    oc = np.arange(0, nconds, max(1, -(-nconds // MAXSHOW)))
    su = ou

    # Which curve can be drawn. The y-axis is recovery: 1 - (distortion + noise left), a fraction of signal variance
    which = op['source'] if op['source'] in ('crossval', 'analytic') and tr[op['source']] is not None else (
        'crossval' if tr['crossval'] is not None else 'analytic' if tr['analytic'] is not None else None)
    curve = None if which is None else tr[which]
    def r2(e):
        """Recovery of an estimate."""
        return np.asarray(e['recovery'], float)

    r2name = 'Cross-validated recovery (R$^2$)' if which == 'crossval' else 'Recovery (R$^2$), analytic'
    comp = results.get('comparison') or {}
    if curve is None:
        avg = None
    elif 'trial_average_recovery' in curve:                         # psn reports it for every estimate
        avg = float(np.ravel(curve['trial_average_recovery'])[0])
    else:                                                           # older results: the undenoised end of a curve, if there is one
        ends = [tr] + list(comp.values())
        avg = next((float(r2(e[which])[0]) for e in ends if e.get(which) is not None
                    and (len(e['knob']) == 101 and e['knob'][0] == 0 or e['knob'][0] == nunits)), None)
    r2_se = lambda se: se.get('recovery', 0.0)                      # noqa: E731  psn's direct jackknife

    with plt.rc_context(style.RC):
        fig = plt.figure(figsize=(W * style.MM, H_MM * style.MM))

        def panel(x, y, w, h, title=None):
            ax = fig.add_axes([x / W, y / H_MM, w / W, h / H_MM])
            if title:
                style.titles(ax, title)
            return ax

        def image(ax, M, kind, lim, xlabel, bar, shown=None, ylabel=True):
            """<shown>: every matrix drawn on this color scale (the colorbar's pointed ends mark clipping in any of them)."""
            im = ax.imshow(M, cmap=style.cmap(kind), vmin=-lim, vmax=lim, aspect='auto', interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_xlabel(xlabel)
            if ylabel:
                ax.set_ylabel('Units')
            for side in ('top', 'right'):
                ax.spines[side].set_visible(True)
            if bar:
                x0, y0, w0, h0 = ax.get_position().bounds
                shown = [M] if shown is None else shown
                over = max(np.nanmax(m) for m in shown) > lim                    # pointed ends mark clipped values
                under = min(np.nanmin(m) for m in shown) < -lim
                cb = fig.colorbar(im, cax=fig.add_axes([x0 + w0 + 1.2 / W, y0, 1.3 / W, h0]),
                                  extend='both' if over and under else 'max' if over else 'min' if under else 'neither')
                cb.outline.set_linewidth(0.5)
                cb.ax.tick_params(width=0.5, length=2)
                style.set_ticks(cb, -lim, lim, 5)

        def limit(*mats, pct=99):
            return float(np.nanpercentile(np.abs(np.concatenate([m.ravel() for m in mats])), pct)) or 1.0

        # Top row: three square matrices, all from the fit to all conditions
        uu = np.ix_(ou, ou)
        clim = limit(g['cSb'], g['cNb'])
        both = np.concatenate([g['cSb'][uu], g['cNb'][uu]])                       # one scale, one colorbar for the pair
        image(panel(13, 126, 38, 38, 'Signal covariance'), g['cSb'][uu], 'covariance', clim, 'Units', False)
        ax = panel(56, 126, 38, 38, 'Noise covariance')
        image(ax, g['cNb'][uu], 'covariance', clim, 'Units', False, ylabel=False)
        x0, y0, w0, h0 = ax.get_position().bounds
        cb = fig.colorbar(ax.images[0], cax=fig.add_axes([x0 + w0 + 1.2 / W, y0, 1.3 / W, h0]),
                          extend='both' if both.max() > clim and both.min() < -clim else 'max' if both.max() > clim
                          else 'min' if both.min() < -clim else 'neither')
        cb.outline.set_linewidth(0.5); cb.ax.tick_params(width=0.5, length=2)
        style.set_ticks(cb, -clim, clim, 5)
        # Top right: the eigenvalues of the two covariances (of the units shown), noise as it enters the trial average
        ax = panel(113, 126, 29, 38, 'Eigenspectra')
        Ss, Ns = g['cSb'][np.ix_(su, su)], g['cNb'][np.ix_(su, su)] / t
        es = np.sort(np.linalg.eigvalsh(Ss))[::-1]
        en = np.sort(np.linalg.eigvalsh(Ns))[::-1]
        top = max(float(es[0]), float(en[0]), 1e-300)
        rank = np.arange(1, len(es) + 1)
        ax.plot(rank, es, color=style.SIGNAL, label='Signal')
        ax.plot(rank, en, color=style.NOISE, label=f'Noise / {t:.3g} trials')
        ax.set_xlim(0, len(rank) + 1); ax.set_ylim(-0.03 * top, 1.05 * top)                # linear axes
        style.set_ticks(ax.xaxis, 0, len(rank), 5); style.set_ticks(ax.yaxis, 0, 1.05 * top, 5)
        ax.legend(loc='upper right', handlelength=1.2, labelspacing=0.25)
        ax.set_xlabel('Dimension')
        ax.set_ylabel('Variance')
        style.ygrid(ax)
        # Inset: the same two spectra on log-log axes (eigenvalues below 1e-4 of the largest are drawn at that floor)
        axi = fig.add_axes([125 / W, 133.5 / H_MM, 15.5 / W, 17.5 / H_MM])
        floor = top * 1e-4
        axi.plot(rank, np.maximum(es, floor), color=style.SIGNAL, lw=1)
        axi.plot(rank, np.maximum(en, floor), color=style.NOISE, lw=1)
        axi.set_xscale('log'); axi.set_yscale('log')
        axi.set_xlim(0.8, len(rank) * 1.25); axi.set_ylim(floor / 2, top * 2)
        axi.set_xticks([10.0 ** k for k in range(0, int(np.floor(np.log10(len(rank)))) + 1)])
        axi.set_yticks([10.0 ** k for k in range(int(np.ceil(np.log10(floor))), int(np.floor(np.log10(top * 2))) + 1, 2)])
        axi.minorticks_off()
        axi.tick_params(labelsize=5, length=1.5, pad=1)
        for side in ('top', 'right'):                                  # the inset sits in a box
            axi.spines[side].set_visible(True)

        # Top right: the two covariances as ellipses in the plane of the first two principal components of the data
        ax = panel(152, 126, 25, 38, 'Distributions')
        w, P = np.linalg.eigh((Ss + Ns + (Ss + Ns).T) / 2)
        P = P[:, [-1, -2]] if P.shape[1] > 1 else np.hstack([P, P])
        P = P * np.where(P[np.argmax(np.abs(P), 0), [0, 1]] >= 0, 1, -1)       # largest entry of each PC positive
        th = np.linspace(0, 2 * np.pi, 200)
        circle = np.vstack([np.cos(th), np.sin(th)])

        def ellipse(M):
            ev, Q = np.linalg.eigh((M + M.T) / 2)
            return 1.6 * (Q * np.sqrt(np.maximum(ev, 0))) @ Q.T @ circle

        S2, N2 = P.T @ Ss @ P, P.T @ Ns @ P
        e = ellipse(S2 + N2); ax.fill(e[0], e[1], color='0.85', lw=0, label='Data')
        e = ellipse(N2); ax.plot(e[0], e[1], color=style.NOISE, lw=1.2, label=f'Noise / {t:.3g} trials')
        e = ellipse(S2); ax.plot(e[0], e[1], color=style.SIGNAL, lw=1.5, label='Signal')
        r = 1.6 * np.sqrt(max(float(w[-1]), 1e-300)) * 1.08
        # The denoiser's basis within this plane: signal eigenvectors, or generalized eigenvectors with their weights
        if isinstance(basis, str):
            if basis == 'signal':
                ev, Q = np.linalg.eigh((S2 + S2.T) / 2)
                B = Q[:, ::-1] * (1.6 * np.sqrt(np.maximum(ev[::-1], 0)))           # the axes of the signal ellipse
            else:
                ev, Q = np.linalg.eigh((S2 + N2 + (S2 + N2).T) / 2)
                ev = np.maximum(ev, 1e-300)
                Wh, Wih = (Q * np.sqrt(ev)) @ Q.T, (Q / np.sqrt(ev)) @ Q.T
                lam, U = np.linalg.eigh(Wih @ S2 @ Wih)
                B = Wh @ U[:, ::-1]
                B = B / np.maximum(np.linalg.norm(B, axis=0), 1e-300) * np.clip(lam[::-1], 0, 1) * (r / 1.08)
            for j in range(2):
                ax.plot([-B[0, j], B[0, j]], [-B[1, j], B[1, j]], color=style.WEIGHT, lw=0.8,
                        ls='-' if j == 0 else (0, (2, 1.5)), label=f"{'SNR' if basis == 'snr' else 'Signal'} dim {j + 1}")
        ylo = r - 2 * r * 38 / 25                                   # equal scale on both axes (panel is 25 x 38 mm); legend below
        ax.set_xlim(-r, r); ax.set_ylim(ylo, r)
        style.set_ticks(ax.xaxis, -r, r, 3); style.set_ticks(ax.yaxis, ylo, r, 5)
        ax.set_xlabel('Data PC1'); ax.set_ylabel('Data PC2', labelpad=1)
        ax.legend(loc='lower center', handlelength=1.2, labelspacing=0.25, borderaxespad=0.1)

        # Middle left: signal share and denoiser weight per dimension (full fit)
        ax = panel(13, 66, 38, 40, 'Signal fraction per dimension')
        dims = np.arange(1, len(results['signalvar']) + 1)
        s, n = np.maximum(results['signalvar'], 0), np.maximum(results['noisevar'], 0) / t
        share = s / np.maximum(s + n, 1e-300)
        applied = (1 - results['knob'] + results['knob'] * results['weights'] if results['method'] == 'shrinkage'
                   else results['weights'])
        room = 0.22
        ax.step(dims, share, where='mid', color=style.SIGNAL, label='Signal / (signal + noise)')   # steps, like the weight
        ax.step(dims, applied, where='mid', color=style.WEIGHT, lw=1,
                label=f"Weight ({style.knob_text(results['method'], results['knob'])})")
        if len(dims) >= 20:
            ax.set_xscale('log')
            ax.set_xlim(0.8, len(dims) * 1.25)
            ax.set_xticks([10.0 ** k for k in range(0, int(np.floor(np.log10(len(dims)))) + 1)])
            ax.minorticks_off()
        else:
            ax.set_xlim(0.5, len(dims) + 0.5)
            ax.set_xticks(range(1, len(dims) + 1, max(1, -(-len(dims) // 5))))
        ax.set_ylim(*span([share, applied, [0, 1]], pad=0.03))
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - (hi - lo) * room / (1 - room), hi)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ['0', '0.25', '0.5', '0.75', '1'])
        ax.set_xlabel(f'{bl} dimension')
        ax.set_ylabel('Fraction')
        style.ygrid(ax)
        ax.legend(loc='lower left', labelspacing=0.25)

        # Middle: recovery against distortion along every denoiser's setting, on the configured distortion metric
        ax = panel(67, 66, 37, 40, 'Distortion tradeoff')
        if curve is None:
            ax.text(0.5, 0.5, 'No signal detected:\nno tradeoff estimate', transform=ax.transAxes, ha='center', va='center',
                    fontsize=style.FS_LABEL, color='0.4')
            ax.set_xticks([]); ax.set_yticks([])
        else:
            x, y = 100 * np.asarray(curve[key], float), r2(curve)
            est = op.get(which)
            se = op.get('crossval_se') if which == 'crossval' else None
            pts_x, pts_y = [0.0], [] if avg is None else [avg]
            if est is not None:
                ex, ey = 100 * est[key], float(r2(est))
                bx, by = (196 * se[key], 1.96 * r2_se(se)) if se is not None else (0.0, 0.0)
                pts_x += [ex - bx, ex + bx]; pts_y += [ey - by, ey + by]
            for k, e in comp.items():                                   # every operating point drawn must be in view
                pt = e['operating_point']
                if k != mine and e.get(which) is not None and pt['knob'] is not None and pt.get(which) is not None:
                    e_se = pt.get('crossval_se') if which == 'crossval' else None
                    pts_x.append(100 * pt[which][key] + (196 * e_se[key] if e_se else 0.0))
            xhi = max(3 * budget if budget else 15.0, 1.08 * max(pts_x))
            inview = np.isfinite(x) & np.isfinite(y) & (x <= xhi)
            ax.axvline(0, color='0.7', lw=0.5, zorder=0)
            if budget is not None:
                ax.axvline(budget, color='0.5', lw=0.6, ls=':', zorder=1)
                ax.text(budget, 1.0, f'{budget:g}% budget ', transform=ax.get_xaxis_transform(), ha='right', va='top',
                        fontsize=style.FS_TICK, color='0.4')
            others_x, others_y = [], []
            best = (-np.inf, 0.0, color)                                # the highest recovery on any curve: (recovery, distortion, color)
            for xb, yb, cb in [(x, y, color)] + [(100 * np.asarray(e[which][key], float), r2(e[which]), style.COLORS[k])
                                                 for k, e in comp.items() if k != mine and e.get(which) is not None]:
                okb = np.isfinite(xb) & np.isfinite(yb)
                if okb.any() and yb[okb].max() > best[0]:
                    best = (float(yb[okb].max()), float(xb[okb][np.argmax(yb[okb])]), cb)
            showbest = np.isfinite(best[0]) and (est is None or best[0] > ey)
            far = showbest and best[1] > xhi                            # drawn past a break in the x-axis
            if showbest:
                pts_y.append(best[0])
            for k, e in comp.items():                                   # the other standard denoisers, thin, same estimate
                if k == mine or e.get(which) is None:
                    continue
                xo, yo = 100 * np.asarray(e[which][key], float), r2(e[which])
                ok = np.isfinite(xo) & np.isfinite(yo) & (xo <= xhi)
                others_x.append(xo[ok]); others_y.append(yo[ok])
                ax.plot(*cut_at(xo, yo, xhi), color=style.COLORS[k], lw=0.9, ls='-' if which == 'crossval' else (0, (2, 1.5)), zorder=2)
                pt = e['operating_point']
                if pt['knob'] is not None and pt.get(which) is not None:
                    px, py = 100 * pt[which][key], float(r2(pt[which]))
                    e_se = pt.get('crossval_se') if which == 'crossval' else None
                    qx, qy = (196 * e_se[key], 1.96 * r2_se(e_se)) if e_se else (0.0, 0.0)
                    ax.errorbar(px, py, xerr=qx or None, yerr=qy or None, fmt='o', color=style.COLORS[k], ms=4, mec='white',
                                mew=0.6, elinewidth=0.7, capsize=1.5, capthick=0.7, zorder=5)
                    others_x.append([px - qx, px + qx]); others_y.append([py - qy, py + qy])
            ax.plot(*cut_at(x, y, xhi), color=color, lw=1.8, ls='-' if which == 'crossval' else (0, (2, 1.5)), zorder=3)
            if avg is not None:
                ax.plot(0, avg, 's', color=style.TRIAL_AVERAGE, ms=5, mec='0.3', mew=0.6, zorder=6)
            if est is not None:
                ax.errorbar(ex, ey, xerr=bx or None, yerr=by or None, fmt='o', color=color, ms=6, mec='white', mew=0.6,
                            elinewidth=0.8, capsize=2, capthick=0.8, zorder=6)
            xlo = span([x[inview], pts_x, *others_x], include=[0, xhi], pad=0.04)[0]
            ax.set_xlim(xlo, xhi + (0.24 * (xhi - xlo) if far else 0))
            ax.set_ylim(*span([y[inview], pts_y, *others_y]))
            xt = style.ticks(xlo, xhi, 5)
            xtl = [f'{v:g}' for v in xt]
            if showbest:
                xb = xhi + 0.15 * (xhi - xlo) if far else best[1]
                ax.plot(xb, best[0], 'D', ms=5, mfc='white', mec=best[2], mew=1.2, zorder=7)
            if far:                                                     # its tick is its distortion; slashes mark the break
                xt, xtl = xt + [xb], xtl + [f'{best[1]:.0f}' if best[1] >= 10 else f'{best[1]:.1f}']
                y0, dy = ax.get_ylim()[0], 0.02 * np.diff(ax.get_ylim())[0]
                for o in (-0.012, 0.012):
                    c = xhi + (0.06 + o) * (xhi - xlo)
                    ax.plot([c - 0.008 * (xhi - xlo), c + 0.008 * (xhi - xlo)], [y0 - dy, y0 + dy], color='k', lw=0.8,
                            clip_on=False, zorder=8)
            ax.set_xticks(xt, labels=xtl)
            style.set_ticks(ax.yaxis, *ax.get_ylim(), 7)
            ax.set_xlabel(f'{kname.capitalize()} distortion (%)')
            ax.set_ylabel(r2name)
            style.ygrid(ax)
            n0 = None if avg is None else 1 - avg                   # error of the trial average, as a fraction of signal variance
            if n0 is not None and n0 > 1e-12:                       # the same curves as error removed relative to the trial average
                right = ax.secondary_yaxis('right', functions=(lambda v: 100 * (1 - (1 - v) / n0), lambda v: 1 - n0 * (1 - v / 100)))
                right.set_ylabel('Error removed vs. trial avg. (%)', color=SECOND)
                ylo, yhi = ax.get_ylim()
                style.set_ticks(right.yaxis, 100 * (1 - (1 - ylo) / n0), 100 * (1 - (1 - yhi) / n0), 6)
                right.tick_params(colors=SECOND); right.spines['right'].set_color(SECOND)

        # Middle right: the four standard denoisers, each at its own setting
        keys = [k for k in style.NAMES if k in comp]
        _, _, pinned = status(results, key, kname)
        if keys:
            axe = panel(137, 66, 17, 40)
            axd = panel(160, 66, 17, 40)
            fig.text((137 + 40 / 2) / W, (66 + 40) / H_MM + 2 / 72 * 25.4 / H_MM, 'Denoiser comparison', ha='center', va='bottom',
                     fontsize=style.FS_TITLE)
            axe.set_xlabel('Recovery (R$^2$)')
            axd.set_xlabel('Distortion (%)' if key == 'distortion' else 'Tuning dist. (%)')
            labels, xe, xd = [], [] if avg is None else [avg], [0.0] + ([budget] if budget is not None else [])
            for i, k in enumerate(keys):
                pt = comp[k]['operating_point']
                nm = '\n'.join(style.NAMES[k].replace('SNR ', 'SNR basis ').rsplit(' ', 1))
                at = None if pt['knob'] is None else pt['crossval'] if pt['crossval'] is not None else pt['analytic']
                if at is None:
                    applied = k == mine and op['source'] != 'none'  # psn ran this denoiser although nothing estimates it
                    labels.append(f"{nm}\n{style.knob_text(results['method'], results['knob'])}\nno estimate" if applied
                                  else f'{nm}\nno setting')
                    continue
                labels.append(f"{nm}\n{style.knob_text(k.split('_')[1], pt['knob'])}" + ('\nset by user' if k == mine and pinned else ''))
                e = pt['crossval_se'] if pt['crossval'] is not None else None
                for axx, val, b, lim in ((axe, float(r2(at)), 1.96 * r2_se(e) if e else 0.0, xe),
                                         (axd, 100 * at[key], 196 * e[key] if e else 0.0, xd)):
                    lim += [val - b, val + b]
                    # the chosen denoiser is a hollow ring, so that a short interval stays visible inside it
                    axx.plot(val, i, 'o', ms=7 if k == mine else 4, mfc='white' if k == mine else style.COLORS[k],
                             mec=style.COLORS[k] if k == mine else 'white', mew=1.3 if k == mine else 0.6, zorder=5)
                    if b:
                        axx.errorbar(val, i, xerr=b, fmt='none', ecolor=style.COLORS[k], elinewidth=0.8, capsize=2,
                                     capthick=0.8, zorder=6 if k == mine else 4)
            for axx, lim in ((axe, xe), (axd, xd)):
                axx.set_ylim(len(keys) - 0.5, -0.5)
                axx.set_xlim(*span([lim], pad=0.12))
                style.set_ticks(axx.xaxis, *axx.get_xlim(), 3)
                axx.grid(True, axis='x', **style.GRID); axx.set_axisbelow(True)
            axd.axvline(0, color='0.7', lw=0.5, zorder=0)
            if avg is not None:
                axe.axvline(avg, color=style.TRIAL_AVERAGE, lw=1.2, zorder=1)      # the trial average
            if budget is not None:
                axd.axvline(budget, color='0.5', lw=0.6, ls=':', zorder=1)
            axe.set_yticks(range(len(keys)), labels, fontsize=style.FS_TICK, linespacing=1.0)
            for tl, k in zip(axe.get_yticklabels(), keys):
                tl.set_color(style.COLORS[k])
            axd.set_yticks(range(len(keys)), [])

        # Bottom row: the denoiser that results, the data before and after, and what was removed
        D = results['denoiser'].T
        image(panel(13, 11, 32, 32, 'Denoiser'), D[uu], 'covariance',
              limit(D - np.diag(np.diag(D))), 'Units', True)
        uc = np.ix_(ou, oc)
        dlim = limit(average, pct=90)
        image(panel(66, 11, 31, 32, 'Trial average'), average[uc], 'data', dlim, 'Conditions', False)
        image(panel(102, 11, 31, 32, 'Denoised signal estimate'),
              denoised[uc], 'data', dlim, 'Conditions', False, ylabel=False)
        image(panel(138, 11, 31, 32, 'Residual (noise)'), removed[uc], 'data', dlim, 'Conditions', True,
              shown=[average[uc], denoised[uc], removed[uc]], ylabel=False)

        trials = f'{ntrials} trials' if abs(t - ntrials) < 1e-9 else f'{ntrials} trials ({t:.3g} effective)'
        pieces = ['PSN denoising, ', name, f': '
                  f'{nunits} units $\\times$ {nconds} conditions $\\times$ {trials}']
        rend = fig.canvas.get_renderer()

        def width(text):                                            # as a fraction of the figure width
            tt = fig.text(0, 0, text, fontsize=style.FS_FIG)
            wd = tt.get_window_extent(rend).width / fig.bbox.width
            if text.endswith(' '):                                  # a trailing space has no extent: measure it against a dot
                wd = width(text + '.') - width('.')
            tt.remove()
            return wd

        x0 = 0.5 - width(''.join(pieces)) / 2                       # one centered line, the method's name in its color
        for i, (piece, col) in enumerate(zip(pieces, ('black', color, 'black'))):
            fig.text(x0 + (width(''.join(pieces[:i])) if i else 0), (H_MM - 4) / H_MM, piece, ha='left', va='center',
                     fontsize=style.FS_FIG, color=col)
        text, col, _ = status(results, key, kname)
        if results.get('selection') is not None:                    # method 'best': say how the method came about
            text += '; best of four' if results['selection'].get(mine) is not None else '; fallback, no usable estimate'
        fig.text(0.5, (H_MM - 9) / H_MM, text, ha='center', va='center', fontsize=style.FS_LABEL, color=col)
        if figurepath is not None:
            fig.savefig(figurepath)
            plt.close(fig)
    return fig
