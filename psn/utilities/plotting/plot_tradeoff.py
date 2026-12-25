"""The PSN tradeoff figure: estimated recovery against estimated signal distortion."""

import numpy as np

from . import style


def plot_tradeoff(results, figurepath=None, ax=None):
    """Plot recovery (y: the R^2 of the denoised trial average with the signal,
    1 - (distortion + noise left)) against signal distortion (x, in percent of signal
    variance) along the knob, with the chosen operating point marked. The trial average
    sits at zero distortion, at its own recovery.

    The thick solid line is the chosen denoiser: the cross-validated estimate when
    available, with the analytic estimate from GSN's covariances dashed, and a shaded 95%
    interval (1.96 standard errors) of the cross-validated distortion along the curve. With
    results['comparison'], the other standard denoisers are drawn as thin lines. Every
    denoiser has a marker at the setting it would use for the budget, with bars for the 95%
    intervals of both estimates there. Returns the matplotlib axes.
    """
    import matplotlib.pyplot as plt

    with plt.rc_context(style.RC):
        fig = None
        if ax is None:
            fig, ax = plt.subplots(figsize=(110 * style.MM, 80 * style.MM), layout='constrained')
        _draw(ax, results)
        if fig is not None and figurepath is not None:
            fig.savefig(figurepath)
            plt.close(fig)
    return ax


ROOM = 0.36   # share of the panel height kept free below the curves for the legend


def _draw(ax, results):
    tr, op = results['tradeoff'], results['operating_point']
    basis = results['opt_used']['basis']
    mine = f"{basis}_{results['method']}" if isinstance(basis, str) else None
    color = style.COLORS.get(mine, style.CUSTOM)
    shown = []

    def point(at, se, col, big):
        if se is not None:
            ax.errorbar(100 * at['distortion'], at['recovery'],
                        xerr=196 * se['distortion'], yerr=1.96 * se['recovery'], fmt='none',
                        ecolor=col, elinewidth=0.8, capsize=2, capthick=0.8, zorder=5)
        ax.plot(100 * at['distortion'], at['recovery'], 'o', color=col,
                ms=6 if big else 4, mec='white', mew=0.6, zorder=6)

    for key, entry in (results.get('comparison') or {}).items():
        if key == mine:
            continue
        cv = entry['crossval'] if entry['crossval'] is not None else entry['analytic']
        if cv is None:
            continue
        shown.append(cv)
        pt = entry['operating_point']
        label = style.NAMES[key]
        if pt['knob'] is not None:
            at = pt['crossval'] if pt['crossval'] is not None else pt['analytic']
            point(at, pt['crossval_se'] if pt['crossval'] is not None else None,
                  style.COLORS[key], False)
            label += f" ({style.knob_text(key.split('_')[1], pt['knob'])})"
        ax.plot(100 * cv['distortion'], cv['recovery'], '-', color=style.COLORS[key],
                lw=1, label=label)

    main = tr[op['source']] if op['source'] in ('crossval', 'analytic') else (
        tr['crossval'] if tr['crossval'] is not None else tr['analytic'])
    name = (f"{style.basis_label(results)} {results['method']} "
            f"({style.knob_text(results['method'], results['knob'])})")
    if main is not None:
        shown.append(main)
        ax.plot(100 * main['distortion'], main['recovery'], '-', color=color,
                lw=2, label=name, zorder=4)
    if tr['analytic'] is not None and main is not tr['analytic']:
        shown.append(tr['analytic'])
        ax.plot(100 * tr['analytic']['distortion'], tr['analytic']['recovery'],
                color=color, lw=1, ls=(0, (2, 1.5)), label='Analytic estimate (GSN)')
    se = tr.get('crossval_se')
    if se is not None and tr['crossval'] is not None:
        x, y = 100 * tr['crossval']['distortion'], tr['crossval']['recovery']
        ax.fill_betweenx(y, x - 196 * se['distortion'], x + 196 * se['distortion'],
                         color=color, alpha=0.18, lw=0, label='95% interval')
    avg = float(np.ravel(shown[0]['trial_average_recovery'])[0]) if shown else None   # the same for every denoiser
    if avg is not None:
        ax.plot(0, avg, 's', color=style.TRIAL_AVERAGE, ms=5, mec='0.3', mew=0.6,
                label='Trial average', zorder=6)
    est = op.get(op['source'])
    xmax = 10.0
    if est is not None:
        point(est, op.get('crossval_se') if op['source'] == 'crossval' else None, color, True)
        xmax = max(4 * 100 * est['distortion'], 10)
    if op['budget'] is not None and op['metric'] == 'total':
        ax.axvline(100 * op['budget'], ymin=ROOM, color='0.5', lw=0.6, ls=':', zorder=1,
                   label=f"Distortion budget ({100 * op['budget']:g}%)")
    ax.set_xlim(-0.03 * xmax, xmax)
    y = np.concatenate([c['recovery'][100 * c['distortion'] <= xmax] for c in shown]
                       + [[1.0 if avg is None else avg]])
    y = y[np.isfinite(y)]
    pad = 0.05 * max(y.max() - y.min(), 0.1)
    lo, hi = y.min() - pad, y.max() + pad
    style.ygrid(ax)
    if lo < 0:
        ax.axhline(0, color='0.7', lw=0.5, zorder=0)
    ax.set_ylim(lo - (hi - lo) * ROOM / (1 - ROOM), hi)     # the legend sits below the curves
    style.set_ticks(ax.yaxis, lo, hi, 6)                    # the same ticks as the MATLAB figure
    step = 2 if xmax <= 12 else max(1, int(np.floor(xmax / 4 / 5 + 0.5)) * 5)
    ax.set_xticks(np.arange(0, xmax + 1e-9, step))
    ax.set_xlabel('Signal distortion (% of signal variance)')
    ax.set_ylabel('Recovery (R$^2$)')
    handles, labels = ax.get_legend_handles_labels()
    rank = [next((i for i, nm in enumerate(style.NAMES.values()) if lab.startswith(nm)), 9)
            for lab in labels]                            # signal-basis methods first, then SNR
    order = sorted(range(len(labels)), key=lambda i: (rank[i], i))
    handles, labels = [handles[i] for i in order], [labels[i] for i in order]
    ax.legend(handles, labels, loc='lower center', ncol=2, columnspacing=1.2)
