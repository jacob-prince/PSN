"""The PSN tradeoff figure: estimated signal distortion against estimated error removed."""

import numpy as np
from matplotlib.ticker import MaxNLocator

from . import style


def plot_tradeoff(results, figurepath=None, ax=None):
    """Plot error removed (y) against signal distortion (x) along the knob, both in
    percent, with the chosen operating point marked. The trial average sits at (0, 0).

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


ROOM = 0.36   # share of the panel height kept free below zero for the legend


def _draw(ax, results):
    tr, op = results['tradeoff'], results['operating_point']
    basis = results['opt_used']['basis']
    mine = f"{basis}_{results['method']}" if isinstance(basis, str) else None
    color = style.COLORS.get(mine, style.CUSTOM)
    shown = []

    def point(at, se, col, big):
        if se is not None:
            ax.errorbar(100 * at['distortion'], 100 * at['error_removed'],
                        xerr=196 * se['distortion'], yerr=196 * se['error_removed'], fmt='none',
                        ecolor=col, elinewidth=0.8, capsize=2, capthick=0.8, zorder=5)
        ax.plot(100 * at['distortion'], 100 * at['error_removed'], 'o', color=col,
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
        ax.plot(100 * cv['distortion'], 100 * cv['error_removed'], '-', color=style.COLORS[key],
                lw=1, label=label)

    main = tr[op['source']] if op['source'] in ('crossval', 'analytic') else (
        tr['crossval'] if tr['crossval'] is not None else tr['analytic'])
    name = (f"{style.basis_label(results)} {results['method']} "
            f"({style.knob_text(results['method'], results['knob'])})")
    if main is not None:
        shown.append(main)
        ax.plot(100 * main['distortion'], 100 * main['error_removed'], '-', color=color,
                lw=2, label=name, zorder=4)
    if tr['analytic'] is not None and main is not tr['analytic']:
        shown.append(tr['analytic'])
        ax.plot(100 * tr['analytic']['distortion'], 100 * tr['analytic']['error_removed'],
                color=color, lw=1, ls=(0, (2, 1.5)), label='Analytic estimate (GSN)')
    se = tr.get('crossval_se')
    if se is not None and tr['crossval'] is not None:
        x, y = 100 * tr['crossval']['distortion'], 100 * tr['crossval']['error_removed']
        ax.fill_betweenx(y, x - 196 * se['distortion'], x + 196 * se['distortion'],
                         color=color, alpha=0.18, lw=0, label='95% interval')
    ax.plot(0, 0, 's', color=style.TRIAL_AVERAGE, ms=5, mec='0.3', mew=0.6,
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
    y = np.concatenate([100 * c['error_removed'][100 * c['distortion'] <= xmax] for c in shown]
                       + [[0.0]])
    y = y[np.isfinite(y)]
    lo, hi = min(y.min(), 0) - 5, max(y.max(), 0) + 5
    style.ygrid(ax)
    ax.axhline(0, color='0.7', lw=0.5, zorder=0)
    ax.set_ylim(lo - (hi - lo) * ROOM / (1 - ROOM), hi)     # the legend sits below the curves
    ax.set_yticks([v for v in ax.get_yticks() if lo <= v <= hi])
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.set_xlabel('Signal distortion (% of signal variance)')
    ax.set_ylabel('Error removed (% of trial-average error)')
    handles, labels = ax.get_legend_handles_labels()
    rank = [next((i for i, nm in enumerate(style.NAMES.values()) if lab.startswith(nm)), 9)
            for lab in labels]                            # signal-basis methods first, then SNR
    order = sorted(range(len(labels)), key=lambda i: (rank[i], i))
    handles, labels = [handles[i] for i in order], [labels[i] for i in order]
    ax.legend(handles, labels, loc='lower center', ncol=2, columnspacing=1.2)
