"""The PSN tradeoff figure: estimated signal distortion against estimated error removed."""

import numpy as np

NAMES = {'signal_truncation': 'Signal-PC truncation', 'signal_shrinkage': 'Signal-PC shrinkage',
         'snr_truncation': 'SNR truncation', 'snr_shrinkage': 'SNR shrinkage'}
COLORS = {'signal_truncation': 'C0', 'signal_shrinkage': 'C2', 'snr_truncation': 'C1',
          'snr_shrinkage': 'C3'}


def plot_tradeoff(results, figurepath=None, ax=None):
    """Plot error removed (y) against signal distortion (x) along the knob, both in
    percent, with the chosen operating point marked. The trial average sits at (0, 0).

    The thick solid line is the chosen denoiser: the cross-validated estimate when
    available, with the analytic estimate from GSN's covariances dashed. The shaded band is
    the 95% interval (1.96 standard errors) of the cross-validated distortion along the
    curve, and the bars at the operating point are the 95% intervals of both estimates.
    With results['comparison'], the other standard denoisers are drawn as thin lines with
    the setting each would use for the same budget. Returns the matplotlib axes.
    """
    import matplotlib.pyplot as plt

    tr, op = results['tradeoff'], results['operating_point']
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.6, 3.8))
    basis = results['opt_used']['basis']
    mine = f"{basis}_{results['method']}" if isinstance(basis, str) else None
    color = COLORS.get(mine, 'k')
    shown = [tr[name] for name in ('crossval', 'analytic') if tr[name] is not None]

    for key, entry in (results.get('comparison') or {}).items():
        if key == mine:
            continue
        cv = entry['crossval'] if entry['crossval'] is not None else entry['analytic']
        if cv is None:
            continue
        shown.append(cv)
        point = entry['operating_point']
        label = NAMES[key]
        if point['knob'] is not None:
            at = point['crossval'] if point['crossval'] is not None else point['analytic']
            ax.plot(100 * at['distortion'], 100 * at['error_removed'], 'o', color=COLORS[key],
                    ms=4.5, zorder=3)
            label += f" ({_knob_text(key.split('_')[1], point['knob'])})"
        ax.plot(100 * cv['distortion'], 100 * cv['error_removed'], '-', color=COLORS[key],
                lw=1, alpha=0.9, label=label)

    main = tr[op['source']] if op['source'] in ('crossval', 'analytic') else (
        tr['crossval'] if tr['crossval'] is not None else tr['analytic'])
    name = f"{_basis_label(results)} {results['method']} ({_knob_label(results)})"
    if main is not None:
        ax.plot(100 * main['distortion'], 100 * main['error_removed'], '-', color=color,
                lw=2.2, label=name, zorder=4)
    if tr['analytic'] is not None and main is not tr['analytic']:
        ax.plot(100 * tr['analytic']['distortion'], 100 * tr['analytic']['error_removed'], '--',
                color=color, lw=1, alpha=0.6, label='Analytic estimate (GSN)')
    se = tr.get('crossval_se')
    if se is not None and tr['crossval'] is not None:
        x, y = 100 * tr['crossval']['distortion'], 100 * tr['crossval']['error_removed']
        ax.fill_betweenx(y, x - 196 * se['distortion'], x + 196 * se['distortion'],
                         color=color, alpha=0.15, lw=0, label='95% interval')
    ax.plot(0, 0, 'o', color='0.5', ms=6, label='Trial average', zorder=5)
    est = op.get(op['source'])
    se_at = op.get('crossval_se') if op['source'] == 'crossval' else None
    if est is not None and se_at is not None:
        ax.errorbar(100 * est['distortion'], 100 * est['error_removed'],
                    xerr=196 * se_at['distortion'], yerr=196 * se_at['error_removed'],
                    fmt='none', ecolor=color, elinewidth=1.2, capsize=2.5, zorder=5)
    xmax = 10.0
    if est is not None:
        ax.plot(100 * est['distortion'], 100 * est['error_removed'], 'o', color=color, ms=8,
                mec='w', mew=1, zorder=6)
        xmax = max(4 * 100 * est['distortion'], 10)
    if op['budget'] is not None and op['metric'] == 'total':
        ax.axvline(100 * op['budget'], color='0.5', lw=0.8, ls=':', zorder=1)
    ax.set_xlim(-0.02 * xmax, xmax)
    y = np.concatenate([100 * c['error_removed'][100 * c['distortion'] <= xmax] for c in shown]
                       + [[0.0]])
    y = y[np.isfinite(y)]
    lo, hi = min(y.min(), 0) - 5, max(y.max(), 0) + 5
    ax.set_ylim(lo - 0.55 * (hi - lo), hi)               # room for the legend under the curves
    ax.set_yticks([v for v in ax.get_yticks() if lo <= v <= hi])
    ax.axhline(0, color='0.85', lw=0.8, zorder=0)
    ax.set_xlabel('Signal distortion (% of signal variance)')
    ax.set_ylabel('Error removed (% of trial-average error)')
    handles, labels = ax.get_legend_handles_labels()
    rank = [next((i for i, nm in enumerate(NAMES.values()) if lab.startswith(nm)), 9)
            for lab in labels]                            # signal-basis methods first, then SNR
    order = sorted(range(len(labels)), key=lambda i: (rank[i], i))
    ax.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False,
              fontsize=7, loc='lower right')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    if fig is not None:
        fig.tight_layout()
        if figurepath is not None:
            fig.savefig(figurepath, dpi=200)
            plt.close(fig)
    return ax


def _basis_label(results):
    basis = results['opt_used']['basis']
    return {'signal': 'Signal-PC', 'snr': 'SNR'}.get(basis if isinstance(basis, str) else None,
                                                     'Custom-basis')


def _knob_text(method, knob):
    return f'blend {knob:.2f}' if method == 'shrinkage' else f'{int(knob)} dims'


def _knob_label(results):
    return _knob_text(results['method'], results['knob'])
