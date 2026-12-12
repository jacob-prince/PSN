"""The PSN tradeoff figure: estimated signal distortion against estimated error removed."""

import numpy as np


def plot_tradeoff(results, figurepath=None, ax=None):
    """Plot error removed (y) against signal distortion (x) along the knob, both in
    percent, with the chosen operating point marked. The trial average sits at (0, 0).

    The solid line is the cross-validated estimate when available; the dashed line is
    the analytic estimate from GSN's covariances. Returns the matplotlib axes.
    """
    import matplotlib.pyplot as plt

    tr, op = results['tradeoff'], results['operating_point']
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
    styles = {'crossval': ('-', 'Cross-validated'), 'analytic': ('--', 'Analytic (GSN)')}
    for name, (ls, label) in styles.items():
        if tr[name] is None:
            continue
        ax.plot(100 * tr[name]['distortion'], 100 * tr[name]['error_removed'], ls,
                color='0.2' if name == op['source'] else '0.6', lw=1.5, label=label)
    ax.plot(0, 0, 'o', color='0.5', ms=6, label='Trial average')
    est = op.get(op['source'])
    if est is not None:
        ax.plot(100 * est['distortion'], 100 * est['error_removed'], 'o', color='C3', ms=7,
                label=f"PSN {results['method']} ({_knob_label(results)})")
        xmax = max(4 * 100 * est['distortion'], 10)
        ax.set_xlim(-0.02 * xmax, xmax)
        y = np.concatenate([100 * tr[k]['error_removed'][100 * tr[k]['distortion'] <= xmax]
                            for k in styles if tr[k] is not None] + [[0.0]])
        y = y[np.isfinite(y)]
        ax.set_ylim(min(y.min(), 0) - 5, max(y.max(), 0) + 5)
    ax.axhline(0, color='0.85', lw=0.8, zorder=0)
    ax.set_xlabel('Signal distortion (% of signal variance)')
    ax.set_ylabel('Error removed (% of trial-average error)')
    ax.legend(frameon=False, fontsize=8)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    if fig is not None:
        fig.tight_layout()
        if figurepath is not None:
            fig.savefig(figurepath, dpi=200)
            plt.close(fig)
    return ax


def _knob_label(results):
    if results['method'] == 'shrinkage':
        return f"blend {results['knob']:.2f}"
    return f"{results['knob']} dims"
