"""The PSN diagnostic figure: covariances, basis spectrum, tradeoff, and the data before and
after denoising."""

import numpy as np

from . import style
from .plot_tradeoff import _draw

MAXSHOW = 1000   # matrices larger than this are subsampled for display
W, H = 180.0, 166.0   # figure size in mm; panel positions below are in mm from the lower left


def plot_diagnostic(results, figurepath=None):
    """Draw eight panels from a psn() result and return the matplotlib figure.

    Top row: GSN's signal and noise covariances (one color scale) and the denoiser matrix.
    Middle row: the signal and trial-average noise variance in each basis dimension with the
    weight the denoiser applies to it, and the tradeoff between signal distortion and error
    removed (see plot_tradeoff). Bottom row: the trial-averaged data, the denoised data and
    their difference (unit means removed, one color scale).
    """
    import matplotlib.pyplot as plt

    g = results['gsn_result']
    denoised = results['denoiseddata'] - results['unit_means'][:, None]
    removed = np.nanmean(results['residuals'], axis=2)            # trial average - denoised
    average = denoised + removed
    nunits, nconds = average.shape
    t = results['residuals'].shape[2]
    method = f"{style.basis_label(results)} {results['method']}"
    setting = style.knob_text(results['method'], results['knob'])

    with plt.rc_context(style.RC):
        fig = plt.figure(figsize=(W * style.MM, H * style.MM))

        def panel(x, y, w, h, title):
            ax = fig.add_axes([x / W, y / H, w / W, h / H])
            ax.set_title(title, pad=4)
            return ax

        def image(ax, M, kind, lim, xlabel, bar):
            M = M[::max(1, -(-M.shape[0] // MAXSHOW)), ::max(1, -(-M.shape[1] // MAXSHOW))]
            im = ax.imshow(M, cmap=style.cmap(kind), vmin=-lim, vmax=lim, aspect='auto',
                           interpolation='nearest',
                           extent=(0, nunits if xlabel == 'Units' else nconds, nunits, 0))
            ax.set_xlabel(xlabel)
            ax.set_ylabel('Units')
            for side in ('top', 'right'):
                ax.spines[side].set_visible(True)
            if bar:
                x0, y0, w0, h0 = ax.get_position().bounds
                cb = fig.colorbar(im, cax=fig.add_axes([x0 + w0 + 1.2 / W, y0, 1.3 / W, h0]))
                cb.outline.set_linewidth(0.5)
                cb.ax.tick_params(width=0.5, length=2)

        def limit(*mats, pct=99):
            return float(np.nanpercentile(np.abs(np.concatenate([m.ravel() for m in mats])), pct)) or 1.0

        # Top row: three square matrices
        clim = limit(g['cSb'], g['cNb'])
        image(panel(13, 115, 38, 38, 'Signal covariance'), g['cSb'], 'covariance', clim, 'Units', False)
        image(panel(64, 115, 38, 38, 'Noise covariance'), g['cNb'], 'covariance', clim, 'Units', True)
        D = results['denoiser'].T
        image(panel(127, 115, 38, 38, 'Denoiser, fitted to all conditions'), D, 'denoiser', limit(D - np.diag(np.diag(D))), 'Units', True)

        # Middle row: the spectrum and the tradeoff, each with its legend inside
        ax = panel(13, 60, 66, 40, 'Variance per dimension')
        dims = np.arange(1, len(results['signalvar']) + 1)
        top = max(float(np.max(results['signalvar'])), float(np.max(results['noisevar'])) / t, 1e-12)
        floor = top * 1e-4                               # smaller variances are drawn at the floor
        room = 0.22                                      # share of the height kept free for the legend
        decades = np.log10(2 * top / floor)
        ax.plot(dims, np.maximum(results['signalvar'], floor), color=style.SIGNAL, label='Signal')
        ax.plot(dims, np.maximum(results['noisevar'] / t, floor), color=style.NOISE,
                label=f'Noise / {t} trials')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_ylim(floor / 10 ** (decades * room / (1 - room)), top * 2)
        ax.set_yticks([v for v in 10.0 ** np.arange(-30, 30) if floor * 0.99 <= v <= top * 2])
        ax.minorticks_off()
        ax.set_xlabel(f'{style.basis_label(results)} dimension')
        ax.set_ylabel('Variance')
        style.ygrid(ax)
        ax2 = ax.twinx()
        ax2.spines['right'].set_visible(True)
        if results['method'] == 'shrinkage':
            applied = 1 - results['knob'] + results['knob'] * results['weights']
        else:
            applied = results['weights']
        ax2.step(dims, applied, where='mid', color=style.WEIGHT, lw=1, label='Denoiser weight')
        ax2.set_ylim(-1.03 * room / (1 - room) - 0.03, 1.03)
        ax2.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax2.set_ylabel('Denoiser weight')
        lines = ax.get_lines() + ax2.get_lines()
        ax2.legend(lines, [ln.get_label() for ln in lines], loc='lower center', ncol=3,
                   columnspacing=1.2)

        ax = panel(108, 60, 66, 40, 'Distortion tradeoff')
        _draw(ax, results)
        ax.set_xlabel('Signal distortion (%)')
        ax.set_ylabel('Error removed (%)')

        # Bottom row: the data before and after, and what was removed
        dlim = limit(average, pct=90)          # tight, so that what was removed is visible on the shared scale
        image(panel(13, 11, 44, 32, 'Trial-averaged data'), average, 'data', dlim, 'Conditions', False)
        fit = 'cross-fitted' if results.get('output') == 'crossfit' else 'fitted to all conditions'
        image(panel(69, 11, 44, 32, f'Denoised data, {fit}'), denoised, 'data', dlim, 'Conditions', False)
        image(panel(125, 11, 44, 32, 'Removed (trial average - denoised)'), removed, 'data', dlim,
              'Conditions', True)

        fig.text(0.5, (H - 4) / H, f'PSN denoising, {method} ({setting}): {nunits} units $\\times$ '
                 f'{nconds} conditions $\\times$ {t} trials', ha='center', va='center',
                 fontsize=style.FS_FIG)
        if figurepath is not None:
            fig.savefig(figurepath)
            plt.close(fig)
    return fig
