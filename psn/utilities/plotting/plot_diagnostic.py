"""The PSN diagnostic figure: covariances, basis spectrum, tradeoff, and the data before and
after denoising."""

import numpy as np

from . import style
from .plot_tradeoff import _draw

MAXSHOW = 1000   # matrices larger than this are subsampled for display
W, H = 180.0, 108.0   # figure size in mm; panel positions below are in mm from the lower left


def plot_diagnostic(results, figurepath=None):
    """Draw eight panels from a psn() result and return the matplotlib figure.

    Top row: GSN's signal and noise covariances (one color scale); the signal and
    trial-average noise variance in each basis dimension with the weight the denoiser
    applies to it; the tradeoff between signal distortion and error removed (see
    plot_tradeoff). Bottom row: the trial-averaged data, the denoised data and their
    difference (unit means removed, one color scale), and the denoiser matrix.
    """
    import matplotlib.pyplot as plt
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea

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

        def panel(x, y, w, h):
            return fig.add_axes([x / W, y / H, w / W, h / H])

        def image(ax, M, kind, lim, xlabel, bar):
            M = M[::max(1, -(-M.shape[0] // MAXSHOW)), ::max(1, -(-M.shape[1] // MAXSHOW))]
            im = ax.imshow(M, cmap=style.cmap(kind), vmin=-lim, vmax=lim, aspect='auto',
                           interpolation='nearest',
                           extent=(0, nunits if xlabel == 'Units' else nconds, nunits, 0))
            ax.set_xlabel(xlabel)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(True)
            if bar:
                x0, y0, w0, h0 = ax.get_position().bounds
                cb = fig.colorbar(im, cax=fig.add_axes([x0 + w0 + 1.2 / W, y0, 1.3 / W, h0]))
                cb.outline.set_linewidth(0.5)
                cb.ax.tick_params(width=0.5, length=2)

        def limit(*mats, pct=99):
            return float(np.nanpercentile(np.abs(np.concatenate([m.ravel() for m in mats])), pct)) or 1.0

        # Top row: two square covariances, the spectrum and the tradeoff
        clim = limit(g['cSb'], g['cNb'])
        ax = panel(11, 66, 27, 27)
        image(ax, g['cSb'], 'covariance', clim, 'Units', False)
        ax.set_ylabel('Units')
        style.titles(ax, 'Signal covariance', 'GSN estimate')
        ax = panel(46, 66, 27, 27)
        image(ax, g['cNb'], 'covariance', clim, 'Units', True)
        style.titles(ax, 'Noise covariance', 'GSN estimate, single trial')

        ax = panel(93, 66, 31, 27)
        dims = np.arange(1, len(results['signalvar']) + 1)
        top = max(float(np.max(results['signalvar'])), float(np.max(results['noisevar'])) / t, 1e-12)
        floor = top * 1e-4                               # smaller variances are drawn at the floor
        ax.plot(dims, np.maximum(results['signalvar'], floor), color=style.SIGNAL)
        ax.plot(dims, np.maximum(results['noisevar'] / t, floor), color=style.NOISE)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_ylim(floor, top * 2)
        ax.set_xlabel(f'{style.basis_label(results)} dimension')
        ax.set_ylabel('Variance')
        style.ygrid(ax)
        ax2 = ax.twinx()
        ax2.spines['right'].set_visible(True)
        if results['method'] == 'shrinkage':
            applied = 1 - results['knob'] + results['knob'] * results['weights']
        else:
            applied = results['weights']
        ax2.step(dims, applied, where='mid', color=style.WEIGHT, lw=1)
        ax2.set_ylim(-0.03, 1.03)
        ax2.set_ylabel('Denoiser weight')
        style.titles(ax, 'Variance per dimension', ' ')
        key = [TextArea(text, textprops=dict(color=color, fontsize=style.FS_SUB))
               for text, color in (('Signal', style.SIGNAL), (f'Noise / {t} trials', style.NOISE),
                                   ('Weight', style.WEIGHT))]
        ax.add_artist(AnchoredOffsetbox(loc='lower center', child=HPacker(children=key, sep=5, pad=0),
                                        bbox_to_anchor=(0.5, 1.0), bbox_transform=ax.transAxes,
                                        frameon=False, pad=0, borderpad=0.25))

        ax = panel(146, 66, 31, 27)
        handles, labels = _draw(ax, results, legend=False)
        ax.set_xlabel('Signal distortion (%)')
        ax.set_ylabel('Error removed (%)')
        budget = results['operating_point']['budget']
        style.titles(ax, 'Distortion tradeoff',
                     'No distortion budget' if budget is None else
                     f"{100 * budget:g}% {results['operating_point']['metric']} distortion budget")
        fig.legend(handles, labels, loc='center', bbox_to_anchor=(0.5, 53.5 / H), ncol=4,
                   columnspacing=1.6)

        # Bottom row: the data before and after, what was removed, and the square denoiser
        dlim = limit(average, pct=90)          # tight, so that what was removed is visible on the shared scale
        ax = panel(11, 9.5, 30, 30)
        image(ax, average, 'data', dlim, 'Conditions', False)
        ax.set_ylabel('Units')
        style.titles(ax, 'Trial-averaged data', 'Unit means removed')
        ax = panel(49, 9.5, 30, 30)
        image(ax, denoised, 'data', dlim, 'Conditions', False)
        style.titles(ax, 'Denoised data', f'{method}, {setting}')
        ax = panel(87, 9.5, 30, 30)
        image(ax, removed, 'data', dlim, 'Conditions', True)
        style.titles(ax, 'Removed', 'Trial average minus denoised')
        D = results['denoiser'].T
        ax = panel(137, 9.5, 30, 30)
        image(ax, D, 'denoiser', limit(D - np.diag(np.diag(D))), 'Units', True)
        ax.set_ylabel('Units')
        style.titles(ax, 'Denoiser', f'{method}, {setting}')

        fig.text(0.5, (H - 3.5) / H, f'PSN denoising, {nunits} units $\\times$ {nconds} conditions '
                 f'$\\times$ {t} trials', ha='center', va='center', fontsize=style.FS_FIG)
        if figurepath is not None:
            fig.savefig(figurepath)
            plt.close(fig)
    return fig
