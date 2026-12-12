"""The PSN diagnostic figure: covariances, basis spectrum, tradeoff, and the data before and
after denoising."""

import numpy as np

from . import style
from .plot_tradeoff import _draw

MAXSHOW = 1000   # matrices larger than this are subsampled for display


def plot_diagnostic(results, figurepath=None):
    """Draw eight panels from a psn() result and return the matplotlib figure.

    Top row: GSN's signal and noise covariances (one color scale); the signal and
    trial-average noise variance in each basis dimension with the weight the denoiser
    applies to it; the tradeoff between signal distortion and error removed (see
    plot_tradeoff). Bottom row: the trial-averaged data, the denoised data and their
    difference (unit means removed, one color scale), and the denoiser matrix.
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

    def image(ax, M, lim, xlabel, bar):
        M = M[::max(1, -(-M.shape[0] // MAXSHOW)), ::max(1, -(-M.shape[1] // MAXSHOW))]
        im = ax.imshow(M, cmap='RdBu_r', vmin=-lim, vmax=lim, aspect='auto',
                       interpolation='nearest',
                       extent=(0, nunits if xlabel == 'Units' else nconds, nunits, 0))
        ax.set_xlabel(xlabel)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(True)
        if bar:
            cax = ax.inset_axes([1.04, 0.0, 0.045, 1.0])
            cb = ax.figure.colorbar(im, cax=cax)
            cb.outline.set_linewidth(0.5)
            cb.ax.tick_params(width=0.5, length=2)

    def limit(*mats):
        return float(np.nanpercentile(np.abs(np.concatenate([m.ravel() for m in mats])), 99)) or 1.0

    with plt.rc_context(style.RC):
        fig = plt.figure(figsize=(style.WIDTH, 114 * style.MM))
        top = fig.add_gridspec(1, 4, left=0.055, right=0.775, top=0.855, bottom=0.61, wspace=1.05,
                               width_ratios=[1, 1, 1.1, 1.2])
        bottom = fig.add_gridspec(1, 4, left=0.055, right=0.925, top=0.36, bottom=0.085, wspace=0.66)
        axes = np.array([[fig.add_subplot(top[0, i]) for i in range(4)],
                         [fig.add_subplot(bottom[0, i]) for i in range(4)]])

        clim = limit(g['cSb'], g['cNb'])
        image(axes[0, 0], g['cSb'], clim, 'Units', False)
        axes[0, 0].set_ylabel('Units')
        style.titles(axes[0, 0], 'Signal covariance', 'GSN estimate')
        image(axes[0, 1], g['cNb'], clim, 'Units', True)
        style.titles(axes[0, 1], 'Noise covariance', 'GSN estimate, single trial')

        ax = axes[0, 2]
        dims = np.arange(1, len(results['signalvar']) + 1)
        top = max(float(np.max(results['signalvar'])), float(np.max(results['noisevar'])) / t, 1e-12)
        floor = top * 1e-4                               # smaller variances are drawn at the floor
        ax.plot(dims, np.maximum(results['signalvar'], floor), color=style.SIGNAL, label='Signal')
        ax.plot(dims, np.maximum(results['noisevar'] / t, floor), color=style.NOISE,
                label=f'Noise / {t} trials')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_ylim(floor, top * 2)
        ax.set_xlabel(f'{style.basis_label(results)} dimension')
        ax.set_ylabel('Variance')
        style.ygrid(ax)
        style.titles(ax, 'Variance per dimension', 'With the weight the denoiser applies')
        ax2 = ax.twinx()
        ax2.spines['right'].set_visible(True)
        if results['method'] == 'shrinkage':
            applied = 1 - results['knob'] + results['knob'] * results['weights']
        else:
            applied = results['weights']
        ax2.step(dims, applied, where='mid', color=style.WEIGHT, lw=1, label='Weight')
        ax2.set_ylim(-0.03, 1.03)
        ax2.set_ylabel('Denoiser weight')
        lines = ax.get_lines() + ax2.get_lines()
        ax.legend(lines, [ln.get_label() for ln in lines], loc='upper center',
                  bbox_to_anchor=(0.5, -0.36), ncol=3, columnspacing=1.0)

        _draw(axes[0, 3], results, legend=dict(loc='center left', bbox_to_anchor=(1.03, 0.5)))
        axes[0, 3].set_xlabel('Signal distortion (%)')
        axes[0, 3].set_ylabel('Error removed (%)')
        budget = results['operating_point']['budget']
        style.titles(axes[0, 3], 'Distortion tradeoff',
                     'No distortion budget' if budget is None else
                     f"{100 * budget:g}% {results['operating_point']['metric']} distortion budget")

        dlim = limit(average)
        image(axes[1, 0], average, dlim, 'Conditions', False)
        axes[1, 0].set_ylabel('Units')
        style.titles(axes[1, 0], 'Trial-averaged data', 'Unit means removed')
        image(axes[1, 1], denoised, dlim, 'Conditions', False)
        style.titles(axes[1, 1], 'Denoised data', f'{method}, {setting}')
        image(axes[1, 2], removed, dlim, 'Conditions', True)
        style.titles(axes[1, 2], 'Removed', 'Trial average minus denoised')
        D = results['denoiser'].T
        image(axes[1, 3], D, limit(D - np.diag(np.diag(D))), 'Units', True)
        axes[1, 3].set_ylabel('Units')
        style.titles(axes[1, 3], 'Denoiser', f'{method}, {setting}')

        fig.suptitle(f'PSN denoising, {nunits} units $\\times$ {nconds} conditions $\\times$ '
                     f'{t} trials', fontsize=style.FS_FIG, y=0.985)
        if figurepath is not None:
            fig.savefig(figurepath)
            plt.close(fig)
    return fig
