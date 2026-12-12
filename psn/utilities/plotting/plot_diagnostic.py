"""The PSN diagnostic figure: covariances, basis spectrum, tradeoff, and the data before and
after denoising."""

import numpy as np

from .plot_tradeoff import _basis_label, _knob_label, plot_tradeoff

MAXSHOW = 1000   # matrices larger than this are subsampled for display


def plot_diagnostic(results, figurepath=None):
    """Draw eight panels from a psn() result and return the matplotlib figure.

    Top row: GSN's signal and noise covariances; the signal and trial-average noise variance
    in each basis dimension with the weight the denoiser applies to it; the tradeoff between
    signal distortion and error removed (see plot_tradeoff). Bottom row: the trial-averaged
    data, the denoised data and their difference (unit means removed, one color scale), and
    the denoiser matrix.
    """
    import matplotlib.pyplot as plt

    g = results['gsn_result']
    denoised = results['denoiseddata'] - results['unit_means'][:, None]
    removed = np.nanmean(results['residuals'], axis=2)            # trial average - denoised
    average = denoised + removed
    t = results['residuals'].shape[2]
    name = f"{_basis_label(results)} {results['method']} ({_knob_label(results)})"

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.4))

    def image(ax, M, title, lim, xlabel, ylabel, cmap='RdBu_r'):
        M = M[::max(1, -(-M.shape[0] // MAXSHOW)), ::max(1, -(-M.shape[1] // MAXSHOW))]
        im = ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, aspect='auto', interpolation='nearest',
                       extent=(0, results['denoiser'].shape[0] if xlabel == 'Units' else average.shape[1],
                               results['denoiser'].shape[0], 0))
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    def limit(*mats):
        return float(np.nanpercentile(np.abs(np.concatenate([m.ravel() for m in mats])), 99)) or 1.0

    clim = limit(g['cSb'], g['cNb'])
    image(axes[0, 0], g['cSb'], 'Signal covariance', clim, 'Units', 'Units')
    image(axes[0, 1], g['cNb'], 'Noise covariance', clim, 'Units', 'Units')

    ax = axes[0, 2]
    dims = np.arange(1, len(results['signalvar']) + 1)
    top = max(float(np.max(results['signalvar'])), float(np.max(results['noisevar'])) / t, 1e-12)
    floor = top * 1e-4                                   # smaller variances are drawn at the floor
    ax.plot(dims, np.maximum(results['signalvar'], floor), color='C0', lw=1.5, label='Signal')
    ax.plot(dims, np.maximum(results['noisevar'] / t, floor), color='C1', lw=1.5,
            label=f'Noise / {t} trials')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_ylim(floor, top * 2)
    ax.set_xlabel(f'{_basis_label(results)} dimension')
    ax.set_ylabel('Variance')
    ax.set_title('Variance per dimension')
    ax2 = ax.twinx()
    if results['method'] == 'shrinkage':
        applied = 1 - results['knob'] + results['knob'] * results['weights']
    else:
        applied = results['weights']
    ax2.step(dims, applied, where='mid', color='C3', lw=1.5, label='Denoiser weight')
    ax2.set_ylim(-0.03, 1.03)
    ax2.set_ylabel('Denoiser weight', color='C3')
    ax2.tick_params(axis='y', colors='C3')
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [ln.get_label() for ln in lines], frameon=False, fontsize=8, loc='lower left')
    ax.spines['top'].set_visible(False)
    ax2.spines['top'].set_visible(False)

    plot_tradeoff(results, ax=axes[0, 3])
    axes[0, 3].set_title('Distortion tradeoff')

    dlim = limit(average)
    image(axes[1, 0], average, 'Trial-averaged data', dlim, 'Conditions', 'Units')
    image(axes[1, 1], denoised, 'Denoised data', dlim, 'Conditions', 'Units')
    image(axes[1, 2], removed, 'Removed (average - denoised)', dlim, 'Conditions', 'Units')
    D = results['denoiser'].T
    image(axes[1, 3], D, 'Denoiser', limit(D - np.diag(np.diag(D))), 'Units', 'Units')

    nunits, nconds = average.shape
    fig.suptitle(f'{nunits} units x {nconds} conditions x {t} trials   |   {name}', fontsize=13)
    fig.tight_layout()
    if figurepath is not None:
        fig.savefig(figurepath, dpi=150)
        plt.close(fig)
    return fig
