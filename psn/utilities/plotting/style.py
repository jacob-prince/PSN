"""Shared look of the PSN figures: print-size panels, small sans-serif type, left and bottom
spines only, frameless legends."""

MM = 1 / 25.4
WIDTH = 180 * MM                       # two-column print width
FS_TITLE, FS_SUB, FS_LABEL, FS_TICK, FS_LEGEND, FS_FIG = 8.5, 6.5, 7.0, 6.0, 6.0, 9.0

RC = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'],
    'font.size': FS_TICK, 'axes.titlesize': FS_TITLE, 'axes.labelsize': FS_LABEL,
    'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK, 'legend.fontsize': FS_LEGEND,
    'mathtext.default': 'regular',
    'axes.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.labelpad': 3, 'axes.facecolor': 'white', 'axes.edgecolor': 'black',
    'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.major.width': 0.8,
    'ytick.major.width': 0.8, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
    'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.major.pad': 2.5,
    'ytick.major.pad': 2.5, 'lines.linewidth': 1.5, 'lines.markersize': 4,
    'figure.dpi': 150, 'figure.facecolor': 'white', 'savefig.dpi': 300,
    'savefig.facecolor': 'white', 'legend.frameon': False, 'legend.borderpad': 0.3,
    'legend.handlelength': 1.5, 'legend.handletextpad': 0.5, 'axes.grid': False,
}
GRID = dict(alpha=0.35, lw=0.5, color='#888888')

NAMES = {'signal_truncation': 'Signal-PC truncation', 'signal_shrinkage': 'Signal-PC shrinkage',
         'snr_truncation': 'SNR truncation', 'snr_shrinkage': 'SNR shrinkage'}
COLORS = {'signal_truncation': '#5C7CFA', 'signal_shrinkage': '#2B8A3E',
          'snr_truncation': '#7A4EAB', 'snr_shrinkage': '#E8590C'}
CUSTOM, TRIAL_AVERAGE = '#222222', '#B8B8B8'

# Diverging color maps with a dark center, one per kind of matrix (covariance and denoiser after
# Crameri's berlin and vanimo; data: cyan-blue-black-red-yellow); stored as anchors so that the MATLAB figures use the same colors.
CMAPS = {
    'covariance': ['#9EB0FF', '#6CA9E6', '#3E90BC', '#286886', '#1A4256', '#11212A', '#190C09',
                   '#310F00', '#501803', '#7D341E', '#A85A4A', '#D2837A', '#FFADAD'],
    'data': ['#CCFFFF', '#00FFFF', '#0000FF', '#000000', '#FF0000', '#FFFF00', '#FFFFCC'],
    'denoiser': ['#FFCDFD', '#DE93D2', '#BD63AA', '#923E80', '#5C244F', '#2C1625', '#1A1513',
                 '#1F2612', '#36491A', '#527227', '#6E9737', '#92C65D', '#BEFDA5'],
}


def cmap(kind):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(f'psn_{kind}', CMAPS[kind])
SIGNAL, NOISE, WEIGHT = '#2A9D8F', '#E63946', '#222222'


def titles(ax, line1, line2=None):
    """Centered panel title with an optional smaller second row."""
    gap = 2.0
    if line2:
        ax.annotate(line2, xy=(0.5, 1.0), xycoords='axes fraction', xytext=(0, gap),
                    textcoords='offset points', ha='center', va='bottom', fontsize=FS_SUB,
                    annotation_clip=False)
        gap += FS_SUB * 1.15
    ax.annotate(line1, xy=(0.5, 1.0), xycoords='axes fraction', xytext=(0, gap),
                textcoords='offset points', ha='center', va='bottom', fontsize=FS_TITLE,
                annotation_clip=False)


def ygrid(ax):
    ax.set_axisbelow(True)
    ax.grid(True, axis='y', **GRID)


def basis_label(results):
    basis = results['opt_used']['basis']
    return {'signal': 'Signal-PC', 'snr': 'SNR'}.get(basis if isinstance(basis, str) else None,
                                                     'Custom-basis')


def knob_text(method, knob):
    return f'blend {knob:.2f}' if method == 'shrinkage' else f'{int(knob)} dims'
