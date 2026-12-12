"""PSN (Partitioning Signal and Noise) - Neural data denoising package."""

from .psn import psn
from .sklearn_api import PSN
from .utilities.plotting.plot_tradeoff import plot_tradeoff
from .utils import perform_gsn
from .version import version as __version__

# Import simulation if available
try:
    from .utilities.simulation.simulate_data import (
        generate_data,
        generate_heterogeneous_populations,
    )
    _has_simulation = True
except ImportError:
    _has_simulation = False

__all__ = [
    '__version__',
    'psn',
    'PSN',
    'plot_tradeoff',
    'perform_gsn',
]

if _has_simulation:
    __all__.extend(['generate_data', 'generate_heterogeneous_populations'])
