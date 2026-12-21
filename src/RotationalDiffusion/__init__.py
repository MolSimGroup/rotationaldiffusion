from importlib.metadata import version

from . import fitting, orientations, quaternions
from .align import iterative_average
from .correlations import (
    mean_reorientations,
    quaternion_covariances,
    quaternion_product_variances,
)
from .fitting import global_optimization, local_optimization
from .models import (
    mean_reorientation_matrix,
    quaternion_covariance_matrix,
    quaternion_product_variance_matrix,
)
from .orientations import Orientations, load_gmx_rotmat_output
from .td_analysis import td_parameters
from .uncertainties import compute_uncertainty
from .utils import apply_PCS_convention, arange_lag_times

__version__ = version('rotationaldiffusion')
