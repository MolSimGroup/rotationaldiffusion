r"""
Analytic models of the correlation functions of a rigid Brownian rotor.

Each function is the model counterpart of a function in
:mod:`~RotationalDiffusion.correlations`, for rotational diffusion with
the principal diffusion coefficients :math:`D_x, D_y, D_z` along given
principal axes:

- :func:`mean_reorientation_matrix` models
  :func:`~RotationalDiffusion.correlations.mean_reorientations`.
- :func:`quaternion_covariance_matrix` models
  :func:`~RotationalDiffusion.correlations.quaternion_covariances`.
- :func:`quaternion_product_variance_matrix` models
  :func:`~RotationalDiffusion.correlations.quaternion_product_variances`.

All three take the same arguments and return one :math:`3 \times 3`
matrix per lag time, in the given body frame. The rows of
``principal_axes`` are the principal axes, and the diffusion coefficients
are in inverse units of the lag times.
"""
import numpy as np


def mean_reorientation_matrix(lag_times, diffusion_coeffs, principal_axes=None):
    r"""
    Mean reorientation matrix of a rigid Brownian rotor.

    Model of the mean reorientation matrix :math:`\mathbf{M}(\tau)` for
    rotational diffusion with the principal diffusion coefficients
    ``diffusion_coeffs`` along the principal axes ``principal_axes``. It
    is the model for the output of
    :func:`~RotationalDiffusion.correlations.mean_reorientations`.

    Parameters
    ----------
    lag_times : (N,) array_like
        Lag times at which to compute :math:`\mathbf{M}`.
    diffusion_coeffs : (3,) array_like
        Principal diffusion coefficients :math:`D_x, D_y, D_z`, in inverse
        units of ``lag_times``.
    principal_axes : (3, 3) array_like, optional
        Principal coordinate system (PCS). Its rows are the principal
        axes in the given body frame; row ``i`` belongs to
        ``diffusion_coeffs[i]``. Defaults to the identity, i.e., the PCS
        coincides with the given body frame.

    Returns
    -------
    M : (N, 3, 3) ndarray
        Mean reorientation matrix in the given body frame at each lag
        time.

    See Also
    --------
    quaternion_covariance_matrix
        Model of the quaternion covariance matrix.
    RotationalDiffusion.correlations.mean_reorientations
        Computes :math:`\mathbf{M}` from orientations.

    Notes
    -----
    In the PCS, :math:`\mathbf{M}` is diagonal. Each diagonal element
    decays with the sum of the other two diffusion coefficients:

    .. math::

        \mathbf{M}_\mathrm{PCS}(\tau) = \mathrm{diag}\left(
        e^{-(D_y + D_z) \tau},\ e^{-(D_x + D_z) \tau},\
        e^{-(D_x + D_y) \tau} \right).

    These are the first-rank orientational correlation functions of the
    principal axes (Favro 1960, Eq. 6.8). With :math:`\mathbf{P}` =
    ``principal_axes``, the matrix in the given body frame is

    .. math::

        \mathbf{M}(\tau) = \mathbf{P}^T \mathbf{M}_\mathrm{PCS}(\tau)
        \mathbf{P}.
    """
    lag_times = np.asarray(lag_times)
    if principal_axes is None:
        principal_axes = np.eye(3)
    principal_axes = np.asarray(principal_axes)
    Dx, Dy, Dz = diffusion_coeffs

    # M is diagonal in the principal coordinate system (PCS).
    M_PCS = np.zeros((len(lag_times), 3, 3))
    M_PCS[:, 0, 0] = np.exp(-(Dy + Dz) * lag_times)
    M_PCS[:, 1, 1] = np.exp(-(Dx + Dz) * lag_times)
    M_PCS[:, 2, 2] = np.exp(-(Dx + Dy) * lag_times)

    # Rotate from the PCS to the given body frame.
    return principal_axes.T @ M_PCS @ principal_axes


def quaternion_covariance_matrix(lag_times, diffusion_coeffs, principal_axes=None):
    r"""
    Quaternion covariance matrix of a rigid Brownian rotor.

    Model of the quaternion covariance matrix
    :math:`\tilde{\mathbf{Q}}(\tau)` for rotational diffusion with the
    principal diffusion coefficients ``diffusion_coeffs`` along the
    principal axes ``principal_axes``. It is the model for the output of
    :func:`~RotationalDiffusion.correlations.quaternion_covariances`.

    Parameters
    ----------
    lag_times : (N,) array_like
        Lag times at which to compute :math:`\tilde{\mathbf{Q}}`.
    diffusion_coeffs : (3,) array_like
        Principal diffusion coefficients :math:`D_x, D_y, D_z`, in inverse
        units of ``lag_times``.
    principal_axes : (3, 3) array_like, optional
        Principal coordinate system (PCS). Its rows are the principal
        axes in the given body frame; row ``i`` belongs to
        ``diffusion_coeffs[i]``. Defaults to the identity, i.e., the PCS
        coincides with the given body frame.

    Returns
    -------
    Q : (N, 3, 3) ndarray
        Quaternion covariance matrix in the given body frame at each lag
        time.

    See Also
    --------
    mean_reorientation_matrix
        Model of the mean reorientation matrix.
    RotationalDiffusion.correlations.quaternion_covariances
        Computes :math:`\tilde{\mathbf{Q}}` from orientations.

    Notes
    -----
    In the PCS, :math:`\tilde{\mathbf{Q}}` is diagonal\
    :footcite:`holtbruegge2025` (Eq. 9; Favro 1960, Eqs. 2-4):

    .. math::

        \tilde{Q}_{xx}(\tau) = \tfrac{1}{4} \left( 1
        + e^{-(D_y + D_z) \tau} - e^{-(D_x + D_z) \tau}
        - e^{-(D_x + D_y) \tau} \right),

    and cyclically for :math:`\tilde{Q}_{yy}` and :math:`\tilde{Q}_{zz}`.
    With :math:`\mathbf{P}` = ``principal_axes``, the matrix in the given
    body frame is

    .. math::

        \tilde{\mathbf{Q}}(\tau) = \mathbf{P}^T
        \tilde{\mathbf{Q}}_\mathrm{PCS}(\tau) \mathbf{P}.
    """
    lag_times = np.asarray(lag_times)
    if principal_axes is None:
        principal_axes = np.eye(3)
    principal_axes = np.asarray(principal_axes)
    Dx, Dy, Dz = diffusion_coeffs

    # Q is diagonal in the principal coordinate system (PCS).
    Q_PCS = np.zeros((len(lag_times), 3, 3))
    Q_PCS[:, 0, 0] = 1 / 4 * (1 + np.exp(-(Dy + Dz) * lag_times)
                              - np.exp(-(Dx + Dz) * lag_times)
                              - np.exp(-(Dx + Dy) * lag_times))
    Q_PCS[:, 1, 1] = 1 / 4 * (1 - np.exp(-(Dy + Dz) * lag_times)
                              + np.exp(-(Dx + Dz) * lag_times)
                              - np.exp(-(Dx + Dy) * lag_times))
    Q_PCS[:, 2, 2] = 1 / 4 * (1 - np.exp(-(Dy + Dz) * lag_times)
                              - np.exp(-(Dx + Dz) * lag_times)
                              + np.exp(-(Dx + Dy) * lag_times))

    # Rotate from the PCS to the given body frame.
    return principal_axes.T @ Q_PCS @ principal_axes


def quaternion_product_variance_matrix(
        lag_times, diffusion_coeffs, principal_axes=None):
    r"""
    Quaternion product variance matrix of a rigid Brownian rotor.

    Model of the variances :math:`\tilde{V}_{ij}(\tau) = \mathrm{Var}(q_i
    q_j)` of the products of the vector components of the reorientation
    quaternions, for rotational diffusion with the principal diffusion
    coefficients ``diffusion_coeffs`` along the principal axes
    ``principal_axes``. It is the model for the output of
    :func:`~RotationalDiffusion.correlations.quaternion_product_variances`.

    Parameters
    ----------
    lag_times : (N,) array_like
        Lag times at which to compute :math:`\tilde{\mathbf{V}}`.
    diffusion_coeffs : (3,) array_like
        Principal diffusion coefficients :math:`D_x, D_y, D_z`, in inverse
        units of ``lag_times``.
    principal_axes : (3, 3) array_like, optional
        Principal coordinate system (PCS). Its rows are the principal
        axes in the given body frame; row ``i`` belongs to
        ``diffusion_coeffs[i]``. Defaults to the identity, i.e., the PCS
        coincides with the given body frame.

    Returns
    -------
    V : (N, 3, 3) ndarray
        Variance matrix in the given body frame at each lag time.

    See Also
    --------
    quaternion_covariance_matrix
        Model of the quaternion covariance matrix.
    RotationalDiffusion.correlations.quaternion_product_variances
        Computes :math:`\tilde{\mathbf{V}}` from orientations.

    Notes
    -----
    The variances\ :footcite:`holtbruegge2025` (Eq. 7) are

    .. math::

        \tilde{V}_{ij}(\tau) = \langle q_i^2 q_j^2 \rangle
        - \langle q_i q_j \rangle^2,

    where :math:`\langle q_i q_j \rangle` is the quaternion covariance
    matrix (see :func:`quaternion_covariance_matrix`). In the PCS, the
    fourth moments are (Favro 1960, Eqs. 6.3 and 6.4)

    .. math::

        \langle q_x^4 \rangle = \tfrac{1}{8} \Big[ 1
        + \tfrac{3}{2} \left( e^{-(D_y + D_z) \tau}
        - e^{-(D_x + D_z) \tau} - e^{-(D_x + D_y) \tau} \right) \\
        + \tfrac{1}{2} \left( e^{-(4 D_x + D_y + D_z) \tau}
        - e^{-(D_x + 4 D_y + D_z) \tau}
        - e^{-(D_x + D_y + 4 D_z) \tau} \right)
        + e^{-6 \bar{D} \tau} \cosh(2 \Delta \tau) \Big],

        \langle q_x^2 q_y^2 \rangle = \tfrac{1}{8} \Big[ \tfrac{1}{3}
        - \tfrac{1}{2} \left( e^{-(D_x + D_y) \tau}
        - e^{-(D_x + D_y + 4 D_z) \tau} \right) \\
        + e^{-6 \bar{D} \tau} \left( \frac{D_z - \bar{D}}{\Delta}
        \sinh(2 \Delta \tau) - \tfrac{1}{3} \cosh(2 \Delta \tau)
        \right) \Big],

    and cyclically for the other elements, with the mean
    :math:`\bar{D} = (D_x + D_y + D_z) / 3` and
    :math:`\Delta^2 = \frac{1}{2} [(D_x - D_y)^2 + (D_x - D_z)^2 +
    (D_y - D_z)^2]`. For :math:`\Delta = 0`, the limit
    :math:`\sinh(2 \Delta \tau) / \Delta = 2 \tau` is used. All other
    fourth moments with pairwise equal indices equal
    :math:`\langle q_a^2 q_b^2 \rangle`, and those with unpaired indices
    vanish. With :math:`\mathbf{P}` = ``principal_axes``, the fourth
    moments in the given body frame are (Linke et al. 2018, Eq. 15)

    .. math::

        \langle q_i^2 q_j^2 \rangle = \sum_{abcd} P_{ai} P_{bi} P_{cj}
        P_{dj} \langle q'_a q'_b q'_c q'_d \rangle,

    where :math:`q'` are the quaternion components in the PCS.
    """
    lag_times = np.asarray(lag_times)
    diffusion_coeffs = np.asarray(diffusion_coeffs)
    if principal_axes is None:
        principal_axes = np.eye(3)
    principal_axes = np.asarray(principal_axes)

    D_av = np.mean(diffusion_coeffs)
    Dx, Dy, Dz = diffusion_coeffs
    delta = np.sqrt(((Dx - Dy)**2 + (Dx - Dz)**2 + (Dy - Dz)**2) / 2)

    # exp(-6 D_av tau) cosh(2 delta tau) and exp(-6 D_av tau) sinh(2 delta
    # tau) / delta, with combined exponents so that nothing overflows.
    decay_minus = np.exp(-(6 * D_av - 2 * delta) * lag_times)
    decay_plus = np.exp(-(6 * D_av + 2 * delta) * lag_times)
    cosh_term = (decay_minus + decay_plus) / 2
    if delta == 0:
        sinh_term = 2 * lag_times * np.exp(-6 * D_av * lag_times)
    else:
        sinh_term = (decay_minus - decay_plus) / (2 * delta)

    # Fourth moments <q_i^2 q_j^2> in the PCS.
    qi2_qj2_PCS = np.zeros((len(lag_times), 3, 3))
    for i, j, k in ([0, 1, 2], [1, 2, 0], [2, 0, 1]):
        Di, Dj, Dk = diffusion_coeffs[[i, j, k]]

        # Diagonal elements using Eq. 6.4 from Favro (1960).
        qi2_qj2_PCS[:, i, i] = 1 / 8 * (
            1
            + 3 / 2 * (np.exp(-(Dj + Dk) * lag_times)
                       - np.exp(-(Di + Dk) * lag_times)
                       - np.exp(-(Di + Dj) * lag_times))
            + 1 / 2 * (np.exp(-(4 * Di + Dj + Dk) * lag_times)
                       - np.exp(-(Di + 4 * Dj + Dk) * lag_times)
                       - np.exp(-(Di + Dj + 4 * Dk) * lag_times))
            + cosh_term)

        # Off-diagonal elements using Eq. 6.3 from Favro (1960).
        qi2_qj2_PCS[:, i, j] = qi2_qj2_PCS[:, j, i] = 1 / 8 * (
            1 / 3
            - 1 / 2 * (np.exp(-(Di + Dj) * lag_times)
                       - np.exp(-(Di + Dj + 4 * Dk) * lag_times))
            + (Dk - D_av) * sinh_term
            - 1 / 3 * cosh_term)

    # All fourth moments <q_a q_b q_c q_d> in the PCS. Only those with
    # pairwise equal indices are non-zero, and each equals <q_a^2 q_b^2>.
    q4_PCS = np.zeros((len(lag_times), 3, 3, 3, 3))
    for a in range(3):
        for b in range(3):
            q4_PCS[:, a, a, b, b] = qi2_qj2_PCS[:, a, b]
            q4_PCS[:, a, b, a, b] = qi2_qj2_PCS[:, a, b]
            q4_PCS[:, a, b, b, a] = qi2_qj2_PCS[:, a, b]

    # Rotate from the PCS to the given body frame, q_i = sum_a P_ai q_a.
    qi2_qj2 = np.einsum('ai,bi,cj,dj,nabcd->nij', principal_axes,
                        principal_axes, principal_axes, principal_axes, q4_PCS,
                        optimize=True)

    Q = quaternion_covariance_matrix(lag_times, diffusion_coeffs, principal_axes)
    return qi2_qj2 - Q ** 2
