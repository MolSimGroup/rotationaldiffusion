r"""
Operations on (arrays of) unit quaternions.

Unit quaternions :math:`q = w + xi + yj + zk` with
:math:`w^2 + x^2 + y^2 + z^2 = 1` are represented by arrays containing the
coefficients :math:`(w, x, y, z)` in scalar-first order along the last
array axis.

Unit quaternions describe rotations in 3D space. The rotation by an angle
:math:`\alpha` around a unit vector :math:`(u_x, u_y, u_z)` is encoded as

.. math::

    q = \cos(\alpha/2) + \sin(\alpha/2) \cdot (u_x i + u_y j + u_z k).

The quaternions :math:`q` and :math:`-q` describe the same rotation. The
product :math:`q_1 q_2` (see :func:`qops.multiply() <multiply>`) describes
the rotation :math:`q_2` followed by the rotation :math:`q_1`, analogous
to the product of rotation matrices. For a more complete introduction, see
`Quaternions and spatial rotation (Wikipedia)
<https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation>`_.

.. warning::

    Neither unit norm nor scalar-first ordering of the quaternions is
    checked or enforced; non-unit quaternions or quaternions in any other
    order, e.g., the scalar-last default of
    :class:`scipy.spatial.transform.Rotation`, can silently lead to
    incorrect results.

Import the module as

>>> from RotationalDiffusion import quaternions as qops
"""
import numpy as np


def conjugate(quats):
    """
    Conjugate quaternions.

    The conjugate of a quaternion :math:`(w, x, y, z)` is
    :math:`(w, -x, -y, -z)`. The conjugate of a unit quaternion is also
    its multiplicative inverse and describes the inverse rotation.

    Parameters
    ----------
    quats : (..., 4) array_like
        Quaternions, in scalar-first order.

    Returns
    -------
    quats_conjugated : (..., 4) ndarray
        Conjugated quaternions.

    Examples
    --------
    >>> from RotationalDiffusion import quaternions as qops
    >>> qops.conjugate([0.5, -0.5, 0.5, -0.5])
    array([ 0.5,  0.5, -0.5,  0.5])
    """
    return np.array(quats) * [1, -1, -1, -1]


def rotmat2quat(rotmats):
    r"""
    Convert 3D rotation matrices to unit quaternions.

    The quaternions are returned in canonical form (see
    :func:`qops.canonical() <canonical>`).

    Matrices that are not exactly orthogonal, e.g., due to rounding, are
    converted to the quaternion of the closest rotation matrix. Improper
    matrices (determinant -1) silently lead to incorrect results.

    Parameters
    ----------
    rotmats : (..., 3, 3) array_like
        Rotation matrices.

    Returns
    -------
    quats : (..., 4) ndarray
        Canonical unit quaternions.

    Notes
    -----
    Uses the Bar-Itzhack
    algorithm.\ :footcite:ps:`bar-itzhack2000,wiki-bar-itzhack`

    References
    ----------
    .. footbibliography::

    Examples
    --------
    >>> from RotationalDiffusion import quaternions as qops
    >>> qops.rotmat2quat([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    array([1., 0., 0., 0.])
    """
    # Initialize matrix K3 (see references).
    Q = np.moveaxis(rotmats, [-2, -1], [0, 1])

    Qxx, Qxy, Qxz = Q[0]
    Qyx, Qyy, Qyz = Q[1]
    Qzx, Qzy, Qzz = Q[2]

    K3 = 1/3 * np.array([
        [Qxx - Qyy - Qzz, Qxy + Qyx, Qxz + Qzx, Qzy - Qyz],
        [Qxy + Qyx, Qyy - Qxx - Qzz, Qyz + Qzy, Qxz - Qzx],
        [Qxz + Qzx, Qyz + Qzy, Qzz - Qxx - Qyy, Qyx - Qxy],
        [Qzy - Qyz, Qxz - Qzx, Qyx - Qxy, Qxx + Qyy + Qzz]
    ])

    # Solve eigenvalue problem.
    K3 = np.moveaxis(K3, [0, 1], [-2, -1])
    _, eigvecs = np.linalg.eigh(K3)

    # Select eigenvector with largest eigenvalue (close to 1).
    quats = eigvecs[..., -1]

    # Swap order from (x, y, z, w) to (w, x, y, z).
    quats = quats[..., [3, 0, 1, 2]]

    # Sign of eigenvector is arbitrary, fix that.
    quats = canonical(quats)
    return quats


def quat2rotmat(quats):
    """
    Convert unit quaternions to 3D rotation matrices.

    Parameters
    ----------
    quats : (..., 4) array_like
        Unit quaternions, in scalar-first order.

    Returns
    -------
    rotmats : (..., 3, 3) ndarray
        Rotation matrices.

    Examples
    --------
    >>> from RotationalDiffusion import quaternions as qops
    >>> qops.quat2rotmat([1, 0, 0, 0])
    array([[1, 0, 0],
           [0, 1, 0],
           [0, 0, 1]])
    """
    quats = np.moveaxis(quats, -1, 0)
    w, x, y, z = quats

    rotmats = np.moveaxis(np.array([
        [1 - 2*y**2 - 2*z**2, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x**2 - 2*z**2, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x**2 - 2*y**2]
    ]), [0, 1], [-2, -1])
    return rotmats


def canonical(quats):
    r"""
    Flip the sign of quaternions with negative scalar part.

    A unit quaternion :math:`q` and its negative :math:`-q` describe the
    same rotation. The quaternion with non-negative scalar part will be
    returned (or the input quaternion if :math:`w=0`). That is exactly the
    quaternion with rotation angle in :math:`[0, \pi]`.

    Parameters
    ----------
    quats : (..., 4) array_like
        Quaternions, in scalar-first order.

    Returns
    -------
    quats_canonical : (..., 4) ndarray
        Quaternions with non-negative scalar part.

    Examples
    --------
    >>> from RotationalDiffusion import quaternions as qops
    >>> qops.canonical([-0.5, 0.5, -0.5, 0.5])
    array([ 0.5, -0.5,  0.5, -0.5])
    """
    quats_canonical = np.copy(quats)
    quats_canonical[quats_canonical[..., 0] < 0] *= -1
    return quats_canonical


def multiply(q1, q2):
    r"""
    Compute the Hamilton product of quaternions.

    For unit quaternions, the product :math:`q_1q_2` describes the
    rotation :math:`q_2` followed by :math:`q_1`.

    Parameters
    ----------
    q1, q2 : (..., 4) array_like
        Quaternions, in scalar-first order. Must be broadcastable to a
        common shape.

    Returns
    -------
    q_prod : (..., 4) ndarray
        Pairwise Hamilton product :math:`q_1q_2`.

    Warnings
    --------
    In general, the Hamilton product is not commutative,
    :math:`q_1q_2 \neq q_2q_1`.

    Notes
    -----
    The Hamilton product\ :footcite:`wiki-hamilton-product` of two
    quaternions
    :math:`q_1 = w_1 + x_1 \cdot i + y_1 \cdot j + z_1 \cdot k` and
    :math:`q_2 = w_2 + x_2 \cdot i + y_2 \cdot j + z_2 \cdot k` is

    .. math::

        q_1 \cdot q_2 \quad = \quad
              &(w_1 w_2 - x_1 x_2 - y_1 y_2 - z_1 z_2) \\
            + &(w_1 x_2 + x_1 w_2 + y_1 z_2 - z_1 y_2) \cdot i \\
            + &(w_1 y_2 - x_1 z_2 + y_1 w_2 + z_1 x_2) \cdot j \\
            + &(w_1 z_2 + x_1 y_2 - y_1 x_2 + z_1 w_2) \cdot k .

    References
    ----------
    .. footbibliography::

    Examples
    --------
    >>> from RotationalDiffusion import quaternions as qops
    >>> qops.multiply([0, 1, 0, 0], [0, 0, 1, 0])
    array([0, 0, 0, 1])
    """
    w1, x1, y1, z1 = np.moveaxis(q1, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(q2, -1, 0)

    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + w2*x1 + y1*z2 - z1*y2
    y = w1*y2 + w2*y1 + z1*x2 - z2*x1
    z = w1*z2 + w2*z1 + x1*y2 - x2*y1

    q_prod = np.moveaxis(np.array([w, x, y, z]), 0, -1)
    return q_prod
