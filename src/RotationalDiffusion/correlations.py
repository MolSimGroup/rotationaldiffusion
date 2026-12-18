"""Correlation functions from orientations."""
import numpy as np
import scipy
from tqdm.auto import tqdm

from . import quaternions as qops


def _check_and_prepare(times, orientations, max_lag, step):
    """Check input and prepare lag indices and lag times."""
    if orientations.ndim >= 3 and orientations.shape[-2:] == (3, 3):
        n_frames = orientations.shape[-3]
    elif orientations.ndim >= 2 and orientations.shape[-1] == 4:
        n_frames = orientations.shape[-2]
    else:
        raise ValueError(
            "orientations must have shape (..., n_frames, 3, 3) or "
            f"(..., n_frames, 4), but has shape {orientations.shape}."
        )

    if n_frames < 2:
        raise ValueError("At least two frames are required.")

    times = np.asarray(times, dtype=float)
    if times.shape != (n_frames,):
        raise ValueError(
            f"times must have shape ({n_frames},) to match orientations, "
            f"but has shape {times.shape}."
        )

    dt = (times[-1] - times[0]) / (n_frames - 1)
    if dt <= 0:
        raise ValueError("First time must be less than last time.")

    # rtol allows for times stored in single precision, e.g., in XTC files.
    is_equidistant = np.allclose(
        times, times[0] + dt * np.arange(n_frames), rtol=2.5e-7, atol=0.01 * dt
    )
    if not is_equidistant:
        raise ValueError("Time stamps must be equidistant.")

    if max_lag is None:
        max_ndx = n_frames - 1
    else:
        max_ndx = int(np.rint(max_lag / dt))
        if not 1 <= max_ndx < n_frames:
            raise ValueError(
                f"max_lag is rounded to a multiple of dt ({dt}) and must round to "
                f"between dt and the trajectory length ({times[-1] - times[0]}), "
                f"but {max_lag} rounds to {max_ndx * dt}."
            )

    if not isinstance(step, (int, np.integer)):
        raise TypeError(
            f"step must be an integer, is {type(step).__name__}."
        )
    elif not 1 <= step <= max_ndx:
        raise ValueError(
            f"step must be between 1 and {max_ndx}, but is {step}."
        )

    lag_indices = np.arange(0, max_ndx + 1, step)
    return lag_indices, dt * lag_indices


def mean_reorientations(
        times, orientations, max_lag=None, step=1, method='fft', verbose=False):
    r"""
    Compute mean reorientation matrices from orientations.

    The mean reorientation matrix :math:`\mathbf{M}(\tau)` is the
    average rotation matrix of the reorientations between all pairs of
    frames that are :math:`\tau` apart. It contains the quaternion
    covariance matrix :math:`\tilde{\mathbf{Q}}(\tau)`\
    :footcite:`holtbruegge2025` (see Notes), but can be computed for all
    lag times at once with a fast Fourier transform (FFT). This is much
    faster than :func:`quaternion_covariances` for long trajectories.
    Leading dimensions of ``orientations`` are treated as independent
    trajectories, e.g., replicate simulations. Average over them to
    obtain the ensemble estimate.

    Both methods give identical results up to rounding errors:

    - ``'direct'`` loops over the lag times. Its run time grows with the
      number of frames times the number of lag times. It needs less
      memory than ``'fft'``.
    - ``'fft'`` computes the cross-correlations of the nine matrix
      elements for all lag times at once. The trajectories are
      zero-padded to at least :math:`n` plus the largest lag index, so
      that the periodic FFT does not wrap around. Its run time grows with
      :math:`n \log n`, independent of the number of lag times. It needs
      several times the memory of the input. ``verbose`` has no effect.

    Parameters
    ----------
    times : (n_frames,) array_like
        Time stamps of the orientations. Must increase in equal steps
        :math:`\Delta t`.
    orientations : (..., n_frames, 3, 3) or (..., n_frames, 4) array_like
        Rotation matrices or unit quaternions in scalar-first order.
    max_lag : float, optional
        Maximum lag time, in units of ``times``. It is rounded to the
        nearest multiple of :math:`\Delta t`. By default, all lag times up
        to the trajectory length are used.
    step : int, default: 1
        The lag time increases in ``step`` * :math:`\Delta t`.
    method : {'fft', 'direct'}, default: 'fft'
        Algorithm. ``'fft'`` is faster, but requires more memory. See
        extended summary.
    verbose : bool, default: False
        Show progress bar if set to :any:`True`. Only used with
        ``method='direct'``.

    Returns
    -------
    lag_times : (n_lags,) ndarray
        Lag times in units of ``times``, starting at 0.
    mean_reorientations : (..., n_lags, 3, 3) ndarray
        Mean reorientation matrix computed at each lag time.

    Raises
    ------
    ValueError
        If ``orientations`` has an invalid shape or fewer than two frames,
        if ``times`` contains more or less frames than ``orientations`` or
        does not increase in equal steps, if ``max_lag`` rounds to less
        than :math:`\Delta t` or beyond the trajectory length, if
        ``step`` is not between 1 and the index of the largest lag, or if
        ``method`` is neither ``'fft'`` nor ``'direct'``.
    TypeError
        If ``step`` is not an integer.

    See Also
    --------
    quaternion_covariances
        Computes the quaternion covariance matrix directly.
    RotationalDiffusion.orientations.Orientations
        Compute orientations from MD trajectories.

    Notes
    -----
    The reorientation between the times :math:`t` and :math:`t + \tau` is
    described by the rotation matrix :math:`\mathbf{R}(t)
    \mathbf{R}^T(t + \tau)`. It corresponds to the reorientation
    quaternion :math:`q(t) \cdot q^{-1}(t + \tau)` used in
    :func:`quaternion_covariances`. Its average over all :math:`n - k`
    pairs of frames that are :math:`\tau = k \Delta t` apart in a
    trajectory of :math:`n` frames is

    .. math::

        \mathbf{M}(\tau) = \langle \mathbf{R}(t) \mathbf{R}^T(t + \tau)
        \rangle_t .

    Fewer pairs contribute at longer lag times, so these are estimated
    less precisely. :math:`\mathbf{M}` is the identity matrix at
    :math:`\tau = 0` and approaches zero once the orientations are
    uncorrelated.

    For a unit quaternion with scalar part :math:`w` and vector part
    :math:`\mathbf{h}`, the rotation matrix is :math:`\mathbf{R} = (w^2 -
    \mathbf{h}^T \mathbf{h}) \mathbf{I} + 2 \mathbf{h} \mathbf{h}^T + 2 w
    [\mathbf{h}]_\times`, where :math:`[\mathbf{h}]_\times` is the
    cross-product matrix of :math:`\mathbf{h}`. Hence,
    :math:`\mathbf{h} \mathbf{h}^T = \frac{1}{4} [(1 - \mathrm{tr}\,
    \mathbf{R}) \mathbf{I} + \mathbf{R} + \mathbf{R}^T]`. Since this
    relation is linear in :math:`\mathbf{R}`, it also holds for the
    averages, which gives the quaternion covariance matrix

    .. math::

        \tilde{\mathbf{Q}}(\tau) = \frac{1}{4} \left[ (1 - \mathrm{tr}\,
        \mathbf{M}(\tau)) \mathbf{I} + \mathbf{M}(\tau) +
        \mathbf{M}^T(\tau) \right] .

    References
    ----------
    .. footbibliography::
    """
    orientations = np.asarray(orientations)
    lag_indices, lag_times = _check_and_prepare(times, orientations, max_lag, step)
    rotmats =(orientations if orientations.shape[-1] == 3
               else qops.quat2rotmat(orientations))
    n_frames = rotmats.shape[-3]

    if method == 'direct':
        sums = []
        for lag_ndx in tqdm(lag_indices, disable=not verbose):
            R_t = rotmats[..., :n_frames - lag_ndx, :, :]
            R_t_plus_tau = rotmats[..., lag_ndx:, :, :]
            sums.append(
                np.einsum('...tik,...tjk->...ij', R_t, R_t_plus_tau, optimize=True)
            )
        sums = np.moveaxis(np.asarray(sums), 0, -3)
    elif method == 'fft':
        # Zero-padding to at least n_frames + max lag prevents wrap-around.
        n_fft = scipy.fft.next_fast_len(n_frames + lag_indices[-1], real=True)
        F = scipy.fft.rfft(rotmats, n=n_fft, axis=-3)
        sums = scipy.fft.irfft(
            np.einsum('...ik,...jk->...ij', F.conj(), F), n=n_fft, axis=-3
        )[..., lag_indices, :, :]
    else:
        raise ValueError(f"method must be 'fft' or 'direct', not {method!r}.")
    # Each lag has n_frames - lag pairs of frames.
    n_pairs = n_frames - lag_indices
    return lag_times, sums / n_pairs[:, np.newaxis, np.newaxis]


def _q_corr(orientations, lag_indices, verbose):
    """Yield q_corr at each lag index."""
    quats = (orientations if orientations.shape[-1] == 4
             else qops.rotmat2quat(orientations))
    # The inverse of a unit quaternion is its conjugate.
    quats_inv = qops.conjugate(quats)
    n_frames = quats.shape[-2]
    for lag_ndx in tqdm(lag_indices, disable=not verbose):
        q_t = quats[..., :n_frames - lag_ndx, :]
        q_inv_t_plus_tau = quats_inv[..., lag_ndx:, :]
        yield qops.multiply(q_t, q_inv_t_plus_tau)[..., 1:]


def quaternion_covariances(times, orientations, max_lag=None, step=1, verbose=False):
    r"""
    Compute quaternion covariance matrices from orientations.

    The quaternion covariance matrix :math:`\tilde{\mathbf{Q}}(\tau)`
    contains six rotational correlation
    functions.\ :footcite:`holtbruegge2025` It is computed at lag times
    starting from zero up to ``max_lag`` in steps of ``step`` *
    :math:`\Delta t`, where :math:`\Delta t` is the time between
    consecutive frames. Leading dimensions of ``orientations`` are treated
    as independent trajectories, e.g., replicate simulations. Average over
    them to obtain the ensemble estimate.

    Parameters
    ----------
    times : (n_frames,) array_like
        Time stamps of the orientations. Must increase in equal steps
        :math:`\Delta t`.
    orientations : (..., n_frames, 3, 3) or (..., n_frames, 4) array_like
        Rotation matrices or quaternions in scalar-first order.
    max_lag : float, optional
        Maximum lag time, in units of ``times``. It is rounded to the
        nearest multiple of :math:`\Delta t`. By default, all lag times up
        to the trajectory length are used.
    step : int, default: 1
        The lag time increases in ``step`` * :math:`\Delta t`.
    verbose : bool, default: False
        Show progress bar if set to :any:`True`.

    Returns
    -------
    lag_times : (n_lags,) ndarray
        Lag times in units of ``times``, starting at 0.
    covariances : (..., n_lags, 3, 3) ndarray
        Quaternion covariance matrix computed at each lag time.

    Raises
    ------
    ValueError
        If ``orientations`` has an invalid shape or fewer than two frames,
        if ``times`` contains more or less frames than ``orientations`` or
        does not increase in equal steps, if ``max_lag`` rounds to less
        than :math:`\Delta t` or beyond the trajectory length, or if
        ``step`` is not between 1 and the index of the largest lag.
    TypeError
        If ``step`` is not an integer.

    See Also
    --------
    RotationalDiffusion.orientations.Orientations
        Compute orientations from MD trajectories.

    Notes
    -----
    The reorientation between the times :math:`t` and :math:`t + \tau` is
    the quaternion :math:`q(t, \tau) = q(t) \cdot q^{-1}(t + \tau)`. With
    :math:`q = q_0 + q_1 \cdot i + q_2 \cdot j + q_3 \cdot k`, the returned
    covariance matrix is

    .. math::

        \tilde{\mathbf{Q}}(\tau) =
        \begin{pmatrix}
            \langle q_1 q_1 \rangle_t & \langle q_1 q_2 \rangle_t
                & \langle q_1 q_3 \rangle_t \\
            \langle q_2 q_1 \rangle_t & \langle q_2 q_2 \rangle_t
                & \langle q_2 q_3 \rangle_t \\
            \langle q_3 q_1 \rangle_t & \langle q_3 q_2 \rangle_t
                & \langle q_3 q_3 \rangle_t
        \end{pmatrix},
        \quad q_m = q_m(t, \tau).

    Covariances involving the scalar part :math:`q_0` are not computed.

    Strictly, :math:`\langle q_m q_n \rangle_t(\tau)` are not the
    covariances of the quaternion components, because
    :math:`\langle q_m \rangle_t\langle q_n \rangle_t` is
    not subtracted. However, for equilibrium dynamics, rotations in either
    direction around a given axis are equally likely, so those means are
    expected to vanish.

    References
    ----------
    .. footbibliography::
    """
    orientations = np.asarray(orientations)
    lag_indices, lag_times = _check_and_prepare(times, orientations, max_lag, step)

    covariances = []
    for q_corr_i in _q_corr(orientations, lag_indices, verbose=verbose):
        covariances.append(
            np.swapaxes(q_corr_i, -1, -2) @ q_corr_i / q_corr_i.shape[-2]
        )
    covariances = np.asarray(covariances)
    return lag_times, np.moveaxis(covariances, 0, -3)


def quaternion_product_variances(
        times, orientations, max_lag=None, step=1, verbose=False):
    r"""
    Compute variances of products of quaternion components.

    The quaternion covariance matrix contains the averages
    :math:`\tilde{Q}_{ij}(\tau) = \langle h_i h_j \rangle_t` of products
    of the components of the reorientation quaternions (see
    :func:`quaternion_covariances`). This function computes the variances
    :math:`\langle (h_i h_j)^2 \rangle_t - \langle h_i h_j \rangle_t^2` of
    these products over all pairs of frames that are :math:`\tau` apart.
    They describe the spread of the individual products, not the
    uncertainty of their average.

    Parameters
    ----------
    times : (n_frames,) array_like
        Time stamps of the orientations. Must increase in equal steps
        :math:`\Delta t`.
    orientations : (..., n_frames, 3, 3) or (..., n_frames, 4) array_like
        Rotation matrices or quaternions in scalar-first order.
    max_lag : float, optional
        Maximum lag time, in units of ``times``. It is rounded to the
        nearest multiple of :math:`\Delta t`. By default, all lag times up
        to the trajectory length are used.
    step : int, default: 1
        The lag time increases in ``step`` * :math:`\Delta t`.
    verbose : bool, default: False
        Show progress bar if set to :any:`True`.

    Returns
    -------
    lag_times : (n_lags,) ndarray
        Lag times in units of ``times``, starting at 0.
    variances : (..., n_lags, 3, 3) ndarray
        Variances of component products computed at each lag time.

    Raises
    ------
    ValueError
        If ``orientations`` has an invalid shape or fewer than two frames,
        if ``times`` contains more or less frames than ``orientations`` or
        does not increase in equal steps, if ``max_lag`` rounds to less
        than :math:`\Delta t` or beyond the trajectory length, or if
        ``step`` is not between 1 and the index of the largest lag.
    TypeError
        If ``step`` is not an integer.

    See Also
    --------
    quaternion_covariances
        Computes the means of products of quaternion components.
    RotationalDiffusion.orientations.Orientations
        Compute orientations from MD trajectories.

    References
    ----------
    .. footbibliography::
    """
    orientations = np.asarray(orientations)
    lag_indices, lag_times = _check_and_prepare(times, orientations, max_lag, step)

    variances = []
    for q_corr_i in _q_corr(orientations, lag_indices, verbose=verbose):
        variances.append(
            (q_corr_i[..., :, np.newaxis] * q_corr_i[..., np.newaxis, :]).var(axis=-3)
        )
    variances = np.asarray(variances)
    return lag_times, np.moveaxis(variances, 0, -3)
