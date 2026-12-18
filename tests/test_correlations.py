"""
Unit tests for the RotationalDiffusion.correlations module.
"""

from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal
from scipy.spatial.transform import Rotation

import RotationalDiffusion as rd

ATOL = 1e-12
SEED = 690081
DT = 2.5  # in ps

CORRELATION_FUNCTIONS = [
    pytest.param(rd.quaternion_covariances, id='covariances'),
    pytest.param(rd.quaternion_product_variances, id='product-variances'),
    pytest.param(partial(rd.mean_reorientations, method='fft'),
                 id='mean-reorientations-fft'),
    pytest.param(partial(rd.mean_reorientations, method='direct'),
                 id='mean-reorientations-direct'),
]


class TestMeanReorientations:
    @pytest.mark.parametrize('method', ['fft', 'direct'])
    def test_rotation_about_body_fixed_axis(self, method):
        # Body rotates with fixed speed around a fixed axis.
        angular_velocity = 0.12  # in rad/ps
        axis = np.array([1, 2, 3]) / np.sqrt(14)
        initial = Rotation.from_rotvec([0.5, -1.0, 0.8])
        # Offset and DT != 1, so that the lag times are tested too.
        times = 100 + DT * np.arange(20)
        spin = Rotation.from_rotvec(-angular_velocity * times[:, None] * axis)
        quaternions = (spin * initial).as_quat(scalar_first=True)
        lag_times, M = rd.mean_reorientations(times, quaternions, method=method)

        # Rodrigues' formula for a rotation by alpha around axis.
        lag_times_expected = DT * np.arange(20)
        alpha = angular_velocity * lag_times_expected[:, None, None]
        cross = np.array([[0, -axis[2], axis[1]],
                          [axis[2], 0, -axis[0]],
                          [-axis[1], axis[0], 0]])
        M_expected = (np.cos(alpha) * np.eye(3) + np.sin(alpha) * cross
                      + (1 - np.cos(alpha)) * np.outer(axis, axis))
        assert_allclose(lag_times, lag_times_expected, atol=ATOL)
        assert_allclose(M, M_expected, atol=ATOL)

    @pytest.mark.parametrize('method', ['fft', 'direct'])
    def test_random_trajectory_against_scipy(self, method):
        # SciPy computes the expected values, independent of qops.
        rng = np.random.default_rng(SEED)
        rotvecs = np.cumsum(rng.normal(scale=0.2, size=(100, 3)), axis=0)
        orientations = Rotation.from_rotvec(rotvecs)
        quaternions = orientations.as_quat(scalar_first=True)
        times = np.arange(100)
        _, M = rd.mean_reorientations(times, quaternions, method=method)

        M_expected = []
        for lag in range(100):
            R_corr = orientations[:100 - lag] * orientations[lag:].inv()
            M_expected.append(np.mean(R_corr.as_matrix(), axis=0))
        assert_allclose(M, M_expected, atol=ATOL)

    def test_unknown_method(self):
        quaternions = Rotation.random(30, rng=SEED).as_quat(scalar_first=True)
        times = np.arange(30)
        with pytest.raises(ValueError, match='method'):
            rd.mean_reorientations(times, quaternions, method='fast')


class TestQuaternionCovariances:
    def test_rotation_about_body_fixed_axis(self):
        # Body rotates with fixed speed around a fixed axis.
        angular_velocity = 0.12  # in rad/ps
        axis = np.array([1, 2, 3]) / np.sqrt(14)
        initial = Rotation.from_rotvec([0.5, -1.0, 0.8])
        # Offset and DT != 1, so that the lag times are tested too.
        times = 100 + DT * np.arange(20)
        spin = Rotation.from_rotvec(-angular_velocity * times[:, None] * axis)
        quaternions = (spin * initial).as_quat(scalar_first=True)
        lag_times, Q = rd.quaternion_covariances(times, quaternions)

        lag_times_expected = DT * np.arange(20)
        alpha = angular_velocity * lag_times_expected
        q_corr = np.sin(alpha / 2)[:, np.newaxis] * axis
        Q_expected = q_corr[:, :, np.newaxis] * q_corr[:, np.newaxis, :]
        assert_allclose(lag_times, lag_times_expected, atol=ATOL)
        assert_allclose(Q, Q_expected, atol=ATOL)

    def test_random_trajectory_against_scipy(self):
        # SciPy computes the expected values, independent of qops.
        rng = np.random.default_rng(SEED)
        rotvecs = np.cumsum(rng.normal(scale=0.2, size=(100, 3)), axis=0)
        orientations = Rotation.from_rotvec(rotvecs)
        quaternions = orientations.as_quat(scalar_first=True)
        times = np.arange(100)
        _, Q = rd.quaternion_covariances(times, quaternions)

        Q_expected = []
        for lag in range(100):
            R_corr = orientations[:100 - lag] * orientations[lag:].inv()
            q_corr = R_corr.as_quat(scalar_first=True)[:, 1:]
            Q_expected.append(np.mean(
                q_corr[:, :, np.newaxis] * q_corr[:, np.newaxis, :], axis=0
            ))
        assert_allclose(Q, Q_expected, atol=ATOL)


class TestQuaternionProductVariances:
    def test_rotation_about_body_fixed_axis(self):
        # All reorientations with the same lag time are identical.
        angular_velocity = 0.12  # in rad/ps
        axis = np.array([1, 2, 3]) / np.sqrt(14)
        initial = Rotation.from_rotvec([0.5, -1.0, 0.8])
        # Offset and DT != 1, so that the lag times are tested too.
        times = 100 + DT * np.arange(20)
        spin = Rotation.from_rotvec(-angular_velocity * times[:, None] * axis)
        quaternions = (spin * initial).as_quat(scalar_first=True)
        lag_times, var = rd.quaternion_product_variances(times, quaternions)

        assert_allclose(lag_times, DT * np.arange(20), atol=ATOL)
        assert_allclose(var, np.zeros((20, 3, 3)), atol=ATOL)

    def test_random_trajectory_against_scipy(self):
        # SciPy computes the expected values, independent of qops.
        rng = np.random.default_rng(SEED)
        rotvecs = np.cumsum(rng.normal(scale=0.2, size=(100, 3)), axis=0)
        orientations = Rotation.from_rotvec(rotvecs)
        quaternions = orientations.as_quat(scalar_first=True)
        times = np.arange(100)
        _, var = rd.quaternion_product_variances(times, quaternions)

        var_expected = []
        for lag in range(100):
            R_corr = orientations[:100 - lag] * orientations[lag:].inv()
            q_corr = R_corr.as_quat(scalar_first=True)[:, 1:]
            var_expected.append(np.var(
                q_corr[:, :, np.newaxis] * q_corr[:, np.newaxis, :], axis=0
            ))
        assert_allclose(var, var_expected, atol=ATOL)


@pytest.mark.parametrize('func', CORRELATION_FUNCTIONS)
class TestInputFormats:
    def test_invariant_to_quaternion_signs(self, func):
        # q and -q represent the same orientation.
        rng = np.random.default_rng(SEED)
        quaternions = Rotation.random(50, rng=rng).as_quat(scalar_first=True)
        signs = rng.choice([-1, 1], size=(50, 1))
        times = np.arange(50)
        _, result = func(times, quaternions)
        _, result_flipped = func(times, signs * quaternions)
        assert_allclose(result_flipped, result, atol=ATOL)

    def test_rotation_matrices_as_input(self, func):
        rotations = Rotation.random(50, rng=SEED)
        quaternions = rotations.as_quat(scalar_first=True)
        times = np.arange(50)
        _, result = func(times, quaternions)
        _, result_rotmat = func(times, rotations.as_matrix())
        assert_allclose(result_rotmat, result, atol=ATOL)

    def test_lists_as_input(self, func):
        quaternions = Rotation.random(50, rng=SEED).as_quat(scalar_first=True)
        times = np.arange(50)
        lag_times, result = func(times, quaternions)
        lag_times_list, result_list = func(
            times.tolist(), quaternions.tolist()
        )
        assert_allclose(lag_times_list, lag_times, atol=ATOL)
        assert_allclose(result_list, result, atol=ATOL)

    @pytest.mark.parametrize('to_array', [
        pytest.param(lambda r: r.as_quat(scalar_first=True), id='quaternions'),
        pytest.param(lambda r: r.as_matrix(), id='rotation-matrices'),
    ])
    def test_trajectories_along_leading_axes(self, func, to_array):
        orientations = to_array(Rotation.random(2 * 3 * 50, rng=SEED))
        orientations = orientations.reshape(2, 3, 50, *orientations.shape[1:])
        times = np.arange(50)
        _, result = func(times, orientations)
        assert_equal(result.shape, (2, 3, 50, 3, 3))
        for index in np.ndindex(2, 3):
            _, result_single = func(times, orientations[index])
            assert_allclose(result[index], result_single, atol=ATOL)


@pytest.mark.parametrize('func', CORRELATION_FUNCTIONS)
class TestLagSelection:
    @pytest.mark.parametrize('max_lag, expected_indices', [
        pytest.param(None, np.arange(30), id='default-all-lags'),
        pytest.param(DT * 0.6, np.arange(2), id='smallest'),
        pytest.param(DT * 13, np.arange(14), id='on-frame'),
        pytest.param(DT * 13.4, np.arange(14), id='rounds-down'),
        pytest.param(DT * 13.6, np.arange(15), id='rounds-up'),
        pytest.param(DT * 29.4, np.arange(30), id='at-end'),
    ])
    def test_max_lag(self, func, max_lag, expected_indices):
        quaternions = Rotation.random(30, rng=SEED).as_quat(scalar_first=True)
        times = 100 + DT * np.arange(30)
        lag_times, result = func(times, quaternions, max_lag=max_lag)
        _, result_all = func(times, quaternions)
        assert_allclose(lag_times, DT * expected_indices, atol=ATOL)
        assert_allclose(result, result_all[expected_indices], atol=ATOL)

    def test_max_lag_not_floored(self, func):
        # 0.3 / 0.1 = 2.9999999999999996
        quaternions = Rotation.random(10, rng=SEED).as_quat(scalar_first=True)
        times = 0.1 * np.arange(10)
        lag_times, _ = func(times, quaternions, max_lag=0.3)
        assert_allclose(lag_times, [0, 0.1, 0.2, 0.3], atol=ATOL)

    @pytest.mark.parametrize('step, expected_indices', [
        pytest.param(3, [0, 3, 6, 9, 12], id='divisor'),
        pytest.param(5, [0, 5, 10], id='not-divisor'),
        pytest.param(12, [0, 12], id='equals-longest-lag'),
        pytest.param(np.int64(3), [0, 3, 6, 9, 12], id='numpy-int'),
    ])
    def test_step(self, func, step, expected_indices):
        quaternions = Rotation.random(13, rng=SEED).as_quat(scalar_first=True)
        times = 100 + DT * np.arange(13)
        lag_times, result = func(times, quaternions, step=step)
        _, result_all = func(times, quaternions)
        assert_allclose(lag_times, DT * np.array(expected_indices), atol=ATOL)
        assert_allclose(result, result_all[expected_indices], atol=ATOL)

    def test_times_tolerance_not_too_tight(self, func):
        # XTC files store time stamps in single precision.
        quaternions = Rotation.random(30, rng=SEED).as_quat(scalar_first=True)
        times = (1e6 + 0.1 * np.arange(30)).astype(np.float32)
        lag_times, _ = func(times, quaternions)
        resolution = np.spacing(np.float32(1e6))
        assert_allclose(lag_times, 0.1 * np.arange(30), atol=resolution)


@pytest.mark.parametrize('func', CORRELATION_FUNCTIONS)
class TestInputErrors:
    @pytest.mark.parametrize('orientations', [
        pytest.param(np.zeros(30), id='1d'),
        pytest.param(np.zeros((30, 3)), id='last-axis-3'),
    ])
    def test_orientations_wrong_shape(self, func, orientations):
        times = np.arange(30)
        with pytest.raises(ValueError, match='n_frames, 4'):
            func(times, orientations)

    def test_single_frame(self, func):
        with pytest.raises(ValueError, match='two frames'):
            func([0.0], [[1, 0, 0, 0]])

    @pytest.mark.parametrize('times', [
        pytest.param(np.arange(29), id='too-short'),
        pytest.param(np.arange(30).reshape(1, 30), id='2d'),
    ])
    def test_times_wrong_shape(self, func, times):
        quaternions = Rotation.random(30, rng=SEED).as_quat(scalar_first=True)
        with pytest.raises(ValueError, match='to match orientations'):
            func(times, quaternions)

    @pytest.mark.parametrize('times', [
        pytest.param(-np.arange(30), id='decreasing'),
        pytest.param(np.zeros(30), id='constant'),
    ])
    def test_times_not_increasing(self, func, times):
        quaternions = Rotation.random(30, rng=SEED).as_quat(scalar_first=True)
        with pytest.raises(ValueError, match='less than last time'):
            func(times, quaternions)

    @pytest.mark.parametrize('times', [
        pytest.param(np.r_[0, 1.1, np.arange(2, 30)], id='one-off'),
        # Each step is within 1 % of dt, but the deviations add up.
        pytest.param(
            np.r_[0, np.cumsum(np.r_[np.full(15, 1.009), np.full(14, 0.991)])],
            id='drift',
        ),
    ])
    def test_times_not_equidistant(self, func, times):
        quaternions = Rotation.random(30, rng=SEED).as_quat(scalar_first=True)
        with pytest.raises(ValueError, match='equidistant'):
            func(times, quaternions)

    def test_times_tolerance_not_too_loose(self, func):
        # A duplicated frame, e.g., from a restart, at t = 10 us.
        quaternions = Rotation.random(30, rng=SEED).as_quat(scalar_first=True)
        times = 1e7 + 10 * np.r_[np.arange(16), np.arange(15, 29)]
        with pytest.raises(ValueError, match='equidistant'):
            func(times, quaternions)

    @pytest.mark.parametrize('max_lag', [
        pytest.param(0.4, id='below-dt'),
        pytest.param(-1, id='negative'),
        pytest.param(29.6, id='beyond-end'),
    ])
    def test_max_lag_out_of_range(self, func, max_lag):
        quaternions = Rotation.random(30, rng=SEED).as_quat(scalar_first=True)
        times = np.arange(30)
        with pytest.raises(ValueError, match='max_lag'):
            func(times, quaternions, max_lag=max_lag)

    def test_step_not_integer(self, func):
        quaternions = Rotation.random(30, rng=SEED).as_quat(scalar_first=True)
        times = np.arange(30)
        with pytest.raises(TypeError, match='step'):
            func(times, quaternions, step=2.0)

    @pytest.mark.parametrize('step', [
        pytest.param(0, id='zero'),
        pytest.param(-1, id='negative'),
        pytest.param(30, id='beyond-longest-lag'),
    ])
    def test_step_out_of_range(self, func, step):
        quaternions = Rotation.random(30, rng=SEED).as_quat(scalar_first=True)
        times = np.arange(30)
        with pytest.raises(ValueError, match='step'):
            func(times, quaternions, step=step)
