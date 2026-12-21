"""
Unit tests for the RotationalDiffusion.models module.
"""

from itertools import permutations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

import RotationalDiffusion as rd

ATOL = 1e-12
LAG_TIMES = np.array([0, 0.5, 5, 50, 500])  # in ns
LONG_LAG = 2000  # in ns; the slowest decay below is exp(-0.02 * 2000)
ANISOTROPIC = np.array([0.01, 0.02, 0.04])  # in 1/ns
ROTATED_AXES = Rotation.from_euler('xyz', [20, 40, 60], degrees=True).as_matrix()

DIFFUSION_COEFFS = [
    pytest.param(ANISOTROPIC, id='anisotropic'),
    pytest.param(np.array([0.02, 0.02, 0.02]), id='isotropic'),
    pytest.param(np.array([0.01, 0.01, 0.04]), id='prolate'),
    pytest.param(np.array([0.01, 0.04, 0.04]), id='oblate'),
]  # in 1/ns

PRINCIPAL_AXES = [
    pytest.param(np.eye(3), id='pcs-identity'),
    pytest.param(ROTATED_AXES, id='pcs-rotated'),
]

MODEL_FUNCTIONS = [
    pytest.param(rd.mean_reorientation_matrix, id='mean-reorientation'),
    pytest.param(rd.quaternion_covariance_matrix, id='quaternion-covariance'),
    pytest.param(rd.quaternion_product_variance_matrix,
                 id='quaternion-product-variance'),
]

# Generators of rotations about the x, y and z axes: J[k] @ v = e_k x v.
J = np.array([[[0, 0, 0], [0, 0, -1], [0, 1, 0]],
              [[0, 0, 1], [0, 0, 0], [-1, 0, 0]],
              [[0, -1, 0], [1, 0, 0], [0, 0, 0]]])


def expected_mean_reorientation_matrix(lag_times, D):
    # M(tau) = expm(-tau K) for the diffusion tensor D in the body frame.
    K = np.trace(D) * np.eye(3) - D
    return np.array([expm(-tau * K) for tau in lag_times])


def expected_quaternion_covariance_matrix(lag_times, D):
    # Each reorientation fulfills h h^T = [(1 - tr R) I + R + R^T] / 4.
    M = expected_mean_reorientation_matrix(lag_times, D)
    trace = np.trace(M, axis1=1, axis2=2)[:, None, None]
    return ((1 - trace) * np.eye(3) + M + M.transpose(0, 2, 1)) / 4


def expected_quaternion_product_variance_matrix(lag_times, D):
    # E[R ⊗ R](tau) = expm(tau K4), where K4 is the rotational diffusion
    # generator acting on R ⊗ R. Since h_i^2 = 1/4 + c_i . diag(R),
    # E[h_i^2 h_j^2] needs only E[R_aa R_bb].
    G = [np.kron(Jk, np.eye(3)) + np.kron(np.eye(3), Jk) for Jk in J]
    K4 = sum(D[j, k] * G[j] @ G[k] for j in range(3) for k in range(3))
    c = (2 * np.eye(3) - 1) / 4
    M = expected_mean_reorientation_matrix(lag_times, D)
    Q = expected_quaternion_covariance_matrix(lag_times, D)

    V = np.zeros((len(lag_times), 3, 3))
    for n, tau in enumerate(lag_times):
        RaaRbb = np.diagonal(expm(tau * K4)).reshape(3, 3)
        c_m = c @ np.diagonal(M[n])
        h2h2 = 1 / 16 + (c_m[:, None] + c_m[None, :]) / 4 + c @ RaaRbb @ c.T
        V[n] = h2h2 - Q[n] ** 2
    return V


class TestMeanReorientationMatrix:
    @pytest.mark.parametrize('principal_axes', PRINCIPAL_AXES)
    @pytest.mark.parametrize('diffusion_coeffs', DIFFUSION_COEFFS)
    def test_against_matrix_exponential(self, diffusion_coeffs, principal_axes):
        D = principal_axes.T @ np.diag(diffusion_coeffs) @ principal_axes
        M = rd.mean_reorientation_matrix(
            LAG_TIMES, diffusion_coeffs, principal_axes)
        assert_allclose(
            M, expected_mean_reorientation_matrix(LAG_TIMES, D), atol=ATOL)

    @pytest.mark.parametrize('principal_axes', PRINCIPAL_AXES)
    @pytest.mark.parametrize('diffusion_coeffs', DIFFUSION_COEFFS)
    def test_zero_lag(self, diffusion_coeffs, principal_axes):
        M = rd.mean_reorientation_matrix([0], diffusion_coeffs, principal_axes)
        assert_allclose(M[0], np.eye(3), atol=ATOL)

    @pytest.mark.parametrize('principal_axes', PRINCIPAL_AXES)
    @pytest.mark.parametrize('diffusion_coeffs', DIFFUSION_COEFFS)
    def test_long_lag(self, diffusion_coeffs, principal_axes):
        M = rd.mean_reorientation_matrix(
            [LONG_LAG], diffusion_coeffs, principal_axes)
        assert_allclose(M[0], np.zeros((3, 3)), atol=ATOL)

    @pytest.mark.parametrize('principal_axes', PRINCIPAL_AXES)
    def test_isotropic(self, principal_axes):
        D = 0.02
        M = rd.mean_reorientation_matrix(LAG_TIMES, [D, D, D], principal_axes)
        M_expected = np.exp(-2 * D * LAG_TIMES)[:, None, None] * np.eye(3)
        assert_allclose(M, M_expected, atol=ATOL)


class TestQuaternionCovarianceMatrix:
    @pytest.mark.parametrize('principal_axes', PRINCIPAL_AXES)
    @pytest.mark.parametrize('diffusion_coeffs', DIFFUSION_COEFFS)
    def test_against_matrix_exponential(self, diffusion_coeffs, principal_axes):
        D = principal_axes.T @ np.diag(diffusion_coeffs) @ principal_axes
        Q = rd.quaternion_covariance_matrix(
            LAG_TIMES, diffusion_coeffs, principal_axes)
        assert_allclose(
            Q, expected_quaternion_covariance_matrix(LAG_TIMES, D), atol=ATOL)

    @pytest.mark.parametrize('principal_axes', PRINCIPAL_AXES)
    @pytest.mark.parametrize('diffusion_coeffs', DIFFUSION_COEFFS)
    def test_zero_lag(self, diffusion_coeffs, principal_axes):
        Q = rd.quaternion_covariance_matrix(
            [0], diffusion_coeffs, principal_axes)
        assert_allclose(Q[0], np.zeros((3, 3)), atol=ATOL)

    @pytest.mark.parametrize('principal_axes', PRINCIPAL_AXES)
    @pytest.mark.parametrize('diffusion_coeffs', DIFFUSION_COEFFS)
    def test_long_lag(self, diffusion_coeffs, principal_axes):
        # Uniformly distributed unit quaternions: E[h_i h_j] = delta_ij/4.
        Q = rd.quaternion_covariance_matrix(
            [LONG_LAG], diffusion_coeffs, principal_axes)
        assert_allclose(Q[0], np.eye(3) / 4, atol=ATOL)

    @pytest.mark.parametrize('principal_axes', PRINCIPAL_AXES)
    def test_isotropic(self, principal_axes):
        D = 0.02
        Q = rd.quaternion_covariance_matrix(
            LAG_TIMES, [D, D, D], principal_axes)
        Q_expected = ((1 - np.exp(-2 * D * LAG_TIMES))[:, None, None]
                      * np.eye(3) / 4)
        assert_allclose(Q, Q_expected, atol=ATOL)


class TestQuaternionProductVarianceMatrix:
    @pytest.mark.parametrize('principal_axes', PRINCIPAL_AXES)
    @pytest.mark.parametrize('diffusion_coeffs', DIFFUSION_COEFFS)
    def test_against_matrix_exponential(self, diffusion_coeffs, principal_axes):
        D = principal_axes.T @ np.diag(diffusion_coeffs) @ principal_axes
        V = rd.quaternion_product_variance_matrix(
            LAG_TIMES, diffusion_coeffs, principal_axes)
        assert_allclose(
            V, expected_quaternion_product_variance_matrix(LAG_TIMES, D),
            atol=ATOL)

    @pytest.mark.parametrize('principal_axes', PRINCIPAL_AXES)
    @pytest.mark.parametrize('diffusion_coeffs', DIFFUSION_COEFFS)
    def test_zero_lag(self, diffusion_coeffs, principal_axes):
        V = rd.quaternion_product_variance_matrix(
            np.array([0]), diffusion_coeffs, principal_axes)
        assert_allclose(V[0], np.zeros((3, 3)), atol=ATOL)

    @pytest.mark.parametrize('principal_axes', PRINCIPAL_AXES)
    @pytest.mark.parametrize('diffusion_coeffs', DIFFUSION_COEFFS)
    def test_long_lag(self, diffusion_coeffs, principal_axes):
        # Uniformly distributed unit quaternions: E[h_i^2] = 1/4,
        # E[h_i^4] = 1/8 and E[h_i^2 h_j^2] = 1/24 for i != j.
        V = rd.quaternion_product_variance_matrix(
            np.array([LONG_LAG]), diffusion_coeffs, principal_axes)
        V_expected = np.full((3, 3), 1 / 24)
        np.fill_diagonal(V_expected, 1 / 8 - 1 / 16)
        assert_allclose(V[0], V_expected, atol=ATOL)

    def test_very_long_lag(self):
        V = rd.quaternion_product_variance_matrix(
            np.array([1e5]), ANISOTROPIC, ROTATED_AXES)
        V_expected = np.full((3, 3), 1 / 24)
        np.fill_diagonal(V_expected, 1 / 8 - 1 / 16)
        assert_allclose(V[0], V_expected, atol=ATOL)

    def test_independent_of_time_unit(self):
        # Nearly isotropic: in 1/fs, the anisotropy is of order 1e-9.
        diffusion_coeffs = np.array([0.01, 0.012, 0.014])  # in 1/ns
        D = ROTATED_AXES.T @ np.diag(diffusion_coeffs) @ ROTATED_AXES
        V = rd.quaternion_product_variance_matrix(
            LAG_TIMES * 1e6, diffusion_coeffs * 1e-6, ROTATED_AXES)
        assert_allclose(
            V, expected_quaternion_product_variance_matrix(LAG_TIMES, D),
            atol=ATOL)


@pytest.mark.parametrize('func', MODEL_FUNCTIONS)
class TestConventions:
    @pytest.mark.parametrize('order', list(permutations(range(3))))
    def test_invariant_to_order_of_principal_axes(self, func, order):
        # Row i of principal_axes belongs to diffusion_coeffs[i].
        order = list(order)
        result = func(LAG_TIMES, ANISOTROPIC, ROTATED_AXES)
        result_reordered = func(
            LAG_TIMES, ANISOTROPIC[order], ROTATED_AXES[order])
        assert_allclose(result_reordered, result, atol=ATOL)

    @pytest.mark.parametrize('signs', [
        [-1, 1, 1], [1, -1, 1], [1, 1, -1], [-1, -1, -1]])
    def test_invariant_to_signs_of_principal_axes(self, func, signs):
        result = func(LAG_TIMES, ANISOTROPIC, ROTATED_AXES)
        result_flipped = func(
            LAG_TIMES, ANISOTROPIC, np.array(signs)[:, None] * ROTATED_AXES)
        assert_allclose(result_flipped, result, atol=ATOL)

    def test_shape(self, func):
        result = func(LAG_TIMES, ANISOTROPIC, ROTATED_AXES)
        assert_equal(result.shape, (len(LAG_TIMES), 3, 3))

    def test_symmetric(self, func):
        result = func(LAG_TIMES, ANISOTROPIC, ROTATED_AXES)
        assert_allclose(result, result.transpose(0, 2, 1), atol=ATOL)

    def test_default_principal_axes_are_identity(self, func):
        result = func(LAG_TIMES, ANISOTROPIC)
        result_identity = func(LAG_TIMES, ANISOTROPIC, np.eye(3))
        assert_allclose(result, result_identity, atol=ATOL)

    def test_lists_as_input(self, func):
        result = func(LAG_TIMES, ANISOTROPIC, ROTATED_AXES)
        result_list = func(
            LAG_TIMES.tolist(), ANISOTROPIC.tolist(), ROTATED_AXES.tolist())
        assert_allclose(result_list, result, atol=ATOL)
