"""
Unit tests for the RotationalDiffusion.quaternions module.
"""
import numpy as np
from numpy.testing import assert_allclose, assert_equal
from scipy.spatial.transform import Rotation

from RotationalDiffusion import quaternions as qops

ATOL = 1e-12
SEED = 690081


class TestConjugate:
    def test_single_quaternion(self):
        quats_in = np.array([1, -0.2,  3, -4.3])
        expected = np.array([1,  0.2, -3,  4.3])
        assert_equal(qops.conjugate(quats_in), expected)

    def test_array_of_quaternions(self):
        quats_in = np.array([[[1, -2, 3, -4], [5, -6, 7, 8]]])
        expected = np.array([[[1, 2, -3, 4], [5, 6, -7, -8]]])
        assert_equal(qops.conjugate(quats_in), expected)

    def test_four_by_four_array(self):
        # Verify that broadcasting proceeds along the last axis.
        quats_in = np.array([
            [ 1,  -2,  -3,   4],
            [-5,   6,  -7,  -8],
            [ 9, -10,  11,  12],
            [13, -14, -15, -16],
        ])
        expected = np.array([
            [ 1,   2,   3,  -4],
            [-5,  -6,   7,   8],
            [ 9,  10, -11, -12],
            [13,  14,  15,  16],
        ])
        assert_equal(qops.conjugate(quats_in), expected)

    def test_accepts_array_like(self):
        assert_equal(qops.conjugate([4, 3, -2, -1]), [4, -3, 2, 1])

    def test_does_not_modify_input(self):
        quats = np.array([[1, -0.2, 3, -4.3]])
        backup = np.copy(quats)
        res = qops.conjugate(quats)
        assert_equal(quats, backup)
        assert not np.shares_memory(res, quats)


class TestRotmat2Quat:
    def test_identity(self):
        rotmat = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        quat = np.array([1, 0, 0, 0])
        assert_allclose(qops.rotmat2quat(rotmat), quat, atol=ATOL)

    def test_array_of_matrices(self):
        rotmats = np.array(2*[[[
            [[0, -1, 0], [1, 0, 0], [0, 0, 1]],  # 90 deg. around z
            [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],  # 270 deg. around z
        ]]])  # shape (2, 1, 2, 3, 3)
        quats = np.array(2*[[[
            [np.sqrt(0.5), 0, 0, np.sqrt(0.5)],
            [np.sqrt(0.5), 0, 0, -np.sqrt(0.5)],
        ]]])  # shape (2, 1, 2, 4)
        assert_allclose(qops.rotmat2quat(rotmats), quats, atol=ATOL)

    def test_three_by_three_by_three_array(self):
        # Verify that the last axes are taken as rotmats.
        rotmats = np.array([
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],  # identity
            [[0, -1, 0], [1, 0, 0], [0, 0, 1]],  # 90 deg. around z
            [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],  # 270 deg. around z
        ])  # shape (3, 3, 3)
        quats = np.array([
            [1, 0, 0, 0],
            [np.sqrt(0.5), 0, 0, np.sqrt(0.5)],
            [np.sqrt(0.5), 0, 0, -np.sqrt(0.5)],
        ])  # shape (3, 4)
        assert_allclose(qops.rotmat2quat(rotmats), quats, atol=ATOL)

    def test_accepts_array_like(self):
        rotmat = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        quat = np.array([1, 0, 0, 0])
        assert_allclose(qops.rotmat2quat(rotmat), quat, atol=ATOL)

    def test_does_not_modify_input(self):
        rotmats = np.array([[[0, -1, 0], [1, 0, 0], [0, 0, 1]]])  # 90 deg. around z
        backup = np.copy(rotmats)
        qops.rotmat2quat(rotmats)
        assert_equal(rotmats, backup)

    def test_canonical_output(self):
        # Without canonical(), eigh yields negative of quat.
        rotmat = np.array(
            [[0, 0, 1], [1, 0, 0], [0, 1, 0]],  # 120 deg. around (1, 1, 1)
        )
        quat = np.array([0.5, 0.5, 0.5, 0.5])
        assert_allclose(qops.rotmat2quat(rotmat), quat, atol=ATOL)

    def test_random_rotations(self):
        rotations = Rotation.random(100, rng=SEED)
        rotmats = rotations.as_matrix()
        quats = rotations.as_quat(canonical=True, scalar_first=True)
        assert_allclose(qops.rotmat2quat(rotmats), quats, atol=ATOL)


class TestQuat2Rotmat:
    def test_identity(self):
        quat = np.array([1, 0, 0, 0])
        rotmat = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        assert_allclose(qops.quat2rotmat(quat), rotmat, atol=ATOL)

    def test_array_of_quaternions(self):
        quats = np.array(2*[[[
            [np.sqrt(0.5), 0, 0, np.sqrt(0.5)],  # 90 deg. around z
            [np.sqrt(0.5), 0, 0, -np.sqrt(0.5)],  # 270 deg. around z
        ]]])  # shape (2, 1, 2, 4)
        rotmats = np.array(2*[[[
            [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
            [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
        ]]])  # shape (2, 1, 2, 3, 3)
        assert_allclose(qops.quat2rotmat(quats), rotmats, atol=ATOL)

    def test_four_by_four_array(self):
        quats = np.array([
            [1, 0, 0, 0],  # identity
            [np.sqrt(0.5), 0, 0, np.sqrt(0.5)],  # 90 deg. around z
            [np.sqrt(0.5), 0, 0, -np.sqrt(0.5)],  # 270 deg. around z
            [0.5, 0.5, 0.5, 0.5],  # 120 deg. around (1, 1, 1)
        ])
        rotmats = np.array([
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
            [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
            [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
        ])
        assert_allclose(qops.quat2rotmat(quats), rotmats, atol=ATOL)

    def test_accepts_array_like(self):
        quat = [1, 0, 0, 0]
        rotmat = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        assert_allclose(qops.quat2rotmat(quat), rotmat, atol=ATOL)

    def test_does_not_modify_input(self):
        quats = np.array([[0.5, 0.5, -0.5, 0.5]])
        backup = np.copy(quats)
        qops.quat2rotmat(quats)
        assert_equal(quats, backup)

    def test_random_rotations(self):
        rotations = Rotation.random(100, rng=SEED)
        quats = rotations.as_quat(scalar_first=True)
        rotmats = rotations.as_matrix()
        assert_allclose(qops.quat2rotmat(quats), rotmats, atol=ATOL)


class TestCanonical:
    def test_quaternion_with_negative_w(self):
        quats_in = np.array([-.5, 2, 4, -3])
        expected = np.array([.5, -2, -4, 3])
        assert_equal(qops.canonical(quats_in), expected)

    def test_quaternion_with_positive_w(self):
        quats_in = np.array([1, 2, 4, -3])
        assert_equal(qops.canonical(quats_in), quats_in)

    def test_quaternion_with_zero_w(self):
        quats_in = np.array([0, 2, 4, -3])
        assert_equal(qops.canonical(quats_in), quats_in)

    def test_array_of_quaternions(self):
        quats = np.array(2*[[[
            [-1, 2, 3, -4],
            [5, -6, 7, 8],
        ]]])  # shape (2, 1, 2, 4)
        expected = np.array(2*[[[
            [1, -2, -3, 4],
            [5, -6, 7, 8],
        ]]])
        assert_equal(qops.canonical(quats), expected)

    def test_four_by_four_array(self):
        quats = np.array([
            [0.2, 3, 2.3, -4],
            [-0.5, 2, -2, 0.1],
            [-3.1, -0.2, 1.1, 0],
            [0, 2, -4.1, 9.9],
        ])
        expected = np.array([
            [0.2, 3, 2.3, -4],
            [0.5, -2, 2, -0.1],
            [3.1, 0.2, -1.1, 0],
            [0, 2, -4.1, 9.9],
        ])
        assert_equal(qops.canonical(quats), expected)

    def test_accepts_array_like(self):
        quat = [-1, -2, -3, 4]
        expected = np.array([1, 2, 3, -4])
        assert_equal(qops.canonical(quat), expected)

    def test_does_not_modify_input_negative_w(self):
        quat = np.array([-1, -2, -3, 4])
        backup = np.copy(quat)
        res = qops.canonical(quat)
        assert_equal(quat, backup)
        assert not np.shares_memory(res, quat)

    def test_does_not_modify_input_positive_w(self):
        quat = np.array([1, -2, -3, 4])
        backup = np.copy(quat)
        res = qops.canonical(quat)
        assert_equal(quat, backup)
        assert not np.shares_memory(res, quat)


class TestMultiply:
    def test_single_quaternions(self):
        q1 = np.array([1, 2, 3, 4])
        q2 = np.array([5, 6, 7, 8])
        expected = np.array([-60, 12, 30, 24])
        assert_equal(qops.multiply(q1, q2), expected)

    def test_arrays_of_quaternions(self):
        # Verify broadcasting of different leading shapes.
        q1 = np.array([
            [[np.sqrt(0.5), 0, 0, np.sqrt(0.5)]],  # 90 deg. around z
            [[np.sqrt(0.5), np.sqrt(0.5), 0, 0]],  # 90 deg. around x
        ])  # shape (2, 1, 4)
        q2 = np.array([[
            [np.sqrt(0.5), 0, 0, np.sqrt(0.5)],  # 90 deg. around z
            [np.sqrt(0.5), np.sqrt(0.5), 0, 0],  # 90 deg. around x
        ]])  # shape (1, 2, 4)
        expected = np.array([
            [[0, 0, 0, 1], [0.5, 0.5, 0.5, 0.5]],  # z * z, z * x
            [[0.5, 0.5, -0.5, 0.5], [0, 1, 0, 0]],  # x * z, x * x
        ])  # shape (2, 2, 4)
        assert_allclose(qops.multiply(q1, q2), expected, atol=ATOL)

    def test_four_by_four_array(self):
        # Verify that broadcasting proceeds along the last axis.
        # Right multiplication by i maps (w, x, y, z) to (-x, w, z, -y).
        q1 = np.array([
            [ 1,  -2,  -3,   4],
            [-5,   6,  -7,  -8],
            [ 9, -10,  11,  12],
            [13, -14, -15, -16],
        ])
        q2 = np.array([0, 1, 0, 0])  # i
        expected = np.array([
            [ 2,  1,   4,   3],
            [-6, -5,  -8,   7],
            [10,  9,  12, -11],
            [14, 13, -16,  15],
        ])
        assert_equal(qops.multiply(q1, q2), expected)

    def test_multiplication_table(self):
        units = np.eye(4)
        expected = np.array([
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            [[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]],
            [[0, 0, 1, 0], [0, 0, 0, -1], [-1, 0, 0, 0], [0, 1, 0, 0]],
            [[0, 0, 0, 1], [0, 0, 1, 0], [0, -1, 0, 0], [-1, 0, 0, 0]],
        ])  # shape (4, 4, 4)
        result = qops.multiply(units[:, np.newaxis], units[np.newaxis, :])
        assert_equal(result, expected)

    def test_accepts_array_like(self):
        q1 = [0, 1, 0, 0]  # i
        q2 = [0, 0, 1, 0]  # j
        expected = np.array([0, 0, 0, 1])  # k
        assert_equal(qops.multiply(q1, q2), expected)

    def test_does_not_modify_input(self):
        q1 = np.array([[0.5, 0.5, -0.5, 0.5]])
        q2 = np.array([[1, -0.2, 3, -4.3]])
        backup1 = np.copy(q1)
        backup2 = np.copy(q2)

        res = qops.multiply(q1, q2)
        assert_equal(q1, backup1)
        assert_equal(q2, backup2)
        assert not np.shares_memory(res, q1)
        assert not np.shares_memory(res, q2)

    def test_random_rotations(self):
        rotations1 = Rotation.random(100, rng=SEED)
        rotations2 = Rotation.random(100, rng=SEED**2)
        q1 = rotations1.as_quat(scalar_first=True)
        q2 = rotations2.as_quat(scalar_first=True)
        expected = (rotations1 * rotations2).as_quat(scalar_first=True)
        assert_allclose(qops.multiply(q1, q2), expected, atol=ATOL)


class TestCombinedFunctions:
    def test_conjugate_is_inverse(self):
        quats = Rotation.random(100, rng=SEED).as_quat(scalar_first=True)
        quats_conj = qops.conjugate(quats)
        expected = np.tile([1, 0, 0, 0], (100, 1))
        assert_allclose(qops.multiply(quats, quats_conj), expected, atol=ATOL)
        assert_allclose(qops.multiply(quats_conj, quats), expected, atol=ATOL)

    def test_conjugate_is_inverse_rotation(self):
        quats = Rotation.random(100, rng=SEED).as_quat(scalar_first=True)
        rotmats = qops.quat2rotmat(quats)
        rotmats_inv = qops.quat2rotmat(qops.conjugate(quats))
        assert_allclose(rotmats_inv, np.swapaxes(rotmats, -1, -2), atol=ATOL)

    def test_quat_product_is_rotmat_product(self):
        q1 = Rotation.random(100, rng=SEED).as_quat(scalar_first=True)
        q2 = Rotation.random(100, rng=SEED**2).as_quat(scalar_first=True)
        quat_product = qops.quat2rotmat(qops.multiply(q1, q2))
        rotmat_product = qops.quat2rotmat(q1) @ qops.quat2rotmat(q2)
        assert_allclose(quat_product, rotmat_product, atol=ATOL)
