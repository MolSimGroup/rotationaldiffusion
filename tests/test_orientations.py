"""
Unit tests for the RotationalDiffusion.orientations module.
"""
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pytest
from MDAnalysis import SelectionError
from MDAnalysisTests.datafiles import CRD, DCD, PSF
from numpy.testing import assert_allclose, assert_equal
from scipy.spatial.transform import Rotation

from RotationalDiffusion.datafiles import ROTMAT_XVG, ROTMAT_XVG2
from RotationalDiffusion.orientations import Orientations, load_gmx_rotmat_output

ATOL = 1e-6
GMX_ATOL = 1e-4  # gmx rotmat writes four decimals.
SEED = 690081
DATA = Path(__file__).parent / 'data'


def make_rotated_adk():
    """
    Return the AdK trajectory with randomly rotated and translated frames.

    The frames of the AdK opening are non-rigid. The random rotations and
    translations increase the spread in orientation and position.
    """
    positions = mda.Universe(PSF, DCD).trajectory.timeseries(order='fac')
    rotations = Rotation.random(98, rng=SEED).as_matrix()
    translations = np.random.default_rng(SEED).uniform(-10, 10, (98, 1, 3))
    return mda.Universe(PSF, positions @ rotations + translations)


def scipy_orientations(mobile, reference, weights=None, center=True):
    """
    Fit each frame of mobile, shape (n_frames, n_atoms, 3), onto reference.

    scipy's align_vectors uses the Kabsch algorithm, which is independent
    of the QCP method used by MDAnalysis, so the results serve as expected
    values.
    """
    if center:
        mobile = mobile - np.average(mobile, axis=1, weights=weights)[:, None]
        reference = reference - np.average(reference, axis=0, weights=weights)
    return np.array([
        Rotation.align_vectors(reference, x, weights=weights)[0].as_matrix()
        for x in mobile
    ])


def make_gmx_test_trajectory(axis):
    """
    Return the synthetic trajectory that the ``gmx rotmat`` test files use.

    Frames 0, 10, ..., 90 of the AdK opening (non-rigid), 10 ps apart.
    Frame k is multiplied by the matrix of a rotation by k * 35 degrees
    about ``axis`` and translated by k * (1, -1, 2) Angstrom. See
    RotationalDiffusion.datafiles for how the files were created.
    """
    positions = mda.Universe(PSF, DCD).trajectory.timeseries(order='fac')[::10]
    k = np.arange(10)[:, np.newaxis]
    rotvecs = np.radians(35) * k * np.asarray(axis) / np.linalg.norm(axis)
    rotations = Rotation.from_rotvec(rotvecs).as_matrix()
    translations = k[:, np.newaxis] * np.array([1.0, -1.0, 2.0])
    return mda.Universe(PSF, positions @ rotations + translations, dt=10)


class TestOrientations:
    def test_rigid_body_with_known_rotations(self):
        # Uses first AdK frame, rotated and translated.
        positions = mda.Universe(PSF, DCD).atoms.positions
        rotations = Rotation.concatenate([
            Rotation.identity(),
            Rotation.from_euler('z', 90, degrees=True),
            Rotation.from_euler('x', 180, degrees=True),
            Rotation.from_rotvec([0.01, 0.02, -0.03]),
            Rotation.random(100, rng=SEED),
        ]).as_matrix()  # shape (104, 3, 3)
        translations = np.random.default_rng(SEED).uniform(-10, 10, (104, 1, 3))
        coordinates = positions @ rotations + translations

        universe = mda.Universe(PSF, coordinates)
        result = Orientations(universe).run().results.orientations
        assert_allclose(result, rotations, atol=ATOL)

    @pytest.mark.parametrize('weights', ['mass', None])
    def test_nonrigid_body_matches_scipy(self, weights):
        universe = make_rotated_adk()
        coordinates = universe.trajectory.timeseries(order='fac')
        w = universe.atoms.masses if weights == 'mass' else None
        expected = scipy_orientations(coordinates, coordinates[0], w)
        result = Orientations(universe, weights=weights).run().results.orientations
        assert_allclose(result, expected, atol=ATOL)

    def test_accepts_atomgroups(self):
        # Only the atoms of the groups are used: the first 100 residues.
        mobile = make_rotated_adk().select_atoms('resid 1:100')
        reference = mda.Universe(PSF, DCD).select_atoms('resid 1:100')
        coordinates = mobile.universe.trajectory.timeseries(order='fac')
        expected = scipy_orientations(
            coordinates[:, mobile.indices], reference.positions, mobile.masses
        )
        result = Orientations(mobile, reference).run().results.orientations
        assert_allclose(result, expected, atol=ATOL)

    def test_reference(self):
        # The reference is the open AdK conformation from another file.
        universe = make_rotated_adk()
        reference = mda.Universe(PSF, CRD)
        coordinates = universe.trajectory.timeseries(order='fac')
        expected = scipy_orientations(
            coordinates, reference.atoms.positions, universe.atoms.masses
        )
        result = Orientations(universe, reference).run().results.orientations
        assert_allclose(result, expected, atol=ATOL)

    @pytest.mark.parametrize('ref_frame', [5, -1, 97, -98])
    def test_ref_frame(self, ref_frame):
        universe = make_rotated_adk()
        coordinates = universe.trajectory.timeseries(order='fac')
        expected = scipy_orientations(
            coordinates, coordinates[ref_frame], universe.atoms.masses
        )
        result = Orientations(universe, ref_frame=ref_frame).run().results.orientations
        assert_allclose(result, expected, atol=ATOL)

    def test_ref_frame_ignores_current_frame(self):
        universe = make_rotated_adk()
        coordinates = universe.trajectory.timeseries(order='fac')
        expected = scipy_orientations(
            coordinates, coordinates[0], universe.atoms.masses
        )
        universe.trajectory[-1]
        result = Orientations(universe).run().results.orientations
        assert_allclose(result, expected, atol=ATOL)

    @pytest.mark.parametrize('ref_frame', [98, -99])
    def test_ref_frame_out_of_range_raises(self, ref_frame):
        universe = mda.Universe(PSF, DCD)
        with pytest.raises(ValueError, match='ref_frame'):
            Orientations(universe, ref_frame=ref_frame)

    def test_select(self):
        universe = make_rotated_adk()
        atoms = universe.select_atoms('name CA')
        coordinates = universe.trajectory.timeseries(order='fac')[:, atoms.indices]
        expected = scipy_orientations(coordinates, coordinates[0], atoms.masses)
        ana = Orientations(universe, select='name CA').run()
        assert_equal(ana.mobile_atoms.indices, atoms.indices)
        assert_equal(ana.ref_atoms.indices, atoms.indices)
        assert_allclose(ana.results.orientations, expected, atol=ATOL)

    @pytest.mark.parametrize('select', [
        ('name CA and resid 1:100', 'name CA and resid 101:200'),
        {'mobile': 'name CA and resid 1:100',
         'reference': 'name CA and resid 101:200'},
    ])
    def test_separate_selections(self, select):
        # Different residues for mobile and reference show that each
        # selection is applied to the right side.
        universe = make_rotated_adk()
        mobile = universe.select_atoms('name CA and resid 1:100')
        reference = universe.select_atoms('name CA and resid 101:200')
        coordinates = universe.trajectory.timeseries(order='fac')
        expected = scipy_orientations(
            coordinates[:, mobile.indices],
            coordinates[0, reference.indices],
            reference.masses,
        )
        ana = Orientations(universe, select=select).run()
        assert_equal(ana.mobile_atoms.indices, mobile.indices)
        assert_equal(ana.ref_atoms.indices, reference.indices)
        assert_allclose(ana.results.orientations, expected, atol=ATOL)

    @pytest.mark.parametrize('select_reference', [
        'not resid 1', 'not atom 4AKE 1 CA'
    ])
    def test_mismatched_selections_raise(self, select_reference):
        universe = mda.Universe(PSF, DCD)
        with pytest.raises(SelectionError):
            Orientations(universe, select=('all', select_reference))

    def test_weights_default_is_mass(self):
        universe = make_rotated_adk()
        coordinates = universe.trajectory.timeseries(order='fac')
        expected = scipy_orientations(
            coordinates, coordinates[0], universe.atoms.masses
        )
        result = Orientations(universe).run().results.orientations
        assert_allclose(result, expected, atol=ATOL)

    def test_custom_weights(self):
        universe = make_rotated_adk()
        coordinates = universe.trajectory.timeseries(order='fac')
        weights = np.random.default_rng(SEED).uniform(0.5, 2, universe.atoms.n_atoms)
        expected = scipy_orientations(coordinates, coordinates[0], weights)
        result = Orientations(universe, weights=weights).run().results.orientations
        assert_allclose(result, expected, atol=ATOL)

    def test_without_centering(self):
        # Without centering, the fit rotates about the origin, so the
        # translations of the frames change the result.
        universe = make_rotated_adk()
        coordinates = universe.trajectory.timeseries(order='fac')
        expected = scipy_orientations(
            coordinates, coordinates[0], universe.atoms.masses, center=False
        )
        result = Orientations(universe, center=False).run().results.orientations
        assert_allclose(result, expected, atol=ATOL)

    def test_attributes(self):
        universe = mda.Universe(PSF, DCD)
        reference = mda.Universe(PSF, CRD)
        ana = Orientations(universe, reference, select='name CA')
        assert ana.mobile_atoms == universe.select_atoms('name CA')
        assert ana.ref_atoms == reference.select_atoms('name CA')
        assert isinstance(ana.weights, np.ndarray)
        assert_equal(ana.weights, reference.select_atoms('name CA').masses)
        assert Orientations(universe, weights=None).weights is None

        # After run(), times holds the time stamps of the analyzed frames.
        ana.run(start=10, stop=50, step=3)
        expected_times = [ts.time for ts in universe.trajectory[10:50:3]]
        assert_allclose(ana.times, expected_times)

    def test_analyzes_selected_frames(self):
        universe = make_rotated_adk()
        coordinates = universe.trajectory.timeseries(order='fac')
        expected = scipy_orientations(
            coordinates[10:50:3], coordinates[0], universe.atoms.masses
        )
        ana = Orientations(universe).run(start=10, stop=50, step=3)
        assert_allclose(ana.results.orientations, expected, atol=ATOL)

    def test_does_not_modify_input(self):
        universe = make_rotated_adk()
        reference = make_rotated_adk()
        reference.trajectory[5]
        coordinates = universe.trajectory.timeseries(order='fac').copy()
        ref_coordinates = reference.trajectory.timeseries(order='fac').copy()

        Orientations(universe, reference, ref_frame=-1).run()
        assert_equal(universe.trajectory.timeseries(order='fac'), coordinates)
        assert_equal(reference.trajectory.timeseries(order='fac'), ref_coordinates)
        assert reference.trajectory.ts.frame == 5

    @pytest.mark.parametrize('backend', ['multiprocessing', 'dask'])
    def test_parallel_backends(self, backend):
        if backend == 'dask':
            pytest.importorskip('dask')
        universe = make_rotated_adk()
        reference = mda.Universe(PSF, DCD)
        coordinates = universe.trajectory.timeseries(order='fac')
        ref_coordinates = reference.trajectory.timeseries(order='fac')
        expected = scipy_orientations(
            coordinates[10:50:3], ref_coordinates[-1], universe.atoms.masses
        )
        ana = Orientations(universe, reference, ref_frame=-1).run(
            start=10, stop=50, step=3, backend=backend, n_workers=2
        )
        assert_allclose(ana.results.orientations, expected, atol=ATOL)


class TestLoadGmxRotmatOutput:
    def test_reads_gromacs_file(self):
        # Expected values copied from the file (columns time, xx, ..., zz).
        times, orientations = load_gmx_rotmat_output(Path(ROTMAT_XVG))
        assert orientations.shape == (1, 10, 3, 3)
        assert_equal(times, np.arange(0, 100, 10))
        assert_equal(orientations[0, 1], [
            [0.8276, -0.4399, 0.3487],
            [0.4928, 0.8668, -0.0760],
            [-0.2688, 0.2347, 0.9342],
        ])
        assert_equal(orientations[0, -1], [
            [0.7415, 0.6026, -0.2951],
            [-0.5284, 0.7955, 0.2967],
            [0.4135, -0.0640, 0.9082],
        ])

    def test_several_files(self):
        first_times, first = load_gmx_rotmat_output(ROTMAT_XVG)
        second_times, second = load_gmx_rotmat_output(ROTMAT_XVG2)
        times, orientations = load_gmx_rotmat_output(ROTMAT_XVG, ROTMAT_XVG2)
        assert orientations.shape == (2, 10, 3, 3)
        assert_equal(orientations, np.concatenate([first, second]))
        assert_equal(times, first_times)
        assert_equal(times, second_times)

    @pytest.mark.parametrize('file', [
        'rotmat_other_times.xvg', 'rotmat_fewer_frames.xvg'
    ])
    def test_different_times_raise(self, file):
        with pytest.raises(ValueError, match='Time stamps'):
            load_gmx_rotmat_output(ROTMAT_XVG, DATA / file)

    @pytest.mark.parametrize('start, stop, step', [
        (2, None, None), (None, 7, None), (None, None, 3), (1, 8, 2)
    ])
    def test_start_stop_step(self, start, stop, step):
        files = ROTMAT_XVG, ROTMAT_XVG2
        full_times, full = load_gmx_rotmat_output(*files)
        times, orientations = load_gmx_rotmat_output(
            *files, start=start, stop=stop, step=step
        )
        frames = slice(start, stop, step)
        assert_equal(orientations, full[:, frames])
        assert_equal(times, full_times[frames])


class TestCombinedObjects:
    @pytest.mark.parametrize('path, axis', [
        (ROTMAT_XVG, (1, 2, 3)), (ROTMAT_XVG2, (-2, 1, 1))
    ])
    def test_orientations_matches_gmx_rotmat(self, path, axis):
        universe = make_gmx_test_trajectory(axis)
        ana = Orientations(universe).run()
        times, orientations = load_gmx_rotmat_output(path)
        assert_allclose(ana.results.orientations, orientations[0], atol=GMX_ATOL)
        assert_allclose(ana.times, times)
