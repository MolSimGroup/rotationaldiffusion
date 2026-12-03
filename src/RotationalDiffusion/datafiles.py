r"""
Paths to data files shipped with the package, for tests and examples.

Use them like the data files of MDAnalysisTests::

    from RotationalDiffusion.datafiles import ROTMAT_XVG

Each constant holds the absolute path of the file in the installed package
(directory ``RotationalDiffusion/data``), determined at import.

The ``gmx rotmat`` output files were created from synthetic trajectories
built from the MDAnalysisTests files ``PSF`` and ``DCD`` (AdK opening,
non-rigid):

1. Take frames 0, 10, ..., 90 of ``DCD``, 10 ps apart.
2. Multiply the positions of frame :math:`k` from the right by the matrix
   of a rotation by :math:`k \cdot 35°` about an axis (positions are row
   vectors) and translate them by :math:`k \cdot (1, -1, 2)` Å.
3. Write the trajectory as TRR with MDAnalysis, in a cubic box of 20 nm.
4. Create a run input file ``adk.tpr`` with ``gmx grompp`` from frame 0
   (PDB) and a topology without interactions that only assigns the CHARMM
   masses of ``PSF`` to the atoms.
5. Run ``echo 0 | gmx rotmat -s adk.tpr -f traj.trr -o out.xvg``
   (GROMACS 2025.3), i.e. fit all atoms with mass weighting (the default)
   onto frame 0.

The function ``make_gmx_test_trajectory`` in
``tests/test_orientations.py`` rebuilds the trajectories for the tests.
"""
from importlib import resources

_data = resources.files('RotationalDiffusion') / 'data'

ROTMAT_XVG = (_data / 'adk_rotmat.xvg').as_posix()
"""``gmx rotmat`` output, 10 frames, rotation axis (1, 2, 3)."""

ROTMAT_XVG2 = (_data / 'adk_rotmat2.xvg').as_posix()
"""``gmx rotmat`` output, 10 frames, rotation axis (-2, 1, 1)."""
