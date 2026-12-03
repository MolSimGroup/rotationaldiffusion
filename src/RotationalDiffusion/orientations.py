r"""
Track the orientation of a group of atoms along an MD trajectory.

The orientations are rotation matrices, the input required by
:func:`~RotationalDiffusion.correlations.correlate`. They can be obtained
in two ways, which give the same result:

- :class:`Orientations` computes them directly from the trajectory with
  MDAnalysis (recommended).
- :func:`load_gmx_rotmat_output` loads the output of the GROMACS command
  `gmx rotmat <https://manual.gromacs.org/current/onlinehelp/
  gmx-rotmat.html>`_.
"""
import numpy as np
from MDAnalysis.analysis import align, rms
from MDAnalysis.analysis.base import AnalysisBase
from MDAnalysis.analysis.results import ResultsGroup
from MDAnalysis.lib import util


class Orientations(AnalysisBase):
    r"""
    Compute the orientation of a group of atoms along an MD trajectory.

    The orientation is the rotation matrix :math:`R` that optimally
    superimposes the atom positions :math:`\mathbf{x}_i(t)` onto fixed
    reference positions :math:`\mathbf{x}_i^\mathrm{ref}` after both have
    been centered, so

    .. math::

        \mathbf{x}_i^\mathrm{ref} \approx R(t) \, \mathbf{x}_i(t)
          \quad \text{for all atoms } i,

    where the positions are column vectors. "Optimally" means that the
    rotation minimizes the (weighted) RMSD between both sets of positions.

    The rotation matrices are stored in the ``results.orientations``
    attribute and are available after running the analysis with the
    :meth:`run` method.

    The group of atoms can be arbitrary, but it will usually constitute one
    of the following:

    - a molecule,
    - a subset of a molecule's atoms, for example, the backbone of a
      protein, to speed up the calculation, or
    - several molecules that reorient together, for example, a
      protein-ligand complex.

    Parameters
    ----------
    mobile : AtomGroup or Universe
        Provides the trajectory to be analyzed.
    reference : AtomGroup or Universe, optional
        Provides the reference conformation. Defaults to ``mobile``.
    ref_frame : int, default: 0
        Index of the trajectory frame of ``reference`` that contains the
        reference conformation.
    select : str or tuple or dict, default: "all"
        Select the atoms for analysis using `MDAnalysis selection syntax
        <https://userguide.mdanalysis.org/stable/selections.html>`_. By
        default, the same selection is applied to both ``mobile`` and
        ``reference``. To provide separate selections, use either a tuple
        ``(sel_mobile, sel_ref)`` or a dictionary ``{'mobile': sel_mobile,
        'reference': sel_ref}``.
    weights : "mass", None, or array_like, default: "mass"
        Weights used for centering and fitting. "mass" uses the masses of
        the selected reference atoms. :any:`None` uses equal weights.
        :any:`array_like` must provide one weight for each selected atom.
    center : bool, default: :any:`True`
        Center the selected atoms prior to fitting. Applies to both the
        selected atoms in ``mobile`` and in the reference conformation.
        Uses ``weights``. Only deactivate if the atoms are already
        centered.
    match_atoms : bool, default: True
        How to check the one-to-one correspondence between atoms selected
        from ``mobile`` and ``reference``.

        :any:`True`
            Require that the masses of corresponding atoms are within
            ``tol_mass`` of each other. If the number of atoms in the
            selections differs (no one-to-one correspondence), see
            ``strict``.
        :any:`False`
            Require that both selections contain the same number of atoms.
    tol_mass : float, default: 0.1
        Absolute tolerance in mass for matching atoms. Only used if
        ``match_atoms`` is :any:`True`.
    strict : bool, default: True
        Only used if ``match_atoms`` is :any:`True` and the number of
        atoms selected from ``mobile`` and ``reference`` differs.

        :any:`True`
            Require that both selections contain the same number of atoms.
        :any:`False`
            Drop corresponding residues whose numbers of atoms differ (thus
            establishing a one-to-one correspondence of atoms), compare the
            remaining atoms by mass.
    verbose : bool, default: False
        Show detailed progress if set to :any:`True`.
    **kwargs
        Passed to :class:`~MDAnalysis.analysis.base.AnalysisBase`. Unknown
        keywords are silently ignored.

    Attributes
    ----------
    mobile_atoms, ref_atoms : AtomGroup
        Atoms selected for the analysis.
    weights : ndarray or None
        Weights used for centering and fitting. Either an
        :class:`~numpy.ndarray` of shape ``(n_atoms,)`` or :any:`None`,
        the latter indicates equal weights.
    times : (n_frames,) ndarray
        Time stamps of the analyzed frames in picoseconds. Available after
        :meth:`run`. See Warnings.
    results.orientations : (n_frames, 3, 3) ndarray
        Rotation matrices. Available after :meth:`run`.

    Raises
    ------
    ValueError
        If ``ref_frame`` is not a valid frame index of
        ``reference.universe.trajectory``.
    ~MDAnalysis.exceptions.SelectionError
        If ``select`` is invalid, or if the selected atoms in ``mobile``
        and ``reference`` cannot be paired; see ``match_atoms`` and
        ``strict``.

    Warnings
    --------
    - Molecules broken across periodic boundaries will silently yield wrong
      results.
    - If the trajectory contains no time information (e.g., PDB or XYZ
      files) and if no ``dt`` argument was passed explicitly to the
      :class:`~MDAnalysis.core.universe.Universe` constructor, MDAnalysis
      assumes 1 ps between frames and only warns during :meth:`run`.
      ``times`` is wrong if the 1 ps assumption is wrong.

    See Also
    --------
    load_gmx_rotmat_output :
        Load equivalent rotation matrices pre-computed with GROMACS.
    RotationalDiffusion.correlations.correlate :
        Compute rotational correlation functions from the orientations.

    Notes
    -----
    This class is built on MDAnalysis.\ :footcite:p:`Michaud-Agrawal2011,
    Gowers2016` Its interface follows the
    :class:`~MDAnalysis.analysis.rms.RMSD` and
    :class:`~MDAnalysis.analysis.align.AlignTraj` classes from MDAnalysis.
    The rotation matrices are computed under the hood with Theobald's QCP
    method\ :footcite:p:`Theobald2005,Liu2010` via
    :func:`MDAnalysis.analysis.align.rotation_matrix`.

    References
    ----------
    .. footbibliography::

    Examples
    --------
    >>> import MDAnalysis as mda
    >>> import RotationalDiffusion as rd
    >>> from MDAnalysisTests.datafiles import PSF, DCD
    >>> u = mda.Universe(PSF, DCD)
    >>> ana = rd.Orientations(u, select='backbone').run()
    >>> ana.results.orientations.shape
    (98, 3, 3)
    """

    _analysis_algorithm_is_parallelizable = True

    @classmethod
    def get_supported_backends(cls):
        return ('serial', 'multiprocessing', 'dask')

    def __init__(
            self,
            mobile,
            reference=None,
            ref_frame=0,
            select='all',  # TODO: implement analyzing multiple selections at once
            weights='mass',
            center=True,
            match_atoms=True,
            tol_mass=0.1,
            strict=True,
            **kwargs,
        ):
        super().__init__(mobile.universe.trajectory, **kwargs)
        reference = reference if reference is not None else mobile

        select = rms.process_selection(select)
        self.mobile_atoms = mobile.select_atoms(*select['mobile'])
        self.ref_atoms = reference.select_atoms(*select['reference'])
        self.mobile_atoms, self.ref_atoms = align.get_matching_atoms(
            self.mobile_atoms, self.ref_atoms, tol_mass=tol_mass,
            strict=strict, match_atoms=match_atoms
        )

        self.weights = util.get_weights(self.ref_atoms, weights)
        self.weights = np.asarray(self.weights) if self.weights is not None else None
        self._center = center
        self._ref_frame = ref_frame

        num_ref_frames = self.ref_atoms.universe.trajectory.n_frames
        if not -num_ref_frames <= self._ref_frame < num_ref_frames:
            raise ValueError(
                f"Selected ref_frame {self._ref_frame}, but reference has "
                f"only {num_ref_frames} frames."
            )

    def _prepare(self):
        # Get reference coordinates.
        trajectory = self.ref_atoms.universe.trajectory
        current_frame = trajectory.ts.frame

        try:
            trajectory[self._ref_frame]
            self._ref_coordinates = self.ref_atoms.positions

            # Center the reference.
            if self._center:
                self._ref_coordinates -= self.ref_atoms.center(self.weights)
        finally:
            # Move trajectory back.
            trajectory[current_frame]

        # Initialize results array.
        self.results.orientations = np.zeros((self.n_frames, 3, 3))

    def _single_frame(self):
        mobile_coordinates = self.mobile_atoms.positions

        # Remove translation.
        if self._center:
            mobile_coordinates -= self.mobile_atoms.center(self.weights)

        # Compute best-fit rotation matrix.
        orientation, _ = align.rotation_matrix(
            mobile_coordinates,
            self._ref_coordinates,
            self.weights
        )
        self.results.orientations[self._frame_index] = orientation

    def _get_aggregator(self):
        return ResultsGroup(lookup={
            'orientations': ResultsGroup.ndarray_vstack,
        })


def load_gmx_rotmat_output(*files, start=None, stop=None, step=None):
    """
    Load rotation matrices computed with ``gmx rotmat`` from disk.

    Read the output XVG files produced by `gmx rotmat
    <https://manual.gromacs.org/current/onlinehelp/gmx-rotmat.html>`_. The
    obtained rotation matrices are identical to the ones obtained with
    :class:`Orientations`, provided that the same atoms, reference
    conformation, and weights have been used.

    Several output XVG files can be read at once by providing each path as
    a separate argument, for example, one file per replicate simulation or
    one file per copy of the same molecule in one simulation. All files
    must have identical time stamps (first column) after slicing; they are
    returned only once.

    Parameters
    ----------
    *files : str or pathlib.Path
        Paths to ``.xvg`` files written by ``gmx rotmat``. All files must
        provide the same number of frames with identical time stamps after
        slicing with ``[start:stop:step]``.
    start, stop, step : int, optional
        Return only the frames ``[start:stop:step]`` of each file using
        Python slicing. By default, all frames are loaded.

    Returns
    -------
    times : (n_frames,) ndarray
        Time stamps of the loaded frames in picoseconds.
    orientations : (n_files, n_frames, 3, 3) ndarray
        Rotation matrices.

    Raises
    ------
    ValueError
        If the files differ in their number of frames or in their time
        stamps after slicing with ``[start:stop:step]``.

    See Also
    --------
    Orientations : Compute orientations directly from the trajectories.

    Notes
    -----
    Forward compatibility with future GROMACS versions cannot be
    guaranteed. Thus, it is recommended to use :class:`Orientations`
    instead of `gmx rotmat
    <https://manual.gromacs.org/current/onlinehelp/gmx-rotmat.html>`_.

    Examples
    --------
    >>> import RotationalDiffusion as rd
    >>> from RotationalDiffusion.datafiles import ROTMAT_XVG, ROTMAT_XVG2
    >>> times, orientations = rd.load_gmx_rotmat_output(
    ...     ROTMAT_XVG, ROTMAT_XVG2
    ... )
    >>> times.shape
    (10,)
    >>> orientations.shape
    (2, 10, 3, 3)

    The rotation matrix of the second frame of the first file:

    >>> orientations[0, 1]
    array([[ 0.8276, -0.4399,  0.3487],
           [ 0.4928,  0.8668, -0.076 ],
           [-0.2688,  0.2347,  0.9342]])

    Load only every second frame:

    >>> times, orientations = rd.load_gmx_rotmat_output(ROTMAT_XVG, step=2)
    >>> times
    array([ 0., 20., 40., 60., 80.])
    """
    times, orientations = None, []
    for file in files:
        data = np.loadtxt(file, comments=['#', '@'])[start:stop:step]
        if times is None:
            times = data[:, 0]
        elif not np.array_equal(data[:, 0], times):
            raise ValueError(
                f"Time stamps in {file} differ from those in {files[0]}."
            )
        orientations.append(data[:, 1:].reshape(-1, 3, 3))
    return times, np.array(orientations)
