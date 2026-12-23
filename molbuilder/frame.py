"""Frame -- one step of a parse's run reading.

`Structure` (in molbuilder/structure.py) carries one geometric
configuration: elements, positions, and PDB metadata.  It's the
*build-side* type.

`Frame` is the *parse-side* type.  It wraps a Structure and adds the
per-step physics that comes out of a calculation: total energy, atomic
forces, the geom-opt / MD step index, and the per-cycle SCF history
for that step.  The whole reading -- the frames, and what no single frame
holds -- is the parser's one result, `parse.types.TrajectoryResult`
(`model/parse.md` § 2).

TRAVELS beside a SIESTA vibration, in ``mb_vibration.pyz``
(``runwrap.members``): its record step builds its `relax` call's reading
by the parser's own conversion (``parse.engines.siesta_frames``).  So it
imports only the standard library, numpy and :mod:`molbuilder.structure`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

# TWO WAYS, because this module travels beside the job in a bundle.
try:                                        # inside molbuilder
    from .structure import Structure
except ImportError:                         # beside a job, in a bundle
    from structure import Structure  # type: ignore[no-redef]


@dataclass
class Frame:
    """One geom-opt / MD step's geometry + physics.

    Field-by-field:
      structure    -- the geometry of this step (elements + positions
                      + PDB metadata).  Built by the parser from the
                      raw atom rows in the trajectory.
      step_index   -- 0-based step number.  Step 0 is conventionally
                      the initial-state preview emitted by molbuilder
                      before the engine runs.
      energy       -- total electronic energy in eV, or None if the
                      engine hasn't reported one yet for this step.
      forces       -- per-atom force array, shape (N, 3), eV/A;
                      None when the parser couldn't extract forces
                      (e.g. geomeTRIC trajectories carry no forces)
                      or the engine computed none (a TranSIESTA
                      device: `model/parse.md` § 5d.5).
      max_force    -- the largest force in eV/A over ALL atoms (the
                      held ones included), as the engine states it --
                      SIESTA's ``Max``, its largest Cartesian
                      component (`write_subs.F`, analyze_force); a
                      PySCF run's largest per-atom magnitude -- or
                      None.
      max_force_constrained
                   -- the same over the FREE atoms, those the run does not hold: SIESTA's
                      ``Max ... constrained``, stated after every
                      step, the value it compares against
                      ``MD.MaxForceTol`` (equal to ``max_force`` when
                      nothing is held); a PySCF run's when it holds
                      atoms.  None when the parser couldn't extract
                      it.
      lattice      -- (3, 3) Ang lattice vectors *for this frame*, or
                      None.  Today every parser sets None here and
                      puts the (constant) cell on the reading's lattice
                      (`parse.types.TrajectoryResult.lattice`)
                      instead; per-frame lattice is reserved for
                      variable-cell MD that no current parser
                      produces.
      scf_history  -- list of per-cycle dicts with at least the keys
                      `cycle`, `energy`, `delta_E`.  Engine-specific
                      residual keys: PySCF / molwatch_log use
                      `gnorm` / `ddm`; SIESTA uses `dHmax` / `dDmax`,
                      names each cycle's `phase` (`periodic`, or a
                      TranSIESTA device's `negf`), and gives an
                      iteration the `ts-Vha:` it printed (`vha_ev`) and,
                      in the NEGF loop, its `charges` / `dq`
                      (`model/parse.md` § 5d.5).
                      Consumers must not assume a fixed key set.
                      None when the parser couldn't find SCF data
                      (e.g. PySCF .log absent).
                      A cycle may also carry a TIME, and it obeys the
                      same two-clock rule as the frame's own (§ 2a of
                      parse.md): `wall_clock_s` from molwatch (the
                      emitter's epoch); a SIESTA cycle carries none.
                      The residual keys stay engine-specific by design;
                      time is not engine-specific physics.
      wall_clock_s -- Absolute Unix epoch seconds when the engine
                      wrote this step.  Answers "at what time?", and
                      is the ONLY field a consumer may render as a
                      date (parse.md § 2a, P-T1).  Only a parser that
                      read a real clock reading out of the file may
                      fill it: the molwatch emitter stamps its own
                      ``time.time()``, so .molwatch.log has one.  A
                      SIESTA .out states the time of day only at its
                      two ends, zoneless, and no step carries one, so
                      it stays None -- that is an ANSWER ("this engine
                      cannot say"), not missing data, and it is what
                      lets the watch UI fall back to the file's mtime
                      deliberately instead of formatting a duration as
                      a date.  Never derived from ``elapsed_s``: the
                      file does not contain the missing addend.
      elapsed_s    -- Seconds since the run began.  Answers "how far
                      in?", and is the ONLY field a consumer may
                      render as a duration.  No parser fills it from a
                      file: ``trajectory_payload``
                      derives it from the epoch series -- one
                      derivation, one home (P-T3).  Both stay None for
                      formats that surface no time at all: a SIESTA
                      .out (its ``timer:`` lines time its routines, and
                      no step carries a clock -- P-T2), geomeTRIC's
                      _geom_optim.xyz.
      charges      -- Each partition's charge per atom the step printed, in
                      the file's order (``{"hirshfeld": [...], "voronoi":
                      [...]}``); None where it printed none.
      stress_voigt_kbar -- The step's stress as printed,
                      ``Voigt[x,y,z,yz,xz,xy]`` in kbar; None where none.
      in_progress  -- True for the step still being computed: the output
                      ends inside it -- a geometry, with or without SCF
                      rows, no step end -- the run still going; or the
                      reader's stand-in
                      for an SCF with no geometry yet.  Its energy is its
                      last SCF row's, no result of the step's: a viewer
                      lists it and keeps it out of the plots
                      (`web/results.md` § 4).
      cut_short    -- True when the output ends inside this step for good: a
                      geometry and SCF rows, no step end, the run no longer
                      going.  Its energy is its last SCF row's, a number the
                      file holds and no result of the step's.
      preview      -- True for the input geometry a progress log opens with,
                      before the run computes anything (prep's seed; a PySCF
                      deck's step 0): no energy, no forces, no step of the
                      run's.  A SIESTA run never writes more than this into
                      its log (`runfiles.result_roles`).
    """
    structure:    Structure
    step_index:   int
    energy:       Optional[float]                 = None
    forces:       Optional[np.ndarray]            = None
    max_force:    Optional[float]                 = None
    max_force_constrained: Optional[float]        = None
    charges:      Optional[Dict[str, List[float]]] = None
    stress_voigt_kbar: Optional[List[float]]      = None
    lattice:      Optional[np.ndarray]            = None
    scf_history:  Optional[List[Dict[str, Any]]] = None
    wall_clock_s: Optional[float]                 = None
    elapsed_s:    Optional[float]                 = None
    in_progress:  bool                            = False
    cut_short:    bool                            = False
    preview:      bool                            = False

    def __post_init__(self) -> None:
        # Be tolerant about input -- parsers may pass plain lists for
        # forces / lattice; coerce to np.ndarray here so downstream
        # code can rely on .shape and .tolist().
        if self.forces is not None and not isinstance(self.forces, np.ndarray):
            self.forces = np.asarray(self.forces, dtype=float).reshape(-1, 3)
        if self.lattice is not None and not isinstance(self.lattice, np.ndarray):
            self.lattice = np.asarray(self.lattice, dtype=float).reshape(3, 3)


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.structure",)
