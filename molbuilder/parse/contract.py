"""``contract_of`` — the electronic contract a run's own deck records.

The ONE interface behind the Results tab's contract recording: given a run's own deck --
its caller's, from the run door -- answer the electronic contract it states, in the
catalogue's own names (:func:`recorded_keys`) — the structure's provenance,
read by the Metadata pane, the vibration's `already_relaxed` check and the
electronic-state resolution (`web/molview.md` § 8.4a, plan F28).

Per engine, behind one door: the reader is the one the deck's catalogue row
names for ``contract`` (`runfiles.reader`), in its family's module --
SIESTA's ``.fdf`` read by `parse.engines.siesta_contract`, which says what it
reads.
A role that names no reader -- a PySCF ``.py`` deck -- answers ``None``.

The deck is the run's own, handed by its caller (`runs.declared(run).deck`,
`model/parse.md` § 5b), and this reads it and nothing else.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple


def contract_of(deck, *, source: str) -> Optional[Dict[str, Any]]:
    """The recorded-contract block of a run's own ``deck``, or ``None``:
    no deck, a deck that states nothing, or a deck whose role has no reader
    (its row names no ``contract`` -- a PySCF script).

    Shape (the ``info.calculation`` block):
    ``{"engine", "contract": {catalogue name -> value},
    "source", "source_sha256", "said"}`` — ``contract`` the fields the deck
    states, and its electronic state, which SIESTA's defaults answer where the
    deck is silent (`model/parse.md` § 5b); ``source`` the deck as the caller names
    it, so it names its run (`model/parse.md` § 5b: the run door, by its
    place in the projects tree), ``said`` the record in words
    (:func:`calculation_record_said`).
    """
    if deck is None:
        return None
    deck = Path(deck)
    # THE ROLE COMES FROM THE CATALOGUE, and so does its engine
    # (`project-layout.md` § 4.5): the reader is the one the role's row
    # names, never a suffix spelled here.
    from ..runfiles import engine_of_role, role_of
    role = role_of(deck.name) if deck.is_file() else None
    contract = _read_contract(role, deck) if role else None
    if not contract:
        return None
    # THE STATE AND THE SCF SETTINGS RIDE WITH A CONTRACT; THEY DO NOT MAKE
    # ONE.  An engine's defaults answer the state for every deck, so it is
    # always known -- and a deck that states no level of theory has nothing
    # to cite, whatever its state or its mixer.
    if not set(contract) - set(STATE_RECORD_KEYS) - set(SCF_RECORD_KEYS):
        return None
    from ..persist import sha256_of
    record = {
        "engine": engine_of_role(role),
        "contract": contract,
        "source": source,
        "source_sha256": sha256_of(deck),
    }
    record["said"] = calculation_record_said(record)
    return record


# --------------------------------------------------------------------- #
#  The records in words -- one composer each, their writer's             #
# --------------------------------------------------------------------- #

def _words(name: str):
    """THE ONE SPELLING OF A RECORD'S PARTS, from their owners -- an engine
    from the engine table, a force from the units door -- imported where
    this module runs: in molbuilder, or beside the job (`mb_vibration.pyz`)."""
    try:
        from .. import engine_table as _engines, units as _units
    except ImportError:                     # beside the job (mb_vibration.pyz)
        import engine_table as _engines  # type: ignore[no-redef]
        import units as _units  # type: ignore[no-redef]
    return {"engine": _engines.engine_words, "force": _units.force_words}[name]


def _folder_named_by(source) -> Optional[str]:
    """The folder a record's ``source`` names -- the one above the file it
    names, a run or a call of one (`model/parse.md` § 5b.1); ``None`` for a
    name with no folder."""
    if not isinstance(source, str) or "/" not in source:
        return None
    return source.rsplit("/", 1)[0]


#: A RELAXATION RECORD'S OWN WORDS FOR AN OUTPUT THAT SHOWS NO ENDING --
#: where the record states no run's state (a file no run of ours holds, a
#: record written beside a job) and its ``file_ending`` is *running*
#: (`model/parse.md` § 5b.1) -- joined to what it follows as a run's state
#: beside it is (`job.its_run_words`), its joiner with it.
OUTPUT_NO_ENDING = "; its output shows no ending"


def relaxation_record_words(rec: Mapping[str, Any]) -> str:
    """WHAT A RELAXATION RECORD SAYS OF ITS RUN, as the clause both its own
    words (:func:`relaxation_record_said`) and the vibration's check say it
    (`engines/vibration.md` § 2.2): *relaxed on SIESTA in P/…/03_fine/run-0
    to 0.0100 eV/Å in 45 geometry step(s)* -- the target said reached, or
    only aimed at by the record's own ``converged`` and, where its run had
    not finished, how it stood, in the one wording of a run's state said
    beside what it holds, its joiner with it (`job.its_run_words`) --
    *; its run: failed*, *; its run: running* -- or, where it states no
    run's state (a file no run of ours holds, a record written beside a
    job), an output showing no ending, by its ``file_ending``, in the
    record's own words, joined the same way (:data:`OUTPUT_NO_ENDING`,
    `model/parse.md` § 5b.1).  A record is read as it stands: an older one, whose ``run_state`` was
    its file's ending, is read so by its file's own row
    (`execution/job-contracts.md` § 6.1b) -- the pair's, the steps file's,
    the vibration result's."""
    engine = rec.get("engine")
    where = _folder_named_by(rec.get("source"))
    tol = rec.get("force_tolerance_ev_ang")
    reached = rec.get("converged") is not False
    target = ("" if tol is None else
              f" to {_words('force')(tol)}" if reached else
              f" against a target of {_words('force')(tol)}")
    run_state, file_ending = rec.get("run_state"), rec.get("file_ending")
    how = ""
    if run_state is not None:
        # HOW ITS RUN STOOD, where its result is not *complete* -- by the
        # completeness declared beside the states (`running-a-job.md`
        # § 4.2).  A record states its run's state only inside molbuilder
        # (one written beside a job states none), so its home is imported
        # here, never carried in a bundle.
        from .dirs.job import COMPLETE, completeness_of, its_run_words
        if completeness_of(run_state) != COMPLETE:
            how = its_run_words(run_state, None)
    elif file_ending == "running":
        how = OUTPUT_NO_ENDING
    return (f"relaxed on "
            f"{_words('engine')(engine) if engine else 'an engine the record does not name'}"
            + (f" in {where}" if where else "")
            + f"{target} in {rec.get('n_steps', '?')} geometry step(s)"
            + ("" if reached or tol is None else ", not reaching it" + how))


def relaxation_record_said(rec: Mapping[str, Any]) -> str:
    """A relaxation record in words, naming its run -- its ``said``
    (`model/parse.md` § 5b.1)."""
    words = relaxation_record_words(rec)
    return words[0].upper() + words[1:] + "."


def ending_unstated(rec) -> bool:
    """WHETHER A RELAXATION RECORD WAS WRITTEN BEFORE ITS RUN'S STATE WAS
    STATED (`model/parse.md` § 5b.1): ``run_state`` and no ``file_ending``
    -- its ``run_state`` its output file's own ending.  What
    :func:`ending_stated` and :func:`ending_unstated_row` both ask."""
    return (isinstance(rec, Mapping) and "run_state" in rec
            and "file_ending" not in rec)


def ending_stated(rec):
    """A RELAXATION RECORD IN TODAY'S SHAPE (`model/parse.md` § 5b.1): one
    written before its run's state was stated (:func:`ending_unstated`)
    with that ending as its ``file_ending``, the run's state not stated;
    any other record as it is.  What a writer carrying such a record into a
    file of today writes (`siesta_vibration`'s result writer, a `relax` call taken
    over from an older run's index: `execution/job-contracts.md` § 6.1b,
    *Writing stays strict*), as :func:`ending_unstated_row` reads one."""
    if not ending_unstated(rec):
        return rec
    out = {k: v for k, v in rec.items() if k != "run_state"}
    out["file_ending"] = rec["run_state"]
    return out


def ending_unstated_row(record, *, held: str):
    """THE ROW OF A RECORD WRITTEN BEFORE ITS RUN'S STATE WAS STATED
    (`execution/job-contracts.md` § 6.1b) -- the one `persist.KeyChange`
    a family holding such a record declares, ``record`` the record's key
    path in its family's form: a vibration result's relaxation record
    (``relaxation.record``), a steps file's ``/runs`` variables
    (``("groups", "runs", "variables")``), one record a file.  A record
    holding ``run_state`` and no ``file_ending`` is an older one -- its
    ``run_state`` was its output file's own ending, ``held`` in the
    family's words -- read as its ``file_ending``, the run's state not
    stated (`model/parse.md` § 5b.1), by :func:`ending_unstated`.  A pair's
    (``info.relaxation``) is
    the pair's own row (`sidecars.molstruct.FAMILY`): `parse/` imports that
    module at load, so it imports nothing of `parse/` there
    (`architecture.md` § 3a.3)."""
    try:                                    # inside molbuilder
        from ..persist import LEFT_OUT, KeyChange, key_places
    except ImportError:                     # beside a job, in a bundle
        from persist import (  # type: ignore[no-redef]
            LEFT_OUT, KeyChange, key_places)
    path = (record + ("run_state",) if isinstance(record, tuple)
            else f"{record}.run_state")

    def unstated(file) -> bool:
        return any(ending_unstated(holder)
                   for holder, _key, _where in key_places(file, path))

    def as_file_ending(value, file):
        # WHAT IT HELD, kept under its name now; its key taken out.
        for holder, key, _where in key_places(file, path):
            if holder[key] is value and ending_unstated(holder):
                holder["file_ending"] = value
        return LEFT_OUT

    return KeyChange(path=path, since=None, when=unstated, held=held,
                     read=as_file_ending,
                     read_words="read as its file_ending; the run's state "
                                "not stated")


def calculation_record_said(rec: Mapping[str, Any]) -> str:
    """A recorded contract in words, naming the deck it was read from --
    its ``said`` (`model/parse.md` § 5b)."""
    engine = rec.get("engine")
    return (f"The level of theory "
            f"{_words('engine')(engine) if engine else 'the engine'} ran with, as "
            f"{rec.get('source')} states it.")


@lru_cache(maxsize=None)
def recorded_keys() -> Tuple[str, ...]:
    """EVERY SETTING THE RECORDED CONTRACT CARRIES, by its CATALOGUE name --
    the record speaks the calculation's own vocabulary (`model/parse.md`
    § 5b; user, 2026-10-02: "i'd rather unify the names, rather than having
    a drift from contract"), so a reader takes a key as it stands.  What
    the catalogue's ``citation`` tag names (`engines/template.md` § 6.4, the
    one source of what a citation takes), in its order, and the electronic
    state's keys (:data:`STATE_RECORD_KEYS`), which a run always carries.
    Read when first asked: the catalogue is read inside molbuilder, never
    beside a job."""
    from .. import template as _T
    cited = tuple(item.name for item in
                  _T.select(_T.catalogue(), citation=True))
    return cited + tuple(k for k in STATE_RECORD_KEYS if k not in cited)


#: The electronic state's recorded keys -- compared RESOLVED, never raw
#: (:func:`contract_fields_of`).
STATE_RECORD_KEYS = ("net_charge", "spin_treatment", "unpaired_electrons")

#: The k-point mesh's recorded keys -- the run's counts and offset, carried
#: APART from the rest of the level of theory: a citation takes them through the mesh's own
#: rule (`transport/citation_defaults._apply_kgrid`, the transport axis laid
#: on), never verbatim; a comparison takes them as the grid the run about to
#: run writes (:func:`contract_fields_of`, ``axis_kind``).
K_MESH_RECORD_KEYS = ("kgrid", "kgrid_displacement")

#: HOW THE RUN'S SCF CONVERGED -- the mixer and the criteria, by their
#: catalogue names: what a transport citation starts each SCF stage from
#: (TD6, the user 2026-10-09: "go with way 1"; `engines/transport.md` § 3.1),
#: so a pair saved from a run carries them as its deck does.  Not a level of
#: theory: nothing compares them, and they make no record on their own.
SCF_RECORD_KEYS = ("mixing_weight", "pulay_history", "dm_tolerance",
                   "h_tolerance", "dm_energy_tolerance",
                   "scf_energy_converge")




def contract_fields_of(cfg, *, kind: str, state=None,
                       axis_kind=None) -> Dict[str, Any]:
    """The level of theory a config is ABOUT TO RUN, in the names the
    recorded contract uses -- the catalogue's (:func:`recorded_keys`), the
    other half of a deck's ``contract`` reader.  A consumer comparing a
    structure's ``info.calculation`` against the calculation it is being
    handed to compares this dict field by field.  Only fields the config
    class has appear; an engine with no recorded contract (PySCF today)
    answers ``{}``.

    **The electronic state comes from ``state``, RESOLVED** -- a blank charge
    or spin is the instruction "work it out", so the raw field would compare
    nothing where the run will carry a value (ES7: a vibration at a geometry
    relaxed for another state is warned).  Without a state they are left out.

    **The k-point grid is the one this run's deck writes**
    (:data:`K_MESH_RECORD_KEYS`, from `kmesh.mesh_for` on the structure's
    ``axis_kind`` and the calculation's ``kind``) -- the counts and offset a
    record keeps from its own deck, so the two compare like with like.
    Without the axes it is left out.
    """
    out: Dict[str, Any] = {}
    # THE LEVEL OF THEORY: every recorded setting but the three groups taken
    # apart -- the state (below, resolved), the k-point mesh (below, by its
    # rule) and the SCF settings, which are no level of theory.
    for key in recorded_keys():
        if key in (*STATE_RECORD_KEYS, *K_MESH_RECORD_KEYS,
                   *SCF_RECORD_KEYS):
            continue
        if getattr(cfg, key, None) is not None:
            out[key] = getattr(cfg, key)
    if axis_kind is not None and out:
        from ..kmesh import mesh_for
        mesh = mesh_for(cfg, axis_kind, kind=kind)
        if mesh is not None:
            out["kgrid"] = list(mesh.counts)
            out["kgrid_displacement"] = list(mesh.shifts)
    if state is not None and out:
        out["net_charge"] = state.net_charge.value
        out["spin_treatment"] = state.spin_treatment.value
        out["unpaired_electrons"] = state.unpaired_electrons.value
    return out


def _force_tolerance_of(targets: Optional[Dict[str, Any]]) -> Optional[float]:
    """The run's own ``max_force_tol_eV_per_A`` out of a parsed
    ``convergence_targets`` block, by the log's one rule
    (`trajectory_log.keys.targets_of`)."""
    try:
        from ..trajectory_log import keys as _K
    except ImportError:                     # beside the job
        import keys as _K  # type: ignore[no-redef]
    leaf = _K.targets_of(targets) or {}
    v = leaf.get(_K.MAX_FORCE_TOL)
    return float(v) if isinstance(v, (int, float)) else None


def relaxation_of(output, *, source: str, traj: Any = None,
                  engine: Optional[str] = None,
                  run_state: Optional[str] = None
                  ) -> Optional[Dict[str, Any]]:
    """The relaxation record -- what the run did to the geometry it left --
    read from ``output``, the run output a viewer has open, or ``None``
    (`model/parse.md` § 5b.1).

    Shape (the ``info.relaxation`` block)::

        {"engine", "source", "n_steps", "force_tolerance_ev_ang",
         "max_force_ev_ang", "max_force_free_ev_ang", "held_atom_keys",
         "converged", "run_state", "file_ending", "geometry_sha256",
         "said"}

    ``run_state`` is how its run stands, in the run door's words, as the
    caller asked it before the output was read (`runs.state_of`); ``None``
    -- a file no run of ours holds -- and the record states none.
    ``file_ending`` is what the output file itself says of its end (§ 2b),
    never read as the run's state.

    ``source`` is the file as the caller names it, so it names its run
    (`model/parse.md` § 5b.1): where molbuilder writes the record with the
    projects tree at hand -- the run door's view (`runs.Run.record_name`) --
    by its place in the tree, a point taken over by the point that computed
    it; where a run writes it beside the engine, from its calculation's
    folder; ``said`` the record in words (:func:`relaxation_record_said`).

    **The file is the caller's**: the one in front of the person -- the
    run door's choice for a folder (`runs.openable`, what the Results tab
    opens) or the file they pointed at -- so the record describes what
    they are looking at.  `parse/` sits below the run door and cannot ask
    it, so this reads the file it is handed and searches for nothing.
    ``traj`` is that file's parse when the caller
    holds one -- the viewer's load -- so it is parsed once, not twice.

    A run that relaxed nothing -- a force-constant run, a single point, a
    seed nothing wrote into -- echoes no force tolerance and has no
    record; an output that is missing, does not parse, or whose last
    reported forces are missing is ``None``, never a guess.  The forces
    are the last step that reported any, judged as the engines judge them:
    the largest absolute Cartesian COMPONENT, over every atom and over the
    atoms the run moved (the held set excluded), from that step's per-atom
    forces -- or the engine's own ``Max`` lines when the step carries no
    per-atom block, which on SIESTA are that same component.  ``converged``
    is the moved atoms' figure within the run's tolerance; when a run held
    nothing the two figures are one.  ``geometry_sha256`` is the LAST
    frame's :meth:`Structure.geometry_fingerprint` and ``held_atom_keys``
    the held atoms' :meth:`Structure.geometry_lines`, so a consumer can tell
    whether the coordinates in front of it are the ones this record is
    about, whatever order it lists them in.  ``engine`` is which ran: the
    caller's answer -- the run door's, `runs.engine_at`, for a view
    (`running-a-job.md` § 4.2) -- else, for a file read on its own, its
    folder's (`engine_of`); ``None`` where neither is known.
    """
    path = Path(output)
    if not path.is_file():
        return None
    from .errors import ParseError
    from .registry import detect
    try:
        if traj is None:
            traj = detect(path).parse(str(path))
    except (OSError, ValueError, ParseError):
        # AN OUTPUT THAT DOES NOT READ says no relaxation; a defect in a
        # reader is not caught.
        return None
    return relaxation_of_output(
        path, traj, source=source, engine=engine if engine is not None
        else engine_of(path.parent), run_state=run_state)


def held_atoms_of(struct, rec) -> Optional[List[int]]:
    """The atoms of ``struct``, as indices in its own order, that the
    relaxation record ``rec`` held -- its ``held_atom_keys`` matched to the
    structure's :meth:`~molbuilder.structure.Structure.geometry_lines`
    (§ 5b.1: a record names atoms by their lines, never by an index) -- or
    ``None`` when the record keeps no held set.  Whether the record is about
    these coordinates is the caller's question (``geometry_sha256``)."""
    keys = rec.get("held_atom_keys") if isinstance(rec, dict) else None
    if not isinstance(keys, list):
        return None
    then = set(keys)
    return [i for i, line in enumerate(struct.geometry_lines())
            if line in then]


def force_figures(frame, held) -> "tuple[Optional[float], Optional[float]]":
    """``(largest over every atom, largest over the atoms not in ``held``)`` of
    one step, each ``None`` where it states none -- ``held`` indexing the
    frame's own rows.

    THE ENGINES' OWN CONVENTION: the largest absolute Cartesian component per
    atom -- what SIESTA's `Max` line prints and `MD.MaxForceTol` tests, and the
    rule both read-backs judge by (`engines/vibration.md` § 2.2, V1.30).  A
    per-atom norm would call a run the engine converged "not converged" by up
    to √3.  A step with no whole per-atom block answers with the engine's own
    `Max` lines, which on SIESTA are that same component: a block the run was
    still writing has rows for some atoms, and the largest of those is no
    answer about all."""
    import numpy as np
    if frame.forces is None or len(frame.forces) != frame.structure.n_atoms:
        return (None if frame.max_force is None else float(frame.max_force),
                None if frame.max_force_constrained is None
                else float(frame.max_force_constrained))
    comp = np.abs(np.asarray(frame.forces, dtype=float)
                  .reshape(-1, 3)).max(axis=1)
    free = [i for i in range(len(comp)) if i not in set(held)]
    return (float(comp.max()) if comp.size else None,
            float(comp[free].max()) if free else None)


def relaxation_of_output(path, traj, *, source: str,
                         engine: Optional[str] = None,
                         run_state: Optional[str] = None
                         ) -> Optional[Dict[str, Any]]:
    """The relaxation record of ONE output already parsed -- ``traj``, the
    parse of ``path`` -- in :func:`relaxation_of`'s shape, or ``None`` for a
    run that relaxed nothing.  :func:`relaxation_of` asks it of the file a
    viewer has open; a SIESTA vibration's record step asks it of its
    `relax` call's own output (`engines/vibration-siesta-run.md` § 3), so the
    record is of that call and no other, whatever else the directory holds.
    ``source`` is ``path`` as the caller names it, ``run_state`` how its
    run stands, where the caller asked it (:func:`relaxation_of`): a record
    written beside a job states none."""
    frames = [fr for fr in getattr(traj, "frames", []) if fr.structure is not None]
    if not frames:
        return None
    info = getattr(traj, "runtime_info", None) or {}
    tol = _force_tolerance_of(info.get("convergence_targets"))
    if tol is None:
        return None
    held = sorted(int(i) for i in (info.get("frozen_atoms") or []))
    figures = [force_figures(fr, held) for fr in frames]
    max_all, max_free = next(
        (got for got in reversed(figures) if got != (None, None)),
        (None, None))
    if max_all is None and max_free is None:
        return None
    judged = max_free if max_free is not None else max_all
    last = frames[-1]
    lines = last.structure.geometry_lines()
    record = {
        "engine": (engine if engine and engine != "unknown" else None),
        "source": source,
        "n_steps": int(last.step_index if last.step_index is not None
                       else len(frames) - 1),
        "force_tolerance_ev_ang": tol,
        "max_force_ev_ang": max_all,
        "max_force_free_ev_ang": max_free,
        "held_atom_keys": sorted(lines[i] for i in held if i < len(lines)),
        "converged": bool(judged <= tol),
        # HOW ITS RUN STOOD, the run door's answer its caller asked, and
        # WHAT ITS FILE SAYS OF ITS END -- one piece of that evidence, never
        # read as it (`model/parse.md` § 5b.1, § 2b).
        **({"run_state": run_state} if run_state is not None else {}),
        "file_ending": str(getattr(traj, "run_state", "") or ""),
        "geometry_sha256": last.structure.geometry_fingerprint(),
    }
    record["said"] = relaxation_record_said(record)
    return record


def relaxation_judged_force(rec: Mapping[str, Any]) -> Optional[float]:
    """THE FORCE A RELAXATION RECORD IS JUDGED BY (`engines/vibration.md`
    § 2.2; `model/parse.md` § 5b.1): the largest on the atoms it moved
    (``max_force_free_ev_ang``) where the record says, else on every atom
    (``max_force_ev_ang``) -- the rule :func:`relaxation_of_output` judges
    ``converged`` by, asked of its record by the relaxation's outcome words and the
    settings gate alike.  Named for the record it reads: a force table at a
    vibration's geometry is judged by `spectra.results.judged_force`."""
    free = rec.get("max_force_free_ev_ang")
    return free if free is not None else rec.get("max_force_ev_ang")


def _read_contract(role: str, deck: Path) -> Optional[Dict[str, Any]]:
    """The settings ``deck`` states, by the reader its ``role``'s catalogue
    row names for ``contract`` -- what the file IS (`runfiles.WRITTEN`): a
    SIESTA deck's, its family's (`siesta_contract`).  A role with none -- a
    PySCF script -- records no contract."""
    from ..runfiles import reader
    read = reader(role, "contract")
    return read(deck) if read is not None else None


# --------------------------------------------------------------------- #
#  engine_of — WHICH ENGINE RAN HERE                                    #
# --------------------------------------------------------------------- #

#: The engines a run directory can answer -- THE CATALOGUE'S OWN LIST, since
#: an engine becomes known to the run-file layer by having a `WRITTEN` row
#: (`model/parse.md` § 5.5: adding an engine is two edits).
#:
#: ``"molwatch"`` is deliberately NOT here, and cannot be: it is the
#: ``source_format`` a ``.molwatch.log`` reports when its header did not name
#: an engine -- a FORMAT, and reading it as an engine is exactly the
#: substitution `running-a-job.md` § 4.2 forbids.  No `WRITTEN` row names it
#: as an engine either.
try:                                        # inside molbuilder
    from ..runfiles import engines as _engines, stdout_roles as _stdout_roles
except ImportError:                         # beside the job (mb_vibration.pyz)
    from runfiles import engines as _engines, stdout_roles as _stdout_roles  # type: ignore[no-redef]

_ENGINES = _engines()

# The stdout roles are `runfiles.stdout_roles(engine)`, a LIST and not one
# name: nothing says an engine writes exactly one.


def engine_of(directory) -> str:
    """Which engine ran in *directory* — ``"siesta"``, ``"pyscf"``, or
    ``"unknown"``.

    `running-a-job.md` § 4.2 owns the rule; this is the one
    implementation.  The engine is **declared at script-generation
    time**, because that is the only moment it is known for certain, and
    a run directory gets copied away from everything that knew.

    **TWO TIERS, not a precedence list.**

    *Declarations* -- the PROVENANCE ``engine`` key of any deck or
    wrapper (`job-contracts.md` § 3.2) and the ``.molwatch.log``
    ``# engine:`` header -- are weighed **together**.  One distinct
    answer among them is the answer.  Two is a run that contradicts
    itself, and that is ``"unknown"``: a directory that says two things
    cannot be made to say one by picking, and an answer that might be the
    other engine's is worth less than no answer.

    *The sniff* -- what files are present -- is consulted **only when
    nothing declared**, for a directory molbuilder did not write.  It
    never contradicts a declaration, because it is evidence of a
    different kind: files outlive the run that wrote them, so a stale
    ``.fdf`` beside a freshly re-prepared PySCF deck is not a second
    opinion, it is litter.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return "unknown"

    # EVERY DECLARATION IS WEIGHED TOGETHER; the sniff is consulted only
    # when there is none.  See the two tiers in the docstring above.
    declared = _declared_in_provenance(directory) | _declared_in_molwatch(directory)
    if len(declared) == 1:
        return declared.pop()
    if len(declared) > 1:
        return "unknown"            # the run contradicts itself -- say so
    sniffed = _from_cluster(directory)
    return sniffed.pop() if len(sniffed) == 1 else "unknown"


def _declared_in_provenance(directory: Path) -> set:
    """Step 1 — every PROVENANCE block in the directory, asked its engine.

    The wrapper is asked as well as the deck: every prepared run carries
    both, and each states its engine (`script_emit.render_deck` writes the
    deck's, transport decks included).
    """
    from ..deck_record import read_provenance_block
    # THE ROLES COME FROM THE CATALOGUE: what every prepared run carries
    # (`runfiles.prepared_roles`), so the search is the catalogue's.
    from ..runfiles import find_by_role, prepared_roles
    out = set()
    for role in prepared_roles():
        for f in find_by_role(directory, role):
            try:
                block = read_provenance_block(
                    f.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                continue
            name = str((block or {}).get("engine", "")).strip().lower()
            if name in _ENGINES:
                out.add(name)
    return out


def _declared_in_molwatch(directory: Path) -> set:
    """Step 2 — the ``# engine:`` header of every molwatch log.

    Both generators write this at file-emission time, before the engine
    starts, so it answers for a run that has not produced a result yet.
    Only the header is read: the frames are irrelevant to the question
    and a growing log can be large.
    """
    from .engines.molwatch_grammar import ENGINE as _ENGINE_RE
    out = set()
    from ..runfiles import ROLE_MOLWATCH, find_by_role
    for f in find_by_role(directory, ROLE_MOLWATCH):
        try:
            with open(f, "r", encoding="utf-8", errors="replace") as fh:
                for _ in range(40):
                    line = fh.readline()
                    if not line:
                        break
                    m = _ENGINE_RE.match(line)
                    if m:
                        name = m.group(1).strip().lower()
                        if name in _ENGINES:
                            out.add(name)
                        break
        except OSError:
            continue
    return out


def _from_cluster(directory: Path) -> set:
    """The sniff — what files are here, for a directory molbuilder did
    not write.

    **The vocabulary is the engine's own, as data.**  `job-contracts.md`
    § 4.2a settled that each engine ships ONE ``<engine>/warm-files.toml``
    and *"every consumer derives from it"*.

    ``warmfiles.warm_list`` is the door -- asked with no folder, since a
    folder molbuilder did not write has no calculation's list: the
    engine's own file, every section, *"a HINT about a directory, safe to
    over-include"* -- which is exactly this question.

    The run's outputs are not warm files and are asked of the catalogue
    (`runfiles.stdout_roles`).  A deck is no signal at all: a deck beside
    nothing that ran says nothing of a run, and "there is a python file
    here" says nothing about the engine -- a person's own script.
    """
    from ..warmfiles import WarmFilesError, warm_list
    from ..runfiles import find_by_role
    names = [f.name for f in directory.iterdir() if f.is_file()]
    out = set()
    # WHAT RAN votes, never a deck (`running-a-job.md` § 4.2): a run's
    # outputs, by the catalogue's roles, and its warm files, by the engine's
    # names (in no `runfiles.WRITTEN` row).  A deck alone says nothing of a
    # run -- a folder holding only a hand-made deck answers "unknown".
    for engine in _ENGINES:
        if any(find_by_role(directory, r) for r in _stdout_roles(engine)):
            out.add(engine)
        try:
            suffixes = warm_list(engine).suffixes
        except (WarmFilesError, OSError):
            continue                    # a broken rules file is not an engine vote
        if any(n.endswith(s) for n in names for s in suffixes):
            out.add(engine)
    return out


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.runfiles",
                "molbuilder.persist",
                "molbuilder.trajectory_log.keys",
                "molbuilder.engine_table",
                "molbuilder.units")
