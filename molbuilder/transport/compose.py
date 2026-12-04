"""Prep COMPOSES the transport calculation from its one citation.

`engines/transport.md` § 3.1 and § 6.2: resolve the junction citation on
the machine where prep runs (strict composition, a missing
or unconcluded relaxation is a refusal naming what to run first, never a
trigger to run it); read the junction it holds — a cited run's folder
through the run door, as the Results tab reads a run (`runs.run_of`,
`runs.openable`, and the one read of a run's geometry, `runs.steps_of`, in
the user order), or a cited pair through the codec, in the user order; sort it for
TranSIESTA (`sort.sort_by`); apply the lead gate;
extract the two electrode models from the sorted blocks (the wizard's
move, § 3); and record the provenance — the citation, its kind, and the
content hashes of the files it was composed from, a cited run's **own
deck** among them (the fdf that actually ran is the truth about a result;
user ruling 2026-08-28).

Pure composition: everything here reads the tree and returns objects;
the caller (prep, `gather.composed_for_prep`) owns what lands on
disk where.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Dict, List, Optional, Tuple

import numpy as np

from ..identity import JOBSET_PROG, TASK, as_typed, words_for
from ..cell import entering
from ..frameset import FEWEST_FRAMES
from ..parse.fdf import read_deck
from ..persist import FileRefused, sha256_of
from ..structure import (ACROSS_TRANSPORT, AXIS_KIND_PERIODIC,
                         AXIS_KIND_TRANSPORT, SAME_PLACE_ANG,
                         Structure, farthest_apart, frame_words)
from ..kind_table import atom_order
from .sort import REGION_LEFT_ELECTRODE, REGION_RIGHT_ELECTRODE, sort_by
from .wizard import ElectrodeModel, extract_electrode_model

if TYPE_CHECKING:                                    # pragma: no cover
    from ..runs import Run


class ComposeError(Exception):
    """A citation the composition cannot honour — the message names
    exactly what to run (or fix) first, ready to surface verbatim.  A file
    it reads that does not read is its own kind,
    :class:`ComposeFileUnreadable`."""


class ComposeFileUnreadable(ComposeError, FileRefused):
    """A FILE THE COMPOSITION READS THAT DOES NOT READ -- the composed
    junction beside ``task.json``, a cited pair, a cited run's own records
    (its folder's record or its description, its launch record, its deck's
    block, its steps) -- in its reader's words: a file its reader cannot
    read, carrying the mark the two edges say (`persist.FileRefused`,
    `execution/job-contracts.md` § 6.1).  A citation the composition cannot
    honour -- a run not finished, a geometry that relaxed nothing, labels
    that make no lead -- carries none.  ``fact`` is what is wrong with the
    file alone, without a way on: a door that answers the composed junction
    by the calculation's state says its own way on beside it (`jobset
    migrate`)."""

    def __init__(self, message: str, *, fact: Optional[str] = None):
        super().__init__(message)
        self.fact = fact if fact is not None else message


class JunctionOfAnotherVersion(ComposeFileUnreadable):
    """THE COMPOSED JUNCTION'S SIDECAR OF A VERSION THIS MOLBUILDER DOES NOT
    READ (:func:`recorded_junction`), in the calculation's words: one
    composed before the one version read -- no usable record, composed
    again at the next prep while none of its stages is launched -- or one a
    later molbuilder wrote (``later``), refused wherever it is read, never
    composed again over it (`execution/job-contracts.md` § 6.1, the family
    table's composed junction)."""

    def __init__(self, message: str, *, later: bool, fact: str):
        # ``fact``: the version's alone (`structure_pair.
        # MolstructVersionError.fact`).
        super().__init__(message, fact=fact)
        self.later = later


#: The composed record's on-disk names, beside the transport
#: calculation's ``task.json`` (§ 4.1: the cited structure is COPIED in
#: with provenance, and the folder then travels like any other).
#: The catalogue's names (`runfiles.WRITTEN`, `job-contracts.md` § 2.2).
from ..runfiles import JUNCTION_FILE as JUNCTION_GEOMETRY  # noqa: E402 -- the SORTED junction (codec pair)
from ..runfiles import JUNCTION_CITED_FILE as JUNCTION_DECK  # noqa: E402 -- the attempt's own deck, verbatim
from ..runfiles import SLOT_PROVENANCE_FILE as PROVENANCE_FILE  # noqa: E402

#: The composition record's schema (`execution/job-contracts.md` § 6.1),
#: stamped by its one writer (:func:`write_compose_record`) and the one its
#: reader reads (:func:`read_provenance`): the junction's sidecar carries its
#: order record, and no file of it lies beside (`model/overview.md` § 2.2a,
#: I7).
PROVENANCE_SCHEMA = "molbuilder/slot-provenance@2"
#: AN OLDER TRANSPORT CALCULATION'S WAY ON (`job-contracts.md` § 6.1, the
#: composition record's and the composed junction's rows): it is described
#: anew -- the way both older records are told.
_DESCRIBED_ANEW = ("describe a new transport calculation of the same "
                   "junction and run it")
_OLDER_PROVENANCE_WAY = ("a transport calculation composed before 2.10.0: "
                         + _DESCRIBED_ANEW)


def record_files(kind: str) -> Tuple[str, ...]:
    """WHAT THE TRAVELLED RECORD CONSISTS OF for a citation of ``kind`` —
    one answer, read by the write and by the load, so they cannot disagree
    about whether a copy is complete: the sorted geometry and its label file
    (every frame, its order record, and a cited pair's ``info.calculation``),
    the provenance, and a cited run's deck (the electronic contract IS the
    file).

    Each name is the catalogue's (`runfiles`, A11).
    """
    from ..runfiles import JUNCTION_SIDECAR_FILE
    if kind not in CITATION_KINDS:
        raise ValueError(f"record_files: a citation is one of "
                         f"{', '.join(CITATION_KINDS)}, not {kind!r}")
    return ((JUNCTION_GEOMETRY, JUNCTION_SIDECAR_FILE, PROVENANCE_FILE)
            + ((JUNCTION_DECK,) if kind == CitedRun.kind else ()))


def _unusable_cell(struct) -> Optional[str]:
    """Why this structure's cell cannot carry a junction — or ``None``.

    ONE QUESTION, BOTH KINDS.  ``Structure`` reads a zero-volume lattice
    without refusing it (`model/structure-periodicity.md` § 8.2, *"reading
    does not judge"*), so a pair's
    sidecar whose ``cell`` is a row of zeros loads and passes an ``is None``
    guard.

    What this guard is worth is WHERE and IN WHOSE WORDS the refusal
    lands: at the citation door, naming the cited pair -- rather than
    surviving to the deck writer to be described as a problem with a box,
    several steps from the file that holds it.

    A junction needs a real box (`science/junction-cell.md`): the transverse
    vectors set the k-mesh and the image separation, and the transport vector
    is the device length.  None of those exist in a degenerate cell.
    """
    if struct.cell is None:
        return "states no cell"
    c = np.asarray(struct.cell, dtype=float)
    if c.shape != (3, 3) or not np.all(np.isfinite(c)):
        return "states a cell that is not three finite vectors"
    # WHETHER IT HAS VOLUME is the cell's verdict (`cell.ResolvedCell`);
    # these words are the citation's, naming what it cites.
    from ..cell import resolve
    if not resolve(struct).has_volume:
        return ("states a cell with no volume (its vectors are not "
                "linearly independent)")
    return None


@dataclass(frozen=True)
class ComposedJunction:
    """Everything the transport stages render from."""
    #: the relaxed, LABELED junction in TranSIESTA's order, carrying its
    #: order record (`model/overview.md` § 2.2a)
    junction: Structure
    #: the same structure before the sort (relaxed positions, source
    #: order).  ``None`` on a record loaded back from the travelled
    #: copy: the original order lives in the citation and the sorted
    #: junction's own order record, and no stage renders from it.
    relaxed: Optional[Structure]
    electrode_left: ElectrodeModel
    electrode_right: ElectrodeModel
    #: a cited run's deck TEXT, verbatim — the fdf that actually ran is the
    #: truth about a result, so the copy that travels is the file itself,
    #: re-parseable anywhere (user ruling 2026-08-28).  ``None`` for a cited
    #: pair, whose record of the run is its ``info.calculation``, carried by
    #: the junction's own sidecar.
    deck_text: Optional[str]
    #: the citation's kind · its path · content hashes · how a cited run
    #: ended and what it converged, or a cited pair's frame count — written
    #: beside the copies so a result can always say which junction built it
    provenance: Dict[str, object]



@dataclass(frozen=True)
class CitedRun:
    """The cited relaxation run (`engines/transport.md` § 3.1): the folder
    and the run it speaks for (`runs.run_of`), and how that run ended.
    Layout, names and tree position play no part (user ruling 2026-08-29);
    being a run of ours -- launched by `jobset`, with the wrapper's record
    -- does (decision 7, 2026-10-08).  What it left is read by the run
    door, as the Results tab reads it (:func:`_run_geometry`)."""
    path: Path
    run: "Run"                    # the run the folder speaks for
    #: the run record's concluded line -- ``rc=0 at <date>`` -- or ``None``
    #: for a run with no conclusion; classification RECORDS that, compose
    #: refuses it (§ 3.1).
    concluded: Optional[str] = None
    #: the exit code that line states, when it concluded.
    exit_code: Optional[int] = None
    #: what the run's output says it converged -- ``"geometry yes"`` /
    #: ``"geometry NO"`` -- or ``None`` when it says neither
    #: (`RunStatus.converged_words`), for showing; and the verdict a
    #: reader decides on, ``("geometry", ok)`` (`RunStatus.verdict`).
    converged: Optional[str] = None
    verdict: Optional[Tuple[str, bool]] = None
    #: HOW THE RUN STANDS, the run door's state and its words
    #: (`runs.state_of`, `execution/running-a-job.md` § 4.2) -- what decides
    #: whether it can be cited (finished), waited for (still going) or not
    #: at all (:func:`refuse_failed_citation`).
    state: Optional[str] = None
    detail: Optional[str] = None
    #: THE CITATION'S KIND, in the one word every surface says it by --
    #: the record's provenance, the schema route's source, the page.
    kind: ClassVar[str] = "run"


@dataclass(frozen=True)
class CitedPair:
    """The cited structure pair (`engines/transport.md` § 3.1, § 2a.9): its
    ``.xyz`` and its sidecar, the structure they hold -- every frame, frame 0
    the base -- and ``calculation``, the record of the optimization frame 0
    came from (``info.calculation``, `parse.contract.contract_of`'s
    shape)."""
    path: Path                    # the .xyz
    sidecar: Path                 # its .molstruct.json
    structure: Structure          # every frame (`StructureCodec.load(frames=True)`)
    calculation: Dict[str, object]
    #: WHAT ITS READ SAID (`workingcopy_structure.READ_NOTICES`): a pair that
    #: states no atom order, read as listed by user index (`model/overview.md`
    #: § 2.2b, F4); one in an engine's order, put back in the user order.
    said: Tuple = ()
    kind: ClassVar[str] = "pair"

    @property
    def n_frames(self) -> int:
        return self.structure.n_frames


#: The citation kinds a record names (`engines/transport.md` § 3.1), each
#: its class's own word.
CITATION_KINDS = (CitedRun.kind, CitedPair.kind)


#: How a junction is relaxed to be cited (§ 3.1), each line as typed.
RELAX_THROUGH = " -> ".join(
    f"`{line}`" for line in (
        as_typed("describe"),
        " ".join((JOBSET_PROG, "prep", *words_for(TASK))),
        " ".join((JOBSET_PROG, "launch", *words_for(TASK)))))

#: The citation condition, in one sentence — said whole by every refusal
#: of a path that is neither kind, so the user learns the WHOLE condition,
#: not just the half they tripped on; a frame set refused for its weights
#: is told its own way on (`_classify_pair`).
CITATION_CONDITION = (
    "a citation is a relaxation run of molbuilder's own that has finished "
    "-- its folder, launched by `jobset launch` so its run record says how "
    "it ended, its region labels in its deck's block -- or a structure pair "
    "that records the optimization it came from -- its .xyz, its "
    ".molstruct.json carrying info.calculation: one geometry, as the "
    "Results tab or `" + as_typed("xv2xyz", "--from-run") + "` saves a "
    "finished "
    "relaxation, or a frame set: several geometries of the junction in one "
    "pair, its first frame the relaxed one, every frame stating its weight, "
    "their sum 1.  Relax the junction through "
    + RELAX_THROUGH + ", then cite that run or a pair holding it -- a "
    "vibration's own folder is not cited")


def classify_citation(cited: Path) -> "CitedRun | CitedPair":
    """Classify a citation against § 3.1's condition by what the path is: a
    folder is a relaxation run of molbuilder's own (:func:`_classify_run`), a
    file a structure pair (:func:`_classify_pair`).  Raises
    :class:`ComposeError` naming what is missing.

    CLASSIFYING IS NOT COMPOSING: a run still going, or one that ended
    without finishing, is RECORDED here -- describing a transport
    calculation ahead of its relaxation is legal -- and refused by
    :func:`compose_junction`; the kind's describe refuses one that ended
    without finishing first (:func:`refuse_failed_citation`).
    """
    cited = Path(cited)
    if cited.is_file():
        return _classify_pair(cited)
    return _classify_run(cited)


def _classify_run(cite_dir: Path) -> CitedRun:
    """A cited folder, read through the run door (`runs.run_of`,
    `execution/architecture.md` § 3.2): the run in it, its one stage; its
    launch record and how it ended, the run record's doors."""
    from molbuilder.runrecord import LaunchRecordError, ending, launch_record
    from .. import calcdirs
    from ..runs import place_of, run_of, state_of
    place = place_of(cite_dir)
    if place.problem:
        raise ComposeFileUnreadable(place.problem)
    run = run_of(cite_dir)
    if run is None:
        where = ("no calculation claims this folder"
                 if not place.ours else
                 "it is a container, not a run -- cite one of the runs below "
                 "it" if place.role == calcdirs.CONTAINER else
                 "it says it is a run, but lies in no stage's run-<n>/"
                 if place.role == calcdirs.RUN else
                 "it is a run's own scratch or shared folder, not a run -- "
                 "cite the run above it")
        raise ComposeError(
            f"{cite_dir} holds no run of molbuilder's: {where}.  "
            f"{CITATION_CONDITION}.")
    # HOW THE RUN STANDS, asked of the run door (`runs.state_of`, over
    # `runs.concluded`, its job asked once where this machine holds it):
    # `unreadable` -- a run an older molbuilder named (`runs.older_run`), a
    # launch record that does not read -- is refused in the door's words.
    st = state_of(run)
    if st.state == "unreadable":
        raise ComposeFileUnreadable(f"{cite_dir}: {st.detail.rstrip('.')}.  "
                                    f"{CITATION_CONDITION}.")
    # ONE RUN, the one the run door settled, asked of each door: its launch
    # record -- in the folder the run door says it lies in
    # (`Run.launched_in`: a point's is its run's), which the state above
    # read -- and how it ended.
    try:
        launched = launch_record(run.launched_in) is not None
    except LaunchRecordError as e:
        # A RECORD REPLACED BETWEEN THE TWO READS (a restore's copy).
        raise ComposeFileUnreadable(str(e)) from e
    # HOW THE CITED RUN ENDED, asked of the one door (`runrecord.ending`,
    # `execution/architecture.md` § 3.2).
    end = ending(cite_dir, run.names.stem)
    if not launched and not end.concluded:
        raise ComposeError(
            f"{cite_dir} holds the run {run.names.stem}, but nothing launched "
            f"it and nothing recorded how it ended.  {CITATION_CONDITION}.")
    # A RUN THAT RELAXED NO GEOMETRY is not what transport cites (§ 3.1): a
    # vibration run, whose last geometry is a displacement, or a transport
    # rung -- its output reports an SCF alone.
    if st.verdict is not None and st.verdict[0] != "geometry":
        raise ComposeError(
            f"{cite_dir} holds the run {run.names.stem}, which relaxed no "
            f"geometry -- its output reports a self-consistent field alone, "
            f"so its last geometry is not a relaxed junction.  "
            f"{CITATION_CONDITION}.")
    # WHAT IT CONVERGED, the state's own reading (the status verb prints
    # it): carried into the provenance and said by the tab, so a geometry
    # that did not converge is cited knowingly.
    return CitedRun(path=cite_dir, run=run, concluded=end.line,
                    exit_code=end.code, converged=st.converged_words,
                    verdict=st.verdict, state=st.state, detail=st.detail)


def _classify_pair(path: Path) -> CitedPair:
    """A cited structure pair: every frame through the codec
    (`StructureCodec.load(frames=True)`), its ``info.calculation`` -- what
    the settings default from.  Whether every frame keeps the electrode
    atoms where frame 0 has them (`engines/transport.md` § 2a.9) is said
    when the junction is composed (:func:`frames_moving_the_leads`).  The
    frames' rows are their maker's, carried with the structure and never
    read here -- but each frame's weight, required by the weights' rule and
    refused by name where it is broken (`frameset.weights_of`,
    `model/structure.md` § 2.2f).  The same atoms, species and cell are the
    structure's own invariant, refused by its reader."""
    from ..sidecars.molstruct import paired_sidecar
    from ..workingcopy_structure import StructureCodec
    sidecar = paired_sidecar(path)
    # A PAIR IS ITS .xyz WITH ITS .molstruct.json (`molstruct.paired_sidecar`)
    # -- a `.pdb` holds none, and an engine's own file in a run, read with
    # what its run states, is not one: cite the run.
    if sidecar is None:
        raise ComposeError(
            f"{path} carries no info.calculation -- it has no .molstruct.json "
            f"of its own -- so nothing says which settings its geometry was "
            f"optimized with.  {CITATION_CONDITION}.")
    # A BUILDER'S READ (`model/overview.md` § 2.2a, I3, I8): the pair in the
    # user order -- an engine's record put back, a pair whose order nothing
    # states refused -- and what the read says kept for the doors that tell
    # a person (prep, the Transport tab).
    said: list = []
    try:
        struct = StructureCodec().load(path, frames=True, in_user_order=True,
                                       said_out=said)
    except (ValueError, OSError) as exc:
        raise ComposeFileUnreadable(
            f"{path} does not read as a structure pair ({exc}).  "
            f"{CITATION_CONDITION}.") from exc
    calc = (struct.info or {}).get("calculation")
    if not isinstance(calc, dict) or not isinstance(calc.get("contract"),
                                                    dict):
        raise ComposeError(
            f"{path} carries no info.calculation -- {sidecar.name} records no "
            f"optimization -- so nothing says which settings its geometry was "
            f"optimized with.  {CITATION_CONDITION}.")
    if struct.n_frames >= FEWEST_FRAMES:
        # EVERY FRAME'S WEIGHT, THEIR SUM 1 -- transport never assumes one.
        from ..frameset import FrameWeightsError, weights_of
        try:
            weights_of(struct)
        except FrameWeightsError as exc:
            raise ComposeError(
                f"{path} is a frame set whose weights break the rule: {exc}; "
                f"then write it as a new pair and cite that") from exc
    return CitedPair(path=path, sidecar=sidecar, structure=struct,
                     calculation=calc, said=tuple(said))


def frames_moving_the_leads(struct: Structure, path: Path) -> Optional[str]:
    """Every frame's electrode atoms where frame 0 has them (§ 2a.9: the
    lead Hamiltonian is truth for every frame), measured as the lead gate
    measures an unmoved atom -- the distance, against
    `wizard.FROZEN_TOL_ANG`: the sentence naming each frame that moves one
    and its atoms, in the pair's own atom order, ``None`` when every frame
    keeps them.  Said, never a stop (the user, 2026-11-18), by a transport
    calculation citing the set (:func:`junction_said`) -- the one place:
    which atoms are the leads is transport's to know, and a frame set's
    writer checks only its held atoms (`engines/vibration-frames.md` § 5)."""
    from .wizard import FROZEN_TOL_ANG
    regions = struct.regions or {}
    leads = sorted(set(regions.get(REGION_LEFT_ELECTRODE, ()))
                   | set(regions.get(REGION_RIGHT_ELECTRODE, ())))
    if struct.n_frames < FEWEST_FRAMES or not leads:
        return None
    frames = np.asarray(struct.frames, dtype=float)
    broken = []
    for f in range(1, len(frames)):
        dist = np.linalg.norm(frames[f][leads] - frames[0][leads], axis=1)
        moved = [(i, float(d)) for i, d in zip(leads, dist)
                 if d > FROZEN_TOL_ANG]
        if moved:
            shown = ", ".join(f"{struct.atoms_named([i])} "
                              f"by {d:.4f} A"
                              for i, d in moved[:3])
            more = f" and {len(moved) - 3} more" if len(moved) > 3 else ""
            broken.append(f"{frame_words(f, len(frames))} moves "
                          f"{shown}{more}")
    if not broken:
        return None
    return (f"{path.name}: {'; '.join(broken)}, from where the first "
            f"frame has it.  A transport calculation citing this set "
            f"computes the leads once, from the first frame, so a lead atom "
            f"should stay where that frame has it, within "
            f"{FROZEN_TOL_ANG:g} A: TranSIESTA compares each frame's lead "
            f"atoms with the leads it was given to about that accuracy and "
            f"stops that frame's device stage where they differ.  Make the "
            f"frames with the lead atoms frozen.")


def cited_frames(citation: str, tree_root: Path, folder=None) -> dict:
    """THE FRAMES A JUNCTION CITATION HOLDS, as the describe door answers
    them (`frame_average.answer`) -- the transport kind's
    ``cited_frames`` part, Task setup's folder answer's frame set: a cited
    pair's frames, a cited run's none; given the calculation's ``folder``
    once its first prep composed the junction, the frames it composed and
    ran (:func:`recorded_junction`, as the Results tab draws them,
    `engines/transport.md` § 3.8.1), so a pair edited since is not shown as
    the calculation's; a citation or a composed junction that does not read
    answers why, in its words, so the folder still opens."""
    from ..frame_average import answer
    if folder is not None:
        from .rung import compose_refusals
        try:
            recorded = recorded_junction(folder)
        except compose_refusals() as exc:
            return {"n_frames": None, "definition": None, "why": str(exc)}
        if recorded is not None:
            junction = recorded.structure
            return answer(junction if junction.n_frames >= FEWEST_FRAMES
                          else None)
    try:
        _, cited = resolve_citation(str(citation), tree_root)
    except ComposeError as exc:
        return {"n_frames": None, "definition": None, "why": str(exc)}
    return answer(cited.structure if isinstance(cited, CitedPair) else None)


def resolve_citation(citation: str, tree_root: Path
                     ) -> "Tuple[Path, CitedRun | CitedPair]":
    """The citation's path, fenced to the tree and classified against § 3.1's
    condition (`engines/transport.md` § 3.1).  Public: the kind's describe,
    the Transport tab's pick and its schema route resolve a citation through
    the SAME door prep composes through."""
    from ..projects import OutsideRoot, at
    try:
        cited = at(citation, tree_root)
    except OutsideRoot as exc:
        raise ComposeError(
            f"the junction citation {citation!r} leaves the projects "
            f"tree: {exc}")
    if not cited.exists():
        raise ComposeError(
            f"the junction citation {citation!r} names nothing under the "
            f"projects tree.  {CITATION_CONDITION}.")
    return cited, classify_citation(cited)


def refuse_failed_citation(cited, citation: str) -> None:
    """A CITATION NO PREP COULD EVER TAKE -- a cited relaxation that has
    ended without finishing, as the run door reads it (`runs.state_of`):
    neither *finished* nor still going.  One that ended with an error (the
    user, 2026-10-25); one whose job ended without concluding -- killed,
    cancelled, its process gone, a point its walk never started (the user,
    2026-11-11: *refuse at describe too*).  THE ONE RULE, which describe
    asks before anything is written and prep before it composes
    (`engines/transport.md` § 3.1): the run left no relaxed junction, and a
    folder citing it could not be pointed at another run -- one calculation
    is one structure.  A run still going is legal here: a person may plan
    against a run in flight, and prep refuses it until it concludes."""
    from molbuilder.parse.dirs.job import LIVE_STATES
    if (not isinstance(cited, CitedRun) or cited.state == "finished"
            or cited.state in LIVE_STATES):
        return
    if cited.concluded is None:
        how = f"ended without concluding -- {cited.detail.rstrip('.')}"
    elif cited.exit_code != 0:
        how = (f"ended with exit code "
               f"{'?' if cited.exit_code is None else cited.exit_code} "
               f"({cited.concluded.strip()})")
    else:
        how = f"did not finish -- {cited.detail.rstrip('.')}"
    raise ComposeError(
        f"the cited relaxation {citation!r} {how}.  It left no relaxed "
        f"junction, and a calculation citing it could never be prepared.  "
        f"Launch the relaxation again and cite the run that finishes -- "
        f"from a new transport calculation where one already cites this "
        f"run -- or cite another relaxation.")


def _with_transport(across, where: str) -> Tuple[str, str, str]:
    """The junction's axis kinds: ``across`` -- the cited structure's kinds
    off the transport axis, each periodic or isolated -- and ``transport``
    along it, the axis `kmesh` states (the cell's third), so the composition
    and every rung's k-point mesh read one statement.  A record that says
    something else across is refused, naming ``where`` it said it: read as
    periodic it would replace the person's declaration without a word."""
    kinds = [str(k) for k in across]
    if len(kinds) != 3 or not all(
            k in ACROSS_TRANSPORT
            for i, k in enumerate(kinds) if i != _TRANSPORT_AXIS):
        raise ComposeError(
            f"{where} records the axis kinds {kinds!r}; across the transport "
            f"axis a junction is periodic or isolated, so this record does "
            f"not say which")
    kinds[_TRANSPORT_AXIS] = AXIS_KIND_TRANSPORT
    return tuple(kinds)


def junction_axis_kind(cited: "CitedRun | CitedPair") -> Tuple[str, str, str]:
    """The composed junction's axis kinds: across the transport axis, what
    the cited structure declared; along it, ``transport``.

    A cited run's deck records its structure's kinds in its ENGINE-OFFSET
    block (`script_emit.emit_engine_offset`), so a person who built a wire or
    chain junction -- isolated across, `engines/transport.md` § 6.1c -- keeps
    that declaration through the composition; a deck that records none is
    read periodic across.  A cited pair states its own (its sidecar's).
    """
    if isinstance(cited, CitedPair):
        return _with_transport(cited.structure.axis_kind, cited.sidecar.name)
    from ..atom_permutation import PermutationError
    from ..deck_record import DeckRecordUnreadable
    from ..runs import declared
    try:
        said = declared(cited.run)
    except (DeckRecordUnreadable, PermutationError) as exc:
        raise ComposeFileUnreadable(str(exc)) from exc
    recorded = (said.engine_offset or {}).get("axis_kind")
    return _with_transport(recorded or (AXIS_KIND_PERIODIC,) * 3,
                           f"the cited deck {said.deck.name}"
                           if said.deck is not None else str(cited.path))


def labeled_citation_structure(cited: "CitedRun | CitedPair"):
    """The citation's LABELED structure, and the file its labels live in --
    ``(structure, source)``: a cited run's relaxed geometry with its deck's
    labels (``source`` the deck), or a cited pair's frames, its sidecar the
    source.

    ONE door, because its callers must agree about which labels are
    real: the composition itself (and the swap it applies to its own
    copy) and the orientation question the tab asks before composing.
    A second reading with its own precedence is how a tab offers to
    swap the labels of a file that is not the one being read.
    """
    kinds = junction_axis_kind(cited)
    if isinstance(cited, CitedPair):
        # THE PAIR'S OWN BOX AND LABELS, z transport: stated at the one
        # door, so `__post_init__` validates the box against the kinds.
        try:
            return (cited.structure.replace(axis_kind=kinds), cited.sidecar)
        except ValueError as exc:
            raise ComposeError(
                f"{cited.path.name} states a cell transport cannot use: "
                f"{exc}") from exc
    struct, _start, _output = _run_geometry(cited, kinds)
    from ..runs import declared
    return struct, declared(cited.run).deck


def _run_geometry(cited: CitedRun, kinds):
    """``(structure, start, output)`` -- what a cited run left, read through
    the run door as the Results tab reads a run (`execution/architecture.md`
    § 3.2; `model/parse.md` § 5.3, § 5b): the file that holds its result
    (`runs.openable`), and the run door's one read of its geometry
    (`runs.steps_of`, IN THE USER ORDER): its LAST geometry step, the relaxed
    junction, in the run's box, with what its deck declared -- the labels,
    the held atoms -- and what the run says about itself; and its FIRST
    step's coordinates, in the user order too, where the relaxation started, for
    the lead gate's *frozen means unmoved*.  The axis kinds are ``kinds``
    (:func:`junction_axis_kind`: z transport), stated at construction so
    ``__post_init__`` validates the box."""
    from ..runs import OrderUnstated, RunStepsError, openable, steps_of
    output, _trail = openable(cited.path)
    if output is None:
        raise ComposeError(
            f"{cited.path} holds no output of the run {cited.run.names.stem} "
            f"that a parser reads, so nothing says what geometry the "
            f"relaxation left.  {CITATION_CONDITION}.")
    # THE RUN'S GEOMETRY IN THE USER ORDER, through the run door's one read
    # (`runs.steps_of`): the relaxed junction and where it started, each
    # restored through the run's own order record -- and the composer sorts
    # it for TranSIESTA from there (`model/overview.md` § 2.2a, I3, I4).  A
    # run whose order nothing states is refused by name (I9).
    from ..atom_permutation import PermutationError
    from ..deck_record import DeckRecordUnreadable
    try:
        steps = steps_of(cited.run, output)
    except (RunStepsError, OrderUnstated, DeckRecordUnreadable,
            PermutationError) as exc:
        raise ComposeFileUnreadable(str(exc)) from exc
    try:
        struct = steps.last.replace(axis_kind=kinds)
    except ValueError as exc:
        # `prep` catches only ComposeError/SortError, so a bare ValueError
        # would surface as a traceback.
        raise ComposeError(f"{Path(output).name} states a cell transport "
                           f"cannot use: {exc}") from exc
    if not struct.regions:
        from ..runs import declared
        md = declared(cited.run).atom_metadata or {}
        why = (f"its deck's label block is for {md.get('n_atoms_total')} "
               f"atoms" if md.get("regions") else "its deck declares none")
        raise ComposeError(
            f"the cited relaxation in {cited.path} carries no region labels "
            f"for its {struct.n_atoms} atoms: {why}.  "
            f"Transport derives the electrodes FROM the labels (L-electrode / R-electrode) -- label the junction "
            f"on the Molbuilder tab and relax it through {RELAX_THROUGH}, "
            f"then cite that run from a new "
            f"calculation folder.")
    return (struct, np.asarray(steps.first.positions, dtype=float),
            Path(output))


def _extract_and_gate_electrodes(dev: Structure, *, prior_positions=None,
                                 held_by_relaxation=None):
    """Extract both leads from the sorted device.

    What a lead must BE is `wizard.extract_electrode_model`'s question
    -- every atom frozen, unmoved if a starting geometry is given,
    evenly spaced -- each answer that is not said on the model
    (`ElectrodeModel.said`), never a stop.  This passes the inputs through
    and turns a block no lead can be built from into a `ComposeError`.

    Whether a lead is thick enough for its Hamiltonian's reach -- the
    principal-layer condition -- is TranSIESTA's own check, at the
    device's start (`ts_electrode.F90` ``check_connectivity``); its stop
    is said with what it means (`siesta_grammar.STOP_MEANINGS`), and
    nothing here judges it (user, 2026-10-20: "don't do the job of the
    engine").

    *prior_positions* is the geometry the cited relaxation STARTED from,
    in the user order, or ``None`` when there is none to compare against — the
    recompose-from-record path, where the comparison was made when the
    record was written.  *held_by_relaxation* is the atoms the cited
    junction's relaxation record held, in the user order
    (:func:`_held_by_its_relaxation`), or ``None`` the same way.

    What is said names atoms in the user order, the device's own
    answer (`Structure.map_to_user_index`), never by their place in TranSIESTA's
    deck order (`engine_atom_index`).
    """
    # BOTH BLOCKS, THEN RAISE, so a junction with two broken blocks is
    # fixed and re-relaxed once, not once per block.
    models, refusals = [], []
    for region in (REGION_LEFT_ELECTRODE, REGION_RIGHT_ELECTRODE):
        try:
            models.append(extract_electrode_model(
                dev, region, prior_positions=prior_positions,
                held_by_relaxation=held_by_relaxation))
        except ValueError as exc:
            refusals.append(str(exc))
    if len(refusals) == 1:
        raise ComposeError(
            f"the labeled electrode block cannot serve as a lead: "
            f"{refusals[0]}")
    if refusals:
        raise ComposeError(
            "neither labeled electrode block can serve as a lead. "
            + "  ".join(f"({i}) {r}." for i, r in enumerate(refusals, 1)))
    return tuple(models)


def junction_said(composed: "ComposedJunction", *,
                  extending: bool = False) -> Tuple[str, ...]:
    """WHAT A COMPOSED JUNCTION SAYS, every surface alike -- prep (each
    rung's `Rung.said`) and the Transport card: what the junction says of
    itself (`sort.junction_notes`, nothing while ``extending``) and what
    composing it said -- its leads' checks, its frames, its citation's
    charge -- as its record keeps them (``warnings``,
    :func:`compose_junction`): warnings, never a stop."""
    from .sort import junction_notes
    return (*junction_notes(composed.junction, extending=extending),
            *(composed.provenance or {}).get("warnings", ()))


def with_swapped_leads(struct, source_name: str):
    """THIS CALCULATION'S COPY with ``L-electrode`` ↔ ``R-electrode`` traded
    (`engines/transport.md` § 4; user, 2026-10-04): the description's
    ``swap_electrodes: true``, applied to the junction as it is composed --
    two arrays of indices in molbuilder's own metadata, no coordinate, no
    keyword, no result -- and never to the cited run's files.  NO GEOMETRY
    IS CONSULTED (user ruling, 2026-08-29): a swap is a rename, and whether
    the labels should be the other way round is the author's judgement;
    the only condition is that both labels exist."""
    regions = dict(struct.regions or {})
    for lab in (REGION_LEFT_ELECTRODE, REGION_RIGHT_ELECTRODE):
        if lab not in regions:
            raise ComposeError(
                f"{source_name} does not carry {lab}, so there is no pair "
                f"to swap -- the description says swap_electrodes, and "
                f"the cited junction has one lead label.")
    regions[REGION_LEFT_ELECTRODE], regions[REGION_RIGHT_ELECTRODE] = (
        list(regions[REGION_RIGHT_ELECTRODE]),
        list(regions[REGION_LEFT_ELECTRODE]))
    return struct.replace(regions=regions)


#: THE TRANSPORT AXIS, lattice vector ``c`` -- z, as every junction states
#: its axis kinds (:func:`junction_axis_kind`): `kmesh.TRANSPORT_AXIS`, the
#: one home.
from ..kmesh import TRANSPORT_AXIS as _TRANSPORT_AXIS  # noqa: E402


def _refuse_outside(struct: Structure) -> None:
    """An atom outside the cell along z is refused as the junction is
    composed (`engines/transport.md` § 4): TranSIESTA requires every atom
    inside, and the hand-off would refuse it (`cell.require_placed`) in
    words that cannot name the way out a transport calculation has.  The
    junction enters centred (`cell.entering`), so only an origin a person
    assigned on a cited pair can leave one there -- or a cell shorter than
    the junction's period, the leads' end layers meeting through the
    periodic image: I12's collision, said by its own check
    (`validation.sidecar.check_junction_boundary`).
    Asked as every rung's deck will place it, in any frame: the one
    placement rule (`cell.to_engine`) and the hand-off's own containment
    check (`cell.atoms_outside`)."""
    from ..cell import atoms_outside, to_engine
    outside = set()
    for i in range(struct.n_frames):
        outside |= set(atoms_outside(to_engine(struct.frame_at(i)))
                       .get(_TRANSPORT_AXIS, ()))
    outside = sorted(outside)
    if not outside:
        return
    where = struct.atoms_named(outside, limit=8)
    if struct.engine_offset is None:
        # CENTRED AND STILL OUTSIDE: the atoms span more than the cell along
        # z -- the length that holds them with one layer spacing of the lead
        # at the edge measured as I12 measures the room there
        # (`cell.transport_room`).
        from ..cell import transport_room
        from .sort import ELECTRODE_LABELS
        box = np.asarray(struct.cell, dtype=float).reshape(3, 3)
        z = np.asarray(struct.positions, dtype=float)[:, _TRANSPORT_AXIS]
        leads = [list(idx) for label, idx in (struct.regions or {}).items()
                 if label in ELECTRODE_LABELS and idx]
        room, spacing = (transport_room(struct.positions, box, leads)
                         if leads else (None, None))
        length = float(box[_TRANSPORT_AXIS, _TRANSPORT_AXIS])
        fits = (f"set the cell's length along z to "
                f"{length - room + spacing:.3f} Å, one layer "
                f"spacing of the lead at its edge"
                if spacing is not None else
                f"make the cell longer along z than {float(np.ptp(z)):.3f} Å")
        raise ComposeError(
            f"the junction, centred in its cell, has {where} outside it "
            f"along z, the transport direction: its atoms span "
            f"{float(np.ptp(z)):.3f} Å there, and the cell is "
            f"{length:.3f} Å long.  TranSIESTA needs every atom "
            f"inside the cell along the transport direction: on the Cell "
            f"page, {fits}.")
    # THE WAY OUT IS THE PAIR'S OWN: a one-geometry pair is saved on the
    # Molbuilder tab; a frame set, which the tab opens one frame of, is
    # written again by what made it (`model/structure.md` § 2.2e).
    how = ("write the frame set again with that origin set back -- the "
           "Molbuilder tab opens one frame of it, so it saves no set"
           if struct.n_frames >= FEWEST_FRAMES else
           "move that origin on the pair's Cell page, or set it back to "
           "Automatic, and save the pair")
    raise ComposeError(
        f"the cited junction has {where} outside its cell along z, the "
        f"transport direction, where TranSIESTA requires every atom inside "
        f"-- the origin assigned on the cited pair puts them there.  "
        f"{how[0].upper()}{how[1:]}: the next prep composes the junction "
        f"from it again.")


def _held_by_its_relaxation(relaxed: Structure):
    """The atoms the cited junction's relaxation held, in the user order, as its
    record says (`parse.contract.held_atoms_of`) -- read from the junction
    as cited, before it enters the calculation, because the record is about
    those coordinates; ``None`` when it carries no record about them."""
    from ..parse.contract import held_atoms_of
    rec = (getattr(relaxed, "info", None) or {}).get("relaxation")
    if (not isinstance(rec, dict)
            or rec.get("geometry_sha256") != relaxed.geometry_fingerprint()):
        return None
    return held_atoms_of(relaxed, rec)


def compose_junction(citation: str, *, tree_root, engine: str,
                     swap_electrodes: bool = False) -> ComposedJunction:
    """The whole § 4.1–4.2 compose: citation → sorted, gated, extracted --
    from either kind (`engines/transport.md` § 3.1): a cited run's relaxed
    geometry (:func:`_run_parts`) or a cited pair's frames
    (:func:`_pair_parts`), then one sort, one extraction, one record.

    Raises :class:`ComposeError` (refusals naming what to run first) or
    :class:`~molbuilder.transport.sort.SortError` (the § 4.1a label
    gates) — the caller surfaces either verbatim.
    """
    tree_root = Path(tree_root)
    _path, cited = resolve_citation(citation, tree_root)
    parts = (_pair_parts(cited, swap_electrodes)
             if isinstance(cited, CitedPair)
             else _run_parts(cited, citation, swap_electrodes))
    relaxed, start, deck_text, files, said = parts
    held = _held_by_its_relaxation(relaxed)
    # THE JUNCTION ENTERS THIS CALCULATION (`structure-periodicity.md` § 6.0):
    # the engine's origin of a cited run's coordinates is not carried into
    # it, so the one rule centres it for every rung; a person's assigned
    # origin on a cited pair is kept.
    relaxed = entering(relaxed)
    _refuse_outside(relaxed)

    # THE JUNCTION'S SORTED COPY, by the order its decks list atoms in on
    # ``engine`` (the pair's `atom_order`, `kind_table.atom_order`).
    sorted_res = sort_by(relaxed, atom_order("transport", engine))
    dev = sorted_res.structure

    # The electrode models, extracted from the SORTED blocks -- and the
    # § 3 lead checks, which are the same step: what is not frozen bulk is
    # said on the model (`wizard.extract_electrode_model`).  The starting
    # geometry stays in the user order: the check compares each atom of
    # the sorted device with itself there, through the device's own answer
    # (`Structure.map_to_user_index`).
    elec_l, elec_r = _extract_and_gate_electrodes(
        dev, prior_positions=start, held_by_relaxation=held)
    # WHAT COMPOSING SAYS -- the leads' checks, the frames' (§ 2a.9), the
    # citation's charge (ES7): warnings, never a stop (the user,
    # 2026-11-18), recorded with the composition -- the starting geometry
    # and the citation they are measured against do not travel with it --
    # so every prep says them (:func:`junction_said`).
    from .citation_defaults import charge_finding, citation_answers
    moving = (frames_moving_the_leads(cited.structure, cited.path)
              if isinstance(cited, CitedPair) else None)
    charged = charge_finding(citation_answers(cited))
    warnings = ([s for m in (elec_l, elec_r) for s in m.said]
                + ([moving] if moving else [])
                + ([charged.message] if charged is not None else []))

    provenance = {
        # WHICH KIND was cited (§ 3.1): it decides which files the record
        # holds (`record_files`).
        "kind": cited.kind,
        # THE RENAME THIS COPY CARRIES (§ 4): the record answers for the
        # choice it was composed with, as it answers for its citation.
        "swap_electrodes": bool(swap_electrodes),
        "slot": "junction",
        "citation": citation,
        # The files this junction was composed from, with hashes -- a
        # result can always say which bytes built it, and a cited pair
        # edited since is refused by name (`load_compose_record`).
        "files": files,
        **({"warnings": warnings} if warnings else {}),
        **said,
    }
    return ComposedJunction(
        junction=dev,
        relaxed=relaxed,
        electrode_left=elec_l,
        electrode_right=elec_r,
        deck_text=deck_text,
        provenance=provenance,
    )


def _pair_parts(cited: CitedPair, swap_electrodes: bool):
    """A cited pair, ready to sort: ``(junction, start, deck_text, files,
    said)`` -- every frame with its labels (the swap applied to this
    calculation's copy), no starting geometry (a pair holds the one it was
    saved with), no deck (none beside a pair), its two files' hashes, and
    its frame count for the record."""
    struct, source = labeled_citation_structure(cited)
    if swap_electrodes:
        struct = with_swapped_leads(struct, Path(source).name)
    _bad = _unusable_cell(struct)
    if _bad:
        raise ComposeError(
            f"the cited pair {cited.path.name} {_bad} -- a junction needs its "
            f"lattice: state it on the Molbuilder tab's Cell page and save "
            f"the pair again.")
    files = {f.name: sha256_of(f) for f in (cited.path, cited.sidecar)}
    return struct, None, None, files, {"frames": cited.n_frames}


def _run_parts(cited: CitedRun, citation: str, swap_electrodes: bool):
    """A cited run, ready to sort: ``(junction, start, deck_text, files,
    said)`` -- what it left, read through the run door
    (:func:`_run_geometry`): its last geometry step with its labels and
    record, and its first step's coordinates for the lead gate's *frozen
    means unmoved*; its deck verbatim, the record's copy; the hashes of the
    output read and of the deck; and how the run ended."""
    # A RUN THAT ENDED WITHOUT FINISHING, by the one rule describe asks
    # too; one still going is composed once it concludes (§ 3.1).
    refuse_failed_citation(cited, citation)
    if cited.state != "finished":
        raise ComposeError(
            f"the cited relaxation {citation!r} has not concluded -- "
            f"{cited.detail.rstrip('.')}.  A deck is built from a run that "
            f"has concluded: this is composed once it does.")
    struct, start, output = _run_geometry(cited, junction_axis_kind(cited))
    # A swap renames the labels on this calculation's copy
    # (`with_swapped_leads`) and never writes the cited run.
    deck = cited.run.deck
    if swap_electrodes:
        struct = with_swapped_leads(struct, deck.name)
    # `Structure.cell`'s setter is permissive, so an unusable box would
    # travel on and raise a bare ValueError later -- and `prep` catches only
    # ComposeError/SortError, so it would reach the person as a traceback.
    _bad = _unusable_cell(struct)
    if _bad:
        raise ComposeError(
            f"the cited relaxation in {cited.path} {_bad} -- a junction "
            f"needs its lattice.")
    files = {f.name: sha256_of(f) for f in (output, deck)}
    said = {
        # HOW THE CITED RUN ENDED -- its record's line -- and what it
        # converged, the run door's reading of its output (§ 3.1): a
        # geometry cited with `geometry NO` is cited knowingly, and the
        # geometry it hands over is then the last one SIESTA wrote.
        "evidence": cited.concluded,
        "relaxation": {"converged": cited.converged,
                       "exit_code": cited.exit_code},
    }
    return struct, start, read_deck(deck), files, said


def write_compose_record(base_dir, composed: ComposedJunction) -> List[str]:
    """The composed junction, ON DISK beside the transport calculation's
    ``task.json`` — § 4.1's *"the cited structure is COPIED in with
    provenance"*, whole: the SORTED structure PAIR (the geometry every
    stage renders from -- every frame -- AND the file carrying its region
    labels), a cited run's own deck verbatim (the electronic contract,
    re-parseable anywhere), and the two sidecars.  With these the folder travels:
    :func:`load_compose_record` rebuilds the junction on a machine where
    the cited tree does not exist.

    Answers what it wrote, checked against :func:`record_files` — the
    list is not a hand-kept second copy of that set, and a codec that
    somehow skipped the label file is caught HERE, where the record is
    made, rather than at a load on another machine."""
    from ..persist import write_bytes, write_json
    from ..workingcopy_structure import StructureCodec
    base_dir = Path(base_dir)
    # THE ENGINE'S RECORD, in the engine's order with its order record in
    # the sidecar (`model/overview.md` § 2.2a) -- the codec's one door for it.
    StructureCodec().write(composed.junction,
                           base_dir / JUNCTION_GEOMETRY, engine_record=True)
    if composed.deck_text is not None:
        write_bytes(base_dir / JUNCTION_DECK,
                    composed.deck_text.encode("utf-8"))
    # AT THIS SCHEMA: a record read back and written again (an extension's
    # junction, taken from its finished calculation) holds what this
    # molbuilder writes.
    write_json(base_dir / PROVENANCE_FILE,
               {**composed.provenance, "schema": PROVENANCE_SCHEMA})

    expected = record_files(composed.provenance["kind"])
    missing = [n for n in expected if not (base_dir / n).is_file()]
    if missing:
        raise ComposeError(
            f"the composed record in {base_dir} is missing "
            f"{', '.join(missing)} right after being written -- it "
            f"would not rebuild on another machine, so nothing should "
            f"rely on it.  (The geometry travels as a PAIR; its label "
            f"file is what carries the electrode regions.)")
    return list(expected)


def _pair_unchanged(cited: CitedPair, provenance, citation: str) -> None:
    """A cited pair's two files, against the hashes its record pinned
    (`engines/transport.md` § 3.1) -- refused by name when either changed:
    the seed and the leads ran on what the pair said then, and a frame set
    is a data set, made once by the script that writes it."""
    from ..workingcopy_structure import pair_files_changed
    changed = pair_files_changed(cited.path, provenance.get("files"))
    if changed:
        raise ComposeError(
            f"the cited pair {citation!r} has changed since this calculation "
            f"was composed from it: {', '.join(changed)} no longer "
            f"{'holds' if len(changed) == 1 else 'hold'} the bytes "
            f"{PROVENANCE_FILE} pinned.  This calculation's stages ran on "
            f"the pair as it was; cite the pair as it is now in a new "
            f"transport calculation (`{as_typed('describe')}`), or restore it"
            f".")


def pair_changed_said(path, pinned) -> Optional[str]:
    """WHAT A PAGE SAYS OF A CALCULATION'S CITED PAIR no longer as its
    record pinned it (`engines/transport.md` § 3.8.1): the pair at ``path``
    against ``pinned`` (the record's ``files``, ``{file name: sha256}``) by
    the one comparison the composition refuses on
    (`workingcopy_structure.pair_files_changed`) -- the words with their way
    on, or ``None`` where both files are as pinned.  The frames a page draws
    are the ones the calculation ran, whatever became of the pair."""
    from ..workingcopy_structure import pair_files_changed
    changed = pair_files_changed(path, pinned)
    if not changed:
        return None
    return (f"the cited pair has changed since this calculation cited it -- "
            f"{', '.join(changed)} {'is' if len(changed) == 1 else 'are'} "
            f"not as its record pinned: the frames shown are the ones the "
            f"calculation ran; cite the pair as it is now in a new "
            f"calculation, or put it back")


def read_provenance(base_dir, *, read=None) -> Optional[Dict]:
    """The calculation's ``slot-provenance.json`` -- where each part of the
    junction came from, written at its first prep
    (:func:`write_compose_record`) -- through `persist`, or ``None`` before
    anything was composed.  The one reader of that file: the record's own
    check below, the transport record, and the frame count
    (`transport.rung.frames_had`).  ``read`` reads a path's text where the
    record is a prep's plan's, not yet on disk (`prepared_with.record`).
    Read by :data:`PROVENANCE_SCHEMA`'s name and major, as every record is,
    in the versions' words (`persist.check_schema`, `job-contracts.md`
    § 6.1): a same-major addition reads; an older one -- a calculation
    composed before 2.10.0 -- is refused with its family's way on, a new
    calculation of the same junction (the user, 2026-11-26: "Drop all as
    asked"); a later one says a later molbuilder wrote it; a file of
    another schema, or naming none, is refused saying so, with no way on;
    one that does not read is refused in its reader's words -- each a
    :class:`persist.SchemaMismatch` or :class:`persist.RecordUnreadable`,
    which every door says."""
    from ..persist import (RecordUnreadable, check_schema, object_of,
                           read_object)
    path = Path(base_dir) / PROVENANCE_FILE
    try:
        if read is not None:
            # THE PLAN'S TEXT, read as the disk's bytes are.
            record = object_of(read(path).encode("utf-8"))
        elif path.is_file():
            record = read_object(path)
        else:
            return None
    except FileNotFoundError:
        return None
    except ValueError as exc:
        raise RecordUnreadable(f"{path}: {exc}") from None
    check_schema(str(record.get("schema") or ""), PROVENANCE_SCHEMA,
                 label=str(path), way=_OLDER_PROVENANCE_WAY)
    return record


@dataclass(frozen=True)
class RecordedJunction:
    """The composed junction as its record holds it
    (:func:`recorded_junction`)."""
    #: every frame, in TranSIESTA's order, its order record from its sidecar
    structure: Structure


def recorded_junction(base_dir) -> Optional[RecordedJunction]:
    """THE ONE READ OF THE COMPOSED JUNCTION beside ``task.json``, through the
    codec (every frame, its order record from its sidecar).  ``None`` before
    anything was composed; a pair that does not read is refused in its
    reader's words, :class:`ComposeError` -- a sidecar of a version this
    molbuilder does not read, saved before 2026-11-04 or by a later
    molbuilder (`structure-molstruct.md` § 2), its own kind,
    :class:`JunctionOfAnotherVersion`.  Asked by every reader of the
    composed junction, each catching `rung.compose_refusals`."""
    from ..identity import checkpoint_words
    from ..sidecars.molstruct import SCHEMA_SINCE
    from ..structure_pair import GeometryChangedError, MolstructVersionError
    from ..workingcopy_structure import (StructureCodec,
                                         geometry_changed_fact)
    path = Path(base_dir) / JUNCTION_GEOMETRY
    if not path.is_file():
        return None
    try:
        struct = StructureCodec().load(path, frames=True)
    except MolstructVersionError as exc:
        if exc.later:
            # A LATER MOLBUILDER'S JUNCTION: that molbuilder is the way on
            # (`job-contracts.md` § 6.1).
            from ..persist import LATER_WAY
            raise JunctionOfAnotherVersion(
                f"the composed junction, {path.name}, does not read: "
                f"{exc.fact} -- {LATER_WAY}", later=True,
                fact=exc.fact) from exc
        # COMPOSED BEFORE THE ONE VERSION READ: the version's fact and the
        # calculation's way on, never the pair's (the user, 2026-11-26:
        # "Everything before 2026-11-04").
        raise JunctionOfAnotherVersion(
            f"the composed junction, {path.name}, was composed before "
            f"{SCHEMA_SINCE}: {exc.fact}.  {_DESCRIBED_ANEW.capitalize()}",
            later=False, fact=exc.fact) from exc
    except GeometryChangedError as exc:
        # EDITED SINCE PREP COMPOSED IT: the codec's fact, and THIS RECORD'S
        # WAY BACK -- the junction is the record prep composed from the
        # citation, never a file to edit, so the state saved before the
        # change, not a save on the Molbuilder tab.
        changed = geometry_changed_fact(path.name)
        raise ComposeFileUnreadable(
            f"the composed junction, {path.name}, does not read: "
            f"{changed}.  It is the record prep composed from the citation, "
            f"not a file to edit; go back to the state saved before the "
            f"change -- {checkpoint_words(Path(base_dir).resolve())}",
            fact=changed) from exc
    except ValueError as exc:
        # THE CODEC'S OTHER REFUSALS are ValueErrors -- a sidecar that does
        # not parse, an atom list that does not read
        # (`structure_pair.MolstructJsonError` among them).
        raise ComposeFileUnreadable(f"the composed junction, {path.name}, "
                                    f"does not read: {exc}",
                                    fact=str(exc)) from exc
    return RecordedJunction(structure=struct)


def junction_difference(recorded: Structure,
                        composed: Structure) -> Optional[str]:
    """``None`` when ``composed`` is the junction ``recorded`` holds, both
    in one order -- TranSIESTA's for a record read back, the user order for
    a frame set's frame 0 (`transport.reuse.frame_set_refusal`) -- the same
    number of atoms and frames; atom *i*
    the same element at the same place in every frame, and the same cell
    vectors, by the one rule two geometries are compared by
    (`structure.farthest_apart`, `structure.SAME_PLACE_ANG`); the same kind
    on each axis; every label the same set of atoms -- else the first
    difference, in words, an atom named in the user order
    (`Structure.atoms_named`)."""
    if recorded.n_atoms != composed.n_atoms:
        return (f"it holds {composed.n_atoms} atoms, the record "
                f"{recorded.n_atoms}")
    if recorded.n_frames != composed.n_frames:
        return (f"it holds {composed.n_frames} frame(s), the record "
                f"{recorded.n_frames}")
    for i, (a, b) in enumerate(zip(recorded.elements, composed.elements)):
        if a != b:
            return (f"{composed.atoms_named([i])} is {b} where the record "
                    f"holds {a}")

    def frames_of(s):
        return s.frames if s.frames is not None else [s.positions]
    for f, (a, b) in enumerate(zip(frames_of(recorded), frames_of(composed))):
        i, d = farthest_apart(a, b)
        if d > SAME_PLACE_ANG:
            return (f"{composed.atoms_named([i])} stands {d:.2e} Å from its "
                    f"recorded place"
                    + (f" in {frame_words(f, recorded.n_frames)}"
                       if recorded.n_frames >= FEWEST_FRAMES else ""))
    if (recorded.cell is None) != (composed.cell is None):
        return "its cell is not the recorded one"
    if recorded.cell is not None:
        i, d = farthest_apart(recorded.cell, composed.cell)
        if d > SAME_PLACE_ANG:
            return (f"its lattice vector index {i} stands {d:.2e} Å from "
                    f"the recorded one")
    axes = [tuple(s.axis_kind) for s in (recorded, composed)]
    if axes[0] != axes[1]:
        return f"its axes are {axes[1]}, the record's {axes[0]}"
    labels_r = {k: sorted(v) for k, v in (recorded.regions or {}).items()}
    labels_c = {k: sorted(v) for k, v in (composed.regions or {}).items()}
    if labels_r != labels_c:
        differ = sorted(k for k in set(labels_r) | set(labels_c)
                        if labels_r.get(k) != labels_c.get(k))
        return f"its label {differ[0]!r} holds other atoms than the record's"
    return None


def load_compose_record(base_dir, *, citation: str,
                        tree_root=None, why: "Optional[list]" = None,
                        swap_electrodes: bool = False
                        ) -> Optional[ComposedJunction]:
    """The travelled copy, loaded back — or ``None`` when there is no
    complete record for THIS citation (prep then composes fresh).

    **`None` HAS SEVERAL CAUSES AND THEY ARE NOT THE SAME NEWS** -- no
    record, a record of another citation or another rename, a record that
    names no kind, an incomplete one.  Pass a list as *why* and the reason
    is appended to it, in words for a person: the happy path is unchanged
    and the caller that needs more asks for it.

    Without it, all of them read as *"there is no record"* -- while the
    likeliest cause, on a folder that has travelled somewhere the citation
    cannot be re-resolved, is that the record is sitting right there and
    was composed from a DIFFERENT attempt.

    The record answers for the citation it was made from: a
    ``task.json`` re-pointed at a different attempt must NOT keep
    serving the old copy, so a citation mismatch reads as *no record*.
    The leads are built again from the loaded structure (cheap, pure);
    what their checks said is the record's (``warnings``): the UNMOVED
    comparison measures against the geometry the relaxation started from,
    which is exactly what a travelled folder no longer carries, so what it
    said when the copy was made is what every later prep says
    (:func:`junction_said`).

    *tree_root* holds a cited PAIR to the bytes it was composed from
    (§ 3.1): one edited since is refused by name, because the seed and the
    leads already ran on what it said then.  So is a junction a later
    molbuilder composed (:class:`JunctionOfAnotherVersion`): its record is
    there, and only that molbuilder reads it -- never *no record*, composed
    again over it.
    """
    base_dir = Path(base_dir)
    # WHICH FORM decides which files the record needs, and the form is
    # in the provenance -- so read that first, then ask `record_files`
    # for the set.  Incomplete in any of them = NO RECORD, which is the
    # answer that makes prep compose fresh instead of failing.
    def _no(reason: str):
        if why is not None:
            why.append(reason)
        return None

    provenance = read_provenance(base_dir)
    if provenance is None:
        return _no(f"there is no {PROVENANCE_FILE} beside it, so nothing "
                   f"here has been composed yet")
    if provenance.get("citation") != citation:
        return _no(f"the record beside it was composed from "
                   f"{provenance.get('citation')!r}, and this task now "
                   f"cites {citation!r}")
    # THE RENAME IS PART OF THE RECORD'S IDENTITY (§ 4): a copy composed
    # with the leads one way round does not serve a description that now
    # says the other.
    if provenance.get("swap_electrodes") != bool(swap_electrodes):
        return _no(f"the record beside it was composed with "
                   f"swap_electrodes {provenance.get('swap_electrodes')}, "
                   f"and this task now says {bool(swap_electrodes)}")
    kind = provenance.get("kind")
    if kind not in CITATION_KINDS:
        return _no(f"the record beside it names no citation kind "
                   f"({PROVENANCE_FILE} says {kind!r}), so it does not say "
                   f"which files it holds")
    missing = [n for n in record_files(kind)
               if not (base_dir / n).is_file()]
    if missing:
        return _no(f"the record beside it is incomplete -- "
                   f"{', '.join(missing)} {'is' if len(missing) == 1 else 'are'} "
                   f"missing")
    deck_path = base_dir / JUNCTION_DECK
    # THE JUNCTION, IN THE ENGINE'S ORDER, CARRIES ITS OWN ORDER RECORD in its
    # sidecar (`model/overview.md` § 2.2a, I7) -- none for an order the sort
    # left as it was.
    try:
        recorded = recorded_junction(base_dir)
    except JunctionOfAnotherVersion as exc:
        if exc.later:
            # A LATER MOLBUILDER'S JUNCTION is refused in its words, never
            # taken as no record and composed again over it
            # (`job-contracts.md` § 6.1, the family table).
            raise
        return _no(str(exc))
    except ComposeError as exc:
        return _no(str(exc))
    dev = recorded.structure
    if tree_root is not None:
        try:
            _cited_path, cited = resolve_citation(citation, Path(tree_root))
        except ComposeError:
            cited = None        # the citation moved: the record stands alone
        if isinstance(cited, CitedPair):
            _pair_unchanged(cited, provenance, citation)
    # NO `prior_positions` HERE, and that is not an omission: this
    # rebuilds from a junction that was already composed, and the
    # geometry the relaxation started from is not part of the record --
    # what its checks said then is (`warnings`, said by
    # `junction_said`).
    elec_l, elec_r = _extract_and_gate_electrodes(dev)
    deck_text = read_deck(deck_path) if kind == CitedRun.kind else None
    return ComposedJunction(
        junction=dev,
        relaxed=None,
        electrode_left=elec_l,
        electrode_right=elec_r,
        deck_text=deck_text,
        provenance=provenance,
    )
