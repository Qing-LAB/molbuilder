"""molbuilder.script_emit — writes the script-contract blocks.

**One format, its grammar below.**  This module writes the reserved blocks
(PROVENANCE / BENCH-MARKS / ATOM-METADATA / USER-CUSTOM); their
grammar and their readers are `deck_record`'s, because a job and the floors
below this one read them.  It reads back only the person's own zones -- a
deck's one, a run script's two (:data:`USER_ZONES`) -- to carry them across
a generation.  `parse/`'s registry answers *"which parser
handles this file?"* for FOREIGN formats; these blocks are molbuilder's own, and
every caller already knows which block it wants.
`execution/job-contracts.md` § 3.1 owns the grammar.

Public surface
--------------

* The block grammar and every block's reader are
  :mod:`molbuilder.deck_record`'s, which this module imports.
* Bench declarations — :class:`BenchField`; each engine's fields are its
  own deck writer's (SIESTA's ``siesta.input.bench_fields``, built from the
  catalogue).
* Block emitters — :func:`emit_provenance`,
  :func:`emit_bench_marks`, :func:`emit_atom_metadata`,
  :func:`emit_user_custom_placeholder`.
* USER-CUSTOM round-trip — :func:`replace_user_custom_inner`,
  :func:`merge_user_custom_from_target`.
* Provenance helpers — :func:`molbuilder_git_sha`,
  :func:`generated_at_now`.

Pure functions (no I/O) except :func:`molbuilder_git_sha` (one
``git rev-parse`` subprocess) and
:func:`merge_user_custom_from_target` (reads the existing target
file).  Callers stitch block strings together themselves.
"""

from __future__ import annotations

import json
import subprocess
import dataclasses as _dataclasses
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import (TYPE_CHECKING, Any, Callable, Dict, List, Mapping,
                    Optional, Sequence, Tuple)

# The HOOK BOUNDARY (`script-preparation.md` § 4.5).  A real import, not a
# TYPE_CHECKING one: this is called, not annotated.  `issues` is L1 and
# imports nothing, so there is no cycle to worry about.
from .issues import calling as _calling
from . import runfiles as _rf
# THE BLOCK GRAMMAR IS `deck_record`'s -- the names, the fences, the readers --
# which this module writes with.  It lives below this one because a job reads
# blocks beside itself, where this module (whose bench declarations are built
# against the template at import) cannot be imported.
from .deck_record import (BLOCK_ATOM_METADATA, BLOCK_BENCH_MARKS,
                          BLOCK_ENGINE_OFFSET,
                          BLOCK_PROVENANCE, BLOCK_USER_BEFORE_ENGINE,
                          BLOCK_USER_CUSTOM, BLOCK_VIBRATION,
                          PARAMETER_ROW_PREFIX, PARAMETERS_KEY, fence,
                          begin_marker, end_marker)

if TYPE_CHECKING:                       # annotations only -- `issues`
    from .issues import Issue           # is L1 and imports nothing


# ---- The effective-parameters block's rows (`model/parse.md` § 5d.3a) --------
#
# ONE FORMAT, BOTH ENGINES (§ 1a): a row per catalogue item, ``[item, default,
# asked, used]`` as one JSON array after
# :data:`deck_record.PARAMETER_ROW_PREFIX`, which reads them.  JSON so a blank
# value, or one with spaces, cannot shift a column.  ``None`` is "this writer
# cannot know": SIESTA's wrapper prints its rows before SIESTA has started, so
# it states the default and leaves ``asked`` to the deck and ``used`` to
# SIESTA's own fdf log; PySCF's deck states all three, the last read off the
# live objects.

#: The block's first line, saying what each row's four columns are -- the
#: block's prose, which its reader skips (`deck_record.read_parameters_fence`).
PARAMETER_COLUMNS_LINE = (
    PARAMETER_ROW_PREFIX + "each row: item, catalogue default, asked (the "
    "deck), used (the engine) -- null: not known when this was written")


def parameter_row(item: str, default: Any = None, asked: Any = None,
                  used: Any = None) -> str:
    """One row of the block, as a writer prints it at render time."""
    return PARAMETER_ROW_PREFIX + json.dumps([item, default, asked, used],
                                             default=repr)


# --------------------------------------------------------------------- #
#  BENCH-MARKS field declarations                                       #
# --------------------------------------------------------------------- #


#: The declaration line's ``type`` vocabulary is `template.TYPES`, narrowed.
#:
#: ``pow2`` stays BENCH-MARKS-only: it is a constraint a benchmark puts on an
#: override, not a type any config field has.
#:
#: **WHY A SHAPE CANNOT BE DECLARED TO A HARNESS**, keyed by the type and
#: DERIVED from `template.TYPES` rather than re-typed beside it: there is one
#: vocabulary, and this says which members of it a benchmark may be told
#: about.
_NOT_BENCHMARKABLE = {
    "int3":    "a shape, not a knob -- a harness has no ordering to sweep",
    "float3":  "same",
    "strlist": "a list has no single value to vary",
    "intlist": "same",
    "text":    "verbatim engine text, copied rather than chosen",
    "bool":    "on/off is a FAMILY of runs, not a knob to optimise -- and the "
               "one live case, `use_gpu`, is the person's choice and never an "
               "override a tool may make",
}


def benchmark_declarable_types() -> Tuple[str, ...]:
    """The types a BENCH-MARKS ``field`` line may carry.

    **One vocabulary, narrowed by a stated rule.**  A benchmark turns a knob
    and times the result, so it can be told about a scalar it can vary --
    a number, a bounded number, or a choice from a closed set.  Everything
    `_NOT_BENCHMARKABLE` names is a shape or a family instead, with its reason
    beside it.

    Derived from ``template.TYPES`` at call time (both modules are L2 and
    neither imports the other at module scope; the lazy import keeps it that
    way).  So a type added to the catalogue is a type this rule answers for
    automatically.

    ⚠ ``str`` survives the rule and is declared by no ``field`` line either.
    A free string has no ordering, so no harness can sweep one -- but
    `job-contracts.md` § 3.3 names it among the five this block accepts, and
    overturning that is a contract change rather than a code one.  Recorded
    here so the next narrowing starts from the document.
    """
    from .template import TYPES
    return tuple(t for t in TYPES if t not in _NOT_BENCHMARKABLE)


@dataclass(frozen=True)
class BenchField:
    """Declaration of one overridable parameter — `job-contracts.md § 3.3`.

    Per the contract: tools may override this field; the anchor locates the
    override site in ENGINE BODY by greping for the start of a code line.

    ``optional`` marks a field whose **unset** state is real and distinct from
    every value it could hold (``Optional[int]`` and friends). Without it a reader cannot tell "the user left this
    alone" from "the user chose the default", and those mean different things
    to an engine that omits the line entirely for the first.
    """
    name: str                                 # human-readable label
    anchor: str                               # what a tool greps for in engine body
    type_: str                                # benchmark_declarable_types()
    range_: Optional[Tuple[float, float]] = None
    unit: Optional[str] = None
    group: Optional[str] = None               # the catalogue's group
    choices: Optional[Tuple[str, ...]] = None  # the enum's members
    optional: bool = False                    # unset is a distinct state

    def __post_init__(self) -> None:
        _legal = benchmark_declarable_types()
        if self.type_ not in _legal:
            raise ValueError(
                f"field {self.name!r}: type {self.type_!r} is not one of "
                f"{', '.join(_legal)}. A field "
                "whose type has no name cannot be read back, so the type is "
                "added to the grammar rather than left off the declaration.")


# --------------------------------------------------------------------- #
#  Block emitters                                                       #
# --------------------------------------------------------------------- #


def emit_provenance(generator_version: str,
                    generated_at: str,
                    resolved_defaults: Optional[Dict[str, str]] = None,
                    engine: Optional[str] = None,
                    parameters: Optional[Sequence[Tuple[str, str]]] = None,
                    parameters_unrecorded: bool = False) -> str:
    """Emit the PROVENANCE block.

    ``resolved_defaults`` is a flat dict of "field -> description";
    e.g. {"BlockSize": "auto -> 256 (10 * 212 atoms / mpi_np)"}.
    Caller decides what to include.  The block has no version tag
    (per the contract — keys are additive and forward-compatible).

    ``engine`` is WHICH ENGINE THIS DECK IS FOR, and it leads the block
    because it is what a reader asks first.  Generation is the only
    moment that answer is certain -- ``DeckSpec.engine`` chose the
    catalogue rows and the layout that produced the body -- and § 3
    exists precisely because the file then gets copied away from
    everything that knew.  Consumers read it back through
    ``running-a-job.md`` § 4.2's resolution order.  Optional so the
    signature stays additive; a caller with nothing to declare emits
    the block exactly as before.

    ``parameters`` is WHO SET EACH VALUE THE DECK IS RENDERED FROM, as
    ``(item, who)`` rows (`job-contracts.md` § 3.2, `engines/template.md`
    § 6.6 obligation 5) -- ``resolve``'s ``deck_sources``, each by the
    template's own name for it.  A deck rendered without them says so
    (``parameters_unrecorded``); a run script, which renders from no item,
    carries neither.
    """
    out: List[str] = [begin_marker(BLOCK_PROVENANCE)]
    if engine:
        out.append(f"#   engine               {engine}")
    out.append(f"#   generator-version    {generator_version}")
    out.append(f"#   generated-at         {generated_at}")
    if parameters:
        out.append(f"#   {PARAMETERS_KEY}:          who set each value this "
                   f"deck is rendered from")
        w_name = max(len(r[0]) for r in parameters)
        for name, who in parameters:
            out.append(f"#     {name:<{w_name}}  {who}")
    elif parameters_unrecorded:
        out.append(f"#   {PARAMETERS_KEY}:          not recorded -- this "
                   f"deck was rendered without the description's record of "
                   f"who set each value")
    if resolved_defaults:
        out.append("#   resolved-defaults:")
        max_key = max(len(k) for k in resolved_defaults.keys())
        for key in sorted(resolved_defaults.keys()):
            out.append(f"#     {key:<{max_key}}  {resolved_defaults[key]}")
    out.append(end_marker(BLOCK_PROVENANCE))
    return "\n".join(out)


def emit_bench_marks(metadata: Dict[str, Any],
                     fields: List[BenchField],
                     defaults: Dict[str, Any]) -> str:
    """Emit the BENCH-MARKS block.

    ``metadata`` — informational top-level keys (n_atoms,
        n_orbitals_est, gpu_mode, numa_pin, ...).
    ``fields`` — field declarations (per-engine static list).
    ``defaults`` — name → resolved default value at generation time;
        appended to the field line as ``default=...``.
    """
    out: List[str] = [begin_marker(BLOCK_BENCH_MARKS)]
    out.append("#   version v1")
    if metadata:
        max_key = max(len(k) for k in metadata.keys())
        for key in metadata.keys():
            out.append(f"#   {key:<{max_key}}  {metadata[key]}")
        out.append("#")
    # Through decl_line -- THE one renderer (R11), so choices/optional/group
    # reach a bench tool.
    for f in fields:
        out.append(decl_line(
            f, default=(defaults[f.name]
                        if f.name in defaults
                        and defaults[f.name] is not None else None)))
    out.append(end_marker(BLOCK_BENCH_MARKS))
    return "\n".join(out)


def decl_line(f: "BenchField", *, default=None) -> str:
    """Render one ``field …`` declaration line — `job-contracts.md § 3.3`/§ 3.7.

    **One renderer**, so a declaration line has one dialect.
    """
    line = f"#   field {f.name}  anchor={f.anchor}  type={f.type_}"
    if f.range_ is not None:
        line += f"  range=[{f.range_[0]},{f.range_[1]}]"
    if f.unit:
        line += f"  unit={f.unit}"
    if f.choices:
        line += f"  choices={'|'.join(f.choices)}"
    if f.optional:
        line += "  optional=true"
    if f.group:
        line += f"  group={f.group}"
    if default is not None:
        line += f"  default={_scalar(default)}"
    return line


def _scalar(v) -> str:
    """A value as one unambiguous token — no spaces, so the declaration line
    stays splittable on whitespace by the reader."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return ",".join(_scalar(x) for x in v)
    return str(v)


def emit_atom_metadata(struct: Any,
                       created_by: str = "molbuilder",
                       created_at: Optional[str] = None) -> str:
    """Emit the ATOM-METADATA block of ``struct``, the structure the deck is
    written from -- **every deck's** (`model/atom-index.md` § 5; the user,
    2026-10-23: "every deck writes its block"): its ``n_atoms_total`` is the
    count every atom index map of its run is made from, its ``atom_order`` the
    run's order record, ``null`` in the user order -- a structure with nothing
    else to say still states its atoms.

    This is **data-model persistence** (``model/structure-annotations.md`` § 4a) — the
    script's engine-agnostic, round-trippable copy of the structure's
    metadata, the same shape as the ``.molstruct.json`` sidecar.  It is NOT
    engine setup (frozen -> Geometry.Constraints etc. is a separate
    translation, § 4).

    **Every metadata field but the box** (``structure.ATOM_METADATA_FIELDS``;
    the box is the ENGINE-OFFSET block's), as the structure's one serialiser
    states it (``metadata_to_dict``) -- spread, not re-listed, so a field the
    structure gains reaches the deck with no edit here: the label store, the
    reserved ``frozen_atoms`` among the rest; the channels; the named values
    (a deck is one frame, so its own and its frame's rows); and the order
    record of a structure in an engine's order (``model/atom-index.md`` § 4.2,
    I5), ``null`` in the user order.  Atom indices are 0-based, as in the
    sidecar and the ``Structure``.
    """
    # THE RECORD, BUILT BY THE SIDECAR'S OWN MODULE -- the sidecar's shape and
    # version, the structure's own serialiser spread (`model/structure.md`
    # § 0.1): two builders of one format is the drift this block exists to
    # avoid.
    from molbuilder.sidecars import molstruct
    payload = molstruct.atom_metadata_record(struct, created_by=created_by,
                                             created_at=created_at)
    return _json_block(BLOCK_ATOM_METADATA,
                       f"molstruct-json/v{molstruct.SCHEMA_VERSION}", payload)


def emit_engine_offset(frame: Any, axis_kind: Any) -> str:
    """The ENGINE-OFFSET block: where this deck's atoms were placed, in
    neutral terms (`model/structure-periodicity.md` § 6.0) -- the cell, the
    correction added to the design coordinates (``applied_offset``), the axis
    kinds, and whether that correction was the structure's own (``stated``) or
    the rule's.  The coordinates the deck writes carry no offset of their own:
    design + applied_offset == these, the invariant.

    Written for EVERY deck, labelled or not, as ATOM-METADATA is: this is a
    fact about the emission -- the provenance § 6.1 clause 5 promises -- and
    it is what a reader of the run asks instead of deriving a corner of its
    own.
    """
    # AT 8 DECIMALS -- inside every tolerance, the coordinates being written
    # to 8 (PySCF) or 10 (SIESTA and the transport rungs) -- and never -0.0.  A re-prep that reloads the composed junction
    # moves the tenth digit (2.849999999902925 then 2.8499999999983694,
    # measured 2026-09-25), and full precision made the gate's "same
    # calculation" refuse a re-prepared seed whose coordinates were identical.
    def _num(v):
        return round(float(v), 8) + 0.0
    payload: Dict[str, Any] = {
        "applied_offset": [_num(v) for v in frame.applied_offset],
        "cell": [[_num(x) for x in row] for row in frame.cell],
        "axis_kind": [str(k) for k in axis_kind],
        # The structure's own offset (a person's origin, an engine's 0), or
        # the rule's -- § 6.0, *A stated offset*.
        "stated": bool(getattr(frame, "stated", False)),
    }
    return _json_block(BLOCK_ENGINE_OFFSET, "molbuilder-engine-offset/v1",
                       payload)


def emit_vibration_record(payload: Mapping[str, Any]) -> str:
    """The VIBRATION block, format v7: the facts a SIESTA force-constant
    run's finish reads that no SIESTA keyword states (`engines/vibration.md`
    § 5.3, § 5.5, `engines/vibration-siesta-run.md` § 4)
    -- ``force_criterion_ev_ang`` (the tolerance
    the reference geometry is relaxed to, `prep`'s), ``temperature_K`` (the
    thermochemistry's, from the template), ``already_relaxed`` (the
    person's statement, as made), ``masses_amu`` (every atom's mass in the
    deck's order, stated by `prep`, I3) and ``raman`` (*Raman for*, as the
    optical phase applies it -- ``None`` with Compute Raman off -- and its
    Raman step, ``step_rule`` and ``zero_point_fraction``), and the
    structure's ``title``, ``identity`` columns and notes (``info``).  Written by the framework
    from :attr:`DeckSpec.vibration`; read back by
    `deck_record.extract_vibration_record`, beside the job as on the host."""
    return _json_block(BLOCK_VIBRATION, "molbuilder-vibration/v7",
                       dict(payload))


def _json_block(name: str, format_line: str, payload: Dict[str, Any]) -> str:
    """A JSON block's framing, as its one reader reads it back
    (`deck_record.read_json_block`): the fences, the format line and the JSON
    one top-level key a line."""
    return "\n".join((begin_marker(name), f"# format: {format_line}",
                      *(f"# {line}" for line in _compact_json_lines(payload)),
                      end_marker(name)))


#: The characters ``json.dumps(ensure_ascii=False)`` writes raw and
#: ``str.splitlines`` -- every block reader's -- breaks a line at, each with
#: its JSON escape: the line and paragraph separators and NEL.
_LINE_BREAKS_JSON_WRITES_RAW = (("\u2028", "\\u2028"), ("\u2029", "\\u2029"),
                            ("\u0085", "\\u0085"))


def _compact_json_lines(payload: Dict[str, Any]) -> List[str]:
    """The payload as JSON, ONE LINE PER TOP-LEVEL KEY.

    WHY NOT ``indent=2``.  Indented JSON puts every array element on its own
    line, and these arrays are ATOM INDEX LISTS.  A junction with 100 atoms in
    each electrode and 50 frozen produced a ~280-line comment block, and the
    whole of it sat between the reader and the physics.  A generated input is
    read by scientists checking the science; the machine record should not be
    the first three screens of it.

    WHY NOT ONE LONG LINE EITHER.  Fully compact JSON is one unbroken ~1500
    character line: small, and unreadable and undiffable.  Per top-level key is
    the middle -- eight or nine lines, each naming what it holds, and a changed
    region shows up as a one-line diff instead of a moved block.

    WHY IT WRAPS ONLY AT KEYS.  The reader rejoins these lines and parses the
    result, so a break may never fall inside a string literal -- wrapping at a
    fixed column could split a hash and produce JSON that cannot be read back.
    Breaking only between top-level keys cannot: a key boundary is always
    outside a string.  And no line breaks inside one either: the three
    separators JSON leaves raw and a line reader breaks at
    (:data:`_LINE_BREAKS_JSON_WRITES_RAW`) are written as escapes -- a title or
    a note pasted with one had made the block unreadable.
    """
    keys = list(payload)
    lines: List[str] = ["{"]
    for i, key in enumerate(keys):
        value = json.dumps(payload[key], separators=(",", ":"),
                           ensure_ascii=False)
        for raw, escaped in _LINE_BREAKS_JSON_WRITES_RAW:
            value = value.replace(raw, escaped)
        comma = "," if i < len(keys) - 1 else ""
        lines.append(f'  {json.dumps(key, ensure_ascii=False)}:{value}{comma}')
    lines.append("}")
    return lines


def machine_record_banner() -> str:
    """The line between the science and molbuilder's own record.

    Everything above it is the calculation: a scientist reads it, edits it, and
    it is the reason the file exists.  Everything below is how molbuilder reads
    the file BACK -- provenance, the benchmarking anchors, and the per-atom
    labels that reconstruct the structure.  Those are data, not
    settings, and hand-editing them does not change the calculation; it makes
    the file unreadable to the tool that wrote it.

    So it is marked, loudly, and placed at the END: a generated input opens on
    the physics.
    """
    rule = "# " + "=" * 70
    return "\n".join([
        rule,
        "#  MOLBUILDER RECORD -- everything below this line is written and read",
        "#  by molbuilder, and is NOT part of the calculation.",
        "#",
        "#  Do not hand-edit it.  Each section is fenced by its own",
        "#  '=== molbuilder <name> BEGIN/END ===' markers; edits inside those",
        "#  fences are either overwritten on the next generation or make the",
        "#  file unreadable, and neither is announced.",
        "#",
        "#  To change what is here, change the structure and generate again.",
        rule,
    ])


#: THE ZONES OF A PERSON'S OWN LINES a generated file may carry, each found
#: by its own markers and carried across a generation on its own
#: (`execution/job-contracts.md` § 3.5): every file's ``user-custom``, and
#: the run script's zone before its engine.
USER_ZONES = (BLOCK_USER_CUSTOM, BLOCK_USER_BEFORE_ENGINE)


def emit_user_custom_placeholder(zone: str = BLOCK_USER_CUSTOM,
                                 says=("Your own additions go here.  molbuilder will preserve",
                                       "this section verbatim across regenerations.")) -> str:
    """The empty zone ``zone`` emitted on every fresh generation, ``says``
    its lines of comment -- what the zone is for, where it sits.

    The round-trip (:func:`merge_user_custom_from_target`) replaces
    this placeholder with the existing target file's zone content, line for
    line, across regenerations.
    """
    return "\n".join([begin_marker(zone), *("# " + line for line in says),
                      end_marker(zone)])


# --------------------------------------------------------------------- #
#  Git / time helpers                                                   #
# --------------------------------------------------------------------- #


def generator_version() -> str:
    """What every deck and run script records as ``generator-version``:
    molbuilder's version and the git commit -- ``2.0.0 (git eecc65ea)``
    (`execution/job-contracts.md` § 3.2).  The version is what a later molbuilder
    compares (`process/conventions.md` § 2a); the commit says
    which build, where the repository is at hand."""
    from . import __version__
    return f"{__version__} ({molbuilder_git_sha()})"


def molbuilder_git_sha() -> str:
    """Return the molbuilder git SHA (short form), or ``"unknown"``.

    Best-effort: 2 s subprocess timeout, returns ``"unknown"`` on any
    failure (no git, not a repo, stdin closed in a packaged install).
    Caller may also pass a literal SHA from elsewhere if a more
    authoritative source exists.
    """
    try:
        # Resolve repo root via this file's path (works under both
        # editable and packaged installs as long as the source is
        # actually present).
        from molbuilder import repo_root as _repo_root   # A11: one owner
        repo_root = _repo_root()
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            timeout=2.0,
            stderr=subprocess.DEVNULL,
        )
        return f"git {out.decode('ascii').strip()}"
    except Exception:  # noqa: BLE001 — best-effort metadata
        return "unknown"


def generated_at_now() -> str:
    """ISO-8601 timestamp with timezone, seconds precision."""
    return datetime.now().astimezone().isoformat(timespec='seconds')


__all__ = [
    "benchmark_declarable_types", "decl_line", "deck_note",
    # Bench declarations
    "BenchField",
    # Emitters
    "emit_provenance", "emit_bench_marks",
    "write_validation_report",
    "emit_atom_metadata", "emit_user_custom_placeholder",
    # An item nobody set, said where its line would be
    "not_set_line",
    # USER-CUSTOM round-trip
    "replace_user_custom_inner", "merge_user_custom_from_target",
    # Git / time
    "molbuilder_git_sha", "generator_version", "generated_at_now",
]


# --------------------------------------------------------------------- #
#  deck_note -- an item's note comes from the CATALOGUE, for EVERY engine #
#                                                                        #
#  `engines/template.md` § 1.0 says the template exists because an engine #
#  input "cannot be read without knowing the engine -- there is nowhere   #
#  in the file to say what it is, what it is measured in, or what a       #
#  sensible value looks like."  Two homes for one explanation drift, so   #
#  the deck's note is the catalogue's.                                    #
#                                                                        #
#  It lives HERE, not in one engine, because § 2 of `engines/overview.md` #
#  makes this module the shared script-contract wrapper both emitters     #
#  call, and because the note is per-ITEM: an item may serve one engine   #
#  or several, so the lookup takes the ENGINE (`_declaration`, over      #
#  `template.one`): an item not for this engine and a name the catalogue  #
#  never had both answer None -- the doors are asked catalogue names.    #
# --------------------------------------------------------------------- #


def deck_note(item_name, engine, *lead, extra=()):
    """One item's catalogue note as deck comment lines: ``["", "# ...", ...]``.

    *engine* is required and is not decoration: an item may declare
    ``engines`` and a note pulled without it would put another engine's
    guidance in this deck.  An item that does not apply here yields NO
    comment rather than a wrong one.

    *lead* is an optional first line naming the keyword, for a reader
    scanning the file.  *extra* carries lines that are the EMITTER's own --
    how THIS deck wires the value -- which do not belong in a catalogue
    whose help is engine-agnostic and is also shown on a form.

    Prose is re-flowed to the deck's width; an INDENTED line is copied
    verbatim with its relative indent, because several items carry a
    hand-aligned tier ladder and re-flowing that destroys the alignment
    that makes it a table.  One source line is one paragraph: the
    catalogue writes help with a hard newline between thoughts.
    """
    import textwrap
    it = _declaration(item_name, engine)
    out = [""]
    for ln in lead:
        out.append("# %s" % ln)
    if it is not None and (it.help or "").strip():
        para = []

        def _flush():
            if para:
                for ln in textwrap.wrap(" ".join(para), width=66):
                    out.append(("# %s" % ln).rstrip())
                para.clear()

        for raw in it.help.strip().splitlines():
            if not raw.strip():
                _flush(); out.append("#")
            elif raw[:1].isspace():
                # An indented line is a LADDER ROW.  Its own indent is kept so
                # the column survives, and a long row is wrapped with a hanging
                # indent rather than left at 180 characters -- verbatim was
                # right for "150   screening" and wrong for a bullet carrying a
                # sentence.
                _flush()
                lead = raw[: len(raw) - len(raw.lstrip())]
                for w in textwrap.wrap(raw.strip(), width=66,
                                       initial_indent=lead,
                                       subsequent_indent=lead + "    "):
                    out.append(("# %s" % w).rstrip())
            else:
                para.append(raw.strip()); _flush()
        _flush()
    out.extend(("# %s" % ln).rstrip() for ln in extra)
    return out if len(out) > 1 else []


# --------------------------------------------------------------------- #
#  § 8.0's read API, for a GENERATOR — one door per parameter           #
# --------------------------------------------------------------------- #

@dataclass(frozen=True)
class Parameter:
    """What a script writer may ask about ONE parameter of the calculation
    it is writing.

    **Why this exists.** A generator legitimately owns its own logic — which
    parameters to write, in what order, with what checks. What it must never
    own is the *information*: what a parameter declares, what this
    calculation resolved it to, and which engine keywords it therefore
    writes.

    So: one object, one question per attribute, and the catalogue is the
    declaration behind all of them.
    """

    #: The item's name in the catalogue (``restart``, ``mesh_cutoff``).
    name: str
    #: Which engine is asking — an item that does not apply to it answers
    #: EMPTY rather than handing over another engine's guidance.
    engine: str
    #: The catalogue's declaration, or ``None`` when this engine has no such
    #: item (or the catalogue none of that name: :func:`_declaration`).
    #: Callers test :attr:`known` rather than this.
    declaration: Any = None
    #: What THIS calculation resolved it to, when the caller supplied a
    #: config or a rendered deck to read it from; ``None`` when unknown.
    value: Any = None

    @property
    def known(self) -> bool:
        """Whether the catalogue declares this item for this engine."""
        return self.declaration is not None

    @property
    def writes(self) -> Tuple[str, ...]:
        """The engine keywords this parameter puts in the deck.

        ``expands`` when it writes several (``restart`` →
        ``DM.UseSaveDM`` / ``MD.UseSaveXV`` / ``MD.UseSaveCG``), the single
        ``anchor`` when it writes one, and empty when it writes none — a
        wrapper-only knob, or one whose effect is generated control flow.
        A generator asks here and there is nothing to keep in step.
        """
        if not self.known:
            return ()
        if self.declaration.expands:
            return tuple(self.declaration.expands)
        return (self.declaration.anchor,) if self.declaration.anchor else ()

    def note(self, *lead, extra=()) -> List[str]:
        """This parameter's own note, as deck comment lines.

        The same rendering as :func:`deck_note` — one implementation.
        """
        return deck_note(self.name, self.engine, *lead, extra=extra)


_UNSET = object()


def _declaration(name: str, engine: str):
    """The catalogue's declaration of item ``name`` for ``engine``, or
    ``None`` -- where that engine has no such item, and for a name the
    catalogue never had (the doors below are asked catalogue names) -- the
    one lookup they make (:func:`deck_note`, :func:`parameter`,
    :func:`deck_values`)."""
    from . import template as _T
    try:
        return _T.one(_T.catalogue(), name, engine=engine)
    except KeyError:
        return None


def declarations(engine: str = None, *, calculation: str = None,
                 stage: str = None, role: str = None):
    """Every item the catalogue declares, for one engine — the LIST door.

    ``calculation`` narrows it to the items a run of that kind can carry, and
    ``stage`` — the rung's stage token, ``05_transmission`` — to those the
    rung reads, and ``role`` to those the one role a point of it plays reads
    (a SIESTA vibration's phase), by the one rule (`template.reads`): what the run script's
    record of what the engine will read lists, and what its reader reads
    back (`model/parse.md` § 5d.3).  A token that names no stage is refused:
    a record listing every item would say the rung reads what it does not.

    :func:`parameter` answers about one item by name; this answers *which items
    are there*, which is the question a record of the whole configuration asks.

    **It exists so that nothing outside this module loads the catalogue.**  A
    caller that holds the catalogue object can ask it anything, including things the read API deliberately does not
    offer, and that is how a second way of reading a declaration starts.
    """
    from . import template as _T
    items = _T.select(_T.catalogue(), engine=engine, calculation=calculation)
    if stage is None:
        return list(items)
    from .identity import parse_token
    token = parse_token(stage)
    if token is None or calculation is None:
        # A CALLER'S MISTAKE, never a file's: a TypeError, so no reader that
        # reads ValueError as "unreadable" absorbs it.
        raise TypeError(
            f"which items stage {stage!r} reads is asked with its stage token "
            f"(<NN>_<name>) and its calculation's kind (template.reads)")
    return [it for it in items
            if _T.reads(it, engine, calculation, token[1], role=role)]


def parameter(name: str, engine: str, *, config=None,
              deck_text: str = None, value=_UNSET) -> "Parameter":
    """The ONE door a script writer opens to ask about a parameter.

    ``config`` is the resolved engine config — the answer a writer has BEFORE
    it renders. ``deck_text`` is a rendered deck — the answer a writer has
    AFTER, and the one the *wrapper* generator must use, because the wrapper
    ships beside a finished deck and the deck is what the engine obeys. Both
    resolve through the same declaration, so the two moments cannot disagree
    about what a parameter is; they can only differ about what it says, which
    is the real question and the one worth being able to ask.

    Neither given, the Parameter still answers :attr:`writes` and
    :meth:`note` — the declaration alone.  What nobody's statement means for
    a calculation is the one default, `template.default_of`, asked with its
    kind.
    """
    decl = _declaration(name, engine)
    if value is not _UNSET:
        # A DERIVED value -- one the engine worked out rather than one a field
        # answers.  A block size computed from this deck's rank count is nobody's
        # config field, and without this door every such value would fall to the
        # engine's free-form body, where the note-with-the-value rule cannot
        # reach it (script-preparation.md 4.2a).  The declaration, the range and
        # the note still come from the catalogue; only the number is the
        # caller's.
        return Parameter(name=name, engine=engine, declaration=decl, value=value)
    unread = Parameter(name=name, engine=engine, declaration=decl)
    resolved = None
    if decl is not None and config is not None:
        resolved = getattr(config, name, None)
    elif decl is not None and deck_text is not None:
        resolved = _deck_answer(unread, deck_text)
    return Parameter(name=name, engine=engine, declaration=decl, value=resolved)


def not_set_line(param: "Parameter", keyword: str = "") -> str:
    """The line an item writes when nobody set it and the engine's own default
    applies -- ``# <keyword> not written: <not_set>``, where its line would be
    (`engines/template.md` § 6.6 obligation 4): no value reaches the engine by
    omission.  ``#`` opens a comment in both engines' decks, an fdf line and a
    Python one.  The words are the item's own ``not_set``; an item meeting this
    state without one is refused, since the deck would leave the engine's
    default unsaid.  ``keyword`` names it where the item writes no keyword of
    its own -- an argument of another call, PySCF's ``auxbasis``."""
    decl = param.declaration
    said = getattr(decl, "not_set", "") if decl is not None else ""
    if not said:
        raise ValueError(
            f"{param.name}: writes nothing here and declares no not_set, so "
            f"the deck cannot say which default the engine takes")
    key = keyword or (param.writes[0] if param.writes else param.name)
    return f"# {key} not written: {said}"


def _deck_answer(param: "Parameter", deck_text: str):
    """What a RENDERED deck says for this item, or ``None`` -- its first
    keyword's answer (:func:`_deck_answers`).

    An item that expands to several keywords answers with the FIRST of them:
    they are one field's expansion and a deck that disagreed with itself
    across them would be a defect of the writer, not a state to model.  A
    reader that needs each -- the run record's asked column (`model/parse.md`
    § 5d.3) -- asks :func:`deck_values`.
    """
    answers = _deck_answers(param, deck_text)
    return next(iter(answers.values()), None) if answers else None


def _deck_answers(param: "Parameter", deck_text: str) -> Dict[str, Any]:
    """``{keyword: value}`` for each keyword this item writes
    (:attr:`Parameter.writes`) that the deck
    carries, in the item's order -- ``{}`` for an engine whose deck states no
    keywords (a script's values are its own).

    Read through the engine's keyword reader, the one its record names
    (``keyword_reader`` -- SIESTA's fdf): it splits ``%block`` from the
    block's name, applies the keyword rule (fdf's: case and ``.`` / ``-`` /
    ``_`` insignificant) to that name alone, and keeps a block's BODY as its
    value.  First occurrence wins, as ``fdf_locate`` does.  **A scalar's value
    is the whole line after the keyword, unit included** -- ``200.0 Ry``, not
    ``200.0``.
    """
    keys, engine = param.writes, param.engine
    if not keys:
        return {}
    # `parse` imports THIS module (`parse/contract.py`), so the import is
    # function-level -- the same move that module makes in the other direction.
    from .engine_table import keywords
    kw = keywords(engine)
    if kw is None:
        return {}
    key_of = kw.key
    scalars, blocks = kw.read(deck_text)
    out: Dict[str, Any] = {}
    for key in keys:
        if key.lower().startswith("%block"):
            # A BLOCK'S VALUE IS ITS BODY.  There is no `key value` line to
            # take a second token from: on `%block kgrid_Monkhorst_Pack` that
            # token is the block's own NAME.
            body = blocks.get(key_of(key[len("%block"):].strip()))
            if body:
                out[key] = body
            continue
        toks = scalars.get(key_of(key))
        if toks is None:
            continue
        # A keyword present with no value is `.true.` to `fdf_boolean`.
        out[key] = " ".join(toks) if toks else ".true."
    return out


def deck_values(name: str, engine: str, deck_text: str) -> Dict[str, Any]:
    """``{keyword: value}`` -- what a rendered deck says for EACH keyword an
    item writes.  :func:`parameter`'s ``value`` is the first of them."""
    return _deck_answers(Parameter(name=name, engine=engine,
                                   declaration=_declaration(name, engine)),
                         deck_text)


def restart_group(engine: str, deck_text: str
                  ) -> Optional[Dict[str, bool]]:
    """A deck's RESTART GROUP -- ``{keyword: reads}`` for each keyword the
    catalogue's ``restart`` item writes (its ``expands``) that the deck
    states, spelled as the catalogue spells it and read as the deck's
    keywords read a switch (its engine's keyword reader's ``true``, `engine_table`);
    ``None`` for a script deck.  The ONE reader of whether a
    deck reads the state a run before it left: the run script's Mode line
    (`runwrap`) and a benchmark trial's cold check (`jobset.agreement`).
    First match wins, as the engine's reader does."""
    from .engine_table import keywords
    kw = keywords(engine)
    if kw is None:
        return None
    return {k: kw.true(str(v).split())
            for k, v in deck_values("restart", engine, deck_text).items()}


# --------------------------------------------------------------------- #
#  The step-3 runner — `execution/script-preparation.md` § 3 and § 4.2   #
#                                                                       #
#  The framework owns the ORDER of the sub-steps and the four that are   #
#  the same for every engine (validate · reader section · record ·       #
#  write) plus the frame of the fifth (check).  An engine answers two    #
#  doors and never sees a bare value to write, which is what makes       #
#  "a value is written with its reason" structural rather than a habit.  #
# --------------------------------------------------------------------- #


@dataclass(frozen=True)
class Section:
    """One titled run of parameters in a deck — the **layout, as data**.

    ``items`` are CATALOGUE NAMES, not engine keywords: the framework turns
    each into a :class:`Parameter` through :func:`parameter`, so the engine is
    handed the declaration and cannot emit the value without its note.

    Deck layout is engine knowledge and stays with the engine — but as a table
    rather than as control flow.  The catalogue's own ``group`` cannot serve
    here: its vocabulary is the FORM's (setup / stage / profile / budget /
    staging / output) and one group cuts across several deck sections --
    ``stage`` alone holds ``PAO.BasisSize``, ``MeshCutoff`` and
    ``DM.Tolerance``, which land in three different places in a deck.
    """
    title: str
    items: Tuple[str, ...]
    #: Lines that sit BETWEEN the heading and the values — the section's own
    #: explanation, in the engine's comment syntax.
    #:
    #: **It is here because that is where it goes in the deck.**
    #:
    #: Dropped with the notes when ``verbose`` is off: it is explanation, and
    #: that is what the quiet deck leaves out.
    note: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Block:
    """A part of a deck that no parameter models — **in layout order**.

    A cell, a coordinate table, a run loop, a post-processing template: things
    whose text the engine writes whole.  They are members of the layout rather
    than a separate door because **a deck interleaves them with its
    parameters** — SIESTA's cell sits between the exchange-correlation
    settings and the SCF ones, and a door appended after the sections could
    not put it there.

    ``render`` is ``(struct, cfg) -> str | None``, and ``None`` means *nothing
    to say for this configuration* — the same answer :meth:`DeckSpec.line`
    gives for a parameter, so conditionality is one idea in this framework and
    not two.  ``title`` names the block for a reader of the layout; a block
    writes its own headings, because what a free-form block looks like is the
    thing it is free about.
    """
    title: str
    render: Callable


@dataclass(frozen=True)
class DeckSpec:
    """Everything one engine supplies to the runner — § 4.2's TWO doors, and
    the values only this engine can put in the record.

    Everything NOT here is the framework's, and an engine that needs a third
    door is evidence the seam is wrong rather than a reason to add a callable.

    **Fourteen slots and two doors is not a contradiction.**  ``layout`` is
    door 1; ``line`` is door 2, with ``note_lead`` and ``section_title`` --
    how this engine writes a note and a heading in its own syntax;
    ``bench_marks`` and ``vibration`` are the VALUES for blocks the framework
    assembles; ``derived`` is W10's context; ``calculation`` and
    ``engine_frame`` are facts about this deck, ``validate_subject`` is what
    the settings gate judges, ``check_rules`` is what a finished deck of this
    engine must satisfy, ``finish`` is the bundle that finishes its run; and
    ``engine`` / ``created_by`` are names.  Only ``layout`` and ``line`` are
    asked at every item.

    **A form, not a function** (§ 4.3).  A function can only be called; a form
    can be READ -- which is what lets the framework work out what the deck was
    supposed to contain and compare that with the file, without the writer
    passing it a list to be believed.
    """
    #: Which engine's catalogue rows and notes to read.
    engine: str
    #: Door 1 — the deck's layout in order: :class:`Section` for parameters,
    #: :class:`Block` for the text no parameter models.  One ordered table,
    #: because a deck interleaves the two and an appended door could not.
    #:
    #: **Its MEMBERSHIP is settled here, when the spec is built** (§ 4.2, W9).
    #: A section that only some calculations have is left OUT for the others --
    #: ``spec_for`` holds ``(struct, cfg)`` and can answer that.  A section
    #: chosen inside a :class:`Block` instead is a section this table cannot
    #: name and :func:`render_deck` cannot collect from, and then the check
    #: gate has nothing to compare the file against.
    layout: Tuple[Any, ...]
    #: Door 2 — ``(Parameter) -> str | None``.  ``None`` means *not emitted
    #: for this configuration*, and that is the whole conditionality
    #: mechanism: ``MD.Steps`` under ``relax_type="none"`` simply returns None.
    line: Callable
    #: ``(struct, cfg) -> dict`` of :func:`emit_bench_marks` keyword
    #: arguments, or ``None`` for an engine that declares no anchors.
    bench_marks: Optional[Callable] = None
    #: **W10's one per-render context** — *what this deck derived* — carried on
    #: the form so it can be READ, not only closed over.
    #:
    #: Both engines keep exactly this dict: SIESTA fills it before the
    #: layout (its MEMBERSHIP depends on ``spin_fixed`` and ``relax_kind``),
    #: PySCF fills it as its blocks render.  W10 says *"every reader takes it whole"*; a reader that
    #: re-derived these numbers instead would be W10's forbidden second
    #: channel, so the context is exposed rather than re-computed.
    #:
    #: The framework never WRITES it and never branches on it — it is a value
    #: the form carries, like ``bench_marks``, not a door.
    derived: Mapping[str, Any] = _dataclasses.field(default_factory=dict)
    #: The described calculation KIND this deck renders — a FACT the
    #: settings gate reads (validate(..., calculation=…) composes the
    #: kind's science from it).  A fact, not a hook: the spec states
    #: what it is; the framework decides what that implies.  Every spec
    #: states it: a kind assumed would be judged by another kind's science.
    calculation: str = _dataclasses.field(kw_only=True)
    #: ``(text, struct, cfg) -> [Issue]`` — this engine's answer to *what must
    #: a finished deck of mine satisfy?*  Runs on the file as written.
    check_rules: Optional[Callable] = None
    #: ``(struct, cfg) -> (struct, kwargs)`` — WHAT the settings gate should
    #: judge, when that is not the structure as it arrived.  SIESTA places
    #: the coordinates in the cell (``cell.to_engine``) and resolves a box
    #: before writing, so the deck expresses coordinates the caller never
    #: handed in; judging the input would judge something nobody runs.
    #:
    #: **It exists so step 3.3 has ONE owner** (:func:`render_deck`).  The
    #: order is the framework's (§ 4.3); what the order is applied TO can be
    #: the engine's, and that is what this carries.
    validate_subject: Optional[Callable] = None
    #: How a section title is written as a comment.  **Neither shipped
    #: engine overrides this** -- both write `#` comments -- and that is
    #: worth knowing rather than assuming: the slot is unexercised, kept
    #: because the comment character is an engine's syntax and the next
    #: engine may not spell it this way.
    section_title: Callable = lambda title: f"# --- {title} ---"
    #: ``(Parameter) -> tuple[str, ...]`` — lines to head this parameter's note
    #: with.  SIESTA heads each with the keyword it writes, because its notes
    #: are long and the keyword otherwise arrives after them; PySCF's line sits
    #: right below a short note and needs no signpost.  Formatting is the
    #: engine's, so the choice is too.
    note_lead: Callable = lambda param: ()
    #: Recorded in ATOM-METADATA as the producer.
    created_by: str = "molbuilder"
    #: The frame this deck's atoms were placed with (`cell.to_engine`,
    #: `model/structure-periodicity.md` § 6.0).  Computed ONCE by the spec's
    #: builder and read by both its coordinate block and the ENGINE-OFFSET
    #: record, so the record states exactly what was written.
    engine_frame: Optional[Any] = None
    #: The VIBRATION block's payload (:func:`emit_vibration_record`): a VALUE
    #: for a block the framework assembles, like the bench marks'.  ``None``
    #: for every deck but a SIESTA force-constant one.
    vibration: Optional[Mapping[str, Any]] = None
    #: The bundle the job runs after its engine to FINISH the calculation --
    #: `runfiles.VIBRATION_BUNDLE` for a SIESTA force-constant deck, whose run
    #: leaves force constants and whose result the finish derives
    #: (`engines/vibration.md` § 5.5).  ``None`` when the engine's own run
    #: leaves the result.  A fact about this deck's run, read by `prep` onto
    #: the stage's job (`Job.finish`) and by nothing else.
    finish: Optional[str] = None
    #: THE PROGRAM THIS DECK IS READ BY, where it is not its engine's own --
    #: TBtrans, for a transport calculation's transmission deck
    #: (`engines/transport.md` § 6.1b) -- or ``None``.  Read by `prep` onto
    #: the stage's job (`Job.program`), as :attr:`finish` is.
    program: Optional[str] = None
    #: THE SCRATCH FOLDER THIS DECK'S RUN KEEPS, by its vocabulary's name --
    #: a transport device's, the leads' surface Green's functions
    #: (`engines/transport.md` § 2a.11) -- or ``None``.  Read by `prep` onto
    #: the stage's job (`Job.scratch_dir`).
    scratch_dir: Optional[str] = None


class RenderedDeck(str):
    """A deck's text, carrying what the parameters step says it emitted.

    ``emitted`` is what lets the **check** gate close its loop — the engine
    keywords the parameters step actually wrote, so the check can ask whether
    each one survived into the file rather than trusting that it did.  Without
    it that rule has no input and passes silently.

    **It IS the text**, a ``str`` subclass rather than a wrapper around one:
    a deck writer returns deck text (§ 4).  A caller that wants the text uses
    it as text; a caller that wants to close the loop reads ``.emitted``.

    ``findings`` carries step 3.3's verdict OUT, so the companion validation
    file can state what the checker said about this deck.  Those findings are
    produced before a line of text exists; the artifact gate's own findings
    arrive later, in
    :func:`prepare_deck`, and the file wants both — *"the final validation of
    the full script"* is the two halves together, not whichever one the caller
    happened to hold.
    """
    emitted: Tuple[str, ...]
    findings: Tuple["Issue", ...]

    def __new__(cls, text: str, emitted=(), findings=()) -> "RenderedDeck":
        self = super().__new__(cls, text)
        self.emitted = tuple(emitted)
        self.findings = tuple(findings)
        return self

    @property
    def text(self) -> str:
        """The deck, as a plain ``str``.  Named because the check gate and its
        tests read it that way, and because ``str(deck)`` at a call site reads
        as a conversion rather than as *the deck's text*."""
        return str(self)


#: What a deck says beside an item the rung fixes (`role`) -- the reader of
#: the deck learns it is not a setting before trying to change it.
#: Two lines, at the deck's note width (`deck_note` copies ``extra`` as is).
_FIXED_NOTE = ("Fixed by this stage -- not a setting: no template, override",
               "or pin changes it.")


def _render_sections(spec: "DeckSpec", cfg, *, verbose: bool = True,
                     log=None) -> Tuple[List[str], List[str]]:
    """The **parameters** sub-step: walk the layout, one Parameter at a time.

    Returns ``(lines, emitted)``.  A section whose parameters all decline to
    emit contributes no title either -- a heading over nothing is the block
    lying, the same rule the BENCH-MARKS defaults row follows.

    :class:`Block` members are SKIPPED here: they are text, and placing them
    in order is :func:`render_deck`'s job.

    **PRIVATE, and that is the point**: there is one walk, and no door for an
    engine to start a second one (`script-preparation.md` § 4.1).
    """
    out: List[str] = []
    emitted: List[str] = []
    for section in spec.layout:
        if isinstance(section, Block):
            continue          # a Block is text, not parameters -- render_deck
        body: List[str] = []
        # WHICH items spoke and which declined -- the log's business, and only
        # this walk knows.  A conditional item that quietly emitted nothing
        # looks exactly like one that was never in the layout, and telling
        # those apart is most of what a reader comes to the log for.
        spoke: List[str] = []
        silent: List[str] = []
        #: Items this KIND does not have -- distinguished from `silent`
        #: because "not in this calculation" and "declined for this
        #: configuration" are different answers and a reader needs both.
        other_kind: List[str] = []
        for name in section.items:
            param = parameter(name, spec.engine, config=cfg)
            # A SECTION IS A RUN OF CATALOGUE ITEMS (`script-preparation.md`
            # § 4.2): a name the catalogue does not declare for this engine
            # is the layout's own mistake, never a keyword declined -- handed
            # to `line`, it would answer None and the setting would drop from
            # every deck with nothing said.  Every deck walks here, so every
            # test that renders one checks every section it lists.
            if not param.known:
                raise LookupError(
                    f"the {spec.engine} deck's section {section.title!r} "
                    f"lists {name!r}, which the catalogue does not declare "
                    f"for {spec.engine} -- a mistake in the engine's layout.")
            # THE KIND GATE, and it belongs HERE because a Section is a table
            # of catalogue ITEM NAMES while which kinds an item belongs to is
            # the ITEM's own declaration (`engines/template.md` § 6.3's kind
            # protocol: `calculations = [...]`).  Without this the tag gated
            # only the FORM, so a section reused by a second kind dragged the
            # first kind's rows into its deck -- measured 2026-09-15, when
            # transport's seed reused OUTPUT_SECTION and emitted
            # `WriteMDhistory` and `WriteMDXmol` into a single-point NEGF
            # warm-up that has no trajectory to write.
            #
            # An untagged row belongs to every kind (`Item.carried_by`);
            # every spec names its kind (`DeckSpec.calculation`, no default).
            _decl = param.declaration
            if not _decl.carried_by(spec.calculation):
                other_kind.append(name)
                continue
            # ...and a ROLE item is written like any other: its value in the
            # config IS the rung's own answer, laid on last by `resolve`
            # (`engines/template.md` § 6.4), so the note says it is fixed
            # and nothing else differs.
            fixed = spec.calculation in _decl.role
            # EVERY ENGINE HOOK IS CALLED THROUGH THE BOUNDARY
            # (`script-preparation.md` § 4.5).  This walk is a walk over the
            # engine's functions, so an exception with no owner on it is the
            # ordinary failure here, not an exotic one.
            with _calling("line", engine=spec.engine,
                          where=f"item {name!r}"):
                text = spec.line(param)
            if text is None:
                silent.append(name)
                continue
            spoke.append(name)
            if verbose:
                with _calling("note_lead", engine=spec.engine,
                              where=f"item {name!r}"):
                    lead = spec.note_lead(param)
                body.extend(param.note(*lead,
                                       extra=_FIXED_NOTE if fixed else ()))
            body.append(text)
            # WHAT THIS PARAMETER PUT IN THE DECK -- the LINE, verbatim.
            #
            # Not the keyword.  A keyword search cannot tell a setting from a
            # READ of that setting, and a deck that is a program does both: the
            # effective-parameters record reads ``mf.conv_tol`` back to report
            # it (W8), and that read satisfied the gate for a
            # ``mf.conv_tol = …`` line a writer bug had dropped -- measured
            # 2026-08-19, deleting the setting left the deck passing.  Two
            # features cancelling: the record that makes a deck honest about
            # what the engine holds was what let a writer bug through.
            #
            # The line is exact evidence and needs no matching rules at all --
            # no case folding, no separator folding, no stripping comments or
            # (in a Python deck) string literals, and no deciding WHICH of an
            # item's declared keywords this run took.  The file is what molbuilder wrote moments
            # earlier, so a verbatim compare is the honest one.
            emitted.append(text)
        if body:
            out.append("")
            # A SECTION WITH NO TITLE GETS NO HEADING, and the engine is not
            # asked to spell one.
            with _calling("section_title", engine=spec.engine,
                          where=f"section {section.title!r}"):
                title = (spec.section_title(section.title)
                         if section.title else "")
            if title:
                out.append(title)
            # The section's own explanation, between the heading and the
            # values — where a reader of the deck needs it.
            if verbose:
                out.extend(section.note)
            out.extend(body)
        if log is not None:
            log.produced("Section", f"{section.title!r}  "
                                    f"{len(body)} lines  "
                                    f"{', '.join(spoke) or '(none)'}")
            if silent:
                log.note(f"declined for this configuration: "
                         f"{', '.join(silent)}")
            if other_kind:
                log.note(f"not items of calculation "
                         f"{spec.calculation!r}: {', '.join(other_kind)}")
    return out, emitted


def render_deck(spec: "DeckSpec", struct, cfg, *, stated,
                log=None, dest_dir=None,
                sources: Optional[Sequence[Tuple[str, str]]] = None
                ) -> "RenderedDeck":
    """Sub-steps **structure** through **record**, in that order.

    **The layout is walked in order**, and a member of it is either a
    :class:`Section` — parameters, through the engine's ``line`` — or a
    :class:`Block`, whose text the engine writes whole.  That is the deck's own
    shape: a cell sits between two runs of settings, a run loop after a third,
    and a framework that appended its free-form parts after the sections could
    describe neither engine's deck.

    The engine is asked for its layout and its syntax and nothing else; the
    reader's section, the record blocks and the banner are the framework's, so
    two engines cannot drift about what a generated file looks like below the
    science.

    ``dest_dir`` is the calculation folder the deck is prepared into, when
    there is one.  The settings gate reads from it what the run will open
    beside the deck -- the pseudopotentials -- rather than guessing at them.
    ``stated`` is the settings whose value the person stated, the gate's
    (`validation.validate`): a rung's ``ResolvedConfig.stated``.
    """
    # THE PERSON'S CHOICE, from the one config the deck is written from
    # (``verbose_comments``): the notes the framework writes follow it as
    # the engine's own lines do -- never a second switch of the writer's
    # (F12's review, D4: "Verbose inline comments" off still wrote every
    # note).
    verbose = bool(getattr(cfg, "verbose_comments", True))
    # STEP 3.3, HERE, AND ONLY HERE.  The gate belongs to rendering because
    # its whole job is to refuse before a line exists -- and every route that
    # produces deck text must be gated, not only the one that also writes.
    from .validation import report as _report, validate as _validate
    with _calling("validate_subject", engine=spec.engine):
        _subject, _kw = ((spec.validate_subject(struct, cfg))
                         if spec.validate_subject else (struct, {}))
    _issues = _validate(_subject, cfg, calculation=spec.calculation,
                        stated=stated, dest_dir=dest_dir, **_kw)
    if log is not None:
        log.step("STEP 3.3 · VALIDATE — the settings gate")
        log.received("subject", ("the spec's own subject" if spec.validate_subject
                                 else "the structure as it arrived")
                     + (f"  ({', '.join(sorted(_kw))})" if _kw else ""))
        log.produced("verdict",
                     f"{sum(1 for i in _issues if i.severity == 'error')} error, "
                     f"{sum(1 for i in _issues if i.severity != 'error')} warn")
        for i in _issues:
            log.note(f"{i.severity}: [{i.where}] {i.message}")
    # LOGGED BEFORE REPORTED: `report` raises on an error-severity issue, and
    # the verdict is in the log the steps hold up to that line.  A refused
    # prep writes no log (`script-preparation.md` § 4.5); its reasons are in
    # the refusal.
    _report(_issues)

    parts: List[str] = []
    emitted: List[str] = []
    if log is not None:
        log.step("STEP 3.6 · RENDER — walking the layout in order")
    for member in spec.layout:
        if isinstance(member, Block):
            with _calling("Block.render", engine=spec.engine,
                          where=f"block {member.title!r}"):
                text = member.render(struct, cfg)
            if log is not None:
                log.produced("Block", f"{member.title!r}  " + (
                    f"{len(text.splitlines())} lines" if text is not None
                    else "nothing to say for this configuration"))
            # ``None`` is *nothing to say*; ``""`` is a blank line the block
            # meant to write.  Testing truthiness conflates them, and a block
            # whose whole content is one blank line joins to "" -- so the
            # separator between two runs of settings would silently disappear.
            if text is not None:
                parts.append(text)
            continue
        lines, names = _render_sections(
            _dataclasses.replace(spec, layout=(member,)), cfg,
            verbose=verbose, log=log)
        parts.extend(lines)
        emitted.extend(names)
    science = "\n".join(parts)

    # AFTER THE WALK, because that is when both engines' context is complete:
    # SIESTA fills its own before the layout (membership depends on it), PySCF
    # fills part of it as its blocks render.  Printing at spec time would show
    # one engine's answers and an empty dict for the other.
    if log is not None and spec.derived:
        log.step("this deck's own derived context (W10)")
        for _k in sorted(spec.derived):
            log.chose(_k, spec.derived[_k], "derived from (struct, cfg)")

    # WHO SET EACH VALUE -- `resolve`'s rows, handed over by every road that
    # renders (`sources`; `job-contracts.md` § 3.2).  None handed is said,
    # never left blank.
    # ONE MOMENT FOR THE WRITE: the provenance and the atoms' record say
    # the same time.
    written_at = generated_at_now()
    record: List[str] = [emit_provenance(
        generator_version=generator_version(),
        generated_at=written_at,
        engine=spec.engine,
        parameters=sources,
        parameters_unrecorded=sources is None)]
    # NAMED AS THEY GO IN, not counted afterwards.  Re-deriving which blocks
    # a list of three strings holds is the guess this file exists to replace.
    in_record: List[str] = ["PROVENANCE"]
    if spec.bench_marks is not None:
        with _calling("bench_marks", engine=spec.engine):
            marks = spec.bench_marks(struct, cfg)
        if marks:
            record.append(emit_bench_marks(**marks))
            in_record.append("BENCH-MARKS")
    record.append(emit_atom_metadata(struct, created_by=spec.created_by,
                                     created_at=written_at))
    in_record.append("ATOM-METADATA")
    # PLACED AT THE HAND-OFF (user, 2026-09-25): the cell origin at (0,0,0)
    # and the atoms where the rule placed them, or the deck refuses (§ 6.0,
    # check 3); what the placement leaves outside a face is the box's to say,
    # in step 3.3 (check 1).  EVERY deck places its atoms and says so, so a spec without a frame is
    # refused rather than logged: a new engine or kind that forgot it would
    # otherwise walk past the gate and the record without a word.
    if spec.engine_frame is None:
        raise ValueError(
            f"the {spec.engine} deck carries no engine frame, so nothing says "
            f"where its atoms were placed: a spec builder places through "
            f"cell.to_engine and hands the frame over")
    from .cell import require_placed as _require_placed
    _kinds = tuple(struct.axis_kind)
    _require_placed(spec.engine_frame)
    record.append(emit_engine_offset(spec.engine_frame, _kinds))
    in_record.append("ENGINE-OFFSET")
    if spec.vibration is not None:
        record.append(emit_vibration_record(spec.vibration))
        in_record.append("VIBRATION")

    text = (science + "\n\n" + emit_user_custom_placeholder()
            + "\n\n" + machine_record_banner()
            + "\n\n" + "\n\n".join(record) + "\n")
    if log is not None:
        log.produced("record", ", ".join(in_record))
        if spec.bench_marks is None:
            log.note("BENCH-MARKS: nothing — this engine declares no "
                     "anchors, and that is a recorded answer (W5)")
        elif "BENCH-MARKS" not in in_record:
            log.note("BENCH-MARKS: this engine declares anchors but had "
                     "none to state for this configuration")
        log.produced("deck", f"{len(text.splitlines())} lines, "
                             f"{len(emitted)} recorded for the gate")
    return RenderedDeck(text=text, emitted=tuple(emitted),
                        findings=tuple(_issues))


# --------------------------------------------------------------------- #
#  The CHECK gate — the file the engine will open                       #
# --------------------------------------------------------------------- #


_VALIDATION_HEADER = """\
# What the checks said about {deck}
# ---------------------------------------------------------------------------
# THESE ARE ADVISORY, and reading them that way is the point.
#
# They are heuristics applied to the settings you chose and to the file that
# was generated from them.  They are NOT a verdict on the physics of your
# system.  Judge each one against what you know about this structure and this
# method: a warning that does not apply to your case is one to override
# deliberately, and a clean report is not a guarantee of a correct answer.
#
#   warn    worth reading before you spend cluster time
#   info    advisory
#
# An error refuses the prep, and a refused prep writes nothing -- this file
# included; its reasons are in the refusal (job-system.md § 5.0).
#
# molbuilder never reads this file back.  It travels beside the deck so the
# two can be opened together months from now.
# ---------------------------------------------------------------------------
"""


def write_validation_report(deck_path, findings, *, plan=None) -> "Path":
    """Write the deck's companion validation file, and return its path --
    or put it in ``plan`` (`jobset.planned.Plan`), with the deck.

    **A separate file, not a block inside the deck** (user, 2026-08-23), and
    that choice removes a real problem rather than being a matter of taste:
    the artifact gate's subject is the file on disk, so findings written INTO
    that file would mean the bytes that were checked are not the bytes that
    ship — write, check, write again, and the second write is unchecked.
    Beside it, the deck is final the moment it is checked.

    **It holds no refusal, and the header says so.**  Prep plans it with the
    deck and writes both only once every step has passed (`job-system.md`
    § 5.0): an error-severity finding, at either gate, refuses the prep, and
    its reasons travel in the refusal.  This file exists wherever a deck
    does.

    ``findings`` is both halves — step 3.3's verdict on the settings and step
    3.11's on the artifact — because *"the final validation of the full
    script"* is the two together, not whichever the caller happened to hold.
    """
    deck = Path(deck_path)
    # ON THE DECK'S LABEL AND STAGE, read back from its name by its own role
    # (`runfiles.named_beside`).
    name = _rf.named_beside(deck.name, _rf.ROLE_VALIDATION)
    if name is None:
        raise _rf.RunFileError(
            f"{deck.name}: a deck prep writes is named by its stage's names "
            f"(`runfiles.RunNames`), and this name is none of the catalogue's")
    out = deck.with_name(name)
    from .persist import write_bytes
    write_bytes(out, validation_report_text(deck.name, findings)
                .encode("utf-8"), plan=plan)
    return out


def validation_report_text(deck_name: str, findings) -> str:
    """The text of a deck's companion validation file
    (:func:`write_validation_report`)."""
    lines = [_VALIDATION_HEADER.format(deck=deck_name)]
    if not findings:
        lines.append("")
        lines.append("The checks had nothing to say about this deck.")
        lines.append("")
        lines.append("That is not a claim that the calculation is right -- "
                     "only that")
        lines.append("nothing molbuilder knows how to check looked wrong.")
    else:
        width = max(len(i.severity) for i in findings)
        for i in findings:
            where = f"[{i.where}] " if i.where else ""
            lines.append("")
            lines.append(f"{i.severity.upper():<{width}}  {where}{i.message}")
    return "\n".join(lines) + "\n"


def check_deck(path, spec: "DeckSpec", rendered: "RenderedDeck",
               struct=None, cfg=None, *,
               text: Optional[str] = None) -> List["Issue"]:
    """Read the WRITTEN file back and report what is wrong with it.

    **The subject is the artifact, and that is what is new.**  Every other
    validator in this tree takes ``(struct, cfg)`` and runs before emission, so
    none of them can see a writer bug: a value that never reached the text, a
    keyword written twice, a generated program that does not parse.  Those are
    exactly the defects that have shipped.

    **The file, not the rendered string.**  ``write_script`` merges the
    reader's own USER-CUSTOM section from whatever was already there, so the
    string handed to the writer is an intermediate and the file is what the
    engine opens.  Checking the intermediate would check something nobody runs.

    Shared rules here; the engine's own are ``spec.check_rules``.  Reported
    through the existing :class:`~molbuilder.issues.Issue` and
    ``validation.report``, so a refusal reads like every other refusal.

    ``text`` is the file as it WILL be written, for a deck `prep` has planned
    and not yet written (`jobset.planned`): the text the file will hold, the
    reader's section merged in -- so the gate still reads what the engine
    will open (`job-system.md` § 5.0, checkpoint 4b).
    """
    from pathlib import Path as _P
    from .issues import Issue

    rules, emitted = spec.check_rules, rendered.emitted

    out: List[Issue] = []
    p = _P(path)
    if text is None:
        if not p.is_file():
            return [Issue("error", f"the deck was not written: {p}",
                          where="deck.missing")]
        from .engine_table import read_deck
        text = read_deck(spec.engine, p)

    # BOTH markers, not just BEGIN.  A block is delimited by a PAIR, and
    # counting one end let a stray END through: the USER-CUSTOM round-trip
    # carries a person's zone forward verbatim, so a marker line pasted into
    # it lands in the written deck.  This is the gate that refuses
    # an ambiguous boundary (`job-contracts.md` § 3.5); the merge does not
    # guess, it carries the outermost span forward and leaves the verdict
    # here, where a refusal reaches the validation report before `report`
    # raises.
    for block, label in ((BLOCK_USER_CUSTOM, "the section left for a reader"),
                         (BLOCK_PROVENANCE, "the provenance record")):
        # EACH FENCE AS EVERY READER OF THE BLOCK FINDS IT
        # (`deck_record.fence`).
        said = [f[1] for f in map(fence, text.splitlines())
                if f is not None and f[0] == block]
        for which in ("BEGIN", "END"):
            n = said.count(which)
            if n != 1:
                out.append(Issue(
                    "error",
                    f"{label}'s {which} marker appears {n} times in "
                    f"{p.name}, expected once"
                    + (" — a marker line inside your own section makes the "
                       "boundary ambiguous; remove it"
                       if n > 1 and block == BLOCK_USER_CUSTOM else ""),
                    where=f"deck.{block}"))

    # THE LOOP CLOSED: every LINE the parameters sub-step produced must be in
    # the file, verbatim.  Without this the two halves are related only by
    # hope -- which is how a deck came to state values nobody had read.
    #
    # Verbatim, and not a keyword search.  A keyword can appear because the
    # deck READS it (the effective-parameters record reads every setting back,
    # by design), and that read satisfied this check for a setting a writer bug
    # had dropped.  A line is the assignment itself, so it cannot be confused
    # with a mention of it -- and it catches a mangled VALUE too, which a
    # keyword search never could.
    present = set(text.splitlines())
    # ONE EMISSION MAY BE SEVERAL LINES, and each of them is evidence.
    # ``line`` returns ``str | None`` and a str may hold a pair: a FIXED total
    # spin needs ``Spin.Fix`` and ``Spin.Total`` together, and the free-energy
    # section is titled *"a PAIR: the value + its switch"* for the same reason.
    # Compared whole, a two-line answer could never equal any member of a set
    # of single lines, and the gate would refuse a correct deck.
    for line in dict.fromkeys(
            ln for e in emitted for ln in e.splitlines() if ln.strip()):
        if line not in present:
            out.append(Issue(
                "error",
                f"{p.name}: the parameters step wrote {line!r} and the file "
                f"does not contain that line",
                where="deck.missing_line"))

    if rules is not None:
        with _calling("check_rules", engine=spec.engine, where=p.name):
            out.extend(rules(text, struct, cfg) or [])
    return out


def prepare_deck(spec: "DeckSpec", struct, cfg, path, *, stated,
                 log=None, dest_dir=None,
                 findings: "Optional[list]" = None, plan=None,
                 sources: Optional[Sequence[Tuple[str, str]]] = None):
    """**Validate → render → write → check**, in that order, for one deck.

    The shared spine of `script-preparation.md` § 3's per-deck sub-steps. The
    conductor still owns what surrounds it -- naming the file and stamping the
    identity before, keeping the deck's promises and declaring the job after --
    because those are its business and not an emitter's.

    The two gates are separate on purpose and neither can do the other's job.
    **Validate** reads the resolved config and asks *is this a sound
    calculation?*; it is the existing framework, shared with the form's
    preflight, and nothing upstream of the final deck is re-checked here.
    **Check** reads the written file and asks *does this deck say what it was
    meant to say?* -- a question that can only be asked of an artifact.

    ``findings``, when a caller hands in a list, receives both halves of the
    verdict too -- the one prep entry's answer carries them to the doors that
    cannot read stderr (`jobset/prep.prep_task`, `job-system.md` § 5.0).

    ``plan`` (`jobset.planned.Plan`) receives the deck and its report instead
    of the disk, and the check reads the deck's text as the plan will write
    it: `prep` decides everything before it writes (`job-system.md` § 5.0).

    ``sources`` is who set each value the deck is rendered from --
    ``ResolvedConfig.deck_sources`` -- written into its PROVENANCE block
    (`job-contracts.md` § 3.2); ``stated`` which of them the person stated,
    the settings gate's (:func:`render_deck`).
    """
    from .validation import report
    if log is not None:
        _log_spec(spec, log)
    # 3.3 validate runs inside `render_deck`, on the subject the SPEC names --
    # one owner for the step.
    rendered = render_deck(spec, struct, cfg, stated=stated, log=log,
                           dest_dir=dest_dir, sources=sources)
    written = write_script(path, rendered.text, plan=plan)     # 3.10 write
    # THE DECK AS THE ENGINE WILL READ IT: where its settings are keywords,
    # a block read from a file beside it inlined (`engine_table.read_deck`,
    # `engines/vibration-siesta-run.md` § 4) -- the file the rung wrote before
    # this deck, in the same plan.
    from .engine_table import read_deck
    text = read_deck(spec.engine, written,
                     read=(plan.read_text if plan is not None else None))
    if log is not None:
        log.step("STEP 3.10 · WRITE")
        log.produced(written.name,
                     f"{len(text.splitlines())} lines -> {written}")
    issues = check_deck(written, spec, rendered, struct, cfg,
                        text=text)                              # 3.11 check
    if log is not None:
        log.step("STEP 3.11 · CHECK — the artifact gate")
        log.received(written.name, "the text as it is written")
        log.produced("compared", f"{len(dict.fromkeys(rendered.emitted))} "
                                 f"distinct lines the parameters step wrote")
        log.produced("verdict", f"{len(issues)} issue(s)")
        for i in issues:
            log.note(f"{i.severity}: [{i.where}] {i.message}")
    # The companion file, from BOTH halves of the verdict -- planned with the
    # deck, and written with it only if `report` below passes: it raises on
    # an error, and a refused prep writes nothing (`job-system.md` § 5.0).
    write_validation_report(written, list(rendered.findings) + list(issues),
                            plan=plan)
    if findings is not None:
        findings.extend(list(rendered.findings) + list(issues))
    report(issues)
    return written


def _log_spec(spec: "DeckSpec", log) -> None:
    """Write down the FORM the engine handed over, before anything runs on it.

    **This is readable only because a form crosses the seam.**  The same property that lets the check
    gate re-derive what a deck was supposed to contain lets the log state it
    (`script-preparation.md` § 4.3).
    """
    log.step("STEP 3.4 · SPEC_FOR — the engine describes its deck")
    log.received("engine", spec.engine)
    n_sec = sum(1 for m in spec.layout if isinstance(m, Section))
    n_blk = sum(1 for m in spec.layout if isinstance(m, Block))
    log.produced("layout", f"{len(spec.layout)} members "
                           f"({n_sec} Section, {n_blk} Block)")
    for member in spec.layout:
        if isinstance(member, Block):
            # W11: free text, so this is ALL the framework can say about it
            # until it renders -- no catalogue note reaches inside, and it
            # contributes no line to the gate.
            log.note(f"Block    {member.title!r}  (free text, W11)")
        else:
            log.note(f"Section  {member.title!r}  "
                     f"{', '.join(member.items)}")
    # W5: a slot answering None is answering NOTHING, and that is a real
    # answer -- so it is written down rather than left as a blank.
    for slot in ("bench_marks", "check_rules", "validate_subject"):
        log.produced(slot, "answered" if getattr(spec, slot) is not None
                     else "nothing (W5)")


# --------------------------------------------------------------------- #
#  THE USER-CUSTOM ZONE, READ BACK                                      #
# --------------------------------------------------------------------- #
#
#  To carry the person's zones across a generation.  Every other block's reader
#  is `deck_record`'s.  These take a STRING and do no I/O.
#
#  Contract: `execution/job-contracts.md` § 3.1 (the block grammar and the
#  emit matrix).

def _user_custom_span(text: str, zone: str = BLOCK_USER_CUSTOM
                      ) -> Optional[Tuple[int, int]]:
    """``(begin_idx, end_idx)`` of the zone ``zone``, or ``None``.

    **The OUTERMOST pair, and that is not a guess.**
    :func:`emit_user_custom_placeholder` writes exactly ONE ``BEGIN`` and one
    ``END`` on every generation, so the outermost pair in a generated file is
    the framework's.  Everything between them is the person's content --
    including a line that happens to look like a marker, because a person
    pasting a snippet from another deck has pasted TEXT, not a boundary.

    Lossless and idempotent: re-merging the result yields the same content,
    because the outermost pair is stable under splicing.  The stray markers
    then survive INTO the written deck, where `check_deck`'s marker count is
    what refuses -- refusals belong to the check gate, which writes them to
    the validation report before `report` raises (`prepare_deck`'s order).
    """
    lines = text.splitlines()
    begin_idx: Optional[int] = None
    end_idx: Optional[int] = None
    for i, line in enumerate(lines):
        f = fence(line)
        if f is None or f[0] != zone:
            continue
        if f[1] == "BEGIN":
            if begin_idx is None:          # the FIRST begin, and only it
                begin_idx = i
        else:
            end_idx = i                    # the LAST end
    if begin_idx is None or end_idx is None or end_idx <= begin_idx:
        return None
    return begin_idx, end_idx


def _extract_user_custom_inner(text: str, zone: str = BLOCK_USER_CUSTOM
                               ) -> Optional[List[str]]:
    """Return the inner lines of the zone ``zone`` in ``text``, or
    ``None`` if there is no well-formed BEGIN/END pair of it.

    Inner lines are everything STRICTLY between the BEGIN and END
    markers (markers excluded).  Trailing/leading whitespace inside
    the block is preserved.  See :func:`_user_custom_span` for which
    pair, and why.
    """
    span = _user_custom_span(text, zone)
    if span is None:
        return None
    begin_idx, end_idx = span
    return text.splitlines()[begin_idx + 1: end_idx]


# ===================================================================== #
#  ROUND-TRIP — the one operation that needs BOTH halves                #
# ===================================================================== #
#
#  `merge_user_custom_from_target` reads the PREVIOUS OUTPUT to carry your
#  zones forward across a regeneration (`job-contracts.md` § 3.5).
#  It is the reason a regenerated deck does not lose what you typed into it.

def write_script(path, text: str, *, plan=None,
                 mode: Optional[int] = None) -> "Path":
    """Write a generated script, KEEPING the person's own zones.

    ``plan`` (`jobset.planned.Plan`) receives the file instead of the disk,
    merged with the text it will replace -- what the plan already holds
    there, else the file on disk; ``mode`` is the file's, when it is not
    the default.

    **Every writer of a generated script goes through here.**  The deck says,
    in its own words, *"Your own additions go here.  molbuilder will preserve
    this section verbatim across regenerations."*

    The merge itself is :func:`merge_user_custom`, from the text the plan
    holds, or -- with no plan -- from the file on disk
    (:func:`merge_user_custom_from_target`, safe in every degenerate case:
    no target, no block on either side, an unreadable target).
    """
    from pathlib import Path as _P
    p = _P(path)
    merged = (merge_user_custom(
                  text, plan.read_text(p) if plan.is_file(p) else None)
              if plan is not None else merge_user_custom_from_target(text, p))
    # THE ONE WRITER (`persist.write_bytes`): whole or not at all, so a
    # deck holding the person's USER-CUSTOM block is never left cut short.
    from .persist import write_bytes
    write_bytes(p, merged.encode("utf-8"), mode=mode, plan=plan)
    return p


# --------------------------------------------------------------------- #
#  USER-CUSTOM round-trip preservation                                  #
# --------------------------------------------------------------------- #
#
# When the generator writes a fresh render over an existing target
# file, preserve each of the person's zones (`USER_ZONES`) line for line.
# `write_script` chains
#
#     final_text = merge_user_custom_from_target(rendered, target_path)
#
# before actually writing.  ``rendered`` is what render_deck /
# render_run_wrapper produced (carries the empty
# placeholder); ``target_path`` is where the file will live.  For each zone
# the existing target carries, its inner lines splice into the new render's
# placeholder of it.  Edge cases (no existing file,
# no markers on either side, corrupt markers) all degrade to "return
# rendered unchanged" — the merge never throws.


def replace_user_custom_inner(text: str, inner_lines: List[str],
                              zone: str = BLOCK_USER_CUSTOM) -> str:
    """Return ``text`` with its zone ``zone``'s inner lines replaced by
    ``inner_lines``.  If ``text`` has no such zone, return it unchanged.
    """
    # THE SAME SPAN THE EXTRACTOR USES: two readers of one boundary would let
    # the zone mean different things to the half that reads it and the half
    # that replaces it.
    lines = text.splitlines(keepends=False)
    span = _user_custom_span(text, zone)
    if span is None:
        return text
    begin_idx, end_idx = span
    new_lines = lines[: begin_idx + 1] + list(inner_lines) + lines[end_idx:]
    # Preserve trailing newline policy of the input.
    trailing = "\n" if text.endswith("\n") else ""
    return "\n".join(new_lines) + trailing


def merge_user_custom_from_target(rendered: str,
                                  target_path: Path) -> str:
    """High-level merge: splice each of the existing target file's zones
    into ``rendered`` before write (:func:`merge_user_custom`).

    Safe in every degenerate case:
      * Target doesn't exist → return rendered.
      * Target has none of a zone → that zone of rendered as rendered.
      * Rendered has no placeholder of a zone → nothing of it carried.
      * Target is unreadable → return rendered.
    """
    try:
        if not target_path.exists():
            return rendered
        old_text = target_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return rendered
    return merge_user_custom(rendered, old_text)


def merge_user_custom(rendered: str, old_text: Optional[str]) -> str:
    """``rendered`` with each zone of ``old_text`` -- the file as it stands
    -- carried into the zone of the same name: the merge itself, given the
    text (`prep` reads it from its plan, `jobset.planned`).  ``None``, or a
    text with no zone, carries nothing; a zone only one side has is left as
    the render has it."""
    if old_text is None:
        return rendered
    for zone in USER_ZONES:
        old_inner = _extract_user_custom_inner(old_text, zone)
        if old_inner is not None:
            rendered = replace_user_custom_inner(rendered, old_inner, zone)
    return rendered
