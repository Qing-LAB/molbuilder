"""The trajectory log's VOCABULARY -- the words of a ``.molwatch.log``'s lines,
the convergence-target keys its header states, their rows as a page says
them, and the one reader of a parsed block -- standard library only.

MODULE  trajectory_log.keys (L1; stdlib)
ROLE    the words and keys, named once; every producer and reader imports them
        (`emitter.py`, which renders the lines; `molwatch_grammar`, whose
        patterns are built on the same text; `siesta/input.py`, `pyscf/input.py`,
        `jobset/prep.py`, `siesta_grammar.TARGET_LINES`, `parse/contract.py`,
        `deck_record`, the Results tab's rows)
TRAVELS beside every job's monitor (`runwrap.members`: the
        SIESTA grammar reads its echo of these targets with it), beside a
        PySCF deck (the emitter imports it there) and a vibration's steps
        (the deck's record reader does) --
        so nothing but the standard library, on any python 3
        (`run-reports.md` § 2.3).  The log's WRITER, which needs numpy, is
        `emitter.py`, which never travels with the monitor.
"""
from __future__ import annotations

from typing import Optional

#: The convergence targets a log's header states, one ``# convergence.
#: [<stage>.]<key>: <value>`` line each -- the keys the reader asks for
#: (`molwatch_grammar.parse_convergence_line`, `trajectory/core.js`), whose
#: threshold lines the Results tab draws.  Force and displacement in eV/A and
#: A, the energy step in eV, the two caps as counts.
#: Each key, named once -- the PySCF deck (`pyscf/input.py`), prep's seed
#: (`jobset/prep.py`), SIESTA's echo (`siesta_grammar.TARGET_LINES`) and the
#: citation reader (`parse/contract.py`) import these; a spelling anywhere
#: else is a copy (2026-10-18: four producers had spelled them).
MAX_FORCE_TOL   = "max_force_tol_eV_per_A"
RMS_FORCE_TOL   = "rms_force_tol_eV_per_A"
MAX_DISPL       = "max_displ_ang"
RMS_DISPL       = "rms_displ_ang"
ENERGY_STEP_TOL = "energy_step_tol_eV"
MAX_SCF_ITER    = "max_scf_iter"
MAX_GEOM_ITER   = "max_geom_iter"

#: ...IN THE FILE'S ORDER, with the words a page says each in and its unit
#: (`web/trajectory.md` § 3), and how its value reads there -- a count whole,
#: a tolerance converted to eV without its binary tail: ``(key, label, unit,
#: format)``.
LEAF_ROWS = (
    (MAX_FORCE_TOL,   "max |F|",        "eV/Å", ".4f"),
    (RMS_FORCE_TOL,   "rms |F|",        "eV/Å", ".4f"),
    (MAX_DISPL,       "max displ",      "Å",    ".3g"),
    (RMS_DISPL,       "rms displ",      "Å",    ".3g"),
    (ENERGY_STEP_TOL, "energy step",    "eV",   ".3g"),
    (MAX_SCF_ITER,    "max SCF iterations", "", ".0f"),
    (MAX_GEOM_ITER,   "geom steps cap", "",     ".0f"),
)
LEAF_KEYS = tuple(r[0] for r in LEAF_ROWS)


def targets_of(convergence_targets, stage=None) -> "Optional[dict]":
    """THE RUN'S OWN LEAVES out of a parsed ``convergence_targets`` block --
    nested one level by the stage's token, as every writer writes it
    (:func:`_convergence_lines`; `engines/pyscf.md` § 4): the ``stage``'s
    block when the reader knows its stage, else one stage nested is the
    run's; several is a header this run did not write alone, and the
    answer is ``None`` rather than a pick.  A FLAT block -- SIESTA's echo of
    its own limits (`siesta_reader`, ``source: siesta_input_echo``) -- is
    the run's own as it stands.  The one rule, asked by the citation reader
    (`parse/contract.py`), the page's rows (:func:`targets_said`) and the
    monitor's report (`molwatch_reader.MolwatchReader.targets`,
    `siesta_reader.SiestaReader.now`)."""
    if not isinstance(convergence_targets, dict):
        return None
    nested = {k: v for k, v in convergence_targets.items()
              if k != "source" and isinstance(v, dict)}
    if nested:
        if stage is not None:
            mine = nested.get(stage)
            return dict(mine) if mine is not None else None
        return (dict(next(iter(nested.values()))) if len(nested) == 1
                else None)
    flat = {k: v for k, v in convergence_targets.items() if k in LEAF_KEYS}
    return flat or None


def targets_said(convergence_targets) -> "list":
    """The run's targets as a page draws them -- ``[[label, text], ...]``
    in :data:`LEAF_ROWS`' order, each key the block states -- so the page
    spells no key and no unit (`web/trajectory.md` § 3)."""
    leaf = targets_of(convergence_targets) or {}
    out = []
    for key, label, unit, shown in LEAF_ROWS:
        v = leaf.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        out.append([label, format(v, shown) + (f" {unit}" if unit else "")])
    return out


#: THE LOG'S LINES, each word as it is written: the writer renders these
#: (`emitter.py`) and the reader's patterns are built on them
#: (`molwatch_grammar`), so a word reworded is reworded for its reader too.
#: A line nothing reads back -- ``# job:``, ``step_index:`` -- is the writer's
#: alone.
#:
#: The header's: the title, and each line's opening.
LOG_TITLE = "# molwatch trajectory log"
LOG_VERSION = "v1"
ENGINE_LINE = "# engine:"
FROZEN_ATOMS_LINE = "# frozen_atoms:"
ATOM_INDEX_MAP_LINE = "# atom_index_map:"
RUNTIME_LINE = "# runtime."
CONVERGENCE_LINE = "# convergence."
#: The step block's edges, ``{}`` the step's index.
STEP_BEGIN = "==== molwatch step {} begin ===="
STEP_END = "==== molwatch step {} end ===="
#: The block's lines.  Its two tables open with a word, the unit after it.
KIND = "kind:"
WALL_TIME = "wall_time:"
COORDINATES = "coordinates"
COORDINATES_LINE = f"{COORDINATES} (Ang):"
ENERGY = "energy (eV):"
FORCES = "forces"
FORCES_LINE = f"{FORCES} (eV/Ang):"
MAX_FORCE = "max_force (eV/Ang):"
SCF_HISTORY_BEGIN = "scf_history begin"
SCF_HISTORY_END = "scf_history end"
#: THE SCF TABLE'S COLUMNS, in the order each row writes them, each with the
#: word the table's header says it by: the writer renders the header and every
#: row in this order (`emitter.py`), and the reader takes each value from its
#: place here (`molwatch_grammar.scf_history_row`), so a column inserted moves
#: for both.  The last, the deck's clock as the cycle finished (epoch
#: seconds), a log written before it was kept lacks.
SCF_CLOCK = "wall_time"
SCF_TABLE = (
    ("cycle", "cycle"),
    ("energy", "energy(eV)"),
    ("delta_E", "delta_E(eV)"),
    ("gnorm", "gnorm(eV)"),
    ("ddm", "ddm"),
    (SCF_CLOCK, "wall_time(s)"),
)
SCF_TABLE_KEYS = tuple(key for key, _ in SCF_TABLE)
#: ...and the header line it opens with (`engines/pyscf.md` § 4).
SCF_TABLE_HEADER = "#  " + "   ".join(word for _, word in SCF_TABLE)
#: The ``kind`` of the step-0 block the writer puts down before the run
#: starts (prep seeds it, the emitter writes it on construction) -- a preview
#: of the input, not a step the run took.
PREVIEW_KIND = "initial_preview"


#: The progress log's FOOTER, which a PySCF deck's exit hook appends to its
#: `.molwatch.log` (`pyscf/input.py`) and `molwatch_grammar` reads: the error
#: line when the run raised, then the concluded line.  Declared here, in the
#: log's vocabulary, so the writer and the reader share one spelling.
FOOTER_ERROR = "# error:"
FOOTER_CONCLUDED = "# concluded:"
#: ``# relaxed: yes|no`` -- whether the relaxation converged, written by the
#: deck when its relaxation returns (`MolwatchEmitter.relaxed`), read by the
#: progress log's ending (`_run_ending._molwatch_ending`) so a PySCF
#: relaxation's *geometry yes / NO* is stated like SIESTA's
#: (`web/results.md` § 2.4; 2026-10-18).
FOOTER_RELAXED = "# relaxed:"


__all__ = ["MAX_FORCE_TOL", "RMS_FORCE_TOL", "MAX_DISPL", "RMS_DISPL",
           "ENERGY_STEP_TOL", "MAX_SCF_ITER", "MAX_GEOM_ITER",
           "LEAF_ROWS", "LEAF_KEYS", "targets_of", "targets_said",
           "LOG_TITLE", "LOG_VERSION", "ENGINE_LINE", "FROZEN_ATOMS_LINE",
           "ATOM_INDEX_MAP_LINE", "RUNTIME_LINE", "CONVERGENCE_LINE",
           "STEP_BEGIN", "STEP_END", "KIND", "WALL_TIME", "COORDINATES",
           "COORDINATES_LINE", "ENERGY", "FORCES", "FORCES_LINE", "MAX_FORCE",
           "SCF_HISTORY_BEGIN", "SCF_HISTORY_END", "SCF_CLOCK", "SCF_TABLE",
           "SCF_TABLE_KEYS", "SCF_TABLE_HEADER", "PREVIEW_KIND",
           "FOOTER_ERROR", "FOOTER_CONCLUDED", "FOOTER_RELAXED"]
