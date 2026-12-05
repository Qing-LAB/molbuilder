"""molwatch unified-log FileParser.

The progress log molbuilder writes for a run — one self-contained
file with every step and its per-cycle SCF data, no sibling-file
discovery needed.  Claimed by its header
marker (``# molwatch trajectory log``) in its first lines; the
engine-native sniffers decline a file the catalogue names a progress
log, so exactly one parser claims it (`registry.detect`).

Format reference (.molwatch.log):

    # molwatch trajectory log
    # engine: pyscf
    # atom_index_map: {...}            (which index its atoms are listed by)
    # frozen_atoms: <i> <j> ...        (optional -- the atoms the run holds,
                                        by engine index, from 0)
    # runtime.<key>: <value>           (optional, repeated)
    # convergence.<key>: <value>       (optional, repeated)
    ==== molwatch step 0 begin ====   (the preview: the input, `kind:
    ...                                 initial_preview`, no energy)
    ==== molwatch step 0 end ====
    ==== molwatch step 1 begin ====
    step_index: 1
    wall_time: 1718000000.123        (epoch -> Frame.wall_clock_s)
    n_atoms: 3
    coordinates (Ang):
       O   0.00 0.00 0.00
       ...
    energy (eV): -76.12
    forces (eV/Ang):
       ...
    max_force (eV/Ang): 0.0024
    scf_history begin
    #  cycle   energy(eV)   delta_E(eV)   gnorm(eV)   ddm   wall_time(s)
           1   -76.00   0.00   5e-2   1e-1   1718000000.100
    scf_history end                  (columns: trajectory_log.keys.SCF_TABLE)
    ==== molwatch step 1 end ====
    ...
    # concluded: success                (optional footer)
    # error: <message>                  (optional footer)

Robustness:
  * Header line in the first 5 lines is the format-detection marker.
  * Torn final block (``begin`` w/o matching ``end``) is dropped.
  * Missing residual values printed as ``None`` round-trip to None.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

from molbuilder.frame import Frame
from molbuilder.parse.base import FileParser
from molbuilder.parse.types import ParseResult, TrajectoryResult
from molbuilder.runfiles import ROLE_MOLWATCH
from molbuilder.structure import Structure


# THE GRAMMAR IS `molwatch_grammar`'s -- header, step block and footer, each
# line with its one reader -- which the reading pass reads (this parser,
# geomeTRIC's trajectory beside the log, the atom index door, and the
# monitor, which runs where numpy does not, so it reads a PySCF run's
# progress with the same lines, `execution/run-reports.md` § 2.3) and the
# ending scan.
from . import molwatch_grammar as _MG
from .molwatch_reader import read_log


def _parse_molwatch_log(path: str) -> TrajectoryResult:
    """Parse a .molwatch.log into its run reading (``TrajectoryResult``).

    See module docstring for the file format.
    """
    from molbuilder.parse._log import ParseLogger
    with ParseLogger(path, parser_name=MolwatchLogFileParser.name) as _scan_log:
        return _parse_molwatch_log_impl(path, _scan_log)


def _parse_molwatch_log_impl(path: str, _scan_log) -> TrajectoryResult:
    """The log through the one reading pass (`molwatch_reader`), and a Frame
    per step block it read -- the arrays are this module's alone."""
    read = read_log(path).finish()
    runtime_info = read["runtime_info"]
    frames: List[Frame] = []
    for block in read["blocks"]:
        coords = block["coords"]
        frames.append(Frame(
            structure   = Structure(
                elements=[row[0] for row in coords],
                positions=np.array([row[1:4] for row in coords], dtype=float)),
            step_index  = block["index"],
            energy      = block["energy"],
            forces      = (np.asarray(block["forces"], dtype=float)
                           if block["forces"] else None),
            max_force   = block["max_force"],
            # Always a list (possibly empty) -- the .molwatch.log format
            # always carries an scf_history block per step.  None is
            # reserved for parsers with no SCF data source.
            scf_history  = list(block["scf_history"]),
            # The emitter stamps its own time.time(), so this log DOES carry
            # a time of day (parse.md § 2a).  ``elapsed_s`` is left unset:
            # deriving it from the epoch series has exactly one home, and it
            # is not here (P-T3 -- trajectory_result_to_legacy_dict does).
            wall_clock_s = block["wall_clock_s"],
            preview      = block["kind"] == _MG.PREVIEW_KIND,
        ))
    # THE ATOMS THE RUN HOLDS are its log's own header line, read with its
    # other runtime facts (`molwatch_reader`) -- nothing is looked for beside
    # the log (`model/parse.md` § 5.3).

    _scan_log.info(
        f"parsed {len(frames)} frames, run_state={read['run_state']}")
    if read["error_message"]:
        _scan_log.error(read["error_message"])
    return TrajectoryResult(
        **ParseResult.envelope(MolwatchLogFileParser.name, path),
        source_format = read["engine"],
        frames        = frames,
        lattice       = None,
        run_state     = read["run_state"],
        error_message = read["error_message"],
        runtime_info  = runtime_info,
    )


class MolwatchLogFileParser(FileParser):
    """Parse a ``.molwatch.log`` unified trajectory file."""

    name   = "molwatch"
    label  = f"molwatch unified log ({ROLE_MOLWATCH})"
    hint   = (f"the unified per-step log emitted by molbuilder-generated "
              f"PySCF scripts (e.g. <job>{ROLE_MOLWATCH})")
    output = TrajectoryResult

    @classmethod
    def can_parse(cls, path: Path) -> bool:
        try:
            with open(path, "r", errors="replace") as fh:
                head = [next(fh, "") for _ in range(5)]
        except OSError:
            return False
        return any(_MG.HEADER.match(line) for line in head)

    @classmethod
    def parse(cls, path: Path) -> TrajectoryResult:
        return _parse_molwatch_log(str(path))
