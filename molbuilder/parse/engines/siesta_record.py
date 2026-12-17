"""WHAT A SIESTA-FAMILY OUTPUT ANSWERS OF THE RUN RECORD -- its build,
launch, solver and pseudopotential lines, and TBtrans's loop, read through
the family's table: the reader the ``.out``'s catalogue row names for
``record`` (`runfiles.WRITTEN`; `model/parse.md` § 5d.1b), asked by the run
record (`parse.dirs.record`), with the fields it answers
(:attr:`out_fields.fields`).
"""
from __future__ import annotations

from typing import Any, Dict


def out_fields(f) -> Dict[str, Any]:
    """The ``.out``'s build, launch, solver and pseudopotential lines, through
    its family's table (`siesta_grammar`), and a program's loop through its
    reading pass (`tbtrans.loop_record`), said with the run's state -- over
    once the run is in a final state (``f.over``).  ``f`` is the run's files
    as the run record found them (`parse.dirs.record.RunFiles`)."""
    from . import siesta_grammar as _G
    head = f.stdout_head
    if not head:
        return {}
    build: Dict[str, Any] = {}
    launch: Dict[str, Any] = {}
    solver: Dict[str, Any] = {}
    lines = head.splitlines()
    for line in lines:
        (_G.read_build_line(line, build) or _G.read_launch_line(line, launch)
         or _G.read_diag_line(line, solver))
    tail = f.tail(f.stdout)
    for line in tail.splitlines():
        _G.read_launch_line(line, launch)
    out: Dict[str, Any] = {"computation": {}}
    comp = out["computation"]
    if build:
        exe = str(build.get("executable", "")).rsplit("/", 1)[-1]
        comp["engine"] = {**({"program": exe} if exe else {}),
                          **({"version": build["version"]}
                             if "version" in build else {}),
                          "build": {k: v for k, v in build.items()
                                    if k not in ("executable", "version")}}
    if solver:
        if "parallel_over_k" in solver:
            # A SWITCH IN THE CATALOGUE'S WORDS, *on* / *off*
            # (`template.choice_words`), beside the value SIESTA printed --
            # said in its row as every form and Task setup says it.
            from ...template import catalogue, choice_words, one
            item = one(catalogue(), "parallel_over_k", engine="siesta")
            solver["parallel_over_k_words"] = choice_words(
                item, solver["parallel_over_k"])
        comp["solver"] = solver
    if "n_mpi_processes" in launch:
        comp["launch"] = {"ranks": launch["n_mpi_processes"]}
    time = {k: launch[k] for k in ("run_start_local", "run_end_local")
            if k in launch}
    from .tbtrans import loop_record
    time.update(loop_record(
        f.stdout, head=head,
        # OVER only when the run's state is final: an `unreadable` run's
        # loop is not said stopped -- its state cannot be told.
        over=f.over))
    if time:
        comp["time"] = time
    pseudos = []
    for sp in _G.read_psml_lines(lines):
        entry = dict(sp)
        path = f.directory / sp["file"]
        if path.is_file():
            from ...persist import sha256_of
            entry["sha256"] = sha256_of(path)
            from ...pseudos import parse_psml_header
            info = parse_psml_header(path)
            for key in ("xc_family", "xc_authors", "relativistic",
                        "generator"):
                val = getattr(info, key, None)
                if val and val != "unknown":
                    entry[key] = val
        pseudos.append(entry)
    if pseudos:
        out["setup"] = {"pseudopotentials": pseudos}
    return out


#: THE RUN RECORD'S FIELDS THIS READER ANSWERS, and no others
#: (`parse.dirs.record`, § 5d.1b's one source per quantity).
out_fields.fields = (
    "computation.engine.program", "computation.engine.version",
    "computation.engine.build", "computation.solver",
    "computation.launch.ranks", "computation.time.run_start_local",
    "computation.time.run_end_local", "computation.time.progress",
    "computation.time.estimated_at", "setup.pseudopotentials")
