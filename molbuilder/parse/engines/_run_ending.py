"""How a run ended -- one reader per ROLE, and one door to ask.

Contract: `model/parse.md` § 2b and § 5.5.  The marker STRINGS each have one
home, and it is not here: SIESTA's are lines of a FOREIGN format and live in
the SIESTA family's one table, `siesta_grammar`, which the family's one
reading pass (`siesta_reader`) builds its rules from; PySCF's are strings our
own emitters print, so each emitter declares its constant (§ 5.5).  This
module owns the dispatch -- which is P-S4's "one reader per question" made
structural rather than aspirational.

**DISPATCH IS ON THE ROLE, never on the engine** (:func:`ending_of`): each
run output's catalogue row names its reader (`runfiles.WRITTEN`'s ``reads``,
``ending``; `runfiles.reader`).  A directory whose engine is unknown, or which
holds two engines' outputs, needs no special case: each file is read by the
reader its own role names, and `model/parse.md` § 5.1 picks which of them
speaks.

**No arrays, and deliberately.**  A caller that wants the ENDING does not
want Frames -- positions and forces as numpy arrays: building one Frame per
file to read one string field measured **45 ms per trial** (272 ms for a
six-trial sweep, on 152 KB files), on a summary that polls every 15 s.

So a SIESTA output's ending is the reading pass's own answer, asked without
Frames.  The registered :mod:`~molbuilder.parse.engines.siesta` parser builds
its Frames from the same pass, so SIESTA's lines are read ONE way.

**It travels beside every job** (`runwrap.members`,
`execution/run-reports.md` § 2.3): the monitor reports how a run ended with
this reader, through `parse/dirs/job.py`'s `run_status`.  So everything it
imports is stdlib-only and travels too -- the SIESTA reading pass and the
family's grammar, the molwatch log's grammar, the PySCF decks' end lines, `runfiles` (and the floor
it resolves a row's reader through, `runpoints`) -- and each is imported two
ways, from the package or from beside the job.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

# THE EMITTERS' OWN END LINES, imported rather than spelled -- the
# `ROLE_GEOM_TRAJ` pattern (`pyscf/input.py`) applied to a line.  Two,
# because PySCF has two decks and they print different lines: the relaxation
# deck says "Job complete in", the spectrum deck "Total wall time:".
# SIESTA's markers are the family's one table's (`siesta_grammar`), the
# molwatch log's footer its format's (`molwatch_grammar`).
try:                                        # inside molbuilder
    from ...pyscf.end_lines import (END_MARKER as PYSCF_END_MARKER,
                                    SPECTRUM_END_MARKER
                                    as PYSCF_SPECTRUM_END_MARKER)
    from ... import runfiles as _rf
    from . import molwatch_grammar as _MG
    from . import siesta_grammar as _G
    from .siesta_reader import SiestaReader, read_output
except ImportError:                         # beside a job, as the monitor's
    from end_lines import (END_MARKER as PYSCF_END_MARKER,
                           SPECTRUM_END_MARKER as PYSCF_SPECTRUM_END_MARKER)
    import runfiles as _rf
    import molwatch_grammar as _MG
    import siesta_grammar as _G
    from siesta_reader import SiestaReader, read_output

#: The run is over and will produce nothing more -- § 2b P-S1's vocabulary
#: split by the only question a watcher asks.  ``unknown`` is deliberately
#: NOT here: "no evidence either way" is not evidence of ending, and a
#: watcher that reads it as one stops watching a run that is still alive.
#: P-S4: one door, or the copies drift silently.  ``FAILED_STATES`` is the
#: two that did not reach their end (`siesta_grammar.FAILED_STATES`), asked
#: by every reader of a run's state.
FAILED_STATES: Tuple[str, ...] = _G.FAILED_STATES
CONCLUDED: Tuple[str, ...] = ("ended", *FAILED_STATES)


@dataclass(frozen=True)
class RunEnding:
    """§ 2b's two independent facts, and the sentence for the first --
    and, for a run with SCF phases, each phase's convergence (``periodic``,
    ``negf``), which the run record reports (`model/parse.md` § 5d.6); for a
    relaxation, whether its geometry converged; and the fatal marker that
    decided a stop."""
    run_state:     str                    # P-S1
    scf_converged: Optional[bool] = None  # P-S2 -- a fact, not a verdict
    error_message: Optional[str] = None
    phases:        Dict[str, Optional[bool]] = field(default_factory=dict)
    #: EACH OF THOSE PHASES IN ITS WORDS, ``{phase: words}`` -- the reading
    #: pass's (``runtime_info["scf_phase_words"]``, the grammar's
    #: `SCF_PHASE_WORDS`) for the phases the run ran alone, so every surface
    #: names a phase as the SCF plot does; empty where the run names none.
    phase_words:   Dict[str, str] = field(default_factory=dict)
    #: ``True`` -- the relaxation converged; ``False`` -- it ran out of moves
    #: unconverged; ``None`` -- a single point, or not there yet.
    relaxed:       Optional[bool] = None
    #: WHAT STOPPED IT: the first fatal line's marker from the table
    #: (``siesta_grammar.FATAL_MARKERS``) -- the lines after it are ``die``'s
    #: cascade, and an out-of-memory line outranks the rest wherever it falls
    #: -- or ``siesta_grammar.SCF_NOT_CONV_MARKER`` when SIESTA stated the
    #: SCF's failure fatal.
    cause:         Optional[str] = None
    #: WHAT ITS LAST STEP STATED of its forces and stress
    #: (`model/parse.md` § 2b, § 5d.6): the free atoms' largest force
    #: component, every atom's, the stress tensor as SIESTA prints it --
    #: or the sentence for a run that computes none.  ``None`` for an
    #: output that states none.
    max_force:           Optional[float] = None
    max_force_all:       Optional[float] = None
    stress_voigt_kbar:   Optional[Tuple[float, ...]] = None
    forces_not_computed: Optional[str] = None
    #: WHERE A RUN STILL GOING IS, in words (`model/parse.md` § 2b): the
    #: row in flight's phase and iteration, or until a TranSIESTA device's
    #: first SCF row its set-up -- the reading pass's one rule
    #: (`siesta_reader.SiestaReader._where_words`); ``None`` when the output
    #: states neither.
    doing:               Optional[str] = None


def _read(path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")


# ---- SIESTA: the family's one reading pass ------------------------------- #


def siesta_reading(path, stderr=None) -> "Tuple[RunEnding, bool]":
    """``(ending, final)`` -- the ``.out``'s ending, as the SIESTA reading
    pass reads it (`siesta_reader.SiestaReader`, `model/parse.md` § 4a), the
    one reader of the family's lines, which the registered parser builds its
    Frames from, through the one read (`siesta_reader.read_output`); asked
    for the ending alone, it builds none.  ``final`` when the output ALONE
    stated how it ended: then the stderr was never read, and the ending is
    the output's own reading's, the one a parse of the same version reads
    (:func:`keep_reading`).

    Given ``stderr`` -- the file SIESTA's stderr went to, its wrapper's
    session log -- the same pass reads it after the output when the output
    states no ending.  SIESTA's ``die`` writes its message to both channels
    but flushes stdout on node 0 alone (``Src/siesta_handlers_m.F90``), so a
    rank other than 0 that dies may say why only there.

    ``running`` is the honest answer for an output with no ending in it --
    not finished: nothing in it separates a slow DFT step from a job the
    scheduler killed (§ 2b P-S1)."""
    # AN OUTPUT SIESTA NEVER WROTE TO is not there at all -- the tee creates
    # it on the first line -- and a run that died before its first line may
    # still have said why on stderr.
    there = stderr is None or Path(path).exists()
    reader = read_output(path) if there else SiestaReader()
    final = there and reader.run_state in CONCLUDED
    if stderr is not None and reader.run_state == "running":
        try:
            reader.new_channel().feed_text(_read(stderr))
        except OSError:
            pass    # a log that cannot be read says nothing; the output has
    return _ending_of_reading(reader.finish()), final


def _words_of(read: Dict[str, Any]) -> Dict[str, str]:
    """Each phase the reading states, in its words -- the reading pass's own
    (``runtime_info["scf_phase_words"]``), for the phases it ran alone."""
    words = (read.get("runtime_info") or {}).get("scf_phase_words") or {}
    return {ph: words[ph] for ph in read["phases"] if ph in words}


def _ending_of_reading(read: Dict[str, Any]) -> RunEnding:
    """A SIESTA reading's ending -- the one constructor, for the ending
    reader and for a parse's reading handed over (:func:`keep_reading`)."""
    stress = read.get("stress_voigt_kbar")
    return RunEnding(read["run_state"], read["scf_converged"],
                     read["error_message"], read["phases"],
                     phase_words=_words_of(read),
                     relaxed=read["relaxed"], cause=read["cause"],
                     max_force=read.get("max_force"),
                     max_force_all=read.get("max_force_all"),
                     stress_voigt_kbar=(tuple(stress) if stress else None),
                     forces_not_computed=read.get("forces_not_computed"),
                     doing=read.get("doing"))


# ---- PySCF: our own decks' end lines, and Python's own failure shape ---- #

#: The two lines a molbuilder PySCF deck prints when it reaches its own end,
#: IMPORTED from the emitters that print them.  Matched case-insensitively
#: anywhere in the line, like everything else here.
#:
#: Reaching either means the run ENDED, and that outranks anything the script
#: caught and reported on the way: a real relaxation log carries *"Frequency
#: analysis FAILED: unsupported format string ..."* three lines above its
#: "Job complete in 145.8 s", and the run did finish -- the geometry and the
#: energy are on disk.
PYSCF_END_MARKERS: Tuple[str, ...] = (PYSCF_END_MARKER,
                                      PYSCF_SPECTRUM_END_MARKER)

#: PYTHON'S traceback header, which is Python's and not ours -- so unlike the
#: end lines it IS sniffed, exactly as SIESTA's markers are.  An uncaught
#: exception is the only death shape that leaves a fingerprint in the file.
#:
#: A `SystemExit` deliberately has none: the ones a deck raises
#: (`pyscf/input.py`'s missing-optimizer guard; every deck's head when its
#: bundle is missing; and the GPU's, from the bundle -- `runtime_info.
#: probe_gpu` where gpu4pyscf is not importable or the device is not
#: usable, `runtime_info.to_gpu` where an optimization's promotion fails)
#: print their message with NO traceback.  (A
#: vibration deck's stops are NOT among them: `relax_policy.relax`'s and
#: the vibration script's own -- an SCF that must converge and did not, a
#: missing polarizability -- raise a `RuntimeError`, as PySCF's own failures
#: do, so the traceback is here and the live log records the error.)  They
#: share no prefix worth pinning.  That run is answered where it should be --
#: the wrapper's `.concluded` carries `rc=1`, and `parse/dirs/job.py`
#: `_build_status` reads the process where content is silent (§ 2b: nothing
#: IN a file separates a slow step from a job that was killed).
PYSCF_TRACEBACK_MARKER = "traceback (most recent call last)"


def _pyscf_ending(path) -> RunEnding:
    """How a PySCF run ended, from its stdout's markers -- one pass, no arrays.

    The PySCF sibling of :func:`siesta_reading`, and deliberately a much
    shorter table: SIESTA's ``siesta_grammar.FATAL_MARKERS`` are **not**
    shared.  Measured 2026-09-18 over 135 real output files, its five
    out-of-memory markers fire 0 times and the three that do fire are
    SIESTA's own sentences.  Borrowing them would have this reader answer
    `out_of_memory` for a PySCF log that merely quoted one.

    ``scf_converged`` is left None: § 2b P-S2's fact is REPORTED, never a
    verdict, and nothing reads it for PySCF yet.  It is a row to add, not a
    shape to change.
    """
    text = _read(path)
    run_state = "running"
    error_message: Optional[str] = None
    ended = False
    for raw in text.splitlines():
        line = raw.lower()
        # ANCHORED AT COLUMN 0.  A SUBSTRING TEST IS WRONG HERE -- unlike
        # SIESTA's markers, which its reading pass finds as substrings outside
        # the deck's echo -- and not subtly: PySCF's
        # `Mole.build()` calls `dump_input()`, which ECHOES THE DECK'S OWN
        # SOURCE into `mol.stdout` -- and when the deck writes no separate
        # `.log`, `mol.stdout` IS the stdout the wrapper captures.  So the
        # line `print(f'Total wall time: {t1 - t0:.1f} s')` appears in the
        # log while the molecule is built, in the first seconds.
        #
        # Measured on `projects/BDT/spectrum/BDT-only`: the echo is line 1139
        # of 11606 and the real end line is 11605.  Fed the first 2000 lines
        # -- a run 17% of the way through a 62-minute job -- the substring
        # form answered `ended`, so `run_status` said `finished`.  A running
        # job reporting finished is worse than the defect this reader was
        # added to fix, and a killed one reported it too: `ended` outranks
        # the traceback branch below.
        #
        # The anchor separates them exactly: both real end lines are printed
        # at column 0, and both echoed ones begin `print(`.
        if any(line.startswith(m.lower()) for m in PYSCF_END_MARKERS):
            ended = True
            continue
        if PYSCF_TRACEBACK_MARKER in line:
            run_state = "stopped"
            error_message = raw.strip()[:200]
    if ended:
        # The end line outranks a caught-and-reported failure above it.
        return RunEnding("ended")
    if run_state == "stopped":
        # The EXCEPTION line is the sentence a person wants, not the header.
        for raw in reversed(text.splitlines()):
            if raw.strip() and not raw[:1].isspace():
                error_message = raw.strip()[:200]
                break
    return RunEnding(run_state, None, error_message)


# ---- one reader per ROLE ------------------------------------------------ #


def _molwatch_ending(path) -> RunEnding:
    """The progress log's FOOTER, or `running` when it carries none.

    A molwatch log is SEEDED at prep (`jobset/prep.py::_seed_trajectory_log`),
    so it exists before the engine does: it speaks only once its footer
    concludes, which is what `runfiles.Artifact.output == "progress"` says and
    why an empty one must not outrank a real result.  `read_conclusion`
    states nothing for exactly that case, and it reads as `"running"` here.
    """
    footer = _MG.read_conclusion(path)
    return RunEnding(footer.get("run_state", "running"),
                     relaxed=footer.get("relaxed"))


def _never_final(ending_of: Callable[[Path], RunEnding]) -> Callable:
    """The reading of an output read alone, never ``final``: its ending is
    kept by its version and its stderr's (:data:`_KEPT`)."""
    return lambda path, stderr=None: (ending_of(path), False)


#: THE READINGS THE ROWS NAME (`runfiles.WRITTEN`'s ``reads``, ``ending``):
#: ``(path, stderr) -> (ending, final)``, ``final`` when the output alone
#: stated how it ended (:data:`_FINAL`) -- the SIESTA family's is
#: :func:`siesta_reading`.
pyscf_reading = _never_final(_pyscf_ending)
molwatch_reading = _never_final(_molwatch_ending)


def _stops(role: str) -> Tuple[Tuple[str, ...], Dict[str, str], Dict[str, str]]:
    """WHAT AN OUTPUT'S FAMILY TABLE SAYS OF A STOP, by the output's role --
    its row's ``stops``: ``(the causes that are the job's wall, {cause: the
    advice for it}, {cause: its words})``, the SIESTA family's
    (`siesta_grammar.STOPS`).  A role whose row names none says none of the
    three: a PySCF deck stopped at its wall raises an error its run reads as
    any other failure (`running-a-job.md` § 3.6).  The run script asks
    ``out-of-time`` and ``advice`` only of an output whose role names them
    (`running-a-job.md` § 3.5).  An output whose name says no role
    says none either."""
    if role not in _rf.read_roles("stops"):
        return (), {}, {}
    return _rf.reader(role, "stops")


def wall_causes(role: str) -> Tuple[str, ...]:
    """The causes that are the job's wall, for an output in ``role`` --
    empty where its family names none."""
    return _stops(role)[0]


def advice_of(role: str) -> Dict[str, str]:
    """``{cause: advice}`` for an output in ``role`` -- empty where its
    family keeps none."""
    return _stops(role)[1]


def cause_words(role: str) -> Dict[str, str]:
    """``{cause: its words}`` for an output in ``role`` -- how a stop's
    cause is said to a person; empty where its family names none."""
    return _stops(role)[2]


def verdict_of(endings) -> Optional[Tuple[str, bool]]:
    """WHAT A RUN SAYS IT CONVERGED, from its outputs' endings, the
    speaking output's first -- ``("geometry", ok)`` for a relaxation, else
    ``("SCF", ok)`` -- or ``None`` when they say neither yet: the one rule,
    asked by the status door (`parse.dirs.job.RunStatus.verdict`) and by a
    run of points' report step for each point (`runpoints.stamp_end`,
    `execution/runs-of-points.md` § 4.2).  A PySCF relaxation states its
    verdict in its progress log's footer beside a stdout that states none
    (`model/parse.md` § 2b, P-S1)."""
    said = list(endings)
    for key, words in (("relaxed", "geometry"), ("scf_converged", "SCF")):
        ok = next((getattr(e, key) for e in said
                   if getattr(e, key) is not None), None)
        if ok is not None:
            return (words, bool(ok))
    return None


def verdict_words(verdict: Optional[Tuple[str, bool]]) -> Optional[str]:
    """A verdict in the words a row shows it -- ``geometry yes``, ``SCF
    NO`` -- or ``None`` for none."""
    if verdict is None:
        return None
    return f"{verdict[0]} " + ("yes" if verdict[1] else "NO")


def verdict_read(words: Optional[str]) -> Optional[Tuple[str, bool]]:
    """THE VERDICT a :func:`verdict_words` line states, read back by the
    module that writes the words -- for a record that kept them (a cited
    run's, `transport.compose`) -- or ``None`` for none, or for words it
    never writes."""
    what, _, said = str(words or "").rpartition(" ")
    return (what, said == "yes") if what and said in ("yes", "NO") else None


def not_done_why(verdict: Optional[Tuple[str, bool]], *, counts: bool,
                 missing) -> Optional[str]:
    """WHY A RUN THAT FINISHED IS NOT DONE -- its verdict said NO where it
    counts (*finished, not converged (SCF NO)*), or it lacks a product it
    must hold (*finished without <file>*) -- or ``None``: the one rule and
    its words, asked by the done door (`jobset.continuation.done`) and by a
    run of points' job over its index (`runpoints.rows_of`,
    `execution/runs-of-points.md` § 4.2).  ``missing`` the products not held, each as its message names
    it."""
    if counts and verdict is not None and not verdict[1]:
        return f"finished, not converged ({verdict_words(verdict)})"
    missing = list(missing)
    if missing:
        return f"finished without {', '.join(missing)}"
    return None


#: A POINT ITS ENDED WALK NEVER STARTED -- its state, as every reader says
#: it (`execution/runs-of-points.md` § 1.3, § 4.5): *not run*, never
#: *failed*, for it did not run (the user, 2026-10-30: "definitely not
#: 'failed'").  The one spelling, here beside the run's state rule, so the
#: run door's vocabulary (`job.RUN_STATES`) and the index's reader
#: (`runpoints`) both take it from below them.
NOT_RUN = "not run"
#: A POINT ITS KIND'S PICK NEVER CHOSE -- its run ended on a pick that
#: found nothing, and the point never picked (`execution/runs-of-points.md`
#: § 1.2, *The kind's pick*, rule 5): it did not run, by the kind's choice --
#: never *not run*, never short of done; a run whose every point is done or
#: left out is finished.  Spelled here beside :data:`NOT_RUN`, for the same
#: readers.
LEFT_OUT = "left out"
#: ...AND A POINT'S OTHER WORDS ONCE IT HAS ENDED (`runpoints.state_word`,
#: § 1.3): *done*; *not done*, it ran to its end and is not done; *failed*,
#: it ran and ended with an error -- every point not yet ended is said by
#: its run's state as it stands.
DONE, NOT_DONE, FAILED = "done", "not done", "failed"
ENDED_WORDS = (DONE, NOT_DONE, FAILED, NOT_RUN, LEFT_OUT)


def points_state(states) -> str:
    """A RUN OF POINTS' STATE once nothing in it runs -- THE RUN'S STATE IS
    ITS POINTS' RUNS': ``finished`` when every one finished, converged or
    not -- which is the converged column's (`job-system.md`, rule 4) --
    else ``failed``.  The one rule, asked over ``states``, each point's run
    state, by the status door (`jobset.continuation.points_verdict`) and by
    a run of points' report step for its finish (`runpoints.run_state`,
    `execution/runs-of-points.md` § 4.4) -- a point :data:`LEFT_OUT`
    counting as finished: its kind chose not to run it (§ 1.2, rule 7)."""
    return ("finished" if all(s in ("finished", LEFT_OUT) for s in states)
            else "failed")


def holds(folder, product) -> bool:
    """Does ``folder`` hold ``product`` -- a file's name (a path below the
    folder), or several sets of names of which one set, whole, must be
    there (a polarized transmission's two channel files stand where the
    unpolarized one does; `transport.stages.products_of`)?  The done
    rule's own question, asked by the done door (`jobset.continuation.
    done`) and by a run of points' report step over its index
    (`runpoints.rows_of`)."""
    folder = Path(folder)
    if isinstance(product, str):
        return (folder / product).is_file()
    return any(all((folder / f).is_file() for f in group) for group in product)


def product_words(product) -> str:
    """``product`` as a message names it: the file, or each set joined."""
    if isinstance(product, str):
        return product
    return " or ".join(" and ".join(group) for group in product)


def ending_of(path, *, stderr=None) -> RunEnding:
    """How the run that wrote *path* ended -- dispatched on the file's ROLE.

    ``stderr`` names the file the engine's stderr went to when its output
    does not carry it -- SIESTA's, whose run script keeps it in the session log
    (a PySCF log takes its stderr in, ``2>&1``).

    The one door for *"how did this end"* over a run-output file.  The role
    comes from `runfiles.role_of`, which reads it off the name without a
    label, so a caller holding one path needs nothing else.

    Refuses a file that is not run output rather than answering `unknown`:
    every run-output row names its reader (the catalogue checks it as it
    loads), so reaching this raise means a caller asked about the wrong file
    -- a mistake to hear about, not to absorb.  Read errors are
    NOT absorbed here either; the collecting loop is where fail-soft belongs,
    and it catches `OSError` alone so a role mistake still surfaces.
    """
    role = _rf.role_of(Path(path).name)
    reader = _rf.reader(role, "ending") if role else None
    if reader is None:
        raise ValueError(
            f"{Path(path).name!r} is not a run-output file: its role is "
            f"{role!r}, and the run-output roles are "
            f"{', '.join(_rf.run_output_roles())}.")
    if stderr is not None and not _rf.stderr_apart(role):
        raise ValueError(
            f"{Path(path).name!r} carries its engine's stderr itself; only an "
            f"output whose catalogue row leaves it apart is read beside a "
            f"separate one (`runfiles.stderr_apart`).")
    # ONCE PER VERSION (:data:`_KEPT`): a file that has not changed is not
    # read again, and an output that stated its own end is kept by its own
    # version whatever the stderr (:data:`_FINAL`).
    version = version_of(path)
    if version is not None:
        got = _kept(_FINAL, version)
        if got is not None:
            return got
    key = (str(path), version,
           None if stderr is None else version_of(stderr))
    got = _kept(_KEPT, key)
    if got is not None:
        return got
    got, final = reader(path, stderr)
    if final and version is not None:
        _keep(_FINAL, version, got)
    else:
        _keep(_KEPT, key, got)
    return got


#: EACH FILE'S ENDING, KEPT BY THE FILE'S VERSION -- its path, size and
#: modification time, and the stderr file's beside it -- so a run asked about
#: again and again (a Results viewer following it, `web/results.md` § 4.1)
#: reads a file only when it has changed.  An ending is a pure function of
#: the files it reads.  Bounded, oldest out.
_KEPT: "OrderedDict[Any, RunEnding]" = OrderedDict()
#: A SIESTA output that STATED HOW IT ENDED, by its own version: its ending
#: reads no other file, so no stderr changes it -- and a parse that has just
#: read that version hands its reading over (:func:`keep_reading`), so a load
#: reads the file once (`watch/test_api_load.py`).
_FINAL: "OrderedDict[Any, RunEnding]" = OrderedDict()
_KEPT_MAX = 512
_LOCK = threading.Lock()


def version_of(path) -> Optional[Tuple[str, int, int]]:
    """A file's version -- its path, size and modification time -- or
    ``None`` when it is not there."""
    try:
        st = Path(path).stat()
    except OSError:
        return None
    return (str(path), st.st_size, st.st_mtime_ns)


def keep_reading(path, version, read: Dict[str, Any]) -> None:
    """A SIESTA output's reading, done by a parse of ``version`` -- kept as
    the file's ending when the output stated how it ended (an ending no
    other file changes) and the file is still that version, so the ending
    reader does not read it again."""
    if (version is None or read["run_state"] not in CONCLUDED
            or version_of(path) != version):
        return
    _keep(_FINAL, version, _ending_of_reading(read))


def _kept(table: "OrderedDict", key) -> Optional[RunEnding]:
    with _LOCK:
        got = table.get(key)
        if got is not None:
            table.move_to_end(key)
        return got


def _keep(table: "OrderedDict", key, ending: RunEnding) -> None:
    with _LOCK:
        table[key] = ending
        table.move_to_end(key)
        while len(table) > _KEPT_MAX:
            table.popitem(last=False)




# ---- The shell's door onto this reader ------------------------------------ #
#
# THE WRAPPER ASKS, IT DOES NOT GREP (`execution/run-reports.md` § 2.3).
# This module travels beside every job, so the wrapper runs it with the
# job's own python and the markers keep their one home.

def _family(output: str) -> str:
    """The role of the output asked about -- whose row's ``stops`` answer
    for it (:func:`_stops`)."""
    return _rf.role_of(Path(output).name)


#: THE VERB the monitor's bundle answers this module's questions by
#: (`monitor.BUNDLE_VERBS`; the run script's `_mb_ending`, `runwrap`).
ENDING_VERB = "ending"

#: What a shell may ask, by what it MEANS, never by an engine's marker --
#: each answered by the exit status (0 yes, 1 no), from the asked output's
#: own family.  ``out-of-time``: the engine stopped itself at the job's wall
#: (:func:`wall_causes`).
QUESTIONS: Dict[str, Callable[[RunEnding, str], bool]] = {
    "out-of-time": lambda e, output: e.cause in wall_causes(_family(output)),
}

#: What a shell may have SAID, printed, exit 0 where there are words and 1
#: where there are none.  ``advice``: what to do about the cause, where its
#: family's table gives more than its words (:func:`advice_of`), the output
#: named.
SAYS: Dict[str, Callable[[RunEnding, str], Optional[str]]] = {
    "advice": lambda e, output: (
        advice_of(_family(output))[e.cause].format(output=output)
        if e.cause in advice_of(_family(output)) else None),
}


def say(end: RunEnding) -> str:
    """The ending as one line -- what the wrapper prints after a failure,
    when the process is gone: an output with no ending in it says so."""
    bits = [end.run_state if end.run_state != "running"
            else "the output states no ending"]
    if end.error_message:
        bits.append(end.error_message)
    if end.scf_converged is not None:
        bits.append("SCF converged" if end.scf_converged
                    else "SCF did not converge")
    if end.relaxed is not None:
        bits.append("geometry relaxed" if end.relaxed
                    else "geometry did not converge within its moves")
    return " -- ".join(bits)


def main(argv=None) -> int:
    """``OUTPUT [--stderr FILE] [QUESTION]`` -- beside a job,
    ``"$_mb_py" -I mb_monitor.pyz ending ...`` (the bundle's entry hands ``ending``
    here; `runfiles.MONITOR_BUNDLE`): with a question, the exit status answers
    it (:data:`QUESTIONS`), or the words are printed, exit 0 where there are
    any (:data:`SAYS`); without one, the ending is printed as :func:`say`
    words it.  ``--stderr`` is :func:`ending_of`'s.  2 when the output cannot
    be read or the question is not one."""
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    stderr = None
    if "--stderr" in args:
        at = args.index("--stderr")
        if at + 1 >= len(args):
            print("_run_ending: --stderr names a file", file=sys.stderr)
            return 2
        stderr = args[at + 1]
        del args[at:at + 2]
    if not args:
        print(f"usage: {_rf.MONITOR_BUNDLE} {ENDING_VERB} OUTPUT "
              f"[--stderr FILE] [QUESTION]", file=sys.stderr)
        return 2
    if len(args) > 1 and args[1] not in QUESTIONS and args[1] not in SAYS:
        print(f"_run_ending: not a question: {args[1]!r} "
              f"({', '.join([*QUESTIONS, *SAYS])})", file=sys.stderr)
        return 2
    # A QUESTION TAKES NOTHING BEYOND THE OUTPUT -- said as usage, before
    # any reading: a question asked wrong is not an ending that cannot be
    # read.
    if len(args) > 2:
        print(f"_run_ending: {args[1]!r} takes no argument, given "
              f"{len(args) - 2}", file=sys.stderr)
        return 2
    try:
        end = ending_of(args[0], stderr=stderr)
        if len(args) == 1:
            print(say(end))
            return 0
        if args[1] in SAYS:
            words = SAYS[args[1]](end, args[0])
            if words:
                print(words)
            return 0 if words else 1
        return 0 if QUESTIONS[args[1]](end, args[0]) else 1
    except Exception as exc:                          # noqa: BLE001
        # THE DOOR HAS THREE ANSWERS, and a reading that stops for any reason
        # is the third -- the ending cannot be read -- never *no*, which would
        # drop a hint without a word.  Why, on stderr,
        # which the run's session log keeps.
        print(f"_run_ending: the ending cannot be read -- "
              f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.pyscf.end_lines",
                "molbuilder.parse.engines.molwatch_grammar",
                "molbuilder.runfiles",
                "molbuilder.parse.engines.siesta_grammar",
                "molbuilder.parse.engines.siesta_reader")
