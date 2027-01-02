"""A RUN'S PLUGINS -- what runs because something happened to a run, the run's
summary, and who may write it (`execution/monitor-plugins.md`).

MODULE  run_plugins (floor 1 and the standard library; it travels beside
        every job in ``mb_monitor.pyz``, and in the bundle of each plugin a
        job runs, `runwrap.members`)
ROLE    :func:`raise_event` -- the one entry an event is raised by: each of
        the run's plugins that runs at it, in the table's order, and what each
        answered added to the summary; :func:`table_of` -- the table as it
        was when the run's job was prepared; :func:`add` and
        :func:`read_summary` -- the run's summary; :func:`take` and
        :func:`keeper` -- the lock that says which job keeps it;
        :func:`summary` -- the plugin every run has; :func:`main` -- one
        plugin run alone, the bundles' verb ``plugin``
USED-BY the monitor, and the report steps of a run's own script
        (`monitor._concluded_main`, `monitor._point_main`); launch
        (`jobset.submit`) and `jobset.materialize.consolidate`, in
        molbuilder's own process; the views
        (`jobset.runstatus`), which read the summary

A PLUGIN is a function ``(run, event, point, *, handed) -> lines``: the run's
folder, the event, at ``point_ended`` the point's folder below the run, and
what whoever raised the event has read already (``None`` where nothing).  The
lines are the summary's (:func:`result_line_of`, :func:`reading_line`); what
it writes of the run's results it writes itself, through each file's writer.
IN A JOB each runs in a process of its own, which is what its ``timeout`` can
stop; in molbuilder's process, where a person waits, none is stopped.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# TWO WAYS, because this module travels beside a job.
try:                                        # inside molbuilder
    from . import persist as _persist
    from . import runfiles as _rf
    from . import runpoints as _rp
    from . import runrecord as _rr
    from .wrapper_log import say
except ImportError:                         # beside a job, in a bundle
    import persist as _persist  # type: ignore[no-redef]
    import runfiles as _rf  # type: ignore[no-redef]
    import runpoints as _rp  # type: ignore[no-redef]
    import runrecord as _rr  # type: ignore[no-redef]
    from wrapper_log import say  # type: ignore[no-redef]

#: WHAT CAN HAPPEN TO A RUN (`execution/monitor-plugins.md` § 2).
EVENTS = FILLED, STEP_FINISHED, POINT_ENDED, ENDED, ASKED = (
    "filled", "step_finished", "point_ended", "ended", "asked")

#: The verb a bundle runs one plugin by, alone in its own process.
PLUGIN_VERB = "plugin"

#: The two files' schemas, and the lock's.
TABLE_SCHEMA = "molbuilder/run-plugins@1"
SUMMARY_SCHEMA = "molbuilder/run-summary@1"
LOCK_SCHEMA = "molbuilder/run-summary-lock@1"
_TABLE_FAMILY = _persist.Family.of(TABLE_SCHEMA)
_SUMMARY_FAMILY = _persist.Family.of(SUMMARY_SCHEMA)
_LOCK_FAMILY = _persist.Family.of(LOCK_SCHEMA)

#: WHAT A SUMMARY'S LINE IS ABOUT: the file itself, the run's result, or a
#: plugin.
ABOUT_FILE, ABOUT_RESULT, ABOUT_PLUGIN = "file", "result", "plugin"
#: A plugin's own two outcomes; a reading's are `parse.by_role.OUTCOMES`.
DONE, FAILED = "done", "failed"
#: The outcomes that say nothing went wrong.
_WELL = (DONE, "read")

#: THE JOB'S NUMBER, in molbuilder's name for it (`scheduler/kinds.JOB_ID`):
#: this module travels without `kinds`, so the name is spelled once here, as
#: `kinds.py` allows.
JOB_ID_VARIABLE = "MB_JOB_ID"


@dataclass(frozen=True)
class Entry:
    """ONE PLUGIN OF A RUN, as its job's table holds it: its ``name``, the
    part ``run`` names, the events it runs ``when``, its ``timeout`` and
    ``every`` in seconds, and the ``program`` -- the bundle beside the job --
    its module is in."""
    name: str
    run: str
    when: Tuple[str, ...]
    timeout: float
    every: Optional[float] = None
    program: str = ""


@dataclass(frozen=True)
class Table:
    """A RUN'S PLUGINS as its job was prepared with them: whose run it is --
    its stage's ``names``, its calculation's ``kind`` and ``engine`` -- the
    part that answers its result's facts (``result_facts``, ``None`` where
    its pair names none) with the ``facts_program`` it is in, and the
    ``entries`` in order."""
    names: "_rf.RunNames"
    kind: str
    engine: str
    result_facts: Optional[str]
    facts_program: str
    entries: Tuple[Entry, ...]


@dataclass(frozen=True)
class Outcome:
    """What one plugin did at an event: whether it ended well, why not in
    ``words``, and the ``lines`` it answered."""
    plugin: str
    ok: bool
    words: str = ""
    lines: Tuple[Dict[str, Any], ...] = ()

    @property
    def troubles(self) -> Tuple[Dict[str, Any], ...]:
        """Its lines that did not end well, as a summary's are."""
        return tuple(line for line in self.lines if _ill(line))


@dataclass(frozen=True)
class Summary:
    """A RUN'S SUMMARY as it stands (:func:`read_summary`): its newest
    ``facts`` (``None`` while it has none), and ``troubles`` -- the newest
    line of each plugin and point that did not end well, as written."""
    facts: Optional[Dict[str, Any]] = None
    troubles: Tuple[Dict[str, Any], ...] = ()
    newest: Mapping[Tuple, Dict[str, Any]] = field(default_factory=dict)


# --------------------------------------------------------------------- #
#  The table                                                             #
# --------------------------------------------------------------------- #

def table_record(table: Table) -> Dict[str, Any]:
    """``table`` as its file holds it (`runfiles.PLUGINS_FILE`) -- what prep
    writes beside a run script and :func:`table_of` reads back."""
    return {"schema": TABLE_SCHEMA,
            "label": table.names.label, "stage": table.names.stage,
            "kind": table.kind, "engine": table.engine,
            "result_facts": table.result_facts,
            "facts_program": table.facts_program,
            "plugins": [dataclasses.asdict(e) for e in table.entries]}


def table_of(run) -> Optional[Table]:
    """THE RUN'S PLUGINS, as its job was prepared with them, or ``None`` for
    a run prepared before jobs had any -- which has no summary and no lock
    (`execution/monitor-plugins.md` § 6)."""
    path = Path(run) / _rf.PLUGINS_FILE
    if not path.is_file():
        return None
    got = _persist.read_record(path, _TABLE_FAMILY)
    return Table(names=_rf.RunNames(got["label"], got["stage"]),
                 kind=got["kind"], engine=got["engine"],
                 result_facts=got["result_facts"],
                 facts_program=got["facts_program"],
                 entries=tuple(Entry(**{**e, "when": tuple(e["when"])})
                               for e in got["plugins"]))


# --------------------------------------------------------------------- #
#  The summary                                                           #
# --------------------------------------------------------------------- #

def result_line_of(facts: Mapping[str, Any]) -> Dict[str, Any]:
    """The line that says the run's result's ``facts``."""
    return {"about": ABOUT_RESULT, "facts": dict(facts)}


def reading_line(outcome: str, point: str, words: str = "") -> Dict[str, Any]:
    """The line of a plugin's reading of ``point``: its outcome
    (`parse.by_role.OUTCOMES`) and why in ``words``."""
    return {"about": ABOUT_PLUGIN, "outcome": outcome, "point": point,
            "words": words}


def trouble_said(line: Mapping[str, Any]) -> str:
    """A PLUGIN'S LINE THAT DID NOT END WELL, in the one sentence every view
    says it: the plugin, the point where it is about one, its outcome and
    why."""
    at = f", {line['point']}" if line.get("point") else ""
    return (f"{line['plugin']}{at}: {line['outcome']}"
            + (f" -- {line['words']}" if line.get("words") else ""))


def _ill(line: Mapping[str, Any]) -> bool:
    return (line["about"] == ABOUT_PLUGIN
            and line.get("outcome") not in _WELL)


def _key(line: Mapping[str, Any]) -> Tuple:
    """What ``line`` is the newest of: the result, or a plugin and the point
    it read."""
    if line["about"] == ABOUT_PLUGIN:
        return (ABOUT_PLUGIN, line.get("plugin"), line.get("point"))
    return (line["about"],)


def _said(line: Mapping[str, Any]) -> Dict[str, Any]:
    """``line`` without its time: what a repeat is told by."""
    return {k: v for k, v in line.items() if k != "at"}


def _path(run, role: str) -> Path:
    table = table_of(run)
    if table is None:
        raise ValueError(f"{run} keeps no summary: it has no "
                         f"{_rf.PLUGINS_FILE}")
    return Path(run) / table.names.name(role)


def _read_lines(path: Path) -> List[Dict[str, Any]]:
    """Every whole line of the summary at ``path``: one cut short as its
    writer was killed is passed over."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return []
    out = []
    for raw in text.splitlines():
        try:
            line = json.loads(raw)
        except ValueError:
            continue
        if isinstance(line, dict) and "about" in line:
            out.append(line)
    if out and out[0]["about"] == ABOUT_FILE:
        _SUMMARY_FAMILY.written(out[0], label=_persist.file_label(path))
    return out


def _summary_of(lines: Sequence[Mapping[str, Any]]) -> Summary:
    newest: Dict[Tuple, Dict[str, Any]] = {}
    for line in lines:
        newest[_key(line)] = dict(line)
    result = newest.get((ABOUT_RESULT,))
    return Summary(
        facts=result["facts"] if result is not None else None,
        troubles=tuple(filter(_ill, newest.values())),
        newest=newest)


def read_summary(run) -> Optional[Summary]:
    """THE RUN'S SUMMARY as it stands, or ``None`` for a run that keeps none
    (:func:`table_of`)."""
    if table_of(run) is None:
        return None
    return _summary_of(_read_lines(_path(run, _rf.ROLE_SUMMARY)))


def _first_line(run) -> Dict[str, Any]:
    """The line about the file: its schema, the run, who started it and
    when."""
    import getpass
    try:
        who = getpass.getuser()
    except (KeyError, OSError):             # a user id the machine cannot name
        who = str(os.getuid())
    table = table_of(run)
    return {"about": ABOUT_FILE, "schema": SUMMARY_SCHEMA,
            **_persist.written_by(),
            "run": f"{table.names.stage}/{Path(run).resolve().name}",
            "by": f"{who}@{socket.gethostname()}", "at": _rr.stamp()}


def _news(held: Summary, lines: Sequence[Mapping[str, Any]]
          ) -> List[Dict[str, Any]]:
    """``lines`` that say something ``held`` does not: no repeat of the
    newest of its key, and no success where nothing had failed."""
    newest, out = dict(held.newest), []
    for line in lines:
        key = _key(line)
        before = newest.get(key)
        if (before is not None and _said(before) == _said(line)
                or before is None and line.get("outcome") in _WELL):
            continue
        newest[key] = {**line, "at": _rr.stamp()}
        out.append(newest[key])
    return out


def _as_text(lines: Sequence[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(line, ensure_ascii=False) + "\n"
                   for line in lines)


def add(run, lines: Sequence[Mapping[str, Any]]) -> None:
    """``lines`` ADDED AT THE END of the run's summary, each with its time
    (`execution/monitor-plugins.md` § 5): what repeats the newest line of its
    key is left out, a last line cut short is closed first, and the file is
    begun where there is none.  The job's own programs take turns
    (`runrecord.turn`)."""
    path = _path(run, _rf.ROLE_SUMMARY)
    with _rr.turn(path.parent):
        there = _read_lines(path)
        news = _news(_summary_of(there), lines)
        text = _as_text(([] if there else [_first_line(run)]) + news)
        if not text:
            return
        with open(path, "a+b") as fh:
            if fh.tell():
                fh.seek(-1, os.SEEK_END)
                if fh.read(1) != b"\n":
                    text = "\n" + text
            fh.write(text.encode("utf-8"))


def _made_anew(run, lines: Sequence[Mapping[str, Any]]) -> None:
    """The run's summary WRITTEN WHOLE from ``lines``, in place of the one
    there (`execution/monitor-plugins.md` § 6, a rebuild)."""
    path = _path(run, _rf.ROLE_SUMMARY)
    _persist.write_bytes(path, _as_text(
        [_first_line(run), *_news(Summary(), lines)]).encode("utf-8"))


# --------------------------------------------------------------------- #
#  The lock                                                              #
# --------------------------------------------------------------------- #

def _this_job() -> Dict[str, str]:
    """The job this program runs in: its scheduler's number, or for a run
    started directly its machine and its session."""
    host = socket.gethostname()
    return {"job": os.environ.get(JOB_ID_VARIABLE)
            or f"{host}-{os.getsid(0)}", "machine": host}


def keeper(run) -> Optional[Dict[str, Any]]:
    """THE JOB THAT KEEPS THE RUN'S SUMMARY AND RESULTS, as its lock says it
    -- ``{job, machine, at}`` -- or ``None`` where none does.  Whether that
    job is still going is the run door's answer, never the lock's."""
    if table_of(run) is None:
        return None
    path = _path(run, _rf.ROLE_SUMMARY_LOCK)
    if not path.is_file():
        return None
    return _persist.read_record(path, _LOCK_FAMILY)


def _is_ours(keeps) -> bool:
    """Whether ``keeps``, a run's :func:`keeper`, is the job this program
    runs in."""
    return keeps is not None and all(keeps.get(k) == v
                                     for k, v in _this_job().items())


def take(run) -> None:
    """THE RUN'S LOCK NAMES THIS JOB, whatever was there.  The job's end
    releases it (:func:`raise_event`, ``ended``), and a job that is killed
    leaves it."""
    if not _is_ours(keeper(run)):
        _persist.write_json(_path(run, _rf.ROLE_SUMMARY_LOCK),
                            {"schema": LOCK_SCHEMA, **_this_job(),
                             "at": _rr.stamp()})


# --------------------------------------------------------------------- #
#  An event                                                              #
# --------------------------------------------------------------------- #

#: WHEN EACH PLUGIN LAST RAN at ``step_finished`` in this process -- the
#: monitor's, which alone raises it -- by run and plugin.
_ran: Dict[Tuple[str, str], float] = {}


def _waits(run: Path, e: Entry, now: float) -> bool:
    last = _ran.get((str(run), e.name))
    return (e.every is not None and last is not None
            and now - last < e.every)


def raise_event(run, event: str, point: Optional[str] = None, *,
                handed: Any = None, entries: Optional[Sequence[Entry]] = None,
                now: Optional[float] = None) -> List[Outcome]:
    """SOMETHING HAPPENED TO THE RUN: each plugin that runs at ``event``, in
    the table's order, and what each answered added to the summary
    (`execution/monitor-plugins.md` § 3).

    IN A JOB (``entries`` not given) the table is the job's own, each plugin
    runs in its own process and is stopped at its ``timeout``, and the job
    holds the run's lock from its start to the end of its ``ended``.
    IN MOLBUILDER'S PROCESS ``entries`` are this release's
    (`kind_table.plugins_of`) and run here; ``asked`` writes the summary whole
    again.

    ``handed`` is what whoever raises it has read already; ``now`` the
    monitor's clock.  IT RAISES NOTHING a plugin did: a failure is logged,
    said in the summary and in its :class:`Outcome`, and the next event tries
    again."""
    if event not in EVENTS:
        raise ValueError(f"{event!r} is no event of a run "
                         f"({', '.join(EVENTS)})")
    run = Path(run).resolve()
    table = table_of(run)
    in_job = entries is None
    if in_job:
        if table is None:
            return []
        entries = table.entries
        if event == STEP_FINISHED and not _is_ours(keeper(run)):
            # THE JOB HAS LET GO, its end come while its monitor was waking
            # -- or the monitor is a person's (`molbuilder monitor`), which
            # watches a run and keeps nothing of it.
            return []
    now = time.time() if now is None else now
    due = [e for e in entries if event in e.when
           and not (event == STEP_FINISHED and _waits(run, e, now))]
    if not due:
        return []
    out: List[Outcome] = []
    lines: List[Dict[str, Any]] = []
    if in_job:
        take(run)
    for e in due:
        _ran[(str(run), e.name)] = now
        got, words = (_in_its_own_process(run, e, event, point, handed)
                      if in_job else _here(run, e, event, point, handed))
        said = [{**line, **({"plugin": e.name}
                            if line["about"] == ABOUT_PLUGIN else {})}
                for line in got]
        said.append({"about": ABOUT_PLUGIN, "plugin": e.name,
                     "outcome": DONE if words is None else FAILED,
                     "words": words or ""})
        out.append(Outcome(e.name, words is None, words or "",
                           tuple(said)))
        if in_job:
            if words is not None:
                say("WARN", f"plugin {e.name}: {event}: {words}")
            _added(run, said)
        else:
            lines += said
    if not in_job and table is not None:
        try:
            (_made_anew if event == ASKED else add)(run, lines)
        except (OSError, ValueError) as exc:
            out.append(Outcome("summary", False, _why(exc)))
    if in_job and event == ENDED:
        _path(run, _rf.ROLE_SUMMARY_LOCK).unlink(missing_ok=True)
    return out


def _added(run: Path, lines) -> None:
    """:func:`add` in a job, where a summary that cannot be written stops
    nothing."""
    try:
        add(run, lines)
    except (OSError, ValueError) as exc:
        say("WARN", f"the run's summary was not added to: {_why(exc)}")


def _why(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _here(run: Path, e: Entry, event: str, point, handed
          ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """One plugin run in this process: its lines, and why it failed."""
    try:
        return list(_rp.part(e.run)(run, event, point, handed=handed)), None
    except Exception as exc:                            # noqa: BLE001
        return [], _why(exc)


def _in_its_own_process(run: Path, e: Entry, event: str, point, handed
                        ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """One plugin run by its bundle, stopped at its ``timeout``: its lines,
    and why it failed.  What it prints goes to the session log."""
    program = _program(run, point, e.program)
    if program is None:
        return [], f"{e.program} is not beside the job"
    asked = [sys.executable, "-I", str(program), PLUGIN_VERB, e.run,
             str(run), event, "--point", point or "",
             "--handed", json.dumps(handed)]
    try:
        done = subprocess.run(asked, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, timeout=e.timeout)
    except subprocess.TimeoutExpired:
        return [], f"stopped: it took longer than its {e.timeout:g} s"
    except OSError as exc:
        return [], _why(exc)
    try:
        answer = json.loads(done.stdout.decode("utf-8"))
        return answer["lines"], answer["failed"]
    except (ValueError, KeyError, TypeError):
        return [], (f"it exited with code {done.returncode} and answered "
                    f"nothing; its reason is in the session log")


def _program(run: Path, point: Optional[str], name: str) -> Optional[Path]:
    """The bundle ``name`` a plugin runs from: beside the one this module was
    itself loaded from, else -- this module asked from the package, no bundle
    of its own -- in the run's folder or the point's."""
    bundle = Path(__file__).resolve().parent
    beside = [bundle.parent] if bundle.is_file() else []
    for folder in (*beside, run, *([run / point] if point else [])):
        if name and (folder / name).is_file():
            return folder / name
    return None


def main(argv: Sequence[str]) -> int:
    """``plugin REF RUN EVENT --point P --handed JSON``: one plugin run alone,
    its answer printed as JSON -- ``{lines, failed}`` -- and everything it
    prints itself sent to the session log."""
    import argparse
    import traceback
    p = argparse.ArgumentParser(prog=PLUGIN_VERB)
    p.add_argument("ref")
    p.add_argument("run")
    p.add_argument("event", choices=EVENTS)
    p.add_argument("--point", default="")
    p.add_argument("--handed", default="null")
    a = p.parse_args(list(argv))
    lines: List[Dict[str, Any]] = []
    failed = None
    with contextlib.redirect_stdout(sys.stderr):
        try:
            lines = list(_rp.part(a.ref)(Path(a.run), a.event,
                                         a.point or None,
                                         handed=json.loads(a.handed)))
        except Exception as exc:                        # noqa: BLE001
            traceback.print_exc()
            failed = _why(exc)
    print(json.dumps({"lines": lines, "failed": failed}))
    return 0


# --------------------------------------------------------------------- #
#  The plugin every run has                                              #
# --------------------------------------------------------------------- #

def summary(run, event: str, point: Optional[str] = None, *,
            handed: Any = None) -> List[Dict[str, Any]]:
    """THE RUN'S RESULT'S FACTS, as its pair names them (the kind table's
    ``result_facts``), for the run's summary -- none for a pair that names
    none, a run that holds none yet, or one that keeps no summary."""
    table = table_of(run)
    if table is None or table.result_facts is None:
        return []
    program = _program(Path(run), point, table.facts_program)
    if program is not None and __package__ in (None, ""):
        # THE FACTS' MODULE IS IN ANOTHER BUNDLE of the job's: a vibration's
        # in the one its result is written by.
        sys.path.append(str(program))
    facts = facts_of(run, table.names, table.result_facts,
                     handed=handed if event == STEP_FINISHED else None)
    return [] if facts is None else [result_line_of(facts)]


def facts_of(run, names, ref: str, *, handed: Any = None
             ) -> Optional[Dict[str, Any]]:
    """The facts of the run's result by the part ``ref`` names, handed the
    run's output as the monitor reads it: what it has already read
    (``handed``), or its one reading pass, made only where the part asks."""
    def reading():
        if handed is not None:
            return SimpleNamespace(**handed)
        # THE MONITOR, under its name beside a job: asked only in its own
        # bundle, which it is the program of.
        WatchedRun = _rp.part("molbuilder.monitor:WatchedRun" if __package__
                              else "mb_monitor:WatchedRun")
        now = time.time()
        return WatchedRun(names=names, directory=Path(run)).read(now, now)
    return _rp.part(ref)(Path(run), names, reading)


__all__ = ["EVENTS", "FILLED", "STEP_FINISHED", "POINT_ENDED", "ENDED",
           "ASKED", "PLUGIN_VERB", "JOB_ID_VARIABLE", "Entry", "Table",
           "Outcome", "Summary", "table_record", "table_of", "raise_event",
           "take", "keeper", "add", "read_summary", "result_line_of",
           "reading_line", "trouble_said", "summary", "facts_of", "main"]

#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.persist",
                "molbuilder.runfiles",
                "molbuilder.runpoints",
                "molbuilder.runrecord",
                "molbuilder.wrapper_log")
