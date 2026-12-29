"""AN ENTRY RUN IN A PROCESS OF ITS OWN -- the prep entry, Task setup's
Preview and Prep, and the launch entry, the Jobs tab's plan and Send: THE
ONE WAY a page runs an entry apart (`web/task-setup.md` § 11.2).

A server keeps the modules it loaded when it started; after a code change it
would prepare with its old modules beside the new files on disk (the user,
2026-12-05: a vibration prep answered "No module named
'siesta_epsimg_reader'").  So the Task setup page's two prep calls run the
entry -- :func:`prep.prep_task`, the terminal's own -- in a fresh Python of
the same environment (`web/task-setup.md` § 11.2): the request on stdin, the
answer on stdout, both JSON.  Preview and Prep then run the same code as each
other and as the files on disk, and a plan cannot change between them for
any reason but the inputs.

The Jobs tab's plan and Send run the launch's entry (`submit.plan_launch`
-> `submit.send_launch`) the same way, for the same reason (the person,
2026-12-28: "separate process like prep"): the request names its verb,
``prep`` or ``launch``, and the child asks that verb's entry
(`job-system.md` § 6.0, *From the Jobs tab*).

The answer is the entry's whole: the prep's own wire form (``wire``,
:meth:`prep.PrepSaid.to_wire`; a launch's, :func:`_launched`), or its
refusal in its words -- ``refused``
(with the findings and notes it had found by then), ``stopped`` (a write that
failed), ``file_refused`` (a file it cannot read).  This module writes the
answer and reads it back: the server sees the wire form, or the refusal
raised (:class:`EntryRefusedApart`, :class:`persist.FileRefused`).  A process
that ends without an answer is a fault, said with the last line it wrote.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict


class EntryProcessFailed(RuntimeError):
    """The process ended without an answer: a fault, never a refusal."""


class EntryRefusedApart(Exception):
    """The entry's refusal, as the server answers it: ``status`` 400 for a
    refusal -- with ``extra``, the findings and notes it had found by then
    -- or 500 for a write that failed (`web-api.md` § 1)."""

    def __init__(self, words: str, status: int, extra: Dict[str, Any]):
        super().__init__(words)
        self.status = status
        self.extra = extra


def run_entry_apart(request: Dict[str, Any]) -> Dict[str, Any]:
    """The entry's wire form for ``request`` -- a prep's ``{verb: "prep",
    dest, kind, groups, stage, target, preview, plan_id}``, or a launch's
    ``{verb: "launch", dest, group, stage, mode, plan, plan_id}`` -- from a
    process of its own: this process's Python and environment, and THIS
    process's own code folder first on its path, so it runs the code on
    disk of the tree the server runs, never another copy an environment's
    path names.  A refusal is
    raised: :class:`EntryRefusedApart`, or :class:`persist.FileRefused` for
    the edge to answer."""
    import os
    from .. import source_first
    env = dict(os.environ)
    env["PYTHONPATH"] = source_first(env.get("PYTHONPATH"))
    done = subprocess.run(
        [sys.executable, "-m", __name__],
        input=json.dumps(request), capture_output=True, text=True, env=env)
    if done.returncode == 0 and done.stdout.strip():
        got = json.loads(done.stdout)
        # WHAT THE PREP READ, SAID THERE, is said here, where the server's
        # edge collects it (`job-contracts.md` § 6.1b).
        from ..persist import said as _said
        for words in got.get("read_notes") or ():
            _said(str(words))
        if "wire" in got:
            return got["wire"]
        if "file_refused" in got:
            from ..persist import FileRefused
            raise FileRefused(got["file_refused"])
        if "stopped" in got:
            raise EntryRefusedApart(got["stopped"], 500, {})
        raise EntryRefusedApart(
            got["refused"], 400,
            {k: got[k] for k in ("findings", "notes") if k in got})
    said = [ln for ln in done.stderr.splitlines() if ln.strip()]
    raise EntryProcessFailed(
        f"the {request['verb']} ended without an answer"
        + (f": {said[-1].strip()}" if said else
           f" (exit code {done.returncode})"))


def answer(request: Dict[str, Any]) -> Dict[str, Any]:
    """In the process of its own: run the entry the request's verb names --
    ``prep`` or ``launch`` -- as that acting verb
    (`persist.acting`, `job-contracts.md` § 6.1b), and say its answer, with
    the notes of what it read (``read_notes``)."""
    from ..persist import acting, notes
    verb = request["verb"]
    with acting(verb), notes() as noted:
        got = {"prep": _prepared, "launch": _launched}[verb](request)
    return {**got, "read_notes": list(noted)}


def _launched(request: Dict[str, Any]) -> Dict[str, Any]:
    """THE JOBS TAB'S LAUNCH, run (`job-system.md` § 6.0, *From the Jobs
    tab*): a group, or one failed stage again, in ``mode`` -- told as the
    terminal's `launch task --group N` or `--stage S` with `--mode` is, a
    run here left in the background.  With ``plan``, the plan as the
    terminal shows it before it asks -- the configuration files that
    answered, then the plan (`submit.launch_shown`) -- and its name
    (`LaunchPlan.identity`), nothing written; else the plan made now, sent
    if it is the one ``plan_id`` names, Send the question's *yes*, and what
    the terminal prints after: the state saved, what was sent
    (`submit.launch_results`), the next step (`runstatus.next_step_said`)
    -- with the job's id and the calculation's folder."""
    from ..calculation import NotACalculation, open as open_calc
    from ..persist import FileRefused
    from ..runtime_config import config_provenance, format_provenance
    from .ask import page_yes
    from .commands import TASK
    from .runstatus import next_step_said
    from .submit import (MODE_TYPED, SubmitError, launch_footer,
                         launch_results, launch_shown, launch_told,
                         plan_launch, send_launch)
    try:
        calc = open_calc(Path(request["dest"]), as_prepared=True)
    except (NotACalculation, OSError, ValueError) as exc:
        return {"refused": str(exc)}
    shown_only = bool(request.get("plan"))
    # WHAT THE VERB IS TOLD, as the terminal's: the kind, what was named,
    # the mode as `--mode` says it, which config files answered -- on every
    # line it writes in the ledger.
    prov = config_provenance(project_dir=calc.base)
    told = launch_told(TASK, stage=request.get("stage"),
                       group=request.get("group"), mode=request["mode"],
                       flags=[], mode_source=MODE_TYPED, provenance=prov)
    plan = None
    try:
        plan = plan_launch(calc, mode=request["mode"],
                           only=request.get("stage"), told=told,
                           record=not shown_only, group=request.get("group"),
                           background=True)
        if shown_only:
            return {"wire": {
                "shown": (format_provenance(prov).splitlines()
                          + launch_shown(plan, launch_footer(calc, plan,
                                                             task=True))),
                "plan_id": plan.identity()}}
        results = send_launch(plan, said=page_yes(),
                              shown=request.get("plan_id"))
    except SubmitError as exc:
        # THE STATE A REDO RESTORES, named where the person reads it -- a
        # send refused after its save too (`checkpointing.md` § 9).
        saved = plan.saved if plan is not None else None
        return {"refused": (f"{saved}\n{exc}" if saved else str(exc))}
    except FileRefused as exc:
        return {"file_refused": str(exc)}
    job = next((r.address.id for r in results if r.address is not None),
               None)
    return {"wire": {
        "said": (([plan.saved] if plan.saved else [])
                 + launch_results(results, background=plan.background)
                 + next_step_said(calc).splitlines()),
        "job": job, "folder": str(calc.base)}}


def _prepared(request: Dict[str, Any]) -> Dict[str, Any]:
    """THE PREP ENTRY, run (`prep.prep_task`) -- Task setup's Preview and
    Prep."""
    from ..calculation import NotACalculation, open as open_calc
    from ..persist import FileRefused
    from .errors import PrepError, PrepStopped
    from .model import Resources
    from .prep import prep_said, prep_task
    dest = Path(request["dest"])
    try:
        calc = open_calc(dest)
    except (NotACalculation, OSError, ValueError) as exc:
        return {"refused": str(exc)}
    try:
        answers = prep_task(
            calc, request["kind"], groups=tuple(request.get("groups") or ()),
            stage=request.get("stage"), target=request.get("target"),
            allocation=Resources(), preview=bool(request.get("preview")),
            plan_id=request.get("plan_id"))
    except PrepStopped as exc:
        return {"stopped": str(exc)}
    except PrepError as exc:
        return {"refused": str(exc),
                "findings": [i.to_json() for i in exc.findings],
                "notes": list(exc.notes)}
    except FileRefused as exc:
        return {"file_refused": str(exc)}
    return {"wire": prep_said(answers, dest).to_wire()}


def main() -> None:
    """Read the request from stdin and write the answer to stdout -- and
    nothing else there: what the entry prints goes to stderr."""
    request = json.load(sys.stdin)
    out, sys.stdout = sys.stdout, sys.stderr
    try:
        said = answer(request)
    finally:
        sys.stdout = out
    json.dump(said, out)
    out.flush()


if __name__ == "__main__":
    main()
