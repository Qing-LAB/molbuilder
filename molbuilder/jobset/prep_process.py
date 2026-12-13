"""The prep entry in a process of its own -- the page's Preview and Prep.

A server keeps the modules it loaded when it started; after a code change it
would prepare with its old modules beside the new files on disk (the user,
2026-12-05: a vibration prep answered "No module named
'siesta_epsimg_reader'").  So the Task setup page's two prep calls run the
entry -- :func:`prep.prep_task`, the terminal's own -- in a fresh Python of
the same environment (`web/task-setup.md` § 11.2): the request on stdin, the
answer on stdout, both JSON.  Preview and Prep then run the same code as each
other and as the files on disk, and a plan cannot change between them for
any reason but the inputs.

The answer is the entry's whole: the prep's own wire form (``wire``,
:meth:`prep.PrepSaid.to_wire`), or its refusal in its words -- ``refused``
(with the findings and notes it had found by then), ``stopped`` (a write that
failed), ``file_refused`` (a file it cannot read).  This module writes the
answer and reads it back: the server sees the wire form, or the refusal
raised (:class:`PrepRefusedApart`, :class:`persist.FileRefused`).  A process
that ends without an answer is a fault, said with the last line it wrote.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict


class PrepProcessFailed(RuntimeError):
    """The process ended without an answer: a fault, never a refusal."""


class PrepRefusedApart(Exception):
    """The entry's refusal, as the server answers it: ``status`` 400 for a
    refusal -- with ``extra``, the findings and notes it had found by then
    -- or 500 for a write that failed (`web-api.md` § 1)."""

    def __init__(self, words: str, status: int, extra: Dict[str, Any]):
        super().__init__(words)
        self.status = status
        self.extra = extra


def prepare_apart(request: Dict[str, Any]) -> Dict[str, Any]:
    """The entry's wire form for ``request`` -- ``{dest, kind, groups,
    stage, target, preview, plan_id}`` -- from a process of its own: this
    process's Python and environment, and THIS process's own code folder
    first on its path, so it runs the code on disk of the tree the server
    runs, never another copy an environment's path names.  A refusal is
    raised: :class:`PrepRefusedApart`, or :class:`persist.FileRefused` for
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
            raise PrepRefusedApart(got["stopped"], 500, {})
        raise PrepRefusedApart(
            got["refused"], 400,
            {k: got[k] for k in ("findings", "notes") if k in got})
    said = [ln for ln in done.stderr.splitlines() if ln.strip()]
    raise PrepProcessFailed(
        "the prep ended without an answer"
        + (f": {said[-1].strip()}" if said else
           f" (exit code {done.returncode})"))


def answer(request: Dict[str, Any]) -> Dict[str, Any]:
    """In the process of its own: run the entry -- an acting verb
    (`persist.acting`, `job-contracts.md` § 6.1b) -- and say its answer,
    with the notes of what it read (``read_notes``)."""
    from ..persist import acting, notes
    with acting("prep"), notes() as noted:
        got = _answer(request)
    return {**got, "read_notes": list(noted)}


def _answer(request: Dict[str, Any]) -> Dict[str, Any]:
    """:func:`answer`'s entry, run."""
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
