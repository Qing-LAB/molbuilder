"""The Jobs tab's routes -- the jobs on this machine, each one's acts, and a
calculation launched (`web/tabs.md` § 4a; `web/web-api.md` § 4, *Jobs*).

ONE MORE SURFACE OF THE TERMINAL'S VERBS.  The list and each act are
`molbuilder jobs`'s entries (`job_acts`), the launch is `jobset launch`'s
(`submit.plan_launch` -> `submit.send_launch`), run in a process of its own
as Task setup's prep is (`jobset.entry_process`): a click and a typed line do
the same act and write the same lines in the calculation's ledger
(`execution/job-system.md` § 6.0, § 6.0a).  Each route collects what its
entry said and serves it; it keeps no rule of its own.

EVERY ROUTE ASKS THE GATE ON RUNNING CODE HERE, the notebook's
(`admin.refuse_running_code`, `ops/access-control.md` § 2.0): launching runs
an engine as the account serving the page, and stopping or cancelling acts
on that account's processes and its queue.
"""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from ._shared import bounded_int, err

bp = Blueprint("jobs", __name__)


@bp.before_request
def _gated():
    """The gate, asked of every route here before anything runs."""
    from ..admin import refuse_running_code
    return refuse_running_code()


def _body() -> dict:
    """The request's JSON object -- ``{}`` for none."""
    body = request.get_json(silent=True)
    return body if isinstance(body, dict) else {}


def _refused(exc):
    """An act's refusal, as its verb says it: 400, a job not on file 404."""
    return err(str(exc), 404 if exc.missing else 400)


@bp.get("/api/jobs")
def api_jobs():
    """THE JOBS ON THIS MACHINE -- `molbuilder jobs status`'s one entry,
    served (`job_acts.status`), an ended job's address removed there,
    once, and ``said`` what that verb says when none is on file; beside
    it the account's other jobs on this machine's scheduler
    (`job_acts.others`)."""
    from ...job_acts import others, status
    listed = status()
    return jsonify({"ok": True, "jobs": [r.to_dict() for r in listed.jobs],
                    "said": listed.said, "queue": others()})


@bp.get("/api/jobs/<job_id>/log")
def api_jobs_log(job_id: str):
    """A JOB'S FILES -- `molbuilder jobs log <id>` (`job_acts.log`): each
    file's path and its last ``lines``, ``which`` the one."""
    from ...job_acts import LOG_LINES, ActRefused, log
    which = request.args.get("which") or None
    if which not in (None, "out", "err"):
        return err("which is out or err", 400)
    try:
        lines = bounded_int("lines", request.args.get("lines"), LOG_LINES,
                            10000)
        got = log(job_id, lines=lines, only=which)
    except ValueError as exc:
        return err(str(exc), 400)
    except ActRefused as exc:
        return _refused(exc)
    return jsonify({"ok": True, "said": got.said, "files": got.files,
                    "lines": got.lines})


def _two_clicks(job_id: str, shown, done):
    """A stop, a forget or a cancel -- ``dry``, what it will do (``shown``),
    nothing done or written; else done (``done``), the second click the
    question's *yes* (`jobset.ask.page_yes`), written in the calculation's
    ledger with the act where the act asks one."""
    from ...job_acts import ActRefused
    from ...jobset.ask import page_yes
    try:
        if _body().get("dry"):
            return jsonify({"ok": True, "shown": shown(job_id)})
        return jsonify({"ok": True, "said": done(job_id, page_yes)})
    except ActRefused as exc:
        return _refused(exc)


@bp.post("/api/jobs/<job_id>/stop")
def api_jobs_stop(job_id: str):
    """STOP A JOB -- `molbuilder jobs stop <id>` (`job_acts.stop`)."""
    from ...job_acts import stop, stop_shown
    return _two_clicks(job_id, stop_shown, stop)


@bp.post("/api/jobs/<job_id>/forget")
def api_jobs_forget(job_id: str):
    """FORGET A JOB -- `molbuilder jobs forget <id>` (`job_acts.forget`)."""
    from ...job_acts import forget, forget_shown
    return _two_clicks(job_id, forget_shown, forget)


@bp.post("/api/jobs/<job_id>/notify")
def api_jobs_notify(job_id: str):
    """A JOB'S MESSAGES OFF OR ON -- `molbuilder jobs notify <id> off|on`
    (`job_acts.notify`)."""
    from ...job_acts import ActRefused, notify
    off = _body().get("off")
    if not isinstance(off, bool):
        return err("off is true or false", 400)
    try:
        return jsonify({"ok": True, "said": notify(job_id, off)})
    except ActRefused as exc:
        return _refused(exc)


@bp.post("/api/jobs/queue/<job_id>/cancel")
def api_jobs_cancel(job_id: str):
    """CANCEL A QUEUE JOB MOLBUILDER DID NOT LAUNCH (`job_acts.cancel`):
    ``dry``, the line it will run; else the line run, or the scheduler's
    refusal in its words.  No ledger and no question: the job has no
    calculation."""
    from ...job_acts import cancel, cancel_shown
    return _two_clicks(job_id, cancel_shown,
                       lambda job, _asks_nothing: cancel(job))


@bp.post("/api/jobs/launch")
def api_jobs_launch():
    """LAUNCH ONE GROUP, OR ONE FAILED STAGE AGAIN, THROUGH THE ONE ENTRY
    (`job-system.md` § 6.0, *From the Jobs tab*) -- in a process of its
    own, as Task setup's prep (`jobset.entry_process`).  ``plan: true``: the
    plan as the terminal shows it before it asks, and its name, nothing
    written.  Else ``plan_id`` names the plan shown -- none is refused here,
    before the entry -- and the plan made now is sent if it is that one,
    Send the question's *yes*."""
    from .files import _existing, _resolve_within_roots
    body = _body()
    shown_only = bool(body.get("plan"))
    plan_id = body.get("plan_id") or None
    # NOTHING IS SENT UNSEEN: a Send names the plan it showed.
    if not shown_only and not plan_id:
        return err("a Send names the plan it showed (plan_id) -- show the "
                   "plan first.", 400)
    if not body.get("dest"):
        return err("no calculation folder given", 400)
    dest = _existing(_resolve_within_roots(body["dest"]), "dir")
    from ...jobset.entry_process import (EntryProcessFailed,
                                         EntryRefusedApart, run_entry_apart)
    try:
        wire = run_entry_apart({"verb": "launch", "dest": str(dest),
                                "group": body.get("group"),
                                "stage": body.get("stage"),
                                "mode": body.get("mode"),
                                "plan": shown_only, "plan_id": plan_id})
    except EntryProcessFailed as exc:
        return err(str(exc), 500)
    except EntryRefusedApart as no:
        return err(str(no), no.status, **no.extra)
    return jsonify({"ok": True, **wire})
