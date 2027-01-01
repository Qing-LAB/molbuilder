"""Trajectory-loader API endpoints (live-update polling + parser
auto-detection).  This module exposes ONLY the JSON API endpoints
consumed by the /results trajectory inspector (see
``lib/inspectors/trajectory.js`` + ``lib/trajectory/core.js``).

Routes (registered with no url_prefix; each carries its own full path):

    POST /api/watch/load       JSON {"path": "..."} or multipart upload
                                ``path`` may be either a single file or
                                a run's folder, which the run door
                                resolves to one file (``runs.openable``;
                                ``docs/model/parse.md`` § 5.1).
    GET  /api/watch/data       poll for changes (mtime-based; names its file)

Flow on /results: the user picks a trajectory file in the Projects
sidebar; the registry mounts the trajectory inspector; the inspector
core POSTs to /api/watch/load with the absolute path, then polls
/api/watch/data every ~15 s while the mtime advances.  The directory
branch of /api/watch/load ASKS the run door's `runs.openable` -- *what
should a viewer load here* -- and does not restate its rule, which is
`model/parse.md` § 5.1-§ 5.2.

Format support is plugin-style: see ``molbuilder/parse/`` for the
registered parsers and the auto-detection registry
(``model/parse.md`` § 3).

State model: a single global "current file" dict guarded by a Lock.
This is intentional -- the trajectory inspector is single-user /
single-tab by design (one inspector mounted at a time; see
docs/design.md for the original rationale).
"""

from __future__ import annotations

import os
import sys
import tempfile
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

from flask import Blueprint, jsonify, request
from ._shared import err

from molbuilder.parse import (
    ParseError,
    detect as detect_parser,
)
from molbuilder.jobset.runstatus import point_steps, run_answer
from molbuilder.runs import engine_at, openable, run_of, view_of
from molbuilder.parse.engines._helpers import (
    trajectory_payload,
)


bp = Blueprint("watch", __name__)

# Single global "current file" state.  A single user / single tab is
# the expected usage so a plain dict + lock is enough; no need for
# sessions.
_lock = Lock()
_state: Dict[str, Any] = {
    "path":     None,
    "mtime":    None,
    "data":     None,
    "parser":   None,    # the TrajectoryParser class chosen for this file
    "uploaded": False,   # True when the active file was uploaded via
                         # the file-picker (one-shot, no live watching)
    "parts_said": None,  # which runs its steps came from, where they are
                         # read across runs (`runstatus.point_steps`)
}

# Track the last temp file we created from a file-picker upload so
# we can clean it up when a new upload comes in.  An atexit hook
# also clears it on clean process exit (Ctrl-C of the dev server),
# so a workflow of "spin up dev server, drop one upload, Ctrl-C" does
# not leave a /tmp/molwatch_* file behind.  SIGKILL / power loss
# can't be caught; /tmp self-cleans on reboot.
import atexit as _atexit
_last_temp_upload: Optional[str] = None


@_atexit.register
def _cleanup_last_temp_upload() -> None:                # pragma: no cover
    global _last_temp_upload
    if _last_temp_upload:
        _remove_temp_quietly(_last_temp_upload)
        _last_temp_upload = None


def _parser_name(parser_cls_or_none) -> Optional[str]:
    """Return the stable ``.name`` identifier on a TrajectoryParser
    subclass (e.g., ``"siesta"``, ``"molwatch"``), or ``None`` when
    no parser is registered yet.  Used by ``_refresh_if_changed`` to
    detect concurrent-load swaps without relying on class-object
    identity (``is``) -- the name attribute is the documented
    stable identifier shared with engine_metadata + error messages.
    """
    return getattr(parser_cls_or_none, "name", None) \
        if parser_cls_or_none is not None else None


def _remove_temp_quietly(path: str) -> None:
    """Best-effort delete of a temp-upload file with smarter error
    handling than ``try / except OSError: pass``.

    File-already-gone is benign (the user may have raced an external
    sweep on /tmp).  Other OSErrors (permission denied, EBUSY) are
    NOT benign -- the temp file leaks and the operator should know.
    Log to stderr rather than swallow so degraded /tmp permissions
    surface in the server log instead of silently leaking files.
    """
    try:
        os.remove(path)
    except FileNotFoundError:
        # Race-with-something-else-deleting-it; benign.
        pass
    except OSError as exc:
        print(f"[watch] failed to remove temp upload {path!r}: "
              f"{type(exc).__name__}: {exc}", file=sys.stderr)


def _refuse_if_not_a_trajectory(parser_cls):
    """``None`` if this parser answers a trajectory, else the refusal's
    sentence, which the route answers through the one builder (`err`, 400).

    `/api/watch/*` is the TRAJECTORY route: everything after detection
    reads ``.frames``, so a single-geometry file -- one the app itself
    writes and the parser reads perfectly -- is refused here by name
    rather than failing as a 500.

    Measured on ``<job>_optimized.xyz``, PySCF's final geometry.  It is
    normally ABSORBED into the run's ``.molwatch.log`` entry
    (`results.md` § 2.3) so the picker never offers it -- but absorption
    narrows the MENU, not what can be opened, and every other route to
    this one (a pasted path, `molbuilder watch parse`, a restored
    session) reaches it.  A saved structure -- a pair, read whole by
    ``structure-pair`` (`model/parse.md` § 4) -- is refused the same way:
    it is no run's frames.

    A parser declares its own answer in ``output``, so this asks rather
    than guesses, and names the file's real kind in the refusal instead
    of failing at the first attribute that is missing.
    """
    from molbuilder.parse.types import trajectory_refusal
    from molbuilder.runfiles import ROLE_GEOM_TRAJ, ROLE_MOLWATCH

    said = trajectory_refusal(parser_cls, parser_cls.label)
    if said is None:
        return None
    return (f"{said} This viewer shows a run's frames over time, from the "
            f"run's {ROLE_MOLWATCH} (or a *{ROLE_GEOM_TRAJ}); a structure "
            f"opens in the Results tab's structure preview or on the "
            f"Molbuilder tab.")


def _answer(state, search_dir) -> Dict[str, Any]:
    """THE WATCH ANSWER'S COMMON PART, one builder: what every load and poll
    of the active file says of it -- its path and mtime, its engine
    (:func:`_engine_of`, ``search_dir`` the run directory, ``None`` for an
    upload), the parser's label, the frames, the run's targets as the page
    draws them (`trajectory_log.keys`, the page spells no key), and whether
    it was uploaded.  Each door adds its own fields (`web/results.md`
    § 4.1)."""
    parser_cls = state["parser"]
    fmt = _engine_of(search_dir, state["data"], parser_cls)
    return {"ok":       True,
            "path":     state["path"],
            "mtime":    state["mtime"],
            "format":   fmt,
            # WHAT THE VIEWER SAYS OF A RUN OF THIS ENGINE -- its SCF line's
            # heading, its step's word, what it says before the first
            # energy -- the engine table's (`engine_table.ViewerWords`);
            # `None` for a run no engine of the table declares, which the
            # page says in its own neutral words.
            "viewer_words": _viewer_words(fmt),
            "label":    parser_cls.label,
            "data":     state["data"],
            "targets":  _targets_of(state["data"]),
            "uploaded": bool(state.get("uploaded")),
            # WHICH RUNS ITS STEPS CAME FROM, where they are read across
            # runs -- a force-constant call continued over runs -- composed
            # once by the view (`runstatus.point_steps`), `None` for a file
            # read alone (`web/trajectory.md` § 4).
            "parts_said": state.get("parts_said")}


def _viewer_words(engine) -> Optional[Dict[str, str]]:
    """The trajectory viewer's words for a run of ``engine`` -- its
    record's ``viewer_words`` -- or ``None`` for a name the engine table
    does not hold (a format a parser found, `_engine_of`'s fallback)."""
    import dataclasses
    from molbuilder.engine_table import engine as _engine, engines
    if engine not in engines():
        return None
    return dataclasses.asdict(_engine(engine).viewer_words)


def _engine_of(search_dir, payload, parser_cls) -> str:
    """WHICH ENGINE PRODUCED THIS RUN -- not which parser read it.

    Two different facts, and `web-api.md` (the `/api/watch/*` row) states
    the rule: *"`format` names the ENGINE that ran; `label` names the
    PARSER that read the file."*  They coincide for an engine-native
    file -- a SIESTA `.out` is read by the parser called `siesta` -- and
    diverge for the canonical `.molwatch.log`, read by the parser called
    `molwatch` whatever wrote it.

    NOTHING IS COMPUTED HERE.  `running-a-job.md` § 4.2 owns the rule, and
    the run door answers it (`runs.engine_at`): a folder of a calculation
    is its description's engine; a folder no calculation claims, read on
    its own, the engine its files declare.

    **`source_format` is the fallback, reached whenever the engine is not
    declared** -- an upload, which has no run directory, and a run
    directory that declares nothing (a hand-made run; `web-api.md`, the
    watch row) -- so what the parser found is the best honest answer --
    including the bare ``"molwatch"`` of a log
    with no ``# engine:`` header, which is the neutral case the client
    already branches on.  It is NOT an engine field in general
    (``siesta-mdnc``, ``pyscf-geom`` and ``siesta-xv`` all live in it),
    which is precisely why the declared engine is asked first: reading
    this one AS the engine is the substitution the rule above forbids,
    and it is the bug this signature exists to make impossible.
    """
    if search_dir:
        declared = engine_at(search_dir)
        if declared != "unknown":
            return declared
    return (payload or {}).get("source_format") or parser_cls.name


def _frame0_structure(
    data: "Optional[Dict[str, Any]]", view
) -> "Optional[Dict[str, Any]]":
    """Frame 0 as a STRUCTURE ENVELOPE, with what the run says about it --
    ``view``, the run's view the same load answers with (:func:`_load_view`,
    :func:`_run_notices`), so the directory is read once per load, not once
    per consumer.

    `web-api.md` § 1: *"the browser sends what it holds; it never sends a
    document it wrote"*. The pieces are all here --
    the frames from the parsed logs, the labels from the run's input script,
    the box from its output's lattice, else its deck's record -- so the
    assembly belongs here too.

    Returns ``None`` when there are no frames.  A field the run's deck states
    that the structure refuses is REFUSED, the structure's own
    ``ValueError``, which the path load answers with its sentence: the view
    applies every field the deck states (`model/atom-index.md` § 4.2, I5), and
    a run shown without the one it could not apply would be shown in an order
    nothing marks.  (A block that cannot be read at all is refused before here,
    by the run door.)
    """
    frames = (data or {}).get("frames")
    if not frames:
        return None
    first = frames[0]
    return view.structure([a[0] for a in first],
                          [a[1:4] for a in first]).to_dict()


def _load_view(data: Optional[Dict[str, Any]], *,
               output: Optional[str] = None, traj: Any = None,
               run_state: Optional[str] = None):
    """THE VIEW OF THE RUN the opened file belongs to (`runs.view_of`): its
    labels and box from its own deck, its record from `run_info` -- the one
    view every door that builds a structure from a run asks, built once per
    load, ``run_state`` how the run stands where the load asked it.  No run
    of ours, as for an upload: the output's own lattice and record alone."""
    frames = (data or {}).get("frames")
    return view_of(run_of(output) if output else None, output=output,
                   traj=traj, n_atoms=len(frames[0]) if frames else None,
                   lattice=(data or {}).get("lattice"), run_state=run_state)


def _run_notices(view) -> List[Dict[str, Any]]:
    """WHAT THE LOAD SAYS OF THE RUN its file belongs to -- a deck written
    before the order its atoms are in was recorded (`model/atom-index.md`
    § 4.2, I9) -- the load's one run view (:func:`_load_view`) asked; none for
    an upload, which has no run.

    What the run says about the structure it ran on -- the labels its deck
    declared, its box, its ``info`` -- rides frame 0's envelope
    (:func:`_frame0_structure`), built by the same view: the structure,
    once, and nothing beside it saying it again (`web-api.md` § 1).  Only
    the LOAD sends either; a POLL omits both, which the browser reads as
    *keep* (`web/trajectory.md` § 5.1)."""
    from molbuilder.periodicity_gate import notices_for_report
    from molbuilder.workingcopy_structure import ORDER_UNSTATED, read_notice
    return notices_for_report(
        [read_notice(ORDER_UNSTATED, view.order_unstated)]
        if view.order_unstated else [])


def _refresh_if_changed() -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Re-parse the current file iff its mtime has advanced.

    Returns ``(state, None)`` on success or ``(None, error_message)`` on
    failure.  Cheap when the file is unchanged.

    Locking strategy: snapshot path/mtime/parser under the lock, then
    drop the lock during the actual parse.  After parsing we re-acquire
    and only commit the result if the active file hasn't changed under us
    (defensive against a /api/watch/load racing with a /api/watch/data
    poll).

    **Dropping the lock does NOT stop this blocking other requests**
    (measured 2026-09-03).  The
    parse is pure Python, so it holds the GIL: with a 25 MB ``.out`` it
    runs 4.7 s and every other request in the process drops to about 8%
    of full speed for the whole of it; 51 MB is 9.6 s.  Releasing the
    lock lets another request *enter* -- it does not let it *run*.

    The file is re-parsed WHOLE whenever its mtime advanced.  **This has
    never been a problem in practice** (user, 2026-09-03) -- a small-lab
    server does not see concurrent heavy requests -- so the numbers are
    recorded rather than acted on, and `web-api.md` § 1a says what to do
    if it ever does arise.
    """
    # ---- Snapshot under the lock --------------------------------
    with _lock:
        path = _state["path"]
        if not path:
            return None, "No file loaded yet."
        cached_mtime = _state["mtime"]
        parser_cls   = _state["parser"]

    if not os.path.isfile(path):
        return None, f"File not found: {path}"
    try:
        mtime = os.path.getmtime(path)
    except OSError as exc:
        return None, str(exc)

    # ---- Cheap path: nothing changed ----------------------------
    if mtime == cached_mtime:
        with _lock:
            return dict(_state), None

    # ---- Parse OUTSIDE the lock ---------------------------------
    # Parsers return a TrajectoryResult; the trajectory page reads its own
    # payload (`trajectory_payload`), so we adapt at the boundary.
    with _lock:
        uploaded = bool(_state.get("uploaded"))
    try:
        traj = parser_cls.parse(path)
        # A POINT'S STEPS READ ACROSS RUNS, joined by the one view
        # (`runstatus.point_steps`, `web/trajectory.md` § 4); an upload
        # belongs to no run.
        traj, parts_said = ((traj, None) if uploaded
                            else point_steps(path, traj))
        new_data = trajectory_payload(traj)
    except Exception as exc:  # pragma: no cover - defensive
        return None, f"Parse error: {exc}"
    new_data["stop_reason"] = _stop_reason(traj, path)
    # WHETHER THE FILE'S OWN ENDING DID NOT REACH ITS END -- stopped, or out
    # of memory: the one door's two (`_run_ending.FAILED_STATES`) -- what a
    # viewer reads for a file that belongs to no run (`web/trajectory.md`
    # § 4), never a copy of the two kept by the page.
    from molbuilder.parse.engines._run_ending import FAILED_STATES
    new_data["stopped"] = getattr(traj, "run_state", None) in FAILED_STATES
    # THE MEMORY CAP THE RUN SET, in the one spelling of a size
    # (`units.size_words`) -- its `max_memory_mb`, in MiB.
    new_data["memory_cap_words"] = _memory_cap_words(new_data)
    # THE RATE IS THE RUN'S STAMPED SCF ROWS' (`model/parse.md` § 2a P-T4,
    # § 5c): the SIESTA tee or a PySCF progress log, by the one rule the run
    # record reads them by, re-read with the output.  ``None`` -- not stated
    # -- for a run with none.
    # The timing log is THE RUN'S, found through the run door
    # (`runs.run_of`) -- read back with the run's label, never one guessed
    # off the folder's decks (plan B11).
    from molbuilder.parse.dirs.record import scf_timing_of
    _run = run_of(path)
    new_data["scf_timing"] = (scf_timing_of(_run) if _run is not None
                              else None) or None

    # ---- Re-acquire to commit (skip if a concurrent /api/load
    #      already swapped to a different file under us) ---------
    #
    # Parser comparison by ``.name``: ``is`` works today but is fragile to
    # future detection refactors.
    with _lock:
        if (_state["path"] == path
                and _parser_name(_state["parser"]) == parser_cls.name):
            _state["data"]  = new_data
            _state["mtime"] = mtime
            _state["parts_said"] = parts_said
        # THE PARSE ITSELF rides the answer, not the state: a load hands it
        # to the run's view so the same file is not parsed again for it
        # (`_load_view`), and nothing holds it past the request.
        out = dict(_state)
        out["parsed"] = (path, traj)
        return out, None


def _memory_cap_words(data) -> Optional[str]:
    """The run's memory cap (``runtime_info.max_memory_mb``) in words, or
    ``None`` where its header states none."""
    from molbuilder.units import finite_number, size_words
    rt = (data or {}).get("runtime_info") or {}
    mb = finite_number(rt.get("max_memory_mb"))
    return size_words(mb * 1024 ** 2) if mb is not None else None


def _stop_reason(traj, path) -> Optional[str]:
    """Why a stopped run stopped, in words: the cause the file's own parse
    carries -- the ending reader's (`model/parse.md` § 2b), so the file is
    not read a second time for it -- worded by the file's family's table,
    asked by its role (`_run_ending.cause_words`).  ``None`` for a run that
    did not stop, or a format that names no cause."""
    from molbuilder.parse.engines._run_ending import (FAILED_STATES,
                                                      cause_words)
    if getattr(traj, "run_state", None) not in FAILED_STATES:
        return None
    from molbuilder.runfiles import role_of
    cause = getattr(traj, "cause", None)
    return (cause_words(role_of(os.path.basename(path)) or "").get(cause)
            if cause else None)


def _targets_of(data) -> Optional[Dict[str, Any]]:
    """``{source, force_tol_ev_ang, said}`` from a trajectory's
    ``runtime_info.convergence_targets``, through the log's own rule
    (`trajectory_log.keys.targets_of`), or ``None`` where it states
    none."""
    from molbuilder.trajectory_log import keys as _K
    rt = data.get("runtime_info") if isinstance(data, dict) else None
    ct = (rt or {}).get("convergence_targets")
    leaf = _K.targets_of(ct)
    if not leaf:
        return None
    tol = leaf.get(_K.MAX_FORCE_TOL)
    return {"source": (ct or {}).get("source"),
            "force_tol_ev_ang": (float(tol) if isinstance(tol, (int, float))
                                 and not isinstance(tol, bool) else None),
            "said": _K.targets_said(ct)}


def _watch_file(path: str, raw_path: Optional[str] = None,
                resolved_from_dir: Optional[str] = None
                ) -> Optional[Tuple[str, int]]:
    """THE FILE ``path`` TAKEN UP AS THE ONE WATCHED (`web-api.md`, the
    `/api/watch/*` row):
    its parser detected before it is committed, so an unsupported file
    does not blank out a working one, and a file no trajectory refused --
    ``(words, status)`` -- else ``None``, the state set for a parse at the
    next read.  The load's, and a poll's whose server holds no file (a
    restart).  ``raw_path`` and ``resolved_from_dir``: the folder a load
    was given, which its refusal names."""
    try:
        parser_cls = detect_parser(path)
    except ParseError as exc:
        # ParseError, NOT just UnknownFormatError.  `detect()` also
        # raises AmbiguousFormatError when two parsers claim one
        # file, and that is its SIBLING, not its subclass
        # (`parse/errors.py`).  The message names the clashing
        # parsers, so a 400 carrying it is useful.
        return str(exc), 400
    refusal = _refuse_if_not_a_trajectory(parser_cls)
    if refusal is not None and resolved_from_dir is not None:
        # A FOLDER WHOSE RESULT IS NO TRAJECTORY -- a transmission run's, its
        # calculation's report at its point (`runs.openable`) -- is said so,
        # with where it opens, never sent to a log the run does not write.
        refusal = (f"{raw_path} opens {path} -- {parser_cls.label}, which "
                   f"the Results tab shows; this viewer shows a run's frames "
                   f"over time.")
    if refusal is not None:
        return refusal, 400
    with _lock:
        _state["path"]     = path
        _state["mtime"]    = None      # force a re-parse next time
        _state["data"]     = None
        _state["parser"]   = parser_cls
        _state["uploaded"] = False
        _state["parts_said"] = None
    return None


@bp.route("/api/watch/load", methods=["POST"])
def api_load():
    """Two body shapes:

      * multipart/form-data with a single file field "file" -- file
        is saved to a temp file and parsed (one-shot, no live update);
      * application/json with {"path": "..."} -- server reads the
        absolute path off disk and polls it for live updates.

    The multipart branch is the file-picker fallback for users who
    don't want to type an absolute path.
    """
    # ---- multipart upload (file-picker mode) -----------------------
    if "file" in request.files:
        return _api_load_multipart(request.files["file"])

    # ---- JSON path (live-watch mode) -------------------------------
    body = request.get_json(silent=True) or {}
    raw_path = (body.get("path") or "").strip()
    if not raw_path:
        return err("Empty path.", 400)
    # The JSON-path mode routes through the fence like every other
    # path-taking endpoint, per web-api.md § 2.1: it constrains to the
    # projects tree; a path not there is the one must-exist answer.
    from .files import _existing, _resolve_within_roots
    raw_path = str(_existing(_resolve_within_roots(raw_path)))

    # If the user passed a directory, the run door picks the file to load
    # (`runs.openable`); a regular file is loaded as it is.
    resolved_from_dir: Optional[str] = None
    if os.path.isdir(raw_path):
        # A DIRECTORY RESOLVES TO ONE FILE, the run door's answer -- this
        # chain is the whole of it.
        #
        # STAGES ARE SEPARATE RUNS.  A ladder's stages are separate
        # directories, and the person picks one stage and judges it.  Stitching them into one
        # trajectory is not a view this project offers -- that is what the
        # bench summary is for, where comparison IS the question.
        path, attempts = openable(raw_path)
        if path is None:
            tried = "\n  ".join(attempts) if attempts else "(no candidates)"
            return err(
                f"Nothing here a viewer can open:\n"
                f"  {raw_path}\n"
                f"What was tried:\n"
                f"  {tried}\n"
                f"Point the viewer at a run's folder -- one prep "
                f"opened -- or at one of its files.",
                404)
        resolved_from_dir = raw_path
    else:
        path = raw_path

    refused = _watch_file(path, raw_path, resolved_from_dir)
    if refused is not None:
        return err(*refused)

    state, fault = _refresh_if_changed()
    if fault:
        return err(fault, 500)
    run, state, fault = _with_the_run(state)
    if fault:
        return err(fault, 500)
    # The run's view, ONCE per load, for the structure envelope and the
    # notice alike, with the file this load opened and its parse handed on:
    # the relaxation record is of the file on screen.  The parse rides only when it is of that file -- a load racing this
    # one can swap the state between the parse and here.
    # How the run stands rides too, so the view asks it once with this
    # answer: the run's answer above, where it is of that file.
    _parsed = state.get("parsed")
    view = _load_view(state["data"], output=path,
                      traj=(_parsed[1] if _parsed and _parsed[0] == path
                            else None),
                      run_state=(run["state"] if run is not None
                                 and state.get("path") == path else None))
    try:
        frame0 = _frame0_structure(state["data"], view)
    except ValueError as exc:
        return err(
            f"{path}: the run's structure could not be "
            f"read from what its deck states -- {exc}",
            400)
    return jsonify({
        **_answer(state, resolved_from_dir or os.path.dirname(path)),
        "resolved_from":    resolved_from_dir,
        # HOW THE RUN THIS FILE BELONGS TO IS DOING -- the one door's answer,
        # which the viewer follows (`web/results.md` § 4.1).
        "run":              run,
        # FRAME 0 AS AN ENVELOPE -- what the viewer installs, the run's
        # labels, box and `info` in it (`_frame0_structure`).
        "structure":        frame0,
        "notices":          _run_notices(view),
    })


def _api_load_multipart(uploaded_file):
    """Save the uploaded file to a tempdir, parse, and stash the temp
    path on _state.  Future /api/watch/data polls work like always but the
    mtime never advances (we don't write to the temp file again), so
    the data effectively snapshots at upload time.

    Old temp uploads are cleaned up when a new one comes in -- a
    process restart drops the rest.
    """
    global _last_temp_upload

    if not uploaded_file or not uploaded_file.filename:
        return err("Empty filename.", 400)

    # KEPT UNDER ITS OWN NAME, a unique prefix before it: a reader is
    # chosen by the file's name (`model/parse.md` § 4 -- geomeTRIC's
    # `_geom_optim.xyz` is `pyscf`'s), so an engine's file uploaded is read
    # as it would be in its run's folder (`web-api.md`, `/api/watch/load`).
    # A file comes alone, so a pair's `.xyz` uploaded is read with no
    # sidecar beside it, by `xyz`.  The basename alone, so no path reaches the
    # temp name.
    #
    # mkstemp (R6) reserves a unique filename atomically, so two uploads
    # in the same second cannot overwrite each other while a parser is
    # reading the file.
    safe_name = os.path.basename(uploaded_file.filename) or "upload"
    try:
        # mkstemp returns (fd, path) with an atomically-reserved
        # unique filename.  Close the fd immediately and let
        # ``uploaded_file.save(path)`` reopen the path -- werkzeug's
        # FileStorage.save expects either a path string or a
        # writable binary stream.
        tmp_fd, tmp_path = tempfile.mkstemp(
            prefix="molwatch_", suffix=f"_{safe_name}",
        )
        os.close(tmp_fd)
        uploaded_file.save(tmp_path)
    except OSError as exc:
        return err(f"Failed to write upload: {exc}", 500)

    try:
        parser_cls = detect_parser(tmp_path)
    except ParseError as exc:
        # Don't keep an undetectable upload around.  ParseError covers
        # AmbiguousFormatError as well -- see the note in
        # :func:`_watch_file`.
        _remove_temp_quietly(tmp_path)
        return err(str(exc), 400)

    refusal = _refuse_if_not_a_trajectory(parser_cls)
    if refusal is not None:
        _remove_temp_quietly(tmp_path)
        return err(refusal, 400)

    with _lock:
        # Clean up any previous upload's temp file.
        if _last_temp_upload and _last_temp_upload != tmp_path:
            _remove_temp_quietly(_last_temp_upload)
        _last_temp_upload = tmp_path
        _state["path"]     = tmp_path
        _state["mtime"]    = None
        _state["data"]     = None
        _state["parser"]   = parser_cls
        _state["uploaded"] = True
        _state["parts_said"] = None

    state, fault = _refresh_if_changed()
    if fault:
        return err(fault, 500)
    view = _load_view(state["data"])
    return jsonify({
        # An upload has no run directory to declare an engine: the
        # `source_format` fallback answers (`_engine_of`).
        **_answer(state, None),
        "uploaded_filename": uploaded_file.filename,
        # An upload belongs to no run, so there is no run to follow --
        # said, in the field the path load answers (`web/results.md` § 4.1).
        "run":              None,
        # Frame 0 as an envelope, same as the path branch -- an upload has no
        # run directory: its frames, and the lattice the file states, nothing
        # of a run.
        "structure":        _frame0_structure(state["data"], view),
        # The same field the path builder answers, stated empty: an upload
        # belongs to no run, so the load says nothing of one.
        "notices":          _run_notices(view),
    })


@bp.route("/api/watch/data")
def api_data():
    """Return the parsed payload, or just an mtime if nothing changed.

    ``path``: the file the asking viewer shows.  A server holding no file
    -- restarted under an open viewer -- takes it up as a load would
    (:func:`_watch_file`, through the fence), so the viewer goes on without
    a reload (`web/trajectory.md`, the person's choice of 2026-12-07)."""
    client_mtime = request.args.get("mtime", type=float)
    raw = (request.args.get("path") or "").strip()
    if raw:
        # THROUGH THE FENCE whenever it is given (`web-api.md` § 2.1), taken
        # up only by a server that holds no file.
        from .files import _existing, _resolve_within_roots
        named = str(_existing(_resolve_within_roots(raw)))
        with _lock:
            holding = _state["path"]
        if not holding:
            refused = _watch_file(named)
            if refused is not None:
                return err(*refused)
    state, fault = _refresh_if_changed()
    if fault:
        # web-api.md § 1, *Status codes* -- server fault: parse / IO error on a
        # user-selected trajectory file, the same 500 the sibling
        # /api/watch/load returns.  The JS poll-loop reads body.ok; external
        # consumers (curl / CI / monitoring) gating on HTTP status see the
        # actual failure.
        return err(fault, 500)
    if client_mtime is not None and client_mtime == state["mtime"]:
        # NOTHING NEW FOR THIS VIEWER: how the run is doing is the news
        # (`web/results.md` § 4.1) -- and when it is over, the file's last
        # read comes after that answer, so a final write between the two
        # reaches the viewer with it.
        if state.get("uploaded"):
            return jsonify({"ok": True, "changed": False,
                            "mtime": state["mtime"], "run": None})
        run, state, fault = _with_the_run(state)
        if fault:
            return err(fault, 500)
        if client_mtime == state["mtime"]:
            return jsonify({"ok": True, "changed": False,
                            "mtime": state["mtime"], "run": run})
        return jsonify(dict(_changed(state), run=run))
    # NEW CONTENT: the run was writing, so how it is doing is asked when the
    # file is quiet -- the field is left out, which keeps it.
    return jsonify(_changed(state))


def _with_the_run(state: Dict[str, Any]
                  ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any],
                             Optional[str]]:
    """``(run, state, error)`` -- how the run the watched file belongs to is
    doing (`runstatus.run_answer`, the one door), and, when it is no longer
    live, the file read again if it changed since ``state``: the run's end is
    read before the file's last read, so what a viewer stops on is the
    file's last (`web/results.md` § 4.1)."""
    run = run_answer(state["path"])
    if run is not None and run["live"]:
        return run, state, None
    again, fault = _refresh_if_changed()
    if fault or again is None or again["mtime"] == state["mtime"]:
        # Nothing new: the state in hand, with the parse it carries -- the
        # load hands that parse on (`_load_view`), and a refresh that
        # found nothing has none to hand.
        return run, state, fault
    return run, again, None


def _changed(state: Dict[str, Any]) -> Dict[str, Any]:
    """A poll's answer carrying the file's new content."""
    # An UPLOAD has no run directory, and `os.path.dirname` of its temp
    # path is the system temp dir -- shared, and full of other people's
    # files, which must not decide the engine.  The load passes None for the
    # same reason; the poll must agree with it or one file gets two answers.
    return {
        **_answer(state, None if state.get("uploaded")
                  else os.path.dirname(state["path"])),
        "changed":  True,
    }
