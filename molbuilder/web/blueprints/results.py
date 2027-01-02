"""Results blueprint -- the unified post-merge inspector page.

Routes:

    GET /results                            the results page (dispatch shell)
    GET /partials/trajectory-inspector      rendered trajectory inspector
                                            HTML, for in-place mount inside
                                            ``#inspector-host`` (consumed by
                                            ``lib/inspectors/trajectory.js``)
    GET /api/export                         a calculation's results as they
                                            stand, as NetCDF or as tables
                                            (`model/datafiles.md` § 5a)
    POST /api/export/chart                  what one chart draws, as NetCDF
                                            or as tables (`model/datafiles.md`
                                            § 5b)
    GET /api/export/offer                   what a calculation's export
                                            takes, which the page's one
                                            Export bar is drawn from
    GET /partials/spectra-inspector         rendered spectra inspector HTML
                                            (consumed by
                                            ``lib/inspectors/spectra.js``)

For trajectory / spectra / preview LOADING the page reuses the other
tabs' endpoints -- ``/api/watch/*`` and ``/api/spectra/*`` for trajectory
and spectra, ``/api/files/*`` for the source / structure previews -- so
those are not re-exposed here.  ``/api/results/*`` is reserved for
results-only operations (``dir``, a run's ``load``, its messages'
``notify`` switch, a stage's ``rebuild``), which stay
in this blueprint without touching the other tabs' blueprints.

Spec: ``docs/web/results.md``.
"""
from __future__ import annotations

from pathlib import Path

from flask import Blueprint, jsonify, make_response, render_template, request
from ._shared import err

bp = Blueprint("results", __name__)




@bp.route("/results")
def results_page():
    """Render the results page.  All dispatch happens client-side
    via ``static/results/viewer.js`` subscribing to the projects-
    sidebar selection state."""
    return render_template("results.html")


# --------------------------------------------------------------------- #
#  Server-rendered partials                                             #
# --------------------------------------------------------------------- #
#
# Inspectors are mounted into a single ``#inspector-host`` element
# (registry-owned, see lib/inspectors/registry.js).  Small inspectors
# build their DOM via createElement; the trajectory inspector's DOM
# is large (~9.5 KB) and lives in ``_trajectory_inspector.html``.
# Rather than fork the
# markup into JS, the registry inspector fetches the partial here
# and assigns it to its host's innerHTML -- same-origin, autoescaped
# Jinja render, no user input, so safe.


@bp.route("/partials/trajectory-inspector")
def partial_trajectory_inspector():
    """Return the rendered trajectory inspector partial as HTML.

    Source: ``templates/_trajectory_inspector.html``.  This endpoint
    is how ``/results`` swaps the inspector in client-side.

    Cache: ``private, no-cache`` -- the browser asks before reusing its
    copy, as it does for every script and stylesheet (``app.py``,
    ``SEND_FILE_MAX_AGE_DEFAULT``): the partial and the scripts that
    query it change together, so a copy kept without asking would put an
    update's scripts under the last release's controls.  ``private``: only
    the browser keeps it, never an intermediary.
    """
    html = render_template("_trajectory_inspector.html")
    resp = make_response(html)
    resp.headers["Content-Type"]  = "text/html; charset=utf-8"
    resp.headers["Cache-Control"] = "private, no-cache"
    return resp


@bp.route("/partials/spectra-inspector")
def partial_spectra_inspector():
    """Return the rendered spectra inspector partial as HTML.

    Source: ``templates/_spectra_inspector.html``.  ``/results`` swaps
    the inspector in client-side through this endpoint.

    Cache + content-type semantics identical to the trajectory
    partial endpoint -- intentional, so the inspector wrappers
    share an HTTP contract.  The Raman bar's and the share's boxes are
    labelled by their export asks' rows (``asks``, each row by its name,
    `kind_table.export_asks`), the animation's temperature box by the load
    route's label for it (``temperature_box``,
    `blueprints.spectra.TEMPERATURE_BOX`): the words the routes' sentences
    name them by on this page (:func:`as_the_page_names_it`).  The
    infrared's choices and the ones taken when none is asked are the view's
    own (``infrared``: its axes, `spectra.infrared.DIRECTIONS`, the default
    one's three numbers the vector's boxes start at, its partitions by name
    and by the words SIESTA's table names them by,
    `siesta_grammar.CHARGE_PARTITIONS`, and its default, by name, in those
    words and with why it is the default; `web/spectra.md` § 3.2) -- the bar
    and the table's note offer what the load door reads, never a list of
    their own.
    """
    from molbuilder.kind_table import export_asks
    from molbuilder.parse.engines.siesta_grammar import (CHARGE_PARTITIONS,
                                                         charge_partition)
    from molbuilder.spectra.infrared import (DEFAULT_DIRECTION,
                                             DEFAULT_PARTITION,
                                             DEFAULT_PARTITION_WHY,
                                             DIRECTIONS)
    from .spectra import TEMPERATURE_BOX
    html = render_template(
        "_spectra_inspector.html",
        asks={r.name: r for r in export_asks()},
        temperature_box=TEMPERATURE_BOX,
        infrared={"directions": list(DIRECTIONS),
                  "direction": DEFAULT_DIRECTION,
                  "vector": [f"{x:g}" for x in DIRECTIONS[DEFAULT_DIRECTION]],
                  "partitions": [(p.name, p.method)
                                 for p in CHARGE_PARTITIONS],
                  "partition": DEFAULT_PARTITION,
                  "partition_words": charge_partition(
                      DEFAULT_PARTITION).method,
                  "partition_why": DEFAULT_PARTITION_WHY})
    resp = make_response(html)
    resp.headers["Content-Type"]  = "text/html; charset=utf-8"
    resp.headers["Cache-Control"] = "private, no-cache"
    return resp


def as_the_page_names_it(rows, boxes=None):
    """HOW THE PAGE NAMES AN ASK, by the words it shows
    (`model/datafiles.md` § 5a; `web/spectra.md` § 2.1): an export's ask
    a number by its box -- *the Laser wavelength (nm) box*, its row's
    ``box`` -- a flag by its button -- its row's ``button``; ``boxes``,
    another ask's name to its box's label (the load route's animation
    temperature, the frame-set dialog's boxes); any other name as it is
    given.  The export route and the spectrum's load and frame-set write
    routes name their asks by it."""
    words = {r.name: (f"the {r.button} button" if r.type == "flag"
                      else f"the {r.box} box") for r in rows}
    words.update({name: f"the {box} box"
                  for name, box in (boxes or {}).items()})
    return lambda name: words.get(name, name)


@bp.route("/api/export", methods=["GET"])
def api_export():
    """A CALCULATION'S RESULTS AS THEY STAND, for the person to keep
    (`model/datafiles.md` § 5a) -- ``?path=`` its folder or a file or folder
    below it (the folder the kind's export reads: a vibration's, the run
    the path names, `engines/vibration-raman.md` § 2), ``format=`` ``netcdf``
    or ``csv``, and what its kind's export asks, by name
    (`kind_table.export_asks`) -- one attachment, composed on request by the
    one composition the command and a script take
    (`calculation_export.asked_export`), nothing written into the calculation;
    what it holds without said in ``X-Molbuilder-Said``.  400 names what is
    refused.  Each ask is named in what it says and refuses as the page names
    it (:func:`as_the_page_names_it`); a key that is no ask, as the request
    holds it, beside the asks' names and the one it is close to
    (`kind_table.export_asks_of`) -- what was sent and what to send."""
    from molbuilder.calculation import NotACalculation, at
    from molbuilder.calculation_export import asked_export
    from molbuilder.kind_table import EXPORT_ROUTE_KEYS, export_asks
    from molbuilder.ncdata import ExportError
    from ._shared import sent_export
    from .files import _existing, _resolve_within_roots
    path = _existing(_resolve_within_roots(str(request.args.get("path")
                                               or "")))
    # WHAT ITS KIND'S EXPORT ASKS: every key but the route's own
    # (`kind_table.EXPORT_ROUTE_KEYS`), each by its row's name (a name no
    # row has refused, `export_asks_of`).
    asks = {k: v for k, v in request.args.items()
            if k not in EXPORT_ROUTE_KEYS}
    try:
        got = asked_export(
            at(path), fmt=str(request.args.get("format") or ""), given=asks,
            asked_at=path, spell=as_the_page_names_it(export_asks())
        ).composed()
    except (NotACalculation, ExportError, ValueError, OSError) as exc:
        return err(str(exc), 400)
    return sent_export(got)


@bp.route("/api/export/chart", methods=["POST"])
def api_export_chart():
    """WHAT ONE CHART DRAWS, for the person to keep (`model/datafiles.md`
    § 5b, `web/results.md` § 1.2) -- ``?format=`` ``netcdf`` or ``csv``;
    the JSON body ``{path, chart, chosen, curves, marks}``: the selection
    the chart was drawn from, the chart's name in the chart table, the
    choices it was drawn with, each curve ``{tag, name, hidden, x, y}`` and
    each threshold ``{tag, value}`` -- one attachment, composed on request
    (`chartdata.export`), nothing written into the calculation.  400 names
    what is refused."""
    from molbuilder.calculation import NotACalculation, at
    from molbuilder.chartdata import export
    from molbuilder.ncdata import ExportError
    from ._shared import sent_export
    from .files import _existing, _resolve_within_roots
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not body.get("path"):
        return err("the body is a JSON record {path, chart, chosen, curves, "
                   "marks}: path the selection the chart was drawn from", 400)
    path = _existing(_resolve_within_roots(str(body["path"])))
    try:
        got = export(at(path), str(request.args.get("format") or ""),
                     path=path, chart=str(body.get("chart") or ""),
                     chosen=body.get("chosen") or {},
                     curves=body.get("curves") or [],
                     marks=body.get("marks") or [])
    except (NotACalculation, ExportError, ValueError, OSError) as exc:
        return err(str(exc), 400)
    return sent_export(got)


@bp.route("/api/export/offer", methods=["GET"])
def api_export_offer():
    """WHAT A CALCULATION'S EXPORT TAKES (`model/datafiles.md` § 5a) --
    ``?path=`` its folder or a file or folder below it: ``offer`` the forms
    (`ncdata.EXPORT_FORMATS`, each with its words), its kind's asks' rows and
    the document that says how to read the export in Python, which the
    page's one Export bar is drawn from (`projects.exportBar`) -- ``null``
    for a path in no calculation, or in one whose kind exports nothing: an
    answer, not a refusal.  A description that does not read is refused
    with its way on, as the export is (400); a kind whose export does not
    resolve is the table's defect, said (`kind_table.export_of`, 500).
    ``offer.calculation`` -- the calculation's folder -- is what the page
    keeps one bar across."""
    from dataclasses import asdict
    from molbuilder.calculation import NotACalculation, at
    from molbuilder.kind_table import KindTableError, export_of, kind as kind_of
    from molbuilder.ncdata import EXPORT_FORMATS
    from .files import _existing, _resolve_within_roots
    path = _existing(_resolve_within_roots(str(request.args.get("path")
                                               or "")))
    try:
        calc = at(path)
    except NotACalculation:
        return jsonify({"ok": True, "offer": None})
    except ValueError as exc:
        return err(str(exc), 400)
    try:
        kind = kind_of(calc.task.calculation)
        if kind.export is None:
            return jsonify({"ok": True, "offer": None})
        export_of(calc.task.calculation)
    except KindTableError as exc:
        return err(str(exc), 500)
    return jsonify({"ok": True, "offer": {
        "calculation": str(calc.base),
        "label": str(calc.task.label),
        "forms": [{"name": name, "words": words}
                  for name, words in EXPORT_FORMATS.items()],
        "asks": [asdict(r) for r in kind.export_asks],
        "doc": kind.export_doc}})


def _folder_of(raw: str) -> Path:
    """The folder a results request names, as the server resolves it within
    the roots (`web-api.md`, the path fence): the folder itself, or a file's
    folder."""
    from .files import _existing, _resolve_within_roots
    p = _existing(_resolve_within_roots(raw))
    return p if p.is_dir() else p.parent


@bp.route("/api/results/dir", methods=["GET"])
def api_results_dir():
    """**What is in this run directory, and which file should open?**

    The HTTP surface over the run door's answer for the one folder,
    `runs.folder_answer` (`execution/architecture.md` § 3.2; `model/parse.md`
    § 5.0, § 5.5), served whole, and beside it the views the folder is read
    with, `runstatus.views_of` -- ``ladder``, ``points``, ``point``.  The
    route lists no field of either and decides no view, so a field a door
    adds reaches the page with nothing changed here (`web/results.md`
    § 0.2).

    **WHY THIS EXISTS.**  The browser is the one consumer that cannot import
    Python, so it is served the directory's own answer rather than deciding
    from the filename, in JavaScript, what the backend already owns.
    """
    from molbuilder.jobset.runstatus import views_of
    from molbuilder.runs import folder_answer

    raw = str(request.args.get("path") or "")
    if not raw:
        return err("no path given", 400)
    directory = _folder_of(raw)
    # `run_dir`: the folder answered, as the server resolves it -- the
    # picker's spelling of the folder bound (`web-api.md`).
    return jsonify({"ok": True, "run_dir": str(directory),
                    **folder_answer(directory), **views_of(directory)})


@bp.route("/api/results/notify", methods=["POST"])
def api_results_notify():
    """A RUN'S MESSAGES OFF OR ON, from the Run panel (`web/results.md`
    § 3a; `execution/run-reports.md` § 3.0a) -- the JSON body ``{path,
    off}``: the folder the panel shows and the switch's new state, set in
    that folder's run folder through the one door; answers the state as
    written.  400 for a folder in no run."""
    from molbuilder.calcdirs import where
    from molbuilder.runrecord import notify_off, set_notify_off
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not body.get("path") \
            or not isinstance(body.get("off"), bool):
        return err("the body is a JSON record {path, off}: path the folder "
                   "the Run panel shows, off true or false", 400)
    run = where(_folder_of(str(body["path"]))).run_folder
    if run is None:
        return err("this folder lies in no run: it has no messages to "
                   "switch", 400)
    set_notify_off(run, body["off"])
    return jsonify({"ok": True, "notify_off": notify_off(run),
                    "run_folder": str(run)})


@bp.route("/api/results/rebuild", methods=["POST"])
def api_results_rebuild():
    """A STAGE'S RESULT AND SUMMARY MADE AGAIN FROM ITS RUN'S FILES, from the
    ladder's *Rebuild* (`web/results.md` § 2.4) -- the JSON body ``{path}``,
    the stage's folder: what `jobset consolidate --stage` does, through its
    one entry (`jobset.materialize.consolidate`).  Answers ``{ok, stage,
    state, line, unread, kept}`` -- the stage's state, and its line after, or
    why it has none (`jobset.runstatus.stage_line`), each file of its run that
    did not read, said (``unread``), and ``kept``, the words naming
    the job where one still going keeps the run and nothing was done.  400
    for a folder of no stage, and for a write that failed, in its words."""
    from molbuilder.calcdirs import where
    from molbuilder.calculation import open as open_calculation
    from molbuilder.identity import stage_name
    from molbuilder.jobset.materialize import consolidate
    from molbuilder.jobset.runstatus import stage_line
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not body.get("path"):
        return err("the body is a JSON record {path}: path the stage's "
                   "folder", 400)
    at = where(_folder_of(str(body["path"])))
    if at.root is None or at.stage is None:
        return err("this folder is no stage's: a result is rebuilt for a "
                   "stage", 400)
    try:
        calc = open_calculation(at.root)
        done, = consolidate(calc, stage_name(at.stage))
        said, why = stage_line(calc, done.got)
    except (OSError, ValueError, KeyError) as exc:
        return err(str(exc), 400)
    if done.failed is not None:
        return err(done.failed, 400)
    return jsonify({"ok": True, "stage": done.stage, "state": done.got.state,
                    "line": said or why, "unread": list(done.unread),
                    "kept": done.kept})


@bp.route("/api/results/load", methods=["GET"])
def api_results_load():
    """**How a run's load went over its time** -- the Load card's chart
    (`web/results.md` § 3a), asked as the card opens by the run
    record's samples file ``path`` (a run's folder answers alike): the run
    door's `load_of`, served whole (`web-api.md`).  A
    folder that is no run of ours, or a run that wrote no ``util.csv``, is
    refused in words."""
    from molbuilder.runfiles import ROLE_UTIL_CSV
    from molbuilder.runs import load_of, run_of

    raw = str(request.args.get("path") or "")
    if not raw:
        return err("no path given", 400)
    directory = _folder_of(raw)
    run = run_of(directory)
    if run is None:
        return err(f"{directory} is no run of a calculation -- its load is "
                   f"a run's", 404)
    load = load_of(run)
    if load is None:
        return err(f"the run in {directory} holds no utilisation samples "
                   f"({ROLE_UTIL_CSV}) yet -- its monitor writes the first "
                   f"as the run starts", 404)
    return jsonify({"ok": True, **load})
