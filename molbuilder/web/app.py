"""Flask app factory for the molbuilder UI.

The full route table + the cross-tab workflow model lives in
``docs/web/tabs.md``.  There are no redirects from an old path: a
renamed route breaks the old URL by design.

Plus the file-picker + project mutations under
``web/blueprints/files.py``, the inspector partial endpoints under
``results.py`` (``/partials/trajectory-inspector`` etc.), the
``/api/watch/*`` trajectory data routes under
``web/blueprints/watch.py``, the optional auth surface in ``auth.py`` +
``auth_providers/``, and a small set of app-level routes:

  * ``GET /api/health``               liveness
  * ``GET /api/backends``             available builder backends
  * ``GET /vendor/plotly.min.js``     plotly JS served from the
                                       installed Python package so
                                       ``/spectrum-calculation`` and
                                       ``/results`` work offline

The page templates live under ``templates/``; static assets under
``static/``, with per-tab subdirectories (e.g. ``static/spectra/``,
``static/modify/``) for tab-specific JS/CSS that doesn't belong in
``static/lib/`` (the shared layer).  Inspector cores -- code that
both /results and a tab call into -- live under
``static/lib/<concept>/`` (e.g. ``static/lib/trajectory/core.js``).
"""

from __future__ import annotations

import os
import threading
import time

from flask import (Flask, abort, current_app, jsonify, redirect,
                   render_template, request, send_file)

from .tabs import TAB_LINE, landing_path
# The supervisor protocol -- a leaf module that imports nothing, so the
# supervisor can read it without importing the app it restarts.
from ..reload_protocol import RELOAD_EXIT_CODE, SUPERVISED_ENV

from ..diagnostics import initialize as _initialize_diagnostics


def _maybe_install_auth(app, cfg) -> None:
    """Install the auth layer from the already-loaded ``cfg`` dict.

    Quietly no-op when the config has no ``auth`` section -- the
    localhost-only single-user shape stays auth-free.  Reads from
    the pre-loaded cfg (not the filesystem) so ``create_app(config=...)``
    can swap in a test config without touching ``molbuilder.json``.
    """
    from ..runtime_config import get_auth
    auth_cfg = get_auth(cfg)
    if not auth_cfg:
        return  # no auth configured; nothing to do
    from .auth import init_auth
    init_auth(app, auth_cfg)


def _install_admins(app, cfg) -> None:
    """Resolve who is an admin, once, from the top-level ``admin`` section.

    ONE LIST, ONE MEANING: the rate limiter's block-list routes, the reload
    route, the notebook's start and the Jobs tab (through the gate on
    running code, `admin.refuse_running_code`) and the run reports'
    clean-up all ask ``admin.is_admin_request()``.  Absent or empty
    means anyone who can sign in -- a provider's ``allowed_users`` already named
    them -- and naming addresses narrows it (`access-control.md` § 5).

    Installed independently of the rate limiter.
    """
    from ..runtime_config import get_admin_emails
    from .admin import install_admins
    install_admins(app, get_admin_emails(cfg))


def _install_rate_limit(app, cfg) -> None:
    """Always-on IP rate-limit + scanner detection.

    Unlike auth, this is on by default — see
    ``docs/ops/deployment.md`` for the threat model.  The
    ``rate_limit`` config block tunes thresholds + allowlist; a key
    it leaves out takes its row's default
    (``runtime_config.rate_limit_defaults``).  Operators who want to
    disable entirely set ``rate_limit.enabled = false``.
    """
    from ..runtime_config import get_rate_limit
    from .rate_limit import init_rate_limit
    init_rate_limit(app, get_rate_limit(cfg))


def request_is_https() -> bool:
    """True when the current request reached us over HTTPS, either
    directly (Flask's TLS) or via a reverse proxy that set
    ``X-Forwarded-Proto``.  Used by the HSTS header decision -- we
    only send HSTS over already-HTTPS responses so a misconfigured
    plain-HTTP deploy doesn't lock browsers out."""
    if request.is_secure:
        return True
    fwd = request.headers.get("X-Forwarded-Proto", "").lower()
    return fwd == "https"


# Cap multipart uploads at 50 MiB.  Build side only needs ~10 MiB for
# realistic PDBs (10k atoms ~= 1 MiB at 80 bytes/line); the watch side
# accepts trajectory log uploads up to 50 MiB.  Flask's
# MAX_CONTENT_LENGTH is a single global cap, so we use the larger.
_MAX_UPLOAD_MB = 50


# --------------------------------------------------------------------- #
#  The client-disconnect SSL log filter                                  #
# --------------------------------------------------------------------- #


class _ClientDisconnectSSLFilter:
    """Logging filter: drop werkzeug's client-disconnect SSL EOF
    traceback so it doesn't flood the log on every legitimate fetch
    abort.

    Matches ONLY records whose formatted message contains
    ``UNEXPECTED_EOF_WHILE_READING`` (the C-level SSL EOF symbol
    raised when the client tears down the TLS connection mid-
    stream).  Other SSL events (handshake failures, bad-version
    probes, certificate failures) are NOT matched -- they still
    surface at WARNING/ERROR.

    Filter returns ``True`` to keep the record at its declared
    level, ``False`` to drop it.  We don't mutate the record
    in-place because that would also drop it from any DEBUG-level
    handler downstream a person might attach.  Drop is the right shape
    for the WARNING-default deployment.
    """

    _NEEDLE = "UNEXPECTED_EOF_WHILE_READING"

    def filter(self, record):
        # ``record.getMessage()`` formats the args; cheaper than
        # ``record.exc_info`` traceback search for the common case
        # where werkzeug echoes the exception in the message body.
        try:
            msg = record.getMessage()
        except Exception:                       # pragma: no cover
            return True
        if self._NEEDLE in msg:
            return False
        # Also walk exc_info for the case where werkzeug logs a
        # bare ``Exception in request handler`` message + the
        # actual traceback is in record.exc_info.
        if record.exc_info:
            try:
                import traceback
                tb_text = "".join(traceback.format_exception(*record.exc_info))
                if self._NEEDLE in tb_text:
                    return False
            except Exception:                   # pragma: no cover
                pass
        return True


def _install_client_disconnect_filter():
    """Attach the SSL-EOF filter to the loggers werkzeug + Python's
    HTTP server use.  Idempotent (safe to call from multiple
    ``create_app`` invocations -- test suites do this).
    """
    import logging
    f = _ClientDisconnectSSLFilter()
    for name in ("werkzeug", "http.server"):
        log = logging.getLogger(name)
        # Avoid attaching the filter twice if create_app is called
        # multiple times in the same process (test runs).
        if not any(isinstance(x, _ClientDisconnectSSLFilter)
                   for x in log.filters):
            log.addFilter(f)


#: The config key holding THIS PROCESS's serve port.
_SERVE_PORT_KEY = "MOLBUILDER_SERVE_PORT"


def serve_port() -> int:
    """Which molbuilder is this, by port -- the ONE answer.

    **A property of the process, not of the request.**  It keys the serve and
    notebook pidfiles, the notebook's runtime file, the port the `/jupyter/`
    pass-through forwards to, and which supervisor a start signal reaches.

    Three sources, in order of how much they know:

    1. **`app.config`** -- `cmd_serve` knows the number and says so at app
       build.  The ordinary case.
    2. **`$MOLBUILDER_SERVE_PORT`** -- for an EMBEDDING CALLER, which is not
       an exotic case: `deployment.md` § 1.1 says how a person wraps the
       app -- under gunicorn or behind nginx, this variable set -- and that
       path never touches `app.config`.  Same key name, so there is one
       thing to know.
    3. **the `Host:` header** -- last, and only as a guess for an app built
       without either (tests). It is written ONCE, here.
    """
    port = current_app.config.get(_SERVE_PORT_KEY)
    if isinstance(port, int) and port > 0:
        return port
    import os
    try:
        from_env = int(os.environ.get(_SERVE_PORT_KEY, ""))
        if from_env > 0:
            return from_env
    except ValueError:
        pass
    from .blueprints._shared import host_and_port
    # No port in the Host header and nobody told us: 0 is the honest
    # answer, and every caller treats it as "I do not know" rather than
    # guessing at 80.
    return host_and_port()[1] or 0


#: THE Content-Security-Policy (`web-api.md` § 2), as its directives -- one
#: list, one policy for every page.
#:
#: ``default-src 'self'``: scripts, styles and fonts load from molbuilder's
#: own origin.  No ``script-src 'unsafe-inline'``: the pages carry no inline
#: JavaScript, so if XSS ever lands the policy blocks the payload from
#: loading more or beaconing out.  ``'unsafe-inline'`` for STYLE only: 3Dmol
#: and the inspector cards set a little inline ``style=`` (a structure card's
#: height), and the risk is CSS injection at worst.  ``img-src data:`` covers
#: Plotly's data-URI tiles, ``blob:`` the image Plotly makes in the page's
#: memory to draw a chart's PNG (a chart's own Export, `web/results.md`
#: § 1.2; the user, 2026-11-17: "Allow it") -- an image the page itself
#: made, nothing from elsewhere; ``connect-src 'self'`` our ``/api/*`` fetches --
#: where our own pages may send.  It is not the CSRF defence: a policy binds
#: only the page that carries it, never an attacker's.  That defence is the
#: session cookie's ``SameSite=Lax`` (`auth.py`, `ops/deployment.md` § 4).
_CSP = (
    ("default-src", "'self'"),
    ("script-src", "'self'"),
    ("style-src", "'self' 'unsafe-inline'"),
    ("img-src", "'self' data: blob:"),
    ("connect-src", "'self'"),
    ("font-src", "'self'"),
    ("object-src", "'none'"),
    ("frame-ancestors", "'self'"),
    ("base-uri", "'self'"),
    ("form-action", "'self'"),
)


def content_security_policy() -> str:
    """The policy, as the header spells it."""
    return "; ".join(f"{name} {value}" for name, value in _CSP)


def create_app(*, config=None) -> Flask:
    """Build the molbuilder Flask app.

    Parameters:
        config: optional ``molbuilder.json`` contents, as a dict.  When
                ``None`` (production default), the config is read
                from the machine config (one location,
                `configuration.md` § 2.1a) via
                :func:`molbuilder.runtime_config.read_config`.  Given
                (often ``{}``: no sign-in, no TLS), it is VALIDATED by the
                same reader -- a section the file would be refused for is
                refused here too.

                It supplies the sections the app reads at start -- `auth`,
                `admin`, `rate_limit`.  What other doors read through the
                config file itself (the diagnostics snapshot's `envs`, the
                projects root, the checkpoint settings) still comes from
                the machine config, which the test suite points at a
                temporary directory (conftest's config root).
    """
    # Configure the root logger so warnings from L1 modules (e.g.
    # ``molbuilder.projects.list_projects`` skipping invalid directory
    # names) reach the user.  Without this, Python's root logger has
    # no handler attached and warnings vanish silently.  Mirrors the
    # equivalent call in ``molbuilder.cli.main``.
    import logging
    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s: %(message)s")

    # Drop ONLY the client-disconnect SSL EOF traceback.  Pattern: ``ssl.SSLError: [SSL:
    # UNEXPECTED_EOF_WHILE_READING]`` -- the browser aborted a
    # request mid-stream (long-poll cancel, page navigate, etc.).
    # Werkzeug's dev server logs the full ssl.c traceback at
    # ERROR level by default, which floods the log on every
    # legitimate trajectory poll cancellation (60 s cadence,
    # large files).
    #
    # A blanket demote would
    # silence real TLS-downgrade probes + cipher-fingerprinting
    # attempts.  The filter below is narrowed to ONE specific
    # message pattern (``UNEXPECTED_EOF_WHILE_READING``) so
    # other SSL events (handshake failures, bad-version errors,
    # certificate-chain failures) still surface at ERROR.
    _install_client_disconnect_filter()

    # Bind the diagnostics snapshot before any blueprint registers /
    # before any request handler runs.  All backend availability checks
    # (e.g. ``/api/backends``) then read from a consistent view of the
    # machine's envs and config.  AT START, because a server pays the
    # conda env listing (0.76 s measured, 2026-09-29) once, and then no
    # request pays it -- but Task setup's Preview and Prep, whose prep runs
    # in a process of its own and lists them again (`jobset.entry_process`);
    # a command takes it on first use instead
    # (`diagnostics.get_capabilities`), since most commands never ask.
    # The recipe registry is built here for the same reason: the notebook's
    # status route reads a recipe, and the registry's first ask runs
    # `nvidia-smi` (`envs/recipes.builtin_recipes`).
    _initialize_diagnostics()
    from ..envs.recipes import builtin_recipes
    builtin_recipes()

    # Load config from disk only when the caller didn't pass one -- and a
    # given one through the same validator the file meets.
    if config is not None:
        from ..runtime_config import _normalise
        config = _normalise(config)
    else:
        try:
            from ..runtime_config import read_config
            config = read_config()
        except Exception as exc:
            # Bad config is loud, not silent: refuse to start.  Same
            # pattern as the TLS resolver in cli.py.
            logging.error(
                "molbuilder: failed to read config from "
                "molbuilder.json: %s", exc,
            )
            raise

    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False
    # EVERY ROUTE ANSWERS JSON A BROWSER READS: a number JSON cannot hold
    # (an engine's overflowed field, decoded as NaN) goes out as null, by
    # the rule a JSON file is written with (`persist.json_safe`).
    from flask.json.provider import DefaultJSONProvider
    from molbuilder.persist import json_safe

    class _JSONProvider(DefaultJSONProvider):
        def dumps(self, obj, **kwargs):
            # The walk only when it is needed (`persist.json_text`'s way).
            try:
                return super().dumps(obj, allow_nan=False, **kwargs)
            except ValueError:
                return super().dumps(json_safe(obj), **kwargs)

    app.json = _JSONProvider(app)
    app.config["MAX_CONTENT_LENGTH"] = _MAX_UPLOAD_MB * 1024 * 1024
    # ---- Static assets: REVALIDATE, never serve a stale copy blind ------
    #
    # Flask's default caches a static file for 12 hours with no check, so a
    # changed .js or .css keeps loading from the browser's copy until that
    # expires or someone knows to hard-reload.  That is the whole reason a code
    # change "needs a restart" -- the server was always serving the new bytes;
    # the browser never asked for them.
    #
    # 0 means `Cache-Control: no-cache`: KEEP the copy, but ASK before using it.
    # The browser sends If-None-Match / If-Modified-Since and gets a 304 with no
    # body when nothing changed, so the saving that mattered is kept and the
    # staleness is gone.
    #
    # WHY NOT A VERSION ON THE URL, which is the usual answer.  It only reaches
    # URLs the server builds.  119 of this app's asset references come through
    # `url_for('static')` -- but 51 more are ESM imports written INSIDE the
    # JavaScript (`export { mount } from "./mount.js"`), which no template ever
    # sees and no `url_for` can rewrite.  Versioning the entry point would leave
    # the whole module graph behind it on cached copies, which is the half that
    # actually breaks.  Revalidation is a property of how a file is SERVED, so it
    # reaches every one of the 170 without a build step.
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0

    # Optional auth.  When the cfg has no ``auth`` section the call is
    # a no-op (the localhost-only default).  See molbuilder/web/auth.py
    # + docs/ops/deployment.md for the auth-enabled shape.
    _maybe_install_auth(app, config)

    # WHO IS AN ADMIN -- one list, read by the block-list routes and by the
    # reload route.  Installed before both, and independently of either.
    _install_admins(app, config)

    # IP rate-limit + scanner detection (always on, configurable).
    # MUST land BEFORE blueprints so the before_request hook runs
    # first in the chain; a signature match drops the connection
    # before any handler spends a render cycle.  See
    # docs/ops/deployment.md for the threat model + defaults.
    _install_rate_limit(app, config)

    # Route groups live on Blueprints so each is self-contained
    # (handlers, helpers, validation).  Every blueprint uses full route
    # paths in its decorators (no url_prefix) -- the paths read clearly
    # at the call site.
    # THE ONE FAILURE ANSWER (`web-api.md` § 1), for the app's own handlers.
    from .blueprints._shared   import err
    from .blueprints.build     import bp as build_bp
    from .blueprints.watch     import bp as watch_bp
    from .blueprints.modify    import bp as modify_bp
    from .blueprints.spectra   import bp as spectra_bp
    from .blueprints.transport import bp as transport_bp
    from .blueprints.files     import bp as files_bp
    from .blueprints.results   import bp as results_bp
    from .blueprints.selection import bp as selection_bp
    from .blueprints.workspace_storage import bp as workspace_storage_bp
    from .blueprints.system_load import bp as system_load_bp
    from .blueprints.checkpoint  import bp as checkpoint_bp
    from .blueprints.docs        import bp as docs_bp
    from .blueprints.bench       import bp as bench_bp
    from .blueprints.jupyter     import bp as jupyter_bp
    from .blueprints.jobs        import bp as jobs_bp
    # THE READERS OF A CALCULATION'S RECORDS, registered as every surface
    # registers them at start (`calculation.register_readers`): the Results
    # tab's folder door finds a transport report and a benchmark's sweep.
    from ..calculation import register_readers
    register_readers()
    app.register_blueprint(build_bp)
    app.register_blueprint(watch_bp)
    app.register_blueprint(modify_bp)
    app.register_blueprint(spectra_bp)
    app.register_blueprint(transport_bp)
    app.register_blueprint(files_bp)
    app.register_blueprint(results_bp)
    app.register_blueprint(selection_bp)
    app.register_blueprint(workspace_storage_bp)
    app.register_blueprint(system_load_bp)
    app.register_blueprint(checkpoint_bp)
    app.register_blueprint(docs_bp)
    # The notebook tab's control surface.  ALL THREE ROUTES ARE ALWAYS
    # REGISTERED; START/STOP refuse per request -- 404 with no supervisor to
    # ask, 403 for a caller who may not run code here (`web/jupyter.md`
    # § 5.2).
    app.register_blueprint(jupyter_bp)
    # THE JOBS TAB'S ROUTES, always registered; each asks the notebook's gate
    # per request (`web/tabs.md` § 4a; `ops/access-control.md` § 2.0).
    app.register_blueprint(jobs_bp)
    app.register_blueprint(bench_bp)

    # THE RUN-REPORT LISTENER IS REGISTERED ONLY WHEN IT IS CONFIGURED.
    # Not a route that refuses -- no route at all, so the path 404s like
    # any other nonexistent one.  `access-control.md` 8 rule 2: "a
    # capability that cannot be exercised safely should not appear", and
    # rule 1: "the safe state is the one you get by doing nothing".
    #
    # `execution/run-reports.md` has the rest: a job POSTs how it is going,
    # this appends one line and answers ok.  It never reads back.
    #
    # BOTH keys or no route at all.  The segment has no default -- a default
    # would be a fixed word, and a fixed word in a public repository is not
    # obscurity (`access-control.md` § 8 rule 7).  With either key missing
    # nothing is registered, so there is no path to probe for: rule 1, *the
    # safe state is the one you get by doing nothing.*
    # THE SETUP PAGE'S API, which is always available to a signed-in user.
    # Not gated on the listener's config: those keys are about RECEIVING
    # reports on this server, and this is about SENDING them from it --
    # two different machines' concerns that happen to share a noun
    # (`run-reports.md` § 3.1).
    from .blueprints.notify_setup import bp as notify_setup_bp
    app.register_blueprint(notify_setup_bp)

    # THE KEY FILE IS THE SWITCH (user, 2026-08-31).
    #
    # The safe state is unchanged and still the one you get by doing nothing
    # (`access-control.md` § 8 rule 1): no file, no route in it, no listener.
    from ..monitor import read_notify_keys
    _notify_route, _notify_keys = read_notify_keys()
    if _notify_route and _notify_keys:
        from .blueprints.notify import bp as notify_bp
        app.config["MB_NOTIFY_ROUTE"] = _notify_route
        app.register_blueprint(notify_bp)

    # 413 Payload Too Large -- without this Flask returns its default
    # HTML 413 page, of which the page's reader can say only that it could
    # not be read (`ui-contract.md` § 12).  Returning the same
    # ``{ok: false, error: ...}`` JSON shape every other endpoint
    # uses gives the user an actionable message.
    from werkzeug.exceptions import RequestEntityTooLarge
    from ..units import size_words

    @app.errorhandler(RequestEntityTooLarge)
    def _too_large(_exc):
        # THE CAP IN EFFECT, in the one spelling of a size.
        return err(
            f"Upload exceeds the {size_words(app.config['MAX_CONTENT_LENGTH'])} "
            f"cap "
            f"(MAX_CONTENT_LENGTH).  Shrink the file or "
            f"point the loader at the path on disk.",
            413)

    # A REFUSED CELL IS THE USER'S TO FIX, so it leaves as a 400 with the gate's
    # own sentence.  Handled HERE, once, for the same reason as the 413 above: a door that forgets
    # inherits the right answer instead of a misleading one
    # (structure-periodicity.md § 8.1 seam 7).
    from .blueprints._shared import PeriodicityRefused

    @app.errorhandler(PeriodicityRefused)
    def _periodicity_refused(exc):
        return err(str(exc), 400)

    # A PATH REFUSED, by the file picker's fence (`files._resolve_within_roots`)
    # or a file route, in its words and with its status, once -- a route that
    # asks inherits the answer.
    from .blueprints.files import _PickerError

    @app.errorhandler(_PickerError)
    def _outside_the_fence(exc):
        return err(exc.message, exc.status)

    # A FILE MOLBUILDER KEEPS THAT ITS READER CANNOT READ -- a file of
    # another schema, one below its floor, or a content: a record, a data
    # file, a run's deck whose
    # molbuilder block does not read (`runs.declared`) -- is refused in its
    # reader's words, naming the file and the way on, and every reader's
    # refusal carries one mark (`persist.FileRefused`).  It leaves every
    # route as a 400 with that sentence, here, once -- a route that forgets
    # inherits the right answer rather than an HTML 500
    # (`execution/job-contracts.md` § 6.1).
    from molbuilder.persist import FileRefused

    @app.errorhandler(FileRefused)
    def _file_refused(exc):
        return err(str(exc), 400)

    # THE NOTES OF WHAT A REQUEST READ -- a file of another version, a key
    # not read, a value read in today's meaning (`job-contracts.md`
    # § 6.1b): collected for the request, and carried by its answer in
    # ``X-Molbuilder-Said`` as a JSON list (ASCII, a header's alphabet),
    # which the one reader of an answer, `lib/server.js`, shows on the page.
    import json as _json
    from flask import g as _g
    from molbuilder.persist import notes as _read_notes

    @app.before_request
    def _collect_read_notes():
        _g.read_notes_open = _read_notes()
        _g.read_notes = _g.read_notes_open.__enter__()

    @app.after_request
    def _say_read_notes(response):
        noted = getattr(_g, "read_notes", None)
        if noted:
            response.headers["X-Molbuilder-Said"] = _json.dumps(noted)
        return response

    @app.teardown_request
    def _close_read_notes(_exc):
        opened = getattr(_g, "read_notes_open", None)
        if opened is not None:
            opened.__exit__(None, None, None)

    # --- Security headers ----------------------------------------- #
    #
    # Defense-in-depth headers for the internet-deployment use case
    # (see docs/ops/deployment.md).  Each header below has a specific
    # threat it mitigates; we set the most restrictive value that
    # still lets the app work.
    #
    # NOTE: these are CODE-LEVEL defaults.  Operators putting molbuilder
    # behind a reverse proxy (the recommended deployment shape) can
    # override / add headers at the proxy layer too -- both belt and
    # suspenders are fine, headers compose.
    @app.after_request
    def _add_security_headers(response):
        # Content-Security-Policy: the heaviest one (`_CSP`, above).
        response.headers.setdefault(
            "Content-Security-Policy", content_security_policy())
        # Prevents the browser from MIME-sniffing a response away from
        # its declared Content-Type.  Cheap; no behavior change.
        response.headers.setdefault(
            "X-Content-Type-Options", "nosniff",
        )
        # Click-jacking: a page of another origin never frames a
        # molbuilder page; molbuilder's own pages may -- the JupyterLab
        # page frames a tab beside Lab (`web/jupyter.md` § 4.4).
        # ``frame-ancestors 'self'`` in CSP is the rule; X-Frame-Options
        # the legacy fallback for older browsers.
        response.headers.setdefault(
            "X-Frame-Options", "SAMEORIGIN",
        )
        # Don't leak the full request URL to off-site links the user
        # clicks (project paths, file names) -- the molbuilder origin
        # only.
        response.headers.setdefault(
            "Referrer-Policy", "same-origin",
        )
        # Browsers respect HSTS only when delivered over HTTPS; the
        # serve-time TLS guard (docs/ops/deployment.md) refuses non-loop-
        # back binds without --cert/--key, so this header lands the
        # moment the operator actually exposes molbuilder.  1-year
        # max-age is the standard "this is permanent" signal.
        if request_is_https():
            response.headers.setdefault(
                "Strict-Transport-Security",
                "max-age=31536000; includeSubDomains",
            )
        return response

    # Canonical tab routes.  Each name matches the visible tab
    # label; route table is documented in
    # docs/web/tabs.md

    # Tab order + labels are the single source of truth in
    # ``molbuilder.web.tabs``; inject into every template so the
    # nav partial iterates rather than hard-coding the anchors.
    @app.context_processor
    def _inject_tabs():
        # THE VERSION ON EVERY PAGE, beside the name, as the CLI says it
        # first on every call (the user, 2026-10-18).  AND WHAT A STRUCTURE
        # FILE IS, the pairing rule's suffixes -- those read, and the one
        # written -- which the page header states for the projects door
        # (`projects.isStructureFile`, `isPairedFile`): one source.
        # AND THE PROGRAM AS A PERSON TYPES IT (`identity.PROG`,
        # `job-system.md` § 5.3), which the page head hands to every
        # page's scripts (`molbuilder.typed`): a page never spells it.
        from .. import __version__
        from ..identity import PROG
        # ...and the pairing rule's suffixes and the name rule in words,
        # every page's sentence about either composed from them
        # (`web/projects.md` § 4.1, § 5).
        from ..runfiles import NAME_WORDS, PAIRED_SUFFIX, SIDECAR_SUFFIX
        from ..sidecars.molstruct import GEOMETRY_SUFFIXES
        return {"tab_line": TAB_LINE, "molbuilder_version": __version__,
                "molbuilder_typed": PROG,
                "structure_suffixes": GEOMETRY_SUFFIXES,
                "paired_suffix": PAIRED_SUFFIX,
                "sidecar_suffix": SIDECAR_SUFFIX,
                "name_words": NAME_WORDS}

    @app.route("/")
    def index():
        # Bare host lands on whichever tab is first in the canonical
        # order — no hard-coded path here, ``landing_path()`` reads
        # ``TABS[0]["path"]``.  Using 302 (temporary) rather than 301
        # so a future tab reorder doesn't get cached on clients.
        return redirect(landing_path(), code=302)

    @app.route("/molbuilder")
    def molbuilder_page():
        # Molbuilder tab: build + edit + assemble (modify.html
        # template).  The nucleic panels' menus are the build door's own
        # words -- its forms, its backends in auto's order, the form shown
        # chosen, the backends that minimize -- never the page's
        # (`builders.backends`).
        from ..builders.backends import (BACKENDS, DEFAULT_FORM, FORMS,
                                         KIND_FORMS, minimizing_backends)
        # ...and the Cell panel's axis kinds the structure's own
        # (`structure.AXIS_KINDS`).
        from ..structure import AXIS_KINDS
        # ...and how many saves a tab keeps, the store's own window
        # (`workspace.md` § 9.1).
        from .blueprints.workspace_storage import _STATE_WINDOW
        return render_template("modify.html", default_form=DEFAULT_FORM,
                               state_window=_STATE_WINDOW,
                               kind_forms=KIND_FORMS, forms=FORMS,
                               backends=BACKENDS,
                               minimizers=[BACKENDS[name] for name
                                           in minimizing_backends()],
                               axis_kinds=AXIS_KINDS)

    @app.route("/molview-demo")
    def molview_demo_page():
        # Standalone MolView component demo (web/molview.md § 4, § 8): mounts the FULL
        # component via molview.mount's empty-host build path -- viewer + panel + toggles
        # + live render, all through ws.*, with NO modify-specific code.  A UI-evaluation
        # surface + the real integration test of the assembly.
        return render_template("molview_demo.html")

    @app.route("/structure-optimization")
    def structure_optimization_page():
        # Structure-optimization tab (index.html template): its ENGINE STRIP
        # from the tables, one tab per engine (`kind_table.engine_tabs`).
        from molbuilder.kind_table import engine_tabs
        return render_template("index.html",
                               engines=engine_tabs("optimization"))

    @app.route("/task-setup")
    def task_setup_page():
        # Task Setup tab: reads the selected folder's description and shows it
        # -- stages, and the machine settings you either chose or asked to
        # have measured -- with `task.json` in the vendored CodeMirror.
        # Reads AND writes: Save posts /api/task-setup/save (gate ③ runs
    # there).
        # The contract is docs/web/task-setup.md.
        return render_template("task_setup.html")

    @app.route("/jobs")
    def jobs_page():
        # The Jobs tab: the jobs on the machine this server runs on, each
        # one's acts, and a calculation folder picked launched -- one more
        # surface of `molbuilder jobs` and `jobset launch`.  The page renders
        # for anyone; every Jobs route it asks (`/api/jobs…`) answers
        # through the gate on running code (`admin.refuse_running_code`),
        # and the page shows a refusal's words in place of the list and the
        # launch -- the Launch card also reads `GET /api/results/dir`, and
        # the sidebar the files routes, as on every tab.  The contract is
        # docs/web/tabs.md § 4a.
        return render_template("jobs.html")

    @app.route("/jupyternb")
    def jupyternb_page():
        # The JupyterNB tab: a frame onto a Jupyter molbuilder starts and
        # stops.  Contract: docs/web/jupyter.md.  The route spells the tab's
        # label, as every route here does (`tabs.md` 1).
        #
        # EVERY PAGE'S SECURITY POLICY: the notebook is framed from this
        # page's own origin, at `/jupyter/` (`jupyter.md` § 2), which
        # `default-src 'self'` already allows.
        return render_template("jupyternb.html")

    @app.route("/this-machine")
    def this_machine_page():
        # This machine tab: the box you are signed in to, not a calculation --
        # its notification channels and its run-report listener.  The ONLY
        # surface where a secret is typed, and it never reads one back.
        # The contract is docs/web/this-machine.md.
        #
        # THE PATH IS PASSED IN, NOT WRITTEN IN THE TEMPLATE.  `relative_home`
        # answers from the monitor's own resolver, so this cannot drift.
        from ..monitor import default_notify_path
        from ..config_dir import relative_home
        return render_template("this_machine.html",
                               notify_rel=relative_home(default_notify_path))

    @app.route("/transport-calculation")
    def transport_calculation_page():
        # THE ENGINE STRIP, one tab per engine (`engines/transport-tab.md`
        # § 9): the first that runs transport is the panel described on.
        from molbuilder.kind_table import engine_tabs, kind
        from molbuilder.transport.sort import ELECTRODE_LABELS
        engines = engine_tabs("transport")
        live = next(i for i, e in enumerate(engines) if e["runs"])
        # ITS LEADS, low z first, as the sort places them (the kind table's
        # names) -- the page spells none.
        leads = list(ELECTRODE_LABELS)
        # THE RUN ITS CITATION IS, and what to cite, in the kind table's
        # words (`CalculationKind.cited_run`, `citation_said`) -- the page
        # spells none either.
        citing = kind("transport")
        return render_template("transport_calculation.html",
                               engines=engines, live=live, leads=leads,
                               cited_run=citing.cited_run(),
                               citation_said=citing.citation_said())

    @app.route("/documents")
    def documents_page():
        # Documents tab: read-only in-app reader for every docs/*.md
        # (design docs + guides + READMEs), rendered through the shared
        # markdown renderer.  Data comes from /api/docs/* (docs blueprint).
        return render_template("documents.html")

    # ---- Admin: reload the server in place ------------------------------
    #
    # ONE CONDITION decides whether the route exists, and a second decides who
    # may use it.
    #
    #   IT EXISTS when A SUPERVISOR IS RUNNING (`molbuilder serve`, which
    #   supervises by default).  Without one, nothing brings the server back:
    #   an endpoint that stops an unsupervised server leaves a dead site and no
    #   way back from the browser.  That is a property of the deployment, not of
    #   who is asking, so it gates the route's existence.
    #
    #   IT ANSWERS an admin, and BY DEFAULT that is anyone who could sign in at
    #   all -- because reaching a session required being named in a provider's
    #   `allowed_users`, which is a REQUIRED field.  The gate is upstream, in
    #   the auth config an operator has already had to write by hand.  The
    #   top-level `admin` section NARROWS it, for deployments where signing in
    #   and operating the process are different privileges.
    #
    #   Requiring an operator to write their own address a SECOND time, in a
    #   second section, before their own server would offer them a restart
    #   button is bookkeeping rather than safety -- and it fails silently, since
    #   a missing button is indistinguishable from a broken build.
    from .admin import is_admin_request as _is_admin
    from .admin import not_an_admin as _not_an_admin
    _supervised = os.environ.get(SUPERVISED_ENV) == "1"

    if _supervised:
        @app.post("/api/admin/reload")
        def api_admin_reload():
            """Answer, then exit so the supervisor starts a fresh server.

            The reply goes out BEFORE the exit, so the browser knows the
            request was accepted and can start polling /api/health; a process
            that died mid-response would look identical to one that crashed.
            """
            if not _is_admin():
                return _not_an_admin()
            # THE FILE THE FRESH SERVER WILL READ, read first -- as `serve
            # restart` does (`deployment.md` § 1.0b): a child that cannot
            # read it exits nonzero, the supervisor does not respawn it
            # (§ 1.0c), and this server would be gone for a reload that
            # cannot happen.
            from ..runtime_config import RuntimeConfigError, read_config
            try:
                read_config()
            except RuntimeConfigError as exc:
                return err(
                    f"{exc} -- the server keeps running; fix the "
                    f"file, then reload",
                    409)

            def _exit_after_response():
                # os._exit, not sys.exit: this runs on a request-handler
                # thread, and sys.exit would end only that thread and leave
                # the server up.  The delay lets the 202 reach the socket --
                # os._exit skips every cleanup handler, which is exactly what
                # makes it reliable here and why the response must already be
                # on its way.
                time.sleep(0.5)
                os._exit(RELOAD_EXIT_CODE)

            threading.Thread(target=_exit_after_response, daemon=True).start()
            return jsonify({
                "ok": True,
                "message": "reloading; poll /api/health until it answers",
            }), 202

    @app.route("/api/admin/reload/available")
    def api_admin_reload_available():
        """Whether the reload route exists AND this session may use it.

        A separate, always-present read so the page can decide whether to draw
        the button.  Answering "no" is not a refusal -- it is the honest state
        of a server started without a supervisor, or of a signed-in caller
        whom a narrowing `admin` section leaves out.  With sign-in configured,
        a caller with no session gets the sign-in gate's 401 first, as at
        every route the gate guards (it leaves a few public: `auth.py`).
        """
        return jsonify({
            "ok": True,
            "available": bool(_supervised and _is_admin()),
        })

    @app.route("/api/health")
    def api_health():
        from .. import __version__
        return jsonify({"ok": True, "version": __version__})

    @app.route("/api/backends")
    def api_backends():
        # `auto_name` is what dispatch(backend="auto") would pick on
        # this machine.  NO browser reads this -- it is a read-only
        # diagnostics door (curl-able).
        from ..builders.backends import auto_backend_name, available_backends
        return jsonify({
            "ok": True,
            "available": available_backends(),
            "auto_name": auto_backend_name(),
        })

    @app.route("/vendor/plotly.min.js")
    def vendor_plotly_js():
        """Serve plotly.min.js from the installed plotly Python
        package so the browser doesn't need a CDN at all.

        Plotly ships the JS bundle as package data; we read it via
        ``importlib.resources`` rather than reaching into
        ``plotly.__file__`` directly so this works for zip-packaged
        installs, editable installs, and any other layout
        ``importlib.resources`` supports.

        Returns 404 if the plotly Python package isn't importable
        or doesn't ship the JS bundle -- the caller (the Spectra
        page) can degrade by showing the chart-unavailable message.
        """
        from importlib import resources
        try:
            # plotly>=5 publishes the bundle at
            # ``plotly/package_data/plotly.min.js``; older versions
            # used the same path.  files() returns a Traversable,
            # which works the same for filesystem + zipfile installs.
            ref = resources.files("plotly").joinpath(
                "package_data", "plotly.min.js")
        except ModuleNotFoundError:
            abort(404)
        if not ref.is_file():
            abort(404)
        # Long-cache: the URL is version-agnostic but the file
        # changes only when the user upgrades the plotly Python
        # package; that's a fresh app start anyway.
        return send_file(
            str(ref),
            mimetype="application/javascript",
            max_age=3600,
        )

    return app
