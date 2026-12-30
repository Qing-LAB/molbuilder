"""The live-notebook process: start it, stop it, and leave nothing behind.

Contract: `docs/web/jupyter.md`.  The shape in one line -- a Jupyter server
molbuilder starts and stops, listening on 127.0.0.1 under `/jupyter/`, which
molbuilder's own server passes through on its one port (§ 2).

THE LIFECYCLE IS THE HARD HALF.  Three layers, because no single one covers
every way a parent can die -- and **this module owns the first two.**  The
third is `serve_daemon`'s, deliberately: it is layer 1 and may import nothing
of the application, so it reconciles with its OWN helpers rather than calling
anything here (`serve_daemon.stop_by_pidfile`).

1. **`PR_SET_PDEATHSIG`** -- the only mechanism that survives `kill -9` of the
   parent, which runs no handler.  The shepherd asks the kernel to signal IT
   when its parent goes.
2. **A process group** -- so a stop takes the SERVER, not just the shepherd:
   the tree is shepherd -> the manager's `run` -> `jupyter-server`, and
   signalling one of them is not signalling the others.

   **THE GROUP DOES NOT REACH THE KERNELS, and it does not need to.**
   `jupyter_client` launches every kernel with `start_new_session=True`
   (`launcher.py`), so each kernel is its own session and group leader and
   `killpg` never touches it -- measured 2026-09-14, kernel pgid 2152481
   against the shepherd's 2141249.  Jupyter owns that half and owns it
   twice: a graceful SIGTERM makes the server shut its kernels down itself,
   and if the server dies with no handler at all, `ipykernel`'s parent
   poller sees `JPY_PARENT_PID` vanish and the kernel exits on its own.
   Measured the same day by `kill -9` on the server: the kernel was gone in
   about a second, with nothing orphaned.

   So what layer 2 guarantees is that **the server dies**, and the server
   dying is what collects the kernels; a reaper of our own would be a third
   copy of a backstop Jupyter already provides.
3. **Reconciliation at startup** -- a machine crash, and a survivor that was
   re-parented before the signal landed, are outside layers 1 and 2.  The next
   `supervise()` reads the pidfile and, only if the pid is alive and really
   is a shepherd of ours, stops it.  **`serve start` ONLY**: `supervise`
   has one call site, `cli.cmd_serve_start`, and `serve foreground` goes to
   `cli._supervise_forever`, which reconciles nothing.  A notebook that
   outlived a crash is collected by the next `serve start`, and a
   `serve foreground` walks past it.
   Same rule `serve_daemon` states: a stale file whose pid was recycled is
   REPORTED stale, never signalled.  **That code is in `serve_daemon`, not
   here** -- see above.

**PARENTED TO THE SUPERVISOR, not to the server child** (`jupyter.md` § 3.4):
the supervisor holds its start command and answers the Start and Stop
buttons.  A restart of the server stops it -- no notebook runs on code its
server no longer runs -- and it dies with the daemon.

**WHY A SHEPHERD PROCESS AT ALL**, rather than the supervisor running
``<mgr> run -n molbuilder-jupyternb <its python> -m jupyterlab`` itself:

* the supervisor **imports nothing of the application** -- that is the whole
  reason a child which fails to import leaves the parent alive -- so it cannot
  use `envs.builds.dispatch_into_env`, the one door into an env.  The shepherd
  is an ordinary molbuilder process and can.
* the supervisor must be able to stop the notebook and every kernel under it
  with one signal.  It starts the shepherd in its own SESSION
  (``start_new_session=True``), which makes the shepherd a process-group
  leader; the manager's ``run`` and ``jupyter-server`` inherit that group.
  So the shepherd stops them by signalling its OWN group, and no part of
  this needs the door to hand back a pid.  (The KERNELS are not in that
  group -- see layer 2 above; Jupyter collects those itself.)

So the supervisor only ever launches an argv it was handed, and this module is
what that argv runs.
"""
from __future__ import annotations

import ctypes
import os
import secrets
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .identity import MODULE
from .persist import Family, FileRefused

#: What the kernel is asked to send the shepherd when its parent dies.
#: Linux-only, which matches this project's stated platform.
_PR_SET_PDEATHSIG = 1

#: How long a stop waits for the group to go before it stops asking politely.
#: A kernel mid-cell gets a moment to unwind; a wedged one does not get to
#: hold a GPU indefinitely.  It sits inside the supervisor's own 10 s wait for
#: the shepherd (`serve_daemon._stop_jupyter`), so the polite phase always
#: finishes first there.  It must also stay strictly BELOW
#: `serve_daemon.stop_by_pidfile`'s own grace, which reconciliation uses:
#: equal, the reconciliation poll would time out at the same instant the
#: shepherd exits and report "(forced)" for every polite stop.  Used by
#: `_stop_own_group`.
_STOP_GRACE_S = 4.0

#: The schema this module's data file must stamp itself with, read by its
#: family through the one door (`persist.by_key`) -- the same posture
#: `warm-files.toml` has.
SCHEMA = "molbuilder/jupyter@1"
#: WHAT THE TABLE'S READER DECLARES OF IT (`job-contracts.md` § 6.1b): one
#: version.
FAMILY = Family.of(SCHEMA)


#: WHERE THE NOTEBOOK IS, ON MOLBUILDER'S OWN ADDRESS (`jupyter.md` § 2):
#: Jupyter's ``ServerApp.base_url``, the path molbuilder passes through to
#: it, and the base the tab frames -- one value, read by all three.
BASE_PATH = "/jupyter"

#: Where Jupyter listens: this machine only.  The browser reaches it through
#: molbuilder's pass-through, never directly (`jupyter.md` § 2, § 6).
LOOPBACK = "127.0.0.1"


def jupyter_port(serve_port: int) -> int:
    """The port the notebook listens on, on :data:`LOOPBACK`, for a
    molbuilder serving on ``serve_port``.

    **Derived, not configured.**  The pair moves together when a second
    molbuilder runs on another port -- the case a fixed default would break.
    """
    return serve_port + 1


def port_clash(serve_port: int) -> Optional[str]:
    """Is this molbuilder's notebook port already claimed?  A sentence, or
    ``None``.

    **TWO MOLBUILDERS ON ADJACENT PORTS COLLIDE BY CONSTRUCTION.**
    `jupyter_port` is ``p + 1``, so a molbuilder on 6006 wants 6007 for its
    notebook while a molbuilder on 6007 wants 6007 for its WEB server.
    Whichever starts second loses, and which one that is decides the symptom:
    the notebook refuses to start, or `serve start` cannot bind.

    `--ServerApp.port_retries=0` already makes that LOUD rather than silent --
    measured 2026-09-15 against a live notebook on 6007: *"ERROR: the Jupyter
    server could not be started because port 6007 is not available"*, exit 1.
    Without it jupyter-server picks a random free port out of fifty while the
    runtime file, the pass-through and `answering()` all keep naming
    ``p + 1``, and the tab reports "wedged" over a healthy notebook.

    So the gap this closes is not the crash; it is that **nothing said so in
    advance when it was knowable**.  Two questions, in order of how much they
    can explain:

    1. is the notebook port another molbuilder's SERVE port?  Attributable
       from the pidfiles alone, and it names the other server.
    2. is anything at all listening there?  A bind test -- generic, and the
       answer is only *"something"*.

    **NOT a change to the derivation** (`web/jupyter.md`).  ``p + 1`` is
    one number to remember and the pairing has one home in both directions;
    ``p + 1000`` moves the collision without removing it, and letting Jupyter
    choose freely makes the runtime file authoritative for a port that four
    other places derive.
    """
    import socket

    from .config_dir import JUPYTER_PIDFILES, ports_with_pidfile
    from .serve_daemon import pid_state as serve_pid_state, read_pid as serve_pid
    nb = jupyter_port(serve_port)

    # DIRECTION 2 FIRST, because it is the one that stops `serve start` dead.
    # Is OUR OWN web port some other molbuilder's NOTEBOOK port?  Then this
    # server cannot bind at all, and the failure lands in the serve log after
    # the terminal is gone.
    for other in ports_with_pidfile(JUPYTER_PIDFILES):
        if (jupyter_port(other) == serve_port
                and pid_state(read_pid(other)) == "ours"):
            return (f"port {serve_port} is already the NOTEBOOK port of the "
                    f"molbuilder serving on {other} ({other} + 1).  This "
                    f"server cannot bind it while that notebook runs.  "
                    f"Choose a port that is not adjacent to another "
                    f"molbuilder.")

    # OUR OWN notebook already holding it is not a clash, it is the notebook.
    if pid_state(read_pid(serve_port)) == "ours":
        return None

    # DIRECTION 1: is our notebook's port another molbuilder's WEB port?
    # Asked directly of `read_pid(nb)`: a missing pidfile reads as "dead".
    if serve_pid_state(serve_pid(nb)) == "ours":
        return (f"port {nb} is the WEB port of another molbuilder, and it is "
                f"the port this one's notebook needs ({serve_port} + 1).  "
                f"The notebook will refuse to start while that server runs.  "
                f"Serve this molbuilder on a port that is not adjacent to "
                f"another.")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((LOOPBACK, nb))
    except OSError:
        return (f"something is already listening on port {nb}, which is the "
                f"port this molbuilder's notebook needs ({serve_port} + 1).  "
                f"The notebook will refuse to start until that port is free.")
    return None


def shepherd_argv(serve_port: int) -> List[str]:
    """The command line the SUPERVISOR launches, spelled once.

    Built by the `serve` verb and handed to `supervise`, exactly as the server
    child's own argv is -- so the supervisor holds a list of strings and never
    imports what runs at the other end.
    """
    from .serve_daemon import SHEPHERD_VERB
    return [sys.executable, "-m", MODULE, "jupyter", SHEPHERD_VERB,
            "--serve-port", str(serve_port)]


# WHERE THE FILES ARE: `config_dir`, asked directly.


# --------------------------------------------------------------------- #
#  Reading the state -- verify before you signal                         #
# --------------------------------------------------------------------- #

def read_pid(serve_port: int) -> Optional[int]:
    """The shepherd's pid for ``serve_port``, or ``None``.

    **`serve_daemon`'s reader, at this module's address** -- the same
    delegation `pid_state` below already makes, and for the same reason: two
    copies of "what does this pidfile say" is how one of them comes to
    treat a corrupt file differently from the other.
    """
    from .config_dir import jupyter_pidfile
    from .serve_daemon import read_pidfile
    return read_pidfile(jupyter_pidfile(serve_port))


def pid_state(pid: Optional[int]) -> str:
    """``"ours"`` | ``"foreign"`` | ``"dead"`` -- what that pid actually is.

    **`serve_daemon`'s, with this module's marker.**  That module owns
    "verify a pid before signalling it" for the supervisor's own pidfile, and
    a second copy here is how one of the two comes to be laxer than the other.
    The reason is its reason: the kernel would refuse a cross-user signal
    anyway (EPERM), but *"that pid is not a notebook of yours"* beats
    *"permission denied"*, and a recycled pid must never be signalled.
    """
    from .serve_daemon import SHEPHERD_MARKER, pid_state as _verify
    return _verify(pid, marker=SHEPHERD_MARKER)


def read_runtime(serve_port: int) -> Dict[str, object]:
    """``{"url": ..., "base": ..., "token": ...}``, or ``{}``.

    The token is a CREDENTIAL -- it authenticates a browser to a live kernel --
    so this is read server-side and presented by the pass-through, never
    handed to the page (`web/jupyter.md` § 2).
    """
    from .config_dir import jupyter_runtime
    from .persist import read_object
    try:
        return read_object(jupyter_runtime(serve_port))
    except (OSError, ValueError):
        return {}


def answering(serve_port: int, *, timeout: float = 1.5) -> bool:
    """Is something listening on the notebook port and talking HTTP?

    The SECOND question (`deployment.md` § 1.0b's rule): a process that is up
    and not answering is exactly the failure a single word would call healthy.
    """
    import urllib.error
    import urllib.request

    runtime = read_runtime(serve_port)
    url = str(runtime.get("url") or "")
    if not url:
        return False
    try:
        with urllib.request.urlopen(url, timeout=timeout):
            return True
    except urllib.error.HTTPError:
        # It answered -- with a refusal, because no token was presented.
        # That is a server that is up, which is the question.
        return True
    except Exception:  # noqa: BLE001 - not answering is the answer
        return False


def open_notebooks(serve_port: int, *,
                   timeout: float = 1.5) -> List[Dict[str, object]]:
    """Every notebook the running Jupyter has open, and the PATH it will save
    to -- relative to the projects root, which is Jupyter's own root_dir.

    **Asked of the server, not inferred from the tab.**  Which folder a new
    notebook lands in is decided inside Lab (its file browser's directory),
    somewhere molbuilder cannot see and should not guess at.  Jupyter answers
    it exactly, in `GET /api/sessions`, so the tab can state where each open
    notebook lives instead of describing where it *ought* to be.

    Empty on any failure: this decorates the control row and must never be the
    reason it cannot render.
    """
    import json
    import urllib.request

    runtime = read_runtime(serve_port)
    base  = str(runtime.get("base") or "")
    token = str(runtime.get("token") or "")
    if not base or not token:
        return []
    req = urllib.request.Request(
        f"{base}/api/sessions",
        headers={"Authorization": f"token {token}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            sessions = json.loads(r.read().decode("utf-8"))
    except Exception:  # noqa: BLE001 - a decoration, never a failure
        return []
    out: List[Dict[str, object]] = []
    for s in sessions if isinstance(sessions, list) else []:
        if not isinstance(s, dict) or s.get("type") != "notebook":
            continue
        kernel = s.get("kernel") if isinstance(s.get("kernel"), dict) else {}
        out.append({
            "path":  str(s.get("path") or ""),
            "state": str((kernel or {}).get("execution_state") or ""),
        })
    return sorted(out, key=lambda n: str(n["path"]))


def status(serve_port: int, *, include_private: bool = True
           ) -> Dict[str, object]:
    """**Two questions, answered separately**, for `deployment.md` § 1.0b's
    reason: the wedge worth catching is up-and-not-answering.

    `include_private=False` withholds what a caller who may not CONTROL the
    notebook has no business with: the paths of the notebooks currently
    open, which are somebody's project tree -- never produced, rather than
    deleted afterwards.  The token is not in it at all: the pass-through
    presents it, and molbuilder never hands it to the browser (`jupyter.md`
    § 2).
    """
    pid = read_pid(serve_port)
    state = pid_state(pid)
    running = state == "ours"
    runtime = read_runtime(serve_port) if running else {}
    up = answering(serve_port) if running else False
    return {
        "running": running,
        "pid": pid if running else None,
        "pid_state": state,
        "port": jupyter_port(serve_port),
        "answering": up,
        "url": str(runtime.get("url") or ""),
        # Only when there is something to ask: one HTTP call, and asking a
        # server that is not answering is a timeout on every poll.
        "open": (open_notebooks(serve_port)
                 if (up and include_private) else []),
        # IS THERE A LAYOUT TO RESTORE?  What lets the tab point the frame
        # correctly after a switch away and back -- see `workspace_saved`.
        # Not private: it is one boolean about this machine's own Lab, and
        # the tab needs it in exactly the state where it may frame.
        "workspace_saved": (workspace_saved(serve_port)
                            if running else False),
    }


def _forget(serve_port: int) -> None:
    from .config_dir import jupyter_pidfile, jupyter_runtime
    for p in (jupyter_pidfile(serve_port),
              jupyter_runtime(serve_port)):
        try:
            p.unlink()
        except OSError:
            pass

def _set_pdeathsig() -> bool:
    """Ask the kernel to send SIGTERM when this process's parent dies.

    Layer 1, and the only one that survives `kill -9` of the parent -- a
    SIGKILLed process runs no handler, so nothing it "would have done on the
    way out" happens.  Best-effort: a platform without `prctl` keeps layers 2
    and 3, and `False` says which machine this is.
    """
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        return libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0) == 0
    except Exception:  # noqa: BLE001 - not Linux, or no libc by that name
        return False


def _stop_own_group() -> None:
    """Signal this process's whole group: the shepherd, the manager's ``run``,
    ``jupyter-server``, and the language server it starts (`jupyter.md`
    § 3.2).

    **NOT the kernels**, and that is not a gap.  `jupyter_client` starts every
    kernel with ``start_new_session=True``, so each is its own group leader
    and no ``killpg`` of ours reaches it.  What this guarantees is that the
    SERVER dies; Jupyter then collects its own kernels two ways -- the
    server's SIGTERM handler shuts them down gracefully, and if the server is
    SIGKILLed instead, `ipykernel`'s parent poller sees the parent go and each
    kernel exits by itself.  Both measured 2026-09-14; a `kill -9` on the
    server left no kernel behind after about a second.

    SIGTERM is ignored in this process first, or the signal we are about to
    send would re-enter this handler.
    """
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        os.killpg(os.getpgrp(), signal.SIGTERM)
    except OSError:
        pass
    time.sleep(_STOP_GRACE_S)
    try:
        os.killpg(os.getpgrp(), signal.SIGKILL)
    except OSError:
        pass


# --------------------------------------------------------------------- #
#  The settings, as DATA -- `data/jupyter.toml` and the one reader        #
# --------------------------------------------------------------------- #

class JupyterRulesError(FileRefused):
    """`data/jupyter.toml` is missing, malformed, of another schema, or names
    nothing usable -- every refusal of :func:`load_rules`, the file named."""


#: The sections the file may carry, closed by contract.  A typo in a settings
#: file otherwise disables a setting in silence, which is the failure this
#: whole table exists to end -- so an unknown section is refused BY NAMING
#: THE ONES THAT EXIST, `warmfiles`' own refusal style.
_SECTIONS = ("schema", "server", "lab")
_LAB_SECTIONS = ("home", "config", "overrides")


@dataclass(frozen=True)
class JupyterRules:
    """What `data/jupyter.toml` declares, parsed once.

    ``server`` and ``lab_config``/``lab_home`` are keyed by the traitlets
    OPTION each answers (``ServerApp.port_retries``,
    ``LabApp.workspaces_dir``), because that key is what reaches the command
    line -- so adding a setting is a row here and nothing in the code.
    """
    server: Dict[str, object]
    lab_home: Dict[str, str]
    lab_config: Dict[str, str]
    overrides: Dict[str, Dict[str, object]]
    path: str


def rules_path() -> Path:
    """Where the table lives.  Shipped by `pyproject.toml`'s ``data/*.toml``."""
    from . import data_dir
    return data_dir() / "jupyter.toml"


def load_rules() -> JupyterRules:
    """Read and validate the settings table.  THE ONE READER.

    The admission rule the file states is not enforceable from here -- *"is
    this value knowable before the process starts"* is a question about the
    value, not its shape -- so what this checks is the shape: the stamp, the
    sections, and that every row is an option with a scalar value.  The rule
    itself is kept by review, and by the fact that a runtime value has
    nowhere in the file to come from.
    """
    import tomllib

    from .persist import by_key, file_label, unknown_keys
    path = rules_path()
    label = file_label(path)
    try:
        with open(path, "rb") as fh:
            raw = tomllib.load(fh)
    except OSError as exc:
        raise JupyterRulesError(
            f"cannot read the notebook settings table at {path}: {exc}. "
            f"It ships with molbuilder (`pyproject.toml`, `data/*.toml`); an "
            f"installed copy missing it was built by an older setuptools."
        ) from exc
    except tomllib.TOMLDecodeError as exc:
        raise JupyterRulesError(f"{label}: not valid TOML -- {exc}") from exc

    # ITS FAMILY (`job-contracts.md` § 6.1b): one version, read by the one
    # door; a key it does not know is a table molbuilder ships wrong, refused.
    raw = by_key(raw, FAMILY, label=label, error=JupyterRulesError)
    said = unknown_keys(raw, _SECTIONS)
    if said:
        raise JupyterRulesError(f"{label}: {said}.")
    lab = raw.get("lab") or {}
    if not isinstance(lab, dict):
        raise JupyterRulesError(f"{label}: [lab] must be a table.")
    said = unknown_keys(lab, _LAB_SECTIONS)
    if said:
        raise JupyterRulesError(f"{label}: [lab]: {said}.")

    def _flat(section: str, body: object) -> Dict[str, object]:
        if body is None:
            return {}
        if not isinstance(body, dict):
            raise JupyterRulesError(f"{label}: [{section}] must be a table.")
        for key, val in body.items():
            if "." not in key:
                raise JupyterRulesError(
                    f"{label}: [{section}] key {key!r} is not a traitlets "
                    f"option -- every row here is `Class.trait`, because the "
                    f"key IS what reaches the command line.")
            if isinstance(val, (dict, list)):
                raise JupyterRulesError(
                    f"{label}: [{section}] {key} holds a {type(val).__name__}; "
                    f"a command-line option carries one scalar.")
        return dict(body)

    overrides = lab.get("overrides") or {}
    if not isinstance(overrides, dict) or not all(
            isinstance(v, dict) for v in overrides.values()):
        raise JupyterRulesError(
            f"{label}: [lab.overrides] is one table per PLUGIN ID, each "
            f"holding that plugin's settings.")
    return JupyterRules(
        server=_flat("server", raw.get("server")),
        lab_home=_flat("lab.home", lab.get("home")),
        lab_config=_flat("lab.config", lab.get("config")),
        overrides={str(k): dict(v) for k, v in overrides.items()},
        path=str(path),
    )


def option_argv(settings: Dict[str, object]) -> List[str]:
    """``{trait: value}`` -> ``--trait=value``, sorted.  THE ONE EMITTER.

    Every Jupyter setting molbuilder states goes out through here, whether it
    was authored in `data/jupyter.toml` or computed from a runtime fact -- so
    there is one spelling of an option on the command line and one place a
    row can go missing from.  Sorted because the argv is compared in tests and
    read in logs, and a dict's order is not a fact about the settings.

    Booleans are spelled the way traitlets parses them (`True` / `False`),
    which is Python's own `repr` and not TOML's lower case.
    """
    out: List[str] = []
    for key in sorted(settings):
        val = settings[key]
        out.append(f"--{key}={val!r}" if isinstance(val, bool)
                   else f"--{key}={val}")
    return out


#: The `[lab.home]` option whose directory holds Lab's saved WORKSPACE --
#: which documents were open, which panel was showing.  Named once, because
#: two things key off it: the wipe at every start, and the flag that tells
#: the tab whether there is anything to restore.
_WORKSPACE_OPT = "LabApp.workspaces_dir"


def _workspace_dir(serve_port: int) -> Optional[Path]:
    """Where Lab saves THIS server's workspace, or ``None`` if none declared.

    **PER SERVER, under a Lab home that is otherwise shared.**  The saved
    workspace is per-server SESSION state, emptied at every notebook start.
    Shared, two molbuilders fail in both directions: starting B's
    notebook wipes A's layout, so A's next tab switch loses the notebook
    whose kernel is still running; and B's saved workspace makes A's first
    framing report `workspace_saved` true, so A opens at the projects root
    instead of the selected folder -- the `projects/Untitled.ipynb` failure
    state 3 exists to prevent.

    Only the workspace is per server.  `settings/` and `user-settings/` stay
    shared, because the reasoning is right for them: the
    defaults do not differ between servers, and a person's own change inside
    Lab should follow them to whichever molbuilder they open next.
    """
    from .config_dir import jupyter_lab_home
    name = load_rules().lab_home.get(_WORKSPACE_OPT)
    return (jupyter_lab_home() / name / str(serve_port)) if name else None


def workspace_saved(serve_port: int) -> bool:
    """Has the framed Lab saved a workspace since THIS server started?

    **This is what makes a tab switch keep your notebook open** without any
    browser state at all (`web/jupyter.md`, the user's own ask).  Leaving
    `/jupyternb` destroys the iframe, so coming back always re-points it --
    that is a page navigation and cannot be avoided in the tab.  What decides
    whether Lab comes back where you left it is its WORKSPACE, and the tab
    needs to know one thing to point correctly: is there one?

    * **No** -- this is the first framing since the server started, so the
      URL carries the folder the projects sidebar has selected and Lab opens
      there.
    * **Yes** -- somebody has been working in it, so the URL carries no tree
      path and Lab restores what was open.

    Asking the SERVER rather than remembering in the browser is the whole
    trick: the wipe at `prepare_lab_home` and this flag are the same fact
    read from the same directory, so they cannot disagree, and nothing has to
    survive a page load.
    """
    d = _workspace_dir(serve_port)
    try:
        return d is not None and any(d.iterdir())
    except OSError:
        return False


def _forget_workspace(home: Path, rules: "JupyterRules",
                      serve_port: int) -> None:
    """Empty Lab's workspace directory.  Called at every shepherd start.

    **CLEAN ON A NEW SERVER, PERSISTENT WHILE ONE RUNS** -- the user's rule,
    2026-09-15: *"we would like to have this persistent when switching tab,
    but do not need this when server get shutdown and restarted."*

    Every START, never every page LOAD (`jupyter.md` § 4.1): a tab switch is
    a load, and a reset there would throw away the notebook you had open
    while its kernel is still running.

    Doing it here instead of in the browser is what makes the two halves
    impossible to disagree: one directory, emptied by the process that owns
    it, and `workspace_saved()` reading the same directory back.

    Only the CONTENTS go, and only under the Lab home -- `user-settings/` is
    a person's own and is never touched.
    """
    name = rules.lab_home.get(_WORKSPACE_OPT)
    if not name:
        return
    # THIS SERVER'S workspace only -- see `_workspace_dir`.  Emptying the
    # shared `workspaces/` would take every other molbuilder's layout with
    # it, which is the bug this whole mechanism exists to fix.
    ws = home / name / str(serve_port)
    # A DELETE, SO SAY EXACTLY WHAT THIS GUARD DOES.  `name` comes from a
    # data file; this refuses a name that ESCAPES the Lab home -- a
    # separator, a `..`, an absolute path.
    #
    # **RESOLVED**: unresolved, `home / ".."` is a real directory whose
    # `.parent` IS `home`, and the loop below would empty the Lab home's
    # PARENT -- the whole state directory: logs, reports, run/.
    #
    # It still does NOT catch a wrong but well-formed name: point the row at
    # `user-settings` and that is what gets emptied.  What catches THAT is
    # the test asserting `user-settings/` survives a start, and it is the
    # only thing that does.
    if not ws.is_dir() or ws.resolve().parent.parent != home.resolve():
        return
    import shutil as _shutil
    for child in ws.iterdir():
        try:
            if child.is_dir() and not child.is_symlink():
                _shutil.rmtree(child)
            else:
                child.unlink()
        except OSError:
            pass            # a layout we could not remove is not a reason
                            # to refuse to start a notebook


def prepare_lab_home(serve_port: int) -> Dict[str, str]:
    """Prepare the framed Lab's own directories and config; return every
    generated path keyed by the command-line option it answers.

    **WHAT IS HERE IS `data/jupyter.toml`'s.**  The directory names, the
    config file's name and every override are rows in that table; this
    function turns them into paths under `config_dir.jupyter_lab_home()` and
    writes the two generated files.  Adding a directory is a row there and
    nothing here.

    Separate from ``~/.jupyter`` for one reason: **the Lab in this frame is
    molbuilder's, not the one the person runs themselves.**  Sharing them let
    each write over the other -- Lab saves a user setting the first time it
    resolves one, and a user setting beats an override, so the framed Lab
    adopted whatever the standalone Lab had written and ignored every default
    here (measured 2026-09-14: the theme stayed light).

    The overrides file and the server config are rewritten at every start, so
    the answer to *"why does my framed Lab look like this"* is always the
    table and never a stale file.  The other directories are only created;
    what Lab saves into them is the person's.
    """
    import shutil
    from . import data_dir
    from .config_dir import ensure_private_dir, jupyter_lab_home
    from .persist import write_json
    rules = load_rules()
    home = ensure_private_dir(jupyter_lab_home())
    _forget_workspace(home, rules, serve_port)
    out = {}
    for opt, name in rules.lab_home.items():
        # THE WORKSPACE IS THIS SERVER'S; everything else is shared
        # (`_workspace_dir` says why).
        d = home / name / str(serve_port) if opt == _WORKSPACE_OPT \
            else home / name
        out[opt] = str(ensure_private_dir(d))

    app_settings = rules.lab_home.get("LabApp.app_settings_dir")
    if app_settings is None:
        raise JupyterRulesError(
            f"{rules.path}: [lab.home] declares no "
            f"`LabApp.app_settings_dir`, and that is where the overrides go.")
    write_json(home / app_settings / "overrides.json", rules.overrides)

    # THE CONFIG IS A FILE IN THE PACKAGE, COPIED -- never a string literal
    # here.  `data/jupyter_server_config.py`'s own docstring says why it is a
    # file under `data/` rather than a module of the package (it must
    # subclass jupyter_server's `AsyncCheckpoints`, which the HOST env does
    # not have).  An ABSOLUTE `config_file` is then loaded INSTEAD of
    # searching the config path, so the framed server does not read a personal
    # `~/.jupyter/jupyter_server_config.py` either.
    data = data_dir()
    for opt, name in rules.lab_config.items():
        src = data / name
        if not src.is_file():
            raise JupyterRulesError(
                f"{rules.path}: [lab.config] names {name!r}, which is not in "
                f"{data}.  It ships with molbuilder (`pyproject.toml`, "
                f"`data/*.py`).")
        dst = home / name
        shutil.copyfile(src, dst)
        out[opt] = str(dst)
    return out


def notebook_argv(conda: str, env_name: str, *, port: int,
                  root_dir: str,
                  lab_dirs: Optional[Dict[str, str]] = None) -> List[str]:
    """The notebook's command line -- the env's own Python running
    JupyterLab -- as the door will carry it.

    Every setting here is Jupyter's own (`jupyter.md` § 4): molbuilder states
    what it needs and re-implements none of it.  **One map, one emitter** --
    the authored rows from `data/jupyter.toml` and the computed rows below go
    out through `option_argv` together, because they are the same kind of
    fact.

    The computed half is here because each row needs something only this
    process knows, which is the file's own admission rule read backwards:

    **The token is not emitted here** *(2026-09-20)*.  It rides
    ``JUPYTER_TOKEN`` in the child's environment (`notebook_environment`), because
    ``/proc/<pid>/cmdline`` is world-readable and ``/proc/<pid>/environ`` is
    not.  jupyter-server reads that variable through its own ``token``
    default, so the flag has to be ABSENT rather than duplicated -- an
    explicit trait would win over the default and the environment would be
    ignored.
    * ``ip`` / ``port`` / ``base_url`` -- :data:`LOOPBACK`, the derived
      port, and :data:`BASE_PATH`, the path molbuilder passes through to it
      (§ 2): every URL Jupyter writes is then a path on molbuilder's own
      address.
    * ``root_dir`` -- the projects tree.
    * ``lab_dirs`` -- what `prepare_lab_home` generated, keyed by the option
      each answers, so a new generated path is a row in the table and
      nothing here.
    """
    from .envs.builds import conda_run_argv
    settings: Dict[str, object] = dict(load_rules().server)
    settings.update({
        "ServerApp.ip": LOOPBACK,
        "ServerApp.port": port,
        "ServerApp.base_url": f"{BASE_PATH}/",
        "ServerApp.root_dir": root_dir,
    })
    settings.update(lab_dirs or {})
    # THE ENV'S OWN PYTHON RUNNING JUPYTERLAB -- the door names it by its
    # path (`installation.md` M6) -- never a `jupyter` the activation's PATH
    # finds, which is another env's or the host's where this one lacks it.
    inner = ["python", "-m", "jupyterlab", "--no-browser",
             *option_argv(settings)]
    return list(conda_run_argv(conda, env_name, *inner))


def notebook_env(caps):
    """THE NOTEBOOK'S ENVIRONMENT, one probe: its recipe (the category's,
    `envs.recipes.recipe_of_category`), its name on this machine
    (`effective_name`), and whether it is installed -- the machine snapshot's
    answer, and on a no the manager asked again (`conda_env_prefixes`): the
    snapshot is bound once per process, and a long-lived server does not see
    an env made after it started.  Only the no is checked again, so the
    answer that would send somebody to a terminal for nothing is the one
    re-read."""
    from .diagnostics import conda_env_prefixes
    from .envs.recipes import effective_name, recipe_of_category
    recipe = recipe_of_category("jupyter")
    env_name = effective_name(recipe, caps)
    installed = bool(caps.env_available(env_name))
    if not installed and caps.conda_binary:
        try:
            installed = env_name in conda_env_prefixes(caps.conda_binary)
        except Exception:  # noqa: BLE001 - a manager that will not answer
            pass           # leaves the snapshot's answer standing
    return recipe, env_name, installed


def ask_start(port: int):
    """Ask the server's supervisor to start the notebook, reading
    molbuilder.json FIRST, as the shepherd will (`jupyter.md` § 5): a broken
    file is refused here, in its words (`RuntimeConfigError`), not in the
    notebook's log after the signal.  Answers the supervisor's ``(ok,
    words)``."""
    from .runtime_config import read_config
    from .serve_daemon import START_NOTEBOOK, signal_supervisor
    read_config()
    return signal_supervisor(port, START_NOTEBOOK)


def ask_stop(port: int):
    """Ask the server's supervisor to stop the notebook, and its kernels
    with it.  Answers the supervisor's ``(ok, words)``."""
    from .serve_daemon import STOP_NOTEBOOK, signal_supervisor
    return signal_supervisor(port, STOP_NOTEBOOK)


def notebook_environment(token: str,
                         base: Optional[Dict[str, str]] = None
                         ) -> Dict[str, str]:
    """The environment the notebook server starts in -- ``base``, this
    process's own unsaid -- with what the notebook needs said (`web/jupyter.md`
    § 7).

    * ``JUPYTER_TOKEN``: the token travels here rather than on the command
      line -- ``environ`` is owner-only, ``cmdline`` is not (verified end to
      end 2026-09-20).
    * ``JUPYTER_PREFER_ENV_PATH=1``: **the kernel is the env's own Python**
      (`ops/installation.md` M6).  The kernel lives in the prefix the server
      runs in, and Jupyter takes the env's kernels ahead of a person's own
      folders only where the account owns that prefix -- a lab-shared env, or
      a service account, does not -- so a ``--user`` kernel installed once,
      on another Python, answered instead (measured 2026-11-21).
    * ``PYTHONPATH``: molbuilder itself, for a notebook's import -- the
      source folder this server runs from, first on the path every kernel
      inherits, so a cell imports the molbuilder that wrote the files it
      reads (`molbuilder.postprocess`), nothing installed into this env.

    NO ``JUPYTER_PATH``: a search path would be a cross-env leak -- the host
    env's ``share/jupyter`` first on it hands the framed Lab a
    ``jupyterlab-plotly`` labextension built against a ``plotly`` this env
    does not have.
    """
    from . import source_first
    env = dict(base if base is not None else os.environ)
    env["JUPYTER_TOKEN"] = token
    env["JUPYTER_PREFER_ENV_PATH"] = "1"
    env["PYTHONPATH"] = source_first(env.get("PYTHONPATH"))
    return env


def run_shepherd(serve_port: int) -> int:
    """Be the notebook's parent: start it through the door, and take the
    whole group down when told.

    Runs in the foreground of its own process; the SUPERVISOR is what puts it
    in the background, and what it is parented to.
    """
    from .diagnostics import get_capabilities
    from .envs.builds import dispatch_into_env
    from .persist import write_json
    from .config_dir import (PRIVATE_FILE_MODE, ensure_runtime_dir,
                             jupyter_pidfile, jupyter_runtime)
    from .projects import projects_root
    from .serve_daemon import write_pidfile

    _set_pdeathsig()
    if os.getppid() == 1:
        # The parent died between the fork and the prctl above -- the window
        # layer 1 cannot cover from inside.  Nothing to shepherd.
        return 1

    caps = get_capabilities()
    if caps.conda_binary is None:
        from .envs.hints import no_manager
        sys.stderr.write("molbuilder jupyter: " + no_manager(
            "the notebook", caps.conda_binary_source) + "\n")
        return 2
    recipe, env_name, installed = notebook_env(caps)
    if not installed:
        # THE REMEDY HAS ONE HOME (`envs.hints`): a hand-copied remedy drifts
        # to a recipe name `recipe_by_name` does not accept, and the remedy
        # printed is itself a usage error.
        from .envs.hints import install_cmd
        sys.stderr.write(
            f"molbuilder jupyter: env `{env_name}` is not installed.  It is "
            f"opt-in: `{install_cmd(recipe.name)}`.\n")
        return 2

    port = jupyter_port(serve_port)
    token = secrets.token_urlsafe(32)
    # EVERYTHING THAT CAN RAISE HAPPENS BEFORE THE PIDFILE EXISTS: a failure
    # after it would leave the pidfile and the 0600 runtime file on disk, and
    # the next `serve start` would report a stale pidfile for a notebook that
    # never ran.  `prepare_lab_home` creates the directories `[lab.home]`
    # names and writes two files.
    lab_dirs = prepare_lab_home(serve_port)
    # AND THE REST OF IT.  `projects_root()` reads `molbuilder.json` and
    # `notebook_argv` reads `data/jupyter.toml` (through `load_rules`) --
    # both can raise.
    argv = notebook_argv(caps.conda_binary, env_name, port=port,
                         root_dir=str(projects_root()), lab_dirs=lab_dirs)
    base = f"http://{LOOPBACK}:{port}{BASE_PATH}"
    ensure_runtime_dir()
    write_pidfile(jupyter_pidfile(serve_port))
    # 0600: the token authenticates a browser to a live kernel.
    write_json(jupyter_runtime(serve_port),
               {"url": f"{base}/lab", "base": base, "token": token},
               mode=PRIVATE_FILE_MODE)

    def _on_stop(*_):
        # REMOVE OUR FILES BEFORE WE DIE.  `_stop_own_group` ends by
        # SIGKILLing our own process group -- which contains us -- so nothing
        # after it runs and `run_shepherd`'s `finally` never fires on this
        # path.  That is the ONLY path `jupyter stop`, `serve stop` and
        # supervisor exit take.
        _forget(serve_port)
        _stop_own_group()

    signal.signal(signal.SIGTERM, _on_stop)
    signal.signal(signal.SIGINT, _on_stop)

    env = notebook_environment(token)
    try:
        # NO PIPE AND NO SINK.  This process's stdout and stderr ARE the
        # notebook log -- the supervisor opened it and handed it over -- so
        # the child inheriting them writes straight into that file.
        #
        # A `sink` would copy every line through Python into the same file
        # it is already bound for, and keep a copy of all of it in memory for
        # the life of the server (`run_streaming` accumulates, for the
        # tail-on-failure a BUILD wants).  A server is not a build: it runs
        # for days and Jupyter logs every request.
        #
        # The cost is stated at `dispatch_into_env`: no pipe means no
        # automatic fallback for a broken `mamba run`.  Here that is the
        # right trade -- the manager's error goes into the notebook log like
        # everything else, and the tab already says a notebook was asked for
        # and none started.
        rc, _out = dispatch_into_env(
            argv, caps.env_prefix(env_name), env=env, inherit_stdio=True)
    finally:
        _forget(serve_port)
    return rc if rc is not None else 1
