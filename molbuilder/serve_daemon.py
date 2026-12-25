"""The background half of ``molbuilder serve`` — daemon, pidfile, log roll.

Contract: `docs/ops/deployment.md` § 1.0a–1.0c.

**Imports nothing of the application**, for the same reason
`reload_protocol.py` doesn't: this code supervises the server, and a
supervisor that imports the code it restarts dies with it.  Stdlib only --
but :func:`url_host`, the server's address rule, which asks werkzeug inside
itself and is never called by the supervisor: the command line's URLs and
the zip dialog's rsync line ask it.

Three design facts, each user-stated (2026-08-28):

* **the log is capped and rotated** — gzip the full one, keep at most N
  archives, delete the oldest; a long-lived server cannot fill the disk;
* **per-user by construction** — pidfile and logs live under the caller's
  own home, and every verb VERIFIES the pid (alive, ours, actually a
  molbuilder serve) before signalling, so a stale file whose pid was
  recycled is reported stale, never signalled.  Cross-user signalling is
  already impossible at the kernel (EPERM); the checks make the refusal
  honest rather than mysterious;
* **a question verb answers two questions** — `status` reports *process
  up* and *answering /api/health* separately, because the 2026-08-28
  wedge was exactly a server that was up and not answering.
"""
from __future__ import annotations

import gzip
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import List, Optional, Tuple

# `config_dir` is the bootstrap that owns these paths and the one creator of a
# private directory; it is stdlib-only and answers before any config is read,
# which is what lets the supervisor -- L1, importing nothing of the application
# it restarts -- reach it.
from .config_dir import (PRIVATE_FILE_MODE, ensure_private_dir,
                         ensure_runtime_dir, jupyter_log, jupyter_pidfile,
                         ports_with_pidfile, serve_checkout_file, serve_log,
                         serve_pidfile)
# `persist` likewise: stdlib-only, and the one atomic writer of a whole file
# -- the pidfile's (:func:`write_pidfile`).
from .persist import write_bytes

#: THE NOTEBOOK'S TWO SIGNALS to a supervisor: start it, stop it -- one
#: pairing, read by the handlers below and by every surface that asks
#: (`jupyter.ask_start`, `ask_stop`).
START_NOTEBOOK = signal.SIGUSR1
STOP_NOTEBOOK = signal.SIGUSR2
from .reload_protocol import RELOAD_EXIT_CODE, server_environment


# --------------------------------------------------------------------- #
#  the log roll                                                          #
# --------------------------------------------------------------------- #

def open_private(path: Path, mode: str):
    """``open(path, mode)`` for a file that must be 0600 from its first byte.

    PUBLIC, because `configuration.md` § 2.3's writer table already names it as
    the door for an appended log -- the one shape temp-and-rename cannot serve:
    a door nobody outside the module can reach is a door the neighbours route
    around.

    The mode rides the descriptor via ``os.open``, so there is no window where
    the file exists readable with content in it -- the same discipline
    `auth_setup.write_secret_file` uses, for the same reason.

    ``mode`` is `open`'s: ``"a"`` / ``"w"`` give a text file (UTF-8),
    ``"ab"`` / ``"wb"`` bytes.
    """
    flags = os.O_WRONLY | os.O_CREAT
    flags |= os.O_APPEND if "a" in mode else os.O_TRUNC
    fd = os.open(path, flags, PRIVATE_FILE_MODE)
    try:
        if (os.fstat(fd).st_mode & 0o777) != PRIVATE_FILE_MODE:
            os.fchmod(fd, PRIVATE_FILE_MODE)    # pre-existing loose file
    except OSError:
        pass
    if "b" in mode:
        return os.fdopen(fd, mode)
    return os.fdopen(fd, mode, encoding="utf-8")



class LogRoll:
    """An append-only log with a size cap: on overflow the current file is
    gzipped to ``<name>.1.gz`` (older archives shift up) and at most
    ``keep`` archives survive — the oldest is deleted.

    Bytes in, because it swallows a *process's* output verbatim; it never
    parses, reorders or drops a byte that fits.
    """

    def __init__(self, path: Path, *, max_bytes: int, keep: int) -> None:
        self.path = Path(path)
        self.max_bytes = int(max_bytes)
        self.keep = int(keep)
        # 0700 ON THE DIRECTORY, 0600 ON THE FILE -- this log is a SECRET
        # SINK, measured 2026-09-12 at 0664 in a 0775 directory.
        #
        # It swallows the child's stderr verbatim, and what the child writes
        # there on an auth failure is chosen ON PURPOSE to be the thing too
        # sensitive for the browser: `web/auth_providers/oauth.py` routes a
        # provider error to `logging.exception` precisely because the `params`
        # dict "on certain misbehaving providers can include the
        # client_secret", and says "don't risk leaking that into the
        # user-visible response".  A CAS ticket (`cas.py`), an OAuth code, and the `--cert` /
        # `--key` paths in the child argv land here too.
        #
        # Mode on the descriptor at CREATE time, not a chmod afterwards: a
        # chmod races the first write, and `configuration.md` 2.1b requires
        # the mode to be right "before there is anything to read".
        # ``tighten=True`` here and nowhere in the seeding path: the log
        # directory is ours, we are about to write a log into it that carries a
        # provider's ``client_secret``, and it was measured at 0775.  A
        # directory the OPERATOR made -- the config root on a cluster, often
        # pointed at scratch -- is not ours to re-mode; `envs doctor` reports
        # that one instead.
        ensure_private_dir(self.path.parent, tighten=True)
        self._fh = open_private(self.path, "ab")

    def write(self, data: bytes) -> None:
        if not data:
            return
        self._fh.write(data)
        self._fh.flush()
        if self._fh.tell() >= self.max_bytes:
            self._rotate()

    def _rotate(self) -> None:
        self._fh.close()
        # shift .{i}.gz -> .{i+1}.gz from the oldest down, dropping past keep
        for i in range(self.keep, 0, -1):
            src = self.path.with_name(self.path.name + f".{i}.gz")
            if not src.exists():
                continue
            if i >= self.keep:
                src.unlink()
            else:
                src.rename(self.path.with_name(self.path.name + f".{i+1}.gz"))
        if self.keep > 0:
            dst = self.path.with_name(self.path.name + ".1.gz")
            # The ARCHIVE holds the same bytes, so it gets the same mode.
            # WE CLOSE WHAT WE OPENED.  `gzip.GzipFile` borrows a `fileobj`
            # and documents that it never closes one -- it closes only a file
            # it opened itself.  Handing it ours and walking away would leave
            # the handle with no owner, waiting on the garbage collector, which
            # is CPython's refcounting rather than a promise.
            with open(self.path, "rb") as fin, \
                    open_private(dst, "wb") as raw, \
                    gzip.GzipFile(fileobj=raw, mode="wb") as fout:
                shutil.copyfileobj(fin, fout)
        self._fh = open_private(self.path, "wb")   # truncate and continue

    def close(self) -> None:
        try:
            self._fh.close()
        except OSError:
            pass


# --------------------------------------------------------------------- #
#  pid verification — never signal what you have not identified          #
# --------------------------------------------------------------------- #

def read_pidfile_lines(path: Path) -> Tuple[Optional[int], Optional[str]]:
    """``(pid, bound host)`` -- the pidfile's two lines, :func:`write_pidfile`'s
    shape.  THE ONE READER (`ops/deployment.md` § 1.0a); :func:`read_pidfile` and
    :func:`read_bound_host` are its two halves.  ``None`` for what the file
    does not say: no file, an unreadable or corrupt one, or -- for the host
    -- a pidfile a supervisor older than the second line wrote, or a
    notebook shepherd's, which states none.
    """
    try:
        lines = Path(path).read_text().split("\n")
    except (OSError, ValueError):
        return None, None
    try:
        pid: Optional[int] = int(lines[0].strip())
    except ValueError:
        pid = None
    host = lines[1].strip() if len(lines) > 1 else ""
    return pid, (host or None)


def read_pidfile(path: Path) -> Optional[int]:
    """The pid a pidfile names, or ``None`` if it cannot be read as one
    (:func:`read_pidfile_lines`).

    Absent, empty, unreadable and "not a number" all answer ``None``, and
    every caller treats that as *nothing to act on* -- so a missing pidfile
    and a corrupt one are the same answer, deliberately: neither names a
    process, and the verification step (`pid_state`) is what decides whether
    a pid that IS named may be signalled.
    """
    return read_pidfile_lines(path)[0]


def write_pidfile(path: Path, host: Optional[str] = None) -> Path:
    """This process's pid, written to the pidfile at ``path`` -- THE ONE
    WRITER, the supervisor's and the notebook shepherd's, of the shape
    :func:`read_pidfile` reads, through the one atomic writer
    (`persist.write_bytes`).  ``host``, the supervisor's, is the host its
    server is started on (``--host``): the second line, which
    :func:`read_bound_host` reads -- so `serve status` asks the server where
    it listens (`deployment.md` § 1.0b)."""
    lines = f"{os.getpid()}\n" + (f"{host}\n" if host else "")
    return write_bytes(path, lines.encode("utf-8"))


def read_pid(port: int) -> Optional[int]:
    """The supervisor's own pid for ``port`` -- `read_pidfile` at its address."""
    return read_pidfile(serve_pidfile(port))


def read_bound_host(port: int) -> Optional[str]:
    """The address the server on ``port`` was started on -- its pidfile's
    second line (:func:`read_pidfile_lines`) -- or ``None``."""
    return read_pidfile_lines(serve_pidfile(port))[1]


def write_checkout(port: int, checkout) -> None:
    """THE ONE WRITER of the checkout the server on ``port`` loaded
    (`config_dir.serve_checkout_file`, `ops/deployment.md` § 1.0a): one line,
    the folder, through the one atomic writer -- written by the server at
    each start."""
    ensure_runtime_dir()
    write_bytes(serve_checkout_file(port), f"{checkout}\n".encode("utf-8"))


def read_checkout(port: int) -> Optional[str]:
    """The checkout the server on ``port`` recorded at its start
    (:func:`write_checkout`); ``None`` with no record."""
    try:
        return (serve_checkout_file(port).read_text(encoding="utf-8")
                .strip() or None)
    except OSError:
        return None


def running_ports() -> List[int]:
    """Each port whose pidfile names a supervisor that is up and ours
    (:func:`pid_state`)."""
    return [port for port in ports_with_pidfile()
            if pid_state(read_pid(port)) == "ours"]


def unverified_ctx():
    """The TLS context for asking a server WE STARTED whether it answers.

    Verification is off on purpose and the reason is one sentence:
    molbuilder handed that process the certificate, and the question being
    asked is *"is it answering"*, not *"is it trusted"*.  A cert made for the
    public name fails verification on a loopback address anyway, which is
    where a probe of a wildcard or loopback bind goes.

    **ONE HOME, because it is a security knob.**  Here because
    this module is the supervisor's own floor -- stdlib only, imported by
    both callers already, and the serve side is not the notebook's to own.
    """
    import ssl
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


#: THE WORD each of the two command lines carries beside ``molbuilder`` --
#: the verb that started it -- which :func:`pid_state` checks before a
#: signal: the supervisor's (``molbuilder serve``), and the notebook
#: shepherd's, the hidden verb the supervisor launches (``molbuilder jupyter
#: _shepherd``: `jupyter.shepherd_argv`, the command `cli` registers).
SUPERVISOR_MARKER = b"serve"
SHEPHERD_VERB = "_shepherd"
SHEPHERD_MARKER = SHEPHERD_VERB.encode()


def pid_state(pid: Optional[int], *, marker: bytes = SUPERVISOR_MARKER) -> str:
    """``"ours"`` | ``"foreign"`` | ``"dead"`` — what the pid actually is.

    ``foreign`` covers both *someone else's process* and *a recycled pid
    now running something that is not ours* — either way it is nothing this
    module may signal.

    ``marker`` is the second word the command line must carry, beside
    ``molbuilder``: :data:`SUPERVISOR_MARKER` for the supervisor,
    :data:`SHEPHERD_MARKER` for the notebook server it holds
    (`molbuilder.jupyter`).  One verification, two
    pidfiles -- a second copy of "alive, yours, actually ours" is how one of
    them comes to be laxer than the other.
    """
    if pid is None:
        return "dead"
    proc = Path(f"/proc/{pid}")
    if not proc.exists():
        return "dead"
    try:
        if proc.stat().st_uid != os.getuid():
            return "foreign"
        cmdline = (proc / "cmdline").read_bytes().replace(b"\0", b" ")
    except OSError:
        return "foreign"
    if b"molbuilder" not in cmdline or marker not in cmdline:
        return "foreign"
    return "ours"


def nothing_named(path: Path) -> str:
    """What a pidfile naming no process says -- no file at ``path``, or one
    that names no pid -- in the words the verify step (:func:`_verified`)
    and `serve status` both say it."""
    return (f"not running (no pidfile at {path})" if not path.exists()
            else f"not running ({path} names no pid)")


def _verified(path: Path, *, what: str,
              marker: bytes = SUPERVISOR_MARKER) -> Tuple[Optional[int], str]:
    """THE ONE VERIFY STEP before a signal: ``(pid, "")`` when the pidfile
    at ``path`` names a process that is ours (:func:`pid_state`), else
    ``(None, what was found)`` -- nothing named, a stale file (removed, and
    said) or a recycled pid (refused, never signalled).  ``what`` names the
    process the file is for, in the refusal's words."""
    pid = read_pidfile(path)
    state = pid_state(pid, marker=marker)
    if state == "ours":
        return pid, ""
    if state == "foreign":
        return None, (f"refusing: pid {pid} is not your {what} -- the "
                      f"pidfile is stale and the pid was recycled")
    if pid is None:
        return None, nothing_named(path)
    try:
        path.unlink()
    except OSError:
        pass
    return None, f"stale pidfile: pid {pid} is gone (removed {path})"


def stop_by_pidfile(path: Path, *, marker: bytes, what: str,
                    grace_s: float = 5.0) -> Tuple[bool, str]:
    """Verify, SIGTERM, wait, and take the group if it did not go.

    The general form of what `signal_supervisor` does for the serve pidfile,
    used for the notebook's (`jupyter.md` § 3.2).  The group matters there:
    the process named by that file leads its own session, so its group is the
    shepherd, the manager's `run` and the notebook SERVER.  The kernels are
    not in it -- `jupyter_client` gives each its own session -- and do not
    need to be: killing the server is what makes Jupyter collect them, by its
    own cleanup on SIGTERM or by `ipykernel`'s parent poller if the server
    dies outright.

    A stale file is cleaned up and REPORTED; a recycled pid is never
    signalled (:func:`_verified`).
    """
    pid, said = _verified(path, what=what, marker=marker)
    if pid is None:
        return False, said
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if pid_state(pid, marker=marker) != "ours":
            break
        time.sleep(0.1)
    else:
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except OSError:
            pass
        try:
            path.unlink()
        except OSError:
            pass
        return True, f"stopped (pid {pid}, forced)"
    try:
        path.unlink()
    except OSError:
        pass
    return True, f"stopped (pid {pid})"


# --------------------------------------------------------------------- #
#  respawn policy — pure, so the 2026-08-28 repairs are testable         #
# --------------------------------------------------------------------- #

#: Two crashes inside this window and the supervisor stops trying: a
#: server that dies on arrival is a config problem, and respawning it is
#: a tight loop wearing a recovery's clothes.
FLAP_WINDOW_S = 30.0


def child_exit_action(code: int) -> str:
    """What the supervisor does when the child exits with ``code``.

    * the reload sentinel — **respawn**: the Reload button / `restart`;
    * killed by a signal (negative) — **respawn**: the O2 repair.  A hung
      child that somebody killed by hand must come back; before this, the
      supervisor read the kill as *"not a reload"* and quit, taking the
      site down exactly when recovery was needed (2026-08-28);
    * anything else — **exit**: a clean nonzero is a server that cannot
      start, and Ctrl-C's 130 is a person saying stop.
    """
    if code == RELOAD_EXIT_CODE:
        return "respawn"
    if code < 0:
        return "respawn"
    return "exit"


def flapping(crash_times: List[float], now: float) -> bool:
    recent = [t for t in crash_times if now - t <= FLAP_WINDOW_S]
    return len(recent) >= 2


# --------------------------------------------------------------------- #
#  the daemon supervisor                                                 #
# --------------------------------------------------------------------- #

def daemonize() -> None:
    """Classic double fork + setsid.  **The working directory is kept** —
    the projects tree resolves from it, and a daemon that silently
    chdir'd to ``/`` would serve an empty sidebar."""
    if os.fork() > 0:
        os._exit(0)
    os.setsid()
    if os.fork() > 0:
        os._exit(0)
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.close(devnull)


def event_line(source: str, msg: str) -> bytes:
    """AN EVENT LINE OF THE SERVE LOG -- ``[serve-<source>] <time> <msg>``,
    the one spelling its writers share: the daemon's own events
    (:func:`_note`) and ``serve status``'s detection (`cli`).  The log is
    the record of concerns, detections and respawns (user ruling
    2026-08-28) -- and an event without a time is half a record."""
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    return f"[serve-{source}] {stamp} {msg}\n".encode()


def _note(roll: "LogRoll", msg: str) -> None:
    """A daemon EVENT line (:func:`event_line`).  Child output is pumped
    verbatim elsewhere; only the daemon's own lines come through here."""
    roll.write(event_line("daemon", msg))


def supervise(port: int, child_argv: List[str], *,
              log_max_bytes: int, log_keep: int,
              host: str,
              jupyter_argv: Optional[List[str]] = None,
              max_restarts: Optional[int] = None) -> int:
    """The daemon's main loop: run the child, pump its output through the
    roll, apply :func:`child_exit_action` when it exits.

    ``SIGHUP`` recycles the child (the `restart` verb); ``SIGTERM`` takes
    the child down and exits cleanly, removing the pidfile.
    ``max_restarts`` exists for bounded tests; production passes None.
    ``host`` is the address ``child_argv`` binds, kept in the pidfile for
    `serve status` (:func:`read_bound_host`).

    **``SIGUSR1`` / ``SIGUSR2`` start and stop the NOTEBOOK server**
    (`docs/web/jupyter.md` § 3.4).  It is parented HERE, one level above the
    server child: this process holds its start command and outlives the
    child.  **A restart of the server stops it** -- ``SIGHUP`` (`serve
    restart`) or the child's `RELOAD_EXIT_CODE` (the page's Reload) -- so no
    notebook runs on code its server no longer runs; a crashed child
    respawned leaves it running, and it goes when the daemon goes.

    That is also why the web tab cannot start it directly: the tab runs IN the
    server child.  It signals this process instead, and so does
    ``molbuilder jupyter start``.

    ``jupyter_argv`` is a list of strings, handed over exactly as
    ``child_argv`` is -- **this module imports nothing of the application**,
    which is the property that lets a child failing to import leave the parent
    alive to be fixed.  ``None`` means this molbuilder was started without a
    notebook command line, and the signals are then no-ops that say so.
    """
    roll = LogRoll(serve_log(port), max_bytes=log_max_bytes, keep=log_keep)
    # THE XDG DEFAULTS, NOT `molbuilder.json`'s `paths` block -- and there is
    # no config key for these, deliberately.  The supervisor must be able to
    # write its log BEFORE any config is read, including when reading it is
    # what failed: a supervisor that had to read `molbuilder.json` to find out
    # where to report a malformed `molbuilder.json` would have nowhere to
    # report it, which is the one log nobody can afford to lose
    # (`configuration.md` § 2.1d).  `$XDG_STATE_HOME` and `$XDG_RUNTIME_DIR`
    # move these directories and answer before any config is read; a
    # `paths.logs` / `paths.run` in `molbuilder.json` is REFUSED by
    # `runtime_config._read_paths`.
    #
    # 0700, like every other directory this program makes: when
    # $XDG_RUNTIME_DIR is absent this falls back INSIDE the state root, where
    # the default umask gives 0775.
    ensure_runtime_dir()
    write_pidfile(serve_pidfile(port), host)

    # LAYER 3 (docs/web/jupyter.md § 3.3): a notebook server that outlived the
    # molbuilder that started it -- a machine crash, or a survivor re-parented
    # before the signal landed -- is stopped now, before this one runs.
    #
    # DONE HERE WITH THIS MODULE'S OWN HELPERS, not by calling
    # `molbuilder.jupyter`: that module reaches the env door and the recipe
    # registry, and this one imports nothing of the application -- which is
    # the property that lets a child failing to import leave the supervisor
    # alive.  All reconciliation needs is a pidfile path (`config_dir`, the
    # stdlib-only bootstrap) and "verify, then signal", which is the job this
    # module already does for its own pidfile.
    if jupyter_argv is not None:
        nb_pidfile = jupyter_pidfile(port)
        if nb_pidfile.exists():
            ok, said = stop_by_pidfile(nb_pidfile,
                                       marker=SHEPHERD_MARKER,
                                       what="molbuilder notebook")
            _note(roll, f"notebook left from a previous run: {said}")

    state: dict = {"child": None, "hup": False, "term": False,
                   # `nb_busy` / `nb_pending`: the two notebook signals act
                   # IN the handler (the loop is blocked pumping) and must
                   # never act inside each other -- see `_notebook_action`.
                   "jupyter": None, "nb_busy": False, "nb_pending": None}

    def _start_jupyter() -> None:
        """Launch the shepherd, in ITS OWN SESSION.

        The new session makes the shepherd a process-group leader, so the
        manager's ``run`` and ``jupyter-server`` land in one group the
        shepherd can take down by signalling itself.  (Kernels get their own
        sessions from `jupyter_client` and are collected by Jupyter, not by
        that signal -- `jupyter.py`'s module docstring, layer 2.)  It stays a
        CHILD of this process, which is what `PR_SET_PDEATHSIG` keys on.
        """
        if jupyter_argv is None:
            _note(roll, "notebook: not configured for this server")
            return
        live = state["jupyter"]
        if live is not None and live.poll() is None:
            _note(roll, f"notebook: already running (pid {live.pid})")
            return
        # ITS OUTPUT GOES TO ITS OWN LOG, opened here.  The shepherd's
        # stderr is otherwise this process's, and this process is daemonised
        # -- so a notebook that refuses to start (no env manager, env not
        # installed) said why into /dev/null.  Measured on the dev server
        # 2026-09-14: the supervisor logged "started", the shepherd exited,
        # and there was nothing anywhere to say what was wrong.
        #
        # Opened per start and handed over, so the shepherd owns it after the
        # fork and this loop does no pumping -- the log is the record, not a
        # stream this process has to service.
        try:
            log = jupyter_log(port)
            ensure_private_dir(log.parent, tighten=True)
            # 0600 FROM ITS FIRST BYTE, through the door this module made
            # public for exactly this: this log is a SECRET SINK --
            # jupyter-server prints its own URL with the token in it.
            fh = open_private(log, "ab")
        except OSError as exc:
            _note(roll, f"notebook: could not open its log -- {exc}")
            return
        try:
            state["jupyter"] = subprocess.Popen(
                jupyter_argv, start_new_session=True,
                stdout=fh, stderr=subprocess.STDOUT)
            _note(roll, f"notebook: started (pid {state['jupyter'].pid}); "
                        f"it logs to {log}")
        except OSError as exc:
            _note(roll, f"notebook: could not start -- {exc}")
        finally:
            fh.close()

    def _stop_jupyter() -> None:
        """SIGTERM the shepherd; its own handler takes the group with it."""
        live = state["jupyter"]
        if live is None or live.poll() is not None:
            # SAY IT: a lost handle is otherwise invisible in the log.
            _note(roll, "notebook: nothing to stop"
                        if live is None else
                        f"notebook: already gone (pid {live.pid})")
            state["jupyter"] = None
            return
        try:
            live.terminate()
            live.wait(timeout=10)
            _note(roll, f"notebook: stopped (pid {live.pid})")
        except subprocess.TimeoutExpired:
            # The shepherd did not go.  Its GROUP does -- and since it leads
            # its own session, that is the shepherd, the manager's `run` and
            # jupyter-server.  NOT the kernels: each has its own session
            # (`jupyter_client`), and it is the SERVER dying that makes
            # Jupyter collect them.  See `jupyter.py`'s module docstring.
            try:
                os.killpg(os.getpgid(live.pid), signal.SIGKILL)
            except OSError:
                pass
            _note(roll, f"notebook: stopped (pid {live.pid}, forced)")
        except OSError as exc:
            _note(roll, f"notebook: could not stop -- {exc}")
        state["jupyter"] = None

    def _notebook_action(action: str) -> None:
        """Run one notebook action, and NEVER inside another one.

        These two handlers cannot be reduced to flags the way SIGHUP and
        SIGTERM are: the main loop spends its life blocked in the pump
        (`child.stdout.read`), so a flag would not be looked at until the
        server child exited -- and "start the notebook" would mean "start it
        the next time the app restarts".  They have to act in the signal.

        What they must not do is act inside EACH OTHER, and that is not
        hypothetical -- it happened on this machine on 2026-09-14.  A
        `jupyter restart` sent SIGUSR2 then SIGUSR1; the second arrived while
        `_stop_jupyter` was inside `live.wait(timeout=10)`, so `_start_jupyter`
        ran nested and launched a new shepherd, and then the outer stop
        finished and set `state["jupyter"] = None` -- **discarding the handle
        to the shepherd just started**.  The log showed it plainly, "started
        (pid B)" printed before "stopped (pid A)".  From then on the
        supervisor believed no notebook was running while one was, and every
        later stop returned silently at `live is None`.

        So a second action arriving mid-action is QUEUED, not nested, and the
        queue is one deep because the only thing that matters is where you
        end up: the last request wins.

        **One window this does NOT close**, stated rather than papered over
        (found in review 2026-09-15): a signal delivered between reading
        ``nb_pending`` and clearing it is lost.  No arrangement of Python
        statements closes it -- the tuple form still performs two stores --
        and the only real fix is masking signals around the swap, which is
        machinery for a one-bytecode window in software one person drives
        from one keyboard.  The nesting bug this function exists for was
        measured and reproducible; this is not.
        """
        if state["nb_busy"]:
            state["nb_pending"] = action
            return
        state["nb_busy"] = True
        try:
            while action is not None:
                if action == "start":
                    _start_jupyter()
                else:
                    _stop_jupyter()
                action = state["nb_pending"]
                state["nb_pending"] = None
        finally:
            state["nb_busy"] = False

    def _on_start_notebook(signum, frame):
        _notebook_action("start")

    def _on_stop_notebook(signum, frame):
        _notebook_action("stop")

    def _on_hup(signum, frame):
        state["hup"] = True
        if state["child"] is not None:
            state["child"].terminate()

    def _on_term(signum, frame):
        state["term"] = True
        if state["child"] is not None:
            state["child"].terminate()

    signal.signal(signal.SIGHUP, _on_hup)
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(START_NOTEBOOK, _on_start_notebook)
    signal.signal(STOP_NOTEBOOK, _on_stop_notebook)

    # The server's environment, the one both supervisors give it; the
    # notebook this supervisor starts keeps its own (`ops/deployment.md`
    # § 1.0f).
    env = server_environment(os.environ)
    crashes: List[float] = []
    restarts = 0
    code = 0
    try:
        while True:
            # A STOP OR A RESTART ASKED WHILE THE LAST ONE WAS HANDLED -- the
            # notebook's stop above can take seconds: a stop is honoured
            # before any child starts, and a restart is the child about to.
            if state["term"]:
                _note(roll, "stopped on request")
                return 0
            state["hup"] = False
            _note(roll, f"starting child: {' '.join(child_argv)}")
            child = subprocess.Popen(child_argv, env=env,
                                     stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT)
            state["child"] = child
            # the pump: the child's every byte, through the roll.  Runs in
            # THIS thread -- the daemon has nothing else to do -- and ends
            # when the child closes its output, i.e. exits.
            assert child.stdout is not None
            for chunk in iter(lambda: child.stdout.read(8192), b""):
                roll.write(chunk)
            code = child.wait()
            state["child"] = None

            if state["term"]:
                _note(roll, "stopped on request")
                return 0
            if state["hup"]:
                state["hup"] = False
                _note(roll, "restart requested -- starting a fresh server")
                # A RESTART OF THE SERVER STOPS ITS NOTEBOOK (`jupyter.md`
                # § 3.4): no notebook runs on code its server no longer runs.
                _notebook_action("stop")
            else:
                action = child_exit_action(code)
                if action == "exit":
                    _note(roll, f"child exited {code}; not a case to respawn")
                    return code
                if code < 0:
                    now = time.monotonic()
                    crashes.append(now)
                    if flapping(crashes, now):
                        _note(roll, "two crashes within 30s -- giving up "
                                    "rather than flapping")
                        return 1
                    _note(roll, f"child died by signal {-code}; "
                                f"respawning (the hung-child repair)")
                else:
                    _note(roll, "reload requested -- starting a fresh server")
                    _notebook_action("stop")
            restarts += 1
            if max_restarts is not None and restarts > max_restarts:
                return code
    finally:
        # THE NOTEBOOK GOES WITH THE DAEMON.  The death signal and the process
        # group would get it anyway (`web/jupyter.md` § 3.1, § 3.2: the
        # shepherd's PDEATHSIG fires when this process exits, and takes its
        # group), but asking politely first lets a kernel mid-cell
        # unwind rather than being killed by the kernel.
        _stop_jupyter()
        try:
            serve_pidfile(port).unlink()
        except OSError:
            pass
        roll.close()


# --------------------------------------------------------------------- #
#  the acting verbs' shared halves                                       #
# --------------------------------------------------------------------- #

def is_loopback(name: str) -> bool:
    """Whether a host name or address is this machine's own loopback --
    ``localhost``, or an address Python's own rules call loopback
    (``127.0.0.0/8``, ``::1`` however written) -- the one rule the serve
    bind guard and the notebook gate ask.  ``0.0.0.0`` is not: it accepts
    from every interface."""
    import ipaddress
    name = (name or "").strip().strip("[]")
    if name.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def url_host(host: str) -> str:
    """``host`` as a URL's or an address's host part: an IPv6 address
    bracketed, by the rule the server binds by (werkzeug's
    `select_address_family`) -- every URL `serve` prints or asks, and the
    rsync line the zip dialog offers."""
    import socket
    from werkzeug.serving import select_address_family
    return (f"[{host}]" if select_address_family(host, 0) == socket.AF_INET6
            else host)


def signal_supervisor(port: int, sig: int) -> Tuple[bool, str]:
    """Verify, then signal.  The verification IS the per-user honesty:
    the kernel would refuse a foreign pid anyway (EPERM), but *"that pid
    is not yours / not a molbuilder serve"* beats *"permission denied"*.
    """
    pid, said = _verified(serve_pidfile(port), what="molbuilder serve")
    if pid is None:
        return False, said
    os.kill(pid, sig)
    return True, f"signalled pid {pid}"
