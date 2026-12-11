"""Shared pytest fixtures for the molbuilder test suite.

Pytest auto-discovers this file and makes the fixtures it defines
available to every test module under ``tests/``.  Add a fixture here
when more than one test file needs the same setup.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
from pathlib import Path

import numpy as np
import pytest

# ===================================================================== #
#  THE SUITE NEVER REACHES THE PERSON'S MACHINE  (testing.md § 2b)      #
# ===================================================================== #
#
# Set up HERE, while this file is imported -- before any test module is
# collected, any module- or session-scoped fixture runs, or any child
# process starts -- so every one of them is inside it:
#
#   * test code loads only under pytest (`support/__init__.py`);
#   * the process lives in a sandbox of its own: its own home, config,
#     state, cache, data and runtime folders, no notify address and no
#     projects tree from the shell, and no way off this machine;
#   * one write guard refuses any write or delete outside the temp folder
#     and the checkout -- never the checkout's projects/ (further below).
#
# WHY (the 2026-11-02 audit, `docs/archive/audits/2026-11-02-test-audit/`):
# a helper run by hand outside pytest wrote this suite's machine record into
# the person's real config, breaking every real run on their machine; and
# module fixtures, collection-time checks and child processes all ran before
# or outside the per-test isolation further below.
import sys as _sys
# `support` is found beside this file's real place: a suite that links this
# conftest in (tools/testrun.py's own tests do) has no `support` of its own.
_sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import support  # noqa: E402 -- refuses to load outside a pytest run
del support

import atexit as _atexit  # noqa: E402
import ipaddress as _ipaddress  # noqa: E402
import socket as _socket  # noqa: E402
import tempfile as _tempfile  # noqa: E402

from molbuilder.config_dir import config_dir as _config_dir  # noqa: E402
from molbuilder.monitor import (NOTIFY_CHANNELS_VAR, NOTIFY_KEY_VAR,  # noqa: E402
                                NOTIFY_REPORT_VAR, NOTIFY_URL_VAR)
from molbuilder.projects import PROJECTS_ROOT_ENV  # noqa: E402

#: The person's own folders -- what the guards protect and the canaries
#: fingerprint -- recorded by the run's first process before its sandbox
#: moves the variables that name them, and handed to its workers, which start
#: inside that sandbox: asked there, they would answer with the sandbox's.
if "MOLBUILDER_SUITE_REAL_HOME" not in os.environ:
    os.environ["MOLBUILDER_SUITE_REAL_HOME"] = str(pathlib.Path.home().resolve())
    os.environ["MOLBUILDER_SUITE_REAL_CONFIG"] = str(_config_dir())
_REAL_HOME = pathlib.Path(os.environ["MOLBUILDER_SUITE_REAL_HOME"])
_REAL_CONFIG_DIR = pathlib.Path(os.environ["MOLBUILDER_SUITE_REAL_CONFIG"])
#: The repository this suite lives in.
_REPO = pathlib.Path(__file__).resolve().parent.parent

# A FIELD RECORD the person names is theirs: placed against their home before
# the sandbox moves it (`tests/field/`, testing.md § 0).
if os.environ.get("MOLBUILDER_FIELD_RECORD"):
    os.environ["MOLBUILDER_FIELD_RECORD"] = os.path.expanduser(
        os.environ["MOLBUILDER_FIELD_RECORD"])
# THE BROWSERS Playwright installed are read where they are, as the engines'
# environments are.
_BROWSERS = _REAL_HOME / ".cache" / "ms-playwright"
if "PLAYWRIGHT_BROWSERS_PATH" not in os.environ and _BROWSERS.is_dir():
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(_BROWSERS)

#: THE SANDBOX: one temp folder per test process, removed when it ends.
_SANDBOX = pathlib.Path(_tempfile.mkdtemp(prefix="molbuilder-suite-"))
_atexit.register(shutil.rmtree, _SANDBOX, True)
for _var, _sub in (("HOME", "home"), ("XDG_CONFIG_HOME", "config"),
                   ("XDG_STATE_HOME", "state"), ("XDG_CACHE_HOME", "cache"),
                   ("XDG_DATA_HOME", "data"), ("XDG_RUNTIME_DIR", "run")):
    (_SANDBOX / _sub).mkdir(mode=0o700)
    os.environ[_var] = str(_SANDBOX / _sub)
# What the shell names outranks those folders, or sends reports out:
# cleared.  ``$MOLBUILDER_PROJECTS`` outranks every step of `projects_root()`
# (testing.md § 2a): left in place, a test of the default resolved to the
# person's tree, and passed or failed by the worker count (2026-10-18).  A
# test that needs a config root or a projects tree makes its own
# (`config_root`, `isolated_projects_root`).
for _var in ("MOLBUILDER_CONFIG_DIR", PROJECTS_ROOT_ENV, NOTIFY_URL_VAR,
             NOTIFY_KEY_VAR, NOTIFY_CHANNELS_VAR, NOTIFY_REPORT_VAR):
    os.environ.pop(_var, None)
#: NOWHERE: the discard port on this machine, where nothing listens.  Every
#: HTTP(S) request through a proxy is refused at once -- a child process's
#: too (conda, pip, git and urllib honour these); this machine stays direct.
_NOWHERE = "http://127.0.0.1:9"
for _var in ("http_proxy", "https_proxy", "all_proxy"):
    os.environ[_var] = os.environ[_var.upper()] = _NOWHERE
os.environ["no_proxy"] = os.environ["NO_PROXY"] = "localhost,127.0.0.1,::1"


class ReachedOutOfTheSandbox(BaseException):
    """A test reached past the suite's sandbox: a write outside its temp
    folders and the checkout, or a connection off this machine.  A
    BaseException, so code that catches ``OSError`` or ``Exception`` cannot
    swallow it -- and the report fails the test even if something does."""


#: What reached out while a phase ran (its report fails it).
_REACHED: list = []


def _reached(said: str) -> None:
    _REACHED.append(said)
    raise ReachedOutOfTheSandbox(
        f"{said} -- a test writes only in its temp folders and the "
        f"checkout, and connects only to this machine "
        f"(docs/process/testing.md § 2b)")


def _this_machine(address) -> bool:
    """Whether a socket address is this machine's own (loopback)."""
    host = address[0] if isinstance(address, tuple) else address
    if host in ("", "localhost"):
        return True
    try:
        return _ipaddress.ip_address(str(host).split("%")[0]).is_loopback
    except ValueError:
        return False


def _only_this_machine(connect):
    def _connect(self, address):
        if (self.family in (_socket.AF_INET, _socket.AF_INET6)
                and not _this_machine(address)):
            _reached(f"connect {address!r}")
        return connect(self, address)
    return _connect


_socket.socket.connect = _only_this_machine(_socket.socket.connect)
_socket.socket.connect_ex = _only_this_machine(_socket.socket.connect_ex)

#: THE FIELD TESTS (`tests/field/`) read a record probed on a target machine
#: and run only when one is named (`docs/process/testing.md` § 0, tier 2):
#: never in the basic suite, which holds no machine's answers.
collect_ignore_glob = ([] if os.environ.get("MOLBUILDER_FIELD_RECORD")
                       else ["field/*"])

from molbuilder import diagnostics
from molbuilder.calculation import register_readers
from molbuilder.structure import Structure
from support import real_runs as _real_runs
from support.tooling import GPU

# THE READERS OF A CALCULATION'S RECORDS, registered as each surface
# registers them at start (`calculation.register_readers`): a test that asks
# the registry or the folder door directly stands where a surface stands.
register_readers()


@pytest.fixture
def config_root(tmp_path, monkeypatch) -> Path:
    """The directory this test's machine configuration lives in.

    **Ask for this instead of arranging a config by hand.**  A write into a
    file nothing opens still succeeds, and **a green suite cannot show you
    that**, which is why the arrangement belongs in one named place.

    Returns the directory.  Combine with :func:`machine_config` to write into
    it, or write ``config_root / "molbuilder.json"`` yourself when the test is
    about the file rather than its contents.
    """
    root = tmp_path / "config-root"
    root.mkdir(exist_ok=True)
    monkeypatch.setenv("MOLBUILDER_CONFIG_DIR", str(root))
    return root


@pytest.fixture
def machine_config(config_root):
    """Write the machine config where the reader will find it.

    ``machine_config({"launch": {"mode": "direct"}})`` -- returns the path,
    and may be called again to replace the file mid-test.

    It writes the WHOLE file rather than merging, because that is what the
    scope is: one file, read entire (`configuration.md` § 2.1).  A helper that
    merged would let a test believe it had cleared a section it had only
    stopped mentioning.
    """
    def _write(obj) -> Path:
        target = config_root / "molbuilder.json"
        target.write_text(json.dumps(obj))
        return target
    return _write


@pytest.fixture
def checkpoint_config(tmp_path, monkeypatch):
    """Set the checkpoint classification for one test, where it really lives.

    **S1c: the classification has one home, and it is not beside the folder
    being saved.**  The one home is this machine's molbuilder.json, and it has
    ONE location -- the config directory, with no working-directory step
    (`configuration.md` § 2.1a).  So this points ``MOLBUILDER_CONFIG_DIR`` at
    the test's own sandbox and writes the real file there: the same resolution
    path production takes, with nothing mocked (checkpointing.md § 4, S1c).

    Returns a setter, because several tests change the classification *during*
    a test -- narrowing it between a save and a restore is I2c's own scenario.
    """
    home = tmp_path / "config-home"
    home.mkdir()
    # THE SANDBOX IS THE CONFIG ROOT.  One variable answers for every door
    # (§ 2.1c); HOME and XDG move too, because a test that reads $HOME for
    # something else should still not find the developer's.
    monkeypatch.setenv("MOLBUILDER_CONFIG_DIR", str(home))
    monkeypatch.setenv("HOME", str(tmp_path / "user-home"))
    (tmp_path / "user-home").mkdir()
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)

    def _set(**section) -> Path:
        target = home / "molbuilder.json"
        target.write_text(json.dumps({"checkpoint": section}))
        return target
    return _set


def point_the_one_door_at(root, setenv) -> "Path":
    """Point ``projects_root()`` at the projects tree under *root*, made if
    it is not there, and return it. THE implementation: both fixture scopes
    below, the road's tree (`support.road.road_tree`) and the real runs'
    trees (`support.real_runs.road_at`) call this -- it
    lives here, beside the two fixtures that are its first callers, where
    `support/` already reaches this file for `write_pseudos` and
    `write_machine_record`.  A test pointing it at a real run's tree calls
    ``point_the_one_door_at(run.tree.parent, monkeypatch.setenv)`` -- the
    call that run's tree was made by; a test wanting a tree of its own
    requests :func:`isolated_projects_root` (or its module-scoped sibling)
    rather than calling this in its body.  Only a test
    whose subject is how the root is resolved sets ``PROJECTS_ROOT_ENV``
    itself: `test_projects.py` and `test_psml_anchor.py`.

    The files layer asks ``projects_root()`` at CALL time and nothing
    caches the answer, so setting the variable is all it takes -- a live
    server started before this still serves the new tree.
    """
    from molbuilder.projects import PROJECTS_ROOT_ENV, PROJECTS_ROOT_NAME
    root = root / PROJECTS_ROOT_NAME
    root.mkdir(parents=True, exist_ok=True)
    setenv(PROJECTS_ROOT_ENV, str(root))
    return root


@pytest.fixture
def in_a_folder_of_its_own(monkeypatch, tmp_path_factory):
    """A working folder of the test's own, for a test that prepares a
    calculation: run from the repo's root, the repo's own `molbuilder.json` once
    folded into every wrapper under test (B-9, 2026-08-13).  A file asks for it
    with ``pytestmark = pytest.mark.usefixtures("in_a_folder_of_its_own")``."""
    monkeypatch.chdir(tmp_path_factory.mktemp("cwd"))


@pytest.fixture(scope="module")
def isolated_projects_root_module(tmp_path_factory):
    """:func:`isolated_projects_root` for a MODULE-scoped fixture.

    Same door, same rule, one implementation -- it exists only because
    ``monkeypatch`` and ``tmp_path`` are function-scoped, so a module-scoped
    fixture (an e2e that builds one tree for a file's worth of tests) cannot
    request the sibling below.  Use the function-scoped one wherever the
    choice exists; this is not a second policy.
    """
    from _pytest.monkeypatch import MonkeyPatch
    mp = MonkeyPatch()
    try:
        yield point_the_one_door_at(tmp_path_factory.mktemp("tree"), mp.setenv)
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def app_at(isolated_projects_root_module):
    """The app serving on a live server over the module's tree
    (`support.live_server.serve`): its base URL, what a page test's requests
    go to (`_node_esm.served`).  ONE fixture for every file (`process/
    testing.md` § 2a); the projects root is read at each request, so a test
    that points the door at a tree of its own is answered from that tree."""
    from support.live_server import serve
    with serve() as base:
        yield base


def outside_the_developers_folders(setenv, delenv, tmp_path_factory) -> None:
    """THE SUITE'S RULE FOR A MODULE'S OWN SETUP, which the autouse fixture
    (`config_root_is_never_the_developers`) applies per test and so not to a
    module-scoped fixture: no read of the developer's config directory, and
    no write into their state folder -- a launch leaves its address there
    (`config_dir.jobs_dir`).  ``setenv`` / ``delenv`` are the caller's
    monkeypatch's, undone with it."""
    delenv("MOLBUILDER_CONFIG_DIR", raising=False)
    setenv("XDG_CONFIG_HOME", str(tmp_path_factory.mktemp("xdg")))
    setenv("XDG_STATE_HOME", str(tmp_path_factory.mktemp("xdg-state")))


@pytest.fixture
def isolated_projects_root(tmp_path, monkeypatch):
    """Point the ONE door at a per-test tree — **opt in, not autouse**.

    ``projects_root`` resolves from the molbuilder root, not the working
    directory, so the default a test sees is the developer's REAL tree; a
    test that builds a tree requests this fixture (or
    :func:`isolated_projects_root_module`, its module-scoped sibling) and
    builds under the root it returns.
    """
    return point_the_one_door_at(tmp_path, monkeypatch.setenv)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    """`support.road.described_and_prepared` in this test's own tree:
    ``prepared(structure, engine, ...)``."""
    from functools import partial
    from support.road import described_and_prepared
    return partial(described_and_prepared, tmp_path, monkeypatch)


@pytest.fixture
def calc_dir(tmp_path, monkeypatch):
    """A calculation as `molbuilder describe` leaves one, in this test's own
    tree (`support.road.described`): an optimization named ``probe``, its
    one stage ``coarse``."""
    from support.road import described, road_tree
    return described(road_tree(tmp_path, monkeypatch), name="probe",
                     stage_strategy="")


# --------------------------------------------------------------------- #
#  No test resolves the PRODUCT's toolchain from the host              #
# --------------------------------------------------------------------- #

#: The binaries molbuilder resolves from the environment it ENTERS, never
#: from whatever the developer's box happens to have on PATH.  A wrapper
#: activates its conda env and then takes ``siesta`` from that env's own
#: folders only -- its own failure text says so: *"is not a program of
#: '<env>'"* (`running-a-job.md` § 2.3).
_PRODUCT_TOOLCHAIN = ("siesta", "tbtrans", "mpirun", "conda", "mamba")

#: `conda activate` / `mamba activate` succeed silently -- that is all a
#: wrapper running in a bare shell needs them to do, and it is the call
#: that reached the host.  EVERYTHING ELSE IS DELEGATED to the real binary:
#: `molbuilder.diagnostics` asks `conda env list --json` which envs exist, and
#: a stub answering that with silence would make `env_available` report none
#: and turn real tests into quiet skips.
_DELEGATING = ("conda", "mamba")

#: THE ENGINES ARE A TRIPWIRE (`process/testing.md` § 0, tier 1; plan § 5y).
#: A basic test checks what molbuilder PREPARES -- init, prep, a dry-run
#: launch, the one function that writes or reads the script folder -- and
#: no engine runs in it, fake or real: a test that reads what an engine
#: wrote is an end-to-end test, made with the real engine (user,
#: 2026-10-08: "when something reads the output of \"siesta\" output that's
#: an end to end by definition").  So a basic test that reaches one of these
#: -- a run script it executed, a launch it sent, a version it asked -- is
#: failed by `the_engines_are_a_tripwire`, naming the call; the real SIESTA
#: and TBtrans installed on this machine are never reached.  An end-to-end
#: test puts its engine env's own `bin` ahead of these (`_road.live_siesta`).
_TRIPWIRE = (
    'echo "tripwire: a basic test reached the engine: $(basename "$0") $*" >&2\n'
    'if [ -n "${MB_TRIPWIRE_LOG:-}" ]; then\n'
    '    printf \'%s %s\\n\' "$(basename "$0")" "$*" >> "$MB_TRIPWIRE_LOG"\n'
    'fi\n'
    'exit 97\n'
)


def _delegating_body(real: str) -> str:
    """Swallow `activate`; hand everything else to the real binary."""
    return (
        'case "${1:-}" in\n'
        "    activate|deactivate) exit 0 ;;\n"
        "esac\n"
        f'_real="{real}"\n'
        'if [ -n "$_real" ] && [ -x "$_real" ]; then exec "$_real" "$@"; fi\n'
        "exit 0\n"
    )


@pytest.fixture(scope="session")
def _product_toolchain_stubs(tmp_path_factory) -> Path:
    """Built once per session, in three folders: ``engines/``, the
    tripwires, and ``no-scheduler/``, the scheduler's commands refusing, on
    PATH for the whole session (`_the_engines_answer_nowhere`); and
    ``managers/``, conda and mamba swallowing `activate`, on PATH per test
    (`product_toolchain_is_the_suites_own`) -- an end-to-end run made in a
    module's or the session's setup finds the real conda, whose hook its
    run script sources."""
    d = tmp_path_factory.mktemp("product-toolchain")
    (d / "engines").mkdir()
    (d / "managers").mkdir()
    # Resolved BEFORE the stub dir is on PATH, so a delegating stub cannot
    # find itself.
    real = {n: (shutil.which(n) or "") for n in _DELEGATING}
    for name in _PRODUCT_TOOLCHAIN:
        if name in _DELEGATING:
            # A GUARD MUST NOT INVENT A TOOL THE MACHINE DOES NOT HAVE: a
            # stubbed mamba on PATH is PREFERRED to conda by detection.
            # Absent stays absent: there is no host binary to reach.
            if not real[name]:
                continue
            f, body = d / "managers" / name, _delegating_body(real[name])
        else:
            f, body = d / "engines" / name, _TRIPWIRE
        f.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8")
        f.chmod(0o755)
    # THE SCHEDULER'S COMMANDS REFUSE, from the session's first moment: a
    # scheduler this suite can reach is a job it can submit -- on a login
    # node a real job in a real queue, against the rule that submission is
    # manual, one at a time -- and the shared runs are made in a module's or
    # the session's setup, before any test's own fixture.  A folder of their
    # own, so a test of a machine with no scheduler takes them off PATH
    # without the engines' tripwires.
    # EVERY COMMAND THE SCHEDULER TABLE NAMES, for every kind (`scheduler/
    # kinds.toml`: submit, query, cancel, the cluster's) -- a query or a
    # cancel on a login node reaches a real job too (F12's review, R2-14
    # #2: `squeue` and `scancel` were not stubbed) -- and the job-step
    # commands no table names.
    (d / "no-scheduler").mkdir()
    for name in _scheduler_commands():
        f = d / "no-scheduler" / name
        f.write_text("#!/bin/sh\n"
                     f'echo "the test suite must never run {name}: it would '
                     'reach a real scheduler" >&2\n'
                     "exit 97\n")
        f.chmod(0o755)
    return d


def _scheduler_commands():
    """Every command the scheduler table names, for every kind
    (`molbuilder/scheduler/kinds.toml`: submit, query, cancel, the
    cluster's), and the job-step commands no table names -- what the suite
    refuses (`process/testing.md`)."""
    from molbuilder.scheduler.kinds import kind, names
    return sorted({c for k in names() for c in kind(k).commands.values()}
                  | {"srun", "salloc"})


def _config_fingerprint():
    """Every file under the real config dir, by path and content hash."""
    import hashlib
    if not _REAL_CONFIG_DIR.is_dir():
        return {}
    out = {}
    for f in sorted(_REAL_CONFIG_DIR.rglob("*")):
        if f.is_file():
            try:
                out[str(f.relative_to(_REAL_CONFIG_DIR))] = hashlib.md5(
                    f.read_bytes()).hexdigest()
            except OSError:
                out[str(f.relative_to(_REAL_CONFIG_DIR))] = "unreadable"
    return out


def _worktree_fingerprint():
    """`git status --porcelain` for the repo, as the suite sees it.

    Cheap (one git call) and it catches the whole class: a test that writes
    into the checkout, and -- the reason this exists -- a test that reaches a
    real ``git checkout --force`` or ``git clean -fdq``.  `checkpoint.py`
    issues both, always with an explicit `cwd`, so they are contained as long
    as every test builds its checkpoint under `tmp_path`.  "As long as" is a
    claim; this measures it.
    """
    import subprocess as _sp
    try:
        cp = _sp.run(["git", "status", "--porcelain"], cwd=str(_REPO),
                     capture_output=True, text=True, timeout=60)
    except (OSError, _sp.SubprocessError):
        return None
    return cp.stdout if cp.returncode == 0 else None


@pytest.fixture(scope="session", autouse=True)
def the_suite_leaves_your_checkout_alone():
    """No test may change the working tree it is running from.

    `checkpoint.py` runs `git checkout --force --detach` and `git clean -fdq`
    against a checkpoint's own directory.  A test that pointed one at the repo
    -- or a stub that stopped applying while it did -- would discard
    uncommitted work, which is the one loss nothing else here can undo.
    """
    before = _worktree_fingerprint()
    yield
    after = _worktree_fingerprint()
    if before is not None and after is not None and before != after:
        raise AssertionError(
            "THE SUITE CHANGED THE GIT WORKING TREE.\n"
            f"  before:\n{before}\n  after:\n{after}\n"
            "A test wrote into the checkout, or reached a real `git checkout "
            "--force` / `git clean -fdq`.  Checkpoints belong under "
            "`tmp_path`.")


def _env_fingerprint():
    """What each of MOLBUILDER'S OWN conda envs contains, cheaply -- the
    envs its install framework acts on (`envs.recipes.effective_name` over
    `builtin_recipes`, a config's renames honoured), the only ones its code
    can install into or remove (the user, 2026-10-23: "our env are the only
    thing we should focus on").

    Per env: the mtime and entry count of ``conda-meta/`` (conda's own record
    of what is installed) and of ``site-packages/`` (pip's).  An install, an
    uninstall or a removal changes one of those; reading a package does not.
    No hashing -- these directories hold tens of thousands of files.

    Returns ``None`` -- **not** an empty dict -- when the registry could not be
    read at all, so the caller can tell "cannot tell" from "everything went
    away".
    """
    import molbuilder.diagnostics as _diag
    from molbuilder.envs.recipes import builtin_recipes, effective_name
    # The bound snapshot when a test has one (that is what makes this
    # checkable without a fake manager binary), a fresh probe otherwise --
    # which is the case at both ends of a session, where it matters.
    caps = _diag.get_capabilities() if _diag._snapshot else _diag.detect()
    if not caps.conda_binary:
        return None                            # no manager: cannot tell
    # `caps.conda_envs` IS the {name: prefix} map, so this reads the
    # registry once rather than twice -- the manager is slow (1.2 s per call
    # on a warm workstation) and this runs at both ends of a session.
    ours = {effective_name(r, caps) for r in builtin_recipes()}
    out = {}
    for name, prefix in dict(caps.conda_envs).items():
        if name not in ours:
            continue
        sig = []
        for sub in ("conda-meta", "lib"):
            d = pathlib.Path(prefix) / sub
            try:
                if sub == "lib":                       # .../lib/python*/site-packages
                    d = next(iter(sorted(d.glob("python*/site-packages"))), None)
                    if d is None:
                        continue
                st = d.stat()
                sig.append((sub, int(st.st_mtime), len(list(d.iterdir()))))
            except OSError:
                sig.append((sub, "unreadable"))
        out[name] = tuple(sig)
    # AN EMPTY REGISTRY IS "COULD NOT READ IT", NOT "EVERY ENV VANISHED".
    # `conda env list --json` gives a 10 s timeout ten seconds to answer and
    # returns `{}` on any failure (`diagnostics._conda_envs`), so one slow
    # read -- a cold conda on a loaded box -- makes the two ends of a session
    # disagree about EVERY name (measured 2026-09-14, on a run where nothing
    # touched an env).  A test that really removed one leaves the
    # other names in place, so distinguishing the two costs nothing.
    return out or None


@pytest.fixture(scope="session", autouse=True)
def the_suite_leaves_your_environments_alone():
    """**The same canary, for the conda envs -- and it exists because the
    construction argument failed here too.**

    On 2026-09-13 a test faked the env manager for `--clean`'s removal but not
    for what follows it: `--clean` calls `reset_capabilities()`, the
    re-detection found the REAL conda, and the install continued for real --
    force-reinstalling a package into `molbuilder-pySCF`.  Nothing noticed.
    The config directory has had a canary since the same lesson was learned
    there; the environments, which are far more expensive to rebuild, had none.

    A test must never install into, or remove, a real environment.  When this
    fires, the fix is never to relax it: it is that some test reached the real
    manager instead of a fake (a script in a temp directory, RECORDED as
    `envs.manager` so the re-detection finds it too).
    """
    before = _env_fingerprint()
    yield
    after = _env_fingerprint()
    if before is None or after is None:
        # One end could not read the registry (no manager, or the read timed
        # out).  Nothing is provable either way, and a false alarm here reads
        # as "the suite destroyed your environments" -- the most expensive
        # wrong thing this file could say.
        #
        # BUT SAY THAT IT IS OFF.  Silence here is indistinguishable from
        # "the canary ran and found nothing", and the likelier end to fail is
        # the FIRST one -- a cold conda at session start -- which disarms it
        # for the whole run.  A warning keeps "no alarm" and "no canary"
        # different things.  It also means a total wipe (every env gone, so
        # `after` is empty) is reported as unprovable rather than passing
        # quietly.
        import warnings
        warnings.warn(
            "env canary DISARMED: the conda registry could not be read at "
            + ("session start" if before is None else "session end")
            + " (no manager, or `conda env list --json` timed out).  This "
            "run proves nothing about whether an env changed.",
            stacklevel=1,
        )
        return
    if before != after:
        changed = sorted(set(before) ^ set(after)) or sorted(
            k for k in before if before.get(k) != after.get(k))
        raise AssertionError(
            "THE SUITE CHANGED A REAL CONDA ENVIRONMENT.\n"
            f"  changed: {changed}\n"
            "Some test reached the real env manager -- most likely by faking "
            "it for part of a path and not the rest, or by binding a fake on "
            "`Capabilities` where the code re-detects.  Record the fake -- a "
            "script that writes down each call -- as `envs.manager` in an "
            "isolated config dir instead, as `tests/test_envs_install.py`'s "
            "`test_clean_REFUSES_to_remove_the_env_molbuilder_IS_RUNNING_FROM` "
            "does.")


@pytest.fixture(scope="session", autouse=True)
def the_suite_leaves_your_config_alone():
    """**A canary, because isolation by construction is still a claim.**

    The fixtures below point every door at a temporary directory, and the
    reasoning for each is written where it lives.  This checks the OUTCOME:
    the developer's real config directory is fingerprinted before the session
    and again after, and a difference fails the run naming the files.

    It exists because the construction argument was already believed once and
    was wrong.  `test_choosing_a_machine_shows_what_a_prep_would_resolve`
    wrote `molbuilder.json` into the real directory for weeks -- a whole-file
    REPLACE -- while `config_root_is_never_the_developers` sat directly above
    it in this file promising that no test may.  The promise was true of the
    mechanism and false of the suite, and nothing measured the difference.

    Session-scoped, so it costs two directory walks for the whole run.
    """
    before = _config_fingerprint()
    yield
    after = _config_fingerprint()
    if before != after:
        changed = sorted(set(before) ^ set(after)) or sorted(
            k for k in before if before.get(k) != after.get(k))
        raise AssertionError(
            "THE SUITE WROTE INTO YOUR REAL CONFIG DIRECTORY.\n"
            f"  {_REAL_CONFIG_DIR}\n"
            f"  changed: {changed}\n"
            "A test is reaching past the isolation in this file -- most "
            "likely by setting HOME or XDG_CONFIG_HOME in a fixture of its "
            "own (which runs after `config_root_is_never_the_developers`) "
            "and pointing it somewhere real, or by writing an absolute path "
            "it built itself.  Ask for `config_root` instead.")


@pytest.fixture(autouse=True)
def config_root_is_never_the_developers(tmp_path_factory, monkeypatch):
    """**No test may read or write the real per-user config directory.**

    `config_dir()` resolves ``$MOLBUILDER_CONFIG_DIR`` FIRST and does not fall
    back past it (`configuration.md` § 2.1c), so pinning that one variable
    isolates every door at once: the machine config, the session key, the
    provider secret, `environment.json`, the notify tokens.

    Isolating by ``HOME`` and ``XDG_CONFIG_HOME`` alone leaves this variable inherited from the shell, and a
    developer who has set it would have the suite read their own machine's
    config.  Worse than reading: `web.auth._install_secret_key` CREATES a
    session key when none exists, so an unisolated test could write into a
    real config directory.

    **It CLEARS the override and redirects the fallback, rather than pinning
    the override itself.**  Pinning it looked simpler and was wrong: a test
    that isolates by setting ``XDG_CONFIG_HOME`` -- which many do, and which
    is where machine-scope records like `environment.json` are written -- would
    have that isolation silently outranked, because the override wins over XDG
    by design.  The suite would then be isolated from the developer and from
    the test's own arrangement at the same time.

    Clearing leaves each test's chosen mechanism working, and closes both
    leaks: the variable cannot arrive from the developer's shell, and the XDG
    fallback lands in a temporary directory rather than ``~/.config``.
    """
    monkeypatch.delenv("MOLBUILDER_CONFIG_DIR", raising=False)
    # `tmp_path_factory`, NOT `tmp_path`: a config root inside the
    # directory a test builds and then WALKS shows up in that test's own
    # listing, because the machine record is written into it.
    monkeypatch.setenv("XDG_CONFIG_HOME",
                       str(tmp_path_factory.mktemp("xdg-config")))

    # AND THE LAST FALLBACK, so forgetting is not enough to leak.
    # `config_dir()` resolves $MOLBUILDER_CONFIG_DIR, then
    # $XDG_CONFIG_HOME/molbuilder, then ~/.config/molbuilder.  Clearing the
    # first and redirecting the second leaves the THIRD pointing at the
    # developer, and a test that reached it REPLACED this developer's
    # `molbuilder.json` (2026-09-11); the value then travelled into
    # `environment.json` through `jobset probe --write` and baked a
    # nonexistent conda hook into every wrapper.
    #
    # Redirecting HOME closes the fallback so the guarantee holds by
    # construction rather than by each test's habit.  A test that sets its
    # own HOME still wins -- its fixture runs after this one -- which is the
    # same deference the XDG line above keeps.
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))   # the Windows spelling

    # AND THE RUNTIME ROOT.  `runtime_dir()` is
    # `$XDG_RUNTIME_DIR/molbuilder` when that variable is set -- which it is
    # on any desktop session -- and redirecting HOME does NOT reach it.  It
    # holds the live `serve-<port>.pid` and `jupyter-<port>.pid` of the
    # developer's own servers.
    #
    # `config_dir.ports_with_pidfile` GLOBS it -- the status surveys, the
    # "but a server IS running on ..." hints, and `jupyter.port_clash`, which
    # `serve start` calls before detaching -- and one of those then makes a
    # REAL HTTP request to every port it finds, which on this machine is the
    # developer's dev server.
    #
    # So a test could read found state and prove nothing, which is the one
    # thing `feedback_confirm_data_relevance` forbids.  Pinned here so the
    # guarantee holds by construction rather than by each test remembering
    # -- the same reasoning as the HOME line above.
    monkeypatch.setenv("XDG_RUNTIME_DIR",
                       str(tmp_path_factory.mktemp("xdg-runtime")))

    # AND THE STATE ROOT, which a set `$XDG_STATE_HOME` keeps away from the
    # HOME redirected above.  It holds the addresses of the jobs launched
    # from this machine (`config_dir.jobs_dir`): a launch under test would
    # leave one among the developer's own, and `molbuilder jobs status`
    # would read theirs.  CLEARED, so the state root is HOME's -- the one
    # above, or a test's own, which still wins.
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)


@pytest.fixture(scope="session", autouse=True)
def _the_engines_answer_nowhere(_product_toolchain_stubs, tmp_path_factory):
    """The guard, from the session's first moment: the engines' tripwires on
    PATH and the tripwire's log, in the process environment -- so a module's
    shared setup, built before any test's own fixtures, is guarded too."""
    log = tmp_path_factory.mktemp("tripwire") / "calls"
    saved = {k: os.environ.get(k) for k in ("PATH", "MB_TRIPWIRE_LOG")}
    os.environ["PATH"] = (f"{_product_toolchain_stubs / 'engines'}"
                          f"{os.pathsep}{_product_toolchain_stubs / 'no-scheduler'}"
                          f"{os.pathsep}{os.environ['PATH']}")
    os.environ["MB_TRIPWIRE_LOG"] = str(log)
    yield log
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


#: How much of the tripwire's log the tests before this one were charged.
_TRIPWIRE_READ = [0]


@pytest.fixture(autouse=True)
def product_toolchain_is_the_suites_own(_product_toolchain_stubs,
                                        _the_engines_answer_nowhere,
                                        monkeypatch):
    """**No test reaches an engine -- the host's or a stand-in.**

    The suite's `siesta`, `tbtrans` and `mpirun` are a tripwire
    (`_TRIPWIRE`): a test that reaches one -- by a run script it executed, a
    launch it sent, a version it asked, here or in a module's shared setup
    -- fails, naming the call.  Whatever reached the tripwire since the
    test before this one ended is this test's: a module's shared setup is
    built during its first test's setup.

    Why the host must never answer, found live on the dev workstation
    2026-08-25: a root-owned 2023 ``/usr/local/bin/siesta`` was on PATH; it
    does not know ``--version``, and SIESTA reads its deck from stdin, so it
    did not fail -- it waited for a deck.  Eight tests in
    ``test_runwrap_cold_restart.py`` failed as 20-second timeouts, each
    leaving a blocked process behind (28 had accumulated).

    This does NOT stand in for the test harness's own tools -- ``bash``,
    ``node``, ``git``, ``timeout``.  Those are how the tests RUN; the product
    does not resolve them from an env it activates.
    """
    stubs = _product_toolchain_stubs
    monkeypatch.setenv(
        "PATH", f"{stubs / 'engines'}{os.pathsep}{stubs / 'managers'}"
                f"{os.pathsep}{os.environ['PATH']}")
    yield
    log = _the_engines_answer_nowhere
    calls = log.read_text() if log.is_file() else ""
    new, _TRIPWIRE_READ[0] = calls[_TRIPWIRE_READ[0]:], len(calls)
    if new.strip():
        pytest.fail("a basic test reached the engine (plan § 5y: what reads "
                    "an engine's output is an end-to-end test, made with the "
                    "real engine):\n" + new, pytrace=False)


@pytest.fixture(autouse=True)
def _reset_diagnostics_singleton():
    """Every test starts AND ends with no bound Capabilities snapshot.

    Without this, a test whose code takes the snapshot -- a command's
    first ``get_capabilities()``, or the server's ``initialize()`` -- would
    leak it into whatever runs next, creating order-dependent failures.  Tests that
    want a specific snapshot inject it via
    :func:`molbuilder.diagnostics.set_capabilities`; that injection is
    cleaned up by this fixture afterwards.
    """
    diagnostics.reset_capabilities()
    yield
    diagnostics.reset_capabilities()


@pytest.fixture(scope="session")
def data_dir() -> Path:
    """Absolute path to ``tests/data/`` (PDB / XYZ fixtures live here)."""
    return Path(__file__).parent / "data"


@pytest.fixture
def water_structure() -> Structure:
    """Tiny three-atom Structure (H2O) used by several modules."""
    return Structure(
        elements=["O", "H", "H"],
        positions=np.array([
            [0.000, 0.000, 0.000],
            [0.957, 0.000, 0.000],
            [-0.240, 0.927, 0.000],
        ]),
        atom_names=["O", "H1", "H2"],
        residue_ids=[1, 1, 1],
        residue_names=["HOH", "HOH", "HOH"],
        chain_ids=["A", "A", "A"],
        title="water",
        vacuum=(12.0, 12.0, 12.0),
    )


@pytest.fixture
def deprotonated_diester() -> Structure:
    """Synthetic R-O-P(=O)(O-)-O-R' phosphate diester with no Hs on
    either non-bridging oxygen.  Heuristic charge -> -1.

    Used by the chemistry / siesta / pyscf charge-detection tests.
    """
    elements  = ["C", "O", "P", "O", "O", "O", "C"]
    positions = np.array([
        [-2.5, 0.0, 0.0],   # C5'
        [-1.4, 0.0, 0.0],   # O5' (bridge)
        [ 0.0, 0.0, 0.0],   # P
        [ 0.0, 1.5, 0.0],   # OP1 (non-bridging)
        [ 0.0, -0.8, 1.3],  # OP2 (non-bridging)
        [ 1.4, 0.0, 0.0],   # O3' (bridge)
        [ 2.5, 0.0, 0.0],   # C3'
    ])
    return Structure(
        elements=elements, positions=positions,
        atom_names=["C5'", "O5'", "P", "OP1", "OP2", "O3'", "C3'"],
        residue_ids=[1] * 7, residue_names=["DA"] * 7, chain_ids=["A"] * 7,
        vacuum=(12.0, 12.0, 12.0),
    )


@pytest.fixture
def web_client():
    """Flask test client -- Flask is a required package of the host env, so
    a test whose Flask is missing fails rather than skips.

    Passes ``config={}`` explicitly so ``create_app`` takes its sections
    (auth, admin, rate_limit) from no file at all -- the developer's own
    may have auth/TLS enabled.  Tests against the
    no-auth/no-TLS default isolate the page-render + API surface
    from per-machine config state.  Tests that need an auth-enabled
    or otherwise non-default app build their own fixture and pass
    the matching ``config`` dict.
    """
    from molbuilder.web.app import create_app
    # rate_limit.enabled=false in the default test client because
    # several test files fire 60+ requests within the rolling
    # window and would otherwise hit the total-burst threshold.
    # tests/test_rate_limit.py builds its own client with the
    # limiter enabled to exercise the module directly.
    app = create_app(config={"rate_limit": {"enabled": False}})
    return app.test_client()


# --------------------------------------------------------------------- #
#  Marker auto-application by file pattern                              #
#  Implements the marker discipline documented in                       #
#  docs/process/testing.md  Tests can override at the     #
#  function level by carrying an explicit @pytest.mark.<X>.            #
# --------------------------------------------------------------------- #

# --------------------------------------------------------------------- #
#  No test touches your projects/ tree                                   #
# --------------------------------------------------------------------- #

#: THE DEVELOPER'S REAL PROJECTS TREE -- `projects_root()`'s default, the
#: user's scientific record (`process/testing.md` § 2a; user, 2026-08-03:
#: *"Don't use a data file without confirming if it is relevant"*).  A test
#: builds the tree it needs (`isolated_projects_root`).  Its shared input
#: library, `pseudopotential/`, is an input and may be read -- never written
#: (the write guard below).
_REAL_PROJECTS = os.path.join(str(_REPO), "projects")
_REAL_PROJECTS_RESOLVED = os.path.realpath(_REAL_PROJECTS)
_INPUT_LIBRARY = ("pseudopotential",)

#: The events that read or change what a directory holds -- every road to
#: a file's contents or a directory's listing, whatever spells the path --
#: each with where its paths and its directory descriptor sit in the event's
#: arguments (the audit events table of the Python docs).  A relative path
#: with a descriptor is relative to that directory, not to the working one.
#: ``open`` carries no descriptor, so a relative path it names cannot be
#: placed and is not judged; the listing that finds a name, and every
#: change, still are.
_TOUCHES = {
    "open": ((0,), None),
    "os.listdir": ((0,), None),
    "os.scandir": ((0,), None),
    "os.mkdir": ((0,), 2),
    "os.rmdir": ((0,), 1),
    "os.remove": ((0,), 1),
    "os.rename": ((0, 1), 2),
    "os.replace": ((0, 1), 2),
    "os.link": ((0, 1), 2),
    "os.symlink": ((1,), 2),
    "os.truncate": ((0,), None),
    "os.chmod": ((0,), 2),
    "os.chown": ((0,), 3),
    "os.utime": ((0,), 3),
    "shutil.copyfile": ((0, 1), None),
    "shutil.copytree": ((0, 1), None),
    "shutil.rmtree": ((0,), 1),
    "shutil.move": ((0, 1), None),
    "glob.glob": ((0,), None),
}

#: What the running test touched, and whether one is running.
_TOUCHED: list = []
_WATCHING = [False]


class TouchedYourProjectsTree(BaseException):
    """A test reached the real projects tree.  A BaseException, so code that
    catches ``OSError`` or ``Exception`` cannot swallow it -- and the report
    fails the test even if something does."""


def _placed(arg, dir_fd, event):
    """``arg`` as an absolute path, or None when it names no place this
    guard can find: a descriptor, a relative path ``open`` was given."""
    if isinstance(arg, int) or arg is None:
        return None
    try:
        path = os.fsdecode(arg)
    except (TypeError, ValueError):
        return None
    if os.path.isabs(path):
        return os.path.normpath(path)
    if isinstance(dir_fd, int) and dir_fd >= 0:
        try:
            return os.path.normpath(os.path.join(
                os.readlink(f"/proc/self/fd/{dir_fd}"), path))
        except OSError:
            return None
    if event == "open":
        return None
    return os.path.abspath(path)


def _in_your_projects_tree(path) -> bool:
    for tree in (_REAL_PROJECTS, _REAL_PROJECTS_RESOLVED):
        if path == tree:
            return True
        if path.startswith(tree + os.sep):
            first = path[len(tree) + 1:].split(os.sep, 1)[0]
            return first not in _INPUT_LIBRARY
    return False


def _guard_your_projects_tree(event, args):
    if not _WATCHING[0] or event not in _TOUCHES:
        return
    where, fd_at = _TOUCHES[event]
    dir_fd = args[fd_at] if fd_at is not None and fd_at < len(args) else None
    for i in where:
        if i >= len(args):
            continue
        path = _placed(args[i], dir_fd, event)
        if path is not None and _in_your_projects_tree(path):
            said = f"{event} {path}"
            _TOUCHED.append(said)
            raise TouchedYourProjectsTree(
                f"a test reached your projects/ tree: {said} -- build the "
                f"tree the test needs (`isolated_projects_root`)")


_sys.addaudithook(_guard_your_projects_tree)


# --------------------------------------------------------------------- #
#  No test writes outside its temp folders and the checkout             #
# --------------------------------------------------------------------- #

#: WHERE A TEST MAY WRITE: the temp folder (the sandbox at the top of this
#: file and pytest's own folders are both in it), the checkout's caches,
#: progress logs and failure artifacts -- never its own files, its projects/
#: and input library included (a docs test once rebuilt `docs/toc.json` in
#: place, 2026-11-02) -- and devices.  Everything else -- the person's home,
#: config, state, their engines' environments, a cluster's /scratch -- is
#: refused, for the whole run: collection, module and session fixtures and
#: every test.  A child process is not watched here; it starts inside the
#: sandbox's variables instead.
_WRITABLE = (os.path.realpath(_tempfile.gettempdir()), "/dev") + tuple(
    os.path.realpath(str(_REPO / name))
    for name in (".pytest_cache", ".test-progress", "test-artifacts"))

#: The audit events that change a place, and which arguments name it (the
#: places' descriptors are `_TOUCHES`'s).  ``open`` changes one when it opens
#: to write.
_CHANGES = {
    "os.mkdir": (0,), "os.rmdir": (0,), "os.remove": (0,),
    "os.rename": (0, 1), "os.replace": (0, 1), "os.link": (1,),
    "os.symlink": (1,), "os.truncate": (0,), "os.chmod": (0,),
    "os.chown": (0,), "os.utime": (0,), "shutil.copyfile": (1,),
    "shutil.copytree": (1,), "shutil.rmtree": (0,), "shutil.move": (0, 1),
}
_OPENS_TO_WRITE = (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC
                   | os.O_APPEND)


def _changes_a_place(event, args) -> bool:
    if event == "open":
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else None
        if isinstance(mode, str):
            return any(c in mode for c in "wax+")
        return isinstance(flags, int) and bool(flags & _OPENS_TO_WRITE)
    return event in _CHANGES


#: pytest's own folder for building its cache, beside the checkout's cache
#: (`cacheprovider._make_cachedir`, a fresh checkout's first run).
_PYTEST_CACHE_BUILD = "pytest-cache-files-"


def _may_write(path: str) -> bool:
    if "__pycache__" in path.split(os.sep):
        return True     # Python's own byte-code cache, beside any module
    repo = os.path.realpath(str(_REPO))
    if path.startswith(repo + os.sep) and path[len(repo) + 1:].startswith(
            _PYTEST_CACHE_BUILD):
        return True
    return any(path == root or path.startswith(root + os.sep)
               for root in _WRITABLE)


def _guard_the_machine(event, args):
    if (event != "open" and event not in _CHANGES) \
            or not _changes_a_place(event, args):
        return
    if event == "os.mkdir" and args and isinstance(args[0], (str, bytes,
                                                         os.PathLike)) \
            and os.path.isdir(args[0]):
        return          # a folder that is there already: nothing changes
    where = (0,) if event == "open" else _CHANGES[event]
    fd_at = _TOUCHES.get(event, ((), None))[1]
    dir_fd = args[fd_at] if fd_at is not None and fd_at < len(args) else None
    for i in where:
        if i >= len(args):
            continue
        path = _placed(args[i], dir_fd, event)
        if path is None and event == "open" and isinstance(
                args[i], (str, bytes, os.PathLike)):
            # A relative name opened to write lands in the working folder.
            path = os.path.abspath(os.fsdecode(args[i]))
        if path is not None and not (_may_write(path) or _may_write(
                os.path.realpath(path))):
            _reached(f"{event} {path}")


_sys.addaudithook(_guard_the_machine)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """Watch the projects tree while a test runs -- its fixtures, module
    and session ones it starts included."""
    _TOUCHED.clear()
    _WATCHING[0] = True
    try:
        yield
    finally:
        _WATCHING[0] = False


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Stash each phase's report on the item so fixtures can tell, at
    teardown, whether the test failed.  Used by the ``capture_on_fail``
    diagnostic harness (a test flagged with @pytest.mark.capture_on_fail
    dumps browser state + console to a PERSISTENT ``test-artifacts/`` dir
    when it fails -- so a rare intermittent E2E failure is inspectable
    after the fact instead of needing a re-repro).

    And a phase that touched the real projects tree fails, even when the
    code under test swallowed the refusal."""
    outcome = yield
    rep = outcome.get_result()
    if _TOUCHED and rep.passed:
        rep.outcome = "failed"
        rep.longrepr = ("a test reached your projects/ tree:\n  "
                        + "\n  ".join(dict.fromkeys(_TOUCHED))
                        + "\nbuild the tree the test needs "
                          "(`isolated_projects_root`)")
    _TOUCHED.clear()
    # ...and one that reached past the sandbox (the top of this file).
    if _REACHED and rep.passed:
        rep.outcome = "failed"
        rep.longrepr = ("a test reached past the suite's sandbox:\n  "
                        + "\n  ".join(dict.fromkeys(_REACHED))
                        + "\nwrite under tmp_path and connect only to this "
                          "machine (docs/process/testing.md § 2b)")
    _REACHED.clear()
    setattr(item, "rep_" + rep.when, rep)


@pytest.fixture(autouse=True)
def _capture_on_fail(request):
    """Persistent failure diagnostics for ``@pytest.mark.capture_on_fail``
    tests (any file).  On failure of a flagged test, dump the browser state
    + the console to a PERSISTENT ``test-artifacts/``
    dir -- so a rare intermittent E2E is inspectable after the fact without
    a re-repro.  No-op (and no ``page`` dependency) for unflagged tests."""
    marked = request.node.get_closest_marker("capture_on_fail") is not None
    page = None
    msgs: list = []
    if marked:
        try:
            page = request.getfixturevalue("page")
            page.on("console", lambda m: msgs.append(m.text))
        except Exception:
            page = None
    yield
    if not marked:
        return
    rep = getattr(request.node, "rep_call", None)
    if not (rep and rep.failed):
        return
    import json as _json
    import datetime as _dt
    import pathlib as _pl
    art = _pl.Path(__file__).resolve().parent.parent / "test-artifacts"
    art.mkdir(exist_ok=True)
    snap = {"note": "no page for this test"}
    if page is not None:
        try:
            # ASK THE VIEWER, NOT THE WORKSPACE.  The workspace stores opaque
            # bytes and never opens them (workspace.md § 4), so it cannot
            # answer "how many atoms" at all.
            #
            # The structure lives in MolView.  The Results pages stash their
            # handle on the viewer host (``__molview_results_handle``) so the
            # inspector and the trajectory can find each other's viewer; the
            # Modify page exposes its own small read-only hook instead.  "Is
            # there unsaved work" is ``uncommitted``, a value the viewer holds
            # (molview.md § 11.2).
            snap = page.evaluate("""() => {
                let h = null;
                // The two hosts that carry a handle: the trajectory's
                // #viewer-host and the structure inspector's generated slot.
                for (const el of document.querySelectorAll(
                        "#viewer-host, .structure-viewer-slot")) {
                    if (el.__molview_results_handle) {
                        h = el.__molview_results_handle;
                        break;
                    }
                }
                const d = h && h.ok !== false ? h.data : null;
                let s = null;
                try { s = d && d.getStructure ? d.getStructure() : null; } catch (e) {}
                const t = window.__molbuilder_modify_test;
                return {
                    url: location.href,
                    viewer_found: !!d,
                    n_atoms: s ? (s.elements || []).length : null,
                    has_cell: !!(s && s.periodicity),
                    uncommitted: d ? !!d.uncommitted : null,
                    state_index: d ? d.state_index : null,
                    // The Modify tab's own hook, when this is that page.
                    modify_n_atoms: t && t.getNAtoms ? t.getNAtoms() : null,
                    modify_selected: t && t.getSelected ? t.getSelected().length : null,
                };
            }""")
        except Exception as e:  # noqa: BLE001
            snap = {"evaluate_error": str(e)}
    ts = _dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    out = art / f"fail-{request.node.name}-{ts}.log"
    out.write_text(
        "test:  " + request.node.nodeid + "\n\n"
        "PAGE STATE:\n" + _json.dumps(snap, indent=2) + "\n\n"
        "ERROR:\n" + str(rep.longrepr)[:3000] + "\n\n"
        "CONSOLE (last 300):\n" + "\n".join(msgs[-300:]) + "\n",
        encoding="utf-8")
    print(f"[capture_on_fail] diagnostic written -> {out}")


#: Fixture scopes wider than one test: a file whose tests share one is kept
#: whole, so the fixture is built once (`testing.md` § 6.1a).
_SHARED_SCOPES = ("module", "class", "package")


def _fixture_defs(item):
    """Every definition of every fixture ``item`` asks for, directly or
    through another fixture."""
    info = getattr(item, "_fixtureinfo", None)
    for defs in (getattr(info, "name2fixturedefs", None) or {}).values():
        yield from defs


def _shares_a_fixture(item) -> bool:
    """Does this test use a fixture wider than itself -- one its file's
    other tests meet too?"""
    return any(getattr(d, "scope", "function") in _SHARED_SCOPES
               for d in _fixture_defs(item))


def _needs_of_its_runs(item) -> "frozenset | None":
    """What the real runs this test asks for need of the machine -- each
    fixture declared by `support.real_runs.makes_a_real_run` that it asks
    for, directly or through another; ``None`` when it asks for none."""
    stated = [needs for d in _fixture_defs(item)
              if (needs := _real_runs.needs_of_its_run(d.func)) is not None]
    return (frozenset(n for needs in stated for n in needs) if stated
            else None)


def _worker_group(item, engine_files, whole_files) -> "str | None":
    """Which tests share a worker in a spread run (`testing.md` § 6.1a).

    Every file holding an engine test (marked at collection,
    :func:`_needs_of_its_runs`, or by hand where a test's own body starts the
    engine) shares the one engine worker, so no two computations overlap; a
    file in ``whole_files`` -- an e2e file, or one whose tests share a
    fixture wider than one test -- runs whole, in order, in one worker, its
    fixtures built once.  By FILE, because a test-level mark grouped alone
    split its file: the engine test ran on one worker and its siblings on
    another, each building the module's fixtures.  Every other test is
    ``None``, no group: its fixtures are its own, so it runs on whichever
    worker is free.
    """
    file = item.nodeid.split("::", 1)[0]
    if file in engine_files:
        return "engine"
    return file if file in whole_files else None


@pytest.hookimpl(hookwrapper=True)
def pytest_collection_modifyitems(config, items):
    """Auto-apply ``e2e`` to ``*_e2e.py`` files + ``integration`` and
    ``smoke`` to ``*_smoke*`` files, and ``engine`` to every test that asks
    for a fixture that makes a real run (`testing.md` § 6.1a, rule 2).

    This hook gives every test file its baseline marker so the doc-
    promised selectors work, without requiring per-test annotation.
    File-name pattern is a coarse pre-classifier; finer-grained
    decisions still belong on individual tests via explicit
    decorators -- ``engine`` written so only where a test's own body starts
    the engine (on the test, or on its module when every test's does);
    through a fixture that makes a real run it is set here (`testing.md`
    § 6.1a, rule 2).

    In an xdist worker it also names each test's group
    (:func:`_worker_group`).  xdist's own hook in the worker turns that
    group into a suffix on the test's id, which is what the scheduler
    groups by -- and that hook is registered after this file, so this one
    marks them before it, as the wrapper's first half: run after it, it
    would find no group, and every test would be scheduled on its own.

    Its second half, once every other hook has ordered the tests, keeps
    each file whole and in order (`testing.md` § 6.1a, rule 1).
    """
    import pytest as _pt
    from support import tooling

    # THE ONE RULE FOR MISSING TOOLING (`testing.md` § 4), for a test that
    # drives a browser: it asks for a fixture of the browser plugin
    # (pytest-playwright -- `page`, `browser`, `launch_browser`, ...), which
    # exist only when that opt-in plugin is loaded, so on a plain install such
    # a test would ERROR with "fixture 'page' not found" -- a broken suite, to
    # a reader, rather than absent tooling -- and only after its other
    # fixtures, real runs among them, were set up.  Marked here, at
    # collection, it skips before any of them.  Keyed on the fixtures, not
    # the file's name: a browser test under any name is caught, an engine
    # test that drives no browser is not skipped for one.  No file carries a
    # skip of its own.
    # A `skipif`, not a `skip`: pytest weighs every `skipif` before any
    # `skip`, and the needs skip below is a `skipif` too -- the two are
    # reported in the order they are added.
    _no_browser = (None if tooling.browser_plugin(config)
                   else _pt.mark.skipif(True, reason=tooling.missing(
                       tooling.BROWSER)))

    # RULE 2, DERIVED: a test asking for a real run runs an engine.
    needed = {item: _needs_of_its_runs(item) for item in items}
    for item in items:
        if needed[item] is not None:
            item.add_marker(_pt.mark.engine)
    in_worker = hasattr(config, "workerinput")
    engine_files = {item.nodeid.split("::", 1)[0] for item in items
                    if item.get_closest_marker("engine") is not None}
    whole_files = {item.nodeid.split("::", 1)[0] for item in items
                   if _shares_a_fixture(item)
                   or item.fspath.basename.endswith("_e2e.py")
                   or "_e2e_" in item.fspath.basename}
    for item in items:
        fn = item.fspath.basename
        if fn.endswith("_e2e.py") or "_e2e_" in fn:
            item.add_marker(_pt.mark.e2e)
        if _no_browser is not None and tooling.browser_fixtures_asked(item):
            # Added before the needs skip below, so its reason is the one a
            # run reports -- the tooling is the first thing to put right.
            item.add_marker(_no_browser)
        # WHAT IT NEEDS OF THE MACHINE (`testing.md` § 3): its runs' needs
        # and its own body's (`tooling.needs`), skipped for here, in one
        # place, before any of its fixtures -- after the browser's reason,
        # which is reported first.
        stated = set(needed[item] or ()) | {
            n for mark in item.iter_markers("needs") for n in mark.args}
        why = tooling.why_unmet(stated) if stated else ""
        if why:
            item.add_marker(_pt.mark.skipif(True, reason=why))
        if "_smoke" in fn or "_smoke_l4" in fn:
            item.add_marker(_pt.mark.integration)
            item.add_marker(_pt.mark.smoke)
        group = (_worker_group(item, engine_files, whole_files)
                 if in_worker else None)
        if group is not None:
            item.add_marker(_pt.mark.xdist_group(group))
    yield
    # A FILE RUNS WHOLE, IN ORDER (`testing.md` § 6.1a, rule 1).  pytest
    # moves the tests a session-scoped parametrized fixture holds next to
    # each other -- every browser test, by pytest-playwright's
    # `browser_name` -- across files, and a file split so has its module
    # fixtures torn down and built again: the e2e batch of 2026-10-16 ran
    # the junction's file in two pieces and made its real runs twice.  Each
    # file put back together, in the order pytest gave its tests, the files
    # in the order each first came.
    first: dict = {}
    for i, item in enumerate(items):
        first.setdefault(item.nodeid.split("::", 1)[0], i)
    items.sort(key=lambda item: first[item.nodeid.split("::", 1)[0]])


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_logreport(report):
    """A result relayed from an xdist worker gets its plain test id back.

    The group suffix a worker puts on every id (``…::test_a@tests/test_x.py``,
    above) is for the scheduler alone.  Every other reader would carry an id
    pytest cannot find: the terminal's summary, the last-failed cache that
    ``testrun.py run lf`` re-runs, and the progress file ``testrun.py
    failed`` prints.  A relayed report is the one carrying ``node``, the
    worker it came from; a worker's own report keeps the suffix, because
    xdist checks it against the test before relaying it.  ``tryfirst`` so
    every reader sees the plain id.
    """
    if getattr(report, "node", None) is None:
        return
    # xdist finds its suffix again as the last ``@`` that no ``]`` follows --
    # a parametrized id may hold an ``@`` of its own.
    head, at, group = report.nodeid.rpartition("@")
    if at and "]" not in group:
        report.nodeid = head


# --------------------------------------------------------------------- #
#  Pseudopotentials for a calculation under test                        #
# --------------------------------------------------------------------- #

def write_pseudos(dest, elements) -> None:
    """Put the ``.psml`` files a SIESTA calculation needs into *dest*.

    `prep` REFUSES by species label when a species has no
    pseudopotential in the calculation and none in the library
    (`project-layout.md` § 2.6): SIESTA opens ``<label>.psml`` in the
    directory it runs from and has no search path, so a bundle without them is
    one that cannot start, and laying out a tree for it helps nobody.  A test
    that preps therefore supplies them, exactly as a person does: PseudoDojo's
    own files (`tests/fixtures/psml/README.md`), one release's, so the
    screening in `science/pseudopotentials.md` § 1 reads what it reads on a
    person's machine.
    """
    from _road import PSML_DIR
    for el in elements:
        real = next(p for p in (PSML_DIR / f"{el}.psml",
                                PSML_DIR / "pseudodojo-v0.4" / f"{el}.psml")
                    if p.is_file())
        shutil.copy(real, Path(dest) / f"{el}.psml")


@pytest.fixture(autouse=True)
def _this_machine_has_been_probed(config_root_is_never_the_developers):
    """**The box has a machine record**, as a real one does after one
    ``jobset probe --write``.

    That is a PRECONDITION of prep rather than something prep does for
    you: a machine with no record is refused, naming the
    command, so the numbers in a run script can always be traced to a file
    somebody can look at *(user: "all environments have to be explicitly
    probed and stored. no environment json, error"; `running-a-job.md`
    § 3.1)*.

    **It asks `machine_scope_path()` where to write** rather than composing
    the path, and runs after `config_root_is_never_the_developers`, which
    decides where that is.

    Deliberately MODEST -- two sockets, eight cores each, no scheduler -- so
    nothing passes by accident on a generous fixture: a test that needs a
    cluster writes one.  A test that wants the REFUSAL deletes this file.
    """
    write_machine_record()


def write_machine_record(at=None, **over):
    """Write the machine-scope record, wherever the scope currently resolves.

    Exposed for the files that move the config root themselves -- the ones
    that test those variables, or point a child process at a directory of its
    own (``at``) -- since the move takes the scope out from under this file's
    record.  Such a file calls this at the end of its own fixture -- one line,
    and it says out loud that the machine has been probed, which is a
    precondition rather than something prep arranges.

    ``over`` replaces fields on the modest default -- ``topology=`` for a
    machine with more cores, ``scheduler=`` a SLURM block for a queue system
    (`support.machines.SLURM`).

    ``at`` names the config DIRECTORY to write into, for a test that hands a
    child process its own ``MOLBUILDER_CONFIG_DIR``: this process's
    ``machine_scope_path()`` is not that child's, and the child is the one
    that preps.
    """
    from molbuilder.scheduler import (Environment, Scheduler, Topology,
                                      machine_scope_path, write_environment)
    # HOW A SHELL ENTERS AN ENVIRONMENT HERE, as a probed record carries it
    # -- the probe's copy of `env_init` (`configuration.md` § 4): `conda
    # activate`, behind a preamble that does nothing.  A test that runs a
    # real engine passes its own -- the real conda hook.
    fields = dict(scheduler=Scheduler(kind="workstation"),   # no queue system
                  # ...and no GPU, said -- an unstated count is unknown
                  topology=Topology(sockets=2, cores_per_socket=8,
                                    gpus_per_node=0),
                  env_init={"activation": "conda activate",
                                     "preamble": "true"})
    fields.update(over)
    # THE NAME AND THE CREATOR FROM THEIR OWNERS (`configuration.md` § 3.1;
    # W54 T28) -- `at` is another process's config directory, so the file is
    # that directory joined with the record's own filename.
    from molbuilder.config_dir import ensure_private_dir
    from molbuilder.scheduler.record import FILENAME
    out = (Path(at) / FILENAME) if at else Path(machine_scope_path())
    ensure_private_dir(out.parent)
    return write_environment(Environment(**fields), out)


@pytest.fixture(autouse=True)
def _isolated_workspace_store(tmp_path, monkeypatch):
    """Every test reads and writes its OWN workspace-state store.

    The store's home is ``projects_root()/.molbuilder_workspace`` -- the
    USER's real saved workspaces.  Without this, any test that drives a
    page writes its panel state into that real store on teardown
    (pagehide -> persist), and any later test whose page mounts on an
    empty canvas RESTORES it: on 2026-08-21 the auto-detect e2e left a
    one-atom "Fe atom for auto-analyze test" panel there, and the
    build tab's "setShared must NOT auto-load" e2e failed against a
    structure it never loaded -- proven with found state, twice over
    (the tests polluted each other AND the user's own store).

    ``workspace_storage``'s own docstring names this exact patch point:
    the name is bound at import, so it is rebound on THAT module.  A
    test that wants the store elsewhere (test_workspace_storage_api)
    applies its own later patch, which wins.
    """
    try:
        from molbuilder.web.blueprints import workspace_storage as _ws
    except Exception:
        yield          # no flask in this env; nothing to isolate
        return
    monkeypatch.setattr(_ws, "projects_root",
                        lambda: tmp_path / "_workspace_store_root")
    yield


# --------------------------------------------------------------------- #
#  The real runs an end-to-end pass makes, each once (plan § 5y)         #
# --------------------------------------------------------------------- #
# Session fixtures, so every module that reads a run asks for the one made,
# each made by its maker in `support/real_runs.py` and declared to make one
# by that module's `makes_a_real_run` -- imported with this file, not when a
# test asks, because the declaration decorates these fixtures as they are
# defined; under the module's name, so the makers' short names (`water`,
# `stopped`) stay out of the fixtures' namespace.


@_real_runs.makes_a_real_run("session", "molbuilder-siesta")
def real_h2_layered(tmp_path_factory):
    return _real_runs.layered(tmp_path_factory)


@_real_runs.makes_a_real_run("session", "molbuilder-siesta")
def real_h2_one_group(tmp_path_factory):
    return _real_runs.one_group(tmp_path_factory)


@_real_runs.makes_a_real_run("session", "molbuilder-siesta")
def real_h2_stopped(tmp_path_factory):
    return _real_runs.stopped(tmp_path_factory)


@_real_runs.makes_a_real_run("session", "molbuilder-siesta",
                              "molbuilder-siesta-gpu", GPU)
def real_h2_gpu(tmp_path_factory):
    return _real_runs.gpu(tmp_path_factory)


@_real_runs.makes_a_real_run("session", "molbuilder-siesta")
def real_h2_bench(tmp_path_factory):
    return _real_runs.bench(tmp_path_factory)


@_real_runs.makes_a_real_run("session", "molbuilder-siesta")
def real_co2_vibration(tmp_path_factory):
    return _real_runs.vibration(tmp_path_factory)


@_real_runs.makes_a_real_run("session", "molbuilder-siesta")
def real_co2_held_twice(tmp_path_factory):
    return _real_runs.co2_held_twice(tmp_path_factory)



@_real_runs.makes_a_real_run("session", "molbuilder-siesta")
def real_h2_sweep(tmp_path_factory):
    return _real_runs.sweep(tmp_path_factory)


@_real_runs.makes_a_real_run("session", "molbuilder-pySCF")
def real_h2_pyscf(tmp_path_factory):
    return _real_runs.pyscf(tmp_path_factory)


@_real_runs.makes_a_real_run("session", "molbuilder-pySCF")
def real_stopped_h2_pyscf(tmp_path_factory):
    return _real_runs.pyscf(tmp_path_factory, "H2s", geom_max_steps=1,
                            on_nonconvergence="proceed")


@_real_runs.makes_a_real_run("session", "molbuilder-pySCF")
def real_open_shell_h2_pyscf(tmp_path_factory):
    return _real_runs.pyscf(tmp_path_factory, "H2u",
                            spin_treatment="unrestricted")


@_real_runs.makes_a_real_run("session", "molbuilder-pySCF")
def real_held_water_pyscf(tmp_path_factory):
    return _real_runs.held_water_pyscf(tmp_path_factory)


@_real_runs.makes_a_real_run("session", "molbuilder-pySCF")
def real_water_vibration(tmp_path_factory):
    return _real_runs.water(tmp_path_factory)


@_real_runs.makes_a_real_run("session", "molbuilder-pySCF")
def real_water_held(tmp_path_factory):
    return _real_runs.water_held(tmp_path_factory)


@_real_runs.makes_a_real_run("session", "molbuilder-pySCF")
def real_water_probed(tmp_path_factory):
    return _real_runs.water_probed(tmp_path_factory)


@_real_runs.makes_a_real_run("session", "molbuilder-pySCF")
def real_water_linear(tmp_path_factory):
    return _real_runs.water_linear(tmp_path_factory)


@_real_runs.makes_a_real_run("session", "molbuilder-siesta")
def real_bridged_chain(tmp_path_factory):
    return _real_runs.bridged_chain_relaxed(tmp_path_factory)


@_real_runs.makes_a_real_run("session", "molbuilder-siesta")
def real_uneven_chain(tmp_path_factory):
    return _real_runs.uneven_chain_relaxed(tmp_path_factory)


@_real_runs.makes_a_real_run("session", "molbuilder-siesta")
def real_charged_formate(tmp_path_factory):
    return _real_runs.charged_formate_relaxed(tmp_path_factory)
