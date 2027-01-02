"""The opt-in test tooling, and the ONE rule for a test that needs it
(`process/testing.md` § 4, *one rule for missing tooling*; the user,
2026-11-14: "unify the mechanism").

The tooling is the host recipe's opt-in records (`ops/env-framework.md`
§ 3.2a), all installed by one command, :data:`INSTALL`.  A test that needs a
piece of it and finds it absent skips, naming that command -- never an
error, never a reason of its own.  Three places meet the rule, and each
asks this module: the harness's `support.node_esm.node()`, the one way a test
reaches Node; its page, `support.node_esm.run_node(..., dom=)`, the one way a
test makes a page's DOM (:func:`jsdom`); and `conftest.py`'s collection hook,
for every test that asks for a fixture of the browser plugin
(:func:`browser_fixtures_asked`) -- skipped there, before any fixture of the
test is set up.

What a test needs of the MACHINE beyond the host env -- an env of its own
recipe, a visible GPU, the env manager -- follows the same rule
(`process/testing.md` § 3): :func:`unmet` is the one answer and its reason;
a scratch env the manager makes is made by one maker, :func:`scratch_env`.
The collection hook asks it, in one place and after the browser's reason,
for the needs a real run's fixture declares
(`support.real_runs.makes_a_real_run`) and those a test states of its own
body (:func:`needs`).
"""
from __future__ import annotations

import functools
import re
import sys
from pathlib import Path
from typing import Optional

import pytest

from molbuilder.diagnostics import DEFAULT_ENV_NAMES
from molbuilder.envs.hints import install_cmd, opt_in_cmd

#: The host env, as its recipe names it -- always its own name
#: (`envs.recipes.effective_name`).
HOST_ENV = "molbuilder"
#: The command that installs every piece of the test tooling -- the host
#: env's opt-in records, as `doctor` names it (`envs.hints.opt_in_cmd`).
INSTALL = opt_in_cmd(HOST_ENV)

#: The browser plugin's pytest name (`pytest-playwright`'s entry point), and
#: how a reason names it.
BROWSER_PLUGIN = "playwright"
BROWSER = "the browser plugin (pytest-playwright)"
#: How a reason names Node.
NODE = "Node (the host env's opt-in nodejs)"
#: ...and the JS test packages a page's DOM is made of.
JSDOM = "the JS test packages (jsdom, the host env's opt-in)"

#: THE ONE DOOR TO THE BROWSER LIBRARY: `expect` and a wait's own timeout,
#: imported from here by every test and helper, at the top of its file as any
#: name is.  Where the library is absent the names still import, so the file
#: is collected, and its browser tests are skipped by the one rule.
try:
    from playwright.sync_api import TimeoutError as PageTimeout
    from playwright.sync_api import expect
except ModuleNotFoundError:
    class PageTimeout(Exception):
        """Never raised: no page waits without the browser library."""

    def expect(*_asked, **_options):
        """Said only to a caller that no browser fixture skipped."""
        raise RuntimeError(missing(BROWSER))

#: EVERY FIXTURE THE BROWSER PLUGIN PROVIDES -- its public ones.  Declared
#: here because a machine without the plugin cannot ask it; checked against
#: the plugin itself where it is installed
#: (`test_missing_test_tooling.py`), so a plugin that grows one is noticed.
BROWSER_FIXTURES = frozenset({
    "browser", "browser_channel", "browser_context_args", "browser_name",
    "browser_type", "browser_type_launch_args", "connect_options", "context",
    "delete_output_dir", "device", "is_chromium", "is_firefox", "is_webkit",
    "launch_browser", "new_context", "output_path", "page", "playwright",
})


#: A need beside the envs: a visible NVIDIA GPU.
GPU = "an NVIDIA GPU"
#: ...and this machine's env manager itself.
MANAGER = "an env manager"
#: Every need a test may state: an env named as its recipe is, the GPU, the
#: env manager.
NEEDS = frozenset({HOST_ENV, *DEFAULT_ENV_NAMES.values(), GPU, MANAGER})


def known(stated) -> tuple:
    """``stated``, each one of :data:`NEEDS` -- or a ``ValueError`` naming
    the ones that are not."""
    unknown = sorted(set(stated) - NEEDS)
    if unknown:
        raise ValueError(f"not a need a test can state: {unknown}; a need is "
                         f"one of {sorted(NEEDS)}")
    return tuple(stated)


def unmet(need: str) -> Optional[str]:
    """Why ``need`` -- one of :data:`NEEDS` -- is not met on this machine:
    no GPU visible, no env manager found, or the env not in the env
    manager's list, naming the command that installs it; ``None`` when it is
    met."""
    from support.real_engine import env_available, env_manager, gpu_visible
    known([need])
    if need == GPU:
        return None if gpu_visible() else "no NVIDIA GPU is visible here"
    if need == MANAGER:
        return None if env_manager() else "no env manager is found here"
    if env_available(need):
        return None
    return f"the {need} env is not installed here: {install_cmd(need)}"


def why_unmet(stated) -> str:
    """Every unmet need's reason among ``stated``, each said once, joined --
    empty when all are met."""
    return "; ".join(dict.fromkeys(
        w for w in map(unmet, sorted(stated)) if w))


def needs(*stated: str):
    """The mark for a test, or a module, whose own body uses ``stated``: the
    collection hook skips it where one is unmet (:func:`unmet`)."""
    if not stated:
        raise TypeError("needs() names at least one need")
    return pytest.mark.needs(*known(stated))


def manager() -> str:
    """This machine's env manager, for a test whose own body uses it -- a
    test that states the need, ``needs(MANAGER)``, which the collection hook
    skips where none is found (:func:`unmet`, `process/testing.md` § 3: no
    file writes a skip of its own for the manager)."""
    from support.real_engine import env_manager
    return env_manager()


def scratch_env(prefix, *, python: bool = False) -> Path:
    """THE ONE MAKER OF A SCRATCH ENV: an env this machine's manager makes
    at ``prefix`` (:func:`manager`), offline -- holding nothing, or, with
    ``python``, a Python of its own whose ``site-packages`` is the env's (a
    venv laid into it: no real env is a test's to change).  ``prefix``,
    answered."""
    import subprocess
    made = subprocess.run(
        [manager(), "create", "-y", "-q", "--offline", "-p", str(prefix)],
        capture_output=True, text=True, timeout=180)
    assert made.returncode == 0, made.stderr
    if python:
        subprocess.run([sys.executable, "-m", "venv", "--without-pip",
                        str(prefix)], check=True, timeout=120)
    else:
        assert not (Path(prefix) / "bin" / "python").exists()
    return Path(prefix)


def missing(what: str) -> str:
    """The one reason a test that needs ``what`` skips with -- "not
    available": not installed, or a run told not to load it."""
    return f"{what} is not available in this env ({sys.prefix}): {INSTALL}"


def jsdom() -> Optional[Path]:
    """jsdom's entry, where the opt-in step installs the JS test packages
    (`envs.recipes.JS_TEST_PACKAGES_HOME`) under the prefix of the env this
    suite runs in; ``None`` when they are not installed."""
    from molbuilder.envs.recipes import JS_TEST_PACKAGES_HOME
    found = (Path(sys.prefix) / JS_TEST_PACKAGES_HOME / "node_modules"
             / "jsdom" / "lib" / "api.js")
    return found if found.exists() else None


def node() -> Optional[Path]:
    """The env's own Node -- the host recipe's opt-in ``nodejs`` -- under the
    prefix of the env this suite runs in, whatever else is first on
    ``PATH``; ``None`` when it is not installed."""
    found = Path(sys.prefix) / "bin" / "node"
    return found if found.exists() else None


@functools.cache
def _host_requires() -> frozenset:
    from molbuilder.envs.recipes import recipe_by_name
    return frozenset(re.split(r"[=<>!~ ]", spec)[0]
                     for spec in recipe_by_name(HOST_ENV).conda_set())


def host_requires(package: str) -> bool:
    """Whether the host env requires ``package`` -- a `conda` line of
    `host-env.txt`, on every install (`process/testing.md` § 3): a test is
    never skipped for one."""
    return package in _host_requires()


def needs_backend(name: str) -> None:
    """A test needs the structure builder's ``name`` backend
    (`builders/backends`): one the host env requires (``rdkit``) is never
    skipped for -- missing, the build fails with the backend's own words,
    the env broken; a tool outside the env (``threedna``, ``amber``) not
    found here skips the test, naming it."""
    from molbuilder.builders.backends import available_backends
    if available_backends().get(name) or host_requires(name):
        return
    pytest.skip(f"the {name} builder backend -- a tool outside the env -- "
                "is not installed here")


def make_absent(monkeypatch, tool: str) -> None:
    """``tool`` -- a nucleic-acid backend (`builders.backends.BACKENDS`), a
    Python package a builder imports (`chemistry.TOOLS`), or the hydrogen
    engines (``hydrogens``) -- made absent for this test: THE one way a test
    does it.  The named need: none of them can be uninstalled for a test,
    and each is in the host env's recipe or found on this machine.  Made
    absent through the entry the code asks: a package's import failing,
    every module of it (`sys.modules`), so no cached submodule answers -- a
    backend that is that package (RDKit) absent with it, its detection
    asking the same module; a backend that is a program, its own detection
    (its module's ``is_available``, which the registry asks before any
    build)."""
    from molbuilder.builders import backends
    from molbuilder.chemistry import TOOLS
    if tool not in TOOLS and tool != "hydrogens":
        monkeypatch.setattr(backends._modules()[tool], "is_available",
                            lambda: False)
        return
    roots = (("openbabel", "rdkit") if tool == "hydrogens"
             else (TOOLS[tool].module.split(".")[0],))
    for name in list(sys.modules):
        if name.split(".")[0] in roots:
            monkeypatch.setitem(sys.modules, name, None)
    for root in roots:
        monkeypatch.setitem(sys.modules, root, None)


def browser_plugin(config) -> bool:
    """Whether the browser plugin is loaded in this pytest -- what provides
    the browser fixtures, not merely the library under it."""
    return config.pluginmanager.hasplugin(BROWSER_PLUGIN)


def browser_fixtures_asked(item) -> frozenset:
    """The browser plugin's fixtures ``item`` asks for, directly or through
    another fixture -- not a name the test parametrizes itself, which is a
    value of its own (`test_frame_set_meanings` parametrizes a ``page``)."""
    own = set(getattr(getattr(item, "callspec", None), "params", {}) or {})
    return frozenset((set(getattr(item, "fixturenames", ())) - own)
                     & BROWSER_FIXTURES)
