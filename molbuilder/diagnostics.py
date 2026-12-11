"""Pre-run diagnostic: build a snapshot of what's available on this machine.

The snapshot answers three questions:

  * Which conda envs exist (by name) on this machine?
  * What does the machine config say (TLS paths, env-name overrides)?
  * Where is the ``conda`` CLI?

It does NOT pre-probe the tools an env holds -- :meth:`Capabilities.
program_of` asks the env's ``bin`` on demand; the host's PATH is never
where a routed tool runs from (`installation.md` M6).
The snapshot is therefore small, plus the singleton lifecycle.

Routing tables
--------------

The routing data lives at module scope as two small
dicts, hand-written for clarity: `builtin_recipes()` is the list of envs,
and these dicts route the subset that needs routing.  Renames go in
``molbuilder.json``;
new categories require a code change here AND a documentation change
in ``docs/ops/installation.md`` and ``docs/execution/job-contracts.md``, so
they're rare.

The split with :mod:`molbuilder.envs`: envs is *dispatch only*
(:func:`~molbuilder.envs.run_in_env`, :func:`~molbuilder.envs.run_tool`).
It imports from this module at load; this module asks it one thing, inside
:func:`local_facts`: the measurement of the manager's ``run``.

Capabilities is ``frozen=True``: attribute reassignment is rejected.
The ``runtime_config`` field is exposed as a ``dict`` and *treated as
read-only by convention* -- Python doesn't deep-freeze nested mappings
cheaply.  Don't mutate it.
"""

from __future__ import annotations

import functools
import json
import os
import sys
import shutil
import subprocess
import collections.abc as _abc
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .runtime_config import get_envs, read_config


# --------------------------------------------------------------------- #
#  Routing tables (compile-time constants)                              #
# --------------------------------------------------------------------- #
#
# Categories name the envs a tool or an extension can be ROUTED to --
# not every env there is (the host has no category, and nothing
# dispatches into the notebook env).  Naming maps go in two small dicts
# side-by-side; this is more legible at this scale than a dataclass
# abstraction over them.
#

# Category name -> default conda env name (overridable per-machine via
# the "envs" section of molbuilder.json).
DEFAULT_ENV_NAMES: Mapping[str, str] = {
    "siesta":     "molbuilder-siesta",
    "siesta-gpu": "molbuilder-siesta-gpu",
    "pyscf":      "molbuilder-pySCF",
    "mdtools":    "molbuilder-MDtools",
    # Holds the whole notebook environment: JupyterLab, its kernel and the
    # analysis stack (`recipes.py`'s `_JUPYTER`).  No tool routes to it: nothing dispatches
    # a command into this env, the notebook SERVER is launched into it by
    # `molbuilder.jupyter`, so it is absent from TOOL_TO_CATEGORY below.
    "jupyter":    "molbuilder-jupyternb",
}

# Executable name -> category.  Drives ``env_for_tool``.  A tool not
# listed here runs in no env unless its caller names one, and never from the
# host's PATH (`envs.run_tool`, `installation.md` M6).
# ``playwright`` is intentionally NOT routed: browser E2E runs under the
# host env (in-process Flask app), not a dedicated env.
TOOL_TO_CATEGORY: Mapping[str, str] = {
    "tleap":       "mdtools",
    "parmchk2":    "mdtools",
    "antechamber": "mdtools",
    "sander":      "mdtools",
    "cpptraj":     "mdtools",
}


# --------------------------------------------------------------------- #
#  Capabilities snapshot                                                #
# --------------------------------------------------------------------- #


@dataclass(frozen=True)
class Capabilities:
    """What molbuilder knows about this machine, from one probe (`detect`)
    -- a command's taken on first use, the server's at its start.

    Attributes
    ----------
    runtime_config
        Parsed ``molbuilder.json``, or ``{}`` if the file is absent.
        Read-only by convention.
    conda_binary
        Absolute path to the ``conda`` CLI, or ``None`` if not reachable.
    conda_envs
        ``{name: prefix}`` for every conda env on this machine -- the one
        reading of the registry, taken once per snapshot.  Membership is the
        common question (``name in caps.conda_envs``), and the prefix is there
        so that `install._env_prefix` does not pay the 1.2 s registry read
        again per recipe.
    """

    runtime_config: Mapping[str, Any] = field(default_factory=dict)
    conda_binary:   Optional[str]     = None
    #: WHERE conda_binary came from -- "molbuilder.json envs.manager",
    #: "PATH (mamba)" etc., or an error sentence when the RECORDED
    #: manager is unusable (then conda_binary is None and no silent
    #: fallback happened: a recorded fact that is wrong is a defect to
    #: surface, not a hint to second-guess).
    conda_binary_source: Optional[str] = None
    conda_envs:     Mapping[str, str] = field(default_factory=dict)

    # ----- env-name resolution (consults config + defaults) --------- #

    def env_for_category(self, category: str) -> Optional[str]:
        """Env name for ``category``, honouring ``molbuilder.json`` overrides.

        Lookup order: ``envs.<category>`` in the config → the
        default from :data:`DEFAULT_ENV_NAMES`.  Returns ``None`` for
        unknown categories.
        """
        overrides = get_envs(self.runtime_config)
        if category in overrides:
            return overrides[category]
        return DEFAULT_ENV_NAMES.get(category)

    def env_for_tool(self, tool: str) -> Optional[str]:
        """Env name a tool would route to, or ``None`` if unregistered.

        Note this does NOT check whether the env exists; use
        :meth:`routed_env` for the "exists too" version.
        """
        category = TOOL_TO_CATEGORY.get(tool)
        if category is None:
            return None
        return self.env_for_category(category)

    def env_available(self, env_name: str) -> bool:
        """Whether the named conda env exists on this machine."""
        return env_name in self.conda_envs

    def env_prefix(self, env_name: str) -> Optional[str]:
        """Where that env is, from the snapshot's reading -- or ``None``.

        ``None`` means *"this snapshot does not know"*, which is not the same as
        *"it does not exist"*: an env created after the snapshot was taken (an
        install, mid-process) is absent here and found by `install._env_prefix`'s
        fresh read.  `reset_capabilities()` is how a caller that just changed the
        machine says so.

        It also answers ``None`` for a snapshot whose ``conda_envs`` is a plain
        set of names.  `detect` always builds the mapping, but a test binding a
        synthetic snapshot usually cares only whether an env EXISTS, and a
        membership-only container can answer *whether* and never *where*.
        ``None`` is the honest answer there rather than an error, and the live
        resolution then runs -- which is what such a test is exercising anyway.
        """
        envs = self.conda_envs
        if not isinstance(envs, _abc.Mapping):
            return None
        value = envs.get(env_name)
        return str(value) if value else None

    def routed_env(self, tool: str) -> Optional[str]:
        """Env name the tool routes to **and** which exists, else ``None``.

        Use this when you want the "ready-to-dispatch" answer: a non-
        ``None`` return is an env name you can pass straight to
        ``conda run -n <name>``.
        """
        env = self.env_for_tool(tool)
        if env is not None and self.env_available(env):
            return env
        return None

    def program_of(self, env_name: str, program: str) -> Optional[str]:
        """Where env ``env_name`` keeps ``program`` of its own -- its
        ``bin`` -- or ``None`` where this snapshot knows no such env or the
        env holds no such file: the one place a routed tool runs from
        (`envs.run_tool`), never the host's PATH (`installation.md` M6)."""
        prefix = self.env_prefix(env_name)
        if prefix is None:
            return None
        path = os.path.join(prefix, "bin", program)
        return path if os.path.isfile(path) else None

    def tool_available(self, tool: str) -> bool:
        """Whether ``tool`` can run: its routed env is on this machine and
        holds it (:meth:`program_of`).  Backends use this in their
        ``is_available()``."""
        env = self.routed_env(tool)
        return env is not None and self.program_of(env, tool) is not None

# --------------------------------------------------------------------- #
#  Probe                                                                #
# --------------------------------------------------------------------- #


def _find_conda_binary() -> "tuple[Optional[str], Optional[str]]":
    """Locate a conda-compatible env-manager CLI -> (path, source).

    THE PROBE HALF of the one manager door.  The RECORDED half wins
    first: :func:`detect` consults ``envs.manager`` in
    ``molbuilder.json`` before calling this (ops/installation.md,
    "one manager, one door", 2026-08-21) -- and a recorded manager
    that is missing or not executable REFUSES (conda_binary None with
    the reason in ``conda_binary_source``); it never silently falls
    back to a probe, because a wrong recorded fact is a defect to
    surface.

    Probe order (each step checks ``PATH`` via ``shutil.which``):

      1. ``mamba``     -- conda-compatible CLI with a much faster
                          (libmamba/libsolv) solver.  Drop-in replacement
                          for every ``conda create / run / env list``
                          command molbuilder issues.  Preferred when
                          present because env creation is ~5-10x faster
                          on HPC clusters with slow filesystems / many
                          packages, and the lockstep with conda's
                          API means everything else (subprocess
                          dispatch via ``conda run -n <env>``) works
                          identically.
      2. ``micromamba`` -- statically-linked single-binary mamba.
                          Same CLI surface for the molbuilder use
                          case.  Often the only env manager available
                          on ASU / general HPC clusters where the user
                          doesn't have admin rights to install
                          Miniconda.
      3. ``conda``     -- the reference implementation; always works
                          if installed.  Slowest solver of the three
                          but the universal fallback.

    After PATH probes, fall back to environment variables:
      * ``$MAMBA_EXE``  (set by mamba's activation hook)
      * ``$CONDA_EXE``  (set by conda's activation hook)

    Returns the absolute path to the chosen binary, or ``None`` if
    no manager is reachable.  Callers that need to know WHICH manager
    was picked can compare ``os.path.basename(path)`` against the
    candidate names.

    IMPORTANT: ``conda run -n <env>`` and ``mamba run -n <env>`` are
    NOT interchangeable on every mamba (1.x; Sol's 2.9.0 module too).
    Such a ``run`` generates a shell stub that uses ``exec --`` which bash rejects with
    ``exec: --: invalid option`` -- every pip / extra-step / verify
    / build step would fail.  That is handled where commands are
    dispatched, not here and not by avoiding ``run``:
    ``molbuilder.envs.builds.dispatch_into_env`` uses the manager's own
    ``run`` (which activates the env, ``activate.d`` hooks included --
    measured on conda 26.7.1), MEASURES that signature if it appears, and
    then switches this process to its ``activation_wrapper``.  So this
    probe's job stops at naming the manager: whether that manager's
    ``run`` works is a question the one door answers by trying it, rather
    than one this function has to predict from a version number
    (`installation.md` M1, M4).
    """
    for candidate in ("mamba", "micromamba", "conda"):
        path = shutil.which(candidate)
        if path:
            return path, f"PATH ({candidate})"
    # The env-var fallback must check the path is EXECUTABLE, the way
    # ``shutil.which`` does above and the way install-env.sh's probe
    # does (``[[ -n "${v}" && -x "${v}" ]]``).  An unvalidated value
    # would let a stale ``MAMBA_EXE`` -- pointing at a removed or renamed
    # install -- beat a correct ``CONDA_EXE`` that the shim had just
    # exported, because MAMBA_EXE is consulted first.
    for var in ("MAMBA_EXE", "CONDA_EXE"):
        val = os.environ.get(var)
        if val and os.path.isfile(val) and os.access(val, os.X_OK):
            return val, f"${var}"
    return None, None


@functools.lru_cache(maxsize=None)
def configured_channels(conda: str) -> Tuple[str, ...]:
    """The channels the manager's own configuration lists (``<mgr> config
    --get channels``, the person's ``.condarc``), in its order; ``()`` when
    it lists none or will not say.  Read as the install script reads them --
    the quoted name on each ``--add channels`` line -- and once per process,
    so a plan and the run after it name the same channels."""
    try:
        cp = subprocess.run([conda, "config", "--get", "channels"],
                            capture_output=True, text=True, timeout=30)
    except (subprocess.SubprocessError, OSError):
        return ()
    if cp.returncode != 0:
        return ()
    return tuple(line.split("'")[1] for line in cp.stdout.splitlines()
                 if line.startswith("--add channels") and line.count("'") >= 2)


def manager_info(conda: str) -> Dict[str, Any]:
    """``<mgr> info --json`` as a dict, or ``{}`` when the manager will not say.

    THE ONE READER of that document.  An empty dict is every failure: the callers ask ``.get`` and
    read "the manager does not know".
    """
    try:
        cp = subprocess.run([conda, "info", "--json"],
                            capture_output=True, text=True, timeout=30)
    except (subprocess.SubprocessError, OSError):
        return {}
    if cp.returncode != 0:
        return {}
    try:
        info = json.loads(cp.stdout)
    except ValueError:
        return {}
    if not isinstance(info, dict):
        return {}
    # libmamba's dialect (micromamba, mamba >= 2) spells the same facts with
    # spaces: "envs directories", "base environment".  Read both, answer in
    # conda's names, so a caller never has to know which manager answered
    # (review B-L5; the libmamba names are from its docs, not measured here).
    if "envs_dirs" not in info and "envs directories" in info:
        info["envs_dirs"] = info["envs directories"]
    if "root_prefix" not in info and "base environment" in info:
        info["root_prefix"] = info["base environment"]
    return info


def conda_env_prefixes(conda: str) -> Dict[str, str]:
    """``{name: prefix}`` for every env the manager's registry lists.

    THE ONE READER of the registry.  It answers with the PREFIX, not just the
    name, because the prefix is what a command is addressed by
    (`installation.md` M2).

    **The manager names its own envs.**  ``env list --json`` carries
    ``envs_details`` -- ``{prefix: {"name": ..., "base": true/false, ...}}`` --
    so the name comes from the manager and the base installation is excluded by
    its own ``base`` flag.  That matters beyond tidiness: the base env's name is
    ``base``, and its prefix's basename (``miniconda3``, ``anaconda3``) is not a
    name at all.  Keying it by basename would invent one.

    An env created with ``--prefix`` somewhere else is listed by the registry
    and perfectly usable -- a step is addressed by prefix, not by ``-n`` -- so
    it is reported like any other.

    **A manager that reports no ``envs_details`` gets every listed prefix keyed
    by basename, with nothing excluded.**  That is deliberate and it is the
    safer of two wrong answers: a filter there would hide an env created with
    ``--prefix``, and an env the registry lists but this map does not report
    reads as FRESH to `probe_env_state` -- whereupon ``conda create -n
    <name>`` makes a SECOND env beside the real one.  An installation root listed under its
    directory's basename is, by contrast, a name nothing ever asks about.

    Asking `info --json` for ``root_prefix`` would settle the degenerate case
    outright and costs a second subprocess -- measured 1.8 s against this read's
    1.2 s, on the path of every command that takes the snapshot -- so it is
    not paid here.

    Returns ``{}`` on any failure (timeout, non-zero exit, malformed JSON):
    callers ask by membership, so "no envs" is a clean answer rather than an
    exception each of them has to handle.
    """
    try:
        cp = subprocess.run(
            [conda, "env", "list", "--json"],
            capture_output=True, text=True, timeout=10,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return {}
    if cp.returncode != 0:
        return {}
    try:
        data = json.loads(cp.stdout)
    except json.JSONDecodeError:
        return {}
    details = data.get("envs_details")
    if isinstance(details, dict) and details:
        out: Dict[str, str] = {}
        for prefix, info in details.items():
            if not isinstance(info, dict) or info.get("base"):
                continue
            # `name` when the manager has one; the basename otherwise, which is
            # the handle `envs.<category>` uses for an env it was pointed at by
            # prefix.
            name = info.get("name") or os.path.basename(str(prefix))
            if name:
                out[str(name)] = str(prefix)
        return out
    # No `envs_details`: this document does not say which prefix is an
    # installation root, so nothing is guessed at -- see the docstring for why
    # listing one is the lesser error.
    return {os.path.basename(str(p)): str(p)
            for p in data.get("envs", []) or [] if p}


def detect() -> Capabilities:
    """Run the diagnostic and return a fresh ``Capabilities`` snapshot.

    Each call reads the config and lists the conda envs again (0.76 s
    measured, 2026-09-29).  A caller that wants the process's one reading
    asks :func:`get_capabilities`; the server binds it at start with
    :func:`initialize`.
    """
    cfg = read_config()
    # THE RECORDED FACT FIRST (ops/installation.md "one manager, one
    # door"): a machine that states its manager is not re-probed, and
    # a stated manager that is unusable is a NAMED defect -- never a
    # silent fallback to whatever PATH holds today.
    from .runtime_config import get_env_manager
    recorded = get_env_manager(cfg)
    if recorded:
        if os.path.isfile(recorded) and os.access(recorded, os.X_OK):
            conda, source = recorded, "molbuilder.json envs.manager"
        else:
            conda, source = None, (
                f"molbuilder.json envs.manager = {recorded!r} is not an "
                f"executable file on this machine -- fix the recorded "
                f"path (or remove the key to fall back to the PATH "
                f"probe)")
    else:
        conda, source = _find_conda_binary()
    envs_map = conda_env_prefixes(conda) if conda else {}
    return Capabilities(
        runtime_config = cfg,
        conda_binary   = conda,
        conda_binary_source = source,
        conda_envs     = envs_map,
    )


# --------------------------------------------------------------------- #
#  Process-wide singleton (lazy)                                        #
# --------------------------------------------------------------------- #


_snapshot: Optional[Capabilities] = None


def initialize() -> Capabilities:
    """Run :func:`detect` and bind the result as the process snapshot.

    The server's start (`web/app.create_app`), so that no request pays the
    conda env listing; a CLI command takes the snapshot on first use instead
    (:func:`get_capabilities`).  Re-calling overwrites the previous snapshot.
    Returns the snapshot it bound.  Raises whatever :func:`detect` raises
    (e.g. ``RuntimeConfigError`` from a malformed ``molbuilder.json``).
    """
    global _snapshot
    _snapshot = detect()
    return _snapshot


def get_capabilities() -> Capabilities:
    """Return the bound snapshot, taking it on the first call.

    THE door every reader asks.  A command's snapshot is taken here, at its
    first use, not at start: :func:`detect` lists the conda envs (0.76 s
    measured, 2026-09-29) and most commands never ask what the machine has.
    A malformed ``molbuilder.json`` raises ``RuntimeConfigError`` here, which
    the CLI answers ``Error: ...``, exit 2 (`cli.main`).
    """
    global _snapshot
    if _snapshot is None:
        _snapshot = detect()
    return _snapshot


def set_capabilities(caps: Capabilities) -> None:
    """Bind a specific snapshot (tests, dependency injection)."""
    global _snapshot
    _snapshot = caps


def reset_capabilities() -> None:
    """Drop the snapshot; next :func:`get_capabilities` re-detects."""
    global _snapshot
    _snapshot = None


# --------------------------------------------------------------------- #
#  What travels WITH a machine's record                                  #
# --------------------------------------------------------------------- #


def probe_this_machine(env_init, *, now_iso: str, user: str,
                       overrides: Optional[dict] = None,
                       scheduler_override: Optional[str] = None,
                       commands: Optional[dict] = None):
    """THE PROBE OF THIS MACHINE -- what `jobset probe` and `envs
    init-config` both write, in one order: the node
    (`scheduler.record.resolve_environment`), the facts that travel with
    its record (:func:`local_facts`, ``env_init`` copied into it), its
    queues (`scheduler.record.probe_queues`).  Returns ``(env, notes,
    summary)``: the record, what a person reads before it is written -- the
    queues' notes, then the facts' -- and the queues' one line.  Each
    caller keeps its own policy on an activation the machine's config does
    not state.  Here, above the scheduler's record, which it reads down
    from."""
    from .scheduler.record import probe_queues, resolve_environment
    env = resolve_environment(now_iso=now_iso, overrides=overrides,
                              scheduler_override=scheduler_override,
                              commands=commands)
    env, facts_notes = local_facts(env, env_init)
    queue_notes, summary = probe_queues(env, user)
    return env, [*queue_notes, *facts_notes], summary


def local_facts(env: "Any", env_init: "Optional[Mapping[str, str]]"
                = None) -> "Tuple[Any, List[str]]":
    """Attach this machine's four portable facts to a probed record.

    Returns ``(environment, notes)`` -- the record with the facts on it, and
    the lines to show the operator: when it says nothing about how to enter
    an environment, and when it leaves out which environments exist here
    and why (`configuration.md` M-2: the four are left out when empty or not
    measured, and the probe says so -- user, 2026-10-03).

    **HOW THIS MACHINE ENTERS ITS ENVIRONMENT TRAVELS WITH THE RECORD**
    (2026-08-24).  A wrapper is generated on one machine and executed on
    another; the record is what carries the target across, and activation is as
    much a fact about the target as its core count.  Probing Sol records
    ``module load mamba`` / ``source activate``; copying that record to the
    workstation is then SUFFICIENT to generate a wrapper that runs on Sol.

    **DECLARED where molbuilder is installed, and copied** *(user,
    2026-10-02)*.  ``env_init`` is THIS machine's, from its
    own ``molbuilder.json`` -- `jobset probe` hands in
    ``runtime_config.get_env_init()``, `envs init-config` the answer it just
    asked for -- and the record carries the copy, which is what every prep
    reads (`configuration.md` § 4).  It is required to WRITE a record
    (`jobset probe --write` refuses without it); ``None`` attaches nothing,
    for a probe that only shows what it found.

    **WHICH ENVIRONMENTS EXIST HERE** travels too -- the other half of the
    pair.  ``conda env list`` enumerates without entering, so this is free from
    whatever env the probe itself runs in.  **AND WHAT THEY WERE BUILT FOR**:
    an env name is not portable, so that list means nothing without the
    instruction set it was seen on (user, 2026-08-26: *"we should know our
    compiled/installed architecture"*).  ``platform.machine()`` -- the machine
    running this, which is the machine those envs live on.

    Here rather than in ``scheduler/record.py`` because it enumerates envs, and
    this module is where "what is true of this machine" already lives.  Its
    one caller is :func:`probe_this_machine`, the probe both ``jobset probe``
    and ``envs init-config`` take.
    """
    import dataclasses as _dc
    sg_rec = {k: v for k, v in (env_init or {}).items() if v}
    why_none = None
    # THE DETECTION THAT FAILED IS AN ANSWER: what it would have measured is
    # said unknown below, never a crash on the way to saying it.
    caps = None
    try:
        caps = get_capabilities()
        envs_here = sorted(caps.conda_envs or ())
        if not envs_here:
            why_none = (f"no environment manager answers here "
                        f"({caps.conda_binary_source or 'none on PATH'})"
                        if caps.conda_binary is None else
                        f"{caps.conda_binary} lists no environments")
    except Exception as exc:  # pragma: no cover - enumeration is best-effort
        envs_here, why_none = [], f"asking this machine failed ({exc})"
    env_arch = None
    if envs_here:
        import platform as _pl
        env_arch = _pl.machine() or None
    # WHETHER THE MANAGER'S `run` ENTERS AN ENVIRONMENT HERE -- the fourth
    # fact (the user, 2026-10-18: "remember the measurement in the machine
    # record so it stops repeating"), measured the way the one door measures
    # it, on the probe's own environment (`configuration.md` § 5 M-2).
    manager_run: Dict[str, Any] = {}
    run_unknown = None
    if caps is None or not caps.conda_binary:
        # NOTHING TO MEASURE WITH: the machine could not be asked, or no
        # environment manager answers here -- the inventory's own why.
        run_unknown = why_none or "no environment manager answers here"
    else:
        from .envs.builds import measure_manager_run
        # ITS OWN ENVIRONMENT, the one this Python is: the shell's active one
        # may be another (base), the `molbuilder` command activating nothing.
        here = sys.prefix
        works = measure_manager_run(caps.conda_binary, here)
        if works is None:
            run_unknown = (f"`{caps.conda_binary} run` on {here} failed in "
                           f"some other way than the stub")
        else:
            manager_run = {"manager": caps.conda_binary, "run_works": works}
    notes: List[str] = []
    if not sg_rec.get("activation"):
        # The env command's one spelling (`envs.hints`, M3), asked here,
        # not at load: `envs` imports this module as it loads
        # (`envs/__init__` -> `recipes` -> `diagnostics`), a cycle.
        from .envs.hints import fix_cmd as _env_command
        notes.append(
            "this machine's molbuilder.json states no `env_init.activation` "
            "-- how a shell enters an environment here -- so `--write` "
            "refuses until it does: `" + _env_command("init-config")
            + "` asks for it")
    if why_none:
        # WHAT IS LEFT OUT, AND WHY (M-2): an empty inventory is unknown,
        # never none, so nothing is checked against it.
        notes.append(
            f"`conda_envs` and `env_arch` are left out of the record: "
            f"{why_none} -- so which environments exist here, and what they "
            f"were built for, is unknown, and nothing is checked against it")
    if run_unknown:
        notes.append(
            f"`manager_run` is left out of the record: {run_unknown} -- so "
            f"whether its `run` enters an environment here is unknown, and "
            f"every command measures it by trying")
    changes = {}
    if sg_rec:
        changes["env_init"] = sg_rec
    if envs_here:
        changes.update(conda_envs=envs_here, env_arch=env_arch)
    if manager_run:
        changes["manager_run"] = manager_run
    return (_dc.replace(env, **changes) if changes else env), notes


__all__ = [
    "DEFAULT_ENV_NAMES", "TOOL_TO_CATEGORY",
    "Capabilities",
    "detect", "initialize", "local_facts", "probe_this_machine",
    "get_capabilities", "set_capabilities", "reset_capabilities",
]
