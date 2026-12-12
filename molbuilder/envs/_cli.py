"""Click subcommands for ``molbuilder envs ...``.

Three subcommands surface the recipe registry:

  * ``molbuilder envs list``    -- short table of every recipe + status
  * ``molbuilder envs doctor``  -- same as list + verify command run
  * ``molbuilder envs install <name>`` -- execute the recipe's plan

Kept in its own module so ``cli.py`` only has to register the group;
all the rendering lives next to the recipe / doctor / install code.
"""
from __future__ import annotations

import contextlib
import shlex
import sys
import textwrap as _textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, TextIO

import click

from .. import repo_root
from ..config_dir import config_dir, user_bin_dir
from ..identity import as_typed
from ..diagnostics import DEFAULT_ENV_NAMES, get_capabilities
from ..runfiles import MACHINE_RECORD_FILE
from ..runtime_config import (ACTIVATION_FORMS, ACTIVATION_ROWS,
                               activation_form)
from .recipes import SOURCE_PATH_FILE, SOURCE_PATH_STEP, recipe_of_category
from . import checkout as _checkout
from . import builds as _builds
from . import hints as _hints
from . import doctor as _doctor
from . import initconfig
from . import install as _install
from . import validate as _validate
from .recipes import builtin_recipes, effective_name, recipe_by_name


# --------------------------------------------------------------------- #
#  Install log persistence                                               #
# --------------------------------------------------------------------- #
#
# Every ``molbuilder envs install`` run drops a full copy of its
# terminal output at ``<log dir>/install-<recipe>-<TS>.log`` -- the log
# directory is `config_dir.logs_dir()` (configuration.md § 2.1d)
# so the user can grep / diff / share install transcripts later
# without rerunning the build.  The path is reported at the start of
# the install and again at the end.


def _resolve_install_log_path(recipe_name: str) -> Path:
    """Compose the log filename for one install run."""
    ts = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in recipe_name)
    from ..config_dir import logs_dir
    return logs_dir() / f"install-{safe}-{ts}.log"


class _TeeStream:
    """Forward writes to two streams (terminal + on-disk log).

    Used to tee ``sys.stderr`` during install so every click.echo
    plus every line streamed by ``run_streaming`` lands in both the
    user's terminal and the persisted log file -- no extra plumbing
    needed in run_install / run_build_spec / the per-phase callbacks.
    """

    def __init__(self, primary: TextIO, secondary: TextIO) -> None:
        self._primary = primary
        self._secondary = secondary

    def write(self, data: str) -> int:
        # Best-effort: writes to the persisted log MUST NOT mask
        # terminal output if the disk fills / file system blips.
        n = self._primary.write(data)
        try:
            self._secondary.write(data)
        except Exception:
            pass
        return n

    def flush(self) -> None:
        self._primary.flush()
        try:
            self._secondary.flush()
        except Exception:
            pass

    def isatty(self) -> bool:
        return getattr(self._primary, "isatty", lambda: False)()

    @property
    def encoding(self) -> str:
        return getattr(self._primary, "encoding", "utf-8") or "utf-8"


@contextlib.contextmanager
def _tee_console_to(log_path: Path):
    """Context manager: tee BOTH ``sys.stdout`` and ``sys.stderr`` to
    ``log_path`` for the duration of the block.  Both streams are
    needed because click.echo defaults to stdout (recap lines, "install
    OK") while ``err=True`` calls and ``run_streaming``'s subprocess
    output go to stderr.  Best-effort -- if the log dir can't be
    created (read-only HOME, etc.) the install still runs and the
    user just doesn't get a persisted log."""
    fh = None
    orig_out = sys.stdout
    orig_err = sys.stderr
    try:
        # Through the one creator, so `logs/` is 0700 when this verb is the
        # first to make it.
        from ..config_dir import ensure_private_dir
        ensure_private_dir(log_path.parent)
        fh = open(log_path, "w", encoding="utf-8", buffering=1)
        sys.stdout = _TeeStream(orig_out, fh)
        sys.stderr = _TeeStream(orig_err, fh)
    except OSError:
        # Bail silently -- install proceeds without a persisted log.
        fh = None
    try:
        yield
    finally:
        sys.stdout = orig_out
        sys.stderr = orig_err
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass


def _require_manager(caps, *command: str) -> str:
    """THE ONE GUARD of a verb that needs the package manager: its path, or
    the verb refused in the one sentence (`hints.no_manager`) naming the
    command typed -- before a probe would call ``None``."""
    if caps.conda_binary is None:
        raise click.UsageError(_hints.no_manager(
            "`" + _fix_cmd(*command) + "`", caps.conda_binary_source))
    return caps.conda_binary


def _recipe_named(name: str):
    """The recipe called ``name``, or the refusal naming those there are."""
    recipe = recipe_by_name(name)
    if recipe is None:
        registered = ", ".join(r.name for r in builtin_recipes())
        raise click.UsageError(
            f"unknown recipe `{name}`.  Registered: {registered}"
        )
    return recipe


@click.group("envs",
             context_settings={"help_option_names": ["-h", "--help"]})
def envs_group() -> None:
    """Inspect and install the conda envs molbuilder dispatches into.
    """


# --------------------------------------------------------------------- #
#  list                                                                  #
# --------------------------------------------------------------------- #


@envs_group.command("list", short_help="show every recipe + whether the env exists")
def cmd_list() -> None:
    """One-line-per-recipe summary; ``doctor`` is the verbose form."""
    caps = get_capabilities()
    reports = _doctor.report_all(caps, run_verify=False)
    if not reports:
        click.echo("(no recipes registered)")
        return
    width = max(len(r.effective_name) for r in reports)
    for rep in reports:
        marker = "OK " if rep.present else "-- "
        # An opt-in env that is absent is NOT a gap, and the row must not
        # read like one beside four that are.
        tag = "  [opt-in]" if rep.recipe.opt_in else ""
        click.echo(
            f"{marker} {rep.effective_name:<{width}}  "
            f"{rep.recipe.description}{tag}"
        )


# --------------------------------------------------------------------- #
#  doctor                                                                #
# --------------------------------------------------------------------- #


#: The remedy speller lives in `hints.py` (floor 1) so that `recipes.py` can
#: reach it: a recipe may not depend on the CLI (A7).  Bound here because every
#: hint in this file reads it, directly or through the remedies it spells
#: (`install_cmd`, `opt_in_cmd`).
_fix_cmd = _hints.fix_cmd


def _render_doctor(reports: Iterable[_doctor.EnvReport]) -> int:
    """Print the doctor report.  Returns a process exit code:
    0 when every present env verified ok (or is verify-skipped),
    1 when any verify failed.

    Missing envs are NOT a failure -- ``doctor`` is informational;
    it's the user's call whether to install them.  ``install`` is
    what acts.
    """
    reports = list(reports)
    if not reports:
        click.echo("(no recipes registered)")
        return 0

    any_failed = False
    for rep in reports:
        click.echo("")
        click.echo(f"==  {rep.effective_name}  ==")
        click.echo(f"    {rep.recipe.description}")
        if rep.effective_name != rep.recipe.name:
            click.echo(
                f"    (default name `{rep.recipe.name}` overridden "
                f"via molbuilder.json)"
            )
        if not rep.present:
            # MISSING is a gap for the default stack and the ordinary state
            # for an opt-in env.  Saying which is the difference between a
            # report that reads as four things to fix and one that reads as
            # four things that are fine and two you have not asked for.
            if rep.recipe.opt_in:
                click.echo(f"    state:   not installed ({rep.recipe.opt_in})")
            else:
                click.echo("    state:   MISSING")
            click.echo("    next:    "
                       + _hints.install_again_cmd(rep.recipe))
            continue
        click.echo("    state:   present")
        if rep.verify_ok is None:
            click.echo("    verify:  skipped")
        elif rep.verify_ok:
            click.echo("    verify:  OK")
        else:
            any_failed = True
            click.echo("    verify:  FAILED")
            if rep.verify_output.strip():
                indented = "\n".join(
                    "        " + ln
                    for ln in rep.verify_output.strip().splitlines()[:8]
                )
                click.echo(indented)
            # A BACKEND WITH POST-INSTALL STEPS can fail its check with every
            # package there -- a step its recipe gained after the env was
            # built (`env-framework.md` § 4.4) -- and `install` runs them
            # again, removing nothing; `repair` installs packages only.
            again = (rep.recipe.category is not None
                     and bool(rep.recipe.extra_set()))
            click.echo("    next:    "
                       + (_hints.install_cmd(rep.recipe.name) if again
                          else _fix_cmd("repair", rep.recipe.name)))
            if rep.recipe.category is None:
                # THE HOST ENV'S CHECK ALSO IMPORTS MOLBUILDER, found by the
                # path file naming this checkout (`ops/deployment.md` § 0),
                # which `repair` -- packages only, no extra steps -- never
                # writes: a moved checkout is answered by `bootstrap`.
                click.echo("    then:    "
                           + _hints.install_again_cmd(rep.recipe)
                           + "   # points this env at this checkout again")
            if (_install.runs_from_prefix(rep.prefix)
                    or rep.recipe.category is None):
                # `installation.md` M5: a printed remedy may not destroy
                # working state.  THE HOST ENV ANYWHERE: the install script
                # runs its verbs from it, so its `--clean` is refused there
                # too.  `--clean` on THIS env removes the prefix
                # this interpreter is running from, and `--yes` means no
                # prompt stands between the copy-paste and a machine with no
                # molbuilder at all.  The rebuild is still NAMED -- the rule
                # this report exists for is that a detected problem carries
                # its exact command (user, 2026-08-20) -- but as the
                # three-step that works: from outside the env.
                click.echo("             (molbuilder runs FROM this env, so "
                           "--clean is not offered for it.")
                click.echo("              To rebuild it, from a shell where "
                           "it is not active:")
                click.echo("                " + _install.remove_env_cmd(
                    rep.manager, rep.effective_name))
                click.echo("                " + _hints.install_again_cmd(rep.recipe)
                           + ")")
            else:
                click.echo("             (if "
                           + ("that does not fix it" if again
                              else "repair finds nothing to fix")
                           + ", rebuild from the recipe: "
                           + _hints.rebuild_cmd(rep.recipe.name) + ")")
        # Package audit (real check, not just verify smoke test).
        # Required-missing -> FAILED + exits 1; optional-missing
        # (e.g. GPU-only cupy + gpu4pyscf) -> info-only, env still
        # usable for the non-optional code paths.
        if rep.package_audit is not None and rep.package_audit.checked:
            pa = rep.package_audit
            n_total = pa.n_conda_declared + pa.n_pip_declared
            required_issues = [i for i in pa.issues if not i.optional]
            # OPT-IN ABSENCE IS ITS OWN ROW, because its remedy is its own.
            # Folded in with `optional` it would be offered
            # `repair --include-optional`, which cannot install it: repair
            # acts on what the recipe says a default run installs, and this is
            # exactly what a default run leaves out.
            opt_in_issues = [i for i in pa.issues if i.kind.endswith("-opt-in")]
            optional_issues = [i for i in pa.issues
                               if i.optional and i not in opt_in_issues]
            n_required = len(required_issues)
            n_optional = len(optional_issues)
            # Opt-in packages are DECLARED but not part of a default run, so
            # they are neither "ok" nor a gap -- taken out of the denominator
            # rather than counted against it.
            n_total -= len(opt_in_issues)
            n_ok = n_total - n_required - n_optional
            if n_required == 0 and n_optional == 0:
                click.echo(
                    f"    audit:   OK ({n_ok}/{n_total} declared "
                    f"packages present + version-matched)"
                )
            elif n_required == 0:
                # Only optional packages missing: env is usable; the
                # specific features those packages gate (GPU,
                # peptide builder, etc.) will be non-functional.
                click.echo(
                    f"    audit:   OK ({n_ok}/{n_total} ok; "
                    f"{n_optional} optional unavailable -- gated "
                    f"features will be disabled)"
                )
                for issue in optional_issues[:15]:
                    click.echo(
                        f"        [{issue.kind}] {issue.spec}  "
                        f"(installed: {issue.found})"
                    )
                    if issue.reason:
                        click.echo(f"          why: {issue.reason}")
                click.echo("    enable:  "
                           + _hints.repair_cmd(rep.recipe.name)
                           + "   (installs these; the gated features "
                             "turn on)")
            else:
                any_failed = True
                click.echo(
                    f"    audit:   FAILED ({n_ok}/{n_total} ok; "
                    f"{n_required} REQUIRED missing"
                    + (f", {n_optional} optional unavailable"
                       if n_optional else "")
                    + ")"
                )
                for issue in required_issues[:15]:
                    click.echo(
                        f"        [{issue.kind}] {issue.spec}  "
                        f"(installed: {issue.found})"
                    )
                    if issue.reason:
                        click.echo(f"          why: {issue.reason}")
                if optional_issues:
                    click.echo(
                        f"        ({n_optional} additional optional "
                        f"unavailable -- not counted as failure)"
                    )
                if n_required > 15:
                    click.echo(
                        f"        ... and {n_required - 15} more required"
                    )
                _version_kinds = ("conda-version", "conda-build")
                _has_missing = any(i.kind not in _version_kinds
                                   for i in required_issues)
                _has_version = any(i.kind in _version_kinds
                                   for i in required_issues)
                # A PIN A REPAIR CANNOT HONOUR.  For a source-build recipe the
                # conda packages are the TOOLCHAIN the binaries were compiled
                # against, so `conda install <pkg>=<pin>` rewrites the metadata
                # and recompiles nothing -- the audit goes green over binaries
                # that are exactly as wrong as before.  Measured 2026-09-17 on
                # `molbuilder-siesta-gpu`: the recipe pins
                # `sysroot_linux-64=2.17`, the env has 2.34, and `objdump -T`
                # on the built `siesta` demands `GLIBC_2.34` -- so the offered
                # `repair --include-version-fix` would have declared healthy an
                # env whose binaries still cannot start on any node below 2.34.
                # Only a rebuild moves a compiled artifact to a new toolchain.
                _rebuild_needed = (rep.recipe.build_spec is not None
                                   and _has_version)
                if _rebuild_needed:
                    if _has_missing:
                        click.echo("    next:    "
                                   + _fix_cmd("repair", rep.recipe.name)
                                   + "   (the MISSING packages only)")
                    click.echo("    then:    "
                               + _hints.rebuild_cmd(rep.recipe.name))
                    click.echo("             (the version mismatch above is a "
                               "BUILD input, and this env's binaries are")
                    click.echo("              already compiled against the old "
                               "one -- `repair --include-version-fix`")
                    click.echo("              would change the package and "
                               "recompile nothing, turning the audit")
                    click.echo("              green over binaries that did not "
                               "move.  --clean rebuilds them.)")
                # NO `continue` HERE: an `else` says the same thing and cannot
                # swallow whatever is appended below it.
                else:
                    # Bare `repair` installs the MISSING packages and skips
                    # version/build mismatches by design -- so the command
                    # offered must actually fix what was just listed.
                    _flags = (("--include-version-fix",) if _has_version
                              else ())
                    # NEITHER VERB ALONE FINISHES A RECIPE WITH POST-INSTALL
                    # STEPS, so for one that has them doctor prints both.
                    #
                    # `repair` installs what the audit reported and does NOT
                    # re-run `extra_steps`; `install` does run them, and it also
                    # installs a missing conda package (the declared set is its
                    # own step).
                    # What `install` will not do is move a package that is
                    # PRESENT at the wrong version, which is why a pin
                    # mismatch is answered with `--include-version-fix` above.
                    click.echo("    next:    "
                               + _fix_cmd("repair", rep.recipe.name, *_flags))
                    # THE DEFAULT SET, not every declared step: `_HOST`'s
                    # opt-in ones -- the chromium download, the JS test
                    # packages -- are no work a default install re-runs; its
                    # one default step, the path file, `bootstrap` writes
                    # again (`install_again_cmd`).
                    if rep.recipe.extra_set():
                        click.echo("    then:    "
                                   + _hints.install_again_cmd(rep.recipe))
                        click.echo("             (repair installs the packages; "
                                   "this recipe also has post-install steps, "
                                   "which only the line above re-runs)")

                    if _has_version and not _has_missing:
                        click.echo("             (only version/build pins "
                                   "differ; --include-version-fix is what "
                                   "makes repair rebuild those)")
            # OUTSIDE THE AUDIT CHAIN: an `if` BETWEEN the chain's first `if`
            # and its `elif` would re-parent the `elif`/`else` onto itself and
            # make the FAILED branch unreachable for a recipe with opt-in
            # packages.
            #
            # It reports PACKAGES.  The audit walks declared packages, so the
            # opt-in extra steps (the chromium download, the JS test
            # packages) are not among them -- the count says "package(s)" for
            # that reason, and `add:` installs the whole opt-in set including
            # the steps.
            if opt_in_issues:
                click.echo(
                    f"    opt-in:  {len(opt_in_issues)} package(s) not "
                    f"installed (by design -- a default run leaves these "
                    f"out)")
                for issue in opt_in_issues[:6]:
                    click.echo(f"        {issue.spec}"
                               + (f"  -- {issue.reason}" if issue.reason
                                  else ""))
                click.echo("    add:     " + _hints.opt_in_cmd(rep.recipe.name))
        # WHAT CHANGED SINCE MOLBUILDER KEPT ITS RECORD (`env-framework.md`
        # § 6.1): information -- the audit above says whether it is usable.
        if rep.prefix is not None:
            click.echo("    built:   "
                       + _built_with_words(_doctor.built_with_changes(
                           Path(rep.prefix))))

    click.echo("")
    if any_failed:
        click.echo("doctor: one or more envs failed verify or package "
                   "audit -- each carries its `next:` fix command above.",
                   err=True)
        return 1
    return 0


@dataclass(frozen=True)
class _RepairSorted:
    """An audit's findings sorted by what a repair does with each: install
    (conda's, pip's) or leave by its flags (optional, version or build,
    opt-in)."""
    conda: list
    pip: list
    skipped_optional: list
    skipped_version: list
    skipped_opt_in: list


def _repair_sorted(audit, *, include_optional: bool,
                   include_version_fix: bool) -> _RepairSorted:
    """What a repair with these flags installs of ``audit``'s findings
    (`env-framework.md` § 7)."""
    to_install_conda: list = []
    # ONE list of pip issues: the RECORD decides each package's flags, so
    # there is nothing to sort.
    to_install_pip: list = []
    skipped_optional: list = []
    skipped_version: list = []
    skipped_opt_in: list = []
    # BOTH buckets hold ISSUES, not a spec string for one kind and an issue
    # for the other.  The audit names the record on conda issues too, so
    # both halves can map back to it -- which is the rule § 5 states without
    # an exception.
    for issue in audit.issues:
        is_conda = issue.kind.startswith("conda-")
        bucket = to_install_conda if is_conda else to_install_pip
        # OPT-IN IS NOT REPAIR'S TO INSTALL, and it is tested FIRST because
        # the audit gives an opt-in absence `optional=True` (it must not fail
        # the health check), which would otherwise route it into the install
        # bucket under `--include-optional`.  Two reasons it must not:
        #
        #   * the package was never asked for.  `--include-optional` means
        #     "retry the ones the recipe attempted and could not get", not
        #     "install the ones a default run deliberately leaves out";
        #   * repair runs NO `extra_steps`, so installing `playwright` here
        #     would leave the browser undownloaded -- and the next `doctor`
        #     would see no opt-in issue, print `audit: OK`, and say nothing
        #     about the half-built state.  `install --with-dev-tools` runs
        #     the step.
        if issue.kind.endswith("-opt-in"):
            skipped_opt_in.append(issue)
            continue
        if issue.optional:
            (bucket if include_optional else skipped_optional).append(issue)
            continue
        # NO `-optional` SUFFIX TO STRIP: the branch above takes every
        # optional issue, so `kind` is undecorated by the time it is read.
        if issue.kind in ("conda-version", "conda-build"):
            (bucket if include_version_fix else skipped_version).append(issue)
            continue
        if issue.kind in ("conda-missing", "pip-missing", "pip-source"):
            bucket.append(issue)
    return _RepairSorted(to_install_conda, to_install_pip, skipped_optional,
                         skipped_version, skipped_opt_in)


@dataclass(frozen=True)
class _Repaired:
    """What a repair did to one env: the packages installed and failed, the
    issues still standing that its flags asked it to fix, and the ones it
    left by its flags."""
    successes: list
    failures: list
    remaining: list
    skipped_optional: list
    skipped_version: list


def _steps_where_the_check_fails(recipe, effective: str,
                                 caps) -> Optional[str]:
    """AN ENV THAT IS THERE, CHECKED, its recipe's post-install steps run
    where the check fails, then checked again (`env-framework.md` § 4.4; the
    user, 2026-12-11): a recipe gains a post-install step after an env was
    built from it -- the notebook env's WebPDF page -- and `repair` delivers
    packages only (§ 7).  The check is `doctor`'s (:func:`doctor._run_verify`),
    the steps `install`'s (:func:`install.extra_steps_for`, dispatched by
    :func:`install.run_step`); a healthy env is only read.  ``None`` when the
    env passes its check, at once or after its steps; else why it is not
    done -- a step that failed, said as its own, every step still run (one
    needing no network goes on when a download fails), or its check failing
    after them."""
    prefix = (caps.env_prefix(effective)
              or _install._env_prefix(effective, caps.conda_binary))
    ok, _said = _doctor._run_verify(effective, recipe, caps.conda_binary,
                                    prefix=prefix)
    if ok is None or ok:
        return None
    click.echo(f"[bootstrap]   {effective}: its check fails -- running its "
               f"post-install steps", err=True)
    steps = _install.extra_steps_for(recipe, caps.conda_binary, effective)
    failed = []
    for n, step in enumerate(steps, 1):
        done = _install.run_step(step, prefix=prefix, sink=sys.stderr)
        if not done.outcome.is_success:
            failed.append(n)
            click.echo(f"[bootstrap]   post-install step {n} of "
                       f"{len(steps)}: FAILED (rc={done.returncode})",
                       err=True)
            reason = _install.unlaunched_reason(done)
            if reason:
                click.echo(f"[bootstrap]     {reason}", err=True)
    if failed:
        return (f"its post-install step "
                f"{', '.join(str(n) for n in failed)} of {len(steps)} "
                f"failed")
    ok, said = _doctor._run_verify(effective, recipe, caps.conda_binary,
                                   prefix=prefix)
    if ok:
        return None
    click.echo(f"[bootstrap]   {effective}: its check still fails:",
               err=True)
    for line in said.strip().splitlines()[:8]:
        click.echo("        " + line, err=True)
    return "its check fails after its post-install steps"


def _repair_missing(recipe, effective: str, caps, *,
                    include_optional: bool = False,
                    include_version_fix: bool = False
                    ) -> "Optional[_Repaired]":
    """THE ONE REPAIR of an env that exists (`env-framework.md` § 7): the
    audit doctor runs, each issue mapped back to its record and installed by
    the installer's own steps; ``None`` when the env's prefix cannot be
    resolved, said.  `repair` asks it, and so does a plain `bootstrap` of an
    env that is already there (§ 4.4) -- nothing installed or fetched where
    the audit finds nothing missing."""
    prefix_str = _install._env_prefix(effective, caps.conda_binary)
    if prefix_str is None:
        click.echo(
            f"could not resolve env prefix for `{effective}`.  Run "
            f"`{caps.conda_binary} env list` to check.",
            err=True,
        )
        return None
    prefix = Path(prefix_str)
    click.echo(f"[repair] {effective}", err=True)
    click.echo(f"[repair]   env prefix: {prefix}", err=True)
    click.echo(f"[repair]   package manager: {caps.conda_binary}  "
               f"(from {caps.conda_binary_source})", err=True)
    audit = _doctor.audit_packages(prefix, recipe)
    sorted_ = _repair_sorted(audit, include_optional=include_optional,
                             include_version_fix=include_version_fix)
    to_install_conda, to_install_pip = sorted_.conda, sorted_.pip
    skipped_optional, skipped_version = (sorted_.skipped_optional,
                                         sorted_.skipped_version)
    skipped_opt_in = sorted_.skipped_opt_in
    if skipped_opt_in:
        click.echo(
            f"[repair]   {len(skipped_opt_in)} opt-in package(s) not "
            f"installed and not repairable here "
            f"({' '.join(i.name or i.spec for i in skipped_opt_in)}).  "
            f"They are added, with their post-install steps, by:", err=True)
        click.echo("    " + _hints.opt_in_cmd(recipe.name), err=True)
    if not to_install_conda and not to_install_pip:
        if skipped_optional or skipped_version:
            click.echo(
                f"[repair]   nothing to fix among REQUIRED packages.  "
                f"{len(skipped_optional)} optional skipped (pass "
                f"--include-optional to retry), "
                f"{len(skipped_version)} version/build mismatches skipped "
                f"(pass --include-version-fix to address).",
                err=True,
            )
        else:
            click.echo("[repair]   audit clean -- nothing to do.", err=True)
        return _Repaired([], [], [], skipped_optional, skipped_version)
    failures: list = []
    successes: list = []
    conda_by_name = {
        _doctor._parse_conda_spec(p.spec)[0]: p
        for p in recipe.conda_packages
        if _doctor._parse_conda_spec(p.spec) is not None
    }
    if to_install_conda:
        names = [i.name for i in to_install_conda]
        click.echo(
            f"[repair]   {len(to_install_conda)} conda package(s) "
            f"to install: {' '.join(names)}", err=True,
        )
        # THE SAME RUNNER AND THE SAME PATH BACK TO THE RECORD as pip.
        # What stays different is the GRANULARITY: every conda command is a
        # whole solve, so repair batches these into one `conda install`
        # rather than N.  The operator accepted that second solve by
        # running `repair`; `install` itself never pays it (there, the set
        # without the optional specs is the declared alternative -- see
        # `conda_packages_step_for`).
        for issue in to_install_conda:
            pkg = conda_by_name.get(issue.name or "")
            if pkg is not None and pkg.reason:
                click.echo(f"[repair]     {issue.name}: {pkg.reason}",
                           err=True)
        step = _install.conda_step_for(
            [i.spec for i in to_install_conda], recipe,
            caps.conda_binary, effective)
        done = _install.run_step(step, prefix=prefix_str, sink=sys.stderr,
                                 timeout=1800)
        rc = done.returncode
        if done.outcome.is_success:
            successes.extend(names)
            click.echo("[repair]   conda install: OK", err=True)
        else:
            failures.extend(names)
            click.echo(f"[repair]   conda install: FAILED (rc={rc})", err=True)
            reason = _install.unlaunched_reason(done)
            if reason:
                click.echo(f"[repair]     {reason}", err=True)
            if rc in (137, -9):
                # SIGKILL mid-solve: the classic login-node memory cap
                # (seen on ASU Sol 2026-08-21 -- mamba's "Resolving
                # Environment" stage is the hungry part).  Say the fix,
                # not just the number (ops/installation.md's rule: a
                # defect line carries its remedy).
                click.echo(
                    "[repair]   rc=137 means the process was KILLED, "
                    "usually by a login node's memory cap during the "
                    "dependency solve.  Re-run this exact command inside "
                    "a short interactive allocation, e.g. on Sol:\n"
                    "[repair]     salloc -p htc -q public -t 00:30:00 "
                    "-c 4 --mem=16G\n"
                    "[repair]   then, in that shell, the same "
                    f"`{_fix_cmd('repair', recipe.name)}` again, with the "
                    "flags you gave it.",
                    err=True)
    # PIP REPAIR GOES THROUGH THE INSTALLER'S OWN DOOR: each package is
    # turned into a step by `pip_step_for` and run by `run_step`, so force
    # flags, optionality and fallbacks are read off ONE record by ONE
    # runner.
    #
    # The audit reports issues; the RECORD says how to fix them, so the
    # issue is mapped back to its package by name rather than carrying a
    # flattened copy of the instruction.
    by_name = {p.name: p for p in recipe.pip_packages}
    if to_install_pip:
        wanted = list(to_install_pip)
        click.echo(
            f"[repair]   {len(wanted)} pip package(s) to install: "
            f"{' '.join(i.name or i.spec for i in wanted)}", err=True)
        for issue in wanted:
            pkg = by_name.get(issue.name or "")
            if pkg is None:
                click.echo(f"[repair]   {issue.spec}: no record in the "
                           f"recipe; skipping", err=True)
                continue
            if pkg.reason:
                click.echo(f"[repair]     why: {pkg.reason}", err=True)
            step = _install.pip_step_for(pkg, caps.conda_binary, effective)
            done = _install.run_step(step, prefix=prefix_str,
                                     sink=sys.stderr, timeout=1800)
            if done.outcome.is_success:
                successes.append(pkg.name)
                note = ("" if done.outcome is _install.Outcome.OK
                        else " (via the declared alternative)")
                click.echo(f"[repair]   {pkg.name}: OK{note}", err=True)
            else:
                failures.append(pkg.name)
                click.echo(f"[repair]   {pkg.name}: FAILED "
                           f"(rc={done.returncode})", err=True)
                reason = _install.unlaunched_reason(done)
                if reason:
                    click.echo(f"[repair]     {reason}", err=True)

    # WHAT THIS REPAIR LEFT IN THE ENV, kept in it (`env-framework.md` § 6.1).
    if successes:
        _doctor.write_built_with(prefix)
    # Re-audit so the user sees the new state.
    click.echo("[repair]   re-running audit...", err=True)
    audit2 = _doctor.audit_packages(prefix, recipe)
    # A kind the FLAGS opted in stays in `remaining`, so a repair that was
    # asked to fix a pin and failed cannot exit 0.
    # OPT-IN NEVER COUNTS AGAINST THE EXIT CODE.  repair did not install it
    # and cannot; leaving it in `remaining` would make every repair of the
    # host env exit 1 for a package the operator never asked for.
    _excluded = {i.kind for i in audit2.issues if i.kind.endswith("-opt-in")}
    if not include_optional:
        _excluded |= {i.kind for i in audit2.issues
                      if i.optional}
    if not include_version_fix:
        _excluded |= {"conda-version", "conda-build"}
    remaining = [i for i in audit2.issues if i.kind not in _excluded]
    return _Repaired(successes, failures, remaining, skipped_optional,
                     skipped_version)


def _built_with_words(changes) -> str:
    """An env's record against the env, in words (`env-framework.md` § 6.1)."""
    if changes is None:
        return ("no record of what it was built with; the next `bootstrap` "
                "keeps one")
    parts = [f"{len(names)} {word} ({', '.join(names[:6])}"
             + (", ..." if len(names) > 6 else "") + ")"
             for word, names in (("added", changes.added),
                                 ("removed", changes.removed),
                                 ("changed", changes.changed)) if names]
    if not parts:
        return f"as when molbuilder kept its record ({changes.when})"
    return (f"since molbuilder kept its record ({changes.when}): "
            + "; ".join(parts))


def _render_machine(caps) -> None:
    """Which checkout each part of this machine runs, and the `molbuilder`
    command (`env-framework.md` § 6.2): information, never a failure.  A
    line to type is said once, and only for a checkout that is still there."""
    host = effective_name(recipe_of_category(None), caps)
    prefix = caps.env_prefix(host)
    found = _checkout.checkouts(prefix)
    nexts: list = []

    def _next(line: str) -> None:
        if line not in nexts:
            nexts.append(line)
            click.echo(f"    next:     {line}")

    click.echo("")
    click.echo("==  this machine  ==")
    if len(found.distinct) == 1:
        click.echo(f"    checkout: {found.distinct[0]}  ("
                   + ", ".join(what for what, _ in found.named) + ")")
        for what, where in found.named:
            if where is None:
                click.echo(f"              {what}: not recorded")
    else:
        click.echo("    checkout: NOT ONE --")
        width = max(len(what) for what, _ in found.named)
        for what, where in found.named:
            gone = (where is not None
                    and not _hints.install_script_of(where).is_file())
            click.echo(f"        {what:<{width}}  {where or 'none'}"
                       + ("  (no checkout there now)" if gone else ""))
        if len(found.pointed) > 1:
            for where in found.pointed:
                if _hints.install_script_of(where).is_file():
                    _next(f"{_fix_cmd('bootstrap', '--yes', checkout=where)}"
                          f"   # points this machine at {where}")
    for port in found.servers_elsewhere:
        _next(f"{as_typed('serve', 'restart', '--port', port)}"
              f"   # a server runs the checkout it loaded at its start")
    command = _checkout.command_file()
    bootstrap_here = (f"{_fix_cmd('bootstrap', '--yes')}   # points this "
                      f"machine at {repo_root()}")
    if not found.command_file_there:
        click.echo(f"    command:  none at {command}")
        _next(bootstrap_here)
    elif not found.has_command:
        click.echo(f"    command:  {command} is not molbuilder's command")
        _next(bootstrap_here)
    elif (prefix is not None and _checkout.command_python()
          != _checkout.host_python(prefix)):
        click.echo(f"    command:  {command} calls "
                   f"{_checkout.command_python()}, not this host env's Python")
        _next(bootstrap_here)
    else:
        click.echo(f"    command:  {command}, calling this host env's Python")
    if not _checkout.folder_on_path():
        click.echo(f"    PATH:     {_checkout.path_advice()}:")
        click.echo(f"                  {_checkout.PATH_LINE}")


@envs_group.command("repair",
                    short_help="install missing packages flagged by audit")
@click.argument("name")
@click.option("--include-optional", is_flag=True,
              help="also retry installing optional packages (e.g. GPU "
                   "wheels for molbuilder-pySCF).  Default: skip.")
@click.option("--include-version-fix", is_flag=True,
              help="also attempt to install specs whose version / build "
                   "doesn't match the recipe pin.  Default: skip "
                   "(destructive; may rebuild many dependent packages).")
def cmd_repair(name: str, include_optional: bool,
               include_version_fix: bool) -> None:
    """Install missing packages reported by ``doctor``'s audit.

    Designed for non-interactive use on remote HPC nodes: no prompts,
    streams per-package progress to stderr, returns exit code 0 iff
    all REQUIRED missing packages got installed.

    What it does:
      * Runs the same audit doctor uses on the named recipe's env.
      * Maps each issue back to its RECORD in the recipe and runs the step
        the installer would -- `pip_step_for` per pip package (so force
        flags, sources and declared alternatives all apply), and one
        batched `conda_step_for` for conda, because each conda command is
        a whole solve.  It does not build command lines of its own; a
        second copy of an instruction can only drift from the first.
      * Skips ``*-optional`` issues unless ``--include-optional``.
      * Skips ``conda-version`` / ``conda-build`` issues unless
        ``--include-version-fix`` (those rebuilds can take a long time
        on slow HPC filesystems, so they're opt-in).

    What it does NOT do:
      * Recreate the env (use ``install <recipe> --clean`` for that).
      * Run the recipe's verify_argv (use ``doctor`` for that).
      * Touch packages not declared in the recipe.

    Re-running is safe: if everything is already installed, repair
    exits 0 with "nothing to do".
    """
    caps = get_capabilities()
    recipe = _recipe_named(name)
    _require_manager(caps, "repair", recipe.name)
    effective = effective_name(recipe, caps)
    if not caps.env_available(effective):
        click.echo(
            f"env `{effective}` does not exist.  Install it first:",
            err=True,
        )
        click.echo(
            "    " + _hints.install_again_cmd(recipe),
            err=True,
        )
        sys.exit(2)
    repaired = _repair_missing(recipe, effective, caps,
                               include_optional=include_optional,
                               include_version_fix=include_version_fix)
    if repaired is None:
        sys.exit(2)
    successes, failures, remaining = (repaired.successes, repaired.failures,
                                      repaired.remaining)
    skipped_optional, skipped_version = (repaired.skipped_optional,
                                         repaired.skipped_version)
    if not successes and not failures and not remaining:
        sys.exit(0)
    if remaining:
        for issue in remaining[:10]:
            click.echo(
                f"[repair]   still missing: {issue.spec} ({issue.kind})",
                err=True,
            )
    click.echo("", err=True)
    click.echo(
        f"[repair] summary: {len(successes)} installed, "
        f"{len(failures)} failed, "
        f"{len(skipped_optional)} optional skipped, "
        f"{len(skipped_version)} version-fix skipped.",
        err=True,
    )
    sys.exit(0 if not remaining else 1)


@envs_group.command("clean",
                    short_help="delete build-only directories from a "
                               "source-build env (frees disk; keeps "
                               "installed binaries)")
@click.argument("name")
@click.option("--yes", "-y", "auto_yes", is_flag=True,
              help="skip the confirmation prompt (use in batch / cron).")
@click.option("--dry-run", is_flag=True,
              help="show what would be deleted + sizes; delete nothing.")
@click.option("--keep-src", is_flag=True,
              help="keep ``src/`` (source clones).  Useful if you plan "
                   "to run ``install --rebuild=<component>`` later -- "
                   "rebuilding without sources triggers a fresh re-clone.")
def cmd_clean(name: str, auto_yes: bool, dry_run: bool,
              keep_src: bool) -> None:
    """Delete build-only directories from a source-build env's
    artifact root, freeing disk space on $HOME-mounted conda envs.

    Source-build envs (``molbuilder-siesta-gpu`` today) accumulate
    cmake build trees, source clones, ccache, and pip caches under
    ``$CONDA_PREFIX/opt/<artifact_subdir>/``.  The build phase needs
    them; at runtime they are dead weight (typically 3-5 GB combined).
    This command identifies + removes the build-only set, leaving the
    installed binaries (``elpa/``, ``siesta/``), sentinels and logs
    intact.

    Safe to re-run: skipped dirs that don't exist anymore are a no-op.
    Safe to interrupt: each dir is independent; partial deletion leaves
    the rest untouched.

    To do a fresh install with the same env, use
    ``install <recipe> --clean`` instead -- that wipes the whole env.
    To rebuild a single component without losing the conda env, use
    ``install <recipe> --rebuild=<component>``.
    """
    import shutil as _shutil
    caps = get_capabilities()
    recipe = _recipe_named(name)
    if recipe.build_spec is None:
        raise click.UsageError(
            f"recipe `{recipe.name}` is conda-only (no build_spec); "
            f"there are no build directories to clean.  ``clean`` is "
            f"meaningful only for source-build envs like "
            f"`molbuilder-siesta-gpu`."
        )
    _require_manager(caps, "clean", recipe.name)
    effective = effective_name(recipe, caps)
    if not caps.env_available(effective):
        click.echo(
            f"env `{effective}` does not exist -- nothing to clean.",
            err=True,
        )
        return
    prefix_str = _install._env_prefix(effective, caps.conda_binary)
    if prefix_str is None:
        click.echo(
            f"could not resolve env prefix for `{effective}`.  Run "
            f"`{caps.conda_binary} env list` to check.",
            err=True,
        )
        sys.exit(2)
    from .builds import resolve_paths
    paths = resolve_paths(recipe.build_spec, prefix_str)

    # Build-only set: present in build phase, dead weight at runtime.
    # Order matters only for the report; deletion is independent.
    candidates: list = [
        ("build/", paths.build,
         "cmake build trees + object files (usually the biggest)"),
        ("src/", paths.src,
         "source clones (re-cloned by --rebuild=<component>)"),
        (".ccache/", paths.root / ".ccache",
         "compiler cache (speeds up rebuilds; safe to drop)"),
        (".cache/", paths.root / ".cache",
         "pip + XDG cache (re-downloaded on next install)"),
        (".tmp/", paths.root / ".tmp",
         "cmake / openmpi tmp (always safe to drop)"),
    ]
    if keep_src:
        candidates = [c for c in candidates if c[0] != "src/"]

    # Anything in this list, do NOT touch.  Listed for the user-facing
    # report so they understand what survives.
    kept = [
        ("logs/", paths.logs, "install logs (useful for debugging)"),
        (".sentinels/", paths.sentinels,
         "resume markers (small; a phase with one is skipped)"),
    ]
    # Per-component install dirs (elpa/, siesta/) -- the load-bearing
    # artifacts the activate hook publishes on PATH + LD_LIBRARY_PATH.
    for comp in recipe.build_spec.components:
        kept.append((
            f"{comp.name}/",
            paths.component_install(comp.name),
            "INSTALLED binary -- runtime needs this",
        ))

    _du = _builds.tree_bytes

    # A SIZE IN THE ONE SPELLING (`units.size_words`).
    from ..units import size_words

    click.echo(f"[clean] {effective}", err=True)
    click.echo(f"[clean]   artifact root: {paths.root}", err=True)
    if not paths.root.exists():
        click.echo(
            "[clean] artifact root does not exist -- nothing to clean.",
            err=True,
        )
        return
    click.echo("", err=True)
    click.echo("Build-only directories (CANDIDATES FOR DELETION):", err=True)
    total_bytes = 0
    present: list = []
    for label, path, desc in candidates:
        size = _du(path)
        total_bytes += size
        marker = "  " if path.exists() else "--"
        size_s = size_words(size) if path.exists() else "absent"
        click.echo(
            f"  {marker} {label:<26} {size_s:>12}   {desc}",
            err=True,
        )
        if path.exists():
            present.append((label, path))
    click.echo("", err=True)
    click.echo(
        f"  TOTAL reclaimable: {size_words(total_bytes)} "
        f"({len(present)} dirs present)",
        err=True,
    )
    click.echo("", err=True)
    click.echo("Will NOT touch (load-bearing or small):", err=True)
    for label, path, desc in kept:
        size = _du(path) if path.exists() else 0
        size_s = size_words(size) if path.exists() else "absent"
        click.echo(
            f"     {label:<26} {size_s:>12}   {desc}",
            err=True,
        )

    if dry_run:
        click.echo("", err=True)
        click.echo("[clean] --dry-run: no files deleted.", err=True)
        return
    if not present:
        click.echo("", err=True)
        click.echo("[clean] nothing to delete (build dirs already absent).",
                   err=True)
        return
    if not auto_yes:
        click.echo("", err=True)
        if not click.confirm(
            f"Delete {len(present)} build-only "
            f"director{'y' if len(present) == 1 else 'ies'} "
            f"({size_words(total_bytes)})?",
            default=False, err=True,
        ):
            click.echo("[clean] aborted by user.", err=True)
            sys.exit(2)

    click.echo("", err=True)
    failed: list = []
    for label, path in present:
        click.echo(f"[clean] rm -rf {path}", err=True)
        try:
            _shutil.rmtree(path)
        except OSError as exc:
            failed.append((label, exc))
            click.echo(f"[clean]   FAILED: {exc}", err=True)
    click.echo("", err=True)
    if failed:
        click.echo(
            f"[clean] {len(present) - len(failed)}/{len(present)} ok, "
            f"{len(failed)} failed.  Re-run with sudo or check perms.",
            err=True,
        )
        sys.exit(1)
    click.echo(
        f"[clean] freed ~{size_words(total_bytes)} "
        f"({len(present)} dirs removed).",
        err=True,
    )
    click.echo(
        f"[clean] runtime binaries intact: the env's own siesta still "
        f"answers `--version` after ``conda activate {effective}``.",
        err=True,
    )


@envs_group.command("doctor",
                    short_help="report installed / missing / verified envs")
@click.option("--no-verify", is_flag=True,
              help="skip the per-env verify command (faster).")
def cmd_doctor(no_verify: bool) -> None:
    """Per-recipe report: name, present/missing, verify outcome.

    A missing env is reported but does not fail the command -- its `next:`
    line names the command that adds it.  A present env that
    fails its verify command exits with code 1 so the doctor command
    is usable in CI / startup health checks.
    """
    caps = get_capabilities()
    # WHICH manager, and WHY -- the one door's answer, first line of
    # every doctor run ("the script did not follow the correct
    # pathway" must never again be a silent condition; ASU Sol,
    # 2026-08-21).  A recorded-but-unusable manager is a defect line
    # with its remedy, and the run stops here rather than reporting
    # env states probed through nothing.
    # WHERE THE TREE IS.  Printed whether or not a manager was found: a
    # person reading a doctor report is locating their installation, and the
    # tree is half of it (user, 2026-09-12).
    from ..projects import projects_root_with_source
    click.echo(f"[doctor] {projects_root_with_source().describe()}")
    if caps.conda_binary:
        click.echo(f"[doctor] package manager: {caps.conda_binary}  "
                   f"(from {caps.conda_binary_source})", err=True)
    else:
        click.echo("[doctor] package manager: NONE -- " + _hints.no_manager(
            "`" + _fix_cmd("doctor") + "`", caps.conda_binary_source),
            err=True)
        sys.exit(1)
    # WHAT ARRIVED LOOSE.  `doctor` is where a permissions audit belongs --
    # this is the surface a person is already looking at when
    # they ask "is my installation right".  Seeding seeds; this polices, by
    # reporting: the fix is one `chmod` and the line carries it
    # (`configuration.md` § 2.1a's reasoning -- a warning, never a refusal).
    from ..placement import findings as _placement_findings
    loose = _placement_findings()
    if loose:
        click.echo("")
        click.echo(f"[doctor] {len(loose)} path(s) in the configured tree "
                   f"are looser than they should be:")
        for line in loose:
            for i, part in enumerate(line.splitlines()):
                click.echo(("  - " if i == 0 else "    ") + part.strip())

    reports = _doctor.report_all(caps, run_verify=not no_verify)
    exit_code = _render_doctor(reports)
    _render_machine(caps)
    sys.exit(exit_code)


# --------------------------------------------------------------------- #
#  validate                                                              #
# --------------------------------------------------------------------- #


def _render_validation(report: "_validate.ValidationReport",
                       *, show_output_on_fail: bool) -> int:
    """Print the table + return the process exit code (0 / 1)."""
    if not report.probes:
        click.echo(
            f"`{report.recipe_name}` has no validator defined yet.  "
            f"(Today only molbuilder-siesta-gpu is wired.)",
            err=True,
        )
        return 0
    click.echo(f"Validating {report.recipe_name}:")
    longest = max(len(p.name) for p in report.probes)
    for probe in report.probes:
        # `probe.tag` -- the same word the live line printed while this ran.
        # NOTE over FAIL for an advisory probe: MPS being absent does not make
        # the env unusable, and printing FAIL beside a verdict that ignores it
        # is two statements about one fact.
        click.echo(f"  [{probe.tag}] {probe.name.ljust(longest)}  "
                   f"{probe.detail}")
        if not probe.passed and show_output_on_fail and probe.output:
            for line in probe.output.splitlines()[-20:]:
                click.echo(f"        {line}")
    # COUNTED THE WAY THE VERDICT COUNTS (E7): `all_passed` ignores an
    # advisory that did not pass, so the count does too.
    required = [p for p in report.probes if not p.advisory]
    n_pass = sum(1 for p in required if p.passed)
    n_total = len(required)
    advisories = [p for p in report.probes if p.advisory and not p.passed]
    if report.all_passed:
        note = (f" ({len(advisories)} advisory: "
                f"{', '.join(p.name for p in advisories)})"
                if advisories else "")
        click.echo(f"all {n_total} required checks passed{note}")
        return 0
    click.echo(f"{n_pass}/{n_total} required checks passed -- env not "
               f"production-ready{(' (' + str(len(advisories)) + ' advisory)')
                                  if advisories else ''}",
               err=True)
    return 1


@envs_group.command("validate",
                    short_help="run post-install correctness probes")
@click.argument("name")
@click.option("--quiet-on-fail", is_flag=True,
              help="don't dump the failing probe's captured output "
                   "(useful for terse CI logs).")
def cmd_validate(name: str, quiet_on_fail: bool) -> None:
    """Run the post-install validator suite for one recipe.

    Where ``doctor`` only confirms the env is present and ``siesta
    --version`` exits 0, ``validate`` runs the upstream-recommended
    sanity tests (SIESTA ``ctest -L simple``, ELPA ``make check``,
    plus a probe for the silent CPU-fallback warning that
    ``nvidia-smi`` cannot detect).  See ``molbuilder/envs/validate.py``
    for the full rationale + sources.

    Exits 0 when every probe passes, 1 otherwise.  Today only
    ``molbuilder-siesta-gpu`` has probes defined; other recipes
    return 0 with a "no validator" notice.
    """
    recipe = _recipe_named(name)
    caps = get_capabilities()
    _require_manager(caps, "validate", recipe.name)
    # Need the env to exist and its prefix to be resolvable.
    # Through the one door, so the host override applies here too.
    effective = effective_name(recipe, caps)
    if not caps.env_available(effective):
        click.echo(
            f"env `{effective}` is not present.  Install it first:\n"
            f"  {_hints.install_again_cmd(recipe)}",
            err=True,
        )
        sys.exit(2)
    env_prefix = _install._env_prefix(effective, caps.conda_binary)
    if env_prefix is None:
        click.echo(
            f"could not resolve $CONDA_PREFIX for env `{effective}` "
            f"(registry says present but path lookup failed)",
            err=True,
        )
        sys.exit(2)
    report = _validate.validate_recipe(name, env_prefix)
    sys.exit(_render_validation(report, show_output_on_fail=not quiet_on_fail))


# --------------------------------------------------------------------- #
#  install                                                               #
# --------------------------------------------------------------------- #


def _shell_join(argv: Iterable[str]) -> str:
    return " ".join(shlex.quote(a) for a in argv)


def _build_callbacks(recipe, auto_yes: bool):
    """The preflight + progress callbacks a source build needs.  ``(on_warnings,
    on_progress)``.

    **Shared by `install` and `bootstrap`.**  `builds.run_build_spec` treats
    ``on_warnings=None`` as "proceed silently", and `format_preflight_report` is
    only ever called FROM this callback -- so with no callback the report is
    never rendered.
    """
    state = {"i": 0, "total": 0}
    if recipe.build_spec is not None:
        state["total"] = sum(
            5 if c.verify_argv else 4 for c in recipe.build_spec.components
        )

    def on_warnings(report: "_builds.PreflightReport") -> bool:
        click.echo("")
        click.echo(_builds.format_preflight_report(report))
        click.echo("")
        if auto_yes:
            return True
        return click.confirm("Proceed despite warnings?", default=True)

    def on_progress(event: str, step: "_builds.BuildStep",
                    _result) -> None:
        if event == "start":
            state["i"] += 1
            click.echo(_builds.format_progress_event(
                event, step, state["i"], state["total"],
            ))
        elif event == "skip":
            state["i"] += 1
            click.echo(_builds.format_progress_event(
                event, step, state["i"], state["total"],
            ))
        elif event in ("ok", "fail"):
            click.echo(_builds.format_progress_event(
                event, step, state["i"], state["total"],
            ))
            if event == "fail" and _result is not None and _result.output:
                tail = "\n".join(
                    "    " + ln
                    for ln in _result.output.strip().splitlines()[-12:]
                )
                click.echo(tail)

    return on_warnings, on_progress


@envs_group.command("install",
                    short_help="install (or repair) one recipe")
@click.argument("name")
@click.option("--dry-run", is_flag=True,
              help="print the planned commands; do not run them.")
@click.option("--check", is_flag=True,
              help="report present/verify; do not install.")
@click.option("--rebuild", "rebuild", default=None, metavar="COMPONENT",
              help="for source-build recipes (e.g. molbuilder-siesta-gpu): "
                   "wipe sentinels + build dir for a named component plus "
                   "everything downstream of it.  Pass `all` to rebuild "
                   "every component.  Default behaviour resumes from the "
                   "sentinel set.")
@click.option("--clean", is_flag=True,
              help="WIPE the conda env -- and, for a source-build recipe, "
                   "its artifact directory too -- then do a fresh install.  "
                   "Removes the env through the DETECTED manager "
                   "(``<mgr> env remove -n <name> -y``; every package is "
                   "gone -- gcc, cmake, openmpi, cuda toolkit, etc.) and, "
                   "for a source build, deletes "
                   "$CONDA_PREFIX/opt/<artifact_subdir>/ (source clones, "
                   "build trees, installed siesta/transiesta/tbtrans "
                   "binaries, logs, sentinels).  Use this for a "
                   "guaranteed-clean start after a failed install, a "
                   "recipe upgrade, or when in doubt.  EVERY recipe, not "
                   "only source builds -- it is the one wipe-and-reinstall "
                   "door.  Refused for the env molbuilder is running from.  "
                   "Destructive: requires explicit confirmation unless "
                   "--yes is also passed.")
@click.option("--yes", "-y", "auto_yes", is_flag=True,
              help="proceed without asking for confirmation.  Required "
                   "for non-interactive runs (CI, headless installs).  "
                   "Source-build recipes ask for confirmation at three "
                   "points without this: before initial install "
                   "(~45 min commitment), before --rebuild=all or "
                   "--clean (destructive), and when preflight surfaces "
                   "a non-fatal warning (sm_80 fallback etc.).")
@click.option("--with-dev-tools", "with_dev_tools", is_flag=True,
              help="also install what the recipe marks opt-in -- for "
                   "`molbuilder`, the test tooling: nodejs, the JS test "
                   "packages (jsdom, from molbuilder/envs/js's lockfile), "
                   "playwright, pytest-playwright and a headless chromium.  "
                   "Left out of "
                   "a default install because none of it is needed to RUN "
                   "molbuilder and the browser is a ~115 MB download.  "
                   "Everything lands INSIDE the env (the browser under "
                   "$CONDA_PREFIX/share/ms-playwright), so `--clean` removes "
                   "it and no step needs root.")
@click.option("--skip-network-check", is_flag=True,
              help="skip the git ls-remote reachability check.  Use "
                   "when running behind a firewall that blocks "
                   "ls-remote but allows clone.")
@click.option("--force-resume", is_flag=True,
              help="ignore the env-state probe's GHOST / ORPHAN / "
                   "BROKEN hard-stop and try to resume the build "
                   "anyway.  Use when you KNOW the env is partly "
                   "built and just needs the next phase to finish "
                   "(e.g. an in-progress source build that hit a "
                   "transient error).  Source-build recipes only.  "
                   "Skips conda create + sentinel-resume picks up "
                   "where it left off; the per-step retry in "
                   "build_argv (cmake --build || retry || retry-j1) "
                   "absorbs transient parallel-build races like the "
                   "flook lua.h ordering issue.")
def cmd_install(name: str, dry_run: bool, check: bool,
                rebuild: Optional[str],
                clean: bool,
                auto_yes: bool,
                with_dev_tools: bool,
                skip_network_check: bool,
                force_resume: bool) -> None:
    """Run a recipe's install plan against the local conda.

    NAME is the recipe's canonical name (e.g., ``molbuilder-pySCF``).
    User-side overrides via ``molbuilder.json`` apply automatically;
    the effective env name is reported in the output.

    For source-build recipes (those carrying a ``build_spec``), pass
    ``--rebuild=<component>`` to force a rebuild of that component +
    everything downstream of it, or ``--rebuild=all`` to rebuild
    everything from scratch.
    """
    if clean and force_resume:
        # `--clean` removes the env; `--force-resume` skips the create that
        # has to follow the removal -- together they leave every later step
        # with no env to address (review B-L9).
        raise click.UsageError("--clean and --force-resume contradict each "
                               "other: the wipe needs the create that "
                               "--force-resume skips.")
    if dry_run and check:
        raise click.UsageError("--dry-run and --check are mutually exclusive")

    recipe = _recipe_named(name)

    if rebuild is not None:
        if recipe.build_spec is None:
            raise click.UsageError(
                f"--rebuild only applies to source-build recipes; "
                f"`{name}` is a conda-only recipe."
            )
        valid = ("all", "none") + tuple(
            c.name for c in recipe.build_spec.components
        )
        # ELSI is a SIESTA submodule (built inside SIESTA's cmake, not
        # as a separately-listable component) -- accept the alias and
        # remap so users coming from SIESTA 5.4 INSTALL.md vocabulary
        # don't trip.  This is the single source of truth for the rename.
        if (rebuild == "elsi"
                and name == DEFAULT_ENV_NAMES["siesta-gpu"]
                and "siesta" in valid):
            click.echo(
                "Note: ELSI is a SIESTA submodule -- rebuilding 'siesta' "
                "(which compiles ELSI as part of SIESTA's cmake).",
                err=True,
            )
            rebuild = "siesta"
        if rebuild not in valid:
            raise click.UsageError(
                f"--rebuild={rebuild!r} unknown; choices: {', '.join(valid)}"
            )

    # --clean WORKS FOR EVERY RECIPE: `installation.md` -- "there is no `envs
    # remove` subcommand -- `install --clean` is the one door, so the wipe and
    # the reinstall cannot get out of step".  Step 1 of the wipe IS "remove the
    # conda env", which is the whole job for a conda-only recipe, and step 2
    # is skipped because `artifact_root` is None when there is no build_spec.

    caps = get_capabilities()
    _require_manager(caps, "install", recipe.name)

    if check:
        reports = _doctor.report_all(caps, recipes=(recipe,))
        sys.exit(_render_doctor(reports))

    try:
        # `clean=clean`: the wipe is a step in the plan, so a dry run shows
        # it.
        effective, plan = _install.plan_install(
            recipe, caps=caps, clean=clean, include_opt_in=with_dev_tools)
    except RuntimeError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(2)

    if dry_run:
        click.echo(f"# dry-run plan for `{recipe.name}` "
                   f"(effective env: `{effective}`)")
        # EACH LINE AS THE DOOR CARRIES IT (`builds.as_carried`): at the
        # env's folder, its Python named by its path -- the line that runs,
        # and one a person can copy without a bare `python` that PATH
        # answers (`installation.md` M6).
        folder = caps.env_prefix(effective)
        for step in plan:
            # A dry run that hides a command which may actually run is a
            # dry run that lied.  A step can carry ALTERNATIVES (tried in
            # order when the first fails) and can be NON-FATAL (the
            # install continues without it), and both change what the
            # reader is agreeing to -- so both are printed.
            optional = "" if step.fatal else "   [optional -- failure does not stop the install]"
            click.echo(f"# -- {step.label} --{optional}")
            click.echo(_shell_join(_builds.as_carried(step.argv, folder)))
            for alt in step.fallbacks:
                click.echo("# ...or, if that source is unreachable:")
                click.echo(_shell_join(_builds.as_carried(alt, folder)))
        if recipe.build_spec is not None:
            click.echo("")
            # If env exists, probe it.  Otherwise env-specific tools (gcc,
            # openmpi) show up as "(detected after conda create)".
            # The prefix is on the snapshot when the env exists; NONE when it
            # does not.  Where the manager will put a new env is not
            # knowable here, so no directory is measured on its behalf (K-L3).
            env_for_probe = caps.env_prefix(effective)
            probe = _builds.probe_toolchain(env_for_probe or "/nonexistent")
            click.echo(_builds.format_install_summary(
                recipe.build_spec, probe, rebuild=rebuild,
            ))
            # WHAT THE MACHINE HAS TO PROVIDE, said where somebody is
            # deciding whether to start.  `Recipe.system_preconditions`' own
            # text says which entries are optional (the NVIDIA driver is, for the
            # GPU path at run time -- it is not needed to build).
            if recipe.system_preconditions:
                click.echo("")
                click.echo("This machine has to provide:")
                for line in recipe.system_preconditions:
                    wrapped = _textwrap.fill(
                        " ".join(line.split()), width=72,
                        initial_indent="  * ", subsequent_indent="    ")
                    click.echo(wrapped)
                click.echo("")
            if env_for_probe is None:
                click.echo("Detection note (env not yet created):")
                click.echo("  * gcc / OpenMPI / env health checks run after "
                           "`conda create` completes;")
                click.echo("  * host-side probes (CUDA, GPU compute cap) "
                           "are accurate now.")
                click.echo("")
            click.echo(_builds.format_preflight_report(
                _builds.preflight(
                    recipe.build_spec,
                    probe,
                    env_prefix=env_for_probe,
                    recipe=recipe.name,
                    check_network=False,  # dry-run avoids network ls-remote
                )
            ))
            if env_for_probe is None:
                # Where the manager will put the env is not knowable yet, so
                # the one number worth showing is the home filesystem's --
                # measured directly, with no reference scale: computing one
                # means walking every directory beside the path, and with `~`
                # that would be all of /home (K-L3).
                import os as _os
                _free, reminder = _builds.check_disk(_os.path.expanduser("~"))
                if reminder:
                    click.echo(reminder)
            click.echo("")
            click.echo("(--dry-run: no subprocess executed.  Remove "
                       "--dry-run to proceed.)")
        return

    click.echo(f"installing `{effective}` ({recipe.description})")
    if rebuild:
        click.echo(f"  --rebuild={rebuild}")
    if clean:
        if recipe.build_spec is None:
            click.echo("  --clean (REMOVE the conda env, then fresh install)")
        else:
            click.echo("  --clean (REMOVE conda env + WIPE artifact dir, "
                       "then fresh install)")



    # THROUGH THE ONE DOOR, which `bootstrap` also calls (D7).
    try:
        result = _install_one(
            recipe, effective, caps,
            auto_yes=auto_yes, clean=clean, rebuild=rebuild,
            force_resume=force_resume, with_dev_tools=with_dev_tools,
            skip_network_check=skip_network_check)
    except _Aborted:
        sys.exit(0)
    except _CannotInstall:
        # The door has already printed the diagnosis and the remedy; 2 is the
        # "nothing was dispatched" code the hard stop has always used.
        sys.exit(2)
    if not result.succeeded:
        sys.exit(1)


class _CannotInstall(Exception):
    """This env cannot be installed into as it stands, and nothing was
    dispatched.  `install` exits 2; `bootstrap` records it and carries on."""


class _Aborted(Exception):
    """The person said no at a confirmation.  Not a failure."""


def _remove_it_yourself(state, recipe) -> None:
    """THE REMEDY FOR A DIRECTORY THE MANAGER WILL NOT REMOVE
    (`EnvState.removed_by_hand`): the person's `rm -rf` of it, then the
    install again -- from outside it when it is the env this process runs
    from, whose interpreter the removal takes away."""
    click.echo("Remove it yourself"
               + (", from OUTSIDE it -- it is the env molbuilder is running "
                  "from (deactivate it, or open a new shell)"
                  if state.is_the_running_env() else "")
               + ", then re-run:")
    click.echo("")
    click.echo(f"    rm -rf {state.prefix}")
    click.echo("    " + _hints.install_again_cmd(recipe))


def _install_one(recipe, effective: str, caps, *,
                 auto_yes: bool = False,
                 clean: bool = False,
                 rebuild: "Optional[str]" = None,
                 force_resume: bool = False,
                 with_dev_tools: bool = False,
                 skip_network_check: bool = False):
    """Install ONE recipe: probe, diagnose, wipe if asked, summarise, confirm,
    tee, run, recap.  Returns the `InstallResult`.

    **THE ONE ORCHESTRATION DOOR** (Z1, D7).  `install` and `bootstrap` differ
    only in which recipes they hand it.

    It RAISES rather than exiting, because the two verbs answer differently: a
    refusal ends `install` with exit 2, and is one line of a `bootstrap` report
    that still has four more envs to build.
    """
    # === Step 0: probe + diagnose conda env state up front ===
    # Resolve the conda env's state BEFORE any subprocess work runs.
    # Catches all the edge cases (orphan dirs from prior failed
    # installs, ghost registry entries, missing conda-meta) in one
    # cheap probe instead of failing 10 minutes into ``conda create``.
    click.echo("")
    click.echo("Conda env state check:")
    state = _install.probe_env_state(effective, caps.conda_binary)
    click.echo(state.describe())
    # Handed to `run_install` so the probe is paid for ONCE (H6).  Set to None
    # by anything below that changes this env -- see `--clean`.
    env_state_for_install: Optional[_install.EnvState] = state

    if clean and state.is_the_running_env():
        # `installation.md` M5.  `--clean` removes the env and then installs
        # into it again; when that env is the one this interpreter runs from,
        # the removal succeeds and the `conda create` after it runs from a
        # prefix that no longer exists.  A failure between the two leaves the
        # machine with no host env and no molbuilder.  The shim dispatches
        # `<prefix>/bin/python -m molbuilder` without activating, so conda's
        # own "cannot remove current environment" guard never fires -- this is
        # the only thing standing there.
        mgr = Path(caps.conda_binary).name
        click.echo("")
        click.echo("=" * 64)
        click.echo("  REFUSED: --clean would remove the env molbuilder is "
                   "RUNNING FROM")
        click.echo("=" * 64)
        click.echo(f"  env:    {effective}")
        click.echo(f"  prefix: {state.prefix}")
        click.echo("")
        click.echo("  The removal would succeed and the reinstall after it "
                   "would not:")
        click.echo("  this process's own interpreter lives in that prefix.")
        click.echo("")
        click.echo("  Do it from OUTSIDE the env instead:")
        click.echo(f"    {mgr} deactivate          "
                   f"# or just open a new shell")
        click.echo(f"    {state.remove_cmd()}")
        click.echo("    " + _hints.install_again_cmd(recipe))
        click.echo("")
        click.echo("  Nothing was removed.")
        raise _CannotInstall("--clean refused: that is the env we run from")
    # A directory the manager will not own -- ORPHAN, BROKEN -- cannot be
    # wiped by `--clean` either (`EnvState.removed_by_hand`).  The one remedy
    # is the person's `rm -rf`.
    if state.removed_by_hand and clean:
        click.echo("")
        click.echo(f"--clean refused: {state.state_label} -- the manager will "
                   f"not remove a directory it does not recognise.")
        _remove_it_yourself(state, recipe)
        click.echo("")
        raise _CannotInstall("--clean refused: the manager will not remove "
                             "that directory")
    if state.needs_cleanup and not clean and not force_resume:
        click.echo("")
        click.echo("HARD STOP: env is in a state that conda create cannot")
        click.echo(f"recover from on its own ({state.state_label}).")
        click.echo("")
        click.echo(
            "If you know the env directory IS usable (e.g. mid-source-"
            "build), bypass this check with --force-resume:"
        )
        click.echo("")
        click.echo(
            "    " + _fix_cmd("install", recipe.name, "--force-resume",
                         "--yes")
        )
        click.echo("")
        # THE STATE'S OWN REMEDY, the one a fix command must be (M5: a
        # command printed is a command that runs): a directory the manager
        # will not remove is the person's `rm -rf` -- `--clean` and `env
        # remove` both refuse it -- and a GHOST, whose directory is gone,
        # `--clean` restores (`EnvState.removed_by_hand`, `describe`).
        if state.removed_by_hand:
            _remove_it_yourself(state, recipe)
        else:
            click.echo("Copy-paste to fix (restores the env, then installs):")
            click.echo("")
            click.echo(
                "    " + _hints.rebuild_cmd(recipe.name)
            )
        raise _CannotInstall(
            f"env is {state.state_label}; conda create cannot recover it")
    # `can_resume`, not a string compare on the label.  The accessor is the
    # question.
    if state.can_resume and not clean:
        click.echo("")
        click.echo("Install will RESUME on this env (conda create skipped,")
        click.echo("sentinel-protected build phases short-circuit when valid).")

    # For source-build recipes, detect existing artifact state up
    # front so the user knows whether this is a fresh install, a
    # resume, or a wipe.
    # THE PROBE ALREADY RESOLVED THE PREFIX (`state.prefix`).
    artifact_root = None
    if recipe.build_spec is not None and state.dir_exists and state.prefix:
        paths_for_state = _builds.resolve_paths(recipe.build_spec, state.prefix)
        if paths_for_state.root.exists():
            artifact_root = paths_for_state.root
    if artifact_root is not None:
        stale = _builds.detect_stale_artifact_dirs(recipe.build_spec,
                                                   state.prefix)
        click.echo("")
        click.echo("Existing artifact directory detected:")
        click.echo(f"  {artifact_root}")
        if clean:
            click.echo("  → --clean removes the env, and this directory "
                       "goes with it (sources, build trees, installed "
                       "binaries, logs, sentinels).")
        elif rebuild == "all":
            click.echo("  → --rebuild=all will wipe per-component "
                       "install + build dirs (keeping src/ clones).")
        else:
            click.echo("  → resuming: each component is probed at "
                       "install start (install dir + verify); ones "
                       "that pass are SKIPPED end-to-end.  Pass "
                       "--clean to wipe everything, or "
                       "--rebuild=<component> to force one component "
                       "+ everything downstream to rebuild.")
        if stale:
            click.echo(f"  ⚠ stale entries (from a prior recipe "
                       f"version or failed install): {', '.join(stale)}")

    # --clean ASKS here and does nothing else.  The removal is a step at the
    # front of the plan (`remove_step_for`), through the one door, with an
    # outcome and a line in the recap; the artifact directory sits inside the
    # env and goes with it.  What it asks about comes from the probe above.
    if clean:
        # ASK whenever a directory is about to go, listed or not (review B-L3).
        env_exists_pre_clean = state.dir_exists
        env_prefix = state.prefix if state.dir_exists else None

        if env_exists_pre_clean or artifact_root:
            click.echo("")
            click.echo("=" * 64)
            click.echo(
                "  --clean: ENV + ARTIFACTS WILL BE WIPED"
                if artifact_root else "  --clean: THE ENV WILL BE REMOVED")
            click.echo("=" * 64)
            if env_exists_pre_clean:
                click.echo("  Conda env to REMOVE:")
                click.echo(f"    {effective}")
                if env_prefix:
                    click.echo(f"      (prefix: {env_prefix})")
            if artifact_root:
                click.echo("  Artifact directory to DELETE:")
                click.echo(f"    {artifact_root}")
                try:
                    for entry in sorted(artifact_root.iterdir()):
                        click.echo(f"      - {entry.name}/")
                except OSError:
                    pass
            click.echo("")
            click.echo("  This wipes the conda env -- every package in it.")
            if artifact_root:
                click.echo("  It also deletes the source-built artifacts")
                click.echo("  (siesta/transiesta/tbtrans binaries, build")
                click.echo("  trees, logs, sentinels).")
            click.echo("  A fresh install runs after, equivalent to")
            click.echo("  first-time setup.")
            click.echo("")
            if not auto_yes:
                if not click.confirm(
                        "Proceed with wipe?", default=False,
                ):
                    click.echo("aborted by user (--clean declined)")
                    raise _Aborted()
            click.echo("")

    # For source-build recipes, surface the install summary + ask for
    # confirmation BEFORE any subprocess runs.  The 45-min commitment
    # + the disk footprint warrants the speedbump.
    if recipe.build_spec is not None and not auto_yes:
        # Best-effort probe BEFORE conda create has run: env may not
        # exist yet, in which case the probe returns mostly None.  We
        # use it only for the build-job count + cost summary.
        # A PREFIX, which is what `probe_toolchain` documents and requires
        # (D8); the snapshot knows it, so this costs nothing.
        probe_for_summary = _builds.probe_toolchain(
            caps.env_prefix(effective) or "/",
        )
        click.echo("")
        click.echo(_builds.format_install_summary(
            recipe.build_spec, probe_for_summary, rebuild=rebuild,
        ))
        if rebuild == "all":
            click.echo("WARNING: --rebuild=all will wipe every build dir "
                       "+ install dir; only `src/` is preserved.")
            click.echo("")
        if not click.confirm("Proceed?", default=True):
            click.echo("aborted by user.")
            raise _Aborted()
        click.echo("")

    # THROUGH THE SHARED FACTORY, so `bootstrap` gets the same eyes on a source
    # build that `install` does -- see `_build_callbacks`.
    on_warnings, on_progress = _build_callbacks(recipe, auto_yes)

    # Persist the full install transcript so the user can grep / diff /
    # share it later without re-running the build (which can take 30-45
    # min for siesta-gpu).  Path is reported up front (so it's grep-
    # able even if the install crashes) and again on completion.
    log_path = _resolve_install_log_path(recipe.name)
    click.echo(f"install log: {log_path}")

    with _tee_console_to(log_path):
        result = _install.run_install(
            recipe, caps=caps, rebuild=rebuild,
            build_on_warnings=on_warnings,
            build_on_progress=on_progress,
            build_skip_network_check=skip_network_check,
            force_resume=force_resume,
            # The reading taken at Step 0, handed over instead of paid for
            # twice (H6).  `run_install` ignores it when `clean` is set, for
            # the reason stated there: this run is about to delete that env.
            env_state=env_state_for_install,
            clean=clean,
            include_opt_in=with_dev_tools,
        )

        # If the build_spec executor short-circuited on preflight errors,
        # print them PROMINENTLY before the per-step recap, which skips
        # build steps -- otherwise the user gets "install FAILED" with zero
        # diagnostic info.
        if (result.build_result is not None
                and result.build_result.preflight_errors):
            click.echo("", err=True)
            click.echo("=" * 64, err=True)
            click.echo("  BUILD PREFLIGHT FAILED -- install cannot proceed",
                       err=True)
            click.echo("=" * 64, err=True)
            for err_msg in result.build_result.preflight_errors:
                for line in err_msg.splitlines():
                    click.echo(f"  ! {line}", err=True)
            click.echo("", err=True)

        # Per-step recap.  Build steps (component.phase) were already
        # streamed live by on_progress, so we skip those.  But the
        # ``build:preflight`` pseudo-step is the EXCEPTION: preflight
        # never runs through on_progress (it short-circuits before
        # phases), so if we skipped it here too the user sees nothing.
        # The block above already printed preflight_errors loudly, so
        # the recap still skips it (avoiding duplication).
        for step in result.steps:
            if step.role is _install.StepRole.BUILD:
                continue
            # The OUTCOME, not just the exit code: a step that never
            # dispatched has no rc.  `word`, the same string the live line
            # prints -- see `Outcome.word` (H5).
            verdict = (step.outcome.word if step.outcome is not None
                       else "not run")
            rc = ("" if step.returncode is None
                  else f", rc={step.returncode}")
            click.echo(f"-- {step.label} ({verdict}{rc})")
            if step.output.strip():
                tail = "\n".join(
                    "    " + ln
                    for ln in step.output.strip().splitlines()[-12:]
                )
                click.echo(tail)

        if result.succeeded:
            click.echo("install OK")
            if (result.build_result is not None
                    and result.build_result.activate_hook_written):
                # WHERE THE BUILD PUT THEM, by its own layout, under the
                # literal $CONDA_PREFIX the hook itself names.
                layout = _builds.resolve_paths(recipe.build_spec,
                                               "$CONDA_PREFIX")
                click.echo(f"  activate hook: {layout.activate_hook}")
                click.echo(f"  binaries:      "
                           f"{layout.component_install('siesta') / 'bin'}/")
                click.echo(
                    f"  re-activate the env (`conda activate {effective}`) "
                    f"to pick up the new PATH + LD_LIBRARY_PATH."
                )
        else:
            click.echo("install FAILED -- see step output above", err=True)

    # Echo the log path AGAIN after the tee block closes so it lands
    # in the user's terminal even if scrollback ate the leading line.
    click.echo(f"install log saved: {log_path}")
    return result




# --------------------------------------------------------------------- #
#  bootstrap -- install, bring up, point this machine here, run doctor   #
# --------------------------------------------------------------------- #


def _from_to(before, here) -> str:
    """How a part that names a checkout changed: from what to what."""
    if before is None:
        return f"now names {here} (it named none)"
    if str(before) == str(here):
        return f"names {here}, as before"
    return f"from {before} to {here}"


def _point_this_machine_here(caps, before) -> Optional[str]:
    """Point the host env's path file (`recipes.SOURCE_PATH_STEP`, run
    through the one door, `install.run_step`) and the `molbuilder` command
    at this checkout, each said from what it named ``before`` anything of
    this bootstrap ran (`checkout.checkouts`) to what it names now, then say
    whether the command's folder is on PATH (`installation.md` § 2, § 4);
    the part that could not be pointed, in words, or ``None``."""
    env_name = effective_name(recipe_of_category(None), caps)
    prefix = caps.env_prefix(env_name)
    here = str(repo_root())
    click.echo("")
    click.echo("=" * 70)
    click.echo(f"this machine runs this checkout, {here}")
    click.echo("=" * 70)
    if prefix is None:
        click.echo(f"  ! `{env_name}` is not on this machine; "
                   f"`{_fix_cmd('bootstrap', '--yes')}` makes it", err=True)
        return "the host env is not on this machine"
    step = _install.extra_step_for(SOURCE_PATH_STEP, caps.conda_binary,
                                   env_name)
    done = _install.run_step(step, prefix=prefix, sink=sys.stderr,
                             timeout=120)
    if not done.outcome.is_success:
        click.echo(f"  ! could not point `{env_name}` at this checkout "
                   f"(rc={done.returncode})", err=True)
        reason = _install.unlaunched_reason(done)
        if reason:
            click.echo(f"    {reason}", err=True)
        return "the host env's path file was not pointed at this checkout"
    click.echo(f"  the host env's path file: {_from_to(before.path_file, here)}")
    command = _checkout.command_file()
    try:
        _checkout.write_command(_checkout.host_python(prefix),
                                caps.conda_binary)
    except OSError as exc:
        click.echo(f"  ! could not write the molbuilder command {command}: "
                   f"{exc}", err=True)
        return "the molbuilder command was not written"
    replacing = before.command_file_there and not before.has_command
    click.echo(f"  the molbuilder command ({command}): "
               + (f"written over a file that was not molbuilder's command; "
                  f"now names {here}" if replacing
                  else _from_to(before.command, here)))
    if not _checkout.folder_on_path():
        click.echo("")
        click.echo(f"  ! {_checkout.path_advice()}:", err=True)
        click.echo(f"      {_checkout.PATH_LINE}", err=True)
    return None

@envs_group.command(
    "bootstrap",
    short_help="install the envs that are missing, bring those that are "
               "there up to their recipes, point this machine at this "
               "checkout, run doctor")
@click.option("--dry-run", is_flag=True,
              help="print the plan; do not install anything.")
@click.option("--every-step", is_flag=True,
              help="run every install step again on each env of the default "
                   "stack that is already there, rather than giving it only "
                   "what doctor's audit finds missing in it.")
@click.option("--clean", is_flag=True,
              help="WIPE each env of the default stack (and GPU SIESTA with "
                   "--include-source-builds) and build it again from the "
                   "recipe; an opt-in env that is there is only brought up.  "
                   "The "
                   "exact-rebuild door: use it when you want the solve a "
                   "fresh machine would get, rather than the convergence "
                   "--every-step performs.  Implies --every-step.  The "
                   "HOST env is rebuilt by scripts/install-env.sh before it "
                   "dispatches here, because this process runs from it.")
@click.option("--include-source-builds", is_flag=True,
              help="also bootstrap recipes that build from source (e.g. "
                   "``molbuilder-siesta-gpu``).  Default excludes them "
                   "because each takes ~30-45 minutes and a fresh "
                   "bootstrap usually doesn't want to commit to that "
                   "up front.  When --include-source-builds is passed, "
                   "the user is asked to confirm before each source "
                   "build starts unless --yes is also given.")
@click.option("--projects", default=None, metavar="PATH",
              help="where the project tree lives -- written to\n"
                   "molbuilder.json as `paths.projects`, replacing what\n"
                   "it says.  Omitted, asked when the file does not say;\n"
                   "with --yes, the default (which is printed).")
@click.option("--yes", "-y", "auto_yes", is_flag=True,
              help="proceed without interactive confirmation.  Required "
                   "for headless / CI / HPC-batch use.")
def cmd_bootstrap(dry_run: bool, every_step: bool, clean: bool,
                  include_source_builds: bool, auto_yes: bool,
                  projects: "Optional[str]") -> None:
    """Install the default stack's envs that are missing, bring every env
    that is there up to its recipe, point this machine at this checkout,
    then run ``doctor`` for the summary.

    The bootstrap path is intended for first-run deployment on an
    HPC / supercomputer cluster (or any fresh machine) where the user
    wants the full molbuilder env stack present in one command, and for
    every release after: an env that exists is given only what its audit
    finds missing, then -- where its recipe has post-install steps -- checked
    as ``doctor`` checks it, and those steps run where the check fails
    (`env-framework.md` § 4.4); so the command is safe to re-run
    (`installation.md` § 2).

    Source-build recipes (e.g. ``molbuilder-siesta-gpu``) are NOT
    included by default because each takes 30-45 minutes.  Use
    ``--include-source-builds`` to opt in.

    At the end runs molbuilder's ``envs doctor`` so the user sees the
    health of every env in one report.
    """
    failures: list = []      # envs not installed or not brought up
    caps = get_capabilities()
    # EVERY STEP WHEN EVERYTHING IS BEING REBUILT: an env that is there is
    # otherwise only brought up, and `--clean` exists to wipe it.
    if clean:
        every_step = True

    # WHAT BOOTSTRAP INSTALLS: the default stack, and nothing a recipe says
    # is opt-in.  `Recipe.opt_in` states the reason, so a cheap env can be
    # opt-in too (the notebook tab is).
    default_set  = [r for r in builtin_recipes() if r.opt_in is None]
    opt_in_set   = [r for r in builtin_recipes() if r.opt_in is not None]
    source_builds = [r for r in opt_in_set if r.build_spec is not None]

    # Progress visibility: the steps from here through ``run_install``
    # do multiple ``<mgr> env list`` / ``<mgr> info --json`` probes (env
    # presence, env-prefix resolution, env-state classification).  On
    # mamba 2.x with a populated registry these can each take several
    # seconds.  Print before EACH probe so the user can see exactly
    # what we're waiting on, not a silent multi-minute hang.
    # Without the manager the probe below would run `subprocess.run([None,
    # ...])`: a TypeError in place of the one sentence that names the fix.
    _require_manager(caps, "bootstrap")
    click.echo(f"[bootstrap] env manager: {caps.conda_binary}", err=True)
    click.echo(
        f"[bootstrap] registered recipes: "
        f"{len(default_set)} in the default stack + "
        f"{len(opt_in_set)} opt-in",
        err=True,
    )

    plan: list = list(default_set)
    if include_source_builds:
        plan.extend(source_builds)
    # AN OPT-IN ENV THAT IS THERE is brought up like every env that is there
    # (`installation.md` § 2): given what its audit finds missing, never
    # installed again or wiped unasked.
    kept_opt_in = [r for r in opt_in_set if r not in plan
                   and caps.env_available(effective_name(r, caps))]
    plan.extend(kept_opt_in)
    # SAY WHAT IS NOT BEING INSTALLED, why, and the command that installs it.
    # An env left out silently reads as an env that does not exist.
    skipped = [r for r in opt_in_set if r not in plan]
    if skipped:
        click.echo("", err=True)
        click.echo(f"[bootstrap] NOT installing {len(skipped)} opt-in "
                   f"env(s) -- each is installed explicitly:", err=True)
        for r in skipped:
            click.echo(f"    {r.name}", err=True)
            click.echo(f"        {r.opt_in}", err=True)
            hint = _hints.install_cmd(r.name)
            if r.build_spec is not None:
                hint += ("   (or `"
                         f"{_fix_cmd('bootstrap', '--include-source-builds')}`)")
            click.echo(f"        {hint}", err=True)
        click.echo("", err=True)

    if not plan:
        click.echo("(no recipes registered)")
        return

    # WHICH ENVS ARE THERE.  One that is absent is installed; one that is
    # there is given what its audit finds missing (`env-framework.md` § 4.4),
    # nothing installed or fetched where nothing is -- unless --every-step,
    # which runs every step of each env of the default stack again.
    click.echo("[bootstrap] checking which envs are already present...",
               err=True)
    to_install: list = []
    rebuilt: list = []              # of those, the ones --clean removes first
    to_bring_up: list = []          # (recipe, the names its repair installs)
    for r in plan:
        env_name = effective_name(r, caps)
        present = caps.env_available(env_name)
        if present and (not every_step or r in kept_opt_in):
            prefix = caps.env_prefix(env_name)
            sorted_ = _repair_sorted(
                _doctor.audit_packages(Path(prefix), r),
                include_optional=False, include_version_fix=False) \
                if prefix is not None else None
            missing = ([] if sorted_ is None else
                       [i.name or i.spec for i in sorted_.conda + sorted_.pip])
            to_bring_up.append((r, missing))
            said = ("present, its audit finds nothing missing" if not missing
                    else f"present, its audit finds missing: "
                         f"{' '.join(missing)}")
        else:
            to_install.append(r)
            # --clean REMOVES an env that is there and builds it again --
            # but never the one this process runs from (M5).
            if present and clean and not _install.runs_from_prefix(
                    caps.env_prefix(env_name)):
                rebuilt.append(r)
                said = "present, removed and built again (--clean)"
            elif present and clean:
                said = ("present, rebuilt by the install script before it "
                        "hands over (--clean)")
            elif present:
                said = "present, every step runs again"
            else:
                said = "missing (will install)"
        click.echo(f"[bootstrap]   {env_name:<30}  {said}", err=True)

    # BEFORE ANYTHING SLOW: the seeding at the end has preconditions, and they
    # are true or false already.  Printed here so a 40-minute install is not
    # the thing that discovers a read-only config root.
    if not dry_run:
        _warn_about_seeding_now(auto_yes, projects)

    # THE ENVS CHECKED AFTER THEIR PACKAGES (§ 4.4): a backend whose recipe
    # has post-install steps on a default run.  The host env's one step, its
    # path file, is this command's own (step 3 below).
    checked = [r for r, _m in to_bring_up
               if r.category is not None and r.extra_set()]
    installs_something = bool(to_install) or any(m for _r, m in to_bring_up)
    click.echo("")
    click.echo("bootstrap, in order:")
    click.echo("  1. the setup questions molbuilder.json does not answer")
    for r in to_install:
        click.echo(f"  2. {'rebuild' if r in rebuilt else 'install':<10}"
                   f"{r.name:<30}  {r.description}")
    for r, missing in to_bring_up:
        click.echo(f"  2. bring up  {r.name:<30}  "
                   + (f"install {' '.join(missing)}" if missing
                      else "nothing to install")
                   + ("; its post-install steps where its check fails"
                      if r in checked else ""))
    click.echo(f"  3. point this machine at this checkout, {repo_root()}: the "
               f"host env's path file ({SOURCE_PATH_FILE}) and the molbuilder "
               f"command ({_checkout.command_file()})")
    click.echo(f"  4. check that {user_bin_dir()} is on PATH")
    click.echo(f"  5. seed the config directory at {config_dir()}, run doctor")
    if dry_run:
        click.echo("(dry-run: nothing asked, installed or written.)")
        return
    if installs_something and not auto_yes and not click.confirm(
            "Proceed?", default=True):
        click.echo("aborted.")
        sys.exit(0)

    # THE QUESTIONS FIRST (`installation.md` § 2; the user, 2026-12-10), so no
    # one waits through the installs to answer them; written at the end, so a
    # failed install loses no env already built.  Where they cannot be asked
    # -- no terminal, said above -- the seeding is counted as not done.
    answers: "Optional[_ConfigAnswers]" = None
    seed_failed = False
    click.echo("")
    click.echo("=" * 70)
    click.echo(f"setup questions (config directory: {config_dir()})")
    click.echo("=" * 70)
    if _questions_unaskable(auto_yes, projects):
        seed_failed = True
        click.echo("  (not asked: no terminal to ask them in -- said above)")
    else:
        try:
            answers = _config_answers(None, auto_yes, caps.conda_binary,
                                      projects)
        except click.Abort:
            raise
        except Exception as exc:                              # noqa: BLE001
            click.echo(f"  ! could not take the setup answers: "
                       f"{type(exc).__name__}: {exc}", err=True)
            click.echo(f"  ! fix that, then run: "
                       f"{_fix_cmd('init-config')}", err=True)
            seed_failed = True

    # WHAT THE PATH FILE AND THE COMMAND NAME BEFORE ANYTHING RUNS: the host
    # env's own install writes its path file again (`--every-step`), so what
    # they named is read now, and said beside what they name at the end.
    before = _checkout.checkouts(caps.env_prefix(
        effective_name(recipe_of_category(None), caps)))

    # Installs and repairs run in turn.  Failures are recorded but bootstrap
    # continues so the user gets a full report at the end.
    steps = len(to_install) + len(to_bring_up)
    for i, recipe in enumerate(to_install, 1):
        click.echo("")
        click.echo("=" * 70)
        click.echo(f"[{i}/{steps}] {recipe.name}")
        click.echo("=" * 70)
        # THE SAME DOOR `install` USES (D7).
        env_name = effective_name(recipe, caps)
        # `installation.md` M5: `--clean` removes an env and installs into
        # it again, and when that env is the one this interpreter runs from
        # the removal succeeds and the create after it does not.  The SHIM
        # rebuilds the host env before dispatching here -- it runs conda
        # from outside that env -- so by this point it is already fresh and
        # applying `--clean` again would only destroy the process.
        clean_this = clean and not _install.runs_from_prefix(
            caps.env_prefix(env_name))
        if clean and not clean_this:
            click.echo(
                f"  (--clean not applied to `{env_name}`: molbuilder runs "
                f"FROM it.  The install script rebuilds it from outside, "
                f"before it hands over to this command: "
                f"`{_fix_cmd('bootstrap', '--clean', '--yes')}`.)", err=True)
        try:
            result = _install_one(
                recipe, env_name, caps,
                auto_yes=auto_yes, clean=clean_this)
        except _Aborted:
            failures.append((recipe.name, "declined",
                             "you said no at a confirmation"))
            continue
        except _CannotInstall as exc:
            # A refusal ends `install`; here it is one line of a report
            # that still has other envs to build.
            failures.append((recipe.name, "refused", str(exc)))
            continue
        except RuntimeError as e:
            click.echo(f"  ERROR: {e}", err=True)
            failures.append(
                (recipe.name, "run_install raised", str(e)))
            continue
        if not result.succeeded:
            failures.append((recipe.name, "install step failed",
                             "see the log path above"))
    for i, (recipe, missing) in enumerate(to_bring_up, len(to_install) + 1):
        if not missing:
            # NOTHING TO INSTALL: its record of what it was built with kept
            # where it has none (`env-framework.md` § 6.1), never rewritten
            # over what changed in it since.
            prefix = caps.env_prefix(effective_name(recipe, caps))
            if prefix is not None:
                _doctor.write_built_with(Path(prefix), only_where_none=True)
        else:
            click.echo("")
            click.echo("=" * 70)
            click.echo(f"[{i}/{steps}] {recipe.name}: what its audit finds "
                       f"missing")
            click.echo("=" * 70)
            # THE ONE REPAIR (`env-framework.md` § 7), what `repair` runs.
            repaired = _repair_missing(recipe, effective_name(recipe, caps),
                                       caps)
            if repaired is None or repaired.failures or repaired.remaining:
                failures.append((recipe.name, "not brought up to its recipe",
                                 _fix_cmd("repair", recipe.name)))
                continue
        # THEN ITS CHECK, where its recipe has post-install steps (§ 4.4):
        # not done, it is named with what removes nothing first -- `install`
        # runs its steps again and resumes a source build -- as doctor
        # names it, then the rebuild.
        why = (_steps_where_the_check_fails(
                   recipe, effective_name(recipe, caps), caps)
               if recipe in checked else None)
        if why is not None:
            failures.append((recipe.name, why,
                             f"{_hints.install_cmd(recipe.name)}; if that "
                             f"does not fix it, "
                             f"{_hints.rebuild_cmd(recipe.name)}"))

    click.echo("")
    click.echo("=" * 70)
    if failures:
        click.echo(f"bootstrap: {len(failures)} env(s) not done:", err=True)
        for name, why, hint in failures:
            click.echo(f"  - {name}: {why} -- {hint}", err=True)
    else:
        # SAY ONLY WHAT THE STEP LIST PROVED: did any install step report
        # a failure.  The verdict comes after doctor, because doctor is
        # what knows it.
        click.echo(f"every env of the plan installed or brought up without a "
                   f"failed step ({steps}).")

    # Refresh capabilities so what follows sees newly-created envs.
    from .. import diagnostics as _diag
    caps_after = _diag.initialize()

    # THIS MACHINE RUNS THIS CHECKOUT, every bootstrap -- a moved checkout
    # follows (`ops/deployment.md` § 0): the host env's path file and the
    # molbuilder command, each said from what to what, then PATH checked.
    not_pointed = _point_this_machine_here(caps_after, before)

    # THE CONFIG DIRECTORY IS PART OF A FIRST INSTALL: without it the machine
    # is one file short of being able to render any wrapper
    # (`running-a-job.md` 5.2).  Its answers were taken at the start.
    if answers is not None:
        click.echo("")
        click.echo("=" * 70)
        click.echo(f"config directory: {config_dir()}")
        click.echo("=" * 70)
        try:
            _write_config(answers, True)
        except Exception as exc:                              # noqa: BLE001
            # REPORTED, NOT FATAL, AND COUNTED: a read-only HOME or a config
            # path that is a file must not throw away forty minutes of built
            # envs or take the doctor report with it -- nor may bootstrap
            # report success having created no config directory.
            click.echo(f"  ! could not seed the config directory: "
                       f"{type(exc).__name__}: {exc}", err=True)
            click.echo(f"  ! fix that, then run: "
                       f"{_fix_cmd('init-config')}", err=True)
            seed_failed = True

    click.echo("")
    click.echo("=" * 70)
    click.echo("doctor (post-bootstrap smoke check):")
    click.echo("=" * 70)
    reports = _doctor.report_all(caps_after, run_verify=True)
    exit_code = _render_doctor(reports)
    _render_machine(caps_after)

    # "What now?" -- the next-step commands, ONLY WHAT IS TRUE
    # (`installation.md` § 2; the user, 2026-12-10): the GPU SIESTA install
    # (commonly missed because source builds are opt-in) only while its env
    # is absent, and ``doctor`` itself for re-verification -- the doctor
    # report above already names each env's own fix.
    click.echo("")
    click.echo("=" * 70)
    click.echo("NEXT STEPS (copy-paste any of these):")
    click.echo("=" * 70)
    if not caps_after.env_available(effective_name(
            recipe_of_category("siesta-gpu"), caps_after)):
        click.echo("")
        # NO INVENTED FIGURES: the install's own preflight derives the time
        # and measures the disk.
        click.echo("# Install GPU SIESTA (built from source -- its preflight")
        click.echo("# prints the time estimate and your free space before")
        click.echo("# committing; the host env from this bootstrap is the")
        click.echo("# prerequisite):")
        click.echo(
            _hints.install_cmd(recipe_of_category("siesta-gpu").name)
        )
    click.echo("")
    click.echo("# Re-verify env health after any change:")
    click.echo(_fix_cmd("doctor"))
    click.echo("")
    click.echo("# Full --help:")
    click.echo(f"{_hints.LAUNCHER} --help")
    click.echo("")

    # THE VERDICT, ONCE, AFTER EVERYTHING THAT CAN CHANGE IT.  Four things
    # decide whether this machine is ready -- the envs, the pointing at this
    # checkout, the config seeding and doctor's report.
    click.echo("")
    click.echo("=" * 70)
    if failures or seed_failed or not_pointed or exit_code != 0:
        parts = []
        if failures:
            parts.append(f"{len(failures)} env(s) not installed or not "
                         f"brought up")
        if seed_failed:
            parts.append("the config directory was not seeded")
        if not_pointed:
            parts.append(not_pointed)
        if exit_code != 0:
            parts.append("doctor reported a problem above")
        click.echo(f"bootstrap did NOT finish its job: {'; '.join(parts)}.",
                   err=True)
        click.echo("Each item above carries the command that fixes it.",
                   err=True)
        sys.exit(1)
    click.echo("bootstrap complete: every env installed or brought up, "
               "and verified.")
    sys.exit(0)


__all__ = ["envs_group"]


# --------------------------------------------------------------------- #
#  init-config -- seed the per-user config directory                     #
# --------------------------------------------------------------------- #
#
# WHY THIS IS AN ``envs`` SUBCOMMAND rather than its own group.  The
# installer is how a person first meets this program, and
# ``scripts/install-env.sh`` forwards "$@" verbatim to ``molbuilder envs``
# -- its DESIGN INVARIANT, with ``--gcc`` and ``--python`` the stated
# exceptions.  A
# command under this group is therefore reachable as
# ``bash scripts/install-env.sh init-config`` with no shell change at all,
# which is the whole point: the seeding logic lives in Python, where every
# other non-chicken-and-egg concern already lives.


def _recommended_activation(conda_binary: "Optional[str]") -> tuple:
    """``(activation, preamble)`` to OFFER -- a default for a question, not
    an answer to one.

    The distinction is the rule.  ``activation`` is DECLARED, never detected
    (`configuration.md` § 4), and nothing here writes anything: it
    proposes, the person confirms, and ``--yes`` is the person saying *take
    the recommendation* -- which is then PRINTED, so a wrong default is
    visible rather than silent.

    The split follows the hook.  A ``conda.sh`` on disk means a shell that can
    define the ``conda activate`` function once the hook is sourced -- the
    workstation case, and the preamble to source it comes back too.  No hook
    means micromamba or a module-based cluster toolchain, where
    ``source activate`` is the form that works.
    """
    preamble = initconfig.conda_hook(conda_binary)
    form = next(row for row in ACTIVATION_ROWS
                if row.needs_hook == bool(preamble))
    return form.words, (preamble if form.needs_hook else None)


def _render_init_config(steps: "Iterable") -> None:
    """One line per step: what it is, whether it appeared, and what to know."""
    for step in steps:
        # `~` is a file this program has just written into -- a README it
        # authored, corrected; molbuilder.json, a key given -- neither
        # "appeared" nor "was already right", and rendering it as `=` would
        # report a file that just CHANGED as one that did not.
        mark = ("+" if step.created else "~" if step.rewritten
                else "!" if step.action == "not written" else "=")
        click.echo(f"  {mark} {step.path}")
        if step.note:
            click.echo(f"      {step.note}")


def _questions_unaskable(auto_yes: bool, projects: "Optional[str]") -> list:
    """The setup questions molbuilder.json does not answer, where there is no
    terminal to ask them in and no ``--yes`` to take their defaults; empty
    where they can be answered."""
    asks = initconfig.unanswered(initconfig.declared_config(),
                                 projects=projects)
    if asks and not auto_yes and not _hints.stdin_can_answer():
        return list(asks)
    return []


def _warn_about_seeding_now(auto_yes: bool,
                            projects: "Optional[str]") -> bool:
    """Say at the START what would only be discovered at the END.

    The config directory is written after every install, and that ordering is
    right -- a failure there must not discard forty minutes of built envs.  Its
    preconditions -- a read-only $HOME, or a bootstrap with no terminal to ask
    its questions in -- are knowable before the first install, so they are
    stated here, before anything is installed (user, 2026-09-12: *"if it's
    read only, then we should give the warning early rather than wait at the
    very end"*).

    A WARNING AND NOT A REFUSAL: the envs are worth installing either way, and
    the honest response to "your config root is read-only" is to let the person
    decide, not to refuse to install anything.  Questions that cannot be asked
    leave the config directory unseeded; a write that fails at the end is
    said there; either sets the exit code.

    ``True`` when something was printed.
    """
    from ..runtime_config import RuntimeConfigError
    from .initconfig import seeding_blockers
    problems = list(seeding_blockers())
    if projects is not None:
        # A TREE TYPED is checked as the seeding at the end will check it.
        try:
            initconfig.projects_setting(projects)
        except RuntimeConfigError as exc:
            problems.append(str(exc))
    asks = _questions_unaskable(auto_yes, projects)
    if asks:
        # The OTHER half, and the one that actually bites: the documented form
        # is `bootstrap` without `--yes`, and under nohup / CI / a batch step
        # there is no one to answer.
        problems.append(
            "there is no terminal to ask the install-time questions in ("
            + "; ".join(asks) + "), so the config directory is not seeded.  "
            "Pass --yes to take the detected defaults, or run this from a "
            "terminal.")
    if not problems:
        return False
    click.echo("", err=True)
    click.echo("=" * 70, err=True)
    click.echo("! the config directory will NOT be seeded at the end:",
               err=True)
    for line in problems:
        click.echo(f"    - {line}", err=True)
    click.echo("  The envs below still install, and doctor still runs.  This "
               "is said now rather than after the installs so you can decide.",
               err=True)
    click.echo("=" * 70, err=True)
    return True


@dataclass(frozen=True)
class _ConfigAnswers:
    """What `init-config` writes: the activation and its preamble, the
    projects tree, and which of them the person typed."""
    activation: "Optional[str]"
    preamble: "Optional[str]"
    projects: "Optional[Path]"
    typed: frozenset


def _config_answers(activation: "Optional[str]", auto_yes: bool,
                    conda_binary: "Optional[str]",
                    projects: "Optional[str]" = None) -> _ConfigAnswers:
    """Ask (unless told) what `init-config` writes -- `bootstrap` before
    anything is installed (`installation.md` § 2).

    The activation goes into ``molbuilder.json``'s ``env_init`` -- where this
    machine declares how a shell enters an environment here -- and the probe
    copies it into the record (`configuration.md` § 4)."""
    recommended, preamble = _recommended_activation(conda_binary)
    # WHAT THE PERSON TYPED replaces its one key in a file they wrote
    # (`configuration.md` § 3.2); what that file already declares is not
    # asked again.
    typed = frozenset(name for name, value in (("activation", activation),
                                               ("projects", projects))
                      if value is not None)
    declared = initconfig.declared_config()
    asks = initconfig.unanswered(declared, activation=activation,
                                 projects=projects)
    activation = activation or declared.activation
    if initconfig.ACTIVATION_QUESTION in asks:
        if auto_yes:
            activation = recommended
        else:
            click.echo("")
            click.echo("How does this machine enter a conda env?")
            # THE QUESTION'S OWN ORDER: the form that sources conda's hook
            # first, as it has always been offered (a workstation's).
            offered = sorted(ACTIVATION_ROWS, key=lambda r: not r.needs_hook)
            for number, row in enumerate(offered, 1):
                click.echo(f"  {number}) {row.words:<17}-- {row.menu}")
            numbers = [str(n) for n in range(1, len(offered) + 1)]
            choice = click.prompt(
                "Choice",
                default=numbers[[r.words for r in offered].index(recommended)],
                type=click.Choice(numbers), show_choices=False)
            activation = offered[int(choice) - 1].words
    form = activation_form(activation)
    if activation is not None and (form is None or not form.needs_hook):
        # The hook line is what makes the activation FUNCTION exist in a
        # non-interactive shell; a form that needs no hook would carry a
        # preamble that sources a file for no reason.
        preamble = None
    answered_projects = None
    if "projects" in typed or initconfig.PROJECTS_QUESTION in asks:
        answered_projects = _ask_projects_root(auto_yes, projects)
        if answered_projects is not None:
            # CHECKED NOW, before a file or a folder is written.
            initconfig.projects_setting(answered_projects)
    else:
        # Declared, so not asked -- and still SAID: where the tree is.
        from ..projects import projects_root_with_source
        click.echo(f"  {projects_root_with_source().describe()}")
    return _ConfigAnswers(activation, preamble, answered_projects, typed)


def _write_config(answers: _ConfigAnswers, probe: bool) -> None:
    """Seed the config directory with ``answers``, and report it."""
    try:
        _render_init_config(initconfig.init_config(
            answers.activation, answers.preamble, probe, answers.projects,
            typed=answers.typed))
    except RuntimeError as exc:
        # The blockers, as a sentence rather than a traceback (D1).  One catch,
        # because this is the one place `init_config` is called -- `bootstrap`
        # reaches it through here too, and its own `except Exception` then
        # records the failure and carries on, which is the behaviour a
        # forty-minute install needs.
        raise click.ClickException(str(exc)) from None


def _seed_config(activation: "Optional[str]", auto_yes: bool,
                 probe: bool, conda_binary: "Optional[str]",
                 projects: "Optional[str]" = None) -> None:
    """Ask (unless told), seed, report: `init-config`'s whole work."""
    _write_config(_config_answers(activation, auto_yes, conda_binary,
                                  projects), probe)


def _ask_projects_root(auto_yes: bool,
                       typed: "Optional[str]") -> "Optional[Path]":
    """Where the project tree goes -- asked, like activation, never detected.

    ``None`` means "leave `paths.projects` empty and take the default", which
    is the right answer on a workstation.  It is the WRONG answer on a cluster
    home with a quota or where the checkout is read-only, and install time is
    the one moment a person is thinking about it -- so this asks instead of
    silently choosing (user, 2026-09-12).

    Writability is REPORTED, not enforced: a path on a filesystem that is not
    mounted yet is a legitimate thing to declare.
    """
    from pathlib import Path as _Path
    from ..projects import projects_root_with_source
    if typed:
        return _Path(typed).expanduser()
    default = projects_root_with_source()
    if auto_yes:
        # Still PRINT it.  Taking the default silently is how a person ends up
        # believing the tree is somewhere it is not.
        click.echo(f"  {default.describe()}")
        return None
    import os as _os
    probe_at = default.path if default.path.exists() else default.path.parent
    writable = "writable" if _os.access(probe_at, _os.W_OK) else "NOT writable"
    click.echo("")
    click.echo("Where should the project tree live?")
    click.echo("  Calculations, decks and results go here.")
    click.echo(f"  default: {default.path}   ({writable})")
    click.echo("  Somewhere else is usual on a cluster -- a home with a "
               "quota, or scratch.")
    if not click.confirm("Keep the default", default=True):
        given = click.prompt("  Path for the project tree", type=str)
        return _Path(given).expanduser()
    return None


@envs_group.command(
    "init-config",
    short_help="seed the per-user config directory (molbuilder.json + record)")
@click.option("--projects", default=None, metavar="PATH",
              help="where the project tree lives -- written to "
                   "molbuilder.json as `paths.projects`, replacing what it "
                   "says.  Omitted, asked when the file does not say; with "
                   "--yes, the default (which is printed).")
@click.option("--activation", type=click.Choice(sorted(ACTIVATION_FORMS)),
              default=None,
              help="declare how this machine enters a conda env, instead of "
                   "being asked.  Written into molbuilder.json as `env_init` "
                   "-- the activation has no default; `jobset probe` copies "
                   "it into the record, and without it every prep for this "
                   "machine refuses.")
@click.option("--no-probe", "probe", flag_value=False, default=True,
              help=f"do not write {MACHINE_RECORD_FILE}; molbuilder's "
                   "`jobset probe --write` makes it later, copying "
                   "`env_init` into it.")
@click.option("--yes", "-y", "auto_yes", is_flag=True,
              help="take the recommended activation without asking.  The "
                   "value chosen is printed either way.")
def cmd_init_config(activation: "Optional[str]", probe: bool,
                    auto_yes: bool, projects: "Optional[str]") -> None:
    """Create the config directory and seed what a fresh machine cannot infer.

    \b
      <config dir>/                  0700 -- it holds secrets
      <config dir>/molbuilder.json   0600 -- your preferences: every
                                     section present and empty, each with a
                                     comment saying what it is for -- and
                                     `env_init`: how a shell enters a conda
                                     env here, which has no default and is
                                     asked
      <config dir>/secrets/          0700 + a README: the mode rule, the
                                     two kinds of credential in it and the
                                     function each is reached through
      <config dir>/environments/     0700 -- records for machines you prep FOR
      <config dir>/environment.json  this machine, probed -- carrying a
                                     copy of `env_init`
      <projects>/notebooks/examples/ molbuilder's example notebooks, the
                                     current version in place of the one
                                     there (``examples`` writes them alone)

    Two things are ASKED, never detected, because install time is the one
    moment the answer is known: how this machine enters a conda env, and where
    the project tree lives -- each only where molbuilder.json does not
    already say.  `--yes` takes both defaults and PRINTS them.

    **Idempotent.**  A file a person wrote is kept -- re-running prints what
    is there.  molbuilder's own two READMEs are rewritten when their text is
    out of date; a question molbuilder.json does not answer gains the answer
    given; a value typed here (--activation, --projects) replaces its one
    key, said as what it was and what it is now.  Run automatically at the
    end of ``bootstrap``.
    """
    click.echo(f"config directory: {config_dir()}")
    _seed_config(activation, auto_yes, probe,
                 get_capabilities().conda_binary, projects)
