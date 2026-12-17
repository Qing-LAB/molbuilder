"""L2 tests for the ``molbuilder.envs.builds`` source-build executor.

The executor never runs a real ELPA/ELSI/SIESTA build in tests --
that takes 35-45 min and needs CUDA + a GPU.  These tests exercise the
deterministic machinery around it: BuildSpec validation, sentinel
resume, template substitution, preflight reporting, --rebuild semantics,
and the activate.d hook content.

L4 (integration) coverage of the actual build run lives elsewhere and
is opt-in (needs hours + a GPU).  This file pins the unit-level
correctness so a refactor in builds.py surfaces immediately.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from molbuilder.diagnostics import DEFAULT_ENV_NAMES
from molbuilder.envs import builds as B
from molbuilder.envs.recipes import (
    BuildComponent, BuildSpec, recipe_by_name,
)
from support.tooling import needs

#: The recipe a source build's checks run for, named in every fix they print.
_SOURCE_BUILT = DEFAULT_ENV_NAMES["siesta-gpu"]


pytestmark = pytest.mark.module


# --------------------------------------------------------------------- #
#  Fixtures                                                              #
# --------------------------------------------------------------------- #


@pytest.fixture
def siesta_gpu_spec() -> BuildSpec:
    recipe = recipe_by_name("molbuilder-siesta-gpu")
    assert recipe is not None and recipe.build_spec is not None
    return recipe.build_spec


@pytest.fixture
def fake_probe(tmp_path) -> B.ToolchainProbe:
    """A deterministic ToolchainProbe for the template tests."""
    return B.ToolchainProbe(
        env_prefix=str(tmp_path / "env"),
        cuda_home="/usr/local/cuda",
        cuda_version="12.5.40",
        cuda_compute_cap="8.0",
        gcc_version="14.2.0",
        openmpi_version="5.0.5",
        jobs=8,
    )


@pytest.fixture
def tiny_spec() -> BuildSpec:
    """A minimal BuildSpec for testing executor machinery without
    pulling in the full siesta-gpu recipe."""
    a = BuildComponent(
        name="a",
        repo_url="https://example.com/a.git",
        ref="v1",
        configure_argv=("cmake", "-S", "{src}", "-B", "{build}",
                        "-DCMAKE_INSTALL_PREFIX={install}"),
        build_argv=("cmake", "--build", "{build}", "-j", "{jobs}"),
        install_argv=("cmake", "--install", "{build}"),
    )
    b = BuildComponent(
        name="b",
        repo_url="https://example.com/b.git",
        ref="v2",
        configure_argv=("cmake", "-S", "{src}", "-B", "{build}",
                        "-DA_DIR={dep_a}"),
        build_argv=("cmake", "--build", "{build}"),
        install_argv=("cmake", "--install", "{build}"),
    )
    return BuildSpec(
        artifact_subdir="tiny-stack",
        components=(a, b),
        cuda_required=False,
    )


# --------------------------------------------------------------------- #
#  BuildSpec validation                                                  #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("subdir", [
    "stack/../../..",   # several segments: the env's own parent
    "..",               # one segment, leading dot: the env itself
])
def test_buildspec_rejects_unsafe_artifact_subdir(subdir):
    """artifact_subdir must be a single path segment, not starting with a
    dot, so it can't escape $CONDA_PREFIX/opt/.  THE FAILURE IT STOPS:
    `envs clean --yes` removes the folder under opt/ it names, and each row
    names one outside it -- the rule's two halves, a slash and a leading
    dot, one row each."""
    c = BuildComponent(
        name="a", repo_url="x", ref="v",
        configure_argv=(), build_argv=(), install_argv=(),
    )
    with pytest.raises(ValueError):
        BuildSpec(artifact_subdir=subdir, components=(c,))


# --------------------------------------------------------------------- #
#  Component dependency ordering                                         #
# --------------------------------------------------------------------- #


def test_siesta_gpu_components_in_dependency_order(siesta_gpu_spec):
    """SIESTA links the others, so it is built last.  Only that is
    asserted -- the order among the rest is a judgement call, not a
    dependency.  ELSI is a SIESTA submodule (per SIESTA 5.4 INSTALL.md),
    not a component."""
    names = [c.name for c in siesta_gpu_spec.components]
    assert names[-1] == "siesta"   # siesta links the others


def test_downstream_components_walks_chain(siesta_gpu_spec):
    """Asking to rebuild a component implies rebuilding everything
    AFTER it in the list.

    Positionally, and deliberately: `downstream_components` has no
    dependency graph to consult, so "downstream" means "later", not
    "linked it".  recipes.py picks the component order with that in
    mind -- the cheap component goes second so a rebuild of the
    expensive one drags seconds rather than the reverse dragging
    minutes."""
    names = tuple(c.name for c in siesta_gpu_spec.components)
    assert B.downstream_components(siesta_gpu_spec, names[0]) == names
    assert B.downstream_components(siesta_gpu_spec, "siesta") \
        == ("siesta",)


# --------------------------------------------------------------------- #
#  Sentinel round-trip                                                   #
# --------------------------------------------------------------------- #


def _one_component_spec(verify_argv=()):
    a = BuildComponent(
        name="a", repo_url="https://example.com/a.git", ref="v1",
        configure_argv=("cmake", "-S", "{src}", "-B", "{build}"),
        build_argv=("cmake", "--build", "{build}"),
        install_argv=("cmake", "--install", "{build}"),
        verify_argv=verify_argv,
    )
    return BuildSpec(artifact_subdir="tiny", components=(a,),
                     cuda_required=False)


def _quiet_preflight(monkeypatch):
    monkeypatch.setattr(B, "preflight", lambda *a, **k: B.PreflightReport(
        errors=(), warnings=(), info=()))


def test_a_resume_skips_the_phases_whose_sentinel_exists(tmp_path, monkeypatch):
    """A sentinel's EXISTENCE is the whole record: the phase that left one is
    not run again, the phases without one are.  Asserted through
    `run_build_spec`, with the door faked, so the loop that honours it is
    reached; the executor's rule and the test's are the same one:
    `sentinel.exists()`.
    """
    spec = _one_component_spec()
    env_prefix = str(tmp_path / "env")
    os.makedirs(env_prefix)
    paths = B.resolve_paths(spec, env_prefix)
    done_before = paths.sentinel("a", "configure")
    done_before.parent.mkdir(parents=True)
    done_before.touch()
    _quiet_preflight(monkeypatch)
    entered = []

    def fake_door(argv, prefix, **kw):
        entered.append(tuple(argv))
        return (0, "")

    monkeypatch.setattr(B, "dispatch_into_env", fake_door)

    result = B.run_build_spec(spec, env_prefix, conda_binary="/m",
                              skip_network_check=True, recipe=_SOURCE_BUILT)

    by_phase = {r.step.phase: r.status for r in result.steps}
    assert by_phase["configure"] == "skip"
    assert {by_phase[p] for p in ("clone", "build", "install")} == {"ok"}
    assert not any("-S" in argv for argv in entered), (
        "the configure phase ran although its sentinel was present")
    # ...and every phase that ran left its own marker for the next resume.
    for phase in ("clone", "build", "install"):
        assert paths.sentinel("a", phase).exists(), phase


def test_the_presence_gate_asks_the_installed_binary_through_the_door(
        tmp_path, monkeypatch):
    """A component whose installed binary answers its verify command is done,
    whatever its sentinels say -- and it is asked THROUGH THE DOOR, under the
    same environment the verify phase runs in (M1, K-L4).

    The verify command here is ``false``: run bare, it fails and the phases
    run; answered by the door, the
    component is skipped whole.  So a gate that stops going through the door
    turns this test red by itself.
    """
    spec = _one_component_spec(verify_argv=("false",))
    env_prefix = str(tmp_path / "env")
    os.makedirs(env_prefix)
    paths = B.resolve_paths(spec, env_prefix)
    paths.component_install("a").mkdir(parents=True)
    _quiet_preflight(monkeypatch)
    entered = []

    def fake_door(argv, prefix, **kw):
        entered.append((tuple(argv), prefix))
        return (0, "")

    monkeypatch.setattr(B, "dispatch_into_env", fake_door)

    result = B.run_build_spec(spec, env_prefix, conda_binary="/m",
                              skip_network_check=True, recipe=_SOURCE_BUILT)

    assert {r.status for r in result.steps} == {"skip"}, [
        (r.step.phase, r.status) for r in result.steps]
    (argv, prefix), = entered
    assert prefix == env_prefix
    assert argv == B.conda_run_prefix_argv("/m", env_prefix, "false")


# --------------------------------------------------------------------- #
#  Template substitution                                                 #
# --------------------------------------------------------------------- #


def test_template_substitution_in_plan(tiny_spec, fake_probe, tmp_path):
    """Plan step argv must have ``{src}`` / ``{build}`` / ``{install}`` /
    ``{dep_a}`` / ``{jobs}`` resolved to real paths + integers."""
    paths = B.resolve_paths(tiny_spec, str(tmp_path / "env"))
    steps = B.plan_build_spec(tiny_spec, paths, fake_probe)
    # Find b's configure step and ensure {dep_a} is resolved
    cfg = [s for s in steps if s.component == "b" and s.phase == "configure"]
    assert len(cfg) == 1
    argv_joined = " ".join(cfg[0].argv)
    assert "{dep_a}" not in argv_joined, "dep_a not substituted"
    assert "tiny-stack/a" in argv_joined  # install dir for `a`
    # a's build phase uses {jobs}
    b_step = [s for s in steps if s.component == "a" and s.phase == "build"]
    assert any(token == "8" for token in b_step[0].argv), (
        f"{{jobs}} should resolve to 8: {b_step[0].argv}"
    )


def test_activate_hook_uses_literal_conda_prefix(siesta_gpu_spec, fake_probe):
    """Per the 2026-06-15 design correction: no install-time path in the
    activate hook.  Its layout placeholders are filled with the literal
    ``$CONDA_PREFIX`` root, so the hook stays valid if the env is moved.
    No ``/usr/local/cuda`` paths -- the toolkit ships in the env's lib."""
    rendered = B.render_activate_hook(siesta_gpu_spec)
    # Literal $CONDA_PREFIX, not the install-time-resolved /tmp/env path
    assert '"$CONDA_PREFIX/opt/siesta-gpu-stack/siesta/bin"' in rendered
    assert '"$CONDA_PREFIX/lib"' in rendered
    # System CUDA path must NOT appear
    assert "/usr/local/cuda" not in rendered
    # Install-time prefix must NOT be baked in either
    assert "/tmp/env/opt/siesta-gpu-stack" not in rendered


def test_a_hook_naming_a_component_the_build_lacks_is_refused(
        siesta_gpu_spec):
    """A hook's folders are the build's own layout filled into its
    placeholders (`ops/installation.md` § 6.4), so a hook naming a
    component the build
    does not have -- one renamed since -- is refused, naming the ones it
    has.  THE SILENT FAILURE: the build installs SIESTA to its new folder
    while the hook puts the old one on PATH, and SIESTA is not found in
    the env."""
    import dataclasses
    spec = dataclasses.replace(
        siesta_gpu_spec,
        activate_hook='export PATH="{dep_siesta_old}/bin${PATH:+:}${PATH}"\n')
    with pytest.raises(ValueError, match=r"dep_siesta_old.*dep_siesta"):
        B.render_activate_hook(spec)


def test_template_substitution_rejects_unknown_placeholder(
        siesta_gpu_spec, fake_probe, tmp_path):
    """A typo in a template placeholder must surface, not silently
    produce a broken argv."""
    bad = BuildComponent(
        name="bad", repo_url="x", ref="v",
        configure_argv=("cmake", "{not_a_real_placeholder}"),
        build_argv=(), install_argv=(),
    )
    spec = BuildSpec(artifact_subdir="bs", components=(bad,))
    with pytest.raises(ValueError, match="unknown placeholder"):
        B.plan_build_spec(spec, B.resolve_paths(spec, str(tmp_path / "env")),
                          fake_probe)


# --------------------------------------------------------------------- #
#  CUDA <-> gcc compatibility                                            #
# --------------------------------------------------------------------- #


def test_cuda_13_with_gcc_14_is_ok(tmp_path):
    """The default pair is gcc 14 + CUDA 13.x (the recipe's cuda-version
    pin); preflight passes."""
    probe = B.ToolchainProbe(
        env_prefix=str(tmp_path), cuda_home=str(tmp_path),
        cuda_version="13.0.0", cuda_compute_cap="8.0",
        gcc_version="14.2.0", openmpi_version="5.0.5", jobs=8,
    )
    assert B.check_cuda_gcc_compat(probe, recipe=_SOURCE_BUILT) is None


def test_cuda_128_with_gcc_14_is_ok(tmp_path):
    """CUDA 12.8+ also supports gcc 14."""
    probe = B.ToolchainProbe(
        env_prefix=str(tmp_path), cuda_home=str(tmp_path),
        cuda_version="12.8.0", cuda_compute_cap="8.0",
        gcc_version="14.2.0", openmpi_version="5.0.5", jobs=8,
    )
    assert B.check_cuda_gcc_compat(probe, recipe=_SOURCE_BUILT) is None


def test_cuda_127_with_gcc_14_is_rejected(tmp_path):
    """CUDA 12.0-12.7 caps at gcc 13; gcc 14 is rejected."""
    probe = B.ToolchainProbe(
        env_prefix=str(tmp_path), cuda_home=str(tmp_path),
        cuda_version="12.7.0", cuda_compute_cap="8.0",
        gcc_version="14.2.0", openmpi_version="5.0.5", jobs=8,
    )
    err = B.check_cuda_gcc_compat(probe, recipe=_SOURCE_BUILT)
    assert err is not None
    assert "13" in err  # recommends gcc 13
    assert "MOLBUILDER_GCC" in err  # tells user the override env var


def test_cuda_11_with_gcc_14_is_rejected(tmp_path):
    """CUDA 11.x caps at gcc 11; gcc 14 is rejected with clear hint."""
    probe = B.ToolchainProbe(
        env_prefix=str(tmp_path), cuda_home=str(tmp_path),
        cuda_version="11.8.0", cuda_compute_cap="8.0",
        gcc_version="14.2.0", openmpi_version="5.0.5", jobs=8,
    )
    err = B.check_cuda_gcc_compat(probe, recipe=_SOURCE_BUILT)
    assert err is not None
    assert "11" in err and "MOLBUILDER_GCC" in err


def _pairing(tmp_path, monkeypatch):
    """CUDA 11.8 beside gcc 14: the pairing the toolkit refuses."""
    return B.preflight(recipe_by_name(_SOURCE_BUILT).build_spec, B.ToolchainProbe(
        env_prefix=str(tmp_path), cuda_home=str(tmp_path),
        cuda_version="11.8.0", cuda_compute_cap="8.0",
        gcc_version="14.2.0", openmpi_version="5.0.5", jobs=8),
        None, recipe=_SOURCE_BUILT, check_network=False).errors


def _sysroot(tmp_path, monkeypatch):
    """An env's C library newer than the host's."""
    import molbuilder.envs.abi as A
    monkeypatch.setattr(A, "_detect_host_glibc", lambda: (2, 28))
    _write_sysroot(tmp_path, "2.39")
    return B.preflight(recipe_by_name(_SOURCE_BUILT).build_spec,
                       _abi_probe(tmp_path), str(tmp_path),
                       recipe=_SOURCE_BUILT, check_network=False).errors


def _no_nvcc(tmp_path, monkeypatch):
    """An env that exists and holds no CUDA compiler."""
    (tmp_path / "conda-meta").mkdir()
    probe = B.ToolchainProbe(env_prefix=str(tmp_path), cuda_home=None,
                             cuda_version=None, cuda_compute_cap="8.0",
                             gcc_version="14.3.0", openmpi_version="5.0.10",
                             jobs=8)
    return B.preflight(recipe_by_name(_SOURCE_BUILT).build_spec, probe,
                       str(tmp_path), recipe=_SOURCE_BUILT,
                       check_network=False).errors


def _no_manager(tmp_path, monkeypatch):
    """`install <recipe> --dry-run` on a machine with no package manager."""
    from click.testing import CliRunner
    from molbuilder.diagnostics import set_capabilities
    from support.machines import snapshot
    from molbuilder.envs._cli import envs_group
    set_capabilities(snapshot(manager=None))
    result = CliRunner().invoke(envs_group, ["install", _SOURCE_BUILT,
                                             "--dry-run"])
    assert result.exit_code == 2, result.output
    return [result.output]


#: (the check, what it says): every fix the install checks print names the
#: recipe it was checked for, through the checks a source build's install
#: runs -- `ops/installation.md` § 2: every problem ends with its exact fix
#: command.
NAMED_FIX_ROWS = [("the CUDA and gcc pairing", _pairing),
                  ("the sysroot above the host's C library", _sysroot),
                  ("no CUDA compiler in the env", _no_nvcc),
                  ("no package manager to install with", _no_manager)]


@pytest.mark.parametrize("check, said", NAMED_FIX_ROWS,
                         ids=[r[0] for r in NAMED_FIX_ROWS])
def test_a_printed_fix_names_the_recipe(tmp_path, monkeypatch, check, said):
    """THE SILENT FAILURE: `install <recipe> --clean` printed literally --
    pasted, the shell reads `<recipe` as a redirect from a file named
    `recipe`."""
    text = "\n".join(said(tmp_path, monkeypatch))
    assert f"install {_SOURCE_BUILT}" in text, text


def test_detect_cuda_home_prefers_env_over_system(tmp_path, monkeypatch):
    """Per the 2026-06-15 design correction: CUDA toolkit lives in
    the env (conda-installed cuda-nvcc).  The detector must find
    that nvcc first, before any /usr/local/cuda legacy install."""
    env = tmp_path / "env"
    (env / "bin").mkdir(parents=True)
    (env / "bin" / "nvcc").write_text("#!/bin/sh\necho fake nvcc\n")
    (env / "bin" / "nvcc").chmod(0o755)
    # Even if $CUDA_HOME is set to a different path, the env wins.
    monkeypatch.setenv("CUDA_HOME", "/usr/local/cuda")
    result = B._detect_cuda_home(str(env))
    assert result == str(env), (
        f"env's nvcc must win over $CUDA_HOME; got {result!r}"
    )


def test_no_cuda_no_gcc_is_silent(tmp_path):
    """When CUDA or gcc is undetected, this check returns None.
    The presence-required gate is handled elsewhere (preflight)."""
    probe = B.ToolchainProbe(
        env_prefix=str(tmp_path), cuda_home=None,
        cuda_version=None, cuda_compute_cap=None,
        gcc_version=None, openmpi_version=None, jobs=8,
    )
    assert B.check_cuda_gcc_compat(probe, recipe=_SOURCE_BUILT) is None


# --------------------------------------------------------------------- #
#  Disk + network preflight                                              #
# --------------------------------------------------------------------- #


def test_check_disk_reminds_and_never_refuses(tmp_path, monkeypatch):
    """There is no threshold, and no error -- only a reminder (user,
    2026-09-12: *"it is hard to gauge... So I wouldn't really bother that.  We
    just remind user that you need to make sure you have enough free space."*).

    The reference is this machine's own largest env, doubled -- a scale, not a
    requirement.  **It reminds either way**: a rule that speaks only below a
    number IS a threshold, whatever the docstring says.  With no reference at all it still reminds,
    because "make sure you have room" is true with or without a figure.
    Every size in it is said in the one spelling of a size
    (`units.size_words`), as `envs clean` says the same envs' sizes.
    """
    class FakeUsage:
        def __init__(self, free_gib):
            self.total = 10_000 * 1024 ** 3
            self.used = 0
            self.free = int(free_gib * 1024 ** 3)

    # Plenty of room against a 4 GB reference: it still says what it
    # measured.
    monkeypatch.setattr("shutil.disk_usage", lambda p: FakeUsage(500))
    free, msg = B.check_disk(str(tmp_path), reference_bytes=4 * 1024 ** 3)
    assert free == 500 * 1024 ** 3
    assert msg is not None, "silence above a number is a threshold"
    assert "500.0 GB free" in msg, msg

    # Tight against the same reference: the same reminder, naming both numbers
    # and disclaiming itself.  And NOT an error -- there is no error to return.
    monkeypatch.setattr("shutil.disk_usage", lambda p: FakeUsage(5))
    free, msg = B.check_disk(str(tmp_path), reference_bytes=4 * 1024 ** 3)
    assert msg is not None
    assert "4.0 GB" in msg and "8.0 GB" in msg, msg
    assert "NOT a requirement" in msg, msg

    # No reference to offer: still reminds, just without a figure.
    free, msg = B.check_disk(str(tmp_path), reference_bytes=None)
    assert msg is not None and "make sure you have enough space" in msg, msg


def test_disk_is_never_a_preflight_WARNING_either(tmp_path, monkeypatch,
                                                 tiny_spec):
    """A reminder that always fires must not be a question.

    `_build_callbacks` turns `warnings` into *"Proceed despite warnings?"*, so
    landing the disk reminder there would let a derived number gate the
    install.  It is `info`: a line to read, not a decision to make.
    """
    class FakeUsage:
        def __init__(self, free_gib=2.0):
            self.total = 10_000 * 1024 ** 3
            self.used = 0
            self.free = int(free_gib * 1024 ** 3)

    monkeypatch.setattr("shutil.disk_usage", lambda p: FakeUsage())
    env_prefix = tmp_path / "envs" / "env"
    env_prefix.mkdir(parents=True)
    probe = B.probe_toolchain(str(env_prefix))
    report = B.preflight(tiny_spec, probe, str(env_prefix),
                         check_network=False, recipe=_SOURCE_BUILT)

    joined = " ".join(report.warnings) + " ".join(report.errors)
    assert "GB free" not in joined, (
        f"the disk reminder is gating the install:\n{report.warnings}")
    assert any("GB free" in line for line in report.info), report.info


def test_disk_is_never_a_preflight_ERROR(tmp_path, monkeypatch, tiny_spec):
    """Low disk must not stop a build.  It did, below a hard-coded 30 GB.

    The whole-report assertion matters more than the message: `preflight` puts
    strings in `errors` (hard stop) or `warnings` (confirmable), and the defect
    was the bucket, not the wording.
    """
    class FakeUsage:
        def __init__(self):
            self.total = 10_000 * 1024 ** 3
            self.used = 0
            self.free = 1 * 1024 ** 3          # 1 GB -- would have refused
    monkeypatch.setattr("shutil.disk_usage", lambda p: FakeUsage())
    env_prefix = tmp_path / "envs" / "env"
    env_prefix.mkdir(parents=True)
    probe = B.probe_toolchain(str(env_prefix))
    report = B.preflight(tiny_spec, probe, str(env_prefix),
                         check_network=False, recipe=_SOURCE_BUILT)
    assert not any("free" in e or "GB" in e for e in report.errors), (
        f"disk put a hard stop in errors: {report.errors}")


def test_check_disk_handles_missing_path():
    """Unreachable path returns (None, warning)."""
    free, msg = B.check_disk("/this/path/should/never/exist")
    assert free is None
    assert msg is not None


# --------------------------------------------------------------------- #
#  PreflightReport shape                                                 #
# --------------------------------------------------------------------- #


def test_preflight_report_separates_errors_warnings_info(tmp_path,
                                                         monkeypatch):
    """The three buckets do different things: errors halt, warnings
    confirm, info shows.  They must never blur."""
    spec = recipe_by_name("molbuilder-siesta-gpu").build_spec
    # Fake env: has a conda-meta dir but no nvcc, so the env-side
    # toolkit error fires.  Also fake nvidia-smi away so the host-side
    # error fires.
    (tmp_path / "conda-meta").mkdir()
    monkeypatch.setattr("shutil.which",
                        lambda name: None if name in ("nvidia-smi", "nvcc")
                        else f"/usr/bin/{name}")
    probe = B.ToolchainProbe(
        env_prefix=str(tmp_path), cuda_home=None,
        cuda_version=None, cuda_compute_cap=None,
        gcc_version="14.2.0", openmpi_version="5.0.5", jobs=8,
    )
    report = B.preflight(spec, probe, str(tmp_path),
                         check_network=False, recipe=_SOURCE_BUILT)
    assert isinstance(report, B.PreflightReport)
    # No CUDA toolkit + no driver -> at least one error mentions
    # "driver" or "nvcc" (the two failure modes after the split).
    err_text = " ".join(report.errors).lower()
    assert ("driver" in err_text or "nvcc" in err_text), report.errors
    # Info must contain gcc + jobs lines regardless of CUDA status
    info_joined = "\n".join(report.info)
    assert "gcc" in info_joined and "14.2.0" in info_joined
    assert "Build concurrency" in info_joined


def test_format_preflight_report_includes_all_sections(tmp_path):
    """The text formatter must show info + warnings + errors all in
    one render so users see everything in one screen."""
    report = B.PreflightReport(
        info=("CUDA toolkit 12.5",),
        warnings=("sm_80 fallback",),
        errors=("disk full",),
    )
    out = B.format_preflight_report(report)
    assert "CUDA toolkit 12.5" in out
    assert "sm_80 fallback" in out
    assert "disk full" in out


# --------------------------------------------------------------------- #
#  Preflight <-> ABI contract seam                                       #
# --------------------------------------------------------------------- #
#
# The unit-level rules live in tests/test_envs_abi.py.  What is tested
# here is only the WIRING: does preflight read the contract, and does it
# put a violation in the right bucket.


def _abi_probe(tmp_path):
    return B.ToolchainProbe(
        env_prefix=str(tmp_path), cuda_home=str(tmp_path),
        cuda_version="13.3", cuda_compute_cap="8.0",
        gcc_version="14.3.0", openmpi_version="5.0.10", jobs=8,
    )


def _write_sysroot(tmp_path, version):
    meta = tmp_path / "conda-meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / f"sysroot_linux-64-{version}-h0_0.json").write_text(
        json.dumps({"name": "sysroot_linux-64", "version": version}))


def test_preflight_reports_both_sides_of_the_abi_contract(tmp_path,
                                                          monkeypatch):
    """The pair of numbers is what makes a later build failure legible,
    so it is shown whether or not a rule fired."""
    recipe = recipe_by_name("molbuilder-siesta-gpu")
    _write_sysroot(tmp_path, "2.17")
    report = B.preflight(recipe.build_spec, _abi_probe(tmp_path),
                         str(tmp_path), check_network=False, recipe=_SOURCE_BUILT)
    info = "\n".join(report.info)
    assert "Host glibc" in info
    assert "Env sysroot" in info and "2.17" in info


def test_preflight_errors_when_the_sysroot_outranks_the_host_glibc(
        tmp_path, monkeypatch):
    """The regression.  A 2.39 sysroot on a 2.28 host must stop the
    build HERE, with the numbers named -- not five steps later inside
    ELPA's configure with a message that never mentions glibc."""
    import molbuilder.envs.abi as A
    monkeypatch.setattr(A, "_detect_host_glibc", lambda: (2, 28))
    recipe = recipe_by_name("molbuilder-siesta-gpu")
    _write_sysroot(tmp_path, "2.39")
    report = B.preflight(recipe.build_spec, _abi_probe(tmp_path),
                         str(tmp_path), check_network=False, recipe=_SOURCE_BUILT)
    # It must land in errors, not warnings: the build cannot
    # succeed, so confirming past it would waste the user's time.
    assert any("2.39" in e and "2.28" in e for e in report.errors), report.errors


def test_preflight_is_silent_on_the_pinned_default(tmp_path, monkeypatch):
    """The shipped pin must not trip its own check on a realistic host."""
    import molbuilder.envs.abi as A
    monkeypatch.setattr(A, "_detect_host_glibc", lambda: (2, 28))
    recipe = recipe_by_name("molbuilder-siesta-gpu")
    _write_sysroot(tmp_path, "2.17")
    report = B.preflight(recipe.build_spec, _abi_probe(tmp_path),
                         str(tmp_path), check_network=False, recipe=_SOURCE_BUILT)
    # THE HOST'S glibc NAMED is what a violation says (the sibling test's
    # numbers); the prose around it is free to change (`abi.Finding`).
    named = [line for line in report.errors + report.warnings
             if "2.28" in line]
    assert named == [], named


# --------------------------------------------------------------------- #
#  run_build_spec: preflight short-circuit                               #
# --------------------------------------------------------------------- #


def test_run_build_short_circuits_on_preflight_error(tmp_path, monkeypatch):
    """When preflight raises errors, run_build_spec returns
    succeeded=False with NO subprocess invoked (no sentinels written,
    no build dir created)."""
    spec = recipe_by_name("molbuilder-siesta-gpu").build_spec
    env_prefix = str(tmp_path / "env")
    os.makedirs(env_prefix)
    # THE ERROR IS INJECTED, not hoped for: measured 2026-09-12, the gpu spec
    # on a fake prefix yields NO preflight errors -- missing CUDA and a
    # missing driver are warnings.
    monkeypatch.setattr(B, "preflight", lambda *a, **k: B.PreflightReport(
        errors=("injected: preflight refused",), warnings=(), info=()))
    result = B.run_build_spec(
        spec, env_prefix,
        conda_binary="/bin/false",   # would fail if called
        skip_network_check=True,
     recipe=_SOURCE_BUILT)
    assert result.succeeded is False
    assert result.preflight_errors  # non-empty
    assert result.steps == ()        # no phases executed
    # No artifact dirs created (preflight aborted before paths)
    assert not (Path(env_prefix) / "opt" / "siesta-gpu-stack").exists()


def test_run_build_actually_REACHES_a_phase(tmp_path, monkeypatch):
    """Execution must get past the phase call.  It could not, for four commits.

    `5ef047a0` deleted `conda_binary` from `_run_build_phase` as dead -- it is,
    the wrapper activates the prefix with bash -- and left `run_build_spec`
    still passing it, so every source build raised
    `TypeError: _run_build_phase() got an unexpected keyword argument
    'conda_binary'` at its first phase.

    NOTHING CAUGHT IT because no test ever reached that line: the only one that
    tried asserted a preflight short-circuit, and preflight obliged -- on a
    missing CUDA toolkit, or on the hard-coded 30 GB disk gate.  Removing that
    gate on 2026-09-12 is what exposed the crash.  So this test exists to cross
    the line itself, with a phase that cannot fail for any other reason: an
    empty argv, and a report with no errors.
    """
    a = BuildComponent(
        name="a", repo_url="https://example.com/a.git", ref="v1",
        configure_argv=(), build_argv=(), install_argv=(),
    )
    spec = BuildSpec(artifact_subdir="tiny", components=(a,),
                     cuda_required=False)
    env_prefix = str(tmp_path / "env")
    os.makedirs(env_prefix)
    monkeypatch.setattr(B, "preflight", lambda *a, **k: B.PreflightReport(
        errors=(), warnings=(), info=()))

    result = B.run_build_spec(
        spec, env_prefix,
        conda_binary="/bin/false",
        skip_network_check=True,
     recipe=_SOURCE_BUILT)
    # Whether the fake phases pass is not the point; that the executor got to
    # them without a TypeError is.
    assert result.steps, (
        "no phase was executed at all -- the executor did not reach "
        f"_run_build_phase.  preflight_errors={result.preflight_errors}")


def test_run_build_calls_on_warnings_callback(tmp_path, monkeypatch):
    """Non-fatal warnings invoke the callback; returning False aborts."""
    # Use the tiny spec to bypass CUDA + network preflights cleanly.
    a = BuildComponent(
        name="a", repo_url="https://example.com/a.git", ref="v1",
        configure_argv=(), build_argv=(), install_argv=(),
    )
    spec = BuildSpec(artifact_subdir="tiny", components=(a,),
                     cuda_required=False)
    env_prefix = str(tmp_path / "env")
    os.makedirs(env_prefix)
    # Inject a fake warning via monkeypatching preflight
    monkeypatch.setattr(B, "preflight", lambda *a, **k: B.PreflightReport(
        errors=(), warnings=("fake warning",), info=("info line",),
    ))
    seen = []
    result = B.run_build_spec(
        spec, env_prefix,
        conda_binary="/bin/false",
        on_warnings=lambda r: (seen.append(r), False)[1],
        skip_network_check=True,
     recipe=_SOURCE_BUILT)
    assert seen and seen[0].warnings == ("fake warning",)
    assert result.succeeded is False
    assert any("declined" in e for e in result.preflight_errors)


# --------------------------------------------------------------------- #
#  Build-env isolation: subprocess env sanitizer                         #
# --------------------------------------------------------------------- #
#
# build_subprocess_env strips environment variables that would let a
# user's parent shell leak system MPI / system CUDA / system compiler
# flags into the conda build.  These tests pin that contract: every
# leakage vector is named explicitly so a refactor that drops a var
# from _LEAKAGE_ENV_VARS surfaces immediately.


#: A PARENT SHELL'S BUILD SETTINGS, the ways the host's MPI, CUDA, compilers
#: and libraries reach into the env's build: by name, each family under the
#: line it misleads; and by the prefix of an MPI runtime's or a scheduler's
#: own variables.
_LEAKING_SHELLS = [
    dict(name="by name", env={
        # the linker: libmpi.so resolved against the system's
        "LD_LIBRARY_PATH": "/usr/lib/x86_64-linux-gnu",
        "LIBRARY_PATH": "/opt/openmpi/lib",
        "LD_RUN_PATH": "/usr/local/lib",
        "LD_PRELOAD": "/usr/lib/libwrap.so",
        # the compiler's headers: the system's mpi.h / cuda.h
        "CPATH": "/usr/include/openmpi",
        "C_INCLUDE_PATH": "/usr/include/openmpi",
        "CPLUS_INCLUDE_PATH": "/usr/include",
        "OBJC_INCLUDE_PATH": "/usr/include",
        "OBJCPLUS_INCLUDE_PATH": "/usr/include",
        # flags on every compile and link
        "CFLAGS": "-I/usr/include/openmpi -L/usr/lib/openmpi",
        "CXXFLAGS": "-I/usr/include/openmpi",
        "FFLAGS": "-I/usr/include/openmpi",
        "LDFLAGS": "-L/usr/lib/openmpi",
        "CPPFLAGS": "-D_GNU_SOURCE",
        "F90FLAGS": "-I/opt/something",
        # the compilers themselves, over what conda's activate.d sets
        "CC": "/usr/bin/gcc",
        "CXX": "/usr/bin/g++",
        "FC": "/usr/bin/gfortran",
        "F77": "/usr/bin/gfortran",
        "F90": "/usr/bin/gfortran",
        "AR": "/usr/bin/ar",
        "LD": "/usr/bin/ld",
        # where cmake's FindMPI looks
        "MPI_HOME": "/usr/lib/x86_64-linux-gnu/openmpi",
        "MPI_ROOT": "/opt/openmpi",
        "MPICC": "/usr/bin/mpicc",
        "MPICXX": "/usr/bin/mpicxx",
        "MPIFORT": "/usr/bin/mpifort",
        "MPI_INCLUDE": "/usr/include/openmpi",
        "MPIEXEC": "/usr/bin/mpiexec",
        # the CUDA toolkit, over the env's cuda-nvcc
        "CUDA_HOME": "/usr/local/cuda",
        "CUDA_PATH": "/opt/cuda",
        "CUDA_ROOT": "/usr/local/cuda-11.8",
        "CUDADIR": "/usr/local/cuda",
        "CUDAToolkit_ROOT": "/usr/local/cuda",
        "NVCC": "/usr/local/cuda/bin/nvcc",
        "NVCCFLAGS": "-arch=sm_70",
        "CUDAFLAGS": "-O3",
        # where cmake's FindBLAS / FFTW / HDF5 / ... look
        "BLAS": "openblas",
        "BLAS_LIBS": "-lopenblas",
        "LAPACK_LIBS": "-llapack",
        "MKLROOT": "/opt/intel/mkl",
        "OPENBLAS_DIR": "/opt/openblas",
        "FFTW_ROOT": "/opt/fftw",
        "HDF5_ROOT": "/opt/hdf5",
        "NETCDF_ROOT": "/opt/netcdf",
        "SCALAPACK_ROOT": "/opt/scalapack",
        "LIBXC_ROOT": "/opt/libxc",
    }),
    dict(name="by prefix: an MPI runtime's and a scheduler's own", env={
        "OMPI_MCA_btl": "tcp,self",
        "OMPI_ALLOW_RUN_AS_ROOT": "1",
        "MPICH_ALLOC_MEM_PG_SZ": "huge",
        "I_MPI_ROOT": "/opt/intel",
        "PMI_RANK": "0",
        "PMIX_VERSION": "4.2.0",
        "SLURM_JOB_ID": "12345",
    }),
]


@pytest.mark.parametrize("shell", _LEAKING_SHELLS,
                         ids=[s["name"] for s in _LEAKING_SHELLS])
def test_a_parent_shells_build_settings_never_reach_the_build(shell):
    """`build_subprocess_env` hands the build the parent shell's environment
    without what would let the host's MPI, CUDA, compilers or libraries into
    the env's own build -- each by name, or by its family's prefix -- and
    keeps ``PATH``.  THE SILENT FAILURE: a build that compiles against the
    system's headers or links its libmpi, finishes, and fails at a run."""
    sanitized = B.build_subprocess_env({"PATH": "/usr/bin", **shell["env"]})
    assert "PATH" in sanitized
    leaked = sorted(set(shell["env"]) & set(sanitized))
    assert not leaked, f"build_subprocess_env passed on {leaked}"


def test_preserves_innocuous_env_vars():
    """Variables NOT on the leakage lists (HOME, USER, LANG, TERM,
    PATH, TMPDIR, plus arbitrary user vars) must survive the sanitize
    so conda + git + etc. work normally."""
    base = {
        "PATH": "/usr/bin",
        "HOME": "/home/u",
        "USER": "u",
        "LOGNAME": "u",
        "LANG": "en_US.UTF-8",
        "LC_ALL": "C",
        "TERM": "xterm-256color",
        "TMPDIR": "/tmp",
        "SHELL": "/bin/bash",
        "EDITOR": "vim",
        "PYTHONPATH": "",  # arbitrary user var
    }
    sanitized = B.build_subprocess_env(base)
    for k in base:
        assert k in sanitized, (
            f"build_subprocess_env should NOT strip {k}"
        )


# --------------------------------------------------------------------- #
#  The card: one this CUDA cannot build for, one it would not help       #
# --------------------------------------------------------------------- #


def _card_report(monkeypatch, capability):
    """The GPU SIESTA build's preflight on this machine's own GPU env --
    its real compiler asked -- for a target of ``capability`` named as a
    person names one (`MOLBUILDER_CUDA_CC`), or, ``None``, for the card this
    machine's ``nvidia-smi`` reports (`ops/installation.md` § 6)."""
    from support.real_engine import env_bin
    prefix = str(env_bin(_SOURCE_BUILT).parent)
    if capability is None:
        monkeypatch.delenv("MOLBUILDER_CUDA_CC", raising=False)
    else:
        monkeypatch.setenv("MOLBUILDER_CUDA_CC", capability)
    return B.preflight(recipe_by_name(_SOURCE_BUILT).build_spec,
                       B.probe_toolchain(prefix), None,
                       recipe=_SOURCE_BUILT, check_network=False)


@needs(_SOURCE_BUILT)
def test_a_card_this_cuda_cannot_build_for_stops_the_install_naming_the_cpu_build(
        monkeypatch):
    """`ops/installation.md` § 6: the env's own compiler lists the
    architectures it builds for, and a card it does not list stops the
    install before anything is built -- the card's architecture and what
    this CUDA builds for named, and the CPU build's install.  A GTX 1080,
    6.1, under this machine's GPU env.  THE SILENT FAILURE (the user,
    2026-12-16, a GTX 1080 under WSL): `nvcc fatal : Unsupported gpu
    architecture 'sm_61'`, twenty minutes into ELPA's build."""
    report = _card_report(monkeypatch, "6.1")
    stop = [e for e in report.errors if "sm_61" in e]
    assert stop, report.errors
    assert "builds for sm_" in stop[0] and "not for it" in stop[0], stop[0]
    assert "install molbuilder-siesta --yes" in stop[0], stop[0]


@needs(_SOURCE_BUILT)
@pytest.mark.parametrize("capability, said", [
    ("7.5", "1/32"),     # a T4, an RTX 20xx
    ("8.6", "1/64"),     # an RTX 30xx
    ("8.0", None),       # an A100: half its single precision, nothing said
])
def test_a_card_slow_in_double_precision_is_said_and_built_for(
        monkeypatch, capability, said):
    """`ops/installation.md` § 6: SIESTA's GPU solver works in double
    precision, so a card whose double precision runs at 1/32 of its single
    precision or slower is said to be unlikely to beat the CPU build -- a
    warning, the build going on; a card fast in double precision is said
    nothing of.
    The rates are NVIDIA's (`data/gpu_double_precision.toml`).  THE
    FAILURE IT PREVENTS: a person waiting forty minutes for a build that
    runs slower than the CPU build they already had."""
    report = _card_report(monkeypatch, capability)
    target = "sm_" + capability.replace(".", "")
    assert not [e for e in report.errors if target in e], report.errors
    slow = [w for w in report.warnings if "double precision" in w]
    if said is None:
        assert slow == [], slow
    else:
        assert len(slow) == 1 and f"at {said} of" in slow[0], slow
        assert "molbuilder-siesta" in slow[0], slow[0]


def _a_card(tmp_path, monkeypatch, capability, name):
    """This machine's ``nvidia-smi`` answering for one card -- its compute
    capability, its name and a driver -- as the build's probe asks it."""
    from support.machines import a_gpu_tool
    a_gpu_tool(tmp_path, monkeypatch, "\n".join([
        'case "$*" in',
        f'  *compute_cap*) echo "{capability}" ;;',
        f'  *driver_version*) echo "550.54" ;;',
        f'  *name*) echo "{name}" ;;',
        "esac"]))


@needs(_SOURCE_BUILT)
@pytest.mark.parametrize("card, named, said, unsaid", [
    (("6.1", "NVIDIA GeForce GTX 1080"), None,
     "the GPU here, NVIDIA GeForce GTX 1080, is sm_61", None),
    (("8.6", "NVIDIA GeForce RTX 3080"), "6.1",
     "the target MOLBUILDER_CUDA_CC names is sm_61", "RTX 3080"),
], ids=["the card the machine reports (a guard)",
        "a target the person named, over the machine's card"])
def test_the_stop_names_the_target_by_who_set_it(tmp_path, monkeypatch,
                                                 card, named, said, unsaid):
    """`ops/installation.md` § 6: the target is `MOLBUILDER_CUDA_CC` where
    it is set, else the card `nvidia-smi` reports, and a stop names the card
    only where the card set the target.  The user's GTX 1080 (6.1), as its
    machine reports it, is named -- a guard: no code that had the stop said
    otherwise.  A target named over an RTX 3080 is said as the person's.
    THE SILENT FAILURE (2.110.2's review, round 1): *the GPU here, NVIDIA
    GeForce RTX 3080, is sm_61* -- a card said to be what it is not."""
    _a_card(tmp_path, monkeypatch, *card)
    report = _card_report(monkeypatch, named)
    stop = [e for e in report.errors if "sm_61" in e]
    assert stop, report.errors
    assert said in stop[0], stop[0]
    if unsaid:
        assert unsaid not in stop[0], stop[0]
