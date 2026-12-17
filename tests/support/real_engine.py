"""What a test needs to walk the road with a real engine: the conda hook the
wrapper sources, and an engine env's own ``bin`` -- each through the
product's own resolvers, never a guess at the layout or the host's PATH.

THE MACHINE IS READ ONCE per test process (:func:`_machine`): which conda,
which envs and whether a GPU is visible are facts of the machine, asked at
every engine file's collection and by every real run (`testing.md` § 3).
Not through the product's `diagnostics.get_capabilities()`, the process's
one reading: the suite resets it before every test, and tests bind
snapshots of their own to it.
"""
from __future__ import annotations

import functools
from contextlib import contextmanager
from pathlib import Path


@functools.cache
def _machine():
    """This machine's conda and envs, as `diagnostics.detect` reads them --
    once."""
    from molbuilder import diagnostics
    return diagnostics.detect()


def conda_hook() -> Path:
    """The ``conda.sh`` the wrapper's preamble sources, beside the conda the
    product detects (``<root>/condabin/conda`` or ``<root>/bin/conda`` ->
    ``<root>/etc/profile.d/conda.sh``); a path that does not exist when no
    conda is detected."""
    binary = _machine().conda_binary
    if not binary:
        return Path("/nonexistent/conda.sh")
    return Path(binary).parent.parent / "etc" / "profile.d" / "conda.sh"


def env_manager():
    """This machine's env manager, as the product finds it; ``None`` where
    there is none."""
    return _machine().conda_binary


def env_available(name: str) -> bool:
    """Through ``Capabilities.env_available`` -- the door that knows the
    manager's own env list."""
    return _machine().env_available(name)


def env_bin(name: str) -> Path:
    """The env's own ``bin``, where the manager's env list places it; a path
    that does not exist when the env is absent."""
    prefix = _machine().env_prefix(name) if env_available(name) else None
    return Path(prefix) / "bin" if prefix else Path("/nonexistent")


@functools.cache
def gpu_visible() -> bool:
    """Whether an NVIDIA GPU is visible here -- ``nvidia-smi -L`` lists one,
    as the product reads the listing (`runtime_info.gpu_models`): the
    machine fact a GPU run is skipped on."""
    import shutil
    import subprocess

    from molbuilder.runtime_info import gpu_models
    if shutil.which("nvidia-smi") is None:
        return False
    r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    return r.returncode == 0 and bool(gpu_models(r.stdout))


#: The pseudopotentials a live run needs -- H, C and O, one PseudoDojo
#: release: inputs, checked in (`tests/fixtures/psml/README.md`).
PSML_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "psml"
H_PSML = PSML_DIR / "H.psml"


@contextmanager
def _live(tree: Path, tmp_path_factory):
    """A module's road with a real engine: in folders of its own
    (`conftest.folders_of_its_own`, which a module fixture does not get
    per test), this box probed with the conda the wrapper sources
    (`configuration.md` § 4), and the working folder beside the tree.
    Yields the monkeypatch, undone on exit."""
    import pytest

    from conftest import folders_of_its_own, write_machine_record
    mp = pytest.MonkeyPatch()
    try:
        folders_of_its_own(mp.setenv, mp.delenv, tmp_path_factory)
        write_machine_record(env_init={
            "activation": "conda activate",
            "preamble": f"source {conda_hook()}"})
        mp.chdir(tree.parent)
        yield mp
    finally:
        mp.undo()


@contextmanager
def live_siesta(tree: Path, tmp_path_factory):
    """The road with the real SIESTA (:func:`_live`): the env's own ``bin``
    ahead of the suite's stub toolchain -- a run script finds SIESTA by
    name -- and the checked-in pseudopotentials -- H, C, O -- in the tree's
    library.  Yields the monkeypatch, undone on exit."""
    import os
    import shutil
    with _live(tree, tmp_path_factory) as mp:
        bin_ = env_bin("molbuilder-siesta")
        mp.setenv("PATH", f"{bin_}{os.pathsep}{os.environ['PATH']}")
        from support.road import library_of
        library = library_of(tree)
        for psml in sorted(PSML_DIR.glob("*.psml")):
            shutil.copy(psml, library / psml.name)
        yield mp


@contextmanager
def live_pyscf(tree: Path, tmp_path_factory):
    """The road with the real PySCF (:func:`_live`): its run script enters
    ``molbuilder-pySCF`` through the record's activation alone and runs the
    activated env's own python (``$CONDA_PREFIX/bin/python3``), so a PySCF
    run needs nothing on ``PATH`` and nothing is put there.  Yields the
    monkeypatch, undone on exit."""
    with _live(tree, tmp_path_factory) as mp:
        yield mp
