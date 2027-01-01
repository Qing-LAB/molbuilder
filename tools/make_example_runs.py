"""THE EXAMPLES' RUNS, MADE DOWN MOLBUILDER'S ROAD -- and the notebooks run on
them, saved with their outputs (`engines/vibration-frames.md` § 6.1).

Run from the repository root, in the host env, naming a scratch folder of the
tool's own -- its projects tree, its configuration, its state.  Of yours it
READS one thing, and writes nothing: which env is this machine's notebook env
and its manager (`envs` in the `molbuilder.json` the configuration it runs
with holds -- yours unless `MOLBUILDER_CONFIG_DIR` names another), to run the
notebooks there:

    "${CONDA_PREFIX:?}/bin/python" tools/make_example_runs.py SCRATCH
    "${CONDA_PREFIX:?}/bin/python" tools/make_example_runs.py SCRATCH --only notebooks

1. **The machine**, as an installation sets one up: `molbuilder envs
   init-config --yes` in SCRATCH/config -- the recommended activation, this
   machine probed into that configuration's own record.
2. **Each example's run**, as a person makes it: its structure saved as a
   pair in SCRATCH/projects, its atoms held as the person holds them;
   `molbuilder describe`, its template's settings set as a person edits the
   file (`template.with_values_set`), `molbuilder jobset prep task` with its
   ranks and threads, and `molbuilder jobset launch task`.  A SIESTA
   example's pseudopotentials are the suite's checked-in PseudoDojo set
   (`tests/fixtures/psml/`, its README the provenance), copied into
   SCRATCH/projects/pseudopotential -- a library of the tool's own, never the
   person's.  Then what a person's script reads of the run, each file found
   by the door that names it -- the table of `engines/vibration-frames.md`
   § 6.1 -- copied into the example's folder in molbuilder's package
   (`data/examples/`), each replacing the one there, with its size printed.
3. **Every example notebook molbuilder ships** -- those that read a run
   above, and the others (transport's by hand, no run of yours named) --
   its saved outputs cleared, run start to end on `molbuilder-jupyternb`'s
   own Python by `nbclient`, through the one door into an env
   (`envs.builds.dispatch_into_env`), its kernel's environment the Jupyter
   tab's (`jupyter.notebook_environment`) on a base cleared of molbuilder's
   settings, its projects root SCRATCH/sentinel/projects, which must stay
   empty -- and saved with its outputs, in place, only where every code cell
   ran with no error.
4. **Each notebook's marimo form**, made from it beside it on the same env
   (`example_forms`, `execution/job-contracts.md` § 2.5).

`--only runs` makes the runs alone; `--only carry` carries again, from the
runs SCRATCH already holds, what step 2 carries, computing nothing; `--only
notebooks` runs the notebooks on the runs molbuilder carries, then writes
their marimo forms; `--only forms` writes the marimo forms alone, running
nothing.  Each step's time is printed.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

REPO = Path(__file__).resolve().parent.parent
# THIS CHECKOUT'S MOLBUILDER, in this process too: the commands it starts run
# from the repository root, and what it imports must be the same code.
sys.path.insert(0, str(REPO))


@dataclass(frozen=True)
class Example:
    """One example's run, the one its notebook reads: ``carried`` the run's
    calculation folder in `data/examples/`;
    ``project``, ``bundle`` where the run is made in the scratch tree, from
    its root; ``name`` the calculation's (its label); ``engine`` whose run
    it is (`molbuilder describe --engine`); ``structure`` its elements and
    positions (Å), centred in a box of ``box`` Å, ``held`` the atoms it
    holds (0-based, the structure's ``frozen_atoms``); ``pseudopotentials``
    the files its engine reads from the suite's checked-in set
    (`tests/fixtures/psml/`), none for an engine that reads none;
    ``settings`` its template's items as a person sets them; ``stage`` the
    stage launched; ``ranks`` its MPI ranks (`jobset prep --np`), ``None``
    for an engine that runs none, and ``threads`` each rank's cores
    (`jobset prep --cpus-per-task`)."""
    carried: str
    project: str
    bundle: str
    name: str
    engine: str
    structure: Tuple[Tuple[str, Tuple[float, float, float]], ...]
    box: float
    settings: Dict[str, object]
    stage: str
    threads: int
    held: Tuple[int, ...] = ()
    pseudopotentials: Tuple[str, ...] = ()
    ranks: Optional[int] = None


#: METHANOL, STAGGERED (Cs): the hydroxyl H anti to the in-plane methyl H, so
#: the torsion starts at its minimum, not at the eclipsed saddle -- C, O, the
#: methyl's three H, the hydroxyl H, centred in a 10 Å box.  Its record's
#: temperature the notebook's 300 K.  Infrared and Raman for every mode --
#: the notebook reads both channels, the polarizability and the activity
#: rule on them (with Raman on, PySCF's infrared is the finite difference
#: the Raman loop takes, `engines/vibration.md` § 4.6) -- and the probe on
#: every mode at the same 300 K and its default three nodes, so the stiff
#: modes and the soft torsion are read side by side and no mode's number is
#: typed before the run.
METHANOL = Example(
    carried="vibration-frames-run/methanol",
    project="P", bundle="P/spectrum/methanol", name="methanol",
    engine="pyscf",
    structure=(("C", (-0.0467, 0.6629, 0.0)), ("O", (-0.0467, -0.7570, 0.0)),
               ("H", (-1.0861, 0.9753, 0.0)), ("H", (0.4359, 1.0812, 0.8913)),
               ("H", (0.4359, 1.0812, -0.8913)), ("H", (0.8550, -1.0811, 0.0))),
    box=10.0,
    settings={"temperature_K": 300.0, "compute_ir": True,
              "compute_raman": True, "raman_modes": "all",
              "es_mode_selection": "all", "probe_temperature_K": 300.0,
              "probe_nodes": 3},
    stage="freq", threads=4)

#: CO2, ITS CARBON HELD -- the road's (`tests/support/road.py`, ``CO2``):
#: listed O O C, the carbon at the box's centre and one C=O a little long,
#: so the relaxation moves; a SIESTA vibration at the 500 Ry mesh at which
#: its two stretches are the symmetric pair, so every Raman and infrared
#: verdict is the centre of inversion's (a coarser mesh mixes them and reads
#: both stretches active in both channels), Raman for all four modes at the
#: default step -- half of each mode's zero-point amplitude -- the optical sum at
#: Gamma alone, a molecule's box: `tests/test_siesta_raman_step_e2e.py`'s
#: run, on its eight ranks of one thread.
CO2 = Example(
    carried="vibration-frames-run/CO2",
    project="P", bundle="P/spectrum/CO2", name="CO2", engine="siesta",
    structure=(("O", (0.0, 0.0, 1.20)), ("O", (0.0, 0.0, -1.16)),
               ("C", (0.0, 0.0, 0.0))),
    held=(2,), pseudopotentials=("C.psml", "O.psml"), box=10.0,
    settings={"mesh_cutoff": 500.0, "mixing_weight": 0.25,
              "compute_raman": True, "raman_modes": "all",
              "optical_mesh": [1, 1, 1]},
    stage="freq", ranks=8, threads=1)

EXAMPLES = (METHANOL, CO2)

#: THE SUITE'S CHECKED-IN PSEUDOPOTENTIALS (PseudoDojo `nc-sr-04_pbe_standard`,
#: `tests/fixtures/psml/README.md`), and the library of the scratch tree a
#: SIESTA example reads them from (`molbuilder describe --psml-lib`).
PSML_SET = REPO / "tests" / "fixtures" / "psml"
PSML_LIB = "pseudopotential"

#: THE NOTEBOOK'S RUNNER, on the notebook env's own Python: read, its saved
#: outputs cleared, run start to end in a kernel of its own, and written back
#: with its outputs only where every code cell ran with no error -- no cell
#: skipped by a tag, and no timing recorded in the file, which would change
#: at every run.
_RUNNER = """
import sys
import nbformat
from nbclient import NotebookClient
nb = nbformat.read(sys.argv[1], as_version=4)
for cell in nb.cells:
    if cell.cell_type == "code":
        cell.outputs, cell.execution_count = [], None
NotebookClient(nb, kernel_name="python3", timeout=900, record_timing=False,
               skip_cells_with_tag="", resources={"metadata": {"path": sys.argv[2]}}).execute()
bad = [i for i, c in enumerate(nb.cells) if c.cell_type == "code"
       and (not c.execution_count
            or any(o.output_type == "error" for o in c.outputs))]
if bad:
    sys.exit(f"cells {bad} did not run, or ran with an error: not saved")
nbformat.write(nb, sys.argv[1])
"""


def _places(scratch: Path) -> Dict[str, Path]:
    """The scratch folder's parts, made where they are not: the projects
    tree, the configuration, the state and runtime folders, the notebooks'
    working folder and their projects root, which must stay empty."""
    places = {k: scratch / v for k, v in (
        ("projects", "projects"), ("config", "config"),
        ("xdg_config", "xdg-config"), ("state", "state"),
        ("runtime", "runtime"), ("cache", "cache"), ("work", "work"),
        ("sentinel", "sentinel/projects"), ("tmp", "tmp"),
        ("mpl", "mpl"), ("ipython", "ipython"),
        ("jupyter_runtime", "jupyter-runtime"),
        ("jupyter_data", "jupyter-data"))}
    for path in places.values():
        path.mkdir(parents=True, exist_ok=True)
        path.chmod(0o700)
    return places


def _cleared() -> Dict[str, str]:
    """This process's environment with none of molbuilder's settings."""
    return {k: v for k, v in os.environ.items()
            if not k.startswith("MOLBUILDER_")}


def _molbuilder(places: Dict[str, Path], *words: str) -> str:
    """One `molbuilder` command, as a person types it, in the scratch tree
    and configuration -- molbuilder's own child, ``sys.executable``; what it
    said, or the tool stopped with it."""
    env = _cleared()
    env.update(MOLBUILDER_PROJECTS=str(places["projects"]),
               MOLBUILDER_CONFIG_DIR=str(places["config"]),
               XDG_CONFIG_HOME=str(places["xdg_config"]),
               XDG_STATE_HOME=str(places["state"]),
               XDG_RUNTIME_DIR=str(places["runtime"]),
               XDG_CACHE_HOME=str(places["cache"]))
    print(f"$ molbuilder {' '.join(words)}", flush=True)
    done = subprocess.run([sys.executable, "-m", "molbuilder", *words],
                          cwd=REPO, env=env, capture_output=True, text=True)
    said = done.stdout + done.stderr
    if done.returncode != 0:
        sys.exit(f"molbuilder {' '.join(words)} exited {done.returncode}:\n"
                 f"{said}")
    return said


def make_run(example: Example, places: Dict[str, Path]) -> None:
    """``example``'s run down the road in the scratch tree, then what a
    person's script reads of it carried into molbuilder's package
    (:func:`carry`)."""
    import numpy as np
    from molbuilder.calculation import open as open_calculation
    from molbuilder.engine_table import config_class
    from molbuilder.projects import populate_project_skeleton
    from molbuilder.structure import FROZEN_LABEL, Structure
    from molbuilder.template import with_values_set
    from molbuilder.workingcopy_structure import StructureCodec
    tree = places["projects"]
    bundle = tree / example.bundle
    if bundle.exists():
        sys.exit(f"{bundle} is there already: name a new scratch folder")
    # THE STRUCTURE, SAVED AS A PERSON SAVES ONE: its project made whole by
    # the tree's one door, the pair written by the codec, the atoms it holds
    # in its frozen set.
    project = tree / example.project
    if not project.exists():
        populate_project_skeleton(project, project_name=example.project)
    half = example.box / 2.0
    s = Structure(elements=[e for e, _ in example.structure],
                  positions=np.array([p for _, p in example.structure]) + half,
                  cell=np.diag([example.box] * 3),
                  axis_kind=("isolated",) * 3)
    s.set_label(FROZEN_LABEL, example.held)
    at = f"{example.project}/structure/{example.name}.xyz"
    StructureCodec().write(s, tree / at)
    # ITS PSEUDOPOTENTIALS, from the suite's checked-in set into the tree's
    # own library, where `describe --psml-lib` reads them.
    for name in example.pseudopotentials:
        (tree / PSML_LIB).mkdir(exist_ok=True)
        shutil.copyfile(PSML_SET / name, tree / PSML_LIB / name)
    _molbuilder(places, "describe", "--structure", at, "--bundle",
                example.bundle, "--engine", example.engine, "--calculation",
                "vibration", "--name", example.name,
                *(("--psml-lib", PSML_LIB) if example.pseudopotentials
                  else ()))
    # ITS SETTINGS, AS A PERSON EDITS THE TEMPLATE: each said to be theirs
    # (`engines/template.md` § 6.6).
    calc = open_calculation(bundle)
    calc.template.path.write_text(with_values_set(
        calc.template_text, config_class(str(calc.task.engine)),
        calculation=str(calc.task.calculation), values=example.settings,
        source="person"))
    _molbuilder(places, "jobset", "prep", "task", "--group", "1", "--target",
                "this", *(("--np", str(example.ranks))
                          if example.ranks is not None else ()),
                "--cpus-per-task", str(example.threads), "--bundle",
                example.bundle)
    began = time.monotonic()
    print(_molbuilder(places, "jobset", "launch", "task", "--stage",
                      example.stage, "--mode", "direct", "--foreground",
                      "--yes", "--bundle", example.bundle)[-2000:])
    print(f"the run took {time.monotonic() - began:.0f} s", flush=True)
    carry(example, places)


def carry(example: Example, places: Dict[str, Path]) -> None:
    """What a person's script reads of ``example``'s run in the scratch
    tree, copied into molbuilder's package, each file found by the door that
    names it -- `engines/vibration-frames.md` § 6.1's table, and why each is
    carried."""
    from molbuilder.projects import shipped_examples_dir
    from molbuilder.calcdirs import RunPlace
    from molbuilder.calculation import open as open_calculation
    from molbuilder.identity import stage_name
    from molbuilder.job_request import path_of as request_path
    from molbuilder.jobset.points import points_of
    from molbuilder.runfiles import (CALCDIR_FILE, COORDINATES_FILE,
                                     ROLE_CONCLUDED, ROLE_SPECTRA_DATA)
    from molbuilder.runpoints import read_index
    from molbuilder.runrecord import launch_record_path
    from molbuilder.runs import on_label_at, points_index_of, run_of
    from molbuilder.sidecars.spectra import parse_spectra_json
    from molbuilder.siesta.vibration_phases import (calls_of,
                                                    force_constants_call,
                                                    relaxation_call)
    from molbuilder.spectra.raman import has_optical_route, optical_data_of
    from molbuilder.task import path_of as task_path
    from molbuilder.vibration_frames import result_file_of
    bundle = places["projects"] / example.bundle
    calc = open_calculation(bundle)
    # THE RUN A SCRIPT READS OF THE CALCULATION'S FOLDER, by the one rule
    # of a path (`vibration_frames.result_file_of`): its one stage's newest.
    named = result_file_of(bundle)
    result, run = named.path, named.run
    # THE STAGE'S FOLDER'S OWN RECORD BESIDE THE RUN'S: every folder below a
    # calculation says what it is (`execution/project-layout.md` § 1.4a), so a
    # path naming the stage's folder finds the calculation it lies in.
    carried = [task_path(bundle), request_path(bundle), calc.template.path,
               run.parent / CALCDIR_FILE, run / CALCDIR_FILE, result,
               on_label_at(run, ROLE_SPECTRA_DATA),
               # WHAT THE RUN'S STATE IS READ FROM, its launch record first
               # -- a run of one's and a run of points' root's alike: a
               # script reads a run's state before its result
               # (`vibration_frames.result_file_of`).
               launch_record_path(run)]
    if run_of(run) is not None:
        # A RUN OF ONE'S CONCLUSION MARKER, by its role.
        carried.append(run / run_of(run).names.name(ROLE_CONCLUDED))
    read = parse_spectra_json(result)
    if has_optical_route(read):
        carried.append(optical_data_of(result, read,
                                       run_state=named.run_state))
    if run_of(run) is None:
        # A RUN OF POINTS' INDEX: its points in the listing order, which a
        # reader naming them lists them in (`runs-of-points.md` § 1.1,
        # § 2.3).
        carried.append(points_index_of(run))
        # A RUN OF POINTS' CALLS a script reads the decks of: the force
        # constants' (what measured them), and the relaxation's where the
        # run relaxed (the settings a frame set says it was relaxed with,
        # `engines/vibration-frames.md` § 1).
        for call in (force_constants_call(run), relaxation_call(run)):
            called = run_of(call)
            if called is None:
                continue
            carried += [called.folder / CALCDIR_FILE, called.deck,
                        called.deck.parent / COORDINATES_FILE]
        # EACH CALL'S STATE, as the done door reads it: its conclusion
        # marker, by its role, and what its kind says it must hold (the
        # force constants' `.FC`, an optical call's `.EPSIMG`) -- and an
        # optical call's own folder record, the relaxation's and the force
        # constants' carried above -- so the run reads as it ended,
        # *finished* (`execution/runs-of-points.md` § 4.2, § 4.4).
        stage = stage_name(run.parent.name)
        declared = points_of(calc.task)
        place = RunPlace.of(run)
        for call in calls_of(read_index(points_index_of(run))):
            folder = place.point(call.rel)
            called = run_of(folder)
            carried.append(folder / called.names.name(ROLE_CONCLUDED))
            carried += [folder / product for product, _words
                        in declared.must_hold(calc, stage, call, folder)]
            if folder / CALCDIR_FILE not in carried:
                carried.append(folder / CALCDIR_FILE)
    into = shipped_examples_dir() / example.carried
    for source in carried:
        target = into / source.relative_to(bundle)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        print(f"  copied {target.relative_to(REPO)} "
              f"({source.stat().st_size:,} bytes)", flush=True)
    print(f"  {example.carried}: "
          f"{sum(f.stat().st_size for f in carried):,} bytes", flush=True)


def _on_notebook_env(settings: Dict[str, str], *words: str,
                     timeout: int) -> Tuple[Optional[int], str]:
    """``python <words>`` on this machine's notebook env
    (`jupyter.notebook_env`), its own Python, through the one door into an
    env (`envs.builds.dispatch_into_env`), from the repository, its
    environment the Jupyter tab's (`jupyter.notebook_environment`) on a base
    cleared of molbuilder's settings, then ``settings``."""
    from molbuilder.diagnostics import detect
    from molbuilder.envs.builds import conda_run_argv, dispatch_into_env
    from molbuilder.jupyter import notebook_env, notebook_environment
    caps = detect()
    _recipe, env_name, _installed = notebook_env(caps)
    base = _cleared()
    base.update(settings)
    return dispatch_into_env(
        conda_run_argv(caps.conda_binary, env_name, "python", *words),
        caps.env_prefix(env_name), cwd=REPO,
        env=notebook_environment("", base=base), timeout=timeout)


def run_notebook(notebook: Path, places: Dict[str, Path]) -> None:
    """``notebook``, one molbuilder ships, run start to end on
    `molbuilder-jupyternb`'s own Python and saved with its outputs; the
    projects root it is given left empty, or the tool stops."""
    began = time.monotonic()
    rc, said = _on_notebook_env(
        {"MOLBUILDER_PROJECTS": str(places["sentinel"]),
         "MOLBUILDER_CONFIG_DIR": str(places["config"]),
         "TMPDIR": str(places["tmp"]), "MPLCONFIGDIR": str(places["mpl"]),
         "IPYTHONDIR": str(places["ipython"]),
         "JUPYTER_RUNTIME_DIR": str(places["jupyter_runtime"]),
         "JUPYTER_DATA_DIR": str(places["jupyter_data"])},
        "-c", _RUNNER, str(notebook), str(places["work"]), timeout=3600)
    if rc != 0:
        sys.exit(f"{notebook.name} did not run to its end:\n{said[-6000:]}")
    left = sorted(places["sentinel"].rglob("*"))
    if left:
        sys.exit(f"{notebook.name} wrote into the projects root it was "
                 f"given: {left}")
    cells = json.loads(notebook.read_text())["cells"]
    print(f"{notebook.name}: ran in {time.monotonic() - began:.0f} s, "
          f"{len(cells)} cells, {notebook.stat().st_size // 1024} KB",
          flush=True)


def write_forms(places: Dict[str, Path]) -> None:
    """Every shipped notebook's marimo form, written beside it on
    `molbuilder-jupyternb`'s own Python, where marimo is installed
    (`example_forms`)."""
    from molbuilder.example_forms import marimo_form_path
    from molbuilder.projects import shipped_notebooks
    notebooks = shipped_notebooks()
    began = time.monotonic()
    # marimo's own folders (`~/.config/marimo`, `~/.cache/marimo`), which
    # its import may make, the scratch's.
    rc, said = _on_notebook_env(
        {"MOLBUILDER_CONFIG_DIR": str(places["config"]),
         "TMPDIR": str(places["tmp"]),
         "XDG_CONFIG_HOME": str(places["xdg_config"]),
         "XDG_CACHE_HOME": str(places["cache"])},
        "-m", "molbuilder.example_forms", *map(str, notebooks), timeout=600)
    if rc != 0:
        sys.exit(f"the marimo forms were not written:\n{said[-6000:]}")
    for notebook in notebooks:
        form = marimo_form_path(notebook)
        print(f"  wrote {form.relative_to(REPO)} "
              f"({form.stat().st_size:,} bytes)", flush=True)
    print(f"the marimo forms: written in {time.monotonic() - began:.0f} s",
          flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("scratch", type=Path,
                        help="a folder of the tool's own")
    parser.add_argument("--only",
                        choices=("runs", "carry", "notebooks", "forms"))
    asked = parser.parse_args(argv)
    places = _places(asked.scratch.resolve())
    if asked.only == "carry":
        for example in EXAMPLES:
            carry(example, places)
        return 0
    if asked.only == "forms":
        write_forms(places)
        return 0
    if asked.only != "notebooks":
        _molbuilder(places, "envs", "init-config", "--yes")
        for example in EXAMPLES:
            make_run(example, places)
    if asked.only != "runs":
        from molbuilder.projects import shipped_notebooks
        for notebook in shipped_notebooks():
            run_notebook(notebook, places)
        write_forms(places)
    return 0


if __name__ == "__main__":
    sys.exit(main())
