"""MOLBUILDER'S EXAMPLE NOTEBOOKS IN THE PROJECTS TREE -- `molbuilder
examples` (`execution/job-contracts.md` § 2.5; `ops/installation.md`
§ 2.1; the user, 2026-11-27: "all installation will cleanly put the correct
version there", and of an example a person edited, "Replace it").

Through the command as a person types it, in a projects tree of the test's
own: every notebook molbuilder ships (its package's `data/examples/`), and its
marimo form beside it, lands in the tree's `notebooks/examples/` as the
shipped bytes, each said; a file there
molbuilder does not ship is left alone; and nothing else is written into the
tree -- the run folder an example reads stays in the package, where the tree
would show it as a calculation.  The installation's own call of the same door
is `tests/test_seeding_a_fresh_machine.py`'s.  And in a git checkout, every
file the package carries for its examples is one a commit takes; and the
carried CO2 is the run `tests/test_siesta_raman_step_e2e.py` makes again,
by its own records; and each carried run's template holds the settings a
calculation described today does, every one the person left at its value.
"""
from __future__ import annotations

import pytest
from click.testing import CliRunner
from molbuilder.structure import FROZEN_LABEL


def _shipped():
    """Every example file molbuilder ships, by name: its bytes -- each
    notebook in its package's `data/examples/` and beside it its marimo form,
    ``<name>.marimo.py`` (`execution/job-contracts.md` § 2.5)."""
    from molbuilder import data_dir
    folder = data_dir() / "examples"
    notebooks = sorted(p.name for p in folder.glob("*.ipynb"))
    assert notebooks, "molbuilder ships no example notebook"
    names = notebooks + [n[:-len(".ipynb")] + ".marimo.py" for n in notebooks]
    return {n: (folder / n).read_bytes() for n in names}


#: WHAT THE FOLDER HOLDS OF EACH SHIPPED NOTEBOOK BEFORE, and the word the
#: command says of it (`execution/job-contracts.md` § 2.5: "each said as
#: written, replaced or kept").
_ROWS = {
    "a tree with no examples yet": (None, "written"),
    "an example the person changed": (b'{"cells": []}', "replaced"),
    "an example already the shipped one": ("shipped", "kept"),
}


@pytest.mark.parametrize("row", list(_ROWS))
def test_molbuilder_examples_writes_the_shipped_notebooks_into_the_tree(
        row, isolated_projects_root):
    """`execution/job-contracts.md` § 2.5: `molbuilder examples` writes each
    notebook molbuilder ships, and its marimo form, into
    `<projects>/notebooks/examples/`, the current version in place of the one
    there, and says which it did; a file there
    molbuilder does not ship is left as it is; nothing else lands in the
    tree.  THE SILENT FAILURES: a person's Jupyter tab opening an example an
    older molbuilder wrote, a notebook of theirs beside it written over, and
    the example's run folder showing in their tree as a calculation."""
    from molbuilder.cli import cli
    before, word = _ROWS[row]
    shipped = _shipped()
    examples = isolated_projects_root / "notebooks" / "examples"
    mine = examples / "mine.ipynb"
    examples.mkdir(parents=True)
    mine.write_bytes(b'{"mine": true}')
    if before is not None:
        for name, data in shipped.items():
            (examples / name).write_bytes(data if before == "shipped"
                                          else before)
    r = CliRunner().invoke(cli, ["examples"])
    assert r.exit_code == 0, r.output
    for name, data in shipped.items():
        got = examples / name
        assert got.is_file() and got.read_bytes() == data, name
        said = [line for line in r.output.splitlines() if name in line]
        assert len(said) == 1 and word in said[0], (name, r.output)
    assert mine.read_bytes() == b'{"mine": true}'
    assert "mine.ipynb" not in r.output, r.output
    written = sorted(p.relative_to(isolated_projects_root).as_posix()
                     for p in isolated_projects_root.rglob("*") if p.is_file())
    assert written == sorted([f"notebooks/examples/{n}" for n in shipped]
                             + ["notebooks/examples/mine.ipynb"]), written


def test_every_file_molbuilder_carries_for_its_examples_is_one_git_keeps():
    """`execution/job-contracts.md` § 2.5: what an example reads stays in
    molbuilder's package -- so every file under its `data/examples/`, the
    notebooks and the runs they open, is one git takes into a commit: none
    matched by an ignore rule (`git check-ignore --no-index`, which judges a
    file by the rules alone, tracked or not).  Asked of a git checkout
    only; an installed copy has no ignore rules.  THE SILENT FAILURE: a
    carried run's file -- a SIESTA deck, by `*.fdf` -- left out of the
    commit, and the notebook breaking at its first cell in every other
    checkout."""
    import subprocess
    from molbuilder import data_dir
    examples = data_dir() / "examples"
    top = subprocess.run(["git", "-C", str(examples), "rev-parse",
                          "--show-toplevel"], capture_output=True, text=True)
    if top.returncode != 0:
        pytest.skip(f"{examples} is in no git checkout: {top.stderr.strip()}")
    files = sorted(str(p) for p in examples.rglob("*") if p.is_file())
    assert files, f"molbuilder carries nothing in {examples}"
    ignored = subprocess.run(
        ["git", "-C", str(examples), "check-ignore", "--no-index", "--stdin"],
        input="\n".join(files), capture_output=True, text=True)
    assert ignored.returncode in (0, 1), ignored.stderr
    assert ignored.stdout.splitlines() == [], ignored.stdout


def _left_as_today(carried_text: str, today_text: str) -> dict:
    """A CARRIED RUN'S SETTINGS AGAINST A CALCULATION DESCRIBED TODAY, each
    template read by its reader: the same settings by name, and every one
    the person left at the value today's takes -- a carried run made before
    a default moved, or before a setting was added, is not the run a person
    makes, and the notebook's numbers are then no one's.  The differences by
    name -- ``(carried, today)`` for a value, the one side a setting is on
    -- empty when there are none."""
    from molbuilder.template import read_template

    def settings(text):
        return {it.name: ((list(it.value) if isinstance(it.value, tuple)
                           else it.value), it.source)
                for it in read_template(text).items}
    carried, today = settings(carried_text), settings(today_text)
    out = {name: ("the carried run's alone" if name in carried
                  else "today's alone")
           for name in carried.keys() ^ today.keys()}
    out.update({name: (value, today[name][0])
                for name, (value, source) in carried.items()
                if source != "person" and name in today
                and today[name][0] != value})
    return out


def test_the_carried_methanol_leaves_every_setting_at_todays_value(
        isolated_projects_root):
    """`engines/vibration-frames.md` § 6.1: the carried methanol is made as a
    person makes one, so every setting of its template the person left is at
    the value a PySCF vibration of that molecule described today takes, and
    its template holds the settings today's does.  THE SILENT FAILURE: a
    PySCF default moved, the methanol not made again -- the notebook's
    numbers then no current run's."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.postprocess import vibration
    from support.real_runs import carried
    from support.road import described, structure_saved
    calc = open_calculation(carried(isolated_projects_root, "methanol"))
    molecule = vibration(calc.base / "01_freq" / "run-0").structure
    today = open_calculation(described(
        isolated_projects_root, "P/spectrum/today", name="methanol",
        calculation="vibration", engine="pyscf", psml_lib=None,
        structure=structure_saved(isolated_projects_root, molecule,
                                  at="P/structure/methanol.xyz")))
    assert _left_as_today(calc.template_text, today.template_text) == {}


def test_the_carried_co2_is_the_run_the_raman_step_test_makes_again(
        isolated_projects_root):
    """`engines/vibration-frames.md` § 6.1: the carried CO2 is the test
    suite's molecule (`support.road.CO2`), its carbon held, the run
    `tests/test_siesta_raman_step_e2e.py` makes at the default step -- the
    road CO2's own settings (`support.real_runs.CO2_SETTINGS`) and that
    test's (``AT_500``), on its ranks (``RANKS``) of one thread, its
    pseudopotentials the suite's checked-in set (`tests/fixtures/psml/`).
    Its own records say so, copied into a tree of the test's own: its
    description a SIESTA vibration of the road's CO2 as saved -- the same
    structure, by the fingerprint the description records -- in one stage,
    `freq`; its template's settings the person set, the same settings as
    a calculation described today, every one they left at its value
    (:func:`_left_as_today`); its result's molecule,
    held atom and box the road's, its pseudopotentials the suite's by their
    sha256; its force-constant call's deck prepared on those ranks and
    threads.  THE SILENT FAILURE: `tools/make_example_runs.py`, which cannot
    import the suite, typing a run apart from the one the suite holds the
    science to -- the notebook's numbers then no test's."""
    import hashlib
    import shutil
    from pathlib import Path

    import numpy as np
    from molbuilder.calculation import open as open_calculation
    from molbuilder.deck_record import read_bench_marks_block
    from molbuilder.postprocess import vibration
    from molbuilder.sidecars.spectra import parse_spectra_json
    from molbuilder.template import read_template
    from molbuilder.trajectory_log.keys import RUNTIME_LINE
    from molbuilder.workingcopy_structure import StructureCodec
    from support.real_runs import CO2_SETTINGS, carried, co2_vibration
    from support.road import CO2, structure_saved
    from test_siesta_raman_step_e2e import AT_500, RANKS
    calc = open_calculation(carried(isolated_projects_root, "CO2"))
    task = calc.task
    assert (task.calculation, task.engine, task.label,
            [st.name for st in task.stages]) == (
        "vibration", "siesta", "CO2", ["freq"])
    road = isolated_projects_root / structure_saved(
        isolated_projects_root, CO2, at="P/structure/CO2.xyz")
    assert task.structure.fingerprint == StructureCodec.fingerprint_on_disk(
        road), "the carried CO2 was described from another structure"
    # THE SETTINGS THE PERSON SET, beside the library the tool copied the
    # suite's pseudopotentials into (held below by their bytes).
    mine = {it.name: (list(it.value) if isinstance(it.value, tuple)
                      else it.value)
            for it in read_template(calc.template_text).items
            if it.source == "person"}
    assert mine.pop("psml_lib"), mine
    assert mine == {"system_label": "CO2", **CO2_SETTINGS, **AT_500}, mine
    from support.real_engine import PSML_DIR
    from support.road import library_of
    for psml in sorted(PSML_DIR.glob("*.psml")):      # as the road lays them
        shutil.copy(psml, library_of(isolated_projects_root) / psml.name)
    today = open_calculation(co2_vibration(isolated_projects_root,
                                           "P/spectrum/today"))
    assert _left_as_today(calc.template_text, today.template_text) == {}
    run = calc.base / "01_freq" / "run-0"
    molecule = vibration(run).structure
    assert (list(molecule.elements), molecule.label(FROZEN_LABEL),
            np.allclose(molecule.cell, np.diag(CO2["cell"]))) == (
        CO2["elements"], CO2["regions"]["frozen_atoms"], True)
    fixtures = Path(__file__).resolve().parent / "fixtures" / "psml"
    assert {p["name"]: p["sha256"] for p in parse_spectra_json(
        run / "CO2.spectra.json").config["deck"]["pseudopotentials"]} == {
        name: hashlib.sha256((fixtures / name).read_bytes()).hexdigest()
        for name in ("C.psml", "O.psml")}
    deck = (run / "fc" / "CO2_01_freq.fdf").read_text()
    assert read_bench_marks_block(deck)["mpi_np"] == RANKS
    assert f"{RUNTIME_LINE}omp_threads_requested: 1" in deck.splitlines()


def test_a_tree_that_cannot_be_written_is_refused_in_words(
        isolated_projects_root):
    """`execution/job-contracts.md` § 2.5: `molbuilder examples` refuses a
    projects tree it cannot write into -- in words, naming the folder, exit
    1, no traceback.  THE SILENT FAILURE: a person asking for the examples and
    meeting a Python traceback."""
    from molbuilder.cli import cli
    isolated_projects_root.chmod(0o555)
    try:
        r = CliRunner().invoke(cli, ["examples"])
    finally:
        isolated_projects_root.chmod(0o755)
    assert r.exit_code == 1, (r.output, r.exception)
    assert isinstance(r.exception, SystemExit), r.exception
    assert "could not be written" in r.output, r.output
    assert str(isolated_projects_root / "notebooks" / "examples") in r.output
