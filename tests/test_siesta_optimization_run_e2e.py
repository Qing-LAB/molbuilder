"""A SIESTA optimization of ours, run with the real SIESTA, and what each
reader says about it (`process/testing.md` § 6: a test about what a run ended
as, produced or shows makes that run with the engine, through the road).

The road's H2 optimization (`support.real_runs.layered`, ``real_h2_layered``:
``molbuilder describe`` on the shipped `publishable` ladder -> ``prep task
--group 1`` -> ``launch task --stage coarse --mode direct``), an H2 in a
10 Å box, isolated on every axis, its first atom held: the coarse stage's
first run in its own folder, ``01_coarse/run-0/``, SIESTA's own files --
named by ``SystemLabel`` -- among ours, as it ran (its stage launched again
opens the next run, `project-layout.md` § 1.5).  And a calculation of this
module's own whose relaxation is allowed one move, so its first run ends out
of moves -- finished, not converged -- and its stage launched again opens
``run-1/`` warm, continuing from it (`running-a-job.md` § 3.5;
`project-layout.md` § 1.6.1: to continue is to launch again).

Every expectation is what the run was given -- the structure written here,
the deck prep wrote, the template, the env's pinned build -- or a rule of the
contract applied to the run's own files; never a number a reader printed.
The readers are tested on this run, made with the engine (user, 2026-10-06:
"when a test need siesta's output why is it not part of a e2e test?"), and
every file of ours is asked of the run door (`runs.run_of`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from support.real_runs import makes_a_real_run, on_the_road
from support.road import H2
from support.road import molbuilder, set_by_the_person
from molbuilder.structure import FROZEN_LABEL


#: The structure both calculations hold: the road's H2 (`support.road.H2`),
#: in a 10 Å box isolated on every axis, its first atom held -- its box's
#: edge and its atoms.
_BOX = H2["cell"][0]
_H2 = H2["positions"]


@makes_a_real_run("module", "molbuilder-siesta")
def capped(tmp_path_factory):
    """The capped calculation's coarse stage, in a projects tree of its own:
    the road's H2 described as the one stage its template alone describes,
    one rank, ONE MOVE ALLOWED -- its first run, ``run-0``, ends out of
    moves -- and the stage launched again, which opens ``run-1`` warm from
    it (`running-a-job.md` § 3.5): ``(run-0, run-1, what that launch
    said)``."""
    from molbuilder.jobset.materialize import latest_attempt
    from molbuilder.jobset.naming import stage_home
    from molbuilder.task import of as task_of
    from support.road import described, jobset, prep_groups, structure_saved
    with on_the_road(tmp_path_factory, "capped") as tree:
        bundle = described(tree, "P/optimization/H2cap",
                           structure=structure_saved(tree, H2), name="H2",
                           calculation="optimization", stage_strategy="",
                           execution={"mpi_np": 1, "omp_threads": 1})
        set_by_the_person(bundle, {"relax_steps": 1})
        prep_groups(bundle, stages=("coarse",))
        home = stage_home(bundle, task_of(bundle), "coarse").dir
        # A RUN OUT OF MOVES FINISHED (`running-a-job.md` § 3.5), so the
        # launch that waited on it exits 0 (`job-system.md` § 6.0, *A run
        # here, waited on*: "exits 0 when every member finished").
        launched = jobset("launch", "task", "--stage", "coarse", "--bundle",
                          bundle, "--mode", "direct", "--foreground", "--yes")
        assert launched.exit_code == 0, launched.output
        first = latest_attempt(home)
        # ...AND LAUNCHED AGAIN: the next run, warm from the one that ran
        # out of moves.
        again = jobset("launch", "task", "--stage", "coarse", "--bundle",
                       bundle, "--mode", "direct", "--foreground", "--yes")
        second = latest_attempt(home)
        assert second is not None and second.name == "run-1", again.output
        yield first, second, again.output


@pytest.fixture(scope="module")
def opt(real_h2_layered):
    """The road's H2 optimization's coarse stage's first run,
    ``01_coarse/run-0/`` (:meth:`support.real_runs.RealRun.attempt`)."""
    folder = real_h2_layered.attempt("coarse")
    from molbuilder.runs import run_of
    assert ">> End of run" in run_of(folder).stdout.read_text(
        errors="replace"), "the coarse run did not reach its end"
    return folder


def _run(folder: Path):
    """The run in ``folder``, through the run door."""
    from molbuilder.runs import run_of
    run = run_of(folder)
    assert run is not None, folder
    return run


def _deck_value(deck: Path, key: str) -> str:
    """The value the deck states for ``key`` -- what SIESTA was told."""
    for ln in deck.read_text().splitlines():
        words = ln.split()
        if words and words[0] == key:
            return words[1]
    raise AssertionError(f"{deck.name} states no {key}")


def _template_value(bundle: Path, name: str):
    from molbuilder.template import one, read_template
    return one(read_template((bundle / "H2.template.toml").read_text()),
               name).value


# --------------------------------------------------------------------- #
#  The run's folder, as the Results tab asks it (`model/parse.md` § 5)    #
# --------------------------------------------------------------------- #

def test_the_run_folder_answers_for_its_run(opt):
    """The run's folder is a run (`project-layout.md` § 1.4a), it opens the
    run's own engine output before the progress log prep seeded beside it
    (§ 5.2, § 5.5), and every name is read back with the run's label:
    SIESTA's files, named by ``SystemLabel`` -- its history among them --
    are the engine's, the deck and the output the stage's own, named on its
    stem (`job-contracts.md` § 2.2, § 2.2a)."""
    from molbuilder.runs import folder_answer
    got = folder_answer(opt)
    assert got["place"]["role"] == "run", got["place"]
    assert Path(got["openable"]).name == "H2_01_coarse.out", (
        got["attempts"])
    assert got["status"]["state"] == "finished", got["status"]
    assert Path(got["record"]["deck"]["path"]).name == "H2_01_coarse.fdf", (
        got["record"]["deck"])
    files = {f["name"]: f for f in got["files"]}
    engines = [p.name for p in opt.glob("fdf.*.log")] + [
        "H2.XV", "H2.xyz", "H2.MD.nc"]
    for name in engines:
        assert files[name]["about"] == {"ours": False}, files[name]
    for name, role in (("H2_01_coarse.fdf", ".fdf"),
                       ("H2_01_coarse.out", ".out")):
        assert (files[name]["role"], files[name]["stage"],
                files[name]["about"]["ours"]) == (role, "01_coarse", True), (
            files[name])



def test_the_runs_load_is_its_samples_and_the_iterations_its_mean_is_taken_over(
        opt, real_h2_layered, monkeypatch):
    """`web/results.md` § 3a, `web-api.md` (`GET /api/results/load`): the
    Load chart's answer is the run's samples as its `util.csv` holds them --
    one a data line, on the clock of the monitor's first sample, as many as
    the record counts, each curve its column -- and each SCF iteration of
    the run's timing file at one of its stamps: the iterations the record's
    seconds per iteration is the mean of, its first dropped as warm-up
    (`model/parse.md` § 5c) -- one rule, so the chart and the panel's figure
    cannot disagree.

    THE SILENT FAILURE: a chart of iterations timed by a second rule beside
    the mean's -- the step boundaries a relaxation's mean leaves out drawn
    as iterations."""
    from conftest import point_the_one_door_at
    from support.road import served
    point_the_one_door_at(real_h2_layered.tree.parent, monkeypatch.setenv)
    client = served()
    rec = client.get("/api/results/dir?path=" + str(opt)).get_json()["record"]
    answer = client.get("/api/results/load?path=" + str(opt))
    got = answer.get_json(silent=True)
    assert answer.status_code == 200 and got and got["ok"] is True, (
        answer.status_code, got)
    # THE SAMPLES, AS THE FILE HOLDS THEM: one a data line, on the clock of
    # its first, each curve its column.
    from molbuilder import monitor_log as ML
    from molbuilder.runs import run_of
    run = run_of(opt)
    lines = [ln.split(",") for ln in run.file(".util.csv").read_text().splitlines()[1:]
             if ln.strip()]
    header = run.file(".util.csv").read_text().splitlines()[0].split(",")
    epochs = [float(cells[header.index(ML.CSV_EPOCH)]) for cells in lines]
    assert got["monitored_elapsed_s"] == [round(t - epochs[0], 3) for t in epochs], got
    assert rec["load"]["samples"] == len(lines) > 0, rec["load"]
    cpu = next(c for c in got["curves"] if c["tag"] == "load_cpu")
    assert cpu["values"] == [float(c) if c.strip() else None
                             for c in (cells[header.index(ML.CSV_CPU)] for cells in lines)], cpu
    # EACH ITERATION ON THE SAME CLOCK, at a stamp of the run's timing file,
    # and the record's mean taken over them: one rule.
    stamps = [float(ln.split()[0])
              for ln in run.file(".scf-timing.log").read_text().splitlines() if ln.strip()]
    its = got["iterations"]
    assert len(its) >= 2, its
    assert all(any(abs(it["monitored_elapsed_s"] + epochs[0] - s) < 2e-3 for s in stamps)
               for it in its), its
    secs = [it["seconds"] for it in its]
    mean = sum(secs[1:]) / len(secs[1:])
    assert abs(mean - rec["computation"]["time"]["s_per_iter"]) < 1e-3, (
        mean, rec["computation"]["time"])


def test_the_run_panel_says_when_the_job_started_and_draws_its_load(
        opt, real_h2_layered, page, monkeypatch, tmp_path):
    """`web/results.md` § 3a: the Run panel's closed line says when the job
    started and what the engine took -- a run told no wall, *no time
    limit*; under the panel, the Load card -- its own fold, its bar the
    samples it holds -- opened on its own draws the run's samples in three
    lanes on one time axis -- use, memory, seconds per SCF iteration -- the memory
    read against the node's (a run here, whose monitor states no limit),
    under it what each percentage is a fraction of in the monitor's own
    words, through the page's one chart door -- each lane's title fitted to
    its lane (`web/results.md` § 1.3) -- with the chart's own Export, its curves the chart
    table's `run-load`.

    THE SILENT FAILURE (the person, 2026-12-17): when the job started and
    the wall it had, read hard in the detail list; the run's load over its
    time in no picture, to see whether its parameters were set well.  And
    through 2.116.0, the third lane's title, longer than its lane, ran past
    it."""
    import re

    from conftest import point_the_one_door_at
    from support.live_server import serve
    from support.sidebar import results_on
    point_the_one_door_at(real_h2_layered.tree.parent, monkeypatch.setenv)
    loads = []
    page.on("request", lambda r: loads.append(r.url)
            if "/api/results/load" in r.url else None)
    with serve() as base:
        results_on(page, base, opt)
        panel = page.locator("#results-run-panel")
        panel.locator(".rp-summary").wait_for(timeout=20000)
        line = panel.locator(".rp-summary").inner_text()
        assert re.search(r"started (just now|\S+ ago)", line), line
        assert re.search(r"took \S+, no time limit", line), line
        # THE LOAD CARD, under the Run panel, opened on its own; its bar the
        # samples the run's file holds.
        card = page.locator("#results-load-panel")
        assert card.is_visible(), "no Load card under the Run panel"
        bar = card.locator(".rp-summary").inner_text()
        card.locator(".rp-toggle").click()
        box = card.locator(".rp-load-chart")
        box.locator(".main-svg").first.wait_for(timeout=30000)
        # THE RUN PANEL'S FOLD LEAVES THE CARD AS IT IS: no samples asked
        # again, the chart still drawn.
        before = len(loads)
        panel.locator(".rp-toggle").click()
        panel.locator(".rp-toggle").click()
        page.wait_for_load_state("networkidle")
        assert len(loads) == before and box.locator(".main-svg").count(), (
            before, loads)
        drawn = page.evaluate(
            "() => { const el = document.querySelector('#results-load-panel .rp-load-chart');"
            " const L = el.layout;"
            " return {lanes: Object.keys(L).filter(k => /^yaxis[0-9]*$/.test(k)).sort()"
            "          .map(k => L[k].title.text.replace(/<br>/g, ' ')),"
            "         x: el.data[0].x.slice(0, 4),"
            "         tags: [...new Set(el.data.map(t => t.tag))],"
            "         marks: (L.shapes || []).map(s => [s.tag, s.yref])}; }")
        from support.pages import axis_titles_fitted, titles_out
        fitted = axis_titles_fitted(page, "#results-load-panel .rp-load-chart",
                                    lanes=3)
        basis = card.locator(".rp-load-basis").inner_text()
        from support.pages import chart_exported
        saved = chart_exported(page, box, "NetCDF", tmp_path)
        # A FILE PICKED FROM THE SAME SCAN keeps the chart: no samples asked
        # again, the drawing still there.
        asked = len(loads)
        picker = page.locator("#results-file-picker-select")
        other = page.evaluate(
            "() => { const s = document.getElementById('results-file-picker-select');"
            " return [...s.options].map(o => o.value).find(v => v && v !== s.value); }")
        picker.select_option(other)
        page.wait_for_load_state("networkidle")
        kept = box.locator(".main-svg").count()
    assert asked == 1 and len(loads) == asked and kept, (asked, loads, kept)
    from molbuilder.monitor_log import UTIL_BASIS_TAG
    from molbuilder.runs import run_of
    said = [ln.split(UTIL_BASIS_TAG, 1)[1].strip()
            for ln in run_of(opt).file(".monitor.log").read_text().splitlines()
            if UTIL_BASIS_TAG in ln]
    assert said and basis == said[-1], (basis, said)
    # THE EXPORT HANDS OVER WHAT THE RUN'S FILE HOLDS: the time in seconds
    # since the monitor's first sample, the CPU as sampled (`results.md`
    # § 1.2; the chart table's `run-load`).
    import numpy as np

    from molbuilder import monitor_log as ML
    from molbuilder.postprocess import read_chart_data
    text = run_of(opt).file(".util.csv").read_text().splitlines()
    header, rows = text[0].split(","), [ln.split(",") for ln in text[1:] if ln.strip()]
    epochs = [float(r[header.index(ML.CSV_EPOCH)]) for r in rows]
    cpu = read_chart_data(saved)["groups"]["cpu_percent"]["variables"]
    np.testing.assert_allclose(cpu["monitored_elapsed_s"]["data"][0],
                               [t - epochs[0] for t in epochs], atol=2e-3)
    # A BLANK CELL IS A GAP, the file's NaN.
    np.testing.assert_allclose(
        cpu["cpu_percent"]["data"][0],
        [float(c) if c.strip() else float("nan")
         for c in (r[header.index(ML.CSV_CPU)] for r in rows)], equal_nan=True)
    # Each lane's title in its words, a line break where it is fitted to its
    # lane read as the space it stands for (`web/results.md` § 1.3).
    assert drawn["lanes"] == ["use, %", "memory, GB", "seconds per SCF iteration"], drawn
    assert titles_out(fitted) == [], (
        f"a lane's title leaves its lane, meets the next or starts left of "
        f"the chart: {fitted}")
    assert {"load_cpu", "load_memory", "load_scf_iteration"} <= set(drawn["tags"]), drawn
    assert drawn["marks"] == [["load_node_memory", "y2"]], drawn
    # THE CARD'S BAR: the samples the run's file holds.
    n = len([ln for ln in run_of(opt).file(".util.csv").read_text().splitlines()[1:]
             if ln.strip()])
    assert f"{n} sample{'' if n == 1 else 's'}" in bar, bar
    # THE TIME DRAWN IN HOURS, the route's seconds over 3600.
    from molbuilder.runs import load_of
    secs = load_of(run_of(opt))["monitored_elapsed_s"][:4]
    np.testing.assert_allclose(drawn["x"], [s / 3600 for s in secs])


def test_a_run_picked_off_its_ladder_draws_its_own_load(
        real_h2_layered, page, monkeypatch):
    """`web/results.md` § 3a, § 2.4: a run opened from its calculation's
    ladder shows its Run panel, and the Load card draws that run's
    samples -- asked by the record's own samples file, though the page
    stays bound to the calculation root.

    THE SILENT FAILURE (round 1 of 2.111.0's review): the chart asked by the
    folder the page is bound to, the calculation root, and drew a refusal."""
    from conftest import point_the_one_door_at
    from support.live_server import serve
    from support.sidebar import results_on
    point_the_one_door_at(real_h2_layered.tree.parent, monkeypatch.setenv)
    with serve() as base:
        results_on(page, base, real_h2_layered.bundle)
        page.locator(".results-ladder-open[aria-pressed]").first.click()
        page.locator("#results-run-panel .rp-summary").wait_for(timeout=30000)
        card = page.locator("#results-load-panel")
        assert card.is_visible(), "no Load card for the run picked off the ladder"
        card.locator(".rp-toggle").click()
        # THE CHART'S BOX SETTLES: drawn, or a sentence in its place.
        page.wait_for_function(
            "() => { const b = document.querySelector('#results-load-panel .rp-load-chart');"
            " return b && (b.querySelector('.main-svg')"
            "              || !b.textContent.startsWith('Reading')); }", timeout=30000)
        drawn = card.locator(".rp-load-chart .main-svg").count()
        said = card.locator(".rp-load-basis").inner_text()
    assert drawn and "cpu% of" in said, (drawn, said)


def test_a_viewer_polling_a_restarted_server_goes_on_with_its_file(
        opt, real_h2_layered, monkeypatch):
    """`web/trajectory.md` § 5, `web-api.md` (`GET /api/watch/data`): the
    viewer's poll names its file, so a server restarted under an open
    viewer -- holding no file, as a new process does -- takes it up and
    answers with its frames, as a load would.

    THE SILENT FAILURE (B3, the person's choice of 2026-12-07, "option 1"):
    after `serve restart`, every open viewer saying *No file loaded yet.* in
    red until its page was reloaded."""
    from conftest import point_the_one_door_at
    from molbuilder.runs import run_of
    from molbuilder.web.blueprints import watch
    from support.road import served
    point_the_one_door_at(real_h2_layered.tree.parent, monkeypatch.setenv)
    out = run_of(opt).stdout
    # A SERVER PROCESS JUST STARTED holds no file.
    monkeypatch.setitem(watch._state, "path", None)
    got = served().get("/api/watch/data?path=" + str(out)).get_json()
    assert got and got.get("ok") is True and got.get("changed") is True, got
    assert got["path"] == str(out) and got["data"], sorted(got)

def test_the_run_reads_its_own_deck(opt, real_h2_layered, monkeypatch):
    """The Results load of the run shows atom 0 held in the isolated 10 Å box
    this module wrote; the run reads its own deck (user, 2026-10-04: *"make
    sure that it does make each run sees its own .fdf"*); and SIESTA's own
    ``H2.xyz``, opened as a structure, carries the same box at the engine's
    origin (`model/structure-periodicity.md` § 6.0)."""
    from conftest import point_the_one_door_at
    from support.road import served
    from molbuilder.workingcopy_structure import StructureCodec
    bundle = real_h2_layered.bundle
    # THE PROJECTS TREE THE RUN WAS MADE IN, the one door pointed at it.
    point_the_one_door_at(real_h2_layered.tree.parent, monkeypatch.setenv)
    d = served().post(
        "/api/watch/load", json={"path": str(opt)}).get_json()
    assert d["ok"] is True, d
    # WHAT THE RUN SAYS OF ITS STRUCTURE rides frame 0's envelope, the
    # structure once (`web-api.md` § 1): its deck's labels, its box.
    box = d["structure"]["metadata"]
    held = box["regions"]["frozen_atoms"]
    assert held == [0], box["regions"]
    assert box["axis_kind"] == ["isolated"] * 3, box
    assert box["engine_offset"] == [0.0, 0.0, 0.0], box
    np.testing.assert_allclose(box["cell"], np.eye(3) * _BOX, atol=1e-4)
    # ITS OWN OUTPUT NAMES ITS COMPANIONS AND ITS HELD ATOMS (§ 5.3).
    rt = d["data"]["runtime_info"]
    assert rt.get("mdnc_source") == "H2.MD.nc", rt
    assert rt.get("frozen_atoms") == [0], rt
    # ITS OWN DECK STATES ITS CONTRACT, the deck named by its place in the
    # projects tree (`model/parse.md` § 5b).
    from molbuilder.projects import address
    calc = d["structure"]["info"]["calculation"]
    assert calc["source"] == address(_run(opt).folder / "H2_01_coarse.fdf"), \
        calc
    assert calc["contract"]["basis_size"] == _template_value(
        bundle, "basis_size"), calc

    own = StructureCodec().load(_run(opt).on_label(".xyz"))
    assert own.cell is not None, "the run's box never reached its H2.xyz"
    np.testing.assert_allclose(np.asarray(own.cell), np.eye(3) * _BOX,
                               atol=1e-4)
    np.testing.assert_allclose(own.engine_offset, np.zeros(3))


# --------------------------------------------------------------------- #
#  The run's .XV (`parse/coords.py`, `molbuilder xv2xyz`)                 #
# --------------------------------------------------------------------- #

def _xv(folder: Path) -> Path:
    """SIESTA's own ``<label>.XV`` in the run's folder, asked of the run
    door (`Run.on_label`)."""
    got = _run(folder).on_label(".XV")
    assert got is not None, sorted(p.name for p in folder.iterdir())
    return got


def _xv_as_written(xv: Path):
    """The ``.XV`` read as SIESTA writes it -- three cell rows, the atom
    count, one row per atom ``species Z x y z vx vy vz`` -- in Bohr."""
    rows = xv.read_text().split("\n")
    cell = np.array([[float(w) for w in rows[i].split()[:3]]
                     for i in range(3)])
    n = int(rows[3].split()[0])
    atoms = [rows[4 + i].split() for i in range(n)]
    return cell, [int(a[1]) for a in atoms], np.array(
        [[float(w) for w in a[2:5]] for a in atoms])


def test_the_xv_reader_reads_what_siesta_wrote(opt):
    """Elements keyed off Z, coordinates and the cell converted Bohr -> Å,
    and a file that states a lattice yields a structure that has one -- its
    axis kinds `Structure`'s own (`model/structure-periodicity.md` § 2)."""
    from molbuilder.constants import BOHR_ANGSTROM
    from molbuilder.parse.coords import read_xv, read_xv_cell, \
        read_xv_with_cell
    xv = _xv(opt)
    cell_bohr, zs, pos_bohr = _xv_as_written(xv)
    assert zs == [1, 1]
    s = read_xv(xv)
    assert s.elements == ["H", "H"]
    np.testing.assert_allclose(s.positions, pos_bohr * BOHR_ANGSTROM,
                               rtol=1e-9)
    np.testing.assert_allclose(read_xv_cell(xv), cell_bohr * BOHR_ANGSTROM,
                               rtol=1e-9)
    # ...and that cell is the run's 10 Å box
    np.testing.assert_allclose(read_xv_cell(xv), np.eye(3) * _BOX, atol=1e-4)
    struct, cell = read_xv_with_cell(xv)
    assert struct.cell is not None
    np.testing.assert_allclose(np.asarray(struct.cell), cell, atol=1e-9)
    assert struct.axis_kind == ("periodic", "periodic", "periodic")


def test_xv2xyz_writes_the_pair_and_the_next_deck_takes_its_frame(opt,
                                                                  tmp_path):
    """A bare ``.XV`` becomes the PAIR, so the cell has somewhere to go, and
    what prep reopens -- through the one read door, `StructureCodec.load` --
    is the run's frame: the cell, and the coordinates at the engine's origin
    -- a stated offset of 0 (`model/structure-periodicity.md` § 6.0)."""
    from click.testing import CliRunner

    from molbuilder import cli
    from molbuilder.cell import to_engine
    from molbuilder.parse.coords import read_xv
    from molbuilder.workingcopy_structure import StructureCodec
    out = tmp_path / "h2.xyz"
    res = CliRunner().invoke(cli.cli, ["xv2xyz", str(_xv(opt)),
                                       str(out)])
    assert res.exit_code == 0, res.output
    assert out.is_file() and (tmp_path / "h2.molstruct.json").is_file()
    assert out.read_text().splitlines()[0].strip() == "2"
    s = StructureCodec().load(out)
    np.testing.assert_allclose(np.asarray(s.cell), np.eye(3) * _BOX,
                               atol=1e-4)
    assert s.axis_kind == ("periodic", "periodic", "periodic")
    frame = to_engine(s)
    assert frame.stated, "the pair lost the .XV's origin"
    np.testing.assert_allclose(frame.positions,
                               read_xv(_xv(opt)).positions, atol=1e-6)


def test_xv2xyz_from_run_takes_what_the_run_declared(opt, tmp_path):
    """``--from-run``: the atom the run's deck holds and the axes its
    structure stated -- isolated, the 10 Å box written here -- on the
    ``.XV``'s own cell at the engine's origin; the run's deck is the one the
    run door names (`runs.run_of`, `runs.declared`; plan D19)."""
    from click.testing import CliRunner

    from molbuilder import cli
    from molbuilder.workingcopy_structure import StructureCodec
    out = tmp_path / "h2.xyz"
    res = CliRunner().invoke(cli.cli, ["xv2xyz", str(_xv(opt)),
                                       str(out), "--from-run"])
    assert res.exit_code == 0, res.output
    assert "H2_01_coarse.fdf" in res.output, res.output
    # EACH HELD LABEL NAMED with its count (`Structure.held_labels_words`).
    assert "1 frozen_atoms, " in res.output, res.output
    got = StructureCodec().load(out)
    assert got.label(FROZEN_LABEL) == [0]
    assert got.axis_kind == ("isolated", "isolated", "isolated")
    np.testing.assert_allclose(np.asarray(got.cell), np.eye(3) * _BOX,
                               atol=1e-4)
    np.testing.assert_allclose(got.engine_offset, np.zeros(3))


def test_xv2xyz_from_run_refuses_a_xv_no_run_of_ours_holds(opt, tmp_path):
    """The flag says a run is there: the run's ``.XV`` taken out to a folder
    no calculation marks has nothing declaring its atoms, so it is refused
    by name -- never written at the defaults as if a run had said so."""
    import shutil

    from click.testing import CliRunner

    from molbuilder import cli
    away = tmp_path / "H2.XV"
    shutil.copy(_xv(opt), away)
    out = tmp_path / "h2.xyz"
    res = CliRunner().invoke(cli.cli, ["xv2xyz", str(away), str(out),
                                       "--from-run"])
    assert res.exit_code != 0
    assert "no run of ours holds" in res.output, res.output
    assert not out.exists()


# --------------------------------------------------------------------- #
#  The output and its companions (`model/parse.md` § 3, § 5c, § 5d)      #
# --------------------------------------------------------------------- #

def test_the_registry_reads_the_output_as_siestas(opt):
    """The output SIESTA wrote is claimed by exactly one parser, SIESTA's,
    and read as a trajectory with frames (`model/parse.md` § 3: `detect`
    returns the one parser whose `can_parse` is true -- none, or two, is
    refused; registration order is not precedence).

    THE SILENT FAILURE: a real SIESTA output claimed by no parser or by
    two -- a new parser's `can_parse` matching it -- so nothing opens the
    run's own output; only SIESTA's real output can show it."""
    from molbuilder.parse import TrajectoryResult, detect, parse
    from molbuilder.parse.engines import SiestaOutFileParser
    assert detect(_run(opt).stdout) is SiestaOutFileParser
    res = parse(_run(opt).stdout)
    assert isinstance(res, TrajectoryResult)
    assert (res.result_kind, res.source_format, res.parser_name) == (
        "trajectory", "siesta", "siesta")
    assert res.frames


def test_the_convergence_targets_are_the_decks_read_from_its_echo(opt):
    """What the run was asked to reach, from SIESTA's own echo of the deck --
    never a default reproduced: the force tolerance and the SCF cap the
    coarse deck states."""
    from molbuilder.parse import parse
    deck = _run(opt).deck
    ct = parse(_run(opt).stdout).runtime_info.get(
        "convergence_targets")
    assert ct is not None and ct.get("source") == "siesta_input_echo", ct
    assert ct.get("max_force_tol_eV_per_A") == pytest.approx(
        float(_deck_value(deck, "MD.MaxForceTol"))), ct
    assert ct.get("max_scf_iter") == int(_deck_value(deck,
                                                     "MaxSCFIterations")), ct


def test_the_run_states_the_build_it_ran_and_its_solver(opt):
    """The header SIESTA printed and the solver it resolved
    (`siesta_grammar.read_build_line`, ``read_diag_line``): the version and
    the MPI build the env's recipe pins (`envs/recipes.py`,
    ``siesta=5.4.2=mpi_openmpi_*``), and no token SIESTA does not write."""
    from molbuilder.envs.recipes import _SIESTA
    from molbuilder.parse import parse
    spec = next(p.spec for p in _SIESTA.conda_packages
                if p.spec.startswith("siesta="))
    _, version, build = spec.split("=")
    traj = parse(_run(opt).stdout)
    got = traj.runtime_info["siesta_build"]
    assert got["version"].startswith(version), got
    assert build.startswith("mpi") and "MPI" in got["parallelisations"], got
    assert traj.runtime_info["siesta_diag"].get("algorithm"), traj.runtime_info
    # A PRINTED LOGICAL STORED AS ONE (`model/parse.md`, the solver row): the
    # run's `Parallel over k = F`, read by fdf's words, never the letter left
    # for a page to read.
    assert traj.runtime_info["siesta_diag"]["parallel_over_k"] is False, (
        traj.runtime_info["siesta_diag"])
    assert [w for w in traj.parse_warnings
            if w.category == "runtime_info"] == []


def test_a_relaxations_step_boundaries_are_not_iterations(opt):
    """The run's SCF-timing log, ``<epoch> <iscf> <row>`` a line: the delta
    into a row whose iteration is 1 spans the previous SCF's end, the forces,
    the move and the next step's setup, and the phase's first delta can
    carry warm-up -- neither is an iteration (`scf_timing_rows`,
    `model/parse.md` § 5c).  And the run's record states those figures, read
    from this file alone (§ 5c, *A run's timing file is chosen by one
    door*; 2.64.0).

    MUTATION THIS MUST FAIL AGAINST: keep the deltas into iteration 1; the
    record timed by prep's seeded progress log (no rate, zero iterations)
    instead of the run's own `.scf-timing.log`."""
    from molbuilder.parse.instruments.scf_timing_rows import \
        scf_timing_metrics
    text = _run(opt).file(".scf-timing.log").read_text()
    rows = [ln.split() for ln in text.splitlines() if ln.strip()]
    starts = sum(1 for r in rows if r[1] == "1")
    assert starts >= 2, "a relaxation of one SCF shows no boundary"
    epochs = [float(r[0]) for r in rows]
    within = [b - a for a, b, r in zip(epochs, epochs[1:], rows[1:])
              if r[1] != "1"][1:]
    m = scf_timing_metrics(text)
    assert m["rows"] == len(rows), m
    assert m["iters_measured"] == len(within) == len(rows) - starts - 1, m
    # stated to the millisecond, the precision it is reported at
    assert m["s_per_iter"] == pytest.approx(sum(within) / len(within),
                                            abs=5e-4), m
    # THE RUN'S RECORD TIMES IT BY THIS FILE ALONE (2.64.0; `model/parse.md`
    # § 5c: a run whose output the catalogue cuts a tee from "is timed by
    # that tee alone ... since its progress log is prep's seed"; § 5d.1b,
    # the `instruments` row): the figures the Results tab shows are this
    # file's -- never the seed's, which read as zero iterations.
    from molbuilder.runs import record_of
    timed = record_of(_run(opt))["computation"]["time"]
    assert (timed.get("s_per_iter"), timed.get("iters_measured")) == (
        m["s_per_iter"], m["iters_measured"]), timed


def test_the_engines_own_log_says_what_it_used_and_what_nobody_set(opt):
    """SIESTA's ``fdf.<stamp>.log`` (`model/parse.md` § 5d.2-5d.3): every
    key SIESTA read, with the value it read -- a key the deck carries reads
    as set, any other as SIESTA's default; a block is found by the deck's
    own spelling, fdf's label rule."""
    from molbuilder.parse import detect
    from molbuilder.parse.fdf import fdf_key
    deck = _run(opt).deck
    stated, blocks = set(), set()
    for ln in deck.read_text().splitlines():
        words = ln.split()
        if not words or words[0].startswith("#"):
            continue
        if words[0].lower() == "%block":
            blocks.add(fdf_key(words[1]))
        elif not words[0].startswith("%"):
            stated.add(fdf_key(words[0]))
    [log] = list(opt.glob("fdf.*.log"))
    res = detect(log).parse(log)
    assert res.result_kind == "engine-params"
    one_reading = {k: v for k, v in res.params.items() if "default" in v}
    assert one_reading, res.params
    for key, p in one_reading.items():
        assert p["default"] is (key not in stated), (key, p)
    assert any(p["default"] for p in one_reading.values()), (
        "SIESTA read no key the deck left to it")
    mesh = res.params[fdf_key("MeshCutoff")]
    assert (mesh["number"], mesh["unit"], mesh["default"]) == (
        float(_deck_value(deck, "MeshCutoff")), "Ry", False), mesh
    for name in blocks:
        assert name in res.blocks, (name, sorted(res.blocks))
    # A BLOCK'S ROWS AND NOTHING ELSE: `LatticeConstant`, looked up while
    # SIESTA reads `LatticeVectors`, is a setting read, never a row of it.
    assert len(res.blocks[fdf_key("LatticeVectors")]) == 3, res.blocks
    assert fdf_key("LatticeConstant") in res.params


# --------------------------------------------------------------------- #
#  SIESTA's history, each run's own (`job-contracts.md` § 2.2;           #
#  `model/parse.md` § 5a)                                                #
# --------------------------------------------------------------------- #

def _md_nc(folder: Path) -> Path:
    """SIESTA's own ``<label>.MD.nc`` in the run's folder, asked of the run
    door (`Run.on_label`)."""
    got = _run(folder).on_label(".MD.nc")
    assert got is not None, sorted(p.name for p in folder.iterdir())
    return got


def test_the_history_is_found_by_the_output_s_own_name(opt):
    """The output, ``H2_01_coarse.out``, prints the ``SystemLabel`` it ran
    under, and the run's history is SIESTA's ``H2.MD.nc``, named by that
    label -- which is how the output finds its own, read back with the label
    it prints as the reading pass read it (`siesta_mdnc.sibling_md_nc`,
    § 4a, § 5.3) -- and the output's frames are upgraded from it.

    MUTATION THIS MUST FAIL AGAINST: the history not named from the label
    the output prints -- the trajectory keeps the output's four-decimal
    coordinates."""
    from molbuilder.parse import parse
    res = parse(str(_run(opt).stdout))
    assert res.runtime_info.get("mdnc_source") == _md_nc(opt).name, (
        res.runtime_info)
    assert res.runtime_info.get("mdnc_coords_upgraded", 0) >= 1, (
        res.runtime_info)


def test_the_history_is_claimed_by_its_reader_and_routed_there(opt):
    """Its reader claims the ``.MD.nc`` and declines the output beside it --
    the other half of the same run, whose parser reads its run state and its
    SCF -- and the registry routes the history to it."""
    from molbuilder.parse import parse
    from molbuilder.parse.engines.siesta_mdnc import SiestaMdNcFileParser
    assert SiestaMdNcFileParser.can_parse(_md_nc(opt))
    assert not SiestaMdNcFileParser.can_parse(_run(opt).stdout)
    res = parse(str(_md_nc(opt)))
    assert (res.parser_name, res.source_format) == ("siesta-mdnc",
                                                    "siesta-mdnc")


def test_the_history_says_only_what_it_holds(opt):
    """No run state -- a complete-looking history may belong to a live
    run -- no forces and no SCF; coordinates converted from Bohr by the
    file's own attribute (an H2 bond, Å)."""
    from molbuilder.parse import parse
    res = parse(str(_md_nc(opt)))
    assert res.run_state == "unknown"
    assert res.frames
    assert all(f.forces is None and f.scf_history is None
               for f in res.frames)
    for f in res.frames:
        bond = float(np.linalg.norm(f.structure.positions[1]
                                    - f.structure.positions[0]))
        assert 0.5 < bond < 1.3, f"bond {bond} Å -- the unit looks wrong"


def test_a_frames_geometry_and_energy_belong_to_one_step(opt):
    """A history row holds the geometry about to be tried beside the energy
    of the one just evaluated; the reader pairs each energy with its own
    geometry -- checked against the output of the same run, to the output's
    printing precision -- and the last geometry, not yet evaluated, has no
    energy.  The per-step series move with the energy."""
    from molbuilder.parse import parse
    from molbuilder.parse.engines.siesta_mdnc import align_to_reference
    nc = parse(str(_md_nc(opt)))
    out = parse(str(_run(opt).stdout))
    mapping = align_to_reference(out.frames, nc.frames)
    compared = 0
    for i, j in enumerate(mapping):
        if j is None:
            continue
        e_out, e_nc = out.frames[i].energy, nc.frames[j].energy
        if e_out is None or e_nc is None:
            continue
        compared += 1
        assert abs(e_out - e_nc) < 5e-4, (i, j, e_out, e_nc)
    assert compared >= 2, f"only {compared} frame(s) compared"
    assert nc.frames[-1].energy is None
    eks = nc.runtime_info.get("mdnc_eks_eV")
    assert eks is not None and len(eks) == len(nc.frames)
    assert all((f.energy is None) == (e is None)
               for f, e in zip(nc.frames, eks))


def test_the_output_keeps_its_frames_and_the_history_matches_in_order(opt):
    """The output defines the frame list and opens with the input geometry,
    which the history never stores; the history only upgrades the frames it
    matches, in its own order, each row once (`model/parse.md` § 5a, *The
    SIESTA case*: the primary file owns the frame list; no row for the
    input geometry; a row matched by coordinates)."""
    from molbuilder.parse import parse
    from molbuilder.parse.engines.siesta_mdnc import align_to_reference
    out = parse(str(_run(opt).stdout))
    nc = parse(str(_md_nc(opt)))
    mapping = align_to_reference(out.frames, nc.frames)
    assert len(mapping) == len(out.frames)
    assert mapping[0] is None
    # THE INPUT GEOMETRY, in the engine's frame: the atoms this module wrote,
    # placed in the box by the deck (`model/structure-periodicity.md` § 6.0)
    first = np.asarray(out.frames[0].structure.positions)
    np.testing.assert_allclose(first - first[0],
                               np.array(_H2) - np.array(_H2[0]), atol=1e-4)
    assert out.frames[0].energy is not None
    matched = [j for j in mapping if j is not None]
    assert len(matched) >= 2 and matched == list(range(len(matched))), mapping


# --------------------------------------------------------------------- #
#  A run out of moves, and launched again (`running-a-job.md` § 3.5)     #
# --------------------------------------------------------------------- #

def test_the_export_holds_what_the_runs_steps_hold(real_h2_layered, monkeypatch):
    """`engines/optimization-postprocessing.md` § 6: on a real SIESTA ladder, the
    exported file's every step is what `read_steps` hands back of each run, in
    the ladder's order, the stress as the run printed it.  The silent
    failure: a row of one run read as another's, or an atom's as another's."""
    from conftest import point_the_one_door_at
    from molbuilder.parse.engines.siesta_grammar import STRESS_VOIGT
    from molbuilder.postprocess import read_steps, read_steps_data
    from molbuilder.runs import RunStepsError, run_of
    bundle = real_h2_layered.bundle
    point_the_one_door_at(real_h2_layered.tree.parent, monkeypatch.setenv)
    to = bundle.parent / "exported"
    said = molbuilder("jobset", "export", "--format", "netcdf", "--to", to,
                      "--bundle", bundle)
    assert said.exit_code == 0, said.output
    data = read_steps_data(next(to.glob("*.optimization.nc")))
    got = {k: v["data"] for g in ("runs", "steps")
           for k, v in data["groups"][g]["variables"].items()}
    scf = {k: v["data"] for k, v in
           data["groups"]["steps/scf"]["variables"].items()}
    at = 0
    for r, run in enumerate(got["run"]):
        try:
            steps = read_steps(bundle / run)
        except RunStepsError:
            # ITS REFUSAL, named as the file names the run.
            with monkeypatch.context() as here:
                here.chdir(bundle)
                with pytest.raises(RunStepsError) as refused:
                    read_steps(run)
            assert got["said"][r] == str(refused.value)
            continue
        k = len(steps.energy_ev)
        where = slice(at, at + k)
        assert set(got["run_of_step"][where]) == {run}
        np.testing.assert_allclose(got["position_ang"][where],
                                   steps.positions_ang)
        np.testing.assert_allclose(got["force_ev_per_ang"][where],
                                   steps.forces_ev_per_ang)
        # EACH STEP'S SCF (`model/datafiles.md` § 9.0.6, § 9.5): a step
        # with an energy ran one, its last row's energy the step's to the
        # 0.0001 eV SIESTA's output prints (§ 2a rule 2); the final geometry
        # a relaxation ends on ran none; each row as the run door hands it
        # back, as SIESTA's declaration names its columns.
        for s, rows in enumerate(steps.scf_rows):
            i = at + s
            if np.isfinite(got["total_energy_ev"][i]):
                assert scf["scf_cycles"][i] == len(rows) > 0, (run, s)
                np.testing.assert_allclose(
                    scf["scf_energy_ev"][i, len(rows) - 1],
                    got["total_energy_ev"][i], atol=1e-4)
            else:
                assert scf["scf_cycles"][i] == -1 and not rows, (run, s)
            for column, key in (("scf_iscf", "cycle"),
                                ("scf_energy_ev", "energy"),
                                ("scf_ddmax", "dDmax"),
                                ("scf_dhmax_ev", "dHmax"),
                                ("scf_fermi_level_ev", "ef")):
                np.testing.assert_allclose(
                    scf[column][i, :len(rows)],
                    [np.nan if r.get(key) is None else r[key] for r in rows])
        # THE STRESS AS THE RUN PRINTED IT, its line read here by the grammar.
        out = run_of(bundle / run).stdout
        printed = [[float(v) for v in m.group(1).split()]
                   for m in map(STRESS_VOIGT.match,
                                out.read_text(errors="replace").splitlines())
                   if m]
        np.testing.assert_allclose(got["stress_kbar"][where][0], printed[0])
        at += k
    assert at == len(got["step"])
    # WHAT A HAND-OVER RECORDED: `medium` continued from `coarse`'s newest run.
    medium = list(got["run"]).index(real_h2_layered.attempt("medium").relative_to(
        bundle).as_posix())
    assert got["continued_from"][medium] == real_h2_layered.attempt(
        "coarse", 2).relative_to(bundle).as_posix(), got["continued_from"]
    # EVERY RUN FOLDER THE LADDER HOLDS, by what is on disk.
    assert sorted(p.relative_to(bundle).as_posix()
                  for p in bundle.glob("[0-9]*/run-*")) == sorted(got["run"])


def test_a_relaxation_out_of_moves_ends_finished_not_converged(capped):
    """One move allowed: SIESTA exits 0 printing ``Final (unrelaxed)``
    coordinates, and the run reads *finished, not converged* -- its
    convergence column ``geometry NO`` -- never an SCF stop
    (`running-a-job.md` § 3.5, § 4.2).

    THE SILENT FAILURES: a relaxation out of moves read as converged, or as
    failed by an SCF it did not stop on."""
    from molbuilder.parse.engines._run_ending import ending_of
    from molbuilder.parse.engines.siesta_grammar import SCF_NOT_CONV_MARKER
    from molbuilder.runs import state_of
    first, _, _ = capped
    run = _run(first)
    end = ending_of(run.stdout)
    assert end.relaxed is False and end.cause != SCF_NOT_CONV_MARKER, end
    st = state_of(run)
    assert (st.state, st.converged_words) == ("finished", "geometry NO"), st


def test_a_relaxation_out_of_moves_launched_again_continues_warm(capped):
    """To continue is to launch again (`project-layout.md` § 1.6.1;
    `running-a-job.md` § 3.5): the run that ran out of moves holds its one
    start -- its session log, its banner saying it started clean, its
    conclusion marker -- and the stage launched again opens ``run-1``, which
    records ``run-0`` as the run it continues from, holds the restart file
    it saved, and says in its own banner that SIESTA will load it
    (`job-contracts.md` § 4.4).

    THE SILENT FAILURES: a launch again that starts cold, its relaxation
    begun again from the structure -- the restart file copied and never
    read; a new run that names no run it
    continues, or another; the launch saying of the run it continues from
    a verdict the status column does not (`job-system.md` § 5.4: in the
    status column's words).  MUTATION THIS MUST FAIL
    AGAINST: launch again copying none of the run's restart files; the
    continuation judging the run's forces itself (to 2.69.12), which said
    *NOT converged* beside the column's *geometry NO*."""
    from molbuilder.runrecord import RunRef, launch_record, read_continued_from
    first, again, said = capped
    assert "; geometry NO): copied " in said, said
    for folder in (first, again):
        run = _run(folder)
        assert run.session_log is not None and run.file(".concluded"), (
            sorted(p.name for p in folder.iterdir()))
    started = _run(first).session_log.read_text(errors="replace")
    assert "a clean start (no restart file here)" in started, started
    assert read_continued_from(again) == RunRef.read("01_coarse/run-0")
    assert launch_record(again)["continued_from"] == "01_coarse/run-0"
    assert (again / "H2.XV").is_file(), sorted(
        p.name for p in again.iterdir())
    mode = next((ln for ln in _run(again).session_log.read_text(
        errors="replace").splitlines() if "continues (engine will load" in ln),
        None)
    assert mode is not None and "H2.XV" in mode, mode
    # ...AND SIESTA STARTED WHERE RUN-0 STOPPED (`job-system.md` § 5.4):
    # run-1's first step is at the geometry run-0 saved in its restart
    # file, never at the input's -- each read by the parse registry.
    import numpy as np
    from molbuilder.parse.registry import parse

    def first_geometry(folder):
        return next(fr.structure.positions
                    for fr in parse(_run(folder).stdout).frames
                    if fr.structure is not None)
    saved = parse(_run(first).on_label(".XV")).structure.positions
    assert not np.allclose(saved, first_geometry(first), atol=1e-4), saved
    assert np.allclose(first_geometry(again), saved, atol=1e-4), (
        first_geometry(again), saved)


def test_a_stage_that_continued_from_another_holds_its_records(real_h2_layered,
                                                              monkeypatch):
    """`model/structure.md` § 2.2a: a stage that
    continued from an earlier stage's run starts with what that run's
    structure said of itself -- the structure the medium stage's run gives
    holds the coarse run's records in its record history, each *left when it
    entered* the medium run, at its launch.  The road's H2, its coarse stage
    run with the engine, then its medium stage launched from it
    (``real_h2_layered``), read in the tree it was made in.  THE SILENT
    FAILURE: the relaxation the medium stage's geometry came from nowhere on
    the structure it gives."""
    from conftest import point_the_one_door_at
    from molbuilder.projects import address
    from molbuilder.runrecord import launch_record, read_continued_from
    from molbuilder.runs import openable, run_of, view_of
    point_the_one_door_at(real_h2_layered.tree.parent, monkeypatch.setenv)
    medium = real_h2_layered.attempt("medium")
    coarse = read_continued_from(medium).path(real_h2_layered.bundle)
    earlier = run_of(coarse)
    said = view_of(earlier, output=openable(coarse)[0]).info
    run = run_of(medium)
    history = (view_of(run, output=openable(medium)[0]).info or {}).get(
        "record_history") or []
    entered = (f"left when it entered {address(medium)}",
               launch_record(medium)["launched_at"])
    carried = [(e["record"], e["value"]) for e in history
               if (e["why"], e["left_at"]) == entered]
    assert carried == [(key, said[key]) for key in ("calculation", "relaxation")
                       if key in said] and carried, history


# --------------------------------------------------------------------- #
#  A relaxation that did not finish (`running-a-job.md` § 4.2)           #
# --------------------------------------------------------------------- #

def _first_move_done(real_h2_layered):
    """``(its output name, its output)``: the road's H2 coarse run's own
    output as it stood when its first move was done -- its SCF converged,
    its energy and forces printed -- and its second not begun (the run's
    own lines, `support.replay.Output`)."""
    from support.replay import Output
    run = real_h2_layered.attempt("coarse")
    o = Output(run)
    assert len(o.moves) >= 2, "the coarse relaxation made fewer than two moves"
    return _run(run).stdout.name, "".join(o.lines[:o.moves[1]])


def _relaxation_that_wrote(tmp_path, monkeypatch, real_h2_layered, then):
    """An H2 relaxation on the road (`support.road.prepared_here`, its label
    the road run's), whose job writes the road run's output as it stood
    after its first move (:func:`_first_move_done`) into its run's folder --
    where its run script runs -- then runs ``then``: ``(the calculation, its
    run's folder)``.  No engine runs."""
    from support.road import prepared_here
    name, text = _first_move_done(real_h2_layered)
    held = tmp_path / "first-move.out"
    held.write_text(text)
    bundle, run, _names = prepared_here(
        tmp_path, monkeypatch, f"cp {held} {name}; {then}", name="H2")
    return bundle, run


@pytest.mark.parametrize("asked", ["the steps file an export writes",
                                   "the relaxation record the Results tab "
                                   "serves"])
def test_a_killed_relaxation_states_that_its_run_failed(
        tmp_path, monkeypatch, real_h2_layered, asked):
    """A relaxation killed after its first step must state, in its steps
    file and its relaxation record, that its run failed, beside its file's
    own ending -- the record in its words too, *…not reaching it; its run:
    failed* -- or a person reads a dead run as still running
    (`engines/optimization-postprocessing.md` § 3; `model/parse.md`
    § 5b.1)."""
    from molbuilder.postprocess import export, read_steps_data
    from support.road import jobset, served
    bundle, run = _relaxation_that_wrote(tmp_path, monkeypatch,
                                         real_h2_layered, "kill -KILL $$;")
    done = jobset("launch", "task", "--stage", "coarse", "--bundle", bundle,
                  "--mode", "direct", "--foreground", "--yes")
    assert done.exit_code == 1, done.output
    if asked == "the steps file an export writes":
        from molbuilder.persist import notes
        written = export(bundle, tmp_path / "exported")
        with notes() as heard:
            data = read_steps_data(next(
                p for p in written.files
                if p.name.endswith(".optimization.nc")))
        runs = {k: v["data"] for k, v in
                data["groups"]["runs"]["variables"].items()}
        at = list(runs["run"]).index(run.relative_to(bundle).as_posix())
        assert runs["run_state"][at] == "failed", runs["run_state"]
        assert runs["file_ending"][at] == "running", runs["file_ending"]
        # READ AS WRITTEN: no older file's row said of it.
        assert not any("file_ending" in n for n in heard), heard
    else:
        loaded = served().post("/api/watch/load",
                               json={"path": str(run)}).get_json()
        assert loaded["ok"] is True, loaded
        record = loaded["structure"]["info"]["relaxation"]
        assert record["run_state"] == "failed", record
        assert record["file_ending"] == "running", record
        # ITS WORDS SAY SO (`model/parse.md` § 5b.1, `execution/
        # running-a-job.md` § 4.2): the target it did not reach, then how
        # its run stood.
        assert record["converged"] is False, record
        assert record["said"].endswith(
            "not reaching it; its run: failed."), record["said"]


@pytest.mark.parametrize("then, refused", [
    ("false;", "ended with exit code 1"),
    ("kill -KILL $$;", "ended without concluding"),
    ("sleep 60;", None),
], ids=["it concluded with an error", "its job ended without concluding",
        "it is still going"])
def test_a_cited_relaxation_is_read_by_its_state_before_its_verdict(
        tmp_path, monkeypatch, real_h2_layered, then, refused):
    """A relaxation cited while its output already reports a converged SCF
    must be read by its state before its verdict -- or a run still going is
    refused as one that relaxed no geometry, and a failed one refused for
    the wrong reason (`engines/transport.md` § 3.1, *How the citation is
    read*).  A cited relaxation that ended with an error, or whose job ended
    without concluding -- killed outright, its process gone -- is refused
    when the calculation is described, naming the way on, before anything
    is written, and the Transport tab answers it *not citable* in the same
    words, holding nothing; a run still going is legal -- described, and
    the tab says how it stands.  Each job writes the road run's output as it
    stood after its first move, then concludes with an error, is killed
    outright, or is left running in the background."""
    from contextlib import ExitStack
    from molbuilder.projects import address
    from support.road import jobset, left_in_the_background, served
    bundle, run = _relaxation_that_wrote(tmp_path, monkeypatch,
                                         real_h2_layered, then)
    launch = ("task", "--stage", "coarse", "--bundle", bundle)
    with ExitStack() as going:
        if refused is None:
            going.enter_context(left_in_the_background(*launch))
        else:
            done = jobset("launch", *launch, "--mode", "direct",
                          "--foreground", "--yes")
            assert done.exit_code == 1, done.output
        r = molbuilder("describe", "--engine", "siesta", "--calculation",
                       "transport", "--bundle", "P/transport/T",
                       "--slot", f"junction={address(run)}")
        tab = served().get(
            f"/api/transport/describe_attempt?path={address(run)}"
            f"&engine=siesta").get_json()
    if refused is None:
        assert r.exit_code == 0, r.output
        assert tab["citation"] == address(run), tab
        assert tab["summary"].startswith("not concluded -- "), tab
    else:
        words = " ".join(r.output.split())
        assert r.exit_code != 0, words
        assert refused in words, words
        assert ("launch the relaxation again and cite the run that "
                "finishes") in words.lower(), words
        assert "or cite another optimization's run" in words, words
        assert not (bundle.parents[1] / "transport" / "T").exists()
        assert tab["citation"] is None, tab
        assert refused in tab["summary"], tab["summary"]
