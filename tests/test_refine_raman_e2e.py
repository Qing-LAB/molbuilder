"""A *Refine Raman* stage on a real run (`engines/vibration-raman.md` § 3): the
suite's CO2 vibration (`support.real_runs.vibration` -- Raman for its two
stretches at the tight tier's 20 eV) with a stage added through Task setup's
Save that refines the higher stretch alone at 25 eV, prepared and
launched as a person types it.  What only the engine shows: the run takes the
first stage's relaxation and force constants over and computes none of them,
plans its own optical calls from them -- its own *Raman for*, its own cutoff
-- and the calculation is read across its stages, each mode's strength from
the stage with the finest cutoff that computed it; that table written as a
file by the Results tab's *Write the table* and by `summarize task` at the
laser its next step asks for; and, on another copy, the refinement launched
where its job starts no call, its result held from launch.
"""
from __future__ import annotations

import pytest

from support.real_runs import (RealRun, copy_of, makes_a_real_run, prepped,
                               road_at, stage_status, taken, typed)
from support.road import co2_in_the_persons_order, each_push_along_its_mode

#: THE REFINEMENT'S OWN SETTINGS: the switch, *Raman for* above 1280 cm-1 --
#: of the shared run's two stretches (1250 and 1312 cm-1 at its 150 Ry), the
#: higher alone, mode 4 -- a finer optical cutoff than the first stage's
#: 20 eV, and its own Optical resolution, 0.054 eV beside the first stage's
#: default 0.027 (`engines/vibration-raman.md` § 4, item 3).
REFINE = {"raman_refine": True, "raman_freq_min_cm1": 1280.0,
          "optical_energy_max": 25.0, "optical_broaden": 0.054}


@makes_a_real_run("module", "molbuilder-siesta")
def refined(real_co2_vibration, tmp_path_factory) -> RealRun:
    """The shared CO2 vibration's copy with `refine` added, prepared and
    launched, waited on, on the road the run was made on (`road_at`) -- its
    launch's words written down."""
    from support.road import ladder_edited

    def alter(copy: RealRun) -> None:
        with road_at(copy.tree.parent, tmp_path_factory):
            assert ladder_edited({"added": [{"name": "refine",
                                             "overrides": REFINE}]},
                                 copy.bundle)
            prepped(copy, "prep refine", stages=("refine",))
            taken(copy, "launch refine", "launch", "task", "--stage",
                  "refine", "--mode", "direct", "--foreground", "--yes")
    run = copy_of(real_co2_vibration, "refined", alter)
    status = stage_status(run.bundle, "refine")
    assert status.state == "finished", (status.state, status.detail)
    return run


def test_a_refinement_takes_the_force_constants_over_and_runs_its_own_optical_calls(
        refined):
    """`engines/vibration-raman.md` § 4, items 2 and 3: the refinement's run takes the first stage's
    relaxation and force-constant calls over from its run -- each entry's
    `taken_from` that run's call -- runs neither, and plans its own optical
    calls from the force constants -- every mode's (`engines/vibration-raman.md` § 3), its own
    *Raman for* (the higher stretch alone) on and the rest left out, at its
    own cutoff, each computed frame's HOMO-LUMO gap recorded; its result
    states its own selection.  Its launch says the force
    constants are taken over and planned again.  Read from the first
    stage's call under its own names, its result and every frame are in the
    person's numbering, each push along its own mode (`model/atom-index.md`;
    `engines/vibration.md` § 4.5; the person, 2026-12-27: "the user should
    always get the correct original index once result is done").  THE
    SILENT FAILURE: the first stage's selection planned again, or its cutoff
    -- a refinement that refines nothing -- or the force constants computed
    again; or the refinement's atoms left in the order its decks ran them."""
    from molbuilder.paths import run_folder_of
    from molbuilder.runfiles import ROLE_OPTICAL, ROLE_SPECTRA
    from molbuilder.runpoints import entry_of, index_at
    from molbuilder.runs import on_label_at
    from molbuilder.sidecars.spectra import parse_spectra_json
    from molbuilder.siesta.vibration_phases import FC, OPTICAL, RELAX, calls_of
    from molbuilder.calculation import open as open_calculation
    from molbuilder.spectra.optical_data import read_optical_data
    first = refined.attempt("freq").relative_to(refined.bundle).as_posix()
    run = refined.attempt("refine")
    index = index_at(run, open_calculation(refined.bundle).home(
        "refine").names)
    for phase in (RELAX, FC):
        origin = entry_of(index, phase)["taken_from"]
        assert run_folder_of(origin).as_posix() == first, (phase, origin)
    optical = [c for c in calls_of(index) if c.phase == OPTICAL]
    assert sorted((c.mode or 0, c.side or 0) for c in optical) == [(0, 0)] + [
        (m, side) for m in (1, 2, 3, 4) for side in (-1, 1)], optical
    data = read_optical_data(on_label_at(run, ROLE_OPTICAL))
    assert data["settings"]["keywords"]["Optical.Energy.Maximum"].startswith(
        "25"), data["settings"]["keywords"]
    # THE FRAMES HOLDING A SPECTRUM -- a call that ended failed holds none,
    # though it names the run it ended in (`computed_in`).
    computed = [f for f in data["frames"] if f["eps2"] is not None]
    assert {f["mode"] for f in computed} == {None, 4}, data["frames"]
    assert all(f["homo_lumo_gap_ev"] and f["homo_lumo_gap_ev"][0] > 0
               for f in computed), data["frames"]
    result = parse_spectra_json(on_label_at(run, ROLE_SPECTRA))
    # READ WITH ITS OWN `vibration` BLOCK (§ 6.2): its stage, never `freq`.
    assert result.config["stage"] == "refine", result.config
    # THE MODES COMPUTED, as the view says them from the run's calls.
    from molbuilder.postprocess import raman_view
    view = raman_view(run, laser_nm=633.0)
    assert (result.optical["selection"]["applied"],
            {m.index_1based for m in view.modes
             if m.state == "finished"}) == ([1, 2, 3, 4], {4}), \
        (result.optical, view.modes)
    co2_in_the_persons_order(result.to_dict())
    each_push_along_its_mode(result.to_dict(), data["frames"])
    said = refined.said["launch refine"].output
    assert "taken over, planning this stage's calls again" in said, said


@makes_a_real_run("module", "molbuilder-siesta")
def refine_sent(real_co2_vibration, tmp_path_factory) -> RealRun:
    """The shared CO2 vibration's copy with `refine` added, prepared and
    launched in the foreground on a machine whose activation fails
    (``false``), so its job starts no call: the refinement's run as launch
    leaves it, its force constants taken over from `freq`'s run.  The
    test's own shell's environment is kept out of the run script
    (`support.road.SHELL_CARRIED`)."""
    from conftest import write_machine_record
    from support.road import SHELL_CARRIED, ladder_edited

    def alter(copy: RealRun) -> None:
        with road_at(copy.tree.parent, tmp_path_factory), \
                pytest.MonkeyPatch.context() as mp:
            for var in SHELL_CARRIED:
                mp.delenv(var, raising=False)
            write_machine_record(env_init={"activation": "false",
                                           "preamble": "true"})
            assert ladder_edited({"added": [{"name": "refine",
                                             "overrides": REFINE}]},
                                 copy.bundle)
            prepped(copy, "prep refine", stages=("refine",))
            typed(copy, "launch refine", "launch", "task", "--stage",
                  "refine", "--mode", "direct", "--foreground", "--yes")
    return copy_of(real_co2_vibration, "refine-sent", alter)


def test_a_launched_refinement_holds_its_result_before_its_job_starts(
        refine_sent):
    """A run launch fills with its force constants taken over must hold its
    result before its job starts, or its stage's folder opens nothing while
    the job waits in a queue (`engines/vibration-siesta-run.md` § 8;
    `execution/job-system.md` § 6.0, step 4).  The refinement launched on a
    machine whose activation fails (:func:`refine_sent`), no call of it
    started: its run's root holds its result, read with its own `vibration`
    block (`engines/vibration-raman.md` § 6.2) -- stage `refine` -- its
    frequencies whole, its Raman *empty*, and its Methods saying Raman was
    asked and its calls are not planned yet, never that none ran.  THE
    SILENT FAILURE: a launched refinement whose folder opens nothing until
    its job starts, or whose result says no optical calculation ran."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runpoints import index_at
    from molbuilder.runs import on_label_at
    from molbuilder.sidecars.spectra import parse_spectra_json
    from molbuilder.spectra.results import PHASE_COMPLETE, PHASE_EMPTY
    run = refine_sent.attempt("refine")
    index = index_at(run, open_calculation(refine_sent.bundle).home(
        "refine").names)
    # THE PREMISE: no call of the refinement started.
    assert not any(p.get("started") for p in index["points"]), index
    written = on_label_at(run, ROLE_SPECTRA)
    assert written is not None, (sorted(p.name for p in run.iterdir()),
                                 refine_sent.said["launch refine"].output)
    result = parse_spectra_json(written)
    assert result.config["stage"] == "refine", result.config
    assert (result.phase_frequencies, result.phase_raman) == (
        PHASE_COMPLETE, PHASE_EMPTY), result
    assert ("Raman strengths were asked; the run's optical calls are not "
            "planned yet.") in result.methods_text, result.methods_text
    assert "no optical calculation ran" not in result.methods_text, \
        result.methods_text


def test_the_calculation_is_read_across_its_stages_from_the_finest_cutoff(
        refined, tmp_path):
    """`engines/vibration-raman.md` § 4, item 5: each computed mode's strength from the merged stage
    with the finest cutoff that computed it -- the higher stretch
    from `refine` at 25 eV, the first stage's 20 eV beside it; the lower one
    from `freq` alone -- the refinement merged, its force constants the
    first stage's shown run's; each stage cut lower at 0.45, 0.50 and 0.55
    of its cutoff, the cuts above the molecule's gap and twice the laser's
    photon energy, so each mode it computed that the merged column marks
    Raman-active has its move, and no other.  The same answer
    a script reads (`postprocess.raman_stages`); a script's export of the
    calculation says where that table is."""
    from molbuilder.postprocess import export, raman_stages
    table = raman_stages(refined.bundle, laser_nm=633.0)
    by = {s.stage: s for s in table.stages}
    assert by["refine"].merged and by["refine"].force_constants_from == \
        refined.attempt("freq").relative_to(refined.bundle).as_posix()
    assert (by["freq"].cutoff_ev, by["refine"].cutoff_ev) == \
        pytest.approx((20.0, 25.0))
    modes = {m.index_1based: m for m in table.modes}
    for stage, picked in (("freq", (3, 4)), ("refine", (4,))):
        cuts = by[stage].cuts
        assert list(cuts.cuts_ev) == pytest.approx(
            [share * by[stage].cutoff_ev for share in (0.45, 0.50, 0.55)])
        assert cuts.gap_ev and min(cuts.cuts_ev) > cuts.gap_ev
        assert cuts.why == "" and {
            k for k, v in cuts.moves.items() if v is not None} == {
            k for k in picked if modes[k].row["raman_active"]}, (stage, cuts)
    assert (modes[4].stage, modes[4].cutoff_ev) == ("refine",
                                                    pytest.approx(25.0))
    assert [o["stage"] for o in modes[4].others] == ["freq"]
    # ...THE REFINEMENT LEFT THE LOWER ONE OUT: nothing of it beside
    # (`engines/vibration-raman.md` § 3).
    assert (modes[3].stage, modes[3].others) == ("freq", ())
    written = export(refined.bundle, tmp_path / "export")
    assert any("freq's, refined by refine -- is postprocess.raman_stages "
               "over the calculation" in w for w in written.said), \
        written.said


def test_the_spectra_page_serves_the_table_beside_the_result(
        refined, web_client, monkeypatch):
    """`web/spectra.md` § 3.3, *A calculation read across its stages*: the
    load door, asked for the first stage's result at a laser -- or the
    refinement's, whose force constants are that run's -- serves the table
    beside its view: each mode's row in the view's shape with its stage and
    cutoff, the merged column judged once (each share of the column's
    strongest), and each mode's Raman mark the table's, the Methods
    paragraph stating the table's cut."""
    from conftest import point_the_one_door_at
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    point_the_one_door_at(refined.tree.parent, monkeypatch.setenv)
    path = on_label_at(refined.attempt("freq"), ROLE_SPECTRA)
    # THE ASK AS THE PAGE SENDS IT: the Raman's laser in its own block.
    body = web_client.post("/api/spectra/load", json={
        "path": str(path), "raman": {"laser_nm": 633.0}}).get_json()
    assert body["ok"], body
    table = body["results"]["raman_stages"]
    rows = {m["index_1based"]: m for m in table["modes"]}
    assert (rows[4]["stage"], rows[3]["stage"]) == ("refine", "freq")
    assert "strength_laser_a4_amu_words" in rows[4]
    strengths = {k: r["strength_laser_a4_amu"] for k, r in rows.items()
                 if r["strength_laser_a4_amu"] is not None}
    top = max(strengths.values())
    assert {k: rows[k]["relative"] for k in strengths} == pytest.approx(
        {k: v / top for k, v in strengths.items()})
    marks = {m["index_1based"]: m["raman_active"]
             for m in body["results"]["modes"]}
    assert all(marks[k] == r["raman_active"] for k, r in rows.items())
    # ...AND THE METHODS PARAGRAPH STATES THE CUT THOSE MARKS FOLLOW.
    assert table["cut"]["words"] in body["results"]["methods_text"]
    own = on_label_at(refined.attempt("refine"), ROLE_SPECTRA)
    body = web_client.post("/api/spectra/load", json={
        "path": str(own), "raman": {"laser_nm": 633.0}}).get_json()
    assert body["ok"] and body["results"].get("raman_stages"), body


def test_the_page_names_each_stages_width_where_the_stages_differ(
        refined, web_client, monkeypatch):
    """`web/spectra.md` § 3.3, *The step and the width, once or stage by
    stage*: the refinement smoothed by 0.054 eV, the first stage by its
    0.027 eV -- the load door serves each stage's width by name and no one
    width for both; the run summary's Raman line says each stage broadened
    to its own width, and the CSV's strength column names no width, each
    row's then its own.  Read by the shipped page's own readers in node
    (`support.spectra_page.readers`) on what the load route serves for the
    first stage's result at 633 nm, as a page first asks it.  THE SILENT
    FAILURE (the Raman audit, 2026-12-18): the opened run's 0.027 eV named
    over the refined mode computed at 0.054 eV -- in the summary, and in the
    CSV a script reads.  And the strength's ‡ note, § 3.3's table, its rows
    *the ‡ note's step* and *the ‡ note's width* -- "Where they differ, none
    names one stage's for all": the one step both stages share named
    (REFINE sets no Raman step of its own), the width named as each
    stage's own."""
    import json
    from conftest import point_the_one_door_at
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from support.node_esm import run_node
    from support.spectra_page import readers
    point_the_one_door_at(refined.tree.parent, monkeypatch.setenv)
    path = on_label_at(refined.attempt("freq"), ROLE_SPECTRA)
    body = web_client.post("/api/spectra/load", json={
        "path": str(path), "raman": {"laser_nm": 633.0}}).get_json()
    assert body["ok"], body
    results = body["results"]
    table = results["raman_stages"]
    assert table["each"]["broaden_ev"] == pytest.approx(
        {"freq": 0.027, "refine": 0.054}), table["each"]
    assert table["alike"]["broaden_ev"] is None, table["alike"]
    assert table["alike"]["step_words"] is not None, table["alike"]
    label, csv, note = run_node([], f"""
        const state = {{ fileState: {{ results: {json.dumps(results)},
                                     run: {json.dumps(body["run"])},
                                     phases: {json.dumps(body["phases"])} }} }};
        """ + readers() + """
        const r = state.fileState.results;
        console.log(JSON.stringify([_ramanRouteLabel(r),
                                    _ramanCsvWords(r.raman, true, r),
                                    _ramanNote(r)[0]]));
    """)
    assert "; at 633 nm, each stage broadened to its own width" in label, \
        label
    assert csv.endswith("_633nm"), csv
    assert f"pushed slightly each way — by {table['alike']['step_words']} —" \
        in note, note
    assert "smoothed by each stage's own width (below)" in note, note


def test_summarize_writes_the_table_at_the_laser_the_next_step_asks_for(
        refined, tmp_path_factory):
    """A finished calculation with a Refine Raman stage must name `summarize
    task` as its next step, in a line that runs as printed and asks for the
    laser in words, and that line with `--laser-nm` must write the table --
    or the person never learns of the table, pastes a `<nm>` the shell
    refuses, or types the laser and gets nothing (`engines/vibration-raman.md`
    § 3.1, item 7: *`status`'s next step prints a line you can
    run*, *Without `--laser-nm` it writes no table and prints the line that
    asks for one*; `execution/job-system.md` § 5.3: *a value only the
    person knows ... is asked for in words*).  A copy of the refined CO2
    (:func:`refined`, both stages finished): `status`; the summarize line
    it prints, typed as printed; then with ``--laser-nm 633`` -- the
    calculation's files listed after the line as printed."""
    from pathlib import Path
    from molbuilder.runfiles import ROLE_RAMAN_STAGES, compose
    from molbuilder.task import of as task_of
    from support.real_runs import Said, typed
    from support.road import jobset, printed_commands

    def summary_lines(output):
        return [w for w in printed_commands(output)
                if w[:2] == ["summarize", "task"]]

    def summarized(copy: RealRun) -> None:
        with road_at(copy.tree.parent, tmp_path_factory):
            status = typed(copy, "status", "status")
            for words in summary_lines(status.output):
                r = jobset(*words)
                copy.said["summarize as printed"] = Said(r.exit_code,
                                                         r.output)
                copy.files_after["summarize as printed"] = tuple(sorted(
                    p.name for p in copy.bundle.iterdir()))
                r = jobset(*words, "--laser-nm", "633")
                copy.said["summarize at a laser"] = Said(r.exit_code,
                                                         r.output)
    run = copy_of(refined, "summarized", summarized)
    table = compose(task_of(run.bundle).label, ROLE_RAMAN_STAGES)
    status = run.said["status"].output
    # THE NEXT STEP: gather the results, in a line that runs as printed,
    # the laser asked for in words after its `#`.
    assert "gather the results" in status, status
    (line,) = summary_lines(status)
    assert "--laser-nm" not in line, line
    (printed,) = [x for x in status.splitlines()
                  if " jobset summarize task " in x]
    assert "--laser-nm" in printed.partition("#")[2], printed
    # AS PRINTED: no table, and the words that ask for the laser.
    said = run.said["summarize as printed"]
    assert said.exit_code == 0, said.output
    assert table not in run.files_after["summarize as printed"], \
        run.files_after["summarize as printed"]
    assert "--laser-nm" in said.output, said.output
    # AT A LASER: the table written, and said.
    said = run.said["summarize at a laser"]
    assert said.exit_code == 0, said.output
    written = [x[len("-> "):] for x in said.output.splitlines()
               if x.startswith("-> ")]
    assert [p for p in written if p.endswith(table)] and all(
        Path(p).is_file() for p in written), \
        said.output

@makes_a_real_run("module", "molbuilder-siesta")
def refine_prepared(real_co2_vibration, tmp_path_factory) -> RealRun:
    """The shared CO2 vibration's copy with `refine` added and prepared, not
    launched -- its weights file written before its launch, mode 4 put
    ahead, as a person writes it; every other mode as its own *Raman for*
    leaves it, off."""
    from support.road import ladder_edited

    def alter(copy: RealRun) -> None:
        with road_at(copy.tree.parent, tmp_path_factory):
            assert ladder_edited({"added": [{"name": "refine",
                                             "overrides": REFINE}]},
                                 copy.bundle)
            prepped(copy, "prep refine", stages=("refine",))
        stage = next(p for p in copy.bundle.iterdir()
                     if p.name.endswith("_refine"))
        (stage / "raman-order").write_text("4 2\n", encoding="utf-8")
    return copy_of(real_co2_vibration, "refine-prepared", alter)


def test_what_a_refinement_not_launched_will_run_is_its_weights_over_the_first_stages_modes(
        refine_prepared, monkeypatch):
    """`engines/vibration-raman.md` § 3.2, the queue row; § 4, item 2: a
    Refine Raman stage prepared, not launched -- what it will run is its own
    optical calls as its launch will plan them, the equilibrium and both
    calls of every mode of the first stage's newest result, each with its
    turn by the stage's own weights file and its own *Raman for* (the
    higher stretch alone): mode 4 ahead, every mode with no line off by
    that *Raman for* -- the first stage's would put mode 3 on -- so the
    equilibrium, then mode 4's two calls, nothing else
    (`postprocess.raman_queue`); and the calculation's ladder opens.  THE
    SILENT
    FAILURE: weights set before the launch that nothing shows, shown on
    the first stage's calls, or read by the first stage's *Raman for*."""
    from conftest import point_the_one_door_at
    from molbuilder.postprocess import raman_queue
    point_the_one_door_at(refine_prepared.tree.parent, monkeypatch.setenv)
    stage = next(p for p in refine_prepared.bundle.iterdir()
                 if p.name.endswith("_refine"))
    queue = raman_queue(stage)
    assert [(q["call"], q["mode"], q["side"]) for q in queue] == [
        ("f000", None, 0)] + [(f"f{2 * m - 1 + (s < 0):03d}", m, s)
                              for m in (1, 2, 3, 4) for s in (1, -1)], queue
    assert [(q["call"], q["turn"]) for q in queue
            if q["turn"] is not None] == [("f000", 0), ("f007", 1),
                                          ("f008", 2)], queue
    # ...AND THE CALCULATION'S LADDER STILL OPENS (`web/results.md` § 2.4),
    # the Results tab's and Task setup's: what the stage will run is no
    # run's points, so its prepared run lists as it is.  THE FAILURE: the
    # ladder read the rows to come as the run's own, and failed whole.
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.runstatus import ladder_view
    ladder = ladder_view(open_calculation(refine_prepared.bundle))
    row = next(r for r in ladder["stages"] if r["name"] == "refine")
    assert "runs_unread" not in row and row["runs"], row


def test_setting_a_refinements_weights_on_the_results_tab_writes_the_column_as_shown(
        refine_prepared, page, monkeypatch):
    """Setting a refinement's weights on the Results tab must write the
    column as shown -- the untyped lines kept, the typed one added -- only
    once confirmed, and draw what the file then reads back, or the person's
    other weights are lost or a cancelled write rewrites their file
    (`web/spectra.md` § 3.4: "sends the column as shown, typed cells and the
    others as written"; *Write weights* "asks once, in the app's one
    confirm"; a blank sorting at its *Raman for* weight, ties in mode order;
    `engines/vibration-raman.md` § 3.1, item 6).  A copy of the
    prepared refinement (:func:`refine_prepared` -- its file ``4 2``, the
    other test reads it as it is), the first stage's result opened, no
    laser: `freq`'s column of its run-0, the stretches on at *Raman for*'s
    1 and done, the bends at 0 left out and off; `refine`'s, not launched,
    mode 4 at 2 next -- its own *Raman for*'s 1 faint under it -- and every
    other mode at that *Raman for*'s 0 off.
    3 typed for mode 1 in `refine`'s column; Write weights cancelled, then
    confirmed; then `freq`'s column sorted, largest first."""
    from conftest import point_the_one_door_at
    from molbuilder.postprocess import read_raman_order
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from support.live_server import serve
    from support.sidebar import WAIT_MS, result_picked, results_on
    run = copy_of(refine_prepared, "weights", lambda copy: None)
    stage = next(p for p in run.bundle.iterdir()
                 if p.name.endswith("_refine"))
    point_the_one_door_at(run.tree.parent, monkeypatch.setenv)
    attempt = run.attempt("freq")
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))

    def cells(name):
        # EACH MODE'S CELL IN THE STAGE'S COLUMN, as the rows stand: the
        # mode, its text, the faint weight under a blank, its state line,
        # and whether it is marked not written.
        return [tuple(c) for c in page.eval_on_selector_all(
            f"#modes-tbody input.weight-cell[data-stage='{name}']",
            "cs => cs.map(c => [Number(c.dataset.mode), c.value,"
            " c.placeholder, c.parentElement.querySelector('.weight-state')"
            ".textContent, c.parentElement.classList.contains("
            "'weight-typed')])")]

    def write(answer):
        # THE APP'S ONE CONFIRM (`warning-modal.js`): its yes is the
        # button acting `discard`, labelled as asked (*Write weights*).
        page.click("th.weight-col[data-col='weight:refine'] "
                   "button.weights-write")
        asked = page.locator("dialog.molbuilder-warning-modal[open]")
        asked.wait_for(state="visible", timeout=WAIT_MS)
        asked.locator(f"[data-action='{answer}']").click()
        asked.wait_for(state="hidden", timeout=WAIT_MS)

    with serve() as base:
        results_on(page, base, attempt)
        result_picked(page, on_label_at(attempt, ROLE_SPECTRA))
        page.wait_for_selector(
            "#modes-tbody input.weight-cell[data-stage='refine']",
            state="attached", timeout=WAIT_MS)
        heads = page.eval_on_selector_all(
            "th.weight-col button.modes-sort", "bs => bs.map(b => "
            "b.textContent)")
        assert heads == ["freq · run-0", "refine · not launched"], heads
        assert cells("freq") == [
            (1, "", "0", "left out · off", False),
            (2, "", "0", "left out · off", False),
            (3, "", "1", "done", False),
            (4, "", "1", "done", False)], cells("freq")
        assert cells("refine") == [
            (1, "", "0", "queued · off", False),
            (2, "", "0", "queued · off", False),
            (3, "", "0", "queued · off", False),
            (4, "2", "1", "queued · next", False)], cells("refine")
        page.fill("#modes-tbody input.weight-cell[data-stage='refine']"
                  "[data-mode='1']", "3")
        assert cells("refine")[0][1::3] == ("3", True), cells("refine")
        # CANCELLED: the file as it was, the cell still marked.
        write("cancel")
        assert read_raman_order(stage) == ({4: 2.0}, [])
        assert cells("refine")[0][1::3] == ("3", True), cells("refine")
        # CONFIRMED: the column as shown, read back and drawn.
        write("discard")
        page.wait_for_function(
            "() => !document.querySelector('#modes-tbody td.weight-typed')",
            timeout=WAIT_MS)
        assert read_raman_order(stage) == ({1: 3.0, 4: 2.0}, [])
        assert [(c[0], c[1], c[3]) for c in cells("refine")] == [
            (1, "3", "queued · next"), (2, "", "queued · off"),
            (3, "", "queued · off"), (4, "2", "queued · 2")], cells("refine")
        # SORTED BY `freq`'S WEIGHT, largest first: a blank at its Raman
        # for weight, ties in mode order.
        page.click("th.weight-col[data-col='weight:freq'] button.modes-sort")
        order = page.eval_on_selector_all(
            "#modes-tbody tr[data-mode]", "trs => trs.map(t => "
            "Number(t.dataset.mode))")
        assert order == [3, 4, 1, 2], order
    assert errors == [], errors


def test_a_weight_being_typed_keeps_the_keys_when_the_table_is_drawn_again(
        refine_prepared, page, monkeypatch):
    """A weight being typed must keep the keys, its cursor where it was,
    when the follow's tick draws the table again, or the person's next
    digits land on the row or in another stage's column (`web/spectra.md`
    § 3.4, *Typing*; `web/ui-contract.md` § 4.1).  A copy of the prepared
    refinement (:func:`refine_prepared`), the first stage's result opened:
    35 typed in `refine`'s cell for mode 1, the cursor moved back one; the
    stage's weights then written by the one writer -- mode 2 put on, an
    answer that differs, as a followed run's next one does -- and the file
    on screen asked again as coming back to the tab asks it, the tick a
    follow's poll runs (`web/spectra.md` § 7; the event dispatched in the
    page: no action makes it in a headless browser,
    `tests/test_coming_back_to_the_tab_e2e.py`); then 1 typed."""
    from conftest import point_the_one_door_at
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from molbuilder.siesta.vibration_phases import write_stage_weights
    from support.live_server import serve
    from support.sidebar import WAIT_MS, result_picked, results_on
    run = copy_of(refine_prepared, "typing", lambda copy: None)
    stage = next(p for p in run.bundle.iterdir()
                 if p.name.endswith("_refine"))
    point_the_one_door_at(run.tree.parent, monkeypatch.setenv)
    attempt = run.attempt("freq")
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    cell = ("#modes-tbody input.weight-cell[data-stage='{}']"
            "[data-mode='1']").format
    with serve() as base:
        results_on(page, base, attempt)
        result_picked(page, on_label_at(attempt, ROLE_SPECTRA))
        page.wait_for_selector(cell("refine"), state="attached",
                               timeout=WAIT_MS)
        page.click(cell("refine"))
        page.keyboard.type("35")
        page.keyboard.press("ArrowLeft")
        typed_in = page.query_selector(cell("refine"))
        write_stage_weights(stage, {4: 2.0, 2: 1.0})
        page.evaluate(
            "() => document.dispatchEvent(new Event('visibilitychange'))")
        page.wait_for_function("(cell) => !cell.isConnected", arg=typed_in,
                               timeout=WAIT_MS)
        page.keyboard.type("1")
        shown = {name: page.input_value(cell(name))
                 for name in ("freq", "refine")}
    assert shown == {"freq": "", "refine": "315"}, shown
    assert errors == [], errors


def test_write_the_table_writes_the_table_as_shown(refine_prepared, page,
                                                    web_client, monkeypatch):
    """*Write the table* on the Results tab must write the table the page
    shows -- at the laser, width and share applied on the bar -- or the file
    a script reads holds other numbers than the person saw
    (`engines/vibration-raman.md` § 3.1, item 7: *writes the table at
    the laser, the width and the share applied on the bar*; part 0.2, *the
    page's Write the table*; `web/spectra.md` § 3.3).  A copy of the
    prepared refinement (:func:`refine_prepared`), the first stage's result
    opened; 633 nm, 0.054 eV and a hundredth applied on the bar, then the
    button clicked; the file read back against what the load door serves
    for the same ask."""
    from conftest import point_the_one_door_at
    from molbuilder.postprocess import parse
    from molbuilder.runfiles import ROLE_RAMAN_STAGES, ROLE_SPECTRA, compose
    from molbuilder.runs import on_label_at
    from molbuilder.task import of as task_of
    from support.live_server import serve
    from support.sidebar import WAIT_MS, result_picked, results_on
    run = copy_of(refine_prepared, "table-written", lambda copy: None)
    point_the_one_door_at(run.tree.parent, monkeypatch.setenv)
    attempt = run.attempt("freq")
    result = on_label_at(attempt, ROLE_SPECTRA)
    name = compose(task_of(run.bundle).label, ROLE_RAMAN_STAGES)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    with serve() as base:
        results_on(page, base, attempt)
        result_picked(page, result)
        page.wait_for_selector("#modes-tbody tr", state="attached",
                               timeout=WAIT_MS)
        page.fill("#raman-laser", "633")
        page.fill("#raman-broaden", "0.054")
        page.fill("#activity-share", "0.01")
        page.click("#view-update")
        page.locator("#note-raman-stages button.raman-stages-write").click(
            timeout=WAIT_MS)
        page.wait_for_function(
            "(name) => (document.querySelector('#note-raman-stages "
            ".raman-stages-written') || {}).textContent?.includes(name)",
            arg=name, timeout=WAIT_MS)
    served = web_client.post("/api/spectra/load", json={
        "path": str(result), "raman": {"laser_nm": 633.0, "broaden_ev": 0.054},
        "activity_share": 0.01}).get_json()
    assert served["ok"], served
    wire = served["results"]["raman_stages"]
    got = parse(run.bundle / name).payload
    assert {k: got.get(k) for k in wire} == wire
    assert errors == [], errors
