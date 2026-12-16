"""The vibration kind on SIESTA: the force-constant deck, the sorted copy
it is rendered from, and the modes derived from what the run leaves.

`science/normal-modes.md` § 4a.6 and `engines/vibration.md` § 5: SIESTA
nudges the free atoms (`MD.TypeOfRun FC`, one contiguous range) and writes
`.FC`; everything after that is the one path both engines share.  The
held-first sort is what makes a scattered held set a range
(`model/overview.md` § 2.2), and the copy's order record is what puts the
answer back in the user order.  Every deck is read as the engine reads it,
through the deck's reader (`parse.fdf`).
"""
from __future__ import annotations

import pytest

from molbuilder.parse.fdf import (deck_atoms, fdf_key, parse_fdf_params,
                                  read_deck, read_fdf)
from molbuilder.siesta.vibration_deck import FC_PART
from molbuilder.runfiles import RunNames


def test_the_force_constant_deck_nudges_the_free_range_only(tmp_path,
                                                           monkeypatch):
    """The road's CO2 -- O O C, the carbon held, in the middle of nothing
    but last in the input: the sorted copy puts it first and the two oxygens
    after it in the user order, as the deck's order record states
    (`engines/vibration.md` § 5.2: ``sorted_to_original`` [2, 0, 1]); the
    force-constant deck prep writes for the `fc` phase names the free atoms
    as the trailing range, and nothing in that deck relaxes.  Read as the
    engine reads it, its coordinates block inlined from the file beside it
    (`read_deck`), the order record by the structure module's read of a
    record (`structure.order_record_in`)."""
    from support.road import CO2, described, group_words, jobset, road_tree
    bundle = described(road_tree(tmp_path, monkeypatch, CO2), name="CO2",
                       calculation="vibration")
    r = jobset("prep", "task", *group_words(bundle, "freq"),
               "--bundle", bundle, "--target", "this")
    assert r.exit_code == 0, r.output
    names = RunNames("CO2", "01_freq")
    text = read_deck(bundle / "01_freq" / FC_PART / names.name(".fdf"))
    scalars, blocks = read_fdf(text)

    def said(key):
        return scalars.get(fdf_key(key))
    assert said("MD.TypeOfRun") == ["FC"]
    assert (said("FC.First"), said("FC.Last")) == (["2"], ["3"])
    assert said("FC.Displacement")[-1] == "Bohr", said("FC.Displacement")
    assert blocks.get(fdf_key("Geometry.Constraints")) == [["position", "1"]]
    from molbuilder.deck_record import extract_atom_metadata
    from molbuilder.structure import order_record_in
    order = order_record_in(extract_atom_metadata(text))
    assert list(order.sorted_to_original) == [2, 0, 1]
    assert said("MD.Steps") is None and said("MD.MaxForceTol") is None
    # The start state is the kind's: the density is read, the geometry is
    # declined out loud (an FC run leaves its last displacement in .XV),
    # and there is no optimizer history to speak of.
    assert said("DM.UseSaveDM") == [".true."]
    assert said("MD.UseSaveXV") == [".false."]
    assert said("MD.UseSaveCG") is None
    # Every atom's partial charge at every step, by both partitions, as
    # SIESTA reads the deck -- the first occurrence of each key
    # (`engines/vibration.md` § 5.3).
    for key in ("Charge.Hirshfeld", "Charge.Voronoi"):
        assert said(key) == ["geometry"], key


def test_a_deck_with_its_coordinates_beside_it_reads_as_one_deck(tmp_path,
                                                                monkeypatch):
    """`engines/vibration.md` § 5.11, part 4; `parse/fdf.read_deck`: the
    force-constant deck prep writes reads its coordinates from
    `coordinates.fdf` beside it (libfdf's `%block Label < Filename`), and
    through the deck's one file reader it reads as one deck -- its atoms, their
    places and every setting after the include.  THE SILENT FAILURE: the include
    line read as an empty block that swallows every line after it, so every
    reader of the deck sees no atoms and no later setting.  The text alone
    cannot give the rows, so `read_fdf` refuses it naming the file and the
    reader; a file no longer beside the deck is refused by name."""
    from support.road import CO2, described, group_words, jobset, road_tree
    bundle = described(road_tree(tmp_path, monkeypatch, CO2), name="CO2",
                       calculation="vibration")
    r = jobset("prep", "task", *group_words(bundle, "freq"),
               "--bundle", bundle, "--target", "this")
    assert r.exit_code == 0, r.output
    path = bundle / "01_freq" / FC_PART / RunNames("CO2", "01_freq").name(".fdf")
    raw = path.read_text()
    include = next(ln for ln in raw.splitlines() if "< coordinates.fdf" in ln)
    beside = path.parent / "coordinates.fdf"
    rows = [ln.split() for ln in beside.read_text().splitlines() if ln.strip()]
    whole = read_deck(path)
    assert len(deck_atoms(whole).labels) == len(rows) == 3
    assert [[float(c) for c in row[:3]] for row in rows] == [
        pytest.approx(list(p)) for p in parse_fdf_params(whole).coords_ang]
    # every setting after the include still reads
    after, _ = read_fdf(raw[raw.index(include) + len(include):])
    assert after
    scalars, _ = read_fdf(whole)
    assert all(key in scalars for key in after), after
    with pytest.raises(ValueError, match="coordinates.fdf.*read_deck"):
        read_fdf(raw)
    beside.unlink()
    with pytest.raises(ValueError, match="coordinates.fdf.*not beside"):
        read_deck(path)


def test_each_phase_s_record_lists_what_its_role_reads(tmp_path,
                                                       monkeypatch):
    """A phase is one role of its step's run, and what its record shows is
    what that role reads (`template.reads`, the phase's role;
    `running-a-job.md` row 16): the relaxation's step count in the
    relaxation's, the displacement in the force constants'.  Read as the
    Results tab reads it, through the road -- the run door's `record` at
    prep, from the deck each phase was written with.  What each phase's
    fence lists at launch is `test_effective_parameters_record.py`'s, by
    its role (the phase rows)."""
    from molbuilder.runs import folder_answer
    from support.road import CO2, described, group_words, jobset, road_tree
    bundle = described(road_tree(tmp_path, monkeypatch, CO2), name="CO2",
                       calculation="vibration")
    r = jobset("prep", "task", *group_words(bundle, "freq"),
               "--bundle", bundle, "--target", "this")
    assert r.exit_code == 0, r.output
    for phase, listed, never in (("relax", "relax_steps", "fc_displacement"),
                                 (FC_PART, "fc_displacement", "relax_steps")):
        folder = bundle / "01_freq" / "run-0" / phase
        record = folder_answer(folder)["record"]
        said = {row["item"] for row in record["setup"]["rows"]}
        assert listed in said and never not in said, (phase, sorted(said))


#: (the person's values, the charges' keywords in the fc deck, an optical
#: phase prepared) -- `engines/vibration.md` § 3.1, § 5.3, § 5.11, part 9.
_SWITCH_ROWS = [
    ({}, True, False),                         # the defaults: IR on, Raman off
    ({"compute_ir": False}, False, False),
    ({"compute_raman": True, "raman_modes": "range",
      "raman_freq_min_cm1": 1000.0}, True, True),
]


@pytest.mark.parametrize("values,charges,optical", _SWITCH_ROWS)
def test_compute_ir_and_compute_raman_reach_the_decks(
        tmp_path, monkeypatch, values, charges, optical):
    """The two settings both engines share, translated on SIESTA: *Compute
    IR* writes every atom's charges at every force-constant step, by both
    partitions, and leaves them out when off; *Compute Raman* prepares the
    optical phase, and none when off.  Read as the engine reads the deck.
    MUTATIONS THIS MUST FAIL AGAINST: the charges
    written whatever Compute IR says (the run computes a population nobody
    asked for, and its result claims an infrared); the optical phase
    switched by anything but Compute Raman."""
    from support.road import (CO2, described, group_words, jobset,
                              road_tree, set_by_the_person)
    bundle = described(road_tree(tmp_path, monkeypatch, CO2), name="CO2",
                       calculation="vibration")
    set_by_the_person(bundle, values)
    r = jobset("prep", "task", *group_words(bundle, "freq"),
               "--bundle", bundle, "--target", "this")
    assert r.exit_code == 0, r.output
    names = RunNames("CO2", "01_freq")
    text = read_deck(bundle / "01_freq" / FC_PART / names.name(".fdf"))
    scalars, _ = read_fdf(text)
    got = {key: scalars.get(fdf_key(key))
           for key in ("Charge.Hirshfeld", "Charge.Voronoi")}
    assert got == ({k: ["geometry"] for k in got} if charges
                   else {k: None for k in got}), got
    assert (bundle / "01_freq" / "optical").is_dir() is optical


#: (the person's values, the cutoff and the resolution the optical deck
#: states, eV) -- `engines/vibration.md` § 3.1, § 5.11 part 9: the cutoff's
#: default its tight tier, 20 eV; the resolution 0.027 eV.
_OPTICAL_ROWS = [
    ({"compute_raman": True}, 20.0, 0.027),
    # the coarse tier's value, set in the template
    ({"compute_raman": True, "optical_energy_max": 5.0}, 5.0, 0.027),
]


@pytest.mark.parametrize("values,cutoff_ev,broaden_ev", _OPTICAL_ROWS)
def test_the_optical_cutoff_and_resolution_reach_the_deck_in_ev(
        tmp_path, monkeypatch, values, cutoff_ev, broaden_ev):
    """*Optical spectrum cutoff* and *Optical resolution* are held in eV --
    the unit a person reads them in (`engines/vibration.md` § 5.11, part 9)
    -- and the optical deck states them so, read as SIESTA reads it, its
    unit word converted.  THE SILENT FAILURE: a value typed in eV written
    beside another unit's word, its energy 13.6 times off.  On 2.100.2 the
    cutoff's default was 3 Ry (40.8 eV)."""
    from molbuilder.units import energy_ev
    from support.road import (CO2, described, group_words, jobset,
                              road_tree, set_by_the_person)
    bundle = described(road_tree(tmp_path, monkeypatch, CO2), name="CO2",
                       calculation="vibration")
    set_by_the_person(bundle, values)
    r = jobset("prep", "task", *group_words(bundle, "freq"),
               "--bundle", bundle, "--target", "this")
    assert r.exit_code == 0, r.output
    names = RunNames("CO2", "01_freq")
    text = read_deck(bundle / "01_freq" / "optical" / names.name(".fdf"))
    scalars, _ = read_fdf(text)
    got = {key: energy_ev(*scalars[fdf_key(key)])
           for key in ("Optical.Energy.Maximum", "Optical.Broaden")}
    assert got == pytest.approx({"Optical.Energy.Maximum": cutoff_ev,
                                 "Optical.Broaden": broaden_ev}), got


#: (the person's values, the Raman step the fc deck's `vibration` block
#: states -- its rule and fraction -- and the words prep's count line says
#: it in) -- `engines/vibration.md` § 5.3, § 5.11, part 9 (the user, 2026-11-22
#: and 2026-11-29: the step a choice, the fraction ½ unless set; 2026-12-07:
#: half of each mode's zero-point amplitude the default).
_STEP_ROWS = [
    ({"compute_raman": True}, ("zero_point_fraction", 0.5),
     "pushed by half of each mode's zero-point amplitude"),
    ({"compute_raman": True, "raman_step": "force_constant_step"},
     ("force_constant_step", None),
     "pushed by the force-constant displacement, 0.02117 Å for each mode's "
     "most-moving atom"),
    ({"compute_raman": True, "raman_step": "zero_point_fraction",
      "raman_step_zero_point_fraction": 0.25},
     ("zero_point_fraction", 0.25),
     "pushed by a quarter of each mode's zero-point amplitude"),
    ({}, None, None),
    # Compute Raman off, the step's two items set anyway: they enter
    # nothing, and prep says so of each (§ 3.1, `template.inactive_settings`).
    ({"raman_step": "zero_point_fraction",
      "raman_step_zero_point_fraction": 0.25}, None, None),
]


@pytest.mark.parametrize("values,step,words", _STEP_ROWS)
def test_the_raman_step_set_reaches_the_force_constant_deck(
        tmp_path, monkeypatch, values, step, words):
    """*Raman step* and *Zero-point fraction*, set as a person sets them,
    reach the force-constant deck's `vibration` block -- what that call's
    record step pushes each optical call by -- and prep says the step beside
    the count; with Compute Raman off the block states no Raman, and each
    step item set says it has no effect here.  THE SILENT FAILURE: a step
    chosen on Task setup that never reaches the job, which then plans every
    call by the default; or one set with Raman off, silently ignored.
    CONTRACT: `engines/vibration.md` § 5.3 (the block, v7), § 5.11, part 9 (the
    two items, prep's count line)."""
    from molbuilder.deck_record import extract_vibration_record
    from support.road import (CO2, described, group_words, jobset,
                              road_tree, set_by_the_person)
    bundle = described(road_tree(tmp_path, monkeypatch, CO2), name="CO2",
                       calculation="vibration")
    set_by_the_person(bundle, values)
    r = jobset("prep", "task", *group_words(bundle, "freq"),
               "--bundle", bundle, "--target", "this")
    assert r.exit_code == 0, r.output
    names = RunNames("CO2", "01_freq")
    raman = extract_vibration_record(read_deck(
        bundle / "01_freq" / FC_PART / names.name(".fdf")))["raman"]
    if step is None:
        assert raman is None and "pushed by" not in r.output, r.output
        for name in values:
            said = r.output.split(f"{name} = ", 1)
            assert len(said) == 2 and "has no effect here" in \
                said[1].splitlines()[0], (name, r.output)
        return
    assert (raman["step_rule"], raman["zero_point_fraction"]) == step, raman
    assert words in r.output, r.output


@pytest.mark.parametrize("source,today,said", [
    ("default", False, False), ("person", True, True)],
    ids=["nobody-chose-another-rule", "the-person-states-the-default"])
def test_a_raman_step_with_raman_off_is_said_where_someone_stated_it(
        tmp_path, monkeypatch, source, today, said):
    """`engines/vibration.md` § 3.1; `validation.validate`'s ``stated``:
    with Compute Raman off the step enters nothing, and prep says so of a
    step someone stated, whatever it holds -- the person's, at today's
    default -- and never of one nobody chose, whatever it holds -- *not
    chosen* at the other rule, as a template written while that rule was
    the default holds it.  THE FAILURE: the gate judging who set it by
    today's default -- a step the person never set said to do nothing, one
    they set at the default left unsaid."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.engine_table import config_class
    from molbuilder.template import catalogue, one, with_values_set
    from support.road import CO2, described, group_words, jobset, road_tree
    item = one(catalogue(), "raman_step", engine="siesta")
    value = (item.default if today
             else next(c for c in item.choices if c != item.default))
    bundle = described(road_tree(tmp_path, monkeypatch, CO2), name="CO2",
                       calculation="vibration")
    calc = open_calculation(bundle)
    calc.template.path.write_text(with_values_set(
        calc.template_text, config_class("siesta"), calculation="vibration",
        values={"raman_step": value}, source=source))
    r = jobset("prep", "task", *group_words(bundle, "freq"),
               "--bundle", bundle, "--target", "this")
    assert r.exit_code == 0, r.output
    line = [ln for ln in r.output.splitlines() if "raman_step =" in ln]
    assert [("has no effect here" in ln) for ln in line] == \
        ([True] if said else []), r.output


#: The person's statement of the structure (`engines/vibration.md` § 2.2):
#: unticked, the run's first deck is its relaxation's; ticked, there is no
#: relaxation and the first deck is the force constants'.
_STATED_RELAXED_ROWS = {"the box unticked": {},
                        "stated relaxed": {"already_relaxed": True}}


@pytest.mark.parametrize("row", list(_STATED_RELAXED_ROWS))
def test_every_atom_held_is_refused_by_prep(tmp_path, monkeypatch, row):
    """`engines/vibration.md` § 5.8 (*every atom held*: an error, nothing to
    nudge; the deck writer never meets such a structure) and § 3.3: the
    road's CO2 with all three atoms held, described and prepared as a person
    does -- the box unticked, or the structure stated relaxed, so the first
    deck prep writes is the force constants' -- is refused by prep in the
    check's one sentence (`results.every_atom_held_words`), no deck written.
    THE SILENT FAILURE: a force-constant deck with no free atom to name in
    FC.First..FC.Last, prepared and paid for, or refused in a deck writer's
    words a person cannot act on (*the free atoms are not one trailing
    run*, with the box ticked)."""
    from molbuilder.spectra.results import every_atom_held_words
    from support.road import CO2, described_and_prepared, road_structure
    every = road_structure({**CO2, "regions": {"frozen_atoms": [0, 1, 2]}})
    calc, stage, said = described_and_prepared(
        tmp_path, monkeypatch, every, "siesta", calculation="vibration",
        template=_STATED_RELAXED_ROWS[row], refused=True)
    assert every_atom_held_words(3) in " ".join(said.split()), said
    assert "trailing run" not in said, said
    assert not list(calc.rglob("*.fdf")), sorted(calc.rglob("*.fdf"))


def test_a_structure_stated_relaxed_with_no_record_is_warned_at_prep(
        tmp_path, monkeypatch):
    """`engines/vibration.md` § 2.2's record table, row *ticked -- absent*
    (the user, 2026-12-09: "if no such meta data is detected, there should
    be a warning"): the road's CO2, saved with no relaxation record,
    described as a SIESTA vibration with *Structure is already relaxed*
    ticked -- prep writes its decks and warns that nothing shows the
    structure was relaxed at this level of theory.  THE SILENT FAILURE: the
    person's statement taken with a line of information while nothing
    vouches for it."""
    from support.road import CO2, described_and_prepared, road_structure
    _calc, _stage, _deck, said = described_and_prepared(
        tmp_path, monkeypatch, road_structure(CO2), "siesta",
        calculation="vibration", template=_STATED_RELAXED_ROWS["stated relaxed"],
        said_too=True)
    lines = [ln for ln in said.splitlines()
             if "No relaxation record travels with this structure" in ln]
    assert len(lines) == 1, said
    assert lines[0].lstrip().lower().startswith("warn"), lines
    assert ("nothing shows it was relaxed at this calculation's level of "
            "theory") in lines[0], lines


@pytest.mark.parametrize("step", ["plann", "loads", "finish"])
def test_a_kind_step_its_finish_does_not_run_is_refused_at_prep(
        tmp_path, monkeypatch, step):
    """`execution/runs-of-points.md` § 2.1: a kind's steps are the steps its
    finish's module runs (`runwrap.verbs`) -- one it does not run is refused
    at prep, naming the steps there are, never met on the node; ``loads``
    is the wrapper's question before the engine, never a step (it would
    answer 0 and do nothing), and ``finish`` is the analysis by hand, which
    takes a deck and its output alone (as any step it would stop on its
    usage line).  No shipped kind names such a
    step, so the vibration's record is given one here -- the need: only a
    record can reach this refusal."""
    import dataclasses
    from molbuilder.jobset import points
    from support.road import H2, described_and_prepared, road_structure
    shipped = points.record_of
    monkeypatch.setattr(points, "record_of", lambda task: dataclasses.replace(
        shipped(task), steps={**shipped(task).steps, "after": step}))
    _dest, _stage, said = described_and_prepared(
        tmp_path, monkeypatch, road_structure(H2), "siesta",
        calculation="vibration", refused=True)
    assert (f"its kind's steps name {step} -- no step mb_vibration.pyz runs; "
            f"the steps it runs are plan, record, finish-run"
            in said), said


def test_a_run_keeps_its_own_copy_of_what_its_optical_calls_run_from(
        tmp_path, monkeypatch):
    """`engines/vibration.md` § 5.11, part 2, *A run keeps its files* (the
    user, 2026-11-21): the optical calls are opened while the run goes, so the
    run's `optical/` container holds its own copy of the stage's
    `optical/` files -- the deck, the run script, the coordinates, both
    bundles and each species' pseudopotential -- made when the run is
    opened (the calls filled from it on the node, and what the data file
    states read from it: the SIESTA vibration e2e's
    `test_the_optical_calls_are_filled_from_the_runs_own_copy` and
    `test_a_prep_while_the_run_goes_never_reaches_its_optical_calls`).  READ
    BACK BY THE RESULTS TAB (`runs.folder_answer`): the container opens
    nothing -- its copy holds no result -- and lists each file by its
    catalogue row.  THE SILENT FAILURE (to 2.77.20): the container was
    empty and each optical call took its deck, run script and bundles from
    the stage folder on the node, so a prep while the run was queued gave
    its later calls another release's files."""
    from pathlib import Path
    from molbuilder.runfiles import MONITOR_BUNDLE, VIBRATION_BUNDLE
    from molbuilder.runs import folder_answer
    from support.road import (CO2, described, group_words, jobset,
                              road_tree, set_by_the_person)
    bundle = described(road_tree(tmp_path, monkeypatch, CO2), name="CO2",
                       calculation="vibration")
    set_by_the_person(bundle, {"compute_raman": True})
    r = jobset("prep", "task", *group_words(bundle, "freq"),
               "--bundle", bundle, "--target", "this")
    assert r.exit_code == 0, r.output
    names = RunNames("CO2", "01_freq")
    stage, held = (bundle / "01_freq" / "optical",
                   bundle / "01_freq" / "run-0" / "optical")
    wanted = {names.name(".fdf"), names.run_script, "coordinates.fdf",
              MONITOR_BUNDLE, VIBRATION_BUNDLE, "C.psml", "O.psml"}
    got = {p.name for p in held.iterdir() if p.is_file()}
    assert wanted <= got, sorted(wanted - got)
    for name in wanted - {"C.psml", "O.psml"}:
        assert (held / name).read_bytes() == (stage / name).read_bytes(), name
    answer = folder_answer(held)
    assert answer["place"]["role"] == "container", answer["place"]
    assert answer["openable"] is None, answer["attempts"]
    roles = {Path(row["path"]).name: row["role"] for row in answer["files"]}
    assert roles[names.name(".fdf")] == ".fdf", roles


def test_the_run_scripts_finish_check_starts_the_bundle_isolated(
        tmp_path, monkeypatch):
    """`configuration.md` § 2.3, *Each bundle starts isolated*: before the
    engine starts, the run script asks the finish whether it loads on the
    job's python -- with ``-I``, so a ``PYTHONPATH`` the person's
    environment carries, here one holding a `numpy` that cannot load ahead
    of the env's own, never reaches it, and the job is not stopped as one
    that cannot finish itself.  Run as the run script runs it: its check,
    under bash, in the force constants' folder.  On 2.77.20 the check ran
    the bundle without it: the decoy took numpy's place and the job said it
    could not finish."""
    import os
    import subprocess
    import sys
    from support.road import CO2, described, group_words, jobset, road_tree
    bundle = described(road_tree(tmp_path, monkeypatch, CO2), name="CO2",
                       calculation="vibration")
    r = jobset("prep", "task", *group_words(bundle, "freq"),
               "--bundle", bundle, "--target", "this")
    assert r.exit_code == 0, r.output
    script = (bundle / "01_freq" / FC_PART
              / RunNames("CO2", "01_freq").run_script)
    text = script.read_text()
    begin = text.index("# --- Can the job finish itself?")
    block = text[begin:text.index("\nfi\n", begin) + len("\nfi\n")]
    decoy = tmp_path / "elsewhere" / "numpy"
    decoy.mkdir(parents=True)
    (decoy / "__init__.py").write_text(
        "raise ImportError('a numpy from elsewhere')\n")
    done = subprocess.run(
        ["bash", "-c", f'_mb_py="{sys.executable}"\n'
                       '_runwrap_log=/dev/null\n'
                       '_log() { echo "$2" >&2; }\n' + block],
        cwd=script.parent, capture_output=True, text=True, timeout=120,
        env={**os.environ, "PYTHONPATH": str(decoy.parent)})
    assert done.returncode == 0 and "cannot finish itself" not in (
        done.stdout + done.stderr), done.stdout + done.stderr


def test_prep_writes_the_runs_finish_script_beside_each_calls_run_script(
        tmp_path, monkeypatch):
    """`execution/runs-of-points.md` § 3, op. 17: a launch again that takes
    every call of the run over -- each one done, the run's finish failed --
    runs the run's finish alone, from the finish script prep wrote beside
    each call's run script (the catalogue's `.finish.sh` row): there in
    every folder prep wrote a run script in, runnable, read by bash without
    an error, and handing the run's `finish` the notification policy the
    run script hands its events (`run-reports.md` § 2.4).  THE SILENT
    FAILURES: a launch again running the last call's engine to reach the
    finish; the finish alone sent to no channel the person set up.  Beside
    the force-constant call, its plan script likewise (§ 1.2): a launch
    taking that call over plans again from it."""
    import os
    import subprocess
    from support.road import (CO2, described, group_words, jobset,
                              road_tree, set_by_the_person)
    bundle = described(road_tree(tmp_path, monkeypatch, CO2), name="CO2",
                       calculation="vibration")
    set_by_the_person(bundle, {"compute_raman": True})
    # A PERSON WHO SET UP NOTIFICATION: one channel, one report field.
    from support.road import read_request, write_request
    request = read_request(bundle)
    request["notify"] = {"on_scf_converged": False, "every_hours": None,
                         "channels": ["lab"], "report": ["elapsed_s"]}
    write_request(bundle, request)
    r = jobset("prep", "task", *group_words(bundle, "freq"),
               "--bundle", bundle, "--target", "this")
    assert r.exit_code == 0, r.output
    names = RunNames("CO2", "01_freq")
    scripts = [p for p in (bundle / "01_freq").glob(f"*/{names.run_script}")
               if "run-" not in p.parent.name]
    assert {p.parent.name for p in scripts} >= {FC_PART, "optical"}, scripts
    for run_script in scripts:
        alone = [run_script.parent / "CO2_01_freq.finish.sh"]
        # ...AND BESIDE THE FORCE CONSTANTS, THEIR STEP AFTER THE ENGINE ALONE
        # (the plan script, `runs-of-points.md` § 1.2): what a launch that
        # takes the call over runs to plan the stage's optical calls again.
        if run_script.parent.name == FC_PART:
            alone.append(run_script.parent / "CO2_01_freq.plan.sh")
        for script in alone:
            assert script.is_file(), f"no {script.name} beside {run_script}"
            assert os.access(script, os.X_OK), script
            read = subprocess.run(["bash", "-n", str(script)],
                                  capture_output=True, text=True, timeout=60)
            assert read.returncode == 0, read.stderr
            # THE NOTIFICATION POLICY, in the environment each script
            # exports for the run's own python to send its events with.
            policy = [[ln for ln in s.read_text().splitlines()
                       if ln.startswith(("export MB_NOTIFY_CHANNELS=",
                                         "export MB_NOTIFY_REPORT="))]
                      for s in (run_script, script)]
            assert len(policy[0]) == 2 and policy[1] == policy[0], policy


#: THE COMMON ROAD'S STRUCTURE, small: the road's CO2 -- O O C -- its carbon
#: the electrode's atom (`frozen_atoms`), and the SECOND oxygen held for the
#: spectrum alone (`frozen_for_spectrum`): the extra held atom is not the
#: first one, so the held-first order moves it, and a restore in the wrong
#: direction puts its label on another atom (`engines/vibration.md` § 2.3a).
def _held_twice():
    from support.road import CO2, road_structure
    return road_structure({**CO2, "regions": {"frozen_atoms": [2],
                                              "frozen_for_spectrum": [1]}})


@pytest.mark.parametrize("engine", ["siesta", "pyscf"])
def test_a_vibration_holds_both_held_labels_and_every_other_kind_the_first(
        tmp_path, monkeypatch, engine):
    """`model/structure-annotations.md` § 2, `engines/vibration.md` § 2.3a
    (the user, 2026-12-09: "if we have vibration to honor both frozen_atoms
    and a special label for any additional constrain of fixed atoms, all
    the information is reserved throughout the process"): one structure,
    labelled once -- a vibration holds `frozen_atoms` and
    `frozen_for_spectrum` together, its own relaxation included, and its
    checks say each label's share; an optimization of the same structure
    holds `frozen_atoms` alone.

    THE SILENT FAILURES: a spectrum taken with the extra atoms free; a
    relaxation that froze atoms the person meant to relax."""
    from support.road import described_and_prepared
    calc, stage, vib, said = described_and_prepared(
        tmp_path / "vib", monkeypatch, _held_twice(), engine,
        calculation="vibration", said_too=True)
    _calc, _stage, opt = described_and_prepared(
        tmp_path / "opt", monkeypatch, _held_twice(), engine,
        calculation="optimization")
    if engine == "siesta":
        relax = read_deck(next(calc.rglob(f"relax/*{stage}*.fdf")))
        assert read_fdf(relax)[1].get(fdf_key("Geometry.Constraints")) == [
            ["position", "1", "2"]]
        scalars = read_fdf(vib)[0]
        assert (scalars.get(fdf_key("FC.First")),
                scalars.get(fdf_key("FC.Last"))) == (["3"], ["3"])
        assert read_fdf(opt)[1].get(fdf_key("Geometry.Constraints")) == [
            ["position", "3"]]
    else:
        # geomeTRIC's $freeze lines, by its own numbering (from 1).
        assert "FROZEN_INDICES_USER        = [1, 2]" in vib
        assert '_fh.write("xyz 2,3\\n")' in vib
        assert '_fh.write("xyz 3\\n")' in opt
        assert "# Source: Structure.held_atoms = [1, 2]" in vib
        assert "# Source: Structure.held_atoms = [2]" in opt
    assert ("2 atom(s) held (1 frozen_atoms, 1 frozen_for_spectrum)"
            in " ".join(said.split())), said


def test_an_atom_in_both_held_labels_is_held_once(tmp_path, monkeypatch):
    """`model/structure-annotations.md` § 2 and `engines/vibration.md`
    § 2.3a's own road -- everything but the molecule labelled
    `frozen_for_spectrum`, the electrode's `frozen_atoms` among it: an atom in
    both held labels is one held atom -- once in `Geometry.Constraints`, once
    outside the nudged range, counted once in the held line, each label's
    share said whole.  The road's CO2, its carbon in both labels and its
    second oxygen in the spectrum's.

    THE SILENT FAILURES: an atom constrained twice, the FC range shifted by a
    count that counted it twice."""
    from support.road import CO2, described_and_prepared, road_structure
    overlapped = road_structure({**CO2, "regions": {
        "frozen_atoms": [2], "frozen_for_spectrum": [1, 2]}})
    calc, stage, vib, said = described_and_prepared(
        tmp_path, monkeypatch, overlapped, "siesta",
        calculation="vibration", said_too=True)
    relax = read_deck(next(calc.rglob(f"relax/*{stage}*.fdf")))
    assert read_fdf(relax)[1].get(fdf_key("Geometry.Constraints")) == [
        ["position", "1", "2"]]
    scalars = read_fdf(vib)[0]
    assert (scalars.get(fdf_key("FC.First")),
            scalars.get(fdf_key("FC.Last"))) == (["3"], ["3"])
    assert ("2 atom(s) held (1 frozen_atoms, 2 frozen_for_spectrum)"
            in " ".join(said.split())), said

