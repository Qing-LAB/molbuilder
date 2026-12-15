"""The transport calculation KIND -- `engines/transport.md` § 1 and § 3.1: one
slot, one explicitly named directory, nothing picked for you -- asked where a
person meets it, `molbuilder describe`.

* `molbuilder describe --calculation transport` refuses: no junction slot or
  a second one, a citation that is not tree-relative, and an option whose
  answer arrives via the citation; beside `--reuses`, an option naming what
  the extension keeps (the kind's `describe.not_taken`), a window flag
  spelled wrong, and a folder that is not a transport calculation; a cited
  relaxation that ended without finishing (a run still going taken, and
  refused at prep should it end so); and `--slot` on any other kind.  Each
  refusal is
  the door's own -- the codec's where the codec owns the rule (`task.py`),
  surfaced by name.
* the codec round-trips slots + bias and carries NO structure block for the
  kind (its structure IS the citation): API-level, since the file is the one
  door every road reads a description through (`template.md` § 5.3) and the
  round trip is the codec's own property.
"""
from __future__ import annotations

import pytest

from molbuilder.identity import run_id
from molbuilder.task import Run, Stage, Task
from support.road import molbuilder

#: The refusals below fire before a citation is read, so no run is made for
#: one: `_CITE` names a folder nothing ran in, and none is there.
_CITE = "BDT-Au/optimization/JunctionRelax/01_coarse/run-2"
_STAGES = ("seed", "electrode_L", "electrode_R", "device", "transmission")


def _stages():
    return tuple(Stage(name=n, overrides={}) for n in _STAGES)


def test_round_trip_and_no_structure_block():
    """The codec's own property (`engines/transport.md` § 2a.14): a transport
    description carries its slot and its bias list, and no structure block --
    its structure IS the citation."""
    t = Task(engine="siesta", run=Run(name="T", id=run_id("T", _CITE, stage_names=_STAGES)),
             structure=None, calculation="transport",
             slots={"junction": _CITE}, bias=(0.0, 0.2),
             low_bias_approximation=False, varies=(), stages=_stages())
    d = t.to_dict()
    assert "structure" not in d, (
        "a transport description's structure IS its citation")
    assert d["slots"] == {"junction": _CITE}
    assert d["bias"] == {"voltages_v": [0.0, 0.2],
                         "low_bias_approximation": False}
    t2 = Task.from_dict(d)
    assert t2.slots == t.slots and t2.bias == (0.0, 0.2)
    assert t2.structure is None
    assert [s.name for s in t2.stages] == list(_STAGES)


@pytest.mark.parametrize("names", [
    ("electrode_L", "electrode_R", "device", "transmission"),
    ("electrode_L", "seed", "electrode_R", "device", "transmission"),
], ids=["without-the-seed", "out-of-order"])
def test_a_ladder_is_its_five_rungs_every_one(names):
    """`engines/transport.md` § 3.8.2a, the kind table (user,
    2026-10-12: "Always keep the seed"): a transport description's stages
    are the five rungs, every one, in order -- the reader refuses any other
    list, naming the five.  Without the seed the device's SCF would start
    from atomic densities, and nothing downstream would say so; the codec is
    the one door every road reads a description through.

    MUTATION THIS MUST FAIL AGAINST: the reader letting the seed be left out
    (ruling Q4's skip, withdrawn)."""
    stages = tuple(Stage(name=n, overrides={}) for n in names)
    with pytest.raises(ValueError) as got:
        Task(engine="siesta", run=Run(name="T", id=run_id("T", _CITE, stage_names=names)),
             structure=None, calculation="transport",
             slots={"junction": _CITE}, bias=(0.0, 0.2),
             low_bias_approximation=False, varies=(), stages=stages)
    assert ("stages are fixed, every one, in order -- seed, "
            "electrode_L, electrode_R, device, transmission") in str(got.value)


def test_the_k_points_are_counted_as_transiesta_places_them():
    """`find_kgrid.F`: an even grid holds Gamma and the zone boundary unshifted
    -- 4 x 4 x 1 is 10 points, 8 with the half-step shift.  THE SILENT FAILURE:
    a scratch size counted on the grid's 25 where the engine holds 13."""
    from molbuilder.transport.gf_files import k_points_time_reversed
    assert k_points_time_reversed([(4, 0.0), (4, 0.0), (1, 0.0)]) == 10
    assert k_points_time_reversed([(4, 0.5), (4, 0.5), (1, 0.0)]) == 8


def test_two_points_in_one_folder_are_refused_by_the_reader():
    """`engines/template.md` § 5.3: each voltage is one device run in a folder
    of its own, so a repeated one is refused by the door every road reads a
    description through.  THE SILENT FAILURE: two points overwriting one
    folder."""
    with pytest.raises(ValueError) as got:
        Task(engine="siesta",
             run=Run(name="T", id=run_id("T", _CITE, stage_names=_STAGES)),
             structure=None, calculation="transport",
             slots={"junction": _CITE}, bias=(0.0, 0.2, 0.2),
             low_bias_approximation=False, varies=(), stages=_stages())
    assert "the bias list repeats 0.2 V" in str(got.value)


def test_a_kind_on_an_engine_it_does_not_run_on_is_refused_by_the_reader():
    """`execution/architecture.md` § 3.3: a kind asked on an engine it has
    no part for is refused by the one door, naming the engines it runs on
    -- the reader every road reads a description through, so a hand-written
    transport description on PySCF stops here and not as an error deep in
    resolve.

    MUTATION THIS MUST FAIL AGAINST: the reader asking the lenient
    ``kind_table.pair`` (None for the pair) instead of the kind's part."""
    with pytest.raises(ValueError) as got:
        Task(engine="pyscf", run=Run(name="T", id=run_id("T", _CITE, stage_names=_STAGES)),
             structure=None, calculation="transport",
             slots={"junction": _CITE}, bias=(0.0,), varies=(),
             stages=_stages())
    assert ("a transport calculation does not run on 'pyscf' -- it runs on "
            "siesta") in str(got.value)


def _describe(args):
    """`molbuilder describe` on SIESTA, typed with ``args`` -- the command
    whose refusals these are, in a tree the one door points at."""
    return molbuilder("describe", "--engine", "siesta", *args)


_TRANSPORT = ["--calculation", "transport", "--bundle", "BDT-Au/transport/T"]


class TestDescribeRefuses:

    def test_an_engine_that_runs_no_transport_is_refused_in_the_tabs_words(
            self, isolated_projects_root):
        """`molbuilder describe` refuses an engine the kind runs no part on
        in the one sentence the engine tab and the web doors say -- the
        kind's own (`CalculationKind.why_not_on`, `engines/transport.md`
        § 3.8.8) -- before any citation is read."""
        from molbuilder.kind_table import kind
        r = molbuilder("describe", "--engine", "pyscf", *_TRANSPORT,
                       "--slot", f"junction={_CITE}")
        assert r.exit_code != 0
        assert kind("transport").why_not_on("pyscf") in r.output, r.output
        assert "no PySCF transport backend is built yet" in r.output

    def test_the_junction_slot_is_required(self, isolated_projects_root):
        """One slot, `junction`, and nothing else (§ 3.1): none and two are
        refused by name before any citation is read -- in the one-slot
        rule's own words, as the citation named here names nothing."""
        for slots in ([], ["--slot", f"junction={_CITE}",
                           "--slot", f"other={_CITE}"]):
            r = _describe(_TRANSPORT + slots)
            assert r.exit_code != 0, slots
            assert "takes exactly one slot, `junction`" in r.output, r.output

    def test_a_traversing_citation_is_refused(self, isolated_projects_root):
        """A citation is a tree-relative directory: no leading '/', no '..'
        (`task.py`, the codec's form; the tree fence, § 2.5b) -- refused by
        the fence, in its words, never as a path that names nothing."""
        for bad in ("/abs/path", "a/../b"):
            r = _describe(_TRANSPORT + ["--slot", f"junction={bad}"])
            assert r.exit_code != 0, bad
            assert (f"the junction citation {bad!r} leaves the projects tree"
                    in r.output), r.output

    def test_the_cited_calculation_must_exist_in_the_tree(
            self, isolated_projects_root):
        r = _describe(_TRANSPORT + ["--slot", "junction=Nope/optimization/Gone/run-0"])
        assert r.exit_code != 0
        assert "Nope/optimization/Gone" in r.output

    def test_options_answered_by_the_citation_are_refused(
            self, isolated_projects_root):
        r = _describe(_TRANSPORT + ["--slot", f"junction={_CITE}", "--vacuum", "8"])
        assert r.exit_code != 0
        assert "--vacuum does not apply to" in r.output, r.output

    @pytest.mark.parametrize("extra, words, template", [
        (["--name", "R"], "--name does not apply beside --reuses", None),
        (["--finer", "3"], "--finer cuts the window fitted by --window", None),
        (["--window", "lo"], "--window lo: two energies in eV", None),
        ([], "is not a transport calculation", None),
        ([], "is not a transport calculation", "molbuilder/template@2"),
    ], ids=["name", "finer-alone", "window-spelled-wrong", "not-transport",
            "not-transport-described-before-2.101.0"])
    def test_what_an_extension_does_not_take_is_refused(self, tmp_path,
                                                        monkeypatch, extra,
                                                        words, template):
        """`engines/transport.md` § 2a.16: beside `--reuses`, an option
        naming what the extension keeps is refused by name, and a folder
        that is not a transport calculation's is refused in its
        description's words -- before anything is written, and before its
        template's version: describing it again would describe the same
        kind.  THE SILENT FAILURES: an option taken and dropped, the
        extension written as if it had been read; an optimization described
        before molbuilder 2.101.0 told to be described again.  The folder
        reused is an optimization described by the road
        (`support.road.described`), its template of ``template``'s version
        where one is given."""
        import re
        from support.road import described, road_tree
        finished = described(road_tree(tmp_path, monkeypatch))
        if template is not None:
            path = next(finished.glob("*.template.toml"))
            path.write_text(re.sub(r'(?m)^schema\s*=\s*"[^"]*"',
                                   f'schema = "{template}"',
                                   path.read_text(), count=1))
        rel = finished.relative_to(tmp_path / "projects").as_posix()
        r = _describe(["--calculation", "transport", "--bundle",
                       "P/transport/R", "--reuses", rel] + extra)
        assert r.exit_code != 0, r.output
        assert words in r.output, r.output
        assert not (tmp_path / "projects" / "P" / "transport" / "R").exists()

    def test_slot_on_another_kinds_description_is_refused(
            self, isolated_projects_root):
        tree = isolated_projects_root
        (tree / "BDT-Au" / "structure").mkdir(parents=True, exist_ok=True)
        (tree / "BDT-Au" / "structure" / "j.xyz").write_text(
            "1\n\nH 0 0 0\n")
        r = _describe([
            "--calculation", "optimization", "--structure", "BDT-Au/structure/j.xyz",
            "--bundle", "BDT-Au/optimization/X",
            "--slot", f"junction={_CITE}"])
        assert r.exit_code != 0
        assert "transport" in r.output

    @pytest.mark.parametrize("activation, refused", [
        ("false", "ended with exit code 1"),
        ("kill -KILL $$;", "ended without concluding"),
        ("sleep 60;", None),
    ], ids=["it concluded with an error", "its job ended without concluding",
            "it is still going"])
    def test_a_cited_relaxation_is_refused_when_it_ended_without_finishing(
            self, tmp_path, monkeypatch, activation, refused):
        """THE SILENT FAILURES: a transport calculation described on a
        relaxation that can never be prepared from, found only at prep, its
        folder to be made again; a run in flight refused, a person unable to
        plan against it.  `engines/transport.md` § 3.1: a cited relaxation
        that ended with an error, or whose job ended without concluding --
        killed outright, its process gone -- is refused when the calculation
        is described, naming the way on, before anything is written, and the
        Transport tab answers it *not citable* in the same words, holding
        nothing; a run still going is legal -- described, and the tab says
        how it stands.  The relaxations are the road's
        (`support.road.prepared_here`), launched here: one ending in its
        activation (the run script concludes, exit code 1), one killed
        outright before its engine (no conclusion; the launch reads it
        ended as the run door asks it), one left running in the
        background."""
        from contextlib import ExitStack
        from molbuilder.projects import address
        from molbuilder.web.app import create_app
        from support.road import jobset, left_in_the_background, prepared_here
        bundle, run, _names = prepared_here(tmp_path, monkeypatch, activation)
        launch = ("task", "--stage", "coarse", "--bundle", bundle)
        with ExitStack() as going:
            if refused is None:
                going.enter_context(left_in_the_background(*launch))
            else:
                done = jobset("launch", *launch, "--mode", "direct",
                              "--foreground", "--yes")
                assert done.exit_code == 1, done.output
            r = _describe(["--calculation", "transport", "--bundle",
                           "P/transport/T",
                           "--slot", f"junction={address(run)}"])
            tab = create_app(config={}).test_client().get(
                f"/api/transport/describe_attempt?path={address(run)}"
                f"&engine=siesta").get_json()
        if refused is None:
            assert r.exit_code == 0, r.output
            assert tab["citation"] == address(run), tab
            assert tab["summary"].startswith("not concluded -- "), tab
        else:
            assert r.exit_code != 0, r.output
            assert refused in r.output, r.output
            assert "launch the relaxation again" in r.output.lower(), r.output
            assert not (bundle.parents[1] / "transport" / "T").exists()
            assert tab["citation"] is None, tab
            assert refused in tab["summary"], tab["summary"]


def test_a_relaxation_cited_while_going_that_then_ends_is_refused_at_prep(
        tmp_path, monkeypatch):
    """THE SILENT FAILURE: prep telling a person to wait for a relaxation
    that has ended -- cited while it was going, its job then killed -- where
    it can never be prepared from.  `engines/transport.md` § 3.1: a run
    cited while still going that then fails is refused at prep, by the rule
    describe refuses one by, naming the way on -- a new transport
    calculation, one calculation being one structure.  The relaxation is
    the road's (`support.road.prepared_here`), launched here and left
    running, then killed outright (`support.road.killed_outright`)."""
    from molbuilder.projects import address, projects_root
    from support.road import (described, jobset, killed_outright,
                              left_in_the_background, prepared_here)
    bundle, run, _names = prepared_here(tmp_path, monkeypatch, "sleep 60;")
    with left_in_the_background("task", "--stage", "coarse", "--bundle",
                                bundle) as job:
        transport = described(projects_root(), calculation="transport",
                              name="T", structure=address(run),
                              psml_lib=None)
        killed_outright(job)
    prep = jobset("prep", "task", "--group", "1", "--bundle", transport,
                  "--target", "this")
    assert prep.exit_code != 0, prep.output
    assert "ended without concluding" in prep.output, prep.output
    assert "launch the relaxation again" in prep.output.lower(), prep.output
    assert "new transport calculation" in prep.output, prep.output


def test_a_described_calculations_report_opens_before_its_first_prep(
        tmp_path, monkeypatch):
    """`web/results.md` § 2.5: the Results tab opens a transport
    calculation's report from `molbuilder describe` on -- before its first
    prep composes the junction, the report says so and carries no frame set
    (`/api/transport/record`: ``frame_set`` null).
    THE SILENT FAILURE: a report answering an error page from a Save until
    the first prep, and every poll after it (2.81.0's first build).  The
    cited relaxation is the road's (`support.road.prepared_here`), going."""
    from molbuilder.projects import address, projects_root
    from molbuilder.web.app import create_app
    from support.road import described, left_in_the_background, prepared_here
    bundle, run, _names = prepared_here(tmp_path, monkeypatch, "sleep 60;")
    with left_in_the_background("task", "--stage", "coarse", "--bundle",
                                bundle):
        transport = described(projects_root(), calculation="transport",
                              name="T", structure=address(run),
                              psml_lib=None)
        got = create_app(config={}).test_client().get(
            f"/api/transport/record?path={transport}")
    assert got.status_code == 200, got.get_json()
    body = got.get_json()
    assert body["frame_set"] is None, body
    # ...and its average says why there is none (§ 2a.12), every point
    # still to come.
    assert body["record"]["average"]["why"], body["record"]["average"]


def test_extending_a_finished_calculation_says_what_it_computed():
    """`engines/transport.md` § 2a.16, *Extending it*: what the bias control
    says of the finished calculation's voltages -- the ones its runs
    computed (`reuse.Extension.computed`, `record.treatment_run`), never
    its description since (`job-system.md`, *Changed after it ran*; the
    user, 2026-12-08) -- in the one spelling every surface says a voltage
    in (`units.volts_words`, the user, 2026-11-22): *0 V*, never *0.0 V*.
    The finished calculation's description gives 0.4 V more than its runs
    computed, as a Save after its device ran leaves it; its runs only an
    engine makes (the real junction's e2e reads ``computed`` off them).
    THE SILENT FAILURE: an extension told the finished calculation
    computed a voltage it never did, and copying nothing for it."""
    from molbuilder.task import SELF_CONSISTENT
    from molbuilder.transport.reuse import Extension
    finished = Task(engine="siesta",
                    run=Run(name="T", id=run_id("T", _CITE,
                                                stage_names=_STAGES)),
                    structure=None, calculation="transport",
                    slots={"junction": _CITE}, bias=(0.0, 0.2, 0.4),
                    low_bias_approximation=False, varies=(),
                    stages=_stages())
    said = Extension("P/transport/T", finished,
                     computed=(SELF_CONSISTENT, (0.0, 0.2))).says["bias"]
    assert "computed 0 V, 0.2 V." in said, said


#: THE COMPOSITION RECORD'S VERSIONS, a row each: what it says, what a
#: reader says of it (``()``: nothing), and the words the device's prep
#: refuses it in (``()``: it prepares).
_COMPOSITION_RECORD_VERSIONS = {
    "a later molbuilder's": (
        "molbuilder/slot-provenance@3",
        ("written by a later molbuilder (molbuilder/slot-provenance@3)",),
        ("it says 'molbuilder/slot-provenance@3'",
         "written by a later molbuilder than this one",
         "open it with the molbuilder that wrote it")),
}


@pytest.mark.parametrize("version", list(_COMPOSITION_RECORD_VERSIONS))
def test_a_composition_record_is_read_by_its_name_and_major(
        version, tmp_path, monkeypatch):
    """`execution/job-contracts.md` § 6.1b: the composition record is read
    by its name at any major -- a same-major addition as this molbuilder's
    own, a later major read for the keys this one knows, said as a later
    molbuilder's -- and the device's prep, which acts on it, refuses a
    later one, to be opened with that molbuilder, never the way of a
    calculation composed before 2.10.0.  The calculation is the road's, as
    above, `jobset status` the reading door, the device's group prepared
    too: its points read the record (`engines/transport.md` § 1.1).  THE
    SILENT FAILURES: a same-major record refused (the string compared
    whole, in 2.87.0's first part); a later one refused at `status`
    (2.87.0 to 2.107.0), or told to be described again."""
    import json
    import warnings
    from molbuilder.runfiles import SLOT_PROVENANCE_FILE
    from support.junction import bridged_chain
    from support.road import described, jobset, road_tree
    junction = {**bridged_chain(), "info": {"calculation": {"contract": {}}}}
    tree = road_tree(tmp_path, monkeypatch, structure=junction)
    transport = described(tree, calculation="transport", name="T")
    for group in ("1", "2"):
        prep = jobset("prep", "task", "--group", group, "--bundle",
                      transport, "--target", "this")
        assert prep.exit_code == 0, prep.output
    schema, noted, refused = _COMPOSITION_RECORD_VERSIONS[version]
    record = transport / SLOT_PROVENANCE_FILE
    record.write_text(json.dumps({**json.loads(record.read_text()),
                                  "schema": schema}))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = jobset("status", "--bundle", transport)
    assert r.exit_code == 0, r.output
    said = " ".join(str(w.message) for w in caught)
    for w in noted:
        assert w in said, (w, said)
    if not noted:
        assert "slot-provenance" not in said, said
    r = jobset("prep", "task", "--group", "2", "--bundle", transport,
               "--target", "this")
    said = " ".join(r.output.split())
    if not refused:
        assert r.exit_code == 0, r.output
        return
    assert r.exit_code != 0, r.output
    assert isinstance(r.exception, SystemExit), repr(r.exception)
    for w in refused:
        assert w in said, (w, said)
    assert "composed before 2.10.0" not in said, said



def _a_junction_described(tmp_path, monkeypatch, bias):
    """A transport calculation on the road's bridged chain, ``bias`` its
    voltages, its device's group prepared."""
    from support.junction import bridged_chain
    from support.road import described, group_words, jobset, road_tree
    junction = {**bridged_chain(), "info": {"calculation": {"contract": {}}}}
    tree = road_tree(tmp_path, monkeypatch, structure=junction)
    bundle = described(tree, calculation="transport", name="T", bias=bias)
    r = jobset("prep", "task", *group_words(bundle, "device"),
               "--bundle", bundle, "--target", "this")
    assert r.exit_code == 0, r.output
    return bundle


def _saved_with(bundle, **bias):
    """The description's bias block changed as Task setup saves it."""
    import json
    from support.road import read_request, save_both
    task = json.loads((bundle / "task.json").read_text())
    task["bias"] = {**task["bias"], **bias}
    saved = save_both(bundle, task, read_request(bundle))
    assert saved.status_code == 200, saved.get_json()


def test_a_voltage_removed_after_prep_leaves_the_points_prep_wrote(
        tmp_path, monkeypatch):
    """`execution/job-system.md` § 3 (the row's ``point_folders``): a
    prepared transport rung's points are the ones prep wrote, whatever the
    description holds since.  The device prepared at 0, 0.1 and 0.2 V; 0.2 V
    then removed on Task setup before anything ran, which Save takes: the
    device's points are still the three -- what launch opens and every
    reader of its runs asks -- and `status` says the change.  THE SILENT
    FAILURE: a launch opening two of the three points prep wrote, a reader
    of its runs missing the third."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.points import rung_points_of
    from support.road import jobset
    bundle = _a_junction_described(tmp_path, monkeypatch, "0,0.1,0.2")
    _saved_with(bundle, voltages_v=[0.0, 0.1])
    points = rung_points_of(open_calculation(bundle), "device")
    assert [pt.bias_v for pt in points] == [0.0, 0.1, 0.2], points
    st = jobset("status", "--bundle", bundle)
    assert st.exit_code == 0, st.output
    assert ("changed since prepared: points: 0 V, 0.1 V, 0.2 V → 0 V, "
            "0.1 V") in st.output, st.output


def test_a_setting_only_the_device_reads_changed_after_prep_changes_the_device_alone(
        tmp_path, monkeypatch):
    """`execution/job-system.md`, *Changed since prepared*: prep records
    the settings each stage reads, and only what the person changed is a
    difference.  The electrodes and the device prepared; then the
    equilibrium contour's pole energy -- a setting the device alone reads
    -- changed in the template: `status` says the device changed, naming
    the value was and now, and says nothing of the electrodes.  THE SILENT
    FAILURE: the electrodes said changed for a value their decks never read,
    and a launched electrode offered a redo for nothing."""
    from support.road import group_words, jobset, set_by_the_person
    bundle = _a_junction_described(tmp_path, monkeypatch, "0")
    r = jobset("prep", "task", *group_words(bundle, "electrode_L",
                                            "electrode_R"),
               "--bundle", bundle, "--target", "this")
    assert r.exit_code == 0, r.output
    set_by_the_person(bundle, {"negf_eq_pole_ev": 12.0})
    st = jobset("status", "--bundle", bundle)
    assert st.exit_code == 0, st.output
    # SAID ON THE DEVICE'S ROW AND ITS GROUP'S LINE, and on no other.
    lines = st.output.splitlines()
    said = [ln for ln in lines if "negf_eq_pole_ev" in ln]
    assert said and all("device" in ln and "negf_eq_pole_ev: 10.0 → 12.0"
                        in ln for ln in said), st.output
    assert not any("changed since prepared" in ln for ln in lines
                   if "electrode" in ln), st.output


def test_a_cited_runs_settings_are_its_defaults_and_say_nothing_at_prep(
        tmp_path, monkeypatch):
    """`engines/transport.md` § 2a.7 (the cited run defaults the settings,
    and the person may change them); `validation.validate`'s ``stated``: a
    junction cited from a run whose record holds the SCF settings every
    molbuilder SIESTA deck writes -- the free-energy tolerance at 1e-4 eV,
    free-energy convergence off, neither chosen by anyone -- is described
    with them *from the junction you cited*, and its leads' prep says
    nothing of the tolerance going unused: a cited value is a default, no
    statement of the person's.  THE FAILURE: every transport prep warning,
    on every rung, of a tolerance nobody typed."""
    from molbuilder.template import one, read_template
    from support.junction import bridged_chain
    from support.road import described, group_words, jobset, road_tree
    junction = {**bridged_chain(), "info": {"calculation": {"contract": {
        "dm_energy_tolerance": 1.0e-4, "scf_energy_converge": False}}}}
    tree = road_tree(tmp_path, monkeypatch, structure=junction)
    bundle = described(tree, calculation="transport", name="T", bias="0")
    cited = read_template((bundle / "T.template.toml").read_text())
    assert [one(cited, n).source for n in
            ("dm_energy_tolerance", "scf_energy_converge")] == \
        ["cited", "cited"]
    r = jobset("prep", "task", *group_words(bundle, "electrode_L",
                                            "electrode_R"),
               "--bundle", bundle, "--target", "this")
    assert r.exit_code == 0, r.output
    assert "DM.EnergyTolerance) is set to" not in r.output, r.output


def test_a_rung_prepared_to_run_once_keeps_running_once_when_voltages_are_added(
        tmp_path, monkeypatch):
    """`execution/job-system.md` § 3 (``point_folders``: *null for a rung
    that runs once*): the device prepared at 0 V alone runs once -- no
    points -- whatever the description lists since.  A self-consistent
    sweep of 0, 0.1 and 0.2 V then saved on Task setup before anything ran:
    the device still has no points, and `status` says the change.  THE
    SILENT FAILURE: the three described points read as prepared -- a launch
    walking point folders prep never wrote, the one deck it wrote never
    run."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.points import rung_points_of
    from support.road import jobset
    bundle = _a_junction_described(tmp_path, monkeypatch, "0")
    _saved_with(bundle, voltages_v=[0.0, 0.1, 0.2],
                low_bias_approximation=False)
    assert rung_points_of(open_calculation(bundle), "device") == ()
    st = jobset("status", "--bundle", bundle)
    assert st.exit_code == 0, st.output
    assert "changed since prepared: points: none → 0 V, 0.1 V, 0.2 V" \
        in st.output, st.output


def test_a_launched_sweep_switched_to_run_once_is_not_prepared_again(
        tmp_path, monkeypatch):
    """`execution/job-system.md`, *Changed after it ran*: prep does not
    prepare a stage that has run as another calculation in its folder
    (R-P5).  The device prepared as a self-consistent sweep at 0, 0.1 and
    0.2 V and launched (its run's launch record, as launch writes it); the
    low-bias approximation then switched on and saved, which runs it once:
    the device's group prepared again is refused, every point its runs ran
    named as taken away, with the ways to compute it as described, and its
    points stay the three its runs ran.  THE SILENT FAILURE: a run-once deck
    written beside the swept points in the launched device's folder, its
    swept runs then read as *0 of 0 points*."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.points import rung_points_of
    from molbuilder.runrecord import write_launch
    from support.road import group_words, jobset
    bundle = _a_junction_described(tmp_path, monkeypatch, "0,0.1,0.2")
    (device,) = [p for p in bundle.iterdir() if p.name.endswith("_device")]
    write_launch(device / "run-0", mode="direct", command=["run.sh"])
    _saved_with(bundle, low_bias_approximation=True)
    r = jobset("prep", "task", *group_words(bundle, "device"),
               "--bundle", bundle, "--target", "this")
    said = " ".join(r.output.split())
    assert r.exit_code != 0, r.output
    for words in ("stage 'device' was launched, and its points now are not "
                  "the ones its runs ran -- taken away: v0/, v0.1/, v0.2/.",
                  "its runs are of one calculation",
                  "extend it on the Transport tab"):
        assert words in said, (words, said)
    assert [pt.bias_v for pt in rung_points_of(
        open_calculation(bundle), "device")] == [0.0, 0.1, 0.2]


def test_a_voltage_removed_between_the_two_preps_stays_on_the_data_files_axis(
        tmp_path, monkeypatch):
    """`model/datafiles.md`, `bias_v`: the voltages the device and the
    transmission ran at, each rung's as prep wrote them.  The device
    prepared at 0, 0.1 and 0.2 V; 0.2 V removed on Task setup; the
    transmission then prepared at 0 and 0.1 V.  The export writes its data
    file, every voltage the device was prepared at on its axis.  THE
    SILENT FAILURE: the export refused -- *0.2 V is not one of the file's
    voltages* -- the axis read from the transmission alone."""
    import netCDF4
    from support.road import group_words, jobset
    bundle = _a_junction_described(tmp_path, monkeypatch, "0,0.1,0.2")
    _saved_with(bundle, voltages_v=[0.0, 0.1])
    r = jobset("prep", "task", *group_words(bundle, "transmission"),
               "--bundle", bundle, "--target", "this")
    assert r.exit_code == 0, r.output
    out = tmp_path / "exported"
    r = jobset("export", "--bundle", bundle, "--format", "netcdf",
               "--to", out)
    assert r.exit_code == 0, r.output
    (written,) = out.glob("*.nc")
    with netCDF4.Dataset(written) as ds:
        assert list(ds["summary"]["bias_v"][:]) == [0.0, 0.1, 0.2]


def test_the_record_names_the_treatment_the_runs_were_prepared_with(
        tmp_path, monkeypatch):
    """`engines/transport.md` § 2a.10, the treatment named beside the curve:
    the device and the transmission prepared as a self-consistent sweep,
    then the low-bias
    approximation switched on in the description before anything ran.  The
    runs are the sweep prep wrote, so the record names it self-consistent
    and takes its I-V from the points' own currents.  THE SILENT FAILURE:
    the record calling a sweep the low-bias approximation, its I-V
    integrated from a 0 V slice the runs never took alone."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.transport.record import collect_record
    from support.road import group_words, jobset
    bundle = _a_junction_described(tmp_path, monkeypatch, "0,0.1,0.2")
    r = jobset("prep", "task", *group_words(bundle, "transmission"),
               "--bundle", bundle, "--target", "this")
    assert r.exit_code == 0, r.output
    _saved_with(bundle, low_bias_approximation=True)
    record = collect_record(open_calculation(bundle), partial=True)
    assert record["treatment"] == "self-consistent", record["treatment"]
    assert record["iv"]["computed"] == "tbtrans", record["iv"]


def test_status_reads_the_composition_record_only_where_points_ask_it(
        tmp_path, monkeypatch):
    """`engines/transport.md` § 1.1: `status` reads the junction's
    composition record once a rung of points is prepared -- its points ask
    it the frames.  With the seed and the leads alone prepared, a record
    composed before 2.10.0 leaves `status` as it is; the device's prep
    refuses it, its citation left out (`execution/job-contracts.md`
    § 6.1b), naming its way on.  THE SILENT FAILURE: `status` refused on a
    calculation whose prepared stages never read the record."""
    import json
    from molbuilder.runfiles import SLOT_PROVENANCE_FILE
    from support.junction import bridged_chain
    from support.road import described, jobset, road_tree
    junction = {**bridged_chain(), "info": {"calculation": {"contract": {}}}}
    tree = road_tree(tmp_path, monkeypatch, structure=junction)
    bundle = described(tree, calculation="transport", name="T", bias="0")
    r = jobset("prep", "task", "--group", "1", "--bundle", bundle,
               "--target", "this")
    assert r.exit_code == 0, r.output
    record = bundle / SLOT_PROVENANCE_FILE
    record.write_text(json.dumps({**json.loads(record.read_text()),
                                  "schema": "molbuilder/slot-provenance@1"}))
    st = jobset("status", "--bundle", bundle)
    assert st.exit_code == 0, st.output
    pr = jobset("prep", "task", "--group", "2", "--bundle", bundle,
                "--target", "this")
    assert pr.exit_code != 0, pr.output
    said = " ".join(pr.output.split())
    for w in ("slot-provenance.json", "citation",
              "describe a new transport calculation of the same junction "
              "and run it"):
        assert w in said, (w, said)


@pytest.mark.parametrize("rung, answers", [
    ("device", False), ("electrode_L", True), ("seed", True)])
def test_a_rung_run_once_answers_another_voltage_only_where_it_holds_no_bias(
        tmp_path, rung, answers):
    """`engines/transport.md` § 2a.10, § 2a.11: each transmission point reads
    its own device point's Hamiltonian, never another's.  A rung that ran
    once ran at 0 V, on frame 0 (`stages.run_folder_at`, the one answer the
    gather and the reuse decision ask): to a point of a rung downstream at
    0.2 V it answers only where what it hands on holds no bias -- the seed,
    the leads -- never a device that ran once, as one does whose treatment
    is switched to self-consistent after it ran, the transmission then
    prepared as a sweep (`job-system.md`, *Changed after it ran*).  Its own
    0 V point it answers to anyone.  THE SILENT FAILURE: every transmission
    voltage taking the device's 0 V Hamiltonian, its record saying each its
    own device SCF."""
    from molbuilder.transport.stages import Point, run_folder_at
    run = tmp_path / "run-0"
    run.mkdir()
    at = run_folder_at((), run, Point(volts=0.2), rung=rung, downstream=True)
    assert (at == run) is answers, at
    assert run_folder_at((), run, Point(volts=0.0), rung=rung,
                         downstream=True) == run
