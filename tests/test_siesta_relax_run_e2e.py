"""A vibration's relaxation, run with the real SIESTA, and what it hands on:
the relaxation record (`model/parse.md` § 5b.1), the two doors that answer
it, and the vibration gate's verdicts on a structure that carries it (§ 2.2,
the record table).

``molbuilder describe --calculation vibration`` -> ``prep task --group 1``
-> ``launch task --stage freq --mode direct``, on the road's CO2 in a 10 Å
box, isolated, listed O O C with its carbon held: the `relax` call of the
kind's one run in phases (`engines/vibration-siesta-run.md`), at the kind's own
tight tolerance, its deck written in the engine's held-first order (`engines/vibration.md` § 5.2)
-- and what the run's order means for every door that shows or writes it
(`model/atom-index.md` § 4).

Every expectation is what the run was given -- the structure written here,
the deck prep wrote -- or the rule of the record applied to the run's own
output; never a number a reader printed.  The relaxation is made with the
engine in this pass, once for every module that reads it
(`support/real_runs.py`; user, 2026-10-06: "when a test need siesta's
output why is it not part of a e2e test?").
"""
from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
import pytest

from support.real_runs import makes_a_real_run
from support.road import CO2, CO2_ENGINE_ELEMENTS, CO2_HELD_FIRST
from molbuilder.structure import FROZEN_LABEL


@pytest.fixture(scope="module")
def relaxed(real_co2_vibration):
    """The calculation, its run in phases run (`support/real_runs.RealRun`)."""
    return real_co2_vibration


def _run(calc) -> Path:
    """The run's `relax` call -- its folder, the handle the run door
    takes (`RealRun.call`)."""
    from molbuilder.siesta.vibration_phases import RELAX
    return calc.call("freq", RELAX)


def _deck(calc) -> Path:
    """The deck the run read (`runs.Run.deck`)."""
    from molbuilder.runs import run_of
    return run_of(_run(calc)).deck


def _out(calc) -> Path:
    """The run's output the Results tab opens (`runs.openable`)."""
    from molbuilder.runs import openable
    return Path(openable(_run(calc))[0])


def _tolerance(calc) -> float:
    """The force tolerance the deck states -- what SIESTA was told, read by
    fdf's own rule (`parse.fdf.read_fdf`), the deck read as the engine reads
    it (`read_deck`)."""
    from molbuilder.parse.fdf import fdf_key, read_deck, read_fdf
    told = read_fdf(read_deck(_deck(calc)))[0][fdf_key("MD.MaxForceTol")]
    return float(told[0])


def _as_its_deck_states(attempt: Path):
    """The structure a run's deck hands its engine, in the engine's order,
    with what the run declared about it (`runs.view_of`: its labels, its
    order record) -- the species and coordinates through the deck's own
    readers (`parse.fdf.deck_atoms`, ``parse_fdf_params(...).coords_ang``)."""
    from molbuilder.parse.fdf import deck_atoms, parse_fdf_params, read_deck
    from molbuilder.runs import run_of, view_of
    ran = run_of(attempt)
    text = read_deck(ran.deck)
    return view_of(ran).structure(deck_atoms(text).labels,
                                  parse_fdf_params(text).coords_ang)


def _final_geometry(calc):
    """THE RECORD'S INDEPENDENT ORACLE: the coordinates the output printed
    last, under ``outcoor: Relaxed atomic coordinates (Ang)``, read off the
    text here rather than through the parser the record is built on
    (`parse.contract.relaxation_of`) -- the geometry the record is about, in
    the engine's order."""
    from molbuilder.structure import Structure
    lines = _out(calc).read_text(errors="replace").splitlines()
    at = max(i for i, ln in enumerate(lines)
             if "outcoor: Relaxed atomic coordinates" in ln)
    pos = []
    for ln in lines[at + 1:]:
        words = ln.split()
        if len(words) < 3:
            break
        pos.append([float(w) for w in words[:3]])
    return Structure(elements=list(CO2_ENGINE_ELEMENTS),
                     positions=np.array(pos))


def _moves(calc) -> int:
    """THE RECORD'S INDEPENDENT ORACLE of its step count: how many geometry
    moves the output began, counted off its text."""
    text = _out(calc).read_text(errors="replace")
    return len(re.findall(r"^\s*Begin \w+ opt\. move", text, re.M))


# --------------------------------------------------------------------- #
#  The record (`model/parse.md` § 5b.1)                                   #
# --------------------------------------------------------------------- #

def test_a_finished_relaxation_answers_its_record(relaxed):
    """THE SILENT FAILURE: a relaxation record that vouches for coordinates
    it is not about -- a fingerprint of another frame, or one that changes
    with the order the atoms are listed in -- or states a tolerance, a step
    count, a held set or a verdict the run did not have; the vibration gate
    (`engines/vibration.md` § 2.2) then answers the ticked box on its word.

    `model/parse.md` § 5b.1: the run's own tolerance; the last reported
    forces over every atom and over the moved one, judged as SIESTA judges
    them; the held set and its atoms' lines; the verdict; and a fingerprint
    of the FINAL geometry, whatever order the atoms are listed in."""
    from molbuilder.parse.contract import relaxation_of
    from molbuilder.structure import Structure
    from molbuilder.projects import address
    from molbuilder.runs import run_of
    rec = relaxation_of(_out(relaxed),
                        source=run_of(_run(relaxed)).record_name(_out(relaxed)))
    assert rec is not None
    assert (rec["engine"], rec["source"]) == ("siesta",
                                              address(_out(relaxed)))
    tol = _tolerance(relaxed)
    assert rec["force_tolerance_ev_ang"] == pytest.approx(tol)
    assert rec["n_steps"] == _moves(relaxed)
    deck = _as_its_deck_states(_run(relaxed))
    lines = deck.geometry_lines()
    assert rec["held_atom_keys"] == [lines[i] for i in deck.label(FROZEN_LABEL)]
    # JUDGED ON THE ATOMS THE RUN MOVED: the held carbon still feels more than
    # the tolerance, and the run is converged all the same.
    assert rec["converged"] is True and rec["file_ending"] == "ended"
    assert rec["max_force_free_ev_ang"] <= tol < rec["max_force_ev_ang"], rec
    final = _final_geometry(relaxed)
    assert rec["geometry_sha256"] == final.geometry_fingerprint()
    swapped = Structure(elements=final.elements[::-1],
                        positions=final.positions[::-1])
    assert swapped.geometry_fingerprint() == rec["geometry_sha256"]


def test_the_run_record_states_the_forces_the_relaxation_judged(
        relaxed, monkeypatch):
    """The run record's verdict states the last step's largest force on the
    moved atoms and -- the held carbon's being the larger -- on the held
    atoms (`model/parse.md` § 5d.6): the two the relaxation record judged
    from that step's per-atom forces (§ 5b.1); and the stress, SIESTA's six
    numbers.  The silent failure: the held atoms' force read and dropped,
    a run whose held atoms carry the larger force showing the moved one's
    alone.  And beside a figure the record words, its words (§ 5d.1a,
    ``<field>_words``): the run's peak memory, in GB, in the one spelling
    of a size (`units.size_words`), the solver's parallel-over-k switch in
    the catalogue's words (`template.choice_words`)."""
    from molbuilder.parse.contract import relaxation_of
    from molbuilder.runs import folder_answer
    from molbuilder.template import catalogue, choice_words, one
    from molbuilder.units import size_words
    _at_the_runs_tree(relaxed, monkeypatch)
    rec = relaxation_of(_out(relaxed), source=_out(relaxed).name)
    assert rec["max_force_ev_ang"] > rec["max_force_free_ev_ang"], (
        "the held carbon carries no larger force: the held part goes "
        "unasked", rec)
    record = folder_answer(_run(relaxed))["record"]
    memory, solver = (record["computation"]["memory"],
                      record["computation"]["solver"])
    assert memory.get("mem_peak_gb_words") == size_words(
        memory["mem_peak_gb"] * 1024 ** 3), memory
    switch = one(catalogue(), "parallel_over_k", engine="siesta")
    assert solver.get("parallel_over_k_words") == choice_words(
        switch, solver["parallel_over_k"]), solver
    verdict = record["verdict"]
    assert verdict["max_force_free_ev_ang"] == pytest.approx(
        rec["max_force_free_ev_ang"]), verdict
    assert verdict["max_force_held_ev_ang"] == pytest.approx(
        rec["max_force_ev_ang"]), verdict
    assert len(verdict["stress_voigt_kbar"]) == 6, verdict


def test_both_doors_answer_one_record_of_the_run(relaxed, web_client,
                                                 monkeypatch):
    """The trajectory load, of the file it opened in the run's folder
    (`runs.openable`), and the load of the run's own structure file a person
    opens there (`<label>.xyz`, read through its run's view): one record,
    and the level of theory its own deck states (`model/parse.md` § 5b,
    § 5b.1: "the two doors answer one record of one file"; the user,
    2026-11-10: the run's record worked out once).  THE SILENT FAILURE: the
    Results tab and the structure preview each reading the record or the
    level of theory of another file, so the pair a person exports carries a
    record the tab never showed."""
    from molbuilder.parse.contract import contract_of
    _at_the_runs_tree(relaxed, monkeypatch)
    run = _run(relaxed)
    client = web_client
    loaded = client.post("/api/watch/load",
                         json={"path": str(run)}).get_json()
    assert loaded["ok"] is True, loaded
    opened = client.post("/api/build/load",
                         json={"path": str(run / "CO2.xyz")}).get_json()
    assert opened["ok"] is True, opened
    record = loaded["structure"]["info"]["relaxation"]
    # THE RECORD NAMES ITS RUN by the file's place in the projects tree, and
    # says so in its own words (`model/parse.md` § 5b.1; the user,
    # 2026-12-09: "the consistency between the continuation etc should be
    # visible"); so does the level of theory, by its deck.
    from molbuilder.projects import address
    assert record["source"] == address(Path(loaded["path"])), record
    assert record["said"].startswith(
        f"Relaxed on SIESTA in {address(run)} to "), record
    calculation = loaded["structure"]["info"]["calculation"]
    assert calculation["source"].startswith(address(run.parent)), calculation
    assert calculation["source"] in calculation["said"], calculation
    assert record["converged"] is True
    said = opened["structure"]["info"]
    assert said["relaxation"] == record
    # THE RECORD VOUCHES FOR THE FILE IT TRAVELS ON (`model/parse.md`
    # § 5b.1, `geometry_sha256`): the run's own `.xyz` is its last frame, so
    # a calculation described from it is checked against its own record.
    from molbuilder.structure import Structure
    assert (Structure.from_dict(opened["structure"]).geometry_fingerprint()
            == record["geometry_sha256"]), record
    assert (said["calculation"] == loaded["structure"]["info"]["calculation"]
            == contract_of(_deck(relaxed),
                           source=address(_deck(relaxed))))


# --------------------------------------------------------------------- #
#  The gate on a structure carrying the record (vibration.md § 2.2)      #
# --------------------------------------------------------------------- #

def _carrying_the_record(relaxed, *, shift_z: float = 0.0):
    """The geometry the relaxation left, in the user order, with what the run
    says about it -- its labels, its box, its record -- through the run
    door's one read (`runs.steps_of`): what the Results tab's export writes
    (`model/atom-index.md` § 4.2, I1); its second oxygen moved by
    ``shift_z``."""
    from molbuilder.runs import run_of, steps_of
    s = steps_of(run_of(_run(relaxed)), _out(relaxed)).last
    pos = np.asarray(s.positions, dtype=float).copy()
    pos[1, 2] += shift_z
    return s.replace(positions=pos)


def _record_findings(struct, cfg):
    """What the gate says on the box's card, beside the statement's own
    finding (the ticked warning, the unticked info of § 5.8)."""
    from molbuilder.validation import validate
    return [i for i in validate(struct, cfg, calculation="vibration", stated=frozenset())
            if i.where == "config.already_relaxed"
            and not i.message.startswith(
                ("Structure is already relaxed is on, so",
                 "Structure is already relaxed is off, so"))]


def test_a_relaxation_cut_short_is_said_as_it_stands(relaxed, tmp_path):
    """`engines/vibration.md` § 2.2: what a page says of a structure's record is
    the record's own verdict and how its run ended.  THE SILENT FAILURE: a
    structure called *relaxed to 0.0400 eV/Å* from a record that says it never
    got there, its output showing no ending -- so a person takes the geometry
    as relaxed.  The input: this relaxation's own output as it stood early in
    the run, a file no run of ours holds."""
    from molbuilder.parse.contract import relaxation_of_output
    from molbuilder.parse.registry import parse
    from molbuilder.validation.sidecar import check_relaxation_record
    out = _out(relaxed)
    text = out.read_text(errors="replace")
    moves = [m.start() for m in re.finditer(r"^\s*Begin \w+ opt\. move", text,
                                            re.M)]
    cut = tmp_path / out.name
    cut.write_text(text[:moves[2]])
    traj = parse(cut)
    rec = relaxation_of_output(cut, traj, source=cut.name, engine="siesta")
    assert rec["converged"] is False and rec.get("run_state") is None, rec
    assert rec["file_ending"] == "running", rec
    struct = [fr for fr in traj.frames if fr.structure is not None][-1].structure
    struct.apply_info_dict({"relaxation": rec})
    said = " ".join(i.message for i in check_relaxation_record(
        struct, calculation="vibration", engine="siesta",
        already_relaxed=False, force_tolerance_ev_ang=None))
    assert "not reaching it; its output shows no ending" in said, said
    assert "relaxed on SIESTA to" not in said, said


def test_a_run_stopped_as_a_step_began_never_finished_that_step(relaxed,
                                                               tmp_path):
    """`engines/optimization-postprocessing.md` § 3 (*a step is what the
    engine finished* -- never one the run stopped inside): SIESTA writes a
    step's coordinates, sets its mesh up, then begins its SCF, so an output
    that ends between the two -- a run killed at its time limit as it set
    its next step up -- holds a step it never finished: the reading's last
    frame is that step, in flight, with no energy, its run still *running*
    as the file says (no ending).  THE SILENT FAILURE (to 2.115.4): the step
    read as finished, with no energy -- one more step than SIESTA finished,
    a row of NaN among them, a force-constant call's stopped movement
    counted with its done ones.  The input: this relaxation's own output,
    cut where a kill as its third step began leaves it."""
    from molbuilder.parse.registry import parse
    out = _out(relaxed)
    text = out.read_text(errors="replace")
    begun = [m.start() for m in re.finditer(r"^\s+iscf\s", text, re.M)][2]
    cut = tmp_path / out.name
    cut.write_text(text[:begun])
    traj = parse(cut)
    assert traj.run_state == "running", traj.run_state
    last = traj.frames[-1]
    assert last.in_progress and last.energy is None, (last.in_progress,
                                                      last.energy)
    assert not any(fr.in_progress for fr in traj.frames[:-1]), [
        fr.in_progress for fr in traj.frames]


def test_a_force_block_still_being_written_states_no_figure(relaxed, tmp_path):
    """`model/parse.md` § 5b.1: a force block the engine has only begun to write
    states nothing: the figures are the last whole block's.  The input: this
    relaxation's own output, cut after the first row of its last block.  THE
    SILENT FAILURE: the largest of the rows written so far read as the step's,
    `converged` on a run whose figure was still above its tolerance."""
    from molbuilder.parse.contract import relaxation_of_output
    from molbuilder.parse.registry import parse
    out = _out(relaxed)
    text = out.read_text(errors="replace")
    block = [m.end() for m in re.finditer(r"^.*Atomic forces \(eV/Ang\):\n", text,
                                          re.M)][-2]
    first_row_ends = text.index("\n", block) + 1
    torn, before = tmp_path / out.name, tmp_path / "before" / out.name
    before.parent.mkdir()
    torn.write_text(text[:first_row_ends])
    before.write_text(text[:text.rindex("\n", 0, block - 1) + 1])
    got = relaxation_of_output(torn, parse(torn), source=torn.name,
                               engine="siesta")
    whole = relaxation_of_output(before, parse(before), source=before.name,
                                 engine="siesta")
    assert got["max_force_free_ev_ang"] == pytest.approx(
        whole["max_force_free_ev_ang"]), (got, whole)
    assert got["max_force_ev_ang"] == pytest.approx(whole["max_force_ev_ang"])


def _ev(x: float) -> str:
    """A force as the gate words it: four decimals down to half a
    milli-eV/Å, an exponent below that (`units.force_words`)."""
    return f"{x:.4f}" if x >= 5e-4 else f"{x:.1e}"


def _cfg(**over):
    """THIS CALCULATION: the road CO2's, at the settings its relaxation ran
    with (`support.real_runs.CO2_SETTINGS`), and ``over``."""
    from molbuilder.config.siesta import SiestaConfig
    from support.real_runs import CO2_SETTINGS
    return SiestaConfig(system_label="co2", psml_lib="pseudopotential",
                        **{**CO2_SETTINGS, **over})


def test_a_matching_record_answers_the_ticked_box_with_its_numbers(relaxed):
    """THE SILENT FAILURE: a ticked box answered without the evidence the
    structure carries, or a record a person edited read as the run's word.

    `engines/vibration.md` § 2.2's record table, rows *ticked -- present,
    for these coordinates* and *any -- edited by hand*: ticked, the record
    for these coordinates, within this calculation's tolerance at the same
    level and held set, is one info line with the engine, the run's
    tolerance and the largest force it left; a record edited by hand says
    whose word its values are, first."""
    s = _carrying_the_record(relaxed)
    rec = s.info["relaxation"]
    tol = _tolerance(relaxed)
    found = _record_findings(s, _cfg(already_relaxed=True,
                                     relax_force_tol=tol))
    assert len(found) == 1 and found[0].severity == "info", found
    from molbuilder.projects import address
    assert (f"relaxed on SIESTA in {address(_run(relaxed))} to {tol:.4f} eV/Å"
            in found[0].message), found[0].message
    assert (f"{_ev(rec['max_force_free_ev_ang'])} eV/Å, within this "
            f"calculation's tolerance of {tol:g}") in found[0].message
    s.set_info("relaxation",
               dict(rec, edited_by_hand="2026-10-03T12:00:00Z"))
    edited = _record_findings(s, _cfg(already_relaxed=True,
                                      relax_force_tol=tol))
    assert [i.severity for i in edited] == ["info", "info"], edited
    assert edited[0].message.startswith(
        "This structure's relaxation record was edited by hand"), edited[0]
    assert edited[1].message == found[0].message


def test_a_record_looser_than_this_calculation_warns_when_ticked(relaxed):
    """THE SILENT FAILURE: a structure relaxed to a looser force than this
    calculation asks accepted as relaxed with nothing said.

    `engines/vibration.md` § 2.2's record table, rows *ticked -- present,
    for these coordinates* (a largest force above this calculation's
    tolerance is a warning) and *unticked -- anything else* (the same facts
    as information): a warning when ticked, information when unticked."""
    s = _carrying_the_record(relaxed)
    left = s.info["relaxation"]["max_force_free_ev_ang"]
    assert left > 0
    tighter = 10 ** np.floor(np.log10(left)) / 2       # below what it left
    found = _record_findings(s, _cfg(already_relaxed=True,
                                     relax_force_tol=tighter))
    assert len(found) == 1 and found[0].severity == "warn", found
    assert f"above this calculation's tolerance of {tighter:g}" \
        in found[0].message
    found2 = _record_findings(s, _cfg(already_relaxed=False,
                                      relax_force_tol=tighter))
    assert len(found2) == 1 and found2[0].severity == "info", found2


def test_a_record_for_another_geometry_does_not_vouch(relaxed):
    """THE SILENT FAILURE: a record vouching for coordinates it is not
    about -- another frame of the run, or an edit since.

    `engines/vibration.md` § 2.2's record table, row *ticked -- present,
    for a different geometry*: the fingerprint differs and the record is
    set aside with a warning."""
    s = _carrying_the_record(relaxed, shift_z=0.01)
    found = _record_findings(s, _cfg(already_relaxed=True))
    assert len(found) == 1 and found[0].severity == "warn", found
    assert "different geometry" in found[0].message
    # IN THE RECORD'S OWN WORDS, its run named, and the statement said as
    # the no-record line says it (`engines/vibration.md` § 2.2).
    from molbuilder.projects import address
    assert (f"relaxed on SIESTA in {address(_run(relaxed))} to "
            in found[0].message), found[0].message
    assert "stands on your word" in found[0].message, found[0].message


def test_a_record_at_another_level_of_theory_warns(relaxed):
    """THE SILENT FAILURE: a structure relaxed at another level of theory --
    another basis, k-point grid or engine -- taken as relaxed here unsaid.

    `engines/vibration.md` § 2.2's record table, row *ticked -- present,
    for these coordinates* (a different engine or level of theory is each
    a warning naming the field); `model/parse.md` § 5b: the recorded
    contract against a form that runs another basis, named field by field
    -- and another engine the same fact at the engine level."""
    from molbuilder.config.pyscf import PySCFConfig
    s = _carrying_the_record(relaxed)
    # THE SETTINGS AS THE STRUCTURE'S OWN RECORD STATES THEM -- what the
    # check compares.
    recorded = s.info["calculation"]["contract"]
    ran = recorded["basis_size"]
    other = "SZ" if ran != "SZ" else "DZP"
    found = [i for i in _record_findings(
        s, _cfg(already_relaxed=True, basis_size=other))
        if i.severity == "warn"]
    assert len(found) == 1, found
    assert f"basis_size: relaxed with {ran}, this run {other}" \
        in found[0].message
    # WHAT THE DIFFERENCE DOES (the user, 2026-12-09: "the impact ...
    # should be explained in more details (or refer to a document right on
    # this topic with all the details and numbers)").
    assert ("The force constants are the curvature at these coordinates"
            in found[0].message), found[0].message
    # THE BASIS'S REACH, PAO.EnergyShift, is a level of theory too.
    reach = recorded.get("pao_energy_shift")
    assert reach is not None, "the deck states no basis reach"
    found = [i for i in _record_findings(
        s, _cfg(already_relaxed=True, pao_energy_shift=2 * reach))
        if i.severity == "warn"]
    assert len(found) == 1, found
    assert (f"pao_energy_shift: relaxed with {reach}, this run {2 * reach}"
            in found[0].message), found[0].message
    # THE K-POINT GRID, as this run's deck will write it (`model/parse.md`
    # § 5b): the silent failure, the 2026-10-10 walk's slab relaxed at one
    # k-point and its vibration read at its own grid unsaid.
    grid = recorded["kgrid"]
    more = [n + 1 for n in grid]
    found = [i for i in _record_findings(
        s, _cfg(already_relaxed=True, kgrid=more)) if i.severity == "warn"]
    assert len(found) == 1, found
    assert f"kgrid: relaxed with {grid}, this run {more}" in found[0].message
    pfound = _record_findings(s, PySCFConfig(job_name="co2",
                                             already_relaxed=True))
    assert any(i.severity == "warn"
               and "relaxed on SIESTA; this is a PySCF calculation"
               in i.message for i in pfound), pfound


def test_a_record_at_another_charge_warns(relaxed):
    """THE SILENT FAILURE: a frequency taken at a geometry relaxed for
    another electronic state, unsaid.

    ES7 (`science/chemistry-correctness.md` § 2a.2: "A difference between
    what a calculation states and what its structure's run recorded is
    warned by the record check"); `engines/vibration.md` § 2.2's record
    table, row *ticked -- present, for these coordinates* (the charge it
    will carry, resolved, is part of the level of theory)."""
    s = _carrying_the_record(relaxed)
    found = [i for i in _record_findings(
        s, _cfg(already_relaxed=True, net_charge=-2)) if i.severity == "warn"]
    assert any("net_charge: relaxed with 0, this run -2" in i.message
               for i in found), found


def test_a_good_record_under_an_unticked_box_offers_the_skip(relaxed):
    """THE SILENT FAILURE: a structure already relaxed to this calculation's
    criterion relaxed again, the person never told the relaxation could be
    skipped.

    `engines/vibration.md` § 2.2's record table, row *unticked -- present,
    for these coordinates, within this calculation's tolerance at the same
    level*: the info line offers the skip -- naming the run that relaxed
    it, by its place in the projects tree, in the record's own words
    (`model/parse.md` § 5b.1)."""
    from molbuilder.projects import address
    s = _carrying_the_record(relaxed)
    found = _record_findings(s, _cfg(already_relaxed=False,
                                     relax_force_tol=_tolerance(relaxed)))
    assert len(found) == 1 and found[0].severity == "info", found
    assert "Structure is already relaxed may be ticked and the relaxation skipped" \
        in found[0].message
    assert (f"This structure was relaxed on SIESTA in {address(_run(relaxed))} "
            f"to " in found[0].message), found[0].message


def test_no_record_under_a_ticked_box_is_accepted_with_a_warning(relaxed):
    """THE SILENT FAILURE: a ticked box with no evidence refused, or
    accepted with only a line of information while nothing vouches for it
    (the user, 2026-12-09: "if no such meta data is detected, there should
    be a warning").

    `engines/vibration.md` § 2.2's record table, row *ticked -- absent*:
    accepted, with a warning that nothing shows the structure was relaxed
    at this level of theory."""
    s = _carrying_the_record(relaxed)
    s.apply_info_dict(None)
    found = _record_findings(s, _cfg(already_relaxed=True))
    assert len(found) == 1 and found[0].severity == "warn", found
    assert ("No relaxation record travels with this structure, so nothing "
            "shows it was relaxed at this calculation's level of theory"
            in found[0].message), found[0].message


# --------------------------------------------------------------------- #
#  The order the run's atoms are in (`model/atom-index.md` § 4)         #
# --------------------------------------------------------------------- #
#
# The run's deck is written in the engine's held-first order: the held
# carbon, then the oxygens as listed (`engines/vibration.md` § 5.2).  Every
# door that shows, writes or builds from the run is asked of it -- the silent
# failure: a run in its engine's order shown, saved or converted as if it
# were in the user order, the carbon taken for the first oxygen, with nothing to say
# so.

#: The viewer's mark of a structure in this order (`web/molview.md` § 6.2).
_SAID = "in the engine's order (held atoms first)"

#: The notices a row reads, of all a route says (`model/atom-index.md`
#: § 4.2, I8, I9).
_ORDER_NOTICES = ("structure.restored", "structure.order_unstated")


def _says_restored(got, row) -> None:
    """A door that put the structure back in the user order says so (`model/atom-index.md`
    § 4.2, I8): the file, and the order it was in, in its words."""
    assert got.named in got.text and "held atoms first" in got.text, (
        got.text)


def _says_engine_order(got, row) -> None:
    """A bare reader, or a refused bare `xv2xyz`, says the file is in its
    engine's order (`model/parse.md` § 5.3), in the viewer's words; the
    refusal names its way out."""
    assert got.named in got.text and _SAID in got.text, got.text
    if not got.ok:
        assert "--from-run" in got.text, got.text


def _says_cite_the_run(got, row) -> None:
    """SIESTA's own structure file is not a pair: it has no .molstruct.json,
    and the run is what is cited (`engines/transport.md` § 3.1)."""
    assert ".molstruct.json" in got.text and "cite that run" in got.text, (
        got.text)


_SAYS = {"restored": _says_restored, "engine order": _says_engine_order,
         "cite the run": _says_cite_the_run}


def _in_the_engines_order(struct) -> None:
    """The run as the engine holds it: C O O, the carbon held first, its
    order record on it."""
    assert (struct.elements, struct.label(FROZEN_LABEL)) == (CO2_ENGINE_ELEMENTS,
                                                      [0]), struct
    assert struct.atom_order.to_dict() == CO2_HELD_FIRST


def _in_the_user_order(struct) -> None:
    """The road's CO2 as it was written: O O C, the carbon held, no order
    record -- and each atom in its own place, the first oxygen above the
    carbon and the second below it, as `support.road.CO2` put them."""
    assert (struct.elements, struct.label(FROZEN_LABEL), struct.atom_order) == (
        CO2["elements"], CO2["regions"]["frozen_atoms"], None), struct
    z = np.asarray(struct.positions, dtype=float)[:, 2]
    assert z[0] > z[2] > z[1], z


_STRUCTURES = {"engine": _in_the_engines_order, "user": _in_the_user_order}

#: Each row: the door (:func:`_ask`) asked of the run and what the door is
#: given (``file``, a file of the run a person names; ``from_run``;
#: ``restore``, an editor's open),
#: and what it answers -- ``ok``, and where stated: ``says``, the contract's
#: check of what it said (:data:`_SAYS`); ``notices``, the route's notices
#: of :data:`_ORDER_NOTICES`, by name and level; ``structure``, the order it
#: answered or wrote (:data:`_STRUCTURES`); ``marked``, the viewer's mark;
#: ``wrote``, whether a file was written.
_ROWS = [
    dict(name="the deck is written in the engine's order and states it; "
              "the run door reads it", door="deck", ok=True,
         structure="engine"),
    dict(name="the Results tab's load answers the run in the engine's "
              "order, its labels and order record on it, and the viewer "
              "marks it", door="watch_load", ok=True,
         notices=[], structure="engine", marked=True),
    dict(name="SIESTA's own CO2.xyz opens through its run's view, in the "
              "engine's order, marked", door="build_load",
         file="CO2.xyz", ok=True, notices=[], structure="engine",
         marked=True),
    dict(name="...and in the user order when an editor opens it, saying so",
         door="build_load", file="CO2.xyz", restore=True,
         ok=True, notices=[("structure.restored", "info")], says="restored",
         structure="user", marked=False),
    dict(name="a bare xv2xyz of the run's .XV is refused, naming "
              "--from-run", door="xv2xyz", file="CO2.XV",
         ok=False, says="engine order", wrote=False),
    dict(name="xv2xyz --from-run writes the pair in the user order, and says so",
         door="xv2xyz", file="CO2.XV", from_run=True,
         ok=True, says="restored", structure="user", wrote=True,
         names_its_run=True),
    dict(name="a bare file reader reads the run's output as the engine wrote "
              "it, and says so", door="watch_parse",
         ok=True, says="engine order"),
    dict(name="SIESTA's own CO2.xyz is not a pair a transport calculation "
              "cites: refused by name -- cite the run",
         door="cite", file="CO2.xyz", ok=False, says="cite the run"),
]


@dataclass
class _Answer:
    """What a door answered, in one shape: the name of the file it was given,
    whether it went through, what it said (its output or error, its notices'
    sentences), its notices by name and level, the structure it answered or
    wrote, the viewer's mark of it, and whether it wrote a file."""
    named: str
    ok: bool
    text: str = ""
    notices: Tuple[Tuple[str, str], ...] = ()
    structure: Any = None
    mark: Optional[str] = None
    wrote: Optional[bool] = None


def _at_the_runs_tree(calc, monkeypatch) -> None:
    """The one door pointed at the run's projects tree -- the tree every
    route and command of the test reads (`conftest.point_the_one_door_at`)."""
    from conftest import point_the_one_door_at
    point_the_one_door_at(calc.tree.parent, monkeypatch.setenv)


def _ask(row, calc, client, tmp_path, monkeypatch) -> _Answer:
    """THE ONE RUNNER: the row's door asked of ``calc``, as a person asks it
    -- the run door, the CLI, a route, the citation."""
    from molbuilder.structure import Structure
    from molbuilder.workingcopy_structure import StructureCodec
    from support.road import molbuilder
    run, door = _run(calc), row["door"]
    named = (run / row["file"] if "file" in row
             else _out(calc) if door == "watch_parse" else run)
    out = tmp_path / "co2.xyz"
    answered = functools.partial(_Answer, named.name)
    if door == "deck":
        return answered(ok=True, structure=_as_its_deck_states(run))
    if door == "cite":
        from molbuilder.transport.compose import ComposeError, compose_junction
        try:
            compose_junction(str(named.relative_to(calc.tree)),
                             tree_root=calc.tree, engine="siesta")
        except ComposeError as exc:
            return answered(ok=False, text=str(exc))
        return answered(ok=True)
    _at_the_runs_tree(calc, monkeypatch)
    if door in ("xv2xyz", "watch_parse"):
        words = {"xv2xyz": ["xv2xyz", named, out]
                 + (["--from-run"] if row.get("from_run") else []),
                 "watch_parse": ["watch", "parse", named,
                                 "--frames-only"]}[door]
        said = molbuilder(*words)
        assert said.exception is None or isinstance(
            said.exception, SystemExit), said.exception
        wrote = out.exists()
        return answered(
            ok=said.exit_code == 0,
            text=said.stderr if door == "watch_parse" else said.output,
            structure=StructureCodec().load(out) if wrote else None,
            wrote=wrote)
    answer = (client.post("/api/watch/load", json={"path": str(run)})
              if door == "watch_load" else
              client.post("/api/build/load", json={
                  "path": str(named),
                  **({"restore": True} if row.get("restore") else {})})
              ).get_json()
    if not answer.get("ok"):
        return answered(ok=False, text=answer.get("error", ""))
    said = [n for n in answer.get("notices", [])
            if n["where"] in _ORDER_NOTICES]
    env = answer["structure"]
    # THE VIEWER'S MARK: the build load's answer says it; the Results tab
    # installs its frame 0 through the same door, which says it then.
    mark = (answer if door == "build_load" else client.post(
        "/api/build/load", json={"structure": env}).get_json()
            )["atom_order_said"]
    return answered(ok=True, text="  ".join(n["message"] for n in said),
                    notices=tuple((n["where"], n["severity"]) for n in said),
                    structure=Structure.from_dict(env), mark=mark)


@pytest.mark.parametrize("row", _ROWS, ids=[r["name"] for r in _ROWS])
def test_every_door_asked_of_the_run_says_its_order(
        row, relaxed, web_client, tmp_path, monkeypatch):
    """THE SILENT FAILURE: a run in its engine's order shown, saved or
    converted as if it were in the user order -- the carbon taken for the
    first oxygen -- with nothing to say so.

    `model/atom-index.md` § 4 (I1, I5, I8; the refusals), `model/parse.md`
    § 5.3, `engines/transport.md` § 3.1: every door that shows, writes or
    builds from the run (:data:`_ROWS`) answers in the order it states,
    puts the run back in the user order and says so, or refuses naming its
    way out."""
    got = _ask(row, relaxed, web_client, tmp_path, monkeypatch)
    assert got.ok is row["ok"], (row["name"], got)
    if "says" in row:
        _SAYS[row["says"]](got, row)
    if "notices" in row:
        assert list(got.notices) == row["notices"], got
    if "structure" in row:
        _STRUCTURES[row["structure"]](got.structure)
    if "marked" in row:
        assert got.mark == (_SAID if row["marked"] else None), got.mark
    if "wrote" in row:
        assert got.wrote is row["wrote"], got
    if row.get("names_its_run"):
        # ITS RECORD NAMES THE RUN by the output's place in the projects
        # tree, on the command line too (`model/parse.md` § 5b.1).
        from molbuilder.projects import address
        rec = (got.structure.info or {}).get("relaxation") or {}
        assert rec.get("source") == address(_out(relaxed)), rec


@makes_a_real_run("module", "molbuilder-siesta")
def labelled(tmp_path_factory):
    """THE ROAD'S H2 WITH ONE HYDROGEN LABELLED `H1` (`model/chemistry.md`
    § 3), relaxed one step on :data:`support.real_runs.QUICK`'s settings:
    its pseudopotential the person's file under the label's name, `H1.psml`
    -- the checked-in H's, a comment of the person's added at its end, so
    its bytes are its own -- in the tree's library beside `H.psml`;
    `coarse` prepared and launched, waited on."""
    from support.real_runs import QUICK, RealRun, on_the_road, prepped, taken
    from support.road import (H2, described, library_of, set_by_the_person,
                              structure_saved)
    with on_the_road(tmp_path_factory, "labelled") as tree:
        lib = library_of(tree)
        (lib / "H1.psml").write_bytes(
            (lib / "H.psml").read_bytes()
            + b"\n<!-- H1: the person's own copy -->\n")
        bundle = described(
            tree, "P/optimization/H2lab",
            structure=structure_saved(tree, {**H2, "elements": ["H1", "H"]}),
            name="H2lab", calculation="optimization",
            stage_strategy="publishable",
            execution={"mpi_np": 1, "omp_threads": 1})
        set_by_the_person(bundle, {k: QUICK[k] for k in (
            "mesh_cutoff", "basis_size", "pao_energy_shift", "max_scf_iter",
            "relax_steps")})
        run = RealRun(tree=tree, bundle=bundle)
        prepped(run, "prep coarse", 1)
        taken(run, "launch coarse", "launch", "task", "--stage", "coarse",
              "--mode", "direct", "--foreground", "--yes")
    return run


def test_a_labelled_species_runs_on_the_file_its_label_names(labelled):
    """`engines/siesta.md` § 1, `science/pseudopotentials.md`: SIESTA opens,
    for each species label, the file `<label>.psml`, and prep copies that
    file by that name -- a hydrogen labelled `H1` is a species of its own in
    the deck's table, beside `H`, and SIESTA reads `H1.psml` for it.

    THE SILENT FAILURE: the labelled atom given the plain element's file, or
    the label dropped from the deck -- a run on another pseudopotential that
    finishes as if nothing were wrong."""
    from molbuilder.parse.fdf import fdf_key, read_deck, read_fdf
    from molbuilder.runs import record_of, run_of
    from support.real_runs import stage_status
    run = run_of(labelled.attempt("coarse"))
    _scalars, blocks = read_fdf(read_deck(run.deck))
    table = blocks[fdf_key("ChemicalSpeciesLabel")]
    assert {(z, label) for _i, z, label in table} == {
        ("1", "H1"), ("1", "H")}, table
    assert (run.deck.parent / "H1.psml").is_file()
    # WHAT SIESTA READ FOR EACH SPECIES, as the run's record states it
    # (`model/parse.md` § 5d: the setup's pseudopotentials) -- each file
    # by its bytes: the person's `H1.psml` for H1, never H's.
    from molbuilder.persist import sha256_of
    from support.road import library_of
    read = {p["species"]: (p["file"], p.get("sha256"))
            for p in record_of(run)["setup"]["pseudopotentials"]}
    lib = library_of(labelled.tree)
    assert read == {
        "H1": ("H1.psml", sha256_of(lib / "H1.psml")),
        "H": ("H.psml", sha256_of(lib / "H.psml"))}, read
    assert stage_status(labelled.bundle, "coarse").state in (
        "finished", "done"), stage_status(labelled.bundle, "coarse")


@makes_a_real_run("module", "molbuilder-siesta")
def charged_in_a_long_box(tmp_path_factory):
    """THE ROAD'S WATER AS ITS CATION, +1, IN A BOX 10 × 10 × 12 Å -- not
    cubic, so SIESTA applies no image-charge term of its own (its
    `madelung.f`: a molecule in a simple, face- or body-centred cubic cell
    alone) -- relaxed one step on :data:`support.real_runs.QUICK`'s
    settings: `coarse` prepared and launched, waited on; then the
    correction script prep wrote beside the deck (`engines/siesta.md` § 4),
    run in the run's folder as a person runs it after the run -- what it
    answered kept under ``"the correction"``."""
    import subprocess
    import sys
    from molbuilder.runfiles import MAKOV_PAYNE_SCRIPT
    from support.real_runs import QUICK, RealRun, on_the_road, prepped, taken
    from support.road import (WATER, described, set_by_the_person,
                              structure_saved)
    with on_the_road(tmp_path_factory, "charged") as tree:
        bundle = described(
            tree, "P/optimization/W",
            structure=structure_saved(tree, {**WATER,
                                             "cell": [10.0, 10.0, 12.0]}),
            name="W", calculation="optimization",
            stage_strategy="publishable",
            execution={"mpi_np": 1, "omp_threads": 1})
        set_by_the_person(bundle, {"net_charge": 1, **{k: QUICK[k] for k in (
            "mesh_cutoff", "basis_size", "pao_energy_shift", "max_scf_iter",
            "relax_steps")}})
        run = RealRun(tree=tree, bundle=bundle)
        prepped(run, "prep coarse", 1)
        taken(run, "launch coarse", "launch", "task", "--stage", "coarse",
              "--mode", "direct", "--foreground", "--yes")
    run.said["the correction"] = subprocess.run(
        [sys.executable, MAKOV_PAYNE_SCRIPT], cwd=run.attempt("coarse"),
        capture_output=True, text=True, timeout=120)
    return run


def test_the_charge_correction_adds_the_image_term_siesta_did_not(
        charged_in_a_long_box):
    """`engines/siesta.md` § 4: a charged molecule's image energy falls as
    1/L, "q²α/2L ... (α = 2.837, Makov–Payne)"; the script prep writes
    beside the deck "adds only what SIESTA did not", the cubic constant at
    L = V^(1/3) for a box that is not cubic.  Here SIESTA added none, so
    the script adds that term -- computed here from the contract's numbers
    and the box's own volume -- to the run's raw energy, and says so.

    THE SILENT FAILURE (found 2026-11-15): the script raising on a name a
    release had removed, on exactly this branch -- a person handed a
    traceback where the corrected energy belongs, for every charged
    molecule in a box that is not cubic."""
    import re
    said = charged_in_a_long_box.said["the correction"]
    assert said.returncode == 0, said.stderr
    assert "SIESTA did not apply it" in said.stdout, said.stdout

    def number(label):
        m = re.search(re.escape(label) + r"\s*=\s*(-?[0-9.]+)", said.stdout)
        assert m, (label, said.stdout)
        return float(m.group(1))
    raw = number("E_total (raw, eV)")
    added = number("DeltaE_MP (correction, eV)")
    corrected = number("E_total (corrected, eV)")
    bohr_angstrom, hartree_ev = 0.529177210903, 27.211386245988   # CODATA
    length_bohr = (10.0 * 10.0 * 12.0) ** (1.0 / 3.0) / bohr_angstrom
    assert added == pytest.approx(2.837 * 1 ** 2 / (2 * length_bohr)
                                  * hartree_ev, rel=1e-3), said.stdout
    assert corrected == pytest.approx(raw + added, abs=2e-6), said.stdout
