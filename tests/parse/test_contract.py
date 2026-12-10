"""``parse.contract.contract_of`` — the recorded-contract extractor.

`model/parse.md` § 5b: the run's own deck, handed by its caller, defines the
answer; a deck that states nothing, or none, is `None`, never a guess.  The deck
is one `jobset prep` wrote."""
from __future__ import annotations

from molbuilder.parse.contract import contract_of


def _prepared_deck(tmp_path, monkeypatch, **template):
    """The deck prep wrote for the road's H2, ``template``'s values the
    person's."""
    from support.road import (described, jobset, road_tree, set_by_the_person,
                              stage_file)
    bundle = described(road_tree(tmp_path, monkeypatch), stage_strategy="")
    if template:
        set_by_the_person(bundle, template)
    r = jobset("prep", "task", "--group", "1", "--bundle", bundle,
               "--target", "this")
    assert r.exit_code == 0, r.output
    return stage_file(bundle, "coarse", ".fdf")


def test_one_siesta_deck_answers_the_contract(tmp_path, monkeypatch):
    """And the record names the deck as its caller names it -- the run door
    by its place in the projects tree -- and says so in its own words
    (`model/parse.md` § 5b), the words MolView's Metadata page shows."""
    from molbuilder.projects import address
    deck = _prepared_deck(tmp_path, monkeypatch, basis_size="SZ",
                          mesh_cutoff=250.0, xc_authors="PBEsol",
                          kgrid=(4, 4, 2), electronic_temperature=200.0)
    out = contract_of(deck, source=address(deck))
    assert out["engine"] == "siesta"
    assert out["source"] == address(deck)
    assert out["said"] == (f"The level of theory SIESTA ran with, as "
                           f"{address(deck)} states it."), out["said"]
    assert len(out["source_sha256"]) == 64
    c = out["contract"]
    assert c["basis_size"] == "SZ"
    assert c["mesh_cutoff"] == 250.0
    assert c["xc_authors"] == "PBEsol"
    assert c["kgrid"] == [4, 4, 2]
    assert c["electronic_temperature"] == 200.0


def test_no_deck_or_one_stating_nothing_is_none(tmp_path):
    """The one example of *nothing to read*: no answer, never a guess."""
    assert contract_of(None, source="x") is None
    assert contract_of(tmp_path / "absent.fdf", source="x") is None
    (tmp_path / "empty.fdf").write_text("SystemLabel x\n")
    assert contract_of(tmp_path / "empty.fdf", source="x") is None


def test_a_deck_prep_writes_answers_everything_a_citation_takes(
        tmp_path, monkeypatch):
    """`model/parse.md` § 5b: the record carries every setting the
    catalogue's `citation` tag names, and the electronic state
    (`contract.recorded_keys`), read back from a deck prep writes.  A name
    the reader does not give is the citation silently short: the setting
    takes its default, and every run still finishes.

    And every key the recorded block carries is the calculation's own name for
    that setting (`model/parse.md` § 5b; user, 2026-10-02: "i'd rather unify
    the names, rather than having a drift from contract") -- so each reader
    takes it as it stands, and a key the calculation does not have is drift
    at the source: the citation fill and the relaxation check would carry a
    name nothing reads."""
    import dataclasses

    from molbuilder.config.siesta import SiestaConfig
    from molbuilder import template as T
    answered = set(contract_of(_prepared_deck(tmp_path, monkeypatch),
                               source="deck")["contract"])
    cited = {it.name for it in T.select(T.catalogue(), citation="transport")}
    state = {"net_charge", "spin_treatment", "unpaired_electrons"}
    assert (cited | state) - answered == set()
    stray = answered - {f.name for f in dataclasses.fields(SiestaConfig)}
    assert not stray, (
        f"contract_of records {sorted(stray)}, which are not the settings' "
        f"own names")


def test_the_scf_settings_are_no_level_of_theory():
    """`model/parse.md` § 5b: the recorded contract carries how the run's
    SCF converged, but "the SCF settings are not a level of theory and are
    not compared" -- the level a vibration is about to run (what the record
    is compared against) holds none of them.  THE SILENT FAILURE: a
    vibration at another mixing weight than its relaxation's warned of a
    different level of theory."""
    from molbuilder.config.siesta import SiestaConfig
    from molbuilder.parse.contract import SCF_RECORD_KEYS, contract_fields_of
    level = contract_fields_of(SiestaConfig(mixing_weight=0.1),
                               kind="vibration")
    assert level, "the level of theory names no setting -- nothing checked"
    assert not set(level) & set(SCF_RECORD_KEYS), sorted(level)

