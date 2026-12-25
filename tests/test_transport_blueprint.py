"""Transport-calculation blueprint tests.

Pins the contract of the schema endpoint + the page template + the
static JS module the page depends on.  The page is the COMPOSITE's
describe surface (cite -> bias -> send).
"""
from __future__ import annotations

import pytest

from molbuilder.transport.stages import TRANSPORT_STAGES


class TestTransportSchemaEndpoint:

    @pytest.mark.parametrize("query, refused", [
        ("", "engine must name the engine"),
        ("?engine=orca", "'orca' is no engine molbuilder knows"),
        ("?engine=pyscf", "no PySCF transport backend is built yet"),
        ("?engine=siesta", None),
    ])
    def test_the_engine_is_named_never_defaulted(self, web_client, query, refused):
        """`engines/transport-tab.md` § 9: the schema answers per engine; an
        engine that runs no transport -- unknown, or known with no backend --
        is a clean refusal saying why, and no engine is never a defaulted
        answer."""
        r = web_client.get("/api/transport/schema" + query)
        body = r.get_json()
        if refused:
            assert r.status_code == 400 and refused in body["error"], body
        else:
            assert r.status_code == 200 and body["ok"] is True, body
            assert body["engine"] == "siesta" and "schema" in body

    def test_a_rungs_tab_offers_its_own_items_and_what_any_rung_may_set(self, web_client):
        """`engines/transport-tab.md` § 4: the per-rung form is a tab per
        rung.  `?surface=rung&rung=<name>` answers that tab -- the items
        whose `stages` names the rung, plus the items declaring no rung --
        and never another rung's; every field carries its `stages` so the
        tab can fold the cards that hold none of the rung's own.  The
        un-narrowed answer carries the rung list the strip is built from:
        name, one-based ladder index, one-line note."""
        from molbuilder.transport.stages import TRANSPORT_STAGES, rung_notes
        body = web_client.get("/api/transport/schema?engine=siesta&surface=rung").get_json()
        assert [r["name"] for r in body["rungs"]] == list(TRANSPORT_STAGES)
        assert [r["index"] for r in body["rungs"]] == [1, 2, 3, 4, 5]
        notes = rung_notes()
        assert all(r["note"] == notes[r["name"]] and r["note"]
                   for r in body["rungs"])
        seed = web_client.get("/api/transport/schema?engine=siesta&surface=rung&rung=seed").get_json()
        assert seed["ok"] and seed["rung"] == "seed"
        fields = [f for s in seed["schema"]["sections"] for f in s["fields"]]
        assert fields and all("stages" in f for f in fields)
        assert all(not f["stages"] or "seed" in f["stages"] for f in fields), (
            [f["name"] for f in fields if f["stages"] and "seed" not in f["stages"]])
        names = {f["name"] for f in fields}
        assert "transmission_n_points" not in names and "dm_tolerance" in names
        tr = web_client.get("/api/transport/schema?engine=siesta&surface=rung&rung=transmission").get_json()
        tr_fields = [f for s in tr["schema"]["sections"] for f in s["fields"]]
        tr_names = {f["name"] for f in tr_fields}
        # tbtrans runs no SCF (`transport.md` § 6.1b): its tab offers none
        # of the SCF settings.  (Its temperature is the shared value, on
        # the shared panel -- never a rung's control.)
        assert {"transmission_n_points", "tbt_k_grid"} <= tr_names
        assert "dm_tolerance" not in tr_names and "electrode_kz" not in tr_names
        # ONE ID PER CONTROL ON THE PAGE (`engines/transport-tab.md` § 4): the five
        # tabs' copies of one item never share an id.
        # EACH RUNG'S TAB SAYS WHOSE ITS VALUES ARE (`form-schema.md` § 1.3,
        # `engines/transport-tab.md` § 4; user, 2026-10-09: "so the user is not
        # confused by the repetition"): the schema names the rung, which the
        # renderer puts on every card, and one sentence says the values are
        # the rung's own; the cards are the kind's, in their one order
        # (`template.cards`) -- a transport calculation lists no results, so
        # its cards are the groups'.
        from molbuilder.template import GROUPS
        ids = {}
        for rung in TRANSPORT_STAGES:
            got = web_client.get(f"/api/transport/schema?engine=siesta&surface=rung&rung={rung}").get_json()
            ids[rung] = {f["id"] for s in got["schema"]["sections"] for f in s["fields"]}
            assert got["schema"]["card_prefix"] == rung
            assert got["schema"]["stage_words"].startswith(rung + "'s own values")
            assert tuple(c["card"] for c in got["schema"]["cards"]) == GROUPS
        for a in TRANSPORT_STAGES:
            for b in TRANSPORT_STAGES:
                if a < b:
                    assert ids[a].isdisjoint(ids[b]), (a, b, ids[a] & ids[b])
        r = web_client.get("/api/transport/schema?engine=siesta&surface=rung&rung=lead")
        assert r.status_code == 400 and "rung must name" in r.get_json()["error"]

    @pytest.mark.parametrize("rung", (None, *TRANSPORT_STAGES))
    def test_a_rung_tab_offers_what_its_rung_may_set_and_echoes_what_it_fixes(
            self, web_client, rung):
        """`engines/transport-tab.md` § 3: the per-rung form edits a rung's
        override bag and never offers a value that binds every rung -- the
        catalogue's `shared` marker (§ 7, decided 2026-09-24), nor a
        role-fixed one, nor the machine's.  Offering one is a control the
        describe door refuses by name (the trap of 2026-08-29 and the
        revert of 2026-09-23).  A role-fixed one is SHOWN, read-only at the
        rung's answer (`locked`, K7: § 6.6 obligation 3) -- never a
        control: each rung's tab echoes every answer its rung gives, the
        whole calculation's form those every rung gives alike."""
        from molbuilder.template import (catalogue, fixed_on_every_rung,
                                         role_answers, select)
        cat = catalogue()
        shared = {it.name for it in select(cat, engine="siesta", shared=True)
                  if "transport" in it.shared}
        role = {it.name for it in select(cat, engine="siesta", role=True)
                if "transport" in it.role}
        machine = {it.name for it in select(cat, engine="siesta",
                                             allocation=True)}
        answers = (fixed_on_every_rung("siesta", "transport") if rung is None
                   else role_answers("siesta", "transport", rung))
        for lane in ("", "&surface=rung"):
            asked = lane + (f"&rung={rung}" if rung else "")
            body = web_client.get(f"/api/transport/schema?engine=siesta{asked}"
                                  ).get_json()
            assert body["ok"] is True and body["surface"] == "rung"
            fields = [f for s in body["schema"]["sections"]
                      for f in s["fields"]]
            offered = {f["name"] for f in fields if "locked" not in f}
            echoed = {f["name"] for f in fields if "locked" in f}
            assert offered, "the per-rung form offers nothing"
            assert not (offered & shared), sorted(offered & shared)
            assert not (offered & role), sorted(offered & role)
            assert not (offered & machine), sorted(offered & machine)
            assert echoed <= role, sorted(echoed - role)
            assert echoed == set(answers), (rung, sorted(echoed),
                                            sorted(answers))

    def test_the_shared_surface_offers_every_shared_value_outside_setup(self, web_client):
        """The other surface: every item the catalogue marks `shared` for
        transport, except the `setup` group -- the identity the description
        derives and the pseudopotential directory the citation supplies
        (`engines/transport-tab.md` § 3)."""
        from molbuilder.template import catalogue, select
        cat = catalogue()
        expected = {it.name for it in select(cat, engine="siesta", shared=True)
                    if "transport" in it.shared and it.group != "setup"}
        body = web_client.get("/api/transport/schema?engine=siesta&surface=shared").get_json()
        assert body["ok"] is True and body["surface"] == "shared"
        offered = {f["name"] for s in body["schema"]["sections"]
                   for f in s["fields"]}
        assert offered == expected, (sorted(offered ^ expected))
        assert body["source"] == {"kind": "none", "name": ""}

    def test_an_unknown_surface_is_refused(self, web_client):
        r = web_client.get("/api/transport/schema?engine=siesta&surface=lane")
        assert r.status_code == 400


    def test_schema_carries_field_metadata_for_render(self, web_client):
        """Every field must carry the metadata form-schema.js needs
        to render (kind + label).  A bare ``{name: ...}`` blob
        would crash renderForm at runtime."""
        body = web_client.get("/api/transport/schema?engine=siesta").get_json()
        missing = []
        for s in body["schema"]["sections"]:
            for f in s.get("fields", []):
                if not f.get("kind"):
                    missing.append((s["name"], f.get("name", "?")))
                if not f.get("label"):
                    missing.append((s["name"], f.get("name", "?")))
        assert not missing, (
            f"fields missing render metadata: {missing}"
        )


def test_a_tab_for_an_engine_that_runs_no_transport_is_disabled_and_says_why(web_client):
    """ONE TAB PER ENGINE (`engines/transport-tab.md` § 9): an engine that runs
    no transport is drawn DISABLED, its title saying why, in the contract's
    words."""
    from molbuilder.kind_table import kind
    r = web_client.get("/transport-calculation")
    assert r.status_code == 200
    pyscf = r.data.decode().split('data-tab="pyscf"')[1].split(">")[0]
    assert "disabled" in pyscf and kind("transport").why_not_on("pyscf") in pyscf
    assert "no PySCF transport backend is built yet" in pyscf


def test_a_rung_tab_offers_no_run_setting(web_client):
    """A run setting is the rung's run card's, never a rung override
    (`stages.md` § 6.8d, plan § 5w K5): the rung tabs offered the solver,
    `block_size` and `parallel_over_k` -- each then refused at the save
    with *"put it on the run card"* (the K5 review's A2, 2026-09-30)."""
    from molbuilder.template import run_settings
    body = web_client.get("/api/transport/schema?engine=siesta&surface=rung").get_json()
    names = {f["name"] for s in body["schema"]["sections"]
             for f in s["fields"]}
    assert names, "the rung surface offered nothing"
    assert "diag_algorithm" in run_settings("siesta")
    assert not (names & run_settings("siesta")), sorted(
        names & run_settings("siesta"))


#: (the body the describe door is sent, the refusal it answers): the engine
#: is the page's to name, refused in the kind table's one sentence when it
#: runs no transport (`engines/transport-tab.md` § 9) -- the schema door's
#: rule, asked through the same helper; and, through the kind's one
#: describe (`transport.describe`), what it starts from, refused before
#: anything is read further: no citation, a citation naming nothing, a
#: finished calculation that is not there (§ 3.1, `engines/transport-reuse.md` § 3) -- the plan
#: alone, so no folder is needed to ask it.
_BODY = {"junction": "P/optimization/R/01_relax/run-0", "bias": [0.0],
         "stages": {}, "shared": {}}
DESCRIBE_REFUSALS = [
    pytest.param({**_BODY}, "engine must name the engine",
                 id="no-engine"),
    pytest.param({**_BODY, "engine": "pyscf"},
                 "no PySCF transport backend is built yet",
                 id="an-engine-that-runs-no-transport"),
    pytest.param({**_BODY, "engine": "siesta", "plan": True, "junction": ""},
                 "no junction citation", id="no-citation"),
    pytest.param({**_BODY, "engine": "siesta", "plan": True},
                 "names nothing under the projects tree",
                 id="a-citation-naming-nothing"),
    pytest.param({**_BODY, "engine": "siesta", "plan": True,
                  "reuses": "P/transport/Gone"},
                 "P/transport/Gone", id="a-finished-calculation-not-there"),
]


@pytest.mark.parametrize("body, refused", DESCRIBE_REFUSALS)
def test_the_describe_door_refuses_what_it_cannot_describe(
        web_client, isolated_projects_root, body, refused):
    """400, nothing written.  THE SILENT FAILURE: a door that took the
    engine as given would describe a calculation on an engine no transport
    backend runs, refused first by prep; one that took a citation or a
    finished calculation unread would write a description prep cannot
    compose."""
    r = web_client.post("/api/transport/describe", json=body)
    got = r.get_json()
    assert r.status_code == 400 and refused in got["error"], got
    assert not any(isolated_projects_root.iterdir())
