"""The Spectrum tab's form, in the browser, driven the way a person drives it:
the page on a live server, a structure picked in the sidebar and loaded, the
form's own controls changed.
"""
from __future__ import annotations

import pytest


pytestmark = [pytest.mark.e2e]

#: the explicit list, then the window's two bounds -- the catalogue's items
#: under the PySCF form's own prefix (`blueprints/_shared._item_to_field`)
_FIELDS = ("py-es-explicit-indices", "py-freq-min-cm1", "py-freq-max-cm1")


def test_the_selection_locks_what_it_would_ignore(page, app_at):
    """The Spectrum tab's PySCF form locks what the orbital check's selection
    would ignore (`web/spectra.md` § 9a.1; user, 2026-09-28): the explicit
    list is live under `explicit` alone, and the frequency window under
    `all` alone -- `skip` selects nothing and `explicit` names its modes, so
    the window enters neither.

    First the page as it loads, before any change: nothing chosen -- a new
    calculation's form holds what the person gives it, and a blank is not
    chosen (`web/form-schema.md` § 1.1) -- and the kind's `skip`, which
    then applies, locks all three.

    MUTATIONS THIS MUST FAIL AGAINST: the window left out of the lock map
    (it stays editable under `skip` and `explicit`, where it enters
    nothing); the lock applied on a change only, never at load."""
    page.goto(f"{app_at}/spectrum-calculation")
    page.wait_for_selector("#py-es-mode-selection", timeout=20000)
    at_load = page.evaluate(
        "(ids) => [document.getElementById('py-es-mode-selection').value]"
        ".concat(ids.map(i => !document.getElementById(i).disabled))",
        list(_FIELDS))
    assert at_load == ["", False, False, False], at_load
    live = {}
    for choice in ("skip", "all", "explicit"):
        page.select_option("#py-es-mode-selection", value=choice)
        live[choice] = page.evaluate(
            "(ids) => ids.map(i => !document.getElementById(i).disabled)",
            list(_FIELDS))
    assert live == {"skip":     [False, False, False],
                    "all":      [False, True, True],
                    "explicit": [True, False, False]}, live


def _water_picked(page, base, folder):
    """Water, a structure of the person's -- stating no box, as one a
    person brings -- saved through the codec in ``folder`` of a projects
    tree of the test's own, picked in the Spectrum tab's sidebar by its rows
    -- its Load button awake (`support.sidebar.picked`)."""
    import numpy as np
    from molbuilder.structure import Structure
    from molbuilder.workingcopy_structure import StructureCodec
    from support.sidebar import picked
    folder.mkdir(parents=True, exist_ok=True)
    water = StructureCodec().write(Structure(
        elements=["O", "H", "H"],
        positions=np.array([[0.0, 0.0, 0.0], [0.957, 0.0, 0.0],
                            [-0.239, 0.927, 0.0]])), folder / "water.xyz")
    picked(page, base, "spectrum-calculation", water)


#: Raman for, then its range's two ends -- the shared part's fields, drawn
#: once above the engine strip (`form-schema.md` § 1.3) -- and SIESTA's
#: Light along, in SIESTA's own part, waiting on Compute Raman in the
#: shared one
_RAMAN = ("common-raman-modes", "common-raman-freq-min-cm1",
          "common-raman-freq-max-cm1", "p-optical-direction")


def test_raman_for_is_live_only_while_raman_is_asked(page, app_at):
    """`web/spectra.md` § 5 step 3: *Raman for* is greyed out until *Compute
    Raman* is ticked, its range's two ends until *Modes in a frequency
    range* is chosen -- each field's `active_when`, followed by the one
    renderer, in the part both engines share; and SIESTA's optical settings,
    in its own part, follow the same tick across the parts.

    At load nothing is chosen: Compute Raman's blank is its default, off,
    so all three are greyed out.

    MUTATIONS THIS MUST FAIL AGAINST: the renderer reading `active_when`
    once at load (ticking leaves them greyed); a blank read as no value
    rather than the default (the range live under Raman for's blank, which
    is all modes); a part looking only in itself for the field it waits on
    (SIESTA's optical settings greyed for good)."""
    page.goto(f"{app_at}/spectrum-calculation")
    page.wait_for_selector("#common-compute-raman", timeout=20000)
    # THE CHOICES READ AS THEIR WORDS (the catalogue's `choice_labels`),
    # their values the choices themselves.
    assert page.evaluate(
        "() => [...document.getElementById('common-raman-modes').options]"
        ".filter(o => o.value).map(o => [o.value, o.textContent])") == [
        ["all", "All modes"], ["range", "Modes in a frequency range"]]
    # A FIELD IS LIVE WHEN ITS CONTROLS TAKE AN EDIT -- every box of a
    # three-number field (Light along), whose id names its row of boxes.
    live = lambda: page.evaluate(  # noqa: E731
        "(ids) => ids.map(i => [...document.getElementById(i)"
        ".closest('.schema-field').querySelectorAll('input, select')]"
        ".every(c => !c.disabled))",
        list(_RAMAN))
    states = {"at load": live()}
    page.check("#common-compute-raman")
    states["Raman on"] = live()
    page.select_option("#common-raman-modes", value="range")
    states["a range"] = live()
    page.uncheck("#common-compute-raman")
    states["Raman off again"] = live()
    assert states == {"at load":         [False, False, False, False],
                      "Raman on":        [True, False, False, True],
                      "a range":         [True, True, True, True],
                      "Raman off again": [False, False, False, False]}, states


def test_every_finding_the_live_check_returns_is_on_the_page(
        page, app_at, isolated_projects_root):
    """Every finding the tab's live check returns for the structure loaded is
    drawn on the page, a row each, by the one renderer
    (`science/validation.md` § 4.1 R2, R3; `web/ui-contract.md` § 5.1).

    THE SILENT FAILURE: the tab's script finds no renderer on the page -- it
    reads it off a global that only a separate entry point publishes -- and
    draws nothing, so a structure the check has something to say about
    reads as a clean one.

    Water picked in the sidebar and loaded with the tab's Load button; what the check answered is read off the page's own request --
    a finding about the structure among it -- and the rows drawn in the
    tab's findings panel and its form's parts are those findings.

    MUTATIONS THIS MUST FAIL AGAINST: the page without the renderer's
    global entry point; the tab drawing only the findings about a field; a
    finding drawn twice."""
    from support.findings import assert_every_finding_drawn
    _water_picked(page, app_at, isolated_projects_root / "w")
    with page.expect_response(lambda r: "/api/build/preflight" in r.url,
                              timeout=15000) as answered:
        page.locator("#load-from-sidebar-btn").click()
    said = answered.value.json()["issues"]
    assert any(not (i.get("where") or "").startswith("config.")
               for i in said), ("the live check said nothing about water "
                                "itself", said)
    assert_every_finding_drawn(
        page, ["#spectra-issues", "#spectra-form-state", "#spectra-form-common",
               "#spectra-form-pyscf", "#spectra-form-siesta"],
        said)


def test_an_edit_in_the_shared_part_is_checked_live_beside_its_field(
        page, app_at, isolated_projects_root):
    """`web/spectra.md` § 5 step 3: the settings both engines share are
    checked as they are edited, like the engine's own -- the live check's
    request follows an edit above the strip, and its finding lands beside
    the field there.

    THE SILENT FAILURE: the check listening to the engine's part alone --
    a Raman range stated nowhere would go unflagged until Send.

    MUTATION THIS MUST FAIL AGAINST: the live check's listener on the
    engine forms' wrapper only (no request after the shared part's edit)."""
    _water_picked(page, app_at, isolated_projects_root / "w")
    with page.expect_response(lambda r: "/api/build/preflight" in r.url,
                              timeout=15000):
        page.locator("#load-from-sidebar-btn").click()
    page.check("#common-compute-raman")
    with page.expect_response(lambda r: "/api/build/preflight" in r.url,
                              timeout=15000) as answered:
        page.select_option("#common-raman-modes", value="range")
    said = [i for i in answered.value.json()["issues"]
            if i.get("where") == "config.raman_modes"]
    assert said and said[0]["severity"] == "error", said
    page.wait_for_function(
        "() => (document.getElementById('common-raman-modes')"
        ".closest('.schema-field').querySelector('.field-issues') || {})"
        ".textContent", timeout=10000)


def test_a_charge_stated_in_the_chemistry_card_is_what_the_form_carries(
        page, app_at, isolated_projects_root):
    """`web/spectra.md` § 5 step 2, `form-schema.md` § 1.3: the charge and
    spin are drawn in the chemistry card, once for both engines, and read
    with the form's other parts -- the live check sends what the Send
    sends (`collectParams`), so a charge typed there is in its request.

    THE SILENT FAILURE: the fields drawn in step 2 but not read with the
    form -- a stated charge never reaching the description, the run
    worked out at another.

    MUTATIONS THIS MUST FAIL AGAINST: the state part left out of the
    form's parts (`_formParts`); the live check not listening in the
    chemistry card."""
    _water_picked(page, app_at, isolated_projects_root / "w")
    with page.expect_response(lambda r: "/api/build/preflight" in r.url,
                              timeout=15000):
        page.locator("#load-from-sidebar-btn").click()
    page.wait_for_selector("#chemistry-card #common-net-charge",
                           timeout=15000)
    from support.sidebar import committed
    with page.expect_request(lambda r: "/api/build/preflight" in r.url,
                             timeout=15000) as asked:
        committed(page, "#common-net-charge", "1")
    assert asked.value.post_data_json["params"]["net_charge"] == 1


@pytest.mark.parametrize("engine", ["pyscf", "siesta"])
def test_a_send_hands_over_a_vibration_with_what_the_form_says(
        page, app_at, isolated_projects_root, engine):
    """`web/spectra.md` § 5 step 5: the Send runs the general hand-over
    (`web/handover-procedure.md`) -- the parameter template, the structure
    pair and `task.1st.json` carrying `calculation: "vibration"`, written
    into the folder selected in the sidebar -- and the template holds what
    the form says: Compute Raman, ticked by the person, stated true.

    Water in a calculation's folder under a topic, the depth the Send
    demands (`projects.ensure_structure_dir`), its pseudopotentials beside
    it as a person leaves them; picked in the tab's sidebar and loaded with
    its Load button; the engine of the row -- PySCF the tab's own for a
    molecule, SIESTA chosen by its button; Compute Raman ticked; Send
    pressed.  Before the click the line beside Send names that folder, and
    the engine's live check is asked of it -- SIESTA's saying nothing of
    the pseudopotentials the folder holds
    (`web/tabs.md` § 3; the user, 2026-11-09).

    THE SILENT FAILURE: the Spectrum tab's Send handing over another kind,
    or a template without the form's spectrum settings -- the run prepared
    from it computes no Raman, and nothing says so; and *no pseudopotential
    folder is set* warned while the folder the Send writes into holds every
    file (the UI review, K2698-7)."""
    import json
    from conftest import write_pseudos
    from molbuilder.projects import ensure_structure_dir
    from molbuilder.template import read_template
    from support.sidebar import WAIT_MS
    calc = ensure_structure_dir("proj", "spectrum", "water-vib").resolve()
    write_pseudos(calc, ["O", "H"])
    _water_picked(page, app_at, calc)
    page.locator("#load-from-sidebar-btn").click()
    page.wait_for_selector("#common-compute-raman:not([disabled])",
                           timeout=WAIT_MS)
    def checked_of(r):
        asked = (r.request.post_data_json or {}
                 if "/api/build/preflight" in r.url else {})
        return (asked.get("engine") == engine
                and asked.get("dest") == str(calc))
    if engine == "siesta":
        with page.expect_response(checked_of, timeout=WAIT_MS):
            page.locator('#spectra-engine-strip [data-tab="siesta"]').click()
    with page.expect_response(checked_of, timeout=WAIT_MS) as checked:
        page.check("#common-compute-raman")
    said = checked.value.json()["issues"]
    assert not [i for i in said if i.get("where") == "config.psml_lib"], said
    assert page.locator("#send-where").text_content() \
        == "Writes into proj/spectrum/water-vib.", \
        page.locator("#send-where").text_content()
    with page.expect_response(
            lambda r: "/api/task-setup/handover" in r.url,
            timeout=WAIT_MS) as answered:
        page.locator("#send-to-task-setup").click()
    assert answered.value.ok, answered.value.text()
    page.wait_for_function(
        "() => (document.querySelector('#send-status')?.textContent || '')"
        "      .includes('Task setup')", timeout=WAIT_MS)
    over = json.loads((calc / "task.1st.json").read_text())
    assert over["calculation"] == "vibration", over
    assert over["engine"]["name"] == engine, over
    template, = calc.glob("*.template.toml")
    items = {i.name: i.value
             for i in read_template(template.read_text()).items}
    assert items["compute_raman"] is True, items.get("compute_raman")


def test_a_sends_answer_goes_when_the_sidebar_moves(
        page, app_at, isolated_projects_root):
    """`tabs.md` § 3 *(found on Sol, 2026-12-24)*, on the Spectrum tab as on
    the Structure optimization tab (`spectra.md` § 5): a Send refused in one
    folder, the sidebar moved to another, the line under the button empty.

    THE SILENT FAILURE: the refusal, *too high in the tree*, kept under the
    button while the line above it names the folder a Send would write into
    now -- the Sol walk's finding."""
    from playwright.sync_api import expect
    from molbuilder.projects import ensure_structure_dir
    from support.sidebar import WAIT_MS, walk_to
    calc = ensure_structure_dir("proj", "spectrum", "water-moves").resolve()
    _water_picked(page, app_at, calc)
    page.locator("#load-from-sidebar-btn").click()
    expect(page.locator("#info-atoms")).to_have_text("3", timeout=WAIT_MS)
    status = page.locator("#send-status")
    walk_to(page, calc.parent)
    page.locator("#send-to-task-setup").click()
    expect(status).to_contain_text("too high in the tree", timeout=WAIT_MS)
    walk_to(page, calc)
    expect(page.locator("#send-where")).to_contain_text(
        "proj/spectrum/water-moves", timeout=WAIT_MS)
    expect(status).to_have_text("", timeout=WAIT_MS)
