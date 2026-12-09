"""A SIESTA vibration on Task setup opens on what its tiers grade.

`engines/vibration.md` § 3.1, `web/task-setup.md` § 5, § 9: a vibration's
own tiers set its optical cutoff, 5 / 10 / 20 eV, and nothing of its
relaxation; its stage table starts with the cutoff's column; the cell is
greyed on a row that runs with *Compute Raman* off, saying what it waits on;
the picker lists the other settings under the cards a parameter form draws
them in.  Driven in the browser on a calculation `molbuilder describe` wrote
(`support.road`), opened as a person opens it (`support.task_setup_page`).
"""
from __future__ import annotations

import pytest

from support.road import CO2, described, road_tree, set_by_the_person
from support.task_setup_page import task_setup_on

#: The cutoff's cell on the one `freq` row (`viewer.js::_rowId`).
_CELL = "#ts-stage-0-optical_energy_max"


@pytest.fixture(scope="module")
def flask_server(isolated_projects_root_module):
    from support.live_server import serve
    with serve() as base_url:
        yield base_url


def _vibration(root, values):
    """A described SIESTA vibration of CO2 in ``root``, the person's
    ``values`` in its template."""
    with pytest.MonkeyPatch.context() as local:
        bundle = described(road_tree(root.parent, local, CO2),
                           "umbrella/spectrum/CO2", name="CO2",
                           calculation="vibration")
    set_by_the_person(bundle, values)
    return bundle


@pytest.mark.parametrize("raman", [False, True], ids=["raman-off", "raman-on"])
def test_a_vibration_opens_on_its_cutoff_and_its_own_tiers(
        page, flask_server, isolated_projects_root, raman):
    """The table starts with *Optical spectrum cutoff*, greyed while the row
    runs with Raman off -- saying what it waits on, in its title and to a
    screen reader in its name -- live with it on; the row's preset menu holds the
    vibration's three tiers, each saying what it sets; the picker groups the
    rest by card.  On 2.100.2 the table started empty and the menu held the
    relaxation's tiers, named only *coarse*, *medium*, *tight*."""
    bundle = _vibration(isolated_projects_root, {"compute_raman": raman})
    task_setup_on(page, flask_server, bundle)
    page.wait_for_selector("#ts-stage-0-preset", state="attached")
    assert page.query_selector(_CELL), "the table has no cutoff column"

    cell = page.eval_on_selector(_CELL, """c => ({
        disabled: c.disabled,
        inactive: c.closest('td').dataset.inactive || null,
        title: c.title,
        label: c.getAttribute('aria-label'),
        shows: c.value || c.placeholder,
        opacity: Number(getComputedStyle(c).opacity) })""")
    assert cell["shows"] == "20 eV", cell
    if raman:
        assert not cell["disabled"] and cell["inactive"] is None, cell
        assert cell["opacity"] == 1, cell
        assert "It takes effect only while" not in cell["label"], cell
    else:
        assert cell["disabled"] and cell["inactive"] == "yes", cell
        assert cell["title"].startswith(
            "It takes effect only while Compute Raman"), cell
        # ...SAID TO A SCREEN READER TOO, in its name, as a column the rung
        # does not read says its own.
        assert "It takes effect only while Compute Raman" in cell["label"], \
            cell
        # ...AND LOOKS IT: faded as a column the rung does not read is
        # (`task-setup.md` § 5, "greyed the same way").
        assert cell["opacity"] < 1, cell

    menu = page.eval_on_selector_all(
        "#ts-stage-0-preset option", "os => os.map((o) => o.textContent)")
    assert menu[1:] == ["coarse  —  Optical spectrum cutoff 5 eV",
                        "medium  —  Optical spectrum cutoff 10 eV",
                        "tight  —  Optical spectrum cutoff 20 eV"], menu

    groups = page.eval_on_selector_all("#ts-add-col optgroup", """gs =>
        gs.map((g) => [g.label,
                       [...g.querySelectorAll('option')].map((o) => o.value)])""")
    by_card = dict(groups)
    assert [label for label, _ in groups][:3] == [
        "Frequencies and mode shapes", "Infrared", "Raman"], groups
    assert "relax_force_tol" in by_card["Frequencies and mode shapes"]
    assert "optical_broaden" in by_card["Raman"]
    assert "optical_energy_max" not in sum(by_card.values(), [])
