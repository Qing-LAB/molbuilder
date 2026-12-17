"""`citation: True` — the answerer that is neither the person nor the machine.

`template.md` § 6.4 already had the STATE a transport calculation's electronic
contract needs: *declared, valueless, filled by a later step*. `citation` is
the **source marker** — a way for the item to say *who* fills it, as
`allocation` says the scheduler does.

*Ruled 2026-09-15 by the user — "use the citation marker, not a view".*

**What is under test is the RULE, not the plumbing**: a template may declare
such an item and must never answer it, and the refusal must say which answerer
it belongs to. A wrong-answerer message is the whole cost of not having the
marker — *"the scheduler answers it"* over a basis set sends a reader to the
queue configuration.

The marker is asked of the catalogue's own items, written into a transport
calculation's template by `template_with_values` and read back by
`read_template`, the doors every template passes through: `basis_size`, an
item the cited run answers, beside `max_scf_iter`, one the person answers.
A config is an engine's when its record names its class
(`engine_table.engine_of_config`).
"""
from __future__ import annotations

import pytest

from molbuilder import template as T
from molbuilder.config.siesta import SiestaConfig


def _transport_template(cfg):
    """``cfg`` written as a transport calculation's template, read back."""
    return T.read_template(T.template_with_values(cfg, calculation="transport"))


def test_the_marker_survives_the_round_trip():
    """Written and read back as itself: the cited item carries its marker,
    and the person's item, the control, carries none."""
    t = _transport_template(SiestaConfig())
    assert T.one(t, "basis_size").citation == ("transport",), (
        "the marker did not survive emit → read, so a template cannot carry "
        "which answerer owns the item")
    assert T.one(t, "max_scf_iter").citation == ()


def test_the_template_writer_CARRIES_the_cited_value():
    """§ 6.4's state. The person's field keeps its value, and so does the
    citation's: the cited run defaults it and the person may change it."""
    t = _transport_template(SiestaConfig(max_scf_iter=400, basis_size="TZP"))
    got = {i.name: i.value for i in t.items}
    assert got["max_scf_iter"] == 400, "the person's answer must be written"
    assert got["basis_size"] == "TZP", (
        "the cited item must be written CARRYING its value.  It was emitted "
        "valueless until 2026-09-16 -- the sealed reading -- and "
        "engines/transport.md 2a.7 reversed that: the cited run DEFAULTS "
        "these and the person may change them, so the template has to show "
        "the number they would be changing")
    assert "mpi_np" not in got, (
        "the allocation control still holds -- a run setting is the job "
        "request's, and the template holds none (engines/template.md § 2)")


def test_a_typed_value_is_ACCEPTED_because_the_citation_only_DEFAULTS():
    """Asserted rather than assumed *(2026-09-16)*.

    `engines/transport.md` § 2a.7: electrode and device cannot disagree
    because there is **one** value shared by every stage, not because it
    came from the cited run.  So the worked case is legal -- relax with DZP because it is cheap and
    adequate for geometry, then transport with TZP because the longer
    orbital tails carry the metal-molecule coupling.
    """
    item = T.one(T.catalogue(), "basis_size", engine="siesta")
    assert "transport" in item.citation, "the worked case's item is cited"
    text = T.template_with_values(SiestaConfig(basis_size="TZP"),
                                  calculation="transport",
                                  sources={"basis_size": "person"})
    cfg = T.config_from_template(text, SiestaConfig)
    assert cfg.basis_size == "TZP", (
        "a transport template answering a cited item is now the ORDINARY "
        "state: it is what `molbuilder describe` writes, defaulted from the cited "
        "run, and what a person edits afterwards")


#: WHAT A KIND'S MARKER IS ASKED (`engines/template.md` § 8.0): yes or no --
#: whether it names some kind; a kind, or several -- whether it names one of
#: them.
_ASKED = [("citation", True), ("citation", False), ("citation", "transport"),
          ("role", True), ("role", False), ("role", "transport"),
          ("role", "optimization"), ("shared", True), ("shared", "transport"),
          ("shared", "vibration"), ("shared", "optimization"),
          ("shared", ("vibration", "transport"))]


@pytest.mark.parametrize("engine", ["siesta", "pyscf"])
@pytest.mark.parametrize("marker, asked", _ASKED, ids=[
    f"{m}={a if isinstance(a, (bool, str)) else '+'.join(a)}"
    for m, a in _ASKED])
def test_select_asks_a_kinds_marker_of_some_kind_or_of_one(engine, marker,
                                                            asked):
    """`engines/template.md` § 6.4, § 8.0: `citation`, `role` and `shared`
    each name the kinds they hold for, and `select` asks one of them yes or
    no -- whether it names some kind -- or of one kind, so a layer asks the
    catalogue instead of carrying its own name list or its own test.  THE
    SILENT FAILURE: a kind read as a yes -- `role="optimization"` answered
    with the transport rung's own items too."""
    cat = T.catalogue()
    got = {i.name for i in T.select(cat, engine=engine, **{marker: asked})}
    kinds = (asked,) if isinstance(asked, str) else asked
    want = {i.name for i in T.select(cat, engine=engine)
            if (bool(getattr(i, marker)) is asked if isinstance(asked, bool)
                else any(k in getattr(i, marker) for k in kinds))}
    assert got == want, (sorted(got - want), sorted(want - got))


def test_select_refuses_several_kinds_asked_as_one_calculation():
    """`engines/template.md` § 8.0: a calculation is one kind, so `select`
    refuses several, as it refuses an engine the template does not serve --
    *an absence and a refusal must never return the same value*.  THE SILENT
    FAILURE: the items every kind carries, answered as though no other item
    matched."""
    with pytest.raises(ValueError, match="a calculation is one kind"):
        T.select(T.catalogue(), engine="siesta",
                 calculation=("vibration", "transport"))

