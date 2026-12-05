"""Every citation the catalogue names resolves in the one bibliography.

The user's contract (2026-08-21): parameter guidance argues from
CONFIRMED references -- the catalogue's ``refs`` keys resolve against
``docs/science/references.bib``, so an invented or misremembered
citation fails HERE instead of reaching a user's help expander or a
manuscript's bibliography.
"""
from __future__ import annotations

from molbuilder import template as T
from molbuilder.references import bib_path, citation_for, known_keys


def _all_items():
    return T.read_template(T.load_catalogue()).items


def test_every_catalogue_ref_resolves_in_the_bib():
    keys = known_keys()
    bad = [(it.name, r) for it in _all_items()
           for r in it.refs if r not in keys]
    assert not bad, (
        f"catalogue items cite keys the bibliography does not define: "
        f"{bad}.  Add the verified BibTeX entry to {bib_path()} "
        f"(see its header for the @verified protocol) or fix the key.")


def test_a_resolved_citation_carries_what_a_person_needs():
    """The form shows title + a findable locator -- pin the resolver's
    shape on a stable entry.  THE SILENT FAILURE: the form's citation shown
    without its DOI, which no other test sees (measured 2.67.11)."""
    c = citation_for("Sun2020")
    assert c and c["title"] and c["doi"], c
