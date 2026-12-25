"""Every citation the catalogue names resolves in the one bibliography.

The user's contract (2026-08-21): parameter guidance argues from
CONFIRMED references -- the catalogue's ``refs`` keys resolve against
``docs/science/references.bib``, so an invented or misremembered
citation fails HERE instead of reaching a user's help expander or a
manuscript's bibliography.
"""
from __future__ import annotations

import re

from molbuilder import template as T
from molbuilder.references import bib_path, citation_for, known_keys


def _all_items():
    return T.read_catalogue(T.load_catalogue()).items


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


#: THE RULE'S OWN MARKS, each on a real entry that carries it, and what a
#: person reads in its place (`engines/template.md` § 5, `refs`): an accent
#: on its letter, `--` and `---` as dashes, a TeX quote as one, a math
#: subscript as one.
_TYPESET = [
    ("Forst2011", "text", "startswith", "Först, M."),
    ("Bacskay1981", "title", "in", "Hartree–Fock"),
    ("ASE2017", "title", "in", "environment — a Python library"),
    ("Saunders1973", "title", "in", "“Level-Shifting”"),
    ("Aikens2006", "title", "endswith", "Au₂₀"),
]


def test_every_citation_reads_as_typeset_text():
    """Every entry of the bibliography reads as typeset text in a setting's
    help and the References index -- no TeX mark left, and each mark the
    rule names shown as what it stands for (`engines/template.md` § 5,
    `refs`; the person, 2026-12-24).  THE SILENT FAILURE: a help reference
    reading ``Canc{\\`e}s`` or ``{Au}$_{20}$`` -- 18 of 110 entries."""
    marks = re.compile(r"[\\{}$]|--|``|''")
    left = {}
    for key in sorted(known_keys()):
        c = citation_for(key)
        for field in ("title", "text"):
            if marks.search(c[field]):
                left[f"{key}.{field}"] = c[field]
    assert not left, left
    holds = {"in": lambda value, shown: shown in value,
             "startswith": str.startswith, "endswith": str.endswith}
    for key, field, how, shown in _TYPESET:
        value = citation_for(key)[field]
        assert holds[how](value, shown), (key, field, value)


def test_a_web_page_source_carries_its_address():
    """`engines/template.md`'s `refs` row: each citation is resolved with
    a link to follow -- its DOI, or, for a web page, its address.  THE
    FAILURE IT CATCHES: a web page cited by a setting's help shown as a bare
    title, nothing to follow (the cutoff's SIESTA tutorial, 2.99.4's review).
    The address is the bibliography's own (`references.bib`)."""
    c = citation_for("SiestaOptical2021")
    assert c.get("url") == ("https://docs.siesta-project.org/projects/siesta/"
                            "en/school-2021/tutorials/optical-properties"), c


def test_every_citation_a_setting_shows_can_be_followed():
    """Every key a setting's help cites resolves to a title and a way to
    find it: a DOI, a web page's address, or a year in its finding line, a
    book's (`references.py`: "the fields a person needs to FIND the
    paper").  A guard: a web page that names a year passes on its year."""
    lost = []
    for it in _all_items():
        for key in it.refs:
            c = citation_for(key) or {}
            findable = (c.get("doi") or c.get("url")
                        or re.search(r"\(\d{4}\)", c.get("text", "")))
            if not (c.get("title") and findable):
                lost.append((it.name, key, c))
    assert not lost, f"citations a person cannot follow: {lost}"


def test_an_address_alone_is_an_address_and_a_note_is_none():
    """`references.py`'s reading of a web page's place: ``howpublished``
    that is an address alone is that address; one that names no address (a
    conference abstract) gives none -- never a note shown as a link."""
    assert citation_for("DLMF").get("url") == "https://dlmf.nist.gov/"
    assert citation_for("Ghysels2008").get("url") == ""
