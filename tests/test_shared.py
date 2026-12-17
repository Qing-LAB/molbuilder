"""``molbuilder/web/blueprints/_shared.py``: what a direct look at the one
structure answer (`structure_answer`) sees and a route's answer does not
(`web/web-api.md` § 1) -- the labels come from the kind table -- and what the
body's reader adds to the structure module's: a body with no envelope refused.
Which keys the real routes carry is `test_web.py`'s; the structure's dict
reading back whole is `test_structure_authority_roundtrip.py`'s.
"""
from __future__ import annotations

import numpy as np

from molbuilder.structure import Structure
from molbuilder.web.blueprints._shared import structure_answer


def test_labels_are_the_kind_tables_and_the_held_ones():
    """The labels a calculation reads arrive with every structure, each with
    what it is for: the kind table's -- a transport calculation's leads,
    bridge and buffer -- then the held labels, marked ``held``, with the
    structure model's sentences (`web/molview.md` § 6.6) -- so no page spells
    them.  SILENT FAILURE: a page's copy drifting from its owner after a
    rename, a lead or a held label offered under its old name."""
    from molbuilder.kind_table import labels
    from molbuilder.structure import (FROZEN_FOR_SPECTRUM_LABEL, FROZEN_LABEL,
                                      _HELD_LABELS)
    served = structure_answer(
        Structure(elements=["O"], positions=np.zeros((1, 3))))["labels"]
    kinds = [e for e in served if not e.get("held")]
    held = [e for e in served if e.get("held")]
    assert [(e["name"], e["description"]) for e in kinds] == list(labels())
    assert [(e["name"], e["description"]) for e in held] == [
        (name, _HELD_LABELS[name])
        for name in (FROZEN_LABEL, FROZEN_FOR_SPECTRUM_LABEL)]
    assert served == kinds + held, "the kind's labels first, then the held"


def test_a_body_with_no_structure_is_refused_naming_the_envelope():
    """`web/web-api.md` § 1, *The request envelope*: a body carries
    ``structure``, or it is refused by name -- what `struct_from_body` adds
    to the structure module's reader (`Structure.from_wire`, whose labels
    and channels are `test_structure_authority_roundtrip.py`'s).  THE SILENT FAILURE: a body
    with no envelope read as no atoms, the route answering for an empty
    structure."""
    import pytest
    from molbuilder.web.blueprints._shared import struct_from_body
    with pytest.raises(ValueError) as refused:
        struct_from_body({"xyz": "1\n\nH 0 0 0\n"})
    assert "'structure'" in str(refused.value), refused.value
