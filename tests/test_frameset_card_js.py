"""The frame-set card draws transport's words of a citation as the server's
(`lib/frameset/card.js`; `engines/transport-tab.md` § 2): a sentence the
server writes for the terminal and the page alike, its dash, ` -- `, drawn
a dash, in the warning tone (`web/ui-contract.md` § 12.1, § 5).

THE SILENT FAILURE: the card drawing the server's sentence as typed for the
terminal, two hyphens on the page where every other surface draws a dash.

The card runs on a page's DOM (`support.node_esm.run_node`, ``dom``), after
what a page's header loads for it -- its element builders and its status
writer (`lib/dom.js`, `lib/status.js`), which the card finds on its host's
window.  The sentence is the server's own: what it says of a cited pair
changed since its calculation pinned it
(`transport.compose.pair_changed_said`), of a pair saved, pinned, and then
saved again with an atom moved.
"""
from __future__ import annotations

import json

from support.node_esm import LIB, STATIC, run_node

CARD = LIB / "frameset" / "card.js"


def _a_pair_changed_since_it_was_pinned(folder) -> str:
    """What the server says of a pair saved, pinned as a calculation pins
    it (each file's name and sha256), then saved again with an atom moved."""
    from molbuilder.persist import sha256_of
    from molbuilder.sidecars import molstruct
    from molbuilder.transport.compose import pair_changed_said
    from molbuilder.workingcopy_structure import StructureCodec
    from support.road import water_in_vacuum
    pair = folder / "water.xyz"
    water = water_in_vacuum()
    StructureCodec().write(water, pair)
    pinned = {f.name: sha256_of(f)
              for f in (pair, molstruct.sidecar_path_for(pair))}
    moved = water.positions.copy()
    moved[0, 2] += 0.1
    StructureCodec().write(water.replace(positions=moved), pair)
    return pair_changed_said(pair, pinned)


def test_the_servers_words_of_a_citation_are_drawn_with_a_dash(tmp_path):
    from support.pages import drawn
    said = _a_pair_changed_since_it_was_pinned(tmp_path)
    assert said and " -- " in said, said
    # THE CITATION'S FRAMES AS THE PAGES ARE ANSWERED THEM
    # (`frame_average.answer`, `engines/transport-tab.md` § 2): the water and
    # the water moved, transport's words of the pair beside them.
    import numpy as np
    from molbuilder.frame_average import answer
    from support.road import water_in_vacuum
    water = water_in_vacuum()
    moved = water.positions.copy()
    moved[0, 2] += 0.1
    frame_set = answer(water.with_frames(np.array([water.positions, moved])),
                       [said])
    out = run_node([LIB / "dom.js", LIB / "status.js"], f"""
        const {{ renderFrameSet }} = await import({json.dumps(CARD.as_uri())});
        const host = document.body.appendChild(document.createElement("div"));
        renderFrameSet(host, {json.dumps(frame_set)});
        console.log(JSON.stringify([...host.querySelectorAll("p")].map(
            (p) => [p.textContent, p.classList.contains("tone")
                                   && p.classList.contains("warn")])));
    """, dom="<!doctype html><html><body></body></html>", static_root=STATIC)
    assert out == [["2 frames", False], ["Warning: " + drawn(said), True]], out
