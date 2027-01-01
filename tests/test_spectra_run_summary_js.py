"""The spectrum page's run summary says how each strength was obtained, as
`web/spectra.md` words it (§ 3.2's table, § 3.3, § 9b.3's rows): the
infrared line and the Raman line, composed by the page's own readers of a
result from the words the load route serves (`ir_route_words`,
`raman_route_words`, `raman_step_words`, the views').

THE SILENT FAILURE: a key renamed on one side of the seam between the load
route and the page -- the summary reading ``undefined``, and nothing else
failing for a PySCF result at all.

The readers are the shipped module's, lifted whole
(`support.spectra_page.readers`), run in node on what the load route
answers of the carried runs (`engines/vibration-frames.md` § 6.1), each
asked as a page first asks it -- its results, the run beside them and where
each phase stands (the load's `phases`), as the page holds them
(`state.fileState`).
"""
from __future__ import annotations

import json

import pytest

from support.node_esm import run_node

#: Each carried run, and its summary's two lines as the chapter words them.
_SAID = {
    # A SIESTA result, its carbon held: the free atoms' charges along z,
    # Hirshfeld (§ 3.2's table); its Raman before a laser, the step its
    # optical calls were pushed by, then the prompt (§ 3.3).
    "CO2": ("from the run's charges — the free atoms (2), along z, "
            "Hirshfeld",
            "SIESTA's optical calculation at ±δQ along each mode "
            "computed, pushed by half of each mode's zero-point amplitude — "
            "type the laser's wavelength — the strength depends on it"),
    # A PySCF result: each strength's route in the load route's words
    # (§ 9b.3).
    "methanol": ("computed — finite-difference dipoles",
                 "computed — finite-difference polarizabilities "
                 "(±0.005 Å)"),
}


@pytest.mark.parametrize("name", list(_SAID))
def test_the_run_summary_says_each_strengths_route_as_the_chapter_words_it(
        name, web_client, monkeypatch, isolated_projects_root):
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from support.pages import spectra_answered
    from support.real_runs import carried
    from support.spectra_page import readers
    run = carried(isolated_projects_root, name) / "01_freq" / "run-0"
    answer = spectra_answered(web_client, monkeypatch,
                              on_label_at(run, ROLE_SPECTRA))
    out = run_node([], f"""
        const state = {{ fileState: {{
            results: {json.dumps(answer["results"])},
            run: {json.dumps(answer["run"])},
            phases: {json.dumps(answer["phases"])} }} }};
        {readers()}
        const r = state.fileState.results;
        console.log(JSON.stringify([_irRouteLabel(r), _ramanRouteLabel(r)]));
    """)
    assert tuple(out) == _SAID[name], out
