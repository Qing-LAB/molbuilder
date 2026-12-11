"""THE RUN SUMMARY NAMES EACH HELD LABEL'S SHARE (`engines/vibration.md`
§ 2.3a, *Where the person sees them*; `web/web-api.md`, the load's
`held_said`): a finished
vibration's *Free / frozen* line gives, beside its counts, how many atoms
each held label holds -- the words the server composes from the result's
structure.  Driven on the Results tab as a person drives it, on the carried
CO₂ run (`engines/vibration-frames.md` § 6.1), its carbon `frozen_atoms`.
"""
from __future__ import annotations


def test_the_run_summary_names_each_held_labels_share(isolated_projects_root,
                                                      page):
    """The carried CO₂ picked, its run summary's *Free / frozen* line reads
    *2 / 1 (1 frozen_atoms)*.  THE SILENT FAILURE: a result that held atoms
    for its spectrum alone, its summary saying nothing of which label held
    them -- the person cannot tell a relaxation's hold from the spectrum's."""
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from support.live_server import serve
    from support.pages import summary_said
    from support.real_runs import carried
    from support.sidebar import WAIT_MS, result_picked, results_on
    attempt = carried(isolated_projects_root, "CO2") / "01_freq" / "run-0"
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    with serve() as base:
        results_on(page, base, attempt)
        result_picked(page, on_label_at(attempt, ROLE_SPECTRA))
        page.wait_for_function(
            "() => [...document.querySelectorAll('#results-summary-list dt')]"
            "  .some(x => x.textContent === 'Free / frozen')",
            timeout=WAIT_MS)
        said = summary_said(page, "Free / frozen")
    assert said == "2 / 1 (1 frozen_atoms)", said
    assert errors == [], errors
