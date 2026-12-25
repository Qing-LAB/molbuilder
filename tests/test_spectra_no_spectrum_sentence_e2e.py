"""Whether a spectrum is still coming, and what to say if not -- on the files
real runs wrote.

`web/spectra.md` § 2: with no strength in the file the chart draws the mode
positions, and one sentence under them says why there are no heights, naming
one of its cases, read from the file's own record, the same on both engines
(`engines/vibration-siesta-run.md` § 8) --

* the run asked for none: its infrared not asked -- the load door's one
  reading (`infrared_asked`) -- and `phase_raman` *not requested*;
* they are still being computed: a run whose Raman or infrared phase is
  still to finish;
* the run asked and recorded none -- a SIESTA Raman range that kept no
  mode said as that.

And § 7: the viewer stops watching only when every phase the description asked
for is done -- infrared's own flag, `phase_ir`, included (`engines/vibration.md`
§ 4.9).  And the heading over the chart names the picture the chart's own
rule makes (`strengthsKnown`, `spectrumchart.md` § 6.2): *Mode positions*
over each of those files, *Spectrum* over a finished run's strengths.

Each row is the load door's answer (`POST /api/spectra/load`) for a result a run
wrote, and both layers are judged: the door's one reading of whether the run
asked for its infrared and why a result carries none (`infrared.asked`,
`infrared_absent`), and the page that reads it, never `phase_ir` -- the sentence
and the run summary (`_irRouteLabel`).  A run part-way through its dipole sweep,
which writes nothing until it ends, is the version of its file kept while the
sweep ran (`support.real_runs._result_kept_as_it_grows`).

What no run writes goes unseen here: the sentence for an infrared asked of the
charges that could not be given (`infrared_said`) -- a run's charges state both
partitions.

MUTATIONS THIS MUST FAIL AGAINST: the sentence's running test without
`phase_ir` (a run mid-sweep is told it recorded none); the done-rule without
`phase_ir` (the viewer stops watching mid-sweep); the absent words
entered while the infrared is still running; the range that kept no
mode said only beside charges (with Compute IR off it is told its log says
why).
"""
from __future__ import annotations

import json

from support.pages import spectra_served
from support.real_runs import (CO2_SETTINGS, RealRun, makes_a_real_run,
                               on_the_road, prepped, taken)
from support.node_esm import run_node

from molbuilder.runfiles import ROLE_SPECTRA
from molbuilder.runs import on_label_at


def _h2_with_compute_ir_off(tmp_path_factory, name: str, **settings):
    """The road's H2, its first atom held, as a SIESTA vibration stated relaxed
    with Compute IR off -- one force-constant call of seven single points, the
    smallest a SIESTA result is -- ``settings`` the person's beside: its result
    on the label."""
    from support.road import H2, described, set_by_the_person, structure_saved
    with on_the_road(tmp_path_factory, name) as tree:
        bundle = described(tree, f"P/spectrum/{name}",
                           structure=structure_saved(tree, H2), name="H2",
                           calculation="vibration",
                           execution={"mpi_np": 1, "omp_threads": 1})
        set_by_the_person(bundle, {**CO2_SETTINGS, "already_relaxed": True,
                                   "compute_ir": False, **settings})
        run = RealRun(tree=tree, bundle=bundle)
        prepped(run, "prep freq", 1)
        taken(run, "launch freq", "launch", "task", "--stage", "freq",
              "--mode", "direct", "--foreground", "--yes")
    return on_label_at(run.attempt("freq"), ROLE_SPECTRA)


@makes_a_real_run("module", "molbuilder-siesta")
def siesta_asked_nothing(tmp_path_factory):
    return _h2_with_compute_ir_off(tmp_path_factory, "asked-nothing")


@makes_a_real_run("module", "molbuilder-siesta")
def siesta_range_kept_no_mode(tmp_path_factory):
    """Compute Raman on, over a range above H2's one mode: its calls are
    planned, its one mode off -- *Raman for* keeps none, no weight given --
    so every call is left out and the phase ends with none computed
    (`engines/vibration-siesta-run.md` § 8; `engines/vibration-raman.md` § 3)."""
    return _h2_with_compute_ir_off(tmp_path_factory, "kept-none",
                                   compute_raman=True, raman_modes="range",
                                   raman_freq_min_cm1=9000.0,
                                   optical_mesh=[1, 1, 1])


def _judge(files):
    """What the viewer's own sentence, summary and done-rule, lifted from
    the shipped core -- its readers of a result whole and its done-rule
    (`support.spectra_page`) -- say of each of ``files``, run in Node
    (`support.node_esm.run_node`)."""
    from support.spectra_page import function_of, readers
    src = readers() + "\n" + function_of("allPhasesComplete")
    return run_node([], f"{src}\nconst files = {json.dumps(files)};\n"
                        "console.log(JSON.stringify(files.map(f => ({"
                        "sentence: _noSpectrumSentence(f), "
                        "summary: _irRouteLabel(f), "
                        "done: allPhasesComplete(f)}))));")


def _headings(files):
    """The heading the viewer's own `_renderHeading`, lifted from the
    shipped core with its readers of a result (`support.spectra_page`),
    writes over each of ``files``, asking the chart's own rule of the
    picture its modes make, the module imported by the path the page
    imports it by -- run in Node.  The sentence under the heading is
    `_judge`'s; its element is not on this page."""
    from support.spectra_page import CORE, constant, function_of, readers
    static = CORE.parents[2]
    src = "\n".join(
        [readers()]
        + [function_of(n) for n in ("_renderHeading", "_headingFor",
                                    "_chartModes")]
        + [constant("CHART_CHANNELS")])
    return run_node([], (
        "const state = { results: null };\n"
        "const els = { spectrumHeading: { textContent: 'Spectrum' },\n"
        "              spectrumControls: { hidden: false } };\n"
        + src + f"\nconst files = {json.dumps(files)};\nconst said = [];\n"
        "for (const f of files) {\n"
        "    state.results = f;\n"
        "    _renderHeading(f);\n"
        "    await _chartModuleOf();\n"
        "    await new Promise((r) => setTimeout(r, 0));\n"
        "    said.push(els.spectrumHeading.textContent);\n"
        "}\n"
        "console.log(JSON.stringify(said));"), static_root=static)


def test_the_sentence_names_the_case_and_the_viewer_waits_for_infrared(
        siesta_asked_nothing, siesta_range_kept_no_mode, real_water_linear,
        real_water_held, web_client, monkeypatch):
    # ...THE ONE PYSCF RUN ASKING NONE; AND A RUN ASKING ITS INFRARED ALONE:
    # mid-sweep, and before its first SCF.
    off = on_label_at(real_water_linear.attempt("freq"), ROLE_SPECTRA)
    mid_sweep = real_water_held.version_where(
        lambda d: d["phase_ir"] == "running")
    before_sweep = real_water_held.version_where(
        lambda d: d["phase_relaxation"] == "running")
    files = [spectra_served(web_client, monkeypatch, path) for path in (
        siesta_asked_nothing, off, mid_sweep, before_sweep,
        siesta_range_kept_no_mode)]
    # THE ONE READING, as the door answers it: whether the run asked, and
    # why a result carries none -- the page reads these.
    assert [f["infrared_asked"] for f in files] == [
        False, False, True, True, False], files
    assert "Compute IR intensities was off" in files[1]["infrared_absent"]
    assert "not computed its infrared yet" in files[2]["infrared_absent"]
    (siesta_off, off, mid_sweep, before_sweep, kept_none) = _judge(files)
    # the run asked for none, whichever engine: the same words
    for asked_none in (siesta_off, off):
        assert "not requested in this run" in asked_none["sentence"], \
            asked_none
    for mid in (mid_sweep, before_sweep):
        assert "still being computed" in mid["sentence"], mid
        assert mid["done"] is False, mid
    for asked_none in (siesta_off, off):
        assert asked_none["summary"] == "not requested", asked_none
    # mid-sweep the summary says what the sentence says (one reading)
    for mid in (mid_sweep, before_sweep):
        assert mid["summary"] == "being computed", mid
    # Compute IR off, Raman with no mode on -- its range keeping none: that,
    # and the Methods paragraph, said -- not the log
    assert "no infrared was requested in this run" in kept_none["sentence"]
    assert "no mode was on, so no optical calculation ran" \
        in kept_none["sentence"], kept_none
    assert (siesta_off["done"], off["done"], kept_none["done"]) == (True,) * 3
    # THE HEADING, the chart's own rule's picture: mode positions over each
    # file with no strength; a spectrum over the held water's finished
    # infrared.
    done = spectra_served(web_client, monkeypatch, on_label_at(
        real_water_held.attempt("freq"), ROLE_SPECTRA))
    assert _headings(files + [done]) == ["Mode positions"] * 5 + [
        "Spectrum"]


def test_a_run_with_every_call_left_out_is_still_served_its_weights(
        siesta_range_kept_no_mode, web_client, monkeypatch):
    """A run whose every optical call was left out must still be served its
    stage's weight column, or the page tells the person to raise a weight
    and offers nowhere to raise it (`web/spectra.md` § 3.4, *Where*: "when
    every call was left out"; `web/web-api.md`, the load's
    `raman_weights`).  The road's H2, its one mode below *Raman for*'s 9000
    cm⁻¹, no weight given: one column, `freq`, its mode at weight 0 from
    *Raman for*, left out, off."""
    served = spectra_served(web_client, monkeypatch,
                            siesta_range_kept_no_mode)
    stages = served["raman_weights"]["stages"]
    assert [s["stage"] for s in stages] == ["freq"], served["raman_weights"]
    assert [(m["index_1based"], m["weight"], m["weight_from"], m["state"],
             m["place"]) for m in stages[0]["modes"]] == [
        (1, 0.0, "Raman for", "left out", "off")], stages[0]["modes"]
