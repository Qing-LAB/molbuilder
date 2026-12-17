"""The bench-sweep inspector, end to end — a real sweep, in a real browser.

Contract: ``docs/web/bench-summary.md``.

Everything else about this feature is tested a layer down: the composition
in ``test_prep_bench_fold.py``, the route in ``test_api_bench_summary.py``,
the dispatch in ``tests/data/presenters.toml``'s rows.  What only a
browser can show is that the three meet: the page that mounts on a
sweep's ``job-set.json`` polls it, says when it last looked, keeps the
trajectory viewer's cadence and stops when it is disposed of.

So this file builds a REAL sweep with the real ``prep`` machinery and reads
the page.
"""
from __future__ import annotations

import pytest


from molbuilder.scheduler import Topology
from support.road import declare_bench, described, jobset, one_rank, road_tree


@pytest.fixture
def sweep(tmp_path, monkeypatch):
    """A prepared GPU sweep, nothing run: its folder, the `coarse` stage's
    benchmark container, whose ``job-set.json`` the Results tab opens.

    THE GPU IS THE PERSON'S, ON THE RUN CARD (`execution/gpu.md` § 1.1:
    *"`use_gpu` on the run card"*; G2: nothing derives it from the
    machine): the calculation's card states it, and *"whether the trials
    are a GPU family is … the bench's points for it, else the calculation's
    card"* (`generator.md` § 4.3a) -- the template holds no run setting
    (`task-setup.md` § 6.1).  THE MACHINE IS THIS ONE'S RECORD, one a100,
    where `jobset probe --write` puts it (`conftest.write_machine_record`);
    prep copies it into the calculation (`configuration.md` M-3)."""
    from conftest import write_machine_record
    write_machine_record(
        topology=Topology(sockets=1, cores_per_socket=4, gpus_per_node=1,
                          gpu_type="a100"))
    calc = described(road_tree(tmp_path, monkeypatch), name="JOB")
    one_rank(calc, use_gpu=True, diag_algorithm="ELPA-1STAGE", gpu_count=1)
    declare_bench(calc, {"mpi_np": [1, 2, 4], "omp_threads": [1, 2],
                         "gpu_count": [1]})
    r = jobset("prep", "bench", "coarse", "--bundle", calc, "--target", "this",
               "--np", "8", "--cpus-per-task", "8", "--no-sbatch")
    assert r.exit_code == 0, r.output
    return calc / "01_coarse" / "bench"


def _open(page, base, folder, *, before=""):
    """The Results tab bound to the sweep's ``folder`` as a person binds it
    (`support.sidebar.results_on`) -- a benchmark's folder opens its
    ``job-set.json`` (`runs._container_product`), which the picker announces
    with the server's answer for it and the tab's viewer mounts
    (`web/presenters.md` § 2) -- until the sweep's page is on screen.
    ``before`` runs ahead of every page script.  Returns the page's errors,
    collected as they come."""
    from support.sidebar import results_on
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    if before:
        page.add_init_script(before)
    results_on(page, base, folder)
    page.wait_for_selector(".bench-summary", timeout=15000)
    return errors


def _put_away(page):
    """The tab bound to a folder with nothing to show -- the projects root
    (`support.sidebar.reload_from`) -- so the picker announces nothing and
    the viewer disposes of the page on screen (`results/viewer.js`)."""
    from molbuilder.projects import projects_root
    from support.sidebar import reload_from
    reload_from(page, projects_root())


def test_the_sweeps_chart_exports_each_trials_numbers(page, real_h2_bench,
                                                       monkeypatch, tmp_path):
    """`web/results.md` § 1.2, `model/datafiles.md` § 9.7: the sweep's chart
    exports each trial's seconds per SCF iteration as the sweep's summary
    states it (`GET /api/bench/summary`, what the chart draws from), by the
    setting the sweep varies, that setting named in what was chosen -- on
    the real benchmark of two trials.

    It keeps Plotly's toolbar, less its picture button, the Export above it.

    THE SILENT FAILURE: a chart of category bars exporting nothing, or its
    numbers under another trial's setting; an Export over its toolbar."""
    import io
    import math
    import zipfile
    from conftest import point_the_one_door_at
    from molbuilder.postprocess import read_chart_data
    from support.road import served
    from support.live_server import serve
    from support.pages import chart_exported, export_clear_of_the_chart
    folder = real_h2_bench.bundle / "01_coarse" / "bench"
    point_the_one_door_at(real_h2_bench.tree.parent, monkeypatch.setenv)
    with serve() as base:
        _open(page, base, folder)
        box = page.locator(".bench-chart")
        export_clear_of_the_chart(box)
        path = chart_exported(page, box, "NetCDF", tmp_path)
        tables = chart_exported(page, box, "CSV", tmp_path)
    summary = served().get(
        f"/api/bench/summary?path={folder / 'job-set.json'}").get_json()
    # EACH CARD'S *ran with* says only what its other lines do not: no knob
    # it was asked, no fact of the node its machine line names, no value its
    # mismatch line shows (`web/bench-summary.md` § 3, *ran with*).
    from molbuilder.bench.result import asked_and_ran
    from molbuilder.wrapper_log import NODE_KEYS
    for t in summary["trials"]:
        elsewhere = ({ran for asked, ran in asked_and_ran()
                      if asked in t["knobs"]}
                     | set(NODE_KEYS) | set(t["mismatch"]))
        assert not elsewhere & set(t["effective"]), (t["label"],
                                                     t["effective"])
    data = read_chart_data(path)
    setting = data["attrs"]["chosen"]["setting"]
    assert setting in summary["varied"], (setting, summary["varied"])
    want = {str(t["point"][setting]): t["s_per_iter"]
            for t in summary["trials"]
            if isinstance(t.get("s_per_iter"), (int, float))}
    v = data["groups"]["scf_iteration_time_s"]["variables"]
    got = {}
    for labels, times in zip(v["bench_setting"]["data"],
                             v["scf_iteration_time_s"]["data"]):
        got.update({str(a): t for a, t in zip(labels, times)
                    if a and not math.isnan(t)})
    assert got == pytest.approx(want), (got, want)
    # ITS TABLES name each trial by its setting too.
    with zipfile.ZipFile(io.BytesIO(tables.read_bytes())) as z:
        table = next(n for n in z.namelist()
                     if n.endswith("scf_iteration_time_s/curve_curve_point.csv"))
        text = z.read(table).decode()
    assert all(label in text for label in want), (want, text[:300])


def test_the_page_says_when_it_last_looked(page, app_per_test, sweep):
    """B4's other half.  "The page is live, AND SAYS WHEN IT LAST LOOKED" --
    a sweep is watched precisely while it runs, so a silently stale verdict
    is worse than none."""
    _open(page, app_per_test, sweep)
    foot = page.locator(".bench-foot").inner_text().strip()
    # The words AND the clock reading they name -- not the server's
    # `measured` time the foot also carries.
    import re as _re
    assert _re.search(r"last looked \d{1,2}:\d{2}", foot), foot


def test_it_really_re_polls_and_stops_when_put_away(page, app_per_test,
                                                     sweep):
    """B4's first half: the page IS live, *"polled on the trajectory
    viewer's cadence (15 s)"* -- and put away, it stops and leaves nothing
    (the registry's dispose contract: a viewer that keeps polling after it
    is put away is the leak it exists to prevent).

    The declared cadence collapsed rather than waited through -- the
    presenter schedules through ``window.setTimeout``, so shortening the
    15 s schedules proves the loop re-arms without the test sitting
    through a real cadence.  THE CADENCE ITSELF is what armed the re-polls:
    each summary fetch made from inside a timer records that timer's delay,
    so a viewer that drifted off 15 s is seen re-polling at another.  A
    cycle is that short wait AND the server's answer, measured here at
    150-400 ms, so "stopped" is watched for five of the longest cycles seen
    while it ran, never less than 2 s: a watch shorter than one cycle sees
    a running loop as stopped.

    AND A LOOK THAT FAILS IS NOT THE END (B4, 2.69.9): the second look finds
    no server -- a restart, as the browser meets it -- and the sweep stays on
    screen, the failure said in its foot in the reader's words, and the next
    look comes on time.  Through 2.69.8 the page replaced the sweep with the
    error and stopped looking.

    MUTATIONS THIS MUST FAIL AGAINST: `POLL_MS` off 15 000 (the re-polls
    armed at another delay); a failed look that stops the loop, or that is
    not said.
    """
    errors = _open(page, app_per_test, sweep, before="""
        window.__starts = [];
        window.__armedBy = [];
        let firing = null;
        const realFetch = window.fetch;
        window.fetch = (...a) => {
            if (String(a[0]).includes('/api/bench/summary')) {
                window.__starts.push(performance.now());
                window.__armedBy.push(firing);
                // THE SECOND LOOK FINDS NO SERVER.
                if (window.__starts.length === 2)
                    return Promise.reject(new TypeError('Failed to fetch'));
            }
            return realFetch(...a);
        };
        window.__failedSaid = [];
        new MutationObserver(() => {
            const f = document.querySelector('.bench-failed');
            if (f) window.__failedSaid.push(f.textContent);
        }).observe(document, {subtree: true, childList: true,
                              characterData: true});
        const realTimeout = window.setTimeout;
        window.setTimeout = (fn, ms, ...r) => realTimeout(
            typeof fn !== 'function' ? fn : (...x) => {
                firing = ms;
                try { return fn(...x); } finally { firing = null; }
            },
            ms === 15000 ? 40 : ms, ...r);""")
    page.wait_for_function("() => window.__starts.length >= 3", timeout=10000)
    said = page.evaluate("() => window.__failedSaid")
    assert any("failed" in t and "could not reach the server" in t
               for t in said), (
        f"the failed look was not said in the sweep's foot: {said}")
    assert page.locator(".bench-summary").count() == 1, (
        "the sweep left the screen after a look that failed")
    armed = page.evaluate("() => window.__armedBy")
    assert 15000 in armed, (
        "no re-poll was armed on the trajectory viewer's 15 s cadence "
        f"(bench-summary.md B4); the summary fetches were armed by {armed}")
    starts = page.evaluate("() => window.__starts")
    cycle_ms = max(b - a for a, b in zip(starts, starts[1:]))
    _put_away(page)
    page.wait_for_selector(".bench-summary", state="detached", timeout=15000)
    before = page.evaluate("() => window.__starts.length")
    page.wait_for_timeout(max(2000, 5 * cycle_ms))
    assert page.evaluate("() => window.__starts.length") == before, (
        "it kept polling after it was put away")
    assert page.locator(".bench-summary").count() == 0
    assert not errors, errors
