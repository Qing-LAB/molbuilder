"""The Jobs tab's page, under node -- the launch offered where a step row
carries it, the list read on opening, on Refresh and after an act, and
Stop's two clicks (`web/tabs.md` § 4a; `web/ui-contract.md` § 11).

These run the page as the app serves it: `/jobs`'s markup on jsdom, its
classic scripts, then the sidebar's module and the page's own
(`jobs/page.js`), every request answered by the app serving the tree
(`support.node_esm.served`) -- a calculation `molbuilder describe` wrote and
prep prepared, runs left in the background by the terminal's launch.  A
person's moves are the page's own: a folder picked in the sidebar, a button
clicked.

THE PAGE'S CLOCK is node's mock clock (`node:test`), the one named need of
timing (`process/testing.md` § 3b(2)): Refresh rests thirty seconds after
each read, so its seconds are passed by the test, never waited.  The page's
other waits are its requests', each answered whole (``quiet()``).
"""
from __future__ import annotations

import json
import os
import signal
from contextlib import contextmanager

import pytest

from support.node_esm import LIB, STATIC
from support.road import (a_machine_with_queues, a_supervisor_here,
                          described, jobset, left_in_the_background,
                          prep_groups, prepared_here, road_tree, two_queues,
                          until)

#: THE PAGE'S CLOCK AND ITS QUIET: ``clock(ms)`` passes ``ms`` of the page's
#: mock clock -- every pause and every repeating timer it set runs as it
#: falls due, so a timer of either kind is seen -- then waits until
#: it is ``quiet()``: no request of it on the wire, its work after each
#: answer done; ``seconds(n)``, ``n`` seconds passed one by one, as a pause
#: set each second falls due.  ``turn()``, one turn of node's loop;
#: ``reads()``, how many times the page has asked for the list.
_CLOCK = r"""
const { mock } = await import("node:test");
mock.timers.enable({ apis: ["setTimeout", "setInterval"] });
const turn = () => new Promise((r) => setImmediate(r));
async function quiet() {
  for (let calm = 0; calm < 3; ) {
    await turn();
    calm = __inflight ? 0 : calm + 1;
  }
}
async function clock(ms) { mock.timers.tick(ms); await quiet(); }
async function seconds(n) { for (let i = 0; i < n; i++) await clock(1000); }
const reads = () => __calls.filter(
  (c) => c.method === "GET" && c.url === "/api/jobs").length;
"""

#: What a person reads and does on the page.
_PERSON = r"""
const $ = (id) => document.getElementById(id);
// THE BUTTONS each launch row draws, by its group: their labels.
const offered = () => [...$("jobs-steps").querySelectorAll(".jobs-row")]
  .map((r) => ({ group: r.dataset.group,
                 buttons: [...r.querySelectorAll("button")]
                   .map((b) => b.textContent),
                 lines: (r.querySelector("pre") || {}).textContent || "" }));
// THE JOBS LISTED, top to bottom, by their ids.
const listed = () => [...$("jobs-mine").querySelectorAll(".jobs-row")]
  .map((r) => r.dataset.job);
// A JOB'S STOP, clicked, and what it asked answered.
async function stop(id) {
  document.querySelector(`button[data-act="stop"][data-job="${id}"]`).click();
  await quiet();
}
// REFRESH, clicked, and the list it asked for answered.
async function refresh() { $("jobs-refresh").click(); await quiet(); }
"""


def _opened(folder: str = "") -> str:
    """The page opened on ``folder``, picked in this tab's sidebar before
    (the sidebar's own writer, `projects/state.js` ``setShared``) -- none,
    the folder unpicked -- and every request of its start answered."""
    pick = (f"(await import({json.dumps((LIB / 'projects' / 'state.js').as_uri())}))"
            f".setShared({json.dumps(folder)}, '');\n" if folder else "")
    return (pick
            + f"await import({json.dumps((LIB / 'projects' / 'projects-sidebar.js').as_uri())});\n"
            + f"await import({json.dumps((STATIC / 'jobs' / 'page.js').as_uri())});\n"
            + "await quiet();\n")


def _on_the_page(base: str, script: str, *, folder: str = "",
                 before: str = ""):
    """``script`` run on the Jobs tab under node -- ``before`` run ahead of
    the page's start -- the page as the app at ``base`` serves it, opened
    on ``folder``; what ``script`` prints is the answer."""
    from support.node_esm import run_node, served, served_page
    page, classic = served_page(base, "/jobs")
    return run_node(classic, _PERSON + before + _opened(folder) + script,
                    globals_js=served(base) + _CLOCK, static_root=STATIC,
                    storage=True, dom=page, timeout=120)


def _ready_here(tmp_path, monkeypatch):
    """A group ready to launch on a machine whose record names queues."""
    a_machine_with_queues(tmp_path, monkeypatch, two_queues())
    bundle = described(road_tree(tmp_path, monkeypatch), allocation={
        "domain": "debug", "time": "0-00:10:00", "mem": "8G"})
    prep_groups(bundle, 1)
    return bundle


def _failed_here(tmp_path, monkeypatch):
    """A stage that failed here: `coarse` launched at a terminal, its run
    failed at its activation -- on a machine whose record names no
    queue."""
    calc, _run, _names = prepared_here(tmp_path, monkeypatch, "false")
    r = jobset("launch", "task", "--stage", "coarse", "--bundle", calc,
               "--mode", "direct", "--foreground", "--yes")
    assert r.exit_code == 1, r.output
    return calc


def _set_to_another_machine(tmp_path, monkeypatch):
    """A group prepared for a machine called `sol` -- a workstation's
    record, named -- from here."""
    from conftest import write_machine_record
    from support.machines import WORKSTATION
    bundle = described(road_tree(tmp_path, monkeypatch))
    write_machine_record(name="sol", scheduler=WORKSTATION)
    prep_groups(bundle, 1, target="sol")
    return bundle


#: (the calculation, the buttons its group 1 is offered, a line its row
#: shows, what its first button's click asks the plan of)
_FOLDERS = [
    (_ready_here, ["Run here", "Submit"], "--mode submit", {"group": 1}),
    (_failed_here, ["Run here"], "--stage coarse", {"stage": "coarse"}),
    (_set_to_another_machine, [], "# runs directly on sol", None),
]

#: GROUP 1'S FIRST BUTTON, clicked where it has one; then its rows, and
#: what each plan asked of the launch route named.
_CLICKED = r"""
const rows = offered();
const first = $("jobs-steps").querySelector('.jobs-row[data-group="1"] button');
if (first) { first.click(); await quiet(); }
const asked = __calls
  .filter((c) => c.method === "POST" && c.url === "/api/jobs/launch")
  .map((c) => ({ group: c.body.group ?? null, stage: c.body.stage ?? null }));
console.log(JSON.stringify({ rows, asked }));
"""


@pytest.mark.parametrize("made,buttons,line,named", _FOLDERS,
                         ids=["ready here", "a stage that failed here",
                              "set to another machine"])
def test_the_launch_card_offers_a_launch_only_where_the_row_carries_its_modes(
        app_at, tmp_path, monkeypatch, made, buttons, line, named):
    """The Launch card offers Run here and Submit only where the folder's
    step rows carry them, so a calculation prepared for another machine is
    never run on this one by a click (`web/tabs.md` § 4a; `job-system.md`,
    *The next step*).  A row offered nothing shows its words and the lines
    to type, which say where it runs; a click asks the plan of what the
    row's line launches -- a failed stage by its name, as `launch task
    --stage S` does, else the group."""
    bundle = made(tmp_path, monkeypatch)
    a_supervisor_here(monkeypatch)
    got = _on_the_page(app_at, _CLICKED, folder=str(bundle))
    one = next(r for r in got["rows"] if r["group"] == "1")
    assert one["buttons"] == buttons, got
    assert line in one["lines"], got
    assert got["asked"] == ([{**{"group": None, "stage": None}, **named}]
                            if named else []), got


#: What the person sees, step by step: the reads the page has made, and
#: whether Refresh is resting -- and its label once, 29 seconds into a rest.
_RESTS = r"""
const r = $("jobs-refresh");
const seen = [];
const look = (when) => seen.push([when, reads(), r.disabled]);
look("opened");
await seconds(60);
look("a minute later");
await refresh();
look("refreshed");
await seconds(29);
look("29 s later");
const label = r.textContent;
await seconds(1);
look("30 s later");
await refresh();
await seconds(15);
document.querySelector('button[data-act="notify"]').click(); await quiet();
look("its messages switched, 15 s into the rest");
await seconds(20);
look("20 s after the act");
await seconds(10);
look("30 s after the act");
console.log(JSON.stringify({ seen, label }));
"""


def test_the_list_is_read_on_opening_on_refresh_and_after_an_act_never_on_a_timer(
        app_at, tmp_path, monkeypatch):
    """The Jobs list is read when the tab opens, on Refresh and at once
    after each act, never on a timer, and Refresh rests thirty seconds after
    each read (`web/tabs.md` § 4a; the person, 2026-12-28: "can we add
    "refresh button" so that we don't need automatic refresh to overload
    the server?"; "and we limit the refresh button to be 30 sec timeout so
    user won't be able to click it too often?") -- so a tab left open never
    asks the server on its own, and clicks never come faster than the rest.
    Opened, a minute passes and it has read once; Refresh, clicked, reads
    once, rests -- its seconds left on it -- and is offered again after
    thirty seconds; a job's messages switched fifteen seconds into a rest
    read the list at once, and the rest starts again."""
    bundle, _run, _names = prepared_here(tmp_path, monkeypatch, "sleep 60;")
    a_supervisor_here(monkeypatch)
    with left_in_the_background("task", "--stage", "coarse", "--bundle",
                                bundle):
        got = _on_the_page(app_at, _RESTS)
    assert got["seen"] == [
        ["opened", 1, True],
        ["a minute later", 1, False],
        ["refreshed", 2, True],
        ["29 s later", 2, True],
        ["30 s later", 2, False],
        ["its messages switched, 15 s into the rest", 4, True],
        ["20 s after the act", 4, True],
        ["30 s after the act", 4, False],
    ], got
    assert "1 s" in got["label"], got


@contextmanager
def _two_runs_here(tmp_path, monkeypatch):
    """Two calculations' runs left in the background here, each a script
    that sleeps: ``(the first's bundle and job, the second's)``, each run
    killed and reaped on the way out."""
    from molbuilder.joblist import every
    first, _r, _n = prepared_here(tmp_path, monkeypatch, "sleep 60;",
                                  name="H2first")
    second, _r, _n = prepared_here(tmp_path, monkeypatch, "sleep 60;",
                                   name="H2second")
    words = ("task", "--stage", "coarse", "--bundle")
    with left_in_the_background(*words, first) as one:
        # THE SECOND'S JOB is the one its own launch added.
        r = jobset("launch", *words, second, "--mode", "direct", "--yes")
        other = [j for j in every() if j.id != one.id]
        try:
            assert r.exit_code == 0 and len(other) == 1, (r.output, other)
            yield (first, one), (second, other[0])
        finally:
            for job in other:
                try:
                    os.killpg(job.pid, signal.SIGKILL)
                    os.waitpid(job.pid, 0)
                except (ProcessLookupError, ChildProcessError):
                    pass


#: The upper row's run killed outright and gone -- a process its parent has
#: not reaped is gone (`joblist.started_of`) -- then Refresh, past its rest,
#: twice: the first read finds it ended and shows it once; the second, held
#: on the wire, will list it no more.
_UPPER_ENDS = r"""
process.kill(-JOBS[listed()[0]], "SIGKILL");
const { readFileSync } = await import("node:fs");
for (;;) {
  let state = "";
  try {
    const raw = readFileSync(`/proc/${JOBS[listed()[0]]}/stat`, "utf8");
    state = raw.slice(raw.lastIndexOf(")") + 2).split(" ")[0];
  } catch (_e) { break; }
  if (state === "Z") break;
  await turn();
}
await seconds(30); await refresh();
await seconds(30);
__hold((c) => c.method === "GET" && c.url === "/api/jobs");
await refresh();
"""

#: (the person's moves, which runs are still going after -- each by its
#: place in the list as the page first showed it -- and what each
#: calculation's ledger gained, top to bottom: (decision, answer))
_CLICKS = [
    ("one click", "await stop(listed()[0]);",
     [True, True], [[], []]),
    ("armed, a read moves its row, clicked again",
     "const lower = listed()[1];\n" + _UPPER_ENDS
     + "await stop(lower);\n__release(); await quiet();\n"
       "await stop(lower);",
     [False, False], [[], [("question", "yes"), ("stopped", None)]]),
    ("armed, another click, clicked again",
     "const id = listed()[0];\n"
     "await stop(id);\n"
     "$('jobs-list-card').click(); await quiet();\n"
     "await stop(id);",
     [True, True], [[], []]),
]


@pytest.mark.parametrize("moves,going,gained", [c[1:] for c in _CLICKS],
                         ids=[c[0] for c in _CLICKS])
def test_stop_acts_on_its_second_click_on_the_job_it_was_armed_on(
        app_at, tmp_path, monkeypatch, moves, going, gained):
    """Stop acts on its second click, on the job it was armed on, and on
    nothing after another click, so a misclick or a row moved by a read
    never stops the wrong run (`ui-contract.md` § 11; `web/tabs.md` § 4a).
    One click stops nothing; armed on the lower of two runs while a read is
    on its way, the upper one ending and that read leaving it off the list,
    the second click stops the run it was armed on, its ledger the
    question, its *yes* and the stop; armed, then another click, the next
    click on Stop arms it again."""
    from molbuilder.jobset import ledger
    from molbuilder.joblist import going_here
    a_supervisor_here(monkeypatch)
    with _two_runs_here(tmp_path, monkeypatch) as ((first, one),
                                                  (second, other)):
        bundles = {one.id: first, other.id: second}
        jobs = {one.id: one, other.id: other}
        before = {b: len(ledger.read(b)) for b in bundles.values()}
        pids = json.dumps({j.id: j.pid for j in jobs.values()})
        order = _on_the_page(
            app_at,
            f"const top = listed();\n{moves}\n"
            "console.log(JSON.stringify(top));",
            before=f"const JOBS = {pids};\n")
        for place, job_id in enumerate(order):
            if not going[place]:
                until(lambda: going_here(jobs[job_id]) is False, within=15,
                      what=f"{job_id} gone")
        assert [bool(going_here(jobs[i])) for i in order] == going, order
        assert [[(e["decision"], e.get("answer"))
                 for e in ledger.read(bundles[i])[before[bundles[i]]:]]
                for i in order] == gained, order
