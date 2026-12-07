"""**The run history's Graph draws the folder's states** -- the run-history
view's commit graph (`web/projects.md` § 4; `execution/checkpointing.md`
§ 5, *The panel, and the routes*: *"the states as a list or as a graph drawn
from parentage"*), its library vendored and loaded the first time the Graph
is asked for, by the one loader of a vendored file (`lib/vendor-load.js`,
`web/runtime.md` § 3, *A vendored library, loaded when first needed*), its
lanes and type the sidebar's tokens (`ui-contract.md` § 2).

A GUARD.

THE SILENT FAILURE: the Graph a person switches to says *Graph viewer
unavailable* -- the vendored file not where it is asked for, or asked under
another global than the one it defines -- or draws nothing, a token its
palette asks for not on the page; the List beside it still shows every
state, so nothing else on the page says the graph is gone.
"""
from __future__ import annotations

import pytest

from support.sidebar import WAIT_MS, history_shown, walk_to

pytestmark = pytest.mark.e2e


@pytest.fixture
def flask_server(isolated_projects_root):
    """A server for this test, on the test's own projects tree -- the one
    its calculation is described in (`support.live_server.serve`)."""
    from support.live_server import serve
    with serve() as base_url:
        yield base_url


def test_the_graph_draws_a_dot_for_each_saved_state(page, flask_server,
                                                    calc_dir):
    """A calculation as `describe` leaves one (`calc_dir`), two states saved
    in it as the panel's routes save them (`Repo`, the one class under the
    panel and the CLI): *set up*, then -- its stage renamed by Task setup's
    Save (`support.road.ladder_edited`) -- *after the edit*.  The folder
    walked to in the sidebar, its run history brought forward by the filter
    bar's toggle, both states listed, the Graph tab clicked: the graph is an
    svg with one dot per state, each by the state's id, no *Graph viewer
    unavailable*, and no error on the page."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
    from playwright.sync_api import expect

    from molbuilder.checkpoint import Repo
    from support.road import ladder_edited

    repo = Repo(str(calc_dir))
    states = [repo.init()]
    assert ladder_edited({"removed": ["coarse"],
                          "added": [{"name": "afterwards"}]}, calc_dir)
    states.append(repo.save("after the edit"))
    assert all(states), states

    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"{flask_server}/molbuilder")
    walk_to(page, calc_dir)
    history_shown(page)
    # The List greets it, both states in it: the panel's reads have
    # landed before the view is switched.
    expect(page.locator(".ps-checkpoint-list-item")).to_have_count(
        len(states), timeout=WAIT_MS)

    page.locator("#ps-checkpoint-view-toggle").get_by_role(
        "tab", name="Graph").click()
    graph = page.locator("#ps-checkpoint-graph")
    advisory = page.locator("#ps-checkpoint-advisory")
    # The graph's one answer: its dots drawn, or the panel's line saying
    # why not.  The wait is bounded and its end swallowed -- a drawing
    # thrown away says neither -- so what is read below is what failed.
    try:
        page.wait_for_function(
            "() => !!document.querySelector('#ps-checkpoint-graph svg circle')"
            "      || !document.getElementById('ps-checkpoint-advisory')"
            "             .hidden", timeout=WAIT_MS)
    except PlaywrightTimeoutError:
        pass
    assert errors == [], errors
    said = advisory.inner_text() if advisory.is_visible() else ""
    assert "Graph viewer unavailable" not in said, said
    expect(graph).to_be_visible()
    dots = graph.locator("svg circle")
    expect(dots).to_have_count(len(states))
    assert sorted(dots.evaluate_all("cs => cs.map(c => c.id)")) == sorted(
        s.short for s in states)
