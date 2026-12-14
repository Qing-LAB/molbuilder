"""Tab routing contract — canonical paths + nav bar.

Pins the routing contract from `docs/web/tabs.md` § 3:

  * `/molbuilder`, `/structure-optimization`,
    `/spectrum-calculation`, `/transport-calculation`, `/results`
    each render their tab's template and return 200.

  * `/` redirects to the first tab in `TABS`.

  * The nav bar on every canonical page shows every tab in the
    documented order with the correct active-tab marker.
"""
from __future__ import annotations

import re

import pytest


@pytest.fixture
def web():
    """Flask test client with default config (no auth, no projects
    root); enough to render templates and follow redirects."""
    from molbuilder.web.app import create_app
    return create_app(config={}).test_client()


# --------------------------------------------------------------------- #
#  Canonical routes — each renders its expected template                #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("path,expected_in_body", [
    ("/molbuilder",              "molview-host"),
    ("/structure-optimization",  "load-from-sidebar-btn"),
    ("/spectrum-calculation",    "send-to-task-setup"),
    ("/transport-calculation",   "Transport calculation"),
    ("/results",                 "results-current-file"),
])
def test_canonical_path_renders(web, path, expected_in_body):
    """Each canonical path must return 200 and render the expected
    template body."""
    r = web.get(path)
    assert r.status_code == 200, (
        f"{path!r} returned {r.status_code}; expected 200"
    )
    body = r.get_data(as_text=True)
    assert expected_in_body in body, (
        f"{path!r} body missing expected marker {expected_in_body!r}"
    )


def test_root_redirects_to_first_tab(web):
    """The bare ``/`` 302-redirects to whichever path is FIRST in
    ``molbuilder.web.tabs.TABS`` — no hard-coded path here so a
    tab reorder picks up the new first tab automatically."""
    from molbuilder.web.tabs import TABS
    expected = TABS[0]["path"]
    r = web.get("/")
    assert r.status_code == 302, (
        f"/ returned {r.status_code}; expected 302 to {expected}"
    )
    assert r.headers["Location"].endswith(expected), (
        f"/ redirected to {r.headers.get('Location')!r}; "
        f"expected {expected!r}"
    )


# --------------------------------------------------------------------- #
#  Nav bar — every canonical page shows the whole nav, in order         #
# --------------------------------------------------------------------- #


# The expected (path, label) pairs come from the same TABS list the
# header iterates over — reordering or renaming a tab in tabs.py
# updates BOTH the rendered nav and this test in one place.
def _expected_nav_links():
    from molbuilder.web.tabs import TABS
    return [(t["path"], t["label"]) for t in TABS]


_EXPECTED_NAV_LINKS = _expected_nav_links()


@pytest.mark.parametrize("page_path", [p for p, _ in _EXPECTED_NAV_LINKS])
def test_nav_bar_lists_every_tab_in_order(web, page_path):
    """Every tab page renders the same bar, in the same order, with the
    same labels.  A regression that drops a tab or reorders them surfaces
    here.

    NOTE: the regex relies on each ``<a class="app-tab">`` containing
    only plain-text label content (no nested ``<svg>`` icons etc.).
    If a future change adds nested HTML inside the tab anchors, switch
    to ``lxml.html`` parsing rather than relaxing this assertion."""
    body = web.get(page_path).get_data(as_text=True)
    # Find every <a class="app-tab ..."> link in body order.
    found = re.findall(
        r'<a[^>]*href="([^"]+)"[^>]*class="app-tab[^"]*"[^>]*>([^<]+)</a>',
        body,
    )
    assert found == _EXPECTED_NAV_LINKS, (
        f"{page_path!r} nav links do not match the contract.\n"
        f"  expected: {_EXPECTED_NAV_LINKS}\n"
        f"  got:      {found}"
    )


@pytest.mark.parametrize("page_path,expected_active_href", [
    ("/molbuilder",              "/molbuilder"),
    ("/structure-optimization",  "/structure-optimization"),
    ("/spectrum-calculation",    "/spectrum-calculation"),
    ("/transport-calculation",   "/transport-calculation"),
    ("/results",                 "/results"),
])
def test_canonical_page_marks_its_own_tab_active(
        web, page_path, expected_active_href):
    """Each canonical page must mark exactly one tab as is-active,
    and it must be its own tab."""
    body = web.get(page_path).get_data(as_text=True)
    # Every link with is-active class.
    active = re.findall(
        r'<a[^>]*href="([^"]+)"[^>]*class="[^"]*is-active[^"]*"',
        body,
    )
    assert active == [expected_active_href], (
        f"{page_path!r} expected only {expected_active_href!r} active; "
        f"got {active!r}"
    )


def test_every_page_hands_its_scripts_the_typed_command(web):
    """`execution/job-system.md` § 5.3: every page's head carries
    molbuilder's command as a person types it -- the server's one spelling,
    `identity.PROG` -- which its scripts read (`molbuilder.typed`) rather
    than spelling it.  Every tab, and the notebook's and This machine's."""
    import html
    from support.road import TYPED
    from molbuilder.web.tabs import TABS
    for path in [t["path"] for t in TABS] + ["/jupyternb", "/this-machine"]:
        r = web.get(path)
        assert r.status_code == 200, (path, r.status_code)
        found = re.search(r'<meta name="molbuilder-typed" content="([^"]*)">',
                          r.get_data(as_text=True))
        assert found, path
        assert html.unescape(found.group(1)) == TYPED, (path, found.group(1))


@pytest.mark.parametrize("kind", ["dna", "rna"])
def test_a_nucleic_panel_offers_minimize_by_the_backends_that_do(web, kind):
    """`web/tabs.md` § 2, `engines/builders.md` § 4: the DNA and RNA panels
    offer the Minimize box (``<kind>-minimize``, the id the panel's wiring
    reads), its hover naming the backends that offer it in the menu's
    words, from their declarations (`backends.minimizing_backends`).  THE
    SILENT FAILURE: the box missing, or under an id the click never reads."""
    from molbuilder.builders.backends import BACKENDS, minimizing_backends
    html = web.get("/molbuilder").get_data(as_text=True)
    box = re.search(r'<label[^>]*title="([^"]*)"[^>]*>\s*<input id="' + kind
                    + r'-minimize" type="checkbox">\s*<span>Minimize</span>',
                    html)
    assert box, kind
    offered = ", ".join(BACKENDS[name] for name in minimizing_backends())
    assert f"offered by {offered}" in box.group(1)



@pytest.mark.parametrize("path, kind", [
    ("/structure-optimization", "optimization"),
    ("/spectrum-calculation", "vibration"),
])
def test_an_engine_strip_is_drawn_from_the_tables(web, path, kind):
    """`execution/architecture.md` § 3.3, `web/spectra.md` § 5: a kind's
    engine strip is the tables' -- one tab per engine that runs the kind, in
    its word for the kind (`kind_table.engine_tabs`) -- and the Spectrum
    page selects the engine that computes in free space, a molecule's.
    THE SILENT FAILURE: a page's own hand-placed tabs and words, drifting
    from the engine and kind tables."""
    from molbuilder.engine_table import engine, engines
    from molbuilder.kind_table import kind as kind_of
    body = web.get(path).data.decode()
    tabs = re.findall(r'<button class="tab-btn"[^>]*aria-selected="(\w+)"'
                      r'[^>]*data-tab="(\w+)"[^>]*>([^<]*)</button>', body)
    rec = kind_of(kind)
    running = [e for e in engines() if e in rec.engines]
    assert [(name, label) for _, name, label in tabs] == [
        (e, rec.engine_label(e)) for e in running], tabs
    selected = [name for sel, name, _ in tabs if sel == "true"]
    want = (next(e for e in running if engine(e).free_space)
            if kind == "vibration" else running[0])
    assert selected == [want], tabs
