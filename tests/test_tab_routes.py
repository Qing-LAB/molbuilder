"""Tab routing contract — canonical paths + the tab line.

Pins `docs/web/tabs.md` § 1:

  * `/molbuilder`, `/structure-optimization`,
    `/spectrum-calculation`, `/transport-calculation`, `/results`
    each render their tab's template and return 200.

  * `/` redirects to the first tab in `TABS`.

  * The tab line on every page, as § 1 states it (the test's own copy of
    § 1): the page's group, the menu of groups each holding its tabs, the
    ribbon of the group's tabs with the page lit and current, JupyterLab
    set apart.
"""
from __future__ import annotations

import re

import pytest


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
def test_canonical_path_renders(web_client, path, expected_in_body):
    """Each canonical path must return 200 and render the expected
    template body."""
    r = web_client.get(path)
    assert r.status_code == 200, (
        f"{path!r} returned {r.status_code}; expected 200"
    )
    body = r.get_data(as_text=True)
    assert expected_in_body in body, (
        f"{path!r} body missing expected marker {expected_in_body!r}"
    )


def test_root_redirects_to_first_tab(web_client):
    """The bare ``/`` 302-redirects to whichever path is FIRST in
    ``molbuilder.web.tabs.TABS`` — no hard-coded path here so a
    tab reorder picks up the new first tab automatically."""
    from molbuilder.web.tabs import TABS
    expected = TABS[0]["path"]
    r = web_client.get("/")
    assert r.status_code == 302, (
        f"/ returned {r.status_code}; expected 302 to {expected}"
    )
    assert r.headers["Location"].endswith(expected), (
        f"/ redirected to {r.headers.get('Location')!r}; "
        f"expected {expected!r}"
    )


# --------------------------------------------------------------------- #
#  The tab line — its two stages, in order                              #
# --------------------------------------------------------------------- #


#: THE TAB LINE as `web/tabs.md` § 1 states it, in its order: each group's
#: name and its tabs; then the tab set apart at the line's right end.
_GROUPS = [
    ("Science", [("/molbuilder", "Molbuilder"),
                 ("/structure-optimization", "Structure optimization"),
                 ("/spectrum-calculation", "Spectrum calculation"),
                 ("/transport-calculation", "Transport calculation")]),
    ("Tasks", [("/task-setup", "Task setup"), ("/jobs", "Jobs")]),
    ("Information", [("/results", "Results"),
                     ("/this-machine", "This machine"),
                     ("/documents", "Documents")]),
]
_ASIDE = ("/jupyternb", "JupyterLab")


def _line_on(page_path):
    """The line § 1 draws on ``page_path``, in its order: the first stage's
    head, the page's group (the first group on JupyterLab's page); the menu
    of groups, each holding its tabs, the page's group and the page lit;
    the ribbon of the group's tabs, the page lit and current; JupyterLab at
    the right end, lit and current on its page."""
    here = next((name for name, tabs in _GROUPS
                 if page_path in [path for path, _ in tabs]), _GROUPS[0][0])
    drawn = [("head", here)]
    for name, tabs in _GROUPS:
        drawn.append(("group", name, name == here))
        drawn += [("menu", path, label, path == page_path, False)
                  for path, label in tabs]
    drawn += [("ribbon", path, label, path == page_path, path == page_path)
              for name, tabs in _GROUPS if name == here for path, label in tabs]
    path, label = _ASIDE
    drawn.append(("aside", path, label, path == page_path, path == page_path))
    return drawn


def _line_drawn(body):
    """The line as a page draws it: each head, group, and link of the nav in
    document order, by what the person meets -- its kind, where it goes, its
    words, whether it is lit, whether it is the page they are on.  A ribbon
    drawn hidden is not met: JupyterLab's page draws every group's, the
    first group's shown (`web/jupyter.md` § 4.4).

    NOTE: the regex relies on each head, group and link holding plain text
    only (no nested ``<svg>`` icons etc.)."""
    nav = body[body.index('<nav class="app-tabs"'):]
    nav = nav[:nav.index("</nav>")]
    nav = re.sub(r'<div class="app-tabs__ribbon"[^>]*\bhidden\b.*?</div>', "",
                 nav, flags=re.S)
    drawn = []
    for tag, attrs, words in re.findall(
            r"<(summary|button|a)\b([^>]*)>([^<]*)<", nav):
        classes = re.search(r'class="([^"]*)"', attrs).group(1).split()
        lit = "is-active" in classes
        if tag == "summary":
            drawn.append(("head", words.strip()))
            continue
        if tag == "button":
            drawn.append(("group", words.strip(), lit))
            continue
        kind = ("menu" if "app-tabs__item" in classes
                else "aside" if "app-tab--aside" in classes else "ribbon")
        drawn.append((kind, re.search(r'href="([^"]+)"', attrs).group(1),
                      words.strip(), lit, 'aria-current="page"' in attrs))
    return drawn


@pytest.mark.parametrize("page_path", [path for _, tabs in _GROUPS
                                       for path, _ in tabs] + [_ASIDE[0]])
def test_the_tab_line_is_its_groups_menus_the_open_one_naming_the_page(
        web_client, page_path):
    """`web/tabs.md` § 1: one line in two stages -- the page's group, whose
    head opens the menu of groups, each holding its tabs; then the group's
    tabs, the page lit and current; JupyterLab set apart at the right end.

    MUTATION THIS MUST FAIL AGAINST: the line drawn flat, every tab a link
    of the line (2.117.0's); a group or a tab missing from the menu; the
    ribbon holding another group's tabs; the page open not lit, or not
    marked current; JupyterLab inside the menu."""
    body = web_client.get(page_path).get_data(as_text=True)
    assert _line_drawn(body) == _line_on(page_path), (
        f"{page_path!r}: the tab line is not the one § 1 states")


def test_every_page_hands_its_scripts_the_typed_command(web_client):
    """`execution/job-system.md` § 5.3: every page's head carries
    molbuilder's command as a person types it -- the server's one spelling,
    `identity.PROG` -- which its scripts read (`molbuilder.typed`) rather
    than spelling it.  Every tab, and the notebook's and This machine's."""
    import html
    from support.road import TYPED
    from molbuilder.web.tabs import TABS
    for path in [t["path"] for t in TABS] + ["/jupyternb", "/this-machine"]:
        r = web_client.get(path)
        assert r.status_code == 200, (path, r.status_code)
        found = re.search(r'<meta name="molbuilder-typed" content="([^"]*)">',
                          r.get_data(as_text=True))
        assert found, path
        assert html.unescape(found.group(1)) == TYPED, (path, found.group(1))


@pytest.mark.parametrize("kind", ["dna", "rna"])
def test_a_nucleic_panel_offers_minimize_by_the_backends_that_do(web_client, kind):
    """`web/tabs.md` § 2, `engines/builders.md` § 4: the DNA and RNA panels
    offer the Minimize box (``<kind>-minimize``, the id the panel's wiring
    reads), its hover naming the backends that offer it in the menu's
    words, from their declarations (`backends.minimizing_backends`).  THE
    SILENT FAILURE: the box missing, or under an id the click never reads."""
    from molbuilder.builders.backends import BACKENDS, minimizing_backends
    html = web_client.get("/molbuilder").get_data(as_text=True)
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
def test_an_engine_strip_is_drawn_from_the_tables(web_client, path, kind):
    """`execution/architecture.md` § 3.3, `web/spectra.md` § 5: a kind's
    engine strip is the tables' -- one tab per engine that runs the kind, in
    its word for the kind (`kind_table.engine_tabs`) -- and the Spectrum
    page selects the engine that computes in free space, a molecule's.
    THE SILENT FAILURE: a page's own hand-placed tabs and words, drifting
    from the engine and kind tables."""
    from molbuilder.engine_table import engine, engines
    from molbuilder.kind_table import kind as kind_of
    body = web_client.get(path).data.decode()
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
