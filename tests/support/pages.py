"""The pages the app serves, as the browser receives them -- for a test that
reads what was served rather than the templates it was rendered from --
what a page's request is served of a result (:func:`spectra_served`, the
answer whole :func:`spectra_answered`), a
person signed in as the login stores them (:func:`signed_in`), a
server sentence as a page draws it (:func:`drawn`), the words on a box
(:func:`label_of`), what a chart's own
Export hands over (:func:`chart_exported`), where it stands beside the
chart's toolbar (:func:`export_clear_of_the_chart`), the one save-where
question answered (:func:`where_and_name_answered`), which points' folders
an answer opened (:func:`points_opened`), a line of a
result's run summary as shown (:func:`summary_said`), and each axis title
of a chart as drawn against its panel (:func:`axis_titles_fitted`,
:func:`titles_out`)."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from support.tooling import PageTimeout


def chart_exported(page, box, form: str, to) -> Path:
    """WHAT A CHART'S OWN EXPORT HANDS OVER (`web/results.md` § 1.2): the
    Export button in ``box`` -- a locator of the chart's box, or of the wrap
    around a sealed chart -- opened and
    ``form`` (``PNG``, ``SVG``, ``NetCDF``, ``CSV``) pressed, as a person
    presses them; the download saved in ``to`` under the name it was handed
    over with, its path answered."""
    box.locator(".chart-export-open").click()
    try:
        with page.expect_download(timeout=120000) as got:
            box.locator(".chart-export-items").get_by_role(
                "button", name=form, exact=True).click()
    except PageTimeout:
        said = box.locator(".chart-export-said").inner_text()
        raise AssertionError(f"{form}: no download; the chart's Export "
                             f"said {said!r}") from None
    saved = Path(to) / got.value.suggested_filename
    got.value.save_as(saved)
    return saved


def export_clear_of_the_chart(box) -> None:
    """WHERE A CHART'S OWN EXPORT STANDS (`web/results.md` § 1.2): the chart
    in ``box`` -- a locator of its box, or of the wrap around a sealed chart
    -- keeps Plotly's toolbar, its buttons the view's alone -- zoom, pan and
    reset among them, no picture, no share, nothing that leaves the page;
    and the Export button sits above the drawing, so it covers neither the
    toolbar nor anything the chart draws."""
    box.locator(".chart-export-open").wait_for(timeout=60000)
    box.locator(".modebar-btn").first.wait_for(state="attached", timeout=60000)
    titles = box.locator(".modebar-btn").evaluate_all(
        "bs => bs.map(b => b.getAttribute('data-title'))")
    assert {"Zoom", "Pan", "Reset axes"} <= set(titles) <= {
        "Zoom", "Pan", "Zoom in", "Zoom out", "Autoscale", "Reset axes"}, titles
    # The toolbar is inside the drawing's container, so above the one is
    # above the other.
    export = box.locator(".chart-export-open").bounding_box()
    drawing = box.locator(".svg-container").first.bounding_box()
    assert export["y"] + export["height"] <= drawing["y"] + 0.5, (
        export, drawing)


def axis_titles_drawn(plot: str) -> str:
    """EACH Y-AXIS TITLE AS DRAWN on the chart ``plot`` names (a selector of
    the library's own surface): the title's words as the surface holds them,
    its panel -- the top and the height the library drew its axis at, in
    the coordinates of the picture it drew (its first ``svg``) -- and the
    box its text takes, in the page's pixels, the top panel first; and the
    chart's left edge.  A page script, for `page.evaluate`."""
    return """() => {
    const el = document.querySelector(%s);
    const L = el && el._fullLayout;
    const svg = el && el.querySelector('svg.main-svg');
    if (!L || !svg) return null;
    const box = el.getBoundingClientRect();
    const drawn = svg.getBoundingClientRect();
    return { left: box.left, titles: Object.keys(L)
        .filter((k) => /^yaxis[0-9]*$/.test(k)).sort().map((k) => {
            const t = el.querySelector('text.y' + k.slice(5) + 'title');
            const r = t && t.getBoundingClientRect();
            return { words: L[k].title.text, top: drawn.top + L[k]._offset,
                     height: L[k]._length,
                     text: r && { left: r.left, top: r.top,
                                  bottom: r.bottom } };
        }).sort((a, b) => a.top - b.top) };
}""" % json.dumps(plot)


#: THE TITLES FIT, as a page script's test of what :func:`axis_titles_drawn`
#: measured, ``d``: each within its panel, past the chart's left edge, and
#: below the one above it -- by a pixel, the drawing's rounding.
TITLES_FIT = ("d.titles.every((t, i) => t.text.top >= t.top - 1 && "
              "t.text.bottom <= t.top + t.height + 1 && "
              "t.text.left >= d.left - 1 && "
              "(i === 0 || t.text.top >= d.titles[i - 1].text.bottom - 1))")


def axis_titles_fitted(page, plot: str, *, lanes: int = 1,
                       test: str = TITLES_FIT) -> dict:
    """The titles of the chart ``plot`` names as drawn
    (:func:`axis_titles_drawn`), measured once ``lanes`` of them are drawn
    and ``test`` -- a page script's test of the measures ``d`` -- holds, or
    at the bound: the fitting follows the drawing, and the assertion says
    what was drawn."""
    from support.sidebar import WAIT_MS
    measured = axis_titles_drawn(plot)
    settled = ("() => { const d = (" + measured + ")(); return !!d"
               " && d.titles.length >= " + str(lanes)
               + " && d.titles.every((t) => t.text) && " + test + "; }")
    try:
        page.wait_for_function(settled, timeout=WAIT_MS)
    except PageTimeout:
        pass
    return page.evaluate(measured)


def titles_out(drawn) -> list:
    """The titles of ``drawn`` (:func:`axis_titles_drawn`) that leave their
    panel, meet the next title down, start left of the chart's edge, or
    break a parenthesised group -- the unit, kept whole
    (`web/spectrumchart.md` § 6.2, `web/results.md` § 1.3)."""
    out, above = [], None
    for t in drawn["titles"]:
        r = t["text"]
        if (r is None or r["top"] < t["top"] - 1
                or r["bottom"] > t["top"] + t["height"] + 1
                or r["left"] < drawn["left"] - 1
                or (above is not None and r["top"] < above - 1)
                or re.search(r"\([^)]*<br>[^)]*\)", t["words"])):
            out.append(t)
        above = r and r["bottom"]
    return out


def drawn(said: str) -> str:
    """``said`` -- a sentence the server writes for the terminal and the page
    alike -- as a page draws it (`web/ui-contract.md` § 12.1): a command in
    backticks shown as code, its backticks gone; the terminal's dash, ` -- `,
    a dash."""
    return said.replace("``", "`").replace("`", "").replace(" -- ", " \u2014 ")


def served_pages(app, *, user=None):
    """Every page ``app`` serves: each GET route of its map with no URL
    argument, outside ``/api/`` and ``/static/``, that answers 200 with
    HTML -- ``(path, html)`` pairs -- signed in as ``user`` when one is
    given.  A page that answers an error fails here, naming it: a page that
    cannot render is not one to skip.

    Asked over HTTPS, the only scheme the session cookie rides; and signed
    in afresh before each page, because ``/login`` and ``/logout`` act on
    the session."""
    web = app.test_client()
    base = "https://localhost"
    for rule in app.url_map.iter_rules():
        path = str(rule)
        if (path.startswith(("/api/", "/static/")) or rule.arguments
                or "GET" not in rule.methods):
            continue
        if user is not None:
            with web.session_transaction(base_url=base) as session:
                session.clear()
                session["user"] = dict(user)
        r = web.get(path, base_url=base)
        assert r.status_code < 400, f"{path} answered {r.status_code}"
        if r.status_code == 200 and r.mimetype == "text/html":
            yield path, r.get_data(as_text=True)


#: One sign-in of every kind molbuilder offers, none needing a secret to be
#: built: an app built with them serves the sign-in page the plain test app
#: does not have, each kind's button drawn.
_ALLOWED = {"allowed_users": ["user@example.com"]}
SIGN_INS = [
    {"id": "cas", "label": "Sign in", "kind": "cas",
     "login_url": "https://cas.example.com/cas/login",
     "email_domain": "example.com", **_ALLOWED},
    *({"id": kind, "label": f"Sign in with {kind}", "kind": kind,
       "client_id": "a-client", **_ALLOWED}
      for kind in ("google", "github", "microsoft", "orcid")),
]

#: The person signed in through the CAS one, as its login stores them.
SIGNED_IN = {"email": "user@example.com", "provider_id": "cas",
             "name": "A person", "picture": None, "sub": None}


def signed_in(client, email: str = SIGNED_IN["email"]):
    """``client`` signed in as ``email`` -- its session holding the person
    as the login stores them (:data:`SIGNED_IN`, `web/auth.py`), by that
    address; the client, answered."""
    with client.session_transaction() as session:
        session["user"] = {**SIGNED_IN, "email": email}
    return client


def every_served_page() -> dict:
    """Every page the app serves -- the plain app's; one that has sign-in
    of every kind, signed out (its sign-in page) and signed in (every page,
    with the account strip a signed-in page carries, keyed
    ``"<path> (signed in)"``) -- ``{path: html}``."""
    from molbuilder.runtime_config import _PROVIDER_KINDS
    from molbuilder.web.app import create_app
    from support.road import served
    assert {s["kind"] for s in SIGN_INS} == set(_PROVIDER_KINDS), \
        sorted(_PROVIDER_KINDS)
    pages = dict(served_pages(served().application))
    # SIGN-IN ON, a section of its own.
    signed = create_app(config={"auth": {"providers": SIGN_INS}})
    pages.update(served_pages(signed))
    pages.update({f"{path} (signed in)": html
                  for path, html in served_pages(signed, user=SIGNED_IN)})
    return pages


def ids_of(html: str) -> list:
    """Each element ``id`` the page ``html`` declares, as the browser parses
    it, in the order declared -- one declared twice is listed twice."""
    from html.parser import HTMLParser

    class _Ids(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.ids = []

        def handle_starttag(self, tag, attrs):
            self.ids += [value for name, value in attrs if name == "id"]

        handle_startendtag = handle_starttag

    parser = _Ids()
    parser.feed(html)
    parser.close()
    return parser.ids


def label_of(html: str, box_id: str) -> str:
    """THE WORDS A PERSON READS ON THE BOX ``box_id`` -- the text of the
    ``<label>`` the page ``html`` holds it in, as the browser parses it,
    whitespace collapsed, ``…`` where the box stands among the words (none
    where they all come before it); ``""`` for a box in no label."""
    from html.parser import HTMLParser

    class _Label(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.depth, self.parts, self.found = 0, [[]], None

        def handle_starttag(self, tag, attrs):
            if tag == "label":
                self.depth += 1
                if self.depth == 1:
                    self.parts = [[]]
            elif self.depth and dict(attrs).get("id") == box_id:
                self.parts.append([])

        handle_startendtag = handle_starttag

        def handle_endtag(self, tag):
            if tag == "label" and self.depth:
                self.depth -= 1
                if self.depth == 0 and len(self.parts) > 1:
                    self.found = [" ".join(" ".join(p).split())
                                  for p in self.parts]

        def handle_data(self, data):
            if self.depth:
                self.parts[-1].append(data)

    parser = _Label()
    parser.feed(html)
    parser.close()
    if parser.found is None:
        return ""
    before, after = parser.found[0], " ".join(parser.found[1:]).strip()
    return f"{before} … {after}" if after else before


#: WHAT OPENS A FILE OR LISTS A FOLDER, as Python says it does; asking only
#: whether one is there says nothing (`conftest._TOUCHES`).
_OPENS = ("open", "os.listdir", "os.scandir")
_opened_now: list = []


def _note_opened(event, args):
    if _opened_now and event in _OPENS and args and isinstance(
            args[0], (str, os.PathLike)):
        _opened_now[-1].append(os.path.abspath(os.fspath(args[0])))


sys.addaudithook(_note_opened)


def points_opened(run, ask) -> tuple:
    """WHICH POINTS' FOLDERS BELOW ``run`` WERE OPENED OR LISTED while
    ``ask()`` ran, each by its place below the run, and what it answered --
    the points those the run's index lists (`execution/monitor-plugins.md`
    § 7)."""
    from molbuilder.runfiles import ROLE_POINTS, find_by_role
    from molbuilder.runpoints import read_index
    run = Path(run).resolve()
    rels = [e["rel"] for e in read_index(
        next(iter(find_by_role(run, ROLE_POINTS))))["points"]]
    _opened_now.append([])
    try:
        answer = ask()
    finally:
        paths = _opened_now.pop()
    return {rel for rel in rels
            if any(p == str(run / rel) or p.startswith(f"{run / rel}/")
                   for p in paths)}, answer


def spectra_answered(web_client, monkeypatch, path, **ask) -> dict:
    """What the load door answers of the result at ``path``, asked as the
    page asks (`POST /api/spectra/load`, ``ask`` beside the path), inside the
    tree it lies in, the one door pointed at it (the fence, `web-api.md`
    § 2.1; `conftest.point_the_one_door_at`): the answer whole -- its
    ``results``, and the ``run`` and ``phases`` the page holds beside them
    (`web/spectra.md` § 7)."""
    from conftest import point_the_one_door_at
    from molbuilder.projects import find_projects_root
    point_the_one_door_at(find_projects_root(path).parent, monkeypatch.setenv)
    r = web_client.post("/api/spectra/load", json={"path": str(path), **ask})
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["ok"] is True
    return r.get_json()


def spectra_served(web_client, monkeypatch, path, **ask) -> dict:
    """The answer's ``results`` (:func:`spectra_answered`)."""
    return spectra_answered(web_client, monkeypatch, path, **ask)["results"]


def where_and_name_answered(page, project, where, stem):
    """The one save-where question (`projects.chooseSavePath`), answered as
    a person answers it: WHERE -- the picker's Choose stays disabled until a
    folder is selected; opening the project and clicking the folder's row
    is the selection -- then WHAT TO CALL IT.  The projects root is the
    tree, never an answer: its row cannot be chosen (`projects.md` § 4.1).
    The picker opens at the root each time (a closed dialog is gone), and
    is anchored at its top: the project opened, its top has not moved
    (`ui-contract.md` § 11 -- a centred picker moved its rows under the
    pointer between the two clicks of a double-click)."""
    from support.sidebar import WAIT_MS
    dialog = page.locator("dialog.molbuilder-tree-picker-dialog")
    root_row = dialog.locator(
        f'li.tp-node[data-path="{project.parent}"] > .tp-row')
    root_row.wait_for(state="visible", timeout=WAIT_MS)
    assert "tp-row--inert" in (root_row.get_attribute("class") or "")
    top = dialog.bounding_box()["y"]
    dialog.locator(f'li.tp-node[data-path="{project}"]'
                   " > .tp-row > .tp-twisty").click()
    row = dialog.locator(f'li.tp-node[data-path="{where}"] > .tp-row')
    row.wait_for(state="visible", timeout=WAIT_MS)
    assert dialog.bounding_box()["y"] == top
    row.click()
    page.locator("dialog [data-action='confirm']").first.click()
    name = page.locator("dialog input[data-role='name']")
    name.wait_for(state="visible", timeout=WAIT_MS)
    name.fill(stem)
    page.locator("dialog [data-action='confirm']").last.click()


def summary_said(page, line: str):
    """WHAT THE RUN SUMMARY SAYS ON ``line`` (`web/spectra.md` § 6): the
    text beside the line's term in the Results tab's summary list, ``None``
    where the list holds no such line."""
    return page.evaluate("""(line) => {
        const dt = [...document.querySelectorAll(
            "#results-summary-list dt")].find(x => x.textContent === line);
        return dt ? dt.nextElementSibling.textContent : null; }""", line)
