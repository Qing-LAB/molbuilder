"""Every document the Documents tab serves draws its diagrams, its math and its
figures.

THE FAILURE IT CATCHES: a chapter whose Mermaid diagram the bundled Mermaid
cannot parse opens with the diagram's source and *Diagram could not be
rendered: …* above it (`lib/markdown-render.js`, `renderMermaidIn`), and a
figure whose file is not in `docs/img/` opens as a broken image -- both
silent until a person opens that chapter.  It happened: a quote inside a
label broke `ops/deployment.md` § 0's diagram (`archive/audits`,
fix15-review #2), and the 2.84.0 changelog says the drawing was untested;
this test's first run (2026-11-30) found six archived documents whose
diagrams did not draw -- a semicolon ending a sequence diagram's line early,
a label's brackets, parentheses or braces read as the diagram's syntax.  A
display formula one of whose lines began `+ ` opened as the placeholder's
markup and a list item, read as Markdown (`science/vibrational-averaging.md`
§ 2e.1, found by the 2.115.4 review).

THE CONTRACT: `process/testing.md` § 6, the artifact lints -- a property of
every artifact of a class asked as it ships, here every document the server
serves, opened as a person opens it (`?doc=` in the Documents tab,
`web/tabs.md` § 5.4), from the server's own copy of `docs/`
(`support.live_server.serve`); the user, 2026-11-30: "Add the diagram test".
"""
from __future__ import annotations

import json
from urllib.parse import quote
from urllib.request import urlopen

import pytest

pytestmark = pytest.mark.e2e


def _served(base: str) -> list:
    """Every document the tab lists, as the page asks the route for its
    tree (`GET /api/docs/toc`): each leaf's path, and the root README."""
    with urlopen(f"{base}/api/docs/toc") as answer:
        toc = json.load(answer)
    paths = [toc["readme"]["path"]] if toc.get("readme") else []

    def leaves(nodes):
        for node in nodes:
            if "path" in node:
                paths.append(node["path"])
            leaves(node.get("children") or [])
    leaves(toc["tree"])
    return paths


#: THE DOCUMENT IS DRAWN: opened (or refused, said in the pane), every
#: formula drawn by KaTeX -- its face or its error -- (the page draws them
#: after it sets the text, its stylesheet waited on first), every Mermaid
#: block either drawn -- replaced by its figure -- or left with its note,
#: and every image done loading, one way or the other.
_DRAWN = """() => {
    const el = document.querySelector('#docs-render');
    if (!el || el.hidden || el.querySelector('.docs-loading')) return false;
    if (el.querySelector('.docs-error')) return true;
    for (const m of el.querySelectorAll('span.mb-math[data-tex]')) {
        if (!m.querySelector('.katex, .katex-error')) return false;
    }
    for (const code of el.querySelectorAll(
            'code.language-mermaid, code.lang-mermaid')) {
        const host = code.closest('pre') || code;
        const before = host.previousElementSibling;
        if (!(before && before.classList.contains('mermaid-error'))) {
            return false;
        }
    }
    return [...el.querySelectorAll('img')].every((i) => i.complete);
}"""

#: WHAT THE DOCUMENT SHOWS: whether it opened, the diagrams drawn, the notes
#: of those that were not, a drawn figure that is Mermaid's own error
#: picture, the formulas drawn -- in KaTeX's own face, its stylesheet
#: loaded -- those KaTeX could not, and those shown as their source (the
#: placeholder's markup in the text a person reads, outside code), and each
#: image with whether it loaded.
_SHOWN = """() => {
    const el = document.querySelector('#docs-render');
    const refused = el.querySelector('.docs-error');
    const as_source = [];
    const walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    for (let t = walk.nextNode(); t; t = walk.nextNode()) {
        if (t.parentElement.closest('code, pre')) continue;
        const at = t.data.indexOf('class="mb-math"');
        if (at >= 0) as_source.push(t.data.slice(at, at + 300));
    }
    return {
        refused: refused ? refused.textContent : null,
        drawn: el.querySelectorAll('figure.mermaid-figure').length,
        undrawn: [...el.querySelectorAll('.mermaid-error')]
            .map((n) => n.textContent.slice(0, 300)),
        error_pictures: el.querySelectorAll(
            'figure.mermaid-figure svg[aria-roledescription="error"]').length,
        math: el.querySelectorAll('.katex').length,
        math_unstyled: [...el.querySelectorAll('.katex')].filter((k) =>
            !getComputedStyle(k).fontFamily.includes('KaTeX')).length,
        math_errors: [...el.querySelectorAll('.katex-error')]
            .map((n) => (n.title || n.textContent).slice(0, 300)),
        math_as_source: as_source,
        images: [...el.querySelectorAll('img')]
            .map((i) => [i.getAttribute('src'), i.naturalWidth > 0]),
    };
}"""


def test_every_document_draws_its_diagrams_and_figures(page, app_at):
    """Each document the tab lists, opened by its address: it opens, every
    Mermaid diagram in it is drawn -- no *Diagram could not be rendered*,
    no Mermaid error picture -- every formula drawn in KaTeX's face, none
    KaTeX could not draw and none shown as its source, and every figure
    loads.  At least one diagram, one formula and one figure are drawn
    across them, so the check cannot pass on a page that drew nothing."""
    errors: list = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    served = _served(app_at)
    broken, drawn, math, images = [], 0, 0, 0
    for path in served:
        errors.clear()
        page.goto(f"{app_at}/documents?doc={quote(path)}")
        page.wait_for_function(_DRAWN, timeout=60000)
        shown = page.evaluate(_SHOWN)
        drawn += shown["drawn"]
        math += shown["math"]
        images += len(shown["images"])
        wrong = [*(["did not open: " + shown["refused"]]
                   if shown["refused"] else []),
                 *shown["undrawn"],
                 *(["Mermaid drew its error picture"] * shown["error_pictures"]),
                 *(["a formula drawn without KaTeX's stylesheet"]
                   * shown["math_unstyled"]),
                 *(f"a formula KaTeX could not draw: {m}"
                   for m in shown["math_errors"]),
                 *(f"a formula shown as its source: {m}"
                   for m in shown["math_as_source"]),
                 *(f"figure did not load: {src}"
                   for src, loaded in shown["images"] if not loaded),
                 *(f"page error: {e}" for e in errors)]
        if wrong:
            broken.append((path, wrong))
    assert served and drawn and math and images, (
        len(served), drawn, math, images)
    assert not broken, "\n".join(f"{p}: {w}" for p, w in broken)
