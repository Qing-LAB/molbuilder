"""MolView's page as a node test plays it -- ONE door for every MolView test
under node (`web/molview.md` § 13.1, `process/testing.md` § 4):

- the viewer through the page's host (`molview_host.mjs`: ``createModel``,
  ``mount``, ``ask`` -- the one reader of a server's answer a page hands
  its viewer), the app's own routes answering (`_node_esm.served`), each
  request kept in ``__calls`` and each answer in ``__answered``;
- the structures a test opens, saved by the road's saver and named
  (`support.road.saved_by_name`), opened by path as a tab opens a file:
  ``opened(target,
  name)`` -- ``target`` a model or a mounted viewer's ``data`` -- and
  ``loaded(name, opts)``, a model holding it, the wire's record starting
  after it;
- with ``workspace=True``, the page's workspace in one browser tab
  (`support.workspace_page`: ``ws``, ``writes()``), and the view lane's
  gathered write awaited by the lane's own delay (``settled()``, § 11.2b);
- the page header the server renders (:func:`header`), and the save-where
  question answered as a person answers it (:data:`SAVE_WHERE_ANSWERED`).

A test's own page script -- its helpers, a viewer mounted, the view lane
attached by hand -- is the test file's, put before its snippet.

What node cannot run -- the drawing library, a DOM -- a test adds to the
page itself (`molview_3dmol_standin.js`, `molview_dom_standin.js`), through
:func:`run`'s ``globals_js``, which runs before any of the page's modules.
"""
from __future__ import annotations

import json
from pathlib import Path

from support import workspace_page
from tests._node_esm import lifted, run_node, served

REPO = Path(__file__).resolve().parents[2]
_LIB = REPO / "molbuilder" / "web" / "static" / "lib"
#: The page that hosts MolView, as a test plays it: it hands the viewer the
#: one reader of a server's answer.
HOST = Path(__file__).resolve().parent / "molview_host.mjs"
UICTX = _LIB / "molview" / "ui-context.js"

#: THE VIEW LANE'S OWN WRITE DELAY -- § 11.2b: changes are gathered and
#: written once; a test waits that long, then for the write on the wire,
#: never a number of its own.
LANE_DELAY = lifted(UICTX, "const WRITE_DELAY_MS = ", ";")


def header(app_at: str) -> dict:
    """THE PAGE HEADER'S DATA as the server renders the Molbuilder page
    (`_app_header.html`), its names as a browser's ``dataset`` gives them:
    the server's rules the projects door reads (`projects/state.js`)."""
    import html
    import re
    import urllib.request
    with urllib.request.urlopen(app_at + "/molbuilder") as answer:
        page = answer.read().decode()
    tag = re.search(r'<header class="app-header"([^>]*)>', page).group(1)
    return {re.sub(r"-(\w)", lambda m: m.group(1).upper(), name):
            html.unescape(value)
            for name, value in re.findall(r'data-([\w-]+)="([^"]*)"', tag)}


#: THE SAVE-WHERE QUESTION ANSWERED as a person answers it
#: (`projects/dialogs.js` `chooseSavePath`), put on the page through
#: ``globals_js``: the folder ``globalThis.FOLDER`` picked; the name typed
#: ``__typing(offered)`` -- by default the name offered, taken; ``null`` is
#: Cancel -- what the name dialog offered kept in ``__offered``.
SAVE_WHERE_ANSWERED = r"""
globalThis.__offered = [];
globalThis.__typing = (offered) => offered;
{
    const { registerHooks } = await import("node:module");
    const answer = (src) => "data:text/javascript," + encodeURIComponent(src);
    const answers = {
        "../dialog.js": answer(
            "export async function askFields(o) {"
            + " const offered = o.fields[0].value;"
            + " globalThis.__offered.push(offered);"
            + " const typed = globalThis.__typing(offered);"
            + " return typed == null ? null : { name: typed }; }"),
        "../tree-picker.js": answer("export async function pickPath() "
                                    + "{ return globalThis.FOLDER; }"),
    };
    registerHooks({ resolve(spec, ctx, next) {
        return (spec in answers
                && String(ctx.parentURL).endsWith("/lib/projects/dialogs.js"))
            ? { url: answers[spec], shortCircuit: true } : next(spec, ctx);
    } });
}
"""


def prelude(pairs: dict, *, workspace: bool = False) -> str:
    """The page's script before a test's own (see the module's header)."""
    page = f"""
const {{ createModel, mount, ask }} = await import({json.dumps(HOST.as_uri())});
const PAIRS = {json.dumps(pairs)};

/* A structure opened as a tab opens one -- by path, the server reading the
 * pair -- and the wire quiet after it: the load answered and, in an editable
 * viewer handed a workspace, point 0 written. */
async function opened(target, name, extra) {{
    const got = await target.installMolecule(
        Object.assign({{ path: PAIRS[name] }}, extra || {{}}));
    await __quiet();
    return got;
}}

/* A model holding `name`, the wire's record starting after it. */
async function loaded(name, opts) {{
    const m = createModel(opts || {{}});
    await opened(m, name);
    __calls.length = 0;
    __answered.length = 0;
    return m;
}}
"""
    if not workspace:
        return page
    page += f"""
/* The view lane's gathered write, then the wire quiet: written and
 * answered. */
{LANE_DELAY};
async function settled() {{
    await new Promise((r) => setTimeout(r, WRITE_DELAY_MS));
    await __quiet();
}}
"""
    return page


def run(app_at: str, pairs: dict, snippet: str, *, workspace: bool = False,
        globals_js: str = "", given: dict | None = None):
    """``snippet`` on the page, the app at ``app_at`` answering.
    ``workspace`` -- as :func:`prelude`; ``globals_js`` -- what a test puts
    on the page before any of its modules (the stand-ins for what node
    cannot run); ``given`` -- values a test worked out in Python, as
    constants of the same names."""
    consts = "".join(f"const {k} = {json.dumps(v)};\n"
                     for k, v in (given or {}).items())
    script = prelude(pairs, workspace=workspace) + consts + snippet
    if workspace:
        return workspace_page.run(app_at, script, globals_js=globals_js)
    return run_node([], script, globals_js=served(app_at) + globals_js)
