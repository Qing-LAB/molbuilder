"""Shared Node harness for the browser modules' JS unit tests — ES-module capable.

The loaded set can be MIXED (classic IIFE files under ``lib/``, native ES modules), so the
harness loads BOTH:

  * a classic IIFE file ``(function(root){ ... root.molbuilder.X = api })(window)`` — running it
    sets its ``window.molbuilder.*`` global as a side effect; it has no ``export``.
  * a native ES module ``export function ...; window.molbuilder.X = api`` — running it publishes
    the same global (transitional side effect) AND exposes exports.

A dynamic ``import()`` in a MODULE context runs either kind: the classic IIFE executes its
side-effect, the ES module executes + exports. So ONE loader serves both.

``lifted(module, start, end)``: a function or a literal of a shipped file, its text from
  ``start`` up to ``end``, for a harness that runs it against fakes.

``served(base)``: ``globals_js`` that answers the page's ``fetch`` from the app serving
  at ``base`` -- the real route's reply to the page's own request.

``served_page(base, path)``: a page as the app serves it -- its markup, for ``dom``, and
  the classic scripts its header loads, as ``files``.

``STATIC``, ``LIB``: where the pages' files are, and their shared library.

``tab_storage(seed)``: ``globals_js`` for one browser tab on Node's own ``sessionStorage``
  (``run_node(..., storage=True)``), seeded, and read back by ``tabStorage()``.

``TO_THE_BRIM``: ``globals_js`` defining ``toTheBrim(storage)`` -- a storage filled until
  it takes not one character more, so the next write that grows it is refused by Node's
  own quota (a full quota made for real, never an error typed in its shape).

``run_node(files, snippet, *, globals_js="", static_root=None, timeout=20, storage=False,
dom=None)``:
  * ``files``   : ordered list of Path/str module files to load (dependencies first). Each is
                  dynamically imported (side effects apply; a later file sees earlier globals).
                  A classic file that hands its api to ``module.exports`` when it sees
                  ``module`` (the builder panels) loads as CommonJS and publishes no global:
                  the snippet takes it as ``(await import(<its file URL>)).default``.
  * ``snippet`` : JS run after the imports. Top-level ``await`` is allowed (module context). It
                  MUST ``console.log(JSON.stringify(...))`` its result as the LAST stdout line.
  * ``globals_js``: extra browser-stub JS injected BEFORE the imports (fetch/AbortController/…).
  * ``static_root``: when a file imports another module via the browser-absolute specifier
                     ``/static/…`` (the URL Flask serves it under), Node's ESM loader would try
                     the real filesystem root and fail. Pass the ``web/static`` dir here to install
                     a resolve hook mapping ``/static/…`` → that dir — mirroring the browser's
                     static root so consumer modules (e.g. ``import {mount} from
                     "/static/lib/molview/index.js"``) resolve in Node too.
  * ``timeout`` : seconds before the run is failed.
  * ``storage`` : Node's own Web Storage for the page (``process/testing.md`` § 4).
  * ``dom``     : the page's markup, a DOM made of it by jsdom -- the browser's own DOM run
                  in Node (``process/testing.md`` § 4).
"""
from __future__ import annotations

import contextlib
import json
import subprocess
import tempfile
from pathlib import Path

import pytest

#: THE APP'S STATIC TREE as Flask serves it under ``/static/`` -- what
#: ``static_root`` maps that prefix to -- and its module packages, ``lib/``:
#: where a test finds a page's scripts.
STATIC = Path(__file__).resolve().parents[2] / "molbuilder" / "web" / "static"
LIB = STATIC / "lib"


def lifted(module, start: str, end: str) -> str:
    """The text of the shipped file ``module`` from ``start`` up to ``end``
    -- a function or a literal lifted out for a harness to run against its
    fakes.  A harness that lifts by these two strings fails, naming them,
    when either moves."""
    src = Path(module).read_text()
    i = src.find(start)
    if i < 0:
        raise ValueError(f"{Path(module).name}: no {start!r} to lift from")
    j = src.find(end, i)
    if j < 0:
        raise ValueError(f"{Path(module).name}: no {end!r} after {start!r}")
    return src[i:j].rstrip()


def served_page(base: str, path: str):
    """A page as the app at ``base`` serves ``path``: its markup, and the
    classic scripts its header loads before the page's own module, as the
    files :func:`run_node` runs before a test's snippet.  A deferred script
    -- one a browser runs once the page is parsed -- is not among them, nor
    one served from outside the static tree (a vendor route's, Plotly's on
    the Results tab): a test that needs one names it."""
    import re
    import urllib.request
    with urllib.request.urlopen(f"{base}{path}") as r:
        page = r.read().decode()
    classic = re.findall(r'<script src="([^"]+)"(?![^>]*\bdefer\b)', page)
    return page, [STATIC / src.split("/static/", 1)[1].split("?")[0]
                  for src in classic if "/static/" in src]


def served(base: str) -> str:
    """Browser-stub JS for ``globals_js``: the page's ``fetch`` answered by
    the app serving at ``base`` (`support.live_server.serve`) -- each request
    the page makes, its path, method, body and signal as the page built them,
    sent to the real route, and the route's answer handed back as a browser
    hands it.  A page test's input is what the server answers
    (`process/testing.md` § 4).

    Each request is kept, in order, in ``globalThis.__calls``: ``url``,
    ``method``, ``body`` (the JSON it carries, parsed) and ``init``, the
    options as the page passed them (its signal, its cache); each answer,
    read, in ``globalThis.__answered``, in the order the answers came.

    THE ANSWER IS HANDED AS A BROWSER HANDS IT: its status, headers and body,
    and whether a redirect was followed and the url it ended at
    (``redirected``, ``url`` -- how a page tells a sign-in page from data).

    THE ANSWER IS READ WHOLE before the page is handed it, so a request is
    on the wire until its body is in hand: ``await __quiet()`` -- until no
    request is on the wire, twice in a row, a moment apart -- then waits on
    the page's own work, which takes the body from memory within the same
    turn.  The body is handed over as a browser's is: the page's abort,
    until the page has read it, makes the read fail with the runtime's own
    ``AbortError``; an abort while the answer is still coming makes the
    request fail with it (node's ``fetch`` honours the signal).

    AN ORDER IS HELD, NEVER TIMED (`process/testing.md` § 5):
    ``__hold(match)`` keeps each request ``match(call)`` accepts -- ``call``
    as ``__calls`` keeps it -- off the wire, so ``__quiet()`` does not wait
    for it; ``__release()`` issues what it held, in the order the page made
    it, to the real route, and holds no more.  A held request the page
    aborted fails when it is released (node's ``fetch`` honours the
    signal) -- not at once, as a browser's would; one never released, or a
    ``match`` that throws, fails the run, never dropped unsaid."""
    return (
        "globalThis.__calls = [];\n"
        "globalThis.__answered = [];\n"
        "globalThis.__inflight = 0;\n"
        "globalThis.__quiet = async () => {\n"
        "  for (let calm = 0; calm < 2; ) {\n"
        "    await new Promise((r) => setTimeout(r, 25));\n"
        "    calm = globalThis.__inflight ? 0 : calm + 1;\n"
        "  }\n"
        "};\n"
        "{\n"
        f"  const __served = {json.dumps(base)};\n"
        "  const __fetch = globalThis.fetch;\n"
        "  const __noBody = [101, 103, 204, 205, 304];\n"
        "  let __holding = null;\n"
        "  const __parked = [];\n"
        "  globalThis.__hold = (match) => { __holding = match; };\n"
        "  globalThis.__release = () => {\n"
        "    __holding = null;\n"
        "    __parked.splice(0).forEach((go) => go());\n"
        "  };\n"
        "  process.on('beforeExit', () => {\n"
        "    if (!__parked.length) return;\n"
        "    console.error('served: ' + __parked.length\n"
        "                  + ' request(s) held and never released');\n"
        "    process.exitCode = 1;\n"
        "  });\n"
        "  globalThis.fetch = async (url, opts = {}) => {\n"
        "    let body = null;\n"
        "    try { body = opts.body ? JSON.parse(opts.body) : null; }\n"
        "    catch (_e) { body = opts.body; }\n"
        "    globalThis.__calls.push({ url: String(url),\n"
        "                              method: opts.method || 'GET', body,\n"
        "                              init: opts });\n"
        "    const __call = globalThis.__calls[globalThis.__calls.length - 1];\n"
        "    let __isHeld = false;\n"
        "    try { __isHeld = Boolean(__holding && __holding(__call)); }\n"
        "    catch (e) {\n"
        "      console.error('served: the hold\\'s match threw: ' + e);\n"
        "      process.exitCode = 1;\n"
        "    }\n"
        "    if (__isHeld) await new Promise((go) => __parked.push(go));\n"
        "    globalThis.__inflight++;\n"
        "    try {\n"
        "      const r = await __fetch(new URL(String(url), __served), opts);\n"
        "      const bytes = new Uint8Array(await r.arrayBuffer());\n"
        "      const text = new TextDecoder().decode(bytes);\n"
        "      let answer = text;\n"
        "      try { answer = JSON.parse(text); } catch (_e) { /* not JSON */ }\n"
        "      globalThis.__answered.push(answer);\n"
        "      const signal = opts.signal;\n"
        "      const held = __noBody.includes(r.status) ? null\n"
        "        : new ReadableStream({ start(c) {\n"
        "            c.enqueue(bytes); c.close();\n"
        "            if (!signal) return;\n"
        "            const cut = () => c.error(signal.reason);\n"
        "            if (signal.aborted) cut();\n"
        "            else signal.addEventListener('abort', cut, { once: true });\n"
        "          } });\n"
        "      const handed = new Response(held, { status: r.status,\n"
        "                                  statusText: r.statusText,\n"
        "                                  headers: r.headers });\n"
        "      // AS A BROWSER HANDS IT: a followed redirect, and the url the\n"
        "      // answer came from, ride on the answer.\n"
        "      Object.defineProperties(handed, {\n"
        "        redirected: { value: r.redirected }, url: { value: r.url } });\n"
        "      return handed;\n"
        "    } finally {\n"
        "      globalThis.__inflight--;\n"
        "    }\n"
        "  };\n"
        "}\n"
    )


#: A FULL QUOTA, MADE FOR REAL: Node's Web Storage enforces one (about 5 MiB
#: a storage, measured 2026-11-14), so a storage is filled -- the longest
#: value it still takes, found by halving -- and the next write that grows
#: it is refused with Node's own error (`process/testing.md` § 4).
TO_THE_BRIM = """
globalThis.toTheBrim = (s) => {
    let lo = 0, hi = 8 << 20;
    while (lo < hi) {
        const mid = Math.ceil((lo + hi) / 2);
        // A refused write leaves the last value taken, so the filler ends
        // holding the longest -- `lo`.
        try { s.setItem("filler", "x".repeat(mid)); lo = mid; }
        catch (_) { hi = mid - 1; }
    }
};
"""


def tab_storage(seed=None) -> str:
    """``globals_js`` for ``run_node(..., storage=True)``:
    a page in ONE browser tab, on Node's own ``sessionStorage`` -- ``seed``,
    what the tab already holds when a test plays it reloaded, written into
    it, and ``tabStorage()``, what it holds now, read through its own API
    (`process/testing.md` § 4)."""
    return (
        f"for (const [k, v] of Object.entries({json.dumps(seed or {})})) "
        "sessionStorage.setItem(k, v);\n"
        "globalThis.tabStorage = () => Object.fromEntries(\n"
        "  Array.from({ length: sessionStorage.length },\n"
        "             (_, i) => sessionStorage.key(i))\n"
        "    .map((k) => [k, sessionStorage.getItem(k)]));\n"
    )


def node() -> str:
    """THE NODE EVERY NODE TEST RUNS ON: the env's own (`support.tooling`),
    whatever else is first on ``PATH``.  Absent, the test skips by the one
    rule for missing tooling (`process/testing.md` § 4)."""
    from support import tooling
    found = tooling.node()
    if found is None:
        pytest.skip(tooling.missing(tooling.NODE))
    return str(found)


def _a_page(html: str) -> str:
    """The program's head that makes the page ``html`` a DOM -- jsdom's, the
    JS test packages' (`support.tooling.jsdom`) -- and puts its names where
    a page's scripts find them, beside Node's own: every name the window
    holds that Node has not, the window's own listeners (``addEventListener``
    and its two kin, which the window inherits), the page's own names on its
    window (``molbuilder``: what its header loads, reached as
    ``document.defaultView.molbuilder`` too), and the DOM's own events,
    which its elements accept and Node's are not.  A script or a sheet the
    page adds to its head is loaded as a browser loads it: the script
    fetched from the app and run in the page's scope, each then told
    ``load``.  Absent, the test skips by the one rule for missing tooling
    (`process/testing.md` § 4)."""
    from support import tooling
    found = tooling.jsdom()
    if found is None:
        pytest.skip(tooling.missing(tooling.JSDOM))
    return (
        f"const {{ JSDOM: __JSDOM }} = (await import({json.dumps(found.as_uri())})).default;\n"
        f"const __page = new __JSDOM({json.dumps(html)}, "
        "{ url: 'http://127.0.0.1/', pretendToBeVisual: true });\n"
        "for (const k of Object.getOwnPropertyNames(__page.window)) {\n"
        "  if (!(k in globalThis)) {\n"
        "    try { globalThis[k] = __page.window[k]; } catch (_e) { /* a getter */ }\n"
        "  }\n"
        "}\n"
        "for (const k of ['Event', 'EventTarget', 'CustomEvent']) {\n"
        "  globalThis[k] = __page.window[k];\n"
        "}\n"
        "for (const k of ['addEventListener', 'removeEventListener',\n"
        "                 'dispatchEvent']) {\n"
        "  globalThis[k] = (...a) => __page.window[k](...a);\n"
        "}\n"
        "Object.defineProperty(__page.window, 'molbuilder', {\n"
        "  get: () => globalThis.molbuilder,\n"
        "  set: (v) => { globalThis.molbuilder = v; }, configurable: true });\n"
        "{\n"
        "  const __vm = await import('node:vm');\n"
        "  new __page.window.MutationObserver((records) => {\n"
        "    for (const r of records) for (const n of r.addedNodes) {\n"
        "      if (n.tagName === 'SCRIPT' && n.getAttribute('src')) {\n"
        "        fetch(n.getAttribute('src')).then((a) => a.text()).then((t) => {\n"
        "          __vm.runInThisContext(t, { filename: n.getAttribute('src') });\n"
        "          n.dispatchEvent(new Event('load'));\n"
        "        });\n"
        "      } else if (n.tagName === 'LINK') {\n"
        "        n.dispatchEvent(new Event('load'));\n"
        "      }\n"
        "    }\n"
        "  }).observe(__page.window.document.head, { childList: true });\n"
        "}\n"
    )


def run_node(files, snippet: str, *, globals_js: str = "", static_root=None,
             timeout: int = 20, storage: bool = False, dom=None):
    """``storage``: Node's own Web Storage, the ``sessionStorage`` and
    ``localStorage`` a page keeps values in -- the real implementation, its
    ``localStorage`` file the run's own, gone with it
    (`process/testing.md` § 4).  ``dom``: the page's markup, made a DOM
    (:func:`_a_page`) before ``globals_js`` and the files."""
    imports = "\n".join(
        f"await import({json.dumps(Path(f).resolve().as_uri())});" for f in files
    )
    hook = ""
    if static_root is not None:
        root_uri = Path(static_root).resolve().as_uri().rstrip("/") + "/"
        hook = (
            "import { registerHooks } from 'node:module';\n"
            f"const __STATIC_ROOT = {json.dumps(root_uri)};\n"
            "registerHooks({\n"
            "  resolve(spec, ctx, next) {\n"
            "    if (spec.startsWith('/static/')) {\n"
            "      return { url: new URL(spec.slice('/static/'.length), __STATIC_ROOT).href,\n"
            "               shortCircuit: true };\n"
            "    }\n"
            "    return next(spec, ctx);\n"
            "  }\n"
            "});\n"
        )
    program = (
        f"{hook}"
        "globalThis.window = globalThis;\n"
        "globalThis.molbuilder = globalThis.molbuilder || {};\n"
        f"{_a_page(dom) if dom is not None else ''}"
        f"{globals_js}\n"
        f"{imports}\n"
        f"{snippet}\n"
    )
    with contextlib.ExitStack() as stack:
        flags = []
        if storage:
            # THE RUN'S OWN localStorage FILE, thrown away with the run.
            folder = stack.enter_context(tempfile.TemporaryDirectory())
            flags = ["--experimental-webstorage",
                     f"--localstorage-file={Path(folder) / 'local.db'}"]
        # THE PROGRAM ON NODE'S STANDARD INPUT, never one argument: an
        # argument is capped (128 KiB on Linux), and a harness that carries
        # a served payload outgrows it.
        proc = subprocess.run(
            [node(), *flags, "--input-type=module"], input=program,
            capture_output=True, text=True, timeout=timeout,
        )
    if proc.returncode != 0:
        pytest.fail(
            f"node exited {proc.returncode}\nstderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        )
    return json.loads(proc.stdout.strip().splitlines()[-1])
