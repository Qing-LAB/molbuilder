"""Unit tests for the SMILES generator panel module.

Pins the public API of ``molbuilder/web/static/modify/structure/
smiles.js`` — the Sources-card panel that POSTs to
``/api/build/molecule`` and routes the generated structure through the
canvas-state gate.

The panel runs under node (`support.node_esm.run_node`), loaded after the shared
wiring as the page loads it; its request is answered by the app's own
`/api/build/molecule` (`support.node_esm.served`) -- the real RDKit and 3DNA builds.
The page's findings module is published as the page publishes it
(`validation-findings-global.js`, ``validationFindings``), and its load gate
registered where the page registers it (``window.molbuilder.structurePage``),
which the panel reads at each call: the gate a recorder of what it was handed,
its answer the gate's (`web/tabs.md` § 2) -- the gate itself is pinned on the
real page by `test_structure_page_js.py`.  The DOM wiring (``wirePanel`` against actual
buttons + inputs) is exercised by an e2e test in test_molbuilder_e2e.py.

The one panel skeleton and generate chain are `panel-deps.js`'s, tested here
through SMILES: what the answer leaves in the envelope, on the canvas and in
the panel's own findings list.  What each other panel asks the server is its
own: the rows of the table at the end of this file -- DNA's, RNA's and the
peptide's.  The name panel has no row: its build asks PubChem, which nothing
in this suite may reach (`process/testing.md` § 2b), and what it sends is
`generateText`'s, the chain SMILES is tested through.
"""
from __future__ import annotations

import json

import pytest

from support import tooling
from support.node_esm import LIB, STATIC, run_node, served


#: The panel reads its dependency slots from the shared wiring
#: (`panel-deps.js`), which the page loads before it, and asks through the
#: page's one reader (`lib/server.js`, in the shared header).  A harness that
#: skips either is testing a module the browser never runs.
PANEL_DEPS = STATIC / "modify" / "structure" / "panel-deps.js"
SERVER = LIB / "server.js"
#: The page's findings module, published as the page publishes it (its
#: global's file) -- where a test records what is drawn, its renderer
#: recorded and its `withoutConditions` the real one.
FINDINGS = LIB / "validation-findings.js"
FINDINGS_GLOBAL = LIB / "validation-findings-global.js"

#: THE BOUND OF A RUN WHOSE REQUEST THE SERVER REALLY BUILDS, in seconds --
#: a DNA duplex with its clashes relieved, a minimized build: a ceiling for
#: that work, never a timing (`process/testing.md` § 5).  Under the whole
#: suite's load the relieved duplex passed node's default bound and its row
#: failed, alone it passed (2.98.4).
A_BUILD = 120


def _run(snippet: str, app_at: "str | None" = None, *,
         panel: str = "smiles"):
    """``snippet`` against the builder panel ``panel`` -- its exports under
    its own name -- loaded after the shared wiring; with ``app_at``, the
    page's ``fetch`` answered by the app serving there (`support.node_esm.served`:
    ``__calls`` each request as it left, ``__answered`` each answer,
    read), within the bound of a build (:data:`A_BUILD`)."""
    module = (PANEL_DEPS.parent / f"{panel}.js").as_uri()
    asks_the_server = ({"globals_js": served(app_at), "timeout": A_BUILD}
                       if app_at else {})
    return run_node(
        [SERVER, FINDINGS_GLOBAL, PANEL_DEPS],
        f"const {panel} = (await import({json.dumps(module)})).default;\n"
        f"{snippet}", **asks_the_server)


class TestLazyResolve:
    """LANDMINE-2 fix (2026-06-07): smiles.js (and the other four
    generator modules) used to capture window.molbuilder.* at IIFE
    eval time.  A future template change that loaded smiles.js
    before page.js / mol-viewer.js would have left the slots null
    forever — first generate() click would reject with "not
    configured".  Pin the lazy-resolve so a later registration is
    picked up."""

    def test_generate_picks_up_slots_registered_after_it_loaded(self,
                                                                app_at):
        """Nothing configured: the load door and the findings renderer are
        registered on the page AFTER the panel loaded, as a template that
        loads smiles.js before page.js leaves them, and the build -- the
        server's -- reaches both."""
        out = _run('''
            const drawn = [];
            smiles.wirePanel({ doc: { getElementById: (id) =>
                (id === "smiles-findings" ? { id } : null) } });
            // The page's load gate, an empty canvas: it says the atoms it
            // put there (tabs.md § 2).
            globalThis.molbuilder.structurePage = {
                loadIntoCanvas: async (s) => ({ ok: true,
                    added: s.structure.elements.length }) };
            globalThis.molbuilder.validationFindings = Object.assign(
                {}, await import(FINDINGS), { render: (rows) => drawn.push(rows) });
            const r = await smiles.generate("C");
            console.log(JSON.stringify({ r, drawn, answer: __answered[0] }));
        '''.replace("FINDINGS", json.dumps(FINDINGS.as_uri())), app_at)
        answer = out["answer"]
        assert answer["ok"] is True, answer
        # Without the lazy-resolve fix generate() answers "smiles: the
        # Molbuilder page did not load".
        assert out["r"] == {"ok": True,
                            "n_atoms": len(answer["structure"]["elements"]),
                            "backend_used": answer["backend_used"]}
        # What the build found, drawn under the panel: methane finds nothing
        # of its own (tabs.md § 2's list -- an aldehyde end, a steric clash,
        # molecules overlapping, an unsupported form), so nothing -- the
        # structure's conditions its answer carries are the viewer's.
        assert out["drawn"] == [[], []], out["drawn"]
        assert any(n.get("condition") is True
                   for n in answer.get("notices") or []), answer.get("notices")


class TestHappyPath:

    def test_successful_generate_hands_over_the_envelope(self, app_at):
        """The build's answer reaches the load door WHOLE.

        ``/api/build/molecule`` already built a Structure; it returns it
        under ``structure``, once (`web/web-api.md` § 1).  This panel used
        to install an ``xyz`` rendering of the same atoms, sent beside it
        then, so the server parsed back a flattened copy of what it had
        just built -- and XYZ has no slots for ``residue_names`` or
        ``atom_names``, so a generated peptide arrived with every residue
        named MOL and CA/CB collapsed to C.  The load door must receive
        the server's envelope as it came, and no document: identity
        columns survive an envelope, never a document."""
        out = _run('''
            let canvasArgs = null;
            let loadCalls = 0;
            const drawn = [];
            // The panel wired as the page wires it: its findings list named.
            const list = { id: "smiles-findings" };
            smiles.wirePanel({ doc: { getElementById: (id) =>
                (id === "smiles-findings" ? list : null) } });
            globalThis.molbuilder.validationFindings = Object.assign(
                {}, await import(FINDINGS), { render: (rows, opts) => drawn.push(
                    { rows, under: opts.panel === list }) });
            globalThis.molbuilder.structurePage = {
                    loadIntoCanvas: async (struct, src) => {
                        loadCalls++;
                        canvasArgs = {struct, src};
                        // The gate's answer, an empty canvas (tabs.md § 2).
                        return {ok: true,
                                added: struct.structure.elements.length};
                    },
                };
            const r = await smiles.generate("CCO");
            console.log(JSON.stringify({
                drawn,
                envelope:  r,
                call:      __calls[0],
                answer:    __answered[0],
                canvas:    canvasArgs,
                loadCalls: loadCalls,
            }));
        '''.replace("FINDINGS", json.dumps(FINDINGS.as_uri())), app_at)
        answer = out["answer"]
        assert answer["ok"] is True, answer
        assert out["envelope"] == {"ok": True,
                                   "n_atoms": len(answer["structure"]["elements"]),
                                   "backend_used": answer["backend_used"]}
        # the panel's earlier findings cleared as the build starts, then what
        # the build found of what it built -- its answer's notices but the
        # structure's conditions, the viewer's (tabs.md § 2) -- drawn in the
        # panel's own list
        # ethanol finds nothing of its own: nothing drawn but the clearing.
        assert out["drawn"] == [{"rows": [], "under": True},
                                {"rows": [], "under": True}], out["drawn"]
        assert out["call"]["url"] == "/api/build/molecule"
        assert out["call"]["body"] == {"kind": "smiles", "input": "CCO"}
        # The load door receives the ENVELOPE, whole, as the server sent it
        assert out["canvas"]["struct"]["structure"] == answer["structure"]
        # ...and no coordinate document beside it.
        assert "text" not in out["canvas"]["struct"]
        assert out["canvas"]["src"]["kind"] == "smiles"
        assert out["canvas"]["src"]["generator_input"]["smiles"] == "CCO"
        # ...exactly once — no redundant second load.
        assert out["loadCalls"] == 1

    def test_smiles_input_is_trimmed_before_post(self, app_at):
        """Leading/trailing whitespace is stripped — the server
        side rejects empty input, and a SMILES with surrounding
        space is the same molecule."""
        out = _run('''
            globalThis.molbuilder.structurePage = {
                    loadIntoCanvas: async () => ({ok: true}),
                };
            await smiles.generate("  C  ");
            console.log(JSON.stringify(__calls[0].body));
        ''', app_at)
        assert out["input"] == "C"


class TestErrorPaths:

    def test_http_error_surfaces_message(self, app_at):
        """A SMILES RDKit cannot read: the server's refusal, in its words."""
        out = _run('''
            globalThis.molbuilder.structurePage = {
                    loadIntoCanvas: async () => ({ok: true}),
                };
            const r = await smiles.generate("not-a-real-smiles");
            console.log(JSON.stringify({r, answer: __answered[0]}));
        ''', app_at)
        assert out["answer"]["ok"] is False, out
        assert out["r"] == {"ok": False, "error": out["answer"]["error"]}

    def test_network_failure_returns_envelope_not_throws(self):
        """The browser's own failure to reach the server -- no answer --
        said in the one reader's words (`ui-contract.md` § 12)."""
        out = _run('''
            globalThis.fetch = async () => {
                throw new TypeError("Failed to fetch");
            };
            globalThis.molbuilder.structurePage = {
                    loadIntoCanvas: async () => ({ok: true}),
                };
            const r = await smiles.generate("CCO");
            const read = await globalThis.molbuilder.server.ask(
                "/api/build/molecule", { method: "POST", body: {} });
            console.log(JSON.stringify({ r, read }));
        ''')
        assert out["r"]["ok"] is False
        assert out["r"]["error"] == out["read"]["error"]
        # ...plainly, never the browser's own words (molview.md § 6.9).
        assert "could not reach the server" in out["r"]["error"]
        assert "Failed to fetch" not in out["r"]["error"]


class TestCanvasGate:

    def test_canvas_cancel_passes_through_as_cancelled(self, app_at):
        """If the load door returns ``cancelled: true``, the result envelope
        carries ``cancelled: true`` — no ``ok`` success -- and the door is
        asked exactly once.  The chain is `panel-deps.js`'s, shared by the
        five panels: this is its one test."""
        out = _run('''
            let loadCalls = 0;
            globalThis.molbuilder.structurePage = {
                    loadIntoCanvas: async () => {
                        loadCalls++;
                        return { ok: false, cancelled: true };
                    },
                };
            const r = await smiles.generate("C");
            console.log(JSON.stringify({ r, loadCalls }));
        ''', app_at)
        assert out["r"] == {"ok": False, "cancelled": True}
        assert out["loadCalls"] == 1

    def test_the_build_runs_under_the_fence_and_its_cancel_is_an_answer(
            self, app_at):
        """`tabs.md`, *One chain for the five generators*: the build runs
        under the page's fence with a Cancel that aborts the request, and a
        Cancel pressed is answered ``cancelled`` -- nothing on the canvas,
        no error -- never "Could not reach" a server that was reached."""
        out = _run('''
            const claims = [];
            globalThis.molbuilder.pageBusy = {
                run: async (reason, cancelers, fn) => {
                    claims.push({ reason, cancelers: cancelers.length });
                    const answer = fn();
                    cancelers.forEach((c) => c());     // Cancel, pressed
                    return await answer;
                },
            };
            let loads = 0;
            globalThis.molbuilder.structurePage = { loadIntoCanvas: async () => {
                    loads += 1; return { ok: true }; } };
            const r = await smiles.generate("C");
            console.log(JSON.stringify({ claims, r, loads }));
        ''', app_at)
        assert out["claims"] == [{
            "reason": "Generating 3-D structure from SMILES…",
            "cancelers": 1}], out
        assert out["r"] == {"ok": False, "cancelled": True}, out
        assert out["loads"] == 0, out


def test_the_minimize_box_reaches_the_request(app_at):
    """`web/tabs.md` § 2: the nucleic panel's Minimize box, read at the click
    (`panel-deps.js`, ``wirePanel``: ``<kind>-minimize``), is sent with the
    text (the user, 2026-12-04: "why not offer the option?") -- on a
    backend that offers none the build door refuses it, before any backend
    runs.  THE SILENT FAILURE: the box ticked, the build sent unminimized."""
    out = _run("""
        globalThis.molbuilder.status = { set: () => {} };
        globalThis.molbuilder.structurePage = {
            loadIntoCanvas: async () => ({ ok: true }) };
        const handlers = {};
        const els = {
            "rna-input": { value: "ACGU", addEventListener: () => {} },
            "rna-generate-btn": { disabled: false,
                addEventListener: (ev, f) => { handlers[ev] = f; } },
            "rna-backend-select": { value: "threedna",
                options: [{ value: "threedna", text: "3DNA" }] },
            "rna-minimize": { checked: true },
            "rna-status": {},
        };
        rna.wirePanel({ doc: { getElementById: (id) => els[id] || null } });
        handlers.click();
        for (let i = 0; i < 600 && !__answered.length; i++) {
            await new Promise((r) => setTimeout(r, 50));
        }
        console.log(JSON.stringify({
            body: __calls[0] ? __calls[0].body : null }));
    """, app_at, panel="rna")
    assert out["body"]["minimize"] is True, out


# ----- What each panel asks the server --------------------------- #


def _ask_panel(panel: str, typed: str, opts: dict, app_at) -> dict:
    """What ``panel`` answers for ``typed``, and what it sent and recorded --
    its request answered by the app serving at ``app_at``."""
    return _run(f"""
        let made = null;
        globalThis.molbuilder.structurePage = {{
            loadIntoCanvas: async (s, g) => {{
                made = g;
                return {{ ok: true }};
            }},
        }};
        const said = await {panel}.generate({json.dumps(typed)},
                                            {json.dumps(opts)});
        const sent = __calls[0];
        console.log(JSON.stringify({{
            said, made, body: sent ? sent.body : null,
            answer: __answered[0] || null }}));
    """, app_at, panel=panel)


@pytest.mark.parametrize("panel,typed,opts,asked,record", [
    ("rna", "ACGU", {"form": "A", "backend": "threedna"},
     {"kind": "rna", "input": "ACGU", "form": "A", "backend": "threedna",
      "minimize": False},
     {"sequence": "ACGU", "form": "A", "backend": "threedna",
      "minimize": False}),
    ("rna", "5'-ACGU-3'", {},
     {"kind": "rna", "input": "5'-ACGU-3'", "backend": "auto",
      "minimize": False},
     {"sequence": "5'-ACGU-3'", "backend": "auto", "minimize": False}),
    ("rna", "3'-UGCA", {},
     {"kind": "rna", "input": "3'-UGCA", "backend": "auto",
      "minimize": False}, None),
    # The person's choice to minimize an AMBER build reaches the builder
    # and the record of what made the structure (the user, 2026-12-04:
    # "why not offer the option?").
    ("rna", "ACGU", {"backend": "amber", "minimize": True},
     {"kind": "rna", "input": "ACGU", "backend": "amber", "minimize": True},
     {"sequence": "ACGU", "backend": "amber", "minimize": True}),
    # The DNA panel's own copy of the strand reader dropped a dash and sent
    # the letters, which built (F12's review, 2026-11-18).
    ("dna", "AT-GC", {},
     {"kind": "dna", "input": "AT-GC", "backend": "auto",
      "minimize": False, "relax_clashes": False}, None),
    # The peptide panel's own copy of the letters refused AR[SEP]C, which
    # the server builds (F12's review, 2026-11-18).
    ("peptide", "AR[SEP]C", {},
     {"kind": "peptide", "input": "AR[SEP]C", "minimize": False},
     {"sequence": "AR[SEP]C", "minimize": False}),
    # The person's choice to minimize a peptide is sent and recorded beside
    # its sequence (the user, 2026-12-04: "Note it, offer Minimize").
    ("peptide", "[TPO]GY", {"minimize": True},
     {"kind": "peptide", "input": "[TPO]GY", "minimize": True},
     {"sequence": "[TPO]GY", "minimize": True}),
    # The DNA panel's form and backend reach the builder -- its own copy of
    # the Z rule passed CGCGCG, which fiber built as GCGCGC (F12's review,
    # 2026-11-18) -- and the G-first repeat is built in Z.
    ("dna", "GCGC", {"form": "Z", "backend": "threedna"},
     {"kind": "dna", "input": "GCGC", "form": "Z", "backend": "threedna",
      "minimize": False, "relax_clashes": False},
     {"sequence": "GCGC", "form": "Z", "backend": "threedna",
      "minimize": False, "relax_clashes": False}),
    # DNA's clash relief, asked, is recorded beside its sequence as it is
    # sent -- a kind's own asks, one rule for every panel.
    ("dna", "AAAA,TTTG", {"relaxClashes": True},
     {"kind": "dna", "input": "AAAA,TTTG", "backend": "auto",
      "minimize": False, "relax_clashes": True},
     {"sequence": "AAAA,TTTG", "backend": "auto", "minimize": False,
      "relax_clashes": True}),
    # NOTHING TYPED: said in the panel's words, nothing sent -- each panel
    # door's (a line of text, a nucleic acid, a peptide).
    ("smiles", "   ", {}, None, None),
    ("dna", "", {}, None, None),
    ("peptide", "", {}, None, None),
], ids=["RNA with its form and backend", "a strand labelled with its ends",
        "a strand missing an end", "RNA minimized on AMBER",
        "a DNA strand the grammar refuses",
        "a bracketed modified residue", "a peptide minimized",
        "DNA in Z on 3DNA", "DNA with its clash relief recorded",
        "nothing typed: smiles", "nothing typed: dna",
        "nothing typed: peptide"])
def test_what_a_panel_asks_the_server(panel, typed, opts, asked, record,
                                      app_at):
    """Each panel's whole request, and the record of what made the structure
    (`web/tabs.md` § 2) where the server built it.  THE SILENT FAILURES: a
    chosen form or backend dropped, and the server builds its default with no
    word; a strand's letters sent in place of what was typed: `3'-UGCA`,
    which the server refuses for its missing end -- its refusal said in its
    words and nothing built -- built as if unlabelled, the strand read the
    other way, nothing said.  No panel checks the builder's rules
    (`engines/builders.md` § 1): what the builder refuses -- a missing end,
    a letter its alphabet does not hold -- goes as typed and is refused in
    its words (F12's review, 2026-11-18: the RNA panel's own copy of the
    alphabet).  A row asking a backend by name builds on it: it needs it
    installed."""
    if opts.get("backend", "auto") != "auto":
        tooling.needs_backend(opts["backend"])
    got = _ask_panel(panel, typed, opts, app_at)
    assert got["body"] == asked
    if asked is None:
        assert got["answer"] is None and got["made"] is None, got
        assert got["said"]["ok"] is False and got["said"]["error"], got
    elif record is None:
        assert got["answer"]["ok"] is False, got
        assert got["said"] == {"ok": False, "error": got["answer"]["error"]}
        assert got["made"] is None
    else:
        assert got["answer"]["ok"] is True, got
        assert got["made"] == {"kind": panel, "generator_input": record}

