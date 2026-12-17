"""The page busy fence — ``lib/page-busy.js`` (ui-contract.md § 10).

One full-window cover for heavy user-triggered operations.  Properties
under guard, each named for its failure:

* while claimed, the COVER IS UP with the reason — a fence that holds
  state but paints nothing blocks nothing;
* ``claim()`` while claimed THROWS — two concurrent heavy operations
  would tangle the Cancel semantics;
* Cancel runs the cancelers and does NOT release — release belongs to
  the operation's ``finally``, after its abort path unwinds;
* ``release()`` is idempotent and lowers the cover;
* the KEYBOARD is fenced too, and Cancel is shown only with cancelers --
  Enter on the button just clicked would otherwise send again, uncovered
  by any Cancel (§ 10);
* ``run`` -- the way an operation takes the fence -- releases when the
  operation throws, and inside an outer claim runs there, neither throwing
  nor lowering that claim: a stuck cover, or one lowered mid-operation, is
  what a hand-rolled claim got wrong;
* focus comes back WHERE THE PERSON LEFT IT -- to the control that held
  it, or, when the fence went up as Tab or a click moved focus, to where it
  went; a control the operation redrew found again, never guessed: a value
  typed and Tab otherwise left the person on the page's body.

The module runs on a page's DOM (`support.node_esm.run_node`, ``dom``): the
cover drawn into it, the clicks, keys and focus moves the browser's own.
"""
from __future__ import annotations

import pytest

from support.node_esm import LIB, run_node

MODULE = LIB / "page-busy.js"

#: A PAGE AS AN OPERATION FINDS IT: a run card (its panel carries an id, as
#: Task setup's do) in the page's main column, and a button.
_MARKUP = """
<main><div id="ts-steppanel-2"></div></main>
<button id="send">Send</button>
"""


def _run(snippet: str) -> object:
    return run_node([MODULE], "const pageBusy = window.molbuilder.pageBusy;\n"
                    "const cover = () => document.querySelector("
                    "'.page-busy-cover');\n" + snippet, dom=_MARKUP)


def test_claim_raises_the_cover_with_the_reason():
    out = _run('''
        pageBusy.claim("Generating 3-D structure…", []);
        const panel = cover().querySelector(".page-busy-panel");
        console.log(JSON.stringify({
            claimed:  pageBusy.isClaimed(),
            reason:   pageBusy.reason(),
            hidden:   cover().hidden,
            ariaBusy: cover().getAttribute("aria-busy"),
            msg:      panel.querySelector(".page-busy-msg").textContent,
            hasSpinner: !!panel.querySelector(".spinner"),
            hasCancel:  !!panel.querySelector(".page-busy-cancel"),
        }));
    ''')
    assert out["claimed"] is True
    assert out["reason"] == "Generating 3-D structure…"
    assert out["hidden"] is False, "claimed but the cover is not up"
    assert out["ariaBusy"] == "true"
    assert out["msg"] == "Generating 3-D structure…", (
        "the user must see WHAT the page is busy doing")
    assert out["hasSpinner"] and out["hasCancel"]


def test_claim_while_claimed_throws_naming_both_reasons():
    out = _run('''
        pageBusy.claim("first op", []);
        let threw = false, msg = "";
        try { pageBusy.claim("second op", []); }
        catch (e) { threw = true; msg = e.message; }
        console.log(JSON.stringify({ threw, msg,
            stillFirst: pageBusy.reason() }));
    ''')
    assert out["threw"] is True, (
        "two concurrent claims tangle the Cancel semantics -- must throw")
    assert "first op" in out["msg"] and "second op" in out["msg"]
    assert out["stillFirst"] == "first op"


def test_cancel_runs_cancelers_in_order_and_does_not_release():
    out = _run('''
        const ran = [];
        pageBusy.claim("op", [
            () => ran.push("a"),
            () => { throw new Error("bad canceler"); },
            () => ran.push("b"),
        ]);
        cover().querySelector(".page-busy-cancel").click();
        console.log(JSON.stringify({
            ran, stillClaimed: pageBusy.isClaimed(),
        }));
    ''')
    assert out["ran"] == ["a", "b"], (
        "one bad canceler must not break the rest")
    assert out["stillClaimed"] is True, (
        "Cancel released the fence -- release belongs to the operation's "
        "finally, AFTER its abort path unwinds")


def test_release_lowers_the_cover_and_is_idempotent():
    """`ui-contract.md` § 10.  THE SILENT FAILURE: every heavy operation leaving
    the page under its cover."""
    out = _run('''
        pageBusy.claim("op", []);
        const up = cover().hidden;
        pageBusy.release();
        const lowered = cover().hidden;
        pageBusy.release();      // idempotent -- must not throw
        pageBusy.claim("again", []);   // reclaimable
        console.log(JSON.stringify({
            up, lowered,
            claimed: pageBusy.isClaimed(),
            reason:  pageBusy.reason(),
        }));
    ''')
    assert out["up"] is False
    assert out["lowered"] is True, "released, and the page is still covered"
    assert out["claimed"] is True and out["reason"] == "again"


def test_the_keyboard_is_fenced_and_cancel_shows_only_with_cancelers():
    """§ 10: a key pressed outside the cover does nothing while claimed, and
    focus rests on the cover -- on Cancel when there is one to run, on the
    panel when there is none -- until the release lets the page go."""
    out = _run('''
        const send = document.getElementById("send");
        // the button just clicked holds focus as the fence goes up
        send.focus();
        // ENTER ON IT: whether the page stopped the key.
        const stops = () => !send.dispatchEvent(new KeyboardEvent("keydown",
            { key: "Enter", bubbles: true, cancelable: true }));
        pageBusy.claim("nothing to cancel", []);
        const cancel = cover().querySelector(".page-busy-cancel");
        const hiddenWithout = cancel.hidden;
        const focusWithout = document.activeElement.className;
        const stopped = stops();
        pageBusy.release();
        const fencedAfter = stops();
        pageBusy.claim("cancellable", [() => {}]);
        const hiddenWith = cancel.hidden;
        const focusWith = document.activeElement.className;
        pageBusy.release();
        console.log(JSON.stringify({ hiddenWithout, focusWithout, stopped,
                                     fencedAfter, hiddenWith, focusWith }));
    ''')
    assert out["stopped"] is True, "a key outside the cover still acted"
    assert out["fencedAfter"] is False, "the release left the keyboard fenced"
    assert (out["hiddenWithout"], out["focusWithout"]) == (
        True, "page-busy-panel"), out
    assert (out["hiddenWith"], out["focusWith"]) == (
        False, "page-busy-cancel"), out


def test_run_releases_on_a_throw_and_composes_inside_a_claim():
    """§ 10: ``run`` claims, runs and releases in a ``finally``; held
    already, it runs the step inside the claim that holds it."""
    out = _run('''
        let during = null;
        const got = await pageBusy.run("Saving…", [], async () => {
            during = pageBusy.reason();
            return 7;
        });
        const afterOk = pageBusy.isClaimed();
        let thrown = null;
        try {
            await pageBusy.run("Failing…", [], async () => {
                throw new Error("the operation failed");
            });
        } catch (e) { thrown = e.message; }
        const afterThrow = pageBusy.isClaimed();
        pageBusy.claim("outer op", []);
        let inner = null;
        await pageBusy.run("a step", [], async () => {
            inner = pageBusy.reason();
        });
        const outerHeld = pageBusy.isClaimed() && pageBusy.reason();
        pageBusy.release();
        console.log(JSON.stringify({ during, got, afterOk, thrown,
                                     afterThrow, inner, outerHeld }));
    ''')
    assert (out["during"], out["got"], out["afterOk"]) == ("Saving…", 7, False)
    assert out["thrown"] == "the operation failed", out
    assert out["afterThrow"] is False, "a thrown operation left the cover up"
    assert out["inner"] == "outer op", "the step did not run inside the claim"
    assert out["outerHeld"] == "outer op", (
        "the step lowered the claim of the operation holding it")


#: The page's controls, made and taken out as a page does, focus moved by
#: the browser's own steps (``focus()``, ``blur()``).
_CONTROLS = """
    const page = document.querySelector("main");
    const card = document.getElementById("ts-steppanel-2");
    function node(tag, attrs, parent) {
        const n = document.createElement(tag);
        for (const [k, v] of Object.entries(attrs)) {
            if (k === "text") n.textContent = v; else n.setAttribute(k, v);
        }
        parent.appendChild(n);
        return n;
    }
    // A FOCUSED CONTROL TAKEN OUT says focus went to nothing, still in the
    // page as it says so -- as Chrome does; jsdom, as the standard, says
    // nothing, so it is said here where Chrome says it.
    function detach(n) {
        if (document.activeElement === n) {
            n.dispatchEvent(new FocusEvent("focusout",
                                           { bubbles: true, relatedTarget: null }));
        }
        n.remove();
    }
    const field = (name, attrs) => node("input",
        Object.assign({ "aria-label": name }, attrs || {}), card);
    // THE WRITE REDRAWS THE CARD: every field replaced by a new one.
    function redraw(names) {
        [...card.children].forEach(detach);
        return names.map((nm) => field(nm));
    }
    // A VALUE TYPED IN ``left`` AND THE FIELD LEFT for ``to`` (none: a click
    // on bare page).  The field's change -- its write -- runs as Chrome runs
    // it as focus leaves the field: no control named focused, before its
    // blur; jsdom fires no change on a move, so the field's blur fires it.
    async function typedAndLeft(left, to, endsAtOnce) {
        left.focus();
        left.addEventListener("change", () => {
            pageBusy.claim("Writing", []);
            // a write that ends inside the change, before the browser's move
            if (endsAtOnce) pageBusy.release();
        }, { once: true });
        left.addEventListener("blur", () => left.dispatchEvent(
            new Event("change", { bubbles: true })), { once: true });
        if (to) to.focus(); else left.blur();
        await Promise.resolve();        // the operation waits on the server
    }
"""

#: (what happened, the steps, the field focus is on after the release)
_FOCUS = [
    ("Tab: focus moves on to the next field, found again by its name",
     """const a = field("value for wall_slack");
        const n = field("value for mpi_np");
        await typedAndLeft(a, n);
        redraw(["value for wall_slack", "value for mpi_np"]);""",
     "value for mpi_np"),
    ("a click on bare page: focus is left on no control",
     """const a = field("value for wall_slack");
        await typedAndLeft(a, null);
        redraw(["value for wall_slack"]);""",
     None),
    ("a button that held focus gets it back",
     """const go = node("button", { text: "Prep" }, card);
        go.focus();
        pageBusy.claim("Prepping", []);""",
     "Prep"),
    ("Shift+Tab to a group's tab: found again by its id",
     """const nav = node("nav", {}, page);
        const tab = node("button", { id: "ts-steptab-1",
                                     text: "group 2 · device" }, nav);
        const a = field("value for wall_slack");
        await typedAndLeft(a, tab);
        detach(tab); detach(nav);
        redraw(["value for wall_slack"]);
        node("button", { id: "ts-steptab-1", text: "group 2, drawn again" },
             node("nav", {}, page));""",
     "group 2, drawn again"),
    ("a write ending inside Tab's move: focus moves on",
     """const a = field("value for time");
        const n = field("value for mem");
        await typedAndLeft(a, n, true);""",
     "value for mem"),
    ("a control the operation gave focus to keeps it",
     """const go = node("button", { text: "Prep" }, card);
        go.focus();
        pageBusy.claim("Prepping", []);
        const told = field("the refusal");
        told.focus();""",
     "the refusal"),
    ("two stages named alike, before Save refuses it: none is guessed",
     """const table = node("table", { id: "ts-stage-table" }, page);
        const cell = (nm) => node("input", { "aria-label": nm }, table);
        const a = cell("seed mesh_cutoff");
        const n = cell("seed mesh_cutoff");
        await typedAndLeft(a, n);
        detach(a); detach(n);
        cell("seed mesh_cutoff"); cell("seed mesh_cutoff");""",
     None),
    ("a second operation right after a button's: focus back on the button",
     """const go = node("button", { text: "Prep" }, card);
        go.focus();
        pageBusy.claim("Prepping", []);
        pageBusy.release();
        pageBusy.claim("Reading the folder again", []);
        await new Promise((r) => setTimeout(r, 0));   // it waits""",
     "Prep"),
    ("a button the operation disabled gets focus back once enabled again",
     """const go = node("button", { text: "Generate" }, card);
        go.focus();
        pageBusy.claim("Generating", []);
        go.disabled = true;
        await Promise.resolve();
        pageBusy.release();
        go.disabled = false;            // the caller, as its operation ends""",
     "Generate"),
    ("a control taken out with no operation running is not brought back",
     """const add = node("button", { text: "+ Add setting" }, card);
        add.focus();
        detach(add);                    // its card drawn again, unfenced
        node("button", { text: "+ Add setting" }, card);
        await Promise.resolve();
        // later, an operation that starts with nothing focused
        pageBusy.claim("Proposing the stages", []);""",
     None),
    ("the window left while a write runs: focus comes back where it went",
     """const a = field("value for wall_slack");
        const n = field("value for mpi_np");
        await typedAndLeft(a, n);
        // THE WINDOW LEFT: jsdom keeps no focus of the window's own -- the
        // document says it has none, and the field hears focus go to
        // nothing, as Chrome says it.
        document.hasFocus = () => false;
        n.dispatchEvent(new FocusEvent("focusout",
                                       { bubbles: true, relatedTarget: null }));
        await Promise.resolve();
        redraw(["value for wall_slack", "value for mpi_np"]);""",
     "value for mpi_np"),
]


@pytest.mark.parametrize("what,steps,lands", _FOCUS,
                         ids=[r[0] for r in _FOCUS])
def test_focus_comes_back_where_the_person_left_it(what, steps, lands):
    """§ 10: a control that held focus gets it back at the release; a fence
    that went up while focus was moving -- a field's change runs as Tab or a
    click leaves it, the body named focused -- leaves the move to finish, and
    focus comes back to where it went; a control the operation redrew is
    found again by its id, or by its name in its container when one control
    there carries it.  Through 2.68.2 the release found nothing to give focus
    to, and a value typed and Tab left the person on the page's body.

    MUTATIONS THIS MUST FAIL AGAINST: the claim taking focus while it was
    moving; the release refocusing only a control still in the page; the
    record kept when focus went to nothing; a redraw taking the focused
    control out taken for a click on bare page; the record kept for a
    control already out of the page when an operation begins; the window
    leaving taken for a click on bare page; focus given back at once, before the caller
    ended its operation and inside a move the browser is making; a give-back
    skipped while another operation holds the fence; focus taken from a
    control that has it; a name two controls carry taken for the first."""
    out = _run(_CONTROLS + steps + """
        await Promise.resolve();        // the operation's last step returns
        pageBusy.release();
        await new Promise((r) => setTimeout(r, 0));
        const at = document.activeElement;
        console.log(JSON.stringify({ lands: (at && at !== document.body)
            ? (at.getAttribute("aria-label") || at.textContent) : null }));
    """)
    assert out == {"lands": lands}, what
