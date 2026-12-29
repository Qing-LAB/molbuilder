"""The tab line's menu of groups, under node (`web/tabs.md` § 1): a group
pointed at or focused opens its tabs beside it, one at a time; anything
outside the menu closes it -- a click elsewhere, the keys moving out, a click
into a frame, the page left -- its group's tabs shut with it; Escape closes
it, the keys back on its head when they were in it.

Run on a page as the app serves it: its markup on jsdom and the header's
script of the line (`lib/app-tabs.js`). A person's moves are points, clicks
and keys; a control that keeps its click to itself is one the page has, the
sidebar's row menu among them, stood in by a button that stops its click.
What a group shows is said as assistive technology reads it: its
`aria-expanded`.
"""
from __future__ import annotations

from support.node_esm import run_node, served_page


def test_a_group_opens_its_tabs_and_the_menu_closes_on_anything_outside(app_at):
    """On Results the person opens the menu by its head and points at Tasks:
    Tasks' tabs open, no other group's. They click Science: Science's open,
    Tasks' shut. They click on the page: the menu closes, and opened again it
    shows no group's tabs, nor when closed by its head. Then, the menu open
    each time: a click on a
    control that keeps it to itself, the keys moving out of the menu, a click
    into a frame (the window losing focus), the page left -- each closes it.
    Last, the keys on a group open its tabs, and Escape closes the menu, the
    keys back on its head.

    MUTATION THIS MUST FAIL AGAINST: the header not loading
    `lib/app-tabs.js`; pointing at a group not opening its tabs; two groups'
    tabs open at once; a group's tabs left open when the menu closes, by a
    click elsewhere or by its head; a click
    elsewhere leaving the menu open, or listened for after a control can stop
    it; the keys moving out, a click into a frame or the page left leaving it
    open; the keys on a group not opening its tabs; Escape leaving it open,
    or the keys nowhere."""
    page, classic = served_page(app_at, "/results")
    line = [c for c in classic if c.name == "app-tabs.js"]
    assert line, "the header loads the line's script"
    got = run_node(line, """
        const nav = document.querySelector("nav.app-tabs");
        const head = nav.querySelector("summary");
        const menu = head.parentElement;
        const group = (name) => [...nav.querySelectorAll("button")]
          .find((b) => b.textContent.trim() === name);
        const shown = () => [...nav.querySelectorAll("button")]
          .filter((b) => b.getAttribute("aria-expanded") === "true")
          .map((b) => b.textContent.trim());
        const seen = {};

        head.click();
        group("Tasks").dispatchEvent(new Event("pointerover", {bubbles: true}));
        seen.pointed = shown();
        group("Science").click();
        seen.clicked = shown();
        document.body.click();
        seen.clickElsewhere = [menu.open, shown()];
        head.click();
        seen.reopened = [menu.open, shown()];
        group("Tasks").dispatchEvent(new Event("pointerover", {bubbles: true}));
        head.click();
        await new Promise((settle) => setTimeout(settle, 0));
        head.click();
        seen.reopenedAfterItsHead = [menu.open, shown()];

        const keeper = document.createElement("button");
        keeper.addEventListener("click", (e) => e.stopPropagation());
        document.body.append(keeper);
        keeper.click();
        seen.clickKept = menu.open;

        head.click(); head.focus();
        keeper.focus(); seen.keysOut = menu.open;

        head.click();
        window.dispatchEvent(new Event("blur"));
        seen.intoAFrame = menu.open;
        head.click();
        window.dispatchEvent(new Event("pagehide"));
        seen.pageLeft = menu.open;

        head.click(); group("Information").focus();
        seen.focused = shown();
        document.activeElement.dispatchEvent(
          new KeyboardEvent("keydown", {key: "Escape", bubbles: true}));
        seen.escape = [menu.open, document.activeElement === head];
        console.log(JSON.stringify(seen));
    """, dom=page)
    assert got == {"pointed": ["Tasks"], "clicked": ["Science"],
                   "clickElsewhere": [False, []], "reopened": [True, []],
                   "reopenedAfterItsHead": [True, []],
                   "clickKept": False, "keysOut": False,
                   "intoAFrame": False, "pageLeft": False,
                   "focused": ["Information"], "escape": [False, True]}
