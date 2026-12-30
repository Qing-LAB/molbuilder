/* lib/app-tabs.js -- THE TAB LINE'S MENU OF GROUPS (`web/tabs.md` § 1).
 *
 * The page header draws the line's first stage, the browser's own
 * `<details>`: its head, and under it the menu of groups, each group holding
 * its tabs, a cascade. Here the group pointed at, focused or clicked opens
 * its tabs beside it -- one group at a time, said by its `aria-expanded`,
 * which the sheet draws. The first stage open is closed by anything outside
 * it -- a click elsewhere, taken before any control can keep it to itself; a
 * click into a frame (JupyterLab's), which the page sees only as its window
 * losing focus; the keys moving out of it; the page left, so Back never
 * brings it back open -- and by Escape, which gives the keys back to its head
 * when they were in it. However it closes, no group stays open in it.
 *
 * AND A TAB SHOWN BESIDE THE PAGE (`web/jupyter.md` § 4.4), for the page
 * that shows one -- JupyterLab's, whose header draws every group's ribbon,
 * the first group's shown: `molbuilder.tabLine.light(path)` lights the tab at
 * `path` -- its group named by the head and lit in the menu, its ribbon
 * shown, the tab lit there and in the menu -- and `light(null)` gives the
 * line back to the page; `openWith(open)` has a tab chosen on the line, by
 * a plain click on the ribbon or in the menu, handed to `open(href)` in
 * place of the page leaving, the menu closed -- a click that asks for a new
 * browser tab is the browser's still -- and `openWith(null)` lets the line
 * lead away again.
 *
 * AND A PAGE'S OWN CONTROL AT THE LINE'S END, before the tabs set apart:
 * `molbuilder.tabLine.control(element)` puts it there, drawn as the line
 * draws it (`.app-tabs__control`), in place of the one before;
 * `control(null)` takes it away. JupyterLab's page puts its layout switch
 * there (`web/jupyter.md` § 4.4).
 *
 * A CLASSIC SCRIPT the header loads after the line.
 */
(function (root) {
    "use strict";

    var doc = root.document;

    function opened() {
        return doc.querySelector("nav.app-tabs .app-tabs__first-stage[open]");
    }

    /* The group whose tabs show in the first stage `stage`: `group`, or
     * none. */
    function openGroup(stage, group) {
        stage.querySelectorAll(".app-tabs__group").forEach(function (each) {
            each.querySelector("button").setAttribute(
                "aria-expanded", String(each === group));
        });
    }

    function closeUnless(inside) {
        var stage = opened();
        if (!stage || (inside && stage.contains(inside))) return;
        stage.open = false;
        openGroup(stage, null);
    }

    /* A pointer or the keys on a group of the menu: its tabs show. */
    function pointAt(target) {
        var group = target.closest && target.closest("nav.app-tabs .app-tabs__group");
        if (group) openGroup(group.closest(".app-tabs__first-stage"), group);
    }

    doc.addEventListener("click", function (event) {
        closeUnless(event.target);
        pointAt(event.target);
    }, true);
    doc.addEventListener("pointerover", function (event) { pointAt(event.target); });
    doc.addEventListener("focusin", function (event) {
        closeUnless(event.target);
        pointAt(event.target);
    });
    doc.addEventListener("toggle", function (event) {   /* closed by its head */
        var stage = event.target;
        if (stage.matches && stage.matches("nav.app-tabs .app-tabs__first-stage")
                && !stage.open) {
            openGroup(stage, null);
        }
    }, true);
    root.addEventListener("blur", function () { closeUnless(null); });
    root.addEventListener("pagehide", function () { closeUnless(null); });

    doc.addEventListener("keydown", function (event) {
        var stage = opened();
        if (event.key !== "Escape" || !stage) return;
        var keysInside = stage.contains(doc.activeElement);
        closeUnless(null);
        if (keysInside) stage.querySelector("summary").focus();
    });

    /* ---- A tab shown beside the page ------------------------------------ */

    var TAB_OF_A_GROUP = "nav.app-tabs .app-tabs__group-tabs a, "
                       + "nav.app-tabs .app-tabs__ribbon a";
    var nav = doc.querySelector("nav.app-tabs");
    var ownRibbon = nav.querySelector(".app-tabs__ribbon:not([hidden])");
    var opener = null;

    function light(path) {
        var shown = ownRibbon;
        nav.querySelectorAll(TAB_OF_A_GROUP).forEach(function (tab) {
            var here = path !== null && tab.pathname === path;
            tab.classList.toggle("is-active", here);
            if (!tab.closest(".app-tabs__ribbon")) return;
            if (here) {
                shown = tab.closest(".app-tabs__ribbon");
                tab.setAttribute("aria-current", "true");
            } else {
                tab.removeAttribute("aria-current");
            }
        });
        nav.querySelectorAll(".app-tabs__ribbon").forEach(function (ribbon) {
            ribbon.hidden = ribbon !== shown;
        });
        nav.querySelectorAll(".app-tabs__group > button").forEach(function (group) {
            group.classList.toggle("is-active",
                                   group.dataset.group === shown.dataset.group);
        });
        nav.querySelector(".app-tabs__head").textContent = shown.dataset.group;
    }

    function openWith(open) { opener = open; }

    doc.addEventListener("click", function (event) {
        if (!opener || event.defaultPrevented || event.button !== 0
                || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) {
            return;
        }
        var tab = event.target.closest && event.target.closest(TAB_OF_A_GROUP);
        if (!tab) return;
        event.preventDefault();
        closeUnless(null);
        opener(tab.getAttribute("href"));
    });

    /* ---- A page's own control at the line's end ------------------------ */

    var slot = nav.querySelector(".app-tabs__control-slot");

    function control(element) {
        slot.replaceChildren();
        if (!element) return;
        element.classList.add("app-tabs__control");
        slot.appendChild(element);
    }

    root.molbuilder = root.molbuilder || {};
    root.molbuilder.tabLine = Object.freeze({ light: light, openWith: openWith,
                                              control: control });
})(window);
