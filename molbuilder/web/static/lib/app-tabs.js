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
})(window);
