/* lib/beside-lab.js -- A PAGE SHOWN BESIDE LAB (`web/jupyter.md` § 4.4,
 * `ui-contract.md` § 1, item 6).
 *
 * The JupyterLab page sets a molbuilder tab beside Lab in a frame it marks
 * `data-beside-lab`.  A page in that frame marks its `<html>` the same, and
 * is drawn with no banner (`page-shell.css`) and no tab line (`tabs.css`):
 * the JupyterLab page's line is the one.  A link followed inside the frame loads a page that finds
 * the same frame, so it is drawn the same way.
 *
 * A CLASSIC SCRIPT the page head loads, blocking, so the mark is there
 * before the page is drawn and no banner shows for a moment.  The mark's
 * name is published here, the one spelling the JupyterLab page sets its
 * frame with (`MARK`).
 */
(function (root) {
    "use strict";

    var MARK = "data-beside-lab";

    var frame = root.frameElement;      // null in no frame, or another origin's
    if (frame && frame.hasAttribute(MARK)) {
        root.document.documentElement.setAttribute(MARK, "");
    }

    root.molbuilder = root.molbuilder || {};
    root.molbuilder.besideLab = Object.freeze({ MARK: MARK });
})(window);
