/**
 * A PAGE'S RAIL FITS THE PANE (`web/ui-contract.md` § 3.1).
 *
 * The pane a rail sits in (`.app-body > .app-content`) is shorter than the
 * window by the header, the tabs and the notices, so a rail capped at the
 * window's height hid its last part below the window's edge.  The room the
 * rail has is measured and set on the pane as `--rail-room`, again whenever
 * the pane's size changes: the pane's height less what lies below the rail's
 * column -- the page's bottom paddings and margins, read from the layout, so
 * the answer is the same whether the page's cards have loaded yet or not --
 * and the rail fits at the page's top and at its end alike.  The rail's cap reads it
 * (`form-components.css` `.page-aside`).  Loaded by the pages with a rail:
 * Task setup and the Transport tab.
 */
const pane = document.querySelector(
    "body[data-sidebars] .app-body > .app-content");
const rail = pane && pane.querySelector(".page-aside");
if (rail && typeof ResizeObserver === "function") {
    const column = rail.parentElement;
    const px = (el, side) => parseFloat(getComputedStyle(el)[side]) || 0;
    const said = () => {
        // WHAT LIES BELOW THE COLUMN: from its bottom to the end of the
        // pane's content -- each enclosing box's bottom padding and margin,
        // up to the pane's own bottom padding.
        let below = px(pane, "paddingBottom");
        let inner = column;
        for (let box = column.parentElement; box && box !== pane;
             box = box.parentElement) {
            below += box.getBoundingClientRect().bottom
                - inner.getBoundingClientRect().bottom;
            inner = box;
        }
        below += px(inner, "marginBottom");
        pane.style.setProperty(
            "--rail-room", Math.max(0, pane.clientHeight - below) + "px");
    };
    new ResizeObserver(said).observe(pane);
    said();
}
