/* lib/drag-edge.js -- AN EDGE DRAGGED TO SET A WIDTH: THE ONE WAY
 * (`web/runtime.md` § 3).
 *
 * The primary button pressed on the edge asks `start()` for the width it
 * begins at; each move hands `move(width)` that width plus the distance
 * dragged; letting go calls `end()`; a double-click calls `reset()`.  THE
 * KEYBOARD PATH (`ui-contract.md` § 4.1): the edge takes the keys; an arrow
 * moves it a step, as a drag of that distance does, and Enter puts it back,
 * as a double-click does.  What the width is, its bounds and where it is
 * kept are the caller's (its callers: `web/runtime.md` § 3).
 *
 * WHILE IT DRAGS the edge is lit (`is-dragging`) and the page wears
 * `is-dragging-edge` (`.drag-edge`, `lib/page-shell.css`): the cursor stays
 * the edge's, no text
 * is selected, and the page's frames pass the pointer to the page -- a frame
 * takes every move made over it, and an edge between two frames is always
 * over one.
 */
const PAGE_DRAGGING = "is-dragging-edge";     // on the page's body
const EDGE_DRAGGED = "is-dragging";            // on the edge dragged
const KEY_STEP_PX = 32;                        // an arrow key's step
const KEY_STEPS = { ArrowLeft: -KEY_STEP_PX, ArrowRight: KEY_STEP_PX };

export function dragEdge(edge, { start, move, end, reset }) {
    let from = null;                    // where the drag began, while it drags

    edge.addEventListener("mousedown", (event) => {
        if (event.button !== 0) return;
        from = { x: event.clientX, width: start() };
        edge.classList.add(EDGE_DRAGGED);
        document.body.classList.add(PAGE_DRAGGING);
        event.preventDefault();
    });
    window.addEventListener("mousemove", (event) => {
        if (from) move(from.width + event.clientX - from.x);
    });
    window.addEventListener("mouseup", () => {
        if (!from) return;
        from = null;
        edge.classList.remove(EDGE_DRAGGED);
        document.body.classList.remove(PAGE_DRAGGING);
        end();
    });
    edge.addEventListener("dblclick", () => reset());

    edge.tabIndex = 0;
    edge.addEventListener("keydown", (event) => {
        const step = KEY_STEPS[event.key];
        if (step !== undefined) {
            move(start() + step);
            end();
        } else if (event.key === "Enter") {
            reset();
        } else {
            return;
        }
        event.preventDefault();
    });
}
