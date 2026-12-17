/* VibrationView — the sealed layer. Level 4 of docs/web/vibrationview.md § 7, § 9.3.
 *
 * Module:    lib/vibrationview/ — INTERNAL, and the most internal of all. The
 *            contract deliberately does not name this file (§ 15): no consumer
 *            names it and neither does the document. The underscore is what
 *            keeps that true.
 * Called by: index.js — every draw the handle causes;
 *            _export.js — the capture doors.
 *            Nothing else, ever.
 *
 * The ONLY file in this module that names 3Dmol. Nothing above it knows the
 * library exists, which is what makes "the graphics library is invisible" (§ 5.4)
 * a property of the code rather than a habit.
 *
 * It answers NO question about the structure, the frame, or the camera (§ 9.3).
 * What "held still" and the caption LOOK like is decided here and nowhere else:
 * the layer above says which atoms are held still and what the caption says,
 * never what colour or font either should be.
 *
 * ── Carried, not invented ────────────────────────────────────────────────────
 * Three things below are hard-won knowledge about a library that punishes
 * guessing; the third was MEASURED against a real browser. All three are marked
 * in place.
 */
"use strict";


/* ── Appearance, decided HERE ─────────────────────────────────────────────── */

// A vibration is read by watching atoms move relative to each other, so the
// representation shows every bond and hides nothing behind a big sphere.
const STYLE = { stick: { radius: 0.15 }, sphere: { scale: 0.25 } };
// Ångström and scale factors, not appearance: they say how thick a bond is drawn
// relative to the molecule, which no stylesheet can express.

/* ── Names and values that live in the stylesheet ────────────────────────────
 *
 * There are no colours or sizes in this file. WebGL cannot be styled and a canvas
 * cannot hold a `<div>`, so two appearance values have to reach code — and they
 * are READ from the module's own sheet rather than written down a second time
 * here (§ 13: no value written twice). A token the sheet does not answer hands
 * the library nothing: its own ground, the atoms in their own colours.
 *
 * Everything the caption looks like is read the same way, off the live element,
 * so the compositor reproduces what the browser drew rather than a second styling
 * of its own (§ 12.3, § 13).
 *
 * The class names are the sheet's hooks, named here alone: the window's, the
 * failed box's (`fail`), the caption's and the surface's. */
const ROOT_CLASS    = "vibview-window";
const FAILED_CLASS  = "vibview-window--failed";
const CAPTION_CLASS = "vibview-caption";
const SURFACE_CLASS = "vibview-surface";

const GROUND      = "--vibview-ground";
const HELD_STILL  = "--vibview-held-still";

const root = (typeof window !== "undefined") ? window : globalThis;


/* The module links its own stylesheet (§ 13 says why), resolved from this file's
 * own URL so it never hardcodes where it is served from. */
const STYLESHEET_ID = "vibrationview-style";

/* AWAITED, not fired and forgotten.
 *
 * A `<link>` loads asynchronously, so the tokens it declares are not readable the
 * instant it is appended — and this layer reads two of them to build the drawing
 * surface. Appending and carrying on would give every first mount none of them.
 *
 * `mount` is asynchronous (§ 8), so waiting costs a caller nothing. */
function ensureStylesheet() {
    if (typeof document === "undefined") return Promise.resolve();
    if (document.getElementById(STYLESHEET_ID)) return Promise.resolve();
    return new Promise(function (resolve) {
        try {
            const link = document.createElement("link");
            link.id   = STYLESHEET_ID;
            link.rel  = "stylesheet";
            link.href = new URL("./_style.css", import.meta.url).href;
            // Resolve either way: a viewer drawn in the library's own colours
            // is better than one that never appears because a sheet 404'd.
            link.onload  = function () { resolve(); };
            link.onerror = function () { resolve(); };
            document.head.appendChild(link);
        } catch (_) { resolve(); }
    });
}


/* A token of the module's own sheet, as the browser resolved it on ``el`` --
 * "" where it answers none. */
function readCssVar(el, name) {
    if (!el || typeof getComputedStyle !== "function") return "";
    try {
        return getComputedStyle(el).getPropertyValue(name).trim();
    } catch (_) { return ""; }
}

function xyzText(elements, positions) {
    const lines = [String(positions.length), "vibrationview"];
    for (let i = 0; i < positions.length; i++) {
        const p = positions[i];
        lines.push((elements[i] || "C") + " " + p[0] + " " + p[1] + " " + p[2]);
    }
    return lines.join("\n");
}

/* ── The windows, kept and lent (§ 9.3a) ─────────────────────────────────────
 *
 * A WINDOW is one library view, living for good in an element this layer owns.
 * The library has no teardown: a view it makes puts listeners on the page and
 * an observer on its element, holds a graphics context, and offers no way to
 * take any of it back. So a window is never thrown away -- a mount takes one,
 * its dispose gives it back, and the page holds as many as were ever open on it
 * at once.
 *
 * KEPT holds the windows no viewer is using, cleared -- nothing any viewer was
 * given.
 */
const KEPT = [];

/* The camera a new window opens with: no turn, no shift. */
const NEW_WINDOW_VIEW = [0, 0, 0, 0, 0, 0, 0, 1];

function takeWindow(hostEl, ground) {
    const kept = KEPT.pop();
    if (kept) {
        hostEl.appendChild(kept.el);
        /* A WINDOW TAKEN IS A NEW ONE: the ground is this host's, and the camera
         * a new window's -- `setStructure` fits it from there. Its size the
         * library follows, as for any window: it watches the element. */
        if (ground) {
            try { kept.viewer.setBackgroundColor(ground, 1); } catch (_) {}
        }
        try { kept.viewer.setView(NEW_WINDOW_VIEW); } catch (_) {}
        return kept;
    }
    const $3Dmol = root.$3Dmol;
    const el = (hostEl.ownerDocument || root.document).createElement("div");
    el.className = SURFACE_CLASS;
    hostEl.appendChild(el);
    const config = { defaultcolors: $3Dmol.elementColors.Jmol };
    if (ground) config.backgroundColor = ground;
    try {
        return { el: el, viewer: $3Dmol.createViewer(el, config) };
    } catch (e) {
        try { el.remove(); } catch (_) {}
        throw e;
    }
}

function keepWindow(win) {
    // Everything drawn goes: models, shapes, labels.
    try { win.viewer.clear(); } catch (_) {}
    try { win.el.remove(); } catch (_) {}
    KEPT.push(win);
}


/* ── A viewer that could not be built (§ 8) ─────────────────────────────────
 *
 * Says so where the molecule would have been: the host made the failed box,
 * its words the reason. What the box looks like is the sheet's. */
export function fail(hostEl, message) {
    try {
        if (hostEl && hostEl.classList) {
            hostEl.classList.add(ROOT_CLASS, FAILED_CLASS);
        }
        if (hostEl && "textContent" in hostEl) hostEl.textContent = message;
    } catch (_) {}
}


/* ── One drawing surface ──────────────────────────────────────────────────── */

export async function create(hostEl) {
    if (!root.$3Dmol) {
        throw new Error("vibrationview: the drawing library must be loaded first");
    }
    // The class is the sheet's hook, and it goes on FIRST: the tokens are declared
    // on it, so reading one before it is applied reads nothing. Added here rather
    // than asked of the host, for the same reason the <link> is (§ 13) — a page
    // that has to remember it can forget it, and the failure is silent.
    try { hostEl.classList.add(ROOT_CLASS); } catch (_) {}
    await ensureStylesheet();

    const ground   = readCssVar(hostEl, GROUND);
    const heldGrey = readCssVar(hostEl, HELD_STILL);
    const win      = takeWindow(hostEl, ground);
    const viewer   = win.viewer;

    // Everything this layer holds. Note what is NOT here: a frame number, a
    // phase, an amplitude, a mode. It draws what it is handed (§ 9.3).
    const state = {
        disposed:  false,
        heldStill: [],       // indices, so a coord change can re-apply the grey
        labelText: null,     // what the caption says; the layer above owns the words
        captionEl: null,     // the DOM overlay that shows them (§ 12.3)
        composite: null,     // the 2-D canvas an export reads (see compose())
        ground:    ground,
        captureSize: null,   // [width, height] an export asked, while it runs
    };

    function canvasEl() {
        try { return hostEl.querySelector("canvas"); } catch (_) { return null; }
    }

    function mainModel() {
        try { return viewer.getModel() || null; } catch (_) { return null; }
    }

    /* CARRIED KNOWLEDGE (1 of 3) — THE ONE THAT MATTERS.
     *
     * 3Dmol caches its representation meshes (stick cylinders, sphere instances)
     * at `setStyle` time. Writing `atom.x/y/z` afterwards updates the data model
     * and NOT the scene: `render()` redraws the OLD mesh, so the molecule sits
     * perfectly still while the coordinates advance underneath it. Re-applying
     * the style spec is what regenerates the geometry at the new positions.
     *
     * This is why § 10's "a tick moves atoms, it does not rebuild the drawing"
     * is true of the MODEL and not of the meshes: the parse, the element
     * identities and the bond topology are established once, and the per-frame
     * cost is one style pass over the atoms — O(atoms), not O(1). At the few
     * hundred atoms this project targets that is the difference between smooth
     * and smooth; it is not free.
     */
    function restyle() {
        // Always followed by a paint, so it does its own: half of the pair is a
        // style rebuilt and never shown.
        try { viewer.setStyle({}, STYLE); } catch (_) {}
        if (state.heldStill.length && heldGrey) {
            const grey = {
                stick:  { radius: STYLE.stick.radius, color: heldGrey },
                sphere: { scale:  STYLE.sphere.scale,  color: heldGrey },
            };
            try { viewer.setStyle({ index: state.heldStill, model: 0 }, grey); }
            catch (_) {}
        }
        paint();
    }

    function paint() {
        if (state.disposed) return;
        try { viewer.render(); } catch (_) {}
    }

    /* CARRIED KNOWLEDGE (3 of 3), and this one was measured rather than
     * remembered. The caption is a DOM overlay, NOT a mark inside the 3D scene.
     *
     * The design called for a label drawn into the canvas, so that it would ride
     * into an exported picture for free. Against a real browser that turns out to
     * be impossible with this library: a `useScreenCoordinates` label draws
     * NOTHING — `addLabel` returns an object, `render()` runs, and the pixels are
     * byte-identical with it and without it, on screen and in `pngURI` alike —
     * while a scene-positioned label does draw, and rides the camera, which is
     * not a caption.
     *
     * So the caption is a div over the canvas, exactly as MolView's corner badge
     * has been for months, and an export COMPOSITES it in on purpose (compose()).
     * The rule the design wanted survives — the caption is in the file — and only
     * the mechanism changed.
     */
    function drawLabel() {
        if (state.disposed) return;
        if (!state.captionEl) {
            // Nothing to say and nothing built yet: build nothing. A viewer that
            // never carries a caption should not carry an empty element for one.
            if (!state.labelText) return;
            if (typeof document === "undefined") return;
            const el = document.createElement("div");
            el.className = CAPTION_CLASS;
            el.hidden = true;
            try { hostEl.appendChild(el); } catch (_) { return; }
            state.captionEl = el;
        }
        const el = state.captionEl;
        el.textContent = state.labelText || "";
        el.hidden = !state.labelText;
    }

    /* ONE composited picture, and both ways out read it (§ 5.3).
     *
     * The drawing library paints a WebGL canvas; the caption is a div beside it.
     * A picture of "what is on screen" is therefore both, drawn onto one 2-D
     * canvas — and doing it in one place is what keeps a snapshot and a recorded
     * frame from being two different pictures.
     *
     * The caption is drawn from the computed style of the live element, so the
     * stylesheet stays the ONE place its appearance is declared (§ 13), and it is
     * scaled by how much bigger the capture is than the screen — an export
     * several thousand pixels wide would otherwise carry a caption sized for a
     * box a few hundred wide, which is the speck § 12.3 warns about. */
    /* THE SIZE A CAPTURE ASKED, HELD: the library sizes its drawing buffer
     * through `setWidth`/`setHeight` at its renderer's pixel ratio (the half
     * pixel lands the buffer's floor on the size asked) and sets the
     * camera's aspect, so nothing is stretched; the box on screen keeps its
     * size.  The library also watches its container and puts the on-screen
     * size back when the box reports a change, so the size is asked again
     * before each frame whose buffer it has been put back on. */
    function holdCaptureSize() {
        const c = canvasEl();
        const want = state.captureSize;
        if (!c || !want || (c.width === want[0] && c.height === want[1])) return;
        const renderer = typeof viewer.getRenderer === "function"
            ? viewer.getRenderer() : null;
        const ratio = (renderer && renderer.devicePixelRatio) || 1;
        const onScreen = [c.style.width, c.style.height];
        viewer.setWidth((want[0] + 0.5) / ratio);
        viewer.setHeight((want[1] + 0.5) / ratio);
        c.style.width = onScreen[0];
        c.style.height = onScreen[1];
        paint();
    }

    function compose() {
        holdCaptureSize();
        const src = canvasEl();
        if (!src) return null;
        if (!state.composite) {
            if (typeof document === "undefined") return null;
            state.composite = document.createElement("canvas");
        }
        const out = state.composite;
        /* Assigning `width` resets the drawing surface even when the value has not
         * changed — that is what the property does, not a quirk. During a
         * recording this runs once per frame, so assigning unconditionally would
         * buy a full canvas reallocation per frame in the path that is already the
         * expensive one. */
        if (out.width !== src.width)   out.width = src.width;
        if (out.height !== src.height) out.height = src.height;
        const g = out.getContext("2d");
        if (!g) return null;
        g.clearRect(0, 0, out.width, out.height);
        g.drawImage(src, 0, 0);

        const el = state.captionEl;
        if (el && !el.hidden && el.textContent) {
            let cs = null;
            try { cs = getComputedStyle(el); } catch (_) {}
            // How much bigger the captured buffer is than the element on screen.
            const shown = (hostEl.clientWidth || src.width) || 1;
            const k = src.width / shown;
            const fontPx = (parseFloat(cs && cs.fontSize) || 12) * k;
            const padX   = (parseFloat(cs && cs.paddingLeft) || 6) * k;
            const padY   = (parseFloat(cs && cs.paddingTop) || 3) * k;
            // WHERE it sits is the stylesheet's too, read like everything else.
            // Repeating the corner here as a literal would mean moving the
            // caption in CSS and having the exported one stay where it was.
            const x      = (parseFloat(cs && cs.left) || 8) * k;
            const y      = (parseFloat(cs && cs.top)  || 8) * k;

            // The line height is the sheet's as well, so the exported caption's
            // box matches the one on screen.
            const lineH = parseFloat(cs && cs.lineHeight);
            const lineHpx = isFinite(lineH) ? lineH * k : fontPx * 1.35;
            g.font = fontPx + "px " + ((cs && cs.fontFamily) || "sans-serif");
            g.textBaseline = "top";

            /* IT WRAPS AS ON SCREEN (§ 12.3): the sheet lets the caption be as
             * wide as the window less its corner on each side, and a longer
             * one breaks between words there instead of running off the edge;
             * the box, its edge and its rounded corners are the sheet's. */
            const room = Math.max(1, src.width - 2 * x - 2 * padX);
            const lines = [];
            for (const word of el.textContent.split(/\s+/).filter(Boolean)) {
                const last = lines.length ? lines[lines.length - 1] : null;
                const joined = last === null ? word : last + " " + word;
                if (last !== null && g.measureText(joined).width <= room) {
                    lines[lines.length - 1] = joined;
                } else {
                    lines.push(word);
                }
            }
            const textW = Math.max(...lines.map((l) => g.measureText(l).width));
            const boxW = Math.min(textW, room) + 2 * padX;
            const boxH = lines.length * lineHpx + 2 * padY;
            const radius = (parseFloat(cs && cs.borderTopLeftRadius) || 0) * k;
            const edge   = (parseFloat(cs && cs.borderTopWidth) || 0) * k;
            g.beginPath();
            if (typeof g.roundRect === "function") g.roundRect(x, y, boxW, boxH, radius);
            else g.rect(x, y, boxW, boxH);
            if (cs && cs.backgroundColor) {
                g.fillStyle = cs.backgroundColor;
                g.fill();
            }
            if (edge > 0) {
                g.lineWidth = edge;
                g.strokeStyle = (cs && cs.borderTopColor) || "transparent";
                g.stroke();
            }
            if (cs && cs.color) g.fillStyle = cs.color;
            lines.forEach((line, i) => {
                g.fillText(line, x + padX, y + padY + i * lineHpx);
            });
        }
        return out;
    }

    return {
        /* Draw one structure: the model, the elements and the bond topology —
         * the things every later frame reuses. The shapes were checked by the one
         * caller this layer has (§ 9.3), and checking again here would not make
         * anything safer; it would make one rule live in two places. */
        setStructure(elements, positions) {
            if (state.disposed) return false;
            try {
                viewer.removeAllModels();
                viewer.addModel(xyzText(elements, positions), "xyz");
            } catch (_) { return false; }
            restyle();
            return true;
        },

        /* Move the atoms already drawn. The style pass is not optional — see the
         * carried note above. */
        setAtomCoords(coords) {
            if (state.disposed || !Array.isArray(coords)) return;
            try {
                const model = mainModel();
                const atoms = model ? model.selectedAtoms({}) : [];
                const n = Math.min(atoms.length, coords.length);
                for (let i = 0; i < n; i++) {
                    atoms[i].x = coords[i][0];
                    atoms[i].y = coords[i][1];
                    atoms[i].z = coords[i][2];
                }
            } catch (_) { return; }
            restyle();
        },

        /* WHICH atoms are held still. What that looks like is this layer's.
         *
         * Taken as given, like the structure above: the caller derives this set
         * from the same reading of the basis that refuses a mode which does not
         * fit (§ 6.3), so there is nothing here for a filter to catch. */
        setHeldStill(indices) {
            if (state.disposed) return;
            state.heldStill = indices;
            restyle();
        },

        setLabel(text) {
            if (state.disposed) return;
            state.labelText = (text === null || text === undefined || text === "")
                ? null : String(text);
            drawLabel();
            paint();
        },

        refit() {
            if (state.disposed) return;
            try { viewer.zoomTo(); } catch (_) {}
            paint();
        },

        /* CARRIED KNOWLEDGE (2 of 3). Getting an export's size means resizing the
         * REAL canvas — the picture comes from the surface that is already there,
         * not a second one built for the occasion. `viewer.resize()` is the entry
         * that updates both the WebGL viewport and the canvas pixel buffer;
         * setting `canvas.width` alone leaves the viewport at the old size and the
         * render comes back letterboxed.
         *
         * Returns the undo rather than remembering what to undo, so nothing ever
         * has to ASK this layer how big it was or what colour it had — questions
         * § 9.3 refuses like all the others. */
        beginCapture(opts) {
            if (state.disposed) return function () {};
            opts = opts || {};
            const c = canvasEl();
            const origGround = state.ground;
            let resized = false;

            /* THE PICTURE IS THE SIZE ASKED, through the library's own
             * sizing: `setWidth`/`setHeight` size the drawing buffer at the
             * renderer's pixel ratio and set the camera's aspect, so the
             * frame is `width` x `height` pixels and nothing is stretched
             * (a canvas set by hand is put back by the library's next
             * `resize`, which reads the on-screen box).  The half pixel lands
             * the buffer's floor on the size asked; the box on screen keeps
             * its size meanwhile, and `resize` restores the rest after. */
            if (c && opts.width > 0 && opts.height > 0) {
                try {
                    state.captureSize = [Math.round(opts.width),
                                         Math.round(opts.height)];
                    holdCaptureSize();
                    resized = true;
                } catch (_) { resized = false; state.captureSize = null; }
            }
            if (opts.background !== undefined && opts.background !== null) {
                try {
                    if (opts.background === "transparent") {
                        viewer.setBackgroundColor(0x000000, 0);
                    } else {
                        viewer.setBackgroundColor(opts.background, 1);
                    }
                    state.ground = opts.background;
                } catch (_) {}
            }
            paint();

            return function endCapture() {
                if (state.disposed) return;
                if (resized && c) {
                    state.captureSize = null;
                    try { viewer.resize(); } catch (_) {}
                }
                if (state.ground !== origGround) {
                    try { viewer.setBackgroundColor(origGround, 1); } catch (_) {}
                    state.ground = origGround;
                }
                paint();
            };
        },

        /* What is on screen, as one picture: the molecule AND its caption, drawn
         * onto a single surface. No size argument — changing what is drawn is
         * beginCapture's job (§ 9.3).
         *
         * It hands back the surface rather than a file, because encoding is not
         * this layer's business: one caller wants PNG bytes, one wants to add it
         * to a GIF, one wants to record a stream off it. Returning a picture
         * serves all three.
         */
        compositeCanvas() {
            return state.disposed ? null : compose();
        },

        /* The window goes back to be kept (§ 9.3a). */
        dispose() {
            if (state.disposed) return;
            state.disposed = true;
            try { if (state.captionEl) state.captionEl.remove(); } catch (_) {}
            state.captionEl = null;
            state.composite = null;
            keepWindow(win);
            try { hostEl.innerHTML = ""; } catch (_) {}
            try { if (hostEl.classList) hostEl.classList.remove(ROOT_CLASS); } catch (_) {}
        },
    };
}
