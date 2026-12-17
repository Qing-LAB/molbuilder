/* MolView — the sealed layer: the only code in the module that names 3Dmol.
 *
 * Contract: docs/web/molview.md § 9.9, § 9.8, § 7 level 7, § 10.6, § 10.7.
 * Owns:     the DRAWING COPY — the movie, the camera, the styles, the picking,
 *           the highlight spheres. It draws the frame it is handed. (The camera
 *           is here because a window must have a point of view; § 9.6 is why
 *           nothing above it keeps one.)
 * Called by: level 6 — the drawing commands — and nothing else, ever.
 *
 * It answers EXACTLY TWO questions, and both are about itself (§ 9.9):
 *   hasMovie()         — is there a movie loaded at all?
 *   drawnFrameCount()  — how many frames does it have?
 * Both exist so the layer above can find out whether its own last instruction
 * landed (§ 10.10). Neither answer ever reaches a user.  Beside them it carries
 * two things of the window up verbatim (§ 9.7): the camera's pose
 * (`getCamera`, which § 9.6's lane stores) and the picture (`capture`).
 *
 * NEVER (§ 7 level 7):
 *   - keep its own frame number, or be a source of truth about coordinates;
 *   - offer any way to read coordinates out, or to ask which frame is showing.
 *     "Everything else, it refuses."
 *
 * The line is not a loophole: "did what I told you to do land?" is a check;
 * "what is the structure?" is a question about the truth, and the truth is not
 * here. Everything this layer holds is either DERIVED (the drawing copy, worked
 * out from the master copy every redraw) or GIVEN to it.
 *
 * ── Carried knowledge ─────────────────────────────────────────────────────────
 * The bodies below hold hard-won knowledge about a library that punishes
 * guessing; each piece is marked CARRIED KNOWLEDGE in place.
 *
 * The card scaffold and info line live in mount.js; the knob bar, frame strip,
 * animation interval, export menu and snapshot in ui.js (§ 11.4). This layer is
 * handed finished data and normalises nothing.
 *
 * The axis triad's geometry is worked out from the cell above (§ 10.3, "the
 * cell box and the axes are worked out once"), and it arrives here as ordinary
 * overlay arrows carrying their own colours.
 */
"use strict";


/* ── Appearance constants owned by THIS layer ─────────────────────────────────
 *
 * § 6.5: per-frame data says which arrows exist and where they point, and
 * nothing else. What they LOOK like is decided here, from the set handed in — a
 * `color` or a `radius` riding on per-frame data is the defect that rule exists
 * to catch.
 */

// The largest force in the set draws gold and the rest ramp dim-red -> orange-red
// by RELATIVE magnitude, the shaft thickening the same way, so the eye lands on
// the atom under the most force — the relaxation hot spot.
const FORCE_ARROW = {
    maxColor:   "#ffc400",   // gold: the largest force in the set
    radiusMin:  0.05,        // Å, at zero relative magnitude
    radiusSpan: 0.04,        // Å, added at the largest
};

// The selection glow. A SHAPE, never a restyle (§ 10.7): restyling to show a
// selection rebuilds the whole model's geometry, so its cost grows with the
// structure; a sphere per picked atom does not.
const SELECTION_GLOW = { color: "#ffd54a", radius: 0.7, opacity: 0.5 };

/* The measurement marks (molview.md § 11.6).  THE MARKS CARRY THE ORDER (user,
 * 2026-08-31: "using arrows to show what is the item that is selected and the
 * direction of that selection ... then the orientation, the order, and
 * everything is already shown in the drawing").  An arrow per step says which
 * was first.
 *
 * One pick has no direction to show, so it keeps a mark on the atom itself.
 * Two draw one arrow, three draw two -- first->second, second->third -- which
 * is also exactly the angle's vertex at the tail of the second arrow.
 *
 * One colour in both, the ruler's: the card's `--molviewer-scene-measure-color`,
 * read at each draw as the cell's colour is (`MEASURE_COLOR`). */
const MEASURE_MARK  = { radius: 0.55, opacity: 0.55 };
const MEASURE_ARROW = { radius: 0.07 };
// The literal is the last resort for a page with no stylesheet at all — a node
// test — not a second palette.
const MEASURE_COLOR = { name: "--molviewer-scene-measure-color", fallback: "#5ad2ff" };

const LABEL_STYLE = {
    fontSize:          12,
    fontColor:         "#222",
    backgroundColor:   "rgba(255,255,255,0.7)",
    backgroundOpacity: 0.7,
    inFront:           true,
};

const CELL_FALLBACK = { color: "#888", radius: 0.04 };

/* THE 3D WINDOW'S GROUND — one colour, painted twice.
 *
 * WebGL cannot take a colour from CSS: the clear colour is an argument to the
 * library, and the element behind it is painted by the stylesheet. Those are two
 * paints of the SAME surface, so they are one declared value — the card's
 * `--molviewer-scene-background` — read here the way the cell wireframe's colour
 * already is. Written as two literals instead, they drift, and the drawing sits
 * as a bright rectangle inside a dark card.
 *
 * The literal below is the last resort for a page with no stylesheet at all — a
 * node test — not a second palette. */
const SCENE_BACKGROUND = { name: "--molviewer-scene-background", fallback: "#0f1217" };

/* The bondless-atom marker (user, 2026-08-29).  Sticks draw BONDS AND
 * NOTHING ELSE, so an atom the library perceives no bonds for simply
 * vanishes -- a dissociated frame or an oddly-spaced junction rendered
 * a blank window with every layer healthy (the demo fixture's own
 * recorded failure, demo.js).  Under the stick representation those
 * atoms draw as small amber spheres instead: visible, and visibly NOT
 * an ordinary element colour, so the screen says "these atoms are here
 * but nothing bonds them" rather than saying nothing.  Amber, not the
 * highlight blue or an element colour, because it is a diagnostic mark. */
const BONDLESS_MARKER = { scale: 0.25, color: "#e0a13d" };

const root = (typeof window !== "undefined") ? window : globalThis;


/* Read a CSS custom property off an element. The scene constants are declared on
 * the card and CONCEALED to the module (§ 5.4); this is how the drawing layer
 * gets at values WebGL cannot be styled with. */
function readCssVar(el, name, fallback) {
    if (!el || typeof getComputedStyle !== "function") return fallback;
    try {
        const v = getComputedStyle(el).getPropertyValue(name).trim();
        return v || fallback;
    } catch (_) { return fallback; }
}

function sceneBackground(el) {
    return readCssVar(el, SCENE_BACKGROUND.name, SCENE_BACKGROUND.fallback);
}


/* ── The style spec ──────────────────────────────────────────────────────────
 *
 * § 9.6's four drawing settings turned into what the library wants. The only
 * place a representation name becomes a library concept.  The settings are
 * the ones handed down (`setStyle`), with no default of this layer's.
 */
function styleSpec(view) {
    const rep   = view.rep;
    const scale = view.radiusScale;
    const cs    = view.colorScheme;
    // Drop the colorscheme key when absent so the library falls back to its
    // viewer-level defaultcolors rather than being handed an empty one.
    const color = cs ? { colorscheme: cs } : {};
    switch (rep) {
        case "sphere":
            return { sphere: { scale: 1.0 * scale, ...color } };          // true CPK
        case "ball-and-stick":
            return {
                stick:  { radius: 0.15 * scale, ...color },
                sphere: { scale:  0.3  * scale, ...color },
            };
        case "line":
            return { line: { linewidth: 2 * scale, ...color } };
        case "cartoon":
            return { cartoon: { ...color } };
        default:
            return { stick: { radius: 0.15 * scale, ...color } };
    }
}


/* ── Creating one embed ──────────────────────────────────────────────────────
 *
 * Returns the surface of § 9.8 and nothing else. There is no accessor for the
 * 3Dmol object: a consumer that could reach it would make § 5.3 false, and every
 * "just for tests" hatch that ever existed here became a production read.
 */
/* How close the camera sits on the axis triad, once the triad is what the
 * window holds (§ 6.7a).
 *
 * `zoomTo` DOES have something to fit here -- the triad's own arrows are in
 * the scene, handed down before the models are cleared -- so this is not a
 * distance plucked out of the air: it is a modest zoom-in on that fit, which
 * leaves the 1.5 Angstrom arrows filling a comfortable share of the window
 * with their x/y/z labels clear of the edges.  Chosen by looking at it in the
 * browser at 0.35 (a speck), 1.0 (small but legible) and 1.6.
 *
 * A FIT AND NOT AN INHERITED POSE, so "empty" looks the same every time
 * rather than keeping wherever the last structure left the camera. */
const EMPTY_VIEW_ZOOM = 1.6;


/* The camera a library window opens with: no turn, no shift -- what every
 * fit turns from, so a fit inherits nothing of the window's last camera
 * (§ 9.9a). */
const NEW_WINDOW_VIEW = [0, 0, 0, 0, 0, 0, 0, 1];

/* The turn that looks along each axis.  The library's camera looks down the
 * model's z; a quarter turn about the screen's vertical brings z across the
 * screen (the view along x), about its horizontal brings z along the
 * screen's vertical (along y). */
const TURN = { x: [90, "y"], y: [90, "x"], z: null };


/* ── The drawing surfaces (§ 9.9a) ───────────────────────────────────────────
 *
 * A SURFACE is one library window living for good in an element this layer
 * owns. The library has no teardown: a window it makes puts listeners on the
 * page and an observer on its container, keeps a GL context, and offers no way
 * to take any of it back. So a window is never thrown away -- a mount takes a
 * surface, its dispose returns it, and the page holds as many as were ever
 * open on it at once.
 *
 * The shelf holds the surfaces not in use, every model, shape and label
 * removed; the ground and projection a viewer left are given again at the
 * take, and the camera by the first draw's fit (§ 9.9a).
 */
const SHELF = [];

function takeSurface(hostEl, ground) {
    const $3Dmol = root.$3Dmol;
    const kept = SHELF.pop();
    if (kept) {
        hostEl.appendChild(kept.el);
        /* Its size is the library's to follow, as for any window: it watches
         * the element it lives in. */
        return kept;
    }
    const el = (hostEl.ownerDocument || root.document).createElement("div");
    el.className = "molviewer-window-surface";
    hostEl.appendChild(el);
    try {
        return {
            el: el,
            viewer: $3Dmol.createViewer(el, {
                // No colour of its own: the window's ground is the card's, so
                // the very first painted frame already matches the surface it
                // sits in.
                backgroundColor: ground,
                defaultcolors:   $3Dmol.elementColors.Jmol,
            }),
        };
    } catch (e) {
        el.remove();
        throw e;
    }
}

function returnSurface(surface) {
    const v = surface.viewer;
    try { v.removeAllModels(); } catch (_) {}
    try { v.removeAllShapes(); } catch (_) {}
    try { v.removeAllLabels(); } catch (_) {}
    surface.el.remove();
    SHELF.push(surface);
}


/* WHY A START FAILED WHEN THE DRAWING LIBRARY IS NOT ON THE PAGE -- the
 * `reason` of `create`'s refusal, which the mount tells apart from a
 * browser that cannot draw (§ 8) by this word, never by the sentence. */
export const LIBRARY_MISSING = "library-missing";

export function create(hostEl) {
    if (!root.$3Dmol) {
        const missing = new Error(
            "3dmol-embed: 3Dmol-min.js must be loaded first");
        missing.reason = LIBRARY_MISSING;
        throw missing;
    }

    const surface = takeSurface(hostEl, sceneBackground(hostEl));
    const viewer = surface.viewer;

    // Everything this layer holds. Note what is NOT here: a frame number. The
    // library owns the playhead of its own movie; asking it back would be the
    // second home § 7 forbids.
    const state = {
        viewer:      viewer,
        hostEl:      hostEl,
        disposed:    false,
        // THE DRAWING SETTINGS, AS HANDED DOWN (`setStyle`): the mount hands
        // the view store's at once (§ 9.6), so this layer keeps no default of
        // its own -- two sets of defaults is the second home § 7 forbids.
        // `background` unset means THE CARD'S OWN GROUND, resolved at paint
        // time — not "no background".
        view:        {},
        // Shape handles we own and must remove before redrawing.
        cellShapes:      [],
        arrowShapes:     [],
        arrowLabels:     [],
        labelHandles:    [],
        highlightShapes: [],
        measuredShapes:  [],
        // What the overlays currently say, so a frame swap can re-place them
        // (§ 10.6: shapes move with the frames) without being re-sent.
        overlays:    { labels: [], highlight: [], measured: [] },
        arrows:      [],
        pickHandler: null,
        pickWired:   false,
        renderDepth: 0,
        renderDirty: false,
    };

    /* ── The one render primitive ──────────────────────────────────────────
     *
     * Every draw site goes through here but one: a picture's own draw
     * (`capture`), which must happen now, at the picture's size, whatever
     * batch is open -- the window's own draw after it comes back here. While
     * a batch is open this only marks the scene dirty; the paint fires once
     * at the outermost endBatch, not once per door touched (§ 10.1, one
     * render place).
     */
    function paint() {
        if (state.disposed || !state.viewer) return;
        if (state.renderDepth > 0) { state.renderDirty = true; return; }
        try { state.viewer.render(); } catch (_) {}
    }

    // The one structure model. The embed keeps exactly one — the glow is a
    // SHAPE, not a second model — so this names the intent rather than
    // scattering bare getModel(0) calls.
    function mainModel() {
        return (state.viewer && typeof state.viewer.getModel === "function")
            ? state.viewer.getModel(0) : null;
    }

    // The drawn atoms, for placing our own shapes on. Internal only: nothing
    // derived from this ever crosses back upward (§ 9.9).
    function drawnAtoms() {
        try {
            const m = mainModel();
            return m ? (m.selectedAtoms({}) || []) : [];
        } catch (_) { return []; }
    }

    // Turn from the new window's camera to look along an axis, then zoom to
    // the atoms: the one fit, whether the axis was asked or found (§ 9.6).
    // With no atoms the triad is framed, at the empty view's distance
    // (§ 6.7a), so empty looks the same every time.
    function look(axis) {
        try {
            state.viewer.setView(NEW_WINDOW_VIEW);
            const turn = TURN[axis];
            if (turn) state.viewer.rotate(turn[0], turn[1]);
            state.viewer.zoomTo();
            if (!drawnAtoms().length) state.viewer.zoom(EMPTY_VIEW_ZOOM);
        } catch (_) {}
        paint();
    }

    function clear(list, kind) {
        const remove = kind === "label" ? "removeLabel" : "removeShape";
        for (const h of list) {
            try { state.viewer[remove](h); } catch (_) {}
        }
        return [];
    }

    /* ── Styles ────────────────────────────────────────────────────────────
     *
     * CARRIED KNOWLEDGE. 3Dmol caches its representation meshes —
     * stick cylinders, sphere instances, line segments — at setStyle time.
     * Mutating atom.x afterwards updates the data model but the VISIBLE
     * geometry stays put until something forces a rebuild. Re-applying the
     * current style spec is the cheapest regeneration: setStyle({}, spec)
     * rebuilds with the new positions in one pass.
     *
     * This is why § 10.5 puts a coordinate change and a switch flip in
     * different cost bands.
     */
    function applyStyle() {
        try { state.viewer.setStyle({ model: 0 }, styleSpec(state.view)); } catch (_) {}
        // Bondless atoms never vanish (BONDLESS_MARKER above).  Stick is
        // the one shipped rep that draws only bonds; `line` already marks
        // lone atoms with the library's native crosses, and the sphere /
        // ball-and-stick reps draw every atom by construction.
        if (state.view.rep === "stick") {
            try {
                state.viewer.setStyle({ model: 0, bonds: 0 },
                                      { sphere: BONDLESS_MARKER });
            } catch (_) {}
        }
        // Unset means the card's ground (SCENE_BACKGROUND), never "leave it as
        // it was": the library's own default is white.
        const bg = state.view.background || sceneBackground(state.hostEl);
        try {
            /* "transparent" is THIS MODULE's word for the background § 1.1
             * offers before you export a picture. The library has no such
             * colour — it takes a colour AND an alpha — so the translation into
             * its vocabulary happens here, the one place allowed to know what it
             * wants (§ 9.8). Handed the bare word, the library resolves it
             * to black. */
            if (bg === "transparent") state.viewer.setBackgroundColor(0x000000, 0);
            else state.viewer.setBackgroundColor(bg);
        } catch (_) {}
    }

    /* ── Overlay redraws ───────────────────────────────────────────────────
     *
     * Each takes positions from the DRAWN atoms, which is what makes § 10.6
     * true: after a frame swap the shapes sit on the atoms' new positions
     * without anything above re-sending them. The text of a label still comes
     * from above, because under isolate it must carry the ORIGINAL atom number
     * (§ 6.5) and this layer has no idea what that is.
     */
    function redrawLabels() {
        state.labelHandles = clear(state.labelHandles, "label");
        const atoms = drawnAtoms();
        for (const l of state.overlays.labels) {
            const a = atoms[l.atom];
            if (!a) continue;
            try {
                state.labelHandles.push(state.viewer.addLabel(String(l.text), {
                    position: { x: a.x, y: a.y, z: a.z },
                    ...LABEL_STYLE,
                }));
            } catch (_) {}
        }
    }

    /* ONE GLOW PRIMITIVE, two callers (§ 10.7): the selection's glow
     * (`redrawGlow`) and the ruler's marks (`redrawMeasurement`).
     *
     * A glow is a SHAPE, never a restyle: restyling to show a selection
     * rebuilds the whole model's geometry, so its cost grows with the
     * structure; a sphere per atom does not.
     *
     * It takes a drawn atom and a style THIS FILE owns (§ 6.5: "this says
     * WHICH atoms, and what a highlight looks like is a constant owned by the
     * sealed layer."), and keeps the sphere in `bucket`.
     */
    function glowOn(bucket, a, style) {
        try {
            state[bucket].push(state.viewer.addSphere({
                center:  { x: a.x, y: a.y, z: a.z },
                radius:  style.radius,
                color:   style.color,
                opacity: style.opacity,
            }));
        } catch (_) {}
    }

    function redrawGlow(bucket, indices, style) {
        state[bucket] = clear(state[bucket]);
        const atoms = drawnAtoms();
        for (const i of indices) {
            const a = atoms[i];
            if (a) glowOn(bucket, a, style);
        }
    }

    /* THE RULER'S MARKS (§ 11.6), in pick order.
     *
     * ITS OWN SHAPES, NOT `state.arrows`.  The marks are keyed to ATOMS and
     * re-placed here at every frame swap (§ 10.6); the arrows of
     * `state.arrows` are a frame's, sent with each swap.  Two kinds of
     * overlay, two buckets.
     *
     * A PICK THAT IS NOT ON SCREEN COSTS THE ARROWS, not their correctness.
     * Under isolate a picked atom may not be drawn; joining the two that ARE
     * drawn would assert a step the user never made.  So a missing pick falls
     * back to marking what IS visible, which says less rather than something
     * untrue.
     */
    function redrawMeasurement(indices) {
        state.measuredShapes = clear(state.measuredShapes);
        const atoms = drawnAtoms();
        const pts = [];
        let allDrawn = true;
        for (const i of indices) {
            const a = i === null ? null : atoms[i];    // null: a pick not drawn
            if (!a) { allDrawn = false; continue; }
            pts.push(a);
        }
        if (!pts.length) return;

        const color = cssVar(MEASURE_COLOR.name, MEASURE_COLOR.fallback);

        // One pick, or a broken chain: there is no direction to draw.
        if (pts.length === 1 || !allDrawn) {
            for (const a of pts) {
                glowOn("measuredShapes", a, { ...MEASURE_MARK, color: color });
            }
            return;
        }

        for (let k = 0; k + 1 < pts.length; k++) {
            const a = pts[k], b = pts[k + 1];
            try {
                state.measuredShapes.push(state.viewer.addArrow({
                    start:       { x: a.x, y: a.y, z: a.z },
                    end:         { x: b.x, y: b.y, z: b.z },
                    radius:      MEASURE_ARROW.radius,
                    radiusRatio: 2.5,
                    mid:         0.85,
                    color:       color,
                }));
            } catch (_) {}
        }
    }

    // |end - start| — the drawn length. The ramp uses the RATIO to the largest,
    // so whatever scale the caller applied cancels out.
    function arrowMagnitude(a) {
        const dx = a.end[0] - a.start[0];
        const dy = a.end[1] - a.start[1];
        const dz = a.end[2] - a.start[2];
        return Math.sqrt(dx * dx + dy * dy + dz * dz);
    }

    /* CARRIED KNOWLEDGE. Arrows are batched — a whole
     * overlay becomes a few scene objects instead of N, measured ~7x faster per
     * frame (81 arrows: ~70ms -> ~10ms) — but ONE SHAPE PER COLOUR, not one
     * shape for everything: after appending a green arrow to a shape created
     * from a red one, `shape.color` is still red and every vertex colour is
     * 0,0,0. A GLShape carries a SINGLE colour, and `addArrow` only adds
     * geometry to it.
     *
     * A stand-in whose addArrow return lacks .addArrow falls back to one shape
     * per arrow, which is correct, just slower.
     */
    function redrawArrows() {
        state.arrowShapes = clear(state.arrowShapes);
        state.arrowLabels = clear(state.arrowLabels, "label");
        const arrows = state.arrows;

        /* RANK THE FORCES: gold goes to the largest force, and every force
         * ramps against it.  An arrow that arrives with its own colour -- an
         * axis triad -- is not a force: it is not ranked, so a triad longer
         * than every force cannot take the gold off the force that earned it
         * (§ 1.1); it keeps the colour it brought and is drawn at the full
         * radius. */
        const isForce = (a) => !a.color;
        let maxMag = 0, maxAt = -1;
        for (let i = 0; i < arrows.length; i++) {
            const a = arrows[i];
            if (!a || !a.start || !a.end || !isForce(a)) continue;
            const m = arrowMagnitude(a);
            if (m > maxMag) { maxMag = m; maxAt = i; }
        }

        // colour -> the shape every arrow of that colour is appended to.
        const batches = new Map();
        for (let i = 0; i < arrows.length; i++) {
            const a = arrows[i];
            if (!a || !a.start || !a.end) continue;
            const t = !isForce(a) ? 1
                    : maxMag > 0 ? arrowMagnitude(a) / maxMag : 0;
            const color = !isForce(a) ? a.color
                : i === maxAt ? FORCE_ARROW.maxColor : rampColor(t);
            const radius = typeof a.radius === "number"
                ? a.radius
                : FORCE_ARROW.radiusMin + FORCE_ARROW.radiusSpan * t;
            const spec = {
                start:       { x: a.start[0], y: a.start[1], z: a.start[2] },
                end:         { x: a.end[0],   y: a.end[1],   z: a.end[2] },
                radius:      radius,
                radiusRatio: 2.5,
                mid:         0.85,
                color:       color,
            };
            try {
                const batch = batches.get(color);
                if (batch && typeof batch.addArrow === "function") {
                    batch.addArrow(spec);
                } else {
                    const shape = state.viewer.addArrow(spec);
                    state.arrowShapes.push(shape);
                    if (shape && typeof shape.addArrow === "function") {
                        batches.set(color, shape);
                    }
                }
            } catch (_) { continue; }
            if (a.label) {
                /* WHERE THE CALLER SAYS: a labelled arrow -- a triad's --
                 * carries `labelEnd`, the point just past its tip, worked out
                 * from its own base above (`render-engine.js`). */
                const at = a.labelEnd;
                try {
                    state.arrowLabels.push(state.viewer.addLabel(String(a.label), {
                        position: { x: at[0], y: at[1], z: at[2] },
                        ...LABEL_STYLE,
                    }));
                } catch (_) {}
            }
        }
    }

    /* t in [0,1]: dim-red -> orange-red, IN BANDS.
     *
     * Quantised because the arrows are batched per colour above, and a
     * continuous ramp would give a distinct colour to nearly every arrow —
     * one shape each, which is the cost the batching exists to avoid. Bands put
     * a ceiling on the shape count that does not grow with the atom count.
     *
     * Nothing is lost by it: § 1.1's signal is that "converging forces visibly
     * shrink" — the LENGTH carries the magnitude, and the shade is a second cue
     * on a thin arrow, where the eye separates far fewer than this many steps
     * anyway. */
    const RAMP_BANDS = 8;
    function rampColor(t) {
        const band = Math.round(t * (RAMP_BANDS - 1)) / (RAMP_BANDS - 1);
        return "rgb(" + Math.floor(170 + 85 * band) + ","
                      + Math.floor(40 + 60 * band) + ",32)";
    }

    // Read a CSS custom property off the card, where these are declared and
    // concealed to the module — 3D-scene constants WebGL cannot style directly,
    // kept in one discoverable place instead of as magic numbers.
    function cssVar(name, fallback) {
        return readCssVar(state.hostEl, name, fallback);
    }

    // Everything the overlays own, re-placed at whatever frame is now drawn.
    // Cheap — one frame's worth of shapes, not a movie rebuild. The cell is
    // lattice-only and static, so it is deliberately not in here.
    function replaceOverlays() {
        redrawLabels();
        // The ruler's marks are drawn UNDER the selection glow, so an atom that
        // is both keeps the amber at its centre.
        redrawMeasurement(state.overlays.measured);
        redrawGlow("highlightShapes", state.overlays.highlight, SELECTION_GLOW);
    }

    /* ── Picking ───────────────────────────────────────────────────────────
     *
     * A click is the user's input ENTERING at the bottom, not this layer
     * answering a question — it reports which atom was hit and holds no notion
     * of what is selected. What a click means is § 9.5's business, above.
     */
    function wirePick() {
        if (state.pickWired) return;
        try {
            state.viewer.setClickable({ model: 0 }, true, function (atom) {
                if (state.disposed || !state.pickHandler) return;
                const idx = atom && (atom.index != null ? atom.index : atom.serial);
                if (typeof idx !== "number") return;
                try { state.pickHandler(idx); } catch (_) {}
            });
            state.pickWired = true;
        } catch (_) {}
    }

    /* CARRIED KNOWLEDGE. A trajectory is loaded ONCE as a native
     * multi-frame model: the library parses every frame and computes bonds a
     * single time, and setFrame(i) then swaps to a pre-parsed frame with NO
     * setStyle rebuild. Measured ~4ms/frame against ~50ms for the old
     * "overwrite one model and restyle" path — which is what § 10.4 means by
     * playing being a frame swap and not a redraw.
     *
     * It also makes the library the single owner of the frame COORDINATES, so
     * this layer never needs a second copy to do its job.
     */
    function multiFrameXyz(elements, frames) {
        const n = elements.length;
        const parts = [];
        for (let f = 0; f < frames.length; f++) {
            const fr = frames[f];
            parts.push(String(n));
            parts.push("");
            for (let i = 0; i < n; i++) {
                const c = fr[i] || [0, 0, 0];
                parts.push((elements[i] || "C") + " " + c[0] + " " + c[1] + " " + c[2]);
            }
        }
        return parts.join("\n");
    }

    return {
        /* ── Loading and playing the movie ─────────────────────────────── */

        // Replace whatever is drawn with a movie of these frames. One frame is
        // not a special case (§ 6.1) — it is a one-frame movie, so every path
        // below stays the same whether there is one frame or four hundred.
        loadFrames(elements, frames) {
            if (state.disposed) return false;
            /* NO ATOMS IS A STRUCTURE, NOT A NON-EVENT (§ 6.7a): the drawing
             * empties with the store, so the panel's list and the window
             * never disagree. */
            const none = !Array.isArray(elements) || !elements.length
                      || !Array.isArray(frames) || !frames.length;
            if (none) {
                try { state.viewer.removeAllModels(); } catch (_) {}
                try { state.viewer.removeAllShapes(); } catch (_) {}
                try { state.viewer.removeAllLabels(); } catch (_) {}
                state.pickWired = false;
                /* THE OVERLAYS STAY.  The world triad is one of them and it
                 * is what tells an empty viewer from a broken one -- it has
                 * a fixed length at the world origin (`render-engine.js`'s
                 * CARTESIAN_AXIS_LENGTH), so unlike the cell's a/b/c triad
                 * it needs no atoms and no lattice to be drawable.  Turning
                 * the switch ON for an empty structure is the MODEL's call,
                 * not this layer's (§ 6.7a); all this layer must not do is
                 * throw the arrows away with the atoms. */
                replaceOverlays();
                redrawArrows();
                /* Frame the triad rather than inheriting the last camera, so
                 * empty looks the same every time: the fit, looking along z.
                 * `zoomTo` with nothing loaded has no bounding box to find,
                 * so the fit sets the distance outright. */
                look("z");
                return true;
            }
            const xyz = multiFrameXyz(elements, frames);
            try {
                state.viewer.removeAllModels();
                state.viewer.addModelsAsFrames(xyz, "xyz");
            } catch (_) {
                return false;
            }
            // Style once — it carries across every native frame. Then
            // re-establish clickability, which the model swap invalidated.
            applyStyle();
            state.pickWired = false;
            wirePick();
            replaceOverlays();
            redrawArrows();
            paint();
            return true;
        },

        // Push frames onto the movie without rebuilding it: clone the frame-0
        // atom template — which keeps element identity and bond topology — and
        // stamp the new coordinates onto the copy.
        appendFrames(frames) {
            if (state.disposed || !Array.isArray(frames) || !frames.length) return false;
            const model = mainModel();
            if (!model) return false;
            let template;
            try {
                template = model.selectedAtoms({});
                if (!template || !template.length) return false;
            } catch (_) { return false; }
            for (const coords of frames) {
                const atoms = template.map(function (at, i) {
                    const c = (coords && coords[i]) || [0, 0, 0];
                    const na = Object.assign({}, at);
                    na.x = c[0]; na.y = c[1]; na.z = c[2];
                    return na;
                });
                try {
                    if (typeof model.addFrame === "function") model.addFrame(atoms);
                    else model.frames.push(atoms);
                } catch (_) { return false; }
            }
            return true;
        },

        // Swap to a pre-parsed frame. The index is NOT kept: which frame is
        // showing is the model's fact (§ 7 level 7, § 6.4), and a copy here
        // would be the second home that drifts.
        showFrame(i) {
            if (state.disposed) return;
            /* CARRIED KNOWLEDGE. setFrame is ASYNCHRONOUS — it returns
             * a promise, and the frame's geometry is not in place until that
             * settles. Painting straight after it paints the swap that has not
             * happened yet, and the window goes EMPTY: frame 0 keeps showing
             * whatever the load left, and every later frame draws nothing at
             * all, with no error and with the movie reporting its full length.
             *
             * The overlays have to wait too — they are placed from the drawn
             * atoms (§ 10.6), so re-placing them early puts them on the
             * previous frame's positions. */
            let swap;
            try { swap = state.viewer.setFrame(i); } catch (_) { return; }
            const settled = () => {
                if (state.disposed) return;
                /* CARRIED KNOWLEDGE.  setFrame swaps the model's
                 * active atom array for the FRAME'S OWN atom objects (the
                 * library's setFrame: `s.atoms = s.frames[e]`), and
                 * setClickable stamps clickable + callback on the objects
                 * active at wiring time -- so every frame but the wired one
                 * held zero clickable atoms and clicks fell straight
                 * through (found 2026-08-20: the window selected only on
                 * frame 0 while the atom list kept working).  Clickability
                 * is re-established after every settled swap, before the
                 * paint; it stamps flags on n atoms and rebuilds no
                 * geometry. */
                state.pickWired = false;
                wirePick();
                replaceOverlays();
                paint();
            };
            if (swap && typeof swap.then === "function") swap.then(settled, settled);
            else settled();
        },

        /* ── The things drawn beside the molecule ──────────────────────── */

        setStyle(view) {
            if (state.disposed) return;
            Object.assign(state.view, view || {});
            applyStyle();
            // A drawing setting derives nothing (§ 10.1): the style is
            // re-applied and the movie is left exactly as it was.
            paint();
        },

        setProjection(p) {
            if (state.disposed) return;
            try { state.viewer.setProjection(p); } catch (_) {}
            paint();
        },

        // The cell is lattice + the world-space CORNER the box is anchored at:
        // the server's `box_corner` (structure-periodicity.md § 6.0), never
        // computed here.
        setCell(cell) {
            if (state.disposed) return;
            state.cellShapes = clear(state.cellShapes);
            if (!cell || !cell.lattice) { paint(); return; }
            const [a, b, c] = cell.lattice;
            const o = (Array.isArray(cell.origin) && cell.origin.length === 3)
                ? cell.origin : [0, 0, 0];
            const corner = (i, j, k) => ({
                x: o[0] + i * a[0] + j * b[0] + k * c[0],
                y: o[1] + i * a[1] + j * b[1] + k * c[1],
                z: o[2] + i * a[2] + j * b[2] + k * c[2],
            });
            const edges = [
                [[0,0,0],[1,0,0]], [[0,1,0],[1,1,0]], [[0,0,1],[1,0,1]], [[0,1,1],[1,1,1]],
                [[0,0,0],[0,1,0]], [[1,0,0],[1,1,0]], [[0,0,1],[0,1,1]], [[1,0,1],[1,1,1]],
                [[0,0,0],[0,0,1]], [[1,0,0],[1,0,1]], [[0,1,0],[0,1,1]], [[1,1,0],[1,1,1]],
            ];
            // Read each draw so a theme override applies live; cell redraws are
            // infrequent, so the lookup costs nothing that matters.
            const color  = cssVar("--molviewer-scene-cell-color", CELL_FALLBACK.color);
            const radius = parseFloat(cssVar("--molviewer-scene-cell-radius",
                                             String(CELL_FALLBACK.radius)))
                           || CELL_FALLBACK.radius;
            for (const [u, v] of edges) {
                try {
                    state.cellShapes.push(state.viewer.addCylinder({
                        start:   corner(u[0], u[1], u[2]),
                        end:     corner(v[0], v[1], v[2]),
                        radius:  radius,
                        color:   color,
                        fromCap: 1, toCap: 1,
                    }));
                } catch (_) {}
            }
            paint();
        },

        // This frame's arrows. What they look like is decided here (§ 6.5).
        setArrows(arrows) {
            if (state.disposed) return;
            state.arrows = Array.isArray(arrows) ? arrows : [];
            redrawArrows();
            paint();
        },

        // One door for everything drawn beside the atoms. Each entry names the
        // atom it belongs to, never a position — so a frame swap re-places it
        // here (§ 10.6) instead of the layer above having to re-send it.
        setOverlays(overlays) {
            if (state.disposed) return;
            overlays = overlays || {};
            state.overlays = {
                labels:    overlays.labels    || [],
                highlight: overlays.highlight || [],
                measured:  overlays.measured  || [],
            };
            replaceOverlays();
            paint();
        },

        /* ── The window itself ─────────────────────────────────────────── */

        // The camera. Held here and nowhere above (§ 9.6): the pair below
        // REPORTS and POINTS it for the view context (§ 11.2b) -- the lane
        // stores what was read at one instant, and no layer above keeps a
        // copy.  A reload without a matching context still fits it to the
        // structure rather than restoring an angle.
        //
        // THE FIT looks along the axis the drawn atoms span least (§ 9.6):
        // down its longest a molecule hides behind itself -- H2 along z,
        // looked at along z, is one dot.  A tie keeps z, the window's own
        // view, then x.
        fitCamera() {
            if (state.disposed) return;
            const lo = [Infinity, Infinity, Infinity];
            const hi = [-Infinity, -Infinity, -Infinity];
            for (const a of drawnAtoms()) {
                const c = [a.x, a.y, a.z];
                for (let k = 0; k < 3; k++) {
                    if (c[k] < lo[k]) lo[k] = c[k];
                    if (c[k] > hi[k]) hi[k] = c[k];
                }
            }
            const span = { x: hi[0] - lo[0], y: hi[1] - lo[1], z: hi[2] - lo[2] };
            let axis = "z";
            for (const k of ["x", "y"]) if (span[k] < span[axis]) axis = k;
            look(axis);
        },

        // "Look along this axis, then fit" -- the fit's turn, named.
        lookAlong(axis) {
            if (state.disposed) return;
            if (!Object.prototype.hasOwnProperty.call(TURN, axis)) return;
            look(axis);
        },

        // "Report the pose" -- § 9.7's bounded asking of the WINDOW.  The
        // answer is the library's own opaque view array, carried verbatim;
        // null when there is nothing to report.
        getCamera() {
            if (state.disposed) return null;
            try {
                const v = state.viewer.getView();
                return Array.isArray(v) ? v.slice() : null;
            } catch (_) { return null; }
        },

        // "Point the camera here" -- the same array back, and nothing else
        // accepted: a pose from another library version that fails to apply
        // degrades to the fit the caller falls back to anyway.
        setCamera(pose) {
            if (state.disposed || !Array.isArray(pose)) return false;
            try { state.viewer.setView(pose); } catch (_) { return false; }
            paint();
            return true;
        },

        // Show or hide the "Updating view…" cover. A string shows it with that
        // message; false hides it.
        setBusy(message) {
            if (state.disposed || !state.hostEl) return;
            const el = state.hostEl.querySelector(".molviewer-window-busy");
            if (!el) return;
            if (message) {
                const msg = el.querySelector(".molviewer-window-busy-msg");
                if (msg) msg.textContent = String(message);
                el.hidden = false;
            } else {
                el.hidden = true;
            }
        },

        // Batch a group of changes so the screen updates once. Nested opens are
        // counted; the paint fires at the outermost close.
        beginBatch() { state.renderDepth += 1; },
        endBatch() {
            if (state.renderDepth > 0) state.renderDepth -= 1;
            if (!state.renderDepth && state.renderDirty) {
                state.renderDirty = false;
                paint();
            }
        },

        // Produce a picture of what is currently drawn — only the bottom can do
        // that (§ 11.4). WHAT to export and where it goes is decided above.
        capture(width, height) {
            return new Promise((resolve, reject) => {
                if (state.disposed) { reject(new Error("capture: disposed")); return; }
                const viewer = state.viewer;
                const canvas = viewer.container.querySelector("canvas");
                if (!canvas || typeof canvas.toBlob !== "function") {
                    const blob = dataUrlToBlob(viewer.pngURI());
                    blob ? resolve(blob)
                         : reject(new Error("capture: no canvas, pngURI failed"));
                    return;
                }
                // `toBlob` copies the canvas's pixels as it is called; the
                // encoding comes after.
                const take = () => canvas.toBlob((b) => {
                    b ? resolve(b) : reject(new Error("capture: toBlob returned null"));
                }, "image/png");
                /* A PICTURE OF THE SIZE ASKED (§ 11.3: 1x/2x/4x of the
                 * window).  The canvas holds the drawing library's own
                 * pixels -- the screen's ratio, doubled below 2 (its
                 * `setSize`) -- and its `pngURI` takes no size, so a size the
                 * canvas does not hold is DRAWN at that size: its buffer set
                 * through its own sizing (half a pixel added, as the canvas
                 * truncates `size / ratio * ratio`), the canvas's on-screen
                 * size kept, drawn, copied, and put back -- all in one task,
                 * so no frame between is shown.  The draw for the picture is
                 * the library's own, not `paint()`: a batch left open must
                 * not keep the picture undrawn; putting it back is `paint()`'s. */
                const asked = width && height
                    && (width !== canvas.width || height !== canvas.height);
                if (!asked) { take(); return; }
                const renderer = viewer.renderer;
                const ratio = renderer.devicePixelRatio || 1;
                const onScreen = [canvas.style.width, canvas.style.height];
                try {
                    renderer.setSize((width + 0.5) / ratio, (height + 0.5) / ratio);
                    canvas.style.width = onScreen[0];
                    canvas.style.height = onScreen[1];
                    viewer.render();
                    take();
                } catch (e) {
                    reject(new Error("capture: " + (e && e.message)));
                } finally {
                    renderer.setSize(viewer.WIDTH, viewer.HEIGHT);
                    paint();
                }
            });
        },

        // Report a clicked atom upward. Input entering at the bottom — this
        // layer holds no notion of what is selected.
        onPick(handler) {
            state.pickHandler = (typeof handler === "function") ? handler : null;
            if (state.pickHandler) wirePick();
        },

        /* ── The only two questions (§ 9.9, § 10.10) ───────────────────── */

        // Is there a movie loaded at all? Asked so the layer above can find out
        // whether appending has anything to append TO — § 10.10's "appending to
        // a structure with no movie rebuilds instead of extending nothing".
        hasMovie() {
            return !!mainModel();
        },

        // How many frames does the DRAWING have? A self-check only: the count a
        // consumer reads comes from the master copy, never from here (§ 10.10,
        // "only the master copy's count is offered"). This exists so the layer
        // above can notice a short drawing and heal it.
        drawnFrameCount() {
            try {
                const m = mainModel();
                if (m && typeof m.getNumFrames === "function") return m.getNumFrames();
            } catch (_) {}
            return 0;
        },

        /* ── Teardown ──────────────────────────────────────────────────── */

        dispose() {
            if (state.disposed) return;
            state.disposed = true;
            state.pickHandler = null;
            state.viewer = null;
            // Back on the shelf, cleared, for the next mount (§ 9.9a).
            returnSurface(surface);
        },
    };
}


/* Convert a data: URL to a Blob. Synchronous via atob, which is enough for the
 * modest PNGs the library produces; canvas.toDataURL always emits base64, so
 * that is the only form handled. */
function dataUrlToBlob(dataUrl) {
    try {
        const m = /^data:([^;,]+);base64,(.*)$/.exec(dataUrl);
        if (!m) return null;
        const bin = root.atob(m[2]);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        return new root.Blob([bytes], { type: m[1] || "application/octet-stream" });
    } catch (_) { return null; }
}
