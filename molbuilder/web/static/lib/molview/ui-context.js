/* MolView — the view context: how you were looking, kept beside the truth.
 *
 * Contract: docs/web/molview.md § 11.2b (the lane), § 9.6 (the camera's
 *           place), § 9.7 (the bounded pose read).
 * Owns:     one workspace slot per viewer — the draft of the tag
 *           `<owner>:ui`, one file, never the owner's own — holding view
 *           settings, switches, the camera
 *           pose, the displayed frame, the ruler's on/off, and (for
 *           viewers with no truth lane) the selection.
 * Called by: mount.js, once per viewer, after the model and engine exist.
 *
 * NEVER (§ 11.2b — "looking is not changing"):
 *   - touch the timeline, the draft, or the badge.  This module holds no
 *     reference to the history and cannot reach it;
 *   - be read by a state, the draft, or an export;
 *   - apply the camera, the frame, or the selection onto a structure they
 *     did not belong to (`match` is the guard — a stale pose can leave the
 *     molecule off-screen, which is § 9.6's old refusal, kept as a guard).
 */
"use strict";

const VERSION = 1;
/* HOW LONG THE LANE GATHERS CHANGES before it writes them once, in ms --
 * exported for the page a test plays, which waits that long (§ 11.2b). */
export const WRITE_DELAY_MS = 400;

/**
 * Wire the lane onto a mounted viewer.  Returns a disposer.
 *
 * @param deps  {model, engine, workspace, owner, canvasEl, hasTruthLane,
 *              playback} -- ``playback`` the mount's {isPlaying, onChange},
 *              so a movie's passing frames write nothing
 *              `hasTruthLane` is true for an editable viewer, whose draft
 *              already owns the selection (§ 11.2b: two lanes restoring one
 *              fact is § 5.2's drift).
 */
export function attachUiContext(deps) {
    const { model, engine, workspace, owner, canvasEl } = deps;
    const hasTruthLane = !!deps.hasTruthLane;
    if (!model || !engine || !workspace || !owner) return () => {};
    if (typeof workspace.persistDraft !== "function"
            || typeof workspace.readDraft !== "function") return () => {};

    /* THE VIEWER'S LOOK IS ITS OWN TAG'S DRAFT (workspace.md § 2): one file,
     * rewritten each time, beside the owner's states and never one of them. */
    const TAG = owner + ":ui";

    /* Writes are DISARMED until the first restore attempt has finished:
     * the stores announce their defaults the moment they are subscribed to,
     * and a write fired then would clobber the very context the restore is
     * about to read. */
    let armed = false;
    /* And silenced while the restore APPLIES, so putting the context back
     * does not echo it straight into a rewrite. */
    let applying = false;
    let timer = null;
    let disposed = false;

    /* WHICH STRUCTURE THE LOOK BELONGS TO (§ 11.2b): its atoms -- each
     * one's element, in order -- its frame count, and the order it is
     * listed in (`orderSaid`, the server's words for an engine's order) --
     * so a selection is never put back onto another structure that merely
     * has as many atoms, the same molecule listed in an engine's order
     * among them (`model/atom-index.md` § 2: indices hold only against the
     * structure they were made on). */
    function matchOf() {
        const s = model.getStructure();
        if (!s || !Array.isArray(s.elements)) return null;
        return { n_atoms: s.elements.length, n_frames: model.frameCount(),
                 elements: s.elements.join(" "),
                 order: s.orderSaid || null };
    }

    function payload() {
        const out = {
            v: VERSION,
            match: matchOf(),
            view: model.view.get(),
            switches: model.selection.switches(),
            camera: engine.getCamera(),
            frame: model.currentFrame(),
            /* The ruler (§ 11.6).  It belongs in THIS lane and in no other:
             * a measurement is looking, not changing, so it is never a state,
             * never the draft, and never in the file the user saves.
             * `measuring` is a standing preference like a switch; the picks
             * themselves do not persist (§ 11.6). */
            measuring: model.measurement.getState().active,
        };
        if (!hasTruthLane) out.selection = model.selection.get();
        return out;
    }

    function flush() {
        timer = null;
        if (disposed || !armed || applying) return;
        workspace.persistDraft(TAG, payload());
    }

    function schedule() {
        if (disposed || !armed || applying) return;
        if (timer !== null) clearTimeout(timer);
        timer = setTimeout(flush, WRITE_DELAY_MS);
    }

    async function restore() {
        let saved = null;
        try {
            saved = await workspace.readDraft(TAG);
        } catch (_) { /* unreachable storage reads as "nothing saved" */ }
        if (disposed) return;
        if (!saved || saved.v !== VERSION) { armed = true; return; }
        applying = true;
        try {
            // The standing preferences: how things are painted, and which
            // overlays are on.  These are the user's, whatever the molecule.
            const view = saved.view || {};
            for (const k of Object.keys(view)) model.view.set(k, view[k]);
            const sw = saved.switches || {};
            for (const k of Object.keys(sw)) {
                model.selection.setSwitch(k, sw[k]);
            }
            if (typeof saved.measuring === "boolean") {
                model.measurement.setActive(saved.measuring);
            }
            // The structure-bound half, only onto the structure it belonged
            // to (§ 11.2b's guard).
            const now = matchOf();
            const then_ = saved.match || null;
            const matches = !!(now && then_
                && now.n_atoms === then_.n_atoms
                && now.n_frames === then_.n_frames
                && now.elements === then_.elements
                && now.order === then_.order);
            if (matches) {
                if (Number.isInteger(saved.frame)) {
                    model.setCurrentFrame(saved.frame);
                }
                if (saved.camera) engine.setCamera(saved.camera);
                if (!hasTruthLane && Array.isArray(saved.selection)) {
                    model.selection.adopt(saved.selection);
                }
            }
        } finally {
            applying = false;
            armed = true;
        }
    }

    const offs = [];

    /* The restore runs ONCE, after the first structure the viewer holds —
     * installed or adopted, either mode.  The ordering § 11.2b states (the
     * context applies AFTER a draft restore's `view.reset()`, which runs
     * synchronously after its settle announces) is carried by `restore`'s
     * own first await: reading the slot suspends, so the caller's
     * synchronous tail always lands first.  Pinned by
     * test_the_context_applies_after_a_draft_restore_not_under_it. */
    let restoredOnce = false;
    offs.push(model.subscribe(() => {
        if (restoredOnce || !model.getStructure()) return;
        restoredOnce = true;
        restore().then(schedule);
    }));

    // The writers: any view setting, any switch or selection change, the
    // displayed frame, and the end of a camera gesture.  All debounced into
    // one write; the pose is read AT the write, never tracked.  A frame the
    // movie passes through is not one the user stopped at: while it plays
    // nothing is written, and its stop writes the frame it stopped on.
    const playback = deps.playback || null;
    const playing = () => !!(playback && playback.isPlaying());
    offs.push(model.view.subscribe(schedule));
    offs.push(model.selection.subscribe(schedule));
    offs.push(model.measurement.subscribe(schedule));
    offs.push(model.onFrameChange(() => { if (!playing()) schedule(); }));
    if (playback) {
        offs.push(playback.onChange((on) => { if (!on) schedule(); }));
    }
    if (canvasEl && typeof canvasEl.addEventListener === "function") {
        const onGesture = () => schedule();
        canvasEl.addEventListener("pointerup", onGesture);
        canvasEl.addEventListener("wheel", onGesture, { passive: true });
        offs.push(() => {
            canvasEl.removeEventListener("pointerup", onGesture);
            canvasEl.removeEventListener("wheel", onGesture);
        });
    }

    return function dispose() {
        disposed = true;
        if (timer !== null) { clearTimeout(timer); timer = null; }
        for (const off of offs.splice(0)) {
            try { off(); } catch (_) {}
        }
    };
}
