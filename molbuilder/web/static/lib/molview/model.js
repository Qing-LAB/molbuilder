/* MolView — the model: the one place the structure lives. § 7 level 3, and the
 * central file of § 7.3.
 *
 * Contract: docs/web/molview.md § 9.3 (the data API), § 9.4 (read-only),
 *           § 6.3 (two copies), § 6.4 (the displayed frame and its range).
 * Owns:     THE MASTER COPY — what a save, an export, a measurement and a server
 *           request all read — plus the selection, the displayed frame and its
 *           range. This is where the rules are enforced and where read-only is
 *           applied, so nothing may go around it.
 * Called by: the handle, and every level inside the same viewer. One model per
 *           owner.
 *
 * NEVER (§ 7 level 3):
 *   - touch the drawing library;
 *   - exist as one shared instance behind several viewers.
 */
"use strict";

import {
    createLoad, loadAnswered, createWriteOut, createEdits, createCellEdit,
    structureForServer, groupByLabel, effectiveCell, clone,
    resolveFilter as askServerToFilter, rowMade,
} from "./model-jobs.js";
import { toDisplay } from "./_atom.js";
import { createSelectionStore, createMeasurementStore, createViewStore,
         subscribable } from "./stores.js";
import { createHistory } from "./history.js";


/* ══ What changed, in the renderEngine's own words (§ 9.7, § 10.5) ═══════════
 *
 * § 9.7's surface is commands — "here is the data", "add these frames", "the
 * forces changed", "here is the cell" — and § 10.5 says the ENGINE chooses what
 * each costs, from what changed, in one place. That only works if it is told
 * WHICH change this was.
 *
 * Saying "the data changed" for every write would collapse four costs into
 * one: a streamed append, a cell edit and tagging an atom — which moves
 * nothing and draws nothing — would each reload the whole movie.
 *
 * `none` is not an omission. A label is a fact about an atom, not a thing on
 * screen (§ 6.6): the panel redraws because the structure changed, and the
 * drawing has nothing to do.
 *
 * `edit` is new data with the camera kept (§ 9.6): an operation changes the
 * structure the user turned to look at, and only a load -- an install, a
 * reopened page, a state put back (§ 11.2) -- fits the camera.
 *
 * `putsIn` says whether the change replaces what the window holds -- a load,
 * an edit, a state put back, `clear()`, a reload of the frames -- rather than
 * changing it in place: the fact § 6.7a's axis triad keys on (a reload never
 * meets it empty: § 10.8 refuses frames for no atoms).
 */
const REDRAW = {
    data:   { draw: (engine)       => engine.dataChanged(),              putsIn: true },
    edit:   { draw: (engine)       => engine.dataChanged({ edit: true }), putsIn: true },
    append: { draw: (engine, from) => engine.appendFrames(from),         putsIn: false },
    forces: { draw: (engine)       => engine.forcesChanged(),            putsIn: false },
    cell:   { draw: (engine)       => engine.cellChanged(),              putsIn: false },
    none:   { draw: ()             => {},                                putsIn: false },
};


/**
 * One model, for one owner.
 *
 * @param {object} opts  `{mode}` — "readonly" freezes the master copy (§ 9.4)
 */
export function createModel(opts) {
    opts = opts || {};
    const readOnly = opts.mode === "readonly";

    /* ── The master copy (§ 6.3) ───────────────────────────────────────────
     *
     * Every atom, every frame, in the ORIGINAL order. Kept clean — never
     * overwritten with a cut-down list — so every redraw starts from it rather
     * than from whatever is currently on screen. That is what lets the whole
     * structure come back the moment isolate is turned off.
     */
    let structure = null;             // {elements, annotations, cell} or null
    let frames = null;                // Vec3[][]
    let forcesPerFrame = null;
    let rowsPerFrame = null;          // Row[][] -- one set per frame, or null

    /* ── THE ALIGNER (§ 6.1, § 9.3): the one place frames arrive ───────────
     *
     * A frame carries its coordinates, its forces and its rows, and every one
     * of those lists has one entry per frame (`model/structure.md` § 2.2e).
     * So whatever brings frames -- a load, a run's frames, an append, a
     * restore -- moves the three together HERE, in the same step, and no list
     * is ever a frame longer than another. */
    function holdCoordinates(next) {
        frames = (next && Array.isArray(next.frames)) ? next.frames : null;
        forcesPerFrame = (next && next.forcesPerFrame) || null;
        const rows = next && next.rowsPerFrame;
        rowsPerFrame = (frames && Array.isArray(rows)
                        && rows.some((r) => r && r.length))
            ? frames.map((_, k) => (rows[k] || []).map((r) => Object.assign({}, r)))
            : null;
    }

    function appendCoordinates(more, forcesFor) {
        if (!frames) frames = [];
        more.forEach((f, k) => {
            frames.push(f.map((p) => [p[0], p[1], p[2]]));
            const forces = forcesFor(k);
            if (forces || forcesPerFrame) {
                // Back-fill so the forces of frame f stay at index f: a run
                // caught at its first geometry carries no forces, and pushing
                // the first ones that arrive onto an empty list would attach
                // them to frame 0 for ever after.
                if (!forcesPerFrame) forcesPerFrame = frames.map(() => null);
                forcesPerFrame[frames.length - 1] = forces || null;
            }
            // A run's frame carries no rows; the set's index stays aligned.
            if (rowsPerFrame) rowsPerFrame.push([]);
        });
    }

    /* ── WHAT THIS VIEWER IS, in one place (§ 5.2) ─────────────────────────
     *
     *   EMPTY    nothing has been put in yet.
     *   HOLDING  a structure is installed.
     *
     * § 9.4 freezes THE CORE DATA — and a viewer with nothing in it has none to
     * freeze. So the write that takes it out of EMPTY is allowed in any mode:
     * that is how a host says which structure this viewer shows. It is CHECKED
     * AND SET in one place, so coming back to the install door never finds EMPTY
     * a second time, and every install after the first meets the gate like any
     * other change.
     *
     * That keeps § 9.3's "the only way a structure gets in" true — there is no
     * second door — while making § 8's "a viewer mounts before it has a
     * structure" and § 12.3's read-only Results viewer both possible.
     *
     * ONE ANSWER TO ONE QUESTION. "Has this viewer got its core data?" is
     * asked of this state at the install door and at the frame doors alike
     * (§ 5.2: two copies of a fact are two things that must be kept in step).
     */
    const EMPTY = "empty";
    const HOLDING = "holding";
    let unit = EMPTY;

    /* ── The displayed frame and the range it lives in (§ 6.4) ─────────────
     *
     * ONE FACT, KEPT IN ONE PLACE. "A frame number without the range it is valid
     * in cannot be used for anything — you cannot draw a slider, clamp a seek,
     * or follow the end of a growing run without both." Splitting them is how a
     * slider comes to offer a frame that nothing can draw.
     */
    let frameIndex = 0;

    /* The name the structure came in under, kept for one caller: the default
     * filename of an export (§ 11.4). It is not structure data — no calculation
     * reads it, and it never travels to the server — which is why it sits here
     * beside the frame rather than inside § 6.2's Structure. */
    let sourceName = null;

    const structureListeners = subscribable();
    const frameListeners = subscribable();
    let renderer = null;

    /* ── The stores, assembled here and reached only through here (§ 9.3) ──
     *
     * § 7 level 4: "a change asked for through a store meets the same rules as
     * one asked for anywhere else". That is true because the model builds them
     * and hands each exactly what it may call — the label door goes back through
     * the gate below, and nothing else in the selection store touches the truth.
     */
    const selection = createSelectionStore({
        // The filter asks about the structure as every edit sends it -- the
        // one read (`readData`, below), the displayed frame's.
        resolveFilter: (rule) => askServerToFilter(readData(), rule, opts.ask),
        writeLabel:    (name, atoms, verb) => writeLabel(name, atoms, verb),
    });
    const view = createViewStore();
    /* The ruler's track (§ 11.6).  It is handed NOTHING: measuring reads the
     * master copy through the model like every other reader, and writes to no
     * truth at all — so there is no door to give it and no gate for it to pass
     * (§ 9.4 has nothing to stop). */
    const measurement = createMeasurementStore();

    /* ── The switches and the selection reach the drawing (§ 10.5) ─────────
     *
     * It is the model that has to make this call, because the
     * renderEngine is called only by the model (§ 7 level 5) and a store may not
     * reach past it.
     *
     * WHAT IS COMPARED is exactly what the frame calculation reads (§ 6.5). The
     * snapshot also carries which editor is showing and the filter rows being
     * typed; those change no pixel, and re-deriving on every keystroke in a
     * filter box would be work with an identical answer. */
    /* The ruler's marks reach the drawing the same way the switches do, and
     * through the same guard: a redraw only when what the frame calculation
     * READS has changed. */
    let markedFrom = null;
    measurement.subscribe((track) => {
        const reads = JSON.stringify([track.active, track.picks]);
        if (reads === markedFrom) return;
        markedFrom = reads;
        if (renderer) renderer.switchesChanged();
    });

    let drawnFrom = null;
    selection.subscribe((state) => {
        const reads = JSON.stringify([state.selection, selection.switches()]);
        if (reads === drawnFrom) return;
        drawnFrom = reads;
        if (renderer) renderer.switchesChanged();
    });

    /* ── The history (§ 11.2) ──────────────────────────────────────────────
     *
     * Handed a way to record a state and a way to put one back, and nothing
     * else — it never looks inside either. What a state HOLDS is decided here,
     * by § 11.2's one rule: state is the truth, and what you are looking at is
     * not. So the structure, its frames and the selection go in; the camera, the
     * displayed frame, the switches and the drawing settings do not.
     *
     * A STATE IS A CROSSING LIKE ANY OTHER (§ 11.2): the structure is kept as
     * it leaves for every door -- the one package an edit sends, every frame
     * (`readData`) -- and comes back as a structure opened does, the server's
     * one reader answering it (`loadAnswered`).  So what a structure holds is
     * never frozen in a state in this module's own shape, and what the server
     * owns about it (the labels it offers, its contact table, its box's
     * fields) is the server's answer of today, not a copy kept from the day
     * the state was written.
     */
    const history = createHistory({
        recordState: () => ({
            structure: readData(0, frames && frames.length ? frames.length - 1
                                                           : 0),
            selection: selection.get(),
        }),
        /* PUT BACK UNLESS NO LONGER WANTED: `stillWanted` is the history's
         * own answer, asked once the server has answered -- a structure
         * opened meanwhile is the more authoritative statement (§ 11.2).
         * Resolves false when nothing was put back: the server could not be
         * reached or would not read the state, which a reader of a state
         * takes as "nothing to put back" (workspace.md § 5). */
        restoreState: async (state, stillWanted) => {
            if (!state) return false;
            let loaded = null;
            // THE EMPTY VIEWER (`clear()`'s point) holds no structure, and
            // goes back without a word to the server.
            if (state.structure != null) {
                try {
                    // A STRUCTURE PUT BACK, answered whole -- the load door's
                    // own form for it (`web-api.md`, `/api/build/load`).
                    loaded = await loadAnswered(opts.ask,
                                                { structure: state.structure });
                } catch (_) {
                    return false;
                }
            }
            if (stillWanted && !stillWanted()) return false;
            // THE ANSWER INSTALLED WHOLE, as an install does: what the read
            // said about the structure (§ 6.8) with it.
            settle(() => {
                structure = loaded ? loaded.structure : null;
                holdCoordinates(loaded ? loaded.coordinates : null);
            }, {
                resetFrame: true,
                notices: (loaded && loaded.notices && loaded.notices.length)
                    ? loaded.notices : null,
            });
            // A restored structure IS a held structure: adoption re-enters
            // HOLDING exactly as an install does (§ 11.2a's state machine),
            // and the empty one is EMPTY, as `clear()` leaves it.  Left EMPTY,
            // a restored session refused addFrames/setForces ("nothing loaded
            // -- there is no atom identity") and the read-only replace-guard
            // misread the viewer as empty.
            unit = structure ? HOLDING : EMPTY;
            // It opens at the first frame, fitted, with the switches off and the
            // drawing back at its defaults — because none of that was ever part
            // of what you were working on (§ 11.2).
            selection.adopt(state.selection || []);
            view.reset();
            return true;
        },
        /* THE WORKSPACE'S FRONT DOOR, handed in at mount, and the viewer's own
         * name as the tag it saves under (workspace.md § 4, § 5).
         *
         * The stand-in below is for a viewer built with no workspace at all — a
         * unit test of something else, which must not be made to care about
         * saving. It answers the same calls and keeps nothing, so nothing here
         * has to check whether it is real. It is NOT a default for production:
         * a viewer that quietly saved into a black hole would look identical to
         * one that saved. */
        workspace: opts.workspace || {
            persist:           () => null,
            readState:         async () => null,
            pruneStatesAbove:  () => {},
            persistDraft:      () => null,
            readDraft:         async () => null,
        },
        /* NO DEFAULT. A viewer that saves must have been given an owner, and
         * `mount` refuses to build one without it — so the only way here with
         * nothing is a model built directly, in a test. Substituting a name
         * would give every such viewer the same one, which is a shared slot
         * wearing the look of a private one: the failure the tag exists to
         * prevent, arrived at by helpfulness. Missing, the first save is
         * refused by the workspace, which is where it should be refused. */
        tag: opts.owner,
        onBadge: () => announceStructure(),
    });

    /* ── § 6.4's ordering, in one place ────────────────────────────────────
     *
     * The reason this is a function and not four lines repeated at each write:
     * every path that changes the truth must do these in this order, and one
     * that does them in another order is how a subscriber comes to see a range
     * from the new structure beside a frame number from the old one.
     *
     *   1. the master copy is updated first, and COMPLETELY
     *   2. the range is recomputed FROM IT — not from the drawing, and not from
     *      what the caller said it was adding
     *   3. the frame number is checked against that range and moved if it no
     *      longer fits
     *   4. only then is anyone told, and what they see is a matching pair
     */
    /* WHAT THE SERVER SAID ABOUT THE LAST ANSWER (§ 6.8).
     *
     * A flat list of the wire rows `web-api.md` § 1 defines -- the server's,
     * and the label write's one -- `about` decides where MolView draws one
     * (under a Cell-page row, or at the top of the panel, § 6.8), `where` is
     * the finding's own id, `condition: true` marks a condition of the
     * structure. Verbatim: MolView rewords none, and writes one -- the label
     * write's, which makes no request (`labelsOutdatedNotice`, § 8.4a).
     *
     * NOT STORED, not saved, not restored: they describe one exchange. Every
     * change that moves the box or the atoms clears them, because a condition
     * is a fact about the box AND the atoms, and MolView cannot know whether
     * it still holds once either has moved; a label write moves neither, so
     * it keeps the conditions (`writeLabel`). */
    let notices = null;

    function settle(change, options) {
        const opts = options || {};
        /* The set belongs to the answer that produced it, and this is every
         * change to the structure -- so it is settled HERE, once.
         *
         * SET BEFORE ANYONE IS TOLD (§ 6.4: updated completely first, and no
         * one observes a half state). */
        notices = opts.notices || null;
        const redraw = REDRAW[opts.redraw || "data"];
        change();                                             // 1

        /* THE RULE FOR THE ORDERED TRACK, STATED ONCE (§ 11.6).
         *
         * The picks are MolView's internal state and they name atoms in the
         * molecule that was in the window.  So: A CHANGE TO THE STRUCTURE
         * CLEARS THEM -- an edit, a load, a Retract, a cell commit, all of it,
         * with no per-door decision to remember.
         *
         * `keepsAtoms` is the ONE exemption and it is not a judgement call: it
         * marks the doors that PROVE the atoms are unchanged (`requireSameAtoms`
         * / `requireMatch` run before they land) -- a running job's frames
         * arriving.  Those must not clear, because § 12.4 is measuring an angle WHILE a
         * trajectory plays: the picks are indices, the readout re-reads the
         * current frame, and the value follows the movie.  Clearing there
         * would delete the measurement the feature exists to show. */
        if (!opts.keepsAtoms) measurement.clear();

        /* ── AN EMPTY WINDOW STILL SHOWS THE AXES (§ 6.7a) ────────────────
         *
         * A rule that depends on a fact lives beside the fact.  The fact
         * here is A STRUCTURE PUT IN WITH NO ATOMS.
         *
         * HERE, because `settle` is the ONE place every change to the
         * structure passes through -- the last atom deleted, `clear()`, and a
         * reopened page adopting an empty draft.
         *
         * Turned ON as the window ARRIVES empty, and only then: a change made
         * in place (its row's `putsIn` false) -- a label, a cell, frames
         * arriving -- re-asserts nothing, so a person who hid it stays
         * hidden. */
        if (redraw.putsIn && atomCount() === 0) {
            selection.setSwitch("showAxis", true);
        }

        const count = Array.isArray(frames) ? frames.length : 0;   // 2
        const wanted = opts.resetFrame ? 0 : frameIndex;
        const resolved = count                                      // 3
            ? Math.min(Math.max(0, Math.floor(wanted)), count - 1)
            : 0;
        const frameMoved = resolved !== frameIndex;
        frameIndex = resolved;

        if (renderer) redraw.draw(renderer, opts.from);
        announceStructure();                                        // 4
        if (frameMoved) announceFrame();
    }

    function announceStructure() { structureListeners.fire(); }

    function announceFrame() { frameListeners.fire(frameIndex); }

    /* ── The read-only gate (§ 9.4) ────────────────────────────────────────
     *
     * "A read-only viewer freezes the master copy. Nothing else changes."
     *
     * One question asked of every entry in § 9.3's table — does this change the
     * master copy? — and if yes it is a NO-OP that returns without effect AND
     * WITHOUT THROWING. There is no list of disabled controls.
     *
     * Wrapping each truth-changing door in this is what makes the guarantee hold
     * even for a door added later: forgetting the wrapper is visible, whereas
     * forgetting to add a name to a list is not.
     */
    function gated(fn, whenFrozen) {
        return function (...args) {
            if (readOnly) return whenFrozen;
            return fn.apply(null, args);
        };
    }

    /* ONE MUTATION IN FLIGHT -- the gate's second reason (§ 9.4), for the
     * doors that CHANGE the structure.  While an edit, a cell commit or a
     * Retract is on its way, such a door answers its "nothing to do": what
     * is on its way replaces the structure whole, so a change landing in
     * between would be overwritten -- a structure neither change asked for.
     * Saving is not one of them: it records, and changes nothing. */
    let inFlight = false;

    function changes(fn, whenFrozen) {
        return gated(function (...args) {
            if (inFlight) return whenFrozen;
            return fn.apply(null, args);
        }, whenFrozen);
    }

    /* A door that waits on the server holds the flag for the whole round
     * trip, refused or answered.  A LOAD is the one door that still lands
     * meanwhile -- the more authoritative statement about what the
     * structure is (§ 10.9) -- so an edit's answer that arrives after a load
     * is not adopted (`loadedSinceSent`). */
    let loads = 0;
    let loadsWhenSent = 0;
    function oneInFlight(door) {
        return async function (...args) {
            inFlight = true;
            loadsWhenSent = loads;
            try { return await door.apply(null, args); }
            finally { inFlight = false; }
        };
    }
    const loadedSinceSent = () => loads !== loadsWhenSent;

    /**
     * Write a label onto a set of atoms (§ 9.5).
     *
     * GATED, because it is a change to the structure: the label becomes part of
     * what the atom is, goes into the sidecar and reaches the calculation. It is
     * reached from the selection door only because the atoms it applies to are
     * the selection, and that is convenience, not a drawing concern.
     *
     * Applying a label REPLACES that label's previous set of atoms.
     */
    /* WHAT AN EDIT DOES TO THE SEQUENCE (§ 11.2, user 2026-09-07).
     *
     * WHICH OF THE TWO HAPPENS IS DECLARED, NOT DECIDED HERE.  An operation
     * says whether it deserves a point (`checkpoint` in `OPERATIONS`), and the
     * gates that are not operations -- a label write, a cell commit -- say so
     * at their own call.  This function is only the place the two answers are
     * spent, so the rule about when the sequence advances lives in one place
     * and reads the same for every caller.
     *
     * `save(1)` rather than `save(0)`: a new point one step on, dropping any
     * abandoned future, which is exactly what an edit does to the sequence.
     * It is fire-and-forget by design (§ 11.2: it never throws and a slow disk
     * must not freeze an edit), and a write asked for mid-change is HELD by
     * the machine rather than lost -- so calling it from inside the gate is
     * safe in the two ways that matter.
     */
    function recordEdit(checkpoint) {
        if (checkpoint === false) return history.edited();
        return history.save(1);
    }

    const writeLabel = changes(function (name, atoms, verb) {
        if (!structure || !name) return false;
        const wanted = new Set(atoms);
        /* THE CONDITIONS STAY (§ 6.8): a label moves neither the box nor the
         * atoms, and neither half of the structure check reads one, so what
         * was true of the structure before the write is true after it -- and
         * no answer could say it again, since the write makes no request.
         * Only the receipts go, replaced by the write's own when it first
         * outdates a run's record (§ 8.4a) -- receipts first, then the
         * conditions, as every answer orders them. */
        const kept = [].concat(labelsOutdatedNotice() || [],
            (notices || []).filter((n) => n && n.condition === true));
        // A label changes what an atom IS, not what is drawn (§ 6.6): the panel
        // redraws because the structure changed, and the drawing has nothing to
        // do.
        settle(() => {
            structure.annotations.forEach((facts, i) => {
                const had = (facts.labels || []).indexOf(name) >= 0;
                const picked = wanted.has(i);
                // One expression for all three verbs, so they cannot drift:
                //   replace — the label's set BECOMES the selection (§ 9.5)
                //   add     — union
                //   remove  — difference
                const keep = verb === "add"    ? (had || picked)
                           : verb === "remove" ? (had && !picked)
                           : picked;
                const labels = (facts.labels || []).filter((l) => l !== name);
                if (keep) labels.push(name);
                facts.labels = labels;
            });
            markLabelsModified();
        }, { redraw: "none", notices: kept.length ? kept : null });
        // A LABEL IS WORTH COMING BACK FROM.  It changes what an atom IS
        // (§ 6.6), and a region written onto the wrong atoms is exactly the
        // kind of mistake Retract exists for -- so this gate checkpoints like
        // any geometry edit, even though it moves nothing.
        recordEdit(true);
        return true;
    }, false);

    /* A LABEL WRITE OUTDATES A RECORDED CONTRACT'S REGIONS (user,
     * 2026-08-29, 2026-09-07 -- molview.md § 8.4a).  The `info.calculation`
     * block describes the structure the run was made FROM, and two flags say
     * what an edit outdated: `structure_modified` -- a geometry or cell op,
     * whose settings (mesh cutoff, transverse k-mesh) were converged over a
     * cell that is no longer there -- decided by the server for the edits it
     * makes, and adopted with the answer; and `labels_modified` -- a label
     * write: no setting is a function of a name, but on a junction the
     * electrode/device partition IS labels.  A label write makes no request
     * -- it rewrites `annotations` in place -- so its flag is set here, inside
     * its own change: before its point is laid, so the point and the draft
     * carry it.  Never cleared by the viewer: un-editing is what Retract is
     * for, and the flag rides the pair like everything in the store. */
    function markLabelsModified() {
        const c = structure && structure.info && structure.info.calculation;
        if (c && typeof c === "object") c.labels_modified = true;
    }

    /* THE LABEL WRITE THAT FIRST MARKS IT SAYS SO (§ 8.4a; the user,
     * 2026-12-09: "the user should be notified"): the notice of that one
     * change, lasting as § 6.8's lifetime rule says -- the one notice MolView words
     * itself, here, where `labels_modified` is decided, since a label write
     * makes no request; every other edit's is the server's
     * (`Structure.outdated_since`).  `null` when the store holds no
     * contract, or it is marked already. */
    function labelsOutdatedNotice() {
        const c = structure && structure.info && structure.info.calculation;
        if (!c || typeof c !== "object" || c.labels_modified) return null;
        return [{ severity: "info", where: "structure.record_outdated",
                  about: "structure",
                  message: "This label edit outdates the calculation record"
                      + (c.source ? " of " + c.source : "") + ": the atoms "
                      + "a region names may no longer be the ones the run "
                      + "held. Retract takes the edit back." }];
    }

    /* ── The same-atoms rule, at the doors that could break it (§ 10.8) ────
     *
     * "A full load replaces everything. It establishes the atoms' identity —
     * count, elements, order — from frame 0." An APPEND adds to that identity
     * and may never change it, and § 10.8 states three rules for it:
     *
     *   1. SOMETHING MUST ALREADY BE LOADED. "Appending with nothing loaded is
     *      a hard error — there is no atom identity to append to."
     *   2. EACH NEW FRAME IS CHECKED AGAINST THAT IDENTITY before anything
     *      reaches the drawing. Same atom count. Elements are not re-sent,
     *      because a streamed frame carries coordinates only.
     *   3. A MISMATCH IS A HARD ERROR. "Never padded, never truncated, never
     *      guessed into fitting."
     *
     * A frame of the wrong length would break the same-atoms rule of § 6.2
     * that everything downstream reads against: the per-frame maths,
     * measurement, and export all index the coordinates by the element list.
     *
     * THEY THROW rather than returning false. A caller that appends a frame of
     * the wrong shape has a bug, and a frame dropped quietly leaves a hole in
     * the middle of a run that nothing downstream can see.
     */
    function atomCount() {
        return (structure && Array.isArray(structure.elements))
            ? structure.elements.length : 0;
    }

    // Against a count named by the caller, so the same check serves a frame
    // joining the loaded structure AND the frames arriving WITH a load, where
    // the identity being checked against is the one still being installed.
    function requireCount(coords, n, label) {
        if (!n) {
            throw new Error(label + ": no atoms to check against");
        }
        const got = Array.isArray(coords) ? coords.length : 0;
        if (got !== n) {
            throw new Error(label + ": a frame of " + got + " atoms cannot join "
                            + "a structure of " + n);
        }
    }

    // A frame joining the structure ALREADY held. "Something must already be
    // loaded" is the viewer's own state, asked where it lives (§ 10.8 rule 1).
    function requireMatch(coords, label) {
        if (unit === EMPTY) {
            throw new Error(label + ": nothing loaded — there is no atom "
                            + "identity to append to");
        }
        requireCount(coords, atomCount(), label);
    }

    /* AN EDITABLE VIEWER IS NEVER HANDED A FRAME SET (§ 9.4; user,
     * 2026-10-09: "When we deal with multi-frame files, we refuse edits ...
     * the edit or modify tab would only load a single frame").  A frame set
     * -- a file's frames, arriving in the envelope with their rows -- is a
     * data set made by scripts and never edited (`model/structure.md`
     * § 2.2e), so ONE RULE at the one entrance refuses it and no editing door
     * ever meets one.  A read-only viewer takes it whole.  A run's own frames
     * are not a frame set (§ 11.7): they arrive through the frame doors, the
     * same in both modes. */
    function noFrameSetWhereEdited(count) {
        if (!readOnly && count > 1) {
            throw new Error("installMolecule: a frame set is not edited -- "
                            + "pick a frame");
        }
    }

    // The same rule across a frame SET: every frame carries the same atoms.
    // Checked before any of them lands, so a bad frame halfway through a batch
    // does not leave the first half applied.
    function requireSameAtoms(list, label) {
        if (!Array.isArray(list) || !list.length) {
            throw new Error(label + ": needs at least one frame");
        }
        const n0 = Array.isArray(list[0]) ? list[0].length : 0;
        list.forEach((frame, i) => {
            const got = Array.isArray(frame) ? frame.length : 0;
            if (got !== n0) {
                throw new Error(label + ": frame " + toDisplay(i) + " has " + got
                                + " atoms, expected " + n0);
            }
        });
        return n0;
    }

    function put(nextStructure, nextCoordinates, name) {
        structure = nextStructure;
        holdCoordinates(nextCoordinates);
        // Only a LOAD names a structure. An edit replaces the atoms of the one
        // already open, so it keeps the name it came in under.
        if (name !== undefined) sourceName = name;

        /* DELETING THE LAST ATOM IS AN ORDINARY EDIT that leaves zero atoms
         * -- the drawing redraws to show zero atoms and the list empties, and
         * nothing else is touched.  The metadata and the cell SURVIVE,
         * because an edit that quietly destroyed either would be a second
         * thing the button does that its label does not say (user,
         * 2026-09-02: "clear is just the init status or clear operation, but
         * atom deletion would just update list properly").  `clear()` is the
         * door that means START EMPTY, and it is the only one that takes
         * them.
         *
         * The empty window is drawn with its axes either way -- but that is
         * `settle`'s rule, not this door's, because the condition is *a
         * structure with no atoms put in*, not *which door put it* (§ 6.7a). */
    }

    /* ══ The helpers, each handed exactly what it may call (§ 7.3) ════════ */

    const installMolecule = createLoad({
        ask: opts.ask,
        put: (s, c, name, said) => {
            loads += 1;
            settle(() => put(s, c, name), {
                resetFrame: true,
                notices: (said && said.length) ? said : null,
            });
            // A LOAD CLEARS THE SELECTION, ALWAYS.
            //
            // The edit door below clears only when the count changed -- a
            // count-preserving transform moves the same atoms, so the
            // selection still means what it meant.  A load has no such
            // claim: these are different atoms entirely, and index 7 of the
            // molecule just replaced names nothing in the one now open.
            //
            // Otherwise the count comes from the NEW structure while the
            // selection comes from the OLD, and Delete selected and Assign
            // would run against indices that no longer exist -- or worse,
            // that now name different atoms (found in the browser,
            // 2026-08-24).
            selection.clear();
            unit = HOLDING;
        },
        announce: () => {},                 // settle already told everyone
        // Point 0 — "the one point nobody asks for", the floor the sequence
        // stands on so a Retract from the first edit has somewhere to land. It
        // also clears anything held for the structure just replaced (§ 11.2).
        //
        // A READ-ONLY VIEWER ANCHORS NOTHING. § 9.4: it has no history, because
        // a history exists to get back to a state you left and nothing here can
        // leave one. Anchoring would also write point 0 to the workspace, which
        // is a persist a read-only viewer has no business doing.
        recordFirstState: () => (readOnly ? null : history.anchor()),
        /* The same-atoms rule (§ 10.8) applied to frames arriving WITH the load,
         * where the identity to check against is the one being installed. */
        checkFrames: (list, n) => {
            requireSameAtoms(list, "installMolecule");
            requireCount(list[0], n, "installMolecule");
        },
        checkFrameSet: noFrameSetWhereEdited,
    });

    /* THE STRUCTURE AS DATA — ONE producer, read in one place and handed to
     * everything that sends or writes it (§ 9.3: "the facts that leave together
     * were read together"). The coordinates come from the DISPLAYED frame —
     * § 5.1's promise at the point it matters — or from a range of frames, each
     * with its rows, and the metadata from the same read, so the two can never
     * be one edit apart.  `structureForServer` copies everything it is handed,
     * so the master copy's own arrays never leave.
     *
     * The SAME producer an edit uses. */
    const readData = (from, to) => {
        const lo = from != null ? from : frameIndex;
        const hi = to != null ? to : lo;
        return structureForServer(structure, frames ? {
            frames:       frames.slice(lo, hi + 1),
            rowsPerFrame: rowsPerFrame ? rowsPerFrame.slice(lo, hi + 1) : null,
        } : null);
    };

    const exportFile = createWriteOut({
        readData:     readData,
        readSource:   () => sourceName,
        // What the range is resolved against, read from where each lives
        // (§ 6.4) rather than passed around.
        frameCount:   () => (Array.isArray(frames) ? frames.length : 0),
        currentFrame: () => frameIndex,
    });

    const applyOp = createEdits({
        ask: opts.ask,
        readStructure: () => structure,
        readData:      () => readData(),
        readSelection: () => selection.get(),
        /* The ordered track, for the rows that declare `ordered` (§ 11.6).
         * Handed the same way the selection is, so the table stays the only
         * place that knows which op wants which. */
        readPicks:     () => measurement.get(),
        apply: (s, c, countChanged, said, checkpoint) => {
            if (loadedSinceSent()) return false;
            settle(() => put(s, c), {
                resetFrame: true,
                redraw: "edit",
                // The structure and what is true of it land in ONE settle, the
                // same way the cell door below does it. Set afterwards, the
                // panel would draw against the new structure while the notice
                // was still the old one's -- § 6.4: no one observes a half
                // state.
                notices: (said && said.length)
                    ? said : null,
            });
            // An operation that grows or shrinks the structure clears the
            // selection: a kept one could point at an atom that is no longer the
            // one it meant. A count-preserving transform leaves it alone.
            // Cleared BEFORE the point is laid, so the point and the draft
            // hold the selection the person now has: a Retract to it, or a
            // reload, never marks atoms nobody picked.
            if (countChanged) selection.clear();
            // The point is laid down HERE, inside the gate and after the
            // change has landed — which makes two of the contract's rules fall
            // out rather than needing cases of their own: a read-only viewer
            // never reaches this line, so it never records (§ 9.4), and a
            // failed edit never reaches it either, so nothing is recorded
            // (§ 11.1).
            recordEdit(checkpoint);
            // The recorded contract's outdated mark arrives with the
            // answer, set by the server, which decides it for every op
            // (`model/structure.md` § 2.2a).
            /* THE RULER IS CLEARED BY ANY EDIT, with no "did the count change"
             * question asked (user, 2026-08-31: *"any edit would clear
             * measurement selection list - to keep it simple and explicit"*).
             *
             * Measure a bond, delete an earlier atom, and every index shifts
             * down one.  The readout is subscribed to the structure, so a
             * kept measurement would repaint AT ONCE -- quoting a different
             * pair of atoms -- and the Cell page reads the same picks.
             *
             * Unconditional rather than count-gated, and that is the simpler
             * rule as well as the safer one: a count-preserving transform
             * MOVES the atoms it kept, so a measurement across them is stale
             * in value even when it is sound in index.  There is no edit after
             * which a held measurement is still the measurement that was
             * taken.
             *
             * The clear itself is `settle`'s, stated once for every door. */
            return true;
        },
    });

    const commitPeriodicityOp = createCellEdit({
        ask: opts.ask,
        readData: readData,
        // A cell edit does not move an atom, so the frame and its range are
        // untouched — this is why § 10.5 makes it an overlay refresh.
        applyCell: (block, said, recorded) => {
            if (loadedSinceSent()) return false;
            settle(() => {
                structure.periodicity = block;
                // ADOPTED, NOT RE-DECIDED.  `periodicity_gate.apply_edit`
                // marks the recorded contract outdated, and the answer
                // carries it; setting the flag again here would be the
                // same rule in two languages (`structure.md` § 2.2a).
                if (recorded && typeof recorded === "object") {
                    structure.info = recorded;
                }
            }, {
                redraw: "cell",
                notices: (said && said.length)
                    ? said : null,
            });
            // THE CELL IS WORTH COMING BACK FROM.  It is one fact committed
            // through one door (§ 6.2), and a box set wrong is as recoverable
            // as any atom that moved.
            recordEdit(true);
            return true;
        },
    });

    return {
        /* ══ Get the whole structure ═════════════════════════════════════
         *
         * THE MASTER COPY, WHOLE — every atom, every frame, in the original
         * order (§ 6.3). Every field § 6.2 lists is in here: the elements, the
         * per-atom facts, the cell block, the frames and their forces.
         *
         * ONE READ HOLDS EVERYTHING A REQUEST NEEDS, which is why there is no
         * separate door for the facts a request carries (§ 9.3), and it is what
         * makes "the facts that leave together were read together" a property of
         * this surface rather than a promise about how callers behave.
         *
         * With nothing loaded it returns NOTHING rather than an empty structure
         * (§ 9.3): "there is nothing here" and "here is a structure with no
         * atoms" are different answers, and a caller has to be able to tell them
         * apart.
         */
        getStructure() {
            if (!structure) return null;
            /* THE MASTER COPY ENTIRE (§ 9.3): every field of the structure
             * § 6.2 lists -- as `structureFromServer` shaped it, listed
             * nowhere here, so a field it carries is never dropped on a read
             * -- and the coordinates beside it. */
            return clone(Object.assign({}, structure, {
                customized:     structure.customized || [],
                frames:         frames,
                forcesPerFrame: forcesPerFrame,
                rowsPerFrame:   rowsPerFrame,
            }));
        },

        // Narrower cuts of that one need. A cut returns exactly what the main
        // way in holds for that field, so the two cannot disagree (§ 13.3). A
        // cut may disappear; it must never grow into a rival (§ 9.3).
        getElements()   { return structure ? structure.elements.slice() : null; },
        getCoordinates() {
            return frames ? clone({ frames, forcesPerFrame }) : null;
        },
        getAtoms() {
            if (!structure) return null;
            return structure.elements.map((element, i) => ({
                index:   i,
                element: element,
                labels:  (structure.annotations[i].labels || []).slice(),
                residue: structure.annotations[i].residue,
            }));
        },
        // "Which atoms are the electrodes" is a real question, and this is a CUT
        // OF THE LABELS — not a second place where groups of atoms are stored.
        /* WHAT THE SERVER SAID about the answer now showing -- after a label
         * write, the conditions it kept and its own notice (§ 6.8) -- or
         * null.
         *
         * A flat list. Each notice carries its own subject in `about`, which is
         * what decides where it is drawn -- a message about the box belongs
         * beside the box, whatever brought it.
         *
         * A copy, like every read here: a caller that edits what it was handed
         * changes nothing (§ 9.3). */
        getNotices() {
            return notices
                ? notices.map((n) => ({ severity: n.severity, message: n.message,
                                        about: n.about || null }))
                : null;
        },

        getRegions() {
            return structure ? groupByLabel(structure.annotations) : null;
        },

        /* The labels the structure's answer served (§ 6.2 `labelsOffered`):
         * the calculation kind's, then the ones that hold atoms -- a narrow
         * cut, read for every chip, so the whole structure is never copied
         * to find one. */
        getLabelsOffered() {
            return structure ? clone(structure.labelsOffered || []) : [];
        },

        /* The measured contact distances, as the structure's answer served
         * them (§ 6.2 `contactDistances`) -- a narrow cut, read at every
         * two-atom measurement, so the whole structure is never copied to
         * find one. */
        getContactDistances() {
            return structure ? clone(structure.contactDistances || []) : [];
        },

        /* The `info` doors (molview.md § 8.4a, structure-info-plan.md):
         * the free-form NON-structural store.  The HOST's -- `set`,
         * `remove` -- are UNGATED on a read-only viewer: § 9.4's one
         * question ("does this change the structure the calculation ran
         * on?") answers no, `info` DESCRIBES the structure, which is
         * exactly what lets the read-only Results viewer attach the
         * recorded contract before an export.  They never raise the
         * timeline badge (a page describing what it loaded has changed
         * nothing the person made).  The PERSON's -- `edit`, `drop`, the
         * Metadata page's -- are gated and recorded (below).  Every door
         * announces, so the page repaints; values are JSON only, checked
         * at the door. */
        info: {
            set(key, value) {
                if (!structure || typeof key !== "string" || !key) {
                    return false;
                }
                try { JSON.parse(JSON.stringify({ v: value })); }
                catch (_) { return false; }
                structure.info = structure.info || {};
                structure.info[key] = clone(value);
                announceStructure();
                return true;
            },
            remove(key) {
                if (!structure || !structure.info
                        || !(key in structure.info)) {
                    return false;
                }
                delete structure.info[key];
                announceStructure();
                return true;
            },
            get() {
                // A copy, like every read here (§ 9.3).
                return structure && structure.info ? clone(structure.info) : {};
            },
            /* THE PERSON'S DOORS (§ 8.4a; user, 2026-10-03: "we need to
             * allow user to edit it too").  GATED: refused on a read-only
             * viewer, as every structure edit is.  RECORDED like any other
             * edit (`recordEdit`): the timeline
             * badge rises and Retract takes it back, since a history state
             * is the structure entire, the store with it.
             *
             * AN EDITED RECORD SAYS SO.  A block that names its `source` --
             * a run's recorded contract, its relaxation -- is no longer what
             * that source said once a person changes it, so the edit stamps
             * `edited_by_hand` (the time), and the relaxation check reads
             * the values as the person's word.  An edit that changes nothing
             * records nothing. */
            edit: changes(function (key, value) {
                if (!structure || typeof key !== "string" || !key) return false;
                let v;
                try { v = clone(value); } catch (_) { return false; }
                const had = structure.info && key in structure.info
                    ? JSON.stringify(structure.info[key]) : undefined;
                if (had !== undefined && had === JSON.stringify(v)) return true;
                if (v && typeof v === "object" && !Array.isArray(v)
                        && "source" in v) {
                    v.edited_by_hand = new Date().toISOString();
                }
                structure.info = structure.info || {};
                structure.info[key] = v;
                announceStructure();
                recordEdit();
                return true;
            }, false),
            drop: changes(function (key) {
                if (!structure || !structure.info
                        || !(key in structure.info)) {
                    return false;
                }
                delete structure.info[key];
                announceStructure();
                recordEdit();
                return true;
            }, false),
        },
        /* The `customized` doors (§ 8.4a, § 9.3; `model/structure.md`
         * § 2.2d): the structure's named values and its frame's.  `frame`
         * omitted means the structure's own rows; an index, that frame's.
         *
         * A ROW IS THE STRUCTURE -- it says what the structure is for a
         * task -- so the writers are GATED like every edit (a read-only
         * viewer answers `false`) and RECORDED on the history, and they are
         * the model's only writers of either list.  `made` asks the server
         * to write a row a person makes into the structure on screen
         * (`rowMade`): every rule of a named value is the server's
         * (`model/structure.md` § 2.2d) -- its form, its unit said in one
         * place, a name the structure's or a frame's, never both -- and is
         * asked there, before anything is set; it changes nothing, and the
         * Info page's Apply sets the row it answers. */
        customized: (function () {
            function frameAt(frame) {
                if (frame == null) return null;
                const count = Array.isArray(frames) ? frames.length : 0;
                if (!Number.isInteger(frame) || frame < 0 || frame >= count) {
                    throw new Error("frame index " + frame + " is outside this "
                                    + "structure's " + count + " frame(s)");
                }
                return frame;
            }
            return {
                made(name, value, given) {
                    const o = given || {};
                    const f = frameAt(o.frame);
                    // THE STRUCTURE ON SCREEN, the frame the row is for as
                    // its frame 0 -- the read every edit sends.
                    return rowMade(opts.ask,
                                   f == null ? readData() : readData(f, f),
                                   name, value, o.unit, o.note,
                                   f == null ? null : 0);
                },
                list(frame) {
                    if (!structure) return [];
                    const f = frameAt(frame);
                    return clone(f == null ? (structure.customized || [])
                                          : ((rowsPerFrame && rowsPerFrame[f]) || []));
                },
                set: changes(function (name, value, opts) {
                    if (!structure) return false;
                    const o = opts || {};
                    const f = frameAt(o.frame);
                    // The row as `made` answered it: a unit and a note kept
                    // only when they say something.
                    const row = { name: name, value: value };
                    if (o.unit) row.unit = o.unit;
                    if (o.note) row.note = o.note;
                    let rows;
                    if (f == null) {
                        structure.customized = structure.customized || [];
                        rows = structure.customized;
                    } else {
                        if (!rowsPerFrame) rowsPerFrame = frames.map(() => []);
                        rows = rowsPerFrame[f];
                    }
                    const at = rows.findIndex((r) => r.name === name);
                    if (at >= 0) {
                        if (JSON.stringify(rows[at]) === JSON.stringify(row)) {
                            return true;          // nothing changed, nothing recorded
                        }
                        rows[at] = row;
                    } else {
                        rows.push(row);
                    }
                    announceStructure();
                    recordEdit();
                    return true;
                }, false),
                remove: changes(function (name, opts) {
                    if (!structure) return false;
                    const f = frameAt((opts || {}).frame);
                    const rows = f == null ? (structure.customized || [])
                                           : ((rowsPerFrame && rowsPerFrame[f]) || []);
                    const at = rows.findIndex((r) => r.name === name);
                    if (at < 0) return false;
                    rows.splice(at, 1);
                    // No frame left with a row: the per-frame list says none.
                    if (rowsPerFrame && !rowsPerFrame.some((r) => r.length)) {
                        rowsPerFrame = null;
                    }
                    announceStructure();
                    recordEdit();
                    return true;
                }, false),
            };
        }()),

        /* ══ Get the cell ════════════════════════════════════════════════
         *
         * The main way in is the cell AS IT WILL ACTUALLY BE USED, so it always
         * has an answer. MolView fills in the SHAPE of what the structure left
         * unsaid; the rules for RESOLVING the values — how much vacuum an
         * isolated axis gets, what a missing axis kind means — belong to
         * model/structure-periodicity.md and are applied by the server. MolView
         * carries the block and interprets none of it (§ 6.2).
         */
        getUnitCellInfo() {
            /* THE CELL AS IT WILL ACTUALLY BE USED — the server works it out and
             * sends it beside the raw values, and this reads it (§ 6.2: MolView
             * interprets none of it).
             *
             * THROUGH THE ONE FUNCTION THAT ANSWERS THAT QUESTION, because the
             * drawing asks it too (§ 5.2).
             *
             * COPIED, like every other read (§ 9.3). */
            return clone(effectiveCell(structure && structure.periodicity));
        },
        // The RAW values — what the structure actually says, `null` where it says
        // nothing (§ 9.3: "the raw 3×3 or null").
        getUnitCell()       { return clone(structure && structure.periodicity && structure.periodicity.cell) || null; },
        // The STATED origin -- the corner the person set, or an engine's own
        // -- or null for Automatic: the structure states an offset, and the
        // server's `box_corner` is where that puts the box (§ 6.0).  Read,
        // never computed here.
        getUnitCellOrigin() {
            const per = structure && structure.periodicity;
            return (per && per.engine_offset != null)
                ? (clone(per.box_corner) || null) : null;
        },
        getAxisKind()       { return clone(structure && structure.periodicity && structure.periodicity.axis_kind) || null; },
        getVacuum()         { return clone(structure && structure.periodicity && structure.periodicity.vacuum) || null; },

        /* ══ Get one frame's coordinates ═════════════════════════════════
         *
         * Named for exactly what it promises: EVERY atom of frame i, in the
         * ORIGINAL numbering, before isolate cuts anything down. That is what
         * its callers want — measurement resolves panel numbers against it, and
         * export writes the frame from it.
         *
         * There is no rival: reading coordinates back out of the drawing would
         * give the isolated subset under its own renumbering, which is a
         * different thing and one MolView does not offer (§ 6.3).
         */
        getFrameAllAtoms(i) {
            if (!frames) return null;
            const frame = frames[i];
            return frame ? frame.map((p) => [p[0], p[1], p[2]]) : null;
        },

        /* ══ Know / move / follow the displayed frame (§ 6.4) ═════════════
         *
         * Three kinds of access and no fourth. Every UI reads and sets it
         * through exactly this API — the frame bar, a tab's scrubber, a keyboard
         * shortcut, playback, a restored session. There is no privileged writer
         * and no back channel.
         */
        currentFrame() { return frameIndex; },
        frameCount()   { return Array.isArray(frames) ? frames.length : 0; },

        // "A number outside the range is resolved against the range, never taken
        // on trust." Not an error: a slider at the end of a trajectory that just
        // got shorter is asking a reasonable question.
        //
        // NOT gated by read-only: scrubbing is looking at the picture, which is
        // what a read-only viewer is FOR (§ 9.4).
        setCurrentFrame(i) {
            const count = Array.isArray(frames) ? frames.length : 0;
            if (!count) return;
            const next = Math.min(Math.max(0, Math.floor(i)), count - 1);
            if (next === frameIndex) return;
            frameIndex = next;
            if (renderer) renderer.showFrame(next);
            // The write is the only way it moves, and it tells EVERY subscriber
            // regardless of what did the moving. Nothing anywhere needs its own
            // "did it change?" check.
            announceFrame();
        },
        onFrameChange(fn) { return frameListeners.add(fn); },

        /* ══ Get the structure out as data ═══════════════════════════════
         *
         * Export is a READ (§ 9.4): getting a structure out of a viewer you
         * cannot edit is the point of a read-only viewer, so this is not
         * gated.  The bytes are the server's (§ 11.7).
         */
        exportFile: exportFile,

        /* ══ Hear that the structure changed ═════════════════════════════ */
        subscribe(fn) { return structureListeners.add(fn); },

        /* ══ The doors that change the master copy (§ 9.4) ════════════════
         *
         * Each one wrapped in the gate, and each returns a value that says "no"
         * without throwing.
         */
        /* Leaving EMPTY is allowed in any mode: there is no core data to freeze
         * yet, so the first install is how a host says which structure this
         * viewer shows.
         *
         * REPLACING what is held is refused in a read-only viewer — unless the
         * caller says it means to, with `enforce`. Deciding which structure a
         * viewer shows is the HOST's business, and the host is the one that
         * asked for read-only; what read-only protects is the core data from
         * being EDITED (§ 9.4), and swapping the structure outright is not an
         * edit of it. Saying so explicitly is the whole of the flag's job: it
         * costs one word at the call site and leaves no state a viewer can get
         * stuck in.
         */
        installMolecule(input) {
            const enforced = !!(input && input.enforce);
            if (readOnly && unit !== EMPTY && !enforced) {
                return Promise.resolve(null);
            }
            return installMolecule(input);
        },
        /* START EMPTY (§ 6.7a).  ONE DOOR, because the alternative is every
         * host building a zero-atom structure for itself -- which would make
         * the host know the shape of the thing MolView exists to conceal
         * (§ 5.3, § 9.2a).  The tab asks for *nothing loaded*; what that
         * means is decided here.
         *
         * It returns the viewer to EMPTY -- the state it mounts in, where
         * there is no atom identity at all -- rather than to a held
         * structure with zero atoms.  That is the difference between this
         * and deleting every atom, and it is why this one takes the CELL
         * too: "begin with an empty view" asks for nothing, not for an
         * empty box (user, 2026-09-02).
         *
         * GATED: it changes the core data, which is § 9.4's one question. */
        clear: changes(function () {
            settle(() => {
                structure = null;
                holdCoordinates(null);
                sourceName = null;
                unit = EMPTY;
            }, { resetFrame: true });
            selection.clear();      // the picks are settle's; these are not
            notices = null;
            /* THE TIMELINE STARTS AGAIN AT #0, and THIS is state 0.
             *
             * `Clear` means start from nothing, so the sequence that could
             * bring the old structure back is not the sequence of the thing
             * now on the canvas.  `anchor()` is history's own door for
             * exactly this -- it puts the position and the high-water mark
             * back to 0, drops the timeline badge, and persists the empty
             * canvas as the state the timeline starts from (user,
             * 2026-09-02: "when clear() is called, that becomes the
             * persistent state and start of state"). */
            history.anchor();
            return true;
        }, false),

        applyOp:              changes(oneInFlight(applyOp), Promise.resolve(null)),
        commitPeriodicityOp:  changes(oneInFlight(commitPeriodicityOp),
                                      Promise.resolve(null)),

        /* ══ Load or extend the frames — NOT gated (§ 9.4) ════════════════
         *
         * The gate is on the doors that CHANGE THE CORE DATA — the structure and
         * the metadata that travels with it. These four are not those. They
         * deliver coordinates for the structure already installed: a running
         * job's own output arriving, poll after poll.
         *
         * THE SAME IN BOTH MODES. Not a read-only concession and not an editable
         * privilege — an editable viewer follows a running job exactly as a
         * read-only one does. What the mode decides is whether the structure can
         * be EDITED and whether a point can be recorded, and neither of those is
         * what happens here.
         *
         * None of them raises the timeline badge either, and for the same reason:
         * the badge means "there is work here that is not on the sequence yet"
         * (§ 11.2), and a run's own output is not the user's work. A poll
         * arriving every few seconds would otherwise flicker it continuously.
         *
         * "What they cannot do is change the structure the calculation ran on"
         * — and frames from that calculation do not; they ARE it. § 10.8's
         * guards are what make that a fact rather than a reading: these doors
         * cannot alter the atom count, the elements, the labels or the cell.
         * They can only add positions for atoms whose identity was fixed at
         * load, so there is nothing here for the gate to protect.
         *
         * Gating them would cost the two things a read-only viewer is FOR: a
         * Results tab following a running optimization (§ 12.2), and § 12.3's
         * read-only viewer able to "scrub to the last frame".
         *
         * The range is recomputed from the master copy — never from what the
         * caller said it was adding (§ 6.4 step 2).
         *
         * `reloadFrames` IS THE EXCEPTION AMONG THEM, and it sits here rather
         * than with the append doors for one reason: it REPLACES every
         * coordinate and can shrink the trajectory, where the others only
         * extend. After an append, frame 0 is still exactly what the run
         * produced; after a reload it need not be. That is a change to the
         * truth, so in a read-only viewer it is refused unless the caller says
         * it means it — the same word, for the same reason, as replacing the
         * structure outright.
         */
        reloadFrames: (function (nextFrames, options) {
            const nextForces = (options && options.forces) || null;
            if (readOnly && !(options && options.enforce)) return;
            // Checked BEFORE anything lands (§ 10.8): every frame carries the
            // same atoms, and those atoms are the loaded structure's.
            requireSameAtoms(nextFrames, "reloadFrames");
            requireMatch(nextFrames[0], "reloadFrames");
            settle(() => holdCoordinates({
                frames: nextFrames.map((f) => f.map((p) => [p[0], p[1], p[2]])),
                forcesPerFrame: nextForces,
                // A run's frames carry no rows (§ 11.7).
                rowsPerFrame: null,
            }), { resetFrame: true, keepsAtoms: true });
        }),

        // `{forces}` — an OPTIONS object, which is the shape § 12.2's worked
        // example uses (`addFrames(newFrames, {forces})`).
        addFrame: (function (frame, options) {
            const forces = (options && options.forces) || null;
            requireMatch(frame, "addFrame");
            // Where the new frames start is read BEFORE the change: it is what
            // the engine needs to extend the movie instead of reloading it, and
            // after the write it would be indistinguishable from the end.
            const from = Array.isArray(frames) ? frames.length : 0;
            settle(() => appendCoordinates([frame], () => forces),
                   { redraw: "append", from: from, keepsAtoms: true });
        }),

        addFrames: (function (moreFrames, options) {
            const moreForces = (options && options.forces) || null;
            // Every arriving frame is checked against the loaded identity
            // BEFORE any of them lands, so a bad frame halfway through a poll's
            // batch does not leave the first half applied (§ 10.8).
            requireSameAtoms(moreFrames, "addFrames");
            moreFrames.forEach((f) => requireMatch(f, "addFrames"));
            const from = Array.isArray(frames) ? frames.length : 0;
            settle(() => appendCoordinates(
                       moreFrames, (k) => (moreForces && moreForces[k]) || null),
                   { redraw: "append", from: from, keepsAtoms: true });
        }),

        setForces: (function (perFrame) {
            settle(() => { forcesPerFrame = perFrame || null; },
                   { redraw: "forces", keepsAtoms: true });
        }),

        /* What this viewer IS, which is not the same as what it holds. § 9.4
         * says a read-only viewer "does not show the controls the gate would
         * swallow" — so MolView has to be able to ask which kind it is. This is
         * configuration, not data; the gate is still the thing that makes the
         * guarantee true, and hiding a control is courtesy on top of it. */
        get mode() { return readOnly ? "readonly" : "editable"; },

        /* ══ Reach the selection / the drawing settings (§ 9.3) ═══════════
         *
         * Doors rather than values: reaching one is how you ASK for a change,
         * and every change asked for through one meets the same rules as one
         * asked for here (§ 9.4). Nothing outside holds on to a door after it
         * has used it.
         */
        selection: selection,
        view:      view,

        /* The ruler's track (§ 11.6).  A door of its own, beside the selection
         * and never inside it: what an edit acts on and what a measurement asks
         * about are two facts, and one list holding both would mean picking a
         * third atom to read an angle changed what the next Delete removes.
         *
         * The STORE is here because the module's own pieces -- the panel, the
         * readout, the view context -- are the module.  What an OUTSIDE caller
         * gets is narrower, and that narrowing is `mount.js`'s: it is the file
         * that decides what leaves through the handle (§ 9.2). */
        measurement: measurement,

        /* Where the picked atoms are, at the frame on screen, in pick order --
         * `null` if any pick no longer names an atom.  The readout and the Cell
         * page both read it: a question about the measurement is the
         * measurement's to answer. */
        measurementPositions() {
            const picks = measurement.get();
            if (!picks.length) return null;
            const frame = frames ? frames[frameIndex] : null;
            if (!frame) return null;
            const out = [];
            for (const i of picks) {
                const p = frame[i];
                if (!p) return null;
                out.push([p[0], p[1], p[2]]);
            }
            return out;
        },


        /* ══ A click picks an atom — WHICH TRACK it lands in is decided here ══
         *
         * One question, one home.  A click enters this viewer in three places
         * (the 3D window, an atom row, that row's checkbox) and every one of
         * them asks the same thing: are we measuring?  Written out at each
         * entry it is three copies of one rule, and the fourth click path
         * somebody adds later is the one that forgets to ask.
         *
         * It sits on the MODEL because the model is what owns both tracks
         * (§ 9.3) — the answer is about data, not about which control was
         * touched.  What is NOT here is the isolate guard: under isolate the
         * drawn numbering no longer matches the real one (§ 6.5), which is a
         * fact about the 3D WINDOW, so it stays at that entry.  An atom row
         * carries the real index and keeps working.
         */
        pickAtom(index) {
            if (!Number.isInteger(index)) return;
            if (measurement.getState().active) {
                measurement.toggle(index);
                return;
            }
            selection.toggle(index);
        },

        /* ══ Save a point, and move through the sequence (§ 11.2) ═════════
         *
         * "A read-only viewer has no history." Saving does not itself change the
         * master copy — it records it — but a history exists to get back to a
         * state you left, and in a read-only viewer nothing can leave one. There
         * is nothing to record and nowhere to go back to, so these are no-ops
         * too, and the badge never appears.
         */
        save: gated((step) => history.save(step), Promise.resolve(false)),
        load: changes(oneInFlight((step) => history.load(step)),
                      Promise.resolve(null)),
        undo: changes(oneInFlight(() => history.undo()), Promise.resolve(null)),

        /* ══ Know where you are in the history (§ 9.3) ════════════════════
         *
         * A read, not a write — which is why it is its own row. Sitting it
         * beside the writes that move it made the "does this change the master
         * copy?" column unanswerable.
         */
        get state_index() { return history.state_index; },
        get uncommitted() { return readOnly ? false : history.uncommitted; },
        get retract_to() { return readOnly ? null : history.retract_to; },

        // A multi-step change: writes asked for inside are held and one lands at
        // the end, carrying the settled state (§ 11.2).
        beginChange() { history.beginChange(); },
        endChange()   { return history.endChange(); },

        /* WHICH ATOM A 3-D CLICK LANDED ON, given the index the window drew.
         *
         * Forwarded to the renderer, which owns the drawn-to-original map
         * (§ 6.5) -- the model does not keep a second one.  `null` when there
         * is no renderer or the seat is not on screen.
         *
         * It is NOT folded into `pickAtom`, and that is deliberate: `pickAtom`
         * takes an ORIGINAL index, and the atom rows already hand it one.
         * Translating inside would turn every row click into a second lookup
         * of an index that was already right.  The translation belongs at the
         * one entry where a drawn index exists (§ 11.6).
         */
        drawnToOriginal(drawn) {
            return renderer && renderer.drawnToOriginal
                ? renderer.drawnToOriginal(drawn) : drawn;
        },

        /* ══ Internal wiring ═════════════════════════════════════════════
         *
         * The renderEngine is CALLED ONLY BY THE MODEL (§ 7 level 5) and is
         * handed the master copy. It is attached here rather than reached,
         * because a renderer the model does not own is a renderer something else
         * can drive.
         */
        _attachRenderer(engine) {
            renderer = engine;
            if (engine) {
                /* Everything the frame calculation is a function of (§ 10.2):
                 * the data, AND what the user has set. */
                engine.setDataSource({
                    structure: () => structure,
                    frames:    () => frames,
                    forces:    () => forcesPerFrame,
                    frame:     () => frameIndex,
                    switches:  () => selection.switches(),
                    selection: () => selection.get(),
                    /* The ruler's track, WHOLE — `{active, picks}` — because
                     * the frame calculation decides its own visibility from
                     * both halves (§ 11.6), the way it already decides the
                     * highlight from `isolate` plus the selection.  Handing a
                     * pre-filtered list instead would put that rule in the
                     * wiring, where nothing else about a frame is decided. */
                    measurement: () => measurement.getState(),
                });
            }
        },
    };
}
