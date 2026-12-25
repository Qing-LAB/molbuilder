/* MolView — session history: the sequence of states, the position on it, and the
 * write machine.
 *
 * Contract: docs/web/molview.md § 11.2, § 7.3.
 * Owns:     the sequence and the position on it; point 0; the write machine
 *           (SETTLED / CHANGING / WRITING); the badge that says where you are.
 * Called by: model.js, and nothing else.
 *
 * NEVER (§ 11.2): know or care what is in it. "It is handed a way to make a
 * state and a way to put one back, and it never looks inside. So NOTHING ABOUT
 * SAVING CONSTRAINS WHAT MAY BE SAVED: a trajectory needs no new mechanism to
 * become restorable, and neither does anything added to the truth later. Only
 * the thing that writes the state has to include it."
 *
 * Which is why this file lists no exclusions. Nothing is left out by the saving
 * machinery. Things are left out because they are not the truth (§ 11.2's
 * table), and that is one rule rather than a list to maintain.
 *
 * WHY THIS IS ITS OWN FILE and not part of model-jobs.js: the claim above only
 * holds while it is not sitting beside the serialiser it is handed.
 *
 * MolView owns the whole mechanism AND the policy — what a save records, what to
 * prune, how far back a step goes, and the rule that nothing is recorded on its
 * own. The workspace owns only what sits underneath: where the bytes actually
 * go, reached through an accessor handed in at mount. That is the entire
 * division.
 */
"use strict";


/* The three states a write can be asked for in (§ 11.2). There is no fourth and
 * no other reason a write is delayed. */
export const SETTLED  = "settled";    // the structure is consistent
export const CHANGING = "changing";   // a multi-step change is under way
export const WRITING  = "writing";    // a write is on its way to storage

/* THE VERSION A POINT AND THE DRAFT ARE WRITTEN AT, and the one they are read
 * at: these files outlive the code that wrote them, so a reader meeting
 * another version puts nothing back.  It is the version of what THIS module
 * and the model write around a structure -- the wrapper's fields, and the
 * state's own two, the structure as it crosses every door and the selection
 * (model.js).  What a structure holds is not versioned here: the server's one
 * reader reads it when a state is put back, as it reads every structure. */
const VERSION = 2;


/**
 * @param handed  what the model allows this helper to call (§ 7.3):
 *                `recordState()`  — make a state out of the current structure
 *                `restoreState(s, stillWanted)` — put a state back, which may
 *                                   wait on the server's answer; `stillWanted()`
 *                                   says whether the history still wants it by
 *                                   then.  Resolves `false` when nothing was
 *                                   put back.
 *                `workspace`      — the workspace's front door (workspace.md § 5):
 *                                   `persist` · `readState` · `pruneStatesAbove` ·
 *                                   `persistDraft` · `readDraft`, each naming
 *                                   `tag`. Handed in at mount; MolView
 *                                   never learns where the bytes end up, only
 *                                   which calls to make.
 *                `tag`            — whose bytes these are (workspace.md § 4). The
 *                                   viewer's `owner`, so two viewers on one page
 *                                   never write over each other.
 *                `onBadge(flag)`  — the timeline badge changed
 *
 * Note what is NOT handed: anything that would let this look inside a state.
 *
 * IT CALLS THE WORKSPACE BY NAME, on purpose. A door shaped like the real
 * dependency fails the moment the two disagree; a door shaped like a wish does
 * not.
 */
export function createHistory(handed) {
    // 0 is the state the structure opened at.
    let position = 0;
    let highest = 0;               // the furthest point that still exists
    let uncommitted = false;       // is there work that is not on the sequence?
    let anchored = false;

    let state = SETTLED;
    let held = null;               // at most one, remembered during CHANGING
    /* THE POINTS THE SERVER REFUSED (the user, 2026-11-16: "warn about the
     * state, roll back goes to the last correctly saved state or none if
     * none exists").  A point counts once it is handed to storage, so every
     * edit stays its own point; the server's answer comes later, and a
     * refusal is kept here -- the badge raised for it, a Retract stepping
     * past it.  `answers`: the answers still to come, which a read waits
     * for; `opened`: which structure they belong to, so an answer for the
     * one replaced marks nothing on the new one. */
    const refused = new Set();
    const answers = new Set();
    let opened = 0;
    let depth = 0;                 // nested brackets

    function setBadge(next) {
        if (uncommitted === next) return;
        uncommitted = next;
        if (handed.onBadge) handed.onBadge(uncommitted);
    }

    /* ── The write machine (§ 11.2) ─────────────────────────────────────────
     *
     * WHY CHANGING EXISTS AT ALL. Opening a structure arrives in two steps: the
     * new coordinates first, the labels for those atoms a moment later. Between
     * the two, the viewer is holding THE NEW POSITIONS WITH THE PREVIOUS FILE'S
     * LABELS — a structure that never existed.
     *
     * The example from the contract: a viewer shows `wire.xyz`, whose first
     * twenty atoms are labelled `L-electrode`. The user opens `slab.xyz` over
     * it; both have sixty atoms. A write landing in that gap saves the slab's
     * positions carrying the wire's labels — twenty slab atoms marked as an
     * electrode. THE ATOM COUNT MATCHES, SO NOTHING COMPLAINS, and the next
     * calculation generated from that file puts an electrode where the user
     * never put one.
     *
     * That is the whole reason writes are held rather than sent.
     */
    async function send(step, isSave) {
        state = WRITING;
        let landed = false;
        try {
            // THE STATE IS RECORDED HERE, when the write actually goes out —
            // never when it was asked for. § 11.2: "what lands is the settled
            // state". A write held through a bracket that captured its bytes at
            // request time would land the halfway structure the bracket exists
            // to keep out of storage.
            const bytes = handed.recordState();
            /* SENT WITHOUT WAITING (workspace.md § 2), so a slow disk never
             * stalls an edit.
             *
             * A ROUTINE WRITE SENDS NO POINT, and that is still two rules
             * rather than one: every change refreshes what would be lost, and
             * a change that DECLARED itself worth coming back to also lays a
             * point down.  Which changes those are is the caller's to say --
             * `checkpoint` on the operation's row, or the gate's own answer --
             * and since 2026-09-07 every edit says yes.  The machinery keeps
             * both paths because the declaration is a per-operation fact, not
             * a global setting. */
            /* A MILESTONE AND A DRAFT GO TO DIFFERENT FILES.
             *
             * `save` writes a numbered point you can come back to. An edit writes
             * the draft — what you would lose if the tab closed — and it must not
             * land on a numbered point, or every edit after a save would quietly
             * rewrite the thing Retract is supposed to return you to.
             *
             * They are two file names, not two stores: both are state files in
             * the same directory on the server. The draft is one file that keeps
             * being replaced, so there is exactly one of it.
             *
             * VERSION-STAMPED, because these files outlive the code that wrote
             * them. Someone upgrades molbuilder, opens a tab, and the reader is
             * new while the file on disk is old; without a stamp there is no way
             * to tell that apart from bytes it understands. */
            const ws = handed.workspace;
            const answer = isSave
                ? ws.persist(handed.tag, { v: VERSION, state: bytes }, step)
                : ws.persistDraft(handed.tag, { v: VERSION, state: bytes });
            landed = answer !== false;
            if (landed && isSave) watchAnswer(step, answer);

            // "handed to storage: the position moves" / "storage would not
            // take it: the position does not move" -- the hand-over, not the
            // server's answer; a refusal the server gives later marks the
            // point and raises the badge (`watchAnswer`, `molview.md` § 11.2).
            if (landed && isSave) {
                position = step;
                highest = step;              // a save drops every point above it
                refused.forEach((r) => { if (r > step) refused.delete(r); });
                /* AND THE DROP REACHES THE DISK. `highest` alone only stops this
                 * session from stepping forward into an abandoned point; the
                 * files for those points stay on the server, so a later session
                 * could still find them. The workspace's own ordering rule
                 * matters here: the delete finishes before the next baseline is
                 * written, so the history never briefly holds both
                 * (workspace.md § 9). */
                try {
                    ws.pruneStatesAbove(handed.tag, step);
                } catch (_) { /* a stale tail, not a lost save */ }
                setBadge(false);
            }

            /* ── AND THE DRAFT RECORDS WHERE THAT LEFT YOU (§ 11.2a) ───────
             *
             * Written AFTER the position settles, and after a save as well as
             * after an edit, because a save MOVES where you are standing. Write
             * it before and the file says point 3 while the user is on point 4;
             * reopen, and Retract goes somewhere they never were.
             *
             * The three fields are the ones a reopened page cannot work out and
             * nothing else knows: a fresh viewer starts at 0 with no sequence.
             * They ride in the envelope MolView already writes — § 11.2a leaves
             * "what goes in the bytes" to MolView and the workspace holds no
             * opinion about content — so this needs no second file.
             *
             * THE NUMBERED POINT CARRIES NONE OF IT. A point is a place on the
             * sequence, not a note about where someone was standing when they
             * wrote it; putting the position inside one would make an old point
             * claim to know the shape of a sequence that has since moved on.
             *
             * A failure here loses the ability to come back to this exact spot,
             * not the point itself, so it does not fail the save.
             */
            if (landed) {
                try {
                    ws.persistDraft(
                        handed.tag,
                        { v: VERSION, state: bytes, at: position,
                          highest: highest, dirty: uncommitted });
                } catch (_) { /* the point stands; only the return path is lost */ }
            }
        } catch (_) {
            landed = false;
        }
        state = SETTLED;
        // A write asked for while this one was on its way waits its turn.
        if (held) {
            const next = held;
            held = null;
            await send(next.step, next.isSave);
        }
        return landed;
    }

    /* The write that is on its way, or null when none is.
     *
     * `send` drains anything held before it resolves, so this one promise covers
     * the whole run of writes — not just the first of them. It exists so a READ
     * can wait for a write, which the SETTLED / CHANGING / WRITING states cannot
     * do on their own: they order writes against other writes, and a read is
     * neither. */
    let inFlight = null;

    // What is remembered is the INTENT — which step, and whether it is a save —
    // not the bytes. See send().
    async function request(step, isSave) {
        if (state === CHANGING || state === WRITING) {
            // At most one is remembered; if a SAVED STATE is among them, that is
            // the one sent, and a routine write arriving after it does not
            // replace it.
            if (!held || (isSave && !held.isSave)) held = { step, isSave };
            return false;
        }
        inFlight = send(step, isSave);
        try { return await inFlight; }
        finally { inFlight = null; }
    }

    /* Wait for a write that has not finished, if there is one.
     *
     * A failed write must not stop the read: the point of the wait is that the
     * position and the stored bytes have settled, and a write that failed has
     * settled too — it left the position where it was. */
    async function settled() {
        if (inFlight) {
            try { await inFlight; } catch (_) { /* it failed; it is still over */ }
        }
        // ...AND THE SERVER'S ANSWERS for the points handed over, so a read
        // knows which of them were refused.
        while (answers.size) await Promise.all(Array.from(answers));
    }

    /* A POINT'S ANSWER, when it comes: refused, it is marked and the badge
     * goes up -- the state on screen is not on the server; stored, any
     * earlier refusal of the same point is forgotten. */
    function watchAnswer(step, answer) {
        const mine = opened;
        const told = (ok) => {
            if (mine !== opened) return;
            if (ok === false) {
                refused.add(step);
                setBadge(true);
            } else {
                refused.delete(step);
            }
        };
        const watched = Promise.resolve(answer).then(told, () => told(false));
        answers.add(watched);
        watched.then(() => answers.delete(watched));
    }

    /* ── Taking up a sequence that outlived its page (§ 11.2a) ──────────────
     *
     * WHAT COMES BACK IS THE DRAFT, NOT THE POINT, and that is the whole of
     * § 11.2's first promise: "persistence means you do not lose work you did".
     * The numbered point is where the user last chose to be able to return to;
     * the draft is what was actually on screen. Coming back to the point would
     * throw away every edit made after it — exactly the loss persistence exists
     * to prevent — and it would do it silently, because the structure that
     * appeared would look perfectly reasonable.
     *
     * ADOPTING IS NOT ANCHORING. `anchor()` lays down a FRESH point 0 and prunes
     * what is above it, which is right when a molecule is opened and wrong when
     * a page is reopened: the sequence being taken up is the one that was
     * already there. This writes nothing at all — it puts the work back and
     * takes the position with it.
     *
     * TWO WAYS TO FIND NOTHING, and they are not the same thing said twice. No
     * draft is a first visit: the viewer stays EMPTY, ready for an install. A
     * draft this build cannot read is a version it does not know, and bytes from
     * a layout this code has never seen are not something to guess at.
     */
    async function adopt() {
        let saved;
        try {
            saved = await handed.workspace.readDraft(handed.tag);
        } catch (_) {
            return null;              // unreachable storage reads as "nothing"
        }
        if (saved == null || saved.v !== VERSION) return null;
        // A structure opened while the draft was being read -- or while it is
        // being put back -- is the more authoritative statement (§ 11.2):
        // nothing is put back over it.
        if (anchored) return null;
        if (await handed.restoreState(saved.state, () => !anchored) === false) {
            return null;
        }

        /* THE POSITION COMES BACK WITH THE WORK, or the sequence is taken up
         * standing in the wrong place. A draft that states none -- an edit's
         * draft written, the write that adds where it left you refused -- is
         * read as 0: it is where a sequence starts, so the worst case is a
         * Retract that finds nothing rather than one that lands somewhere the
         * user never was. */
        position = Number.isInteger(saved.at) ? saved.at : 0;
        highest  = Number.isInteger(saved.highest)
            ? Math.max(saved.highest, position) : position;
        anchored = true;
        setBadge(saved.dirty === true);
        return position;
    }

    /* WHERE A STEP GOES (§ 11.2's table) -- the one answer `load` moves by
     * and `retract_to` names, so the line that says where a Retract goes and
     * the Retract cannot disagree.  `load(0)` restores where you are; a step
     * back from work no point holds spends that work first, landing on the
     * point it followed; any other step moves by its count.  A POINT THE
     * SERVER REFUSED IS STEPPED PAST: a Retract goes to the last point it
     * stored, or nowhere -- null -- when it stored none. */
    function targetOf(step) {
        let target;
        if (step === 0) {
            target = position;                 // restore where I was
        } else if (step < 0 && uncommitted) {
            target = position;                 // spend the work first
        } else {
            target = position + step;
        }
        const way = step < 0 ? -1 : (step > 0 ? 1 : 0);
        while (way && refused.has(target)) target += way;
        return (target < 0 || target > highest) ? null : target;
    }

    return {
        /* ── Where you are ──────────────────────────────────────────────── */
        get state_index() { return position; },
        // Where a Retract would go now -- `load(-1)`'s target, or null.
        get retract_to() { return targetOf(-1); },
        // The badge is not bookkeeping: it shows in the corner of the 3D window,
        // so "there is work here that is not on the sequence yet" is visible
        // without opening a menu. Without it, work no point holds would be
        // lost silently by the next Retract.
        get uncommitted() { return uncommitted; },
        get writeState()  { return state; },

        /* ── Point 0 ────────────────────────────────────────────────────── */
        //
        // "The one point nobody asks for", laid down when a structure is opened.
        // NOT a save — it is the floor the sequence stands on, so that a Retract
        // from the first edit has somewhere to land.
        //
        // Opening a new structure also CLEARS the machine: anything remembered,
        // and anything still on its way, belongs to the structure that was just
        // replaced. It is dropped rather than applied — applying it would put an
        // old state over a freshly opened structure. Same rule as § 10.9's, one
        // subsystem over: the more authoritative statement about what the
        // structure is beats whatever is in flight.
        anchor() {
            held = null;
            opened += 1;
            refused.clear();
            position = 0;
            highest = 0;
            anchored = true;
            setBadge(false);
            return request(0, true);
        },

        /* ── An edit happened ───────────────────────────────────────────── */
        //
        // "Every edit lays down a point of its own" (§ 1.1, § 11.2) — and the
        // point is not laid HERE: an operation that declares `checkpoint` in
        // `OPERATIONS` asks for it with `save(1)` when it lands.
        //
        /* NO POINT is laid down on a timer: the sequence grows from opening a
         * structure, an edit that lays its point, an explicit save, and a load.
         *
         * THE DRAFT IS A DIFFERENT WRITE, and it follows every change
         * (§ 11.3). An edit changes what would be lost if the tab closed, so an
         * edit refreshes it — `request` with `isSave` false, which rewrites the
         * tag's draft (`persistDraft`) and lays down no point.
         *
         * Persistence is about the accident, the timeline about going back: the
         * draft keeps work no point holds over a reload, the points are what a
         * Retract steps back to.
         *
         * It goes through the same machine as any other write, so an edit landing
         * mid-bracket is held exactly like a save would be — the halfway
         * structure a bracket exists to keep out of storage is the same halfway
         * structure either way. */
        edited() {
            if (!anchored) return;
            setBadge(true);
            return request(position, false);
        },

        /* ── save(step) (§ 11.2's table) ────────────────────────────────── */
        //
        //   save(1) — write a new point one step on, and DROP EVERY POINT ABOVE
        //             IT. This is what the user calls "Save state".
        //   save(0) — re-write the current point where it is, without moving.
        //
        // "Stepping forward lasts until the next point is laid. The moment a
        // user commits to a different path, the abandoned one stops existing."
        // A save asked for during CHANGING is HELD like any other write, and
        // § 11.2's table is what says so: "if a saved state is among them, that
        // is the one sent" only means anything if a save can be among them.
        //
        // "A save is never asked for during CHANGING" is a rule for CALLERS, not
        // a refusal by the machine — it moves your position on the sequence and
        // the write has to land together with the move, so anything wanting both
        // waits. The machine still holds it if asked, because dropping it would
        // lose the user's work exactly when they asked to keep it.
        save(step) {
            /* THE BADGE GOES UP FIRST, and `send` takes it down when the write
             * lands.  Between those two moments the work genuinely IS off the
             * sequence, and that is not a hypothetical: `request` answers
             * `false` and HOLDS the write whenever a change is still in flight,
             * so a save can sit un-landed for as long as that takes, and a
             * badge down through it would be saying "all your work is
             * recorded" at precisely the moment some of it is not. */
            setBadge(true);
            const target = position + (step === 0 ? 0 : 1);
            return request(target, true);
        },

        /* ── load(step) (§ 11.2's table) ────────────────────────────────── */
        //
        //   load(-1) — step back one point. `undo` is exactly this. "Retract".
        //   load(+1) — step forward again, into a point a Retract moved away from.
        //   load(0)  — NOT A MOVE: put back the point you were on. Zero is a
        //              different verb, and it is what a session restore needs.
        //
        // A RETRACT SPENDS WORK NOT ON THE SEQUENCE FIRST. From a point with
        // work no point holds sitting on top of it, the first Retract discards
        // that work and leaves you ON that point; only the next one steps to
        // the point before it. The first press undoes what you just did, not
        // what you had already decided to keep.
        async load(step) {
            /* A FRESH VIEWER ADOPTS THE SEQUENCE THAT IS ALREADY THERE (§ 11.2a).
             *
             * § 11.2 says the sequence is persistent — "it outlives the page" —
             * and a reopened page builds a NEW viewer, so `load(0)` is the one
             * call that has to work before anything has been installed.
             *
             * Only step 0 adopts. A step is a move along a sequence, and there
             * is nothing to move along until one has been taken up. */
            if (!anchored) return step === 0 ? await adopt() : null;
            /* WAIT FOR A WRITE THAT IS STILL ON ITS WAY, and do it BEFORE working
             * out which point to fetch.
             *
             * Both halves matter. A save moves `position` and lowers the badge
             * when it lands, and both are read below to decide the target — so
             * without the wait a Retract pressed while a save is in flight would
             * aim at the point BEFORE the one just saved, and fetch bytes the
             * save has not written yet.
             *
             * The write machine cannot prevent it: SETTLED / CHANGING / WRITING
             * queue writes behind other writes, and a read is not a write. */
            await settled();
            const target = targetOf(step);
            if (target === null) return null;
            const mine = opened;

            /* THE POINT COMES BACK BY ITS NUMBER, under this tag.
             * `readState` answers null for a miss and for any
             * failure alike, deliberately (workspace.md § 5) — so "there is no
             * such point" and "the server could not be reached" arrive the same
             * way, and the only safe reading of null is "nothing to put back". */
            const saved = await handed.workspace.readState(handed.tag, target);
            if (saved == null) return null;
            // A structure opened while the point was being read -- or while
            // it is being put back -- is the more authoritative statement
            // (§ 11.2): the point is not put back over it.
            if (mine !== opened) return null;
            // Written by this module, so unwrapped by it. A file from a layout
            // this code does not know is not something to guess at.
            if (saved.v !== VERSION) return null;
            if (await handed.restoreState(saved.state,
                                          () => mine === opened) === false) {
                return null;
            }
            position = target;
            setBadge(false);
            /* AND THE DRAFT FOLLOWS THE MOVE. Retract changes both what is on
             * screen and where on the sequence you are standing; a draft left
             * describing the point before it would send the next reopened page
             * somewhere the user has already stepped away from. */
            request(position, false);
            return target;
        },

        undo() { return this.load(-1); },

        /* ── The bracket (§ 11.2) ───────────────────────────────────────── */
        //
        // "A bracketed change writes once, at the end, and what lands is the
        // settled state." Nested brackets are counted, so a caller that wraps
        // another's work does not release it early.
        beginChange() {
            depth += 1;
            if (state === SETTLED) state = CHANGING;
        },
        async endChange() {
            if (depth > 0) depth -= 1;
            if (depth > 0) return false;
            if (state !== CHANGING) return false;
            state = SETTLED;
            if (!held) return false;
            const next = held;
            held = null;
            // Released here, so this is where the wait a read performs has to be
            // able to see it — the same bookkeeping as `request`, for the same
            // reason (`settled`).
            inFlight = send(next.step, next.isSave);
            try { return await inFlight; }
            finally { inFlight = null; }
        },
    };
}
