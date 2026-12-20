/**
 * state-chip.js — the ONE state chip: a stage's or a run's state word, in
 * its tone.
 *
 * The words are the doors' (`jobset/runstatus.py`, `jobset/ready.py`;
 * `running-a-job.md` § 4.2, `job-system.md`, *The task*): every page that
 * shows where a stage or a run stands -- the Results ladder and Run panel,
 * the transport report, the bench summary, Task setup's Prep -- draws it
 * here, so a word reads the same everywhere.  Its look is `state-chip.css`.
 *
 * Exports (on window.molbuilder):
 *   stateChip(state)  → a <span> holding the word, toned
 *   stateTone(state)  → "ok" | "busy" | "warn" | "bad" | "idle"
 */
(function () {
    "use strict";

    var root = (typeof globalThis !== "undefined") ? globalThis
            : (typeof window !== "undefined") ? window : this;

    /* A word missing here still renders -- as itself, in the neutral tone
     * -- because inventing a severity for a state we do not know is worse
     * than showing the state. */
    var TONE = {
        finished:   "ok",
        running:    "busy",
        queued:     "busy",
        pending:    "busy",
        prepared:   "busy",
        launched:   "busy",
        described:  "idle",
        missing:    "bad",
        unknown:    "warn",
        unreadable: "bad",
        failed:     "bad",
        /* never started by its ended walk -- not a failure of its own
         * (`execution/runs-of-points.md` § 1.3). */
        "not run":  "warn",
        /* never chosen by its kind's pick -- the person's weights left it
         * off, nothing wrong (`execution/runs-of-points.md` § 1.2). */
        "left out": "idle",
    };

    function stateTone(state) {
        return TONE[state] || "idle";
    }

    function stateChip(state) {
        var s = root.document.createElement("span");
        s.className = "state-chip is-" + stateTone(state);
        s.textContent = String(state);
        return s;
    }

    root.molbuilder = root.molbuilder || {};
    root.molbuilder.stateChip = stateChip;
    root.molbuilder.stateTone = stateTone;
})();
