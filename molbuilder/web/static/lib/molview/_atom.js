/* MolView — the pure facts about atoms: how one is numbered, and how a set of
 * them reads as a formula.
 *
 * Contract: docs/web/molview.md § 11.5 (one atom-numbering translation, in one
 *           place).
 * Owns:     the 0-based-in-code / 1-based-on-screen translation, and the Hill
 *           formula.
 * Called by: the model, the stores, the render engine and the UI — every level
 *           above reads it.
 *
 * NEVER:
 *   - let a bare `+1` or `-1` of its own be written anywhere else in the module
 *     (§ 11.5). This file is the single home; that is its entire reason to exist.
 *   - read anything back. It is the bottom of the import graph: no DOM, no store,
 *     no network, no drawing. Every layer above imports it and it imports none of
 *     them — which is why it is its own leaf rather than folded into the model.
 */
"use strict";


/* ══ Numbering ═══════════════════════════════════════════════════════════════
 *
 * § 11.5: atom numbers are 0-based in code and 1-based on screen, and "MolView
 * never writes a bare +1 of its own anywhere". Every surface that shows an
 * atom number comes through here — the measurement readout, the atom-list
 * column, the atom-number labels in the 3D window; the filter panel's typed
 * numbers go to the server as typed, their numbering stated (§ 9.5) —
 * which is why they cannot drift apart, and why the first atom reads as #1
 * everywhere even though the code sees 0.
 *
 * This is the browser end of a rule that spans the application: the server
 * translates only a number list sent with its numbering stated (`first`, the
 * filter panel's typed range, § 9.5) -- its messages otherwise name the
 * index, said as one -- and the number a user reads here is index + 1 of the structure this view holds: a
 * deck's own number for the atom where the deck lists the atoms as the view
 * does, not where a calculation sorted them (model/overview.md § 2.2b, F5).
 * Its single home is model/overview.md § 2; MolView defers to it rather than
 * restating it.
 */

/** The number a user reads, from the number the code holds. */
export function toDisplay(index) { return index + 1; }

/** The number the code holds, from the number a user typed. */
export function fromDisplay(number) { return number - 1; }


/* ══ The formula ═════════════════════════════════════════════════════════════
 *
 * § 4 makes this the module's second export, beside `mount`, because a caller
 * can want it with no viewer at all — a list of elements is enough.
 *
 * It lives here rather than in a file of its own because it has exactly this
 * file's shape: pure, dependency-free, and read by several layers above without
 * reading any of them back.
 */

/**
 * A list of element symbols as a Hill-ordered formula — `H2O`, `C6H12O6`.
 *
 * C and H first, then N, O, P, S in that order, then everything else
 * alphabetically. That is the common organic-chemistry layout, and it is what a
 * user reads in the info line; changing the order changes what they see.
 */
export function formula(elements) {
    if (!elements || !elements.length) return "—";
    const counts = {};
    for (const element of elements) {
        counts[element] = (counts[element] || 0) + 1;
    }
    const parts = [];
    const write = (e) => parts.push(counts[e] > 1 ? e + counts[e] : e);
    for (const e of ["C", "H", "N", "O", "P", "S"]) {
        if (counts[e]) { write(e); delete counts[e]; }
    }
    for (const e of Object.keys(counts).sort()) write(e);
    return parts.join("");
}
