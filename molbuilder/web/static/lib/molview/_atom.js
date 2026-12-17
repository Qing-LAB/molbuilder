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
 * never writes a bare +1 of its own anywhere". Every surface that shows or
 * accepts an atom number comes through here — the measurement readout, the
 * atom-list column, the atom-number labels in the 3D window, the filter panel —
 * which is why they cannot drift apart, and why the first atom reads as #1
 * everywhere even though the code sees 0.
 *
 * This is the browser end of a rule that spans the application: the server
 * never translates -- its messages name the index, said as one -- and the
 * number a user reads here is index + 1 of the structure this view holds: a
 * deck's own number for the atom where the deck lists the atoms as the view
 * does, not where a calculation sorted them (model/overview.md § 2.2b, F5).
 * Its single home is model/overview.md § 2; MolView defers to it rather than
 * restating it.
 */

/** The number a user reads, from the number the code holds. */
export function toDisplay(index) { return index + 1; }

/** The number the code holds, from the number a user typed. */
export function fromDisplay(number) { return number - 1; }

/**
 * Shift every whole number and range bound in a by-index expression.
 *
 *     "1-4, 6, 10-11"  --shiftExpression(-1)-->  "0-3, 5, 9-10"
 *
 * § 9.5: "by atom number" is the one filter row that crosses the numbering
 * boundary, because an atom's index is not something it HAS — it is where it
 * sits. The user types 1-based, matching what is on screen; the rule sent is
 * 0-based; and the shift happens exactly once, here, at the point the row
 * becomes a rule. Every other row compares names to names and never touches a
 * number.
 *
 * Token order is preserved and whitespace is tolerated. A token that is not a
 * number or a range is passed through untouched — the server validates the rule,
 * and silently dropping what it does not recognise would hide a typo rather than
 * report it.
 */
export function shiftExpression(expression, delta) {
    if (typeof expression !== "string") return expression;
    /* DIGITS AS TYPED, ONE FORM: a full-width "１-３" (an East Asian input
     * method's) is read as "1-3" before the shift, so the one shift is never
     * skipped -- the server reads ASCII digits alone. */
    return expression.normalize("NFKC").split(",").map(function (token) {
        const t = token.trim();
        if (t === "") return t;
        const range = t.match(/^(\d+)\s*-\s*(\d+)$/);
        if (range) {
            return (parseInt(range[1], 10) + delta) + "-"
                 + (parseInt(range[2], 10) + delta);
        }
        if (/^\d+$/.test(t)) return String(parseInt(t, 10) + delta);
        return t;
    }).join(", ");
}

/**
 * A by-index expression as the user typed it (1-based), turned into the 0-based
 * one the server's rule expects.
 *
 * The named direction lives here rather than at the call site so that no caller
 * writes the shift itself — a caller passing a delta would be a caller that
 * knows which way it goes, and that knowledge is exactly what § 11.5 keeps in
 * one place.
 */
export function expressionToCode(expression) {
    // THROUGH `fromDisplay`, not through a delta written here. § 11.5 says this
    // file is the single home of the translation and that "MolView never writes
    // a bare +1 of its own anywhere". One number, one place, including inside
    // the file that owns it.
    return shiftExpression(expression, fromDisplay(0));
}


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
