/* Modify tab -- the Cell op-tab's periodicity editor.
 *
 * Contract: docs/model/structure-periodicity.md § 7; docs/web/molview.md § 9.3.
 * Owns:     the form. Editing a field only stages; one Apply sends the whole
 *           cell as the gate's `block` op (structure-periodicity.md § 4.1).
 * Called by: modify/selection-bootstrap.js, which mounts the viewer and hands it
 *           here. Nothing self-starts.
 *
 * WHERE THE VALUES COME FROM. Two reads, and the pair is the answer:
 *   getUnitCellInfo()  -- the cell AS IT WILL BE USED, defaults filled in, never null
 *   getUnitCell() / getUnitCellOrigin() / getAxisKind() / getVacuum()
 *                      -- what the structure ITSELF says, null where it says nothing
 * So "this value is a default" is "the raw read is null while the effective read
 * has one". The server works the cell out once and sends both halves; nothing here
 * decides which values are defaults, because a second opinion is a second resolver.
 *
 * AND THE BOX'S CHECK: getUnitCellInfo().outside, the server's findings that
 * atoms lie outside the cell, drawn while the structure states an origin --
 * typed in the origin boxes, or a run's, on either kind of box.
 *
 * (k-grid is NOT here: it is a reciprocal-space sampling knob on the config, not
 * geometry.)
 */
"use strict";

import { render as renderFindings } from "../lib/validation-findings.js";


export function init(viewer) {
    var root = window;

    /* WHICH REGIME THE BOX IS IN -- the fact that decides what every other
     * control on this panel does, made into a control of its own (user,
     * 2026-09-07).
     *
     * On the wire it is not a field -- `cell: null` IS the derived regime
     * (structure-periodicity.md § 6.1) -- so this is a reading of the
     * structure, never a fifth thing to keep in step with it. */
    var REGIMES = [
        ["derived", "Derived from the atoms"],
        ["explicit", "An explicit cell I set"],
    ];
    var REGIME_NOTES = {
        derived: "The structure's extent plus the vacuum below, on each side. "
               + "It follows the atoms as you edit them.",
        explicit: "The cell you set below is the box, exactly. Vacuum becomes "
               + "reference-only, and a periodic axis needs this regime.",
    };

    function $(id) { return document.getElementById(id); }
    // THE VIEWER THIS PAGE MOUNTED, handed in above. Not looked up: a viewer
    // belongs to whoever mounted it (molview.md § 5.6).
    function data() {
        return (viewer && viewer.ok) ? viewer.data : null;
    }
    function hasStructure() {
        var w = data();
        return !!(w && w.getStructure());
    }
    /* ONE ROUNDING, AT THE 6th DECIMAL (user, 2026-09-25: "let's make it a
     * fixed rule: rounding happens at 6th digit").  Every number this page
     * shows it can also re-send -- Apply reads the boxes back -- so the
     * rounding is part of what gets stored.  At the 6th decimal it is off by
     * at most 5e-7 Å, half the hand-off's own tolerance (1e-6 Å,
     * `cell.PLACED_TOL_ANG`), so a re-sent lattice, vacuum or origin cannot
     * carry an atom past a face.  Three decimals is
     * wrong when an atom bounds the structure: it put one 1.6e-5 Å past the
     * face on 2026-09-25 (model/structure-periodicity.md § 6.0). */
    function round(n) { return Math.round(Number(n) * 1e6) / 1e6; }
    function setIdle(el, val) {
        if (el && document.activeElement !== el) el.value = val;
    }
    /* One radio group, built rather than written into the template, so the
     * option list and the note that explains each option cannot drift apart. */
    function buildRegimeRadios() {
        var box = $("pv-regime-radios");
        if (!box || box.childNodes.length) return;
        REGIMES.forEach(function (pair) {
            var lbl = document.createElement("label");
            var inp = document.createElement("input");
            inp.type = "radio";
            inp.name = "pv-regime";
            inp.value = pair[0];
            inp.checked = (pair[0] === "derived");
            inp.addEventListener("change", renderRegime);
            lbl.appendChild(inp);
            lbl.appendChild(document.createTextNode(" " + pair[1]));
            box.appendChild(lbl);
        });
    }
    function regime() {
        var el = document.querySelector('input[name="pv-regime"]:checked');
        return el ? el.value : "derived";
    }
    function setRegime(value) {
        var el = document.querySelector(
            'input[name="pv-regime"][value="' + value + '"]');
        if (el) el.checked = true;
    }
    /* THE PANEL SHOWS THE FIELDS THE CHOSEN REGIME USES, and nothing else. */
    function renderRegime() {
        var explicit = regime() === "explicit";
        var derived = $("pv-derived-only");
        if (derived) derived.hidden = explicit;
        document.querySelectorAll("#optab-panel-cell .pv-explicit-only")
            .forEach(function (fs) { fs.hidden = !explicit; });
        var note = $("pv-regime-note");
        if (note) note.textContent = REGIME_NOTES[regime()] || "";
    }

    function tag(id, isDefault) {
        var el = $(id);
        if (el) el.textContent = isDefault ? "(default)" : "";
    }

    var cellInputs = [];   // nine <input>, row-major

    function buildCellGrid() {
        var grid = $("pv-cell-grid");
        if (!grid || grid.childNodes.length) return;
        cellInputs = [];
        for (var r = 0; r < 3; r++) {
            for (var c = 0; c < 3; c++) {
                var inp = document.createElement("input");
                inp.type = "number"; inp.step = "0.1";
                inp.className = "modify-cell-num";
                inp.setAttribute("aria-label", "cell " + r + "," + c);
                grid.appendChild(inp);
                cellInputs.push(inp);
            }
        }
    }
    /* ── Taking a value off the STRUCTURE instead of the keyboard (§ 7) ──
     *
     * Both gestures STAGE.  They write into the very inputs a user could have
     * typed, and Apply remains the only thing that commits -- so what is about
     * to be sent is on screen first, and there is no second commit path for
     * the gate to stand in front of.
     */

    //: The nine inputs as a matrix.  A blank box is 0, exactly as Apply reads it.
    function stagedCell() {
        var m = [];
        for (var r = 0; r < 3; r++) {
            var row = [];
            for (var c = 0; c < 3; c++) {
                var raw = Number(cellInputs[r * 3 + c].value);
                row.push(isFinite(raw) ? raw : 0);
            }
            m.push(row);
        }
        return m;
    }
    function setStagedRow(r, vec) {
        for (var c = 0; c < 3; c++) cellInputs[r * 3 + c].value = round(vec[c]);
    }
    function norm(v) {
        return Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    }
    function cross(u, v) {
        return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0]];
    }
    function dot(u, v) {
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    }
    function chosenAxis() {
        var sel = $("pv-cell-axis");
        var at = sel ? "abc".indexOf(sel.value) : -1;
        return at < 0 ? 0 : at;
    }

    /* THE PICKS COME FROM THE RULER, NOT THE SELECTION (molview.md § 11.6).
     *
     * An axis needs a FIRST and a SECOND -- reverse the pair and it negates --
     * and an origin needs exactly one atom.  Order and a count limit are what
     * the pick track promises; `selection` is a SET, for managing groups and
     * labels, where "these forty atoms" has no first and no second (user,
     * 2026-08-31: "having selection and this function overlapping seems
     * functionally wrong"). */
    function pickedInOrder() {
        var w = data();
        if (!w || !w.measurement) return [];
        return w.measurement.getState().picks;
    }

    //: Å.  A row with no direction has no length to scale: rescaling (0,0,0) is
    //  a division by zero dressed as an edit.
    var LENGTH_QUIET = 1e-9;

    function fillCellAxisOptions() {
        var sel = $("pv-cell-axis");
        if (!sel || sel.options.length) return;
        ["a", "b", "c"].forEach(function (name) {
            var o = document.createElement("option");
            o.value = name; o.textContent = name;
            sel.appendChild(o);
        });
    }
    // The chooser's option text carries each axis's CURRENT LENGTH, so all
    // three are readable from one control while the box below edits the chosen
    // one -- rather than a second row of three read-only numbers saying what
    // the box already says.
    function labelCellAxes() {
        var sel = $("pv-cell-axis");
        if (!sel || sel.options.length !== 3) return;
        var m = stagedCell();
        for (var r = 0; r < 3; r++) {
            sel.options[r].textContent = "abc"[r] + " — " + round(norm(m[r])) + " Å";
        }
    }
    function syncLengthBox() {
        var box = $("pv-cell-len");
        if (!box || document.activeElement === box) return;
        box.value = round(norm(stagedCell()[chosenAxis()]));
    }
    /* Both "Use picked…" buttons say what they need and why they cannot run,
     * because a disabled button with no reason is a dead end. */
    /* THE CELL PAGE TURNS THE RULER ON, AND SAYS SO (molview.md § 11.6).
     *
     * The gesture needs ordered picks and the ruler is where they come from,
     * so reaching for it against a ruler the person left off would fail
     * quietly -- and it could not be fixed from here either, because the pick
     * buttons stay disabled until two atoms are picked and no atom can be
     * picked with the ruler off.  So opening this page turns it on.
     *
     * IT SAYS SO, and that is not politeness.  A mode that switches itself on
     * silently is exactly what § 11.2b's lane exists to prevent; announcing it
     * is what makes the same act support rather than surprise (user,
     * 2026-08-31: "lock measurement toggle to be on with a message to user
     * saying so").  Leaving the page releases the lock and LEAVES THE RULER
     * ON -- turning it off again is the person's to do, not ours to undo
     * behind them. */
    /* The MODULE decides whether the ruler needed turning on; this page only
       says so, because only it knows which panel is asking and the notice is
       the app's own component (MolView reads no global, § 4). */
    function sayRulerIsOn(where) {
        var notify = (window.molbuilder || {}).notify;
        if (!notify || !notify.show) return;
        notify.show({ id: "ruler-on-" + where.toLowerCase().replace(/\s+/g, "-"),
            level: "info", message: "Measuring is on: the " + where
            + " picks atoms with the ruler, in the order you click them. "
            + "Turn it off when you are done here." });
    }

    function rulerIsOn() {
        var w = data();
        return !!(w && w.measurement && w.measurement.getState().active);
    }

    /* ONE RULE FOR BOTH GESTURES: read the picks in order and take what you
     * need from the front.  An axis is the first two, an origin is the first.
     *
     * There is no counting policy here and there should not be -- the track
     * belongs to MolView and this page just asks it what is picked, in order
     * (`molview.md` § 11.6). */
    function refreshPickButtons() {
        var n = pickedInOrder().length;
        var ruler = rulerIsOn();
        var axisBtn = $("pv-cell-from-selection");
        if (axisBtn) {
            axisBtn.disabled = n < 2;
            axisBtn.title = !ruler
                ? "Turn measuring on, then pick two atoms."
                : n < 2
                ? "Pick two atoms with the ruler."
                : "Set this axis to the vector from the first picked atom to "
                  + "the second. Pick them the other way round to flip it.";
        }
        var orgBtn = $("pv-org-from-selection");
        if (orgBtn) {
            orgBtn.disabled = n < 1;
            orgBtn.title = !ruler
                ? "Turn measuring on, then pick an atom."
                : n < 1
                ? "Pick an atom with the ruler."
                : "Put the box's low corner on the first atom you picked.";
        }
    }

    /* THE WHOLE STRUCTURE'S REACH ALONG THE CHOSEN AXIS -- a reference
     * number, applied by nothing (the user, 2026-12-05: "the span is only
     * displayed as a reference number ... the gap is only applied to the
     * axis itself").  The axis is lengthened by Add and set by Set, each the
     * number typed; this says how far the atoms reach, so a person can see
     * what the length must clear.  Nothing here judges what was meant --
     * `classify_seam` reports on what was set, on every build. */
    function spanAlong(axisRow) {
        var w = data();
        var frame = w ? w.getFrameAllAtoms(w.currentFrame()) : null;
        if (!frame || !frame.length) return null;
        var m = stagedCell();
        var row = m[axisRow];
        var len = norm(row);
        var across = cross(m[(axisRow + 1) % 3], m[(axisRow + 2) % 3]);
        var volume = dot(row, across);
        /* ALONG THE AXIS IN THE CELL'S OWN TERMS: how far apart the atoms are
           in steps of this lattice vector, the other two held -- the atoms'
           fractional span along it, times its length, the server's own
           measure of the room along a vector (`cell.resolve`,
           `model/structure-periodicity.md` § 6.0, *Fractional*).  That is what the periodic
           images are spaced by.  The shadow on the axis's direction is not:
           on a hexagonal cell, atoms spread along `a` stretch `b`'s (measured
           19.089 Å against |b| = 11.746 Å).  For an axis at right angles to
           the other two the two agree.  The fraction is
           ``pos · (other × other) / volume``, so ``u`` below is that dual
           vector scaled by the length.
           UNTIL THE CELL HAS VOLUME there are no fractions: the axis's own
           direction, and with no direction yet z FOR `c` ONLY -- the axis a
           slab is built along.  For `a` or `b` with no direction there is no
           honest answer, and none is shown. */
        var u;
        var size = len * norm(m[(axisRow + 1) % 3]) * norm(m[(axisRow + 2) % 3]);
        if (len > LENGTH_QUIET && Math.abs(volume) > 1e-9 * size) {
            u = [across[0] * len / volume, across[1] * len / volume,
                 across[2] * len / volume];
        } else if (len > LENGTH_QUIET) {
            u = [row[0] / len, row[1] / len, row[2] / len];
        } else if (axisRow === 2) {
            u = [0, 0, 1];
        } else {
            return null;
        }
        var lo = Infinity, hi = -Infinity;
        for (var i = 0; i < frame.length; i++) {
            var p = frame[i];
            var t = p[0] * u[0] + p[1] * u[1] + p[2] * u[2];
            if (t < lo) lo = t;
            if (t > hi) hi = t;
        }
        return (hi > lo || hi === lo) ? hi - lo : null;
    }

    /* HOW MUCH LENGTH DID THE PERSON ASK TO ADD -- one reader.  An empty
       box is UNANSWERED (NaN), not zero: `Number("")` is 0. */
    function askedAdd() {
        var box = $("pv-cell-add-len");
        var raw = box ? box.value : "";
        return (raw === "" || raw == null) ? NaN : Number(raw);
    }

    function renderSpan() {
        var r = chosenAxis();
        var name = "abc".charAt(r);
        var out = $("pv-cell-span");
        if (out) {
            var span = spanAlong(r);
            out.textContent = span == null ? "" : "The whole structure reaches "
                + round(span) + " \u00c5 along " + name + ".";
            out.hidden = span == null;
        }
        // ADD: the chosen axis lengthened by the number typed, its
        // direction kept -- said before it is pressed.
        var btn = $("pv-cell-add");
        var note = $("pv-cell-add-note");
        var have = norm(stagedCell()[r]);
        var add = askedAdd();
        var ready = have > LENGTH_QUIET && isFinite(add) && add > 0;
        if (btn) {
            btn.disabled = !ready;
            btn.title = have <= LENGTH_QUIET
                ? "Give " + name + " a direction first: two picked atoms, "
                  + "or type it."
                : !(isFinite(add) && add > 0)
                ? "Type the length to add."
                : name + " becomes " + round(have) + " + " + round(add)
                  + " = " + round(have + add) + " \u00c5.";
        }
        if (note) {
            note.hidden = !ready;
            if (ready) {
                note.textContent = name + " becomes " + round(have) + " + "
                    + round(add) + " = " + round(have + add) + " \u00c5, "
                    + "along its own direction.  For a boundary that "
                    + "continues the crystal, the axis is the whole "
                    + "structure's reach plus one layer spacing -- measure "
                    + "the spacing with the ruler.  The seam check reports "
                    + "on what you set.";
            }
        }
    }

    // Mirror the in-memory periodicity into the inputs (don't clobber a field the user is
    // editing) + tag each group "(default)" when it was never set -- the origin's
    // "(Automatic)", its own word.
    function refresh() {
        var panel = $("optab-panel-cell");
        if (!panel) return;
        var w = data();
        var has = hasStructure();
        var hint = $("pv-empty-hint");
        if (hint) hint.hidden = has;
        panel.querySelectorAll("fieldset").forEach(function (fs) { fs.disabled = !has; });
        /* THE TWO ACTIONS ARE NOT IN A FIELDSET -- one commit for the whole
         * panel sits outside every group -- so the sweep above does not reach
         * them, and they would otherwise stay live over an empty canvas,
         * offering to apply a box to no atoms. */
        ["pv-apply", "pv-revert"].forEach(function (id) {
            var b = $(id);
            if (b) b.disabled = !has;
        });
        if (!has || !w) {
            /* NO STRUCTURE, NO CELL: each axis reads the kind a structure
             * with no cell has (`structure-periodicity.md` § 1: all isolated),
             * not the list's first word. */
            ["pv-axis-a", "pv-axis-b", "pv-axis-c"].forEach(function (id) {
                var sel = $(id);
                if (sel) sel.value = "isolated";
            });
            drawBoxCheck(null, null);
            return;
        }

        /* TWO READS: what will be USED, and what the structure itself SAYS.
         *
         * The pair is what "(default)" means — the structure says nothing here, so
         * the value on screen was worked out for it. The server resolves the cell
         * once and sends both halves; this reads them and decides nothing. */
        var used = w.getUnitCellInfo();          // never null
        var rawCell   = w.getUnitCell();
        var rawOrigin = w.getUnitCellOrigin();
        var rawAxis   = w.getAxisKind();
        var rawVacuum = w.getVacuum();

        // An EXPLICIT cell is the source of truth: vacuum is inert (the box comes
        // back verbatim).  Read first so the groups below react.
        var explicitCell = rawCell !== null;
        var axes = used.axis_kind || [];

        /* BLANK MEANS THE DEFAULT, and the default is shown as the
         * PLACEHOLDER -- the same idiom the origin uses below, for the same
         * reason.  Vacuum has THREE states (§ 6.1): a number, zero, and never
         * chosen.  Filling the boxes with the EFFECTIVE value would collapse the
         * third into the first: pressing Apply after changing something
         * else would stamp the default into the structure as a value the user
         * had chosen. */
        var vac = used.vacuum || [0, 0, 0];
        ["pv-vac-a", "pv-vac-b", "pv-vac-c"].forEach(function (id, i) {
            var f = $(id);
            if (!f) return;
            f.placeholder = String(round(vac[i] || 0));
            setIdle(f, rawVacuum ? round(rawVacuum[i] || 0) : "");
        });
        // WHAT MARKS IT A DEFAULT: the structure states no vacuum of its own, so
        // `getVacuum()` answers null while `getUnitCellInfo()` still has a number
        // -- the raw-vs-effective pair this file's header describes.
        //
        // ONLY `null` IS UNSET.  [0,0,0] is a value somebody picked (§ 2).
        //
        // With an explicit cell it grows nothing, so the group says so instead of
        // silently doing nothing.
        tag("pv-vac-tag", explicitCell ? false : !rawVacuum);
        // Under an explicit cell the vacuum group is hidden (`renderRegime`):
        // the cell IS the box (structure-periodicity.md § 6.1a, matrix A), and
        // the way back to a derived box is the switch at the top of the panel.
        /* THE SWITCH IS SET FROM THE STRUCTURE, never the other way round.
         * `cell === null` IS the derived regime -- there is no stored flag to
         * read and none to keep in step (structure-periodicity.md § 6.1).
         *
         * Only while the panel is not being edited: `refresh` runs on every
         * store change, and moving the radio under someone who has just
         * chosen the other regime would undo the choice they are in the middle
         * of describing. */
        if (!document.activeElement
                || !document.activeElement.closest
                || !document.activeElement.closest("#optab-panel-cell")) {
            setRegime(explicitCell ? "explicit" : "derived");
        }
        renderRegime();

        ["pv-axis-a", "pv-axis-b", "pv-axis-c"].forEach(function (id, i) {
            var sel = $(id);
            if (sel && document.activeElement !== sel) sel.value = axes[i] || "isolated";
        });
        // Unset, or every axis isolated: a fresh molecule loads all-isolated, and
        // that is still the default configuration rather than a choice made.
        tag("pv-axis-tag", !rawAxis
            || rawAxis.every(function (k) { return k === "isolated"; }));

        if (cellInputs.length === 9) {
            var m = used.cell;
            for (var r = 0; r < 3; r++) {
                for (var col = 0; col < 3; col++) {
                    setIdle(cellInputs[r * 3 + col], m ? round(m[r][col]) : "");
                }
            }
            tag("pv-cell-tag", !explicitCell);
            labelCellAxes();
            syncLengthBox();
        }
        refreshPickButtons();
        renderSpan();

        // § 6.0: the box's origin -- the corner it is drawn from, the server's
        // `box_corner`.  Typing it assigns the origin (stored as the offset);
        // blank is Automatic, the atoms centred.  Typed only on a typed cell: a
        // box sized from the vacuum states one only as it came with its
        // coordinates, and the box's check below says so.
        {
            /* BLANK MEANS AUTOMATIC, and the corner the rule placed the box
             * at is shown as the PLACEHOLDER rather than as content.  Filling
             * the boxes with it would make "no origin set" and "this exact
             * origin set" look identical, and pressing Apply would turn the
             * automatic corner into an assigned one nobody had asked for.  The corner
             * the box is drawn from is still on screen; it is just not
             * pretending to be your input. */
            var ov = used.box_corner || [0, 0, 0];
            ["pv-org-a", "pv-org-b", "pv-org-c"].forEach(function (id, i) {
                var f = $(id);
                if (!f) return;
                f.placeholder = String(round(ov[i] || 0));
                /* An assigned origin at the page's one rounding, like every
                 * value Apply re-sends (`round` above). */
                setIdle(f, rawOrigin === null ? "" : String(round(rawOrigin[i] || 0)));
            });
            // THE ORIGIN SAYS WHICH IT IS, not "(default)": Automatic, the
            // word MolView's row and chip use on the same screen (the user,
            // 2026-12-10); a fixed one is said by the box's check below.
            var orgTag = $("pv-org-tag");
            if (orgTag) orgTag.textContent = rawOrigin === null ? "(Automatic)" : "";
        }
        drawBoxCheck(used, rawOrigin);
    }

    /* THE BOX'S CHECK, while the structure states an origin -- yours, or an
     * engine's, on either kind of box (structure-periodicity.md § 7; the
     * user, 2026-12-10: "after the correction/calibration, the user should
     * have a chance to visually validate and also checking of all atoms to
     * be within the cell boundary should be provided").  Every atom inside,
     * said; else the box's own findings naming them, as the server judged
     * this structure (`getUnitCellInfo().outside`, current with the
     * structure where a notice is one exchange's) -- drawn by the one
     * renderer, never worded here -- and *Centre the atoms*, the
     * calibration.  Under Automatic the rule centres the atoms: no line. */
    function drawBoxCheck(used, rawOrigin) {
        var line = $("pv-org-check");
        var inside = $("pv-org-inside");
        var notes = $("pv-org-outside-notes");
        if (!line || !inside || !notes) return;
        var outside = (used && rawOrigin !== null && used.outside) || [];
        renderFindings(outside, { panel: notes });
        inside.hidden = outside.length > 0;
        line.hidden = !used || rawOrigin === null;
    }

    function num(id, dflt, isInt) {
        var raw = $(id) ? Number($(id).value) : NaN;
        if (!isFinite(raw)) return dflt;
        return isInt ? Math.max(1, Math.round(raw)) : raw;
    }
    /* THREE OUTCOMES, and the middle one is why this exists (molview.md § 6.9):
     *
     *   the cell block  the edit happened
     *   a THROW         the server refused it, and the reason it threw IS the
     *                   server's own sentence -- "Give that row a real
     *                   length." -- which is what the user needs to read
     *   null            there was nothing to do; nothing to say either
     *
     * The notices are NOT in the answer: they are delivered inside the door and
     * MolView draws them (§ 6.8). Pushing them to the notification bar as well
     * would put one fact in two places.  The box's check is drawn from the
     * structure's own verdict, not from these notices
     * (`drawBoxCheck`). */
    function commitOp(op, payload) {
        var w = data();
        if (!w) return Promise.resolve();
        return Promise.resolve()
            .then(function () { return w.commitPeriodicityOp(op, payload); })
            .then(function () {
                /* AN EDIT THAT HAPPENED TAKES THE LAST REFUSAL DOWN: it
                 * described an edit the cell no longer is (notices stay until
                 * dismissed otherwise), as saving that recovers takes the
                 * save warning down. */
                var notify = (window.molbuilder || {}).notify;
                if (notify && notify.clear) notify.clear("periodicity-error");
                refresh();
            })
            .catch(function (err) {
                var notify = (window.molbuilder || {}).notify;
                var said = (err && err.message) || "the cell edit did not happen";
                if (notify && notify.show) {
                    notify.show({ id: "periodicity-error", level: "error",
                                  message: said });
                }
                refresh();
            });
    }
    /* ── APPLY: the whole cell, once (§ 6.2) ─────────────────────────────
     *
     * "The cell is one fact that travels together -- the vectors, the anchor,
     * how each axis is treated, how much vacuum an isolated axis gets -- which
     * is why there is one door and nothing writes a part of it on its own."
     *
     * THE REGIME DECIDES WHAT IS SENT, and it is the thing the user chose:
     *   derived  -- no cell, no origin; the vacuum is authoritative.
     *   explicit -- the nine numbers, and the corner if one was typed.
     * Vacuum travels either way because it is part of the block; under an
     * explicit cell the server keeps it as the reference-only value it is.
     *
     * NO CONFIRM DIALOG: choosing "derived" IS asking for the derived box,
     * and a cell edit records a timeline point like every other edit
     * (§ 11.2), so Retract brings the old box back.
     */
    function applyCell() {
        var explicit = regime() === "explicit";
        var kinds = ["pv-axis-a", "pv-axis-b", "pv-axis-c"].map(function (id) {
            return $(id) ? $(id).value : "isolated";
        });
        /* ALL THREE BLANK IS "no vacuum chosen", which the block sends as
         * null -- the state § 6.1 gives a default FOR.  A partly-typed one is
         * read as numbers with the untyped sides at 0, because a person who
         * typed one number did choose something. */
        var vacBoxes = ["pv-vac-a", "pv-vac-b", "pv-vac-c"].map(function (id) {
            var el = $(id);
            return el ? String(el.value).trim() : "";
        });
        var payload = {
            axis_kind: kinds,
            vacuum: vacBoxes.every(function (v) { return v === ""; })
                ? null
                : [num("pv-vac-a", 0), num("pv-vac-b", 0), num("pv-vac-c", 0)],
            cell: explicit ? stagedCell() : null,
            box_corner: null,
        };
        if (explicit) {
            /* AN EMPTY BOX IS "AUTOMATIC", not zero.  All three have to be
             * typed for the origin to be a statement -- a half-typed corner is
             * not a corner, and reading the blanks as 0 would move the box to a
             * place nobody chose. */
            var typed = ["pv-org-a", "pv-org-b", "pv-org-c"].map(function (id) {
                var el = $(id);
                return el && String(el.value).trim() !== "" ? Number(el.value) : null;
            });
            var given = typed.filter(function (v) { return v !== null; });
            if (given.length === 3 && given.every(isFinite)) {
                payload.box_corner = typed;
            } else if (given.length) {
                /* A HALF-TYPED OR MISTYPED CORNER IS REFUSED, here, before
                 * anything is sent: read as Automatic it would clear an origin
                 * the person is in the middle of stating. */
                var notify = (window.molbuilder || {}).notify;
                if (notify && notify.show) {
                    notify.show({ id: "periodicity-error", level: "error",
                                  message: "Type all three origin numbers, or "
                                         + "leave all three blank for Automatic." });
                }
                return Promise.resolve();
            }
        }
        return commitOp("block", payload);
    }

    // Blank the three origin boxes -- "Automatic" said as a gesture, since
    // the way to say it is to type nothing and there is otherwise no way to
    // get BACK to nothing once something is typed.
    function blankOrigin() {
        ["pv-org-a", "pv-org-b", "pv-org-c"].forEach(function (id) {
            var el = $(id);
            if (el) el.value = "";
        });
    }

    function wire() {
        /* ONE COMMIT AND ONE DISCARD.  `applyCell` sends the whole block;
         * Revert makes no request
         * at all -- it redraws every field from the structure, which throws
         * away what has been typed and not sent.  Undoing an APPLIED cell is
         * Retract's: a cell edit records a timeline point (§ 11.2). */
        var apply = $("pv-apply");
        if (apply) apply.addEventListener("click", applyCell);
        var revert = $("pv-revert");
        if (revert) revert.addEventListener("click", function () {
            // Take the focus off the panel first: `refresh` deliberately
            // leaves the field being typed in alone, and Revert's whole job is
            // to overwrite exactly that one.
            if (document.activeElement && document.activeElement.blur) {
                document.activeElement.blur();
            }
            refresh();
        });
        var orgAuto = $("pv-org-auto");
        if (orgAuto) orgAuto.addEventListener("click", blankOrigin);
        // CENTRE THE ATOMS: Automatic, then the panel's one commit -- the
        // gesture the finding beside it names, in one click (§ 7).
        var orgCentre = $("pv-org-centre");
        if (orgCentre) orgCentre.addEventListener("click", function () {
            blankOrigin();
            return applyCell();
        });
        // Editing any of the nine restates the lengths and the span, so they
        // track what is staged rather than what was last committed.
        cellInputs.forEach(function (inp) {
            inp.addEventListener("input", function () {
                labelCellAxes(); syncLengthBox();
                renderSpan();   /* the span is measured ALONG this row */
            });
        });
        var axisPick = $("pv-cell-axis");
        if (axisPick) axisPick.addEventListener("change", syncLengthBox);

        var fromSel = $("pv-cell-from-selection");
        if (fromSel) fromSel.addEventListener("click", function () {
            var pos = (function () {
                var all = data().measurement.positions();
                return (all && all.length >= 2) ? all.slice(0, 2) : null;
            })();
            if (!pos) return;
            setStagedRow(chosenAxis(), [pos[1][0] - pos[0][0],
                                        pos[1][1] - pos[0][1],
                                        pos[1][2] - pos[0][2]]);
            labelCellAxes(); syncLengthBox();
            renderSpan();       /* the direction moved, so the span did too */
        });

        var addBox = $("pv-cell-add-len");
        if (addBox) addBox.addEventListener("input", renderSpan);
        var axisPickForSpan = $("pv-cell-axis");
        if (axisPickForSpan) axisPickForSpan.addEventListener("change", renderSpan);
        var addBtn = $("pv-cell-add");
        if (addBtn) addBtn.addEventListener("click", function () {
            var add = askedAdd();
            var r = chosenAxis();
            var row = stagedCell()[r];
            var have = norm(row);
            // A row with no direction has none to lengthen along.
            if (!(isFinite(add) && add > 0) || have < LENGTH_QUIET) return;
            var k = (have + add) / have;
            setStagedRow(r, [row[0] * k, row[1] * k, row[2] * k]);
            labelCellAxes(); syncLengthBox(); renderSpan();
        });

        var setLen = $("pv-cell-set-len");
        if (setLen) setLen.addEventListener("click", function () {
            var want = Number($("pv-cell-len") ? $("pv-cell-len").value : NaN);
            if (!isFinite(want) || want <= 0) return;
            var r = chosenAxis();
            var row = stagedCell()[r];
            var have = norm(row);
            // A row with no direction has no length to scale: rescaling (0,0,0)
            // is a division by zero dressed as an edit.  Give it a direction
            // first -- two atoms, or the keyboard.
            if (have < LENGTH_QUIET) return;
            var k = want / have;
            setStagedRow(r, [row[0] * k, row[1] * k, row[2] * k]);
            labelCellAxes(); renderSpan();
        });

        var orgFromSel = $("pv-org-from-selection");
        if (orgFromSel) orgFromSel.addEventListener("click", function () {
            var all = data().measurement.positions();
            if (!all || !all.length) return;
            var pos = [all[0]];          // the origin is the FIRST atom picked
            /* Written DIRECTLY, not through `setIdle`: a
             * button-driven write should not consult `document.activeElement`
             * at all — the user asked for exactly this value — and
             * `setStagedRow` above already writes directly, so going the other
             * way would make the two gestures differ for no reason. */
            // THE ATOM'S OWN POSITION at the page's one rounding (`round`
            // above): an origin set on the atom that bounds the structure puts
            // it on the face to within half the deck's tolerance.
            ["a", "b", "c"].forEach(function (ax, i) {
                var box = $("pv-org-" + ax);
                if (box) box.value = String(round(pos[0][i]));
            });
        });

        /* The nine inputs have NO commit of their own.  They are
         * read by `applyCell` through `stagedCell()` -- the same reader the
         * length box already uses -- so what the box describes and what
         * Apply sends cannot differ. */
    }

    function start() {
        if (!$("optab-panel-cell")) return;
        buildCellGrid();
        buildRegimeRadios();
        fillCellAxisOptions();
        wire();
        refresh();
        // Refresh on ANY workspace change (load, modify op, or another periodicity edit):
        // the model's subscribe fires on every data change.
        var w = data();
        if (w && typeof w.subscribe === "function") w.subscribe(refresh);
        /* And the RULER, which `subscribe` above does not carry: it announces
         * data changes, and picking two atoms changes no data.  The two
         * buttons say how many atoms are picked, so without this they said it
         * once and then went stale. */
        if (w && w.measurement && typeof w.measurement.subscribe === "function") {
            w.measurement.subscribe(refreshPickButtons);
        }

        /* Opening this page is what "reaching for the gesture" IS -- there is
         * no earlier moment, because every pick control here is disabled until
         * atoms are picked and none can be picked with the ruler off.  Wired
         * to the tab button rather than a panel-visibility watcher, because
         * the button press is the intent and the panel is only its effect. */
        var cellTab = $("optab-btn-cell");
        if (cellTab) cellTab.addEventListener("click", function () {
            var w = data();
            if (w && w.measurement && w.measurement.requestPicking()) {
                sayRulerIsOn("Cell page");
            }
        });
        /* NOT ON STARTUP: running here when the panel happened to be visible
         * would turn measuring on, and announce it, before the person had
         * touched anything.  Opening the tab is the act; module load is not. */
    }

    start();
}
