/* MolView — every control MolView itself draws.
 *
 * Contract: docs/web/molview.md § 8.5 (the controls, and what each one reads),
 *           § 1.1, § 9.5, § 11.4, § 11.6, § 6.4.
 * Owns:     the frame bar; the View menu; the Export menu; the selection panel
 *           and click-to-select; the measurement readout; the corner badge;
 *           the cell-origin chip.
 * Called by: mount.js, which assembles them. Each control is a CALLER OF THE
 *           MODEL — the same doors a tab would use, with the same rules and the
 *           same read-only gate (§ 9.4) in front of them.
 *
 * NEVER:
 *   - talk to the 3D window directly (§ 7.3). Click-to-select arrives as data
 *     from below; everything a control does goes back out through the model.
 *   - hold truth of its own. A control that remembers the displayed frame, the
 *     count, or what is selected has given that fact a second home (§ 5.2).
 *   - hand a finished appearance downward (§ 9.2). A control asks for a change
 *     in the DATA or a SWITCH; what that looks like is worked out below it.
 *   - reach past the model to a store it was not given (§ 7 level 4).
 */
"use strict";

/* The shared findings renderer (`science/validation.md` § 4.1 R2) -- a named
 * import, so the dependency is DECLARED and satisfied by the module loader
 * rather than taken off a global.  § 4's rule is "nothing it needs comes from
 * a global", and mounting must publish nothing; an import breaks neither. */
import { dialogActions, dialogField, dialogTitle, newDialog, openDialog,
         settleDialog } from "../dialog.js";
import { render as renderFindings, outcome, withoutConditions }
    from "../validation-findings.js";
import { fromDisplay, toDisplay } from "./_atom.js";
import { clone, offeredLabels, RECORD_HISTORY, historyCleared,
         recordHistoryOf } from "./model-jobs.js";
import { FILTER_ROWS } from "./stores.js";


/**
 * Draw and wire every control, and return one teardown for all of them.
 *
 * @param card    the elements mount.js built (§ 8.1)
 * @param model   the data API — what almost everything here reads and writes
 * @param handle  the viewer, for PLAYBACK only (§ 8.5, § 9.2)
 * @param files   the door bytes leave through (§ 6.7, § 8). MolView never
 *                reaches a file itself.
 */
/* THE CLASS EACH PREDEFINED NAME WEARS. Written out rather than composed, so
 * the class an element gets is a string that appears in this file — which is
 * what lets "every class the module writes is one the stylesheet defines" be
 * checked at all. The stylesheet owns what each one looks like; the one list
 * in model-jobs.js (`offeredLabels`) owns which name wears which. */
const TONE_CLASS = {
    1:      "molviewer-label-predefined--1",
    2:      "molviewer-label-predefined--2",
    3:      "molviewer-label-predefined--3",
    4:      "molviewer-label-predefined--4",
    5:      "molviewer-label-predefined--5",
    // The two that mean something: each held label holds atoms in a run --
    // `frozen_atoms` in every calculation, `frozen_for_spectrum` in a
    // vibration alone -- and each looks it, apart from the other.
    warn:   "molviewer-label-frozen",
    "warn-spectrum": "molviewer-label-frozen-spectrum",
};

/**
 * Draw and wire every control, and return one teardown for all of them.
 *
 * The names MolView offers before anyone has used them are the labels a
 * calculation kind reads and the held labels, served with the structure, and
 * MolView's own `interface` (`offeredLabels`, model-jobs.js). They are
 * conveniences — spellings, so a user does not retype `L-electrode` as
 * `L-Electrode` — and MolView reads meaning into none of them. The exceptions
 * are the held labels, which a calculation acts on, and they look different
 * for that reason -- each its own.
 */
/* The playback-speed bounds the contract fixes (§ 1.1): milliseconds per frame,
 * 20 to 3000, defaulting to 150.
 *
 * EXPORTED, and the direction of that import is deliberate. These are § 1.1's
 * numbers for a CONTROL, so they belong in the file that builds § 1.1's
 * controls; mount.js imports them so the handle enforces exactly the range the
 * box offers. One definition, checked at both ends — rather than the box
 * offering 20–3000 while playback quietly allowed something else. */
export const SPEED_MIN_MS = 20;
export const SPEED_MAX_MS = 3000;
export const SPEED_DEFAULT_MS = 150;


export function mountControls(card, model, handle, files) {
    const doc = card.root.ownerDocument;
    const off = [];

    const rail = mountRail(doc, card, model, handle);
    off.push(rail.dispose);

    const frameBar = mountFrameBar(doc, card, model, handle);
    off.push(frameBar.dispose);

    const menus = mountMenus(doc, card, model, handle, files);
    off.push(menus.dispose);

    // THE BADGE BEFORE THE READOUT, in this order: the sheet stands the
    // readout above the badge's row by the sibling that precedes it
    // (`molview.css`, `.molviewer-overlay--timeline ~ .molviewer-overlay--measure`).
    const badge = mountBadge(doc, card, model);
    off.push(badge.dispose);

    const readout = mountReadout(doc, card, model);
    off.push(readout.dispose);

    const panel = mountPanel(doc, card, model);
    off.push(panel.dispose);

    return {
        dispose() {
            for (const fn of off.reverse()) { try { fn(); } catch (_) {} }
        },
    };
}


/* THE CELL ORIGIN'S TWO STATES, IN WORDS (§ 10.3; the user, 2026-12-10: "is
 * fixed, structure center may not align with cell center", "is automatic,
 * the structure center is aligned with the cell center").  Said by the chip
 * over the window and by the Cell page's Origin row alike; which one holds is
 * whether the structure states an offset (`getUnitCellOrigin()`), never
 * worked out here. */
const ORIGIN_SAID = {
    automatic: { name: "Automatic",
                 meaning: "the structure's centre is aligned with the cell's "
                        + "centre" },
    fixed:     { name: "fixed",
                 meaning: "the structure's centre may not align with the "
                        + "cell's centre" },
};
function originSaid(model) {
    return model.getUnitCellOrigin() === null
        ? ORIGIN_SAID.automatic : ORIGIN_SAID.fixed;
}


/* ══ The rail of switches (§ 1.1) ════════════════════════════════════════════
 *
 * "Six icon buttons sit down the left edge, always outside the canvas, never on
 * top of the molecule." Those are the toolbar switches, and the last clause is
 * the design rather than a detail: they are what a user reaches for WHILE
 * looking at the molecule, so they may not cover it. The card pays for the
 * column in its own arithmetic (`--molviewer-size-rail-width`) instead of taking it out of the
 * drawing.
 *
 * Five switches and one action, in one list because they are one surface. Each
 * reads its lit state FROM THE STORE and never from what it last did (§ 5.2) —
 * `aria-pressed` is what the stylesheet draws it from, so a switch flipped
 * anywhere else lights the right button here with nothing to keep in step.
 *
 * The glyphs, the order and the wording are § 1.1's own.
 */
const RAIL = [
    { glyph: "⟲", name: "Reset view",
      title: "Re-fit the camera on the structure." },
    { glyph: "✚", name: "Show axes",          flag: "showAxis",
      title: "Show / hide axes" },
    { glyph: "#", name: "Show atom labels",   flag: "showIndex",
      title: "Show / hide atom labels" },
    { glyph: "➤", name: "Show force vectors", flag: "showForces",
      title: "Show / hide force vectors" },
    { glyph: "▦", name: "Show unit cell",     flag: "showCell",
      title: "Show / hide unit cell" },
    { glyph: "◉", name: "Show selected only", flag: "isolate",
      title: "Hide unselected atoms so the current selection stands out." },
    /* THE ONE SWITCH THAT IS NOT THE SELECTION'S (§ 11.6).  It says WHERE its
     * state lives rather than being a special case in the loop below, so the
     * next switch from a third store costs a line here and nothing there. */
    { glyph: "∡", name: "Measure", flag: "active", store: "measurement",
      // ...and how it is written, because `setSwitch(name, value)` and
      // `setActive(value)` do not share an arity.  Stated in the table rather
      // than sniffed for with `typeof`: a type check here would silently pick
      // the wrong door the day `selection` grows a method of the same name.
      write: (store, on) => store.setActive(on),
      title: "Pick up to three atoms to measure — a position, a distance, "
           + "an angle. Picking does not change the selection." },
];

function mountRail(doc, card, model, handle) {
    const rail = card.rail;
    /* Each lit button beside the store it reads from, so the redraw below can
     * ask the right one.  A switch has ONE home (§ 5.2); which home is the
     * spec's to say. */
    const lit = [];
    const storeOf = (spec) => model[spec.store || "selection"];

    for (const spec of RAIL) {
        const button = doc.createElement("button");
        button.type = "button";
        button.className = "molviewer-rail-button";
        button.textContent = spec.glyph;
        button.title = spec.title;
        // The glyph is decoration; the name is what the button IS, and it is
        // the only thing a screen reader has to go on.
        button.setAttribute("aria-label", spec.name);

        if (spec.flag) {
            button.setAttribute("aria-pressed", "false");
            button.addEventListener("click", () => {
                // Read the switch back from its one home rather than tracking
                // it here — a button that remembered its own state would be the
                // second answer that goes stale the moment anything else set it.
                const store = storeOf(spec);
                const on = store.getState()[spec.flag];
                const write = spec.write
                    || ((s, next) => s.setSwitch(spec.flag, next));
                write(store, !on);
            });
            lit.push({ spec: spec, button: button });
        } else {
            // Reset is an action on the WINDOW, not a switch: there is no state
            // to light, which is why it carries no pressed attribute (§ 9.6 —
            // the camera is not held anywhere above the drawing).
            button.addEventListener("click", () => handle.resetView());
        }
        rail.appendChild(button);
    }

    /* One redraw, subscribed to every store the rail reads.  Each button is
     * re-read from ITS OWN store rather than from the snapshot that happened to
     * fire — a change in one store must not paint the other's buttons from a
     * state object that does not describe them. */
    const paint = () => {
        for (const entry of lit) {
            const on = !!storeOf(entry.spec).getState()[entry.spec.flag];
            entry.button.setAttribute("aria-pressed", on ? "true" : "false");
        }
    };
    const offs = [];
    for (const name of new Set(RAIL.filter((r) => r.flag)
                                  .map((r) => r.store || "selection"))) {
        offs.push(model[name].subscribe(paint));
    }

    return {
        dispose() {
            for (const off of offs) { try { off(); } catch (_) {} }
            try { rail.textContent = ""; } catch (_) {}
        },
    };
}


/* ══ The frame bar (§ 8.5, § 6.4) ════════════════════════════════════════════
 *
 * ONE CONTROL WITH TWO OWNERS, and it reads each from where the fact lives: the
 * frame and the count from the MODEL (§ 6.4), play, pause and loop from the
 * HANDLE (§ 9.2). A bar that took the frame from the handle would be reading a
 * mirror — and § 9.2 retires exactly those forwarded reads.
 *
 * It appears once there is more than one frame (§ 8), and it holds nothing: the
 * slider's position is read from the model on every change, never remembered.
 */
function mountFrameBar(doc, card, model, handle) {
    const bar = card.frameBar;
    const el = (tag, className) => {
        const node = doc.createElement(tag);
        if (className) node.className = className;
        return node;
    };

    const prev = el("button", "molviewer-frames-step");
    prev.type = "button"; prev.textContent = "‹";
    prev.setAttribute("aria-label", "Previous frame");

    const playBtn = el("button", "molviewer-frames-play");
    playBtn.type = "button"; playBtn.textContent = "▶";
    playBtn.setAttribute("aria-label", "Play");

    const next = el("button", "molviewer-frames-step");
    next.type = "button"; next.textContent = "›";
    next.setAttribute("aria-label", "Next frame");

    const transport = el("div", "molviewer-frames-transport");
    transport.appendChild(prev);
    transport.appendChild(playBtn);
    transport.appendChild(next);

    const slider = el("input", "molviewer-frames-slider");
    slider.type = "range";
    slider.min = "0";
    slider.step = "1";
    slider.setAttribute("aria-label", "Frame");

    const counter = el("span", "molviewer-frames-counter");

    const loopWrap = el("label", "molviewer-frames-loop");
    const loopBox = doc.createElement("input");
    loopBox.type = "checkbox";
    loopBox.checked = handle.getLoop();
    loopWrap.appendChild(loopBox);
    loopWrap.appendChild(doc.createTextNode(" loop"));

    /* HOW FAST THE MOVIE PLAYS (§ 1.1, § 8.5): milliseconds per frame, which is
     * the question a user has of a relaxation — "how long do I get to look at
     * each step?" — and also, exactly, what the timer is given. The box shows
     * the range (§ 1.1: 20–3000); the handle enforces it. */
    const speedWrap = el("label", "molviewer-frames-speed");
    speedWrap.title = "Playback speed (ms per frame)";
    // THE CLASS MATTERS: molview.css styles `.molviewer-frames-speed-input` (its width, and
    // the spinner-arrow removal). Built without it, the control appears and is
    // simply unstyled.
    const speedBox = el("input", "molviewer-frames-speed-input");
    speedBox.type = "number";
    speedBox.min = String(SPEED_MIN_MS);
    speedBox.max = String(SPEED_MAX_MS);
    speedBox.step = "20";
    // Opens on what playback is set to, not on a number written here.
    speedBox.value = String(handle.getSpeed());
    speedBox.setAttribute("aria-label", "Playback speed, milliseconds per frame");
    speedWrap.appendChild(speedBox);
    speedWrap.appendChild(doc.createTextNode(" ms"));

    bar.appendChild(transport);
    bar.appendChild(slider);
    bar.appendChild(counter);
    bar.appendChild(loopWrap);
    bar.appendChild(speedWrap);

    // Every move goes through the model's one write, whatever pressed it — so
    // the slider, the arrows and playback are indistinguishable downstream.
    const step = (delta) => {
        if (handle.isPlaying()) handle.pause();
        model.setCurrentFrame(model.currentFrame() + delta);
    };

    prev.addEventListener("click", () => step(-1));
    next.addEventListener("click", () => step(+1));
    slider.addEventListener("input", (e) => {
        model.setCurrentFrame(Number(e.target.value) || 0);
    });
    playBtn.addEventListener("click", () => {
        if (handle.isPlaying()) handle.pause();
        else handle.play();
    });
    loopBox.addEventListener("change", (e) => handle.setLoop(!!e.target.checked));
    /* THE BOX DOES NOT HOLD THE SPEED — it sets it and then shows what was
     * taken. The handle owns it (§ 9.2, like loop), clamps it to § 1.1's range,
     * and restarts a running timer itself, so "changing the speed while it plays
     * takes effect now" is playback's rule rather than a sequence this control
     * has to remember to perform.
     *
     * Reading straight back is what makes the clamp honest: type 5000 and the
     * box settles to 3000, because that is what playback is actually doing. */
    speedBox.addEventListener("change", () => {
        handle.setSpeed(parseInt(speedBox.value, 10));
        speedBox.value = String(handle.getSpeed());
    });

    /* Read everything back from where it lives. Nothing here is cached: the bar
     * is a view of the model, and a remembered count is how a slider comes to
     * offer a frame that nothing can draw (§ 6.4). */
    function reflect() {
        const count = model.frameCount();
        // The bar is the one piece not decided at mount: it appears once a
        // structure with more than one frame is loaded (§ 8).
        bar.hidden = count < 2;
        if (count < 2) return;
        const at = model.currentFrame();
        slider.max = String(count - 1);
        slider.value = String(at);
        // 1-based on screen, through the one translation (§ 11.5).
        counter.textContent = toDisplay(at) + " / " + count;
        const playing = handle.isPlaying();
        playBtn.textContent = playing ? "⏸" : "▶";
        playBtn.setAttribute("aria-label", playing ? "Pause" : "Play");
        // Loop lives on the handle, so it is read back like everything else
        // here: "nothing here is cached" is true of the whole bar.
        loopBox.checked = handle.getLoop();
    }

    const offFrame = model.onFrameChange(reflect);
    const offData = model.subscribe(reflect);
    // Playback starting and stopping -- by this button, by a host, or by the
    // last frame with loop off, which moves no frame -- is heard from the
    // handle, where playback lives (§ 8.5).
    const offPlay = handle.onPlaybackChange(reflect);
    reflect();

    return {
        dispose() {
            offFrame(); offData(); offPlay();
            try { bar.textContent = ""; bar.hidden = true; } catch (_) {}
        },
    };
}


/* ══ The View and Export menus (§ 8.5, § 11.4) ═══════════════════════════════
 *
 * MolView's own menu surface, over the window's corner. `<details>`/`<summary>`
 * gives open, close and keyboard access for free; mutual exclusion and PLACING
 * THE POPOVER are what have to be wired.
 */

/* Where an open popover sits: how far under its trigger it hangs, and how close
 * to the window's edge it may come. BOTH LIVE IN THE STYLESHEET — `--molviewer-menu-gap`
 * and `--molviewer-menu-margin` — with every other distance the module uses, and this
 * asks for them rather than restating them. It is the same rule mount.js follows
 * for the sizing floor and the sealed layer follows for the scene constants: a
 * number a rule AND a script both need has one home, and it is the stylesheet.
 *
 * The pair below is the last resort for a page with no stylesheet at all (a node
 * test), not a second opinion about the design. */
const MENU_PLACEMENT = { gap: 4, margin: 8 };

function placementFor(el) {
    const view = el && el.ownerDocument && el.ownerDocument.defaultView;
    if (!view || typeof view.getComputedStyle !== "function") return MENU_PLACEMENT;
    const style = view.getComputedStyle(el);
    const read = (name, fallback) => {
        const px = parseFloat(style.getPropertyValue(name));
        return Number.isFinite(px) ? px : fallback;
    };
    return {
        gap:    read("--molviewer-menu-gap",    MENU_PLACEMENT.gap),
        margin: read("--molviewer-menu-margin", MENU_PLACEMENT.margin),
    };
}

/* THE CARD'S OWN DARK — its surface token, `--molviewer-color-surface`, as
 * the stylesheet resolves it on the card, so a themed card and the View
 * menu's Dark swatch are one colour. The literal is the last resort for a page
 * with no stylesheet at all (a node test), as `MENU_PLACEMENT`'s are. */
const CARD_SURFACE = { name: "--molviewer-color-surface", fallback: "#1d2128" };

function cardSurface(el) {
    const view = el && el.ownerDocument && el.ownerDocument.defaultView;
    if (!view || typeof view.getComputedStyle !== "function") {
        return CARD_SURFACE.fallback;
    }
    return view.getComputedStyle(el).getPropertyValue(CARD_SURFACE.name).trim()
        || CARD_SURFACE.fallback;
}

function mountMenus(doc, card, model, handle, files) {
    const bar = doc.createElement("div");
    bar.className = "molviewer-menu-bar";
    bar.setAttribute("role", "toolbar");
    bar.setAttribute("aria-label", "Viewer controls");

    const view = buildViewMenu(doc, card, model);
    const exportMenu = buildExportMenu(doc, card, model, handle, files);
    bar.appendChild(view.root);
    bar.appendChild(exportMenu.root);
    // The playback bar is the third thing in this row (§ 8.5). The scaffold owns
    // the element; this is the only place that knows where the row is.
    if (card.frameBar) bar.appendChild(card.frameBar);
    /* THE CELL'S ORIGIN, SAID (§ 10.3): an overlay hung under this row, at
     * the window's right -- it takes no room in the row, so a narrow window
     * wraps nothing for it, and it follows the row down when the frame bar
     * wraps (the user, 2026-12-10: "can we have the "cell origin" notion put
     * as a overlay in the view window?").  Shown with the cell -- the switch
     * on, a structure loaded, whose box the server always resolves -- in
     * every viewer, read-only ones too: a calculation tab shows the input a
     * run will take (the user, 2026-12-10: "Every viewer"). */
    const originChip = doc.createElement("div");
    originChip.className = "molviewer-overlay molviewer-overlay--under-chrome "
                         + "molviewer-origin-chip";
    originChip.hidden = true;
    bar.appendChild(originChip);
    const drawOriginChip = () => {
        const said = originSaid(model);
        // LOADED is the frame count -- not `getStructure()`, which copies
        // the whole structure on every selection click.
        originChip.hidden = !(model.selection.getState().showCell
                              && model.frameCount() > 0);
        // A FIXED ORIGIN TAKES THE ACCENT EDGE, the overlays' own `info`
        // tint: the words carry the state, the edge tells it at a glance.
        originChip.classList.toggle("molviewer-overlay--info",
                                    said === ORIGIN_SAID.fixed);
        originChip.textContent = "Cell origin: " + said.name;
    };
    const chipOffs = [model.subscribe(drawOriginChip),
                      model.selection.subscribe(drawOriginChip)];
    drawOriginChip();

    /* ── Placing an open popover ───────────────────────────────────────────
     *
     * The stylesheet gives the menu body `position: fixed` and parks it at
     * -9999px until something measures where it goes. That is not decoration:
     * these menus sit OVER the 3D window, and the window clips its own contents
     * (`overflow: hidden`, so the drawing stays inside the card's rounded
     * corners) — an absolutely positioned popover is cut off at the canvas edge,
     * usually to nothing. Fixed escapes every clipping ancestor, and the price
     * of escaping them is that it has no anchor left: the coordinates have to be
     * measured against the trigger.
     *
     * Ship the stylesheet without this and the menu WORKS and shows nothing: it
     * opens, the trigger takes its open state, and the panel is on screen the
     * whole time at -9999px. */
    const menus = [view, exportMenu];

    function place(menu) {
        const win = doc.defaultView;
        if (!win || !menu.summary || !menu.body) return;
        // Read when the menu opens — the moment the placement is decided — and
        // reused while it stays open, so following a scroll costs no style
        // recalculation per frame.
        const step = menu.placement || (menu.placement = placementFor(card.root));
        const anchor = menu.summary.getBoundingClientRect();
        // Measured where it will be READ, not where it was parked: a popover at
        // -9999px reports the same size, but only if it has been laid out at a
        // sane place first do the clamps below have anything true to work with.
        menu.body.style.top  = (anchor.bottom + step.gap) + "px";
        menu.body.style.left = anchor.left + "px";
        const size = menu.body.getBoundingClientRect();
        const page = doc.documentElement;
        const vw = win.innerWidth  || (page && page.clientWidth)  || 0;
        const vh = win.innerHeight || (page && page.clientHeight) || 0;

        // It hangs from the trigger's left edge and is PULLED BACK inside the
        // window rather than allowed to leave it — a menu half off the screen is
        // a menu with items nobody can reach.
        let left = anchor.left;
        if (vw) left = Math.min(left, vw - step.margin - size.width);
        left = Math.max(left, step.margin);
        menu.body.style.left = left + "px";

        // No room below: open upwards instead, but only if there is room there.
        if (vh && anchor.bottom + step.gap + size.height > vh - step.margin) {
            const above = anchor.top - step.gap - size.height;
            if (above >= step.margin) menu.body.style.top = above + "px";
        }
    }

    // One open at a time, and the one that opens is placed.
    for (const menu of menus) {
        menu.root.addEventListener("toggle", () => {
            if (!menu.root.open) return;
            for (const other of menus) if (other !== menu) other.root.open = false;
            place(menu);
        });
    }

    /* An open popover is fixed to the VIEWPORT, so anything that moves its
     * trigger relative to the viewport — a scroll, a resize — moves the window
     * out from under it. It FOLLOWS rather than closing: shutting a menu the
     * user did not shut is its own kind of wrong. Capture, because the scroll
     * that matters is usually inside an ancestor, not on the window. */
    const win = doc.defaultView;
    const follow = () => {
        for (const menu of menus) if (menu.root.open) place(menu);
    };
    // A click anywhere outside closes it. Without this the trigger is the only
    // way out, which is a poor answer once the menu has drifted off-focus.
    const dismiss = (event) => {
        for (const menu of menus) {
            if (menu.root.open && !menu.root.contains(event.target)) {
                menu.root.open = false;
            }
        }
    };
    if (win) {
        win.addEventListener("scroll", follow, { passive: true, capture: true });
        win.addEventListener("resize", follow, { passive: true });
        doc.addEventListener("click", dismiss, true);
    }

    card.canvas.appendChild(bar);

    return {
        dispose() {
            if (win) {
                win.removeEventListener("scroll", follow, { capture: true });
                win.removeEventListener("resize", follow);
                doc.removeEventListener("click", dismiss, true);
            }
            view.dispose(); exportMenu.dispose();
            for (const off of chipOffs) { try { off(); } catch (_) {} }
            try { bar.remove(); } catch (_) {}
        },
    };
}

/* THE VIEW MENU WRITES TO TWO STORES, and § 9.6's question is what sorts them:
 * does working out what a frame contains require reading this?
 *
 *   atom numbers, the cell, the axes  -> YES, so they are SWITCHES
 *   style, background, projection     -> NO, so they go straight to the drawing
 *
 * The menu is one piece of UI. That does not make its contents one kind of
 * thing, and putting a drawing setting in the switch store would make every
 * style change re-derive four hundred frames.
 */
function buildViewMenu(doc, card, model) {
    const root = doc.createElement("details");
    root.className = "molviewer-menu";
    const summary = doc.createElement("summary");
    summary.textContent = "View";
    root.appendChild(summary);

    // The menu's contents live in a body, which is what the stylesheet lays out.
    const body = doc.createElement("div");
    body.className = "molviewer-menu-body";
    root.appendChild(body);

    const section = (heading) => {
        const wrap = doc.createElement("div");
        wrap.className = "molviewer-menu-section";
        const label = doc.createElement("div");
        label.className = "molviewer-menu-heading";
        label.textContent = heading;
        wrap.appendChild(label);
        body.appendChild(wrap);
        return wrap;
    };

    const offs = [];

    /* THE SWITCHES ARE NOT IN HERE. They are the rail (§ 1.1) — six icon buttons
     * down the left edge, one press each, visible without opening anything.
     * Repeating them in this menu would put one switch behind two controls: not
     * two homes for the FACT (both would write the one store), but two places a
     * user has to learn, and two things to keep looking the same. The rail is
     * the validated design; the menu keeps what the rail has no room for.
     *
     * What is left here is § 9.6's other column — the settings that change HOW
     * THE SAME FRAME IS PAINTED and that the frame calculation never reads.
     */
    const drawn = section("Draw as");
    const repRow = doc.createElement("div");
    repRow.className = "molviewer-menu-style-row";
    const REPS = [["stick", "Sticks"], ["ball-and-stick", "Ball & stick"],
                  ["sphere", "Spheres"], ["line", "Lines"]];
    const repButtons = {};
    for (const [value, label] of REPS) {
        const button = doc.createElement("button");
        button.type = "button";
        button.className = "molviewer-menu-style-btn";
        button.textContent = label;
        button.addEventListener("click", () => model.view.set("style", value));
        repRow.appendChild(button);
        repButtons[value] = button;
    }
    drawn.appendChild(repRow);

    /* THE RADIUS SLIDER (§ 1.1: "a radius slider from 0.2 to 2.5 that scales
     * stick thickness / sphere size / line width"). It sits with the reps
     * because it scales whichever one is showing, which is what the carried
     * stylesheet lays out.
     *
     * The label WRAPS the input rather than pairing with it through `for`/`id`.
     * § 5.6 puts two viewers on one page and an id is document-global, so the
     * second mount would duplicate it and both labels would point at the first
     * viewer's slider. */
    const radiusRow = doc.createElement("div");
    radiusRow.className = "molviewer-menu-radius-row";
    const radiusLabel = doc.createElement("label");
    radiusLabel.textContent = "Radius";
    /* NO class on the input or the output. The stylesheet reaches them by
     * ELEMENT inside the row — `.molviewer-menu-radius-row > input[type="range"]`
     * and `> output` — so a class here would be one the design never defines. */
    const radius = doc.createElement("input");
    radius.type = "range";
    radius.min = "0.2";
    radius.max = "2.5";
    radius.step = "0.05";
    radius.setAttribute("aria-label", "Atom radius scale");
    const radiusOut = doc.createElement("output");
    radius.addEventListener("input", (e) => {
        model.view.set("radius", Number(e.target.value));
    });
    radiusRow.appendChild(radiusLabel);
    radiusRow.appendChild(radius);
    radiusRow.appendChild(radiusOut);
    drawn.appendChild(radiusRow);

    /* THE BACKGROUND (§ 1.1: "a background colour with preset swatches plus a
     * picker. One preset is transparent — choose it before exporting a picture
     * to drop onto a slide.").
     *
     * The presets are the card's own dark — its surface, as the stylesheet
     * resolves it on this card (`cardSurface`) — a white for print, and
     * transparent. `transparent` is a value like any other
     * here — what it MEANS to the drawing is the sealed layer's business (§ 9.8),
     * and this control neither knows nor needs to. */
    const BACKGROUNDS = [
        [cardSurface(card.root), "Dark"],
        ["#ffffff",     "White"],
        ["transparent", "Transparent"],
    ];
    const background = section("Background");
    const bgRow = doc.createElement("div");
    bgRow.className = "molviewer-menu-background-row";
    const swatches = {};
    for (const [value, name] of BACKGROUNDS) {
        const swatch = doc.createElement("button");
        swatch.type = "button";
        swatch.className = "molviewer-menu-background-swatch";
        swatch.setAttribute("aria-label", name + " background");
        swatch.title = name;
        if (value === "transparent") {
            // The stylesheet draws the checkerboard from this class; a colour
            // set inline would paint over it.
            swatch.classList.add("molviewer-is-transparent");
        } else {
            swatch.style.background = value;
        }
        swatch.addEventListener("click", () => model.view.set("background", value));
        bgRow.appendChild(swatch);
        swatches[value] = swatch;
    }

    /* The picker. A styled label wraps the native colour input so the OS picker
     * still opens on click while the visible chip matches the preset row — the
     * stylesheet sizes the input to fill it, so the whole chip is the target. */
    const custom = doc.createElement("label");
    custom.className = "molviewer-menu-background-custom";
    custom.setAttribute("aria-label", "Custom background colour");
    custom.title = "Custom colour";
    const picker = doc.createElement("input");
    picker.type = "color";
    picker.addEventListener("input", (e) => {
        model.view.set("background", e.target.value);
    });
    custom.appendChild(picker);
    bgRow.appendChild(custom);
    background.appendChild(bgRow);

    const projection = doc.createElement("button");
    projection.type = "button";
    projection.className = "molviewer-menu-projection";
    projection.textContent = "Orthographic";
    /* NO initial `aria-pressed` here, and the next value is NOT read back off
     * the attribute: what was last PAINTED is not where the setting lives.
     * `paint()` below sets the attribute from the store, on the first pass like
     * every other one.
     *
     * Reading it back would be dangerous, because `view.set` DEDUPES
     * (stores.js: `if (settings[name] === value) return`). Let the attribute
     * drift from the store once and every click computes the same stale value,
     * sets what the store already holds, fires nothing, and repaints nothing —
     * the control is dead for good, silently. */
    projection.addEventListener("click", () => {
        model.view.set("orthographic", !model.view.get().orthographic);
    });
    drawn.appendChild(projection);

    /* EVERY CONTROL READS ITS STATE BACK FROM `view` (§ 8.5), never from what it
     * last did — so a setting changed anywhere else lights the right control
     * here with nothing to keep in step. */
    const paint = (settings) => {
        for (const [value] of REPS) {
            repButtons[value].classList.toggle("molviewer-is-active", settings.style === value);
        }
        radius.value = String(settings.radius);
        radiusOut.textContent = Number(settings.radius).toFixed(2);
        for (const [value] of BACKGROUNDS) {
            swatches[value].classList.toggle("molviewer-is-active",
                                             settings.background === value);
        }
        // `background: null` is not a colour — it is "the window's own ground",
        // which the drawing resolves (§ 9.6). No swatch is lit until the user
        // has chosen one, and the picker only shows a colour once it IS one.
        if (typeof settings.background === "string"
            && settings.background !== "transparent") {
            picker.value = settings.background;
        }
        projection.setAttribute("aria-pressed",
                                settings.orthographic ? "true" : "false");
    };
    offs.push(model.view.subscribe(paint));

    /* THE FIRST PAINT IS THE SAME PAINT. `view.subscribe` hands nothing over
     * (§ 9.6 is a plain change-and-subscribe), unlike `selection.subscribe`
     * which fires immediately — so a view subscriber has to take its own first
     * pass, through the painter, so no initial markup is a second place the
     * control's state is decided (§ 8.5). */
    paint(model.view.get());

    // The trigger and the popover go back with the menu: whoever places it needs
    // both, and handing back what was just built beats searching the DOM for it.
    return {
        root, summary, body,
        dispose() { for (const fn of offs) { try { fn(); } catch (_) {} } },
    };
}

/* THE EXPORT MENU (§ 11.4). Every export enters at MolView, and what to export
 * and where it goes is decided HERE — above the model — because an export
 * carries a decision.
 *
 * The data export is the only one that is the truth, and it is read from the
 * master copy at the frame the user chose (§ 11.3). A picture is a render.
 *
 * BYTES LEAVE THROUGH THE `files` DOOR, never through code written here (§ 6.7).
 * MolView builds no download link, makes no object URL, names no filesystem API
 * and calls no file endpoint — it produces the bytes and names the destination.
 * Save-to-project and download differ ONLY in that destination (§ 11.3), so they
 * are one call with an argument, not two paths to keep in step.
 */
function buildExportMenu(doc, card, model, handle, files) {
    const root = doc.createElement("details");
    root.className = "molviewer-menu";
    const summary = doc.createElement("summary");
    summary.textContent = "Export";
    root.appendChild(summary);

    const body = doc.createElement("div");
    body.className = "molviewer-menu-body";
    root.appendChild(body);

    /* § 11.3's menu: TWO sections, because truth-or-view is the one axis
     * that changes what the thing IS.  Each row asks WHICH FRAMES as a
     * range (a quantity, so a dialog and not more menu items), Image also
     * asks a resolution and -- for a range -- webm or gif. */
    const section = (labelText) => {
        const s = doc.createElement("div");
        s.className = "molviewer-export-section";
        const label = doc.createElement("div");
        label.className = "molviewer-export-section-label";
        label.textContent = labelText;
        s.appendChild(label);
        const row = doc.createElement("div");
        row.className = "molviewer-export-row";
        s.appendChild(row);
        body.appendChild(s);
        return row;
    };
    const item = (row, text, onClick) => {
        const button = doc.createElement("button");
        button.type = "button";
        button.className = "molviewer-export-btn";
        button.textContent = text;
        button.addEventListener("click", onClick);
        row.appendChild(button);
        return button;
    };

    const dataRow  = section("Data");
    const imageRow = section("Image");

    // What happened, said where the click was made.
    const status = doc.createElement("div");
    status.className = "molviewer-export-status";
    status.hidden = true;
    body.appendChild(status);
    /* THE SEVERITY IN THE APP'S ONE VOCABULARY, `tone <kind>`
     * (ui-contract.md § 5), whose look is page-shell.css's -- set here on the
     * viewer's own line, since a viewer takes no global (§ 4); this sheet
     * owns nothing about the severity. */
    function say(text, tone) {
        status.textContent = text;
        status.hidden = !text;
        status.className = "molviewer-export-status"
            + (text && tone ? " tone " + tone : "");
    }
    /* WHAT THE SAVE OR THE EXPORT DID, then the notices its answer carried
     * (§ 6.8): in the editable viewer none of the structure's conditions,
     * which this viewer draws and ends at the edit that ends them; in a
     * read-only one all of them, which nothing here can end.  Composed by
     * the findings module's one composer, in the tone of the most severe. */
    function report(out, did) {
        if (!out) { say("", null); return; }
        if (out.ok) {
            const sentence = did + (out.path ? " " + out.path
                : (out.files ? " " + out.files.join(", ") : "")) + ".";
            const heard = model.mode === "readonly"
                ? out.notices : withoutConditions(out.notices);
            const said = outcome(sentence, heard, null);
            say(said.text, said.tone);
        } else if (out.cancelled) {
            say("", null);
        } else {
            say(out.error || "the export failed", "error");
        }
    }

    /* WHAT LEAVES, AND WHERE IT GOES — and nothing about how it becomes bytes.
     * MolView hands over the STRUCTURE and names a destination; the door turns
     * it into the pair, through the server's one generator, so a project save
     * and a download cannot produce different bytes (§ 11.3, § 11.7). */
    async function sendData(destination) {
        if (!files || typeof files.save !== "function") {
            say("no file door was handed to this viewer", "error");
            return;
        }
        let range = null;
        if (model.frameCount() > 1) {
            // The dialog opens on the frame you are looking at (§ 11.3):
            // accepting it unchanged is the common case.
            range = await askExportDialog(model, { kind: "data" });
            if (!range) return;
        }
        const file = model.exportFile(range || undefined);
        // It REFUSES rather than exporting a structure it cannot vouch for
        // (§ 9.3), and a refusal is not something to paper over with an empty
        // file.
        if (!file) { say("the structure cannot be exported", "error"); return; }
        say("exporting\u2026", null);
        const out = await files.save(
            destination,
            exportStem(model, file.name, range),
            { structure: file.structure });
        report(out, destination === "project" ? "saved" : "downloaded");
    }

    /* A picture has to be THE VIEW (§ 11.3): rendered from the drawing as it
     * is set -- the isolate, the style, the camera.  One frame is a .png; a
     * range is a movie, stepped through the same frame write everything else
     * uses and captured through the handle's one window-asking (§ 9.7). */
    async function sendImage(destination) {
        if (!files || typeof files.saveBinary !== "function") {
            say("no file door was handed to this viewer", "error");
            return;
        }
        if (!handle || typeof handle.capture !== "function") {
            say("this viewer cannot capture its window", "error");
            return;
        }
        const ask = await askExportDialog(model, { kind: "image" });
        if (!ask) return;
        const canvas = card.canvas || {};
        const width  = Math.max(1, Math.round(
            (canvas.clientWidth || 640) * ask.scale));
        const height = Math.max(1, Math.round(
            (canvas.clientHeight || 480) * ask.scale));
        const single = !ask.range || ask.range.from === ask.range.to;
        const stem = exportStem(model, (model.exportFile() || {}).name,
                                ask.range);
        try {
            if (single) {
                if (ask.range) model.setCurrentFrame(ask.range.from);
                say("rendering\u2026", null);
                const blob = await handle.capture({ width, height });
                report(await files.saveBinary(destination, stem + ".png",
                                              blob),
                       destination === "project" ? "saved" : "downloaded");
                return;
            }
            /* The movie plays at the viewer's own playback speed -- the rate
             * the frame bar is set to is the rate the file plays at: one
             * fact, one home (§ 11.3). */
            const fps = 1000 / handle.getSpeed();
            const { createFrameEncoder } =
                await import("../media-export.js");
            const encoder = await createFrameEncoder({
                format: ask.format, width, height, fps });
            const original = model.currentFrame();
            const lo = ask.range.from, hi = ask.range.to;
            for (let n = lo; n <= hi; n += 1) {
                model.setCurrentFrame(n);
                say("rendering frame " + (n - lo + 1) + "/" + (hi - lo + 1)
                    + "\u2026", null);
                const blob = await handle.capture({ width, height });
                await encoder.addFrame(blob);
            }
            model.setCurrentFrame(original);
            say("encoding\u2026", null);
            const out = await encoder.finish();
            report(await files.saveBinary(destination,
                                          stem + "." + ask.format, out),
                   destination === "project" ? "saved" : "downloaded");
        } catch (e) {
            say(String((e && e.message) || e), "error");
        }
    }

    item(dataRow,  "Save to project", () => sendData("project"));
    item(dataRow,  "Download",        () => sendData("download"));
    item(imageRow, "Save to project", () => sendImage("project"));
    item(imageRow, "Download",        () => sendImage("download"));

    /* THE METADATA INDICATOR (§ 8.4a; user, 2026-08-29): a data export
     * carries the `info` store in the pair's sidecar, and the person
     * about to export should not have to open the Metadata page to
     * learn that.  One line under the Data section, live from the
     * model, naming the keys -- the words themselves stay one click
     * away on the pane. */
    const infoNote = doc.createElement("div");
    infoNote.className = "molviewer-export-info-note";
    infoNote.hidden = true;
    dataRow.parentNode.appendChild(infoNote);
    function drawInfoNote() {
        const store = (model.info && typeof model.info.get === "function")
            ? model.info.get() : {};
        const keys = Object.keys(store).sort();
        infoNote.hidden = keys.length === 0;
        if (keys.length) {
            infoNote.textContent = "Includes metadata: "
                + keys.join(", ") + "  (the Metadata page shows it; it "
                + "travels with the saved pair)";
        }
    }
    drawInfoNote();
    const offInfoNote = model.subscribe(drawInfoNote);

    return {
        root, summary, body,
        dispose() {
            offInfoNote();
            try { root.remove(); } catch (_) {}
        },
    };
}

/* ── The export dialog (§ 11.3) ──────────────────────────────────────────────
 *
 * One small modal, of the one component (`web/ui-contract.md` § 11): the frame range (only when there is more
 * than one frame -- "a one-frame structure never asks"), and for Image a
 * resolution and, when the range spans, the movie format.  It opens on the
 * DISPLAYED frame, so accepting it unchanged is the common case and costs
 * one keystroke; widening it is what the dialog is for.
 *
 * Resolves to null on cancel; for "data", `{from, to}` (0-based, inclusive);
 * for "image", `{range|null, scale, format}`.
 */
function askExportDialog(model, opts) {
    const kind = opts.kind;
    const count = model.frameCount();
    const multi = count > 1;
    if (kind === "data" && !multi) return Promise.resolve({});

    const box = newDialog("molviewer-export-dialog");
    box.appendChild(dialogTitle(
        kind === "data" ? "Export data" : "Export image"));
    const field = (label, spec) => {
        const { wrap, input } = dialogField(label, spec);
        box.appendChild(wrap);
        return input;
    };
    // 1-based on screen, like every atom and frame number (§ 11.5).
    const frameField = (label, value) => field(label, {
        type: "number", value, attrs: { min: 1, max: count } });

    let fromEl = null, toEl = null, scaleEl = null, formatEl = null;
    if (multi) {
        const shown = toDisplay(model.currentFrame());
        fromEl = frameField("From frame", shown);
        toEl   = frameField("To frame", shown);
    }
    if (kind === "image") {
        scaleEl = field("Resolution", { value: "1", options: [
            ["1", "1\u00d7 (window size)"], ["2", "2\u00d7"], ["4", "4\u00d7"]] });
        if (multi) {
            formatEl = field("Movie format", { value: "webm", options: [
                ["webm", "webm (video)"], ["gif", "gif"]] });
        }
    }

    const answer = () => {
        let range = null;
        if (multi) {
            // Back across the numbering boundary exactly once (§ 11.5),
            // clamped to the range that exists -- reversed ends are the
            // user saying "between these", so they are ordered, not
            // refused.
            const raw = [Number(fromEl.value), Number(toEl.value)]
                .map((n) => (Number.isFinite(n) ? fromDisplay(Math.round(n)) : 0))
                .map((n) => Math.min(Math.max(0, n), count - 1))
                .sort((a, b) => a - b);
            range = { from: raw[0], to: raw[1] };
        }
        if (kind === "data") return range || {};
        return {
            range,
            scale: Number(scaleEl.value) || 1,
            format: (range && range.from !== range.to && formatEl)
                ? formatEl.value : "png",
        };
    };
    box.appendChild(dialogActions([
        { label: "Cancel", action: "cancel",
          onClick: () => settleDialog(null) },
        { label: "Export", action: "confirm", kind: "primary",
          onClick: () => settleDialog(answer()) },
    ]));
    return openDialog(box, null);
}

/* THE DEFAULT NAME (§ 11.4's `wire_frame50` / `wire_frame40-120`), which is
 * two facts joined: WHAT it came from, and WHICH FRAMES. The first is the
 * structure's — the model kept it from the load — and the second is the
 * export's, because only the export knows which frames it took.
 *
 * A single-frame export out of a trajectory names its frame; a range names
 * both ends; a static structure gets no suffix, and neither does a range
 * covering the whole run — in both cases there is nothing to disambiguate
 * (§ 11.4). A structure that arrived with no name — pasted text — falls back
 * to a generic stem rather than borrowing one. */
function exportStem(model, source, range) {
    const base = source || "structure";
    const count = model.frameCount();
    if (count <= 1) return base;
    const lo = range ? range.from : model.currentFrame();
    const hi = range ? range.to : model.currentFrame();
    if (lo === 0 && hi === count - 1) return base;
    // A FILE IS NAMED BY THE INDEX, as every file is (model/atom-index.md
    // § 1): the dialog asks in the frame bar's numbers, the name keeps the
    // code's.
    if (lo === hi) return base + "_frame" + lo;
    return base + "_frame" + lo + "-" + hi;
}


/* ══ The timeline badge (§ 11.2) ═════════════════════════════════════════════
 *
 * "Not bookkeeping": it shows in the corner of the 3D window, *Not on the
 * timeline yet*, so "there is work here that is not on the sequence yet" is
 * visible without opening a menu -- the timeline's words, never *Unsaved*,
 * which the Molbuilder tab keeps for the file.
 * Without it, work no point holds — an operation that declares none — would
 * be spent silently by the next Retract.
 */
function mountBadge(doc, card, model) {
    const badge = doc.createElement("div");
    /* BOTTOM-right, not top: the top band of the window is the chrome row (View,
     * Export, the frame bar), and an overlay sitting on it covers controls. The
     * two corner overlays take the bottom — the measurement on the left, this on
     * the right — so the two bands never contend. § 11.2 asks for "the corner of
     * the 3D window" and does not say which. */
    badge.className = "molviewer-overlay molviewer-overlay--bottom-right "
                    + "molviewer-overlay--warn molviewer-overlay--timeline";
    badge.textContent = "Not on the timeline yet";
    badge.hidden = true;
    card.canvas.appendChild(badge);

    const off = model.subscribe(() => { badge.hidden = !model.uncommitted; });
    badge.hidden = !model.uncommitted;

    return {
        dispose() { off(); try { badge.remove(); } catch (_) {} },
    };
}


/* ══ Contact-distance reference (§ 11.6) ══════════════════════════════════════
 *
 * Measured metal–anchor bond lengths, shown beside a two-atom measurement when
 * the pair is one of these.  A REFERENCE, never a default: junctions are built
 * by hand now — metal is added manually and a slab is placed by its z offset —
 * so nothing here decides a geometry.  It answers "what is this bond usually",
 * at the moment you are looking at one *(user, 2026-09-03)*.
 *
 * ONE HOME, SERVED.  The numbers and their literature sources live in
 * `molbuilder/data/contact_distance.json`, read by the server and sent beside
 * every structure (`model.getContactDistances()`), so nothing here holds a
 * number of its own.
 */

/** The literature entry for an unordered element pair in `table` (the served
 * `{metal, anchor, d}` rows), or null.
 *
 * Returns ``{ pair, d }`` where ``pair`` is the TABLE's own order
 * (metal–anchor), not the click order: the reference is a fact about the bond,
 * so "Au–S" reads the same whichever atom you picked first.  One reference,
 * one name.
 */
export function contactReference(a, b, table) {
    const row = (table || []).find((r) =>
        (r.metal === a && r.anchor === b) || (r.metal === b && r.anchor === a));
    return row ? { pair: row.metal + "–" + row.anchor, d: row.d } : null;
}


/* ══ The measurement readout (§ 11.6, § 8.5) ═════════════════════════════════
 *
 * Its own layer, and its own INPUT: the atoms come from `measurement`, not
 * from the selection.  Coordinates come from the MASTER COPY at the current
 * frame — which is why the numbers stay right while a trajectory plays and
 * under isolate, where the drawn numbering no longer matches the real one.
 *
 * THE VERTEX OF AN ANGLE IS THE ATOM PICKED SECOND, not the middle one by
 * number.  The track is only ever built by clicks, so that order always exists.
 *
 * WHILE THE RULER IS ON, IT SAYS SO FIRST (§ 11.6), picks or none, in every
 * viewer: the ruler's state outlives the tab that turned it on, so the only
 * place that can say it for as long as it holds is the viewer, read off the
 * ruler's own state -- else a click on an atom row picks for the ruler with
 * nothing saying why the box did not tick.
 *
 * The chip carries a CLEAR of its own, and it is the reason it may be clicked
 * at all (§ 8.5).  The selection panel's Clear is three inches away and empties
 * something else; two buttons with one word meaning two things, in one card, is
 * the confusion this whole item exists to remove — so this one names what it
 * clears by sitting on the thing it clears, and appears only while there is
 * something to clear.
 */
const MEASURING_ON_WORDS = "Measuring is on: clicks pick atoms for the ruler, "
    + "not the selection. ∡ turns it off.";

function mountReadout(doc, card, model) {
    const readout = doc.createElement("div");
    readout.className = "molviewer-overlay molviewer-overlay--bottom-left "
                      + "molviewer-overlay--info molviewer-overlay--measure";
    readout.hidden = true;

    const lines = doc.createElement("div");
    lines.className = "molviewer-measure-lines";
    readout.appendChild(lines);

    const clear = doc.createElement("button");
    clear.type = "button";
    clear.className = "molviewer-measure-clear";
    clear.textContent = "Clear";
    clear.title = "Clear the measurement — the selection is not touched.";
    clear.addEventListener("click", () => model.measurement.clear());
    readout.appendChild(clear);

    card.canvas.appendChild(readout);

    const fixed3 = (v) => v.toFixed(3);
    const vec = (p) => "(" + p.map(fixed3).join(", ") + ") Å";

    function show() {
        const track = model.measurement.getState();
        lines.textContent = "";
        if (!track.active) {
            readout.hidden = true;
            return;
        }
        const on = doc.createElement("div");
        on.className = "molviewer-measure-on";
        on.textContent = MEASURING_ON_WORDS;
        lines.appendChild(on);
        const frame = model.getFrameAllAtoms(model.currentFrame());
        const picked = track.picks;
        clear.hidden = !picked.length;
        readout.hidden = false;
        // Nothing picked yet, or the picks point past the structure that is
        // loaded now — nothing to measure, the ruler's state said alone.
        if (!frame || !picked.length || picked.some((i) => !frame[i])) return;
        /* WHICH ATOM, not just which number (§ 1.1).  A bare `#5` makes the
         * reader look away from the answer to find out what it is about, and on
         * a mixed structure the number alone does not say whether the 0.96 Å is
         * the bond they meant.  The element comes from the master copy, read
         * here beside the coordinates so both describe the same moment. */
        const elements = model.getElements() || [];
        // 1-based on screen, through the one translation (§ 11.5).
        const name = (i) => (elements[i] || "?") + " #" + toDisplay(i);
        const at = (i) => frame[i];

        const line = (text, extraClass) => {
            const row = doc.createElement("div");
            row.className = "molviewer-measure-line"
                          + (extraClass ? " " + extraClass : "");
            row.textContent = text;
            lines.appendChild(row);
        };

        // EVERY PICKED ATOM'S COORDINATES, at every count — the user asked for
        // the positions themselves, not only the derived number, because the
        // position is what you check the derived number against.
        for (const i of picked) line(name(i) + " — " + vec(at(i)));

        if (picked.length === 2) {
            const a = at(picked[0]), b = at(picked[1]);
            line("|" + name(picked[0]) + " – " + name(picked[1]) + "| = "
                 + fixed3(distance(a, b)) + " Å", "molviewer-measure-result");
            /* Δ IS SIGNED AND IN PICK ORDER: second minus first, so it reads as
             * "to get from the first atom to the second, go this far along each
             * axis".  An unsigned or sorted Δ would answer a different question
             * from the one the two clicks asked. */
            line("Δ = (" + [0, 1, 2].map((k) => fixed3(b[k] - a[k])).join(", ")
                 + ") Å", "molviewer-measure-result");
            /* THE REFERENCE, when the pair is a known one.  The number only:
             * what the bond usually is, beside what this one is, so the
             * comparison is the reader's to make.  No deviation, no verdict —
             * a geometry may be set deliberately, and a measurement is not the
             * place to argue with it. */
            const ref = contactReference(elements[picked[0]],
                                         elements[picked[1]],
                                         model.getContactDistances());
            if (ref !== null) {
                line(ref.pair + " reference: " + ref.d.toFixed(2) + " Å",
                     "molviewer-measure-reference");
            }
        } else if (picked.length === 3) {
            // picked[1] is the vertex: the atom clicked SECOND.  Writing the
            // three in that order is what says which one it is — the middle
            // position IS the claim, so the reader can check the answer against
            // the atoms it came from without being told the convention.
            const a = at(picked[0]), v = at(picked[1]), c = at(picked[2]);
            line("∠" + name(picked[0]) + " – " + name(picked[1]) + " – "
                 + name(picked[2]) + " = " + angle(a, v, c).toFixed(1) + "°",
                 "molviewer-measure-result");
        }
    }

    const offTrack = model.measurement.subscribe(show);
    const offFrame = model.onFrameChange(show);   // stays right while it plays
    const offData = model.subscribe(show);
    show();

    return {
        dispose() {
            offTrack(); offFrame(); offData();
            try { readout.remove(); } catch (_) {}
        },
    };
}

function distance(a, b) {
    const dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
    return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

function angle(a, vertex, c) {
    const u = [a[0] - vertex[0], a[1] - vertex[1], a[2] - vertex[2]];
    const w = [c[0] - vertex[0], c[1] - vertex[1], c[2] - vertex[2]];
    const dot = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
    const mag = Math.sqrt(u[0] ** 2 + u[1] ** 2 + u[2] ** 2)
              * Math.sqrt(w[0] ** 2 + w[1] ** 2 + w[2] ** 2);
    if (!mag) return 0;
    return Math.acos(Math.max(-1, Math.min(1, dot / mag))) * 180 / Math.PI;
}


/* ══ The selection panel (§ 8.4, § 9.5) ══════════════════════════════════════
 *
 * A READER of the selection store. It is handed one settled snapshot and draws
 * from that — never from a dozen separate reads, and never from a copy of its
 * own (§ 8.4). What it writes goes back through the store, so a change made here
 * meets the same rules as one made anywhere else (§ 9.4).
 *
 * Two pages, switched by a tab bar: Selection and Cell. Switching pages never
 * resizes the card (§ 8.1) — the stylesheet gives the panel the viewer's extent,
 * so its height does not depend on what is inside it.
 *
 * The class names are the carried stylesheet's, so this function does not get to
 * choose them.
 */
function mountPanel(doc, card, model) {
    /* WHAT AN OFFERED NAME IS, WEARS AND SAYS ON HOVER: read from the one
     * list (`offeredLabels`) for the structure on screen, whose answer
     * carried the kinds' labels and the held ones. */
    const offeredEntry = (name) => offeredLabels(model.getLabelsOffered())
        .find((entry) => entry.name === name) || null;

    const el = (tag, className) => {
        const node = doc.createElement(tag);
        if (className) node.className = className;
        return node;
    };

    const root = el("div", "molviewer-selection-card");

    /* Every radio group in this panel is named after the OWNER (§ 5.6). The name
     * is what browsers group radios by, and it is global to the document — so
     * two viewers on one page with a fixed name are ONE group, and choosing a
     * page or an editor in the second silently un-chooses it in the first. */
    const owner = card.root.getAttribute("data-owner") || "molview";

    /* ── The two pages, and the tab bar that switches them (§ 8.1) ───────── */
    const header = el("div", "molviewer-card-header");
    const tabs = el("div", "molviewer-panel-tab-switch molviewer-selection-header-tabs");
    const pages = {};
    const tabInputs = {};
    for (const [key, label] of [["selection", "Selection"], ["cell", "Cell"],
                                ["info", "Metadata"]]) {
        /* A TAB IS A RADIO INSIDE A LABEL, not a button — the carried stylesheet
         * draws the chosen tab from `:has(input:checked)` (accent text, accent
         * underline) and its type from `.molviewer-panel-tab-option > span`. Built as a
         * bare `<button>` with the text on it, NEITHER rule can match: the
         * switch renders as two words in the browser's default button font with
         * no indication of which page you are on. The markup is as much the
         * stylesheet's contract as the class name is. */
        const tab = el("label", "molviewer-panel-tab-option");
        const radio = doc.createElement("input");
        radio.type = "radio";
        radio.name = "molview-page-" + owner;
        radio.addEventListener("change", () => showPage(key));
        const text = el("span");
        text.textContent = label;
        tab.appendChild(radio);
        tab.appendChild(text);
        tabs.appendChild(tab);
        tabInputs[key] = radio;

        const page = el("div", "molviewer-panel-tab");
        /* THE ROLE IS PART OF THE MARKUP CONTRACT, exactly like the class
         * (§ 8.1). The stylesheet singles the Cell page out by it — that page is
         * all read-only text, so it sizes to its content and then scrolls, while
         * the Selection page holds action buttons that must stay on screen and
         * so fills instead. Ship the page without it and it silently takes the
         * other page's behaviour.
         *
         * An ATTRIBUTE and not an id: § 5.6 puts two viewers on one page, and an
         * id is document-global, so the second mount would duplicate it. What
         * the stylesheet needs is what this element IS, never which one it is. */
        page.setAttribute("data-page", key);
        page.hidden = key !== "selection";
        pages[key] = page;
    }
    header.appendChild(tabs);
    root.appendChild(header);
    /* WHAT THE SERVER SAID ABOUT THE STRUCTURE ITSELF (§ 6.8), above the tabs
     * so it is visible on either page: a notice about the whole structure --
     * from a load or from an edit -- has no row to sit under the way a cell
     * notice does. */
    const panelNotices = el("ul", "issues-panel molviewer-notices");
    panelNotices.hidden = true;
    root.appendChild(panelNotices);
    /* THE ORDER THE ATOMS ARE IN (`model/atom-index.md` § 4; § 6.8): a
     * viewer holding a structure in an engine's order says so, in the
     * server's words for it, read from the structure at every redraw --
     * never a notice, which a change to the structure clears.  An editor
     * never holds one: its load asks for the user order (I8). */
    const orderLine = el("p", "molviewer-order");
    orderLine.hidden = true;
    root.appendChild(orderLine);
    function drawOrder() {
        const s = model.getStructure();
        const said = s && s.orderSaid;
        orderLine.hidden = !said;
        orderLine.textContent = said
            ? "The atoms are listed " + said + "; a save or a download "
              + "writes them in the user order."
            : "";
    }
    root.appendChild(pages.selection);
    root.appendChild(pages.cell);
    root.appendChild(pages.info);

    // The Cell page's notices as the person last saw them, opened -- the
    // tab's mark is for notices not yet seen (`markPageWithNotices`).
    let seenOnCell = null;

    function showPage(which) {
        for (const key of Object.keys(pages)) {
            // The [hidden] attribute, not a class: the stylesheet's rules are
            // written `:not([hidden])` precisely so `display: flex` cannot
            // override it.
            pages[key].hidden = key !== which;
            // The tab is SET here rather than left to the click that opened the
            // page, so a page shown from anywhere else — the first one, or a
            // later caller — still lights the tab that goes with it.
            tabInputs[key].checked = key === which;
        }
        // Opening the page clears its mark: by then the message has been seen.
        markPageWithNotices();
    }
    showPage("selection");

    /* ── Which editor: the atom list, or the filter (§ 9.5) ──────────────── */
    //
    // Two editors of ONE selection. Switching between them does not touch what
    // is selected — the panel redraws, the truth does not move.
    //
    /* NAMED FOR WHAT IT IS, NOT FOR THE GESTURE THAT REACHES IT. The
     * store's key stays `click`: it is the editor's id, not its label, and
     * renaming it would reach into every saved session's `mode`. */
    const mode = el("div", "molviewer-selection-mode");
    const modeInputs = {};
    for (const [key, label] of [["click", "Atom list"], ["filter", "Filter"]]) {
        const option = el("label", "molviewer-selection-mode-option");
        const radio = doc.createElement("input");
        radio.type = "radio";
        radio.name = "molview-mode-" + owner;
        radio.addEventListener("change", () => model.selection.setEditor(key));
        const text = el("span");
        text.textContent = label;
        option.appendChild(radio);
        option.appendChild(text);
        mode.appendChild(option);
        modeInputs[key] = radio;
    }
    pages.selection.appendChild(mode);

    /* ISOLATE IS NOT HERE. "Show selected only" is the rail's `◉` (§ 1.1) — one
     * switch, one control. It hides atoms from the DRAWING, the master copy
     * still has all of them, and a read-only viewer isolates freely (§ 9.4).
     */

    /* ── The click page: the atom list ──────────────────────────────────── */
    const clickSection = el("div", "molviewer-selection-click-section");
    /* `data-fill` is the role that makes a section TAKE THE LEFTOVER HEIGHT and
     * hold the page's single scroll region, so the atom list grows to the
     * panel's bottom and the buttons beneath it line up with the bottom of the
     * 3D window (§ 8.2's shared extent). Without it the section sizes to its
     * content and the page collapses upward. A page has exactly one. */
    clickSection.setAttribute("data-fill", "");
    /* THE COUNT IS NOT PART OF EITHER EDITOR. It lives with the buttons below
     * (Clear / Invert / All), which are shared by both pages, because it is a
     * fact about THE SELECTION and the selection is one truth with two editors
     * (§ 9.5) — not a fact about the list you happen to be looking at. */
    const listWrap = el("div", "molviewer-selection-list-wrap");
    const list = el("table", "molviewer-atoms-table");
    listWrap.appendChild(list);
    clickSection.appendChild(listWrap);
    pages.selection.appendChild(clickSection);

    /* ── Picking a run, and picking a box (§ 9.5) ────────────────────────── */
    //
    /* WHERE A RUN COUNTS FROM: the last row the user clicked. That is a fact
     * about the pointer, not about the structure, so it lives here with the rest
     * of the interaction state and never enters the store — the store holds
     * WHICH ATOMS are selected, as a set, and an anchor is neither that nor
     * ordered (order is the measurement track's, § 11.6). It
     * survives a redraw because it lives in the panel's closure, not in a row. */
    let rangeAnchor = null;

    /* A RUN ADDS. Picking 1-10 and then 40-50 is the ordinary case, and a run
     * that replaced would make the second gesture undo the first; `Clear` is
     * how you start over. Both ends are inclusive, in either direction, and the
     * bulk door carries no pick trail — a run has no vertex to measure from. */
    /* THE RUN IS THE ROWS BETWEEN THEM, read off the list as drawn, never
     * arithmetic on two atom indices: `rowBoxes` is the list as the user sees
     * it, in the order they see it, so "between" means what it looks like it
     * means and nothing is invented. */
    /* WHILE THE RULER IS ON, THE LIST DOES NOT EDIT THE SELECTION (§ 11.6).
     *
     * A single click still picks — through `model.pickAtom`, which routes it to
     * the track.  The BULK gestures do not: shift-range and the drag box mean
     * "these forty atoms", and a track that holds three has nothing to do with
     * that.  Doing nothing is the only reading that keeps the user's rule true
     * — *a click in the list does not change the selection group* — since the
     * alternative is a gesture that quietly writes to the very list measuring
     * was supposed to leave alone.
     *
     * Asked once, here, so a third bulk gesture cannot be added without it. */
    const measuring = () => model.measurement.getState().active;

    /* ONE RULE FOR A PICK IN THE LIST, from a row or its tick box (§ 9.5).
     * SHIFT SELECTS THE RUN from the last row clicked to this one; with
     * nothing to count from it is an ordinary click -- an anchorless run has
     * no meaning to guess at.  An ordinary click picks through `pickAtom`,
     * which decides measuring or selecting, and becomes the next run's start. */
    const extendsRun = (e) => !!(e && e.shiftKey) && rangeAnchor !== null;
    function pickRow(atom, e) {
        if (extendsRun(e)) { selectRun(rangeAnchor, atom); return; }
        rangeAnchor = atom;
        model.pickAtom(atom);
    }

    function selectRun(fromAtom, toAtom) {
        if (measuring()) return;
        const from = rowBoxes.findIndex((e) => e.atom === fromAtom);
        const to   = rowBoxes.findIndex((e) => e.atom === toAtom);
        if (from < 0 || to < 0) return;   // a row that is no longer drawn
        const lo = Math.min(from, to);
        const hi = Math.max(from, to);
        model.selection.add(rowBoxes.slice(lo, hi + 1).map((e) => e.atom));
    }

    /* THE ROWS AS THEY ARE BUILT, so the drag box has something to hit-test
     * without asking the document to find them again. Rebuilt with the list
     * (drawList empties it), which is also what keeps a stale row out of a hit
     * after the structure changes under it. */
    const rowBoxes = [];

    /* IS THIS ONE OF THE ROW'S OWN CONTROLS? A checkbox or a label chip speaks
     * for itself and must not also start a drag. Written as a walk rather than
     * `closest` because the module should lean on the small, ordinary part of
     * the DOM: the panel is built and driven through a handful of calls, and
     * every one it adds is one more thing a host's environment has to provide. */
    function isControl(node) {
        for (let at = node; at && at !== listWrap; at = at.parentNode) {
            const tag = at.tagName;
            if (tag === "INPUT" || tag === "BUTTON" || tag === "SELECT") return true;
        }
        return false;
    }

    /* DRAG A BOX OVER THE ROWS and every row it touches is added.
     *
     * The box is drawn in the list's own coordinates so it scrolls with the
     * content, and the hit test is row-rectangle against box-rectangle — the
     * rows are the things being picked, so their boxes are what must intersect,
     * not the pointer's path.
     *
     * A drag that never leaves its starting row is a CLICK, and is left to the
     * click handler: dragging one pixel while picking a single atom must not
     * become a different gesture. */
    const offDragBox = (function wireDragBox() {
        const DRAG_FLOOR_PX = 4;          // below this, it was a click
        let startX = 0, startY = 0, dragging = false, marquee = null;

        function rowsWithin(box) {
            const hit = [];
            for (const entry of rowBoxes) {
                const r = entry.row.getBoundingClientRect();
                if (r.bottom >= box.top && r.top <= box.bottom
                    && r.right >= box.left && r.left <= box.right) {
                    hit.push(entry.atom);
                }
            }
            return hit;
        }

        listWrap.addEventListener("mousedown", (e) => {
            if (e.button !== 0) return;                    // left button only
            if (isControl(e.target)) return;
            // Refused at the START, not at the end: a box that draws itself
            // across forty rows and then does nothing reads as broken.
            if (measuring()) return;
            /* A BOX THAT OUTLIVED ITS DRAG IS SWEPT UP HERE. If the pointer
             * leaves the window mid-drag the mouseup lands somewhere else and
             * the box is left on screen, pointing at nothing. Clearing it as
             * the next drag starts costs one line and means a stray box can
             * never be more than one gesture old. */
            if (marquee) { marquee.remove(); marquee = null; }
            startX = e.clientX; startY = e.clientY; dragging = false;
            /* STOP THE BROWSER STARTING A TEXT SELECTION. Native drag-select
             * begins on mousedown, so preventing it on the first mousemove is
             * already too late — the words go blue under the box and the two
             * highlights fight. The controls are exempted above, so this takes
             * nothing away: the row is a thing you pick, not prose you read. */
            e.preventDefault();
        });

        listWrap.addEventListener("mousemove", (e) => {
            if (!e.buttons) return;
            if (!dragging) {
                if (Math.abs(e.clientX - startX) < DRAG_FLOOR_PX
                    && Math.abs(e.clientY - startY) < DRAG_FLOOR_PX) return;
                dragging = true;
                marquee = el("div", "molviewer-selection-marquee");
                listWrap.appendChild(marquee);
            }
            const wrap = listWrap.getBoundingClientRect();
            marquee.style.left   = (Math.min(startX, e.clientX) - wrap.left) + "px";
            marquee.style.top    = (Math.min(startY, e.clientY) - wrap.top
                                    + listWrap.scrollTop) + "px";
            marquee.style.width  = Math.abs(e.clientX - startX) + "px";
            marquee.style.height = Math.abs(e.clientY - startY) + "px";
        });

        /* ON THE DOCUMENT, so a drag that ends outside the list still ends
         * -- which is why it is the one listener here the panel's dispose
         * must take off: the document outlives the viewer. */
        const endDrag = (e) => {
            if (!dragging) return;
            dragging = false;
            if (marquee) { marquee.remove(); marquee = null; }
            const hit = rowsWithin({
                left:   Math.min(startX, e.clientX),
                right:  Math.max(startX, e.clientX),
                top:    Math.min(startY, e.clientY),
                bottom: Math.max(startY, e.clientY),
            });
            if (!hit.length) return;
            model.selection.add(hit);
            // The run's anchor follows the last thing the user touched.
            rangeAnchor = hit[hit.length - 1];
        };
        doc.addEventListener("mouseup", endDrag);
        return () => doc.removeEventListener("mouseup", endDrag);
    })();

    /* ── The filter page: rows, edited one at a time (§ 8.4) ─────────────── */
    const filterSection = el("div", "molviewer-filter-section");
    filterSection.setAttribute("data-fill", "");
    const rows = el("div", "molviewer-filter-rows");
    filterSection.appendChild(rows);

    const actions = el("div", "molviewer-filter-actions");
    const addRow = el("button", "molviewer-selection-add-filter-row");
    addRow.type = "button";
    addRow.textContent = "+ Add filter";
    addRow.addEventListener("click", () => model.selection.addFilter());
    actions.appendChild(addRow);
    filterSection.appendChild(actions);

    const footer = el("div", "molviewer-filter-footer");
    const combineRow = el("div", "molviewer-selection-combinator-row");
    const combine = el("select", "molviewer-selection-combinator-select");
    /* THE THIRD IS THE COMPLEMENT OF THE SECOND, and its label says the set it
     * gives rather than the operator it is: a chemist wants "everything that is
     * not the gold and not the sulfur", and reads that far faster than NOR. */
    for (const [value, label] of [["and", "Match all"],
                                  ["or", "Match any"],
                                  ["nor", "Match none"]]) {
        const option = doc.createElement("option");
        option.value = value; option.textContent = label;
        combine.appendChild(option);
    }
    combine.addEventListener("change", (e) => {
        model.selection.setCombinator(e.target.value);
    });
    combineRow.appendChild(combine);
    const apply = el("button", "molviewer-selection-apply-filter-btn");
    apply.type = "button";
    apply.textContent = "Apply filter";
    // Filter mode composes a query the user EXPLICITLY applies, and applying it
    // REPLACES the selection (§ 9.5). Nothing happens while they type.
    apply.addEventListener("click", () => model.selection.applyFilter());
    footer.appendChild(combineRow);
    footer.appendChild(apply);
    filterSection.appendChild(footer);
    /* WHEN A RULE MATCHES NOTHING, SAY SO. An empty result and never having
     * filtered leave the panel looking identical -- nothing selected -- so the
     * user is left to guess whether the rule was wrong or the button missed. */
    // The same BOX the server's notices use -- the shared findings row -- so
    // the sentence MolView writes about the filter and the sentence the server
    // writes about the box look alike because they ARE alike, not because two
    // stylesheets agree.
    const filterNote = el("ul", "issues-panel molviewer-notices");
    filterNote.hidden = true;
    filterSection.appendChild(filterNote);
    pages.selection.appendChild(filterSection);

    /* ── The click operations, and the label block ───────────────────────── */
    // A visual divider between the SELECT-side controls above and the ACT-side
    // controls below — the stylesheet's own separation of the two jobs.
    pages.selection.appendChild(el("div", "molviewer-selection-divider"));

    // Every action button takes one of the five classes the stylesheet's shared
    // base is written over. A sixth name would get no base at all: no padding,
    // no font, no baseline — which is exactly how one button ends up a different
    // size from the two beside it.
    const actionsRow = el("div", "molviewer-selection-actions-row");
    for (const [label, className, run] of [
        ["Clear",  "molviewer-selection-clear-btn", () => model.selection.clear()],
        ["Invert", "molviewer-selection-add-btn",   () => model.selection.invert(atomCount())],
        ["All",    "molviewer-selection-add-btn",   () => model.selection.all(atomCount())],
    ]) {
        const button = el("button", className);
        button.type = "button";
        button.textContent = label;
        button.addEventListener("click", run);
        actionsRow.appendChild(button);
    }
    /* Beside the buttons that change it, and after them so the eye lands on the
     * controls first and the number reads as their result. Shown on both pages
     * because the row is. */
    const count = el("div", "molviewer-selection-count");
    actionsRow.appendChild(count);
    pages.selection.appendChild(actionsRow);

    // Tagging is an EDIT (§ 9.4): a label becomes part of what an atom is and
    // travels to the calculation, so it is frozen along with the rest. MolView
    // hides the controls the gate would swallow, because a button that silently
    // does nothing is a bad answer for a user — the gate is the contract, the
    // hiding is courtesy.
    //
    // The block stacks a TARGET row over a VERB row, so the buttons do not
    // compete for width with the input. The three verbs are one action with
    // three set operations, and THE COLOUR ENCODES WHICH: blue replaces, green
    // unions, red subtracts. That is the stylesheet's semantics, not a palette
    // choice — a verb wearing the wrong one would say the wrong thing.
    const assign = el("div", "molviewer-selection-assign");

    /* THE TARGET: pick a label the structure already has, or type a new one.
     *
     * Typing a name that already exists is retyping something the structure can
     * simply be asked for — and a typo makes a SECOND label that looks like the
     * first, which is a whole extra region as far as anything downstream is
     * concerned. So the labels in play are offered, and the free-text box is
     * what you reach for only when none of them is what you meant.
     *
     * The list is read from the structure, never kept (§ 5.2): it is the names
     * `getRegions` groups by, which is the same one walk everything else reads
     * (§ 6.6). A label that stops being carried by any atom leaves the list on
     * its own, with nothing to keep in step.
     */
    const targetRow = el("div", "molviewer-selection-target-row");
    const chooser = el("select", "molviewer-selection-assign-select");
    chooser.setAttribute("aria-label", "Label to apply");
    const target = el("input", "molviewer-selection-new-label");
    target.type = "text";
    target.placeholder = "New label name";
    targetRow.appendChild(chooser);
    targetRow.appendChild(target);
    assign.appendChild(targetRow);

    /* A RESERVED NAME TYPED SAYS SO (molview.md, *Typing a reserved name is
     * allowed, and the viewer says so*): nothing refuses it -- a reserved name
     * is just a label -- but the moment what is typed matches one, the line
     * under the box says it is reserved and what it does, from the notes the
     * chooser and the chip show (`offeredEntry`). */
    const reservedSaid = el("p", "molviewer-selection-reserved-note");
    reservedSaid.hidden = true;
    assign.appendChild(reservedSaid);
    const sayReserved = () => {
        const typed = target.hidden ? "" : String(target.value || "").trim();
        const entry = typed ? offeredEntry(typed) : null;
        const note = entry ? entry.description : "";
        reservedSaid.hidden = !note;
        reservedSaid.textContent = note
            ? typed + " is a reserved name: " + note : "";
    };
    target.addEventListener("input", sayReserved);

    /* WHAT IS CHOSEN — three states, and they are three TYPES rather than three
     * strings: `undefined` before the list has been drawn, `null` for
     * "+ new label…", and a string for a label that exists.
     *
     * "+ new label…" is not a label, so it does not get a label's value.
     *
     * Held here rather than read back off the `<select>`, which is rebuilt
     * whenever the set of names changes: reading a choice off a control you are
     * about to rebuild is how a rebuild invents one (§ 8.5). */
    let chosen;
    /* A DEFAULT IS NOBODY'S CHOICE: until a person picks, the chooser follows
     * the head of the offered list -- the kind's labels arrive with the
     * structure, after the first draw at mount. */
    let pickedByPerson = false;
    const NO_NAME = "";     // the option's DOM value — a select carries strings
    // The free-text box is only in the way when an existing label is chosen.
    const showNewBox = () => { target.hidden = chosen !== null; sayReserved(); };
    chooser.addEventListener("change", () => {
        chosen = chooser.value || null;
        pickedByPerson = true;
        showNewBox();
    });

    /* WHICH NAMES ARE ON OFFER, so the list is rebuilt only when it changes.
     *
     * This is drawn from the same snapshot the atom list is, which arrives on
     * every click — and rebuilding a `<select>` under a user who has it open
     * shuts it. Same rule as the filter rows below: rebuild when the SET
     * changes, never because something else did. */
    /* EVERY LABEL A CONTROL MAY OFFER: the predefined names, then whatever this
     * structure carries that is not already among them.
     *
     * ONE answer, because two controls ask the same question -- the Assign
     * chooser and the filter's `by label` row. Reading it in two places is how
     * they come to disagree about what exists.
     *
     * Offered first and in their own order (`offeredLabels`: the kinds'
     * labels as the kind table lists them, then MolView's own, then the held
     * labels), then the
     * structure's own, sorted. § 9.5: what is worth offering is read from the structure -- the
     * predefined names are added to that reading, never instead of it. */
    const knownLabels = () => {
        const offered = offeredLabels(model.getLabelsOffered())
            .map((entry) => entry.name);
        const carried = Object.keys(model.getRegions() || {}).sort();
        return offered.concat(
            carried.filter((name) => offered.indexOf(name) < 0));
    };

    let renderedTargets = null;   // the last list of names drawn

    function drawTargets() {
        const names = knownLabels();
        /* Compare the LISTS: comparing what you already have needs no
         * separator, no encoding, and no character to reserve. */
        if (renderedTargets
            && renderedTargets.length === names.length
            && renderedTargets.every((name, at) => name === names[at])) return;
        renderedTargets = names;
        chooser.textContent = "";
        for (const name of names) {
            const option = doc.createElement("option");
            option.value = name;
            option.textContent = name;
            /* A reserved label explains itself where it is offered, not
             * only after it is applied -- the chip's note, as a hover
             * title on the chooser entry too (user, 2026-08-28: the
             * meaning and use of these labels must be clear IN the tab). */
            const entry = offeredEntry(name);
            if (entry && entry.description) {
                option.title = name + " — " + entry.description;
            }
            chooser.appendChild(option);
        }
        const fresh = doc.createElement("option");
        fresh.value = NO_NAME;
        fresh.textContent = "+ new label…";
        chooser.appendChild(fresh);

        /* KEEP WHAT WAS CHOSEN. If it is gone — the last atom carrying it just
         * had it taken off — fall back to the new-label box WITH THE NAME IN IT,
         * rather than silently landing on whichever label happens to sort first.
         * Quietly retargeting the next Assign is how a user labels the wrong
         * atoms and is never told. */
        if (chosen === undefined || !pickedByPerson) {
            chosen = names.length ? names[0] : null;
        } else if (chosen !== null && names.indexOf(chosen) < 0) {
            if (!target.value) target.value = chosen;
            chosen = null;
        }
        chooser.value = chosen === null ? NO_NAME : chosen;
        showNewBox();
    }

    const verbRow = el("div", "molviewer-selection-verb-row");
    // What the three verbs act on: the chosen label, or the typed one.
    const named = () => (chosen === null
        ? String(target.value || "").trim()
        : String(chosen || ""));
    for (const [label, className, verb] of [
        ["Assign",   "molviewer-selection-assign-btn",        "replace"],
        ["+ Add",    "molviewer-selection-add-target-btn",    "add"],
        ["− Remove", "molviewer-selection-remove-target-btn", "remove"],
    ]) {
        const button = el("button", className);
        button.type = "button";
        button.textContent = label;
        button.addEventListener("click", () => {
            const name = named();
            if (!name) return;
            model.selection.writeLabel(name, verb);
        });
        verbRow.appendChild(button);
    }
    assign.appendChild(verbRow);
    pages.selection.appendChild(assign);

    /* ── The Cell page: read-only (§ 8.1) ────────────────────────────────── */
    /* WHICH REGIME YOU ARE IN, in one sentence, above the numbers.
     *
     * The four rows answer "is this box mine?" (the `(default)` tag) and never
     * answered "is my vacuum doing anything?" -- which is the question that
     * decides whether an edit will have any effect at all. A user with a typed
     * cell can change the vacuum all day and watch nothing happen.
     *
     * structure-periodicity.md § 6.1a, matrix A: an explicit cell IS the box,
     * and demotes vacuum to reference-only. */
    const cellRegime = el("p", "molviewer-cell-regime");
    pages.cell.appendChild(cellRegime);
    const cellReadout = el("dl", "molviewer-cell-readout");
    pages.cell.appendChild(cellReadout);
    // What the server said about this box, under the numbers it is about.
    const cellNotices = el("ul", "issues-panel molviewer-notices");
    cellNotices.hidden = true;
    pages.cell.appendChild(cellNotices);

    /* ── The Metadata page (§ 8.4a) ──────────────────────────────────────
     *
     * READ THROUGH, NOT SCROLLED PAST (user, 2026-10-03: "we need a good
     * way to go through them").  A run's recorded contract and relaxation
     * were 343 lines of raw JSON -- the 150 held atoms, twice, one to a
     * line.  So the store is a tree: each entry a section that folds, its
     * line saying what it holds; a field a row; a nested block a section of
     * its own; a long list folded to its count and opened as one wrapped
     * line; a long string cut short, its whole text a hover away -- under a
     * pinned bar: a filter, expand / collapse all, the raw JSON.
     *
     * EDITED WHERE THE STRUCTURE IS SAVED (user: "we need to allow user to
     * edit it too"; "a: yes, b: yes").  On an editable viewer a field's
     * value is changed in its row, an entry added, removed, or edited as
     * JSON -- through the person's doors, `info.edit` / `info.drop`, which
     * are gated and recorded (model.js).  A read-only viewer reads only,
     * and says where to edit: its store is rebuilt at every load.
     *
     * THE RECORD HISTORY -- the run records a structure carried into the run
     * it came out of (`model/structure.md` § 2.2a) -- is drawn apart, below
     * the entries: one line each, read only, and on an editable viewer a
     * Clear asked in place, through the same person's doors.
     *
     * Every choice the person makes here -- what is folded, the filter, an
     * edit in progress -- is this page's state, kept across the repaints a
     * model change brings; the store itself is only ever read off the
     * model. */
    const INFO_CUT = 48;        // a string longer than this is cut short
    const INFO_INLINE = 8;      // a list of plain values this short is one line
    const infoClosed = new Set();     // paths of blocks the person folded
    const infoOpenLists = new Set();  // paths of long lists the person opened
    let infoRawShown = false;
    const infoHistoryOpen = new Set(); // record history entries opened
    let infoEdit = null;        // {kind: field|entry|raw|add, ...} or null
    const infoEditable = () => model.mode !== "readonly";

    const infoBar = el("div", "molviewer-info-bar");
    const infoFilter = el("input", "molviewer-filter-text molviewer-info-filter");
    infoFilter.type = "text";
    infoFilter.placeholder = "Filter fields or values";
    infoFilter.setAttribute("aria-label",
        "Filter the metadata by a field's name or its value");
    infoFilter.addEventListener("input", () => drawInfo());
    infoBar.appendChild(infoFilter);
    const infoButtons = {};
    for (const [key, label] of [["expand", "Expand all"],
                                ["collapse", "Collapse all"],
                                ["raw", "Raw JSON"], ["add", "Add entry"]]) {
        const b = el("button", "molviewer-selection-add-btn");
        b.type = "button";
        b.textContent = label;
        b.setAttribute("data-info-action", key);
        infoButtons[key] = b;
        infoBar.appendChild(b);
    }
    pages.info.appendChild(infoBar);
    const infoHint = el("p", "molviewer-info-hint");
    infoHint.textContent = "Read only here: the metadata is what the "
        + "opened file carries -- a run's, read from its files; a saved "
        + "structure's, from its sidecar.  To edit it, load the structure "
        + "on the Molbuilder tab, where it is saved.";
    pages.info.appendChild(infoHint);
    const infoError = el("p", "molviewer-info-error");
    infoError.hidden = true;
    pages.info.appendChild(infoError);
    const infoEmpty = el("p", "molviewer-info-empty");
    infoEmpty.textContent = "Nothing recorded.  Metadata is written by "
        + "the page that loaded this structure (a recorded calculation "
        + "contract, a note) and travels with the exported pair.";
    pages.info.appendChild(infoEmpty);
    const infoTree = el("div", "molviewer-info-tree");
    pages.info.appendChild(infoTree);

    const isInfoObject = (v) => v !== null && typeof v === "object"
        && !Array.isArray(v);
    const isInfoPlain = (v) => v === null || typeof v !== "object";
    const infoText = (v) => (typeof v === "string" ? v : JSON.stringify(v));
    const infoCut = (t, most = INFO_CUT) => (t.length > most
        ? t.slice(0, most - 1) + "…" : t);
    const infoKey = (segs) => JSON.stringify(segs);

    /** One line saying what a value holds: a list's count; a block's first
     *  plain fields and how many more. */
    function infoSummary(v) {
        if (Array.isArray(v)) {
            return v.length + (v.length === 1 ? " item" : " items");
        }
        if (!isInfoObject(v)) return infoCut(infoText(v));
        const keys = Object.keys(v);
        const shown = keys.filter((k) => isInfoPlain(v[k])).slice(0, 3)
            .map((k) => k + ": " + infoCut(infoText(v[k]), 24));
        const more = keys.length - shown.length;
        return shown.join(" · ")
            + (more > 0 ? (shown.length ? " · " : "") + "+" + more
               + " more" : "");
    }

    /** Does this field -- its name, its value, anything under it -- hold
     *  the filter's words? */
    function infoHit(segs, v, q) {
        if (!q) return true;
        if (segs.join(".").toLowerCase().includes(q)) return true;
        if (isInfoPlain(v)) return infoText(v).toLowerCase().includes(q);
        if (Array.isArray(v)) {
            return JSON.stringify(v).toLowerCase().includes(q);
        }
        return Object.keys(v).some((k) => infoHit(segs.concat(k), v[k], q));
    }

    function infoButton(label, run) {
        const b = el("button", "molviewer-selection-add-btn");
        b.type = "button";
        b.textContent = label;
        b.addEventListener("click", run);
        return b;
    }

    function infoSay(message) {
        infoError.textContent = message || "";
        infoError.hidden = !message;
    }

    /** The value at ``segs`` replaced, in a copy of the entry it sits in. */
    function infoWith(entry, segs, value) {
        if (!segs.length) return value;
        const out = clone(entry);
        let at = out;
        for (const s of segs.slice(0, -1)) at = at[s];
        at[segs[segs.length - 1]] = value;
        return out;
    }

    /** A field's new text, read as the value it replaces was: text stays
     *  text; anything else is JSON, or refused with the reason. */
    function infoParseField(textIn, was) {
        if (typeof was === "string") return { ok: true, value: textIn };
        try { return { ok: true, value: JSON.parse(textIn) }; }
        catch (_) {
            return { ok: false, error: "“" + textIn + "” is not JSON "
                + "-- write a number, true, false, null, or text in quotes." };
        }
    }

    /* A DOOR'S "NOTHING TO DO" KEEPS WHAT WAS TYPED (§ 6.9): nothing to
     * say, and the editor stays as it is. */
    function infoCommit(key, value) {
        if (!model.info.edit(key, value)) return false;
        infoEdit = null;
        infoSay("");
        return true;
    }

    /* THE APP'S CODE VIEW, NOT A SECOND ONE (user, 2026-10-03: "we have
     * codeview integration ... so don't reinvent the wheels"): the raw
     * store and every JSON editor here are the vendored CodeMirror through
     * its one loader (`lib/codemirror-load.js`) -- the JSON dialect, line
     * numbers, its search -- fetched the first time one opens, as the
     * projects preview and Task setup's editor fetch it.  A host repainted
     * away before the load lands gets nothing. */
    function infoCode(host, text, { readOnly, onChange }) {
        import("../codemirror-load.js").then(async ({ loadCodeMirror, modeFor }) => {
            const CM = await loadCodeMirror();
            const mode = await modeFor("metadata.json");
            if (!host.isConnected) return;
            const cm = CM(host, { value: text, mode, lineNumbers: true,
                                  lineWrapping: true, readOnly: !!readOnly,
                                  viewportMargin: Infinity });
            if (onChange) cm.on("change", () => onChange(cm.getValue()));
        }).catch((e) => {
            host.textContent = "The code view did not load: "
                + ((e && e.message) || e);
        });
        return host;
    }

    /** An editor of JSON text -- an entry, the whole store, a new entry --
     *  kept in `infoEdit`, so a repaint redraws it as it was being typed. */
    function infoEditor(state, label, apply) {
        const box = el("div", "molviewer-info-editor");
        if (state.kind === "add") {
            const name = el("input", "molviewer-filter-text");
            name.placeholder = "entry name";
            name.setAttribute("aria-label", "The new entry's name");
            name.value = state.key || "";
            name.addEventListener("input", () => { state.key = name.value; });
            box.appendChild(name);
        }
        const code = el("div", "molviewer-info-code");
        code.setAttribute("aria-label", label);
        box.appendChild(infoCode(code, state.text, {
            onChange: (text) => { state.text = text; } }));
        const row = el("div", "molviewer-selection-actions-row");
        row.appendChild(infoButton("Apply", apply));
        row.appendChild(infoButton("Cancel", () => {
            infoEdit = null;
            infoSay("");
            drawInfo();
        }));
        box.appendChild(row);
        return box;
    }

    function infoRow(segs, name, v, q, top) {
        const row = el("div", "molviewer-info-row");
        row.setAttribute("data-path", segs.join("."));
        const label = el("span", "molviewer-info-field");
        label.textContent = name;
        row.appendChild(label);
        if (Array.isArray(v) && (v.length > INFO_INLINE
                                 || !v.every(isInfoPlain))) {
            const fold = el("details", "molviewer-info-items-fold");
            const k = infoKey(segs);
            fold.open = !!q || infoOpenLists.has(k);
            fold.addEventListener("toggle", () => {
                if (fold.open) infoOpenLists.add(k);
                else infoOpenLists.delete(k);
            });
            const head = el("summary");
            head.textContent = infoSummary(v);
            fold.appendChild(head);
            const items = el("div", "molviewer-info-items");
            items.textContent = v.every(isInfoPlain)
                ? v.map(infoText).join(", ") : JSON.stringify(v, null, 1);
            fold.appendChild(items);
            row.appendChild(fold);
            return row;
        }
        const editing = infoEdit && infoEdit.kind === "field"
            && infoKey(infoEdit.segs) === infoKey(segs);
        if (editing) {
            const input = el("input", "molviewer-filter-text molviewer-info-input");
            input.value = infoEdit.text;
            input.setAttribute("aria-label", "New value of " + segs.join("."));
            input.addEventListener("input", () => { infoEdit.text = input.value; });
            input.addEventListener("keydown", (ev) => {
                if (ev.key === "Escape") {
                    infoEdit = null;
                    infoSay("");
                    drawInfo();
                } else if (ev.key === "Enter") {
                    ev.preventDefault();
                    const read = infoParseField(input.value, v);
                    if (!read.ok) { infoSay(read.error); return; }
                    const store = model.info.get();
                    infoCommit(top, infoWith(store[top], segs.slice(1),
                                             read.value));
                    drawInfo();
                }
            });
            row.appendChild(input);
            // Focus lands in the field being edited, after it is placed.
            Promise.resolve().then(() => input.focus());
            return row;
        }
        const full = Array.isArray(v) ? "[" + v.map(infoText).join(", ") + "]"
                                      : infoText(v);
        const value = el("span", "molviewer-info-value");
        value.textContent = infoCut(full);
        if (full.length > INFO_CUT) value.title = full;
        if (infoEditable() && top != null && !Array.isArray(v)) {
            value.setAttribute("data-editable", "");
            value.setAttribute("role", "button");
            value.tabIndex = 0;
            value.title = (value.title ? value.title + "\n\n" : "")
                + "Click to change";
            const begin = () => {
                infoEdit = { kind: "field", segs, top,
                             text: typeof v === "string" ? v : infoText(v) };
                infoSay("");
                drawInfo();
            };
            value.addEventListener("click", begin);
            value.addEventListener("keydown", (ev) => {
                if (ev.key === "Enter" || ev.key === " ") {
                    ev.preventDefault();
                    begin();
                }
            });
        }
        row.appendChild(value);
        return row;
    }

    function infoBlock(segs, name, v, q, top) {
        const block = el("details", segs.length === 1 ? "molviewer-info-entry"
                                                      : "molviewer-info-block");
        block.setAttribute("data-path", segs.join("."));
        const k = infoKey(segs);
        block.open = !!q || !infoClosed.has(k);
        block.addEventListener("toggle", () => {
            if (block.open) infoClosed.delete(k);
            else infoClosed.add(k);
        });
        const head = el("summary", "molviewer-info-head");
        const keyEl = el("span", "molviewer-info-key");
        keyEl.textContent = name;
        const sum = el("span", "molviewer-info-sum");
        sum.textContent = infoSummary(v);
        head.appendChild(keyEl);
        head.appendChild(sum);
        block.appendChild(head);
        const body = el("div", "molviewer-info-fields");
        if (isInfoObject(v)) {
            for (const field of Object.keys(v)) {
                const at = segs.concat(field);
                if (q && !infoHit(at, v[field], q)) continue;
                body.appendChild(isInfoObject(v[field])
                    ? infoBlock(at, field, v[field], q, top)
                    : infoRow(at, field, v[field], q, top));
            }
        } else {
            body.appendChild(infoRow(segs, "value", v, q, top));
        }
        block.appendChild(body);
        return block;
    }

    /** An entry's own actions: edit it as JSON, remove it -- the removal
     *  asked once in place, never through a browser dialog. */
    function infoEntryActions(key, v) {
        const row = el("div", "molviewer-selection-actions-row molviewer-info-actions");
        row.appendChild(infoButton("Edit as JSON", () => {
            infoEdit = { kind: "entry", key, text: JSON.stringify(v, null, 2) };
            infoSay("");
            drawInfo();
        }));
        row.appendChild(infoAsked("Remove", "Remove “" + key + "”?", () => {
            model.info.drop(key);
            infoSay("");
        }));
        return row;
    }

    /** A control asked once, in place, never through a browser dialog: the
     *  button `label` becomes `question` with Yes and No. */
    function infoAsked(label, question, yes) {
        const button = infoButton(label, () => button.replaceWith(ask));
        const ask = el("span", "molviewer-info-ask");
        ask.appendChild(doc.createTextNode(question + " "));
        ask.appendChild(infoButton("Yes", yes));
        ask.appendChild(infoButton("No", () => drawInfo()));
        return button;
    }

    /** A section's heading, the page's own: its name and what it holds. */
    function infoHeading(name, holds) {
        const head = el("div", "molviewer-info-head");
        const key = el("span", "molviewer-info-key");
        key.textContent = name;
        const sum = el("span", "molviewer-info-sum");
        sum.textContent = holds;
        head.appendChild(key);
        head.appendChild(sum);
        return head;
    }

    /** THE RECORD HISTORY (§ 8.4a; `model/structure.md` § 2.2a): the run
     *  records the structure carried into the run it came out of, drawn
     *  apart from the entries -- one line each, oldest first (`lines`, the
     *  translator's read): which record, why it left and when, from which
     *  run (the whole line its hover), opening to the record as it was, read
     *  only; on an editable viewer a Clear naming its record, asked in
     *  place.  A line whose own words hold the filter shows its record
     *  whole; what the filter opens is not the person's folding. */
    function infoHistory(lines, q, editable) {
        const box = el("div", "molviewer-info-entry");
        box.setAttribute("data-info-history", "");
        box.appendChild(infoHeading("Record history",
                                    "the run records it carried into a run"));
        lines.forEach((line, at) => {
            const segs = [RECORD_HISTORY, String(at)];
            const words = [line.why, line.leftAt, line.source]
                .filter(Boolean).join(" · ");
            const ownHit = !!q && ((line.record || "") + " " + words)
                .toLowerCase().includes(q);
            if (q && !ownHit && !(line.value && infoHit(segs, line.value, q))) {
                return;
            }
            const block = infoBlock(segs, line.record || "record",
                                    line.value || {}, ownHit ? "" : q, null);
            // Folded until opened: a record is long, its line says enough.
            const k = infoKey(segs);
            block.open = !!q || infoHistoryOpen.has(k);
            block.addEventListener("toggle", () => {
                if (q) return;
                if (block.open) infoHistoryOpen.add(k);
                else infoHistoryOpen.delete(k);
            });
            const said = block.querySelector(".molviewer-info-sum");
            said.textContent = words;
            said.title = words;
            // Its Clear under its line, outside the fold.
            const item = el("div", "molviewer-info-history-item");
            item.setAttribute("data-history-at", String(at));
            item.appendChild(block);
            if (editable) item.appendChild(infoHistoryActions(line, at));
            box.appendChild(item);
        });
        return box;
    }

    function infoHistoryActions(line, at) {
        const row = el("div", "molviewer-selection-actions-row molviewer-info-actions");
        row.appendChild(infoAsked(
            "Clear", "Clear “" + (line.record || "record") + "” from the history?",
            () => {
                const kept = historyCleared(model.info.get(), at);
                // Every line folded again: what was open sat at a place
                // the clearing moved.
                infoHistoryOpen.clear();
                if (kept) model.info.edit(RECORD_HISTORY, kept);
                else model.info.drop(RECORD_HISTORY);
                infoSay("");
            }));
        return row;
    }

    function drawInfo() {
        const store = (model.info && typeof model.info.get === "function")
            ? model.info.get() : {};
        // The record history has a section of its own; a store whose key
        // holds something else shows it as the entry it is.
        const history = recordHistoryOf(store);
        const keys = Object.keys(store)
            .filter((k) => !(history && k === RECORD_HISTORY)).sort();
        drawCustomized();
        /* The presence dot, the Cell tab's own idiom (data-has-content
         * shares the notice dot's drawing): something IS recorded here --
         * an `info` entry or a named value -- visible from whichever page
         * you are on. */
        const tab = tabInputs.info && tabInputs.info.parentNode;
        if (tab) {
            if (keys.length || history || custHasRows()) {
                tab.setAttribute("data-has-content", "1");
            } else tab.removeAttribute("data-has-content");
        }
        const editable = infoEditable();
        // An edit in progress belongs to an editable viewer -- and to an
        // entry that is still there.
        if (!editable) infoEdit = null;
        else if (infoEdit && (infoEdit.kind === "field" || infoEdit.kind === "entry")
                 && !((infoEdit.top || infoEdit.key) in store)) infoEdit = null;
        infoHint.hidden = editable;
        // Nothing loaded: an entry has no structure to describe (§ 9.4: a
        // control that would do nothing is not offered).
        infoButtons.add.hidden = !editable || model.getElements() === null;
        infoButtons.expand.hidden = infoButtons.collapse.hidden = infoRawShown;
        infoFilter.hidden = infoRawShown;
        infoButtons.raw.setAttribute("aria-pressed", infoRawShown ? "true" : "false");
        infoEmpty.hidden = keys.length > 0 || !!history || !!infoEdit
            || custHasRows();
        infoTree.textContent = "";

        if (infoEdit && infoEdit.kind === "add") {
            infoTree.appendChild(infoEditor(infoEdit, "The new entry's value, as JSON or text", () => {
                const name = (infoEdit.key || "").trim();
                if (!name) { infoSay("Name the new entry."); return; }
                if (name in model.info.get()) {
                    infoSay("“" + name + "” is already an entry -- "
                            + "edit it instead.");
                    return;
                }
                let value;
                try { value = JSON.parse(infoEdit.text); }
                catch (_) { value = infoEdit.text; }      // plain text is text
                infoCommit(name, value);
                drawInfo();
            }));
        }
        if (infoRawShown) {
            if (infoEdit && infoEdit.kind === "raw") {
                infoTree.appendChild(infoEditor(infoEdit, "The whole store, as JSON", () => {
                    let next;
                    try { next = JSON.parse(infoEdit.text); }
                    catch (e) { infoSay("Not applied -- not JSON: " + e.message); return; }
                    if (!isInfoObject(next)) {
                        infoSay("Not applied -- the store is a JSON object "
                                + "of entries, {\"name\": value, ...}.");
                        return;
                    }
                    const now = model.info.get();
                    /* ONE EDIT, ONE POINT (§ 8.4a, § 11.2): its drops and
                     * edits are bracketed, so one point lands, carrying the
                     * settled store, and one Retract takes the whole edit
                     * back. */
                    let done = true;
                    model.beginChange();
                    try {
                        for (const k of Object.keys(now)) {
                            if (!(k in next)) done = model.info.drop(k) && done;
                        }
                        for (const k of Object.keys(next)) {
                            if (!(k in now) || JSON.stringify(now[k])
                                    !== JSON.stringify(next[k])) {
                                done = model.info.edit(k, next[k]) && done;
                            }
                        }
                    } finally {
                        model.endChange();
                    }
                    if (!done) return;      // nothing to do (§ 6.9): as typed
                    infoEdit = null;
                    infoSay("");
                    drawInfo();
                }));
            } else {
                const code = el("div", "molviewer-info-code");
                code.setAttribute("aria-label", "The whole store, as JSON");
                infoTree.appendChild(infoCode(code, JSON.stringify(store, null, 2),
                                              { readOnly: true }));
                if (editable) {
                    const row = el("div", "molviewer-selection-actions-row");
                    row.appendChild(infoButton("Edit as JSON", () => {
                        infoEdit = { kind: "raw", text: JSON.stringify(store, null, 2) };
                        infoSay("");
                        drawInfo();
                    }));
                    infoTree.appendChild(row);
                }
            }
            return;
        }
        const q = String(infoFilter.value || "").trim().toLowerCase();
        let shown = 0;
        for (const key of keys) {
            if (q && !infoHit([key], store[key], q)) continue;
            shown += 1;
            if (infoEdit && infoEdit.kind === "entry" && infoEdit.key === key) {
                const block = el("div", "molviewer-info-entry");
                const head = el("div", "molviewer-info-head");
                const keyEl = el("span", "molviewer-info-key");
                keyEl.textContent = key;
                head.appendChild(keyEl);
                block.appendChild(head);
                block.appendChild(infoEditor(infoEdit, "The entry " + key + ", as JSON", () => {
                    let value;
                    try { value = JSON.parse(infoEdit.text); }
                    catch (e) { infoSay("Not applied -- not JSON: " + e.message); return; }
                    infoCommit(key, value);
                    drawInfo();
                }));
                infoTree.appendChild(block);
                continue;
            }
            const block = infoBlock([key], key, store[key], q, key);
            if (editable) block.appendChild(infoEntryActions(key, store[key]));
            infoTree.appendChild(block);
        }
        if (history) {
            const drawn = infoHistory(history, q, editable);
            if (drawn.querySelector("[data-history-at]")) {
                shown += 1;
                infoTree.appendChild(drawn);
            }
        }
        if (q && !shown) {
            const none = el("p", "molviewer-info-empty");
            none.textContent = "No field or value holds “" + q + "”.";
            infoTree.appendChild(none);
        }
    }

    infoButtons.expand.addEventListener("click", () => {
        infoClosed.clear();
        const store = model.info.get();
        const lists = (segs, v) => {
            if (Array.isArray(v)) infoOpenLists.add(infoKey(segs));
            else if (isInfoObject(v)) {
                for (const k of Object.keys(v)) lists(segs.concat(k), v[k]);
            }
        };
        for (const k of Object.keys(store)) lists([k], store[k]);
        // The record history's lines, and the lists inside their records.
        (recordHistoryOf(store) || []).forEach((line, at) => {
            const segs = [RECORD_HISTORY, String(at)];
            infoHistoryOpen.add(infoKey(segs));
            for (const f of Object.keys(line.value || {})) {
                lists(segs.concat(f), line.value[f]);
            }
        });
        drawInfo();
    });
    infoButtons.collapse.addEventListener("click", () => {
        infoOpenLists.clear();
        const store = model.info.get();
        const blocks = (segs, v) => {
            if (!isInfoObject(v)) return;
            infoClosed.add(infoKey(segs));
            for (const k of Object.keys(v)) blocks(segs.concat(k), v[k]);
        };
        for (const k of Object.keys(store)) {
            infoClosed.add(infoKey([k]));
            blocks([k], store[k]);
        }
        infoHistoryOpen.clear();
        (recordHistoryOf(store) || []).forEach((line, at) => {
            if (line.value) blocks([RECORD_HISTORY, String(at)], line.value);
        });
        drawInfo();
    });
    infoButtons.raw.addEventListener("click", () => {
        infoRawShown = !infoRawShown;
        if (infoEdit && infoEdit.kind === "raw") infoEdit = null;
        infoSay("");
        drawInfo();
    });
    infoButtons.add.addEventListener("click", () => {
        infoEdit = { kind: "add", key: "", text: "" };
        infoRawShown = false;
        infoSay("");
        drawInfo();
    });

    /* ── The Customized section (§ 8.4a; `model/structure.md` § 2.2d) ─────
     *
     * The structure's named values, and -- on a structure of several frames
     * -- the DISPLAYED frame's, following the frame bar: a frame change
     * redraws this section alone (§ 6.4).  A row IS the structure, so it is
     * written through the person's doors, `customized.set` / `remove`, gated
     * and recorded (model.js), on a viewer that saves its structure; every
     * other viewer reads only.  A frame set's rows are written by what made
     * the set, never here. */
    const custBox = el("div", "molviewer-info-custom");
    pages.info.appendChild(custBox);
    let custAdding = null;      // {name, value, unit, note, frame} or null

    const custHasRows = () => {
        const at = model.currentFrame();
        return model.customized.list().length > 0
            || (model.frameCount() > 0 && model.customized.list(at).length > 0);
    };

    /** What the person typed, as the value it means: true / false, a
     *  number, or the text itself. */
    function custValue(text) {
        const s = String(text).trim();
        if (s === "true" || s === "false") return s === "true";
        if (s !== "" && Number.isFinite(Number(s))) return Number(s);
        return s;
    }

    function custRows(rows, frame, editable) {
        const list = el("div", "molviewer-info-fields");
        for (const row of rows) {
            const line = el("div", "molviewer-info-row");
            line.setAttribute("data-row", row.name);
            const label = el("span", "molviewer-info-field");
            label.textContent = row.name;
            line.appendChild(label);
            const value = el("span", "molviewer-info-value");
            // NO UNIT FOR THE DIMENSIONLESS "1", the unit a count, an index,
            // a fraction or a flag states (model/structure.md § 2.2d).
            value.textContent = String(row.value)
                + (row.unit && row.unit !== "1" ? " " + row.unit : "");
            if (row.note) value.title = row.note;
            line.appendChild(value);
            if (editable) {
                line.appendChild(infoButton("Remove", () => {
                    model.customized.remove(row.name, { frame: frame });
                    infoSay("");
                }));
            }
            list.appendChild(line);
        }
        return list;
    }

    function custAddForm(count) {
        const box = el("div", "molviewer-info-editor");
        const field = (key, label) => {
            const input = el("input", "molviewer-filter-text");
            input.placeholder = label;
            input.setAttribute("aria-label", "The named value's " + label);
            input.value = custAdding[key] || "";
            input.addEventListener("input", () => { custAdding[key] = input.value; });
            box.appendChild(input);
            return input;
        };
        const first = field("name", "name");
        field("value", "value");
        // THE UNIT RULE IN THE FIELD'S OWN WORDS (model/structure.md
        // § 2.2d): blank where the name ends in its unit, else stated --
        // Apply names a row that breaks it.
        field("unit", "unit (1 for a count; blank if the name ends in it)");
        field("note", "note (optional)");
        if (count > 0) {
            const which = el("select", "molviewer-filter-text");
            which.setAttribute("aria-label", "Whose value it is");
            for (const [v, text] of [["", "the structure's"],
                                     ["frame", "this frame's"]]) {
                const o = doc.createElement("option");
                o.value = v;
                o.textContent = text;
                which.appendChild(o);
            }
            which.value = custAdding.frame ? "frame" : "";
            which.addEventListener("change", () => {
                custAdding.frame = which.value === "frame";
            });
            box.appendChild(which);
        }
        const row = el("div", "molviewer-selection-actions-row");
        row.appendChild(infoButton("Apply", async () => {
            // THE FORM AS CLICKED: the server is asked before anything is
            // set, so a second click or a Cancel may land meanwhile -- the
            // answer is for this form, and only while it is still open.
            const adding = custAdding;
            if (!adding) return;
            const frame = adding.frame ? model.currentFrame() : undefined;
            let done;
            try {
                // THE ROW AS THE SERVER MAKES IT (model/structure.md § 2.2d):
                // written into the structure on screen, every rule of a
                // named value asked there, or its refusal said here, where
                // the person made it -- then set as answered.
                const made = await model.customized.made(
                    String(adding.name || "").trim(),
                    custValue(adding.value || ""),
                    { unit: adding.unit || null, note: adding.note || null,
                      frame: frame });
                if (custAdding !== adding) return;   // cancelled, or applied
                done = model.customized.set(made.name, made.value,
                                     { unit: made.unit || null,
                                       note: made.note || null,
                                       frame: frame });
            } catch (e) {
                if (custAdding !== adding) return;
                infoSay("Not applied -- " + ((e && e.message) || e));
                return;
            }
            if (!done) return;      // nothing to do (§ 6.9): the form as typed
            custAdding = null;
            infoSay("");
            drawCustomized();
        }));
        row.appendChild(infoButton("Cancel", () => {
            custAdding = null;
            infoSay("");
            drawCustomized();
        }));
        box.appendChild(row);
        Promise.resolve().then(() => first.focus());
        return box;
    }

    function drawCustomized() {
        custBox.textContent = "";
        const count = model.frameCount();
        const at = model.currentFrame();
        const own = model.customized.list();
        const mine = count ? model.customized.list(at) : [];
        const editable = infoEditable();
        if (!editable) custAdding = null;
        if (!own.length && !mine.length && !editable) return;

        const block = el("div", "molviewer-info-entry");
        block.appendChild(infoHeading("Customized",
                                      "named values this structure carries"));
        if (own.length) block.appendChild(custRows(own, undefined, editable));
        if (mine.length || count > 1) {
            const sub = el("div", "molviewer-info-head");
            const t = el("span", "molviewer-info-key");
            // Counted from 1, as the frame bar counts -- the one
            // translation (§ 11.5).
            t.textContent = count > 1 ? "Frame " + toDisplay(at) + " of " + count
                                      : "This frame";
            sub.appendChild(t);
            block.appendChild(sub);
            if (mine.length) block.appendChild(custRows(mine, at, editable));
        }
        if (editable && model.getElements() !== null) {
            if (custAdding) block.appendChild(custAddForm(count));
            else {
                const row = el("div", "molviewer-selection-actions-row");
                row.appendChild(infoButton("Add a named value", () => {
                    custAdding = { name: "", value: "", unit: "", note: "",
                                   frame: false };
                    infoSay("");
                    drawCustomized();
                }));
                block.appendChild(row);
            }
        }
        custBox.appendChild(block);
    }
    const offCustFrame = model.onFrameChange(() => drawCustomized());

    function atomCount() {
        const atoms = model.getAtoms();
        return atoms ? atoms.length : 0;
    }

    /* ── Drawing, from ONE snapshot (§ 8.4) ──────────────────────────────── */
    function draw(state) {
        // The editor decides which body shows; the selection is untouched by it.
        clickSection.hidden = state.mode !== "click";
        filterSection.hidden = state.mode !== "filter";
        for (const key of Object.keys(modeInputs)) {
            modeInputs[key].checked = state.mode === key;
        }
        combine.value = state.combinator;

        /* Drawn from the snapshot like everything else here: the store records
         * what the last apply found, and clears it the moment a row or the
         * combinator changes, so this can never show a stale answer to a
         * question the user has since edited. */
        const filterOutcome = state.filterOutcome;
        const matchedNothing = !!filterOutcome && filterOutcome.matched === 0;
        /* A REFUSED FILTER SAYS WHY, in the server's words (§ 6.9): a failed
         * filter and one that matched nothing must not look alike. */
        drawNotices(filterNote, filterOutcome && filterOutcome.refused ? [{
            severity: "warn",
            message: filterOutcome.refused,
        }] : matchedNothing ? [{
            severity: "warn",
            message: filterOutcome.isolateNotInEffect
                ? "No atoms matched this filter, so nothing is selected. "
                  + "“Show selected only” is still on, and the whole "
                  + "structure is shown while nothing is selected."
                : "No atoms matched this filter, so nothing is selected.",
        }] : []);

        drawList(state);
        drawRows(state);
        drawTargets();
        /* Read back from where it lives, like every other control here (§ 8.5).
         * The model owns the set's lifetime (§ 6.8), so a line that is gone is
         * gone because the fact is, not because something here remembered to
         * remove it. */
        /* EACH NOTICE GOES WHERE ITS SUBJECT IS, and it says its own subject
         * (§ 6.8). A message about the box is drawn beside the box, on the page
         * a user would go to in order to change it; everything else is drawn
         * here, above the tabs, where it shows on either page.
         *
         * Written as "not cell" rather than a list of accepted subjects,
         * because a list has to be extended every time a notice gains a new
         * one, and the failure when somebody forgets is SILENT: the server
         * checks, the answer carries the verdict, and this line drops it. */
        drawNotices(panelNotices, notFor("cell"));
        markPageWithNotices();
        // A read-only viewer does not show the controls the gate would swallow.
        assign.hidden = model.mode === "readonly";
    }

    /* ONE ROW PER ATOM: a checkbox, the atom's facts, and the labels it carries
     * as chips you can take off (§ 6.2's three facts — element, labels, residue
     * — are exactly these columns).
     *
     * The checkbox is what makes the list a list of things you TICK. The row
     * stays clickable too, because a row is a bigger target than a box, and both
     * go through the same one write (§ 9.5) — so neither is a second answer.
     */
    function cell(className, text) {
        const node = el("td", className);
        node.textContent = text;
        return node;
    }

    /* A LABEL CHIP, with the × that takes it off THIS atom.
     *
     * Removing one label from one atom is a change to the structure like any
     * other, so it goes through the same door with the same gate (§ 9.4) — it
     * simply names the atom instead of letting the door default to the
     * selection. That is why it can be offered per row without the user first
     * having to select the atom, and why what they had selected is not disturbed.
     *
     * In a read-only viewer the × is not drawn at all: the gate would swallow
     * it, and a control that silently does nothing is a bad answer for a user
     * (§ 9.4). The chip itself stays — reading the labels is not an edit.
     */
    function labelTag(name, atomIndex) {
        /* A RESERVED LABEL READS DIFFERENTLY, and each one differently from the
         * others (§ 6.6). It is stored, filtered and applied exactly like any
         * other label — the chip is the only thing that changes — because
         * something downstream knows what it means and a user is owed that
         * before they tag atoms with one by accident. `frozen_atoms` and
         * `L-electrode` do very different things to a calculation, so one shared
         * "reserved" colour would say only that they are both special.
         *
         * The description rides on the chip, which is as far as the viewer goes:
         * it CARRIES what the list says and acts on none of it. */
        const entry = offeredEntry(name);
        const tone = entry ? TONE_CLASS[entry.tone] : null;
        const tag = el("span", tone
            ? "molviewer-selection-tag " + tone
            : "molviewer-selection-tag molviewer-label-region");
        if (entry && entry.description) {
            // A HELD LABEL, as the one list states it (`offeredLabels`):
            // its sentence says what it does.
            tag.title = entry.held
                ? name + " — " + entry.description
                : entry.served
                    ? name + " — a label a calculation reads: "
                        + entry.description
                    : name + " — a name MolView offers: " + entry.description;
        }
        const text = el("span");
        text.textContent = name;
        tag.appendChild(text);
        if (model.mode === "readonly") return tag;
        const strip = el("button", "molviewer-selection-tag-remove");
        strip.type = "button";
        strip.textContent = "×";
        // 1-based on screen, through the one translation (§ 11.5).
        strip.title = "Remove " + name + " from atom #" + toDisplay(atomIndex);
        strip.setAttribute("aria-label", strip.title);
        strip.addEventListener("click", (e) => {
            // The row is clickable; taking a label off is not also a selection.
            e.stopPropagation();
            model.selection.writeLabel(name, "remove", [atomIndex]);
        });
        tag.appendChild(strip);
        return tag;
    }

    function drawList(state) {
        const atoms = model.getAtoms();
        count.textContent = atoms
            ? state.selection.length + " of " + atoms.length + " selected"
            : "";
        list.textContent = "";
        // Emptied WITH the list: a row that is gone must not still be hittable,
        // and a hit on a detached row would name an atom that may not exist.
        rowBoxes.length = 0;
        if (!atoms) return;
        const picked = new Set(state.selection);
        for (const atom of atoms) {
            const row = doc.createElement("tr");
            if (picked.has(atom.index)) row.className = "molviewer-is-selected";

            const checkCell = el("td", "molviewer-atoms-column-check");
            const check = doc.createElement("input");
            check.type = "checkbox";
            check.checked = picked.has(atom.index);
            check.setAttribute("aria-label",
                               "Select atom #" + toDisplay(atom.index));
            /* THE TICK BOX IS PART OF THE ROW, and picks as the row does
             * (`pickRow`) -- read on `click`, which carries the shift key
             * where `change` does not.  While measuring, or for a run, the
             * flip is stopped (which suppresses `change`), and the redraw
             * puts every box where the selection says -- a line here that
             * set the tick would be a second opinion about what is selected
             * (§ 8.4). */
            check.addEventListener("click", (e) => {
                if (!measuring() && !extendsRun(e)) return;
                e.preventDefault();
                e.stopPropagation();
                pickRow(atom.index, e);
            });
            check.addEventListener("change", (e) => {
                // The row's own handler would toggle it straight back.
                e.stopPropagation();
                pickRow(atom.index, e);
            });
            checkCell.appendChild(check);
            row.appendChild(checkCell);

            // 1-based on screen, through the one translation (§ 11.5).
            row.appendChild(cell("molviewer-atoms-column-idx", String(toDisplay(atom.index))));
            row.appendChild(cell("molviewer-atoms-column-el", atom.element || ""));
            row.appendChild(cell("molviewer-atoms-column-res", atom.residue || ""));

            const labels = el("td", "molviewer-atoms-column-labels");
            for (const name of atom.labels) {
                labels.appendChild(labelTag(name, atom.index));
            }
            row.appendChild(labels);

            row.addEventListener("click", (e) => {
                // The controls inside the row speak for themselves.
                if (e.target === check) return;
                pickRow(atom.index, e);
            });
            rowBoxes.push({ atom: atom.index, row: row });   // for the drag box
            list.appendChild(row);
        }
    }

    /* HOW MANY ROWS ARE ON SCREEN, so a change to what is IN one does not
     * rebuild them all.
     *
     * Every keystroke reaches `updateFilter` and the store hands back a
     * snapshot; rebuilding the rows then would destroy the very input the user
     * is typing in, caret and all. § 8.4 has the store take a filter A ROW AT A
     * TIME exactly so this cannot happen.
     *
     * The rows are rebuilt only when the SET of them changes — added, removed,
     * or the panel is drawing them for the first time. A change to a row's
     * contents needs no rebuild: the control the user typed into already holds
     * what they typed, and writing it back would move the caret to the end. */
    let renderedRows = null;

    function drawRows(state) {
        /* REBUILD ON THE SET *AND* ON EACH ROW'S KIND: `by label` carries a
         * chooser instead of the free-text box. Re-kinding a row leaves the
         * count unchanged, so a count-only guard would leave the old control in
         * place and the user typing into a box the rule no longer uses.
         *
         * A row's VALUE is still not a reason to rebuild -- that is the caret
         * bug above, and the control the user typed into already holds it. */
        /* ...AND, WHILE A ROW IS `by label`, ON THE LABELS ON OFFER: its
         * chooser is built from `knownLabels()`, which a structure's
         * arrival or an Assign changes -- the kind's labels arrive after
         * the first draw at mount -- and the Assign chooser beside it
         * follows the same list (molview.md, *Where a label can be
         * chosen*). */
        const shape = state.filters.map((f) => f.kind);
        if (shape.indexOf("by_label") >= 0) {
            shape.push(...knownLabels().map((name) => "label:" + name));
        }
        if (renderedRows
            && renderedRows.length === shape.length
            && renderedRows.every((kind, at) => kind === shape[at])) return;
        renderedRows = shape;
        rows.textContent = "";
        if (!state.filters.length) {
            const empty = el("div", "molviewer-filter-empty");
            empty.textContent = "No filters yet.";
            rows.appendChild(empty);
            return;
        }
        state.filters.forEach((filter, at) => {
            const row = el("div", "molviewer-filter-row");

            const kind = el("select", "molviewer-filter-kind");
            // The row kinds the store builds a rule from, in their order
            // (`FILTER_ROWS`), so the menu offers no kind without one.
            for (const row of FILTER_ROWS) {
                const option = doc.createElement("option");
                option.value = row.kind; option.textContent = row.label;
                kind.appendChild(option);
            }
            kind.value = filter.kind;
            kind.addEventListener("change", (e) => {
                model.selection.updateFilter(at, { kind: e.target.value });
            });

            /* BY LABEL OFFERS THE DEFINED NAMES, and only those. A label that
             * does not exist matches nothing, so a free-text box here can only
             * ever produce an empty selection and a user wondering why -- and it
             * is the second place a name gets retyped into a near-duplicate.
             * The other three rules stay free text: an element symbol, an index
             * range and a residue name are typed, not chosen. */
            let value;
            if (filter.kind === "by_label") {
                value = el("select", "molviewer-filter-text");
                /* A ROW THAT HAS NOT BEEN FILLED IN SAYS SO. A fresh row -- and
                 * a row just switched to this kind -- holds no value, and a rule
                 * with no value is skipped, exactly like an empty text box on
                 * the other three kinds. Selecting the first label instead would
                 * make a choice on the user's behalf and show a filter that is
                 * not the one being applied. */
                if (!filter.value) {
                    const unset = doc.createElement("option");
                    unset.value = "";
                    unset.textContent = "Choose a label…";
                    value.appendChild(unset);
                }
                for (const name of knownLabels()) {
                    const option = doc.createElement("option");
                    option.value = name;
                    option.textContent = name;
                    value.appendChild(option);
                }
                /* A row carrying a name no longer defined keeps it visible
                 * rather than silently becoming the first option -- the rule the
                 * user wrote is still what the row says it is. */
                if (filter.value && knownLabels().indexOf(filter.value) < 0) {
                    const stale = doc.createElement("option");
                    stale.value = filter.value;
                    stale.textContent = filter.value;
                    value.appendChild(stale);
                }
                value.value = filter.value || "";
                value.addEventListener("change", (e) => {
                    model.selection.updateFilter(at, { value: e.target.value });
                });
            } else {
                value = el("input", "molviewer-filter-text");
                value.type = "text";
                value.value = filter.value;
                value.addEventListener("input", (e) => {
                    model.selection.updateFilter(at, { value: e.target.value });
                });
            }

            const remove = el("button", "molviewer-filter-remove");
            remove.type = "button";
            remove.textContent = "×";
            remove.setAttribute("aria-label", "Remove this filter");
            remove.addEventListener("click", () => model.selection.removeFilter(at));

            row.appendChild(kind);
            row.appendChild(value);
            row.appendChild(remove);
            rows.appendChild(row);
        });
    }

    /* ── The Cell page (§ 8.1): the resolved periodicity, and what is DERIVED ──
     *
     * WHY EACH ROW SAYS WHETHER IT IS A DEFAULT.  The four values are shown as
     * they will actually be used (§ 9.3's main way in), and three of the four
     * can be values MolView never received: a structure with no explicit cell is
     * shown the box resolved from its vacuum, an unset origin is shown the
     * corner the box is drawn from, and neither came from the user. Showing a
     * lattice with no way to tell it apart from one the user set is how somebody
     * comes to believe they fixed a cell they never fixed -- and then wonders why
     * widening the vacuum moved it.
     *
     * THE DEFAULT RULE IS DIFFERENT FOR EACH ROW, which is why this cannot be
     * one test against null:
     *
     *   Lattice   default when there is no explicit `cell` -- the box shown is
     *             then bbox + 2*vacuum on each isolated axis, resolved server
     *             side (model/structure-periodicity.md § 4).
     *   Origin    never "(default)": it says which origin it is in its own
     *             words, (Automatic) when the structure states no offset and
     *             (fixed) when it states one (§ 10.3).
     *   Axes      default when unset OR every axis is `isolated` -- a fresh
     *             molecule loads all-isolated, and that is still the default
     *             configuration rather than a choice somebody made.
     *   Vacuum    default when there is no explicit `vacuum`. The row then
     *             shows the RESOLVED gap (3 A per side on each isolated axis),
     *             which is the number the box was actually built from.
     *
     * `Axes` is value-based: all-isolated really is a value judgement, not an
     * absence.
     */
    /* ONE WAY A NOTICE IS DRAWN, because the Cell page and the panel line show
     * the same thing in two places and two renderers would drift.
     *
     * The server's words and the server's level, verbatim: MolView reports what
     * it was told. Rewording a warning here would put a second author on it, and
     * the message carries numbers -- clearances, axes -- that only the server
     * computed. */
    /* THE TWO CUTS OF THE ONE LIST. A notice with no subject is nobody's in
     * particular, so it lands in the general place -- which is also what an
     * older server that has not learned to say `about` produces, and that
     * answer stays readable rather than disappearing. */
    /* Function declarations, not consts: `showPage` runs during assembly, below
     * the tab bar and far above this line, and a const would still be in its
     * dead zone when it did. */
    function onlyFor(subject) {
        return (model.getNotices() || []).filter((n) => n.about === subject);
    }
    function notFor(subject) {
        return (model.getNotices() || []).filter((n) => n.about !== subject);
    }

    /* A MESSAGE ON THE PAGE YOU ARE NOT LOOKING AT STILL HAS TO REACH YOU.
     *
     * Putting a cell notice beside the cell is right -- that is where it can be
     * acted on -- but a structure loaded from the Selection page would then
     * warn into a page nobody is on. So the tab says there is something there:
     * the mark is on the TAB, which is visible from either page, and the words
     * stay where they can be used. Cleared when the page is opened, because by
     * then it has been seen -- and it stays cleared for what was read: the
     * same notices coming back are not news, and any other set raises it. */
    function markPageWithNotices() {
        const onCell = onlyFor("cell");
        const said = JSON.stringify(onCell);
        if (!pages.cell.hidden) seenOnCell = said;
        const waiting = onCell.length > 0 && said !== seenOnCell;
        const tab = tabInputs.cell && tabInputs.cell.parentNode;
        if (!tab) return;
        const show = waiting && pages.cell.hidden;
        if (show) tab.setAttribute("data-has-notices", "1");
        else tab.removeAttribute("data-has-notices");
    }

    /* NOTICES ARE FINDINGS, so they are drawn by the module that draws
     * findings -- `lib/validation-findings.js`, `science/validation.md` § 4.1
     * R2's one channel into the UI.
     *
     * DEPENDING DOWNWARD IS NOT A BREACH OF § 4.  That rule says nothing
     * outside MolView is importable but the entry point, and that a mount needs
     * only a host and a workspace door -- it is about this module's public
     * surface and what must be injected, not a vow to reimplement every shared
     * concern.  MolView already depends on the app's palette
     * (`--molviewer-*` tokens resolve to `--error`, `--warn`, `--accent`);
     * this is the same dependency one layer up, and it goes the right way: a
     * viewer reaching down to a presentation module, never sideways to another
     * viewer and never back up.
     *
     * The router degrades to exactly what is wanted here: with no `formScope`
     * and no `fieldIds` there are no cards to route to, so every row lands in
     * the panel it was given, in server order, and the module owns the empty
     * case (it hides the box) as well as the full one. */
    function drawNotices(into, list) {
        renderFindings(list || [], { panel: into });
    }

    function drawCell() {
        cellReadout.textContent = "";
        // THE CELL AS IT WILL BE USED (§ 9.3's main way in), under the names the
        // whole system uses for it -- beside the RAW values, which is how each
        // row knows whether what it shows was given or derived.
        const cell = model.getUnitCellInfo();
        const rawCell = model.getUnitCell();
        const rawAxes = model.getAxisKind();
        const rawVacuum = model.getVacuum();

        const vector = (v) => (Array.isArray(v)
            ? v.map((n) => Number(n).toFixed(3)).join(", ") : "—");
        const isolatedEverywhere = (a) => Array.isArray(a)
            && a.length && a.every((k) => k === "isolated");

        /* THE REGIME, said before the numbers.  `rawCell` is the whole test:
         * a cell the structure itself states IS the box (matrix A), and
         * everything else follows from that one fact. */
        const manual = !!rawCell;
        cellRegime.textContent = manual
            ? "The box is an explicit cell — vacuum is not used."
            : "The box is worked out from the molecule, your vacuum and the "
              + "axis kinds.";

        /* WHAT EACH ROW DOES, not what it is.  Kept as
         * `title` so it is there on hover without spending four lines of a
         * narrow panel on prose. */
        const HINT = {
            Lattice: "The box the calculation runs in. Type one to fix it; "
                   + "leave it and it is worked out from the molecule, the "
                   + "vacuum and the axis kinds.",
            Origin:  "Where the box starts -- the corner every engine is "
                   + "handed at (0, 0, 0). Automatic: "
                   + ORIGIN_SAID.automatic.meaning + ". Fixed: "
                   + ORIGIN_SAID.fixed.meaning + ".",
            Axes:    "periodic repeats forever · isolated is a molecule in a "
                   + "box · transport is a device length. Vacuum applies to "
                   + "isolated axes only.",
            Vacuum:  "The empty gap left on each side of the molecule when the "
                   + "box is worked out — so the gap between the molecule and "
                   + "its periodic image is twice this. Ignored when you have "
                   + "typed a lattice. Too little lets the molecule feel its "
                   + "own images: left blank, the box's notice says what it "
                   + "chose; typed, the calculation's checks say when it is "
                   + "too little.",
        };

        const origin = originSaid(model);
        for (const [label, value, isDefault, inert, said] of [
            // THE LATTICE IS SHOWN, not summarised: reporting it is the page's
            // whole job.
            ["Lattice", matrixText(cell.cell), !rawCell, false],
            // THE ORIGIN SAYS WHICH IT IS (§ 10.3), its tag in its own words.
            ["Origin",  vector(cell.box_corner), false, false, origin],
            ["Axes",    Array.isArray(cell.axis_kind)
                            ? cell.axis_kind.join(" · ") : "—",
                        !rawAxes || isolatedEverywhere(rawAxes), false],
            // INERT IN THE MANUAL REGIME.  The number is still shown -- it is
            // what the structure says -- but marked as not reaching the
            // calculation, so nobody edits it expecting the box to move.
            ["Vacuum",  vector(cell.vacuum), !rawVacuum, manual],
        ]) {
            const term = doc.createElement("dt");
            term.className = "molviewer-selection-mini-label";
            term.textContent = label;
            if (HINT[label]) term.title = HINT[label];
            const detail = doc.createElement("dd");
            detail.className = "molviewer-cell-value"
                + (inert ? " molviewer-cell-value--inert" : "");
            detail.textContent = value;
            if (inert) {
                const note = el("span", "molviewer-cell-inert-tag");
                note.textContent = " — not used";
                detail.appendChild(note);
            }
            if (isDefault) {
                const tag = el("span", "molviewer-cell-default-tag");
                tag.textContent = " (default)";
                tag.title = "derived, not set on this structure";
                detail.appendChild(tag);
            }
            if (said) {
                const tag = el("span", "molviewer-cell-default-tag");
                tag.textContent = " (" + said.name + ")";
                tag.title = said.meaning;
                detail.appendChild(tag);
            }
            cellReadout.appendChild(term);
            cellReadout.appendChild(detail);
        }
        /* UNDER THE ROWS THEY ARE ABOUT (§ 6.8). A cell warning names an axis
         * and a clearance; those numbers are the four rows above it, so this is
         * where the user is already looking, having just typed one of them. */
        drawNotices(cellNotices, onlyFor("cell"));
    }

    /* The 3x3 as three rows of three, at a fixed precision so the columns line
     * up and a small change is visible between redraws. `—` when the structure
     * has no box at all, which is a real answer and not a missing one. */
    function matrixText(m) {
        if (!Array.isArray(m) || m.length !== 3) return "—";
        return m.map((row) => (Array.isArray(row) ? row : [])
            .map((n) => Number(n).toFixed(3)).join("  ")).join("\n");
    }

    const offSelection = model.selection.subscribe(draw);
    const offData = model.subscribe(() => {
        draw(model.selection.getState());
        drawCell();
        drawInfo();
        drawOrder();
    });
    drawCell();
    drawInfo();
    drawOrder();

    card.panel.appendChild(root);

    return {
        dispose() {
            offSelection(); offData(); offCustFrame(); offDragBox();
            try { root.remove(); } catch (_) {}
        },
    };
}
