/* Validation findings — THE presentation channel for scientific findings.
 *
 * MODULE: lib/validation-findings (classic IIFE; publishes
 * ``molbuilder.validationFindings``).  Takes the ``issues[]`` array any
 * validating endpoint returns and puts every entry on screen.
 *
 * USED BY: the structure-optimization tab (SIESTA + PySCF panels), the
 * transport tab, the spectra tab/inspector, the Task setup tab, MolView's
 * notices, the Modify tab's slab panel (the lattice measurement's notes), the
 * Modify Cell op-tab's box check and the Molbuilder save's reminder (the box's
 * findings that atoms lie outside the cell), and the five builder panels (a build's notices, through `panel-deps.js`).
 * Nothing else renders a finding.
 *
 * WHY THIS EXISTS (contract R2, docs/science/validation.md § 4.1): one
 * renderer, so no surface drops, re-orders or re-styles a finding.
 *
 * The contract's rules are the module's behaviour, with no knob to opt out:
 *
 *   R3 nothing is dropped.  An unroutable finding (no card, or a card the
 *      form did not draw) goes to the residual panel.  ``render`` returns the
 *      counts it actually wrote, and ``total`` always equals ``issues.length``.
 *   R4 severity means one thing.  One row vocabulary
 *      (``li.issue-item[data-severity]``, styled once in page-shell.css --
 *      the sheet EVERY page loads, because this module draws for every
 *      surface and /results loads no form sheet);
 *      an unrecognised or missing severity renders as ``info`` — never dropped.
 *      Server order is preserved (validate() emits geometry, then config, then
 *      engine checks — a documented deterministic order).
 *
 * Surface:
 *
 *   const summary = molbuilder.validationFindings.render(issues, {
 *       panel:     <element>,   // the row parent AND visibility owner
 *       formScope: <element>,   // optional: searched for .card-issues panels
 *                  // -- or a list of them, the parts one form is drawn
 *                  // in (the Spectrum tab's two shared parts and an
 *                  // engine's own, form-schema.md § 1.3)
 *       fieldIds:  {mesh_cutoff: "p-mesh-cutoff", ...},  // optional
 *                  // -- or, when one form holds several stages' controls
 *                  // (the transport tab's rungs), keyed by stage first:
 *                  // {device: {max_scf_iter: "t-device-max-scf-iter"}};
 *                  // the finding's `stage` picks its own tab's map.  A
 *                  // `where` outside `config.` (`task.bias`) is looked up
 *                  // whole, and its id may name the control's own row.
 *       emptyText: "No issues yet.",  // optional: shown instead of hiding
 *       reveal:    true,        // optional: bring the first error into view
 *                                // -- a Send's refusal, not a live check
 *   });
 *   // summary = {total, residual, byCard: {<card>: n},
 *   //            byField: {<where>: n}, counts: {error, warn, info}}
 *
 * PLACEMENT, most specific first: beside the CONTROL when
 * ``fieldIds`` names it and the form rendered it; else on its CARD; else the
 * residual panel.  Each step is strictly less specific than the last, so a
 * finding never sits further from its field than it has to.  Omit ``fieldIds``
 * and it is card, then residual.
 *
 *   molbuilder.validationFindings.clear({panel, formScope});
 *
 * ``panel`` and ``formScope`` are ELEMENTS, not ids: the spectra inspector
 * mounts inside a subtree and resolves its own ids against that root, so this
 * module must never reach for ``document`` itself.
 */
/* TWO DELIVERY FORMS, ONE IMPLEMENTATION.
 *
 * This module is imported two ways, because its consumers are two kinds of
 * code and neither should have to become the other to reuse it:
 *
 *   * `import { render } from "/static/lib/validation-findings.js"` -- an ES
 *     module declaring a dependency, which is how `lib/molview/` reaches it.
 *     MolView may depend on this module; what it may NOT do is take it off a
 *     global, because `web/molview.md` § 4 is "nothing it needs comes from a
 *     global" and mounting a viewer must publish nothing.
 *   * `molbuilder.validationFindings` -- the namespace, for the classic
 *     scripts that cannot `import` at all (`lib/spectra/core.js`,
 *     `lib/transport/core.js`, `structure-optimization/viewer.js`).  All
 *     three read it at CALL time
 *     inside a handler, so the module being deferred costs them nothing.
 *
 * THE NAMESPACE IS PUBLISHED BY A SECOND FILE, `validation-findings-global.js`,
 * and not by this one.  A module that registers itself on `window` makes every
 * importer publish, which breaches § 4:
 * importing a renderer must not add a name to the app's namespace.  So the
 * registration is an entry point of its own, and a page that wants the
 * namespace loads that instead.
 *
 * The body stays inside its function rather than being unwrapped to module
 * scope, and the two exports below are the very functions the namespace hands
 * out -- one implementation, no chance of the forms drifting.
 *
 * The argument is `globalThis`, not `this`: at the top level of an ES module
 * `this` is `undefined`.  `root` is read for
 * the `document` a caller's panel cannot supply. */
const _module = (function (root) {
    "use strict";

    var SEVERITIES = ["error", "warn", "info"];

    function _severityOf(issue) {
        // R4: coerce, never drop.  An unknown severity is still a finding.
        var s = issue && issue.severity;
        return (SEVERITIES.indexOf(s) !== -1) ? s : "info";
    }

    // One row shape for every surface (page-shell.css owns the styling).
    function _row(doc, issue) {
        var li = doc.createElement("li");
        li.className = "issue-item";
        li.setAttribute("data-severity", _severityOf(issue));
        // ``where`` is the STABLE identifier (contract R1): the row's name for
        // a page or a test to bind to, never words on the page.
        if (issue && issue.where) li.setAttribute("data-where", issue.where);
        var msg = doc.createElement("span");
        msg.className = "issue-msg";
        var words = (issue && issue.message) || "";
        var dom = (root.molbuilder || {}).dom;
        if (dom) msg.appendChild(dom.codeWords(words));
        else msg.textContent = words;
        li.appendChild(msg);
        return li;
    }

    /* A form's scope as the list of the elements it is drawn in: one
     * element, or the parts a caller names. */
    function _scopes(formScope) {
        if (!formScope) return [];
        var list = Array.isArray(formScope) ? formScope : [formScope];
        return list.filter(function (e) { return e && e.querySelectorAll; });
    }

    function _all(formScope, selector) {
        var out = [];
        _scopes(formScope).forEach(function (e) {
            var found = e.querySelectorAll(selector) || [];
            for (var i = 0; i < found.length; i++) out.push(found[i]);
        });
        return out;
    }

    function _cardPanels(formScope) {
        var out = {};
        _all(formScope, ".card-issues[data-card]").forEach(function (p) {
            out[String(p.getAttribute("data-card"))] = p;
        });
        return out;
    }

    function _emptyPanel(el) {
        if (!el) return;
        while (el.firstChild) el.removeChild(el.firstChild);
    }

    /* The control a finding is ABOUT, when we can name it.
     *
     * A card is the right neighbourhood and the wrong address.  "Effective
     * core potential is ignored without ECP atoms" sitting in a list at the
     * bottom of a card with twenty controls makes the reader hunt for the one
     * it means -- and a finding about a field whose card is unknown falls all
     * the way to the residual panel.
     *
     * ``fieldIds`` maps a config field NAME to the DOM id the form gave it,
     * and the caller builds it from THE SAME SCHEMA IT RENDERED FROM.  That
     * matters: deriving the id here by rewriting ``config.mesh_cutoff`` into
     * ``p-mesh-cutoff`` would be a second implementation of a rule the schema
     * already answers, and it would be wrong for every field whose id
     * is not its dashed name.
     *
     * Returns the ``.schema-field`` wrapper, not the input: a finding belongs
     * beside the whole control -- label, unit, help -- not inside its box.
     */
    function _fieldAnchor(formScope, issue, fieldIds) {
        if (!formScope || !fieldIds) return null;
        var where = (issue && issue.where) || "";
        if (!where) return null;
        var ids = fieldIds;
        // ONE FORM, SEVERAL STAGES' CONTROLS: the map is keyed by stage
        // first, and the finding's `stage` picks its own tab's ids.
        var stage = issue && issue.stage;
        if (stage && ids[stage] && typeof ids[stage] === "object") {
            ids = ids[stage];
        }
        // `config.frozen_atoms` and friends can carry a sub-path; the FIELD is
        // the first segment, which is what the schema names.  Any other
        // `where` (`task.bias`) is the key itself.
        var name = where.indexOf("config.") === 0
            ? where.slice("config.".length).split(".")[0] : where;
        var id = ids[name];
        if (typeof id !== "string" || !id) return null;
        var sel = "#" + root.CSS.escape(id);
        var input = null;
        _scopes(formScope).some(function (e) {
            input = e.querySelector(sel);
            return !!input;
        });
        if (!input) return null;
        // The whole control -- label, unit, help -- when the schema rendered
        // it; the element itself when the id names the control's own row.
        return (input.closest && input.closest(".schema-field")) || input;
    }

    /* The <ul> beside one control, created on demand. */
    function _fieldPanel(doc, anchor) {
        var ul = anchor.querySelector(":scope > .field-issues");
        if (!ul) {
            ul = doc.createElement("ul");
            ul.className = "issues-panel field-issues";
            anchor.appendChild(ul);
        }
        return ul;
    }

    function clear(opts) {
        opts = opts || {};
        var panels = _cardPanels(opts.formScope);
        // Clear the CARDS FIRST and unconditionally, so a missing residual
        // panel never leaves stale card findings up.
        Object.keys(panels).forEach(function (role) {
            _emptyPanel(panels[role]);
            panels[role].hidden = true;
        });
        // Per-field lists are REMOVED, not emptied: they are created on demand
        // beside a control, so an empty one left behind is a gap in the layout
        // under every field that ever had a finding.
        if (opts.formScope) {
            var stale = _all(opts.formScope, ".field-issues");
            for (var s = 0; s < stale.length; s++) {
                // Detach when the node knows its parent, empty it when it does
                // not.  Both leave no stale row, and the second is what a DOM
                // that implements only part of the interface can do -- the
                // module already refuses to reach for `document` for the same
                // reason (the spectra inspector mounts inside a subtree).
                var node = stale[s];
                if (node.parentNode && node.parentNode.removeChild) {
                    node.parentNode.removeChild(node);
                } else {
                    _emptyPanel(node);
                }
            }
        }
        if (opts.panel) {
            _emptyPanel(opts.panel);
            opts.panel.hidden = true;
        }
    }

    function render(issues, opts) {
        opts = opts || {};
        var panel = opts.panel || null;
        var list = (issues || []).filter(Boolean);
        var doc = (panel && panel.ownerDocument) || root.document;
        var summary = {
            total: list.length, residual: 0, byCard: {}, byField: {},
            counts: { error: 0, warn: 0, info: 0 },
        };

        clear({ panel: panel, formScope: opts.formScope });

        var panels = _cardPanels(opts.formScope);
        if (!list.length) {
            if (panel && opts.emptyText) {
                var empty = doc.createElement("li");
                empty.className = "issues-empty";
                empty.textContent = opts.emptyText;
                panel.appendChild(empty);
                panel.hidden = false;
            }
            return summary;
        }

        // ONE pass over the FINDINGS (not over the panels): iterating panels
        // would silently drop a finding whose card was not drawn.
        list.forEach(function (issue) {
            summary.counts[_severityOf(issue)] += 1;
            var card = issue && issue.card;
            // BESIDE THE CONTROL first, the card second, the residual panel
            // last.  Each fallback is strictly less specific than the one
            // before it, so a finding never moves further from its field than
            // it has to -- and one whose field is not on the page still lands
            // on the right card rather than at the bottom.
            var anchor = _fieldAnchor(opts.formScope, issue, opts.fieldIds);
            if (anchor) {
                _fieldPanel(doc, anchor).appendChild(_row(doc, issue));
                summary.byField[String(issue.where)] =
                    (summary.byField[String(issue.where)] || 0) + 1;
                if (card) {
                    summary.byCard[String(card)] =
                        (summary.byCard[String(card)] || 0) + 1;
                }
                return;
            }
            var target = (card && panels[String(card)]) || null;
            if (target) {
                target.appendChild(_row(doc, issue));
                target.hidden = false;
                summary.byCard[String(card)] =
                    (summary.byCard[String(card)] || 0) + 1;
                return;
            }
            if (!panel) return;      // nowhere to put it; counted, not silent
            panel.appendChild(_row(doc, issue));
            summary.residual += 1;
        });
        if (panel) {
            if (summary.residual) {
                panel.hidden = false;
            } else if (opts.emptyText) {
                // Every finding landed on a card: say so rather than leaving a
                // blank region.
                var note = doc.createElement("li");
                note.className = "issues-empty";
                note.textContent = opts.emptyText;
                panel.appendChild(note);
                panel.hidden = false;
            } else {
                panel.hidden = true;
            }
        }
        // BROUGHT INTO VIEW, when asked: a Send's refusal names a field the
        // person may have scrolled past (the pseudopotential folder sits in
        // the first card, plan § 5w K20) -- the form first, beside its
        // control, then the residual panel.  A live check never asks.
        if (opts.reveal) {
            var scopes = _scopes(opts.formScope).concat([panel]);
            for (var k = 0; k < scopes.length; k++) {
                var first = scopes[k] && scopes[k].querySelector
                    && scopes[k].querySelector(
                        ".issue-item[data-severity='error']");
                if (first && first.scrollIntoView) {
                    // A FOLDED CARD IS OPENED FIRST: a form folds the
                    // groups a stage does not own, and a row scrolled to
                    // inside a closed <details> is not in view.
                    var fold = first.closest ? first.closest("details") : null;
                    while (fold) {
                        fold.open = true;
                        fold = fold.parentElement
                            ? fold.parentElement.closest("details") : null;
                    }
                    first.scrollIntoView({ block: "center" });
                    break;
                }
            }
        }
        return summary;
    }

    /** AN OUTCOME AND THE NOTICES THAT CAME WITH IT, on one status line
     *  (`tabs.md` § 6 step 4): ``{text, tone}`` -- the outcome's sentence,
     *  then each notice's words verbatim, in the tone of the most severe
     *  (R4: severity means the same everywhere -- an error's or a warning's
     *  own, an ``info`` notice the outcome's ``tone``, never raised or
     *  lowered).  The one composer every save, load and upload line asks. */
    function outcome(sentence, notices, tone) {
        var heard = (Array.isArray(notices) ? notices : []).filter(
            function (n) { return n && n.message; });
        return {
            text: [sentence].concat(heard.map(function (n) {
                return n.message; })).join("  "),
            tone: toneOf(heard, tone),
        };
    }

    /** THE TONE OF A LINE THAT CARRIES NOTICES: the most severe one's -- an
     *  error's, a warning's -- else ``tone``, the line's own (R4: a notice
     *  never raises or lowers a line past its own severity).  Asked by
     *  :func:`outcome`, and by a line that says the notices in words of its
     *  own (the hand-over's count). */
    function toneOf(notices, tone) {
        var worst = null;
        (Array.isArray(notices) ? notices : []).forEach(function (n) {
            if (!n) return;
            if (n.severity === "error") worst = "error";
            else if (n.severity === "warn" && worst !== "error") worst = "warn";
        });
        return worst || tone || null;
    }

    /** WHAT AN ACTION'S LINE SAYS OF ITS ANSWER: the notices but the
     *  structure's conditions -- the rows the server marked
     *  ``condition: true`` where it composed the answer (`web/molview.md`
     *  § 6.8).  An editable viewer draws those, and drops them at the edit
     *  that ends them; a line that said them too would go on saying them
     *  after (`web/tabs.md` § 2, R2a).  Read by the mark, never by the
     *  words or the id. */
    function withoutConditions(notices) {
        return (Array.isArray(notices) ? notices : []).filter(
            function (n) { return n && n.condition !== true; });
    }

    return { render: render, clear: clear, outcome: outcome,
             toneOf: toneOf, withoutConditions: withoutConditions };
})(typeof window !== "undefined" ? window : globalThis);

export const render = _module.render;
export const clear = _module.clear;
export const outcome = _module.outcome;
export const toneOf = _module.toneOf;
export const withoutConditions = _module.withoutConditions;
