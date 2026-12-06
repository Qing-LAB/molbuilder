/* Schema-driven form rendering for the Build tab.
 *
 * Consumes the JSON schema produced by the server-side
 * ``molbuilder.web.blueprints._shared.catalogue_to_form_schema``
 * (GET /api/build/schema/<engine>, GET /api/transport/schema) and
 * renders an HTML form
 * inside a container element, then later collects the user's
 * values back into a flat object whose keys match the dataclass
 * field names.
 *
 * Public API (via window.molbuilder.formSchema) -- nine calls, the whole
 * list and what each guarantees in form-schema.md § 3; showPoints,
 * heldValues and setValues are described there:
 *
 *   * renderForm(container, schema) -- replaces container's
 *     contents with a stack of <fieldset> sections holding the
 *     schema's fields.  Each input's id matches schema field.id
 *     (typically "<prefix>-<field-name>").
 *
 *   * collectForm(container, schema) -- what the form HOLDS, one entry
 *     per field: ``{kgrid: [4,4,1], mesh_cutoff: null, ...}``.  A blank is
 *     ``null`` -- not chosen (form-schema.md § 1.1).  A value that will not
 *     read as its type is refused: it throws an Error naming the field
 *     (``err.field``), a fractional count included.  A field the rung
 *     fixes (``locked``, echoed read-only) is never collected.  An
 *     optional third argument names the fields to read, and only those.
 *
 *   * diffFromDefaults(container, schema) -- which fields hold a value
 *     that is not the kind's default, as ``[{name, label, current,
 *     recommended, current_words, recommended_words, unit, help}]`` (the
 *     key ``recommended`` holds that default; each ``_words`` is the value
 *     as the form says it -- a switch on / off, a choice its words, its
 *     unit -- "(empty)" for an empty one).  A blank field is skipped (the
 *     default already applies), and so is a field with no default; there
 *     is nothing to reset either to.
 *
 *   * fetchSchema(engine, {calculation}) -- thin wrapper around
 *     GET /api/build/schema/<engine> that throws on error and
 *     returns the schema body.
 *
 *   * fields(schemas) -- every field of one schema or several, in the
 *     order they are drawn: the one walk of a schema's sections, which a
 *     page asks for a field's label, id or locked value.
 *
 *   * fieldIds(schemas) -- ``{field name: the id it is drawn under}``
 *     over one schema or several: the map a page places a finding by and
 *     knows a field by.  The id is the server's (form-schema.md § 1), read
 *     from the schema and never derived.
 *
 * Kinds handled (the server's are `_shared.py::control_for`'s):
 *
 *   checkbox    : <input type=checkbox>
 *   int         : <input type=number step=1>          (with null option if optional)
 *   number      : <input type=number step=any>        (with null option if optional)
 *   text        : <input type=text>                   (pattern= attribute respected)
 *   select      : <select> with one <option> per choice
 *                 (with null option if optional)
 *   tri-select  : <select> auto / true / false        (Optional[bool])
 *   int-triple  : three <input type=number step=1>    (Tuple[int,int,int], e.g. kgrid)
 *   float-triple : three <input type=number step=any> (Tuple[float,float,float],
 *                  e.g. kgrid_displacement — 0.5 must survive)
 *
 * A list is a `text` box holding a comma-separated value, which the
 * server parses back.
 *
 * The renderer never invents a kind; if the server adds a new
 * one we fall through to a plain text input and log a warning so
 * the missing case surfaces at integration time rather than
 * silently producing a broken control.
 */
(function (root) {
    "use strict";

    /* ---------- internal helpers ---------- */

    function el(tag, attrs, ...children) {
        const e = document.createElement(tag);
        if (attrs) {
            for (const k in attrs) {
                // Defense in depth: refuse keys that would set an
                // event-handler attribute (onclick / onerror / ...)
                // or open a code-injection sink (innerHTML /
                // outerHTML / srcdoc).  All current callers pass
                // hardcoded keys like "id", "type", "value" -- the
                // refusal here is a tripwire for future misuse.
                if (/^on/i.test(k)
                        || k === "innerHTML"
                        || k === "outerHTML"
                        || k === "srcdoc") {
                    console.error(
                        "[form-schema.el] refusing dangerous attr key: "
                        + k
                    );
                    continue;
                }
                if (k === "class") {
                    e.className = attrs[k];
                } else if (k === "for") {
                    e.setAttribute("for", attrs[k]);
                } else if (k in e) {
                    // direct DOM property where supported (avoids
                    // attribute / property mismatch for booleans like
                    // .disabled and .checked).
                    e[k] = attrs[k];
                } else {
                    e.setAttribute(k, attrs[k]);
                }
            }
        }
        for (const c of children) {
            if (c == null) continue;
            e.appendChild(
                typeof c === "string" ? document.createTextNode(c) : c
            );
        }
        return e;
    }

    function labelText(f) {
        return f.unit ? `${f.label} (${f.unit})` : f.label;
    }

    /**
     * Render the source-of-truth engine-keyword tag next to a label,
     * if the field carries an ``engine_key`` from the schema.  The
     * tag is the actual keyword (or block name) the field writes
     * into the generated input file -- gives the user a direct map
     * from UI to generated script to the engine's manual + error
     * messages.  Skipped when ``engine_key`` matches ``label`` (the
     * label IS already the keyword, e.g. "MeshCutoff") to avoid
     * duplicate noise.  Returns null when no tag is warranted.
     */
    function engineKeyBadge(f) {
        const key = (f.engine_key || "").trim();
        if (!key) return null;
        const lbl = (f.label || "").trim();
        // Skip the badge when the label IS the keyword.  Two forms
        // count as "is the keyword" -- (a) exact match
        // ("MeshCutoff") and (b) match with a unit suffix
        // ("MeshCutoff (Ry)"), because a label may carry its unit.
        const lblBare = lbl.replace(/\s*\([^)]*\)\s*$/, "").trim();
        if (key.toLowerCase() === lbl.toLowerCase()) return null;
        if (key.toLowerCase() === lblBare.toLowerCase()) return null;
        const code = document.createElement("code");
        code.className = "schema-engine-key";
        // ``(molbuilder ...)`` markers tell the user "no engine equivalent
        // -- this knob only affects molbuilder's preprocessing / wrapper
        // / filename".  Tag with a class so the stylesheet can render
        // them differently (dashed border, muted text) and the user
        // doesn't go looking for them in the SIESTA / PySCF manual.
        if (key.startsWith("(molbuilder")) {
            code.classList.add("is-molbuilder-only");
            code.title = "molbuilder-only knob -- no engine keyword";
        } else {
            code.title = "Writes this keyword into the generated input file";
        }
        code.textContent = key;
        return code;
    }

    /* ---------- one field state (form-schema.md § 1.1, plan § 5w K7) ----
     *
     * A field HOLDS a value only where the surface is drawn from the
     * calculation's template and edits it -- the transport tab's shared
     * panel: the template's value, named by its source.  Everywhere else --
     * a new calculation's form, a rung's tab of overrides -- it holds what
     * the person gives it, and nothing until they do.
     *
     * A BLANK FIELD IS NOT CHOSEN, and its hint is what then applies: on a
     * surface of overrides the template's value, with whose it is; an
     * optional item's own blank (its `null_label`, "(auto)"); else the
     * kind's default.  Never the first choice of a list, never a zero in a
     * triple, never an unticked box -- a value the person did not choose is
     * never presented as if they had. */
    function fieldState(f, ctx) {
        const has = (v) => v !== undefined && v !== null;
        // A field the rung fixes shows the rung's answer and no hint: the
        // bias, answered point by point, shows none rather than a number.
        if (f.locked) return { drawn: f.locked.value, hint: null, hintKind: "" };
        const drawn = !ctx.overrides && has(f.value) ? f.value : null;
        if (ctx.overrides && has(f.value)) {
            return { drawn: drawn, hint: f.value, hintKind: "template" };
        }
        if (f.optional) return { drawn: drawn, hint: null, hintKind: "optional" };
        if (has(f.default)) {
            return { drawn: drawn, hint: f.default, hintKind: "default" };
        }
        return { drawn: drawn, hint: null, hintKind: "" };
    }

    /** A value as a person reads it -- a mesh as "4, 4, 1", a box as on/off,
     *  a choice as its words (`choice_labels`). */
    function show(v, f) {
        const unit = f.unit ? " " + f.unit : "";
        if (Array.isArray(v)) return v.join(", ") + unit;
        if (v === true) return "on";
        if (v === false) return "off";
        const words = f.choice_labels || {};
        if (words[String(v)] !== undefined) return words[String(v)];
        return String(v) + unit;
    }

    /** The words a source is said in -- the schema's, never a copy. */
    function said(ctx, source) { return ctx.words[source || "unrecorded"] || ""; }

    /** What a blank field says: not chosen, and what then applies. */
    function blankWords(f, st, ctx) {
        const then = st.hintKind === "template"
                ? show(st.hint, f) + " " + said(ctx, f.source)
            : st.hintKind === "optional" ? f.null_label
            : st.hintKind === "default" && show(st.hint, f)
                // ...said by where it comes from, the server's words
                // (`default_words`, `form-schema.md` § 1.1).
                ? (f.default_words || "default") + ": " + show(st.hint, f)
            : "";
        return [said(ctx, "default"), then].filter(Boolean).join(" \u00b7 ");
    }

    /** The hint inside a box: what applies when it stays blank. */
    function placeholderOf(f, st) {
        if (Array.isArray(st.hint)) return st.hint.join(", ");
        if (st.hint !== null) return String(st.hint);
        return f.optional ? f.null_label : "";
    }

    function makeNumber(f, isInt, st) {
        // type=number with step=any handles both ints and floats.
        // step=1 for ints so browser spinners go in integer steps.
        const inp = el("input", {
            id:   f.id,
            type: "number",
            step: isInt ? "1" : (f.step || "any"),
        });
        if (f.min !== undefined) inp.min = f.min;
        if (f.max !== undefined) inp.max = f.max;
        inp.value = st.drawn !== null ? String(st.drawn) : "";
        inp.placeholder = placeholderOf(f, st);
        return inp;
    }

    function makeSelect(f, st, ctx) {
        const sel = el("select", { id: f.id });
        // THE BLANK OPTION, first and always: not chosen.  An optional
        // item's blank is its own answer and says so (`null_label`, which
        // every optional item states); any other says what then applies.
        sel.appendChild(el("option", { value: "" },
            f.optional ? f.null_label : "(" + blankWords(f, st, ctx) + ")"));
        let picked = false;
        // A CHOICE READS AS ITS WORDS where the catalogue gives them
        // (`choice_labels`); its value is the choice itself.
        const words = f.choice_labels || {};
        for (const c of f.choices) {
            const opt = el("option", { value: String(c) },
                           words[String(c)] || String(c));
            if (st.drawn !== null && c === st.drawn) {
                opt.selected = true;
                picked = true;
            }
            sel.appendChild(opt);
        }
        // A VALUE THIS KIND DOES NOT OFFER is shown as itself, marked: a
        // select with no option for it shows another one instead, and the
        // form would say a value nobody holds (`engines/template.md` § 6.3a).
        if (st.drawn !== null && !picked) {
            const opt = el("option", { value: String(st.drawn) },
                           String(st.drawn) + " (not offered here)");
            opt.selected = true;
            sel.appendChild(opt);
        }
        if (st.drawn === null) sel.value = "";
        return sel;
    }

    function makeTriSelect(f, st) {
        // Optional[bool] tri-state: auto/true/false, where "auto" is the
        // item's own blank (None), said in its own words (`null_label`).
        const sel = el("select", { id: f.id });
        const now = st.drawn === true ? "true"
                  : st.drawn === false ? "false" : "auto";
        // ...and on / off in the server's words for a switch
        // (`template.value_labels`, `choice_labels`), as the forms and
        // Task setup's cells say it.
        const words = f.choice_labels || {};
        const said = { auto: f.null_label, true: words.true,
                       false: words.false };
        for (const c of f.choices) {       // ["auto", "true", "false"]
            const opt = el("option", { value: c }, said[c]);
            if (c === now) opt.selected = true;
            sel.appendChild(opt);
        }
        return sel;
    }

    function makeCheckbox(f, st) {
        // An unticked box SAYS "off", so a box nobody answered is drawn
        // INDETERMINATE -- the checkbox's own blank -- and the first click
        // answers it.
        const box = el("input", { id: f.id, type: "checkbox" });
        if (st.drawn === null) box.indeterminate = true;
        else box.checked = Boolean(st.drawn);
        return box;
    }

    function makeText(f, st) {
        const attrs = {
            id: f.id, type: "text",
            value: st.drawn === null ? ""
                 : Array.isArray(st.drawn) ? st.drawn.join(", ")
                 : String(st.drawn),
            autocomplete: "off",
        };
        if (f.pattern) attrs.pattern = f.pattern;
        const inp = el("input", attrs);
        inp.placeholder = placeholderOf(f, st);
        return inp;
    }

    // The two triple kinds, so the places that special-case a triple ask one
    // question instead of listing both.
    const TRIPLE_KINDS = ["int-triple", "float-triple"];
    function isTriple(kind) { return TRIPLE_KINDS.indexOf(kind) !== -1; }

    function makeTriple(f, isInt, st) {
        // Three labelled number inputs sharing one id prefix.  Each
        // cell carries its own sub-label so kgrid (Tuple[int,int,int])
        // reads as "kx 1  ky 1  kz 1" instead of three anonymous boxes.
        // Sub-ids: f.id + "-" + label, e.g. "p-kgrid-x" / "p-kgrid-y" / "p-kgrid-z";
        // collectForm reassembles into [int, int, int].
        // ``isInt`` splits the step exactly as makeNumber does for the
        // scalars.  A float triple stepping by 1 makes the browser call 0.5
        // invalid before any JS runs, and parseInt then reads it back as 0 --
        // which is the Gamma-centred grid the user was moving off.
        //
        // THE FIELD'S OWN ID is on the wrapper -- one id per field, as every
        // other kind has -- so a finding about the mesh lands beside it.
        // A blank cell is blank, its hint the component that then applies.
        const wrap = el("span", { class: "schema-int-triple", id: f.id });
        const drawn = Array.isArray(st.drawn) ? st.drawn : null;
        const hint = Array.isArray(st.hint) ? st.hint : null;
        f.labels.forEach((lab, i) => {
            const cell = el("span", { class: "schema-int-triple-cell" });
            cell.appendChild(el("span", {
                class: "schema-int-triple-label",
            }, lab));
            const cellInput = el("input", {
                id: `${f.id}-${lab}`, type: "number",
                step: isInt ? "1" : "any",
                value: drawn && drawn[i] != null ? drawn[i] : "",
            });
            if (hint && hint[i] != null) cellInput.placeholder = String(hint[i]);
            // ONE label wraps the three cells, so each cell names itself
            // (ui-contract.md § 4.1): "k-point mesh y".
            cellInput.setAttribute("aria-label", `${f.label || f.name} ${lab}`);
            // Bounds apply PER COMPONENT -- a triple's ``range`` bounds each
            // axis, not their sum.  Same two lines as the scalar path, so
            // the two controls cannot drift on what a bound means.
            if (f.min !== undefined) cellInput.min = f.min;
            if (f.max !== undefined) cellInput.max = f.max;
            // A COMPONENT THIS KIND FIXES (`kmesh.fixed`, engines/siesta.md
            // § 6.1) is drawn locked at its value, its reason as the title:
            // a transport calculation's third k component, which no rung
            // reads.  The value still travels -- collectForm reads it like
            // any other -- so the template states it; renderField writes
            // the reason beside the control.
            const held = f.fixed && f.fixed[lab];
            if (held) {
                cellInput.value = String(held.value);
                cellInput.disabled = true;
                cellInput.title = held.why;
            }
            cell.appendChild(cellInput);
            wrap.appendChild(cell);
        });
        return wrap;
    }

    /**
     * Long help renders as a click-to-expand ``<details>`` with the full
     * text in a styled ``.schema-help-body``, because browsers truncate
     * native tooltips to about one line; short help goes into ``title=``.
     * Threshold: 80 chars or first newline.
     */
    function helpIsLong(help) {
        if (!help) return false;
        if (help.indexOf("\n") !== -1) return true;
        return help.length > 80;
    }

    function makeHelpDetails(help, refs) {
        const det = document.createElement("details");
        det.className = "schema-help";
        const sum = document.createElement("summary");
        sum.textContent = "ⓘ help";
        sum.className = "schema-help-summary";
        det.appendChild(sum);
        // Preserve the source's line breaks (browser default for
        // <pre> would also work; div with white-space:pre-wrap reads
        // a bit nicer + lets us style border/background).
        const body = document.createElement("div");
        body.className = "schema-help-body";
        // THE CATALOGUE'S WORDS, DRAWN (`lib/dom.js`, ui-contract.md § 12.1).
        body.appendChild(window.molbuilder.dom.codeWords(help));
        det.appendChild(body);
        // References -- resolved server-side from the one bibliography
        // (docs/science/references.bib); each renders as title + a link
        // the user can follow: its DOI, or a web page's address.
        if (Array.isArray(refs) && refs.length) {
            const list = document.createElement("ul");
            list.className = "schema-help-refs";
            for (const c of refs) {
                const li = document.createElement("li");
                li.textContent = (c.title ? c.title + " — " : "") + (c.text || "");
                if (c.doi) {
                    const a = document.createElement("a");
                    a.href = "https://doi.org/" + c.doi;
                    a.target = "_blank";
                    a.rel = "noopener";
                    a.textContent = "doi:" + c.doi;
                    li.appendChild(document.createTextNode("  "));
                    li.appendChild(a);
                } else if (c.url) {
                    const a = document.createElement("a");
                    a.href = c.url;
                    a.target = "_blank";
                    a.rel = "noopener";
                    let host = c.url;
                    try { host = new URL(c.url).hostname; } catch (_) { /* the address as written */ }
                    a.textContent = host;
                    li.appendChild(document.createTextNode("  "));
                    li.appendChild(a);
                }
                list.appendChild(li);
            }
            det.appendChild(list);
        }
        // Click-anywhere-on-summary toggles the details; stop the
        // event from bubbling to the parent <label> (which would
        // forward clicks to the input -- e.g. a checkbox label
        // would flip the checkbox just because the user wanted to
        // read help).
        sum.addEventListener("click", (e) => e.stopPropagation());
        return det;
    }

    /* The caption of one field, from what it holds now: the template's
     * source while it holds the value it was drawn with, *you set this*
     * once it holds another, *not chosen* and what then applies when it is
     * blank -- and the refusal itself, beside the field, when what it holds
     * will not read as its type. */
    function sayState(f, labelEl, st, ctx) {
        const cap = labelEl.querySelector(":scope > .schema-source");
        if (!cap) return;
        let now;
        try {
            now = collectField(f, labelEl);
        } catch (e) {
            labelEl.classList.add("is-invalid");
            cap.classList.remove("is-blank");
            cap.textContent = e.reason || e.message;
            return;
        }
        labelEl.classList.remove("is-invalid");
        cap.classList.toggle("is-blank", now === null);
        cap.textContent = now === null ? blankWords(f, st, ctx)
            : (st.drawn !== null && same(now, st.drawn))
                ? said(ctx, f.source) : said(ctx, "person");
    }

    function renderField(f, ctx) {
        const st = fieldState(f, ctx);
        // Build a single <label> wrapping the input.  Checkbox lays
        // out as "[x] Label" -- the checkbox comes BEFORE the label
        // text; everything else lays out as "Label: <input>".
        const labelEl = el("label", {
            class: "schema-field schema-field-" + f.kind,
            // Short help in title= (single-line native tooltip); long
            // help moves below the input via <details>.
            title: helpIsLong(f.help) ? "" : (f.help || "").replace(/`/g, ""),
        });
        if (f.tier === "advanced") {
            labelEl.classList.add("is-advanced");
        }
        // DRAWN REQUIRED (`required`, form-schema.md § 1.1): the value may
        // still be blank, and the Send refuses until it is answered.
        if (f.required) {
            labelEl.classList.add("is-required");
        }
        let input;
        switch (f.kind) {
            case "checkbox":   input = makeCheckbox(f, st);  break;
            case "int":        input = makeNumber(f, true, st);  break;
            case "number":     input = makeNumber(f, false, st); break;
            case "text":       input = makeText(f, st);      break;
            case "select":     input = makeSelect(f, st, ctx);   break;
            case "tri-select": input = makeTriSelect(f, st); break;
            case "int-triple":   input = makeTriple(f, true, st);  break;
            case "float-triple": input = makeTriple(f, false, st); break;
            default:
                // Unknown kind: log + fallback to text so the form
                // still renders and the missing case is visible.
                if (root.console && root.console.warn) {
                    root.console.warn(
                        "form-schema: unknown kind",
                        f.kind, "for field", f.name
                    );
                }
                input = makeText(f, st);
        }
        // The caption is a SPAN, not a bare text node: a text node inside
        // a flex/grid <label> becomes an ANONYMOUS item that no selector
        // can reach.  With the caption addressable, `form-schema.css`
        // places it, the badge and the help.
        const caption = el("span", {class: "schema-field-text"},
                           labelText(f));
        if (f.kind === "checkbox") {
            labelEl.appendChild(input);
            labelEl.appendChild(caption);
        } else {
            labelEl.appendChild(caption);
            labelEl.appendChild(input);
        }
        if (f.locked) {
            // A FIELD THE RUNG FIXES (`locked`, the catalogue's `role`) is
            // SHOWN and never a control: drawn at the rung's answer, with
            // why (`engines/template.md` § 6.6 obligation 3).  Never
            // collected -- the answer is the rung's, and every door refuses
            // another.
            labelEl.classList.add("is-locked");
            for (const c of labelEl.querySelectorAll("input, select")) {
                c.disabled = true;
            }
            // ...ONE ANSWERED POINT BY POINT (`locked.per_point`, the bias)
            // has no one value to draw: the page that holds the points
            // shows them in it (`showPoints`).
            if (f.locked.per_point) labelEl.dataset.perPoint = f.name;
        } else {
            // WHOSE THE VALUE IS, beside the field and kept current as it
            // is edited (form-schema.md § 1.1): the template's source, *you
            // set this*, or *not chosen* with what then applies.
            labelEl.appendChild(el("span", { class: "schema-source" }));
            const say = () => sayState(f, labelEl, st, ctx);
            labelEl.addEventListener("input", say);
            labelEl.addEventListener("change", say);
            say();
        }
        const badge = engineKeyBadge(f);
        if (badge) labelEl.appendChild(badge);
        // ...AND RED WHILE IT IS EMPTY -- a typed value, a pick or a restore
        // (`setValues` fires `input`) each clears it.
        if (f.required && input && "value" in input) {
            const mark = () => labelEl.classList.toggle(
                "is-empty", !String(input.value || "").trim());
            input.addEventListener("input", mark);
            mark();
        }
        if (f.locked) {
            labelEl.appendChild(el("span", { class: "lock-reason" },
                                   "fixed: " + f.locked.why));
        }
        // WHICH RUNGS A SHARED VALUE IS FOR, when not every rung reads it
        // (`scope`, the shared panel's; form-schema.md § 1.1) -- the same
        // `.lock-reason` hint line, in the server's words.
        if (f.scope) {
            labelEl.appendChild(el("span", { class: "lock-reason" }, f.scope));
        }
        // WHY A COMPONENT IS LOCKED, beside the control -- the same
        // `.lock-reason` hint a locked field carries (form-schema.css).
        if (f.fixed) {
            for (const lab of Object.keys(f.fixed)) {
                labelEl.appendChild(el("span", { class: "lock-reason" },
                    lab + " is fixed at " + f.fixed[lab].value
                    + ": " + f.fixed[lab].why));
            }
        }
        // Long help: append the click-to-expand <details> AFTER the
        // input + badge so it doesn't push them out of the layout grid.
        // f.refs carries the catalogue's citations.
        if (helpIsLong(f.help)) {
            labelEl.appendChild(makeHelpDetails(f.help, f.refs));
        }
        return labelEl;
    }

    /* ---------- public API ---------- */

    // THE CARDS AND THEIR WORDS ARE THE SCHEMA'S (form-schema.md § 1.3):
    // each field names the card it is drawn in (``card``, the template's
    // one rule, `template.card_of` -- the rule a finding is placed by too),
    // and ``schema.cards`` lists the cards in drawing order, each with its
    // title, its line, and whether its fields sit under the category
    // legends (a result's card holds them bare: its title says what they
    // are for).  A form that names its cards -- one stage's own values, one
    // engine's own settings -- sends the name once (``schema.card_prefix``),
    // and a stage's form says once whose its values are
    // (``schema.stage_words``).  A field naming no card renders bare in its
    // own section.

    function renderForm(container, schema, opts) {
        if (!container || !schema || !Array.isArray(schema.sections)) {
            throw new Error("form-schema.renderForm: bad container/schema");
        }
        // FOLDABLE CARDS are the CALLER's choice (form-schema.md § 1.3):
        // `opts.foldable` draws each card as a <details> whose header is
        // its <summary>, and `opts.folded(card, fields)` says which start
        // closed.  The Build tab passes nothing and gets open <section>
        // cards; the transport tab folds per rung (transport.md § 3.8.2a).
        // A FORM DRAWN IN PARTS names the parts drawn with this one
        // (`opts.alongside`, each {host, schema}), where a field's
        // `active_when` may find the fields it waits on (§ 1.3).
        opts = opts || {};
        const foldable = !!opts.foldable;
        // WHAT THIS SURFACE'S FIELDS HOLD (form-schema.md § 1.1): the
        // template's values, which it edits -- the default -- or
        // `opts.holds = "overrides"`, a rung's own over the template, whose
        // value is then what a blank field runs.  The words a source is said
        // in are the schema's, the template's one vocabulary.
        const ctx = {
            overrides: opts.holds === "overrides",
            words: schema.source_words || {},
        };
        // Fresh render -> schema and DOM are presumed to match, so
        // clear the stale-warning cache.  Any actual mismatch on
        // the next collectForm will re-warn.
        _staleWarnings.clear();
        container.innerHTML = "";

        // PASS 1: every field into its card, keyed by (card, its category)
        // so a group's card keeps the legend inside it; a field naming no
        // card the schema draws into a bare section after the cards.
        const cards = schema.cards || [];
        const byCard = {};
        for (const c of cards) byCard[c.card] = new Map();
        const untagged = [];
        for (const sect of schema.sections) {
            const loose = [];
            for (const f of sect.fields) {
                const bucket = f.card && byCard[f.card];
                if (bucket) {
                    if (!bucket.has(sect.name)) bucket.set(sect.name, []);
                    bucket.get(sect.name).push(f);
                } else {
                    loose.push(f);
                }
            }
            if (loose.length) untagged.push({ name: sect.name, fields: loose });
        }

        // A FORM OF ONE STAGE'S OWN VALUES says whose they are, once,
        // above its cards.
        if (schema.stage_words) {
            container.appendChild(el("p", { class: "hint schema-stage-words" },
                                     schema.stage_words));
        }
        // PASS 2 -- the cards in the schema's order.
        for (const meta of cards) {
            const sectMap = byCard[meta.card];
            if (sectMap.size === 0) continue;
            const fieldsInCard = [];
            for (const fs_ of sectMap.values()) fieldsInCard.push(...fs_);
            const folded = foldable && typeof opts.folded === "function"
                && !!opts.folded(meta.card, fieldsInCard);
            const card = el(foldable ? "details" : "section",
                { class: "workflow-group workflow-group--" + meta.card
                         + (foldable ? " fold" : "") });
            if (foldable) card.open = !folded;
            const header = el(foldable ? "summary" : "header",
                              { class: "workflow-group-header" });
            header.appendChild(el("h3",
                { class: "workflow-group-title" },
                schema.card_prefix
                    ? schema.card_prefix + " \u00b7 " + meta.title
                    : meta.title));
            if (foldable) {
                // A folded card still says how much it holds.
                header.appendChild(el("span",
                    { class: "fold-sum workflow-group-count" },
                    fieldsInCard.length + (fieldsInCard.length === 1
                                           ? " setting" : " settings")));
            }
            card.appendChild(header);
            // A <details> lays its content out in its own slot, so the
            // card's grid cannot reach the fieldsets through it: a
            // foldable card puts everything but the summary in ONE body
            // element, and the body carries the grid (form-schema.css).
            const body = foldable
                ? el("div", { class: "workflow-group-body" }) : card;
            if (foldable) card.appendChild(body);
            if (meta.subtitle) {
                body.appendChild(el("p", { class: "workflow-group-subtitle" },
                                    meta.subtitle));
            }
            // A group's card keeps each category as a fieldset with its
            // legend -- the field's question ("SCF") inside the card's
            // when; a result's card holds its fields in one fieldset with
            // no legend, its title already saying what they are for, the
            // basic ones first -- the switch before what it switches on.
            if (meta.legends === false) {
                const fs = el("fieldset",
                              { class: "schema-section schema-section--bare" });
                const basicFirst = fieldsInCard.slice().sort((a, b) =>
                    (a.tier === "advanced") - (b.tier === "advanced"));
                for (const f of basicFirst) fs.appendChild(renderField(f, ctx));
                body.appendChild(fs);
            } else {
                for (const [sectName, fields] of sectMap.entries()) {
                    const fs = el("fieldset", { class: "schema-section" });
                    fs.appendChild(el("legend", null, sectName));
                    for (const f of fields) fs.appendChild(renderField(f, ctx));
                    body.appendChild(fs);
                }
            }
            // The card's own findings panel, at its bottom: a finding about
            // a field of this card lands here when its field is not drawn
            // (`validation-findings.js`, ui-contract.md § 5.1), found by its
            // ``data-card``.  Hidden until a finding lands.
            body.appendChild(el(
                "ul",
                { "class":      "issues-panel card-issues",
                  "data-card":  meta.card,
                  "hidden":     true,
                  "aria-live":  "polite" },
            ));
            container.appendChild(card);
        }

        // ...then the fields that name no drawn card, bare.
        for (const sect of untagged) {
            const fs = el("fieldset", { class: "schema-section" });
            fs.appendChild(el("legend", null, sect.name));
            for (const f of sect.fields) {
                fs.appendChild(renderField(f, ctx));
            }
            container.appendChild(fs);
        }
        _followActiveWhen(container, schema, opts.alongside || []);
    }

    /* What each container's `active_when` listeners are, so a fresh render
     * of the same container takes the old ones off first. */
    const _activeWhenWiring = new WeakMap();

    /* A FIELD THAT ENTERS ONLY UNDER OTHER FIELDS' VALUES (`active_when`,
     * form-schema.md § 1.3; the catalogue's, `engines/template.md` § 5):
     * drawn greyed out while any named field holds another value -- a blank
     * field holding its default -- or, where the field waits on one being
     * "set", while it holds none; followed as they change.  A named
     * field is looked for in this part, then in the parts the page draws
     * with it (`opts.alongside`, each {host, schema}: the Spectrum tab's
     * engine part beside the shared part, where *Compute Raman* is); a name
     * no part draws is an error, never read as not met.  A lock on EDITING
     * only: the field keeps its value and the form still sends it
     * (`collectForm` reads no `disabled`); the settings gate says it enters
     * nothing. */
    function _followActiveWhen(container, schema, alongside) {
        const off = _activeWhenWiring.get(container);
        if (off) off();
        _activeWhenWiring.delete(container);
        const waiting = fields(schema).filter((f) => f.active_when && !f.locked);
        if (!waiting.length) return;
        const parts = [{ host: container, schema: schema }].concat(alongside);
        const where = {};
        for (const p of parts.slice().reverse()) {
            for (const f of fields(p.schema)) where[f.name] = { f: f, host: p.host };
        }
        for (const f of waiting) {
            for (const name of Object.keys(f.active_when)) {
                if (!where[name]) {
                    throw new Error("form-schema.renderForm: " + f.name
                        + " waits on " + name + ", which no part of this "
                        + "form draws");
                }
            }
        }
        const valueOf = (name) => {
            const at = where[name];
            let v = null;
            try { v = collectField(at.f, at.host); } catch (_) { v = null; }
            return v === null ? at.f.default : v;
        };
        const apply = () => {
            for (const f of waiting) {
                const on = Object.keys(f.active_when).every((name) => {
                    const wants = f.active_when[name];
                    const v = valueOf(name);
                    return wants === "set"
                        ? v !== null && v !== undefined && v !== ""
                        : wants.some((w) => same(v, w));
                });
                const box = container.querySelector("#" + cssEsc(f.id));
                const wrap = box && box.closest(".schema-field");
                if (!wrap) continue;
                for (const c of wrap.querySelectorAll("input, select, textarea")) {
                    c.disabled = !on;
                }
                wrap.classList.toggle("is-locked", !on);
                // ...AND SAYS WHAT IT WAITS FOR, beside it (`active_words`).
                let why = wrap.querySelector(":scope > .lock-reason");
                if (!why && f.active_words) {
                    why = el("span", { class: "lock-reason" }, f.active_words);
                    wrap.appendChild(why);
                }
                if (why) why.hidden = on;
            }
        };
        const hosts = [...new Set(parts.map((p) => p.host))];
        for (const h of hosts) {
            h.addEventListener("change", apply);
            h.addEventListener("input", apply);
        }
        _activeWhenWiring.set(container, () => {
            for (const h of hosts) {
                h.removeEventListener("change", apply);
                h.removeEventListener("input", apply);
            }
        });
        apply();
    }

    /* Tracks fields we've already warned about per-load so a stale
     * schema doesn't spam the console with one warning per call to
     * collectForm.  Cleared whenever renderForm runs (a fresh render
     * is presumed to match the schema). */
    const _staleWarnings = new Set();

    function _warnStale(fieldName, reason) {
        if (_staleWarnings.has(fieldName)) return;
        _staleWarnings.add(fieldName);
        if (root.console && root.console.warn) {
            root.console.warn(
                "form-schema.collectForm: field '" + fieldName +
                "' " + reason + " (stale schema?)"
            );
        }
    }

    /* What ONE field holds, read as its type -- `null` when it is blank, not
     * chosen (form-schema.md § 1.1).  A value that will not read is refused,
     * naming the field: a count with a fraction is never rounded, and a box
     * holding text the browser
     * cannot read is not "blank" (it reports an empty value, and
     * `validity.badInput` is the only witness). */
    function collectField(f, container) {
        const refuse = (why) => {
            const e = new Error((f.label || f.name) + ": " + why);
            e.field = f.name;
            e.reason = why;
            return e;
        };
        if (isTriple(f.kind)) return readTriple(f, container, refuse);
        const elx = container.querySelector("#" + cssEsc(f.id));
        // Schema/DOM mismatch: the schema lists a field whose id has no
        // element.  Warn once; the field holds nothing.
        if (!elx) {
            _warnStale(f.name, "has id '" + f.id + "' but no DOM element");
            return null;
        }
        switch (f.kind) {
            case "checkbox":
                // INDETERMINATE is the box's blank: nobody answered it.
                return elx.indeterminate ? null : !!elx.checked;
            case "int":
            case "number":
                return readNumber(elx, f.kind === "int", refuse);
            case "select": {
                const v = elx.value;
                if (v === "") return null;
                // AN ENUM'S MEMBER KEEPS ITS TYPE (`engines/template.md` § 5):
                // an <option> carries String(member), so it is read back as
                // the member itself -- `unpaired_electrons`' 2 is a number
                // and "free" a word -- and what the form holds is the value
                // the template and the card are about.  (The server's own
                // coercion maps a text "2" to the member too, for a caller
                // that sends one.)
                const m = (f.choices || []).find((c) => String(c) === v);
                return m !== undefined ? m : v;
            }
            case "tri-select": {
                const v = elx.value;
                if (v === "auto" || v === "") return null;
                return v === "true";
            }
            default: {
                // text -- sent as typed; the server's coercer (_shared.py)
                // reads a list and names the field if it cannot.
                const v = String(elx.value).trim();
                return v === "" ? null : v;
            }
        }
    }

    function readNumber(inp, isInt, refuse) {
        const v = String(inp.value).trim();
        if (v === "") {
            if (inp.validity && inp.validity.badInput) {
                throw refuse("not a number");
            }
            return null;
        }
        const n = Number(v);
        if (!Number.isFinite(n)) throw refuse(v + " is not a number");
        if (isInt && !Number.isInteger(n)) {
            throw refuse(v + " is not a whole number \u2014 a count is "
                         + "never rounded");
        }
        return n;
    }

    /* A triple is ONE value: blank when every component it leaves open is
     * blank, refused when only some are -- a mesh is all three counts or
     * none.  A component the kind fixes reads as the kind's value. */
    function readTriple(f, container, refuse) {
        const isInt = f.kind === "int-triple";
        const labs = f.labels || ["x", "y", "z"];
        const out = [];
        let open = 0, blank = 0;
        for (const lab of labs) {
            const held = f.fixed && f.fixed[lab];
            if (held) {
                out.push(held.value);
                continue;
            }
            open++;
            const sub = container.querySelector("#" + cssEsc(f.id + "-" + lab));
            if (!sub) {
                _warnStale(f.name, "has missing triple sub-input(s)");
                return null;
            }
            const n = readNumber(sub, isInt,
                                 (why) => refuse(lab + " " + why));
            if (n === null) blank++;
            out.push(n);
        }
        if (blank === open) return null;
        if (blank) throw refuse("give every component, or none");
        return out;
    }

    /* `names` (optional) reads those fields alone -- the chemistry card
     * asks for the electronic state, and a half-typed mesh elsewhere on the
     * form is not its refusal to make. */
    function collectForm(container, schema, names) {
        if (!container || !schema || !Array.isArray(schema.sections)) {
            throw new Error("form-schema.collectForm: bad container/schema");
        }
        const out = {};
        let refused = null;
        for (const f of fields(schema)) {
            if (f.locked) continue;          // the rung's, never collected
            if (names && names.indexOf(f.name) === -1) continue;
            try {
                out[f.name] = collectField(f, container);
            } catch (e) {
                if (!refused) refused = e;
            }
        }
        // The first refusal, naming its field; each field's own caption
        // already says why beside it.
        if (refused) throw refused;
        return out;
    }

    /* What the form holds, FOR SAVING: field by field, a field that will
     * not read keeping the value it was last saved with (``kept``, the
     * previous save, or nothing).  One half-typed field must not cost the
     * rest of the form its save.  The Send reads through `collectForm`,
     * which refuses. */
    function heldValues(container, schema, kept) {
        if (!container || !schema || !Array.isArray(schema.sections)) {
            throw new Error("form-schema.heldValues: bad container/schema");
        }
        const out = {};
        for (const f of fields(schema)) {
            if (f.locked) continue;          // the rung's, never collected
            try {
                out[f.name] = collectField(f, container);
            } catch (_) {
                if (kept && typeof kept === "object" && f.name in kept) {
                    out[f.name] = kept[f.name];
                }
            }
        }
        return out;
    }

    async function fetchSchema(engine, opts) {
        // ``opts.calculation`` narrows the form to the parameters that
        // apply to that calculation KIND (template.md § 6.3's
        // `calculations` key) -- THE KIND IS STATED by every caller
        // (2026-10-06): the server refuses a schema request with none.
        // ``engine`` is an engine's form or ``"common"``, the settings
        // every engine of the kind shares; ``opts.surface`` ``"own"``
        // narrows an engine's to its own, and ``"state"`` the common
        // settings to their electronic state (form-schema.md § 1.3).
        const calculation = opts && opts.calculation;
        if (!calculation) {
            throw new Error("form-schema.fetchSchema: the calculation kind "
                            + "is required ({calculation: ...})");
        }
        const url = "/api/build/schema/" + encodeURIComponent(engine)
            + "?calculation=" + encodeURIComponent(calculation)
            + (opts.surface ? "&surface=" + encodeURIComponent(opts.surface)
                            : "");
        // THE ONE READER (ui-contract.md § 12): a failure throws its sentence.
        const a = await root.molbuilder.server.ask(url);
        if (!a.ok) throw new Error(a.error);
        return a.body.schema;
    }

    /* CSS.escape() polyfill for older browsers; modern Chrome /
     * Firefox / Safari already ship it natively. */
    function cssEsc(s) {
        if (typeof CSS !== "undefined" && typeof CSS.escape === "function") {
            return CSS.escape(s);
        }
        return String(s).replace(/[^a-zA-Z0-9_-]/g, (c) => "\\" + c);
    }

    /**
     * Apply a values object to the rendered form.  Keys in
     * ``values`` match schema field ``name``s; missing keys leave
     * existing values alone.  Fires an ``input`` event on each
     * changed control so dirty-tracking listeners observe the
     * programmatic change.
     *
     * Used by the Recommended panel's "Reset ticked" (Optimization tab)
     * and by a tab restoring its saved form.
     */
    function setValues(container, schema, values) {
        if (!container || !schema || !Array.isArray(schema.sections)) {
            throw new Error("form-schema.setValues: bad container/schema");
        }
        if (!values || typeof values !== "object"
            || Array.isArray(values)) return;
        for (const f of fields(schema)) {
            if (!(f.name in values) || f.locked) continue;
            const v = values[f.name];
            const blank = v === null || v === undefined;
            // A triple is written through its sub-ids
            // ``<f.id>-<label>``: the element with ``f.id`` is the
            // <span> wrapping the three (where a finding about the
            // field lands), and it has no ``.value`` -- so the standard
            // ``#f.id`` write below would skip the field.
            if (isTriple(f.kind)) {
                // `null` blanks it -- not chosen; otherwise three values.
                if (!blank && (!Array.isArray(v) || v.length !== 3)) {
                    continue;
                }
                const labs = (Array.isArray(f.labels)
                    && f.labels.length === 3)
                    ? f.labels
                    : ["x", "y", "z"];
                for (let i = 0; i < 3; i++) {
                    const sub = container.querySelector(
                        "#" + cssEsc(f.id + "-" + labs[i]));
                    if (!sub) continue;
                    // A fixed component keeps the kind's value: the
                    // form collects what will be written, and another
                    // value is refused on every door.
                    if (f.fixed && f.fixed[labs[i]]) continue;
                    sub.value = blank ? "" : String(v[i]);
                    try {
                        sub.dispatchEvent(new Event("input",
                            { bubbles: true }));
                        sub.dispatchEvent(new Event("change",
                            { bubbles: true }));
                    } catch (_) { /* legacy browser */ }
                }
                continue;
            }
            const elx = container.querySelector("#" + cssEsc(f.id));
            if (!elx) continue;
            if (f.kind === "checkbox") {
                // `null` is the box's blank: indeterminate.
                elx.indeterminate = blank;
                elx.checked = !blank && Boolean(v);
            } else if (f.kind === "tri-select") {
                elx.value = v === true ? "true"
                          : v === false ? "false"
                          : blank ? "auto" : String(v);
            } else {
                // Numbers, selects, text -- `.value` is the writer, and
                // "" the blank every one of them has.
                elx.value = blank ? ""
                          : Array.isArray(v) ? v.join(", ") : String(v);
            }
            // Notify dirty-trackers / live-preview consumers.
            try {
                elx.dispatchEvent(new Event("input", { bubbles: true }));
                elx.dispatchEvent(new Event("change", { bubbles: true }));
            } catch (_) { /* old browsers without Event ctor */ }
        }
    }


    /* ---- diffFromDefaults(container, schema) ------------------------
     * Which fields are NOT at the kind's default, and what each would
     * go back to.
     *
     * This belongs beside collectForm/setValues rather than in a tab,
     * because it is the same pair of facts those two already own: what
     * the DOM currently holds, and what the schema says.  A tab that
     * compared them itself would need its own reader for every kind
     * this module already handles.
     *
     * A field with no `default` is SKIPPED -- there is nothing to go
     * back to, so offering to reset it would mean blanking a value
     * on the user's behalf.  So is a BLANK field: not chosen, so the
     * default is already what applies (form-schema.md § 1.1).
     */
    function diffFromDefaults(container, schema) {
        const current = collectForm(container, schema);
        const out = [];
        for (const f of fields(schema)) {
            if (f.locked) continue;
            if (f.default === undefined || f.default === null) continue;
            const now = current[f.name];
            if (now === null || now === undefined) continue;
            if (same(now, f.default)) continue;
            out.push({
                name: f.name,
                label: f.label || f.name,
                current: now,
                recommended: f.default,
                // EACH VALUE IN ITS WORDS, the form's one reading of a value
                // (`show`: a switch on / off, a choice its words, its unit).
                current_words: _diffWords(now, f),
                recommended_words: _diffWords(f.default, f),
                unit: f.unit || "",
                help: f.help || "",
            });
        }
        return out;
    }

    /* A value of the diff, said: an empty list or text is "(empty)"; any
     * other as the form says it (`show`). */
    function _diffWords(v, f) {
        if (v === null || v === undefined || v === ""
                || (Array.isArray(v) && !v.length)) return "(empty)";
        return show(v, f);
    }

    /* Values arrive typed (numbers, arrays, booleans), so comparing the
     * JSON is right for the composite kinds and safe for the scalars.
     * The one trap is 300 vs "300" -- a field the user typed into may
     * read back as text -- so numbers are compared numerically first. */
    function same(a, b) {
        if (typeof b === "number" && a !== null && a !== "" && !isNaN(Number(a))) {
            return Number(a) === b;
        }
        return JSON.stringify(a) === JSON.stringify(b);
    }

    /* THE POINTS OF THE FIELDS ANSWERED POINT BY POINT (`locked.per_point`,
     * marked `data-per-point`), every one in ``container`` showing ``text``
     * in its locked box -- the page holds the points (the Transport tab's
     * bias list), the form only the place to say them.  Never collected:
     * the box stays locked and blank. */
    function showPoints(container, text) {
        if (!container) return;
        for (const lab of container.querySelectorAll("[data-per-point]")) {
            for (const c of lab.querySelectorAll("input")) {
                c.placeholder = text;
                c.title = text;
            }
        }
    }

    /** Every field of one schema or several, in the order drawn. */
    function fields(schemas) {
        const out = [];
        for (const schema of [].concat(schemas || [])) {
            for (const sec of ((schema && schema.sections) || [])) {
                for (const f of (sec.fields || [])) out.push(f);
            }
        }
        return out;
    }

    /** ``{field name: id}`` over one schema or several (`form-schema.md`
     *  § 1: the id is the server's, the container's prefix and the name). */
    function fieldIds(schemas) {
        const out = {};
        for (const f of fields(schemas)) out[f.name] = f.id;
        return out;
    }

    /* A PAGE'S FORMS KEPT IN THIS BROWSER TAB (`runtime.md` § 3, through
     * `lib/page-prefs.js`; the user, 2026-11-11): under ``key``, each form
     * ``{name, host, schema}`` that ``forms()`` names, held as it stands
     * (`heldValues`: a blank stays blank, a field that will not read keeps
     * what it was last saved with) as the page is left, and put back
     * (`setValues`) when the page asks -- after its forms are drawn.  A form
     * not drawn, or none on a page whose forms never came, keeps what was
     * saved for it.  The one keeper every tab that
     * describes a calculation asks. */
    function keepInTab(key, forms) {
        const prefs = () => root.molbuilder.pagePrefs;
        function kept() {
            try { return JSON.parse(prefs().read(key) || "null"); }
            catch (_) { return null; }
        }
        function save() {
            // What was kept stays, but where a drawn form says otherwise.
            const out = Object.assign({}, kept() || {});
            for (const f of forms() || []) {
                if (f && f.host && f.schema) {
                    out[f.name] = heldValues(f.host, f.schema, out[f.name]);
                }
            }
            prefs().write(key, JSON.stringify(out));
        }
        function restore() {
            const saved = kept();
            if (!saved || typeof saved !== "object") return;
            for (const f of forms() || []) {
                const v = f && saved[f.name];
                if (f && f.host && f.schema && v && typeof v === "object") {
                    setValues(f.host, f.schema, v);
                }
            }
        }
        root.addEventListener("pagehide", save);
        return { save: save, restore: restore };
    }

    root.molbuilder = root.molbuilder || {};
    root.molbuilder.formSchema = {
        renderForm:  renderForm,
        fields:      fields,
        fieldIds:    fieldIds,
        showPoints:  showPoints,
        collectForm: collectForm,
        heldValues:  heldValues,
        fetchSchema: fetchSchema,
        setValues:   setValues,
        diffFromDefaults: diffFromDefaults,
        keepInTab:   keepInTab,
    };
})(typeof window !== "undefined" ? window : this);
