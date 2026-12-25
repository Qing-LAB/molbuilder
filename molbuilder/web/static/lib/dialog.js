/* lib/dialog.js -- the ONE modal component's behaviour, beside its look
 * (`lib/dialog.css`; `ui-contract.md` § 1, § 8).
 *
 * What every in-page dialog that ASKS for something needs, said once:
 *
 *   openDialog(dialog, cancelValue)  show it modally, ONE AT A TIME: opening
 *       a second settles the first to its cancel value (no stacking -- one
 *       modal keeps focus and Esc sane); Esc, the native close and a click
 *       off the surface (outside its box) settle to the cancel value.
 *       Resolves with what settleDialog is given.
 *   settleDialog(value)              close the open dialog with an answer.
 *   newDialog / dialogTitle / dialogHint / dialogField / dialogError /
 *   dialogActions                    the parts, in the vocabulary dialog.css
 *       styles (`mb-dialog-*`), so a dialog cannot be half-designed.
 *   askFields(opts)                  a form dialog: one or more labelled
 *       inputs, checked as typed, resolving to their values or null.
 *
 * The ONE CONFIRM, `warningModal.confirm` (`lib/warning-modal.js`, which the
 * page header loads on every page), is built on this module: a yes/no
 * question has one implementation, and the same rules as every dialog here.
 *
 * No HTTP here, and no knowledge of what the answer is for: the caller acts
 * on it.  `ui-contract.md` § 11: an in-page dialog, never `prompt()` /
 * `confirm()` / `alert()` -- a native one blocks the page and the browser's
 * automation alike.
 */

let _active = null;          // { dialog, resolve, cancelValue }

/** Close the open dialog, answering ``value``.  Idempotent. */
export function settleDialog(value) {
  if (!_active) return;
  const { dialog, resolve } = _active;
  _active = null;
  try { dialog.close(); } catch (_) { /* already closed */ }
  try { dialog.remove(); } catch (_) { /* already gone */ }
  resolve(value);
}

/** Show ``dialog`` modally and resolve with its answer -- ``cancelValue``
 *  on Esc, on its native close, and on a click off its surface.
 *
 *  The listeners are IDENTITY-GUARDED: ``dialog.close()`` fires ``close``
 *  on a queued task, so when one dialog settles and its caller at once opens
 *  the next (Copy: the destination picker, then the name), the first one's
 *  late ``close`` must not settle the second.
 *
 *  OFF THE SURFACE MEANS OUTSIDE ITS BOX, pressed and released there: a
 *  click on the dialog's own padding has the dialog for its target too, and
 *  so does a text selection begun in a field and released over the backdrop
 *  -- neither is a person leaving the question. */
export function openDialog(dialog, cancelValue = null) {
  if (_active) settleDialog(_active.cancelValue);
  document.body.appendChild(dialog);
  const mine = () => _active && _active.dialog === dialog;
  const outside = (ev) => {
    if (ev.target !== dialog) return false;
    const box = dialog.getBoundingClientRect();
    return ev.clientX < box.left || ev.clientX > box.right
        || ev.clientY < box.top || ev.clientY > box.bottom;
  };
  let pressedOutside = false;
  dialog.addEventListener("cancel", (ev) => {        // Esc
    // A file field's picker dismissed fires its own `cancel`, which
    // bubbles here: that is not the question being cancelled.
    if (ev.target !== dialog) return;
    ev.preventDefault();
    if (mine()) settleDialog(cancelValue);
  });
  dialog.addEventListener("close", () => {
    if (mine()) settleDialog(cancelValue);
  });
  dialog.addEventListener("pointerdown", (ev) => {
    pressedOutside = outside(ev);
  });
  dialog.addEventListener("click", (ev) => {         // off the surface
    if (pressedOutside && outside(ev) && mine()) settleDialog(cancelValue);
    pressedOutside = false;
  });
  return new Promise((resolve) => {
    _active = { dialog, resolve, cancelValue };
    try {
      if (typeof dialog.showModal === "function") dialog.showModal();
      else dialog.setAttribute("open", "");
    } catch (_) { dialog.setAttribute("open", ""); }
  });
}

// ─── The parts ──────────────────────────────────────────────────────── //

function _node(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = String(text);
  return n;
}

/** A ``<dialog>`` wearing the component, plus ``extra`` classes that name
 *  which dialog it is (for tests and for its own layout rules). */
export function newDialog(extra) {
  return _node("dialog", "mb-dialog" + (extra ? " " + extra : ""));
}
export function dialogTitle(text) { return _node("h2", "mb-dialog-title", text); }
export function dialogHint(text) { return _node("p", "mb-dialog-hint", text); }

/** A labelled input, stacked: ``{wrap, input}`` -- a choice among
 *  ``spec.options`` (``[[value, text], ...]``) a ``<select>``; a
 *  ``type: "checkbox"`` a tick beside its label, ticked where ``spec.value``
 *  is true; ``spec.hidden`` a field not shown until its dialog shows it;
 *  ``spec.multiple`` a file field that takes several files at once. */
export function dialogField(label, spec) {
  spec = spec || {};
  const tick = spec.type === "checkbox";
  const wrap = _node("label", "mb-dialog-field" + (tick ? " mb-dialog-check" : ""));
  if (spec.hidden) wrap.hidden = true;
  wrap.appendChild(_node("span", null, label));
  const input = document.createElement(spec.options ? "select" : "input");
  if (spec.options) {
    for (const [value, text] of spec.options) {
      const o = document.createElement("option");
      o.value = String(value);
      o.textContent = String(text);
      input.appendChild(o);
    }
  } else {
    input.type = spec.type || "text";
    if (spec.multiple) input.multiple = true;
  }
  if (tick) {
    input.checked = Boolean(spec.value);
  } else if (spec.value !== undefined && spec.value !== null) {
    input.value = String(spec.value);
  }
  if (spec.placeholder) input.placeholder = spec.placeholder;
  if (!spec.options && !tick) {
    input.setAttribute("autocomplete", "off");
    input.setAttribute("spellcheck", "false");
  }
  for (const [k, v] of Object.entries(spec.attrs || {})) {
    input.setAttribute(k, String(v));
  }
  if (spec.name) input.setAttribute("data-role", spec.name);
  if (tick) wrap.insertBefore(input, wrap.firstChild);
  else wrap.appendChild(input);
  return { wrap, input };
}

/** The refusal line -- it reserves its line (dialog.css), so a refusal
 *  appearing under the pointer never moves the buttons. */
export function dialogError() {
  const p = _node("p", "mb-dialog-error tone error");
  p.setAttribute("data-role", "error");
  return p;
}

/** The buttons, in the given order (cancel first: the platform order puts
 *  the answer last).  Each: ``{label, action, kind, onClick}`` -- ``kind``
 *  "primary" or "danger" (page-shell's button variants). */
export function dialogActions(buttons) {
  const row = _node("div", "mb-dialog-actions");
  for (const b of buttons) {
    const btn = _node("button", b.kind || null, b.label);
    btn.type = "button";
    btn.setAttribute("data-action", b.action);
    btn.addEventListener("click", b.onClick);
    row.appendChild(btn);
  }
  return row;
}

// ─── The form dialog ────────────────────────────────────────────────── //

/** Ask for one or more values.
 *
 *  ``opts``: ``{title, hint?, fields: [{name, label, value?, type?,
 *  placeholder?, attrs?, options?, hidden?, multiple?}], note?, validate?,
 *  onInput?,
 *  confirmLabel?, danger?, extra?}``.  ``note``, where given, is a line
 *  under the fields -- what the values typed mean.  ``onInput(values,
 *  {setHint, setNote, show})``, where given, is told the values at every
 *  change -- for a dialog whose hint or note says something that follows a
 *  field, ``setHint(text)`` and ``setNote(text)`` rewriting them, and for
 *  one whose fields follow a choice, ``show(name, on)`` showing or hiding
 *  field ``name`` (a field ``hidden`` starts hidden; it is read all the
 *  same, the caller reading what its choice asks).
 *  ``validate(values)`` returns ``null`` when the answer can stand, else
 *  the refusal -- ``""`` refuses without words (an empty name).  The confirm
 *  button is enabled only while it can stand; Enter confirms likewise.
 *  ``danger`` marks the confirm as the costly choice (`.danger`) and puts
 *  the first focus on the field, never on the button.
 *
 *  Resolves to ``{name: value}`` -- a text field's value as typed, a file
 *  field's chosen File (or null) -- every File chosen, an array, for one
 *  marked ``multiple`` -- a tick's true or false -- or ``null`` on
 *  cancel.  A dialog whose note follows its fields (``onInput``) is
 *  anchored at its top (``.mb-dialog-follows``), growing downward only,
 *  its note never shrinking while it is open. */
export function askFields(opts) {
  opts = opts || {};
  // A DIALOG WHOSE NOTE FOLLOWS ITS FIELDS GROWS AS THE PERSON TYPES:
  // anchored at its top (dialog.css), so nothing moves under the pointer.
  const follows = typeof opts.onInput === "function";
  const dialog = newDialog([opts.extra, follows ? "mb-dialog-follows" : ""]
                           .filter(Boolean).join(" ") || undefined);
  dialog.appendChild(dialogTitle(opts.title || ""));
  const hintEl = opts.hint ? dialogHint(opts.hint) : null;
  if (hintEl) dialog.appendChild(hintEl);
  const inputs = [];
  const wraps = new Map();
  for (const f of opts.fields || []) {
    const { wrap, input } = dialogField(f.label, f);
    inputs.push([f.name, input]);
    wraps.set(f.name, wrap);
    dialog.appendChild(wrap);
  }
  const noteEl = opts.note !== undefined ? dialogHint(opts.note || "") : null;
  if (noteEl) {
    noteEl.setAttribute("data-role", "note");
    dialog.appendChild(noteEl);
  }
  const err = dialogError();
  dialog.appendChild(err);

  const read = () => {
    const out = {};
    for (const [name, input] of inputs) {
      out[name] = input.type === "file"
        ? (input.multiple ? Array.from(input.files || [])
                          : ((input.files && input.files[0]) || null))
        : input.type === "checkbox" ? input.checked : input.value;
    }
    return out;
  };
  let confirmBtn = null;
  const check = () => {
    const values = read();
    const why = typeof opts.validate === "function"
      ? opts.validate(values) : null;
    err.textContent = why || "";
    if (confirmBtn) confirmBtn.disabled = why !== null;
    return why === null ? values : null;
  };
  const answer = () => {
    const values = check();
    if (values) settleDialog(values);
  };

  const actions = dialogActions([
    { label: opts.cancelLabel || "Cancel", action: "cancel",
      onClick: () => settleDialog(null) },
    { label: opts.confirmLabel || "OK", action: "confirm",
      kind: opts.danger ? "danger" : "primary", onClick: answer },
  ]);
  confirmBtn = actions.querySelector('[data-action="confirm"]');
  dialog.appendChild(actions);

  const told = () => {
    if (typeof opts.onInput === "function") {
      opts.onInput(read(), {
        setHint: (text) => { if (hintEl) hintEl.textContent = String(text); },
        // A NOTE THAT FOLLOWS THE FIELDS NEVER SHRINKS while its dialog is
        // open -- held at the tallest it has been, so the buttons under it
        // never rise under the pointer as an answer arrives or is cleared.
        setNote: (text) => {
          if (!noteEl) return;
          noteEl.style.minHeight =
            noteEl.getBoundingClientRect().height + "px";
          noteEl.textContent = String(text);
        },
        show: (name, on) => {
          const wrap = wraps.get(name);
          if (wrap) wrap.hidden = !on;
        },
      });
    }
  };
  for (const [, input] of inputs) {
    const event = (input.type === "file" || input.type === "checkbox"
                   || input.tagName === "SELECT") ? "change" : "input";
    input.addEventListener(event, () => { check(); told(); });
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && input.type !== "file") {
        e.preventDefault();
        answer();
      }
    });
  }

  const p = openDialog(dialog, null);
  const first = inputs.length ? inputs[0][1] : null;
  try {
    if (first) {
      first.focus();
      if (first.type !== "file" && typeof first.select === "function") {
        first.select();
      }
    }
  } catch (_) { /* a stub without focus */ }
  check();
  return p;
}
