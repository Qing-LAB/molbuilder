/* lib/warning-modal.js -- THE ONE CONFIRM (`ui-contract.md` § 11).
 *
 * Every yes/no question the app asks, each in its caller's words
 * (`ui-contract.md` § 11, *One confirm*).  Built on the one modal component
 * (`lib/dialog.js`), so a confirm keeps its rules: ONE dialog at a time -- a
 * dialog opened over it answers it no -- and Esc, the native close and a
 * click off it answer no.
 *
 * Surface (`window.molbuilder.warningModal`, read at the click by the
 * classic scripts):
 *
 *   const go = await warningModal.confirm({title, body, confirmLabel,
 *                                          cancelLabel});
 *
 * ``body`` is one paragraph, or a list of them -- each its own line of the
 * question (the folder download's size, what it leaves out, the line that
 * copies it instead).
 *
 * Each resolves true on the costly answer -- marked `.danger`, and last --
 * and false on Cancel, which comes first and takes the focus, so the key
 * that closes the question keeps what you had.  The words are always the
 * caller's: no wording is shared across two meanings.
 */

import {
  dialogActions, dialogHint, dialogTitle, newDialog, openDialog, settleDialog,
} from "./dialog.js";

const CANCEL  = "Cancel";
const CONFIRM = "Continue";

/** Ask ``{title, body, confirmLabel, cancelLabel}`` in the caller's words --
 *  ``body`` a paragraph or a list of them, the answers *Cancel* and
 *  *Continue* where unnamed -- and resolve true or false. */
function confirm(opts) {
  opts = opts || {};
  const dialog = newDialog("molbuilder-warning-modal");
  dialog.setAttribute("aria-labelledby", "molbuilder-warning-title");
  const title = dialogTitle(opts.title || "");
  title.id = "molbuilder-warning-title";
  dialog.appendChild(title);
  // EACH PARAGRAPH ITS OWN LINE OF THE QUESTION, the dialog described by
  // all of them, in order.
  const paras = opts.body == null ? []
    : Array.isArray(opts.body) ? opts.body : [opts.body];
  const ids = paras.map((text, i) => {
    const p = dialogHint(text);
    p.id = "molbuilder-warning-body" + (i ? "-" + (i + 1) : "");
    dialog.appendChild(p);
    return p.id;
  });
  if (ids.length) dialog.setAttribute("aria-describedby", ids.join(" "));
  dialog.appendChild(dialogActions([
    { label: opts.cancelLabel || CANCEL, action: "cancel",
      onClick: () => settleDialog(false) },
    { label: opts.confirmLabel || CONFIRM, action: "discard", kind: "danger",
      onClick: () => settleDialog(true) },
  ]));
  const answer = openDialog(dialog, false);
  const cancel = dialog.querySelector('[data-action="cancel"]');
  if (cancel && typeof cancel.focus === "function") cancel.focus();
  return answer;
}

export const warningModal = {
  confirm: confirm,
};

window.molbuilder = window.molbuilder || {};
window.molbuilder.warningModal = warningModal;
if (window.molbuilder.runtime
    && typeof window.molbuilder.runtime.register === "function") {
  window.molbuilder.runtime.register("structure.warningModal", warningModal);
}
