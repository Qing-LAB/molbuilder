/* lib/tree-picker.js — the ONE pop-out path picker.
 *
 * One lazy-expanding tree over the projects root, used by:
 *
 *   * the sidebar's Move/Copy destination question (dirs only), and through
 *     it the save-where question's *where* (`projects.chooseSavePath`: the
 *     MolView exports, the spectrum viewer's frame set);
 *   * the Modify tab's slab panel, picking the relaxed run or pair a
 *     lattice is measured from;
 *   * the Transport tab's junction citation, and a frame set of a finished
 *     junction cited in its place: a run's folder or a pair's `.xyz` (mode
 *     "any"), with the meta line from the caller's `describe`.
 *
 * Asked before the page knows the projects root, it waits for the root and
 * opens when it lands; when the sidebar's start cannot resolve it, it opens
 * and says why in its tree (docs/web/projects.md § 5).
 *
 * The metadata seam is `describe(path, entry)`: the caller supplies
 * what a selection MEANS (an fdf summary, a file size, nothing) and
 * this module only displays it.  Listing goes through the same fenced
 * `projects` API the sidebar uses; nothing here touches HTTP directly.
 *
 * Dialog chrome and behaviour: the ONE modal component (`lib/dialog.js`,
 * `lib/dialog.css` -- which also owns every `tp-*` rule this file writes):
 * one dialog at a time, Esc and a click off it answer null.
 */

import {
  dialogActions, dialogHint, dialogTitle, newDialog, openDialog, settleDialog,
} from "./dialog.js";
import { join, relative } from "./path-utils.js";
import { apiList } from "./projects/api.js";
import { whenProjectsRoot } from "./projects/state.js";

// THE ONE ELEMENT BUILDER, every page's (`lib/dom.js`), which the page
// header loads before any page's script.
const _el = (...a) => window.molbuilder.dom.el(...a);

/**
 * Open the picker and resolve with the chosen path (or null).
 *
 * @param {object} opts
 *   title         dialog heading
 *   hint          one explanatory line under the heading
 *   mode          "dir" (default): only directories listed + selectable;
 *                 "file": files listed and selectable, directories
 *                 expandable but not selectable;
 *                 "any": both listed, both selectable
 *   filter        optional (entry, path) => bool over listed entries —
 *                 e.g. only `run-*` directories, only `.fdf` files
 *   pickable      optional (entry, path) => bool over SELECTABLE
 *                 entries: rows failing it still list (and expand),
 *                 but cannot be chosen — the slab panel's lattice
 *                 picker walks the whole tree yet lets only a folder
 *                 or an `.xyz` be the answer
 *   describe      optional async (path, entry) => string; shown in the
 *                 meta line when a selection lands
 *   confirmLabel  the primary button's label (default "Choose")
 * @returns {Promise<string|null>}
 */
export async function pickPath(opts) {
  opts = opts || {};
  const mode = opts.mode || "dir";
  const known = await whenProjectsRoot();

  // ANCHORED AT ITS TOP (`.mb-dialog-follows`): its line under the tree
  // grows with each selection.
  const dialog = newDialog("molbuilder-tree-picker-dialog mb-dialog-follows");
  dialog.appendChild(dialogTitle(opts.title || "Choose"));
  dialog.appendChild(dialogHint(
    opts.hint || (mode === "dir"
      ? "Click a folder to select it.  ▸ expands."
      : "Click an entry to select it.  ▸ expands a folder.")));

  const tree = _el("div", "tp-tree");
  tree.setAttribute("role", "tree");
  dialog.appendChild(tree);

  // The meta line: what the current selection MEANS, when the caller
  // can say (`describe`).  Its line is reserved (dialog.css), so a
  // selection never moves the rows under the pointer.
  const meta = _el("p", "tp-meta");
  dialog.appendChild(meta);

  let chosenPath = null;
  let confirmBtn = null;
  let describeSeq = 0;

  async function _setChosen(path, entry) {
    chosenPath = path;
    if (confirmBtn) confirmBtn.disabled = !path;
    tree.querySelectorAll(".is-selected").forEach((n) => {
      n.classList.remove("is-selected");
      const r = n.querySelector(":scope > .tp-row");
      if (r) r.setAttribute("aria-selected", "false");
    });
    if (path) {
      const node = tree.querySelector(
        `[data-path="${path.replace(/"/g, '\\"')}"]`);
      if (node) {
        node.classList.add("is-selected");
        const r = node.querySelector(":scope > .tp-row");
        if (r) r.setAttribute("aria-selected", "true");
      }
    }
    if (!opts.describe || !path) { meta.textContent = ""; return; }
    const seq = ++describeSeq;
    meta.textContent = "Reading…";
    try {
      const text = await opts.describe(path, entry);
      if (seq !== describeSeq) return;      // a newer selection landed
      meta.replaceChildren(window.molbuilder.dom.codeWords(text || ""));
    } catch (e) {
      if (seq !== describeSeq) return;
      // THE SERVER'S SENTENCE, drawn as one (ui-contract.md § 12.1).
      meta.replaceChildren(window.molbuilder.dom.codeWords("Could not read: "
        + (e && e.message ? e.message : String(e))));
    }
  }

  const selectable = (kind, path, name) => {
    // THE PROJECTS ROOT IS THE TREE, never an answer: a file is placed in
    // a folder below it, and nothing is cited from it (`projects.md` § 4.1).
    if (known.ok && relative(path, known.root) === "") return false;
    const byMode = (mode === "any"
                    || (mode === "dir" ? kind === "directory"
                                       : kind === "file"));
    if (!byMode) return false;
    if (typeof opts.pickable === "function") {
      return !!opts.pickable({ name, kind }, path);
    }
    return true;
  };

  /* THE KEYBOARD PATH (ui-contract.md § 4.1): a row is the tab stop of its
   * treeitem; Enter picks it (or opens a folder that cannot be picked), the
   * arrows move between the rows on screen, open a folder and close it. */
  function _rowsOnScreen() {
    return Array.from(tree.querySelectorAll(".tp-row"))
      .filter((r) => r.tabIndex === 0 && r.offsetParent !== null);
  }
  function _rowKey(ev, n) {
    const rows = _rowsOnScreen();
    const i = rows.indexOf(n.row);
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      if (n.canPick) _setChosen(n.path, { name: n.name, kind: n.kind });
      else if (n.isDir) n.toggle();
    } else if (ev.key === "ArrowRight") {
      ev.preventDefault();
      if (n.isDir && !n.expanded()) n.toggle();
      else if (rows[i + 1]) rows[i + 1].focus();
    } else if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      if (n.isDir && n.expanded()) { n.toggle(); return; }
      const parent = n.li.parentElement && n.li.parentElement.closest(".tp-node");
      const prow = parent && parent.querySelector(":scope > .tp-row");
      if (prow) prow.focus();
    } else if (ev.key === "ArrowDown") {
      ev.preventDefault();
      if (rows[i + 1]) rows[i + 1].focus();
    } else if (ev.key === "ArrowUp") {
      ev.preventDefault();
      if (rows[i - 1]) rows[i - 1].focus();
    }
  }

  function _buildNode(name, path, kind, open) {
    const li = _el("li", "tp-node");
    li.dataset.path = path;
    li.dataset.kind = kind;
    // THE ROW IS THE TREEITEM (ui-contract.md § 4.1): the element that
    // takes focus carries the role, its name (the label's text) and both
    // states; the list item is structure only.
    li.setAttribute("role", "none");

    const row = _el("div", "tp-row");
    row.setAttribute("role", "treeitem");
    row.setAttribute("aria-selected", "false");
    const canPick = selectable(kind, path, name);
    if (!canPick) row.classList.add("tp-row--inert");

    const isDir = kind === "directory";
    if (isDir) row.setAttribute("aria-expanded", "false");
    const tw = _el("button", "tp-twisty", isDir ? "▸" : "");
    tw.type = "button";
    tw.setAttribute("aria-label", "Expand");
    tw.tabIndex = -1;            // the row is the tab stop; ArrowRight opens
    if (!isDir) tw.classList.add("tp-twisty--leaf");
    row.appendChild(tw);
    row.appendChild(_el("span", "tp-icon", isDir ? "📁" : "📄"));
    row.appendChild(_el("span", "tp-label", name));
    li.appendChild(row);

    const sub = _el("ul", "tp-children");
    sub.setAttribute("role", "group");
    sub.hidden = true;
    li.appendChild(sub);

    let expanded = false;
    async function toggle() {
      if (!isDir) return;
      expanded = !expanded;
      sub.hidden = !expanded;
      tw.textContent = expanded ? "▾" : "▸";
      tw.setAttribute("aria-label", expanded ? "Collapse" : "Expand");
      row.setAttribute("aria-expanded", expanded ? "true" : "false");
      li.classList.toggle("is-open", expanded);
      if (expanded) await _expand(li);
    }
    tw.addEventListener("click", (ev) => { ev.stopPropagation(); toggle(); });
    row.addEventListener("click", () => {
      if (canPick) _setChosen(path, { name, kind });
    });
    row.addEventListener("dblclick", () => { if (!expanded) toggle(); });
    row.tabIndex = (canPick || isDir) ? 0 : -1;
    row.addEventListener("keydown", (ev) => _rowKey(ev, {
      li, row, isDir, canPick, path, name, kind, toggle,
      expanded: () => expanded,
    }));
    // OPENED BY ITS OWN TOGGLE, so its state, its twisty and its
    // aria-expanded say one thing (the root opens this way).
    if (open) toggle();
    return li;
  }

  // ONE LISTING PER NODE, its promise kept: a second asker -- the root's
  // opener after its own toggle -- awaits the same listing rather than
  // returning before it lands.
  const listings = new WeakMap();
  function _expand(node) {
    if (!listings.has(node)) listings.set(node, _list(node));
    return listings.get(node);
  }

  async function _list(node) {
    const path = node.dataset.path;
    const sub = node.querySelector("ul");
    const r = await apiList(path);
    if (!r || !r.ok) {
      sub.appendChild(window.molbuilder.dom.wordsEl("li", "tp-error tone error",
        r && r.error ? `Listing failed: ${r.error}` : "Listing failed."));
      return;
    }
    let entries = (r.entries || []);
    if (mode === "dir") {
      entries = entries.filter((e) => e.kind === "directory");
    }
    if (opts.filter) {
      entries = entries.filter((e) => opts.filter(e, join(path, e.name)));
    }
    // Folders first, each half in name order — the hierarchy reads
    // top-down instead of interleaving files into it.
    entries.sort((a, b) => (a.kind === b.kind)
      ? a.name.localeCompare(b.name)
      : (a.kind === "directory" ? -1 : 1));
    if (entries.length === 0) {
      sub.appendChild(_el("li", "tp-empty", "(empty)"));
      return;
    }
    for (const e of entries) {
      sub.appendChild(_buildNode(e.name, join(path, e.name), e.kind));
    }
  }

  const rootUl = _el("ul", "tp-root");
  tree.appendChild(rootUl);
  if (known.ok) {
    const rootNode = _buildNode("projects", known.root, "directory", true);
    rootUl.appendChild(rootNode);
    await _expand(rootNode);
  } else {
    rootUl.appendChild(window.molbuilder.dom.wordsEl("li", "tp-error tone error",
                                                     known.error));
  }

  const actions = dialogActions([
    { label: "Cancel", action: "cancel", onClick: () => settleDialog(null) },
    { label: opts.confirmLabel || "Choose", action: "confirm",
      kind: "primary",
      onClick: () => { if (chosenPath) settleDialog(chosenPath); } },
  ]);
  confirmBtn = actions.querySelector('[data-action="confirm"]');
  confirmBtn.disabled = true;
  dialog.appendChild(actions);

  return openDialog(dialog, null);
}
