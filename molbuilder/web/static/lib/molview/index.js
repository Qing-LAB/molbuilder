/* MolView — the single ES-module entry, and the whole of what is importable.
 *
 * Contract: docs/web/molview.md § 4, § 9.1.
 * Owns:     the names a consumer may write — `mount`, `formula`, `toDisplay`,
 *           `fromDisplay` and `geometryOf`.
 * Called by: a page, once:
 *
 *     import { mount, formula } from "/static/lib/molview/index.js";
 *     const viewer = await mount(hostEl, workspace, { owner, mode });
 *
 * NEVER (§ 4, § 9.1):
 *   - export anything else. "Every other file in the module is internal — a
 *     consumer that imports any of them directly has broken the module, not
 *     found a shortcut."
 *   - name the sealed layer. § 15: no consumer names its file and neither does
 *     the document.
 *   - write or read `window.molbuilder`, in either direction. Nothing MolView
 *     needs comes from a global; the workspace arrives as an argument to mount.
 *
 * `formula` is here beside `mount` because a caller can want it with no viewer
 * at all — a list of elements is enough (§ 4).  So are `toDisplay` and
 * `fromDisplay`, the browser's ONE translation between an index and the number
 * a person reads (§ 11.5; model/atom-index.md § 1), for a page that shows or
 * asks one outside a viewer — the Modify tab's frame picker and anchor text.
 * And `geometryOf`, the translator's read of a structure as the server states
 * it (its elements and frame-0 positions), for a page that draws atoms with no
 * viewer of its own — the Results tab's vibration view — so no page names a
 * field of the server's structure (model/structure.md § 0.1).
 */
"use strict";

export { mount } from "./mount.js";
export { formula, fromDisplay, toDisplay } from "./_atom.js";
export { geometryOf } from "./model-jobs.js";
