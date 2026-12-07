/* vendor-load.js — the ONE loader of a vendored script or stylesheet.
 *
 * The project ships its browser libraries itself (`static/vendor/`, no CDN:
 * offline use and a strict CSP), and a page loads one when it first needs
 * it.  One loader, so every lazy load behaves alike (`runtime.md` § 3):
 *
 *   - each file is loaded ONCE per page -- a second ask, from any caller,
 *     waits on the first's promise;
 *   - a script keeps its order (`async = false`): one asked after another
 *     runs after it;
 *   - a stylesheet is waited on, its failure said;
 *   - `global`, when named, is the library's own global: a script whose
 *     global is already there is not fetched again, and one that loads but
 *     defines nothing is said by name -- a vendor file stale or wrong.
 *
 * Exports:
 *   loadScript(src, {global}?) -> Promise
 *   loadStylesheet(href)       -> Promise
 *
 * Asked by the CodeMirror loader (`codemirror-load.js`), the markdown
 * renderer and inspector, and the run history's graph.  MolView's and the
 * viewers' sealed copies are their own (`molview.md`, `vibrationview.md`,
 * `spectrumchart.md`).
 */

const _loaded = new Map();       // url -> its one promise

export function loadScript(src, { global } = {}) {
    if (global && window[global]) return Promise.resolve();
    if (!_loaded.has(src)) {
        _loaded.set(src, new Promise((resolve, reject) => {
            const s = document.createElement("script");
            s.src = src;
            s.async = false;     // keep the order the scripts were asked in
            s.onload = () => {
                if (global && !window[global]) {
                    reject(new Error(`${src} loaded but window.${global} is `
                                     + "missing -- the vendor file may be "
                                     + "stale or wrong"));
                } else {
                    resolve();
                }
            };
            s.onerror = () => reject(new Error("Could not load script: "
                                               + src));
            document.head.appendChild(s);
        }));
    }
    return _loaded.get(src);
}

export function loadStylesheet(href) {
    if (!_loaded.has(href)) {
        _loaded.set(href, new Promise((resolve, reject) => {
            const link = document.createElement("link");
            link.rel = "stylesheet";
            link.href = href;
            link.onload = () => resolve();
            link.onerror = () => reject(new Error("Could not load stylesheet: "
                                                  + href));
            document.head.appendChild(link);
        }));
    }
    return _loaded.get(href);
}
