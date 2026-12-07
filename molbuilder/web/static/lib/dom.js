/* dom.js — the pages' element builders, one copy each, loaded once for every
 * page by the shared header (`runtime.md` § 3).
 *
 * `el(tag, cls, text)`: a new element with a class and, when given, its
 * text -- written as textContent, never as HTML, so a record's strings
 * cannot become markup.  The benchmark-sweep, transport and displacement-
 * sweep viewers, the Run panel, the Export bar (projects/downloads.js),
 * the chemistry card (lib/chemistry.js) and the folder picker
 * (tree-picker.js) use this one copy.
 *
 * `codeWords(text)`: the server's words, drawn for a page
 * (`ui-contract.md` § 12.1) -- written once for the terminal and the page
 * alike, so a command in them kept in backticks (`jobset init`) is shown as
 * code and not as a backtick, and the terminal's dash, ` -- `, as a dash.
 *
 * `node(tag, attrs, ...children)`: the one builder that takes attributes --
 * a key the element has as a property set as one (`disabled`, `value`),
 * `class` and `for` as their attributes, any other key as an attribute; a
 * null or undefined value left unset; a key that would set a handler or a
 * markup sink refused (`on…`, `innerHTML`, `outerHTML`, `srcdoc`).  A string
 * child as text, a null one skipped.  The forms (`form-schema.js`) and Task
 * setup use this one copy.
 *
 * Exports (on window.molbuilder.dom):
 *   el(tag, cls, text) -> Element
 *   node(tag, attrs, ...children) -> Element
 *   codeWords(text)    -> DocumentFragment
 *   wordsText(text)    -> string   the text `codeWords` draws
 *   wordsEl(tag, cls, text) -> Element  `el`, its text through `codeWords`
 */
(function (root) {
    "use strict";

    function el(tag, cls, text) {
        const e = root.document.createElement(tag);
        if (cls) e.className = cls;
        if (text !== undefined && text !== null) e.textContent = String(text);
        return e;
    }

    function node(tag, attrs, ...children) {
        const e = root.document.createElement(tag);
        for (const [k, v] of Object.entries(attrs || {})) {
            if (v === null || v === undefined) continue;
            if (/^on/i.test(k) || k === "innerHTML" || k === "outerHTML"
                    || k === "srcdoc") {
                console.error("[dom.node] refusing a handler or markup key: "
                              + k);
                continue;
            }
            if (k === "class") e.className = v;
            else if (k === "for") e.setAttribute("for", v);
            // A PROPERTY where the element has one, so a boolean
            // (`disabled`, `checked`) reads as itself, not as a string.
            else if (k in e) e[k] = v;
            else e.setAttribute(k, v);
        }
        for (const c of children) {
            if (c === null || c === undefined) continue;
            e.appendChild(typeof c === "string"
                          ? root.document.createTextNode(c) : c);
        }
        return e;
    }

    function wordsEl(tag, cls, text) {
        const e = el(tag, cls);
        e.appendChild(codeWords(text));
        return e;
    }

    /* THE SERVER'S WORDS, CUT INTO WHAT IS SAID AND WHAT IS CODE: the
     * parts at odd places are commands, kept as typed; the others are
     * sentences, the terminal's dash drawn as a dash. */
    function _parts(text) {
        // ``a`` as the catalogue's help writes it is `a`.
        return String(text == null ? "" : text).replace(/``/g, "`").split("`")
            .map((part, i) => (i % 2 ? { code: part }
                                     : { said: part.replace(/ -- /g, " \u2014 ") }))
            .filter((p) => p.code || p.said);
    }

    function codeWords(text) {
        const out = root.document.createDocumentFragment();
        for (const p of _parts(text)) {
            out.appendChild(p.code !== undefined ? el("code", "", p.code)
                                                 : root.document.createTextNode(p.said));
        }
        return out;
    }

    /** The text `codeWords(text)` draws -- what a reader of the page, or
     *  one comparing what is drawn, reads. */
    function wordsText(text) {
        return _parts(text).map((p) => (p.code !== undefined ? p.code : p.said)).join("");
    }

    root.molbuilder = root.molbuilder || {};
    root.molbuilder.dom = Object.assign(root.molbuilder.dom || {},
                                        { el: el, node: node,
                                          codeWords: codeWords,
                                          wordsText: wordsText, wordsEl: wordsEl });
})(typeof window !== "undefined" ? window : this);
