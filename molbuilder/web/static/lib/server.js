/* lib/server.js — THE ONE READER of a server's answer.
 *
 * Contract: docs/web/ui-contract.md § 12.
 * Owns:     asking the server and reading what it answers -- the one place
 *           that knows a refusal from an unreadable answer, an unreachable
 *           server, a cancelled question and a person signed out -- and
 *           saying *signed out* once for the page.
 * Called by: every page and module that asks the server a question
 *           (`lib/projects/api.js` among them); never a page's own
 *           ``fetch(...).json()``.
 *
 * NEVER: decide what a page shows for a refusal -- the page says it beside
 *        what asked; paint a failed answer as data.
 *
 * Also: THE NOTES OF WHAT THE SERVER READ (docs/execution/job-contracts.md
 *        § 6.1b) -- a file of another version, a key not read, a value read in
 *        today's meaning -- which every answer carries in ``X-Molbuilder-Said``
 *        as a JSON list: put on the answer (``said``) and shown once each in
 *        the page's notifications -- or, where the asker shows them itself
 *        (``ownSaid``, the Export bar), handed to it, those no answer before
 *        it on the page gave, which the notifications then never show.  A
 *        note the person clears from the notifications they show in this
 *        browser never again (docs/web/notifications.md § 3).
 *
 * Public API (ES module; mirrored on window.molbuilder.server, and
 * registered with the page runtime as "server"):
 *   ask(url, {method, body, signal, cache, as, ownSaid}) -> Promise<answer>
 *     body    an object (sent as JSON), or a FormData / Blob / string as is;
 *     as      "text" for a question whose yes is not JSON (a partial);
 *             "file" for one whose answer is a file -- its bytes as a Blob,
 *             and the answer's ``headers`` beside them (its name); a refusal
 *             is read as any other;
 *     answer  {ok: true, status, body, headers?, said}
 *             | {ok: false, status, error, body?, aborted?, signedOut?, said?}
 *     said    the notes of what the server read, each a sentence ([] for none)
 */

let _signedOutSaid = false;

// ...THE SIGN-IN PAGE, by the path the gate sends a browser to
// (ops/access-control.md § 3.2).
function _isSignIn(url) {
    try { return new URL(url).pathname.replace(/\/+$/, "") === "/login"; }
    catch (_) { return false; }
}

function _aborted(err, signal) {
    return (err && err.name === "AbortError") || !!(signal && signal.aborted);
}

/* SIGNED OUT, said once for the page: the notification's link is the page
 * itself in a new tab -- a page request the gate sends through sign-in and
 * back here -- so what this tab holds stays as it is. */
function _signedOut(status, body) {
    if (!_signedOutSaid && typeof window === "object" && window) {
        const notify = window.molbuilder && window.molbuilder.notify;
        if (notify && typeof notify.show === "function") {
            _signedOutSaid = true;
            notify.show({
                id: "signed-out", level: "warn",
                message: "You are signed out. What this page holds is kept: "
                    + "sign in in the new tab, then carry on here.",
                action: { label: "Sign in", newTab: true,
                          href: window.location.pathname
                                + window.location.search },
            });
        }
    }
    return { ok: false, status, signedOut: true, body: body || null,
             error: "you are signed out" };
}

/* THE NOTES AN ANSWER CARRIES -- ``X-Molbuilder-Said``, a JSON list of
 * sentences, its one writer the server's (`web/app.py`) -- or []. */
function _saidOf(headers) {
    const raw = headers && headers.get("X-Molbuilder-Said");
    if (!raw) return [];
    const got = JSON.parse(raw);
    return Array.isArray(got) ? got.map(String) : [];
}

/* EACH NOTE SAID ONCE for the page, in its notifications: an answer asked
 * again -- a poll -- says nothing it has said, nor a note an asker that shows
 * its own was handed (``_notesHanded``).  A note the person cleared in this
 * browser (``_clearedNotes``) is said and not shown: the notifications show
 * it never again, and an asker that shows its own is not handed it either,
 * as it is not handed one the notifications showed. */
const _notesShown = new Set();
const _notesHanded = new Set();
function _showNotes(said) {
    const notify = typeof window === "object" && window && window.molbuilder
        && window.molbuilder.notify;
    if (!notify || typeof notify.show !== "function") return;
    const cleared = _clearedNotes();
    for (const words of said) {
        if (_notesShown.has(words) || _notesHanded.has(words)) continue;
        _notesShown.add(words);
        if (cleared.has(words)) continue;
        notify.show({ id: "read-note-" + _notesShown.size, level: "info",
                      message: words, onClear: () => _clearNote(words) });
    }
}

/* THE NOTES THE PERSON CLEARED (docs/web/notifications.md § 3), kept in this
 * browser after it closes (`pagePrefs`, lasting): each note's words, a JSON
 * list.  Storage the browser refuses keeps none, and a cleared note comes
 * back on the next page as one not cleared does. */
const CLEARED_NOTES = "notes_cleared";
function _prefs() {
    return typeof window === "object" && window && window.molbuilder
        && window.molbuilder.pagePrefs;
}
function _clearedNotes() {
    const prefs = _prefs();
    const kept = prefs && prefs.read(CLEARED_NOTES, { lasting: true });
    return new Set(kept ? JSON.parse(kept) : []);
}
function _clearNote(words) {
    const prefs = _prefs();
    if (!prefs) return;
    const cleared = _clearedNotes();
    cleared.add(words);
    prefs.write(CLEARED_NOTES, JSON.stringify([...cleared]), { lasting: true });
}

/* THE NOTES HANDED TO AN ASKER THAT SHOWS THEM ITSELF (``ownSaid``, the
 * Export bar, whose line each answer replaces): those no answer before it on
 * the page gave, shown or cleared -- its own sentences every time it asks --
 * which the notifications then never show. */
function _handed(said) {
    const fresh = said.filter((words) => !_notesShown.has(words));
    for (const words of fresh) _notesHanded.add(words);
    return fresh;
}

function _unreadable(status, said) {
    return { ok: false, status, said,
             error: "the server's answer could not be read (HTTP " + status
                 + ") \u2014 its log says why" };
}

export async function ask(url, opts) {
    const o = opts || {};
    const init = { method: o.method || "GET", cache: o.cache || "no-store",
                   signal: o.signal, headers: {} };
    if (o.body !== undefined && o.body !== null) {
        const raw = (typeof FormData !== "undefined" && o.body instanceof FormData)
            || (typeof Blob !== "undefined" && o.body instanceof Blob)
            || typeof o.body === "string";
        init.body = raw ? o.body : JSON.stringify(o.body);
        if (!raw) init.headers["Content-Type"] = "application/json";
    }
    let r;
    try {
        r = await fetch(url, init);
    } catch (err) {
        if (_aborted(err, o.signal)) {
            return { ok: false, status: 0, aborted: true, error: "cancelled" };
        }
        // ...SAID PLAINLY: the browser's own words ("Failed to fetch") tell
        // a person nothing they can act on (molview.md § 6.9).
        return { ok: false, status: 0,
                 error: "could not reach the server \u2014 check the "
                     + "connection, then try again" };
    }
    // ...SENT TO THE SIGN-IN PAGE: a question the gate answered as a page.
    if (r.redirected && _isSignIn(r.url)) return _signedOut(r.status, null);
    const heard = _saidOf(r.headers);
    const said = o.ownSaid ? _handed(heard) : heard;
    if (heard.length && !o.ownSaid) _showNotes(heard);
    if (o.as === "file" && r.ok) {
        try {
            return { ok: true, status: r.status, body: await r.blob(),
                     headers: r.headers, said };
        } catch (err) {
            if (_aborted(err, o.signal)) {
                return { ok: false, status: r.status, aborted: true,
                         error: "cancelled" };
            }
            return _unreadable(r.status, said);
        }
    }
    let text;
    try {
        text = await r.text();
    } catch (err) {
        if (_aborted(err, o.signal)) {
            return { ok: false, status: r.status, aborted: true,
                     error: "cancelled" };
        }
        return _unreadable(r.status, said);
    }
    // ...A PART OF A PAGE, asked as text: its yes is the text.  A refusal is
    // read as any other, below.
    if (o.as === "text" && r.ok) {
        return { ok: true, status: r.status, body: text, said };
    }
    let body = null;
    if (text) {
        try { body = JSON.parse(text); }
        catch (_) { return _unreadable(r.status, said); }
    }
    if (r.status === 401 && body && body.login_url) {
        return _signedOut(401, body);
    }
    if (!r.ok || (body && body.ok === false)) {
        return { ok: false, status: r.status, body, said,
                 error: (body && body.error) ? String(body.error)
                     : "the server refused (HTTP " + r.status + ")" };
    }
    return { ok: true, status: r.status, body, said };
}

// ...MIRRORED for a classic script, and REGISTERED with the page's runtime:
// a classic script that asks while the page is still loading -- before a
// module has run -- waits on ``runtime.whenReady("server")``.
if (typeof window === "object" && window) {
    window.molbuilder = window.molbuilder || {};
    window.molbuilder.server = { ask };
    const runtime = window.molbuilder.runtime;
    if (runtime && typeof runtime.register === "function") {
        runtime.register("server", window.molbuilder.server);
    }
}
