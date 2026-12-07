/* This machine — notification channels and this server's listener.
 *
 * `this-machine.md` is the contract.  Two rules govern everything below:
 *
 *   1. THIS PAGE WRITES SECRETS AND NEVER READS THEM BACK.  Nothing here
 *      fetches a stored key or an unmasked webhook address, because the API
 *      does not offer one -- the rule is enforced at the door
 *      (`notify_setup.py::_row`), not by this file remembering to be careful.
 *      The single exception is a key the server has just MINTED, which is
 *      shown once because it cannot reach the cluster otherwise.
 *
 *   2. THE SERVER'S ANSWER IS THE STATE.  Every mutation repaints from the
 *      `channels` array the response carries, rather than patching the DOM
 *      from what was typed.  A page that believes its own optimistic edit is
 *      a page that shows a channel it failed to save.
 */
(function () {
    "use strict";

    var status = (window.molbuilder && window.molbuilder.status) || null;
    function say(slot, msg, kind) {
        if (status) { status.set(slot, msg, kind); return; }
        var el = document.getElementById(slot);      // pragma: no cover
        if (el) { el.textContent = msg; }
    }
    function $(id) { return document.getElementById(id); }

    var CHANNELS = "/api/notify/channels";
    var LISTENER = "/api/notify/listener";
    /* Every question goes through THE ONE READER (`ui-contract.md` § 12),
     * `window.molbuilder.server`: a module the header loads, run before
     * DOMContentLoaded -- before this page first asks. */

    /* Remove is destructive, so it asks -- by becoming its own confirmation
     * rather than opening a modal.  One click arms, the next removes, and
     * anything else disarms; a mis-click costs a second, not a channel. */
    var armed = null;

    /* HOW LONG AGO, said as every page says it (`lib/time-ago.js`). */
    var ago = window.molbuilder.timeAgo;

    /* ---------- channels ---------- */

    function rowFor(c) {
        var row = document.createElement("div");
        row.className = "tm-row";
        row.setAttribute("role", "listitem");

        var name = document.createElement("div");
        name.className = "tm-row-name";
        name.textContent = c.name;
        var kind = document.createElement("div");
        kind.className = "tm-row-kind";
        kind.textContent = c.kind;
        name.appendChild(kind);
        /* A CHANNEL THE MONITOR SKIPS is marked on its row, with its fault
         * in the monitor's words (`this-machine.md` § 3). */
        if (c.skipped) {
            var skip = window.molbuilder.dom.wordsEl(
                "div", "tm-row-skip", "the monitor skips it: " + c.skipped);
            window.molbuilder.status.tone(skip, "error");
            name.appendChild(skip);
        }

        var where = document.createElement("div");
        where.className = "tm-row-where";
        /* MASKED IS NOT AN ERROR, so it is not styled as one -- but it has to
         * be legible as masked, or a person compares a truncated address
         * against the real one and concludes it is wrong. */
        where.textContent = c.where + "  (masked)";
        where.title = "Addresses are never shown in full: for Slack and "
            + "Discord the address IS the credential. Test the channel to "
            + "prove it works.";

        var test = document.createElement("div");
        test.className = "tm-row-test";
        if (c.tested_ok === true) {
            test.textContent = "reached " + ago(c.tested_at);
            window.molbuilder.status.tone(test, "ok");
        } else if (c.tested_ok === false) {
            test.textContent = "failed " + ago(c.tested_at);
            window.molbuilder.status.tone(test, "error");
        } else {
            test.textContent = "never tested";
        }

        var acts = document.createElement("div");
        acts.className = "tm-row-actions";
        var t = document.createElement("button");
        t.type = "button";
        t.textContent = "Test";
        t.addEventListener("click", function () { testChannel(c.name, t); });
        var d = document.createElement("button");
        d.type = "button";
        d.className = "danger";
        d.textContent = armed === c.name ? "Really remove" : "Remove";
        d.addEventListener("click", function () { removeChannel(c.name); });
        acts.appendChild(t);
        acts.appendChild(d);

        row.appendChild(name);
        row.appendChild(where);
        row.appendChild(test);
        row.appendChild(acts);
        return row;
    }

    /* THE CHANNELS AS LAST READ, so a name typed that is one of them puts
     * its kind back in the form: a save sends the kind ticked, and a
     * channel re-saved under the form's first kind would change its kind. */
    var stored = [];

    function paintChannels(d) {
        stored = d.channels || [];
        var list = $("tm-list");
        if (list) {
            list.textContent = "";
            (d.channels || []).forEach(function (c) {
                list.appendChild(rowFor(c));
            });
        }
        /* A BROKEN FILE AND NO FILE both mean nothing is sent and look
         * identical from outside.  Saying which is most of what this page is
         * worth. */
        if (d.problem) {
            say("tm-file", "There is a file at " + d.path + " but it cannot be "
                + "used: " + d.problem + " — nothing is being sent.",
                "error");
        } else if (!(d.channels || []).length) {
            say("tm-file", "No channels are set up, so nothing is sent. "
                + "They live in " + d.path + ".", "muted");
        } else {
            var skipped = d.channels.filter(function (c) { return c.skipped; });
            var none = skipped.length === d.channels.length;
            // THE FILE'S MODE, the doctor's sentence for it, or none
            // (`configuration.md` § 2.1b).
            var loose = d.mode_finding || "";
            say("tm-file", (d.channels.length === 1 ? "One channel"
                : d.channels.length + " channels") + " in " + d.path
                + (none ? "  — the monitor skips "
                          + (d.channels.length === 1 ? "it" : "every one")
                          + ", so nothing is sent; marked below"
                   : skipped.length ? "  — the monitor skips "
                     + (skipped.length === 1 ? "one, marked below"
                        : skipped.length + " of them, marked below") : "")
                + (loose ? "  — " + loose : ""),
                none ? "error" : (skipped.length || loose) ? "warn" : "ok");
        }
    }

    async function loadChannels() {
        var answer = await window.molbuilder.server.ask(CHANNELS);
        // A REFUSAL IS NOT "NO CHANNELS": said, in the server's words.
        if (!answer.ok) {
            say("tm-file", "This machine's channels could not be read: "
                + answer.error, "error");
            return;
        }
        paintChannels(answer.body);
    }

    async function saveChannel(ev) {
        if (ev) ev.preventDefault();
        var name = ($("tm-name") || {}).value || "";
        var url = ($("tm-url") || {}).value || "";
        var key = ($("tm-key") || {}).value || "";
        var kind = selectedKind();
        var listener = kind === "molbuilder";
        name = name.trim();
        if (!name) { say("tm-form-note", "a name is required", "error"); return; }
        // ANY OTHER ACTION CANCELS A PENDING REMOVE.  An arm is a momentary
        // intent; leaving it standing across a save means a later single
        // click on that row deletes a channel the person had stopped
        // thinking about.  The clean-up's arm too (this-machine.md § 4.2).
        armed = null;
        disarmClean();
        say("tm-form-note", "saving…", "muted");
        var answer = await window.molbuilder.server.ask(
            CHANNELS + "/" + encodeURIComponent(name), {
                method: "PUT",
                body: {
                    url: url.trim(),
                    key: listener ? key.trim() : "",
                    // THE MONITOR'S OWN VOCABULARY, sent as chosen.
                    kind: kind,
                },
            });
        if (!answer.ok) {
            say("tm-form-note", answer.error, "error");
            return;
        }
        /* CLEARED ON SUCCESS: the key field is write-only, and a secret
         * left sitting in the DOM is how it ends up in a screenshot. */
        if ($("tm-key")) $("tm-key").value = "";
        paintChannels(answer.body);
        say("tm-form-note", "Saved " + name
            + ". Test it — that is the only way to know it works.",
            "ok");
    }

    async function testChannel(name, button) {
        armed = null;
        disarmClean();
        say("tm-form-note", "sending one report to " + name + "…", "muted");
        // ONE REPORT PER CLICK: the button waits for its answer.
        if (button) button.disabled = true;
        try {
            var answer = await window.molbuilder.server.ask(
                CHANNELS + "/" + encodeURIComponent(name) + "/test",
                { method: "POST" });
            // A FAILED TEST IS RECORDED on its row: its answer carries it.
            var d = answer.body || {};
            if (d.channels) paintChannels(d);
            if (answer.ok) { say("tm-form-note", "It arrived.", "ok"); return; }
            /* WHAT WENT WRONG, in the server's words: not reached, or
             * what the channel answered (`web-api.md` § 1). */
            say("tm-form-note", answer.error, "error");
        } finally { if (button) button.disabled = false; }
    }

    async function removeChannel(name) {
        disarmClean();
        if (armed !== name) {
            armed = name;
            say("tm-form-note", "Click again to remove " + name
                + " — nothing will be sent there afterwards.", "warn");
            loadChannels();
            return;
        }
        armed = null;
        var answer = await window.molbuilder.server.ask(
            CHANNELS + "/" + encodeURIComponent(name), { method: "DELETE" });
        if (!answer.ok) {
            say("tm-form-note", answer.error, "error");
            return;
        }
        paintChannels(answer.body);
        say("tm-form-note", "Removed " + name + ".", "ok");
    }

    /* ---------- the listener ---------- */

    function paintListener(d) {
        var users = $("tm-users");
        if (users) {
            users.textContent = "";
            (d.users || []).forEach(function (u) {
                var chip = document.createElement("span");
                chip.className = "tm-user";
                chip.textContent = u;
                users.appendChild(chip);
            });
        }
        if (!d.configured) {
            say("tm-listener-state", "This server is not receiving reports. "
                + "Issue a key below and it will — the key file is the "
                + "switch, so nothing else needs configuring.", "muted");
        } else if (!d.live) {
            /* CONFIGURED BUT NOT LIVE is a real state with a real cause: the
             * route is registered at startup from the key file, so the first
             * key ever issued does not open it until then.  A person watching
             * a 404 deserves to be told, rather than left to guess between
             * the four things a 404 can mean. */
            say("tm-listener-state", "A key file is in place (route "
                + d.route + ") but the route is not registered in the running "
                + "server. It is read at startup — restart to open it.",
                "warn");
        } else {
            say("tm-listener-state", "Receiving reports at /api/" + d.route
                + ", for " + (d.users || []).length + " user"
                + ((d.users || []).length === 1 ? "" : "s") + ".", "ok");
        }
    }

    async function loadListener() {
        var answer = await window.molbuilder.server.ask(LISTENER);
        // A REFUSAL IS NOT "NOT RECEIVING": said, in the server's words.
        if (!answer.ok) {
            say("tm-listener-state", "Whether this server takes reports "
                + "could not be read: " + answer.error, "error");
            return;
        }
        paintListener(answer.body);
    }

    async function issueKey(ev) {
        if (ev) ev.preventDefault();
        disarmClean();
        var user = (($("tm-user") || {}).value || "").trim();
        if (!user) {
            say("tm-listener-note", "a user id is required", "error");
            return;
        }
        var replace = $("tm-replace") && $("tm-replace").checked;
        say("tm-listener-note", "issuing…", "muted");
        var answer = await window.molbuilder.server.ask(
            LISTENER + "/keys/" + encodeURIComponent(user),
            { method: "POST", body: { replace: !!replace } });
        if (!answer.ok) {
            say("tm-listener-note", answer.error, "error");
            return;
        }
        var d = answer.body;
        showIssued(d);
        say("tm-listener-note", d.joined
            ? "Issued, on the route already in that file — everybody "
              + "already set up keeps working."
            : "Issued, and the route segment was generated.", "ok");
        loadListener();
    }

    /* THE ONE MOMENT A SECRET IS ON SCREEN.  It is not fetched; it is the
     * answer to the act that created it, and nothing can bring it back. */
    function showIssued(d) {
        var box = $("tm-issued");
        var body = $("tm-issued-body");
        if (!box || !body) return;
        // THE PATH COMES FROM THE PAGE, not from this file: the card carries
        // it, derived server-side from the monitor's own resolver.
        // NO FALLBACK LITERAL.  If the attribute is missing the page is
        // broken and should say so, not quietly print a path it guessed.
        var card = $("tm-channels-card");
        var rel = card && card.dataset.notifyRel;
        if (!rel) {
            body.textContent =
                "# The page could not read where the channels file lives.\n"
                + "# Reload.  The key just issued is not shown again: if this\n"
                + "# persists, molbuilder's `notify-token`, given the user and\n"
                + "# --replace, issues that user's key anew -- the old one stops\n"
                + "# working -- and prints a recipe with the path resolved\n"
                + "# server-side.";
            box.hidden = false;
            return;
        }
        body.textContent =
            "# On the machine that runs the jobs, as the channel of your\n"
            + "# choice inside \"$cfg/" + rel + "\":\n"
            // THE SERVER'S RECIPE, composed once (`auth_setup.notify_recipe`),
            // as `notify-token` prints it.
            + d.recipe;
        box.hidden = false;
    }

    /* ---------- wiring ---------- */

    /* WHICH KIND IS TICKED -- one reader, in the monitor's own words
       ("slack" | "discord" | "molbuilder").  `run-reports.md` § 4.1b. */
    var KIND_IDS = ["tm-kind-slack", "tm-kind-discord", "tm-kind-listener"];

    function selectedKind() {
        for (var i = 0; i < KIND_IDS.length; i++) {
            var el = $(KIND_IDS[i]);
            if (el && el.checked) return el.value;
        }
        return "slack";
    }

    function syncKindField() {
        var kind = selectedKind();
        var listener = kind === "molbuilder";
        var field = $("tm-key-field");
        if (field) field.hidden = !listener;
        var url = $("tm-url");
        if (url) {
            url.placeholder =
                listener ? "https://your-server:8888/api/<segment>"
              : kind === "discord"
                    ? "https://discord.com/api/webhooks/…"
                    : "https://hooks.slack.com/services/…";
        }
    }

    /** A name typed that is a stored channel's: its kind ticked. */
    function kindOfNamed() {
        var name = (($("tm-name") || {}).value || "").trim();
        var c = stored.filter(function (x) { return x.name === name; })[0];
        if (!c) return;
        KIND_IDS.forEach(function (id) {
            var el = $(id);
            if (el) el.checked = el.value === c.kind;
        });
        syncKindField();
    }

    function init() {
        KIND_IDS.forEach(function (id) {
            var el = $(id);
            if (el) el.addEventListener("change", syncKindField);
        });
        var nameEl = $("tm-name");
        if (nameEl) nameEl.addEventListener("input", kindOfNamed);
        syncKindField();
        var form = $("tm-form");
        if (form) form.addEventListener("submit", saveChannel);
        var kf = $("tm-key-form");
        if (kf) kf.addEventListener("submit", issueKey);
        var hide = $("tm-issued-hide");
        if (hide) hide.addEventListener("click", function () {
            var box = $("tm-issued");
            var body = $("tm-issued-body");
            if (body) body.textContent = "";       // out of the DOM, not just
            if (box) box.hidden = true;            // out of sight
        });
        loadChannels();
        loadListener();
        var filter = $("tm-reports-filter");
        if (filter) filter.addEventListener("input", paintReports);
        var cleanBtn = $("tm-clean-btn");
        if (cleanBtn) cleanBtn.addEventListener("click", cleanReports);
        /* ANY OTHER CLICK OR TYPING ON THE TAB CANCELS AN ARMED CLEAN-UP
         * (the user, 2026-12-05: "Anything else"), seen before the control
         * it lands on acts; a key that sends a form is said by its handler. */
        document.addEventListener("click", function (ev) {
            var t = ev.target;
            if (!(t && t.closest && t.closest("#tm-clean-btn"))) disarmClean();
        }, true);
        document.addEventListener("input", disarmClean, true);
        loadReports();
        /* FOLLOW THE FILE while the tab is open (this-machine.md § 4.1),
         * as a results viewer follows a live run: a poll, never a push. */
        setInterval(loadReports, 30000);
    }

    /* ---------- the reports received (this-machine.md § 4.1) ---------- */

    var REPORTS = "/api/notify/reports";
    var reports = [];          // what the server last answered, newest first
    var told = {};             // ...and what it said of them: total, error
    // A PER-BROWSER CONVENIENCE, kept after the browser closes
    // (`lib/page-prefs.js`).
    var SEEN = "reports.seen";

    function _seen() {
        return parseFloat(window.molbuilder.pagePrefs.read(
            SEEN, { lasting: true }) || "0") || 0;
    }

    function _markSeen(t) {
        window.molbuilder.pagePrefs.write(SEEN, String(t), { lasting: true });
    }

    function _when(epoch) {
        var d = new Date(Number(epoch) * 1000);
        return isNaN(d.getTime()) ? "" : d.toLocaleString();
    }

    function cardFor(r) {
        var c = r.card || {};
        var box = document.createElement("details");
        box.className = "tm-report";
        var head = document.createElement("summary");
        head.className = "tm-report-head";
        var bar = document.createElement("span");
        bar.className = "tm-report-bar";
        bar.style.background = "#" + ("000000" + Number(c.color || 0).toString(16)).slice(-6);
        head.appendChild(bar);
        var title = document.createElement("span");
        title.className = "tm-report-title";
        title.textContent = c.title || (r.run || "report");
        head.appendChild(title);
        var meta = document.createElement("span");
        meta.className = "tm-report-meta";
        meta.textContent = [r.user, r.event, r.host, _when(r.sent_at)].filter(Boolean).join(" \u00b7 ");
        head.appendChild(meta);
        box.appendChild(head);
        // The summary and the grid are the card's as laid out for the web
        // receiver (`run-reports.md` § 4.1c): no summary when the layout
        // hides it; the fields three abreast when it says `inline`.
        if (c.text) {
            var text = document.createElement("p");
            text.className = "tm-report-text";
            text.textContent = c.text;
            box.appendChild(text);
        }
        if (Array.isArray(c.fields) && c.fields.length) {
            var grid = document.createElement("dl");
            grid.className = "tm-report-grid";
            if (c.inline) grid.dataset.inline = "";
            c.fields.forEach(function (f) {
                var dt = document.createElement("dt"); dt.textContent = f[0];
                var dd = document.createElement("dd"); dd.textContent = f[1];
                grid.appendChild(dt); grid.appendChild(dd);
            });
            box.appendChild(grid);
        }
        return box;
    }

    function paintReports() {
        var host = $("tm-reports");
        if (!host) return;
        var q = (($("tm-reports-filter") || {}).value || "").trim().toLowerCase();
        host.textContent = "";
        var shown = 0;
        reports.forEach(function (r) {
            var hay = [r.run, r.job, r.host, r.event, r.user].join(" ").toLowerCase();
            if (q && hay.indexOf(q) === -1) return;
            host.appendChild(cardFor(r));
            shown += 1;
        });
        // THE STATE LINE, ITS ONE PAINTER: nothing received, the filter's
        // count while one is typed, else how many the server holds
        // (this-machine.md § 4.1; ui-contract.md § 12.1).
        say("tm-reports-state",
            told.error ? told.error
            : !reports.length ? "No reports kept."
            : q ? shown + " of " + reports.length + " shown."
            : told.total + " report" + (told.total === 1 ? "" : "s")
              + " received", told.error ? "warn" : "muted");
    }

    async function loadReports() {
        if (!$("tm-reports")) return;
        var answer = await window.molbuilder.server.ask(REPORTS);
        if (!answer.ok) {
            // ...SAID BY THE LINE'S ONE PAINTER, the list as last read kept.
            told = Object.assign({}, told, { error: answer.error });
            paintReports();
            return;
        }
        var d = answer.body;
        reports = d.reports || [];
        told = { total: d.total, error: "" };
        // THE CLEAN-UP, an admin's (this-machine.md § 4.2).
        var clean = $("tm-clean");
        if (clean) clean.hidden = !d.can_clean;
        var seen = _seen();
        var fresh = reports.filter(function (x) { return Number(x.sent_at || 0) > seen; }).length;
        var count = $("tm-reports-count");
        if (count) count.textContent = reports.length
            ? (reports.length + " kept" + (fresh ? ", " + fresh + " since you last looked" : ""))
            : "";
        paintReports();
        if (reports.length) _markSeen(Number(reports[0].sent_at || 0));
    }

    /* ---------- the clean-up (this-machine.md § 4.2) ---------- */

    /* A CONTROL THAT ARMS ON ITS FIRST CLICK AND ACTS ON ITS SECOND
     * (ui-contract.md § 11), as a channel's Remove: the first click asks
     * the server how many, and says it; the next removes.  ANYTHING ELSE
     * DISARMS IT -- any other click or typing on the tab (the user,
     * 2026-12-05: "Anything else"), and a channel's save or a key issued by
     * the keyboard -- and it disarms a channel's pending Remove. */
    var cleanArmed = null;     // the days the last count was asked for

    function disarmClean() {
        if (cleanArmed === null) return;
        cleanArmed = null;
        var b = $("tm-clean-btn");
        if (b) b.textContent = "Clean up";
        say("tm-clean-note", "", "muted");
    }

    function _days(n) { return n + " day" + (n === 1 ? "" : "s"); }

    async function cleanReports() {
        var button = $("tm-clean-btn");
        var raw = (($("tm-clean-days") || {}).value || "").trim();
        var days = /^\d+$/.test(raw) ? parseInt(raw, 10) : NaN;
        if (isNaN(days)) {
            say("tm-clean-note", "days is a whole number of days, 0 or more",
                "error");
            return;
        }
        var dry = cleanArmed !== days;
        // A CHANNEL'S PENDING REMOVE is cancelled by this click too, its
        // "Click again" sentence with it.
        if (armed !== null) {
            armed = null;
            say("tm-form-note", "", "muted");
            loadChannels();
        }
        if (button) button.disabled = true;
        try {
            var answer = await window.molbuilder.server.ask(
                REPORTS + "/clean",
                { method: "POST", body: { days: days, dry: dry } });
            if (!answer.ok) {
                cleanArmed = null;
                if (button) button.textContent = "Clean up";
                say("tm-clean-note", answer.error, "error");
                return;
            }
            var n = dry ? answer.body.count : answer.body.removed;
            var some = n + " report" + (n === 1 ? "" : "s");
            if (dry) {
                // A COUNT ANSWERED AFTER THE DAYS CHANGED is for days no
                // longer asked: dropped.
                if ((($("tm-clean-days") || {}).value || "").trim() !== raw) {
                    return;
                }
                if (!n) {
                    say("tm-clean-note", "No report was sent more than "
                        + _days(days) + " ago.", "muted");
                    return;
                }
                cleanArmed = days;
                if (button) button.textContent = "Really remove " + some;
                say("tm-clean-note", "Click again to remove " + some
                    + " sent more than " + _days(days) + " ago \u2014 "
                    + (n === 1 ? "it cannot" : "they cannot")
                    + " be brought back.", "warn");
                return;
            }
            disarmClean();
            say("tm-clean-note", "Removed " + some + ".", "ok");
            loadReports();
        } finally { if (button) button.disabled = false; }
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        init();
    }
})();
