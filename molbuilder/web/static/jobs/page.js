/* The Jobs tab -- the jobs on this machine, each one's acts, and a
 * calculation launched (`web/tabs.md` § 4a).
 *
 * ONE MORE SURFACE OF THE TERMINAL'S VERBS.  Every card is drawn from what
 * the entries answer (`web/web-api.md` § 4, *Jobs*): the list is
 * `molbuilder jobs status`'s, each job's buttons its `acts`, the launch
 * `jobset launch`'s plan and send.  The page keeps no rule of its own; its
 * words beside the server's are labels.
 *
 *   * THE LIST, read when the tab opens, on Refresh, and at once after each
 *     act -- never on a timer (the person, 2026-12-28): after each read
 *     Refresh rests for `REFRESH_REST_S`, disabled, its seconds left shown
 *     (`readList`).  A read keeps each row the list still holds and
 *     changes only what changed, so the keys, a selection and a row
 *     scrolled sideways stay where they were (`web/ui-contract.md` § 4.1).
 *   * STOP, FORGET AND CANCEL ARM ON THEIR FIRST CLICK and act on their
 *     second (`web/ui-contract.md` § 11), keyed by the act and the job's
 *     id -- never a row's place, which a read moves -- and disarmed by any
 *     other click or typing on the tab.  The first click shows what the
 *     second will do (`dry`); a read keeps an armed act armed while its job
 *     is listed.
 *   * AN ACT'S ANSWER IS SAID IN ITS JOB'S ROW, beside the control that
 *     asked (`web/ui-contract.md` § 12): what a first click shows, then
 *     what the act said or its refusal -- kept through the reads, as a
 *     job's log is, and cleared when the act is disarmed.
 *   * THE LAUNCH CARD follows the sidebar's folder as Task setup follows it
 *     (`web/projects.md` § 2): its next step's rows (`/api/results/dir`'s
 *     `ladder.steps`), a launch offered where a row carries its `modes`;
 *     the plan shown whole, then Send -- each under the page busy fence,
 *     the wait counted on it (`web/ui-contract.md` § 10).  After a Send the
 *     folder is announced and read again, and the list read once the fence
 *     is down.
 *   * THE SERVER'S SENTENCES are drawn by the one renderer and toned by the
 *     one status writer (`web/ui-contract.md` § 5, § 12.1); the lines the
 *     terminal prints -- a job's, a plan's -- are shown as it prints them.
 *   * REFUSED BY THE GATE on running code here, the refusal's words stand in
 *     place of both cards.
 */
import { pageBusy } from "../lib/page-busy.js";
import { ask } from "../lib/server.js";

const $ = (id) => document.getElementById(id);
const dom = () => window.molbuilder.dom;
const node = (...a) => dom().node(...a);

//: How long Refresh rests after each read of the list, in seconds (the
//: person, 2026-12-28: "we limit the refresh button to be 30 sec timeout so
//: user won't be able to click it too often").
const REFRESH_REST_S = 30;

//: THIS PAGE'S NAME on its own writes' announcements (`web/projects.md` § 2).
const WRITER = "jobs";

//: The acts that take two clicks, each button's two labels.
const TWO_CLICKS = {
    stop:   ["Stop", "Really stop"],
    forget: ["Forget", "Really forget"],
    cancel: ["Cancel", "Really cancel"],
};

//: Each launch button, by the mode it sends (`job-system.md` § 6.0, *From
//: the Jobs tab*).
const LAUNCH_LABEL = { direct: "Run here", submit: "Submit" };

let resting = null;        // Refresh's rest, its next second's timer
let armed = null;          // {act, id}: the act armed, on the job it names
let noted = null;          // {id, shown, said, tone}: an act's answer, its job
let shownLog = null;       // {id, text}: the log shown, and on which job
let listed = null;         // the list's last answer, as drawn
let dir = "";              // the folder the Launch card shows
let planned = null;        // {group, named, mode, planId}: the plan shown
let projects = null;       // the sidebar's api


/* ---------- what the page says ---------- */

/* A STATUS LINE, through the one writer: the server's words drawn, toned;
 * hidden while it says nothing. */
function say(el, text, tone) {
    window.molbuilder.status.set(el, text || "", tone || "muted");
    el.hidden = !text;
}

/* LINES AS THE TERMINAL PRINTS THEM, in a block of their own. */
function lines(el, text) {
    if (el.textContent !== (text || "")) el.textContent = text || "";
    el.hidden = !text;
}

/* THE SERVER'S WORDS IN AN ELEMENT OF ITS OWN, drawn by the one renderer --
 * written again only when they changed. */
function words(el, text) {
    if (el.textContent !== dom().wordsText(text || "")) {
        el.replaceChildren(dom().codeWords(text || ""));
    }
    el.hidden = !text;
}

/* REFUSED BY THE GATE: its words in place of the list and the launch. */
function gated(text) {
    say($("jobs-gate"), text, "error");
    for (const id of ["jobs-list-card", "jobs-launch-card"]) {
        $(id).hidden = Boolean(text);
    }
}

/* THE CHILDREN OF `box`, KEPT BY THEIR KEY: each item's element -- the one
 * already there under its key, updated in place, else a new one -- in the
 * items' order, moved only where out of it; every other one removed.  A
 * read never takes the control the keys are on out of the page, nor a
 * selection or a row's sideways scroll (`ui-contract.md` § 4.1). */
function keep(box, attr, items, keyOf, make, update) {
    const there = new Map();
    for (const c of [...box.children]) there.set(c.getAttribute(attr), c);
    const wanted = items.map((item) => {
        const key = String(keyOf(item));
        let el = there.get(key);
        if (el) there.delete(key);
        else {
            el = make(item);
            el.setAttribute(attr, key);
        }
        update(el, item);
        return el;
    });
    for (const gone of there.values()) gone.remove();
    wanted.forEach((el, i) => {
        if (box.children[i] !== el) box.insertBefore(el, box.children[i] || null);
    });
}


/* ---------- the list ---------- */

/* READ THE LIST -- on opening, on Refresh, after each act: Refresh rests
 * while it reads and for `REFRESH_REST_S` after, whenever it was asked. */
async function readList() {
    clearTimeout(resting);
    const refresh = $("jobs-refresh");
    refresh.disabled = true;
    try {
        const r = await ask("/api/jobs");
        if (r.status === 403 || r.status === 404) {
            gated(r.error);
            return;
        }
        gated("");
        if (!r.ok) {
            say($("jobs-list-said"), r.error, "error");
            return;
        }
        paintList(r.body);
    } finally {
        rest(REFRESH_REST_S);
    }
}

/* REFRESH RESTING, its seconds left on it, then offered again -- one rest
 * at a time: two reads answered close together count one rest, from the
 * later. */
function rest(left) {
    clearTimeout(resting);
    const refresh = $("jobs-refresh");
    if (left <= 0) {
        refresh.disabled = false;
        refresh.textContent = "Refresh";
        resting = null;
        return;
    }
    refresh.disabled = true;
    refresh.textContent = "Refresh (" + left + " s)";
    resting = setTimeout(rest, 1000, left - 1);
}

function paintList(body) {
    listed = body;
    const jobs = body.jobs || [];
    const queue = body.queue;
    // AN ARMED ACT STAYS ARMED while its job is listed.
    const ids = new Set([...jobs.map((j) => j.id),
                         ...((queue && queue.jobs) || []).map((j) => j.id)]);
    if (armed && !ids.has(armed.id)) armed = null;
    say($("jobs-list-said"), body.said || "", "muted");
    // A FILE THAT DOES NOT READ is keyed by its path, as its row names it.
    keep($("jobs-mine"), "data-row", jobs, (j) => j.id || "file " + j.path,
         jobRowMade, jobRowDrawn);
    $("jobs-queue").hidden = !queue;
    if (!queue) return;
    // THE LIST NOT HAD, in its words and its tone; none, said so.
    if (queue.said) say($("jobs-queue-said"), queue.said, "warn");
    else say($("jobs-queue-said"), queue.jobs.length ? "" : "None.", "muted");
    lines($("jobs-queue-header"), queue.jobs.length ? queue.header : "");
    $("jobs-queue-head").hidden = !queue.jobs.length;
    keep($("jobs-queue-rows"), "data-row", queue.jobs, (j) => j.id,
         queueRowMade, queueRowDrawn);
}

/* A TWO-CLICK ACT'S LOOK: armed on its job, its second label. */
function armedLook(b) {
    const twice = TWO_CLICKS[b.dataset.act];
    if (!twice) return;
    const on = Boolean(armed && armed.act === b.dataset.act
                       && armed.id === b.dataset.job);
    if (b.textContent !== twice[on ? 1 : 0]) b.textContent = twice[on ? 1 : 0];
    b.className = on ? "danger" : "";
}

/* A ROW'S BUTTONS, kept by their act: each `{act, label, off?}`. */
function drawButtons(box, id, wanted) {
    keep(box, "data-act", wanted, (w) => w.act,
         () => node("button", { type: "button", "data-job": id }),
         (b, w) => {
             if (w.off === undefined) delete b.dataset.off;
             else b.dataset.off = w.off;
             if (TWO_CLICKS[w.act]) armedLook(b);
             else if (b.textContent !== w.label) b.textContent = w.label;
         });
    box.hidden = !wanted.length;
}

/* WHAT AN ACT SAID OF ITS JOB, in the job's row: what a first click shows,
 * as the terminal shows it, or the act's answer in its words and tone. */
function notesMade() {
    return [node("pre", { class: "jobs-lines jobs-shown", hidden: true }),
            node("p", { class: "status jobs-said", hidden: true })];
}

function notesDrawn(shown, said, id) {
    const note = noted && noted.id === id ? noted : null;
    lines(shown, note ? note.shown : "");
    say(said, note ? note.said : "", note && note.tone);
}

/* ONE JOB, as `jobs status` prints it, and the acts that take it: its
 * lines, its buttons, why it offers no Stop, what an act said, its log
 * once shown. */
function jobRowMade() {
    return node("div", { class: "jobs-row" },
                node("pre", { class: "jobs-lines" }),
                node("div", { class: "fdf-actions jobs-acts" }),
                node("p", { class: "hint" }),
                ...notesMade(),
                node("pre", { class: "jobs-lines jobs-log" }));
}

function jobRowDrawn(row, job) {
    const [text, box, why, shown, said, log] = row.children;
    if (text.textContent !== job.lines.join("\n")) {
        text.textContent = job.lines.join("\n");
    }
    const acts = job.acts || {};
    const takes = (act) => Boolean(acts[act] && acts[act].takes);
    const wanted = [];
    if (job.id) {
        row.dataset.job = job.id;
        if (takes("stop")) wanted.push({ act: "stop" });
        if (takes("notify")) {
            // MESSAGES OFF while any run of it sends them, else on.
            const sending = (job.members || []).some(
                (m) => m.notify_off === false);
            wanted.push({ act: "notify", off: sending ? "true" : "false",
                          label: sending ? "Messages off" : "Messages on" });
        }
        if (takes("log")) wanted.push({ act: "log", label: "Log" });
        if (takes("forget")) wanted.push({ act: "forget" });
    }
    drawButtons(box, job.id, wanted);
    // WHY THERE IS NO STOP, said where a going job offers none.
    words(why, job.going && !takes("stop") && acts.stop ? acts.stop.why : "");
    notesDrawn(shown, said, job.id);
    lines(log, shownLog && shownLog.id === job.id ? shownLog.text : "");
}

/* ONE QUEUE JOB MOLBUILDER DID NOT LAUNCH, in the scheduler's own line. */
function queueRowMade(job) {
    return node("div", { class: "jobs-row", "data-job": job.id },
                node("pre", { class: "jobs-lines" }),
                node("div", { class: "fdf-actions" },
                     node("button", { type: "button", "data-act": "cancel",
                                      "data-job": job.id }),
                     node("span", { class: "hint" }, "writes no ledger")),
                ...notesMade());
}

function queueRowDrawn(row, job) {
    const [line, box, shown, said] = row.children;
    if (line.textContent !== job.line) line.textContent = job.line;
    armedLook(box.firstChild);
    notesDrawn(shown, said, job.id);
}

/* AN ACT'S ANSWER, on the job that asked: what its first click shows, or
 * what it said -- its refusal too -- drawn in that job's row. */
function noteOn(id, note) {
    noted = Object.assign({ id, shown: "", said: "", tone: null }, note);
    if (listed) paintList(listed);
}

const ACT_URL = {
    stop: (id) => `/api/jobs/${encodeURIComponent(id)}/stop`,
    forget: (id) => `/api/jobs/${encodeURIComponent(id)}/forget`,
    cancel: (id) => `/api/jobs/queue/${encodeURIComponent(id)}/cancel`,
};

/* STOP, FORGET, CANCEL: the first click shows what the second does. */
async function twoClicks(act, id) {
    if (!(armed && armed.act === act && armed.id === id)) {
        const r = await ask(ACT_URL[act](id),
                            { method: "POST", body: { dry: true } });
        if (!r.ok) {
            noteOn(id, { said: r.error, tone: "error" });
            return;
        }
        armed = { act, id };
        noteOn(id, { shown: r.body.shown.join("\n") });
        return;
    }
    // DISARMED AS IT ACTS: its first label back while it is asked.
    armed = null;
    if (listed) paintList(listed);
    const r = await ask(ACT_URL[act](id), { method: "POST", body: {} });
    noteOn(id, r.ok ? { said: r.body.said.join("\n"), tone: "ok" }
                    : { said: r.error, tone: "error" });
    await readList();
}

async function notify(id, off) {
    const r = await ask(`/api/jobs/${encodeURIComponent(id)}/notify`,
                        { method: "POST", body: { off } });
    noteOn(id, r.ok ? { said: r.body.said.join("\n"), tone: "ok" }
                    : { said: r.error, tone: "error" });
    await readList();
}

/* A JOB'S LOG, under its row, kept there through the reads -- as `jobs
 * log` prints it. */
async function showLog(id) {
    const r = await ask(`/api/jobs/${encodeURIComponent(id)}/log`);
    if (!r.ok) {
        noteOn(id, { said: r.error, tone: "error" });
        return;
    }
    shownLog = { id, text: r.body.lines.join("\n") };
    if (listed) paintList(listed);
}

/* ANYTHING ELSE DISARMS (`ui-contract.md` § 11): any other click or typing
 * on the tab, seen before the control it lands on acts -- and what the
 * first click showed goes with it. */
function disarmOn(ev) {
    if (!armed) return;
    const b = ev.target && ev.target.closest
        ? ev.target.closest("button[data-act]") : null;
    if (b && b.dataset.act === armed.act && b.dataset.job === armed.id) return;
    armed = null;
    noted = null;
    if (listed) paintList(listed);
}

function onListClick(ev) {
    const b = ev.target && ev.target.closest
        ? ev.target.closest("button[data-act]") : null;
    if (!b) return;
    const { act, job } = b.dataset;
    if (TWO_CLICKS[act]) twoClicks(act, job);
    else if (act === "notify") notify(job, b.dataset.off === "true");
    else if (act === "log") showLog(job);
}


/* ---------- the Launch card ---------- */

/* THE LAUNCH'S ANSWER: its lines as the terminal prints them, or its
 * refusal in its words. */
function launchSaid(r) {
    lines($("jobs-launch-lines"), r && r.ok ? r.body.said.join("\n") : "");
    say($("jobs-launch-said"), r && !r.ok ? r.error : "", "error");
}

async function loadFolder(next) {
    // ANOTHER FOLDER: the last launch's answer was another folder's.
    if ((next || "") !== dir) launchSaid(null);
    dir = next || "";
    planned = null;
    $("jobs-plan").hidden = true;
    const steps = $("jobs-steps");
    steps.replaceChildren();
    const folder = $("jobs-folder");
    if (!dir) {
        say(folder, "Pick a calculation folder in the sidebar to launch it.",
            "muted");
        return;
    }
    say(folder, dir, "muted");
    const r = await ask("/api/results/dir?path=" + encodeURIComponent(dir));
    if (dir !== next) return;               // the sidebar moved meanwhile
    if (!r.ok) {
        say(folder, r.error, "error");
        return;
    }
    const ladder = r.body.ladder;
    if (!ladder) {
        say(folder, dir + " is not a calculation's root: nothing to launch "
            + "here.", "muted");
        return;
    }
    if (ladder.unread) {
        say(folder, ladder.unread, "error");
        return;
    }
    steps.replaceChildren(...(ladder.steps || []).map(stepRow));
}

/* WHAT A ROW LAUNCHES, as its line names it: the failed stage it launches
 * again (`stage`), else its group. */
function launchOf(row) {
    return row.stage ? { stage: row.stage } : { group: row.group };
}

/* ONE GROUP'S NEXT STEP, its head in the words Results and Task setup draw
 * the same row in -- *group N (stages) -- words -- next* -- then its lines
 * and the buttons its `modes` carry. */
function stepRow(row) {
    const named = launchOf(row);
    const buttons = (row.modes || []).map((mode) => node("button", {
        type: "button", "data-mode": mode, "data-group": row.group,
    }, LAUNCH_LABEL[mode] || mode));
    for (const b of buttons) {
        b.addEventListener("click",
                           () => showPlan(row.group, named, b.dataset.mode));
    }
    return node("div", { class: "jobs-row", "data-group": row.group },
                node("div", {},
                     "group " + row.group + " (" + row.stages.join(", ")
                     + ") \u2014 ", dom().codeWords(row.words),
                     row.next ? " \u2014 next" : ""),
                row.lines.length
                    ? node("pre", { class: "jobs-lines" }, row.lines.join("\n"))
                    : null,
                buttons.length
                    ? node("div", { class: "fdf-actions" }, ...buttons)
                    : null);
}

/* THE KEYS ON THE ROW'S LAUNCH BUTTON once the folder is drawn again --
 * the mode sent, else the row's first -- where the row still offers one;
 * else on the launch's answer (`ui-contract.md` § 10). */
function focusLaunch(group, mode) {
    const row = $("jobs-steps").querySelector(`[data-group="${group}"]`);
    const b = row && (row.querySelector(`button[data-mode="${mode}"]`)
                      || row.querySelector("button"));
    (b || $("jobs-launch-lines")).focus({ preventScroll: true });
}

async function launchCall(body) {
    return ask("/api/jobs/launch", { method: "POST",
                                     body: Object.assign({ dest: dir }, body) });
}

/* THE PLAN SHOWN WHOLE, nothing written -- under the page busy fence, the
 * wait counted on it. */
function showPlan(group, named, mode) {
    planned = null;
    $("jobs-plan").hidden = true;
    launchSaid(null);
    return pageBusy.run("Planning the launch\u2026", [], async () => {
        pageBusy.counted();
        const r = await launchCall(Object.assign({ mode, plan: true }, named));
        if (!r.ok) {
            launchSaid(r);
            return;
        }
        planned = { group, named, mode, planId: r.body.plan_id };
        $("jobs-plan-lines").textContent = r.body.shown.join("\n");
        $("jobs-plan").hidden = false;
    });
}

/* SEND: the plan shown, the answer to the terminal's question -- under the
 * fence until it is answered and the folder read again; the list read
 * after, a read taking no fence. */
async function send() {
    if (!planned) return;
    const { group, named, mode, planId } = planned;
    planned = null;
    const sent = await pageBusy.run("Sending\u2026", [], async () => {
        pageBusy.counted();
        const r = await launchCall(Object.assign({ mode, plan_id: planId },
                                                 named));
        $("jobs-plan").hidden = true;
        launchSaid(r);
        if (r.ok) {
            // THE FOLDER THE LAUNCH WROTE, announced; this page reads it
            // again itself, once.
            projects.publishFolderChanged(r.body.folder, WRITER);
            await loadFolder(dir);
        }
        focusLaunch(group, mode);
        return r.ok;
    });
    if (sent) await readList();
}


/* ---------- wiring ---------- */

function start(api) {
    projects = api;
    $("jobs-refresh").addEventListener("click", () => readList());
    $("jobs-mine").addEventListener("click", onListClick);
    $("jobs-queue-rows").addEventListener("click", onListClick);
    $("jobs-send").addEventListener("click", send);
    document.addEventListener("click", disarmOn, true);
    document.addEventListener("input", disarmOn, true);
    // THE SELECTION MOVING replaces the folder; the folder's files changing
    // -- another writer's -- reads it again.
    projects.onChange((sel) => {
        const next = (sel && sel.dir) || "";
        if (next !== dir) loadFolder(next);
    });
    projects.onFolderChanged((ev) => {
        if (ev && ev.by === WRITER) return;
        if (dir && ev && ev.dir === projects.folderKey(dir)) loadFolder(dir);
    });
    readList();
}

window.molbuilder.runtime.whenReady("projects").then(start).catch((e) => {
    say($("jobs-folder"), "The projects sidebar did not load: "
        + ((e && e.message) || e), "error");
});
