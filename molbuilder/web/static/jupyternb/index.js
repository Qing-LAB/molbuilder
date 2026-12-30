/* The JupyterNB tab -- ten states, in one table.
 *
 * Contract: docs/web/jupyter.md § 4.  What this file is careful about:
 *
 *   * NOTHING IS STARTED BY LOOKING.  Opening the tab probes and reports;
 *     starting a notebook runs code as the account serving this page, so it
 *     is a thing a person asks for (`jupyter.md` 4, access-control.md 6).
 *   * THE ENV IS OPT-IN.  "not installed" is an ordinary state with an
 *     install command as its answer -- not a Start button that would fail.
 *   * WHERE A NOTEBOOK LANDS is decided by LAB's own file browser, not by
 *     molbuilder.  The projects sidebar -- mounted here but not shown -- only
 *     decides which folder Lab OPENS at, once, when the frame is first
 *     pointed.  The server is rooted at the projects tree and cannot be
 *     re-rooted without a restart, so that root is what it can reach.
 *   * ONE SENTENCE, ONE ROW.  The page has no heading and no lede; this
 *     message is the whole of what the tab says, so each state's text has to
 *     carry what you can do from here, not just what is true.
 *
 * THE STATES ARE A TABLE, AND WAITING HAS ONE RULE (`web/jupyter.md`):
 * a state is entered, and `STATES` says how long it may last and what it
 * becomes when that runs out.  The table below and `jupyter.md` § 4 are the
 * same list.
 *
 * AND EVERY STATE EITHER POLLS OR OFFERS A BUTTON (`web/jupyter.md`).
 */
// THE ONE READER of a server's answer (`ui-contract.md` § 12).
import { ask } from "../lib/server.js";
import { relative } from "../lib/path-utils.js";
import { dragEdge } from "../lib/drag-edge.js";

const $ = (id) => document.getElementById(id);

const state   = $("nb-state");
const actions = $("nb-actions");
const cmd     = $("nb-cmd");
const wrap    = $("nb-frame-wrap");
const frame   = $("nb-frame");

/** Set the one message.  Strings become TEXT NODES and never markup: a path
 *  in the running state is chosen by the person, so a folder called
 *  `<img onerror=...>` would run through innerHTML. */
function say(...parts) {
  state.className = "status nb-msg";
  window.molbuilder.status.tone(state, null);
  // THE SERVER'S WORDS, DRAWN (`lib/dom.js`, ui-contract.md § 12.1).
  state.replaceChildren(...parts.map((p) =>
    typeof p === "string" ? window.molbuilder.dom.codeWords(p) : p));
}

/** The same message, in the shell's error tone (`status.tone`) -- the ONE
 *  home for that severity is page-shell.css (`ui-contract.md` 5). */
function sayError(...parts) {
  say(...parts);
  window.molbuilder.status.tone(state, "error");
}

/** A `<code>` span for the message -- the only element it ever contains. */
const code = (text) =>
  Object.assign(document.createElement("code"), { textContent: text });

/** A STATE'S CONTROLS, DRAWN AFRESH: the row under the message, and the
 *  page's own control on the tab line (`molbuilder.tabLine.control`) --
 *  emptied together wherever the page draws a state, so no control outlives
 *  the state it belongs to. */
function clearControls() {
  actions.replaceChildren();
  window.molbuilder.tabLine.control(null);
}

function button(label, onClick, opts = {}) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = label;
  if (opts.primary) b.className = "primary";
  b.addEventListener("click", onClick);
  return b;
}

/** WHAT IS IN THE FRAME, by identity -- the notebook's port and its
 *  shepherd's pid: what "is the frame pointing at this live server?" means. */
let framedKey = null;

/** Set when the person clicks Start, cleared the moment something is running.
 *  THE START ENDPOINT CANNOT REPORT AN ASYNCHRONOUS FAILURE: it answers 202
 *  when the signal is DELIVERED, and the supervisor's handler is a no-op if
 *  it holds no notebook argv.  A shepherd that starts and exits at once (a
 *  broken env) reads the same.  Without this the tab just redrew the Start
 *  button: click, nothing, click, nothing. */
let startAsked = false;

/** Set when the sidebar's start could not resolve the projects root.  Once
 *  true, `opening` never matches again and `framed` opens at the projects
 *  root -- a worse default than the selected folder and a far better one
 *  than a tab that waits forever. */
let rootIsLost = false;

/** Is there a projects-root door on this page at all?  In `opening`'s `when`
 *  rather than inside it: with no door there is nothing to wait FOR, so the
 *  honest answer is that this is not the waiting state -- `framed` takes it
 *  and opens at the root. */
function hasRootDoor() {
  const p = (window.molbuilder && window.molbuilder.projects) || null;
  return !!(p && typeof p.whenProjectsRoot === "function");
}

/** The selected folder, relative to the projects root -- Lab's own path shape.
 *
 *  Three answers, and the third is the one that matters:
 *    * a path   -- that folder
 *    * ""       -- the projects root itself
 *    * null     -- **NOT KNOWN YET**.
 *
 *  `getCurrentDir` reads sessionStorage and answers immediately, but
 *  `getProjectsRoot` returns "" until the sidebar has resolved
 *  `/api/files/roots` -- an async bootstrap that is usually still in flight
 *  when this page first renders.  Answering "" then would open the frame at
 *  the ROOT, and Lab's Launcher creates a notebook in the folder the frame is
 *  showing, so the caller waits instead (reported 2026-09-14).
 */
function selectedRelative() {
  const p = (window.molbuilder && window.molbuilder.projects) || null;
  if (!p || typeof p.getProjectsRoot !== "function") return "";
  const root = p.getProjectsRoot() || "";
  if (!root) return null;                    // bootstrap still in flight
  const dir = (p.getCurrentDir && p.getCurrentDir()) || "";
  return relative(dir, root) || "";
}

function labUrl(st, rel) {
  // `/lab/tree/<path>` is JupyterLab's own "open here" URL.  No token: the
  // pass-through presents it to Jupyter itself (`jupyter.md` § 2).
  //
  // ON THIS PAGE'S OWN ADDRESS: `st.base` is the path molbuilder passes
  // through to the notebook (`jupyter.md` § 2), so the frame is the page's
  // own origin -- through a tunnel or a portal that forwards molbuilder's
  // one port, the notebook comes with it.  `st.url` is where the notebook
  // listens on the server's own machine, and is not used here.
  //
  // CLEAN ON A NEW SERVER, PERSISTENT WHILE ONE RUNS (user, 2026-09-15).
  //
  // The reset happens once, server-side, when the notebook server starts
  // (`jupyter.prepare_lab_home`), because leaving /jupyternb destroys the
  // iframe and a tab switch is a load.  So there is nothing to reset here
  // and exactly one thing to decide: does Lab have a workspace to restore?
  //
  //   * NO  -- first framing since the server started, so carry the folder
  //            the projects sidebar selected and let Lab open there.
  //   * YES -- somebody has been working in it.  Carry NO tree path, so
  //            nothing competes with the restore.
  //
  // Asking the server (`st.workspace_saved`) rather than remembering in the
  // browser is what keeps the two halves from disagreeing: the wipe and the
  // flag read the same directory.  It also means the tree path and a restore
  // are never sent together, so Lab's own precedence between them -- which
  // molbuilder has not measured -- cannot decide anything here.
  const path = (rel && !st.workspace_saved)
    ? `/tree/${rel.split("/").map(encodeURIComponent).join("/")}`
    : "";
  return `${st.base}/lab${path}`;
}

/** Run `fn` once the sidebar's start has answered: the projects root, or
 *  why it could not resolve it (`projects.md` § 5) -- then the root is lost.
 *  Asked once: a second call waits on nothing more. */
let rootAsked = false;
function whenRootKnown(fn) {
  // NO DOOR CHECK HERE.  `hasRootDoor()` is that question's one home and
  // `opening.when` already asks it.
  if (rootAsked) return;
  rootAsked = true;
  window.molbuilder.projects.whenProjectsRoot().then((answer) => {
    if (!answer.ok) rootIsLost = true;
    fn();
  });
}

/* ---- Lab beside a molbuilder tab (`web/jupyter.md` § 4.4) ---------------
 *
 * Two layouts: WHOLE, Lab the whole width -- the page's layout until the
 * person asks for the other -- and BESIDE, a molbuilder tab in a frame on the
 * left, Lab on the right, the boundary between them.  Offered in state (4),
 * `framed`, alone.
 *
 * NOTHING HERE MOVES LAB'S FRAME: the left frame goes in before it and comes
 * out again, the boundary is shown and hidden, and a frame taken out of the
 * page is a reload.  WHOLE HAS NO LEFT FRAME AT ALL, rather than a hidden
 * one: a page out of sight would go on asking the server -- a Results view
 * polling, the Jobs list -- for no one.
 *
 * THE LEFT FRAME LIVES AS LAB'S DOES: a state that only hides Lab -- Lab not
 * answering for a moment, a status not read -- hides the tab beside it too,
 * both kept for when they are shown again; Lab gone takes it out, as it
 * blanks Lab.
 *
 * KEPT (`pagePrefs`, `runtime.md` § 3): the layout and the left frame's
 * address for this browser tab's session; the boundary, the left frame's
 * share of the width, in this browser.
 */
const prefs = window.molbuilder.pagePrefs;
const LAYOUT = "jupyternb_layout";              // "beside", or none: whole
const BESIDE_TAB = "jupyternb_beside_tab";      // the left frame's address
const BOUNDARY = "jupyternb_boundary";          // lasting: the left's share
const SHARE = "--nb-beside-share";
const MIDDLE = 0.5;

const boundary = $("nb-boundary");
let besideFrame = null;                         // the left frame, while in

const besideWanted = () => prefs.read(LAYOUT) === "beside";

function setShare(share) {
  wrap.style.setProperty(SHARE, String(share));
}

/** The left frame's share: what the boundary was left at, else the middle. */
function keptShare() {
  const kept = parseFloat(prefs.read(BOUNDARY, { lasting: true }));
  return Number.isFinite(kept) ? kept : MIDDLE;
}

/** The left frame has shown a page: the line lights its tab, and its
 *  address is kept.  A page of no tab lights none; an error page the
 *  browser drew is another origin's: its address refuses to be read, and
 *  it is left as it is. */
function besideShown() {
  let path, address;
  try {
    const where = besideFrame.contentWindow.location;
    path = where.pathname;
    address = path + where.search + where.hash;
  } catch (_) { return; }
  prefs.write(BESIDE_TAB, address);
  window.molbuilder.tabLine.light(path);
}

/** The tab beside Lab, in the page and the line's: put in the first time,
 *  named again by the line when it is shown again after a state that hid it
 *  (the heartbeat's re-entry names the same tab). */
function putBesideIn() {
  if (besideFrame) besideShown();
  else putBesideFrame();
  window.molbuilder.tabLine.openWith((href) => { besideFrame.src = href; });
}

function putBesideFrame() {
  besideFrame = document.createElement("iframe");
  besideFrame.className = "nb-frame nb-frame--beside";
  besideFrame.title = "A molbuilder tab beside JupyterLab";
  besideFrame.setAttribute(window.molbuilder.besideLab.MARK, "");
  // ITS ADDRESS BEFORE IT GOES IN, so it loads that page first and never a
  // blank one this page would read and keep.  THE LANDING TAB the first
  // time: `/` is the landing redirect (`TABS[0]`).
  besideFrame.src = prefs.read(BESIDE_TAB) || "/";
  besideFrame.addEventListener("load", besideShown);
  setShare(keptShare());
  wrap.insertBefore(besideFrame, boundary);
  boundary.hidden = false;
}

/** The line the page's own again: a tab chosen leaves the page. */
function lineToPage() {
  if (!besideFrame) return;
  window.molbuilder.tabLine.openWith(null);
  window.molbuilder.tabLine.light(null);
}

function takeBesideOut() {
  if (!besideFrame) return;
  lineToPage();
  besideFrame.remove();
  besideFrame = null;
  boundary.hidden = true;
}

/** Lab and the tab beside it shown, or out of sight together, both kept
 *  (`jupyter.md` § 4.4): out of sight, the line is the page's own until
 *  they are shown again. */
function showFrames(shown) {
  wrap.hidden = !shown;
  if (!shown) lineToPage();
}

/** NOTHING RUNNING MEANS NOTHING TO SHOW: Lab's frame blanked, and the tab
 *  beside it taken out with it. */
function blankLab() {
  if (frame.src && frame.src !== "about:blank") frame.src = "about:blank";
  framedKey = null;
  takeBesideOut();
}

/** The layout the person keeps, drawn: state (4) only. */
function drawLayout() {
  if (besideWanted()) putBesideIn(); else takeBesideOut();
}

/** The one switch, its words the layout it brings, on the tab line beside
 *  JupyterLab's entry (`molbuilder.tabLine.control`, `web/jupyter.md`
 *  § 4.4): the layout kept, then the page drawn again from the status it
 *  last drew. */
function layoutButton() {
  const beside = besideWanted();
  return button(beside ? "Full view" : "Split view",
    () => {
      prefs.write(LAYOUT, beside ? null : "beside");
      render(drawn);
    });
}

/* THE BOUNDARY, dragged as the sidebar's edge is (the one drag edge). */
dragEdge(boundary, {
  start: () => besideFrame.getBoundingClientRect().width,
  move: (width) => setShare(width / wrap.clientWidth),
  // KEPT AS DRAWN: the share the frame took after its least widths, so a
  // drag past a bound keeps the bound.
  end: () => prefs.write(
    BOUNDARY,
    String(besideFrame.getBoundingClientRect().width / wrap.clientWidth),
    { lasting: true }),
  reset: () => {
    prefs.write(BOUNDARY, null, { lasting: true });
    setShare(MIDDLE);
  },
});

/* ---- Waiting: one rule ---------------------------------------------------
 *
 * A state may declare `budgetMs`, and when the tab has been in it for that
 * long without leaving, it renders `expired` instead.  MILLISECONDS, not a
 * poll count, so each state keeps the wake-up that suits it.
 *
 * ENTERING resets the clock, and that is the ONLY reset. */
let currentState = null;
let enteredAt = 0;
let pollTimer = null;

function stopPolling() {
  if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
}

function pollSoon(ms) {
  stopPolling();
  pollTimer = setTimeout(refresh, ms);
}

/** WHAT THE KERNEL HAS TO WORK WITH, in words: the recipe's own list, which
 *  the status answers (`kernel_packages`, `envs.recipes`). */
function kernelWords(st) {
  const pkgs = (st && st.kernel_packages) || [];
  const listed = pkgs.length > 1
    ? pkgs.slice(0, -1).join(", ") + " and " + pkgs[pkgs.length - 1]
    : pkgs.join("");
  return "the notebook env's own python" + (listed ? " — " + listed : "");
}

/* ---- The states ----------------------------------------------------------
 *
 * FIRST MATCH WINS, so the order is the contract; `jupyter.md` § 4 lists them
 * in this order.  Each row:
 *
 *   when(st)   -- is this the state?  `st` is the status payload.
 *   enter(st)  -- draw it.  May append buttons; must not poll.
 *   frame      -- are the frames shown?  (absent = no)
 *   pollMs     -- ask again after this long.  (absent = nothing to wait for)
 *   budgetMs   -- how long this state may last before `expired` takes over.
 *   expired(st)-- draw the give-up state.  Same freedom as `enter`.
 */
const STATES = [
  {
    // (1) The env is not installed.  An opt-in env, so this is ordinary.
    name: "env-missing",
    when: (st) => !st.env_installed,
    enter: (st) => {
      say(`JupyterLab is optional and its env (${st.env_name}) is not `
          + `installed. Install it, then reload this tab:`);
      cmd.textContent = st.install_command;
      cmd.hidden = false;
    },
    // SLOWLY, because this is the one poll that costs a subprocess: when the
    // env is absent the status endpoint re-asks the manager rather than
    // trusting a snapshot bound at process start.  Sixty seconds is enough
    // that "install it, then reload this tab" stops being the only way, and
    // rare enough that an idle tab is not running `conda env list` at people.
    pollMs: 60000,
  },
  {
    // (2) Running, and this viewer may not control it.
    //
    // NOT YOURS, NO FRAME.  Every `/jupyter/` request from this viewer would
    // be refused by the same gate as the buttons (`jupyter.md` § 6), so a
    // frame would show only refusals.
    name: "not-yours",
    when: (st) => st.running && st.answering && !st.may_control,
    enter: () => say(
      "A notebook server is running on this machine, but using it means "
      + "running code as the account serving this page — so it is an admin "
      + "action. Ask whoever administers this server."),
    pollMs: 30000,
  },
  {
    // (3) Answering, but the sidebar has not resolved its root yet.
    //
    // WAIT ON THE DOOR, NOT A TIMER.  The sidebar's start answers the
    // moment it has the root (and at once if it already has), so there is
    // nothing to poll for -- and no budget: a start that cannot resolve the
    // root answers too, and the tab opens at the projects root
    // (`rootIsLost`).
    name: "opening",
    // `!st.workspace_saved` BECAUSE THE FOLDER IS ONLY USED WHEN THERE IS
    // NOTHING TO RESTORE (`labUrl`), so a notebook left open is never hidden
    // behind a wait for a value that would be thrown away.
    when: (st) => st.running && st.answering && !rootIsLost
                  && !st.workspace_saved
                  && hasRootDoor() && selectedRelative() === null,
    enter: () => {
      say("Opening JupyterLab…");
      whenRootKnown(refresh);
    },
  },
  {
    // (4) Up and answering -- frame it.
    name: "framed",
    when: (st) => st.running && st.answering,
    frame: true,
    // A SLOW HEARTBEAT, not silence: Jupyter's own idle shutdown (an hour)
    // can take the server out from under the frame, and this is what lets
    // the row and the frame both notice.
    pollMs: 30000,
    enter: (st) => {
      // `selectedRelative()` is null only while the root is unknown, and
      // state (3) owns that -- except when it gave up, where null now means
      // the projects root itself.
      const rel = selectedRelative();
      const key = `${st.port}|${st.pid}`;
      if (framedKey !== key) {
        framedKey = key;
        frame.src = labUrl(st, rel === null ? "" : rel);
      }
      // WHAT IS OPEN, AND WHERE -- Jupyter's own answer (`open_notebooks`),
      // not a guess: the row states the full path of every notebook Lab has
      // open and names the control that decides where the next one lands.
      const open = Array.isArray(st.open) ? st.open : [];
      const said = ["The kernel is " + kernelWords(st) + ". "];
      if (open.length) {
        said.push(open.length === 1 ? "Open: " : `Open (${open.length}): `);
        open.forEach((nb, i) => {
          if (i) said.push(", ");
          said.push(code(nb.path || "?"));
        });
        said.push(". ");
      }
      said.push("A new notebook is saved in the folder Lab's own file "
                + "browser is showing.");
      say(...said);
      drawLayout();
      window.molbuilder.tabLine.control(layoutButton());
      if (st.may_control) actions.appendChild(stopButton());
    },
  },
  {
    // (5) The process is up but not serving yet -- starting, or wedged.
    //
    // ITS OWN BUDGET, not the Start button's.  Keying this on the start
    // attempt would bound it only for someone who had just clicked Start --
    // a tab OPENED onto an already-wedged notebook has made no attempt and
    // would poll forever, which is the case this bound exists for.  Each
    // poll costs the server two blocking probes of Jupyter.
    name: "starting",
    when: (st) => st.running && !st.answering,
    enter: () => say("Starting JupyterLab… it is up but not answering yet."),
    pollMs: 1500,
    budgetMs: 30000,
    expired: (st) => {
      sayError("The notebook process is up but never started answering. "
               + "It is wedged, or a cold first start is still importing. "
               + "Check again, or stop it and read the notebook log.");
      actions.appendChild(recheckButton());
      if (st.may_control) actions.appendChild(stopButton());
    },
  },
  {
    // (6) Asked for a start, and nothing has come up yet.
    name: "asked",
    when: (st) => startAsked && !st.running,
    enter: () => say("Starting…"),
    pollMs: 1200,
    budgetMs: 15000,
    expired: (st) => {
      startAsked = false;
      // A PORT CLASH IS THE ONE CAUSE THE SERVER CAN NAME, so say it instead
      // of a list of things to go and check.  The notebook port is
      // `serve + 1`, so two molbuilders on adjacent ports collide by
      // construction (`jupyter.port_clash`).
      if (st.port_clash) {
        sayError("Asked for a notebook and none started: " + st.port_clash);
        // EVERY STATE POLLS OR OFFERS A BUTTON (`jupyter.md` § 5): this one
        // polls no more, so it offers the check -- the port freed, the
        // person asks again here instead of reloading the tab.
        actions.appendChild(recheckButton());
        return;
      }
      // TWO LOGS, AND THEY HOLD DIFFERENT FAILURES.  Everything
      // `_start_jupyter` cannot do -- no argv, the log could not be opened,
      // the spawn raised -- is in the
      // SERVE log, because the notebook log is the thing that could not be
      // started.  Everything jupyter-server itself refuses is in the
      // NOTEBOOK log.
      sayError("Asked for a notebook and none started. `"
               + window.molbuilder.typed("serve", "status")
               + "` names the server log; `"
               + window.molbuilder.typed("jupyter", "status")
               + "` names the notebook log, which is where jupyter's own "
               + "refusals are written.");
      actions.appendChild(recheckButton());
    },
  },
  {
    // (7) Nothing running, and nothing that could hold one.
    //
    // NOT `molbuilder jupyter start` -- that verb signals the supervisor, so
    // it is the one command guaranteed to fail in exactly this state, and
    // the CLI's own docstring says so.  `serve start` is the answer.
    name: "unsupervised",
    when: (st) => !st.supervised,
    enter: () => say(
      "JupyterLab is not running, and this molbuilder cannot start one "
      + "-- it was started with `serve foreground` or `--no-supervise`. "
      + "Restart it with `" + window.molbuilder.typed("serve", "start")
      + "` and the button appears here."),
    pollMs: 30000,
  },
  {
    // (8) Nothing running, and this caller may not start one.
    name: "no-control",
    when: (st) => !st.may_control,
    enter: () => say(
      "JupyterLab is not running. Starting one runs code on this machine, "
      + "so it is an admin action — ask whoever administers this server, or "
      + "start it there with `" + window.molbuilder.typed("jupyter", "start")
      + "`."),
    pollMs: 30000,
  },
  {
    // (9) Installed, nothing running, and the person may ask.
    name: "idle",
    when: () => true,
    // A HEARTBEAT, so a notebook started from a TERMINAL replaces the Start
    // button without a page reload (`web/jupyter.md`).  Cheap here -- with
    // nothing running, `status` makes no HTTP call at all.
    pollMs: 15000,
    enter: (st) => {
      say("Start JupyterLab to write notebooks under your projects tree. Its "
          + "kernel is " + kernelWords(st) + ". It runs as the account "
          + "serving this page and stops when molbuilder stops.");
      actions.appendChild(button("Start JupyterLab", async () => {
        say("Starting…");
        clearControls();
        const res = await ask("/api/jupyter/start", { method: "POST" });
        if (!res.ok) {
          // AND A WAY FORWARD: the click emptied the action row and
          // `render` had already stopped polling.
          sayError(`Could not start it: ${res.error}`);
          actions.appendChild(recheckButton());
          return;
        }
        startAsked = true;
        // Leave `asked` a clean entry, so its budget starts now, and let
        // the TABLE say how soon to look.
        currentState = null;
        refresh();
      }, { primary: true }));
    },
  },
];

/** (10) The status endpoint could not be asked.  Not in `STATES` because it
 *  is reached without a payload -- there is nothing to match `when` against.
 *  A HICCUP MUST NOT BE TERMINAL, so it always offers a retry. */
function unreachable(err) {
  stopPolling();
  currentState = "unreachable";
  clearControls();
  cmd.hidden = true;
  showFrames(false);
  sayError("The notebook's state could not be read: "
           + (err.message || err));
  actions.appendChild(button("Try again", () => {
    say("Checking…");
    refresh();
  }, { primary: true }));
}

/** A way out of any state that has stopped polling.
 *
 *  EVERY GIVE-UP MUST OFFER ONE (`web/jupyter.md`): `render` returns right
 *  after `expired`, before it schedules anything. */
function recheckButton(label = "Check again") {
  return button(label, () => {
    say("Checking…");
    currentState = null;        // a fresh entry, so budgets start over
    refresh();
  }, { primary: true });
}


function stopButton() {
  return button("Stop JupyterLab", async () => {
    say("Stopping…");
    const res = await ask("/api/jupyter/stop", { method: "POST" });
    if (!res.ok) {
      // REFUSED, so change nothing: blanking the frame would tear Lab down
      // -- layout, open documents and any unsaved editor state -- for a stop
      // that never happened.
      sayError(`Could not stop it: ${res.error}`);
      actions.appendChild(recheckButton());
      return;
    }
    blankLab();
    currentState = null;
    refresh();          // the table decides what comes next, not a number here
  });
}

/** First match wins.  `idle` ends the table with `when: () => true`, so this
 *  always answers -- the table is total by construction, not by a fallback
 *  branch nothing can reach. */
const pick = (st) => STATES.find((s) => s.when(st));

/** The status the page last drew, for the layout's switch to draw again. */
let drawn = null;

function render(st) {
  drawn = st;
  clearControls();
  cmd.hidden = true;
  stopPolling();
  // NOTHING RUNNING: whatever is in the frames belongs to a server that is
  // gone; blanked here, once, rather than leaving every later branch to
  // remember.
  if (!st.running) {
    blankLab();
  } else {
    // THE START WORKED, SO STOP COUNTING -- the one place this is cleared.
    startAsked = false;
  }

  const s = pick(st);
  const now = Date.now();
  if (s.name !== currentState) { currentState = s.name; enteredAt = now; }
  const spent = now - enteredAt;

  showFrames(Boolean(s.frame));
  if (s.budgetMs && spent >= s.budgetMs) {
    s.expired(st);
    return;                       // a give-up state waits for a person
  }
  s.enter(st);
  if (s.pollMs !== undefined) pollSoon(s.pollMs);
  else if (s.budgetMs) pollSoon(s.budgetMs - spent);
}

async function refresh() {
  try {
    const answer = await ask("/api/jupyter/status");
    // A REFUSAL IN THE SERVER'S WORDS, said as one.
    if (!answer.ok) { unreachable(answer.error); return; }
    render(answer.body);
  } catch (err) {
    unreachable(err);
  }
}

// NO SELECTION SUBSCRIPTION: the projects sidebar is mounted and NOT SHOWN
// on this tab (`jupyternb.html`), so nothing here can move it.  The
// selection is read ONCE, when the frame is first pointed.

refresh();
