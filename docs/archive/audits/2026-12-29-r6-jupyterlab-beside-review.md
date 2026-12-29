# 2.118.0 review record — JupyterLab beside a molbuilder tab, in one window

Release 2.118.0 (2026-12-29). The person asked (2026-12-28), in place of a window of Lab's own, for the
JupyterLab page to split the browser's width: a molbuilder tab on the left, Lab on the right, the boundary
between them shifted, or Lab given the whole width when needed — one Lab shown at a time. The design was
written into `web/jupyter.md` § 4.4 first (commit `5f24737f6`), read and committed on the person's word
(2026-12-29: "commit it as written"), reviewed, then built.

## The change

1. **Same-origin framing** (`web/web-api.md` § 2; `web/jupyter.md` § 2): every answer carries
   `frame-ancestors 'self'` and `X-Frame-Options: SAMEORIGIN` (were `'none'` and `DENY`), set by the app's
   one hook; the pass-through keeps Jupyter's own policy and adds `frame-ancestors 'self'` where Jupyter sent
   none.
2. **The mark of a page shown beside Lab** (`lib/beside-lab.js`, in every page's head; `web/ui-contract.md`
   § 1 item 6): a page whose frame carries `data-beside-lab` marks its `<html>` before it is drawn, and is
   drawn with no banner and no tab line.
3. **The tab line on JupyterLab's page** (`lib/app-tabs.js`, `molbuilder.tabLine`; `web/tabs.md` § 1):
   every group's ribbon drawn, the tab beside Lab lit and marked current, a tab chosen on the line or in the
   menu handed to the left frame.
4. **The one drag edge** (`lib/drag-edge.js`, `.drag-edge`; `web/runtime.md` § 3): the projects sidebar's
   edge and the JupyterLab boundary, by mouse and by keys (`web/ui-contract.md` § 4.1); while it drags, the
   page's frames pass the pointer to the page.
5. **The JupyterLab page's two layouts** (`static/jupyternb/index.js`; `web/jupyter.md` § 4.4): *whole* and
   *beside*, the switch shown while Lab is running; the left frame put in before the boundary, Lab's frame
   never moved; the left frame living as Lab's does — hidden with it while Lab is only hidden, taken out
   when Lab stops or the person gives Lab the whole width; the layout and the tab on the left kept for the
   browser session, the boundary kept lasting.

No file format, schema or version of a file changes.

## Code review

Round 1 had seven readers: correctness and one home for each of two parts (the shared shell and the
JupyterLab page), notes-and-tests, pages, and a reader of the UI and CSS discipline (the person, 2026-12-29:
"discipline the web ui and css in your review of the recent design/work"). Round 2 had seven new readers.
Then came two independent readers of every touched file, one of them the discipline reader, and finally a
reader of the last fixes.

**Lessons.**
- A fix that keeps a frame alive through more states is read for every state it now lives through. Round
  1's fix kept the left frame while Lab was only hidden, and read its address on every heartbeat; a tab
  that could not load threw there, and held the page on "could not reach the server".
- Room left for a control that lies over the page is left on the page itself, above everything it draws.
  Left on one of its parts, it sat below the notification bar, and the button covered a notification.

### Round 1 — 19 findings

| finding | verdict |
|---|---|
| Lab missing one status check, or a status not read, took the left frame out, and Lab back built it anew, losing what it showed | fixed: the left frame lives as Lab's does, hidden with it, taken out only where Lab is stopped |
| At a drawer's width the ☰ button covered the left page's first line | fixed by the person's choice: the page leaves the button its room at its top |
| The boundary and the sidebar's edge had no keyboard path (`ui-contract.md` § 4.1) | fixed by the person's choice: the one drag edge a tab stop, an arrow moving it, Enter putting it back |
| The layout switch doing nothing when the browser refuses storage | not a defect: not a case molbuilder's people meet |
| The kept left address missing a page's in-place changes | not a defect: § 4.4 keeps the tab on the left, and the tab comes back |
| The Documents tab beside Lab leaving an empty band at its bottom | left as is: nothing is cut off |
| The runtime chapter naming the vendored loader as the only module block | fixed |
| The least width citing a floor the UI contract did not state; its token unprefixed with one user | fixed: `--nb-beside-least-w`, under the JupyterLab page |
| The UI contract's "draws them but shows neither", with no antecedent | fixed |
| "all but its own hidden", JupyterLab having no group | fixed |
| The chapter's test list and the test module naming three of the four beside tests | fixed |
| The status table's row for a running Lab leaving out the layout's switch | fixed |
| Framing given as the pass-through's reason for keeping Jupyter's policy | fixed: the reason is keeping molbuilder's page policy off Lab |
| Design-stage wording ("as today", "in place of `'none'`") | fixed |
| `molbuilder.besideLab.MARK` named in no document | fixed |
| The sidebar sheet's note copying the script's width bounds | fixed |
| A test waiting on the kept tab after Stop, a rule the design does not set | fixed |
| Two tests failing on one mutant | not a defect: each holds a rule the other does not |
| The tab line keying a group by an attribute on the ribbon and by text on the menu | fixed: one attribute on both |

### Round 2 — 19 findings

| finding | verdict |
|---|---|
| Beside Lab at a drawer's width, the ☰ button still covered a notification: the room sat below the notification bar | fixed: the room on the page itself; the test checks the button against the page's first row of any kind, seen failing before |
| A tab the browser could not load beside Lab made every heartbeat throw, the page held on "could not reach the server" | fixed: the left page's address read inside its guard; a test aborting that tab's load once, seen failing before |
| A selector part guarding a case the left frame never shows | fixed: dropped |
| Notes saying the banner lies under the toggle "at any other width" | fixed: "on a page standing alone" |
| The sidebar sheet's note spelling the script's storage key | fixed |
| The drag edge's gestures restated in four chapters; a stale comment | fixed: the keys stated at `ui-contract.md` § 4.1, each chapter saying what its reset brings |
| The edge's role in the markup while the script sets its tab stop | not a defect: the tab strip's split |
| The UI contract's focus rule not naming the drag edge's look | fixed |
| "the shell draws it with no banner and no tab line", the tab line's rule being its own sheet's | fixed |
| The edge's positioning, which its hit strip needs, in the JupyterLab page's sheet | fixed: in `.drag-edge` |
| Notes saying "the page's group's shown" | fixed: "the first group's shown" |
| A new file staged at an earlier state | fixed at the commit |
| The page hiding the frames and blanking Lab by hand in two places each | fixed: `showFrames`, `blankLab`, once each |
| The pass-through's framing rule word for word in two chapters; values restated | fixed: `jupyter.md` § 2 owns it, the others point there |
| The least width's reason tied to an unrelated row; the token's note copying the narrow-window rule | fixed: the UI contract states the four widths every tab is measured at |
| The test map and the sidebar test module naming no keys test | fixed |
| The tab chapter saying the route test checks the hidden ribbons | fixed |
| Lab up but not answering reached by no test | left as is: an honest test freezes Jupyter; the status-not-read road runs the same code |
| The chapter saying the heartbeat loads neither frame, where Lab back loads both | fixed |

### Two independent readers — 13 findings

The correctness reader found no defect: every answer that differs from the last commit is an intended one,
walked in the browser's place from Start to reload.

| finding | verdict |
|---|---|
| The UI contract's measured widths claiming more than the layout test measures | fixed: "every tab, as it opens empty" |
| The tab beside Lab marked current, a value no document stated | fixed: § 4.4 states it |
| One element positioned by two sheets, with no note that the second overrides on purpose | fixed: the note |
| The drawer button's inset spelled twice; its reason twice | fixed: `--ps-toggle-inset` |
| A sentence of the UI contract and one of the tab chapter repeating their neighbours | fixed: dropped |
| The drag edge's users listed in three places | fixed: the code points to the runtime chapter |
| The projects chapter spelling the sidebar's default width | fixed: it names the token |
| The deployment chapter's test row spelling the header values beside its pointer | left as is: outside this change, and true |
| The two drag edges' tooltips shaped differently | fixed: the sidebar edge's names the double-click |
| Four notes no longer true (the pass-through's docstring, the state table's frame row, the sidebar sheet's header, a test's spacing) | fixed |

### The reader of the last fixes — none that breaks the workflow, 4 findings

| finding | verdict |
|---|---|
| The tab chapter's "the same script's", no script named before it | fixed: `lib/app-tabs.js` named |
| The drawer's backdrop token read as the toggle's, under the toggle's moved note | fixed: the toggle's tokens after it |
| The measured widths' claim repeated without its qualifier at the least width's token and in § 4.4 | fixed: both cite § 3's widths |
| A comment spelling the sidebar's default width | fixed: it names the token |

**Tally**: 55 findings: 48 fixed, 4 not a defect, 3 left as is.
