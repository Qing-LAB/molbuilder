# 2.117.0 review record — the Jobs tab

Release 2.117.0 (2026-12-28). The person asked (2026-12-26) for a tab that shows the running and scheduled
jobs on the machine hosting the server and launches a job folder, direct or submitted. They agreed its design
(2026-12-27: cancelling any of their queue jobs; the scheduler asked once for all; a failed group offered
again). On 2026-12-28 they set three more points: the plan and Send run in a separate process, as Task setup's
Prep does; a Refresh button, never a timer; and Refresh resting 30 seconds after each read. The design was
written into its owners first (commit `3832c302c`), reviewed, read by the person, and then built.

## The change

1. **The list** (`web/tabs.md` § 4a; `execution/job-system.md` § 6.0a): the jobs molbuilder launched from this
   machine, read as `molbuilder jobs status` reads them, and the account's other queue jobs in the scheduler's
   own line. It is read on opening, on Refresh and after each act, never on a timer. One entry per act
   (`job_acts`) is asked by `jobs_cli` and the tab's routes alike. Stop, Forget and Cancel each take two clicks;
   the messages switch takes one.
2. **The launch** (`job-system.md` § 6.0): through the terminal's one entry (`submit.plan_launch`,
   `send_launch`), in a process of its own (`jobset.entry_process`, the module Task setup's prep already ran in,
   renamed for what it does). The plan is shown whole, Send sends the plan shown, or is refused in R-L22's words
   if the folder no longer makes it, and the ledger lines are the terminal's own (`submit.launch_told`).
3. **The scheduler asked once for all** (`joblist.listed_now`, `the_accounts_jobs`): one call of the kind's
   `own` query per read. A job the list does not hold is asked alone. An act that cancels a job forgets the
   answers (`asked_anew`).
4. **The gate on running code** (`web.admin.refuse_running_code`; `ops/access-control.md` § 2.0): the notebook's
   rule, now shared by the JupyterLab tab's controls and every Jobs route.

No file format, schema or version of a file changes.

## Code review

Round 1 had six readers: correctness for the execution part and for the web part, one home for each of the two
parts, notes-and-tests, and pages. Round 2 had six new readers. Then came two independent readers of every
touched file, one of them the discipline reader, and finally a reader of the last fixes.

**Lessons.**
- A read the page makes right after an act must not be answered from a cache the act made untrue. The rule
  "asked at most once per ten seconds" was written for a page read again on a timer. With the timer gone and
  Refresh resting 30 seconds, it hid the act's own effect.
- What an act says is said beside the control that asked. Drawn under a long list, it is out of view.

### Round 1 — 30 findings

| finding | verdict |
|---|---|
| An ended job offered acts that are then refused | fixed: an ended or removed job's acts all false (`acts(removed=)`) |
| Buttons stretched to a card's width | fixed: `.fdf-actions` rows |
| The timed read rebuilding every row, focus and an armed act lost | fixed: a keyed redraw (`keep`) |
| Server sentences drawn raw and untoned; a page colour | fixed: `status.set`, `dom.codeWords`, `status.tone` |
| Small page items: an empty list unsaid, an inset, the launch answer kept over a folder change, the next marker, the cover's count | fixed |
| One home C1–C9: the act's question, the log's line count, the child's failure words, the tab's *yes*, the plan's name, the addresses looked up outside `joblist`, SLURM's `None` reason, the log's layout, `NONE_ON_FILE` | fixed, each at its owner |
| `listed_now` asking `scontrol` before any cache | fixed |
| A row of the account's list taken as going with no ended-state check | fixed (`SQUEUE_STATES`) |
| Five notes and chapter sentences untrue | fixed |
| Five test items (404 rows, a keyword, a field test's reader, a docstring, a section number) | fixed |
| `jobset status` refusing a calculation whose copy of its record names no machine | left as is: not a case |
| A field test of a held job kept out of the other queue jobs | left as is |
| A foreground run breaking the child's answer | left as is: the tab offers none |
| Two reads answered out of order | left as is |

### Round 2 — 25 findings

| finding | verdict |
|---|---|
| What a first click shows, an act's answer and its refusal drawn under the whole list, out of view | fixed: said in the job's row |
| The list read after Send under Send's cover | fixed: read once the fence is down |
| Focus on the page's body after Send | fixed: on the sent row's launch button, else on the launch's answer |
| The queue's failure drawn muted like *None.* | fixed: `warn` |
| "not a calculation's folder" for a stage folder | fixed: *root* |
| The card titles without the shared card heading | fixed |
| The next-step row drawn a third way | fixed: the Results shape |
| A typed command spelled by hand in the hint | fixed: `molbuilder_typed` |
| Guards for calls the sidebar always has; a branch a module never takes | fixed: removed |
| Cancel answering a string where its siblings answer lines | fixed |
| A module and three names called *prep* that now run a launch too | fixed: `entry_process`, `run_entry_apart`, `EntryRefusedApart`, `EntryProcessFailed` |
| Two helpers made public under names of other doors | fixed: private again |
| A parameter no caller passes | fixed: removed |
| Two expressions spelled twice | fixed: once each |
| Notes and chapter sentences untrue (the ten-second comment, the prep request's `verb`, the floors' doors, `kinds.toml`, `runs.concluded`, `submit`, the gate's reach) | fixed |
| The page clock mocking `setTimeout` alone | fixed: `setInterval` too, seen failing at its assertion |
| A test helper's keyword no caller needs | fixed: removed |
| Two reads at once, the older painted last | left as is: an act within one slow read |
| One drawer of a calculation's next step on three pages | later: the plan's *Inside* |
| One owner for a control that arms, then acts | later: the plan's *Inside* |
| The profile's parts without `job_acts` | fixed at the release's close |

### Two independent readers — 6 findings

| finding | verdict |
|---|---|
| After a Stop of a queue job, or a Cancel, the read at once after it answered from the ten seconds' cache: the job shown waiting, Stop offered again, Refresh resting | fixed: `joblist.asked_anew` after a cancel that succeeded; § 6.0a's sentence; a test that fails at its assertion without it |
| Forget's answer gone with its row | fixed: § 4a says the row's going is the answer |
| What a launch was told built by hand by the terminal and the tab | fixed: `submit.launch_told`, the ledger lines compared key for key |
| Three trivial repeats inside their own owners | left as is |

### The reader of the last fixes — none

The two lists of doors and the test map that did not name `asked_anew`, `launch_told` and the new pin were
brought current at the close.

**Tally**: 61 findings: 51 fixed, 8 left as is, 2 later.
