# Task Setup — the tab that writes a description and its job request

**Role:** contract
**Domain:** web

**Companions — the contracts this surface is built against, and where the two
disagree those win:**
[`engines/stages.md`](?doc=engines/stages.md) — what a stage is, `varies`,
`shape`, and the rule that a job always has at least one stage;
[`execution/job-request.md`](?doc=execution/job-request.md) — the job request: the run cards, the groups, `bench`, the queue, the reports;
[`engines/template.md`](?doc=engines/template.md) — the catalogue every control
on this page is drawn from, and the rule that a description names no machine;
[`execution/project-layout.md`](?doc=execution/project-layout.md) — what `prep`
does on the target, and why this page renders only from a machine's own record;
[`execution/generator.md`](?doc=execution/generator.md) — *a run is a sweep of
length one*, which is the idea § 5 is built on;
[`execution/run-identity.md`](?doc=execution/run-identity.md) — the id, and what
`start from` expands into;
[`web/form-schema.md`](?doc=web/form-schema.md) — how a catalogue item becomes a
control.

**What this page is for, in one sentence.** A parameter tab has collected the
physics; this page turns that into a **description on disk** — `task.json` plus
the template — and its **job request**, `job-request.json`: what it computes, and
how and where it runs ([`execution/job-request.md`](?doc=execution/job-request.md) § 1). It hands you the command to run it
somewhere else.

**Reading map — each card on the page, in page order, and the section that
explains it:**

| card on the page | section |
|---|---|
| *Where this saves* | § 2 |
| *What came over* | § 3 |
| *Which machine is this for* | § 6.4 |
| *Where it runs, and what it may use* — the queue card | § 6.1a |
| *Stages* | § 5, § 9 |
| *What to measure* | § 6, § 6.2a, § 6.2c, § 6.3 |
| *What each group runs* — each group's tab and its run card | § 6.2b, § 11 |
| *Prep the task* | § 11, § 11.1 |
| *The files* — `task.json` and `job-request.json`, in an editor | § 9a |
| the rail: *What gets written* · *What this calculation writes* · *Tell me how it is going* | § 7, § 7.1 · § 7.2 · § 9b |
| the save bar | § 7a, § 8 |

For developers: § 2.3, *For developers*; § 7a's chain; § 11.2.

---

## 1. The one rule the page rests on

> **The browser describes. A machine's own facts render. The terminal or the Jobs tab launches.**

A deck carries values that depend on *how it will be launched* — a block size
whose sensible ceiling is orbitals over ranks, a GPU line that decides which
environment the run script activates. **A parameter that depends on the launch
cannot be decided before the launch is known**
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 2.2). A browser on a
laptop does not know the machine, so a deck it "finished" would be full of
guesses.

So this page writes what any machine can read — and **prepares only against a
machine's own record**: its Prep buttons run the command line's `prep`, one
entry for both doors, whose checkpoints (prep's checkpoints 1–7) and agreement
[`execution/job-system.md`](?doc=execution/job-system.md) § 5.0 states,
rendering from the facts of the machine you chose in § 6, never from the
browser's. **Launching is the terminal's or the Jobs tab's, never this
page's**: it spends a queue slot, one job per invocation or per Send, the plan
shown first ([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0;
[`web/tabs.md`](?doc=web/tabs.md) § 4a). The task's Prep prepares the groups you pick, each
group one job — the stages that share it, a transport ladder's seed and leads
among them ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.6;
§ 11). What the page writes, with the hand-over that came before it:

```text
projects/BDT-Au/optimization/au111-series/bdt_au/

    BDT_Au_relax.source.xyz             the structure it is of, and its
    BDT_Au_relax.source.molstruct.json  sidecar (from the hand-over)
    BDT_Au_relax.template.toml          the parameters, with their values
    task.json                           what varies, the stages
    job-request.json                    the run cards, the groups, the queue,
                                        what to measure, the reports
```

Then, on the machine that will run it (or with this tab's Prep, for a machine
chosen in § 6):

```bash
molbuilder jobset prep task --group 1        # resolves this machine, renders the
                                       # deck and run script, opens the run
molbuilder jobset launch task --group 1
```

**There is no "run all stages" button, and that is deliberate.** A stage is a
long job, and a chain that continues by itself can spend a week refining a
geometry you would have rejected in a minute
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6). What the page
offers is the next single command.

---

## 2. Where it saves

**The folder selected in the projects sidebar.** This page creates no folders —
make or pick the one you want there first.

**One rule about which folder: somewhere under a topic.** How deep, and how you
group jobs below that, is yours — nest as many folders as suits the work. The
projects root, a project, and a bare topic are not destinations
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5), and neither is a folder inside another calculation's, nor one that
holds a calculation: a calculation that builds on another's result cites it
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 7, invariant 2a).

**Only `task.json` is read to decide what the folder is.** It names the
calculation and its structure, so nothing else in the folder needs inspecting.
Three states, and the third is a refusal:

| what is in the folder | what saving does |
|---|---|
| **no `task.json`** | writes a new job here |
| **a `task.json` for *this* calculation** | its stages load into the table; saving updates them |
| **a `task.json` for a *different* calculation** | **refused.** One calculation per folder, or every later step is guessing which one the folder is ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.1 Rule 1). The message names the calculation it found |

> **Why refuse rather than offer a subfolder.** Creating a folder to escape a
> collision is a decision about where your work lives, and the sidebar is where
> that decision belongs. A page that quietly nests one is a page that puts
> calculations somewhere you did not choose.

These are what saving does; what opening a folder shows — a description, a
hand-over to finish, or nothing yet — is § 2.2.

### 2.1 The page holds no state of its own

Everything it shows comes from the selected folder. There is no remembered form,
no in-progress buffer that outlives a directory change, nothing to reconcile on
reload. **The folder is the only link** — which is what lets the same page serve
every producer, and what makes *"open a folder"* a load rather than a merge
(§ 9).

**The page is a function of (folder, engine, machine)**, in that dependency
order, and each tier is answered on its own terms:

| tier | answered by | changes when |
|---|---|---|
| the **folder** | one door — `/api/task-setup/folder?dir=` | the selection moves; **replaced whole** |
| the **engine** | `columns` · `presets` · `sweepable`, keyed on the engine | the engine does — shared across folders |
| the **pair** | `bench-grid{dest, target}`, each group's command lines (`commands{dest, kind, groups, target, …}`, `stages` for a benchmark, § 11) and the preview of the groups picked (`prep{…, plan: true}`, § 11.1) | *either* the folder or the machine moves |
| the **records as edited** | `prep-plan{text, request_text, dest}` — Save's checks said, each stage's group, what prep would write (§ 2.3) | every edit, and the folder |

Each of these routes' requests and answers is
[`web/web-api.md`](?doc=web/web-api.md) § 4's *Task setup* rows; the folder,
prep and prep-plan in full, § 5b.3, § 5b.2, § 5b.4.

Naming the tiers is what keeps the rule precise: "no state of its own" forbids
remembering a *folder's* facts, not caching the engine's vocabulary, and the
pair is the case a single reset would get wrong.

**Every folder fact the page shows is drawn from one per-folder state, built
from the folder answer and replaced whole**: the records as
edited, the machine the calculation is set to, the queue and asks the job
request names, the notify card's values, every card's rows. A card reads that
state and nothing it drew before; a folder opened anew — a description, a
hand-over, an empty folder, a refused one — draws every card from it, and a
card with nothing to show for that folder is hidden. **Until the folder
answer has landed, Save is held**, said in the save bar: what the page holds
then is the last folder's, and nothing of it is written into this one.

**Another writer's change to the folder is read**: a restore, a
file renamed, moved, copied, uploaded or deleted from the sidebar, the file
viewer's Save, a structure saved into it — each announced
([`web/projects.md`](?doc=web/projects.md) § 2) — and the page reads its folder
again. **Edits not yet saved are never dropped by it**: holding them, the
page keeps them and says, in the save bar, that the folder changed on disk
since it was read — Save refuses a file changed on disk (§ 8), and the page
read again, the edits copied first if they are wanted, is the person's to ask
for. The page's own writes are announced in its name and not read again from
the announcement: the write reads the folder itself, once.

**And every folder-scoped answer names the folder it is about.** A consumer
that has moved on discards it rather than rendering it. This is
[`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.4a's rule applied
to the wire — a record names its own place and the reader checks — and it is
the half that clearing cannot cover: **there are two ways this page shows the
wrong folder, state that LINGERS and an answer that LANDS LATE**, and a reset
only ever addresses the first.

> Nothing of one folder survives into another's: the per-folder state is one
> object, replaced whole when the folder changes, and an answer that lands for
> a folder the page has left is discarded. Clearing alone could not do it —
> state that lingers and an answer that lands late are two different ways to
> show the wrong folder.

### 2.2 What this page asks, and what `calcdirs.described` asks

**The two answer different questions**, and the tab neither uses nor duplicates
the other.

| | asks | answers |
|---|---|---|
| `calcdirs.described` (the saved history's root, `checkpoint.Repo.init`) | *is this folder a calculation's root?* | one boolean, over `task.json` — enough to decide the folder owns its subdirectories (one saved history per calculation, at its folder, covering every stage beneath it — [`execution/checkpointing.md`](?doc=execution/checkpointing.md) **L1**) |
| **this page** | *does this folder hold a description to edit, a hand-over to finish, or nothing yet?* (a transport folder is always the FIRST state: the composite describes directly and never produces a hand-over — its `task.json` arrives finished, and this page opens it as an ordinary description and edits it, its stages fixed by the kind, § 5.3) | **three** states, and it distinguishes `task.json` from `task.1st.json` — a distinction `calcdirs.described` does not make and has no reason to |

**The invariant that does bind them**, and it holds today: a folder this page
treats as a described calculation is one the checkpoint system also covers.
Both key on `task.json`, so they cannot disagree about that — which matters
because § 8 takes a state in a folder before writing into it, and a folder the
history did not cover would be one whose state could not be brought back.

**And a folder of finished decks is still not adoptable**, which is a refusal
rather than a missing feature: `varies` **cannot be inferred**
([`engines/stages.md`](?doc=engines/stages.md) § 6.2). Decks do not record which
parameters were *meant* to vary — a cutoff equal in every stage is
indistinguishable from one nobody promoted — so reconstructing intent would be
guessing at the one thing the description exists to state.

### 2.3 The records as edited, and the files saved — which card shows which

**Between an edit and its Save the page holds two descriptions**: the records
as edited — the cards' model and the editor's text, what Save sends — and the
files on disk, which Preview and Prep read (§ 7a). **Every card is drawn from
one of the two, and a card drawn from the files says so while they differ.**

| drawn from | the cards |
|---|---|
| **the records as edited** | the stage table — its cells, each row's group and why it may not join the group above, each name the rule refuses (§ 5); each group's tab and its run card (§ 11); *What gets written*'s plan (§ 7.1); *Before Prep* (below) |
| **the files saved** | *Prep the task* — its groups, where each stands, each group's next step (§ 11); every command line; Preview and Prep |

**The records as edited are judged by one answer, the server's** — a
description's, and a hand-over's once its proposal has landed, what Save
writes (§ 9a) — (`POST /api/task-setup/prep-plan`, the editor's texts as
Save sends them, and the folder): the
readers Save reads them with — a text that does not parse is refused there, in
the reader's words — and every check Save makes of them in this
folder — the preflight, and what they mean for what has run (§ 8) — **said,
never refused**: what Save would refuse, in its words; the preflight's
findings; what the records mean for each stage that has run; each stage's
group as it would stand, why it may not join the group above, and what a group
that has run means beside it; each stage whose name the rule refuses; and what prep
would write (§ 7.1), with each stage whose run card states no launch value its
run needs, in prep's words (`placement.launch_refusal`, the run's processes).
So **Save refuses nothing the page has not already said**, and a row added or
renamed says why it may not join the group above before it is saved.

**While the page holds edits, a card drawn from the files says it shows the
saved files** — *Prep the task* opens with *These are the saved files' groups;
this page holds edits that are not saved — Save, then Prep* — **and holds every
line composed from them**: *(held — composed from the saved files, which do not
hold this page's edits: Save first)*, wrapped to be read. Preview and Prep are
disabled, saying why. A hand-over has no saved files: its *Prep the task* says
*Nothing is saved yet — Save, then Prep*. A command for a stage the files do not hold, or by a name they do not
hold, is never shown.

**Before Prep — what stands between the page and a Prep.** At the top of the
page, under its message and outside every fold (§ 9a.1), a list of what stands
between the records as they are now and a Prep, a line each. **It is drawn
from the page's state each time the page is drawn, never from the last thing
that happened**, so a line goes the moment its cause does:

- each stage whose name the rule refuses (§ 5) — its cell marked too;
- what the records' readers refuse, or Save would refuse of them, in its words
  — a reader's refusal that is a name's above said once, under the name; a
  check the page could not make said as that, *Could not check the records*,
  never as Save's refusal;
- the preflight's findings, each with its severity: an error Save refuses, a
  note to read before the run, whether to act on it yours;
- what the records mean for what has run (§ 8), a sentence for each stage that
  has run whose description differs from what its prep recorded, and for each
  group that has run that the job request now gives other members (§ 5) —
  said while it stands, before Save and after it;
- each stage whose run card states no launch value its run needs, in prep's
  words;
- the machine, while none is chosen (§ 6.4);
- *Edited — not saved: Prep reads the files on disk. Save first.* — the one
  sentence the save bar and the waiting Preview and Prep say too.

With nothing to say, it is hidden.

**For developers.** Save's checks are one function,
`build._save_judgement(dest, task, request)`: the save route refuses on what it
answers, in order (`api_task_setup_save`), and the edited answer says what it
answers — Save's first refusal, the preflight's findings and what the records
mean for what has run, `ran` (`ready.changed_after_run`;
`api_task_setup_prep_plan`). Each stage's group row is `build._group_rows`,
asked on the records as edited — a row that has run, and the row below it,
saying what a group there means (`ran`). On the page the edited answer lands in `_fs.edited`, kept
while the same folder is read again, a row that has run kept through an answer
that refuses the records; `paintEdited` draws from it on every repaint — the
name and group cells in place, so the control in use keeps its focus, and the
*Before Prep* list (`#ts-todo`), drawn again whenever the folder changes. Every
line composed from the saved files goes through `filesLines`, held while
`_edited` (the save bar's flag, `_setDirty`), and `taskPrepCard` says which
files it shows. `judgedAsEdited` says whether the records are judged.

---

## 3. What came over, and is not editable here

**Which of these a calculation has is its kind's entry**, served in the folder
answer beside the parts it already serves (`kind`: the slot it cites, the
fields its description carries and its leads —
[`execution/architecture.md`](?doc=execution/architecture.md) § 3.3): the page
draws a cited slot's row where the kind cites one, each carried field's row
where the kind carries it (the leads named as the kind table names them), a
structure pair where the description names one,
and a reused calculation's fit where the folder answer's `extension` is — and
names no kind.

**The identity facts**, read-only, from the parameter tab that wrote them:

- the calculation's name and the engine;
- what it is OF — a structure's file, formula and atom count; for a transport
  calculation, the junction it cites;
- for a transport calculation, the bias list it walks, and how it treats that
  list — the description's (`Task.treatment`), said in the record's one
  wording of it (the folder answer's `treatment_note` beside its `treatment`,
  `single-bias`, `low-bias-approximation` or `self-consistent`; the record
  names the treatment the runs were prepared with, `record.treatment_run`);
- whether it trades the two electrode labels in its own copy of the junction
  (`swap_electrodes`, said in words, never as the key;
  [`engines/transport.md`](?doc=engines/transport.md) § 4);
- the finished calculation it reuses (`reuses`), whose groups its prep copies
  in — what is copied, and its size, prep's Preview says (§ 11.1;
  [`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 1);
- the run id ([`execution/run-identity.md`](?doc=execution/run-identity.md)
  § 2), whose label is the stem of every emitted file (below).

**Extending a finished calculation.** A calculation that extends a finished
one keeps the Transport tab's limits
([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 4,
*Extending it*):
- the stage table's rows of the stages that run once — the seed, the leads —
  and the shared values are read-only, saying *fixed by &lt;the finished
  calculation&gt;* (a column a kept stage states a value in is not removed: its
  × held, saying the same), with the same way out (a new calculation from the
  junction, on the Transport tab);
- the device's and the transmission's rows, the bias list and the treatment
  are as on any calculation, each saying what it re-runs, and the window's fit
  what a wider window re-runs;
- what the extension will reuse is the Preview's manifest (§ 11.1).

**A group copied in** — its members' runs copies of the finished
calculation's (`.copied-from`, the ladder's `copied`) — says in its tab where
each run came from, each by its folder, above its run card, which is what it
is launched again with; its box is the group answer's, as every group's
(§ 11). Before its prep the Preview's manifest says which groups will be
copied in. The rows it keeps, the sentence they say, and what a change on the
device's or the transmission's row re-runs, said on that row, are the folder
answer's `extension` (`transport.reuse.Extension`), each sentence drawn as it
is served. A kept row's values or its rename changed in the editor (§ 9a) are
written at Save, as any calculation's description is (§ 8): before its first
prep the Preview's manifest says which groups that change prepares here
instead of copying them in
([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 4,
*Extending it*); once its groups are copied in, they are stages that have
run, said as § 8 says, and the junction they ran on is never replaced
([`engines/transport.md`](?doc=engines/transport.md) § 4). A Save of another
label or another junction is another calculation, refused by its id (§ 2;
the id, below). *(The user, 2026-10-22, 2026-10-23.)*

**A cited frame set shows its rows as it stores them**, under them: its
count, each row's stored name, value and unit, and a row per frame — the
frames the calculation composed and ran once its first prep has, the cited
pair as it is before it — the frame-set card the Transport tab's junction
card draws, from the reader the Transport tab's describe uses
(`frame_average.answer`,
[`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 2), through the
folder answer's `frame_set`, none of its rows interpreted, and in the warning
tone a cited pair no longer as the calculation's first prep pinned it (its
`said`, [`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 2); a
citation that does not read — or, once composed, a junction that does not —
says why, once, in the facts' row (*The citation*), and the folder still
opens.

**Under them, every value shared by every stage** — *Shared by every
stage*: each item the catalogue marks `shared` for this calculation's kind,
by its label, with its value in its words, as the cells say it (a switch *on*
or *off*, § 5.2), and whose it is (*from the junction you cited ·
you set this · not chosen · not recorded*) — the setting's one record
([`web/form-schema.md`](?doc=web/form-schema.md) § 1.1) — a blank one by what the
catalogue calls unset (`null_label`, such as *(auto)*), what the engine then
does (`not_set`) in its hover — read-only
([`engines/template.md`](?doc=engines/template.md) § 6.6 obligation 3,
*2026-10-11*) — and, for a value only some stages read, which ones
(`template.shared_scope_words`: *read by the device and transmission stages
only*, § 5's `shared` with `stages`). No stage may change one, so none is a column of the stage table
(§ 5) — which made this card the one place on the page a reader sees them.
The folder answer carries them (`template.shared`, read by the template's
own reader beside the catalogue's `shared`); the page keeps no list.

**They are shown because you are about to commit a week of compute against
them** — not so they can be changed here. What names the calculation — its
name and what it is of, a structure or a transport calculation's junction —
is its identity: the run id is derived from it, so a different one is a new
calculation, described in a new folder (Save refuses another calculation's
id, § 2). The rest is corrected in `task.json` itself, in the editor below
(§ 9a), as `molbuilder describe`'s refusal says of a described folder — a transport
calculation's electrode rename and its bias list; a shared value
is the template's, changed in that file, which a person reads and edits
([`engines/template.md`](?doc=engines/template.md)). A transport
calculation's Describe is one act and writes into no described folder
([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 4).

The **id** (`<label>_<formula>`) is displayed and never recomputed here: it is
read from the file and checked, which is what makes renaming detectable rather
than silent ([`execution/run-identity.md`](?doc=execution/run-identity.md) § 3).

---

## 4. Shape — one layout, never asked

**The page asks no shape.** There is one layout — a directory per stage, a
directory per run, `01_coarse/run-0/`, every stage's state on disk
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1) — and Save
writes it into `task.json` as `"shape": "hierarchical"`
([`engines/stages.md`](?doc=engines/stages.md) § 6.7). A description stating any
other is refused by name by the description's reader, and the page says that
refusal as it says any other of that reader's.

---

## 5. Stages — the table, and what a column means

Rows are stages, columns are parameters. **Add a parameter to make it a column,
then give it a value per stage. Anything you do not add stays as you set it, for
every stage.**

| Stage | mesh_cutoff | relax_force_tol | relax_type |
|---|---|---|---|
| coarse | 150 | 0.04 | CG |
| medium | 200 | 0.04 | Broyden |
| tight | 300 | 0.01 | Broyden |

**The column set is `varies`; the cells are each stage's `overrides`**
([`engines/stages.md`](?doc=engines/stages.md) § 6.2). A cell left empty means *this
stage uses the template's value* — a real state, and why `overrides` is a subset
of `varies` rather than equal to it.

**What the table starts with is the server's** — the proposed stages'
overrides and the keys of the tiers the calculation is offered, their cells
empty ([`engines/stages.md`](?doc=engines/stages.md) § 1.3, `jobset.ladder.fresh_varies`): a
fresh SIESTA vibration shows its *Optical spectrum cutoff*, an optimization
the settings its engine's tiers grade, a transport calculation none. The page seeds no
column of its own.

**Which parameters may be a column of THIS folder** is answered by the
catalogue's markers for the folder's kind, and by nothing the page keeps
([`engines/template.md`](?doc=engines/template.md) § 6.4; `/api/task-setup/columns?engine=&calculation=`):
the kind narrows them (`calculations`); **a run setting is not a column** —
the catalogue's `execution` items, the machine's answers among them, are each
stage's run card (§ 6.2b; [`execution/job-request.md`](?doc=execution/job-request.md) § 3.2); a stage's role is
not a column (`role`); and **a value shared by
every stage is not a column (`shared`)** — it is edited in the template, on the
tab that owns it, and a column here would be a per-stage override `prep`
refuses by name. **A column
a stage does not read (`stages`, by the stage's ROLE) shows on that stage's row as
a disabled cell naming the stages that read it, by the calculation's own stage names**, never as an editor — a
transmission window on the seed's row — and the picker names those stages beside the item (*read by
transmission*, 2026-10-11). **A cell whose setting takes no effect under its row's values is
greyed the same way**, by the setting's `active_when` — the form's rule
([`web/form-schema.md`](?doc=web/form-schema.md) § 1.3), read against the row's
values, its own cell else the template's — with the words the form shows
beside it (`active_words`): a SIESTA vibration's cutoff on a row that runs
with *Compute Raman* off, *It takes effect only while Compute Raman
intensities is on.* A lock on
editing only, as on the form: the cell keeps its value, a preset still fills
it, and prep's settings gate says once that it enters nothing. **The picker
groups the settings by the card a parameter form draws them in**, in the
form's order (`template.cards`, each column's `card` by `template.card_of`,
both carried by the columns route) — a vibration's under *Frequencies and
mode shapes*, *Raman*, *Convergence targets* and the rest, the setting a
person looks for beside the result it is for. **Each item is named by its label, as every form names it** —
the picker's entry *Correct the device's charge — now: No correction · read by
device*, the value now in force in the words its cells use, and the column's
header *Correct the device's charge* — its catalogue name only in the hover,
beside the keyword it writes, for a reader of `task.json`. **And
everywhere else the page names a setting** — a run card's row, a benchmark's
row, a status line (*Writing MPI ranks (np)…*), a refusal, the plan's lines
(§ 7.1), and every control's spoken name (*value for MPI ranks (np)*) — **by
the same label**, the catalogue's or, for the run's own two
asks, the sweepable door's (`lane_asks`); its name only where neither has one.
Each item a route sends — a column, a run setting — is the
setting's one record, the one a form field is built on
([`web/form-schema.md`](?doc=web/form-schema.md) § 1.1), with the route's own
facts beside it. The payload carries each item's roles and, beside the columns, how the
kind names its stages' roles (`roles`, `template.stage_role_rule`), so the table
maps each row to its role — the name matched in any case, as
`template.stage_roles` matches it ([`engines/stages.md`](?doc=engines/stages.md) § 2) — and keeps no rule of its own; the description's own
check and `resolve` refuse such an override on every road, by the stage's
role, for every kind.

**Every row states its group** *(user, 2026-10-11:
"the stages should have a group number assigned to it, either repeat the last
group number or add one")*. Beside each stage's name, its **group** — the job
it runs in ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.3) — with two choices on
every row but the first: *same as above* (repeat the number) or *new group*
(add one). A row that may not repeat — its kind makes it, or a stage in the
group above, a job of its own (a *Refine Raman* stage,
[`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 2), it builds on a
stage in the group above, or states other values than that group on what a
job shares — says why beside it and offers only *new group*: the
sentence is the server's, of the records as edited (§ 2.3; `group.why_not_join`,
the one home of the rule `group.may_join` asks; the page composes none,
2026-10-18) — so a row added or renamed says it before it is saved — and Save's
check (`group.check_groups`) refuses what the rule forbids. Both name
the ways out: a new group — or, for an independent ladder's stage, its
`restart` set to `clean` in the stage table, so it builds on nothing.
A new description arrives with the defaults (repeat wherever allowed); Save
writes the numbers into `job-request.json`. **Changing a group of stages that are
prepared and never launched** marks those groups for preparing again (§ 11).
**A group that has run is said, never closed** *(the user, 2026-12-08:
"don't assume users to be reckless or stupid")*: beside its row, that launch
sends the job it ran in as it ran, whatever group it is given here, and that
prep forms that job with no other member (`ready.ran_in_group`; the restore
that forms it anew is the group answer's, below); beside the row below it, that a stage put in its
group is not prepared there — a group of its own prepares it
(`ready.joins_ran_group`). Save writes such a grouping and says it in the
group answer's words — a group of its own for the stage, the member put back,
the launched one launched again alone, or the restore
([`execution/job-system.md`](?doc=execution/job-system.md), *The task*,
`ready.joined_launched`; § 8).

**Every row states what it continues from** — the *Continues from* column,
read only ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4, *How a
continuation is said*): the stage's relation as the records stand, edited —
*the stage before it, coarse*; *the first stage, freq* (a displacement
sweep's later stage, [`engines/vibration.md`](?doc=engines/vibration.md)
§ 5.9, or a *Refine Raman* stage, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 2); *no run -- the calculation's structure* (the first stage, a stage set
`restart: clean`); a transport stage, what it takes and from which stage
(*takes T.DM from seed*). What its prep recorded is the Prep card's to
compare (*changed since prepared*, `prepared_with`), never this column's.
Once the stage has run, what a launch again continues from, the launch's
own answer (`continuation.relaunch`): *launched again: its own latest run,
01_coarse/run-1*; a run of points, what its walk takes from it — *launched
again: takes over every call done in its own latest run, 02_freq/run-0*, in
its kind's unit, taking none where none is done, and each call not done
there that its walk continues from the warm files it left, named after it —
*; the relaxation, not done, continues from it* (`continuation.resumed_in`) *(the person,
2026-12-09)*, and each call that ran and starts over, its kind's reason after
it — *; the force constants, not done, start over -- 01_freq/run-0 finished
none of them* (the declaration's `continues_at`); or *no run* where its kind
does not resume; where that run left nothing to go on from — a launch again
takes nothing from it ([`execution/job-system.md`](?doc=execution/job-system.md)
§ 5.4) — the sentence the Prep card's next step says, *launched again: 01_coarse/run-0 left nothing to go
on from, so it starts from the beginning* (`continuation.relaunch_said`;
[`execution/job-system.md`](?doc=execution/job-system.md) § 5.4); a job an older molbuilder prepared, whose launch
again is refused, its one sentence, which says to prepare it again — its group's prep line the Prep
card's next step's (`calculation.Calculation.older_prep`;
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b, *Refused at acting*). The sentences
are the server's, of the records as edited (§ 2.3; `continuation.
continues_said`, each row's `continues` in the group answer); the page
composes none. Which run a launch takes is chosen on the stage's *Continue
from* (§ 11).

### 5.1 An empty cell shows the number, and it comes from the folder

An empty cell says *"the template's value"* — so it **shows that value**, greyed,
as a placeholder. That is what makes the § 9 rule *"adding a column changes
nothing on screen"* visible instead of merely true: promote a parameter and every
cell shows the number it was already at.

**The value is read from `<label>.template.toml`, not from the catalogue.** The
distinction is the whole point of the hand-over: a person who chose a 4×4×1
k-point grid in the parameter tab has that grid in the template, and a cell naming the
catalogue's default would be naming a number the job will not run. Order,
and it is one way round:

| | shown when |
|---|---|
| the folder's template value | the template answers this parameter |
| the catalogue's `default` | it does not — nothing was sent, or the sender left it alone |
| an optional item's own blank, in its words (`null_label`, *(every band)*) | it has no default either: unset is what the stage runs |

The folder answer (`GET /api/task-setup/folder`, its `template`) reads it, because TOML is a format and
[`web/projects.md`](?doc=web/projects.md) § 3 keeps a format's correctness on the
server. It parses with `read_template` — the same reader `prep` opens the file
with — so the browser cannot become a second reader that disagrees.

**A hover shows both numbers when they differ**: *"This job (probe.template.toml):
450.0 Ry — you set this"* above *"SIESTA's own default: 300.0 Ry"* — the value's source
from the template ([`engines/template.md`](?doc=engines/template.md) § 6.6 obligation 2), and **this kind's**
default (`template.default_of`; a vibration's relaxation is held tighter than
an optimization's), never the general one, said by where it comes from as
every form says it (`default_words`, [`web/form-schema.md`](?doc=web/form-schema.md)
§ 1.1): *Recommended for a vibration*, *SIESTA's own default*, *Default*.
Somebody checking a description
before a week of compute should be able to see that the two are not the same.

### 5.2 The declaration decides the cell — both the widget and the value

A parameter's declaration in the catalogue answers **two** questions — its
control, the server's, and its `type` — and neither may be answered by looking
at the value instead:

| | asked by | answered by |
|---|---|---|
| which control edits this cell | `legalValues` — for the stage cells, the run card's rows and the Measure adder alike | the server's control, the one every form is drawn by (`_shared.control_for`, [`web/form-schema.md`](?doc=web/form-schema.md) § 4), carried by both routes as `control`: a switch, whether or not it may stand unanswered, or a fixed set of choices → a dropdown of the choices **this folder's kind offers** (the columns payload's `choices`, narrowed by the catalogue's `offered` on the folder's engine — [`engines/template.md`](?doc=engines/template.md) § 6.3a, 2026-09-30: a vibration's relaxation cell offers three relaxers), each **in the words every form uses** — the columns payload's `choice_labels`, the catalogue's own (*No correction*, *Correct the Fermi level*), a switch *on* or *off* — the value written the choice itself; everything else a text box |
| what the typed text **means** | the setting door, on the server — `POST /api/task-setup/value` (`template.read_text`, [`engines/template.md`](?doc=engines/template.md) § 5.4) | one reader per member of `template.TYPES`, the one every home reads with; the page keeps none: a reader of its own would read a value otherwise than the description's reader does |

**A stored value this kind does not offer is shown as itself, marked** —
*`none (not offered here)`* — beside the offered choices, never a blank cell over
an override the description still holds; prep refuses it by name
([`engines/template.md`](?doc=engines/template.md) § 6.3a), and the cell is
where the person picks an offered one instead.

Neither is guessed from the value's look: a cell that guessed would store
text where the catalogue declares a number or a list (`kgrid` is `int3`), a
value refused far from where it was typed.

So: **every type in the vocabulary has a reader** — the setting door's, one
per member of `template.TYPES` (`template.read_text`), the one every home
reads with — and a type the catalogue can declare but the door cannot read is
a test failure, not a silent fallback.

**Three types have a reader and no catalogue item**: `pow2`, `text` and
`intlist`. A column's type comes from the shipped catalogue, so no cell can
carry one today — they are read in advance because the failure without a
reader is *silent*, and a newly added item is exactly when nobody thinks to
check. So **when such an item does land, the door already reads it** — `pow2`
as a whole number (snapping is `template._shape`'s, not the reader's), `text`
verbatim, and `intlist` as comma- or space-separated whole numbers (not the
range syntax `0-35, 100` MolView's atom expressions take — that is a
different control's contract). Do not add a second path for them.

A k-point grid takes three spellings — `4,4,1`, `4x4x1`, `4 4 1` — and the list
`[4, 4, 1]` as the description holds it, because one product should not
accept a value in a file and refuse it in the browser. Text that is **not** the declared
type is refused by the door as it is typed — said at the top of the page, in
the item's words — and kept exactly as typed, so the save door refuses it too
([`engines/stages.md`](?doc=engines/stages.md) § 6.6's declared-type row); storing a
half-parsed value would be the quiet version of the same bug. **A run card's
and a benchmark row's values are read by the same door**, in their home
(§ 6.2b).

**A job always has at least one stage.** You start with `coarse`; adding another
is one more row. There is no stage-less shape to fall into, so a job's artifacts
are named the same way from the first run — `01_coarse` — and a job that grows a
second stage needs nothing renamed or renumbered
([`engines/stages.md`](?doc=engines/stages.md) § 6.5).

**Names are words, and the ordinal is not part of the name.** A fresh
optimization is one stage, `coarse`, with no overrides (`jobset.ladder.fresh_stages`);
the three tiers `coarse` / `medium` / `tight` (`config/stages.py::STAGE_NAMES`, the engine-neutral home),
each with its preset ([`engines/tuning.md`](?doc=engines/tuning.md) § 4), come with
`molbuilder describe --stage-strategy`.
Position is carried by the artifact token — `01_coarse`,
`identity.stage_token` — so the name never repeats it, and a stage's `seq` is
assigned once and never reassigned
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 4.2).

**A name matches `[A-Za-z0-9_]+` — no hyphen** — because a hyphen announces *a
counter follows* everywhere else in the system, and stage names are compared
case-insensitively, because they key filenames
([`engines/stages.md`](?doc=engines/stages.md) § 2). **It is judged as it is typed**,
by the rule the description holds (`task.Stage`): the edited answer (§ 2.3)
names each stage whose name the rule refuses, said under its name and in
*Before Prep*, and the name stays as typed until it is changed — Save refuses
it too.

### 5.3 A transport folder's stages are the kind's five *(user, 2026-10-11)*

A transport calculation's stages are not refinements designed here: they are
the ladder's five stages — `seed`, `electrode_L`, `electrode_R`, `device`,
`transmission` — fixed by the kind, in that order, every one: the leads and
the device start from the seed's density, so no description leaves it out
(user, 2026-10-12, withdrawing an earlier ruling (Q4) that let the seed be
skipped;
[`engines/stages.md`](?doc=engines/stages.md) § 2;
[`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 4); the reader
refuses any other list, naming the five. Their values are each stage's OWN over the template:
the Transport tab's stage tabs state them first, at Describe; once the
description is written it is this page's to edit, as every kind's is
([`web/handover-procedure.md`](?doc=web/handover-procedure.md) § 6) — Describe is
one act and never writes into a described folder. So on a transport folder
the Stages card has:

| | |
|---|---|
| **rows** | the stages, numbered as the Transport tab numbers them (*1 · seed* … *5 · transmission*); none is renamed, moved, removed or added, and no preset is offered; each with its group — the defaults 1 1 1 2 3, the device and the transmission never sharing the group above, since each builds on it |
| **columns** | the items a stage may own (the column rule above); the picker names, beside each item, the stage or stages that read it (*read by transmission*), and a column's cells on the other stages are disabled, as on every kind |
| **words** | *each stage's own values over the template — set first on the Transport tab, changed here once the description is written*, in place of the refinement sentence of § 9's *add a stage* |
| **the window, fitted** | a calculation that reuses a finished one: under the table, the transmission's window **fitted to the finished grid** — the range asked and how many times finer, the fitted ends and count, and *use these*, which writes them on the transmission's row, adding their columns first as a preset does (`setRowValues`; `lib/transport/fit.js`, the one builder the Transport tab draws too; [`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8, *A wider window, fitted to the finished grid*) |

What a kind fixes — its stages — is one answer, the kind's part on the engine in the kind table ([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3), which the reader's check asks and
the folder answer serves (`fixed`); the page keeps no list.

---

## 6. The machine — what to measure, and what to run

**This is the page's other half, and it is where the GPU is decided.**

**Two cards, and they are independent** (§ 6.2b): *What to measure* declares
the grid, *What the run will use* states one value each. Both go through the
same resolver — a run is a sweep of length one
([`execution/generator.md`](?doc=execution/generator.md) § 2: *`prep` step 2 always
produces a list of resolved configurations; a production run is that list with
one element, a benchmark is the same list with N*) — and neither reads the
other's block.

| card | row | what that means |
|---|---|---|
| measure | `mpi_np` `4` `8` `16` | 3 trials |
| measure | `omp_threads` `1` `2` | × 2 → 6 combinations |
| run | `mpi_np` = `8` | what the run asks for |
| run | *(blank)* | refused at prep, naming this card and the prep flag ([`execution/architecture.md`](?doc=execution/architecture.md) § 5.2) |

**A one-point row in the MEASURE card is the trials' value, never the
run's.** On a non-machine item it is a pin for the trials, over the
calculation's card (`use_gpu: [true]`; the person, 2026-08-20), and
for them alone; the run reads its own card ([`execution/generator.md`](?doc=execution/generator.md) § 4.3a).

### 6.1 Two kinds of setting live here, and the difference is not cosmetic

The `staging` group is what a parameter form deliberately does not ask
([`web/form-schema.md`](?doc=web/form-schema.md) § 1.3: `catalogue_to_form_schema`
filters it). Inside it, the catalogue draws a line:

| | which ones | blank on every card |
|---|---|---|
| **you answer it** | the run settings the machine does not answer | the item's default, shown in its place and recorded *not chosen* ([`execution/job-request.md`](?doc=execution/job-request.md) § 4) |
| **the machine answers it** | the ones marked as the machine's | refused at prep, naming this card and the flag — but the memory cap, which blank is no cap ([`execution/architecture.md`](?doc=execution/architecture.md) § 5.2) |

**Neither is in the template**: a run setting lives on the run card alone,
in the job request; no template carries one, and a template holding one is
**refused**, saying it belongs on a run card ([`engines/template.md`](?doc=engines/template.md) § 2).

**Neither row is a list, and neither should be written as one.** Each setting in
the catalogue already says whether the machine answers it, so asking that
question sorts the group in two with nothing to keep in step. For SIESTA today
that comes out as `use_gpu` · `diag_algorithm` · `block_size` · … on the
first row and `mpi_np` · `omp_threads` · `gpu_count` · `max_memory_mb` on the second — but those are what
the answer *is* right now, not what it is defined as.

**`restart` and `raman_refine` are in the group and on neither row**: each
says what a stage builds on — `restart` whether it continues, *Refine Raman*
whether a SIESTA vibration's later stage takes the first stage's force
constants over ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 2)
— which is the description's, and each is a stage table's column
([`engines/stages.md`](?doc=engines/stages.md) § 6.2; [`execution/job-request.md`](?doc=execution/job-request.md) § 2). Which modes a
*Refine Raman* stage computes, and in what order, is not a column here: its
weights are set on the Results tab's modes table once the first stage has a
result, before the stage is launched or while it runs
([`web/spectra.md`](?doc=web/spectra.md) § 3.4), or in its `raman-order` file by
hand.

**The vocabularies are the engine's.** The columns, the sweepable set, the
tier presets and the fields a report can carry are fetched for the
description's engine and kind — on a hand-over, the hand-over's — each list
held by one rule (`keyedList`), with what its answer hands beside it (the
kind's stages' roles, the run's own asks): with no
description or hand-over open nothing is asked and no card is filled; one
fetch per (engine, kind) at a time, a second caller for that key awaiting the
fetch in flight; the list held answered only for the key it was fetched for,
so while another key's is asked the page holds none. So a PySCF hand-over is
never offered SIESTA's settings, nor a sweep its own preflight refuses. **A
list that did not load is said where it is picked from** — the picker or the
row's preset menu names it and why — never drawn as an empty list, and is
asked for again ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 12).

So a row of the measure card is always a point to try (§ 6.2b).

> **The line is decision vs finding, not portable vs not.** A job request may
> hold *"run it at eight"* — that is a person asking — and may never hold what
> a **machine found**, which is why `summarize` PRINTS its verdict as a report
> no code reads. The argument is
> [`execution/generator.md`](?doc=execution/generator.md) § 4.3a's;
> [`execution/architecture.md`](?doc=execution/architecture.md) § 5.2 carries the
> value ladders.

> **This is about CATALOGUE ITEMS, and the tab also holds something else** —
> the queue card (§ 6.1a), whose fields are **not** points to try either. The
> distinction is the one § 3.1 of
> [`execution/job-request.md`](?doc=execution/job-request.md) draws:
> `max_memory_mb` above is a per-rank memory cap the *run* applies (the run
> script's `ulimit -v`, a PySCF deck's `mol.max_memory`), a launch-shape item
> (`allocation = true`) the run states — never a template parameter
> ([`engines/template.md`](?doc=engines/template.md) § 2, § 6.4);
> `allocation.mem` is what the *job asks the scheduler for*. A queue name and
> a time limit are decisions about this calculation in exactly the way *"use
> 16 ranks"* is. What separates the two blocks is not portability but **who is
> being asked**: the scheduler, or the launch.

### 6.1a The queue card — where it runs, and what it may use

*(2026-08-24.)* The queue card, *Where it runs, and what it may use*, sets
`job-request.json`'s `allocation` — `domain` / `time` / `mem`, and the GPU
binding — the production run's, and every blank's: the benchmark's own queue
and time limit are the *What to measure* card's (§ 6.2c).

- **Choosing a queue names it and fills neither the time limit nor the
  memory.** Each queue is shown with the range of its machines — cores,
  memory, devices — and under each field that queue's range for it, never
  marking what is typed invalid.
- **Under the memory**, after it, the largest need of the stages, at the
  ranks their cards state, and which stage
  ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.1a),
  filling nothing.
- **The fit of the whole request is the Preview's**, the prep entry's own
  (the fit is shown, never a veto —
  [`execution/scheduler.md`](?doc=execution/scheduler.md) R6).
- **The queue the job request names is the job request's**: choosing a
  machine — or one whose record lists no queues — changes what the card
  offers, never what the job request says; a stated queue that machine does
  not list is shown as stated, with that said, and stays until the person
  changes it — choosing the chosen queue again unchooses it, the field being
  optional.
- **A field stays empty until it is stated**
  ([`execution/submission.md`](?doc=execution/submission.md) S5) — and those
  are **not** points to try.

### 6.2 Why the GPU is decided here and nowhere else

> **Decided by the user, 2026-08-16: *"use GPU or not is set up only at the Job
> Prep UI."***

> **This section owns the SURFACE. The cross-engine rules are
> [`execution/gpu.md`](?doc=execution/gpu.md)'s** (G1, G2: the person decides;
> G6: no fallback) —
> including the one thing this page cannot tell you: **what happens when you
> ask for a GPU and there is none.** The run stops; there is no CPU fallback,
> in either engine, in a run or in a benchmark trial.

Three things are true of it at once, and no parameter tab can know any of them:

- **It depends on the machine.** Whether there *is* a GPU is a fact about the
  target, and a description names none.
- **It is a judgement about this problem's scale, not its physics.** CPU is
  often the faster answer — a small system pays more in GPU launch overhead than
  the eigensolve saves ([`engines/siesta.md`](?doc=engines/siesta.md) § 7.1). Choosing
  CPU on a machine that has a GPU is ordinary and deliberate.
- **It can be measured first and decided after — by you.** Add a second point
  and it becomes a bench axis; `summarize` PRINTS a report whose `choice`
  carries `use_gpu`, and writes `bench-result.json`, the sweep's archival
  record, which nothing reads back — the Results tab's bench summary composes
  the sweep afresh (`/api/bench/summary` → `summarize.sweep_view`,
  [`web/bench-summary.md`](?doc=web/bench-summary.md)). `jobset prep task` does
  **not** read either one: finding is not permission, and there is no
  stage between the measurement and the run
  ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 2.3.3). You read
  the report and write the value into `execution` yourself.

**What it is not is the eigensolver.** `diag_algorithm` is a speed setting on
this card, and it decides no environment and no resource — the packaged
SIESTA carries ELPA through ELSI and runs it on CPU
([`engines/siesta.md`](?doc=engines/siesta.md) § 7.2). The GPU environment follows the
job's GPU request — `use_gpu`, which the deck renders as `Diag.ELPA.GPU` — never
the solver ([`execution/gpu.md`](?doc=execution/gpu.md) G3). The two are easy to confuse, so they are two rows of
this card, each its own question.

**The GPU switch says what the engine's library does not**, for a PySCF
calculation: gpu4pyscf has no stability check, so an unrestricted reference
keeps its first SCF solution on the GPU, and its solvent model has not been
compared with PySCF's. A hint beside the switch, from the catalogue's
`use_gpu` item — never a refusal: the choice is the person's
([`execution/job-request.md`](?doc=execution/job-request.md) § 2).

### 6.2a What the machine would actually run, live in the card

The rows above say what to *try*; this block says what the chosen machine
would actually **run**, and it updates as the points are edited *(user,
2026-08-30: "can't this list be just updated in the same card where the
parameters are set… this does not need to be a message with a window")*.

The heading counts them — *"6 combinations"* — and
each cell shows its label (the same token its trial directory will
carry), its shape, and its fit on the benchmark's queue — the one this
card names (§ 6.2c), else the queue card's, as the job request will name it
([`execution/generator.md`](?doc=execution/generator.md) § 4.3a) — or, while none is
picked, on each queue of the target's record, so the person sees every
queue's while choosing one. **The target's queues, not "this machine":**
preparing for a machine you are not standing on is ordinary here. A cell is
kept whatever its fit says ([`execution/scheduler.md`](?doc=execution/scheduler.md) R6),
and the fit is shown under it.

Three rules make it trustworthy rather than merely convenient:

- **The browser does not enumerate it.** `POST /api/task-setup/bench-grid`
  hands the axes to `bench_inputs` — the one enumerator, the same one
  `prep` runs — and returns its report. A grid computed in the page would
  be a second decider, free to say a cell is fine where `launch` refuses
  it.
- **It reads the axes the rows were painted from** — the task
  `renderMachine` was handed, which is the in-memory model, not the file.
  So the list follows what is being typed rather than the last save, and
  it cannot describe a different object than the rows above it. (It stays
  quiet in handover and empty modes: there is no `task.json` for the door
  to resolve against yet.)
- **It is a nicety, and behaves like one.** A stale answer is dropped (a
  sequence guard — typing outruns the network), the request is debounced
  to one call per pause, and a failed fetch says the check could not run,
  with the server's reason, and leaves the card working. **A surface that cannot get its nicety shows what it has;
  only one that cannot get its *substance* may refuse** — the rows are the
  substance here.

It shows **what the scheduler decides on** — a time limit, a core count, memory,
a GPU count, a policy cap. It does not predict whether the calculation will
fit on the GPU it lands on; that is a runtime failure
the person deals with, and [`execution/scheduler.md`](?doc=execution/scheduler.md) § 0
says why submission must not answer it.

### 6.2b What the run will use — its own card, one value each

*(user, 2026-09-02: "run parameter is independent from bench grid or bench
result. User can run without bench… bench and run share the same framework to
choose/set parameters but run does not produce grid but a single user defined
condition to run." And: "bench is bench and run is run. They are structurally
separated in their dir and they are functionally different as the user decides
to use either.")*

**Two cards, because they answer two questions**, and neither reads the
other:

| card | writes | shape |
|---|---|---|
| **What to measure** | `job-request.json`'s `bench`, and `bench_allocation` (§ 6.2c) | several values per row — one trial per combination, in `<stage>/bench/`; and the benchmark's own queue and time limit, one each |
| **What the run will use** | `job-request.json`'s `execution` ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.2) | **one value each** — the run, in `<stage>/run-N/` |

**The run card offers the bench's parameters and does not read them.**
Whatever the grid varies appears here as a row, because the thing you measured
is the thing you are deciding about — and the grid's points sit beside each
field in grey (*measuring: 4, 8, 16*) as **information that fills nothing**.
It carries its own *+ Add setting* for a knob no benchmark touched, since a
run may want one a measurement did not; the picked setting comes on as an
empty row. Its rows are marked by the page *chosen* (the card states it),
*inherited* (its blank shows the value behind it) or *unstated* — the table
under *Three states, and a row shows which one it is in*, below.

**On the *What to measure* card the first point is typed before the row
exists**: picking a setting offers its value in force in the box beside it
(the calculation's card, else the catalogue's default) and a setting with
neither leaves the box blank for the person to type; *+ Add setting* with an
empty box is refused, saying so, and no number is invented. **Each row's class
there** is the grid door's word (`/api/task-setup/bench-grid` `rows`, from
prep's own split of the lane, `prep_inputs._declared_execution_pins`); the
page paints it and decides none:

| a measure-card row is | it holds |
|---|---|
| *chosen* | one point: the trials' value, never the run's (§ 6) |
| *machine* | the grid's axis |
| *measured* | several points |

The same word *chosen* names a different thing on each card: on the run card,
a value the stage states itself; on the measure card, a row of one point.

**The launch rows stand on every stage's card from the start** *(user,
2026-10-11: "show them and leave blank - explicit setting is better than
implicit, in addition, expose gpu enable and gpu number too")*: the items the
catalogue holds as a run setting — every one of them: for SIESTA the ranks, the
threads per rank, the GPU switch and count, the memory cap, the solver and
the other speed settings; for PySCF its threads, the GPU switch and count,
the memory cap and the time-limit slack — each a row whether or not a benchmark
names it, **blank until stated**, a speed setting's default shown as its
placeholder and nothing proposed, written on the stages that read it (the item's
`stages`, by role, as the stage table's cells follow them). So a
calculation with no benchmark — every transport calculation — shows every
value prep requires before prep has to ask for it. They
are the catalogue's `execution` category, served by
`/api/task-setup/sweepable`; the page keeps no list.

**Two rows are the run's alone and are never the bench's**: `time` and
`domain`, offered by *+ Add setting* beside the sweepable items, served with
them by the sweepable door (`lane_asks`, their words from `job_request.LANE_ASK_ROWS`;
the page keeps no table, 2026-10-18) and not from the catalogue — no engine has
an opinion about a time limit
or a queue, and a benchmark that swept its own time limit would be measuring the
queue ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.2a). With the benchmark's own (§ 6.2c) they are
what makes *"the benchmark asks an hour on `htc`, this run two days on
`public`"* sayable in one file.
**`mem` is not among them**, and its absence is a decision, not a gap.

**A group's card is one card, and every card is drawn the same way** *(user,
2026-10-11: "even though the stages can be selected to appear to be combined
into one prep, the prep UI clearly still treats each stage separately ... this
creates confusion"; 2026-10-12: "the list here is a container that have all
parameters here")*. The stages of a group run as one job, so they share one
allocation ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.6).
Their tab (§ 11) holds **one run card for the job — its container of
settings**: **the same rows on every card, in one order** — the catalogue's
run-card items, every setting the bench declares, every one the calculation
states on any stage or for all of them, and any added on this card; ordered
the catalogue's run-card items first, then the other settings the bench lane
speaks, then the run's own `time` and `domain` — and setting a row writes
that value into **every member that reads it** — the item's `stages`, by
role, as the stage table's cells follow them. A row some member does not read
says so (*not read by transmission*), and a row no member reads is shown and
not editable: the GPU switch and count on the transmission's card, which runs
on no GPU. A value stated on a member that does not read it is shown on its
row (*stated on transmission, which does not read it*) with its own × to
remove it — Save and prep refuse it by name until it is removed, as they
refuse an override on a stage that does not read it (`template.reads`, the one
door; `validation.task`). A member whose value
differs is shown beside the field (*electrode_L: 8*), never overwritten unasked,
and for a value the job shares prep refuses the disagreement by name until it
is settled. **The time limit is the members' own, and the job asks for their SUM** — a row
per member, *time limit · &lt;stage&gt;*, each that stage's own time, and beneath the
rows the rule said in words: the group's stages run one after another in a
single job, so the scheduler is asked for the sum of the rows, not the longest
*(the user, 2026-10-18, on Sol: a day typed on each of three stages was a
three-day job, and the card had not said so)*. The sum itself is the Preview's
to show — its `--time` header line — and the page sums nothing (`group.envelope`
is the one rule, [`execution/job-system.md`](?doc=execution/job-system.md) § 5.0). A run of points' card says its one
job in prep's words (`prep.walk_words`, the folder answer's `walks`): one
time limit for the whole run, or each point's, the job asking their sum
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2). The memory is the calculation's
(`allocation.mem`, the largest of what the job holds). *+ Add setting* offers what at least one
member reads. **A row that stands has no ×** — a launch row, a benchmark's, or
one the calculation states: its blank clears it (the select's blank option,
an emptied box), one way to clear rather than two; a row added on the card and
not yet filled has one, which removes the row, and a value stated on a member
that does not read it has its own *(user, 2026-10-12: "i clicked "x" and it
stayed, just the value being cleared")*. A group of one stage is the same card
with one member.

**A run needs no benchmark.** Not executed, not summarized, not declared. Open
a fresh calculation, type what you want, prep the run *(user, 2026-09-01: "it
requires the bench to be fully executed… it tries to conceal all decision from
user")* — a property of the data model rather than of this page.

**Blank is a state, and prep refuses it for a launch value.** The ranks, the
cores per rank, a GPU run's count — and on a target with a scheduler the
queue, time limit and memory — stated in no row and on no flag are refused at prep,
and the Preview below the card shows that refusal, naming where to state the
value ([`execution/architecture.md`](?doc=execution/architecture.md) § 5.2). **A benchmark never fills a blank row**: it
reports, you decide.

**Three states, and a row shows which one it is in.** They are the visible
form of the placeholder rule above, so they are named rather than left to the
styling: the row carries the state and the CSS reads it.

| the row is | the field holds | it looks | because |
|---|---|---|---|
| **chosen** | this stage's own value, from the job request's `stages.<name>.execution` | ordinary | you decided it here |
| **inherited** | *empty*, with what a blank uses as the placeholder: the calculation-wide value, marked *(every stage)*, else the item's default, marked *(default)* ([`execution/job-request.md`](?doc=execution/job-request.md) § 4); for `time` and `domain`, the allocation's, marked *(the queue card)* (§ 3.2a there) | quieter, never struck | the row is **answered, just not here** — blank on this stage means *no disagreement*, and filling the field with the merged value would make blank unreachable |
| **unstated** | *empty*, placeholder the setting's own blank in its words (`null_label`: *— (not stated: prep refuses)* for the ranks, *— (no cap)* for the memory cap), else *— not stated* (or a format example for `time` / `domain`) | quieter | **not an error in the card** — a run value no template holds: stated nowhere, what then applies is the setting's, in its words — refused at prep, no cap, or worked out from the run ([`execution/architecture.md`](?doc=execution/architecture.md) § 5.2) |

That the field is left EMPTY for an inherited row is the load-bearing half: an
inherited value shown as text is indistinguishable from one you typed, and
clearing to blank writes this stage's own block — so with the merged value in
the field it would write nothing and the field would snap back.

**How it fits the machine is the preview's to say** (§ 11.1): the one prep
entry, stopped before the save, places the run the stage resolves to on the
queue it names and answers the plan with its fit — its cores, GPUs, memory
and time limit on the target's record, the nodes that hold it and each limit it is
over ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.0, prep's checkpoint 4;
[`execution/scheduler.md`](?doc=execution/scheduler.md) R6) — never a refusal for
it.

> **A check that cannot run says so.** *"I don't know, and here is why"* is
> one of the three answers, beside *fits* and *does not fit* — never a blank.
> The grid card's panel never hides itself on a failure: an empty space
> where a verdict belongs is indistinguishable from *everything fits* and
> from *this feature is gone*, and never says the true thing. The server's own
> words carry the reason — it knows why, and a paraphrase here would be a
> second author for one sentence. *(User, 2026-09-02: "we can't have a fit
> on. I just said, I don't know. Lack of information.")*

> **Two cards, because one cannot say both.** Narrowing a `bench` row to one
> point to say what the run uses would destroy the plan to measure:
> `{mpi_np: [4, 8, 16]}` and *run at 8* must stand side by side. Six
> combinations in the grid card and one decision in this card is the ordinary
> picture: a plan to measure, and a decision, side by side.

**What is typed on a card is read by the setting door** (§ 5.2,
[`engines/template.md`](?doc=engines/template.md) § 5.4) in the card's home —
a run card's or a benchmark row's: refused as it is typed, in the item's words,
or written in its spelling (a time limit as `0-04:00:00`); a blank clears. A
stage's *unset* (`null`, [`execution/job-request.md`](?doc=execution/job-request.md)
§ 3.2) is written in the editor, and taken only for an item whose unset is an
answer. **A card that
writes the job request is drawn only once there is one** — on a hand-over, from
the hand-over's proposal (§ 9a) — so no edit is made into nothing.

**A stage that differs says so on itself.** `execution` is both
calculation-wide and per stage ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.2), and the two compose field
by field. **This card writes the stage's own block** — it is built per stage,
inside that stage's tab (§ 11); the calculation-wide block is shown behind
each field as its placeholder and is written by the same card in its **every
stage** view, beside the task's Prep (§ 11) — the calculation's card, which a
benchmark's trials take too ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.4) — and § 7.1's per-stage
list shows the **effective** values for each stage either way.

### 6.2c Where the benchmark runs — its own queue and time limit

*(The person, 2026-12-18: "bench is intended to be shorter and run on a queue that
is typically aimed at this purpose so the waiting is short but it is different
from the main queue for actual calculation.")* Under its rows, *What to measure*
holds two more: **Queue for the benchmark** — the target's queues, as the queue
card lists them — and **Time limit for the benchmark**, typed as the queue card's
is (`4h`, `90m`, `0-01:00:00`). Each writes `bench_allocation`
([`execution/job-request.md`](?doc=execution/job-request.md) § 3.4a); **left blank, it is
the queue card's**, which the blank shows — *public (the queue card)*. So a
person who states nothing here measures where the run runs — a thirty-second
measurement queued behind a two-day reservation where the run asks one; one
who names `htc` and an hour measures there, the queue card staying the
run's.

**Measuring and running are two preps**
([`execution/generator.md`](?doc=execution/generator.md) § 4.1), so the file
holds one ask of each: the run's is `allocation`, the queue card's (§ 6.1a); a
stage whose run wants another time limit or queue states its own on its run
card, `time` and `domain`
([`execution/job-request.md`](?doc=execution/job-request.md) § 3.2a); a flag
at either prep (`--time`) applies to that prep and no other.

| row | blank shows | writes |
|---|---|---|
| Queue for the benchmark | the queue card's queue, *(the queue card)* | `bench_allocation.domain` |
| Time limit for the benchmark | the queue card's time limit, *(the queue card)* | `bench_allocation.time` |

The live fit (§ 6.2a) is on this queue, redrawn when it is picked; a
benchmark's Preview shows the `-p`, `-q` and `-t` its header sends. Memory and the GPU binding are the
queue card's alone — they do not differ between measuring and running
([`execution/job-request.md`](?doc=execution/job-request.md) § 3.2a).

### 6.3 Only speed knobs may be measured

A key must name a field the catalogue puts in the **`execution`** category —
*"knobs that change speed and not the answer"*
([`engines/template.md`](?doc=engines/template.md) § 6.2). Sweeping anything else means
each point silently measures a different calculation, and the comparison is
meaningless. The page refuses rather than warns.

### 6.4 Which machine a prep is for — the machine card

The tab prepares for a machine as the terminal does, under the same rules
([`execution/preparing-for-another-machine.md`](?doc=execution/preparing-for-another-machine.md)
§ 4); it has no rules of its own, it surfaces those.

- **It lists the reachable machine records and requires a choice whenever a
  named record exists** — this machine is always one of the choices, so any
  record of another machine makes the question real. `GET
  /api/task-setup/machines` answers with the records and a `choice_required`
  flag computed by the rule the terminal's prep refuses on (C1 there: a
  record of another machine and no `--target`, refused at the first prep),
  so the two cannot disagree about what is ambiguous.
- **An unreadable record is listed and marked, never hidden.** The person wrote
  it; hiding it would leave them waiting for something that cannot happen.
- **The commands it teaches are the terminal's own** (`jobset/commands.stage_lines`,
  served by `/api/task-setup/commands`). They carry `--target` whenever the
  choice was required — the record's name for another machine, **`this`** for
  the one you are on — and `launch` never carries it: a job starts on the
  machine it runs on.
- **A calculation already set to its machine is shown so** — the machine of its
  first prep, which does not change ([`configuration.md`](?doc=configuration.md)
  M-3: the calculation's own copy of the record answers first): the folder
  answer names it (`set_to`), the card shows it chosen,
  offers no other and says why — the way to another machine is the state saved
  before the first prep, and a prep anew — and its commands carry no
  `--target`, since the calculation's copy of the record answers.
- **It shows which `molbuilder.json` answered, and what it supplies**: the
  folder answer (`GET /api/task-setup/folder`) serves `provenance` — this
  machine's part of the `config_provenance` block prep prints, with its warnings
  (a file shadowed in the working directory, the file's mode), served, never
  restated, so the page cannot drift from the terminal. It leaves out the machine
  records: which record answers depends on the machine a prep names, and comes
  with a Prep's or a Preview's answer
  ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.0, prep's checkpoint 4). It
  carries paths, presence and an allowlisted set of effective values, never file
  contents, so no key or secret reaches the page.
- **There is no separate warning that the bootstrap will not travel.** Prep
  refuses any target whose record cannot say how a shell enters its environment
  ([`configuration.md`](?doc=configuration.md) § 4), so a run script that is
  written has its bootstrap from the record it names.
- **The card reuses the page's choice components** — the machine and queue
  cards' `.ts-choice` / `.opt`, with `.card`, `.hint`, `.ts-needs` and
  `.ts-state` — so one idea has one component.

The tab's Prep buttons call the one prep entry
([`execution/job-system.md`](?doc=execution/job-system.md) § 5.0): capability comes from
the chosen machine's record, so preparing needs no particular desk. Launching
stays on the machine the job runs on (§ 10).

---

## 7. What gets written

**Five files land in the folder: two are the calculation's description, one
its job request.** The structure the calculation is *of* —
`<label>.source.xyz` + `<label>.source.molstruct.json` — the `.source`
segment is reserved: no engine output can take a dotted name
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.3) — arrives with
the hand-over
([`web/handover-procedure.md`](?doc=web/handover-procedure.md) § 2) and this page
never rewrites it. Of the other three, which one a setting lands in follows
from what it says — what is computed, or how it runs:

| | goes to | why |
|---|---|---|
| a parameter's value | `<label>.template.toml` | the template holds every parameter with the value in force |
| a column, its cells, the id | `task.json` | what *changes* |
| a stage's group | `job-request.json`'s `stages` | the job it runs in ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.3) |
| a **measure**-card setting | `job-request.json`'s `bench` | the points to try; a one-point non-machine entry is the trials' value alone (§ 6, *A one-point row in the MEASURE card*; the person, 2026-08-20); a machine axis is only ever a point to measure |
| a **run**-card setting | `job-request.json`'s `execution` | **one value each** — what the run uses ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.2). Independent of `bench`: a run needs no benchmark, and declaring a grid states nothing about the run. **Three destinations, chosen by the catalogue and never by a second key:** a machine item becomes the launch shape; `time` and `domain` are this run's own scheduler ask ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.2a, and the row below); every other catalogue item is a run setting over the item's default |
| the notify card | `job-request.json`'s `notify` | the reporting policy — when, to which channels **by name**, with which fields ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.5; the card is § 9b). Never an address or a key: those stay on the machine that runs the job ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 1) |
| the benchmark's own queue and time limit | `job-request.json`'s `bench_allocation` | **where the benchmark runs** ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.4a) — two fields, each optional; blank is the queue card's (§ 6.2c) |
| a queue, a time limit, a memory ask, the GPU binding | `job-request.json`'s `allocation` | **what this calculation asks the scheduler for** — the queue card, § 6.1a ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.1) — four fields, each optional here; a queue, time limit or memory stated nowhere else is refused at prep on a target with a scheduler ([`execution/architecture.md`](?doc=execution/architecture.md) § 5.2). The GPU binding is a tick-box, ticked by default: every GPU ask then carries `--gres-flags=enforce-binding`, and unticking writes `"gpu_binding": false` ([`execution/gpu.md`](?doc=execution/gpu.md) G9). The card writes the block whole, which is why the switch is on it. Not the launch shape: that is a machine-card row, one row above. **And not the last word on two of them:** a run may state its OWN `time` and `domain` on the run card, because a benchmark and a run want different time limits and different queues ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.2a). `mem` has no such second home, deliberately — a trial and a run hold about the same memory |

```jsonc
// task.json — molbuilder/task@2
{ "schema": "molbuilder/task@2",
  "engine": { "name": "siesta" },
  "shape":  "hierarchical",
  "run":    { "name": "BDT/Au relax", "id": "BDT_Au_relax_Au38C6H4S2" },
  "calculation": "optimization",
  // `source` is FOLDER-RELATIVE — the .xyz beside this file, not a path from
  // anywhere else.  Its sidecar is found by the pairing rule, never named here.
  "structure": { "source": "bdt_au.xyz", "formula": "Au38C6H4S2", "atoms": 50 },
  "varies": ["mesh_cutoff", "relax_force_tol", "relax_type"],
  "stages": [ { "name": "coarse", "overrides": { … } }, … ] }

// job-request.json — molbuilder/job-request@1
{ "schema": "molbuilder/job-request@1",
  "stages": { "coarse": { "group": 1, "execution": { "mpi_np": 8 } }, … },
  "bench":  { "mpi_np": [4, 8, 16], "omp_threads": [1, 2] } }
```

**There is no `base` key.** What does not change is in the template, once
([`engines/stages.md`](?doc=engines/stages.md) § 4).

### 7.1 And what a prep will write, per stage

*(user, 2026-09-01: "we should have an explicit list of the run tasks for each
stage in that tab so that this information is confirmed and clear".)*

Beside the five files above, this card lists — **one line per stage** —
what `prep` will produce for it: the stage's directory, and the allocation its
run script will carry; and a line per stage a benchmark measures, with the
directory its trials land in.

```
  coarse           01_coarse/         MPI ranks (np) 8 · OMP threads per rank 6 · htc · 1-00:00:00 · 128G
  tight            02_tight/          MPI ranks (np) 16 · OMP threads per rank 6 · htc · 2-00:00:00 · 128G
  bench · coarse   01_coarse/bench/   MPI ranks (np) 4, 8, 16 × OMP threads per rank 1, 2 · general · 0-00:30:00
```

Each setting is named by its label and each value said in its words, as the
cards above name them (§ 5); the queue, the time limit and the memory are the
allocation's own values — a benchmark's line, its own queue and time limit
over them (§ 6.2c).

**Each stage's memory need stands under its ask** — the memory door's line
for the stage: at most so much at the ranks its card states now, and the run
that held it, or that nothing has measured it — the measurement alone, while
the card states no ranks
([`execution/job-request.md`](?doc=execution/job-request.md) § 3.1a):

```
  transmission   05_transmission/   MPI ranks (np) 64 · OMP threads per rank 1 · public · 0-12:00:00 · 48G
                 memory need: at most 49.3 GB at 64 ranks -- held 12.31 GB at 16 ranks × 1 thread, 05_transmission/run-0 on sg013 (the kernel's counter, the job's; finished)
```

**A stage whose run card states no launch value its run needs says so under
its line, in prep's words** — which value, and where to state it
(`placement.launch_refusal`, the run's processes, § 2.3); a line that states
nothing says *nothing stated*. The queue, the time limit and the memory a scheduler
needs are the queue card's to say (§ 6.2b), for the machine chosen.

**When it cannot be worked out — a description mid-edit often does not read — the list says why, in the reader's words, in its place** *([`web/ui-contract.md`](?doc=web/ui-contract.md) § 12: never a list left out)*.

**It is a confirmation, not a second answer.** The names and the numbers come
from the same producer `prep` runs, and a page that composed them would be
free to disagree with the thing it is describing. What it adds is that you see all of it at once,
before you copy a command, rather than one group at a time in § 11's tabs.

### 7.2 What this calculation writes *(user, 2026-09-07)*

*("we should add a card that list all the generated data file from the setup —
not necessarily the engine generated ones, but more the ones we designed to be
generated".)*

A second card in the aside, listing every file **molbuilder** names, each with
one line saying what it holds. Three kinds of group, and the grouping is the same
distinction the names themselves draw ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.3):

| group | what is in it |
|---|---|
| **For the whole run** | `prep`'s own records — the job set, the plan, the machine as probed, the decision ledger — the catalogue's calculation-level rows |
| **Once, for the calculation** | the files that carry **no** stage token, because one run writes one of them — one that lands in each run (a vibration's result) says so on its line |
| **one per stage** | everything stemmed on that stage's token, in the stage's directory and its first run's — and, for a run of points, its walk in `launch/` (its run script, header and log, `runfiles.GroupNames.of_points`); a file written only sometimes is listed with its row's condition (`only`), as the stage's own header is — its row says a run of points sends the walk's; a stage's file at the root (its prep's pipeline log) says where. A run's own records carry fixed names, the same in every run — `run.json`, `.gathered-from`, `.copied-from`, and a point's `.continued-from`: they are on no stage's card, and listed with the run's files in [`execution/project-layout.md`](?doc=execution/project-layout.md) § 5.3 |

**Each group folds** *(user, 2026-10-13: "the 'what this calculation writes'
panel should have the organization of the files clear by foldable segments
too")*: closed until opened, its head the group's name — *For the whole
run*, *Once, for the calculation*, each stage by name — with where it lands
and how many files it holds — and *Restart files copied between runs*, with
which list it is. The card
reads first as its organization, then one group at a time as its files.

**Not the engine's outputs, and that asymmetry is the point.** An engine's
output set depends on its version and on which options are on, so listing *that*
would be a snapshot pretending to be a rule. What molbuilder writes is knowable
because molbuilder writes it — the catalogue is `runfiles.WRITTEN`
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.2), and the card is a reading of it.

**Every name is composed, not spelled.** `/api/task-setup/prep-plan` calls
`runfiles.manifest(label, stage, *, engine, when, calculation)` — a
stage's card on the label its files carry, the stage's own stem
(`naming.StageHome.label`: a transport lead's `<label>_L-electrode` /
`<label>_R-electrode`, [`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 2.1 rule 2), the calculation's group on the calculation's label with no
stage — and the browser only lays the answer out; the route keeps no list of
its own. That matters here more than anywhere: the card's whole use is that
you can look for these files afterwards, so a name it invented would send you
looking for something nothing wrote.

The description says which calculation and which engine, and both narrow the
list: a SIESTA run is not told about `.py`, and a relaxation is not promised a
`.spectra.json`. A family — a name with a field in it, one file for each
value — is shown with its field's name rather than with an invented value —
but the engine, which the description names, filled. A
file only an opt-in switch writes, or only a machine with a queue, says so on
its line; a file only an older molbuilder wrote is not listed.

**And which restart-file list the calculation follows** *(the user,
2026-10-03: "provide information on the task setup web ui")*. The card's
last group says whether this calculation follows molbuilder's list for its
engine or its own `warm-files.toml` beside `task.json` — the one door's answer
(`warmfiles.warm_list`, [`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 4.2a), sent with the plan (`/api/task-setup/prep-plan`'s `warm`) — with the
file's path; and, while it is molbuilder's, where a copy goes to change what
this calculation copies between runs. The copy is made by hand, and the
shipped file opens with how: where the copy goes, what each key means, what an
edit does.

---

## 7a. The path a value takes, end to end *(2026-09-02)*

**A break anywhere in this chain is invisible from the step either side of
it.** So the chain is drawn once, here, and each step says what it reads and what it must say when it
fails.

```mermaid
sequenceDiagram
    autonumber
    actor You
    participant Card as the run card
    participant Model as _task + editor buffer
    participant Save as save()
    participant Disk as task.json · job-request.json
    participant Prep as /api/task-setup/prep

    You->>Card: type 48 into mpi_np
    Card->>Model: the job request's stages.coarse.execution.mpi_np = 48
    Note over Model: the save bar says edited — not saved.<br/>PREP CANNOT SEE THIS YET.

    You->>Save: Save to this folder
    Save->>Disk: 1 · the folder's state saved, always (§ 8)
    Save->>Disk: 2 · POST the BUFFER
    Disk-->>Save: written
    Save->>You: 3 · "Saved task.json and job-request.json into this folder"
    Save->>Model: 4 · re-open the folder

    You->>Prep: Preview
    Prep->>Disk: the one prep entry, stopped before the save
    Prep-->>You: the plan: what the SAVED file would launch (A13, its end point), what it builds on
    You->>Prep: Prep (enabled only by Preview), naming that plan
    Prep->>Disk: the one prep entry (execution/job-system.md § 5.0)
    alt what prep would write now differs from the preview
      Prep-->>You: refused: preview again (nothing written)
    end
    Prep->>Disk: the state saved, then decks + run scripts + run-N/
    Prep-->>You: the answer: notes, checks, the run opened
```

**And the window is covered while any of it runs.** A card edit, the save, a
Preview and a Prep all claim the page busy fence (`pageBusy.run`,
[`web/ui-contract.md`](?doc=web/ui-contract.md) § 10) — so nothing else on the
page can start while a parameter is being written, and a save cannot begin
inside an edit. **That is not a timing tolerance, it is a barrier**: a card
edit is three writes that must land together (this stage's `execution` in the
model, the buffer `Save` posts, and the panels rendered from both), and
without the fence a second edit arriving inside it would interleave with it,
and the block the first was writing would be lost. *(User, 2026-09-02: "before the parameter is
ready or persistently saved, the user can't do anything … what the fuck do
you care about half a second".)*

**Two ways out, both fenced.** An edit of the stage table, the machine rows
or the plan changes the model and leaves by one door, `commitEdit`, which
writes the editor's text from the model and repaints every panel drawn from
it — once the event that made the edit has finished, so a Tab or a click it
began lands first ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 10). The queue and notify cards hold their values in their own controls and
write at each change, so they patch the document in place (`patchDoc`):
both copies move, the run cards are drawn again — a blank row there says what
the queue card asks — and the card being used is not, the control in it
keeping its
place. Both run under the fence through `pageBusy.run`, so the claim is
taken in one way, never hand-rolled at a card. **Neither is drawn again
after the fence**: the editor's read-back (§ 9a) redraws the cards from a
hand edit in the editor only — a card's write drawn a second time after the
release would take the focus from the control the person moved to. A hand-over's first proposal
is not an edit: it builds the description from what came over (§ 3), under
the same fence, and draws the cards from it.

A save is the multi-step operation [`web/ui-contract.md`](?doc=web/ui-contract.md)
§ 10 names as its example: under the fence no folder can be picked between its
steps.

**The rule the whole tab hangs on:** `prep` reads `task.json` and
`job-request.json` **from disk**, never the browser's buffer. The door takes a FOLDER and does
`calc = calculation.open(folder)`, because one assembly serves the CLI and the browser
([`execution/architecture.md`](?doc=execution/architecture.md) A12) and the CLI has only
the file. **So `Save` is not a convenience, it is the only bridge** — and a
card whose values have not crossed it has done nothing, however complete it
looks.

**Save sits in a bar pinned to the bottom of the window** *(user,
2026-10-13: "what's the purpose/function of the button 'save to this
folder'? … should I press this button before i set up the prep parameters
… this is a bit confusing")*, on screen while you work through the main
column; on a window too narrow for two columns the rail's cards come after
it. The bar says one of three things: *edited — not saved* (the page's text
differs from the files on disk), *nothing unsaved* (they agree), or why
there is nothing to save yet; what the last save did stands in it until the
next edit or the next read of the folder, and a save refused says so there,
in the server's words — what Save would refuse of the records is said before
the click, in *Before Prep* (§ 2.3). Every edit — a card, the stage table, a group's run card,
the notify card, the editor — waits for Save; nothing saves itself, because
each save also saves the folder's state (§ 8), and a state per keystroke
would bury the ones worth going back to.

**When to press it: whenever you like, and as often** — each save keeps a
state you can go back to. Prep reads only what is saved: Preview and Prep
are disabled while the bar says *edited* (§ 2.3), so the last edit before a Preview —
the run settings in a group's tab included — is followed by a Save, and an
edit made after a Prep needs a Save and a new Preview before it is
prepared.

| step | reads | must say, when it fails |
|---|---|---|
| **1 checkpoint** | — the server's, always, for a Save that writes (§ 8) | *"No state was saved, so nothing was written"* — and it **stops**: the state is the one a redo restores |
| **2 write** | the **buffer**, not the model | *"Not written — ⟨the server's words⟩"* |
| **3 confirm** | — | **always**, in the bar beside the button, naming the file. A clean save is the ordinary one, and it says so too |
| **4 re-open** | the folder, again | its own message. The file **is** written; a reload that throws must not swallow step 3 |
| **preview** | the two files **on disk** | the server's refusal, verbatim |
| **prep** | the two files **on disk** | the server's refusal, verbatim |

**Four rules this ordering keeps:**

1. **An offer never blocks the thing it is attached to.**
2. **Success is reported, not inferred** — a clean save says so.
3. **A message about the write belongs to the write**: step 3 comes before
   step 4, so a reload that throws cannot swallow it.
4. **A preview and a write are two buttons** (§ 11.1).

---

## 8. Saving is two steps, and the first one is the checkpoint

| | |
|---|---|
| **1 · save the folder's current state** | a first state if the folder has none, otherwise a state of what is there right now — so whatever you are about to change can be brought back |
| **2 · write the description and its job request** | `task.json` and `job-request.json`, each whole — the template is the hand-over's, which arrives with it, and Save leaves it as it is (`/api/task-setup/save`: `task.write_task`, `job_request.write`; the route in full, [`web/web-api.md`](?doc=web/web-api.md) § 5b.1) |

**Nothing unsaved, nothing to save** *(the user, 2026-10-23: "it just
tried to overwrite existing things with no good reason")*: Save is offered
only when the page holds an edit, or a hand-over to write; with neither it is
disabled, its line saying *Nothing unsaved — task.json and job-request.json
in this folder are what this page shows*. **An edit is a change of value**:
a record whose value differs from the folder's, however its keys are
written — a card that writes the same values in its own order changes
nothing. And the route writes nothing when the records it is sent, each read
by its reader, are the files' own read the same way, whatever their
spelling — no state saved, no file written, the folder not read again,
answering *nothing to save*: what the page holds is then what the folder
holds, it holds no edit, and a Prep's answer on the page stays where it
is.

**The checkpoint is always taken, by the server, and said**
([`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 9; user, 2026-10-03:
consistent with prep's checkpoint): the save route calls the one function
prep calls, `checkpoint.save_before`, before it writes; the state's note is the
time it was taken and what Save is about to change —
`2026-10-03 14:05:12 · before saving the description` — which is the note L3
asks for (*"what you were about to do"*), and the confirmation beside the
button names the state.

**A file changed on disk since the page read it is never written over**
*(the user's choice, 2026-10-21)*. The page sends, with each record, what it
read — `read_as: {task, request}`, each the SHA-256 of the file's bytes as the
folder answer served them, `null` for a file that was not there — and Save
compares each with the file on disk before anything else: one that differs is
refused, `409`, **no state saved and nothing written**, naming the file —
another tab's Save, a hand edit — and saying to reload the
page to read it as it is now, the edits here copied first if they are wanted. A Save that names no `read_as` is refused too:
the door takes no write that cannot say what it is writing over. The page's
own edits are what it sends; another writer's stay in the file until the page
has read them.

**A calculation its readers refuse is not written over** — a template its
reader refuses ([`engines/template.md`](?doc=engines/template.md) § 3; its
words name the file). The folder answer carries a refusal's words
(`refused`); the page shows the folder refused in them, every card hidden and
Save held, and a Save sent anyway is refused, `409`, in the same words, **no
state saved and nothing written**. A record of another version is read by
key, its version said
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b); what
Save, an acting verb, cannot write past in the template — one a later
molbuilder wrote, a retired item at a value that decided the run — the folder
says, and Save refuses, `409`, naming the way on: the template's edit, which
Task setup never writes. The description and plan already on disk Save only
compares, read as every page reads them (`persist.reading`), so an older
one's words never stop the Save that writes it again. **A calculation
described before 2.27.0** held its job request in its description: the
folder answer proposes that job request — its allocation, run cards, groups,
benchmark and reports, and each run setting its template holds that the
person chose, on the calculation's run card (`job_request.before_its_own`) —
and Save writes it; a template's run setting is said, never refused.

**Save writes what you describe, and says what it means for what has run.**
Any description its readers read is written, whatever has run; for each stage
that has run — launched, or copied in from a finished calculation this one
reuses — *Before Prep* (§ 2.3) says what the description now means for it,
before the click and after it, the confirmation pointing there
(`ready.changed_after_run`). The rule and its reasons:
[`execution/job-system.md`](?doc=execution/job-system.md), *Changed after it
ran*. What the page says, by what changed:

- **Changed in what it computes** — a setting, its points (a transport
  calculation's voltages, or its treatment): each value `was → now`. Its runs
  stay as they ran: launch sends it as prepared, and `status` and the results
  read its runs as they ran. Prep does not prepare it again as described now —
  a stage's runs are of one calculation. Each stage not launched that builds
  on it takes its runs as they ran, and where they hold no point it asks for
  (a voltage added), its launch refuses. Then the ways to compute it as
  described: more voltages, an extension
  ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 4); another stage
  with these values, where the kind's stages are not fixed; or its group
  started from the beginning — the state saved before its first launch, whose
  description and job request go back with it, so the change is made again
  there (`commands.redo_launched`).
- **Its run card alone** — prepared again, its next launch runs the new card,
  its runs kept ([`execution/job-request.md`](?doc=execution/job-request.md) § 5).
- **Taken out of the description** — its folder and runs stay as they are,
  nothing continues from it, and the results read the stages the description
  holds; described again, it is what its files say
  ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 4.2).
- **Its group's members changed** — in the group answer's words (§ 5).

---

## 9. The operations, and what each must not lose

Every one of these can silently destroy a value if its rule is not stated.
On a transport folder the rows are fixed (§ 5.3): no stage is renamed or
moved and no preset is offered, and no stage is removed — the five, every one,
in order (§ 5.3; `task.py` refuses otherwise); columns and cells work as they
do on every kind.

| Operation | What it does | The rule that keeps it safe |
|---|---|---|
| **add a parameter column** | adds it to `varies` | **seeds every stage with the template's current value**, so adding a column changes nothing on screen. It is a statement about *structure*, never about values |
| **remove a column** | drops it from `varies` | **every stage's value for it goes** — the page edits `task.json`, not the template — and the page says so *before* the click, a second click removing it: it names each stage's value that goes, to set in the template if one is to stay, and says *nothing is lost* only where no stage states one |
| **add a stage** | appends a row | **copies the previous stage's overrides.** A refinement starts from what came before; a stage that inherits nothing is a different calculation, not a next step |
| **remove a stage** | drops a row | **refused when it is the last one** — a job has at least one stage (§ 5). **A stage that left files and has not run** — prepared, as a run or a benchmark — is removed by the Save that writes the description: its files stay untouched and its number stays taken; one that has run too, its runs kept, Save saying what that means (§ 8) ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 4.2) |
| **no reorder** | — | a stage's number is assigned once and stages append ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 4.2): its folder, its files and its runs carry it, so moving a stage would rename what it already wrote |
| **edit a cell** | sets one stage's value | nothing else moves |
| **apply a stage preset** | fills a row from a tier | the menu holds the tiers the calculation is offered — the one door, `jobset.ladder.tiers_of` ([`engines/tuning.md`](?doc=engines/tuning.md) § 4; `/api/task-setup/presets?calculation=`): an optimization's rows the engine's relaxation tiers, a SIESTA vibration's rows its optical cutoff's `coarse / medium / tight` (5 / 10 / 20 eV, [`engines/vibration.md`](?doc=engines/vibration.md) § 3.1) and never a relaxation tier, a PySCF vibration's and a transport ladder's rows no menu at all. Each entry names its tier and what it sets, in the cells' words (*coarse — Optical spectrum cutoff 5 eV*). A preset knows several fields: if some are not columns yet it **adds them first** — a preset that half-applied would be worse than one that refused — and the door refuses, as it resolves the tiers, one holding a field the kind may not hold as a column. **And a preset fills only what the row's stage reads** (`template.stage_role_rule`). |
| **add a measurement point** | turns a value into an axis | the value becomes the first point, so measuring never discards what you chose |
| **open a folder** | replaces the whole page from that folder's description | a **load, not a merge**: values, columns, stages and order all come from the file, because a half-loaded description is one nobody can reason about. The id is read, never recomputed |

---

## 9a. The file itself, in an editor

**`task.json` and `job-request.json` are shown in a real editor, a tab each,
not a read-only pane**, because the last thing between a description and a
week of compute is a person reading it.
The editor is the **vendored CodeMirror 5.65.16**
(`static/vendor/README.md` — served locally, for offline use and a strict CSP;
there is no CDN path).

**Highlighting is chosen by the file's suffix**, and the mode file is fetched
only when a file of that kind is first opened. The map and the loader are
`static/lib/codemirror-load.js`, and the sidebar's file viewer (`showPreview`) reads
the same one — so *"how is this file highlighted"* has one answer, and adding a
language is one row there rather than a second copy per surface.

| | |
|---|---|
| `.json` | the JSON dialect — CodeMirror ships no separate json mode, so the spec is `{name: "javascript", json: true}` |
| `.toml` | which is what `<label>.template.toml` gets |
| `.py` · `.sh`/`.sbatch` · `.md` · `.xml` · `.css` · `.yaml` | the matching vendored mode |
| `.fdf` · `.xyz` · `.out` · `.log` | **plain text, deliberately** — CodeMirror has no upstream mode for molbuilder's own formats, and `mode: null` is a real mode: line numbers, editing, undo and search all work |

**Editing here is not saving.** The editor is where you check and correct the
description before it is written; § 8 is what writes it. An edited buffer that
has not been saved is said by the save bar (§ 7a). **A card never writes over text that does not
parse**: while a record a card writes holds text that is not valid JSON — an
edit in progress — the card's change is refused, said at the top of the page
(the queue and notify cards write only `job-request.json` and are refused while
it does not parse; every other card is refused while either does), and the
text is left as typed — **and the card shows what the text says**, never the
refused value: a control a refused edit changed is put back. **A hand edit
that parses is read back into the cards** after a pause in the typing, so a
card's next change starts from it and never writes an older value over it; a
text the page put there itself — a load, a card's write — is not read back,
its writer having drawn the cards (§ 7a), and a card's write landing inside
the pause of a hand edit leaves that hand edit read back. **A hand-over's
proposal is the server's, built once from the hand-over** — the folder
answer's `proposed`, the description and its job request as their writers
write them, which the page shows and saves
([`web/handover-procedure.md`](?doc=web/handover-procedure.md) § 5): opening the
hand-over proposes the records, the folder's read ending when they land, and
Save is held, said, from the hand-over's open until they land. A hand-over
its reader refuses is refused as it opens, in the reader's words — one that
does not read, is of another schema, lacks a key its proposal is built from
(an older molbuilder wrote it), names a kind on an engine the kind table
does not hold, or proposes a description or job request their readers
refuse — the folder answer's `{error}`, as a `task.json` its reader
refuses is (§ 2.1); the page checks none of it again.

### 9a.1 Every card folds — the page opens as a checklist

*(user, 2026-10-13: "the side panel and the other cards/panels in the task
setup are currently all fully expanded all time. can you make them all
foldable so that the logic flow are clear in first sight? especially the side
bars, can you make only one of them will unfold at a give time?")*

**Every card folds**, through the one foldable component
([`web/ui-contract.md`](?doc=web/ui-contract.md) § 4), and **its head says its
answer** in a few words — where it saves; what the calculation is; the
machine; the queue and what it asks; the stages,
their groups and columns; the points to measure; the groups; where each group
stands for Prep — so a folded card still gives what it holds.

**A folder opened anew is a checklist** — picked in the sidebar, or the page
loaded: every card in the main column folded to its head, except one that
asks for you — a question still unanswered (the machine, § 6), or a
refusal or warning about its own subject (a machine record that
cannot be read, a `molbuilder.json` that is never read) — which opens.
Reading the same folder again — after a Save, a Prep, a restore — leaves
every card as you left it. **The page's messages stand above the cards**,
outside every fold — what the folder is, a refusal, the task's groups that
cannot be read, and *Before Prep* (§ 2.3), the preflight's findings among it —
so a fold never hides one.

**The main column is the order you work in**: where it saves, what came over,
the machine, the queue, the stages, what to measure, what each
group runs, the task's Prep (§ 11) — and last the files themselves,
`task.json` and `job-request.json`, folded: a place to check or correct the description, not a step. The save
bar (§ 7a) is under all of it, on screen while you work through the column.

*(user, 2026-09-01: "we should allow the task.json view to be foldable, and
have its width to be consistent with the other cards, such that the 'what gets
written' card can travel as we scroll the window down".)* The editor card:

- **closed by default.** The description is what the cards above already say;
  the editor is for checking and correcting it, which is a thing you go and do
  rather than a thing you watch. An unsaved edit is said by the save bar, on
  screen whatever is folded, so the fold stays yours.
- **column width, open or closed** (user: *"have its width to be consistent
  with the other cards"*): the main column is the widest thing on the page
  after the page itself, and a card that spanned both columns would cost the
  rail for a few characters of line length.
- **the aside travels.** With one grid the whole way down, the rail is sticky
  — and **capped, with its own scroll**: a five-stage ladder's per-stage list is
  tall, and an aside that outgrows the pane pins its own top out of reach
  ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 3.1).

**The rail holds the three cards that are about the whole calculation**, in
this order: *What gets written* (§ 7, § 7.1), *What this calculation writes*
(§ 7.2), *Tell me how it is going* (§ 9b) — **one open at a time**: opening
one folds the one that was open, *What gets written* is open when the page
loads, and the one you opened stays open as you move between folders. The
main column is the sequence you work through; the rail is what is true of all
of it, and its open card stays on screen while you work through the parts.

---

## 9b. *Tell me how it is going* — and the one file it writes

**It is out of the flow, deliberately** — the last of the rail's three cards
(§ 9a.1). The main column is what the calculation *is*; this is what it *says
while it runs*, one answer for every stage, and the rail keeps it out of the
way and one click from wherever you are (user: *"logically that's a global
setup too"*).

**This card writes `job-request.json`'s `notify` and nothing else.** The addresses and keys are
on the **This machine** tab ([`web/this-machine.md`](?doc=web/this-machine.md)),
because they are a fact about the box, not about this calculation.

**What the card asks, and what travels** — the `notify` block,
[`execution/job-request.md`](?doc=execution/job-request.md) § 3.5. Nothing set up — no tick, and
both lists at *every* — writes no block, and no block is no report at all; a
calculation that reports anything also reports its start and its end, its
time limit coming near — and, for a run of points, a round's end (a phase; a
voltage at every frame) and each kind of failure — so they are not offered, and the card's hint says so *(the user,
2026-10-29)* ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2, § 2.9). A
block is written whole: the period not ticked as `null`, *every* channel or
field as `["*"]`:

| | writes | travels? |
|---|---|---|
| the ticks — *when* to speak | `notify.on_scf_converged`, `notify.every_hours` | **yes** |
| the channel list — *which* channels, **by name** | `notify.channels` | **yes**, and safely: a name is a label the person chose, not a credential |
| the report fields — *what* each message carries | `notify.report` | **yes** |

**The report fields offered are this calculation's.** The card asks
`GET /api/notify/report-fields?engine=<e>&calculation=<c>` and offers what the
server answers: the fields a run of that engine and kind can state, from the
one declaration ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 4.1a) — so
a PySCF calculation is not offered seconds per iteration, and a transport
calculation is not offered a step. The page keeps no list of its own; when it
cannot ask, the job request's own list stands rather than being rewritten.

**The names come from the server; the secrets never do.** The list is painted
from `GET /api/notify/channels`, which reports a name, whether it is configured
on this machine, and how the last test went — never an address and never a key,
so nothing on this page *can* see one.

**Ticking nothing means nothing is sent**, and that is a real state rather than
an oversight ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 3.0): reports
off for this calculation on a machine where they are otherwise set up, written
`[]` — and *every channel on this machine* is `["*"]`, never this machine's
names, so a job request that travels keeps meaning every channel where it
lands.

**A ticked name this machine does not have is shown as such**, not hidden. That
is the travelling case — a job request written at a desk and opened on a
cluster — and it is the one worth seeing *before* submitting, because a channel
that resolves to nothing is silent by design.

---

## 10. What this page does not do

- **It does not render a deck from its own facts.** Its Prep buttons run the
  command line's `prep` against the chosen machine's record (§ 1, § 11).
- **It does not create folders.** § 2.
- **It does not choose the physics.** The parameter tab does, and its form comes
  from the same catalogue this page reads
  ([`web/form-schema.md`](?doc=web/form-schema.md)).
- **It launches nothing, and watches nothing run** — the Jobs tab and the
  terminal do ([`web/tabs.md`](?doc=web/tabs.md) § 4a). What has already run is
  read from the folder — how many runs were launched, whether the last converged —
  because you cannot decide what `tight` should be without seeing how `coarse`
  went. That is the page's reason for existing, not a dashboard.
- **It does not name a machine _in what it writes_.** Every value it writes
  means the same thing wherever the folder is copied
  ([`engines/template.md`](?doc=engines/template.md) § 7). Which machine a prep is for
  shapes only the commands it teaches, never `task.json`, the job request or
  the template (§ 6.4).

---

## 11. Preparing, group by group — what each group runs, then the task's Prep

*(user, 2026-09-01: "we can make the stage axis as a tab to organize the cards
for prep bench and run so the whole page won't extend too long".)*

The page launches nothing (§ 10). What it does, per group, is show what will
be prepared, prepare it for the chosen machine, and hand you the exact command
to type (the Jobs tab launches the same group,
[`web/tabs.md`](?doc=web/tabs.md) § 4a) — and it does that **group by group**: a tab per group for what each job runs,
then one Prep for the task, because a group is one job — what prep writes and
launch sends — and a page keyed by stage would ask the same job's values once
per stage.

**Two cards, in the order the work goes** *(user, 2026-10-13)*: *What each
group runs* — one tab per group, where each job's run is decided — then
*Prep the task*, which prepares what the tabs decided once the description
is saved (§ 7a). The Prep comes after the values it reads. **The tabs are the
records as edited; *Prep the task* and every command line are the files
saved** — and while the two differ, the card says it shows the saved files'
groups and the lines are held (§ 2.3).

**The task's one Prep, its own card after the tabs**
([`execution/job-system.md`](?doc=execution/job-system.md), *The task*):

- **Every group, with its stages**, as the folder answer gives them
  (`ladder`, the answer `prep task` shows before it asks), each in the group
  answer's words (`GroupAnswer.said`, the state diagram's names) — *not
  prepared*; *prepared, never launched*; *prepared, grouped otherwise now*;
  *launched, its members fixed*; *launched, its members changed*; or, while a
  sequence of groups still going holds it, *goes in job &lt;id&gt; — after
  group &lt;n&gt;* (or *its first group*) — and for a group not preparable yet,
  what it waits for.
- **Every group has a box, and the box is the group answer's**
  (`ready.GroupAnswer`, [`execution/job-system.md`](?doc=execution/job-system.md),
  *The task*): enabled when the answer says the group may be prepared now,
  and when it may not, the answer's why beside it — a launched group whose
  members changed among them, never offered.
  - A group `prep task` offers — one that needs a prep, and preparable
    ([`execution/job-system.md`](?doc=execution/job-system.md), § 5.0,
    prep's checkpoint 2a) — is **ticked when the folder opens**.
  - A group **prepared and never launched** has a box you can tick: Prep
    prepares it again, whole — the way a change made after looking reaches a
    group not yet launched.
  - A **launched** group has a box too, for a change of its job request: Prep
    renders it again, each deck the same calculation as its runs ran, and
    refuses otherwise, naming every way to compute it as described
    ([`execution/job-request.md`](?doc=execution/job-request.md) § 5;
    [`execution/job-system.md`](?doc=execution/job-system.md), *Changed since
    prepared*).
- **Under them, the command for the pick** (`prep task --group … --group …`)
  and the Preview / Prep pair that does what it does. Each ticked group is one
  job ([`execution/project-layout.md`](?doc=execution/project-layout.md)
  § 1.6.6). After a Prep the folder is read again, and the boxes start again
  from the new offer.
- **Each group's next step is always there** *(the user, 2026-10-23: "task
  setup does not remember the last state")*: under the groups, what `jobset
  status` prints under *each group, and what is next* — a group ready to
  launch with its launch line, one waiting with what it waits for, a group
  not prepared with its words alone — its prep line is the pick's below,
  composed with the machine chosen — the next one marked — from the folder
  answer (`runstatus.jobset_status`'s `steps`), so a Save, a reload or a
  reopened page shows what a Prep's answer showed.
- **Nothing to write.** A ticked group already prepared as this prep would
  prepare it now has nothing to write
  ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.0,
  prep's checkpoint 2a): its Preview says so with its next step, and Prep writes
  nothing for it.
- **Beside each prepared stage**, what its launch will take and whether it can
  go now — `ready to launch -- <what it takes>`, or `waits for: <why>` — the
  ready door's answer (`ready.Readiness.detail`, the folder answer's
  `ladder`); a stage another molbuilder prepared says so there: `ready to
  launch (prepared by molbuilder 2.23.2) -- …`.
- **A stage changed since prepared** says so there — a launched one too —
  each value that differs, `was → now`, and its group's next step is the way
  on: never launched, its prep; launched and changed in its run card alone,
  its prep again, the runs kept; launched and changed in what it computes, the
  three lines that start the group from the beginning
  ([`execution/job-system.md`](?doc=execution/job-system.md), *Changed since
  prepared*).

**One tab per group** — the card *What each group runs*. Inside a tab,
everything else you do with that job and its stages:

| | |
|---|---|
| **measure it** | per member: `prep bench <stage>` → `launch bench` → `summarize bench`, and the hint that says which stage is worth measuring — a benchmark measures one stage, never a group |
| **run it** | the group's one run card (§ 6.2b), the Continue-from choice for a group of one stage, and the lines `prep task --group <N>` → `launch task --group <N>` — prepared with the task's Prep below; then, per member, its launch again alone once the group has run |

**What each stage will PRODUCE is not in the tab** — it is § 7.1's list, in the
rail's *What gets written* (§ 9a.1). A tab is one job and that list is the
whole ladder: `01_coarse/` beside `02_medium/` is how you check that the ladder
is what you meant, and a per-tab copy would show you one line of it at a time.
The rail travels beside the tabs, so both are visible at once without either
being duplicated.

**What the run will use is asked HERE, in the group's own tab**, immediately
above the `prep task` line that consumes it — the Prep that prepares it is the
next card, *Prep the task*, once saved *(user, 2026-09-02: "that selection
panel card should be next to the prep for run button such that it's obvious
that this is designed for the run. This is not mixed up with the existing
functional bench setup")*. It writes that stage's card in the job request,
`stages.<name>.execution`
([`execution/job-request.md`](?doc=execution/job-request.md) § 3.2) — for a group, every member's; a field left blank takes
the calculation's own block, which the field shows as its placeholder.

There is exactly one such card per group and none anywhere else — in the
main column, among the cards that set up the benchmark, it would read as part
of the bench setup.

**What the stage continues from is chosen in its tab too.** A group of one
stage that continues from another stage's run — a continuing stage of an
independent ladder ([`execution/job-system.md`](?doc=execution/job-system.md)
§ 5.4), whose choice goes on its **launch** line — shows a **Continue from**
choice. Under it, what the choice means, in the server's words:

| when | the choices | the line under each |
|---|---|---|
| **before its first launch** | the run it continues from by default, the stage named by its relation (*the stage before it*; *the first stage*, for a displacement sweep's later stage, whose relaxation it takes over, [`engines/vibration.md`](?doc=engines/vibration.md) § 5.9, and a *Refine Raman* stage, whose force constants too, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 2) — its newest run; each launched run of that stage with what it was; or the calculation's structure (`--cold`) | the default's own line — *continues from 01_coarse/run-1 (the stage before it; concluded rc=0 …)*; a run named, its launch's own line for `--from` — *continues from 01_coarse/run-0 (named; concluded …)*; `--cold`'s, *continues from no run -- the calculation's structure* (`runrecord.no_run_said`) |
| **once it has run** | its own latest run, the default of a launch again (§ 5.4, *A stage launched again*); each launched run of the stage it continues from; or `--cold` | a run of points launched again, *would take over every call done in 02_freq/run-0 (its own latest run; …); the relaxation, not done, would continue from it*; a run named and `--cold`, their lines as in the row above |

- **Refusals.** While a first launch, or a launch naming a run, would refuse
  the choice, the line says why, whole, with the commands it names; a launch
  again refused warm — a launch again with nothing left to do — says so
  itself, naming `--cold`, before anything is sent
  ([`execution/job-system.md`](?doc=execution/job-system.md) R-L18) *(the
  person, 2026-12-09)*; a run that left nothing to go on from is no refusal:
  it starts from the beginning, said so *(the person, 2026-12-22)*.
- **Whose answer it is.** It is the launch's own answer —
  `ready.first_launch_takes` before the first launch and for a run named,
  `continuation.relaunch` after — served as the folder's `continue_from` each
  time the folder is opened; the command line follows the choice
  (`--from <run>`, `--cold`).
- **Who shows no choice.** A transport stage, a vibration's first stage and a
  stage that starts clean: their first launch takes their input itself, or
  none — and a choice the folder no longer offers (a stage set clean since) is
  dropped, never sent.

**So a tab holds one job**: how to measure its stages, what it will run with,
and the commands that prepare and launch it. What it will produce is the
rail's list; the Prep that prepares it is the next card.

**A stage is either something to measure or something to run, and which is
a decision only you can make**:

| | what it does | when |
|---|---|---|
| **benchmark this stage** | `prep bench` → `launch bench` → `summarize bench` | you do not yet know what shape this stage wants. The verdict is PRINTED by `summarize` for **you** to read; nothing applies it, so the run uses it only once you have written it into this card |
| **prepare the run** | `prep task` → `launch task` | you know what it wants — from a benchmark you read, from § 6.2b's card, or from flags |

**Any stage may be benchmarked, not only the first.** The bench axes are
declared once for the calculation (§ 6.3), so every stage can be
measured. Which one is worth measuring is a judgement — usually the cheapest
stage that still has the expensive stage's shape — and the page states that as
a hint rather than choosing.

**The order is shown because it is load-bearing.** `summarize bench` writes a
report you read; **you** then fill these rows, and `prep task` uses them.
Skipping the middle step is never silent: the rows are right there, filled
or blank, above the command that consumes them — and a blank launch row
reads as *prep will refuse this* rather than as nothing.

**The command lines are the terminal's own.** Each
tab's lines come from the server — `/api/task-setup/commands`, composed by
`jobset/commands.stage_lines`, the composer every printed command shares
([`execution/job-system.md`](?doc=execution/job-system.md) § 5.3, *what molbuilder
prints, you can type*): the calculation named from the projects root, what the
stage continues from and the machine as chosen, and a launch line per mode
the calculation's machine takes where this machine's `molbuilder.json` sets no
`launch.mode` — the queue's only where that machine names one. **A stage already prepared** — a benchmark's — shows the prep entry's
own sentence under its two buttons, neither enabled — the way back in it;
its lines are its launch, as `jobset status` prints them; a prep of it would be refused
([`execution/job-system.md`](?doc=execution/job-system.md) § 5.0).

**The directory names come from the producer.** A page that composed them
itself would be a second answer free to disagree with `prep` — the same rule § 6.2a states for
the grid. What § 7.1's list shows is what `prep` reports it would write.

**Bench and run may ask for different queues and time limits** (the run's:
§ 6.1a, § 6.2b; the benchmark's: § 6.2c).

**It works the same on a workstation and against a cluster.** The fit is
the target's, *which* machine is § 6's question, answered once above,
and the launch line is the terminal's: one, in this machine's `launch.mode`, or
one per mode the calculation's machine takes where it sets none.

### 11.1 What a Prep button shows — the command line's answer, whole

**Preview is the one prep entry, stopped before the save**
([`execution/job-system.md`](?doc=execution/job-system.md) § 5.0): the plan —
what the stage builds on, with the run's verdict and the files it carries; what
the job will be launched with, line for line as the plan holds it — the header
where a scheduler runs it (a group of several, its one header, once for the
group: its first launch sends that, not a member's own), else the run script's stated counts, each named as the cards name it (A13: a
run shows its end point, [`execution/architecture.md`](?doc=execution/architecture.md) § 5.2); every file it would write, folded under their count — all of it the
answer a Prep gives, through the same renderer, said as what it would do: what
the description's checks and each deck's own found, the run it would open
and what it would bring in, what each stage's first launch will take and from
which stage, and which config files answered (the first found
is the record that won, [`configuration.md`](?doc=configuration.md) § 2.2) —
or the refusal prep would give, in its words, with what it had found (below),
and Prep is not offered. Nothing is saved, written or
recorded. A new Preview retires the last one's answer, and Prep with it until
it answers. A stage already prepared says so before any click: the task's Prep
lists its group as prepared, never launched — its box there to tick, to
prepare it again whole — or launched, its box there too, for a change of its
job request (§ 11); and a benchmark's tab carries the prep entry's own sentence, the way back in it, with neither button enabled. Preview and Prep each hold the page busy fence while they run
(§ 7a): a Save, a stage tab or another folder cannot be taken under them. A
calculation already set to its machine is prepared with no machine named — its
own copy of the record answers, as the terminal's prep with no `--target`.
**Preview and Prep take a few seconds a click** — each runs prep afresh, with
the code on disk (§ 11.2) — and the cover over the page counts them:
*Previewing group 1… 3 s* *(the user, 2026-12-05: "display correct
waiting/counting sec so user knows to wait")*. **One prep of a calculation at
a time**, the page's and the terminal's alike: while a Prep writes, a second
Prep — a second click, a second tab — or a Preview is refused, saying a prep
is running; try again once it ends. **A lost connection is not a lost prep**:
a Prep that reached the server goes on there, and the page says so — reload it
in a moment to see what it wrote.
The task's **Prep** and **Prep bench here** reach the same entry
([`execution/job-system.md`](?doc=execution/job-system.md) § 5.0) **naming the preview's
plan**: when the plan it makes now differs — the folder, the machine's record or
a library file it takes, or molbuilder itself, changed between — it is refused,
saying to preview again; the door takes no Prep that names none
([`web/web-api.md`](?doc=web/web-api.md) § 5b.2;
[`execution/job-system.md`](?doc=execution/job-system.md) § 5.0, R-P14). **So the tab
draws the lines the terminal prints, as the server composed them once**
([`execution/job-system.md`](?doc=execution/job-system.md), *What prep answers*), what the
whole prep says once above its stages, and keeps no wording of its own for
them. Above them its one status line says what the button did; beside a
preview's, the header line for line and the files it would write:

* **the description's preflight notes**, each with its severity — an error
  refuses, in its own words, and nothing is written;
* **what the inputs said** — a bench's grid: enumerated, left out, kept;
* **the state saved first** — prep saves the folder's state once its checks
  have passed and before it writes, always
  ([`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 9): the state and
  its note, led by the time it was taken. Unsaved edits are not in the files
  prep reads, so Preview and Prep are disabled while the save bar says
  *edited*, saying *Save first* (§ 2.3, § 7a). A launched stage is prepared again for its
  job request, or refused, naming the way back, when its decks would compute
  something else ([`execution/job-request.md`](?doc=execution/job-request.md) § 5;
  [`execution/job-system.md`](?doc=execution/job-system.md) § 5.0);
* **the folders written**, **what each deck's checks said**, and **the
  run** — opened, and what was brought in: the stage's own files — or, on
  a run of points, each prepared point, by its words and its folder;
* **what each stage's first launch will take** — the stage before it's newest
  run, a transport stage's gather — copied at that launch, never at prep;
* **where it was placed, and the fit of what it sends** — the queue and
  where each value came from, then the job sent with its header in one line
  on a Prep's answer (a preview shows it line for line) and its fit on that queue's machines: a run's own, a run of points' one
  walk, each benchmark shelf, a group's one job once after its last member
  (the fit names the nodes and each limit it is over, and is never a veto —
  [`execution/scheduler.md`](?doc=execution/scheduler.md) R4, R6) — the lines
  the terminal prints;
* **what a transport calculation that reuses a finished one copies, and what
  it runs** — its manifest, before Prep is pressed: each group copied in, its
  runs and their size, or prepared here and the differences of the new
  request that decided it ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 7, *The manifest*);
* **what each stage needs of memory** — at most, or about, so much at the
  ranks it is prepared with, and the run that held it, or that nothing has
  measured it; a group's beside its fit
  ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.1a);
* **the resources** the stage will launch with;
* **nothing to write** — a group already prepared as this prep would
  prepare it now: the group named, no state saved, no file written, and its
  next step; one that differs is prepared again whole, its answer naming
  each file that differs;
* **what comes next** — on the page, the card's own list of each group's
  next step (§ 11), read again after the Prep; at the terminal, the line
  that launches what it prepared, as the terminal's prep ends with it: the launch with nothing
  named (`launch task`), which sends the group that can go, typed at the
  terminal — or, every group it prepared copied in from a finished
  calculation, the ladder's own next step, as `status` says it
  ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 6).

**A refusal shows what it had found** — the preflight's notes and what the
inputs said — beside its own sentence. A refused prep
wrote nothing ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.0, agreement 3).

**The bench is offered on every stage `prep bench` takes.** Its grid is stated
in *What to measure*, and a Prep with none stated is refused by the door, naming
what to state, as the command line's is
([`execution/generator.md`](?doc=execution/generator.md) § 4.3a); a one-point declaration
is that one cell. A description `prep bench` refuses outright — a
transport calculation, an engine the bench lane does not speak — has no
Measure step: the folder answer carries the entry's own reason
(`bench_refusal`, [`execution/job-system.md`](?doc=execution/job-system.md) § 5.0) — a
hand-over's too, from the engine and kind it carries — and the page asks it
rather than keeping a list of its own.

### 11.2 For developers — Preview and Prep in a process of their own

**Why a process.** A server keeps the modules it loaded when it started; after
a code change it prepared with those beside the new files on disk (the user,
2026-12-05: a vibration prep answered *"No module named
'siesta_epsimg_reader'"*). So the route runs the entry — `prep.prep_task`, the
terminal's own — in a fresh Python, and the preview and the Prep run the same
code as each other and as the files on disk.

**The one way a page runs an entry apart.** The Jobs tab's plan and Send run
the launch's entry (`submit.plan_launch` → `submit.send_launch`) the same
way, through this module, for the same reason *(the person, 2026-12-28:
"separate process like prep")* — never a second runner beside it: the
request names its verb, `prep` or `launch`, and the child asks that verb's
entry ([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0, *From
the Jobs tab*). What follows is said of prep; a launch's request, answer and
refusals are its entry's, carried the same way, and the lock below is
prep's alone.

**Server side** — `jobset/entry_process.py`, a surface beside `jobset/_cli`
([`execution/architecture.md`](?doc=execution/architecture.md) § 2.1, floor 7):

| step | where | what |
|---|---|---|
| the request | `run_entry_apart(request)`, in the server | `{verb: "prep", dest, kind, groups, stage, target, preview, plan_id}`, JSON on the child's stdin. The child is `sys.executable -m molbuilder.jobset.entry_process`: the server's Python and environment, with the server's own code folder first on its `PYTHONPATH` (`molbuilder.source_first`, the notebook's rule too) — the tree the server runs, never another copy an environment's path names |
| the entry | `answer(request)`, in the child | the entry the request's `verb` names — here, opening the calculation and asking `prep_task` — run as the acting verb the request names (`persist.acting`, [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b), collecting the notes of what it read; whatever the entry prints goes to stderr, so stdout carries the answer alone |
| the answer | the child's stdout | one JSON object: `wire` (`PrepSaid.to_wire`), or `refused` with `findings` and `notes`, or `stopped` (a write that failed), or `file_refused` (a file it cannot read) — and beside each, `read_notes`, the notes of what it read |
| read back | `run_entry_apart` | each of `read_notes` said again in the server (`persist.said`), so the answer carries it in `X-Molbuilder-Said`; the wire returned; `refused` raised as `EntryRefusedApart` with status 400 and the findings and notes, `stopped` as `EntryRefusedApart` with 500, `file_refused` as `persist.FileRefused` for the edge's one 400; a child that ends without an answer raises `EntryProcessFailed`, a 500 with the last line it wrote |

The answer's words are written and read in that one module; the route
(`web/blueprints/build.py`, `api_task_setup_prep`) sees the wire and the
raised refusals only. **The cost** is the child's imports and the conda
environment listing (`diagnostics.get_capabilities`) the server paid once at
its start — measured 3–5 s a click on 2026-12-05 — kept inside the request by
the user's choice ([`web/web-api.md`](?doc=web/web-api.md) § 1a).

**The lock** — `prep._one_prep_at_a_time`, taken by `prep_task`, so the page's
child and the terminal's `jobset prep` alike:

- **one file per calculation**, `config_dir.prep_lock(calculation)`:
  `<state dir>/locks/prep-<hash>.lock`, the hash of the calculation's resolved
  path, so both doors name one file
  ([`configuration.md`](?doc=configuration.md) § 2.1d);
- **in the state folder, never the session's runtime folder**:
  `$XDG_RUNTIME_DIR` is removed at the account's last logout while a detached
  server keeps serving, and a lock there refused every prep from then on
  (measured 2026-12-05, lingering off);
- **`fcntl.flock` on the open file**: a Prep takes it alone (`LOCK_EX`),
  Previews share it (`LOCK_SH`), and neither waits (`LOCK_NB`). The operating
  system releases it when the process ends, however it ends, so a prep killed
  mid-way never leaves it held; the file left behind holds nothing;
- **refused** with `PrepError` — *"H2: a prep or a preview of this
  calculation is running -- wait for it to finish, then try again."* (*"a
  prep"*, for a Preview) — and a Prep's refusal writes its line in the ledger,
  as every refusal does ([`execution/job-system.md`](?doc=execution/job-system.md)
  § 5.0, R-P24: one prep of a calculation at a time); a Preview's records
  nothing.

**Page side** — `task-setup/viewer.js`:

- **The count is on the busy cover**, the one thing a person can read while
  it is up ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 10): the
  cover's own count, `pageBusy.counted`, rewrites its words each second —
  *Previewing group 1… 3 s* — and stops when the answer comes. It is worked
  out from the clock, so a tab left in the background shows the true time
  when it comes back.
- **A lost connection** — a Prep whose answer never arrived (`ask`'s status 0,
  not cancelled) — is said in words true whether or not the server got it:
  *"The connection to the server was lost — a Prep that reached it goes on
  there. Reload the page in a moment to see what it wrote."* A reload reads
  the folder again (§ 11); a Preview does not.
