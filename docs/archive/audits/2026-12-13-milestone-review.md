# Review record — the milestone review of 2.108.0, fixed in 2.108.1

**Lessons.** *Extra rounds of another kind do not replace a named step* — 2.108.0 closed without the full-text pair,
the discipline reader and the postprocess reader of *How a release closes* step 3, and said nothing of it; the user
asked (2026-12-13: "did you do milestone review? check consistency contract vs code, api unification and framework
design, no hand-crafted code duplicated/redundant code?"), and those eight readers found a description written that
day read as an older file. *A row dated "none" answers a file written today* — every older reading needs the release
since which no file holds its shape, else today's files meet it.

**Readers** (2026-12-13, each new, the brief `s-milestone/brief.md`): A1, A2 (the reading framework and the
calculation's records), B1, B2 (the structure pair, results and data files), C1, C2 (the doors), D (discipline,
repository-wide), E (`molbuilder.postprocess`). 66 findings, triaged against the chapters and the code; premises
checked: template@1, `method = "RKS"`, a partial notify block and plans before W57 come only from development states
before 2.0.0 (2026-10-11), which already wrote template@2 — not defects.

**The user's decision** (2026-12-13): "yes to all, a for D1".

## Behaviour — fixed

| # | finding (readers) | fix | test, failing on 2.108.0 at |
|---|---|---|---|
| 1 | the description's older readings undated: a description written today, edited in Task setup's editor (a second voltage with no switch, `bias` or `calculation` taken out, `enabled` or `execution` typed into a stage), read as an older file — the second voltage as a self-consistent sweep (A1-1, A2-1) | each row dated by the release since which no description holds that shape — `calculation`, the low-bias switch, a stage's on/off 2.1.0; voltages 2.16.3; the job request's keys and a run card's restart 2.27.0; `persist.Retired` gained `since`; `_require("calculation")` | `test_reading_by_key::test_a_description_written_today_is_never_read_as_an_older_one` (5 rows): *DID NOT RAISE* |
| 2 | a launched stage an older molbuilder prepared: the launch again offered a cold launch that offered itself again; `jobset prep` misspelt; the sentence in three places (C1-1, D-1, A2-4, C2-5) | refused once in launch's dispatch before any run opens, `Job.older_prep_words` + the prep line; `ready.readiness` asks it before *launched*; `runstatus` gives the prep as a launched group's step; `PREPARE_AGAIN` and naming through `identity.as_typed` | `test_a_file_that_does_not_read::test_a_launched_stage_an_older_molbuilder_prepared_waits_for_its_prep`: `'launched again warm' not in …`; the prep-way rows of `test_reading_by_key` and `test_a_file_that_does_not_read`: the typed command |
| 3 | a transport data file before @14: `/summary`'s frame rows handed back unsaid (B2-1) | declared retired as `/structure`'s; § 6.1b's sentence | `test_a_transport_data_file_before_14_…` (its 2.80.0 file now lays `/summary` as that writer did): `'/summary/q_amu12_ang is not read' in …` |
| 4 | a 2.0–2.9 composition record: a reuse told "composed from None" (B1-N1) | its row's words (`_CITED_BEFORE_2`) and the way on; `FAMILY` a module constant (B1-N7) | row *composition record: 2.9's, a reuse told what it cites*: the reuse's words |
| 5 | a SIESTA vibration's `relax` stage not said when read (D-4) | a row in `task.family()` derived from the kind table's `retired` | row *description: a SIESTA vibration's relax stage of 2.27-2.41*: `'stages: before molbuilder 2.42.0' in ''` |
| 6 | nine records read outside the one door (D-5, C2-7, A1-6, C1-5, D-11); the transport record's 2.81–2.86 order words unsaid (B1-N2); the sidecars' later keys said "not read" yet handed back (B2-2) | `persist.read_record` for calcdir, run.json, run-notified, job (its `sequence` absence a row), sequence-launch, run-points; `by_key` for report-cards, jupyter, warm-files and the hand-over (one reader); the order words retired; the sidecars read `whole` | row *run's folder record: a key it does not know*: `"calcdir.json: unknown key 'colour'" in ''`; the order words untested (a record needs a summarized transport run) |
| 7 | the Export bar's separator " · " where 2.107.0 said "; " (C2-8) | "; " again | untested |
| D1 | two calculations of one name: the page shows the second's note as already shown (C2-1, E-2) | `persist.file_label` from the projects tree down (`runfiles.PROJECTS_ROOT_NAME`) | `test_a_pages_notes_are_on_its_answer_and_shown_once`, `test_task_setup_tab::test_a_hand_over_its_readers_refuse_is_refused_as_it_opens`: the label |

## Framework and duplication — fixed
- One answer for unknown keys, `persist.unknown_said` (check_keys, RecordRefusals, the template's items; D-6).
- `by_key` returns what it read; `check_schema` one schema (D-8); its words without "schema mismatch:", `label: `
  (A2-5, B1-N5).
- The template's planted `__name__` → the name bound in its Ry rows (D-7, A1-5); template@1's rows and sentence gone (A1-3).
- `ncdata.state`'s writer key by its constant (B2-6); the Raman view read through `ncdata.read_file(…, whole=False)`,
  its share row a variable as the file would hold it (B1-N3, B2-7); `checked`'s rows said in § 3a.
- runpoints' keys one list (C2-6); build.py's template located once, transport.py's held once (C2-10);
  template_file's double check (A1-8); a mirrored payload's later version said once (B2-2).
- atom-index through `read_vibration_result`, its fallback words on the map's own (B1-N4, B2-10) — row *vibration
  data: 2.70.0's, below the floor, refused by atom-index*; the 2.31.0 row's words.
- The result's optical and charges notes name the file; its reader names it once and lets an acting refusal through
  (B2-4, B1-N10a). The 2.82–2.84 frame-set note through `persist.said` (B2-8). The parsed description and plan state
  no writer (A1-7). The test helpers in `tests/support/road.py` (D-11); the v16 pair states no writer (D-2).

## Words — fixed
web-api's Save and folder rows (C1-2, C2-2); the sweep's floor ×4, results.md's "beside it" (C1-3, C2-3); the
hand-over's comments and web-api:594 (C1-4, C2-10, D-10); architecture.md § 4 and its rows, execution/architecture.md
floor 1 and A16 (D-3, C1-5); testing.md's two forms (D-2); § 6.1b: another layout not read (A2-2), the signatures
(A2-6, D-10), the library doors that act (C2-4), the digest (D-9); parse.md § 5e (B1-N8, B2-5); the 2.108.0 row's 400
(C1-6, C2-9); vibration.md's unknown keys and quoted words (B2-3), the thermal block derived (B1-N6, B2-9), an older
export's derived values (E-1); reading-results' warnings (E-4); stale comments (A1-8, A2-3, B1-N9, B2-11); the
`frozen_atoms` note (E-3); the warm file's note names the plan and job (A1-8).

## Not a defect / left as is
A1-2, A1-3 (the finding), A1-4: no release wrote the shape. C2-4: acting kept on the library doors too (scripts and
tests call them) — the contract says so now. B1-N10b: a later molbuilder's nested key (machines move together). A1-8's
pattern note (one note a key, D4). Changed from the triage: the transport record and the sweep are handed back whole,
so their later keys are said "handed back as written" — a key check saying "not read" of keys the payload holds would
contradict it; none added.

## Checked
The whole fast suite, first: 7910 passed, 19 failed — each judged and fixed (a shadowed test helper; two rows' words
carrying their date; the hand-over test and the label; a 2.26.0 template dating the job-request-keys test); after the
fix readers' findings: 7938 passed; after the last reader's: the touched files and the bundle check, 652 passed. Every
new or changed test seen on v2.108.0: the behaviour tests fail at their rule's assertion; the 2.25 job file test at
its note (it guards this release's first draft); the named-once rows pass there but run.json's (guards). End to end:
the whole batch, 992 passed, 7 skipped. pyflakes clean.

## The readers of the fixes

Three new readers (2026-12-13; brief `s-2.108.1/brief.md`): F1 and F2 for correctness (the framework, records,
description and launch; the data files, results, pages and `postprocess`), F3 for chapters and tests and a sweep for
leftovers. On molbuilder's own road no answer changed but the intended ones (F2: the carried CO2 and methanol, a
Raman view, results v2.95.0's writer wrote, every `postprocess` read, both trees). Their findings, all fixed on the
user's go (2026-12-13: "yes, go ahead"):

| finding (reader) | fix |
|---|---|
| status sends a finished or running group an older molbuilder prepared to its prep, and prep offers it (F1-1) | readiness and prep's offer as 2.108.0 had them; status gives the prep line only where its step is a launch (a run that failed, one opened and not sent) |
| a job file 2.10–2.25 wrote no longer reads: its `sequence` absence dated by a release such a file cannot be dated before (F1-2, F3-1) | the row for any file lacking it — every file since 2.26.0 states it |
| six record readers name the file twice in a refusal (F1-3, F3-3) | `persist.named_once` |
| words in the old label form — web-api.md, two vibration.md examples, `file_label`'s example, backend-architecture.md's `persist` row (F3-2, F3-4, F3-7, F2-4) | the tree form; the row as architecture.md's |
| `file_label` copies `find_projects_root`'s walk (F3-8, F2-2) | one walk, `runfiles.tree_above` |
| three readers' key lists hand copies of their writers' (F1-4) | one list each side uses (job, sequence from its fields, calcdir) |
| the retired-stage test twice (F1-4) | `kind_table.Retired.held_beside_others` |
| the result reader's "named once" a second copy (F2-1) | `persist.named_once` — its last words "… has a malformed field" now the label's |
| `/summary`'s five names retyped (F2-3) | one split list |
| four families built inside their readers (F3-8) | beside their schemas |
| the new helpers' older files at versions no release wrote (F3-5) | template @2 before 2.101.0; a description before 2.27.0 @1, its job request in it |
| the launched-older-prep test made by a hand edit (F3-6) | made on the road (`_plan_before_2_101`, then `prep --group 2`) |
| changed behaviour with no test (F3) | a 2.25 job file; each record refusal named once; a later sweep record handed back whole; the 2.82–2.84 frame set's note |

Left as is: the parser's record helper beside `persist.read_record` — its two refusals keep their own words (F3-8);
parse.md's comment corrected. Untested still: the transport record's retired order words (no carried transport
record to build one on), the Export bar's "; ".

## The reader of the last fixes

One new reader (L, 2026-12-13; brief `s-2.108.1/brief-last.md`) read every function the fixes above touched, ran
every state of a group an older molbuilder prepared on both trees, and found no regression; five findings, fixed on
the user's go ("yes, go ahead"):

| finding | fix |
|---|---|
| job-system.md *The next step*: the failed and pending rows do not say an older molbuilder's job gives its prep | said in both rows, and in the never-launched waiting row |
| the warm-file list's TOML error lost "does not read" | *`<file>`: not valid TOML -- …*, as the other TOML readers say it; its family's refusals by `named_once` |
| `calcdirs.unread` named one file two ways | both by its label |
| `runfiles.tree_above` inside the fixed names' block | below it |
| two comments on where status says the older-prep refusal | corrected |

## Tally
The milestone review: 66 findings in (A1 8, A2 6, B1 10, B2 11, C1 6, C2 10, D 11, E 4) = 64 fixed (A1-8 and B1-N10
in part: A1-8's pattern note and B1-N10b left as is) + 2 not a defect (A1-2, A1-4: no release wrote the shape). The
readers of the fixes: 16 in (F1 4, F2 4, F3 8) = 16 fixed (F3-8 in part: the parser's record helper left as is).
The reader of the last fixes: 5 in = 5 fixed.
