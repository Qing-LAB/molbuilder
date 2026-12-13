# Review record — 2.108.0, every file read by key, its version a note; the versions frozen (plan § 1)

**Role:** record · **Domain:** execution · **Date:** 2026-12-12

What the release is: [`process/changelog.md`](?doc=process/changelog.md), its 2.108.0 row. The contract:
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b (*The words*, *The three answers*, the
table of changed keys, *Declare, never handcraft*), § 6.1, § 3.6;
[`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 2–4;
[`model/structure.md`](?doc=model/structure.md) § 2.2; [`model/datafiles.md`](?doc=model/datafiles.md) § 3a,
§ 9.0.7; [`engines/template.md`](?doc=engines/template.md) § 3; [`execution/job-request.md`](?doc=execution/job-request.md)
§ 8; [`engines/vibration.md`](?doc=engines/vibration.md) § 6.1; [`web/task-setup.md`](?doc=web/task-setup.md);
[`web/notifications.md`](?doc=web/notifications.md) § 2. The evidence: the version audit,
[`audits/2026-12-11-version-audit/`](?doc=archive/audits/2026-12-11-version-audit/README.md).

The user's decisions in this release, in order:
- 2026-12-11: *"all old calculation has nothing wrong and yet i can't open neither can i parse"*; *"we judge at
  key/value/api level instead of version number level for all access"*; *"make it strict that we don't change
  version unless the change is critical and incompatible with calculation or parser"* — the contract, § 6.1b.
- 2026-12-12: *"if name of parameters are different, incompatible, or missing for key run setup or scientific
  justification, then refusal is justified with reason"*; *"later expansion we will not handcraft things but stay
  with the same unified api, data file driven approach"* — the three answers, each declared in its file's family;
  the item history a data file.
- Round 1's decisions D4 (every note names its file, one note a file) and D5 (an older job's row kept, its launch
  refused) — D5 reversed in round 2 (below).
- Round 2: *"yes to all eight"* — a template's run settings before 2.28.0 said, not read, at any value; a plan an
  older molbuilder prepared read as 2.100.0's migration read it, prep keeping an older job's row, its launch refused;
  the probe's retired items said at any value (the push read as the probe at the thermal state's nodes, the user's
  2026-11-22 decision); a pair's `pbc` without axis kinds read one to one; the Export bar showing only notes the
  page has not shown; each file's floor where its own layout changed.
- *"if we need to refuse, we have to. the point of the work is not to avoid refuse at all, but to make sure it is a
  rationale and fact-based decision"*; *"i don't want conclusion just by keyword grepping. i want true code
  review/undrstanding of what's going on"* — every answer checked against what the earlier releases did, on files
  they wrote.
- *"why the fuck do you pick that up? who the fuck asked for this"* — round 2's D7 (the runs named by their try
  before 2.60.0) was outside the release: dropped, its contract sentence removed.
- The readers of the fixes: *"yes to all four"* — the vibration result's floor at version 9, the Raman view's at 5
  with its true reason, the transport record's at 19, SIESTA's Raman selector of 2.42–2.44 read as 2.100.0 read it.
- The audit of the unified reading (the user: every versioned file read, written and parsed through the one API,
  runs and tasks extracting through it, layers kept; handcrafted code, copies, residue, conflicts, gaps): *"yes to
  all, go ahead"*.
- The readers of the audit's fixes: *"yes to all, a for D1"* — a misspelt template item said and not read when
  reading, refused at acting, the file named.
- *"we should not have changed new code behavior/default/values just because we tried to accommodate old ones"* —
  every kind of new calculation made by 2.107.0 and by this release, compared (below).

**The lessons.** A test row that builds an older file by editing today's proves nothing: rows are built as each
release wrote them — its own writer, or a file it wrote (`tests/data/older/`). And a reader's answer for an older key
is checked against what the earlier releases themselves did with it (`jobset migrate`, the 2.100.0 readers), never
against the version steps alone: round 1's fixes refused what 2.100.0 read exactly, and round 2 undid three of them.
And an older file's answer lives where the older file is read: it never changes what a new calculation gets —
checked by making every kind of new calculation with the last release and with the change, and comparing every
file and word.

---

## Round 1 — ten readers (correctness and one-home for parts A framework, B the calculation's records, C the structure pair, D result and data files; notes-tests; pages)

About 100 findings, one row per owner.

| # | finding (owner) | verdict |
|---|---|---|
| 1 | a file stating no writer dated wrongly: the template's 2.1.0 zero-broadening row never fired, the overrides' row missing (`persist`, `template`, `task`) | fixed — `Family.written_by_since`, `dated_by`; the row in template and description |
| 2 | Save multiplied an older SIESTA override by 13.6 each time (`task`) | fixed — `task.json`, `job-request.json` state `written_by`; the row dated by the description's writer, else its template's |
| 3 | the description's migrate translations undeclared — absent `calculation`, absent voltages, `bias.treatment`, `enabled: false`, task@1 card `restart`/`density_fit` (`task`) | fixed — rows of the description's family, a key's absence among them (`KeyChange.absent`) |
| 4 | template items retired or renamed undeclared (`template`) | fixed — the item history (`data/item_history.toml`), `persist.Retired` with `runs` |
| 5 | a pre-2.27.0 template's run settings refused at reading (`template_file`) | fixed, then reworked in round 2 (D1) |
| 6 | plans before 2.42.0 never open; retired plan keys refused (`jobset.model`) | fixed, then reworked in round 2 (D2a) |
| 7 | a partial prep wrote an older job's unknown keys as null (`jobset.prep`) | fixed (D5), then reversed in round 2 (D2b) |
| 8 | a pair with no atom map read without its order record (`workingcopy_structure`) | fixed — the order record, else user index (F4); declared in the audit (A8) |
| 9 | the pair's keys and retired keys spelled in three places | fixed — `carried_keys()`, `FAMILY.retired` |
| 10 | the pair's `vacuum` before v5 read as the gap on each side | fixed — refused at acting, said reading; narrowed in round 2 |
| 11 | `by_key` dropped a row's own words for KEPT/LEFT_OUT | fixed |
| 12 | the pair's pin and map said twice | left as is; the map's second note went with fix 8, the pin's in the audit (A8) |
| 13 | a calculation missing its job request or template crashed export, summarize, the Measure card, the transport route (`calculation`) | fixed — `Calculation.held` |
| 14 | the machine record's `domains` hand-coded, refusing the probe too (`scheduler.record`) | fixed — `added`, `acting_way` for prep and launch |
| 15 | notes name no file; a second calculation's notes unshown (D4) | fixed — `persist.file_label` |
| 16 | the notification bar without a height | fixed — the bar scrolls (`--notifications-max-h`) |
| 17 | added keys said one note each (D4) | fixed — one note a file |
| 18 | the chart's Export menu held version notes; a refused export lost its notes | fixed |
| 19 | `_saidOf`'s non-JSON fallback for no sender | fixed |
| 20 | a template that does not read said twice on Task setup | left as is — two surfaces, one sentence each |
| 21 | `written_later` beside `Written.later` | fixed — `Family.later` |
| 22 | each family's version stated twice | fixed — `Family.of(SCHEMA, …)` |
| 23 | `"written_by"`, `"frozen_atoms"` literals | fixed |
| 24 | `refuse_unknown_keys` raised a plain refusal acting | fixed — `ActingRefused` |
| 25 | materialize copied launch's way on | fixed — `PREPARE_AGAIN` |
| 26 | `_template_version` read the template raw | fixed — `template.written_of` |
| 27 | the prep-plan route acting as `prep`, unnamed | fixed — named in § 6.1b |
| 28 | § 6.1b contradicting itself; floors; former names; signatures | fixed — the contract rewritten (*The words*, *The three answers*, *Declare, never handcraft*) |
| 29 | ≈40 document lines in 25 chapters stating the one-version reading, migrate, the 422 | fixed — the documents sweep |
| 30 | ≈30 stale code notes | fixed |
| 31 | the project profile's "no work goes into reading older files" | fixed |
| 32 | test rows on shapes no release wrote | fixed — rebuilt; again in round 2 with each release's own writer |
| 33 | the 2.91 row checks the step, not the worked-out verdict | later — plan |
| 34 | a later molbuilder's hand-over or prepared-with read by Save or prep | not a defect — machines move together (changelog) |
| 35 | `runfiles`' `.pre-<rule>` row | left as is — those files lie on disks |
| 36 | launch's notes after its question; a header's size behind a proxy | left as is |
| 37 | `atom_index` reading a result's map without a version note | left as is; the audit made it ask the result's reader (A4) |
| 38 | part D: the digest and the probe crashing, the data door without rows, rows said on nothing, the Raman step and the sets read twice, the steps' former name, the transport path, added keys (D1–D13) | fixed |

## Round 2 — ten new readers, the same parts

Most findings came from round 1's fixes and two of its documents; the tests had built older files by editing
today's.

| # | finding | verdict |
|---|---|---|
| 1 | a template's `item.*.run_card` (2.5–2.27) undeclared, refused as unknown | fixed — said, not read |
| 2 | a template item's notes say "template", not the file | fixed |
| 3 | prep refused a v4 pair's `vacuum` `null` and `[0, 0, 0]`, the same under both rules | fixed — only a non-zero padding refused |
| 4 | an empty `frozen_atoms` of v3–v6 became a label, written back | fixed — skipped when empty, as v6 did |
| 5 | two refusals name a tab that does not exist | fixed — the Molbuilder tab's Cell page |
| 6 | a calculation-wide run card's `restart` and `density_fit` before 2.27.0 dropped | fixed — onto the stages; narrowed after the readers of the fixes (#4) |
| 7 | prep wrote a prepared-with record its reader refused (an older entry lacks `flags`) | fixed — the absence declared |
| 8 | a blank retired item counted as deciding the run | fixed — `Retired.decided`: a blank decides nothing |
| 9 | ≈35 small: literals, notes, dead branches, a module not importing beside a job, `transport.md` contradicting the code on `bias.treatment`, test rows rebuilt with each release's writer | fixed |
| D1 | a template's run settings before 2.28.0 refused at Save and prep | fixed (the user's yes) — declared retired, said at any value; one the person chose proposed on the calculation's run card |
| D2 | plans before 2.42.0 loop on prep; round 1's partial-prep refusal fires on every older calculation with a launched stage | fixed (yes) — the plan's absent keys read as 2.100.0's migration read them; prep keeps an older job's row, its launch refused naming prep |
| D3 | the probe's retired items refused where no probe ran | fixed (yes) — said at any value; SIESTA's selector by its value; a refused item's way names the template |
| D4 | a pair's `pbc` without axis kinds, 07-01 to 07-04 | fixed (yes) — read one to one, as 07-04 to 09-22 read it |
| D5 | the Export bar repeating read notes; Clear all scrolling away | fixed (yes) |
| D6 | floors refusing files whose keys never changed | fixed (yes) — each family's floor where its own layout changed; moved again after the readers of the fixes |
| D7 | runs named by their try before 2.60.0 | dropped — outside the release (the user) |
| D8 | the 2.82–2.84 frame set read by a key's absence; the deck block's retired keys | fixed — § 6.1b names the first; `_RETIRED_METADATA_KEYS` removed |
| — | after the fixes: the description's job request judged by its version (`task@1`); a run setting's note untrue for 2.27.x | fixed — judged by its keys (`job_request.before_its_own`); the words made true |

## The readers of the fixes — four new readers, one per part

| # | finding | verdict |
|---|---|---|
| 1 | the Export bar blank from the second export on (round 2's page fix) | fixed |
| 2 | status *ready to launch … group None* for a stage an older molbuilder prepared | fixed — said as prepared again (`ready.ITS_PREP_CLEARS`) |
| 3 | an older prepared-with record claims *changed since prepared* for optical values the stage never used | fixed — only the settings the stage holds compared |
| 4 | a 2.26.4 calculation card's `restart` put on stages that do not read it, Save refused | fixed — onto the stages that read it, said elsewhere |
| 5 | a transport data file before 2.47 states no writer, slips past the floor, a script crashes | fixed — `written_by_since`, refused cleanly |
| 6 | a note *it held {}* after the value had moved | fixed |
| 7 | test rows on files no release wrote (a rank count 2.26.4 refused, a SIESTA choice that did not exist, pair keys) | fixed — rebuilt as each release wrote them |
| 8 | two tests not catching what they claim (the Export bar's notes, a template note's file) | fixed |
| 9 | two documents and a comment naming the old catalogue reader; a note printing a server path | fixed |
| a | the vibration result's floor at 14 (14 narrowed one word) | fixed (yes) — floor 9; keys added in 10–13 said missing; an old `failed` read as written, said |
| b | the Raman view's floor at 5, its reason untrue | fixed (yes) — kept at 5, its true reason (`oldest_why`) |
| c | the transport record's floor at 18 missing version 19's moved rows | fixed (yes) — floor 19 |
| d | SIESTA's Raman selector `all` (2026-10-26/27) | fixed (yes) — read as 2.100.0 read it |

## The audit of the one reading API — five readers (the files and their families; runs and tasks through the doors; copies and residue; the pages' wire; tests)

| # | finding | verdict |
|---|---|---|
| A1 | a broken manager's repair wrote any version's machine record back as today's | fixed — only a current record written (`scheduler.record.written_current`) |
| A2 | a 2.0–2.6 calculation's chosen template run settings left out of the job request Task setup proposes | fixed — `job_request.before_its_own` carries them |
| A3 | the run record, notification record, points index and composition record never checked unknown keys | fixed — each declares its keys (`check_keys`) |
| A4 | `atom-index` read a vibration result itself | fixed — the result's reader (`atom_index_map_stated`) |
| A5 | Task setup offered `launch task --group None` for an older prep | fixed — the group's prep line |
| A6 | an unknown item in a template refused even reading | fixed — said reading, refused acting |
| A7 | notes not naming their file (`task.json`, the job request's path, the plan and prepared-with key checks, a result's unknown keys) | fixed |
| A8 | a pair's missing atom map worked out by hand; a pre-13 pair's two notes for one fact | fixed — declared rows, one note |
| A9 | wrong words: an old `restart`, the Raman view's refusal, a chapter's floor 14, § 3.6's block readers, comments | fixed |
| D1 | whole-file data readers hand back keys their note calls not read; an older transport file's removed variables unsaid | fixed (yes) — a transport file's frame-set rows before @14 declared, said, taken out (`ncdata.values_stated`: a variable holding only its fill held nothing); a later molbuilder's unknown variables: the note says they are handed back as written (the person's choice (a), `by_key(whole=)`) |
| D2 | blank retired keys said *it held null* | fixed (yes) — a key that held nothing taken out unsaid |
| D3 | the hand-over file's version guessed by its keys | fixed (yes) — declared |
| C | the template found two ways; its writer stamping its version by hand; a refusal no path reaches; stale comments | fixed |
| L1–L5 | `.runtime_info.json` with no schema; two version numbers nothing reads; the spectra page importing a parser class; test-only readers; nested machine-record keys dropped unsaid | later — plan |
| T | tests reading older files as their releases wrote them | added — the group line, `atom-index` on an older result, the transport data file before @14; the steps @1, optical @5 and vibration data @10–@14 files: untested (plan) |

## The readers of the audit's fixes — two new readers (the framework and the files beside a run; the calculation's records and Task setup)

| # | finding | verdict |
|---|---|---|
| 1 | a misspelt template item refused at prep says "template", not the file (the parsed template kept no name) | fixed — `Template.label` |
| 2 | the plan's and the prep record's refusals name the file twice, a resources refusal the job twice | fixed — `persist.named_once`, one home with `TemplateFile.read`'s; `check_keys(way=)`, the plan's way on kept |
| 3 | a blank `""` (a 2.42–2.44.1 SIESTA template's `es_explicit_indices`) said *it held ""* | fixed — `persist._blank` |
| 4 | 2.5.0's composition record's `centre_junction` called an unknown key | fixed — declared retired, its words the description's |
| 5 | `atom-index` on a result before 2.32.0 drops the engine index its run's deck states | fixed — the run answers where it can, else the result's map |
| 6 | Task setup's note says a 2.0–2.6 description held a job request | fixed |
| 7 | the 2.0–2.6 test row on a pair no release wrote | fixed — the pair 2.6.0's own `jobset init` wrote (`tests/data/older/calc_2_6_0/`) |
| 8 | words: the pair chapter's pin note and § 2; § 6.1b's pair rows; `job-system.md`'s `needs_prep`; two comments; `retry_of`'s date | fixed |
| — | a 2.72.3–2.80 transport file over a person's weighted frame set says `structure_rows` held `"[]"` | left as is — true, and an empty list is a value |
| — | a template re-saved in another encoding than UTF-8 | not a defect — no release wrote one |

## The final reader — the fixes after the readers of the audit's fixes

| # | finding | verdict |
|---|---|---|
| 1 | `atom-index` on a pre-2.32.0 result whose 2.31 deck states no atom count refused, where the result's own map answers | fixed — any refusal of the run falls back to the result's map |
| 2 | `retry_of`'s words read as a run being one start since 2.54.0 | fixed — retired at 2.54.0, a run one start since 2.60.0 |

## New calculations against 2.107.0 (the user, 2026-12-12: "we should not have changed new code behavior/default/values just because we tried to accommodate old ones")

Every new calculation the road makes — SIESTA and PySCF optimizations and vibrations, a transport calculation through
its four groups, Task setup's folder answer and two Saves, and the export of the two carried runs in both formats —
made by 2.107.0 and by this tree, each in its own sandbox, every file and every word compared. The same but for:
each record's `written_by` (intended: every record states its writer) and the hashes of the files that hold it (the
composition record's, Task setup's `read_as`); the bundled code's size. One regression, found and fixed: a fix after
round 3 had narrowed what a new prep record holds to its template's items — a change to every new record made to
answer an older one. The record holds every setting again, as 2.107.0's; the older record's answer moved to the
comparison, narrowed to the optical values whose default moved at 2.101.0 where the stage's kind holds no such item.
The catalogue: no default changed; no item the item history retires is live on the engine it is retired on.

## The closing reader — the comparison's fix and the final reader's, read whole

New calculations equal 2.107.0's again: every kind's catalogue and settings compared, the prepared-with record of a
new prep holding every setting, a 2.53.2 launch record read as its words say. Three words, all fixed:

| # | finding | verdict |
|---|---|---|
| 1 | the atom-index chapter's F3 said a result before 2.32.0 is below its floor and not read; § 6.1b reads it | fixed — F3 follows § 6.1b's row |
| 2 | `atom-index` on a result before 2.32.0 no run answers did not say why its engine index is not known (F1) | fixed — said, with the run's refusal |
| 3 | *a record written today holds today's default on both sides* — not so for an older stage a new prep carries | fixed — *for a calculation described today* |

The tests: the fast suite, 7919 passed; the browser suite, 992 passed, 7 skipped; the closing edits' targeted set,
122 passed.

## Tally

Round 1: 38 rows — 29 fixed, 5 left as is, 1 later, 1 not a defect, 3 reworked in round 2. Round 2: 18 rows —
16 fixed, 1 dropped, 1 after-fix pair fixed. The readers of the fixes: 13 — all fixed. The audit: 16 rows — 14
fixed, 1 later (five items), 1 tests added in part. The readers of the audit's fixes: 10 — 8 fixed, 1 left as is, 1 not
a defect. The final reader: 2 — fixed. The comparison of new calculations: 1 regression — fixed. The closing reader: 3 — fixed.
