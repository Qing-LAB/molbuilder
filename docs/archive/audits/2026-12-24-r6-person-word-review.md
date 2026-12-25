# 2.116.2 review record — the person's word settled

Release 2.116.2 (2026-12-24). The person's word on the finish line's check
(`archive/audits/2026-12-24-person-word-check.md`, rows 5, 6, 10–16): "accept all" — nine small changes, each as the
check recommends. Two choices came at the contract review: the Molbuilder tab's timeline line and Retract's question in
the timeline's words, and the "By atom number" filter sending the numbers as typed. After round 1, on the person's
report that an uploaded `.xyz` lost its sidecar: "leave the upload just as file uploader and let parser/checker by
itself in the corresponding sections"; and `bootstrap` says what the machine has to provide once, in its closing doctor
report. After round 2, in place of a clearer refusal for a sidecar left beside a replaced file: "the only thing upload
need to guard is that we don't do overwrite - we ask the user to explicitly delete and the upload the file". Sol's
field tier found one defect that predates the release, fixed here. The design went through a contract review (two
readers) and a test design before its code; the code through the rounds below.

## The change

1. **A failed env check names what the machine has to provide** (`ops/env-framework.md` § 6, § 4.4): one printer,
   `envs._cli._machine_has_to_provide` — a source build's `install --dry-run`, `doctor`'s failed check above its
   `next:`, `bootstrap` once, in its closing doctor report; the notebook env's list, its first two entries merged; why
   every job env carries ASE said once (`ops/installation.md` § 3), the recipes' comments pointing there.
2. **Task setup's group** *Restart files copied between runs* (`web/task-setup.md` § 7.2).
3. **The bond-check sentence counts** (`engines/vibration-frames.md` § 4.1, § 3.3; `science/vibrational-averaging.md`
   § 2b.6): `BondStretches.said` ends *in n of N frames|nodes|snapshots*, a snapshot set counted over its snapshots,
   its reference left out; every worked example and the shipped notebook refreshed from the code's output.
4. **The catalogue's `required` key deleted** (`engines/template.md` § 5; `web/form-schema.md` § 1.1) and retired
   (`execution/job-contracts.md` *Said, not read*; `template.family()`): an older template's key said, not read.
5. **A failed selection filter says why** (`web/molview.md` § 6.9): `resolveFilter` throws, `applyFilter` keeps the
   selection and records `{refused}` as the filter's verdict, the panel's line says it. The "By atom number" row sends
   the rule as typed (`web/molview.md` § 9.5, § 11.5; `model/overview.md` § 2): `{by_index_range, expression, first:
   1}`, `selection.ByIndexRange.first`, `parse_index_list` reading every digit form as one (NFKC).
6. **The timeline's words, never *Unsaved*** (`web/molview.md` § 11.2, § 9.3, § 11.2a; `web/tabs.md` § 2;
   `web/notifications.md` § 3; `web/ui-contract.md` § 11): the badge *Not on the timeline yet*; the Molbuilder tab's
   line and Retract's question, the point named one answer (`history.targetOf`, `retract_to`); the one confirm's shape
   at `ui-contract.md` § 11, each question in its caller's words; the load door's unused confirm removed.
7. **Pasted XYZ read past its leading blank lines** (`model/structure.md` § 2.3): `structure.xyz_document`, the one
   place, asked by `from_xyz`, `lone_xyz_said` and `format_of_text`.
8. **The bibliography's TeX marks typeset** (`engines/template.md` § 5, `refs`): `references._clean`, read by the
   form's help and the References index.
9. **The upload a file uploader** (`model/structure.md` § 2.4; `web/projects.md` § 3, § 4.1, § 5; `web/web-api.md`
   § 1): several files at once, each placed as it came under its own name, the upload reading none; never over a file
   there — `409 {error}`, the person deletes first, a structure's delete taking its sidecar; `exists_answer` the
   write's and the structure save's; `_structure_from_text` and `_write_structure` moved into `build.py`.
10. **SLURM's one-job query asks in every state** (`execution/scheduler.md` § 6a; the rule `execution/job-system.md`
    § 6.0a): `--states=all` on the kind's `listed` and `standing` (`scheduler/kinds.toml`).

No file format or file version changes: a template's `required` is a retired key, said; a selection rule gains
`first` (default 0); the upload answers `{ok, path, size, mtime}` for every file, and `409 {error}` for a name there.

## Contract review, before code

Two readers of the nine designs: discipline (kd) and correctness (kc). The test designer (td) read after them and
listed four new tests and two table rows, written as listed, each seen failing on 2.116.1 at its rule's assertion.

**Lesson.** A key that older releases copied into every template is retired, not deleted: deleted, prep refuses each
calculation those releases described.

| # | finding (readers) | verdict |
|---|---|---|
| 1 | deleting `required` makes prep refuse a SIESTA template written by 2.0.0–2.69.7, which holds it (kd1, kc1) | fixed — `item.*.required` retired in `template.family()`, listed in *Said, not read*; a `test_reading_by_key` row |
| 2 | § 6.9's blockquote still says the filter answers `null` on failure, a gap of its own (kd2, kc3) | fixed — gone; § 6.9 covers the filter's refusal |
| 3 | § 6.9 "never kept anywhere", though the filter's reason is kept as its verdict (kd9, kc3) | fixed — "the filter's verdict, kept as *No atoms matched* is and for as long" |
| 4 | the failed-write bar says "marked unsaved"; § 11.2's prose names the flag *unsaved* (kd3, kc5) | fixed — the bar names the badge's words; § 11.2 in the timeline's words |
| 5 | the Molbuilder tab's line (*● unsaved*) and Retract's default question (*Unsaved modifications*) read the badge's flag as unsaved (kd3, kc5) | accepted — the person's choice: *● not on the timeline — Retract → #n*, Retract asks in its own words; visible, for the changelog |
| 6 | `required` still in `execution/architecture.md`'s kind check, cited by `pseudopotentials.md`, named in a `_shared.py` comment (kd4, kc7) | fixed — dropped from all three |
| 7 | the count over 513 frames (frame 0 included), where the person accepted *in 4 of 512 snapshots* (kd5) | fixed — a snapshot set counted over its snapshots, its reference left out (`BondStretches.snapshots`) |
| 8 | § 3.3, the rule's named home, unchanged; the science chapter's diagram shows the old sentence (kd6, kc6) | fixed — § 3.3's clause; the diagram says "in how many of them" |
| 9 | worked examples outside the refresh list, two tests on the old ending, *in 1 of 1 frames* (kc6, td) | fixed — every example refreshed from the code (vibration.md, science, spectra.md, the CLI note, the notebook); both endings; singular for one |
| 10 | the cleaned titles reach the References index too; `_clean` travels beside jobs (kd7, kc10) | fixed — the `refs` row names the References index; `_clean` uses the standard library alone |
| 11 | the how-to under the renamed head still says "carries between runs" (kd8, kc9) | fixed — "copies between runs", `viewer.js` and § 7.2 |
| 12 | § 6 says `install` prints the block before it starts; only a source build's dry run does (kd10, kc4) | fixed — "the block a source build's `install --dry-run` prints" |
| 13 | bootstrap's block stated in both § 4.4 and § 6; § 4.4's parenthesis reads as the closing line (kd10, kc4) | fixed — § 4.4 holds it, § 6 points there (with code round 1's row 18) |
| 14 | the badge's words copied in `tabs.md`, molview § 11.6 and `vibrationview.md` (kd11) | fixed — each says "the timeline badge (§ 11.2)" |
| 15 | the recipes' ASE comments give no true reason; PySCF's says "a vibration's finish" (kd11, kc8) | fixed — the reason said once, `installation.md` § 3 (code round 1's row 17), the three comments pointing there |
| 16 | the `Recipe` docstring "that the doctor surfaces" (kd11) | fixed — points at the one printer (§ 6) |
| 17 | once the paste loads, `lone_xyz_said` would quote «3» as its comment line (kc2) | fixed — `structure.xyz_document`, one place, asked by `from_xyz` and `lone_xyz_said` |
| 18 | `runtime.md` § 3's fixed discard copy not in the diff, though Retract's question carries a number (td) | fixed — the fixed copy retired; the one confirm's shape a contract (`ui-contract.md` § 11), its test asking the shape |
| 19 | a refused typed range would quote 0-based numbers the person never typed (td) | accepted — the person's choice: sent as typed, `first: 1`, read by the server's one reader; visible, for the changelog |

Tally: 19 in = 17 fixed + 2 accepted + 0 later + 0 left as is + 0 not a defect.

## Code review, round 1

Eight readers: correctness A/B/C, one-home A/B/C, pages, notes-and-tests.

**Lesson.** A changed contract re-judges its tests as a whole before the code: two page tests of the browser's shift,
which the change deleted, were missed and turned the suite red.

| # | finding (readers) | verdict |
|---|---|---|
| 1 | two page tests call the deleted `shiftExpression` or expect the 0-based rule: the suite red (cB1, cC1, ohB1, ohC1, pages1, nt1) | fixed — both deleted with their header rows; the outcome pinned by `test_the_rule_vocabulary_is_the_servers` ("1-4, 6" through the server) |
| 2 | `test_atom_selection`'s page rows send no `first`; a docstring says the JS shifts (cB1, ohB1, nt2) | fixed — the rows send `first: 1`; the sentence gone |
| 3 | `overview.md` § 2's UI-input row names `shiftExpression`; CARRIED and "Python never converts" untouched (cB2, cC3, ohB2, ohC3, pages5, nt3) | fixed — the row names `fromDisplay` and the typed range sent as typed; the other rows after rounds 2 and 3 (round 2's row 12, round 3's row 1) |
| 4 | `selection.py`'s `_RANGE_TOKEN_RE` note gives the deleted shift as its reason (cB3, cC3, ohB3, ohC3, nt3) | fixed — ASCII digits after `parse_index_list`'s NFKC |
| 5 | `parse_index_list`'s docstring "0 for atoms" (nt3) | fixed — 0 an atom's index, 1 a number a person types (the filter panel, a mode) |
| 6 | PySCF's explicit mode list now reads full-width digits it refused at prep (cB4, ohB, ohC) | accepted — visible, for the changelog |
| 7 | the `refs` row writes ``` `` ''' ```, three apostrophes (cA1, ohA4, nt6) | fixed — two |
| 8 | a template written by 2.0.0–2.69.7 now says one more note when read (cA2, ohA5) | accepted — visible, for the changelog |
| 9 | GPU SIESTA's dry run no longer breaks *kernel-module-coupled* at a hyphen (cA3, ohA1) | accepted — visible (line breaks only), for the changelog |
| 10 | molview § 13.3's row still says the shift happens at one point; no row for the filter refusal (cC1, pages1, ohC1, nt3) | fixed — the row as § 9.5 says; a § 6.9 row added |
| 11 | Retract's hover title says "with unsaved edits" (cC2, pages2, ohC2) | fixed — "with edits not on the timeline, discard them and return to the point they followed"; the template's note too |
| 12 | `_atom.js` lists the stores among its callers, though `stores.js` no longer imports it (cC3, pages5, ohC3, nt3) | not a defect — after row 26 `stores.js` imports `toDisplay` again |
| 13 | molview § 11.5 owns "the number a user reads", then says "the same two functions" (cC3, ohC3, nt3) | fixed — § 11.5 names `toDisplay` and `fromDisplay`; the server translates only a list sent with its numbering stated |
| 14 | "unsaved badge", "unsaved work" across `molview.md`, code notes and test messages (cC4, pages5, ohC2, nt4) | fixed — "the timeline badge", "work not on the timeline"; `history.js`, `model.js`, `style.css`, `parser.js`; one test renamed |
| 15 | `projects.md` § 3 "if the model already has unsaved edits" (ohC2) | fixed — the load door asks nothing (`ui-contract.md` § 11) |
| 16 | `tabs.md`'s "discard-unsaved check"; the load door's `confirmDiscard`, which no caller passes (pages5, ohC4) | fixed — the option deleted (`parser.js`); `tabs.md`, `projects.md`, `structure.md`: a read-only tab loads without asking |
| 17 | why job envs carry ASE written twice in `recipes.py`, in no chapter (ohA2) | fixed — said once, `installation.md` § 3, the recipes pointing there |
| 18 | bootstrap prints *This machine has to provide* twice in one run (ohA3) | fixed — the person's decision: once, in the closing doctor report; the print at the step removed |
| 19 | the plan names `form-schema.md` as the bibliography rule's home (ohA6) | fixed — `engines/template.md` § 5, `refs` |
| 20 | the notebook env's list opens *Nothing beyond what `serve` already has* under *This machine has to provide* (ohA7) | fixed — merged into the port entry (visible, below) |
| 21 | `test_envs_install`'s docstring: the block's "one place" is the dry run (ohA8, nt6) | fixed |
| 22 | `references.py`'s abbreviated names (ohA) | fixed — `_SUBSCRIPT_DIGITS`, `_SUPERSCRIPT_DIGITS`, `_typeset_math` |
| 23 | `format_of_text` keeps its own first-non-blank loop beside `xyz_document`, the split behind the bug (ohB4) | fixed — it asks `xyz_document`; the same answers on every case |
| 24 | after a refused point, Retract's question names a point Retract steps past (pages3) | fixed — one answer, `history.targetOf` / `retract_to`, read by the line, the button and the question; `test_a_point_the_server_refuses_is_warned_and_retract_steps_past_it` (fails on 2.116.1: names None, goes to 0) |
| 25 | the failed-write bar names a badge on tabs that have none (pages4) | left as is — decided; the bar's sentence as approved (item 6) |
| 26 | `stores.js` writes `first: 1` itself, beside the numbering's one home (ohC3) | fixed — `first: toDisplay(0)` |
| 27 | `structure-annotations.md` § 6's L1 row lists the deleted functions (ohC3) | fixed — `toDisplay` / `fromDisplay`; the typed range's start through `toDisplay` |
| 28 | the confirm's shape stated in `runtime.md` § 3 beside its owner; "the discard modal" (ohC4) | fixed — the rule at `ui-contract.md` § 11 *One confirm*; `runtime.md` keeps its table row |
| 29 | every costly answer carries `data-action="discard"` (ohC5) | left as is — decided; an internal name, the e2e tests pick the button by it |
| 30 | `warning-modal.js`'s empty-title default, no-body branch and *Continue*, and `confirmDestructive`'s *Confirm*/*Proceed*, reached by no caller (ohC5) | fixed — one set kept, the one confirm's own (`warning-modal.js`: Cancel, Continue); `confirmDestructive` passes its caller's words through, every caller naming title, body and answer |
| 31 | Retract's yes now reads *Retract* (was *Discard and continue*), unlisted (ohC5) | accepted — visible, named in `tabs.md` § 2; for the changelog |
| 32 | molview quotes the failed-write sentence, a copy of `notifications.md` § 3 (ohC5) | fixed — a pointer |
| 33 | `modify/viewer.js` reads `state_index` twice for the line's and the question's #n (ohC5) | fixed — both read `retract_to` (row 24); one sentence after round 2 (its row 15) |
| 34 | the modal test's header names the retired fixed copy; its row claims Retract's words "as the Molbuilder tab asks it", passing them itself (nt5) | fixed — the header, and the docstring: "here a question worded as Retract's" |
| 35 | bootstrap's print at the step has no test (nt) | not a defect — that print removed (row 18); the closing doctor's block is the tested one |
| 36 | full-width digits, moved to the server, have no test (nt) | fixed — after round 2 (its row 32) |
| 37 | no cheap test drives Retract's line and question in `modify/viewer.js` (nt) | not a defect — the point it names is pinned at the model (row 24's test) |
| 38 | *in 4 of 512 snapshots* in § 3.3, § 4.1 and a docstring; the measured stiff set gives 1 of 512 (nt) | left as is — decided; the person's wording, an example |

Tally: 38 in = 28 fixed + 4 accepted + 0 later + 3 left as is + 3 not a defect.

## Code review, round 2

Ten new readers: correctness A–D, one-home A–D, pages, notes-and-tests, on round 1's fixes and the upload (item 9).
Correctness A and C found no defect. None found anything that breaks the workflow.

**Lesson.** A door that replaces a file leaves the files beside it behind: an upload over a saved `.xyz` kept the old
sidecar. The upload replaces nothing, so the person deletes first, and a structure's delete takes its sidecar.

| # | finding (readers) | verdict |
|---|---|---|
| 1 | a saved `.xyz` replaced by an uploaded one of another atom count keeps the old sidecar; the load refuses and points at a save that needs the load (cD2-1) | fixed — the person's decision: an upload never replaces a file, a name there refused, deleted first; `test_an_upload_never_replaces_a_file_there` (fails on 2.116.1 at the 409, no yes offered) |
| 2 | the `.pdb` preview sentence still offers "or upload it" (ohD2-1) | fixed — it ends at "…as a .xyz with its sidecar."; no "or upload" left in the three sentences |
| 3 | three headings and a docstring state the door rule absolutely: a structure file reaches disk only through it (ohD2-2) | fixed — "molbuilder writes a structure file only through the door" (`web-api.md`, `projects.md` § 4.1, `structure.md` § 2.4, `files.py`) |
| 4 | the stale-sidecar rule restated narrower in two chapters, quoting words the read does not say (ohD2-3, nt2-6) | fixed — pointers to `structure-molstruct.md` § 3, the quote dropped |
| 5 | the old upload's words left in `build.py`, `web-api.md`, `validation-findings.js`, the codec's notes, plan K26910-8, a test message (ohD2-4, cD2-2, cB2, ohB2-2, ohB2-3, nt2-1, nt2-3, nt2-4) | fixed — each in today's words: a pasted text, every save and load line, a `.pdb` loaded and saved, K26910-8 "when read" |
| 6 | the Upload button's tooltip in the template and in `mutation-bar.js` (ohD2-5) | fixed — the template's `title` dropped |
| 7 | `_shared.structure_from_text` and `write_structure` have one caller each (ohD2-6) | fixed — moved into `build.py` as `_structure_from_text`, `_write_structure`; citations repointed |
| 8 | `StructureCodec.named`'s list of askers incomplete (ohD2-7) | fixed — the list dropped |
| 9 | the picker's field `file` holds an array (ohD2-8) | fixed — `files` |
| 10 | `parser.js` still promises a confirm round 1 deleted (ohC2-1) | fixed — a viewer reached here is read-only, with no work to lose (`ui-contract.md` § 11) |
| 11 | molview § 11.5 names one translation, then "the same two functions" (ohC2-2) | fixed — both named |
| 12 | `overview.md` § 2 rows 74, 75, 102–104 and 130: selection rules from 0, Python never converts (cB2-1, ohB2-1, ohC2-3) | fixed — row 74 and CARRIED name the rule's `first` (row 130 back to "never converts" in round 3, its row 1) |
| 13 | the confirm's list of askers in `warning-modal.js` and `runtime.md`, both incomplete (ohC2-4) | fixed — both dropped, a pointer to `ui-contract.md` § 11 |
| 14 | `ui-contract.md` § 11 quotes Retract's title (ohC2-5) | fixed — points at `tabs.md` § 2 |
| 15 | Retract's sentence written twice in `modify/viewer.js`, the copies differing; notes name `state_index` (ohC2-6) | fixed — one `discardSaid` for the hover and the question; the notes name `retract_to` |
| 16 | the draft's "unsaved work" in `workspace.md` § 9.1 and `workspace_storage.py`; § 11.2a restates it (ohC2-7) | fixed — the timeline's words; § 11.2a points at `workspace.md` § 9.1 |
| 17 | the longer timeline line can run into the Modify card's inset at 320–337 px (pages2-1) | fixed — `white-space: normal`, the line breaks |
| 18 | `projects.md` § 5's upload row leaves out the refusal and the tone (pages2-2, nt2-5) | fixed — the row says them |
| 19 | `askFields`' key list leaves out `multiple?` (pages2-3) | fixed |
| 20 | `form-schema.md`'s `required` row: its aside contradicts its example (ohA2-1) | fixed — "the Build and Spectrum tabs' SIESTA pseudopotential directory is not one" |
| 21 | the retired key's note gives a date, not releases (ohA2-2) | fixed — "written by 2.0.0 to 2.69.7", checked against the tags |
| 22 | bootstrap's rule in full in both § 4.4 and § 6 (ohA2-3) | fixed — § 6 points at § 4.4 |
| 23 | the GPU switch said twice in `installation.md`'s job-env row (ohA2-4) | fixed — "or switch" dropped from the ASE clause |
| 24 | who prints `system_preconditions` listed in three places (ohA2-5) | fixed — the `Recipe` docstring points at the one printer |
| 25 | `break_on_hyphens=False` changed the dry run, unexplained (ohA2-6) | fixed — the docstring says why (accepted in round 1, its row 9) |
| 26 | the plan item points at `form-schema.md` (ohA2-7) | fixed — `engines/template.md` § 5 |
| 27 | `vibration-postprocessing.md` § 2c counts by hand what the sentence now says (ohB2-4) | fixed — the sentence gives the count; the snippet keeps the median and the maximum |
| 28 | the profile's notice row lists an upload's line (nt2-2) | fixed — dropped |
| 29 | `test_molview_mount`'s docstring lacks the § 6.9 row it pins (nt2-7) | fixed |
| 30 | two test messages call the timeline flag "unsaved" (nt2-8) | fixed — `test_molbuilder_e2e`, `test_workspace_tag_isolation` |
| 31 | the byte layer's sidecar half untested since its upload case went (nt2) | fixed — `test_the_byte_layer_writes_no_structure_file[h2.xyz \| h2.molstruct.json]`, a guard |
| 32 | full-width digits on the server untested (nt2) | fixed — `test_a_typed_range_reads_full_width_digits` (cannot be built on 2.116.1, so it pins nothing old) |
| 33 | the Upload button's no and refusal sentences untested (nt2) | fixed — the no went with row 1; `test_sidebar_e2e`: the same name again, nothing asked, *delete it first*, the bytes kept |
| 34 | the blank-led paste's lone-file note quoting «water» untested (nt2) | not a defect — the test design: a note's quoted words earn no test |
| 35 | two points refused within one round trip leave the line's target behind (cC2, considered) | not a defect — a chain (a refusing, slow server and two edits in one round trip), not a regression |
| 36 | full-width digits now read in PySCF's mode list (cB2) | not a defect — item 5's one reader (accepted in round 1, its row 6) |

Tally: 36 in = 33 fixed + 0 accepted + 0 later + 0 left as is + 3 not a defect.

## The two independent readers

Discipline (fD) and correctness (fC), each reading every touched module and chapter section. Correctness found no
defect: every changed answer is one the twelve items intend, no caller left behind, no bundle broken, no older file read
otherwise beyond the intended note.

**Lesson.** A rule moved from its old home leaves copies in its old words; the sweep for the old phrase is part of the
fix, not the next reader's.

| # | finding (readers) | verdict |
|---|---|---|
| 1 | `overview.md`: the server's reading filed under internal → display; "one API" at an input boundary that has two; "makes indices" credited to `parse_index_list`; row 75's clause before the frame example (fD1, fC) | fixed — row 132 back to "Python never converts"; the UI-input row holds it; TRANSLATED names the second door; "made indices where `ByIndexRange` is evaluated" there, in molview § 9.5, § 13.3 and `stores.js`; the clause after the frame |
| 2 | four copies of the old door rule: `files.py`'s write, `build.py`'s hand-over, `task-handover.js`, `handover-procedure.md` (fD2) | fixed — "molbuilder writes a structure file only through the codec" |
| 3 | "the one answer every write door gives", though the upload answers its own 409 (fD3, fC) | fixed — "the write and the structure save give" (`projects.md` § 3, `exists_answer`) |
| 4 | the upload's never-replace rule in full four times (fD4) | fixed — once, `projects.md` § 4.1; § 3, § 5's rows and `web-api.md`'s 409 row point there |
| 5 | `selection-bootstrap.js` describes a deleted dirty-canvas confirm (fD5) | fixed — "asking nothing — its viewers are read-only" |
| 6 | `runtime.md`'s row ends with a dangling "(§ 11)" (fD6) | fixed |
| 7 | `selection.to_json` skips a field at its default, which nothing needs (fD7) | fixed — removed: `to_json` writes every field; `from_json`: a default need not be sent |
| 8 | the notebook env's *This machine has to provide* changed (two entries merged), in no brief (fD) | accepted — visible, for the changelog |
| 9 | `test_structure_page_js.py`: "the discard confirm" (fD, in passing) | fixed — two assertion messages |

Tally: 9 in = 8 fixed + 1 accepted + 0 later + 0 left as is + 0 not a defect.

## Sol's field tier

On Sol, 2026-12-24: 16 passed, 7 skipped, 1 failed. The failure predates this release.

**Lesson.** A stub answers whatever the code asks; only the real scheduler shows that the question was wrong: SLURM,
asked of one job with no state, lists it only while it has not ended.

| # | finding | verdict |
|---|---|---|
| 1 | a job SLURM listed *TIMEOUT (TimeLimit)* read as no longer listed: `squeue --jobs=<id>` with no state lists a job only while it has not ended (`test_the_queue_says_why.py::test_a_job_the_scheduler_lists_ended_says_how_it_ended`) | fixed — `--states=all` on the SLURM kind's `listed` and `standing` (`scheduler/kinds.toml`), `scheduler.md` § 6a; no basic test reaches a real `squeue` (the suite stubs every scheduler command), so the field tier on Sol, after the push, checks it (the plan's step 2) |

Tally: 1 in = 1 fixed + 0 accepted + 0 later + 0 left as is + 0 not a defect.

## The reader of the last fixes

One new reader of the fixes after the two independent readers: the Sol fix and the wording leftovers. None breaks the
workflow; the SLURM fix does what it should, and the yes/no answer every reader uses is unchanged.

**Lesson.** A chapter's table that quotes a command line is a copy of the code: it changes with the code, or the next
kind written from it copies the line that misses ended jobs.

| # | finding | verdict |
|---|---|---|
| 1 | § 6a's table still gives SLURM's `listed` and `standing` lines without `--states=all` | fixed — `--states=all` after `--noheader` in both cells |
| 2 | § 6a's sentence: the run door writes "a job no longer listed", leaving out one listed ended (`runs.concluded`, `running-a-job.md` § 4.2) | fixed — "a job no longer listed, or listed ended" |
| 3 | the plan's Sol bullet: 2.116.1 said the job was *no longer listed*, not nothing; "confirmed by the field tier" reads as done | fixed — "says a job SLURM still lists ended is no longer listed, not how it ended"; "to be confirmed by the field tier on Sol (step 2)" |

Tally: 3 in = 3 fixed + 0 accepted + 0 later + 0 left as is + 0 not a defect. Not run by the reader: `--states=all` on
Sol itself — the plan's step 2.

## The reader of the final edits

One new reader of the five edits after the last reader: its three fixes, `confirmDestructive` passing its caller's words
through (round 1, row 30) and the modal test's docstring (round 1, row 34). Each true to the code; the two
`confirmDestructive` callers' questions byte-identical on 2.116.1 and now (a Node probe); the modal test passing on
2.116.1 with the new files copied in.

| # | finding | verdict |
|---|---|---|
| 1 | § 6a's new clause reads without its commas: "since SLURM asked of one job with no state lists it" | fixed — "since SLURM, asked of one job with no state, lists it", as `kinds.toml`'s comment |

Tally: 1 in = 1 fixed + 0 accepted + 0 later + 0 left as is + 0 not a defect.

## Checked

- **Each new test** seen failing on 2.116.1 at the assertion that states its rule (the notes-and-tests readers, rounds
  1 and 2): the doctor's block, the snapshot count (644 of 4000), the filter refusal on the panel, every citation
  typeset, the retired `required` row, the blank-led XYZ row, the two sentence endings, a pair and a `.pdb` placed as
  they came, Retract naming where it goes, an upload never replacing a file. Guards, passing on both: the one
  confirm's shape, the byte layer's two halves, the upload/write name parity. `test_a_typed_range_reads_full_width_digits`
  cannot be built on 2.116.1.
- **The fast suite** (`run none2e`) passed on the tree before round 2; the targeted tests after round 2's fixes, 854 +
  748 and the sidebar browser test; after the independent readers' fixes, 8073 of 8073; end to end, the 19 files the
  change reaches, each alone — 404 passed; after the last edits, their tests and the sidebar's again.
- **All rounds**, the field tier's row with them: 107 in = 91 fixed + 7 accepted + 0 later + 3 left as is + 6 not a
  defect.

## Visible changes

**Environments**
- `envs doctor`, and `install --check` (its report for one env): an env whose check fails is told *This machine has to
  provide:* and its recipe's list, above its `next:` line — the notebook env and GPU SIESTA; `envs bootstrap` says it
  once, in its closing doctor report.
- The notebook env's list: *Nothing beyond what `serve` already has* gone, merged into one entry, *A free TCP port at
  <serve port> + 1 on 127.0.0.1 …*.
- `envs install molbuilder-siesta-gpu --dry-run`: the same words, *kernel-module-coupled* no longer broken at a hyphen.

**Task setup**
- The restart files' group reads *Restart files copied between runs*, its how-to "copies between runs".
- PySCF's explicit mode list (`es_explicit_indices`) reads full-width digits — `３, ７` is 3 and 7 — where
  2.116.1 refused them at prep.
- A SIESTA template written by 2.0.0 to 2.69.7 says one more note wherever it is read (Task setup, `status`, describe,
  prep): *item.\*.required is not read: … -- it held ["optimization", "vibration"]*. Nothing is refused.

**Vibration**
- The bond-check sentence ends with its count — *…leave the harmonic picture there, in 2 of 3 frames*; *nodes* for the
  probe; *snapshots* for a snapshot set, its reference left out; *in 1 of 1 frame* — in a script's `said`, `frameset
  from-mode`'s note, the frame-set dialog's readout and the Spectrum tab. The shipped notebook's outputs refreshed.

**MolView and the Molbuilder tab**
- A filter the server refuses says why on the filter panel's line, in the server's words; the selection stays; the
  line goes when a row, the combinator or the selection changes.
- The "By atom number" filter's refusal quotes the numbers typed — *range 2-5 out of [1, 3)*, *0 is below 1, where the
  numbering starts* (was *range 1-4 out of [0, 2)*, *invalid token '-1'*).
- The corner badge reads *Not on the timeline yet* (was *Unsaved changes*).
- The timeline line reads *● not on the timeline — Retract → #n* (was *● unsaved — …*); the point named is where
  Retract goes, a point the server refused stepped past (it could name the refused one); Retract greyed when there is
  nowhere to go; the line may break in a narrow Modify card; its hover and Retract's hover title in the timeline's words.
- Retract over work not on the timeline asks *Discard edits not on the timeline?* — *Retract discards the edits not on
  the timeline and returns to point #n.* — its yes *Retract* (was *Unsaved modifications* / *You have unsaved changes
  to the current canvas. Continuing will discard them.* / *Discard and continue*).
- The failed-write bar: *…Your edits are kept in this page, the badge saying Not on the timeline yet; Retract goes back
  …* (was *…marked unsaved; …*).
- *Unsaved* keeps one meaning, the file's: the Save readout and the Load question.
- Pasted XYZ with blank lines above its atom count loads (was *XYZ holds no frames*); its lone-file note quotes the
  real comment line.

**Help and documents**
- A setting's help references and the Documents tab's References index show TeX marks as typeset text — ö, ł, ø, –,
  —, “ ”, ₂₀, k-point — 18 of 110 entries.

**The sidebar's Upload**
- *Upload files* (*Pick files*) takes several files at once, each placed byte for byte under its own name — a `.xyz`
  with its sidecar, a sidecar alone, a `.pdb` as a `.pdb` (was: a structure read and written as a fresh pair, its cell
  and labels lost; a `.pdb` imported as `<stem>.xyz`; a sidecar alone refused). Each is read where it is read: the
  load says a stale sidecar, prep refuses it.
- One notification: *Uploaded <path>, <path>.*; a refused file *<name>: <the server's words>.*, the notification then
  in the error tone; no structure notes (the load says them).
- A name already in the folder is refused — *a file of that name is already in this folder, and an upload replaces
  nothing: delete it first, then upload* — and nothing is asked (was *Overwrite x.xyz?*).
- The Upload button's tooltip: *Upload files into the current directory, as they are* (was *Upload a file into the
  current directory*).
- The preview's view-only sentence for a structure file, its sidecar or a `.pdb` (and the write's 400) no longer offers
  the upload.

**Jobs under SLURM**
- `jobs status` says a job SLURM still lists ended, and how — *the scheduler lists it ended: TIMEOUT (TimeLimit)* — and
  a sent run reads *the scheduler listed job N ended: …* (2.116.1 said the job was no longer listed).

**Scripts and the web API**
- `POST /api/files/upload` answers `{ok, path, size, mtime}` for every file; a name there `409 {error}`, no
  `needsOverwrite`; an `overwrite` field is ignored (`auto_rename` still picks a free name).
- `/api/selection/eval`'s `by_index_range` takes `first` (default 0); `selection.to_json` writes it, `first: 0`
  included.

## Removed

**Code**
- `template.Item.required`, its parse, its serialisation, its place in the item keys and the kind check, and the form
  builder's read (`_shared`) — marked an item required on some kinds' forms; no catalogue item has declared it since
  2.69.8, and an older template's copy is retired, said and not read.
- `_atom.js` `shiftExpression` and `expressionToCode`, and `stores.js`'s import of `expressionToCode` — shifted a typed atom-number
  list from 1-based to 0-based in the browser; the list now goes to the server as typed with `first`, and
  `parse_index_list` reads every digit form (NFKC moved there).
- `warning-modal.js` `confirmDiscardUnsaved` and its fixed copy (*Unsaved modifications*, its body, *Discard and
  continue*), with `runtime.md` § 3's fixed-copy section — the default discard question; its callers, Retract and
  Clear, ask in their own words, and the person retired the words.
- `projects/parser.js` `openMolecule`'s `confirmDiscard` option and its `{cancelled}` answer — asked before replacing
  a canvas with work; no caller passed it, every viewer reaching the door being read-only.
- `projects/state.js` `upload`'s overwrite question (`confirmOverwrite`) and its resend with `overwrite`, its
  `{cancelled}`; `api.js`'s `overwrite` field — asked before an upload replaced a file; an upload never replaces one.
- `files.api_files_upload`'s structure branch — the rename by `StructureCodec.named` (a `.pdb` as `<stem>.xyz`), the
  sidecar-alone 400, the read and pair write, the `notices` in its answer, the `overwrite` field and its
  `needsOverwrite` offer; the upload as a caller of `exists_answer` — the upload is a file uploader; each file is read
  where it is read.
- `_shared.structure_from_text` and `_shared.write_structure` (moved into `build.py` as private helpers, one caller
  each), `write_structure`'s `said` — only the upload passed it.
- `mutation-bar.js`'s upload line through `outcome` (the structure's notes, the box's conditions) and its `outcome`
  import; `dialogs.chooseUploadFile` (one file), now `chooseUploadFiles` — no structure is read at upload.
- `model-jobs.js` `resolveFilter`'s catch answering `null` — a failed filter said nothing; § 6.9 now says it.
- `workingcopy_structure.format_of_text`'s own first-non-blank loop — `xyz_document` is the one place.
- The badge's class `molviewer-overlay--unsaved` and its words *Unsaved changes* — renamed `--timeline`, *Not on the
  timeline yet*.
- The Upload button's `title` in `_projects_sidebar.html` — a second copy of the tooltip `mutation-bar.js` writes.

**Tests**
- `test_molview_data_shapes.py::test_a_typed_range_shifts_once_at_any_size` and
  `test_molview_stores_history.py::test_by_atom_index_crosses_the_numbering_boundary_exactly_once` — the deleted
  browser shift and the 0-based rule's shape; the outcome is pinned by `test_the_rule_vocabulary_is_the_servers`.
- `test_structure_warning_modal_js.py::test_the_discard_question_carries_its_fixed_copy` — the retired fixed copy;
  `test_every_question_reads_the_one_way` asks the shape.
- `test_web_files.py`: `test_upload_happy_path_writes_file` (now `test_an_upload_places_each_file_as_it_came`),
  `test_an_uploaded_structure_is_written_as_a_pair` and `test_an_uploaded_pdb_is_imported_as_its_xyz_pair` (the old
  upload), `test_upload_existing_filename_409`, `test_upload_overwrite_replaces_existing` and
  `test_upload_overwrite_false_still_409` (the overwrite road; now `test_an_upload_never_replaces_a_file_there`), the
  `_water` helper, and the `[upload a sidecar alone]` case of `test_the_byte_layer_writes_no_structure_file` (now its
  `[h2.xyz | h2.molstruct.json]` rows).
- `test_structure_authority_roundtrip.py`'s `_through_the_upload` road — the upload no longer reads or writes a
  structure.
- The `confirmDiscardUnsaved` stubs in `test_structure_page_js.py` and `test_structure_save_js.py` — nothing calls it.
- Renamed, not removed: `test_a_retract_spends_unsaved_work_first` → `test_a_retract_spends_work_not_on_the_sequence_first`.

**Keys and behaviours**
- The template item key `required` — retired, said and not read.
- The upload's `overwrite` form field (sent, ignored), its `needsOverwrite`/`replaces` 409 and its `notices`; the
  `cancelled` envelope of `upload` and of `openMolecule`.
- A failed selection filter's silence; the browser's shift of a typed range; the upload's import of a `.pdb` and its
  refusal of a sidecar alone.
