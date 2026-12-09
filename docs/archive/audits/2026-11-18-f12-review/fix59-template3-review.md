# F12 fix 59, piece 2 (2.101.0) — `template@3` and Task setup's cards: the review

**Verdict: closed with 2.101.0.** A template written before this release holds SIESTA's optical cutoff and
broadening in Ry, which it now reads in eV, so its major moved (`template@3`) and every door refuses an older one by
its version, *described before molbuilder 2.101.0: describe the calculation again* (`calcdirs.TEMPLATE_SINCE`).
Task setup judges the records as they are edited, before a Save (`POST /api/task-setup/prep-plan`): what Save would
refuse, the preflight's findings, each stage's launch line and group, each name the rule refuses — said under the cards
*What gets written* and *Before Prep*. The decisions on the round (2026-12-08): D1 a calculation described before
2.101.0 opens on Task setup refused; D2 migrate's template translations and the older-template rules retired, and the
whole verb in a release of its own ("Template part now"); D3 refused at the reuse door; D4 the reset's words changed
to what Plotly does.

The lessons: **a test per old version is the wrong shape** — one table of versions and the doors that read them
crosses each door only with the files it reads, and says a version as a version, never as an element missing, whose
fix is another *(the user, 2026-12-08)*. **A rule that only an old file can reach is retired with the file** — once
every door refuses the template by its version, the template's translations and the older-template rules were
reachable by no file, and their ways on named a command that no longer translates.

## The reading — 4 readers (correctness, one home, pages, notes and tests)
Explained to the person before any fix; the four decisions asked.

| id | finding | verdict |
|---|---|---|
| S-1 | the edited answer failed (HTTP 500) on a run-card value its door refuses (`_launch_of`) | fixed — the launch line is null, the value among the preflight's findings (`web-api.md`); `test_task_setup_records_judged.py::test_a_value_the_run_card_refuses_is_a_finding_never_a_failure`, failing on the tree before at :107 |
| S-2 | the edited answer failed (HTTP 500) on an override the engine has no setting for (`_group_rows`) | fixed — `why_same` null where the records do not resolve; `test_an_override_the_engine_has_no_setting_for_is_said_never_a_failure`, failing before at :122 |
| S-3 | every refusal the page showed was prefixed *Save refuses the records*, a failed check among them | fixed — the prefix on Save's refusal (400) alone; a failed check said *Could not check the records*; `test_task_setup_records_as_edited_e2e.py::test_a_check_that_could_not_be_made_is_never_said_as_a_refusal`, failing before at :269 |
| S-4 | the page applied the launched-above rule itself | fixed — the server's `why_same` carries the launched row above's `why_fixed` (`web-api.md`) |
| P-5 | *Before Prep* kept another folder's lines | fixed — `_resetPerFolderState` paints it; `test_before_prep_is_the_folder_shown`, failing before at :221 |
| P-6 | a hand-over's records were not judged as edited (§ 2.3 says they are) | fixed — `judgedAsEdited`: a description, and a hand-over once its proposal landed; `test_a_hand_over_is_judged_as_edited`, failing before at :247 |
| P-7 | launched rows lost their fixed state on a 400 or a re-read | fixed — `_fs.edited` kept on a re-read of the same folder, launched rows carried; untested — a launched row shows a group control only below another group, whose launch needs that group's run finished (an engine); the row below a launched group is tested (B-2 below) |
| P-8 | the held command line clipped | fixed — `.ts-cmd[data-held]` wraps; the records-as-edited e2e reads the computed `white-space`, failing before at :129 |
| P-9 | a hand-over's Prep card said the saved files' groups, where nothing is saved | fixed — *Nothing is saved yet — Save, then Prep* (`task-setup.md` § 2.3); in `test_a_hand_over_is_judged_as_edited` |
| P-10 | two defaults `{stages: [], groups: []}` where the answer is `{groups: []}` | fixed — untested: no visible effect |
| T-11 | the records-as-edited e2e flaky at :184 | fixed — waits for the stage's launch line |
| T-12 | no route test of the edited answer's `refusal`, `findings`, `launch`, `names` | fixed — `test_task_setup_records_judged.py`, five tests; S-1's and S-2's fail on the tree before the round's fixes, all five on 2.100.2 |
| T-13 | no test of a double-click on a lane nobody zoomed | fixed — `test_a_reset_returns_the_charts_own_range` double-clicks first, failing on the seal before the reset fix at :294 (the lane at [0, 1]) |
| T-14 | no test of a self-consistent cycle that does not settle | fixed — the change test's `U = 6.0` row stops with *no self-consistent density at 0.4 V*; on the notebook before, a `TypeError` at cell 11 (:189) |
| X-15 | notes untrue: `task-setup.md` § 2.3's lists, `build.py`'s Save notes, `calcdirs`' `SETUP_SINCE` naming a template, `template.py`'s `@1` note, the data README's item count | fixed |
| X-16 | `transport.md`'s script lacked the cycle's `raise` the notebook has | fixed |
| X-17 | *three conditions* where cell 0 names four | fixed — the notebook, the changelog, the test's docstring |
| D1 | a calculation described before 2.101.0 opened on Task setup as an ordinary description, Save writing into it | fixed (the person: *Open it refused*) — the folder answer's `refused` and Save (409) say the template's reader's words; the table of versions below |
| D2 | migrate's template translations and the older-template rules reachable by no file, their ways on naming migrate | fixed (the person: *Retire now*, *Template part now*) — migrate reads the template and never rewrites it; the zero rule, the M6 items, the retired and renamed template items and their ways on removed (the deletions list, P2-9 to P2-19); the whole verb later, in the plan |
| D3 | a finished calculation described before 2.101.0 extended, the new calculation's template copied from it | fixed (the person: *Refuse at the reuse door*) — `reuse.reused` reads the template through its reader; the table below |
| D4 | the chart's words said a double-click returns every lane; Plotly resets the lane under the pointer | fixed (the person: *Change the words*) — `spectrumchart.md` § 5.3 and the changelog |

## The tests' shape — the person's correction

*"i don't understand why we need all individual tests for each old versions? why is it not that a single test based on
version number and/or required elements (if we need to) to just explain compatibility issues?"* and *"there are simply
version mismatch, then simply version should be reported, there are also key elements that why it is required for
certain things, then what is missing should be reported for that key path of operation. these are different things
and the fix would be very different"* (2026-12-08).

One table, `test_a_file_that_does_not_read.py::test_a_calculations_file_of_another_version_is_said_by_its_version_at_each_door`:
seven versions (a description, a job request, a plan and a warm-file list a later molbuilder wrote; a template before
2.101.0 and a later one; a composition record before 2.10.0) × twelve doors (prep, the launch of what prep wrote,
`jobset migrate`, `status`, the device's launch, `summarize`, `describe --reuses`, the Results tab's report and
readings, the Transport tab's pick, Task setup's folder and Save), each door crossed only with the files it reads —
29 crossings. Each asserts the version found, what this molbuilder reads and the way on, the file named; never an
element missing (`: no '<key>'`), never a stage's continuation that *cannot be read*. The eight crossings this release
adds (the template rows at Task setup's two doors and the two reuse doors) and prep's two template crossings fail on
the tree before the fixes at their assertions; the other 19 guard.
Replaced: the setup table, the transport every-door test, migrate's composition-record row, and the two per-version
tests this round had added (the deletions list, P2-4 to P2-8).

Tally (counted from the table): 21 rows — fixed 21.

## The readers of the fixes — 3 (correctness, pages, notes and tests)
Explained to the person; the person's word: *"fix them all, ask me only for finding 3"* — B-3, *Send the text*.

| id | finding | verdict |
|---|---|---|
| A-1 | `jobset migrate` said a template's version after the records step's refusals, so an edit asked for was wasted (`job-request.md` § 8: *refused by name, first*) | fixed — the template's version asked in `_Records.read`, before any step; `test_migrate_says_a_template_it_does_not_translate_before_any_step`, failing before at the template's words |
| A-2 | `describe --reuses` on an optimization described before 2.101.0 told to describe it again, where § 2a.16 says *not a transport calculation* first | fixed — the kind asked before the template; `test_transport_task.py::…::test_what_an_extension_does_not_take_is_refused[not-transport-described-before-2.101.0]`, failing before |
| A-3 | `job-request.md` § 8 item 2 said a job request holding `restart` on the calculation's card is refused; the code writes it (reached by no real file) | fixed — the document: such a card is only a `task@1`'s, whose template is refused by its version first |
| A-4 | `resolve.py`'s note named a pre-M6 item naming the migration | fixed |
| A-5 | `template.md` § 3 dropped *a blank one is read as absent*, which the reader still does | fixed — the sentence restored |
| B-1 | a calculation refused on Task setup: the files card said *saving would update it*, Save held | fixed — *this calculation's files are refused, so Save is held*; `test_task_setup_records_as_edited_e2e.py::test_a_calculation_its_readers_refuse_is_never_said_as_one_save_updates`, failing before at :313 |
| B-2 | a check that failed: the row below a launched group offered *same as above*, no sentence | fixed — the failed check keeps the launched rows and the row below each; `test_the_row_below_a_launched_group_may_not_join_it_through_a_failed_check`, failing before at :353 |
| B-3 | a hand edit that does not parse was never judged: *Before Prep* and *What gets written* said the last text that did | fixed (the person: *Send the text*) — the check sends the editor's texts, read by Save's readers (`web-api.md`, `task-setup.md` § 2.3), and a hand edit that does not parse is checked after the pause; `test_task_setup_records_judged.py::test_a_hand_edit_that_does_not_parse_is_said_as_save_would` (:161 before) and `test_a_hand_edit_that_does_not_parse_is_said_before_the_click` (:291 before) |
| B-4 | page notes untrue: the refused folder's (naming migrate), `paintGroup`'s | fixed |
| B-5 | another folder's *Edited — not saved* shown while its answer loads | fixed — the save bar's state reset for another folder; untested — a line of the moment while a folder loads |
| C-1 | the catalogue's template row still named `jobset migrate` a writer; the document's row edited by hand, `tools.manifest --check` failing | fixed — `runfiles.py`; `--check` passes |
| C-2 | `jobset migrate --help` said it rewrites the template | fixed |
| C-3 | documents and notes naming migrate's template translations: `pyscf.md` (two), `vibration.md` (three), `template.md`'s `source` row, `vibration.py`, `template.py` | fixed |
| C-4 | `paintGroup`'s note | fixed with B-2 |
| C-5 | `template.md` § 4 cited for the 2.101.0 cut, which § 3 states | fixed — three citations |
| C-6 | S-4 untested; P-7's reason untrue | fixed — `test_task_setup_records_judged.py::test_the_row_below_a_launched_group_says_why_it_may_not_join_it` (a stage launched and left going, no engine), failing on the tree before the round's fixes at its assertion; P-7's reason corrected above |
| C-7 | the version table no longer checked the file named; prep never named it, after a table of stages whose continuation *cannot be read* | fixed — one read naming the file (`template_file.TemplateFile.read`), prep reading it first (`prep.template_read_first`); every crossing asserts the file named and no *cannot be read*; prep's two crossings fail before at :358 |
| C-8 | two crossings asked Task setup's check of a folder the page opens refused, which never asks it | fixed — the door taken out of the table |
| C-9 | Save refused by the template's door answered 400, where `web-api.md` says a calculation its readers refuse is 409; the test took either | fixed — 409; the test pins it |
| C-10 | the run-setting refusal's new words untested | left as is — a run setting typed into a template by hand; no template a molbuilder writes holds one |
| C-11 | `jobset status` says a template's version under each stage as a continuation that *cannot be read*, the file unnamed (there before 2.101.0) | later — the plan, 2.101.0's open items |

Tally (counted from the table): 21 findings — fixed 19, left as is 1, later 1.
