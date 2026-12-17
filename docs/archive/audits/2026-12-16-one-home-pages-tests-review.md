# Review record — one home per fact, the pages and the tests (plan § 2, R4), built in 2.110.1

**Lessons.** *A finding is judged before it is fixed* (the person, 2026-12-16: *"validate findings by review actual
code and design and cross check documents as appropriate. i don't want blind patches, i want anlaysis and decision if
these are framework design issues, or simple error/inconsistency"*) — every reader's row was read again in the code
and the documents and sorted: a design issue fixed at its root, a slip fixed where it was, the rest said. Three
readers found that a draft 2.110.0 wrote lost its box at the first edit, and proposed moving the version stamp. The
stamp moved, but the cause was a saved state holding the viewer's own working copy: a state now holds the structure
as it crosses every door, and comes back through the server's load door like any structure opened. *One check and one
door for each fact* (the person, 2026-12-16: *"unified check and consistent api for meta data/value/key handling is
the key"*; during the close: *"framework level fix rather than patching everywhere?"*) — every rule of a named value
asked at Apply by the structure's one door; an SCF phase named by one declaration on every surface, which took two
rounds to reach the Run panel and the monitor; the conda channel rule one declared file that both halves of the
install read.

**The request.** The plan's R4, the fourth of the finish plan's five releases (the user, 2026-11-19: *"a
consolidated plan to get things finished, not to drag things along"*), in releases by area in the user's order
(2026-12-05): the describe pages first (2.99.3, 2.100.1–2.100.2), then the Results and Transport result pages,
MolView, the vibration and spectrum viewers and the test harness, the four built as one release and reviewed once at
its end (the person, 2026-12-14). With them: the F12 review's round-2 items for those areas; every test row the
earlier verdicts sent to R4; the status door's unreadable copy note (the user, 2026-11-28: *"Move it to R4, with the
pages"*); the user's question of the selection route onto the structure envelope with MolView's atom filter; a
setting default's two homes (the person, 2026-12-15: *"one home: the classes' defaults from the catalogue's one
default"*); the readers' proposed deletions, each shown to the person before it went.

**The person's decisions, in order.** 2026-12-14: the four areas one release, one review at its end. 2026-12-15: a
config class's defaults asked of the catalogue's one default. 2026-12-16, for the build: memory said in GiB; the bench
winner's outline green; the trajectory panel's words moved to the engine table, wording unchanged; the trajectory
page's documented two-spelling bridge kept; the loading cover a field of each presenter's record, the transport
report not given one; the stylesheets' token fallbacks gone but in MolView's sealed sheet (choice A); the spectra
page's starting values read from its markup; *NEGF* kept; the run summary's route words served in the same wording;
the atom filter posting the normal structure package; the contact distances and the held labels, with their
sentences, served with each structure; the browser's second check of a named value dropped; the deletions approved —
`tests/_deck.py` with its test, `capture_on_fail`, `test_blueprint_label_adoption.py`, `test_the_DEFAULT_agrees`,
MolView's `KIND`, `atomChannels` and `channelKinds`. Before round 1, on the lead's report: every rule of a named
value asked at Apply through the structure's one door (*"unified check and consistent api"*). Round 1: a saved state
put back through the server's door (*"the unified gateway"*); an SCF phase named by its one home on every surface
(choice A); the hand-typed prep commands moved onto the road's step in this release (*"do it now"*). The last
readers: *"Go ahead."* to the lead's report. The close: a walk of every tab in the browser (*"use claude-in-browser
later to fully review all UI elements, design, and workflow for each tab"*); the projects tree's pseudopotential
library made by the seeding, in this release (*"install-env bootstrap did not create the pseudopotential directory
under project, and our principle forbid user to create directory at the projects root dir"*) — `projects.make_library`,
`initconfig._library_steps`, never fatal, kept on a second seeding with the person's files (`configuration.md` § 3.2,
`job-contracts.md` § 2.5, `installation.md`); the conda channels (*"the basic conda install only has default ... set
correctly the forge channel with strict priority"*), decided per command, then made one declared file (*"framework
level fix rather than patching everywhere?"* — *"go ahead"*): `molbuilder/envs/channels.txt`, read by
`install.channel_args` (was `channels_for`) and by the install script's host-env half, the host env's channel a
`channel` line of `host-env.txt`; a stock conda's `defaults` alone is no configuration, every env is solved from its
own channels at strict priority, the person's `.condarc` never written (`env-framework.md` § 3.4, § 3.5); the SIESTA
GPU env on a card CUDA 13 dropped (a GTX 1080, `sm_61`) into the plan under R5, *not supported* told apart from
*supported but unhelpful* (*"add this to the next release so gpu version of siesta can detect and warn. we should not
try to support old cards when it has no benefit"*; *"we should differentiate support vs useless/unhelpful"*). Asked
and answered, no change: a SIESTA job's memory on Sol; a run's average memory; a run-3 after a cancelled pending run-2
continuing from run-1's files; a WSL `localhost:8080` answered by Windows' NI Application Web Server.

**Built.** Five builders at once, one area each, from 2.110.0: the Results and Transport result pages, the spectrum
and vibration viewers, MolView, the test rows with a default's one home, and the test setup; the lead merged them.
Then, in the merged checkout, a leftovers builder (three page tests onto `run_node(dom=)`, the Task setup save bar on
the page as served, one overlapping MolView test retired by its mutants), and after round 1 a builder of round 1's
test fixes (the test-setup copies, the weakened tests, six cheap tests, the prep commands).

**Readers.** Round 1: 14 readers by part — correctness and one home for the results, MolView and the viewers; notes
and tests and pages for the results with MolView, and for the viewers; correctness and notes and tests for the rows;
one home and notes and tests for the harness. Round 2: 9 new readers of the same parts, each reading round 1's fixes
whole. The last readers: the full-text pair (A, B), a discipline reader, a reader of round 2's fixes, a postprocess
reader. Then the browser walk. Ids are the readers' own; where two readers of one round used the same id, their part
or role follows it.

## Round 1 — findings and verdicts

| finding | verdict |
|---|---|
| PG-1, MC-1, OH-1 (MolView) a draft or point 2.110.0 wrote was put back whole, and the first edit, Save or export sent the structure with no box: the saved state held the viewer's own working copy | fixed at the root (the person: *"the unified gateway"*): a state holds the structure as it crosses every door (`readData`, the envelope) and the selection; putting it back asks the load door with the envelope and installs the answer (`model-jobs.loadAnswered`, which `createLoad` uses too); `history.js` `VERSION = 2`, the wrapper's own; `restoreState(state, stillWanted)` resolves `false` when nothing was put back, the race checks asked after the server answers; `molview.md` § 11.2 (*A saved state is a crossing like any other*), § 11.2a, `web-api.md` § 1; test `test_molview_model.py::test_a_saved_state_comes_back_as_the_server_reads_it_today` (fails on the code before, the offered words frozen); the stamp test asserts a stamp is there, not its number |
| the lead's report, item 6: a named value's form asked of the server at Apply, its placement rules kept in the browser | fixed at the root (the person: *"unified check and consistent api"*): `/api/structure/row` takes `{structure, name, value, unit?, note?, frame?}` and writes through `Structure.set_customized` (gained `where=`), so every rule — form, unit, a name the structure's or a frame's, never both — is asked at Apply; `customized.made` sends `readData()` and the frame; tests `test_row_units.py::test_a_name_the_structure_and_a_frame_would_both_hold_is_refused_at_apply` and the last check of `test_molview_model.py::test_a_named_value_is_made_by_the_servers_one_rule` (both fail on 2.110.0) |
| PG-2 the trajectory panel copied the load's answer field by field and left `viewer_words` out: a finished SIESTA run read *SCF progress* | fixed at the root: `loadByPath` hands `applyNewData` the answer whole, as `pollOnce` does, `transition("APPLY")` the one list (its last copy went in round 2, RC2-1); test `test_siesta_run_in_the_viewer_e2e.py::test_the_scf_line_names_the_engine_in_its_tables_words` (fails on the code before the fix: *SCF progress* for *SIESTA DFT SCF progress*) |
| NT-10 MolView's arrows composed twice and its scene cached past its structure: *Start empty*, then *Show axes* off, and the triad stayed (the render-engine rewrite had dropped the check) | fixed at the root: `applyOverlaysFor(null)` composes the empty viewer's arrows, asked by `doOverlay` and the empty rebuild alike; `sceneNow()` works the scene out again when the periodicity block is not the one it was of; the check restored in `test_molview_render_engine.py::test_an_empty_rebuild_HANDS_DOWN_the_triad_rather_than_assuming_it_is_there` (fails before, nothing taken) |
| V-C4, VO-3 an SCF phase named in its own words in four places — the plot *NEGF*, the targets *(negf)*, the report's rung line its own word, the progress line *negf SCF iteration* — while the new declaration claimed every surface | fixed at the root (the person's choice A): the progress line (`siesta_reader`), the convergence targets and the transport report's rung line read `siesta_grammar.SCF_PHASE_WORDS`; *NEGF SCF iteration*; `running-a-job.md`, `parse.md` § 2b, `transport.md`; pinned by the junction end-to-end's monitor rows; reaching the Run panel and the monitor took round 2 |
| H2 (one home) the env-manager helper skipped on its own, a second place skipping for a machine need | fixed at the root: `tooling.manager()` no longer skips; the 17 tests using it state `needs(MANAGER)` (`testing.md` § 3) |
| H10 (notes and tests) the missing-tooling note named two places that meet the rule; `run_node(dom=)`'s skip is a third | fixed: the module note corrected; the skip itself is § 4's rule for missing tooling, not a defect |
| H1 (both harness readers) the page-in-Node helper gave the page no window listeners and ran no script the page adds; the save-bar test patched both | fixed at the root: `node_esm._a_page` gives the page the window's own listeners and loads a script or sheet the page adds to its head; the save-bar test's patch went |
| NT1 (rows) `prep_groups` called itself the road's one prep step while the road and the files this release touched still typed it | fixed at the root (the person: *"do it now"*): a test that prepares a calculation the standard way asks `support.road.prep_groups` (gained `target=`, `at_once=`) or `real_runs.prepped`; the typed prep went from 211 places in 56 files to 65 in 15 — 24 calls in 8 files whose subject is the command line, each with its reason, and the case tables' rows, the command a person types; the docstring says what the step is |
| PV-1, V-C1 the *Write frame set…* dialog's note, its refusal and the many-quanta confirm drew the server's sentences as plain text (*--*) | fixed: through `dom.wordsText` |
| OH-2 (results), RC-1 a monitor memory figure put in GiB words twice, by the record and by the bench summary | fixed: `parse.instruments.utilisation.memory_words`, asked by the record and `metrics_words` |
| OH-1 (results) the bench card's *ran with* line dropped the `mismatch` keys by the page's own rule | fixed: the composer leaves them out (`summarize.sweep_view`); `bench-summary.md`'s card table says so |
| OH-3 (results) the digest route restated where a digest lies | fixed: `tbtrans_nc.digest_of(...).parent` |
| OH-4 (results) the node line's keys in three spellings | fixed: `wrapper_log.NODE_KEYS`, asked by the record's `_HOST_KEYS`, `bench.result.parse_effective_run` and `summarize.sweep_view`; `NODE_FACTS` gone |
| N-5 `engine_table._VIEWER_WORDS` typed the record's fields again | fixed: read off `ViewerWords` |
| N-3 the read window's 256 KB restated in the pages' notes, the answer's new fields unnamed | fixed: the answer's `window_bytes` named |
| ROWS-C1 `defaults_from_catalogue` refused a bare literal only; a field written `field(default=…)` held a `partial` as its value | fixed: `field(default=…)` and `field(default_factory=…)` refused too |
| PV-2, V-C5 two `typeof Plotly` guards left on the case the release deleted | fixed: deleted |
| ROWS-C3, NT6 (rows) comments restating catalogue defaults left beside the classes | fixed: dropped (three more phrases went after the last readers, FB-2) |
| found by the end-to-end run: the in-plane stress went as a JSON object, its keys sorted on the wire (*xx · xy · yy*) | fixed: an ordered list `[[name, kbar], …]` |
| found by the end-to-end run: the transport decks test counted `TS.Elecs` as an electrode block | fixed: the test reads the electrodes `TS.Elecs` names |
| V-C3, VO-2, VNT-1 `runtime.md`'s element-builders row said the Transport tab kept its own builders, open in the plan; `dom.js`'s header a second, stale list of users | fixed: the row made true, the users listed in `runtime.md` alone |
| VO-6 `spectra.md` § 9b.3's new row said what the next two rows say for SIESTA | fixed |
| H2 (notes and tests), H15 (one home) `testing.md` said both that node cannot run a page's DOM and that `run_node(dom=)` runs it; § 4's count hid the files left | fixed: § 3b(2), § 4 with a measured count, § 8 |
| OH-2 (MolView), NT-1, NT-2 `molview.md` § 9.3's call table: `getStructure` without `boxKeys` and `contactDistances`, `getLabelsOffered` without the held labels, no `getContactDistances`, `set` said to throw on a clash | fixed |
| OH-3 (MolView), NT-4 `web-api.md` § 1's envelope table lacked `/api/structure/row` | fixed |
| NT-8 `web-api.md`'s Task-setup row did not say what a copy note that does not read holds | fixed |
| OH-9 (MolView) `structure.md` § 2.2d without `where=`; `structure-annotations.md` § 2 without the held labels' sentences | fixed |
| NT-3 half of the approved-deleted "not built" note left in `structure-annotations.md` | fixed |
| N-4 `datafiles.md` named the `voigt` labels' old home | fixed |
| NT8 (rows) `script-preparation.md` § 4.2 did not state the new refusal of a layout naming an item the catalogue does not declare | fixed |
| VNT-5 `vibrationview.md` § 9.3 did not name the seal's new `fail` | fixed |
| NT-5 `watch.py`'s note gave the PySCF cap's unit a reason (a `ulimit`) PySCF runs never get | fixed |
| RC-2, N-2 `bench-summary.js` still said *GB* | fixed |
| N-1, NT-7 `bench-summary.js` kept a note on code no longer there | fixed |
| OH-4 (MolView), NT-6 `modify.contact_distances`' docstring sent the reader to a README section that does not exist | fixed |
| OH-7 (MolView) the held labels' warning tones follow `_HELD_LABELS`' order, which nothing at the owner said | fixed: one sentence at `_HELD_LABELS` |
| VNT-6 `_letGo`'s note cited `results.md` § 4.2 for resets it does not state | fixed |
| H13 (notes and tests) `test_checkpoint_config.py`'s comment untrue | fixed: rewritten (round 2 found the new words untrue too, HN-10) |
| H3 (notes and tests), H8 (one home) about 22 per-file `client`/`web` fixtures returning `served()`, two sign-in wrappers, a session typed by hand | fixed: the tests ask `web_client`, `app`, `support.pages.signed_in` |
| H4 (notes and tests), H7 (one home) the static path composed per file, aliases under old names (`STATIC = LIB`) | fixed: `support.node_esm.STATIC` and `LIB` in 27 files, no alias left; `molview_host.mjs` builds its own from its URL — not a defect, JavaScript cannot ask the Python constant |
| H6 (notes and tests), H9 (one home) a config file or a named machine record written by hand | fixed: `config_root` with `machine_config`, `write_machine_record(name=…)`; a test about the file's own shape keeps its literal and says so |
| H10 (one home) the seeding test ran `init-config` through two entries | fixed: `support.road.molbuilder` for all |
| H5 (one home) the road searched for a bench's plan by its own `rglob` | fixed: `paths.bench_containers_in`, `calcdirs.plan_path` |
| H6 (one home) the deck, header and run-script suffixes typed beside the catalogue's roles | fixed: `ROLE_HEADER`, `ROLE_RUN_SCRIPT`, `deck_role`, `find_by_role` |
| ROWS-C2, NT5 (rows), H4 (one home) `au111_junction` typed the region and held-label names, a seam between two areas | fixed: the constants the file imports |
| H5 (notes and tests), H3 (one home) the teardown suffix typed three times by its own test | fixed: `testrun.TEARDOWN` |
| NT3 (rows) a second water typed beside `water_in_vacuum` | fixed: `water_in_vacuum().positions` |
| H13 (one home) the form-schema pair wrote its page, box and mount word for word twice | fixed: `support.form_schema_page` |
| H14 (one home) two tests started their own server | fixed: `app_per_test` |
| H16 (one home) `spectra_page` waited by Playwright's default | fixed: `WAIT_MS` |
| H17 (one home) a partial copy of `pages.drawn` | fixed: `pages.drawn` |
| H19 (one home) the field record's path read by four files | fixed: `conftest.FIELD_RECORD` |
| H20 (one home) the save-bar test read the job request by hand | fixed: `road.read_request` |
| H7 (notes and tests) `test_this_machine_e2e.py`'s own server, its reason only in the builder's notes | fixed: kept, its docstring says why (it must start once `config_home` stands) |
| VO-4, VNT-7 single functions lifted by hand beside `spectra_page.function_of`; `_dots`' own lifter | fixed: `function_of` and `CORE`; the three block lifts stay |
| VO-5 "the box shows its mode" spelled three times | fixed: `spectra_page.mode_shown` |
| OH-5 (MolView) the mount test read `contact_distance.json` itself | fixed: `modify.contact_distances()` |
| OH-6 (MolView) the held labels' names and sentence fragments typed in the mount test | fixed: `FROZEN_LABEL`, `FROZEN_FOR_SPECTRUM_LABEL`, parametrized over `_HELD_LABELS` |
| OH-8 (MolView) `_LIB = LIB` | fixed |
| V-C2, VO-1, VNT-2 after F3 the preferences harness's defaults were `null`: a refused temperature was checked to go back to `null` where the page puts back 298 | fixed: `spectra_page.state_started()`, the starting values read in as `init` reads them, asked by both harnesses |
| NT4 (rows) `test_shared.py` expected the code's wording of a refusal | fixed: asserts the name `'structure'` alone, as `web-api.md` § 1 says |
| NT-11 the 3Dmol embed tests built an embed no mount builds (stick radius `NaN`) | fixed: seeded as the mount does |
| H11 (one home) `test_task_setup_tab.py` ran the served page on a hand-typed document | fixed: on jsdom, through `support.task_setup_page` |
| H8 (notes and tests), H12 (one home) the sidebar test typed the sidebar's markup and `list.js`'s rows | fixed: the markup served, the rows drawn by `list.js` |
| VO-8 the transition test called the flat names "legacy" | fixed: "flat name", the test renamed |
| NT2 (rows) the phosphate's docstring said sp3, about 109° | fixed: the non-bridging oxygens 2.6 Å apart, as measured |
| NT7 (rows) the units table's header called the reader's own spellings libfdf's | fixed: says both, the test renamed |
| VNT-4 the frame-set card's dash untested; *Not pinned*'s reason stale since jsdom came in | fixed: `test_frameset_card_js.py`; the reason corrected in `spectra.md` § 10 |
| VNT-3 the run summary's route words untested on the page's side | fixed: `test_spectra_run_summary_js.py`, a guard |
| notes-and-tests reader (results, MolView): the PySCF memory cap's words untested | fixed: a watch test |
| the same reader: a stopped run's `stopped` untested | fixed: one assertion in the stopped-run end-to-end |
| the same reader: the record's memory words and the k-points switch word untested | fixed: in the relaxation end-to-end |
| the same reader: `measuredSeconds` untested | fixed: a contract test of the new door |
| H18 (one home) two test helpers named `served` | left as is: each right in its module; renaming touches about 50 files for no behaviour |
| H9 (notes and tests) the form-schema pair hands the page a typed schema | left as is: design open, low value |
| H2 (notes and tests), the rest: 13 `*_js.py` files and MolView's DOM stand-in still hand a module a document of their own | later: the plan's, said in `testing.md` § 4 |
| the MolView correctness reader's check: a clash refusal for a Python caller now opens *Structure.set_customized:* | not a defect: no page shows it |

## Round 2 — findings and verdicts

| finding | verdict |
|---|---|
| OH2-1 (results), VC2-1 the Run panel's verdict and the monitor's `converged:` clause still named a phase by its key (*negf SCF converged*, *negf yes*) beside *NEGF* on every other surface | fixed at the root (the person's choice A): `RunEnding.phase_words`, from the reading pass's `runtime_info["scf_phase_words"]`; the monitor's clause names each phase by it; the run record states `verdict.phase_words`, declared on the `ending` row; the Run panel's converged line and per-phase figures read it; `parse.md`; pinned in `test_transport_on_a_real_junction_e2e.py::test_the_results_tab_says_a_devices_forces_and_a_leads_stress` |
| RC2-1 the panel's rebuild still copied the answer into APPLY field by field | fixed: `applyNewData` hands `transition("APPLY")` the answer whole, its engine resolved |
| HN-1 a page's window under `run_node(dom=)` did not see the page's names; the frame-set card test patched it | fixed: `node_esm._a_page` makes the jsdom window's `molbuilder` the global's; the patch went |
| HN-2 a third scratch-env maker with its own skip, in a field test | fixed: the file states `needs(MANAGER)` and asks `tooling.manager()` and `scratch_env` |
| MVC2-1 a state put back dropped the load answer's notices | fixed: `restoreState` settles with them, as an install does; test `test_molview_model.py::test_a_state_put_back_says_what_the_server_says_of_it` (fails on the code before, no notices) |
| OH2-2 (MolView) `forgetScene` kept beside round 1's block check | fixed: removed; the comments and `molview.md` § 10.9's row say the scene is held for the cell it was worked out from |
| OH2-2 (results) the table of points without a transmission typed twice in the transport record | fixed: one constant, `_NOT_DONE` |
| RC2-3, OH2-6 (results) `asked_and_ran` sat under the note of the function after it | fixed: moved above it |
| RC2-2 APPLY's note still said "backward-compat aliases" | fixed |
| RC2-4, OH2-4 (results), VC2-2 `transiesta.scf_words`' example still *negf SCF iteration*; `scfplot.js` said the words were served with every run | fixed: both notes |
| OH2-3 (results) the picker's and the controller's notes named two senders and the removed list | fixed |
| MVC2-2 `history.js`' fallback note gave a reason the version bump removed | fixed: the reason that remains |
| OH2-5 (results) no document named `memory_words` | fixed: `bench-summary.md`'s card table, `parse.md` § 5d.1a, the module's head |
| OH2-1 (MolView), PG2-1 `molview.md` § 6.2's `labelsOffered` row said a restored state offers the labels it was saved with | fixed: it offers today's answer (§ 11.2) |
| OH2-3 (MolView) `molview.md` § 11.6 typed the six distances | fixed: names the file |
| OH2-4 (MolView) counts, lists and notes made untrue: the reads marked, the senders of the structure, a hand list of the load's answer, "the unit rule", `web-api.md`'s "takes something else", three code notes | fixed: the `molview.md` and `web-api.md` parts; the three code notes, (f), (g), (h), missed here, fixed after the last readers (FX-4) |
| OH2-5 (MolView) `molview.md` § 13.3 had no row for round 1's new rule | fixed: the row *a saved state is a crossing* |
| OH2-6 (MolView) `architecture.md`'s labels row did not name where the held labels' sentences live | fixed: names `_HELD_LABELS` |
| R2-NT1 six places still said a config class holds a field's default (`design.md` twice, `backend-architecture.md`, `template.md` twice, `template.items_of`) | fixed |
| R2-NT2 three places named a class attribute as a default's home (`tuning.md` twice, `transport.md`) | fixed: the catalogue's default named |
| HN-7 `testing.md` § 4 still kept the browser for "the DOM"; the missing-tooling box named two places | fixed: "a page's layout or 3Dmol"; the box names `run_node(..., dom=)` |
| R2-PV-1 a hand lift of `CHART_CHANNELS` | fixed: `constant("CHART_CHANNELS")` |
| HN-3 the frame-set card test typed its frame set | fixed: from `frame_average.answer` |
| HN-4 two span-rule rows no caller makes | fixed: dropped |
| HN-5 the env manager's skip untested (round 1's H15, not settled there) | fixed: a row in `test_missing_test_tooling.py`'s run |
| HN-6 the page library's skip under `run_node(dom=)` untested (round 1's H14) | fixed: a row in the same file's other run |
| HN-8 `test_rate_limit.py` still said the default app turns the limiter off | fixed: its reason |
| HN-9 `WAIT_MS`' note claimed every door; two `pages` doors wait longer | fixed: the note names what it does not bound |
| HN-10 `test_checkpoint_config.py`'s mark and its rewritten comment still untrue | fixed: the mark dropped |
| HN-11, R2-NT4 "THE ONE WATER MOLECULE" while about twenty tests build their own | fixed: "the road's water molecule" |
| HN-12 two test docstrings carried the review's history | fixed: removed |
| R2-NT3 a test said its description was 2.26.0's but kept `task@2` | fixed: stamped `task@1` |
| R2-NT5 the notation table cited `builders.md` § 2 for § 3's notations | fixed |
| the results correctness reader's note: `r1-verdicts.md` named `bench.result.effective_from`, which does not exist | fixed: the function is `parse_effective_run` |
| the rows notes-and-tests reader, said: `test_shared.py`'s held-labels test cannot fail at its assertion on 2.110.0 | not a defect: a contract test of a new answer |
| the Run panel lists a run's phases in the order the JSON answer gives them, sorted on the wire | not a defect: no order is a fact there |

## The last readers — the full-text pair, a discipline reader, a reader of round 2's fixes, a postprocess reader

| finding | verdict |
|---|---|
| FA-1 the trajectory panel's `fileState.format`, its flat alias and their note, dead since the panel reads `viewer_words` | fixed: removed, with `results.md` § 4.2's row and the seeding in `test_trajectory_transition_js.py` |
| FX-2 a run's ending copied the reading pass's whole phase-word table: a plain relaxation's record named *negf* | fixed: the run's own phases alone (`_run_ending._words_of`); `parse.md` § 2b; test `test_siesta_run_in_the_viewer_e2e.py::test_a_runs_ending_names_the_phases_it_ran_alone` (fails on the code before, *periodic* and *negf*) |
| D-1 no test saw the version bump undone: the unreadable-draft test wrote only a made-up v99 | fixed: it writes 2.110.0's own draft too (parametrized); fails with `VERSION = 1` put back |
| FX-3 the monitor half of the phase words unpinned; the monitor end-to-end asserted the old meaning | fixed: the junction's device test asserts its last `[STATUS]` line says *NEGF yes* (2.110.0's monitor said *negf yes* on the batch's real device point); the monitor end-to-end compares by the phase words; `monitor.py`'s field note |
| D-3 three changed answers no test read: the EXTENDING line's `bias_words`, the digest's `digest_folders`, the bench card's `effective` | fixed: one assertion each, each asked of 2.110.0 on the final batch's real runs through `compare_head.py` (2.110.0: no words, no folders; the knobs and the three node keys repeated on the real H2 bench) |
| D-2 the bench card's GiB test fails on 2.110.0 at its import, not at its assertion | left as is: said here, not counted among the fixes seen failing at their assertion |
| D-4 the release added a rule to `docs/process`: "Reach for `run_node` with `dom` in anything new" | fixed: restored |
| D-6 `spec_for`'s parameter renamed `cfg`, an abbreviation, the documents spelling it two ways | fixed: `config` again, in both deck writers and `siesta.md`, `pyscf.md` |
| FB-1 `info.edit` kept its own deep copy | fixed: `clone`, the module's one copy |
| FB-2 three phrases still restating catalogue defaults | fixed: removed |
| FX-1, FA-2, PP-1 `parse.md` § 2b's `RunEnding` table and § 5d.1b's `ending` row lacked `phase_words` | fixed: added |
| FA-3 `runtime.md`'s shared-constants row lacked `POLL_MS` | fixed |
| FX-4, FB-3 round 2's OH2-4 (f), (g), (h), missed: `getLabelsOffered`'s note, `installMolecule`'s doc block above the wrong function, the stores' header | fixed |
| FX-5 the field test's unused `manager` argument | fixed: removed |
| D-5 review history in a test docstring and a factory comment | fixed: removed |
| D-7 a test docstring naming its silent failure twice | fixed: once |

## The browser walk

Every tab on the person's server after a restart, on the person's own calculations, nothing written: the 3D viewer
(filter, label chooser, Cell, Metadata), the three description pages, the Transport tab extending `lowbias`, Task
setup, Results (a transport report — T(E), the DOS digest line, I–V, the device's NEGF convergence — its device run's
Run panel and trajectory, a spectrum's run summary), This machine, Documents, JupyterLab. No console error, no broken
words; every change of the release seen as intended. Four findings, all from before this release.

| finding | verdict |
|---|---|
| W-1 (design) the tree's own folders (`pseudopotential`, `notebooks`) offered *Delete project…*: the sidebar decided "project" by depth itself | fixed: the listing marks `project` by `projects.list_projects`, as it marks `topic`; the sidebar reads it; the tree's own folders carry no menu; test `test_web_files.py::TestFilesList::test_list_marks_the_projects_at_the_root` (fails on the listing before); seen in the browser |
| W-2 (slip) extending a calculation an older molbuilder finished, the Transport tab said a notice naming the plan's hidden scratch copy beside the same notice of the person's file | fixed: `persist.unsaid(scratch)` — a note naming the scratch copy is not said; `transport.describe` reads the plan's copy inside it; test `test_reading_by_key.py::test_a_scratch_copy_says_no_note_of_itself` (fails with the door dropping nothing, its note the very words the page showed); seen in the browser |
| W-3 (design) one binary memory figure spelled GiB on the Run panel and the bench card, GB on the monitor log's peak line, the machine card and the scheduler's fit lines | later: into the plan under R5 |
| W-4 (slip) the ladder table broke stage names mid-word (*electro / de_L*) | fixed: the stage column keeps a name whole (`overflow-wrap: break-word`), a ladder too wide for its card scrolling in its box; seen in the browser at the width it broke |

## The reader of the last changes, and the reader of the deleted tests

Before the commit, two fresh readers *(the person, 2026-12-16: "so the redundancy of these deleted contents and the
correctness are both validated with code review and tests?")*: one of every change made after the last readers, each
touched module read whole; one of the 79 deleted test rows, each read in 2.110.0 and its outcome found pinned in the
tree or said not needed — 66 pinned, 12 not needed, 1 finding.

| finding | verdict |
|---|---|
| F-1 a test deleted as a duplicate measured the seam on both leads; the one it was folded into reads the left lead alone | fixed: `tests/test_transport_wizard.py::test_the_seam_verdict_is_measured` over both leads (both give the same verdicts on 2.110.0 and now: a guard) |
| AF-1 W-2's test asks the door, never the describe that wraps the plan's read: dropping the wrap fails no test | fixed: `tests/test_transport_on_a_real_junction_e2e.py::test_extending_what_an_older_molbuilder_finished_names_no_scratch_folder`, the tab's plan of a copy of the junction's calculation, its template stamped as 2.100.0 stamped it |
| AF-2 this record and the changelog said W-1's and W-2's tests fail on 2.110.0 at their assertions; both fail at import, their doors new | fixed: said in the Tests table and *Checked* |
| AF-5, and the reader's note on a manager that cannot say its channels (mamba 2 may not answer `config --get channels`) | fixed: `env-framework.md` § 3.5 says each env's own channels alone, and that such a manager is read as listing none — a mirror listed only in its configuration's channels named through `MOLBUILDER_CHANNELS` *(the person, 2026-12-11: "don't over complicate things for corner cases … just be explicit")* |
| AF-3 seven older mentions spelled `spec_for(struct, cfg, …)` (`transport.md`, `vibration.md`, three code notes) | fixed: `config` |
| AF-4 the install script's notes said three kinds of line and the old fallback | fixed |
| AF-6 the ladder's CSS note said the name breaks where it alone is wider than the card; it never breaks, the ladder scrolls in its box | fixed: the note says so |
| AF-7 the sidebar's note said every entry at the root is a project | fixed |
| AF-8 `job-contracts.md` § 6.1b's notes doors lacked `persist.unsaid` | fixed |
| AF-9 `init_config`'s docstring did not name the library step | fixed |
| N-1, N-2 two test notes pointing at deleted tests | fixed |

## The tally

- Round 1: 78 = 74 fixed + 2 left as is + 1 later + 1 not a defect (the verdicts state no count: the rows above,
  a finding several readers raised counted once)
- Round 2: 36 = 34 fixed + 2 not a defect (the verdicts state no count: the rows above)
- The last readers: 16 = 15 fixed + 1 left as is (D-2) — the rows above, the same finding from two or three readers
  counted once
- The browser walk: 4 = 3 fixed + 1 later (W-3, into R5)
- The reader of the last changes and the reader of the deleted tests: 12 = 12 fixed
- All: 146 = 138 fixed + 3 left as is + 2 later + 3 not a defect
- Round 1's reader rows the verdicts name no verdict for — H11 and H12 (`served_page`'s note, *notify* in
  `web_client`'s docstring), NT-9 (the plan's open items), PV-3 (the spectrum chart's box docstring), VO-7 (`testing.md`
  § 8's list of doors) and the documentation half of H7 — are not in the tables or the count

## Tests

Each new check seen failing on 2.110.0 at its assertion, or, for a fix inside the release, on the code before it,
unless its row says otherwise. The discipline reader ran every fast check that claims a fix on 2.110.0 with this
release's tests copied in.

| change | test |
|---|---|
| the trajectory panel's words served with the file (F5) | `tests/watch/test_api_load.py::test_format_names_the_engine_not_the_parser_that_read_it`, both engines (fails on 2.110.0, `viewer_words` absent) |
| the transport report's document link and its point-count words (F8, PW-3) | `tests/test_transport_task.py::test_a_described_calculations_report_opens_before_its_first_prep` (fails at the `export_doc` assertion; the counts' assertion after it, the key absent there too) |
| the source pane's size words and window (RP-2) | `tests/test_web_files.py::TestFilesReadRange::test_read_range_default_returns_start_of_file` |
| memory in GiB on the bench card (F2) | `tests/test_bench_card_reads_the_metrics_python_writes.py::test_the_card_draws_each_measured_figure_in_its_own_piece` — **fails on 2.110.0 at its import** (`summarize.metrics_words` is new), not at its assertion; that the assertion refuses the old card's line (*peak 4.2 GB …*) is shown by a side run alone (D-2) |
| PySCF's memory cap in words (F2) | `tests/watch/test_api_load.py::test_a_pyscf_runs_memory_cap_is_said_as_every_size_is` (fails on 2.110.0, none for *3.9 GiB*) |
| the run record's memory words and the k-points switch word (F2, RP-1) | `tests/test_siesta_relax_run_e2e.py::test_the_run_record_states_the_forces_the_relaxation_judged` (engine; fails at the memory words' assertion, none for *215.0 MiB*; the switch's after it) |
| a stopped run said by the watch answer (F17) | `tests/test_siesta_stopped_run_e2e.py::test_the_viewer_says_why_in_the_ending_readers_words` (engine; fails at the `stopped` assertion) |
| a file gone said in the server's sentence (the viewers' F9) | `tests/test_spectra_transition_js.py::test_a_file_the_server_cannot_find_is_said_in_its_words` (fails on 2.110.0, the page's own sentence) |
| the run summary's route words served (R3d1b #6) | `tests/spectra/test_blueprint.py::test_the_run_summarys_route_words_are_served` (fails on 2.110.0, the four served values none); the page half `tests/test_spectra_run_summary_js.py`, a guard (the words unchanged; passes on 2.110.0) |
| the frame-set card draws the server's words (the viewers' F1) | `tests/test_frameset_card_js.py::test_the_servers_words_of_a_citation_are_drawn_with_a_dash` (fails on 2.110.0, two hyphens; its input `frame_average.answer`'s since round 2) |
| one measured-seconds rule (F16) | `tests/test_span_rule.py::test_a_measured_figure_is_said_by_its_one_rule` — a contract test of a new door: it cannot fail at an assertion on 2.110.0, where the function does not exist |
| the atom filter on the envelope (A8) | `tests/test_selection_blueprint.py::TestTheDoor::test_a_label_assigned_in_the_panel_is_found_before_it_is_saved`; `tests/test_reserved_label_one_store.py::test_filtering_by_the_reserved_label_needs_no_case_of_its_own` (both fail on 2.110.0, *missing 'atoms'*) |
| the structure answer's contact distances, box fields and held labels (A1, A5, A6) | `tests/test_molview_model.py::test_one_read_of_the_structure_holds_everything_a_request_needs`; `tests/test_web.py::test_every_structure_answer_carries_the_structure_once` (4 rows); `tests/test_molview_mount.py::test_both_choosers_follow_the_labels_a_structure_arrives_with` (both rows); the server half `tests/test_shared.py::test_labels_are_the_kind_tables_and_the_held_ones` **fails on 2.110.0 building its expectation**, not at its assertion — a contract test of a new answer |
| the handle's narrowed selection (A11) | `tests/test_molview_mount.py::test_the_handle_hands_out_surfaces_not_the_stores` |
| every rule of a named value at Apply | `tests/test_row_units.py::test_a_name_the_structure_and_a_frame_would_both_hold_is_refused_at_apply` (both rows; 2.110.0 accepts); the last check of `tests/test_molview_model.py::test_a_named_value_is_made_by_the_servers_one_rule` |
| a saved state put back through the load door | `tests/test_molview_model.py::test_a_saved_state_comes_back_as_the_server_reads_it_today` (fails on 2.110.0 at the offered words; its box check passes on both); the stamp: `tests/test_molview_stores_history.py::test_a_draft_this_build_cannot_read_is_not_guessed_at` with 2.110.0's own draft (fails with `VERSION = 1` put back); its notices: `tests/test_molview_model.py::test_a_state_put_back_says_what_the_server_says_of_it` (fails on the code before the fix) |
| the empty viewer's triad | `tests/test_molview_render_engine.py::test_an_empty_rebuild_HANDS_DOWN_the_triad_rather_than_assuming_it_is_there` (fails on 2.110.0, nothing taken) |
| the trajectory load hands its answer whole (PG-2) | `tests/test_siesta_run_in_the_viewer_e2e.py::test_the_scf_line_names_the_engine_in_its_tables_words` — fails on the code before the fix; 2.110.0's page typed those words itself, so it guards this release's own regression, not a 2.110.0 defect |
| an SCF phase in one set of words | the junction's device test in `tests/test_transport_on_a_real_junction_e2e.py` (its last `[STATUS]` line says *NEGF yes*; 2.110.0 said *negf yes*) and `::test_the_results_tab_says_a_devices_forces_and_a_leads_stress` (the Run panel's *NEGF SCF*); a run's ending names only the phases it ran: `tests/test_siesta_run_in_the_viewer_e2e.py::test_a_runs_ending_names_the_phases_it_ran_alone` (fails on the code before the fix) |
| the in-plane stress an ordered list | the same junction Results-tab test, which read *xx · xy · yy* before the fix |
| the EXTENDING line's *0 V*, the digest's folders, the bench card's *ran with* (D-3) | one assertion each in the engine tests that hold the input, each asked of 2.110.0 on the final batch's real runs |
| the listing's project mark (W-1) | `tests/test_web_files.py::TestFilesList::test_list_marks_the_projects_at_the_root` — on 2.110.0 it fails at its import (`projects.make_library` is new); with the new door and the old listing, at its assertion |
| a scratch copy's note not said (W-2) | the road: `tests/test_transport_on_a_real_junction_e2e.py::test_extending_what_an_older_molbuilder_finished_names_no_scratch_folder` — on the real junction with the describe before the fix, at its assertion (the `.molbuilder-plan-…` notice beside the template's); the door: `tests/test_reading_by_key.py::test_a_scratch_copy_says_no_note_of_itself` — on 2.110.0 at its import (`persist.unsaid` is new); with the door dropping nothing, at its assertion |
| the right lead's seam verdict (F-1) | `tests/test_transport_wizard.py::test_the_seam_verdict_is_measured`, both leads — a guard |
| the pseudopotential library made at seeding | `tests/test_seeding_a_fresh_machine.py::test_seeding_makes_the_trees_pseudopotential_library` and the unwritable-tree test's library line (both fail on the code before) |
| a stock conda's channels read as none | the stock-`defaults` row of both halves' tests (each changed case fails on 2.110.0's rule) |
| the env manager's and the page library's skips by the one rule | a row each in `tests/test_missing_test_tooling.py`'s two runs (no fail-before stated) |
| moves onto the shared doors, folds and retirements | no answer changed; the three page tests moved onto `run_node(dom=)` and the save bar onto the served page checked against the old files by mutants (page-busy 12, one-stop list 10, sidebar 7, save bar 8); one overlapping MolView test retired on 16 mutants; the config defaults (every field's value and type) and every deck and template compared old and new (`compare_head.py`) |
| untested, said | the bench chart's drawing (F4) and the 3D viewer's hosts (F10), untested fast; the report's redraw after a digest read (F20); a rung the description leaves out (F23) and a `.copied-from` that does not read (SD-1), made only by hand; the spectra page's own places drawing the server's words (`spectra.md` § 10, *Not pinned*); the filter's Raman state word (F6, an engine run part-way); the export's cancel tone (F7); the SCF plot's trace names (F21); MolView's library-missing branch (A10); a config field written with a default of its own and a layout naming an undeclared item, programmers' slips no road makes, every deck render the guard; the stage column's wrap (W-4), seen in the browser alone |

## Checked

- The fast batch, 8008 passed, after every fix (8004 after the last readers', 7998 after round 2's); the sidebar, Results, export and preview page
  tests, 17 passed. Each new check seen failing on 2.110.0, or for a fix inside the release on the code before it, at
  its assertion — but the bench card's GiB test, at its import (D-2); W-1's and W-2's tests, at their import on
  2.110.0 (each at its assertion against the code before with its door in place); and the two contract tests of new
  answers and the guards named above.
- The final end-to-end batch: 998 passed, 1 failed, 7 skipped (the GPU tests: no NVIDIA GPU here). The failure,
  `test_preview_modal_edit_save_e2e.py::test_preview_modal_disables_edit_for_large_files`, compared the first line
  before and after a typed key on a one-line 33 MB file, and the page's next window landed on that line between — the
  paging, unchanged this release, not an edit; the check now asserts that the shown text is the file's alone, and its
  file passed, 6.
- The five new engine-test checks asked of 2.110.0 on the batch's real runs.
- During round 1's fixes, each end-to-end file whose prep moved onto the road's step, run alone: all passed but two,
  which found the transport decks test counting `TS.Elecs` and the Run panel's in-plane stress in the wire's sorted
  order (both fixed in round 1).
- The postprocess reader: every answer of the layer a person imports, on the carried runs, the same byte for byte on
  both trees and in both envs; the shipped notebook's 79 code cells run whole with the same output; the spectra load
  door gains only its four new keys. The job bundles built and every member imported with the job envs' own Python
  (the postprocess reader, full-text reader A).
- `tools/classify_path_finders.py --check` exits 0 (58 searches, 13 exemptions, all live).
- The browser walk above.
