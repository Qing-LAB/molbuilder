# Review record — the ground review after 2.108.1, fixed in 2.108.2

**Lessons.** *A finding's premise is checked in the contract and in every reader of the code before the fix* — a
`.json` branch removed as "a 2.32.0 branch for the vibration result" was also the one read of the map
`molbuilder runtime-info` writes; two readers in two rounds found it. *Which tests exist is mine to judge as I meet
each one* (the user, 2026-12-13: "you should know the principle of what tests should exist. move forward") — a test
pins a road a person takes and its rule; a test of a case no road makes, of a feature kept for nobody (with the
feature), or of a check nobody would break goes in the same change, never as a list for the user.

**The request** (the user, 2026-12-13): "make sure we are on a good solid ground in the config file, api, and
structure of run dir/jobset etc. … cleaned up historical residue, no redundant code/design, duplicated code,
handcrafted code, api is unified, and data-file driven design is honored everywhere"; then "validate findings and
avoid overdesign - cleanness and necessary abstraction and isolation is key for a logical, expandable design.
unified api access is important".

**Readers.** The ground review (six): A configuration, B the reading framework and the record
doors, C the run folder and the jobset, D data-file-driven design, E residue and duplication, F the surfaces.
Then the fix readers: round 1 (nine: correctness and one home on three parts, notes-and-tests, pages,
`postprocess`), round 2 (nine new), the full-text pair and a discipline reader, and a reader of the last fixes.

**The user's decisions** (2026-12-13): the triage's ten — F1 option (b); F5 drop the refusal; E2 prep/Save's words;
D2 strips from the tables; D1 the catalogue's words; D7 the lattice table; E3 drop the alias; the unread stamps left
for the plan; B6 a template door; the config-version scope. Round 1: `setting_label`, the engine table's order,
three corner cases dropped. Tests: "stop fucking do this after i ask … move forward" — the stale-folder feature and
its tests removed, my `--rebuild=ghost` and F2 tests dropped.

## Behaviour — fixed

| item | finding | fix | test, failing on 2.108.1 at |
|---|---|---|---|
| B1 | a template's or prepared-with's unknown TOP key passed unsaid; prep acted past it | top keys checked (`template._read_template`, `prepared_with._stages_in`): said reading, refused acting | rows *template: a key it does not know at its top* ×2, *prepared-with … top, said by status / by launch, compared*: no note, not refused |
| B3 | prep refused prepared-with.json for an unknown stage key, a record it only compares and writes again | read as reading once, inside `_stages_in` (launch's comparison and prep's nothing-to-write check too — round 1) | row *prepared-with: a stage's key it does not know, said by prep, prepared on*: refused |
| B9 | `calcdirs.read` swallowed an acting refusal (an unknown key → an unclaimed folder) | `ActingRefused` raised | row *run's folder record … refused by its reader inside launch's acting*: not refused |
| A5 | a card layout's unknown keys dropped unsaid | `check_keys` at its top and each receiver (keys from `Receiver`'s fields) | `test_monitor_notify_policy::test_a_key_the_copy_holds…`: nothing said |
| F1 | a structure's findings by two rules (page and CLI) | validation's rule says the defaulted vacuum; the editor asks its two halves (`box_and_geometry`), the seam between (molview § 6.8) | `TestTheEditorSaysWhatValidateSays` ×2: `cell.image_distance` / `cell.vacuum_defaulted` not on the page |
| E2 | the preflight refusal in two wordings | `validation.task.PreflightRefused`, raised by `refuse_on_error`, asked by describe, prep, Save, transport describe | `test_describe::test_describes_own_check_…`: describe's old words |
| F3 | "not a checkpoint folder" in three wordings | `checkpoint.NotACheckpointFolder` by `Repo.require_init`; CLI exit 2, routes 409 in its words | `test_checkpoint_routes::test_the_command_line_and_the_page_refuse…`: the page's old words |
| F5 | the restore route refused `include_binaries` (no sender) | refusal gone (web-api § 1) | test removed with it |
| D1 | prep's resources line in field names | `placement.LAUNCH_FIELDS`' words, the cap in its unit | `test_prep_calculation::test_prep_says_the_launch_values…`: `mpi_np 2 \| omp 1` |
| D2 | two pages' engine strips hand-placed | `kind_table.engine_tabs`; the Spectrum default the free-space engine, read off the strip | `test_tab_routes::test_an_engine_strip_is_drawn_from_the_tables` ×2: the old labels |
| D10 | the setting door named an engine two ways | `engine_words` | `test_the_setting_door` ×2 rows: `siesta` |
| F14 | three atom-index parsers | `cli._atom_indices` | `test_cli::test_atom_indices_typed_are_read_by_one_rule` ×3: the old words |
| RNT2 | the run script's preamble check advised editing the record (M-5) | names the record and re-declare / probe / prep anew | `launch_values.toml` row *a preamble sourcing a file the machine lacks stops the run, naming its record and the way on*: the record not named |
| RAH1 | the machine record's copy said "Fix it by hand" | the way on, prep anew from the saved state | row *the calculation's copy, not JSON*: the old words |
| E3 | `--rebuild elsi` remapped; the stale-folder warning and sweep for a recipe change of 2026-06 | both removed with their tests | — (no road) |

## Regressions found by the fix readers — fixed
- **runtime-info's map** (round 1 postprocess and C-correct; round 2 C-correct and postprocess): the removed `.json`
  branch was its one reader → `atom_index._of_json`, as 2.108.1 read; `test_cli_runtime_info::test_the_map_…` with
  its `--out` name (passes on 2.108.1; fails on the round-1 tree).
- **prepared-with read acting at launch** (round 1 A-home, A-correct) → reading inside `_stages_in`; the launch row.
- **the sidecars' unopenable file lost its label** (round 2 A-correct) → named once.

## Framework, duplication, data-file-driven, residue — fixed
The triage's items, each in its owner: `persist.read_record` names the file in every refusal; the machine record's
one walk (`_read`), `record.queues_of` (routing gone); `runfiles.older_named` (migrate's residue gone);
`ready.way_back`; TASK / BENCH / WORK_KINDS; `RunRef.at` / `ledger.rel_to`; prep's save note in commands; the
catalogue's labels (`template.setting_label`) and units; `DESCRIPTION_FIELDS`; `modify.fcc_elements`;
`cell.computes_in_cell` and the engine record's `free_space`; `template.run_settings_chosen`; one text table;
`Kind.directive_lines_of`; `_section_rules.feed_active`; `trajectory_payload`; `--space-md`; the parameters no
caller passed; notes, citations, tombstones and retired plan codes (W1–W13 script-preparation's live rules kept).

## Words — fixed (the full-text pair and the discipline reader)
- **A setting named by its label** (`template.setting_label`, engines/template.md § 2.1a) where it was still typed:
  validation/spectra.py's PySCF notes, a SIESTA vibration deck's force-constant comments, the template family's
  2.42–2.44 words, the Results page's *was off* sentences (spectra/infrared.py, spectra/raman.py), and the item
  history's way on for the same old template (data text, in the catalogue's label).
- `identity.TASK` in displacement_sweep, transport/gather ×2, transport/record.
- PySCF's generated script quotes its two labels by `repr` (byte-identical today).
- Notes: retired plan codes and dated clauses beside the edited lines; the jobset model's vocabulary note in
  job-contracts § 6.2's words; data/README's rows (`read_catalogue`, status cells).

## Removed with what they pinned (no road)
- The envs stale-folder warning, the CLI line and `--rebuild=all`'s sweep (a recipe change of 2026-06; nothing reads
  those folders), with their tests; `envs install --rebuild elsi` and the report's duplicate `findings`.
- `persist.schema_major`'s cut at a dot (B13) and its three tests (`test_persist`, `test_task_description`,
  `test_transport_task`'s row): no release wrote a dotted schema.
- The restore route's `include_binaries` refusal (F5) and its test.
- Round 1's F2 and E3 tests, written and then removed by the user's rule (no road).

## Corrections to the briefs
The first brief named an F3 test that does not exist; the tree's is
`test_checkpoint_routes::test_the_command_line_and_the_page_refuse_a_folder_with_no_history_alike`. Round 2's brief
said the prepared-with launch row passes on 2.108.1; it fails there at `noted` (2.108.1 checked no top key).

## The reader of the last fixes
No fix breaks a road; 593 tests passed in a copy. Fixed: the jobset model's note in § 6.2's words (the exchange
layer: `job-set.json`, a benchmark's knobs; `omp_threads` mapped by `AS_RESOURCE`); the preamble check's test moved
into `launch_values.toml` as a row down the road (testing.md: rows of one data file), failing on 2.108.1 at its
record name; the two labels left in the functions just edited (`already_relaxed`, `raman_modes` ×2); the item
history's words for a 2.42–2.44 template; identity's dated twin, prep's two "(W52)", data/README's dated cells. Its
visible words are in the changelog row.

## Checked
The fast batch, 7947 passed (the page-load check among them); the e2e batch, 992 passed, 7 skipped (no NVIDIA GPU
here). Every fix's test seen failing on 2.108.1 at its assertion; four are guards, named as such:
`test_kind_table::test_every_kind_the_file_catalogue_names_…` (the catalogue's kinds, a lint),
`test_cli_runtime_info::test_the_map_runtime_info_writes_…` (fails on the round-1 tree),
`test_envs_builds::test_preflight_is_silent_on_the_pinned_default`, and two rows of
`test_a_file_that_does_not_read`.

## Left as is, with the reason
A7 refused keys (a table plus each reader); B2's `plan=`; C4 (the deck folder); C5's structure; D12; D14; the
`STEPS_FILE` suffix; `parameter_row`'s columns; `ensure_private_dir(mode)`; `MolwatchReader.feed_text` (parse.md's
API); A14's § 3 (renumbering for a pointer); F4 (ui-contract § 12.1); B6's raw description read (§ 6.1b *at its
place then*); the unread stamps (the plan's item); the three corner cases (the user); the unit reads (`one()` is
the catalogue's door); the periodicity spy (the plan's lifted-tests item); "nothing (W5)" (a live rule id).

## Untested, said
C10's positive case (an older release's bundle in a launched run); E4c (a programming error); notify_report's rider
mark; the transport describe's words (the shared class).

## Tally
Every finding has one verdict. The ground review (six readers): its defects, one-door, duplication,
data-file-driven and residue items fixed, except those left as is above; the person's ten decided by the person
(above), A8/B8's unread stamps going to the plan's *version numbers nothing reads* item; B5 the plan's H-U6;
vibration_frames' 2.82–2.84 branch and `_CHECKPOINT_DEFAULTS` not findings (§ 6.1b and checkpointing § 4 place
them). Round 1 (nine): fixed, but for three corner cases the user dropped (the calcdir refusal's way on,
`cell.unresolved` beside `cell.unresolvable`, launch's question for a calcdir key), "nothing (W5)" kept (a live rule
id), modules outside this release's lines and prep_inputs' fit words left. Round 2 (nine): fixed, but for
template.py's engine-table imports and the readers' extra tests of no road, left. The full-text pair and the
discipline reader: fixed, but for the unit reads, runwrap's "Use GPU" line (outside this release's lines), the
periodicity spy (the plan's lifted-tests item) and F14's phrases, left; C10's positive case untested. The reader of
the last fixes: all four fixed.
