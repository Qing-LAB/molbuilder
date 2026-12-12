# Review record — 2.107.0, the structure module the one door to all its data; the installer's post-install steps; the two example notebooks (plan § 1)

**Role:** record · **Domain:** model · **Date:** 2026-12-11

What the release is: [`process/changelog.md`](?doc=process/changelog.md), its 2.107.0 row. The contract:
[`model/structure.md`](?doc=model/structure.md) § 0.1 (*The one door to a structure's data*), § 2, § 4;
[`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 4, § 6;
[`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 6.0, § 6.2;
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 3.4; [`web/web-api.md`](?doc=web/web-api.md) § 1;
[`web/molview.md`](?doc=web/molview.md) § 4, § 9.1; [`web/spectra.md`](?doc=web/spectra.md);
[`web/trajectory.md`](?doc=web/trajectory.md) § 4–5; [`web/tabs.md`](?doc=web/tabs.md) § 2;
[`ops/env-framework.md`](?doc=ops/env-framework.md) § 4.4; [`ops/installation.md`](?doc=ops/installation.md) § 2;
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6.1;
[`engines/transport.md`](?doc=engines/transport.md) § 1.3, *The notebook*.

The user's decisions in this release, in order:
- 2026-12-11: *"the .xyz+.json structure is a fully independent module and its api should be the single method to
  operate on meta data and real data"*; *"I want unified API and disciplined access control to that module. We don't
  want handcrafted code"*; and the bar for a door: *"Instead of over-designing, the need has to be real and justified.
  I'm not going to invent new tools just because you can, but because this is the correct logical way to do it and the
  clean way for later unification or correctness"* — the smaller design: kept `atom_metadata_record`, `atom_count_in`,
  `order_record_in`, `in_engine_box`, `from_wire`, `geometryOf`; dropped the XYZ unification (an engine's output is
  the parse layer's file; ASE measured 2.5–60× slower on live trajectories), `set_box` (`replace` serves),
  `version_in` (`SCHEMA_VERSION` serves).
- The installer, from a test machine: *"clearly webpdf is the missing one but install-env did not fix it"* — run an
  env's post-install steps where its check fails.
- Round 1's four design points: the record's atom count the structure module's own read (`structure.atom_count_in`,
  no L1 → L2 import); the `.XV` reader, the validators' subject and PySCF's pairs asking `in_engine_box`; the run
  door's I9 question a door, `order_stated_in`, the applied offset carried by `EngineBox`; a failed post-install step
  said as its own, `install <env> --yes` named before the rebuild.
- The test rule: *"If a test is doing validation of low level internal design that needs special starting structure
  and it is validating the correct api contract, that's a justified method and we should discuss those corner cases.
  Otherwise … unify the starting structure of tests to use the intended api/code path"* — 87 hand field writes in 12
  test files built by construction or `replace`; none needed a special starting state.
- *"no hack should be done just for tests, this is stupid"*; *"if a test needs a hack, it is the wrong test"* — the
  trajectory status line inline again, the function split out for a test to lift removed with that test.
- *"api and module should not leave backdoor or exposure unnecessary for standard callers"*; *"do all A, B, and C for
  this round"* — A, the pages' test hooks removed; B, names for tests or for no one removed; C, names no other file
  reads made their file's own.
- The vibration example notebook: the user's revision, *How does a vibration change a molecular property?*, shipped in
  place of *The vibration module, worked on two real runs*.
- After round 2: *"fix all of them, then push"*.
- The transport example notebook: the user's revision, *A transport junction by hand* — *"i like this revision"*; the
  twelve fixes below agreed; Part III's results through the data file, the engine's matrices *"we can leave it to sisl
  instead of overdesign"*.
- The final reader's six findings: fixed, by the user's yes; the two untested Part III layouts *later*.
- The closing reader's: *"don't over complicate things for corner cases. users are not stupid. fail of some
  situation is fine, just be explicit and reasonable"* — the plain fix and a sentence in § 4.

Lessons, in the user's words: *"the need has to be real and justified"* — a door earns its place only where it removes
the copy: the first `geometryOf` ran on the page's own copy and removed nothing, and the first `atom_count_in` pulled
the L2 codec into L1 to read one key. *"if a test needs a hack, it is the wrong test"* — round 1's own trajectory fix
split a function out for a test to lift; and a screen for exposure reads code, not words: round 1's counted comments as
callers, and "no file imports it" made `AXIS_KIND_ISOLATED` private while sixteen sites copied its value.

## Round 1 — eight readers (correctness A, B, D; one-home A, B, C; pages; notes-tests)

| # | finding | verdict |
|---|---|---|
| 1 | `structure` (L1) imported `sidecars.molstruct` (L2) to read a record's atom count — `_molstruct()`, a `TRAVELS_WITH` entry, `molstruct.py` in `mb_vibration.pyz`; the module's own readers still read `n_atoms_total` by key (3 readers) | fixed — `structure.atom_count_in`, asked by every reader; `molstruct.atom_count_in`, `_molstruct()`, the entry removed; the bundle back to 55 members (the user's choice) |
| 2 | `in_engine_box` "the one place its rule is spelled" untrue: the `.XV` reader, the validators' subject, PySCF's pairs wrote the origin by keyword; § 6.0's row said "keywords" and named `Declared.frame` (5 readers) | fixed — the three ask `in_engine_box`; § 6.0's row and § 0.1 say so (the user's choice) |
| 3 | `runs.py` named record keys: `"atom_order" not in block` (the I9 question), `applied_offset` by key (4 readers) | fixed — `structure.order_stated_in` (the user's choice); `EngineBox` carries `applied_offset`, the steps table asks the run door |
| 4 | `cli` and `transport/compose` called `engine_box_in` beside the run door's own read; its docstring's callers untrue (2 readers) | fixed — they ask the run door's read |
| 5 | `ForceConstantRun` held the box record twice (1 reader) | fixed — its `engine_offset` field removed; `equilibrium_structure` uses `run.cell`, `run.axis_kind` |
| 6 | "the box applies only once a cell is stated" spelled at the run door and at the finish (1 reader) | left as is — each caller's own fact; `in_engine_box` takes a `None` cell for PySCF's pairs |
| 7 | `RunView.periodicity` typed a dict, holding an `EngineBox` (5 readers) | fixed — typed `EngineBox` |
| 8 | the removed `order_record_of`, `box_of_run`, and `Declared.frame` as the origin's source, in `job-contracts.md` § 3.4, `model/overview.md`, `vibration.md`, `transport.md`, `configuration.md`, two test notes (5 readers) | fixed — the new doors named |
| 9 | `structure.md` § 2.2's example: the finish "completes the block before applying it" (2 readers) | fixed |
| 10 | `web-api.md` § 1: the two wire keys "named in its `known` set", a set gone (2 readers) | fixed |
| 11 | `structure-molstruct.md` § 4's table, `molstruct.py`'s public surface, `structure.md` § 4's sidecar list missed the two doors; `to_dict` "THE ONE BUILDER" (2 readers) | fixed |
| 12 | § 0.1's module files left out the sidecar's bytes reader, `parse/sidecars/molstruct.py` (1 reader) | fixed — named |
| 13 | § 0.1 did not state the user's kept exception, the parse layer's read of a sidecar's `schema_version` (1 reader) | fixed — under *What is not the module's* |
| 14 | `execution/architecture.md` § 3.2's door index named none of the release's doors (1 reader) | fixed — a row |
| 15 | `_shared._struct_from_envelope` a one-line pass-through, its docstring untrue (1 reader) | fixed — removed; `struct_from_body` asks `Structure.from_wire` |
| 16 | `DICT_KEYS`' note "named once", while `to_dict` and `from_dict` spell the keys (2 readers) | fixed — the note |
| 17 | `WIRE_ONLY_KEYS` sent by no page; `from_wire` not `to_wire`'s inverse (1 reader, for decision) | left as is — the wire's two directions; the contract states the two keys |
| 18 | PySCF's embedded record trimmed by `MAP_KEY`, the script input's `schema_version` set aside by key — pre-existing (1 reader) | later — in the plan |
| 19 | the spectra page's `_animationInputs` still named the server's fields; `geometryOf` ran on the page's own copy; three notes untrue (2 readers) | fixed — `_animationInputs` asks `opts.geometryOf(r.structure)`, the page's one cut |
| 20 | `geometryOf` spelled the translator's frame-0 rule a second time (1 reader) | fixed — composed from `structureFromServer` |
| 21 | the trajectory page's deferred *Unit cell from the run* line wiped a refused install's reason, and could paint a previous file's line (2 readers) | fixed — `rebuildModel` answers whether it installed; nothing said after a refusal or a file switch |
| 22 | `page.js`: the load gate's comment said `{ok: true}`; `_atomCount` sat between it and its function (3 readers) | fixed |
| 23 | `model-jobs.js`'s header "not reachable from outside the model"; `molview.md` § 7.3's label (2 readers) | fixed |
| 24 | the installer: a failed post-install step said as "its check fails after its post-install steps", with a `--clean` remedy; the other steps skipped (2 readers) | fixed — said as its own step with its reason, the others still run, no recheck; § 4.4; a test row (the user's choice) |
| 25 | GPU SIESTA: bootstrap named a 25–45 min rebuild where doctor names `install <env> --yes` (1 reader) | fixed — bootstrap's not-done line names `install <env> --yes` first, then the rebuild |
| 26 | `installation.md` § 2 step 2 and `bootstrap --help`: an env that is there gets only what its audit finds missing (1 reader) | fixed |
| 27 | `installation.md`: `install --yes` "for an env whose check fails" — the host env is told `repair` (1 reader) | fixed — "a backend env" |
| 28 | an interactive bootstrap downloads Chromium (~115 MB) unasked when no package is missing (1 reader, an observation) | later — in the plan |
| 29 | a host missing Chromium's system libraries is sent to a rebuild; the recipe's `system_preconditions` unnamed — pre-existing (1 reader) | later — in the plan |
| 30 | untested: the gate's `added` on a cleared canvas, the Load line's whole count, a failed step, the run door's engine box (1 reader) | fixed — four tests: `test_structure_page_js.py`, `test_molbuilder_e2e.py`, `test_envs_install.py`, `test_engine_offset_reaches_every_deck.py` (a guard) |
| 31 | the installer tests' notes: the "healthy env is only read" row fails on 2.106.0 only by its count of checks; `_WITH_STEPS` picks GPU SIESTA, not the notebook env its note named (1 reader) | fixed — the rows rewritten in round 2 on the notebook env (`molbuilder-jupyternb`); the healthy row guards and pins no fix |

## Round 2 — five new readers (correctness P and D, one-home P, pages, notes-tests)

| # | finding | verdict |
|---|---|---|
| 1 | a quiet poll's *Up to date — N frames (checked …)* covered a refused install's reason and the box line — pre-existing (1 reader) | fixed — a poll with nothing new writes nothing to the line (`trajectory.md` § 4); the badge carries the time |
| 2 | the changelog's *What you see* listed a non-change and missed the real one: no box line where the viewer could not start (1 reader) | accepted — a visible change; *What you see* corrected |
| 3 | `inspectors._clear`, a test-only hatch with no reader (2 readers) | fixed — removed |
| 4 | `inspectors.list()` marked "for tests + debugging" (1 reader) | fixed — kept, its note names its product reader (`results/viewer.js`) |
| 5 | `notify.list()`, read by a test alone; `notifications.md` "for tests" (1 reader) | fixed — removed with its row; the test reads the drawn rows |
| 6 | `window.__molview` on the MolView demo page (1 reader, for decision) | fixed — removed with its advertisement |
| 7 | `rebuildModel`'s note named two of its three answers (1 reader) | fixed |
| 8 | the folder-load line (`resolved_from`), unreachable from /results (1 reader) | fixed — removed with its `basename` import |
| 9 | round 1's trajectory-line fix untested once its lifted test went; no cheap outcome test (2 readers) | left as is — the reader's own advice: no outcome test without lifting the page's function; it waits on the lifted-harness item in the plan |
| 10 | `test_trajectory_transition_js.py` lifts `plottableFrames`, `transition`, `state`, `startPolling` by source text, its end marker a production comment (2 readers) | later — in the plan (tests that lift a page's functions) |
| 11 | `ops/deployment.md` § 0: bootstrap gives "what its audit finds missing, and nothing more" (1 reader) | fixed |
| 12 | `install-env.sh`'s usage text, the same (1 reader) | fixed |
| 13 | `env-framework.md` § 4.4: "checked again" said unconditionally (1 reader) | fixed — the recheck only where every step went through |
| 14 | item 11 C half done — round 1's screen counted comments as callers: `HELD_LABELS`, `READ_NOTICES`, `PLACE_SAYS`, `SORT_KEY_WORDS` and others no other code reads (1 reader) | fixed — made the file's own; `Run.record_name` kept (a documented door); the tests onto public doors |
| 15 | `_AXIS_KIND_ISOLATED` made private while the module and ~16 product sites spell `"isolated"`; `_OFFSET_BY` beside `"engine"` by hand (1 reader) | fixed — public again, the module's own literals ask it; `_OFFSET_BY_ENGINE` asked by `in_engine_box`, `frame_at`; the outside copies in the plan's screen |
| 16 | `architecture.md`'s door index and `parse.md` named the private `_stage_deck` (2 readers) | fixed |
| 17 | `model/overview.md`'s vocabulary table listed the removed `map_rows_to_engine_order` (3 readers) | fixed |
| 18 | one box, three names (`frame`, `periodicity`, `EngineBox`); `frame`'s docstring left out `applied_offset` (1 reader) | fixed — `Declared.engine_box`, `RunView.engine_box` |
| 19 | `struct_from_body`'s docstring: "no key of it is named" (1 reader) | fixed — "read" |
| 20 | plan § 1 still promised `set_box`, which the user dropped (1 reader, an observation) | fixed — § 1 closed; the changelog row does not name the drop |
| 21 | `watch tail --help` still named the removed `--max-frames` (2 readers) | fixed |
| 22 | the test rule unfinished: 8 hand field writes in 4 test files, one with `__post_init__()` (1 reader) | fixed — through `replace` / `set_info` |
| 23 | `tests/support/envelope.from_file`, no caller (1 reader) | fixed — deleted |
| 24 | `test_cell.py` imported `periodicity_gate._notice` (1 reader) | fixed — through `notices_for_report` |
| 25 | two tests imported `pyscf.input._sidecar_for` (1 reader) | fixed — `sidecar_for` public, the builder both PySCF decks ask |
| 26 | `test_structure_smiles_js.py`'s hand-typed gate stand-in computed `added` from the server's elements (1 reader) | fixed — its stand-ins registered where the page registers them |
| 27 | `test_envs_install.py`'s new test patched private names without saying why (1 reader) | fixed — it states why it fakes its edges |
| 28 | `test_reserved_label_one_store.py`'s walk test lost its subject with `atom_annotations` (1 reader) | fixed — deleted |
| 29 | `_cm_value` left unused in the preview test (1 reader) | fixed — removed |
| 30 | no row for a post-install step that never launched (`unlaunched_reason`), a cheap one (1 reader) | fixed — a row for a step that never started, its reason printed (it slipped the round-2 fixes; added with the final reader's) |

## The reader of the last fixes

The fixes after round 2 right, no answer changed where none was meant; leftovers of the fixes' own rules.

| # | finding | verdict |
|---|---|---|
| 1 | the trajectory page: with the quiet poll silent, a failed poll's error stays after the polls recover — for good if the run ends with nothing new | fixed — `_pollSaidAFault`: the next good poll after a failed one says the box line again |
| 2 | `test_the_metadata_dict_has_exactly_these_members` pins the writer's set only, no longer the reader's | fixed — the test reads the members back through `apply_metadata_dict` |
| 3 | fix 1's leftovers: `_SORT_KEY_WORDS` in `__all__`; `METADATA_FIELDS` in `web-api.md`, `structure-molstruct.md`; `molstruct.to_dict`'s note on `_annotations_to_json`; `notify`'s header naming `list`; `"periodic"` by hand twice | fixed — each changed |
| 4 | names another module imports kept private: `_emit_molwatch_emitter`, `_emit_effective_parameters`, `_DEFAULT_ISOLATED_VACUUM`, `periodicity_gate._notice`; `_OFFSET_BY_PERSON` beside the gate's `"person"` | fixed — the five public, the gate's literals ask `OFFSET_BY_PERSON`; the rest of the codebase in the plan |
| 5 | `test_transport_sort.py`: three in-place position writes | fixed — a copy through `replace(positions=…)` |
| 6 | `panel-deps.js`: `resolve()` said to re-read at every call | fixed — "looked up until found, then kept" |
| 7 | watch's answer key `resolved_from` has no reader — pre-existing | later — in the plan |
| 8 | `page-busy.js`'s `_canPaint`, a branch for the node harnesses — pre-existing | later — in the plan |
| 9 | tests import `modify._build_ase_slab`, `_get_fcc_lattice` — pre-existing | later — in the plan |

## The final reader — the changes after the last reader

No answer changed where none was meant; four document sentences false, one test row checking nothing.

| # | finding | verdict |
|---|---|---|
| 1 | `web/jupyter.md` and `engines/vibration-frames.md` linked to *The script, and the notebook*, a subsection gone | fixed — § 1.3, *The notebook* |
| 2 | `transport.md` § 1.3: "Every number below is read from its files with `sisl`", where the results now come from the data file | fixed |
| 3 | `transport.md`'s model table: "one η, the leads' and the device's" | fixed — η_lead and η_device, each its own |
| 4 | the `eta_lead = 2e-3` row checked nothing of the skip it describes (a mutant without the skip passed) | fixed — the row also expects the skip line |
| 5 | the changelog's "every name another module imports" — 56 imports of `_` names remain elsewhere | fixed — "every name of theirs" |
| 6 | `panel-deps.js` still "read at each call"; the notebook's § 3 said Experiment A checks Re Σ outside the band | fixed — the comment; § 3's sentence (the user's text, the user's yes) |
| 7 | two layouts no notebook test runs since the empty-layout test went: a frame set at one voltage (`run-0/f000/`), a reusing point's `shared/` | later — in the plan; each needs a real calculation |

## The closing reader — the changes no reader had read

The last reader's three fixes, the final reader's six, and round 2's slipped installer row: correct and true but for
the trajectory page's line after a failed poll.

| # | finding | verdict |
|---|---|---|
| 1 | a good answer after a failed poll that grows the file with no new frame left the error standing | fixed — any answer after a failed poll says the line again |
| 2 | a failed poll, then a refused rebuild, then a quiet poll: the box line covers the refusal | left as is — the user: *"don't over complicate things for corner cases. users are not stupid. fail of some situation is fine, just be explicit and reasonable"* |
| 3 | `web/trajectory.md` § 4 did not list a failed poll on the status line | fixed — "a poll that failed (until the next poll is answered)" |

Untested: the status line across polls — an outcome test would lift more of the page into node (the lifted-harness item
in the plan).

## The transport example notebook — the user's revision

The revision (`transport-junction-by-hand-rev8.ipynb`) was examined for its science, notation and text. The fixes the
user agreed:
1. Experiment B's grid-refinement cell before Experiment C's heading;
2. § 2's "next section on charge" → Section 4;
3. § 4's "step-4 cycle" named by what uses it;
4. § 6's doubled lead-in;
5. which η: § 3's the lead's; § 5's benchmarks take η_lead = η_device;
6. ε₁, ε₂ named in § 1, one ε symbol;
7. "contact sites";
8. a code comment;
9. Part III imports what it uses;
10. (10–12) Part III: the results through `postprocess.read_transport_data` from `<label>.transport.nc`, where it read
    each `.TBT.nc` with sisl and the `.transport.json` by key — the engine's matrices stay with sisl; the guide's
    Mulliken number, no *Reader validation* paragraph; the cell's `points_of` renamed `folders_with` (apart from
    `jobset.points.points_of`).

The four drawing cells tagged `plot`. Shipped as `molbuilder/data/examples/transport-junction-by-hand.ipynb`;
`engines/transport.md` § 1.3, *The notebook*, in place of the script that copied its code; `reading-results.md` § 6's
pointer. The final reader: the shipped notebook differs from the revision only by these fixes; Parts I–II's science
spot-checked; Part III's code true to `postprocess`, `transport/datafile.py` and `datafiles.md` § 9.1.

**Part III through the data file.** A calculation the person names: its runs listed by `postprocess.list_runs` — a
relaunched device's every attempt among them, each attempt's voltages compared with each other alone — and each point's
transmission, G and current, the I–V and the bias treatment read from the data file. The old notebook listed `run-0`
only: for the sweep, where the transmission had taken `run-1`'s Hamiltonian (`.gathered-from: T.TS.HSX <-
04_device/run-1/v0`); for the single voltage, `run-0` of `run-0`–`run-2`.

**The tests.**
- `tests/test_vibration_frames_notebook_e2e.py`, the change test: η split in two, the new SCF message, the notebook
  table's four failure examples, each stopping at the check it names, the runner printing the failing check's line;
  the `eta_lead = 2e-3` row also expects the skip line.
- `tests/test_transport_on_a_real_junction_e2e.py::test_the_example_notebook_reads_the_calculation_a_person_names`:
  Part III run whole on the hydrogen chain's sweep, its frame set and its single-voltage calculation; its device's point
  list sees the run-0-only gap. It replaces `tests/test_transport_notebook_reads_every_point.py`, deleted: its empty
  folder layouts cannot be opened by `list_runs`.

## Tally

Round 1: 31 findings in = 26 fixed + 0 accepted + 3 later + 2 left as is + 0 not a defect.
Round 2: 30 in = 27 fixed + 1 accepted + 1 later + 1 left as is + 0 not a defect.
The reader of the last fixes: 9 in = 6 fixed + 0 accepted + 3 later + 0 left as is + 0 not a defect.
The final reader: 7 in = 6 fixed + 0 accepted + 1 later + 0 left as is + 0 not a defect.
The closing reader: 3 in = 2 fixed + 0 accepted + 0 later + 1 left as is + 0 not a defect.

## Checked

- `compare_head.py` on the project's runs: the same answers on 57,829 lines.
- Bundles: all three built, their 136 members each imported alone.
- Fast suite: 7819 passed.
- `tests/test_vibration_frames_notebook_e2e.py`: 19 passed.
- The real-junction Part III test: 3 passed, and seen to catch the run-0-only gap.
- The full end-to-end suite, each file as the runner places it: 992 passed, 7 skipped (no NVIDIA GPU here), before the final reader's fixes; after them `tests/test_envs_install.py` and `tests/test_vibration_frames_notebook_e2e.py` again.
- The never-started row fails on 2.106.0 at its assertion; the unequal-broadening row tells the shipped notebook from one with its skip removed.
