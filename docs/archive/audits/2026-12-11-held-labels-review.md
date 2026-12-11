# Review record — 2.106.0, `frozen_for_spectrum` and the structure module as the one door to every label (plan § 1)

**Role:** record · **Domain:** model · **Date:** 2026-12-11

What the release is: [`process/changelog.md`](?doc=process/changelog.md), its 2.106.0 row. The contract:
[`model/structure-annotations.md`](?doc=model/structure-annotations.md) § 2–3;
[`model/structure.md`](?doc=model/structure.md) (*the one-object rule*, § 2.2b);
[`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 6;
[`engines/vibration.md`](?doc=engines/vibration.md) § 2.3–2.3a; [`engines/overview.md`](?doc=engines/overview.md) § 3;
[`web/molview.md`](?doc=web/molview.md) § 6.6; [`execution/architecture.md`](?doc=execution/architecture.md) § 3.2–3.3.

The user's decisions in this release, in order:
- 2026-12-09: *"if we have vibration to honor both frozen_atoms and a special label for any additional constrain of
  fixed atoms, all the information is reserved throughout the process"* — the second held label.
- 2026-12-10: *"make sure UI support for the additional reserved label is built too"*; the contract, "Yes, build it".
- Round 1: the result's view names each label's share — "Build it"; one door for which atoms a kind holds — "Go".
- *"the .xyz+.json structure is a fully independent module and its api should be the single method to operate on
  meta data and real data. discipline your code, and fix the problems including the contracts/documents"*;
  *"read and write"*; *"fix all"* (the merge and the four older label writers);
  *"of course these violations should be addressed otherwise they will be used as … justification pattern for
  another … violation"* (transport's hand reads); *"make sure structure module's reading is correct by itself, and
  check if there are performance/data sync problem"*; *"consolidate, and fix it"*.
- *"did we treat frozen_atom label with a special api or just treated it as a normal label through the same public
  api?"* → *"go ahead, make sure you follow framework, modularized design and unified api principle"*: no label a
  door of its own — `Structure.frozen_atoms`, `frozen_for_spectrum`, `getFrozen`, `molstruct.frozen_atoms(payload)`
  removed.
- *"see what they are testing - are they testing the module or they are using module to test something else. the
  discipline should apply accordingly"* — tests OF the module may write its store; tests USING it go through its
  doors.
- Round 2: the constructor's `regions=` is a door ("A door"); "Go" to all.

Lessons, in the user's words: *"you … keep breaking basic rules explicitly gave to you"* — the one-object rule was in
the contract and in memory, and the first build still read payloads by hand, matched function names with `getattr`,
added a flag beside the door it had just made, and called transport's hand reads "the module's API". A violation
left standing becomes the justification for the next one: it is fixed, never cited.

## Round 1 — four readers (correctness, one-home, pages, notes-and-tests)

| # | finding | verdict |
|---|---|---|
| 1 | PySCF's checks said the held set twice; the changelog's "newly says" false | fixed — the shares open the existing line |
| 2 | the Vibration tab's hint named `frozen_atoms` alone | fixed |
| 3 | prep's progress-log seed wrote `frozen_atoms` for a vibration; which atoms a kind holds decided in four places | fixed — the kind table's one fact, `holds_for_spectrum`; every place asks the structure's one rule with it |
| 4 | the result's view promised each label's share and built nothing | fixed — built (the user's choice): `held_said`, the run summary |
| 5 | § 5.8's worked example printed the old line; the wording read badly | fixed — *N atom(s) held (shares): atoms*; the example re-run |
| 6 | `engines/overview.md` § 3, the merge rule (`web-api.md`, `tabs.md`), MolView's "own two" ×3, § 6.6's "nothing in the viewer", the datafiles/vibration/optical-response/siesta/template/structure-annotations lines, "the `relax` call", the plan's kind-table phrase, the changelog's missing items | fixed |
| 7 | the share phrase built twice; two setters with one body; `ui.js` listing the held labels again; stale comments; `molstruct.__all__` | fixed (and later superseded by the redesign below) |
| 8 | the data-file test bypassed the result's reader and writer; the restore test rebuilt the finish by hand | fixed — through `write_spectra_data`/`SpectraResults` on the carried CO₂; the restore by a real SIESTA run (below) |
| 9 | untested: the merge's spelling, the banner, `$freeze`, the progress log, `xv2xyz`, the record comparison, the result view | fixed — tests added |

## The redesign — the structure module the one door (the user, after round 1)

| what was wrong | what was done |
|---|---|
| payload reads by hand (`molstruct.frozen_atoms`, `held_in_spectrum(payload)`, `_labelled`); `getattr` on a name in the kind table; a bool flag on the data files | one rule in `structure.py` (`held_atoms(for_spectrum=)`, of a dict `held_atoms_in`); the kind table states `holds_for_spectrum` and touches no structure |
| label writes outside the module: the merge's renaming, the generator's `name#`, the electrode swap, the reuse comparison, the selection route | `set_label`, `relabelled`, `labels_apart_from`, `labels_only`; the constructor's store validated by the one reader |
| label reads outside the module: transport (sort, TranSIESTA deck, compose, record, tbtnc, reuse, wizard), the lead checks, selection, the merge, the result reader, `xv2xyz`, a record's `regions` in compose | `label`, `labels`, of a dict `labels_in` |
| `frozen_atoms` and `frozen_for_spectrum` with doors of their own (read, write, constructor argument, the install trick, `replace`'s workaround; `getFrozen`) | removed; read and written as every label; their meaning one rule |
| tests using a structure for something else touching the store | through the doors; tests of the module itself unchanged |

## Round 2 — five new readers (correctness A and B, one-home, pages, notes-and-tests)

| # | finding | verdict |
|---|---|---|
| 1 | `structure.py` notes untrue (class docstring, `_label_indices`, `HELD_LABELS`'s pointer) | fixed |
| 2 | the label-name check twice; the "already a label" refusal in two wordings, one saying "edit .regions" | fixed — `_label_name`; one refusal |
| 3 | `held_atoms_of`/`labels_of` collided with `parse.contract.held_atoms_of` | fixed — `held_atoms_in`, `labels_in` |
| 4 | the constructor's `regions=` | accepted as a door (the user); stated in § 3 |
| 5 | the lead check asked transport's fact; the record comparison hard-coded the vibration's | fixed — each takes `calculation` |
| 6 | the held check's messages spelled the label and said `/modify` | fixed — the constant; "the Molbuilder tab"; a visible change |
| 7 | `tools/make_example_runs.py` wrote `frozen_atoms` by hand | fixed |
| 8 | MolView's sentence typed `frozen_atoms` | fixed |
| 9 | field lists and notes naming `frozen_atoms` as a field, "designated reads", "/modify sidecar" | fixed |
| 10 | `architecture.md` § 3.2–3.3 lacked the kind's fact and the labels' doors | fixed |
| 11 | `web-api.md`: `held_said` unnamed; "own two" | fixed |
| 12 | § 3 lacked `held_labels_words`; the v7 history row; `validation.md` § 5; a transport notebook line; molview's sentence; § 13.3's colours row; `spectra.md` § 10 | fixed |
| 13 | transport's relation to `frozen_atoms` said three ways; the `held` definition wrong for a transport file; `vibration.md` § 5.8's row naming a notice no code gives | fixed |
| 14 | `held_atoms.toml`'s guard row checked text nothing writes | fixed |
| 15 | four cheap tests missing | fixed — added, each failing on 2.105.0 at its assertion |
| 16 | a helper's own held rule; a test name against the contract; stale notes; a citation | fixed |
| 17 | 52 hand reads/writes of `.regions` in tests using a structure | fixed |
| 18 | the electrode swap stores `R-electrode` first | left as is — the same mapping; nothing reads the order |

## The reader of the last fixes

All seventeen round-2 fixes right; seven leftovers of the same slips, one line away.

| # | finding | verdict |
|---|---|---|
| 1 | the bulk move skipped, by file name, two tests using a structure (`test_structure_save_endpoint.py`, a MolView export test) | fixed — `label`/`labels` |
| 2 | two lead-check messages typed `frozen_atoms` (`validation/sidecar.py`, `transport/wizard.py`) | fixed — the constant |
| 3 | the renamed test's message said "answered from a copy" | fixed — "the read was stale" |
| 4 | `structure.py`: held labels called attributes; "two attributes" listing one; "modify-tab" | fixed |
| 5 | the changelog missed *the Molbuilder tab* for */modify* | fixed |
| 6 | `architecture.md` § 3.2's row lacked `held_labels_words` and the constructor door | fixed |
| 7 | `vibration.md` § 10 mapped none of the held-label tests | fixed |
| 8 | the sidecar's pairing refusal said "re-export the sidecar from /modify" (the same slip, outside the brief) | fixed — "save the structure again from the Molbuilder tab" |

## The screen after the review — the structure's other data (the user, 2026-12-11)

*"you should screen the code and detect the read and write or access of the structure, module, overall, and make
sure we didn't miss any spots"*. Labels are clean everywhere. The same rule is broken, before this release, for the
structure's other data — its records read or built by hand, its box fields written past the validator, pages opening
the server's structure dict, a second XYZ reader. The person's decisions: its own release, 2.107.0, and one validated
box door; every finding is `plans/plan.md` § 1.

## Tally

Round 1: 26 findings in four readers' reports, grouped into the 9 rows above — fixed 26. The redesign: the user's.
Round 2: 18 rows — fixed 16, accepted 1 (the constructor a door), left as is 1.
The reader of the last fixes: 8 — fixed 8.
The screen: later — `plans/plan.md` § 1 (2.107.0), the person's.

## Tests — what pins each change, and where it fails on 2.105.0

| change | test | on 2.105.0 |
|---|---|---|
| the decks hold both labels, other kinds `frozen_atoms`; `$freeze`; the checks' shares | `tests/test_siesta_vibration_deck.py::test_a_vibration_holds_both_held_labels_and_every_other_kind_the_first` | fails at `Geometry.Constraints` / `FROZEN_INDICES_USER` |
| an atom in both labels held once | `::test_an_atom_in_both_held_labels_is_held_once` | fails at `Geometry.Constraints` |
| the restore through the real run | `tests/test_siesta_vibration_e2e.py::test_a_vibration_holding_both_held_labels_gives_each_back_on_its_atoms` | fails at the free atoms, `(0, 1)` |
| progress log, banner; optimization `frozen_atoms` alone | `tests/data/held_atoms.toml`, its last three rows | the two vibration rows fail at the log; the optimization row guards |
| the merge keeps both spellings | `tests/test_modify.py::test_append_leaves_the_reserved_frozen_label_spelled_as_it_is` | `frozen_for_spectrum` fails; `frozen_atoms` guards |
| the result's reader and data file | `tests/spectra/test_normal_modes.py::test_a_vibrations_result_holds_both_held_labels_and_its_data_file_says_so` | fails at the `held` column |
| the optical data file | `::test_a_vibrations_optical_data_file_marks_both_held_labels_held` | fails at the `held` column |
| the load's shares | `tests/spectra/test_blueprint.py::test_the_line_under_the_mode_box_is_served` | fails at `held_said` |
| the run summary | `tests/test_the_run_summary_names_each_held_label_e2e.py` | fails at the line (*2 / 1*) |
| the relaxation-record comparison by the new label | `tests/test_transport_on_a_real_junction_e2e.py::…[holds-more-by-the-spectrums-own-label]` | fails at the check's line |
| `xv2xyz` names each held label | `tests/test_siesta_optimization_run_e2e.py::test_xv2xyz_from_run_takes_what_the_run_declared` | fails at the summary |
| MolView: offered, toned, titled, typed | `tests/test_molview_mount.py` (five tests), `tests/test_molbuilder_e2e.py::test_loading_a_project_file_shows_its_atoms_and_its_labels` | fail at the list / tone / note |
| the label store's doors, the pair round trip, the held rule of a record | `tests/test_reserved_label_one_store.py` | new doors — a refusal by absence on 2.105.0, pinning nothing; the pair round trip guards |
| the redesign's moves (callers onto the doors) | the whole suites | guards — answers unchanged |
| untested | the held check's wording (*the frozen_atoms label*, *the Molbuilder tab*) | a note's words |
