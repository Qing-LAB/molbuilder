# F12 fix 38 (the vibration notebook and documents, 2.94.0) — the review

**Verdict: closed with 2.94.0.** R3d2d's fifth part ([`plans/plan.md`](?doc=plans/plan.md) § 1): the vibration module
explained by its notebook on two real runs, every API, design and consideration; the eight vibration chapters current and
plain, with runnable examples and diagrams; a script's export.

The lessons: **a fix is where the next defect comes from** — most of round 2's findings were round 1's own fixes: a
message reworded in the code and still quoted the old way in the contract, a reason moved out of one section and pointed
to from both ends, a table moved to the science chapter and still pointed to where it stood; five readers found the
quote. **A wording changed by a script misses the spellings it was not shown**: the section-notation sweep missed the
forms split over a line (round 2) and the forms written without "§" (the discipline reader). **Two copies of one
composition already disagree**: the Results tab's route and the script door each composed the export, and a script
naming run-0 exported run-1; the user's answer — *the run the path names* — and one composition for every surface.

## The user's decisions

- 2026-11-30: *"add the notebook update to the plan, we need always synced notebook to explain all the design api and
  considerations involving the vibration module"*; *"make sure api and contract of documents are correctly updated and
  scientific documents are also up to date, with no jargon and clear language/example/enriched diagram"*; *"Add the
  script export (Recommended)"*; *"Add the diagram test (Recommended)"*; *"Mode's = zero-point amplitude
  (Recommended)"*; *"Fix all, move plans out (Recommended)"*.
- 2026-12-01: each round's fixes — *"Yes, fix all (Recommended)"* (round 1, round 2 with the notation everywhere, the
  full-text readers'); *"The run the path names (Recommended)"*.
- **Mine, said to the user**: the methanol made again with Raman on; the 500 Ry CO₂ carried at the default step with its
  description and force-constant deck; the version 2.94.0 by the rule (a script's export is something a person could not
  do before); the command's `--bundle` kept the calculation's folder (the eight verbs' one option).

## What was built

**The carried runs**, made down the road by `tools/make_example_runs.py` (`--only runs|carry|notebooks`): a PySCF
methanol — infrared, Raman by finite differences, the orbital probe on every mode — and a SIESTA CO₂ at 500 Ry, the
carbon held, with its optical calls, carried as its result files, description, force-constant deck and each folder's own
record (`engines/vibration-frames.md` § 6.1). **The export from a script**: `postprocess.export(calculation, to, *,
fmt="netcdf", **asks)`; one composition, `calculation_export.asked_export`, for the command, the script door and the
Results tab's route; one writer on disk, `export_into`; every ask from the export's table, an unknown one refused with
the close name at every door; `said` a tuple of sentences; each ask named as its caller wrote it (`kind_table.ExportAsk.box`
the page's label); a vibration's export of the run the path names (`spectra.export.result_path(calc, folder)`).
**Words**: `Mode.displacement`/`displaced(zero_point_amplitudes=…)`; `raman_step_words` refusing a bad rule
(`vibration._raman_step_fraction`); a frame set's provenance (`vibration_frames.TRANSPORT_CANNOT_CITE`), the steps file's
absence, `read_steps`' refusal on a results-only copy (`runs.steps_at`), a structure copy's version — each plain.
**The notebook** `vibration-frames.ipynb`: Part A (A1–A13) every call of the vibration module, Part B (B1–B10) the motion
toolkit; 62 cells, 19 figures; every check an assert, each seen failing under a mutant (44 + the last fixes').
**The documents**: `engines/vibration.md`, `engines/vibration-frames.md`, `engines/vibration-postprocessing.md`,
`model/datafiles.md` § 5a and § 9, `web/spectra.md`, `science/vibrational-averaging.md`, `science/normal-modes.md`,
`science/vibrational-optical-response.md` rewritten — plain words, 1088 examples run on the carried runs, 56 diagrams,
new figures by `scripts/science_figures.py`, one home per fact; the section notation "§ 5.11, part N" everywhere (430+
places, documents, code notes and the descriptions written into new data files); their plans moved to
`archive/2026-12-01-vibration-designs-moved-out.md`. **Tests**: `tests/test_every_document_draws_e2e.py`,
`tests/test_a_scripts_export.py`, the git guard and the carried CO₂'s sameness in `tests/test_the_shipped_examples.py`,
`support/real_runs.carried`.

## Round 1 — seven readers (correctness, one-home, notes-and-tests, science, API, plain language A and B)
| group | verdict |
|---|---|
| the carried CO₂'s `.fdf` files ignored by `.gitignore` (serious) | fixed — an exception and a git guard test |
| the notebook not showing every call; `export(...).said` one string; `postprocess.export` short of the table's asks; a result file refused; `raman_step_words` never refusing; refusals in the command's spelling; a flaky comparison | fixed |
| CO₂ runs unnamed and mixed; "move together" for opposite stretches; frames counted two ways; wrong numbers (14.8 s "faster", 0.3 %, "two to nine", 1e-8, a four-hundredth); a warm mode drawn as one quantum; bare commands; undefined terms, long sentences, codes and history | fixed, chapter by chapter |
| facts in two homes (OH1–OH8, 20a–20hh, PB30) | fixed — one owner each |
| `@5` optical files said refused (PA18); the walk's `-sweep` names (PA30); VOR's own CO₂ example (PA16); reference dates | not a defect — the code reads `@5`; the code's names; the method chapter's example; citations' check dates |
| `activity_share` beside `share`; the command's `--bundle` taking a file; the catalogue's help quoting a box label | later — the baseline review |

## Round 2 — nine new readers (correctness, pages, one-home, notes-and-tests, science, API, plain language A1, A2, B)

About 60 distinct findings (78 raw), nearly all on round 1's own fixes. **Fixed**, every one: the old steps note quoted;
the Raman step's reason pointed to from both ends; two pointers to a table moved away; a cost claim (*about a sixth of
the whole Hessian's*); a diagram's two nodes sharing a name; the notebook's mixing (η² = 0.5 %, η ≈ 7 %) and photon
(one quantum 0.042 eV; the mode then holds 0.063 eV); one name per quantity (*the even part's share*, η, `s`); a person's
own run `run-<n>`; a carried stage folder without its record; an export onto a file; the route's misspelled ask without
its close name; the notation over a line break; three missing tests. **Not a defect**: `web/spectra.md`'s dated
decision credits.

## The full-text readers (three) and the discipline reader

About 30 distinct findings. **Fixed**: the export composed twice, the route and the script disagreeing on which run
(the user's decision, *the run the path names*, and one composition); the notation written without "§"; which step
writes the result during a SIESTA run; the relaxation `warning` key; a CO₂ run misnamed; "a view is never stored"; a
call refused if copied; two ranges; the option spelling twice; six hand copies of a carried run; the help's file lists;
the carried CO₂'s sameness unheld; an off-road test input; the figure script's constant parameters. **Later, the user's
question at the baseline review**: whether older result files (schemas 15–17, `jobset migrate`'s folds) and older frame
sets are still read.

## The reader of the last fixes

Five findings, fixed: the run rule scoped to a vibration (a transport's or an optimization's export is the whole
calculation); the export's per-kind pointers; three test notes. **The reader of the final edits** confirmed them and
found five trivial ones — a bare command in the optimization guide, the vibration export's folder name, two wordings, a
test's name — and that a vibration export's steps file holds every run's steps; applied as it worded them, checked by the
lead (the tests and both chapters' examples).

## Later — in the plan

- The baseline review of the vibration area: `activity_share` beside `share`; `Probe.at().said`'s "frames" for nodes;
  `share_words` and 0.01; `u_vib_eh` declared and never written; `activity_classes`' typing; the snapshot line's
  wording; the Raman step's shape judged in three layers; the catalogue's help quoting a box label; the spectra
  blueprint's "ARTIFACT reader" docstring; `core.js`'s internal wording and its route list; `with_frequency_scale`
  taking `True` and a string; `displaced` with a non-number; the width refusal's equal numbers; `read_raman_data` on a
  file that is no view; a PySCF result's partition unchecked; VF § 9.1's `s` for other quantities; the `.gitignore`
  exception re-including notebook checkpoints; the command's `--bundle` and a file inside a calculation (the person's
  choice); bare commands left in `transport.md`, `siesta.md` and `pyscf.md`; the user's question on older files.
- The vibration chapters' open designs: `archive/2026-12-01-vibration-designs-moved-out.md`, each a row in the plan.
