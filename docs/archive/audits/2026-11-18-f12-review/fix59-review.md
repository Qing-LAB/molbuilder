# F12 fix 59 (plan § 4a, a calculation kind's own tiers, 2.101.0) — the review

**Verdict: closed with 2.101.0.** A pair of the kind table may name its own tiers (`presets`); one door,
`jobset.ladder.tiers_of`, answers the tiers a calculation is offered (its own, none for a pair with a ladder of its own,
else the engine's), each checked as resolved; one rule, `jobset.ladder.fresh_varies`, gives the columns a fresh
description starts with (the stages' overrides, then the keys of its tiers), for `molbuilder describe`, transport's
describe and the parameter tabs' hand-over. A SIESTA vibration's tiers set its optical cutoff, 5 / 10 / 20 eV; the
cutoff and the optical resolution are in eV (defaults 20 eV, 0.027 eV); a setting that takes no effect under its row's
values is greyed in the stage table, by the form's own rule (`formSchema.takesEffect`); the column picker is grouped by
card. The person's words (2026-12-06): "this should be a framework level support - i don't want a patch"; the
decisions: the tiers 5 / 10 / 20 eV, the default 20 eV, one starting-columns rule for every kind, a setting with no
effect greyed with its column kept. The decisions on the round (2026-12-07): fix all; the shipped CO₂ example made
again at the new cutoff after the person's SIESTA job, as its own release (2.101.1).

The lessons: **a state set only as an attribute is not shown** — the page locked the cell and marked it, the test read
the marks the same code set, and nothing faded it; a test of a look reads the look (`getComputedStyle`). **A rule moved
to serve a new caller lives on its door's floor** — the starting-columns rule needs the tier door (floor 3), so it
lives beside it, not in `task` (floor 2), where it reached up.

## Round 1 — 4 readers (correctness, one home, pages, notes and tests)
Correctness (C), one home (O), pages (P), notes and tests (N). Explained to the person before any fix.

| id | finding | verdict |
|---|---|---|
| P-1 | a greyed cell did not look greyed: the Raman-off cutoff cell was disabled and marked `data-inactive`, but no style read the mark, so it looked like an editable empty cell; the browser test read the marks, not the look | fixed — the inactive cell takes the foreign column's fade (`task-setup/style.css`, "greyed the same way", `task-setup.md` § 5); `test_task_setup_vibration_e2e.py` reads the computed opacity, seen failing at it with the rule removed |
| P-2 | each preset entry names what it sets (about 150 characters on an optimization), and a closed menu is as wide as its widest entry: the value cells pushed behind a sideways scroll | fixed — `.ts-preset` capped by `--ts-preset-max` (`lib/tokens.css`); the open list shows each entry whole. No suite test; measured in the browser check |
| N-1 | `vibration.md` § 3.1 and the science chapter's § 3.1a said "a molecule's coarse tier is set above its gap", as if molbuilder raised it; "there" pointed at the wrong chapter | fixed — said as the person's choice: on a molecule a stage takes a tier above its gap, CO₂'s 8.4 eV above the coarse 5 eV, linked to the science chapter's § 3.1a |
| C-1 / O-1 | `task.fresh_varies` (floor 2, L1) imported `jobset.ladder` (floor 3, L2) | fixed — moved to `jobset.ladder.fresh_varies`, beside `tiers_of`; its three callers and five chapters follow; `architecture.md` § 2.1's floor 3 and § 3.2's table name both |
| O-5 / C-2 / N-13c | the tier-table naming spelt twice in `ladder.py`, only the pair's checked against the vocabulary; a misspelt item a bare `KeyError` naming no pair; the clause "is no setting of this engine" missing "which" | fixed — one helper (`_named_tiers`) for both tables, each checked against the vocabulary and refused naming where; a misspelt item refused as a `KindTableError` naming pair, tier and item. No test: only a developer declaring a table meets it |
| O-6 | "a pair with a ladder of its own is offered no engine tiers" checked twice (`tiers_of`, the `--stage-strategy` refusal) | left as is — both read the one fact, `pair.ladder`, for different consequences: an empty menu, a refused CLI option |
| O-2 / C-3 / N-4 | `web-api.md`'s presets row described the removed filter; the columns row did not name `cards` | fixed — the presets row restated (the one door; own, none, the engine's; refused, never filtered); the columns row names the item records and `cards` |
| O-3 / C-5 / N-3 | `stages.md` § 1.1a, § 1.2 and § 4 R3 kept the retired rule ("the default selection is a group…"; `tightens` set only where `tuning.md` § 2 gives a table) | fixed — restated from § 1.3 (the starting columns are the tiers' keys; `group` is the card); R3 adds a kind's own tiers |
| O-4 / P-3 / N-5 | `form-schema.md` § 1.1 listed the item record without `card`, `active_when`, `active_words`; § 3 lacked `takesEffect`; the script's header counted nine calls | fixed — § 1.1 names the three; § 3, "The eleven calls", has a `takesEffect` row; the header says eleven |
| O-7 | `template.md` § 8 restated the starting-columns rule in part (the tiers' keys only) | fixed — the row points at the one rule, `jobset.ladder.fresh_varies` |
| O-8 / P-3 / N-9 | `viewer.js`'s notes named `engine_tiers` as the presets' source and the removed filter as why transport has no menu; `form-schema.js`'s note on `same` sat above `takesEffect` | fixed — the notes cite `tiers_of`; `takesEffect` placed before `same`'s note |
| O-9 / N-7 | `task-setup.md` § 5 quoted hover words the cell does not show | fixed — quotes the record's `active_words` |
| O-10 / N-12 | the kind table's header and `kind_table.py`'s docstring omitted `presets`; `architecture.md`'s floor 3 and § 3.2 table omitted the new door | fixed |
| O-11 | a history note in the hand-over's comment; `own` and `mine` two words for "the pair's" | fixed — the note says why; `pair_presets`, `pair_record` |
| C-4 | the presets route's docstring said every tier is the shipped ladder's | fixed — "else the engine's, which the engine's shipped ladder is built from" |
| N-2 | the hand-over's proposed columns (the Spectrum tab's Send) untested | fixed — `test_the_handover_carries_the_proposed_ladder` asserts `proposed_varies`; the SIESTA vibration ×2 and optimization rows fail on 2.100.2 at the assertion (`[]`); PySCF vibration a guard |
| N-6 | `vibration.md`'s disk cost gave the old default's 0.8 MB, 96 MB | fixed — 383.4 KiB, 45.3 MiB |
| N-8 | the cutoff's help gave estimated times as measured | fixed — 8.1 h measured, the rest "estimated from the pairs each counts" |
| N-10 | "(below)" for figures stated above | fixed |
| N-11 | the changelog draft: `20 eV` where the deck writes `20.0 eV`; the Checked placeholder | fixed — `20.0 eV`; Checked filled at the close |
| N-13 | a test comment calling a template value a stage's preset; PySCF's seven called relaxation settings (one is its SCF tolerance) | fixed |
| N (untested) | a later stage with a lower cutoff noted, untested | fixed — `_TIERED` row `("optical_energy_max", 5.0, 20.0, "vibration")`, the loosening test fails on 2.100.2 at the assertion; the tightening row a guard |
| N (untested) | a fresh PySCF optimization's seven columns, untested | fixed — `_FRESH_COLUMNS` row; fails on 2.100.2 at the assertion (`()`) |
| N (optional) | a fast test of the columns route's `cards` | left as is — the browser test reads the picker's groups, which come from it |
| P / C (for the person) | the picker's last group, *Run card*, holds only *Start from* | left as is — the catalogue's card for `restart` |
| C / brief (known) | the shipped CO₂ example's 3.0 and 0.002, written in Ry, now read as eV | later — 2.101.1, made again after the person's SIESTA job, the chapters' CO₂ numbers regenerated (the person, 2026-12-07) |
| P (for the person) | a default SIESTA vibration (Raman off) opens with its one column greyed | not a defect — the person's decision, `task-setup.md` § 5 |
| N (could not check) | whether the cutoff's move to basic changes `spectra.md`'s list | not a defect — the list names the Raman card's settings, no basic or advanced order |

Tally (counted from the table): 28 rows — fixed 22, left as is 3, later 1, not a defect 2.

## The reader of the fixes — 1 reader (notes and tests)

| id | finding | verdict |
|---|---|---|
| R-1 | the columns a table opened from a Send starts with untested: the folder's proposal copies `proposed_varies`, and with that copy blanked every hand-over test passed | fixed — `test_the_handover_carries_the_proposed_ladder` reads the folder's proposal too (`handover-procedure.md` § 6); with the copy blanked its three rows with columns fail at that assertion, the PySCF row a guard |
| R-2 | `stages.md` § 1.1a: `group`'s "two honest jobs" left out the column picker's grouping | fixed — three jobs |
| R-3 | `form-schema.md` § 6, "Who uses it", left out Task setup | fixed — Task setup, `takesEffect` alone |
| R-4 | the changelog draft cited `handover-procedure.md` § 5 for a sentence in § 6 | fixed |
| R-5 | `tests/spectra/test_raman.py`'s note gave the old defaults (0.002 Ry, 3 Ry) | fixed — the run width named as near the default 0.027 eV, the default cutoff 20 eV |
| R-6 | `test_form_schema_help_refs_js.py` built the cutoff's field by hand as Ry, 3.0 | fixed — the unit and default read from the catalogue item it already loads |

Tally (counted from the table): 6 rows — fixed 6.

## Topic → test

| change | test | on 2.100.2 |
|---|---|---|
| a pair's own tiers; the presets door | `test_task_setup_tab.py::test_the_presets_are_offered_per_kind` | SIESTA and PySCF vibration rows fail at the assertion; transport a guard |
| a kind's tiers end at its default | `test_template_declarations.py::test_a_kinds_own_tiers_end_at_its_default` | a guard (ImportError) |
| the starting columns, `molbuilder describe` | `test_describe.py::test_a_fresh_description_starts_with_the_columns_its_tiers_change` | both optimizations and the SIESTA vibration fail at the assertion; PySCF vibration a guard |
| the starting columns, the hand-over and the folder's proposal | `test_task_setup_tab.py::test_the_handover_carries_the_proposed_ladder` | the SIESTA vibration ×2 and optimization rows fail at the assertion; PySCF vibration a guard; the proposal's copy fails at its own assertion with the copy blanked |
| the cutoff and resolution in eV in the deck | `test_siesta_vibration_deck.py::test_the_optical_cutoff_and_resolution_reach_the_deck_in_ev` | both rows fail at the assertion |
| the count line at the new defaults | `tests/data/prep_protocol.toml`, two rows | fail at the printed line |
| a later stage with a lower cutoff noted | `test_validation_across_stages.py` (the vibration row) | the loosening row fails at the assertion; the tightening row a guard |
| the cutoff column on Task setup, greyed with Raman off, the tiers' menu, the picker by card | `test_task_setup_vibration_e2e.py` | both rows fail at "the table has no cutoff column"; the opacity row fails at its assertion with the greying rule removed |
| the closed preset menu's width | none — measured in the browser check | untested |
| the tier door's refusal of a mis-declared table | none — only a developer declaring a table meets it | untested |
