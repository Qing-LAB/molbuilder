# F12 fix 50 (R3e3, the parsers one home each, 2.98.2) — the review

**Verdict: closed with 2.98.2.** `r2-7`'s parse items, one home each: every trajectory parser builds the one frozen
result (`parse.types.TrajectoryResult`), which travels beside a SIESTA vibration as `parse_types`; the settings a run's
record carries are the catalogue's citation tag's; four unread `FdfParams` fields deleted (the user's yes); one rule for
a run's targets, asked by both live readers; one Fortran exponent reader; the failure states derived once from the fatal
markers; one millisecond timestamp; one key list per run-record row, one envelope list for the sidecar, one series list
for the `.MD.nc`; the setup reader's catch the record's one rule; the SIESTA reader's two rules each a method.

The lessons: **a module that travels beside a job states every module it imports there** — two new imports worked only
because a neighbour brought the module in. And **restart the server the moment a `.py` lands while the person works**
— a server holding old modules beside new files on disk answered a vibration prep "No module named
'siesta_epsimg_reader'" (the user, 2026-12-05).

## Round 1 — 4 readers (correctness ×2, one-home, notes-and-tests)
Four readers: correctness A (CA), correctness B (CB), one-home (O), notes-and-tests (N). Explained to the user before any fix; the user: "Yes, apply them".

| id | finding | verdict |
|---|---|---|
| O-1 / CA-1 | `_run_ending` (the grammar) and `siesta_vibration` (`parse_types`) import beside a job what their `TRAVELS_WITH` does not list | fixed — both listed; `_run_ending`'s docstring names the grammar |
| O-4 | the SIESTA reader's `now()` filters its targets itself | fixed — asks `keys.targets_of` (imported two ways, `keys` in its `TRAVELS_WITH`); same answer measured |
| O-5 | `contract.level_of_theory_keys()`, one caller that drops what it returns | fixed — folded into `contract_fields_of` |
| O-3 | `persist.utc_iso` called "the one spelling" beside `runrecord.stamp` | fixed — says what it spells, to the millisecond, and that a run's records are `runrecord.stamp`'s; named in `parse.md` § 2 and `running-a-job.md`'s `last_change_at` row |
| O-6 | `FAILED_STATES` not in the chapter | fixed — `parse.md` § 2b |
| O-2 / N-2 | `design.md` puts `TrajectoryResult` at L1 and says every parser returns it | fixed — two rows, `Frame` L1, `TrajectoryResult` L2, "every trajectory parser" |
| N-1 / CA-2 | `parse.md` § 4's package tree names the deleted conversion | fixed |
| N-3 / CB-1 / O-7 | `fdf.py`'s comment names the deleted `xc` | fixed |
| N-4 / CB-2 | `contract.py`'s "the list above" | fixed — "apart from the level of theory" |
| N-5 / O-7 / CA-2 | notes naming the deleted class (`siesta.py`, `molwatch.py`, `siesta_mdnc.py`, the trajectory inspector's template and script); an empty heading in `job.py`; a dated history clause in `keys.py` | fixed — the trajectory inspector's browser test run (56 passed) |
| N-7 | `watch parse --help`: "run reading" | fixed — "its trajectory -- frames, energies, how the run ended" |
| N-6 | `design.md:300`, a dated decision row naming `Trajectory` | left as is — a decision record, history |
| N (untested) | a `D`/`d` exponent reads; nothing tests it | left as is — nothing shows SIESTA writes one; dropped from the visible changes |
| N (untested) | the contract's key order unstated and untested | accepted — a visible change for the changelog: the catalogue's order, the electronic state last |
| N (untested) | the monitor's staged targets | not a defect — the same answer on every stage the monitor passes, measured; nothing to pin |
| N (untested) | `setup.py`'s narrowed catch | not a defect — only an injected reader defect reaches it |

Tally (counted from the table): 16 rows — fixed 11, left as is 2, accepted 1, not a defect 2.

## Round 2 — 2 new readers (correctness, discipline and notes)
Two new readers: correctness (C, no code defect), discipline and notes (D). Explained to the user before any fix; the user: "Yes, apply them".

| id | finding | verdict |
|---|---|---|
| C-1 / D-4 | the planned changelog text: "the electronic state last" in a recorded contract — only `net_charge` is last there; the vibration check's differences end with the state | fixed — the changelog says each as measured |
| D-1 | `contract._force_tolerance_of` and `parse.md` § 5b.1 restate the targets rule, wrongly ("a single-stage molwatch header" is flat) | fixed — both point at `keys.targets_of` |
| D-2 | `design.md`: "four core types" over five rows | fixed — the `TrajectoryResult` row dropped; the flow sentence names it |
| D-3 | the trajectory inspector's comment: the targets' source and a hint the page does not draw | fixed — the watch answer's `targets`, hidden when none; the inspector's browser test run |
| D-5 | shared code names a kind: `select(…, citation="transport")` | fixed — `citation=True`, the same 16 items |
| D-6 | the citation marker's chapter does not name its new reader | fixed — `template.md` |
| D-7 | the 17 settings still listed by hand in `parse.md` § 5b and `siesta_contract`'s docstring | fixed — the groups kept, the list the catalogue's |
| D-8 | `siesta_reader`'s docstring import list | fixed |
| D-9 | blank lines in `xyz.py`; `TrajectoryResult` "from an engine .out / .log" | fixed |

Tally (counted from the table): 9 rows — fixed 9.

## The last reader — 1 new (notes and tests, round 2's fixes)
Explained to the user before any fix; the user: "Yes, apply and continue".

| id | finding | verdict |
|---|---|---|
| L-1 | `contract.py`: the k-point mesh "apart from the level of theory" — the chapter compares it as part of it, by its own rule | fixed — "apart from the rest of the level of theory" |
| L-2 | the trajectory inspector's comment names only the targets as the band's source | fixed — and the run's SCF criteria |
| L-3 | nothing would catch the SCF settings leaking into the vibration check's comparison | fixed — `tests/parse/test_contract.py::test_the_scf_settings_are_no_level_of_theory` (a guard: passes on 2.98.1 too) |

Tally (counted from the table): 3 rows — fixed 3.
