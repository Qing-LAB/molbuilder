# The person's word, read again against the code at 2.116.1

2026-12-24. The plan's section *The person's word — a choice only the person can make* held 17 items after the
consolidation of 2026-12-17. Each was read again against the code and the documents at 2.116.1, to settle them. The
person: "let's clean up/finish #2. investigate first and update the plan accordingly, consolidate and archive as
needed, then we settle a plan to finish this". All 17 still hold as written, with three corrections:

- The two test-style items, tests that lift a page's functions and tests importing `modify`'s own names, are not
  the person's choice: which tests exist is the developer's call, unasked (the person's rule). They move to the plan's
  *Inside*, as one item.
- K2660-18 carried the `largest_move` / `largest_move_ang` name stem as part of the choice. The person dropped that
  half on 2026-12-17 (`V1.md` row 26b, *DROP?*, "Drop them all"), and the two names are two quantities, not one: Å
  per amu½·Å per unit of the coordinate, and Å at the outer node. The clause goes.
- K2660-18's force names are not loose: the steps data file names its variables `_ev_per_ang` (`stepsdata.py`
  l. 116, 187, which maps the record's `force_tolerance_ev_ang` into its `force_tolerance_ev_per_ang`, l. 365–366);
  the run records name theirs `_ev_ang` (`parse/contract.py` l. 237, 366); the reading guide shows the two as one
  figure (`engines/optimization-postprocessing.md` l. 92–94).

| # | item | state at 2.116.1 | evidence | recommended |
|---|---|---|---|---|
| 1 | a shipped example with a refinement stage | holds | `data/examples/vibration-frames-run/` carries CO₂ and methanol, one stage each | decided after the next Sol run, CO₂'s *Refine Raman* at 20 eV: if its files are small enough to ship, it is the example; no run of its own |
| 2 | CO₂'s active stretch at 10 Ry vs 3 Ry | holds | `science/vibrational-optical-response.md` l. 1067, 1081–1087 | run it, with the Sol batch (CO₂ is small) |
| 3 | tests lifting a page's functions | holds: 38 lifts, 7 test files and `support/spectra_page.py` | `grep lifted( tests/` | not the person's: to *Inside* |
| 4 | tests importing `modify`'s own names | holds: 5 test files | `test_cell`, `test_modify`, `test_seam`, `test_fcc_cell_shapes`, `test_add_slab` | not the person's: to *Inside*, with 3 |
| 5 | a host missing Chromium's libraries | holds | `envs/_cli.py` l. 248 (doctor) and 587 (bootstrap) print a failed check's first 8 lines; the recipe's *This machine has to provide* only in install's summary, l. 1476 | yes: a failed check also names what the machine has to provide, through the one function install's summary uses |
| 6 | Task setup § 7.2's *Restart files carried between runs* | holds | `task-setup/viewer.js` l. 3256; `web/task-setup.md` l. 1200; `execution/job-system.md` *Four words*: "*copied* is said of files" | *Restart files copied between runs* |
| 7 | the contract-discipline plugin made public | holds: `Qing-LAB/claude-plugins` is private | `gh repo view` | the person's; nothing molbuilder does depends on it |
| 8 | the polarizability table | holds: one light direction fixed before the run | `engines/vibration.md` § 5.11 | keep one direction: the whole table is six optical calls a geometry, about 12 h a geometry on AuBDTAu, and a junction's light direction is the experiment's; close |
| 9 | skip the modes symmetry forbids | holds: no symmetry species found | `engines/vibration.md` § 5.11 | drop: its own design says it saves nothing on a junction, and the coarse Raman stage shows a molecule's near-zero modes |
| 10 | the snapshot set's bond-check sentence | holds | `vibration.py` l. 774: "the {frames or snapshots} leave the harmonic picture there", whatever their count | yes: the sentence says how many leave it (*in 4 of 512 snapshots*) |
| 11 | `envs/recipes.py`'s comment on ASE | holds | l. 1556–1558: ASE for "a monitor reader of a run's files"; `monitor.py` imports the standard library alone (l. 78–95) | correct the comment |
| 12 | the catalogue's `required` key | holds: no catalogue item declares it | read in `template.py` l. 1288, 1366, 1459, 2435; served in `web/blueprints/_shared.py` l. 775–779; `engines/template.md` l. 634 | delete the key, its reader and its row: code for no item |
| 13 | a failed selection filter says nothing | holds | `lib/molview/model-jobs.js` `resolveFilter` answers `null` on any failure, on purpose, pointing at § 6.9; the panel's line speaks only on an answer (`stores.js` `applyFilter`) | yes: the filter panel's line says why it failed, in the server's words; § 6.9 says a read's failure is said where it was asked |
| 14 | two meanings of *Unsaved* on one page | holds | MolView's badge *Unsaved changes* (`lib/molview/ui.js` l. 1116): work the timeline does not hold yet (`model.uncommitted`, also read by `projects/parser.js` l. 66 and `modify/viewer.js` l. 255); the Save readout *Unsaved — Target: …* (`modify/structure/save.js` l. 211): the file | *Unsaved* keeps the file's meaning; the badge says *Not on the timeline yet* |
| 15 | pasted XYZ text with a blank first line | holds | `workingcopy_structure.py` l. 561–572 judges the format by the first non-blank line; `structure.py` l. 2395–2405 reads with ASE's extxyz, which takes the blank line for the count, and answers *XYZ holds no frames* | read it: the reader skips the leading blank lines, as the detector does |
| 16 | TeX markup in a help reference | holds: 7 of 110 titles carry TeX marks (`---`, `--`, ``` `` ''' ```, `$_{20}$`), 15 author fields TeX accents, the first author shown | `references._clean` l. 80–82 strips braces only | render them in `_clean`, the one door, every entry of the bibliography checked by a test |
| 17 | the largest force's two names | holds, and is consistent per file kind (above) | above | keep both; close: a rename changes a written file's key, and the guide already says they are one figure |

## The person's decision

2026-12-24: "accept all" — every recommendation above as it stands. The plugin repository stays private ("we should
make it stay private"). So: items 5, 6, 10–16 are 2.116.2 (the plan's *What runs next*); items 1 and 2 join *Only the
person's Sol runs can show*; items 7, 8, 9 and 17 are closed — the plugin private, one light direction fixed before
the run, no symmetry skip, both force names kept; items 3 and 4 are in *Inside*.
