**20 misses: 8 open items lost or incomplete, 5 placements in conflict, 7 text faults** (read-only check of `docs/plans/plan.md` against the old plan, V1–V6, the brief, the parts, the ledger and the vibration-designs file, 2026-12-17)

## What holds (no miss)

- **Counts.** V1–V6 parse to 389 rows: 102 DONE, 96 OPEN, 12 OBSOLETE, 63 DUPLICATE, 116 DROP?. Each report's tally line matches its own rows, and the plan's head matches them all.
- **OPEN rows.** Every one of the 96 OPEN rows' one-line text is in the plan verbatim, exactly once. No DONE, DROP?, DUPLICATE or OBSOLETE row's text is in the plan.
- **Sections.** Before the proof: 18 rows. Person's word: 20. Sol: 10. New science: 23. Features: 14. Inside: 11. Each row sits where its *where it belongs* names. I1-012 is the one judgement call: "after the finish line (the person's word: build it…)", placed under the person's word.
- **Assigned sources (check 2).** Every assigned row has a V row:
  - AFTER-SCIENCE 28/28, AFTER-SOL 13/13, AFTER-FEATURE 13/13, USER 10/10, USER-5t 7/7;
  - the vibration-designs file 48/48;
  - `foundby-part00` 86/86 and `foundby-part01` 88/88, matched by ledger line.
- **Old-plan bullets (check 1).** Every bullet and sub-bullet in *Open from shipped work*, § 1, § 2, § 4, *Waiting on the user*, *Open beside the finish line*, *After the finish line* and *Still the user's words* has a V row. The exception is § 3 (miss 2).
- **Unchanged sections.** *Rules in force*, *The finish line* and *How a release closes* are identical to the old plan.
- **Quotes.** The person's 2026-12-17 words were checked against the session transcript, and the carried quotes against the archives. One slip, in miss 15.

---

## A. Open items lost or incomplete

### 1. SIESTA's infrared and Raman against PySCF's on one molecule (§ 1ac's proofs 3a and 3b) is lost
- **Where it was.** Two places in the old plan's *After the finish line*: *Only the user's Sol runs can show* ("§ 1ac's proofs 3a and 3b") and *The vibration chapters' open designs* ("SIESTA's infrared and Raman against PySCF's on one molecule"). Also ledger I1-010/I1-011 and the designs file's VOR 1 / review-fixes S5.
- **Why it vanished: a circular DUPLICATE.** V3 marks VOR1 and RF-S5 DUPLICATE of I1-010/I1-011 ("in V4's slice"). V4 marks I1-010 and I1-011 DUPLICATE of the moved-out item ("V3's slice"), saying "Still not done … not Sol-only". Neither side is OPEN, and the plan holds it nowhere. `science/vibrational-optical-response.md:2043` still says "**Not compared**".
- **New plan should say**, under *New science, and the runs that would validate it*: "**proofs 3a/3b, water on both engines** — SIESTA's infrared and Raman against PySCF's, mode by mode and in rank (the Raman like-for-like rule is VOR § 3.2's). Not Sol-only: water in a box runs anywhere; the person's to run. *Owner:* VOR (*Not compared*)."

### 2. H-U6's residue: the L1 index is untrue, "left to the person", in no plan
- **Where it was.** Old plan § 3, bullet *One docs pass* ("H-U6 picks one layer scheme … the L1 index omits `runpoints`, `runrecord` and `joblist`"). § 3 was assigned to no reader; 2.110.2 took it.
- **What 2.110.2 left.** `audits/2026-12-17-r5-documents-sizes-gpu-review.md` l.33: "both kept (… three L1 imports into `runpoints` and two calls up a floor, left to the person)". Its other § 3 items closed (the record's table; the changelog's 2.110.2 row).
- **Still true today.**
  - `architecture.md` § 3 says "L1 is exactly the index below". `runfiles.py:1962`, `kind_table.py:542` and `kind_table.py:1207` (both index members) import `runpoints`, which is not in the index.
  - `parse/dirs/setup.py:136` (floor 1) imports `script_emit` (floor 3).
- **New plan should say**, under *The person's word*: "**the L1 index and the run's records** — three L1 modules import `runpoints`, outside the index, and floor 1 reaches `script_emit` once. Choice: add `runpoints` (with the run-ending reader) to the index, or say import depth is the floors' (`execution/architecture.md` § 2.1). *Owner:* `architecture.md` § 3."

### 3. Ledger *Found by* rows the extraction never took: the F2–F4 subsections, ll.127–425
- **Why they were missed.** The parts start at the first top-level *Found by* heading (l.1648). The `### Found by …` subsections inside F2 and F4 were skipped.
- **Ten rows there carry no closing word,** by the parts' own rule (owner-only and *left* rows count as unclosed: compare F0a-H3-7 "F9" and F0a-H1-7 "left 2.65.13", which are in part00):
  - F2-R-3 (l.133), F2-R-4 (134), F3-R-3 (143), F3-R-4 (144), F3-P (166);
  - F4-R2-F9 (321), D-REVIEW (342), F269-a (400), F268-b (422), F268-c (423).
- **Quick reading of each:**
  - F268-b is done: one `ParseWarning`, `parse/types.py:41`.
  - F3-R-4 and F3-P are probably done by F9/F12 (the real-junction e2e, the browser walk); not verified.
  - F3-R-3 is still so: `bench/result.py:263` `engine: str = ""  # "cpu" | "gpu"` holds the lane. DROP?-kind.
  - F2-R-4 is still so: `tests/data/restart_files.toml:134,144` pin `_mb_ending` spellings. DROP?-kind.
  - F268-c is still so (`runpoints.write_index(…, plan=)`); its own "nothing goes wrong on a road". DROP?-kind.
  - **F2-R-3 holds Sol work**: "a TBtrans run on GPUs, … a PySCF GPU run's script on a GPU node". This matches 2.110.2's *Untested*: "a GPU end to end (no NVIDIA GPU here)".
  - D-REVIEW, F4-R2-F9 and F269-a were not read.
- **New plan should say.** Each of the ten gets a verdict row. The likely net is a Sol bullet: "a GPU run end to end on Sol — TBtrans on GPUs, a PySCF GPU vibration's script, the SIESTA GPU build (F2-R-3; 2.110.2's *Untested*)". The DROP?-kind ones join the 116 list.

### 4. Half-closed *Found by* rows the parts' filter dropped
- **What was dropped.** Fourteen rows whose cell says *closed* for one half and *left* (or *owed*) for another (F3-M, F4-267-a…g, F268-c, F0a-H5-8, P1/R3/R4/S4, S9/S10, D-A7, X-PARSE, X-TMPL, X-EXEC, X-ENG, O-STATUS, O-TESTS, TA-ISOLATE). Three more say *owed to 2.67.12*, a release that never shipped: K2679-9, TA-8, TA-REWRITE.
- **Settled elsewhere.**
  - K2679-9's page half, TA-8's store and TA-REWRITE's page files were done in 2.70.2–2.70.10 (`archive/2026-11-18-plan-consolidation.md`, the F9 row).
  - F0a-H3-8's "move → F9" is done (`file_picker_roots` is gone); D-A7's `mode_frames` is gone.
  - Most other *left* halves carry their reason (DROP?-kind).
- **Two hold an owed check, never given a verdict:**
  - **X-ENG** (l.1932): "LEFT, said why: #6 PySCF's two atom literals and #16 the Makov–Payne script's formula — each a generated program only a real run proves (the user's to schedule)".
  - **O-TESTS** (l.1996): "found beside, for later: `mount.js` reads the card's floor with `parseFloat` from a `calc()` … the too-narrow refusal may never fire (one browser measurement owed); the suite's per-process sandboxes (`/tmp/molbuilder-suite-*`) left behind by every killed run". Both are still so: `lib/molview/mount.js:548`, `tests/conftest.py:84`.
- **New plan should say.** Verdict rows for these. X-ENG #6/#16 most likely goes to Sol (a real PySCF run with atom literals; a Makov–Payne run). The mount.js floor is one browser check, likely before the proof (the proof's browser walk). The sandboxes are likely DROP?.

### 5. Six *person's word* items do not say the choice
The reports put each choice in *where it belongs*; the plan copied only the one-line column. The section is titled "a choice only the person can make". Each bullet should end with its choice:
- **I1-012**: "Choice: build the whole polarizability table now that the cost is known, or keep one direction fixed before the run."
- **I1-037**: "Choice: keep it as after-the-finish-line science, or drop it."
- **VA3**: "Choice: whether the sentence adds how many snapshots pass the width (*in 4 of 512 snapshots*)."
- **K2698-9**: "Choice: delete the `required` key and its reader, or keep it for the next item that needs one."
- **K2690-10**: "Choice: whether `molview.md` § 6.9 covers a read's failure, so a failed filter is said."
- **K2682-7**: "Choice: the badge's words, or each page's own note."

### 6. DUPLICATE rows whose content the target's plan line does not carry
- **Into "public-looking names no standard caller needs" (V1 12a).** Its plan line lists 14 names and none of these:
  - V1 #10: `bench.result.BenchResult.from_dict`, `template.with_values_set`, called only by tests;
  - V5 F0a-R2d-7: `test_refine_raman.py` ×2 and `test_siesta_vibration_deck.py:276` build the config class by hand;
  - V6 K2674-9: annotations_fdf's `register_fdf_strategy`, `registered_strategies`, `unregistered_channels`; `select(category=)`; `/api/modify/meta`'s `lattice_error`; `Frame`'s list coercion.
  
  The line should add them.
- **Into "page tests on the page's own DOM" (V1 #3).** V1 #17, `page-busy.js`'s `_canPaint`, "goes when item 3 moves those tests". The plan line does not name it, yet K2694-7 relies on it (miss 12). The line should add: "with them `page-busy.js`'s `_canPaint` and the findings renderer's plain-text branch, which exist only for the hand-made documents."

### 7. The pointer to the design notes is dropped
- **Old plan, *After the finish line*:** "The design notes named here are in `archive/2026-11-19-plan-consolidation.md`, each under its section".
- **New plan:** the bullets cite "§ 1ag" (I1-034), "§ 1ah item 2" (I1-037), "§ 5e" (I2-171), "§ 9.2" (I2-223) and "§ 1ac's B" (I1-028) with no file. V3's preamble adds that the full text of M10, S13, K22, LEAD1 and § 1ac is in `archive/2026-10-31-plan-consolidation.md` (l.544, 788, 407). VD2.2/VD2.5 say the `electronic` kind's key table, decisions D1–D8, cost and validation plan are in `archive/2026-12-01-vibration-designs-moved-out.md` § 2. A reader cannot find any of these sections from the plan.
- **New plan should say**, in the section's lead: "Each item's design, where it has one, is in `archive/2026-11-19-plan-consolidation.md` (§ 1ag, § 1ah, § 5e, § 9.2), `archive/2026-10-31-plan-consolidation.md` (LEAD1, K22, § 1ac, M10/W42) or `archive/2026-12-01-vibration-designs-moved-out.md` (the response screen, the `electronic` kind)." Alternatively, name the file in each bullet.

### 8. PyPI's design outline is dropped, with one open decision
- **Old plan § 4 prose:** two roads to one program (the checkout with `bootstrap`; `pip install molbuilder` into a conda env, then `molbuilder envs bootstrap`); trusted publishing from a tag; the host env made by the person, not the shim; `molbuilder-source.pth` not needed; the engine envs stay conda's; `pythonpath=["."]` and its guard kept for the checkout road; and "**whether `tests/` ships**".
- **New plan:** P1–P4 say only "Nothing done". The `tests/` decision is in no P item, though `pyproject.toml:36–37` still lists it as undecided.
- **New plan should say:** one line of the outline under P1–P4, and P1 (or a fifth P item) naming "whether `tests/` ships (today it does not, `include = ["molbuilder*"]`)".

## B. Placements in conflict (the reports disagree; the plan carries both)

### 9. One snapshot wording, two verdicts
- V1 26a, "the snapshot line's wording": DROP? ("a reviewer's wording finding the person never raised").
- V3 VA3, "the snapshot set's bond-check wording": OPEN, the person's word.
- They are the same item. `fix40-review.md` l.49: "the snapshot line's wording; the `largest_move` stem — left — the person's to name (plan)". The designs file says VA3's wording "stays the plan's baseline-review item".
- Dropping the 116 would drop 26a while VA3 stays. **Should be:** VA3 kept once under the person's word, 26a marked DUPLICATE of it and out of the 116.

### 10. The `largest_move` stem is DROP? while a person's-word item depends on it
- K2660-18 (person's word) says "One name is the person's call, together with the plan's *`largest_move`/`largest_move_ang` name stem*". That stem is V1 26b, DROP?, in no plan item.
- **Should be:** both naming questions in one person's-word bullet (K2660-18 with 26b's stem), and 26b out of the 116.

### 11. The axis-kind literals: OPEN in one report, DROP? in the other
- V1 12b ("11 modules type `"isolated"` themselves"): OPEN, *Inside*.
- V2 B6 (the axis kinds' literals, `"periodic"` and `"isolated"`, beside `AXIS_KIND_*`, and "which axes repeat" derived in seven places): DROP?.
- 12b is part of B6. **Should be:** one verdict, either B6's scope under *Inside* or 12b dropped with B6.

### 12. Test-only rows sit *before the proof*, while their own partner sits *Inside*
- The section is defined as "wrong or misleading today on molbuilder's own road". These three are test-only, nothing a person sees on the road:
  - **K2694-7** (a plain-text branch for harnesses). Its plan line says "Same issue as the plan's `page-busy.js` `_canPaint` item", which is no plan item (`_canPaint` folded into the page-tests item, *Inside*).
  - **K26914-4** and **K2682-8**. Their V5 placement says "with R4's open tests stretch", and that stretch, the page-tests item, is *Inside*.
- K2681-5, a missing page test of the same kind as K2682-8, is *Inside*.
- **Should be:** the four together, with the page-tests item, in one section. *Inside* fits the section definitions.

### 13. One field test, two Sol bullets
- F0b-M7 (the reader of a scheduler's stderr; evidence `tests/field/test_a_forgotten_job_is_written_down.py`) and K2678-9 (that field test has never run) are both answered by running the same file on Sol.
- **Should be:** one Sol bullet naming both.

## C. Text faults

### 14. "among them the 11 features the person already dropped on 2026-10-31 (decision 4)" is untrue
- Seven decision-4 rows are among the 116 DROP?: I2-151, I2-155, I2-157, I2-158, I2-162, I2-165, I2-126.
- The rest are not: I2-043 is OBSOLETE, I2-150 DONE, and I2-172–174 are DUPLICATE, carried as § 5e's three open questions inside I2-171 (OPEN, after the finish line).
- **Should say:** "among them seven rows the person already dropped on 2026-10-31 (decision 4)".

### 15. A quote silently corrected
- *What runs next* 2 quotes "…if parameters are set in optimal way?". The person wrote "**optimial**" (transcript, 2026-12-17 16:04).
- **Should be:** quoted as written.

### 16. The head overstates
- **"read again".** The head says "every open item of the plan before it, and of the archived files it pointed to, read again". Not true of:
  - § 3, which 2.110.2 took (miss 2);
  - the ledger rows of misses 3–4.
- **"said once".** These chapter-sentence fixes appear twice: in *Before the proof*'s "Chapter sentences…" bullet, and again as the "Neighbour:" line of I1-033, I2-030, I2-033, I2-171, I2-205 and I2-223:
  - VA § 5.7.7's whole-body share;
  - `transport.md` § 2a.12's "watches";
  - NM § 4b.9's PySCF–SIESTA match;
  - parse.md's *Decided 2*, template.md's § 5e, pseudopotentials.md's § 9.2.
- **Should be:** the head names the § 3 and ledger gaps (or they are closed first), and the "Neighbour:" clauses are cut from the after-finish bullets.

### 17. Section counts against bullets
- "Before the finish line's proof (18)" holds 19 bullets: the chapter-sentences bullet is extra.
- "New science (23)" holds 24: the person's Fermi-level item is extra.
- **Should be:** 19 and 24, or say the counts are report rows.

### 18. References that resolve to nothing in the plan
- "tests importing `modify`'s own names": "The choice is **item 13's** rule". That is V1's numbering; the plan has no item 13. Should say "the rule of *tests that lift a page's functions* above".
- K2694-7's "the plan's `page-busy.js` `_canPaint` item" (miss 12), and K2660-18's "the plan's … name stem" (miss 10).
- The chapter-sentences bullet: "*Owner:* each chapter named". The dropped-feature chapters are not named. V4 names them: `bench-summary.md:149`, `notifications.md` § 4, `presenters.md:189–195` with `results.md:911–917`, `molview.md:3309–3311` and `:5080`.

### 19. The Sol line hides the field tier's last failure
- The plan says "the field tier (`tests/field/`, last run 2026-10-17, here)". That run had 5 tests and 1 failure: `tests/field/test_ask_the_target.py::test_ask_reads_the_targets_answer_and_submits_nothing` (`.test-progress/field.jsonl`; V6's preamble).
- **Should add:** "one failed then, `test_ask_the_target` (the `sbatch` path)".

### 20. The "Do not fix" guard is dropped
- **Old plan, end:** "**Do not 'fix'** the structure API's confirmed non-findings (re-read 2026-10-08): listed in `archive/2026-11-19-plan-consolidation.md`, *Confirmed non-findings*".
- **New plan:** absent. It is not open work, but without it a reader can raise those non-findings again.
- **Should be:** the sentence kept under *Rules in force* or at the plan's end.


---

## Verdicts (the lead, 2026-12-17) — 20 misses: 20 settled in the plan

Each re-read in the sources before the plan was changed.

| # | miss | verdict |
|---|---|---|
| 1 | the water comparison lost in a circular DUPLICATE | fixed — *New science*: "proofs 3a and 3b, water on both engines" (`vibrational-optical-response.md` still says *Not compared*) |
| 2 | the L1 index and the floor reach-up, 2.110.2's residue | fixed — *Inside*: "imports against the layer rules", the three `runpoints` imports and `setup.py`'s `script_emit`; not the person's word: the layer schemes stand (the person, 2026-12-17), these are imports against them |
| 3 | ten ledger rows never extracted (ll. 127–425) | read: F2-R-3 OPEN (*Sol*, a bullet of its own); F4-R2-F9 OPEN (into *page tests on the page's own DOM*: `test_results_file_picker_js.py` still builds the server's rows by hand); F3-R-4 DONE (the real-junction e2e cites a finished relaxation and preps its transmission); F3-P DONE (F9's browser tests drive those readers); F268-b DONE (one `ParseWarning`, `parse/types.py` l. 41); DROP?: F2-R-4 (two `restart_files.toml` rows pin a helper's spelling; tests only), F3-R-3 (`BenchPoint.engine` holds the lane; a record field's name no one reads wrong), D-REVIEW (a review residue; the real runs since F9 run the bundle), F269-a (tests' typed copies of the monitor's words; the monitor's own e2e reads a live run), F268-c (left 2.65.16, "nothing goes wrong on a road") |
| 4 | half-closed rows the filter dropped | read: O-TESTS: its `mount.js` half DONE (`mount.js` reads the card's resolved `min-width`, measured in Chrome, l. 540–548), its sandbox half OPEN (*Inside*: 186 `/tmp/molbuilder-suite-*` left by killed runs; corrected by the third reader); D-A7 DONE (`mode_frames` gone); K2679-9, TA-8, TA-REWRITE DONE (2.70.2–2.70.10, `archive/2026-11-18-plan-consolidation.md`); DROP?, each left by its release with its reason: F3-M, F4-267-a…g, F0a-H5-8, P1/R3/R4/S4, S9/S10, X-PARSE, X-TMPL, X-EXEC, O-STATUS, TA-ISOLATE, and X-ENG's left numbers (#6's program runs in every PySCF real run; #16, Makov–Payne, runs only on a charged periodic cell, which no road makes) |
| 5 | six person's-word bullets without their choice | fixed — each bullet ends with its *Choice:* |
| 6 | merged rows' content missing | fixed — the public-names item names V1 10, K2674-9 and F0a-R2d-7's names; the page-tests item names `_canPaint` and the plain-text branch (K2694-7) |
| 7 | the design notes' file | fixed — *After the finish line*'s lead names the three archive files and their sections |
| 8 | PyPI's outline and `tests/` | fixed — P1 carries the outline, P2 the `tests/` question |
| 9 | 26a and VA3 one item | fixed — VA3 kept under the person's word, naming 26a; 26a out of the DROP? list |
| 10 | the `largest_move` stem | fixed — in K2660-18; 26b out of the DROP? list |
| 11 | 12b OPEN, B6 DROP? | fixed — one *Inside* bullet with B6's scope; B6 out of the DROP? list |
| 12 | test-only rows before the proof | fixed — K2694-7 into the page-tests item; K26914-4 and K2682-8 to *Inside* beside K2681-5 |
| 13 | one field test, two Sol bullets | fixed — one bullet |
| 14 | "the 11 features" | fixed — "seven rows" |
| 15 | a quote corrected | fixed — as written |
| 16 | the head overstates; the chapter sentences said twice | fixed — the head names this check; the six *Neighbour:* clauses cut (the chapter sentences live in their *before the proof* bullet) |
| 17 | section counts | fixed — each count is its section's bullets |
| 18 | references to nothing | fixed — "item 13's rule" named by its bullet; the dropped features' chapters named with their lines |
| 19 | the field tier's last failure | fixed — the Sol lead names it |
| 20 | the *Do not "fix"* guard | fixed — under *Rules in force* |

The DROP? list after this check: V1–V6's 116, less 26a, 26b and B6 (113), and this check's 16 (5 from miss 3, 11 from miss 4): 129.

## The corrections read by a third reader — 9 faults, 9 fixed

| # | fault | verdict |
|---|---|---|
| 1 | O-TESTS's sandbox half is not done: `conftest.py` l. 84–85 removes the folder at exit, which a killed run skips; 186 are in /tmp | fixed — an *Inside* bullet; the table's row 4 corrected |
| 2 | F2-R-3 named a real wall stop and a real `propor` stop as unreachable here | fixed — `test_wall_reaches_the_engine_e2e.py` reaches `out-of-time` on the real SIESTA, `test_ending_door.py` reads SIESTA's `propor` lines; the bullet keeps the GPU checks |
| 3 | the field test said to check the hand-written launch record | fixed — that record is the basic suite's `test_a_sent_run_the_scheduler_forgot.py` |
| 4 | K2674-9's names filed as called only by tests | fixed — said as having no caller |
| 5 | F0a-R2d-7's clause garbled | fixed — the three tests calling `with_values_set` with the config class built by hand |
| 6 | the design-notes lead named M10, no bullet's, and left out S13, I2-082's | fixed |
| 7 | the head's "two Sol checks", and `check.md` named before its folder | fixed |
| 8 | four sentences pointing at the old plan | fixed — cut, or pointing at the bullet now holding it |
| 9 | the water bullet's proofs said without their section | fixed — "§ 1ac's proofs 3a and 3b" |
