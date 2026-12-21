# 2.115.2 review record — refining selected modes, live (the table as a file)

Release 2.115.2 (2026-12-21). 2.115.0's design, part 0.1 item 7: the Raman across a SIESTA vibration's *Refine Raman*
stages written to `<label>.raman-stages.json`. The person (2026-12-20): "add the button on the Results tab too, and the
api for user script - can they enforce a refresh/update before user can trust the file and work with that?" The
contract: `engines/vibration.md` § 5.12, part 0.1 item 7 and part 0.2; `web/spectra.md` § 3.3;
`execution/job-system.md` § 5.3.

## The change

1. **One summary, its options judged per calculation**: `summarize.SumOption` (a name, its help, `why_not`, the words
   `asks` where a file needs its value); `TaskSum.options` declares them; `summaries`, `sum_options`, `asked_of`. The
   verb builds its options from them (`_cli._sum_options`) and refuses each where the calculation has nothing it
   applies to, in its rule's words.
2. **The vibration's summary** (`spectra/vibration_sum.SUM`, event `vibration-summary`) writes the displacement sweep,
   the table across the stages at `--laser-nm`, or both; without a laser, no table and the line asking for it.
3. **The file**: `<label>.raman-stages.json`, schema `molbuilder/raman-stages@1`, a record in the catalogue
   (`runfiles.ROLE_RAMAN_STAGES`), its reader `parse/sidecars/raman_stages.py`; composed by one function
   (`raman_stages.raman_stages_record`), written whole by one writer (`raman_stages.write_raman_stages`), printed by
   `raman_stages_text`.
4. **Three ways, one writer**: `jobset summarize task --laser-nm`; *Write the table* on the Results tab
   (`POST /api/spectra/raman-stages`); `postprocess.write_raman_stages`.
5. **The next step**: one composer of a summary's line, `commands.summarize_line` — the typed options kept as typed
   (`commands._typed_words`), each value only the person knows asked for in words after the `#`; asked by
   `runstatus._steps` and the summary alike. `commands.option_flag`, one spelling of a declared option for the export
   and the summary.

## The person's decisions (2026-12-20)

One summary extended, its options judged per calculation; the button on the Results tab and the script door beside
the command, one writer; writing the file again is the refresh; no lock — the file is written whole (a unique
temporary file, then a rename), so a reader sees the old file or the new one; the next step asks for the laser in
words ("Ask in words"), no placeholder.

## Review

The contract reviewed before any code (two readers; the lock tested by one: three writers and two readers on one file,
no read broken). Round 1 (correctness A and B, one-home A and B, notes and tests, pages) → fixes → round 2 with six new
readers → two new independent readers of every touched module and section whole (correctness, with the `postprocess`
reading; the discipline reader) → a reader of the last fixes. The whole fast suite 8072 passed before round 1; the
targeted tests 697 passed after the last fixes.

**Lessons, in the person's words:**
- "can they enforce a refresh/update before user can trust the file" — the file is trusted because it is written
  whole and states what it was built from; writing it again is the refresh, by any of the three ways, so no lock and
  no state machinery.
- "Ask in words" — a value only the person knows is asked for after the line's `#`, and a line offered again keeps
  what the person typed: round 2 found the asking line dropping `--tolerance-cm1`, which § 5.3 already forbade; the
  fix went through the one shape typed flags travel in, not a second one.

### Round 1 — six readers

19 findings in 11 groups: 17 fixed, 1 left as is, 1 not a defect.

| finding | verdict |
|---|---|
| the summary asked for the laser before its command, `status` after the line's `#`; one sentence composed in two places (one-home A, correctness A) | fixed — `commands.summarize_line`, asked by both |
| the contract naming `_cli._export_option`, moved to `commands.option_flag` (four readers) | fixed |
| part 0 saying 2.115.2 not built; the API table's *not built yet* cells; the texts list (three readers) | fixed — built; the column and the list removed |
| the printed table's units spelt by hand (one-home B) | fixed — `UNIT_ON_A_PAGE`, `raman.UNIT_WORDS` |
| the record composed twice (one-home B) | fixed — `raman_stages_record`, written and printed |
| the new names missing from `raman_stages.__all__`, its header, floor 6, `stamp`'s note (one-home B) | fixed |
| "three spectra routes"; the blueprint's route list (one-home B, correctness B) | fixed — four; listed |
| stale: I22, § 5.5, § 6.9's file table, § 8.3, the kind table's comment, the tests record (notes, one-home B) | fixed |
| a colour rule setting what it inherits (pages) | fixed — removed |
| `--laser-nm 0` or negative writing an empty table (one-home A) | not a defect — no one types it; each stage's line says why |
| T3 not checking the file's laser (notes) | left as is — the verb hands the typed value through; the file states its laser |

### Round 2 — six new readers

15 findings in 9 groups: 14 fixed (the plan's item at the plan commit), 1 accepted.

| finding | verdict |
|---|---|
| the asking line dropping an option the person typed, so running it rewrote the sweep with no tolerance (correctness A) | fixed — `summarize_line` keeps the typed options |
| the printed strengths to four figures beside the served words — round 1's change on a wrong premise (correctness B) | fixed — the served `strength_laser_a4_amu_words`; the contract's sentence restored |
| `project-layout.md` § 2 rows 15–16 without the file and its writers (one-home A) | fixed |
| `architecture.md` floor 6 without the summary's new doors (one-home A) | fixed |
| `nm` spelt by hand (one-home B) | fixed — `UNIT_ON_A_PAGE['nm']` |
| the reader's hint repeating the catalogue row's writers (one-home B) | fixed — `runfiles.row_of` |
| `SumOption`'s note, the module's USED-BY, "composed once" (notes) | fixed |
| the plan's 2.115.2 item stale (notes) | fixed — at the plan commit |
| Task setup's *what this calculation writes* card listing the file on every SIESTA vibration (pages) | accepted — the catalogue row's intended effect; the changelog says it |

### The final read — two independent readers

Correctness: no defect; each of the three ways writes the file and a script reads it back through `postprocess.parse`,
equal but for its time; only the intended differences from 2.115.1. The discipline reader: 4, all fixed —
`summarize_line` writing typed flags in its own shape (now `_typed_words`; the summary hands on whatever was typed); two
design-stage sentences in the contract; the `--laser-nm` help spelling the file by hand (now from the role); the
`summarize.py` header naming only the benchmark's reader.

### The last fixes

A reader of the last fixes: no defect. The asking line run as printed with `--laser-nm` added writes both files, the
tolerance kept; the sweep-only answers identical to 2.115.1; the transport summary's call unchanged; pyflakes clean.

### The tests

| change | test | on 2.115.1 |
|---|---|---|
| a script writes the table and reads it back; written again, replaced | `test_refine_raman.py::test_a_script_writes_the_table_and_reads_it_back` | cannot import the door; with the writer keeping an existing file, fails at the 785 nm assertion |
| *Write the table* writes the table as shown | `test_refine_raman_e2e.py::test_write_the_table_writes_the_table_as_shown` | run once on 2.115.2 (no button on 2.115.1) |
| the next step asks for the laser; the line as printed, then with the laser | `test_refine_raman_e2e.py::test_summarize_writes_the_table_at_the_laser_the_next_step_asks_for` | run once on 2.115.2 |
| a one-stage vibration's refusal names both ways | `test_siesta_vibration_e2e.py` (the unticked case, widened) | run once on 2.115.2 |
| the route fenced inside the tree | `tests/data/path_fence.toml` (a row) | — |

### The real runs

Each file alone, once, after the last fixes: `test_refine_raman_e2e.py` 10 passed (*Write the table* and the
summary at the laser the next step asks for among them); `test_siesta_vibration_e2e.py` 38 passed;
`test_spectra_no_spectrum_sentence_e2e.py` 2 passed; `test_the_viewers_follow_a_real_run_e2e.py` 44 passed;
`test_vibration_e2e.py` 14 passed. `test_transport_on_a_real_junction_e2e.py` not run: with no option typed, the
transport summary is called as in 2.115.1 (the reader of the last fixes compared it).
