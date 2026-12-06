# F12 fix 56 (R4's describe pages, part 1, 2.99.3) — the review

**Verdict: closed with 2.99.3.** `r2-10`'s visible one-home findings on the describe pages, surveyed against 2.99.2
first: the pages say the server's words — switches *on* / *off* (F4), file sizes (F5), a node's memory (F6), the
Molbuilder tab's Cell and Slab choices (F2), *Selected* (F24), the Download tooltip (F19), the notebook's packages
(F14), the reports card (F28); the Cell refusal taken down once an Apply lands (plan R4); the psml caption's comment
true (F15). The user's decisions (2026-12-05): "Use the server's words", "Selected"; F7's grammar part, F11, F27 and the
dot-name warning dropped as not worth doing; the GPU sentence and the psml caption kept — proven not redundant when the
user asked ("make sure you double check they are absolutely redundant").

The lesson, in the user's words: **"double check they are absolutely redundant"** — two captions proposed for removal
as "what the server's check already says" were not: the check speaks only in a refusal, the captions at every moment.

## The survey — what of `r2-10` was open at 2.99.2
F1, F23, T2, T4 done in 2.77.4; F3 done in 2.97.0 (its span part the user's reference number, 2026-12-05). Open: F2,
F4–F22, F24–F28, T1, T3, T5, the Cell refusal. Dropped (the user's yes): F7's grammar part (the editor writes the file's
documented format), F11 (the time shown is live on the page), F27 (the catalogue's stated `engine_key` shape), the
dot-name rename warning (a new check, for a case nobody does). Kept, proven not redundant: F9's GPU sentence, F15's
caption (its comment corrected). Done here beside F5: F10's read ceiling (the stat's `read_max_bytes`). Part 2 (no
visible change): F7's citations, F8, F10's rest, F12, F13, F16–F18, F20–F22, F25, F26, T1, T3, T5.

## Round 1 — 3 readers (correctness, pages, notes-and-tests)
Correctness (C), pages (P), notes-and-tests (N). Explained to the user before any fix; the user: "Yes, apply them".

| id | finding | verdict |
|---|---|---|
| P-1 / N-1 | `form-schema.md` said a three-way select reads *yes* / *no*, and `diffFromDefaults`' shape without its words | fixed |
| P-2 / C-1 / N-2 | `jupyter.md` § 5.1's key counts, and the blueprint's comment | fixed — 17, 8, 15 |
| P-3 / C-2 | before a structure is loaded the Cell panel's axis kinds read *periodic*, where no cell is *isolated* | fixed — the panel sets *isolated* with no structure |
| P-4 | the switch note said every reader says *on* / *off*; the Results Run panel says *yes* / *no* | fixed — narrowed; the Run panel to R4's Results release |
| P-5 / C-4 | `web-api.md` said `size_words` is every line's spelling; the Results source viewer words its own | fixed — narrowed; the source viewer to the Results release |
| C-3 | a broken link's entry has no `size_words` | fixed — `None` |
| N-3 | the notebook and memory tests checked code against code; neither failed on 2.99.2 at its check | fixed — the chapter's package list; a page test of the memory note |
| N-4 / P-7 | the preview's words untested; a test note named the removed constant | fixed — the sizes checked; the note true |
| N-5 | the Cell refusal test cited the wrong rule; no chapter stated it | fixed — `structure-periodicity.md` § 7 states it, citing `notifications.md` § 3; the test cites both |
| N-6 | the Cell and Slab test failed on 2.99.2 only at an import | fixed — the Slab words from `add_slab`'s documented values |
| N-7 / P-6 | a stray comment above `_notifyWhen`; two notes naming the removed 16 MB cap | fixed |
| N-8 | the readout note: "the Load button goes dead" — it never does | fixed |
| N-9 | `test_build_e2e.py`'s "yes / no / unset"; the meta row and the Slab chapter line without the new lists | fixed |
| N (untested) | the stat's size words and read limit | fixed — a test |
| C-6 / P-6 | `add_slab`'s growth and stacking words still written in the slab route, the panel's fallbacks and the command line | later — part 2 |

Tally (counted from the table): 15 rows — fixed 14, later 1.

## The reader of the fixes — 1 new (notes and tests)
Its findings explained to the user before their fix.

| id | finding | verdict |
|---|---|---|
| F-1 | the readout note: "tell a no-op click from a real one" — no Load is a no-op | fixed |
| F-2 | the changelog: "every package its kernel has"; the tooltip sentence read as a list | fixed |
| F-3 | this record's survey list left out F11; F9, F10's ceiling unplaced; N-5's verdict | fixed |
| F-4 | `structure-periodicity.md` § 7's rule left out the page's own refusal its test uses | fixed |
| F-5 | `api.js`'s note named the preview's removed 16 MB cap | fixed |
| F-6 | `web-api.md`'s meta row: a comma lost | fixed |
| F-7 | `_entry_dict`'s docstring: a broken link as `kind=symlink` | fixed — `kind=other` |
| F-8 | the 16 MiB the tests check stated by no chapter | fixed — `web-api.md`'s files row |
| F-9 | an uncited § ; two test notes rewriting the old bug's word; the Slab chapter line; the index row | fixed |
| F (untested) | the Cell selects before a structure; the Download tooltip; the Recommended panel's words | fixed — three page checks |
| F (untested) | the Jupyter tab's kernel sentence on the page | left as is — untested: only a supervised notebook or a stand-in answer reaches it |

Tally (counted from the table): 11 rows — fixed 10, left as is 1.

