# 2.116.4 review record — the documents made ready for the whole-system round

Release 2.116.4 (2026-12-25). The person: "let's first review all document as a whole system, so that we have a
solid ground for whole-system review. we should check the doc tree where core design document, contract and
scientific argument/design is stored, and try to improve its structure, logic and consistency. detect any error,
jargon, or residue from obsolete designs, and confirm by cross checking" (2026-12-24); then "i want the logic,
places where things are explained, citation, reference to different parts to be improved, readability must be good
for developer as well as users. clean up jargon, and detect redundant/duplicated parts and correctly consolidate but
not losing details" and "i am talking about cleaning/prep of document for the milestone review of the whole project"
(2026-12-25). Not a feature release: the whole document tree, the citations the code and the files molbuilder
writes make into it, and six pieces of dead code.

## The person's choices

*2026-12-24, each as recommended:* the two big chapters split — `engines/vibration.md` and `engines/transport.md`
each a short master with sub-chapters by subject sharing its name as prefix, their history to the archive; the Raman
status page archived, its claims into `science/vibrational-optical-response.md`; three smaller moves — the
atom-numbering rules into `model/atom-index.md`, `backend-architecture.md` folded into `architecture.md` § 3a,
README R2's roles made true; six pieces of dead code removed.

*2026-12-25, each as recommended:* every link shows the path it opens (README R7); every consolidation done, the
details only a copy holds moved to the home before the copy becomes a pointer, cited section numbers kept; "held
atoms" in the documents, the pages' own words unchanged; a statement with no source says where it comes from where
the project's record shows it, else is marked *source needed* and listed in the plan.

## The change

1. **Two chapters split by subject.** `engines/vibration.md` (about 9,000 lines) into a master and
   `vibration-siesta-run.md`, `vibration-raman.md`, `vibration-record.md`; `engines/transport.md` into a master and
   `transport-physics.md`, `transport-results.md`, `transport-reuse.md`, `transport-tab.md`.
2. **New homes.** `model/atom-index.md` (the atom-numbering contract); `architecture.md` § 3a (the backend by
   concern); `web/results.md` § 1.3 (every chart's framework); `model/datafiles.md` § 2c (what a number is);
   `web/spectra.md` § 8 (held atoms travel with the structure); `web/web-api.md` § 5a–§ 5d (the long answers out of
   table cells); MolView's server walk in `model/structure-periodicity.md` § 8.1.
3. **Archived whole:** the Raman status page, `backend-architecture.md`, the transport template debate, the
   hemeC-dithiol post-mortem.
4. **Every link shows the path it opens** — 2,468 labels made paths, 943 paths in prose made links, by one script;
   README R7 says so. The README's word index and `science/overview.md` § 8 are the two glossaries.
5. **Consolidated:** 46 passages told twice across parts and the duplicates inside parts, each moved whole to its
   home; 46 places where the documents disagreed with the code or with each other, made true.
6. **Citations.** Seven works added to `science/references.bib`; the sources still owed listed in the plan
   (*Sources still owed*), each marked *source needed* in its chapter.
7. **The code's citations follow the documents:** about 1,000 in code (printed ones among them), about 430 in tests,
   every one opened at its target first.
8. **Six pieces of dead code removed** — the timeline's branch for an operation with no point; the second refusal
   of older-prep stages behind `older_prep`; `projects.navigateTo`; the workspace-note fallback before 2.68.2;
   `tools/capture_screenshots.py`; the Makefile's line for a deleted test. No answer changes on any road input.

No file format, schema or version of a file changes; what changes in the files molbuilder writes is the chapter and
section their comments cite, and the `.validation.txt` description.

## First pass (2026-12-24)

Thirteen readers read the tree whole; five checkers read every finding again against the code.

**Lesson.** A dated narrative or an archived id inside a rule reads as a rule; history goes to the archive, the
rule stays.

| findings | held | fixed | not a finding / wrong |
|---|---|---|---|
| 329 | 299 | 299 | 30 |

Kinds held: wrong sentences; one rule in two homes drifted apart; history and archived ids inside rules; one word
for two things; open items inside contracts (moved to the plan).

## Second pass (2026-12-25)

Thirteen readers by part (logic and order, where explained, references, citations, readability, jargon,
duplicates), six checkers, one merger across parts.

**Lesson.** A link labelled with a file name alone can open another chapter than it names (`architecture.md`,
`overview.md` exist twice); the label is the path.

| findings | confirmed | partly | duplicate | wrong | not a finding |
|---|---|---|---|---|---|
| 855 | 422 | 319 | 45 | 36 | 32 |

Thirteen fixers, one per part: 1,382 fixed, 107 skipped (each with its reason in its record — a premise the
checker had corrected, a matter of taste, a move the checkers advised against: splitting job-contracts § 6.1b,
regrouping the Raman chapter, moving transport physics, merging the k-point sections, renumbering VA § 5.7, a
separate transport-report chapter). Three hand-over agents: the cross-part moves (34), the README index (97
chapters, one row each), the code's citations (140 rows and 22 more).

## Nothing lost (2026-12-25)

Nine readers compared each chapter with its text before the fixers.

**Lesson.** A detail whose home is in another part's chapter is missed unless that chapter's fixer is told; two
such details were caught only by reading against the snapshot.

| kind | found | fixed |
|---|---|---|
| a detail lost | 13 | 13 |
| a meaning changed, an error | 26 | 26 |
| a pointer | 18 | 18 |
| reading, format, history words | 54 | 54 |

Four fixers applied them, with the code repointer's three document rows and the citations the reader of a
semicolon list misses: 120 edits.

## The reader of the last fixes

One new reader, every fixed row opened at its line: 8 findings (two sentences untrue to the code, two pointers,
two history words, two readings), all fixed.

## Tests

The fast suite, 8,067 passed (before and after the last fixes); every document draws in the Documents tab
(`tests/test_every_document_draws_e2e.py`), passed. The six removals' tests: 302 passed and 27 passed.
