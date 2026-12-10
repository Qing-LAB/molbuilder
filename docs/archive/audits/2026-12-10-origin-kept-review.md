# The cell's origin kept, checked at the save and said in the viewer — the review of 2.103.0

**Verdict: shipped as 2.103.0 (2026-12-10) after three rounds and five readers of the fixes.** The build was
`plans/plan.md` § 4d, the person's request of 2026-12-09 ("i set a manual origin when i selected the corner atom …
i did not see the warning and i thought the run would correct it"), which grew, by their decisions, into one rule:
**every stated origin is kept** — decided at the save, warned at each step, never changed for them
(`model/structure-periodicity.md` § 6.0). This record is written from the rounds' briefs and reports as the session
kept them; the readers' scratch was cleared at the release's close.

The person's decisions, in the order taken (2026-12-09 – 12-10): the box findings split by cause ("Split into two
findings"), one sentence for both; the origin "warned/discussed/decided at the moment of the structure being saved"
and warned at each step it affects, never changed for them (`cell.entering` removed); the engine handed the cell at
(0,0,0) always, *Automatic* the best practice, a calibration (*Centre the atoms*) that changes no lattice vector and
lets the person see the result; the save reminds of a fixed origin and of atoms outside, *Save as it is* theirs; the
check shown for any stated origin on either kind of box; who set the origin irrelevant ("it is about the fact:
automatic or explicitly set"), the words "fixed" and "the structure's centre may (not) align with the cell's
centre"; `offset_by` kept as a record; in MolView a chip, not a mark in the scene ("a ball … could mix up with
atoms"), an overlay hung under the chrome row, in every viewer.

The lessons: **the origin is a fact of the structure, said where the person acts** — at the save, beside the origin
boxes, in the viewer — never re-derived on the way to a run. And **a mark in a 3D scene competes with the atoms**:
words in an overlay say the state without being mistaken for structure.

## Round 3 — four readers (correctness of the rule, one home, the pages, notes and tests)

| finding | verdict |
|---|---|
| A PySCF result (derived box, engine origin) reminds on every save, and *Go back* opens a Cell tab with no origin boxes | **the person's decision**: the check and *Centre the atoms* shown for any stated origin, on either kind of box |
| The reminder goes stale, and Save is swallowed while it shows | fixed: the open reminder follows the structure |
| The reminder's "the atoms are not centred" untrue for a run's result | **the person's decision**: the words above |
| Documents and notes still stating the removed re-centring (`tabs.md`, `transport.md`, `structure.py`, `deck_record.py`, `workingcopy_structure.py`, `compose.py`, `transiesta.py`, the export test) | fixed |
| `resolved_box.outside` missing from two key lists; check 1 saying "assigned" | fixed |
| `offset_by` read by nothing that decides | **the person's decision**: kept as a record of whose the origin is |
| Missing tests: the junction keeping a cited origin; the hand-over judging as it stands; *Go back* pinning nothing | added; fail on 2.102.0 at their assertion |

## The readers of the fixes

- **Round 3's fixes**: a later frame of a frame set carries an origin set by neither — the reminder's "who set it"
  dropped (the person's decision above); leftovers saying "a box sized from the vacuum stays centred" — fixed.
- **MolView's chip** (three readings as the person's decisions changed it): the ball removed; the chip on every
  viewer after the person learned read-only calculation tabs show inputs (the first "editor only" premise was
  wrong — said to them); its own box test duplicating the drawing's rule — removed; it paints in the chrome row's
  layer — said; a placement test (a narrow window whose row wraps) added.
- **The last changes**: the Cell tab's origin heading "(Automatic)" — the person's yes; the changelog and notes
  brought true.

## Tests

The whole fast suite (7,770) and the page and engine files (`test_molbuilder_e2e.py` 52, `test_molview_e2e.py` 26,
`test_results_export_e2e.py` 5, `test_transport_on_a_real_junction_e2e.py` 236) passed; the new tests failed on
2.102.0 at their assertion.
