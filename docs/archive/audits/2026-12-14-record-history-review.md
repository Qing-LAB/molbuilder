# Review record — the record history (plan § 1, § 4b part 3), built in 2.109.0

**Lessons.** *Design on the structure module's existing doors, read whole before drafting* (the person, mid-build:
"you need to understand the existing api designed for structure data and design based on that") — the first draft
added a route and raw-store doors beside MolView's edit table and the structure's own `info` doors; built on them
instead (the op table, `Structure` methods, the codec's read), and then shrunk further. *Ask what already covers a
need before building one* (the person: "timeline/snapshot already provides a full copy of all data, no?") — the edit
timeline and the original file already give back a record removed or changed by hand, so the history keeps only what
no timeline sees: the records a structure carries into a run. *A memo keys on everything its answer reads* — the
run door's remembered records named files by the projects tree, asked at the call, and the key left it out; the
batch's order showed it, a test alone did not.

**The request** (the person, 2026-12-09): "we consider reserve a "historical record" when meta data is wiped or
updated … they will not enter the fingerprint calculation of the meta data/structure … make sure this is all handled
through the unified module/api … i want absolute discipline in how this is designed/implemented and should have
vigorous review/validation"; "the user should be notified". 2026-12-11: no version for a key inside `info`.

**The person's decisions, in order** (2026-12-14): 1a (a run's records only) and 2a (the history follows a structure
through its calculations); mid-build, "discipline your code to unified api and concealed module for structure
file/data, do not handcraft or reinvent wheels" and "design based on [the existing api]" — the design redrawn on
MolView's op table, `Structure` methods and the codec; after round 1, Restore's gap "say it plainly", then "shall we
really provide this restore button? the user can always reload the original file", "timeline/snapshot already provides
a full copy of all data, no?", and "runs only, remove restore, hand edit should be kept because it means user
intentionally wanted to clean/edit things, and that is the freedom".

**Readers.** Round 1 (eight: correctness and one-home on the structure module, the run door, the web and page;
notes-and-tests; pages, headless); round 2 (eight new); the full-text pair; a discipline reader; a reader of the last
fixes.

## Round 1 — findings and verdicts

| finding | verdict |
|---|---|
| CC1 Restore put a record back unmarked after edits made while it was out | the person: "say it plainly" — then Restore removed |
| BC1 the chain followed point to point: a 21-point bias sweep carried 20 near-identical entries | fixed: the chain at the stage (`read_continued_from(run.launched_in)`) |
| BC3 a transport calculation citing a run started with no history | fixed: the junction its prep composed |
| AH2/BH3/BC2 the move of three functions to `task` put L2 imports in an L1 module | fixed: only `structure_path` moved, to `runs` (floor 2, L2) |
| AH3/BH1 the run door wrote the history key itself | fixed: `info_entering` answers the run's info whole |
| BH2/NT1 the floor-2 rule did not name the run door's read past its folder | fixed: named (architecture § 2.1, `runs.py`) |
| BH4 the memo re-spelled the file-version rule | fixed: `_run_ending.version_of` |
| CH1/NT3 § 6.8 said MolView writes no notice | fixed: the label write's named |
| PG2 the history line hid why and when | fixed: why · when · source, the whole line its hover |
| PG4 Expand/Collapse all left the history | fixed |
| AH1/AC1/NT7, CH5, AH5, BH5, BH6, BH7, NT9–NT11 notes and documents | fixed |
| NT8 tests typed a run's record | fixed: the road (`carried_into_runs`) |
| CH2, CH3, CH4, AH4/AC2, CC2/PG3, PG1, NT2, C-correct's ruler note | moot: the hand-edit entries, Restore and the server door for the page's edits removed |
| BH8 the pair read twice | not a defect: prep reads the cited pair, the run door the composed junction |

## Round 2 — findings and verdicts

| finding | verdict |
|---|---|
| R2BC1 a run continuing from a run of points' root started with no history (a vibration launched again, a sweep launched again, a displacement sweep's later stage) | fixed: `_start_of` recurses on the root |
| R2BC2 an older calculation's runs now say their pair's read note | accepted: listed as a visible change (`persist.notes` hands a nested reader the edge's list by design) |
| R2AH1/R2CH1/R2AC1 the page read entry fields by hand | fixed: the translator's `recordHistoryOf`, `historyCleared` |
| R2AH2/R2CH5/R2NT6/R2BH3 "written by this module alone" | fixed: "composed by this module alone; the person may clean it" |
| R2BH1 a second reader of the composed junction | fixed: both notes say why (the run door sits below `compose`) |
| R2BH2 `structure_path` labelled with half its answer | fixed: "a calculation's own pair: beside it, or at the path its description records" |
| R2PG1 a line's Clear sat on the next line and named no record | fixed: Clear names its record; lines divided |
| R2PG2 the filter opened a line with no rows | fixed |
| R2PG3 the fold recorded the filter's opening; position-keyed after a Clear | fixed |
| R2NT1 the citing kind untested | fixed: the transport test on the road |
| R2NT4 the stage chain untested | fixed: tier 3, the layered H2's medium run |
| R2CH4, R2CH6, R2CH7, R2AH3, R2NT7–NT11, nits | fixed |
| R2CH3 the label notice's own words | left: decided in round 1 |
| R2BH4 the run's keys spelled twice | left: as 2.108.2 |
| R2BC3 the cost of the new reads | accepted: stated by the contract; the memo bounds a run of points |

## The full-text pair and the discipline reader

| finding | verdict |
|---|---|
| F1-1/F2-1 the memo says an earlier run's pair notes once a process | fixed: § 2.2a says so |
| F1-2 the visible change missed doors | fixed: the changelog names every door that reads a run's view |
| F1-3/F2-3, F1-4, F1-7, F2-2, F2-9, F2-11, D4 notes, CSS, quotes | fixed |
| F1-6/F2-8 `_started_from` a one-line wrapper | fixed: inlined |
| F1-8/F2-5/F2-6 test helpers repeated | fixed: `carried_into_runs` takes the row and returns the path |
| F2-4 the CO2 run copied by hand | fixed: `support.real_runs.carried` |
| F2-7 `structure_path` not in `runs.__all__` | fixed |
| D1a the deck filter untested | fixed: a vibration deck test |
| D1b/D1c Clear's keep branch and round 2's page fixes untested | fixed: the e2e on a two-line history |
| D3 tests read the code's words | fixed |
| F1-5 a point taken over names two runs | left: the history entry names the run the structure in front of the person entered |
| F2-10 the catalogue's door for the source pair | left: prep's reader, `structure_for`, still reads it |
| D1d the memo's version key untested | untested, said |
| D2 plan.md item 1 described the dropped design | the close's plan commit removes item 1 |

## The reader of the last fixes

Every last fix did what its verdict said, nothing broke; the deck test caught its mutant (the filter's
`record_history` clause removed: the vibration block carried the history). Three low findings, fixed as it proposed
(each a line, checked against its proposal): the e2e's lost check that a history line's hover names its record's run;
molview § 6.8's first sentence credits the structure module's receipt; `model-jobs.js`'s header names
`render-engine.js` among its callers.

## The end-to-end batch

993 passed, 1 failed: the new tier-3 check, in the batch only (alone it passed). The cause, found on a copy of the
run: the run door's memo of an earlier run's records was keyed by its files' versions alone, while those records name
files by their place in the projects tree, asked at the call (`testing.md` § 2: "Nothing is cached: the files layer
asks `projects_root()` at CALL time"). An earlier test in the same process had read the run with the tree pointed at
it; the check read it with the tree elsewhere and got the earlier names back. **Fixed**: the memo's key holds the
projects tree too (`runs._earlier_info`'s `tree`, said in `model/structure.md` § 2.2a); the check reads the run in
the tree it was made in, as `testing.md` says a test reading a real run does. Compared on the copy: the last release
gives no history; the unfixed tree gave the earlier names once the tree was pointed elsewhere in the same process;
the fix gives the history right in both. The key's own case is untested: no road of the product reads one run under
two trees in one process; the suite's order is where it showed. **Read by a new reader**: nothing wrong — the key
holds every name the remembered answer gives (the records' files, a point taken over's place, the history's own
*left when it entered …*), asking the projects tree there fails only where the names' own reading would, the memo
still spares the repeated reads, the doc sentence and the test true; then the SIESTA optimization e2e file whole in
one process, 20 passed.

## Checked
The fast batch, 7961 passed on the fixed tree; the e2e batch, 993 passed (7 skipped: no NVIDIA GPU here), 1 failed and fixed (above); every new check seen failing on 2.108.2 at its assertion (13 fast, the e2e
and the tier-3 read); the bundles carrying `structure.py` load alone.

## Untested, said
The remembered earlier run's version key and its tree key; the hand-over's records notice (the save's sequence); the older pair's read
note; a point taken over's entry.

## Tally
Every finding of every round has one verdict above — fixed, accepted, moot by the person's decision, left with its
reason, or untested and said.
