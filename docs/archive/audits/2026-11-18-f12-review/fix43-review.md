# F12 fix 43 (the vibration area's leftovers, 2.95.1) — the review

**Verdict: closed with 2.95.1.** The plan's § 1 leftovers that need no run and no word of the user's: one way a refusal quotes a value
(`units.given_words`, a numpy number as the plain number it holds); the sweep's refusal at a calculation's folder saying
only what is true before a stage has run; no old versions in the frame-set reader's words (the reading of a set that
records no state kept — the user's choice of 2026-11-26, *"Read without state"*, and today a person's frames).

The lesson: **a consolidation is complete only when every door the rule's users hold is reached** — the first build
converted 30 refusals and left seven beside them, and its door broke on a value no door had quoted before (a class).

## Round 1 — 3 readers (correctness, one-home, notes-and-tests)

| finding | verdict |
|---|---|
| A numpy class given by mistake crashed inside the refusal (`tolist` of a class) (correctness, one-home) | fixed: a class said as Python writes it; a row (passes on 2.95.0, red on the first build) |
| Seven refusals still in numpy's spelling — a window's ends, masses that are no mapping, a zero-point amplitude's frequency, a chain placed on a frequency, the doors' temperature choice, a hand-built bond, the export's flag (all three) | fixed: each through the door; a row each for five |
| `write_frame_set` quoted a weight by its own copy of the rule (correctness, one-home) | fixed: through the door |
| Notes still saying each stage of a sweep holds a result — § 1, § 6's export bullet, part 6, three notes in `vibration_frames`, two in `spectra.export` (all three) | fixed: its stages each run on its own |
| The door named in no index — architecture § 3, the doors table, the chapter's module list and its shared-rules test list (correctness, one-home, notes) | fixed |
| The containers: the docstring said a mapping, the code a dict; a set, a named tuple and a list holding itself (correctness, one-home, notes) | fixed: a list, a tuple (named too), a set, a dict; a container holding itself as Python says it; any other as Python writes it |
| A refused array of 3000 numbers quoted whole, 21–58 KB (all three) | fixed: past 1000 items by its first and last three on each axis, numpy's own rule; a row |
| § 5.1 still said how a set an earlier molbuilder wrote is read (notes, correctness) | fixed: dropped; `model/structure.md` § 2.2d owns a row as written |
| The job-contracts table of older versions listed a person's current set (notes) | fixed: the row keeps the 2.82–2.84 snapshot refusal alone |
| The export test's docstring: "no stage holds a result" while the first does (notes) | fixed |
| The refusal's "or one that records none" — no antecedent (notes) | fixed: "or read from a set that records none" |
| The vibration door's own sweep refusal untested; converted doors with no row (notes) | fixed: the refusal pinned before the second run; seven rows added |
| A hand-built vibration's bond indices read by `int()` (`True` taken as 1) (one-home, outside the change) | later: the plan |
| A pandas Series said as its list; numpy's masked constant as None (correctness) | not a defect: a value with a dtype and a `tolist` is said by its list; the masked constant holds no value |

## Round 2 — 3 new readers (correctness, one-home, notes-and-tests)

| finding | verdict |
|---|---|
| A numpy long double sent the door into endless recursion — its `tolist` hands back itself — so every converted refusal crashed (correctness, notes) | fixed: a number no Python number holds said as numpy writes it, `str`; a row |
| A long array's items written by `repr`, and the array made a list whole before it was cut — 0.65 s and 457 MB for a (2000, 1000, 3) array with one NaN (correctness, one-home) | fixed: cut on each axis before anything is converted, each item through the door — no measurable time |
| A tuple holding itself read `...` where Python writes `(...)`; a named tuple guarded where Python is not (correctness, one-home, notes) | fixed: as Python writes them |
| A record typed by hand (`dist.from_record`, a chain's record) quoted in numpy's spelling beside its values through the door (one-home) | fixed: the four through the door; a row |
| § 9.1 did not state the long-array cut a test row expects; § 8's entry under another file's bullet (all three) | fixed |
| The vibration door's whole sentence, which the test pins, in no chapter (notes) | fixed: § 1 gives it as its example |
| Converted doors with no row; the test's guard blind to numpy's `array(` (notes) | fixed: four rows and the guard |
| architecture's module rows naming `units`' whole-number rule alone (one-home) | fixed |
| The docstring's literals beside the constants it names (one-home) | fixed |
| `write_frame_set`'s weight now said by `repr` — a `Decimal("0.5")` weight reads *Decimal('0.5')* where it read *0.5*, a sentence that contradicted itself (correctness, one-home) | accepted: in the changelog |
| A float32 said as the double it holds, *0.10000000149011612* (one-home) | not a defect: the number it holds, § 9.1's words |
| A named tuple class with its own `__repr__` said by its fields (correctness) | not a defect: no named tuple of molbuilder's defines one |
| `SeveralResultsRefused` still says "several results" (one-home, notes) | later: a public name, the person's to change — the plan's names list |
| Long lines the edits left (notes) | fixed in the code and tests; the chapter's prose keeps its own long lines |

## The final readers — two full-text readers and a discipline reader, new

| finding | verdict |
|---|---|
| The long-array cut decided again for each row, so a wide 2-D array — three runs' 897 frequencies — was quoted at 49 KB (all three) | fixed: decided once by the whole array's size, every axis longer than six cut, as numpy prints one; a row |
| The cut read items by label — a long pandas Series indexed from 10 raised `KeyError`, an `np.matrix` recursed (all three) | fixed: by position; a matrix's rows read as its lists |
| A value refused for being an array said as the number it holds — *a mode's number is a whole number; got 2* of `np.array(2)`, an object array as the plain list the door takes (both full-text readers) | fixed: an array the rule takes no number from says it is one, `array(2)`, `dtype=object`; two rows |
| Branches no door's input reaches — a set, a frozenset, a named tuple (discipline) | fixed: as Python writes them, the smallest form; the self-holding guard kept, with a row |
| § 9.1 said less than the door: numpy inside a list, a tuple or a dict (discipline) | fixed |
| Spellings left beside the door: `sampling`'s weight, the export's number ask, a chain's steps and first step, the infrared view's names (all three) | fixed: through the door |
| § 5's weight row described the copy this release deleted (discipline) | fixed: names the door |
| architecture's rows and three module headers not naming the door, a clause attached to the wrong name (discipline, full-text B) | fixed |
| § 1's example sentence under the export, though it is the vibration door's (discipline, full-text B) | fixed |
| The chapter calling both a person's frames in the rule's rows and every other set "a person's" (full-text B) | fixed: "a set a person built otherwise" |
| "each run on its own" read beside § 5.9's `--cold`, "relaxing on its own" (full-text B) | fixed: "each a run of its own" |
| Before any stage has run, the export's way on names a run that does not exist (full-text B) | left as is: it names the one road to a result; a stage with no run is said in its own words once named |
| `_GIVE_ITS_STATE` names two causes of three (full-text B) | left as is: the third is a hand-edited file, outside this release |
| The plan said the older reading would be removed; it was kept, being today's road (discipline) | accepted: said at the commit question; the plan item closes with the reason |
| The notebook not shown the new fact (discipline) | fixed: A1 shows numpy's `2.0` refused in Python's words; ran |
| Two rows calling internal doors (discipline) | fixed: the count row through `v.mode`; the share row kept — `read_share` is the door every view asks |
| Outside the change: the export's ask compares an array to `""`; a flag taken by `==` (1.0 sets it); three readings of "the weights given"; `Chain.on`'s conflict said by `:g`; numpy values passing a start's one-form check; an unhashable family or step name raising `TypeError` (full-text A and B) | later: the plan |
| Ragged wraps, a comment's "their own", a test docstring's opener (full-text B) | fixed |

## The reader of the last fixes — new

Found nothing wrong in: every plain Python value through 43 doors (1,075 pairs against 2.95.0, word for word, the same
exception types); every numpy number and array kind; long arrays, views and pandas cut fast; the frame-set reader's words;
the sweep's refusal; each test row against the bug it names.

| finding | verdict |
|---|---|
| A 0-d array of Python objects said without `dtype=object` — its refusal contradicting itself, where 2.95.0 said it right | fixed: the door rewritten on numpy's own kinds — a number is what descends from numpy's `generic`, anything else with a dtype an array read through its plain `__array__`; a row (passes on 2.95.0, red on the build before) |
| A long matrix quoted a level too deep, each row converted whole first | fixed: read through `__array__`, every axis a real one; a row |
| Inside a long object array, lists cut as axes and a list holding itself recursing; a 2e7-item array inside converted whole | fixed: an object array's items said by the door, each guarded; a row |
| A structured item and numpy's masked constant taken for arrays | fixed: a structured item a number of numpy's, said as its tuple; the masked constant as its own list says it |
| numpy inside a dict's or tuple's subclass keeps numpy's spelling, against § 9.1's "a dict" | fixed: § 9.1 and the docstring say a plain list, tuple or dict |
| "each run on its own" left in a docstring and part 6 | fixed |
| Dates and durations said as integers; 1000-deep nesting; an object array holding itself | fixed: a date or a duration as numpy writes it, an array holding itself guarded; the deep nesting left as is (contrived) |
| Outside the change: `finite_number` reads a masked value as its data; a timedelta taken as a count | later: the plan |

## The readers of the very last fixes — two, new

The first found an xarray value from a result's data file quoted in xarray's multi-line form (the notebook's road), a
short and a long array of one kind said two ways, an empty array written out row by row, and a value that breaks when
read crashing inside the refusal — all fixed: one listing for every array through its plain `__array__`, dates and
durations as numpy writes them, an empty array `[]`, a breaking value said as Python writes it; two rows. The second
found no defect that matters to a run: every plain value as 2.95.0 said it (65 doors × 84 values), every numpy, pandas
and xarray value on the road as § 9.1 states (65 × 52), nothing plausible slow or crashing, each row red on its mutant.

| finding | verdict |
|---|---|
| A set of numpy mode numbers given to `with_set_turned` keeps numpy's spelling inside its refusal (the second reader) | left as is: § 9.1 promises a plain list, tuple or dict; the refusal stands and names the way on, "as a list" |
| numpy's masked constant said `array(0.0)`; a masked array by its data; a pandas text Series as an object array; a numpy key of a start's record (the second reader) | not a defect: none on molbuilder's road; the docstring says an array is read through its data |
| Outside the change: `classical_spread_amu12_ang` and `thermal_spread_amu12_ang` refuse in another door's words, quoting values the person never gave | later: the plan |

## The tally

Counted from the tables above. Round 1: 14 — 12 fixed, 1 later, 1 not a defect. Round 2: 14 — 10 fixed, 1 accepted,
2 not a defect, 1 later. The final readers: 18 — 14 fixed, 2 left as is, 1 accepted, 1 later. The reader of the last
fixes: 8 — 7 fixed, 1 later. The readers of the very last fixes: 3 — 1 left as is, 1 not a defect, 1 later (and the
first of them, four found and fixed, in the paragraph above).

## Each change and the test that pins it

| change | test | on 2.95.0 |
|---|---|---|
| One way a refusal quotes a value (`units.given_words`) at every door of the number rule's users | `tests/test_vibration_mechanics.py::test_a_numpy_value_refused_is_said_as_the_plain_number`, 29 rows | 23 red; six guard this release's earlier builds (a class, a 0-d array, an object array, a 0-d object array, a list holding itself, a value that breaks when read) |
| The sweep's folder refused in true words | `tests/test_a_scripts_export.py::test_a_sweeps_run_is_exported_by_naming_it` (the export's and the vibration door's words before the second stage has run) | red at "each holding its own result" |
| No old versions in the frame-set reader's words | `tests/test_vibration_frames.py::test_a_mode_set_that_records_no_state_is_read_without_it` (its docstring; the behaviour unchanged) | guards |
| The notebook's A1 | `tests/test_vibration_frames_notebook_e2e.py` | — |
