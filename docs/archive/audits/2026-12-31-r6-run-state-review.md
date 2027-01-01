# 2.119.1 review record — a run's state read before its result, one truth for each call; what is to come composed each time it is asked; the time limit's design written

Release 2.119.1 (2026-12-31). The person asked (2026-12-30), after weights changed in `raman-order` on Sol did not
show in the messages, for a picking run's messages to read the stage's file each time (*"i adjusted weight on sol,
but from the message i received it does not pick up the updated weight and select the mode i put most weight on."*;
*"yes, make the message read the file each time. but i don't want this to be a patch."*); after an audit of every
road that continues from or cites an earlier result, for a run's state to be read before its result (*"Before we
actually try to read the data, we need to know, is it safe or correct to use any data there, right?"*; *"Go
ahead."*); after a Sol job reached its time limit with no warning near it, for the time limit's design (*"yes, write
the time-limit design into the documents"*). The review was asked for (2026-12-31: *"start review round 1, make sure
to check the correctness. and check parser and user script support to make sure all things are consistent. evaluate
the impact of your past work to define its impact and thoroughly review all components holistically."*), with what
matters about a change to how runs are read (2026-12-30: *"i care if a result would be able to continue, be cited,
or be correctly parsed"*), and its last readers for fit with the framework and for readability (2026-12-31). The
person's choices of 2026-12-31: a result file in no run refused by the run's doors, the Results tab still listing
it (*"keep the refusal for now"*); what is still to come decided by one door (*"One shared function"*); the
citation's words (*"Change it"*); the parsers' two meanings of `run_state`, later.

## The change

1. **What is to come, composed each time it is asked** (`execution/runs-of-points.md` § 1.2, rule 4, § 2.1, § 2.3;
   `execution/run-reports.md` § 2.8; `engines/vibration-raman.md` § 3.1; `engines/vibration-siesta-run.md` § 3,
   § 7a): the kind table's record names a `queue` part (a SIESTA vibration's `vibration_phases:queue_of`), which
   launch copies into the run's index; on the job one door, `runpoints.rows_and_queue`, composes what is to come
   from the stage's files each time the pick, the monitor's count or the pace asks, and on this machine
   `continuation.points_state`; the index stores no turns and no queue words. A weight changed between two picks
   shows in the next message; the force-constant milestone says what comes next; after a failed call the walk
   names that call next.
2. **A run's completeness, and one function for a run's result with its state** (`execution/running-a-job.md`
   § 4.0, § 4.2; `execution/architecture.md` § 2.1, § 3.2; `execution/job-system.md` § 5.4): each state's
   completeness (`RunStatus.completeness`: complete, partial still arriving, partial final, none);
   `continuation.read_run`, the one door for a run's state of any kind, and `run_result` / `stage_result`, the
   state first, then the file; `continuation.usable`, `stage_run_state` and `materialize.newest_on_label` gone;
   a state said in `status`'s words (`status_words`) and the clause "; its run: …" by one function
   (`its_run_words`).
3. **Every road that continues from or cites a result reads its state first** (`engines/transport.md` § 3.1;
   `engines/transport-reuse.md` § 5, § 7, § 11; `engines/transport-tab.md` § 2; `engines/stages.md`;
   `execution/job-system.md` § 5.4, R-L47): a transport citation asks the cited folder's kind first, then its
   run's state, then a finished run's verdict; what to cite said as "the folder of a finished optimization's run,
   or a structure pair's .xyz that records its optimization", composed from the kind table; a warm launch again
   from a run still going refused, naming `--cold`; `status`, the sweep table, the Raman across the stages and
   the relaxation's words say "; its run: …" where the run is not complete; a stage folder the description no
   longer holds refused by name.
4. **The relaxation record's two facts** (`model/parse.md` § 5b.1; `execution/running-a-job.md` § 4.2;
   `execution/job-contracts.md` § 6.1b): `run_state` the run door's answer, `file_ending` the output file's own
   ending; an older record's `run_state` read as its `file_ending`, said.
5. **One truth for each optical call, its run's** (`engines/vibration-raman.md` § 2, § 3.2; `engines/vibration.md`
   § 4.9, § 6.7; `engines/vibration-siesta-run.md` § 8; `model/datafiles.md` § 9; `execution/job-contracts.md`
   § 6.1b): each call's state from the run's rows (`vibration_phases.side_states`), read by the Raman view, the
   cuts, the merged rows and the export; the result and the optical data file no longer copy call states, an
   older file's copies noted as retired, not read; no writer writes the phase value `running`; the phase underway
   answered by one door (`spectra.results.phases_of`), served to the page and asked by every *yet* sentence.
6. **A result read in its run** (`engines/vibration-frames.md` § 1; `model/parse.md` § 3): the run's doors and the
   Spectra page read a result at its run's root or in one of its call folders and refuse a result file in no run
   in one sentence; the record readers still read any copy. *Write frame set…* works on a result finished by hand,
   the set saying it names no run.
7. **The pages** (`web/spectra.md` § 2, § 3, § 6, § 7; `web/web-api.md` § 5a; `web/presenters.md`; `web/tabs.md`
   § 4): the Spectra page's status line "Run stopped — …" and its sentences without "yet" after a stop; the
   sweep presenter and the stage note drawing a stage's state; the Transport page's label, button title and picker
   hint in the one phrase.
8. **The shipped example runs made again** (`engines/vibration-frames.md` § 6.1): each carries its launch record,
   its markers and the files its done door asks for, and reads *finished*.
9. **The time limit said before it comes — its design** (`execution/run-reports.md` § 2, § 2.1b; `execution/
   runs-of-points.md` § 4.5, § 4.8; `execution/running-a-job.md` § 3.6; `execution/job-contracts.md` § 6.1b;
   `engines/vibration-siesta-run.md` § 2, § 3, § 7a; `engines/transport.md` § 2a.11): `wall_near` an hour before
   every job's time limit, once a job; the early warning saying its words; one time check before every point any
   walk starts, ending the walk where the time left cannot hold the point. Its code is a later release.

What changes in the files molbuilder writes: a SIESTA vibration's `.spectra.json` and `.spectra.nc` no longer copy
each optical call's state, and its `.optical.nc` stores no frame `state`; a run of points' index stores no turns
and no queue words; a relaxation record names `file_ending` beside `run_state`. No format version moves; an older
file reads, its retired keys said.

## Code review

Round 1 had 11 readers: correctness and one home for each of four parts (runs of points and the time-limit design;
a run's state before its result; the Raman call states and the phase flags; the parsers and a person's scripts and
notebooks), a whole-system impact sweep, a reader of the pages and a reader of the notes and tests. Round 2 had 11
new readers in the same places, its sweep running 2.116.x and 2.119.0 files and preps on the new code. The last
stage had 10 readers, four of them reading every touched file whole in their area. Then came four readers of the
last fixes and a reader of the very last fixes.

**Lessons.**
- A run's state is read before its result (the person, 2026-12-30: "Before we actually try to read the data, we
  need to know, is it safe or correct to use any data there, right?"): one truth for each call, its run's, never a
  copy kept in the result.
- What is to come is composed each time it is asked, never stored (the person, 2026-12-30: "yes, make the message
  read the file each time. but i don't want this to be a patch.").

### Round 1 — 29 findings

| finding | verdict |
|---|---|
| A benchmark trial read under its stage's names: `jobs status` and the Jobs tab said a finished trial never started, and the read wrote an end stamp into its record | fixed: a run of one read by its own run handle; tested |
| `postprocess.raman_view` on a result named by a relative path failed with a raw error | fixed: the run a result file belongs to found by one door, at the run's root or in one of its call folders; tested |
| A result finished by hand, in the force-constant call's folder, read with no run: each side with no spectrum said *not ended*, its modes counted computed | fixed: it reads its run's call states, on the page and in scripts; tested |
| An older optical data file's per-call states dropped without a word | fixed: said with their values, as the older-files rule asks; tested on a 2.115.0 file |
| The Spectra page after a stopped PySCF probe: a mode never reached said *not in the run's selection* | fixed: whether the mode was left out decides; *yet* only while the run goes |
| The Spectra page after a stopped PySCF run with Raman and infrared: SIESTA's sentence *no mode on has both of its sides done yet* | fixed: the words of a run that recorded no Raman (`web/spectra.md` § 2) |
| *relaxation run* left in a Transport refusal and the page's hint | fixed: *an optimization's run* |
| A launch again from a run still going: its state said unlike `status`, `--cold` named in prose | fixed: the state in `status`'s words, the refusal ending with the launch lines to type |
| The citation comparing a run's state with *finished* by hand | fixed: it asks the completeness |
| The walk's own test of a run that ended and left nothing, beside the door that answers it | fixed: it asks that door |
| A run's state read twice for one answer (the steps table, the web load, the citation), two answers if the run ends between | fixed: the state the caller holds handed on |
| The relaxation record's words *(its run running)* | fixed: *(its run: running)*, in the sweep table, the Raman across the stages and their pages too |
| The older relaxation record's rule written in two modules | fixed: one row; the pair's sidecar keeps its own for a load-time import cycle, its note says why |
| `execution/running-a-job.md` § 4.2's words table with no row for the record's `run_state` and `file_ending` | fixed |
| The time-limit documents: the job's own reason for a point not run read by hand in two readers; the slack's export a local string and the renderer unable to render the time check; `jobset.points.record_part` in no document; § 2.3's writers of `not_run` missing two report steps | fixed (4): one door, `runpoints.own_not_run`; one export door, `runwrap.wall_slack_export`, the time check rendered for every kind; `record_part` named; the writers listed |
| The words of a call's end copied by hand from the run of points' words; the reason for the retired call states written twice | fixed: derived; one reason |
| Notes left untrue: a module's users listed twice, a name missing from its list, a page comment, a view's signature, the result class's note, the optical data reader's note, the `computed_in` row, the opener's module note, a reader's callers | fixed (6) |
| The project profile's run-state bullets | fixed |
| Tests: a fixture pairing a finished reference call with a running Raman phase, which no release wrote; a test named for a sentence it no longer checks; the script doors' cap; an older relaxation record read as `file_ending` untested | fixed |
| A picked call whose start could not be copied stays in *left to run* until the run ends | left as is: it needs a failed copy, and the count corrects itself at the run's end |
| The plan's text of the two code steps, and the version | fixed at the close: both items closed, 2.119.1 |

### Round 2 — 31 findings

| finding | verdict |
|---|---|
| `execution/job-contracts.md` § 6.1b's list of keys said and not read, without the call states this release retires | fixed |
| The optical data file's `computed_in` defined as *empty where it has not ended*, untrue of a call not run or left out | fixed: empty for a call that ran in no run — not ended yet, not run, or left out |
| Notes still saying a result read in no run reads *not ended*, a case now refused | fixed |
| Two lists of users and owners short (`persist.key_places`; `engines/vibration.md`'s module map and § 6.7) | fixed (2) |
| A launch again read the run's state twice: the state it held was not handed to the opener | fixed: handed on |
| A state line built by hand beside `status_words` (transport reuse, the CLI); `execution/job-system.md` § 5.4 saying every continuation line reads as `status` | fixed: `status_words` asked; the sentence narrowed to the refusal and `status` |
| The citation's short form, *an optimization's run*, spelled in eight places | fixed: composed from the kind table |
| The infrared's reason decided from the phase flag alone: a stopped PySCF run with infrared and Raman said *the run has not computed its infrared yet* | fixed: the run's state handed; no test, no road reaches a stopped PySCF run |
| The Spectra page's change check leaving out a stage's state, so a stage's note lagged | fixed |
| The force-constant milestone and the first optical call's start saying what comes next before the first pick; after a walk ends on a failed picked call, `status` naming that call next | accepted (2): visible changes, in the changelog |
| The phase indicator's guard for a stopped run lost with the old version rows | fixed: tested on the stopped run |
| Round 1's two Spectra page fixes untested | left as is: no road reaches a stopped PySCF result |
| A test pinning a reason string no document states | fixed |
| *Write frame set…* on a result finished by hand: shown, then refused | fixed: written from the result as a script does, the set saying it names no run; tested |
| The pages composing `status_words`' rule themselves | fixed: the words served, the pages draw them |
| The relaxation record's words comparing the run's state with *finished* by hand | fixed: the completeness |
| `vibration_frames`' module note and `engines/vibration-frames.md` § 1 missing two imports and the load's use | fixed |
| `model/parse.md` saying the layer's other readers read any file, untrue of the steps reader and the Raman order reader | fixed |
| Five answers changed beyond the release's list: a calculation member that does not read; a removed stage's member read by its run's state; the preview saying *still running* before the launch refuses it; the kind refusal naming the full path; a scratch or shared folder below a run finding its run | not a defect (5): each intended, or a case no one meets |
| `engines/optimization-postprocessing.md` saying the steps reader gives no state for a file in no run, which it refuses | fixed |
| The vibration guide's first printed lists out of date with the examples | fixed |
| A parse result's `run_state` comment keeping the former meaning | fixed |
| A relaxation taken over from a run computed before this release written into the new result in the former shape, noted at every read | fixed: written in today's shape; tested |
| A run prepared by 2.116.5 or 2.119.0 and launched again on the new code runs and finishes right, while the documents say such a prep is refused | not a defect: the time check's documents describe its code ahead of it, and the refusal comes with that code |
| The export copying a stopped 2.119.0 optical data file as written | not a defect: documented |

### The last stage — 45 findings

| finding | verdict |
|---|---|
| The count's examples in `execution/run-reports.md` stopping before what is to come | fixed |
| Two monitor comments pointing into the archived plan | fixed |
| The pick's note implying the index's record of the pick holds the queue's words | fixed |
| The call states' helper taking three shapes, a route guessing which | fixed: one shape, the run's rows |
| The sweep table drawing the served words raw, dashes and backticks shown | fixed: drawn by the code-words rule |
| The Spectra page's run clause joined by *— the strength depends on it —* | fixed: *; its run: …*, as everywhere |
| The page testing *finished* by hand | fixed: the load serves the completeness |
| A second spelling of the relaxation flag on the page, for a value no writer writes | fixed: dropped |
| What is still to come decided in two languages, the page's phase steps and the infrared's reason | fixed by the person's choice, *"One shared function"*: one door, `spectra.results.phases_of`, served as `phases`, asked by every *yet* sentence |
| The page's load capturing an earlier run that is always empty | fixed: dropped |
| A stale note of the page's run answer | fixed: it points to `web/web-api.md` § 5a |
| *a finished optimization's run's folder* on the Transport page | fixed by the person's choice, *"Change it"*: *the folder of a finished optimization's run* |
| The Raman view's way on saying *has not computed its Raman yet* from the file alone: a stopped PySCF run told its Raman was still coming | fixed: by the phase door, *yet* only while the run goes |
| The note of the not-computed reason covering a case it does not | fixed |
| Empty defaults for the call states at the Raman view's doors, which no caller uses | fixed: required |
| An identity test standing for *the record states its ending* | fixed: one named test both ask |
| A frame set written from a result read its run twice; a vibration read from a file read the run for nothing | fixed: the place decided first, the run read once |
| `reading=` with two meanings across four modules | fixed: one meaning, the run of points' reading |
| A run's state when not complete computed beside its owner | fixed: a property of `RunResult` |
| *its run: <words>* composed by hand in five places | fixed: one function beside `status_words`, served to the pages |
| A local name shadowing the run door's `place_of` | fixed |
| `run_state` with two meanings in a notebook: the parser's the output file's ending, the steps reader's the run's state | later, by the person's choice: the parsers' field renamed `file_ending` (the plan's *Inside*) |
| The Raman view with no optical call's spectrum stored saying *no optical call has finished yet* though the equilibrium call had failed | fixed: by the phase door, the call's state said |
| Notes: *the Raman phase so far*; two wordings of the run an optical call ran in; a 19-line comment restating a table; *its phase not ended*; the infrared's reason testing the word *running* | fixed |
| The walk's figure and excerpt in `engines/vibration-siesta-run.md` showing no time check, and its tree dated as a real run while listing the time check's script | fixed: the check drawn, the tree undated |
| The plan's text of the queue step saying *every wake that speaks* | fixed at the close: the item closed with the release |
| `web/web-api.md` and `web/results.md` saying the load serves no run for a file of no run, a file now refused | fixed |
| `web/spectra.md`'s test list not naming what the follow test pins | fixed |
| The structure pair's own older-record row untested | fixed: tested |
| `process/testing.md`'s pages row missing a helper | fixed |
| Tests reading `computed_in` as *computed*, though a failed call has it too | fixed |
| Tests built by hand (a refusal parsed and an order composed, a redundant check, a mode read from a folder number, a hand list of phases) and two long passages (`web/results.md`, `engines/transport-tab.md`) | fixed |
| Two guards that pass on 2.119.0 | not a defect: their notes say why |
| `vibration(path)` of a run not complete, not saying the run's state | not a defect: `execution/running-a-job.md` § 4.2 says a partial result *may* show its state; it rides beside the result, `NamedResult.run_state`, for a script to read |
| `engines/optimization-postprocessing.md` quoting a refusal the steps reader does not say | fixed |
| The frames notebook printing a dihedral's sign flip, *from 180.0° to -147.6°* | fixed: the change from the first frame, within (−180°, 180°] |
| The note of a frame set written from a result finished by hand, one 90-word sentence | fixed: shorter |
| *; its run:* in one place, *, its run:* in another | fixed: one function |
| A fallback in the run reader for a run folder with no stamp, which no case reaches (none of about 7,600 tests did) | fixed: removed; a record that does not read said *unreadable* |
| `read_run`'s answer read by bare index | fixed: a named tuple |
| The citation condition naming a vibration's folder by hand, added to a transport folder's refusal too | fixed: dropped; the refusal by kind names the kind |
| The launch opener reading a state no caller leaves unset | fixed: removed |
| `status_words`' rule stated in no document | fixed: `execution/running-a-job.md` § 4.2 |
| A continuation's detail leaking into the ledger and Task setup's default | fixed |
| Readability in part B: a refusal's dashes, two long notes, a broken reflow, a shadowed name, two imports merged, a state tested by negation | fixed |

### The four readers of the last fixes — 16 findings

| finding | verdict |
|---|---|
| The clause *; its run: …* joined by six callers each typing its joiner | fixed: the function returns the clause with its joiner |
| Two wordings of *a transport calculation cannot cite this* | fixed: one constant |
| A named result reading its run's state again after its resolution read it | fixed: the state kept from the resolution |
| A state argument no caller needs after the opener's fix | fixed: dropped |
| The opener's module note naming the wrong door | fixed |
| `execution/architecture.md` § 3.2 without `its_run_words`; a module note's imports; a Transport page comment's wording; the citation phrase spelled in four places | fixed: one composer on the kind, the rest made true |
| `web/spectra.md` § 6's load row, diagram, doctest and sweep row behind the served answer | fixed |
| The Spectra page's *no mode on has both of its sides done yet* whatever the run's state | fixed: *yet* only while the phase is to come; tested |
| Page comments and a guard describing arguments that are not there | fixed |
| `status_words`' note naming a renamed function | fixed |
| The relaxation summary reading the flag, not the phase door | fixed |
| The project profile without `its_run_words` and `phases_of` | fixed |
| A killed relaxation's *; its run: failed* untested | fixed: tested |
| A test pinning the script doors' cap, which no document states | fixed: the order and *and N more* checked |
| `process/testing.md`'s row of the Spectra route tests missing the frame-set test | fixed |
| A follow test's variable thought unused | not a defect: it is used |

### The reader of the very last fixes — 5 findings

| finding | verdict |
|---|---|
| A test's expectation built from the function it tests | fixed: the sentence written out |
| The Transport button's title and the picker's hint in wordings of their own | fixed: both read the one phrase, its suffix the catalogue's |
| `web/web-api.md`'s example with the joiner twice | fixed |
| A stray blank line | fixed |
| The documents naming the cut `relative_threshold` before its code | not a defect: the vibration API's documents are written ahead of its code (plan) |

**Tally**: 126 findings: 110 fixed, 2 accepted, 2 left as is, 1 later, 11 not a defect. The e2e batch: 25 files,
run one at a time, all passed after three stale expectations were made true and rerun — the force-constant
milestone now says what is next; a loose result refused by the in-its-run rule, the test now copying the
calculation whole; a diagram note whose ";" ended a mermaid statement. The browser check on a local copy (1280 and
1024 px, no page errors): Transport's intro, button title and picker hint in the one phrase; methanol's Spectra
"Run complete ✓ — 12 modes."; CO₂ at 633 nm with no "its run" clause. A real run on isopropanol (SIESTA, 61
optical calls planned, 8 modes on): `raman-order` changed between picks and in the middle of a pair — the next call
followed the file as it was at once ("optical 2 of 61 done · next mode 11 (1034 cm⁻¹), +δQ (weight 8)"); stopped
in its optical calls — `status`, and the Spectra page's "Run stopped — … (1 failed, 53 not run) …"; launched again
— it took over the seven calls done and finished (17 of 61 done, 44 left out); an uninterrupted `--cold` run gave
the same 17. The same run found the SIESTA infrared defect the next release fixes (the plan's item 2).
