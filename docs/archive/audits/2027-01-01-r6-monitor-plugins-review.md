# 2.120.0 review record — monitor plugins: a run's result kept current as it goes, one line for each stage, and `jobset consolidate`

Release 2.120.0 (2027-01-01). A continued SIESTA vibration on Sol showed a list of SCF calculations and no spectrum
until its end: its result was written by three hand-picked ways, and a continued run skipped the first. The person
asked for a framework, not a patch (*"the monitor is a framework … using that as a mechanism to do the correct
cleanup/maintainance/report"*), and for its review to go on until a round found nothing (*"do another holistic full
text code review and when you find no issues, start talking to me again"*; *"fix must be at framework level, with
unified api and config-driven design. do not patch and hack"*).

## The change

The design is [`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md); what changed for a person is the
changelog's row. One writer of a SIESTA vibration's result, the plugin `spectrum`; the finish step gone.

## The rounds

| round | readers | found | verdict |
|---|---|---|---|
| design | one design reader | the order of events and the second copy of a point's state | four changes, agreed by the person |
| 1, 2 | new readers each, correctness, one home, notes and tests, pages | defects, each against its chapter | fixed at the owner |
| 3 | new readers | three small: a run planned before its lock was taken; `consolidate` naming the lock, not the job; a stage with no run said bare | fixed |
| 4 | two independent full readers and one of the fixes | one defect, older than the change: a run killed at its time limit said an imaginary mode was pushed; wording | fixed |
| 5 | a full reader and the discipline reader | no wrong answer; one list of words written twice; wording | fixed |
| last fixes | one reader | no defect; a test that did not reach the writer it was for; five wordings | fixed, the test seen failing with the rule taken out |

## What the round taught

- **A failing test is read to its cause, old or new.** The one failure in the fast suite was called old twice. It had
  caught a mistake of 2.119.0: two browser test files that stopped the suite being collected where the browser library
  is not installed. The cause was a missing mechanism, one shared door to that library; 24 files had imported it by
  hand ([`process/testing.md`](?doc=process/testing.md) § 4, § 7).
- **Reading found what the slow tests did not**, and each round's hurried fixes were where the next round found most.

## The tests

The fast suite: 8133 passed, the one failure fixed and passing. The nine engine tests that failed on the first build
pass, on real SIESTA and TranSIESTA runs. Not run: a stop at the time limit, the lock held by a live job, and
`consolidate` beside one, on a scheduler; these were read, and the functions asked on copied folders.
