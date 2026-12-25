# 2.116.3 review record — the Send line follows the sidebar

Release 2.116.3 (2026-12-24). Found on Sol while the validation runs were prepared from the browser: on the Spectrum
tab, a Send refused in one folder (*proj/spectrum is too high in the tree …*) kept its refusal under the button after
the sidebar moved to another folder, the line above it already naming the new one. The Structure optimization tab
kept its *Wrote … into* line the same way. The person approved the design (2026-12-24): the line under Send empties
at a folder move, on both tabs, through the one follower.

## The change

1. **The last Send's answer goes at a folder move** (`web/tabs.md` § 3; `web/spectra.md` § 5 points there):
   `lib/task-handover.js` `followWhere(projects, el, onMove, say)` calls the tab's `say(null, "")` when the folder
   changes, before the live check is asked again; a file clicked in the same folder, or a Send's own
   `publishFolderChanged`, is no move. The Spectrum tab passes its `send-status` writer; the Structure optimization
   tab `_handoverSay`, which hides the line while it is empty, as the page ships it.

No file format, schema or version changes; the server is untouched.

## Code review, one round

Two readers: pages (p) and notes-and-tests (nt).

**Lesson.** A follower that is called once when it subscribes runs its "on a move" work at load too: a line it
empties must rest as the page ships it, hidden when empty.

| # | finding (readers) | verdict |
|---|---|---|
| 1 | the follower's first call, at subscribe, empties the Structure optimization tab's line and `_handoverSay` un-hides it: a blank line (about 22 px) at every load, and again after each move (p1, nt1) | fixed — `_handoverSay` hides the line while it is empty (`n.hidden = !text`); the build test asserts it hidden at load and after each move |
| 2 | the Spectrum test builds its tree without `isolated_projects_root`, unlike its neighbours (nt2) | fixed — the fixture asked |
| 3 | `tabs.md` § 3 "one follower moves all three" — the follower moves the line, the check and the Send's answer, not the Send (nt3) | fixed — the three named |
| 4 | the hand-over header lists `say`'s kinds without `null`, which the follower now sends (nt4) | fixed — "or null, the neutral line -- (null, "") empties it" |
| 5 | the Spectrum test's wait copies the code's exact "Writes into …" sentence (nt5) | fixed — `to_contain_text` of the folder |

Tally: 5 in = 5 fixed + 0 accepted + 0 later + 0 left as is + 0 not a defect.

## The reader of the last fixes

One new reader of the five fixes. None has a defect: every caller of `_handoverSay` that means to show an answer
passes words, so none is hidden; the Spectrum tab's line is not hidden by its page and keeps its one line reserved.

| # | finding | verdict |
|---|---|---|
| 1 | the build test reads the answer's text, which Playwright reads hidden too: its `to_be_hidden` checks would pass if every answer were hidden (`n.hidden = !text` gone wrong) | fixed — `to_be_visible` after the *Wrote* line and after the refusal, each later `to_be_hidden` a change from a line the person saw |

Tally: 1 in = 1 fixed + 0 accepted + 0 later + 0 left as is + 0 not a defect.

## Checked

- **Each new test** seen failing on 2.116.2 at its assertion: the build test at the first move, its *Wrote … into*
  line still shown; the Spectrum test with the Sol walk's refusal, *proj/spectrum is too high in the tree …*, still
  under the button after the move.
- **End to end**, the two files the change reaches, each alone: `test_build_e2e.py` 27 passed,
  `test_spectrum_form_e2e.py` 8 passed; the hand-over's page test and the documents' tests, 36 passed.
- **All rounds**: 6 in = 6 fixed + 0 accepted + 0 later + 0 left as is + 0 not a defect.

## Visible changes

- The Spectrum and Structure optimization tabs: the line under Send empties when the sidebar moves to another folder
  — *Wrote … into* or a refusal alike; on the Structure optimization tab the empty line rests hidden.

## Removed

Nothing.
