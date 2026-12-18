# 2.112.1 review record — a note you clear stays cleared

Release 2.112.1 (2026-12-18). The person, on Sol, seeing Task setup's twelve notes of old job records (*jobs/662…json:
sequence: not stated — no job was a sequence of groups before 2.26.0 — read as none*) on every page: "i already cleared
them and they keeps coming back?"; "i am not saying the messages are wrong, i am saying they are persistent". The design
approved: a note cleared from the notification bar is remembered in this browser and not shown again; one not cleared
still shows on each page; the server keeps saying every note.

**Cause.** The one reader of an answer (`lib/server.js`) showed each note *once a page*, its memory a set that lived
as long as the page: every page load or browser tab started empty, and the bar's ×, Esc and *Clear all* were heard by
nobody.

## The change

1. `lib/app-notifications.js`: `show({…, onClear})` — called once the row is cleared (its ×, Esc, *Clear all*, a
   caller's `clear`); `clear` and `clearAll` call it for each row they remove.
2. `lib/server.js`: a note the person clears is kept by its words through `pagePrefs` (`notes_cleared`, lasting);
   `_showNotes` counts every note said on its page, then skips showing a cleared one — so the Export bar's line
   (`ownSaid`), handed what no answer before it on the page gave, is as it was.
3. Text: `notifications.md` § 1, § 3, § 5; `ui-contract.md` § 12; `web-api.md` § 1 (a pointer, its restatement
   dropped); `runtime.md` § 3; `page-prefs.js`'s header (a pointer, its stale list dropped); `downloads.js`'s comment.

## Review — one round of four readers (correctness, one-home, notes and tests, pages), then a reader of the fixes

**Lesson:** a rule that lets one thing go unshown changes what *"shown"* meant to every other reader of the same set —
the Export bar's line was handed what the bar had not shown, so a note skipped without being counted came back there.
Say what a set records (said on the page) rather than what one reader does with it.

| # | finding | verdict |
|---|---|---|
| R1 (all four) | a cleared note came back on the Export bar's line on every later page | fixed (the person's choice) — counted said on its page, then not shown; the Export line is 2.112.0's. Dropping cleared notes from the Export line too was declined: it would drop an export's own sentences |
| R2 | `web-api.md` § 1 restated *once a page* | fixed — a pointer to `ui-contract.md` § 12 |
| R3 | `page-prefs.js`'s header restated `runtime.md` § 3's list, stale | fixed — a pointer |
| R4 | the test passed on three wrong codes (remember on show, session-only storage, *Clear all* not remembering) | fixed — widened: two notes, back on page 2 uncleared, *Clear all*, none on page 3 after the browser closes, the Export ask handed none |
| R5 | the changelog row omitted the third kind of note (the Sol notes') | fixed |
| R6 | the test map, an *as before* comment, comments not pointing to `notifications.md` § 3 | fixed |
| F1 (fixes reader) | `ui-contract.md` § 12 still said the Export bar is handed *the notes the notifications have not shown* | fixed — *the notes no answer before it on the page gave*; the neighbour test's docstring alike |
| F2 (fixes reader) | with *remember on show* the test crashed on a missing *Clear all* before its assertion | fixed — the click tolerates its absence, the test fails at the rule |

Tally: 13 findings in (the four readers' overlapping R1 counted once) = 8 rows, all fixed.

## Tests

| change | its test — where it fails |
|---|---|
| a cleared note is not shown again in this browser; one not cleared comes back; the Export line handed none an earlier answer gave | `tests/test_reading_by_key.py::test_a_note_the_person_cleared_is_not_shown_again_in_this_browser` — on 2.112.0 at `shown3 == []`; on round 1's tree at `handed == []` |
| each note once a page; the Export bar handed what the page had not said | `…::test_a_pages_notes_are_on_its_answer_and_shown_once` — a guard, passing on both |
| the bar's rows, × and *Clear all* | `tests/test_app_notifications_e2e.py` — a guard, passing |

The test's pages run the bar's classic source again for each page: Node loads a classic file once whatever its
query, so a re-import kept the first page's bar (its rows counted ×2).
