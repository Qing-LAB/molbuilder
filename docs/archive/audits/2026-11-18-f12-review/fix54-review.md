# F12 fix 54 (the side rail fits the pane, 2.99.1) — the review

**Verdict: closed with 2.99.1.** R4's first item, the side rail's height (from R3f): measured on the real pages at
1280×800 — a tall rail's last 192 px (Task setup) / 208 px (Transport) below the window's edge, its top cut off at the
page's end — then the change brought to the user: "Small script, two pages" over a size container on every page's pane
(MolView's fixed menus). `lib/page-aside.js` measures the room the rail has; `ui-contract.md` § 3.1 states it.

The lesson: **a test of a fit checks both edges** — that the thing stays inside, and that it uses the room it has; the
first test checked only the first, and a measure taken before the page's cards loaded passed it.

## Round 1 — 2 readers (pages, notes-and-tests)
Pages (P), notes-and-tests (N). Explained to the user before any fix.

| id | finding | verdict |
|---|---|---|
| P-1 / N-1 | the room measured from how far the pane scrolls, taken before Task setup's cards loaded, kept too small — on a tall window nothing measured again (the rail 501 px holding 835) | fixed — read from the layout: each enclosing box's bottom padding and margin |
| N-2 | the test checked only that the rail stays inside, not that it fills its room, and no resize | fixed — the room used at the page's end, a second window height |
| N-3 | the test's "top" sample was not at the page's top; its docstring's rule not § 3.1's | fixed |
| N-4 | `form-components.css` and `task-setup.md` still blamed the viewport; the test file's list of what it drives | fixed |
| N-5 | "as before" where the fallback is 4 px taller; the plan's size-container sentence | fixed — the plan at its update |

Tally (counted from the table): 5 rows — fixed 5.

## The reader of the fixes — 1 new (pages)
Measured both pages in Chromium, scrollbars shown and hidden, at 1280×800, 1920×1080 and 2560×1330, before and after a
folder loads, at the page's top and end, after a resize and with the notices bar open: the rail whole, filling its
room; the room 28 px (Task setup) / 40 px (Transport) under the pane, whatever the content. No code or layout defect.

| id | finding | verdict |
|---|---|---|
| L-1 | this record said the fallback is 4 px shorter; it is 4 px taller | fixed |
| L-2 | the changelog: "allowed the window's full height" — it was the window's height less 20 px | fixed |
| L-3 | `page-aside.js`'s header: "the page's margins" where Task setup's 28 px is a padding | fixed |

Tally (counted from the table): 3 rows — fixed 3.
