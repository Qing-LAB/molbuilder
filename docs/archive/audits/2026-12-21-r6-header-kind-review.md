# 2.115.3 review record — the Results header names the open file as the menu heads it

Release 2.115.3 (2026-12-21). K2695-11, its first part: one file, two names — the Results header's kind showed the
viewer's own name ("Trajectory + SCF history") while the *Result file* menu headed the same file "SIESTA
optimization". The person (2026-12-21) chose the picker's heading, for all six viewers; the "-0.0000" in the same item
dropped ("i feel #3 does not matter"). The contract: `web/presenters.md` § 2; `web/results.md` § 1.

## The change

1. **The contract**: `presenters.md` § 2 — `displayName` is the presenter's own name; `resultCategory` is the group
   heading the menu files sit under and the name the header gives the file it opens: one name for one file in the
   menu and the header, defaulting to `displayName`. `results.md` § 1 — the header's kind is the file's heading in the
   menu.
2. **One function**: the heading worked out inside `groupResultFiles` moved unchanged into
   `resultsFilePicker.headingOf(inspector, path, meta)` (`lib/results/file-picker.js`); the menu asks it with each
   entry, as before.
3. **The header**: `results/viewer.js` asks `headingOf` at mount with the selection's `meta` (the picker's `metaOf`)
   and keeps it (`mountedHeading`) for the two redraws around the file on screen — the same file announced again (a
   tab return) and a walk in the sidebar. `mountedName` stays for the viewer's ready announcement only.

## Tests

- Added `test_inspector_registry_e2e.py::test_the_header_names_the_file_on_screen_as_the_menu_heads_it` — on a real
  SIESTA relaxation, the header's kind equals the menu's heading for the selected file as it opens, after a tab return
  and after a sidebar walk. On 2.115.2 it fails at its first check ("SIESTA optimization" expected, "Trajectory + SCF
  history" shown); on two planted copies of the new code, each redraw drawing the viewer's name, it fails at the
  tab-return check and at the sidebar-walk check.
- Changed `registry_answers`: the `[[heading]]` rows asked of `headingOf`; no row changed.
- Removed `test_results_file_picker_js.py::TestGroupResultFiles::test_falls_back_to_display_name` (a stand-in for a
  default no shipped presenter reaches) and `test_the_viewers_follow_a_real_run_e2e.py::test_the_heading_is_built_from_the_folders_answer`
  (its failure caught by `test_buckets_by_category` and the added test: a planted copy passing the menu no folder
  answer failed both).

## Review

Round 1 (pages, one home, notes and tests) → fixes → round 2 with three new readers → two new independent readers of
every touched module and section whole (correctness; the discipline reader), after round 2's fixes, so they were the
reader of the last fixes too. The targeted tests 16 passed; then each e2e file alone, once:
`test_inspector_registry_e2e.py` 57 passed, `test_the_viewers_follow_a_real_run_e2e.py` 43 passed,
`test_coming_back_to_the_tab_e2e.py` 4 passed, `test_results_file_picker_e2e.py` 1 passed.

**Lessons, in the person's words:**
- "Picker's heading" — one name for one file where a person reads it side by side; the menu's answer was moved, not
  copied, so the header cannot drift from it.
- "why is your solution to reduce review?" — a round that finds no defect does not shorten the review the profile
  asks for; the profile wins over the plugin's default, and the person is not asked to choose between them.

### Round 1 — three readers

| finding | verdict |
|---|---|
| `registry.js` and `_partial_inspector_factory.js` comments describing `displayName` as the heading | fixed — comments |
| the `style.css` status-bar comment naming the viewer's name | fixed — comment |
| the added test's tab-return and sidebar-walk checks not seen failing | fixed — seen failing on two planted copies |

### Round 2 — three new readers

| finding | verdict |
|---|---|
| `displayName`'s line repeating the default stated in `resultCategory`'s line (contract and `registry.js`) | fixed — stated once |
| "one name for one file wherever the page names it" claiming more than the change (the sweep viewer's own title) | fixed — "in the menu and the header"; "the kind", `results.md`'s word |

### The final read — two independent readers

Correctness: no defect; on 23 states driven through the real page scripts, the header's kind equals the menu's
heading wherever the menu lists the file, and nothing else differs from 2.115.2. The discipline reader: no defect;
the menu's groups identical to 2.115.2 by `compare_head`.

Tally: 5 findings = 5 fixed.
