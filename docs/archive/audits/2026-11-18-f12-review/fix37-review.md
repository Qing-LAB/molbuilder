# F12 fix 37 (the activity share, 2.93.0) — the review

**Verdict: closed with 2.93.0.** R3d2d's fourth part ([`plans/plan.md`](?doc=plans/plan.md) § 1): the share of the
strongest a mode must exceed is the person's to judge, when the results are read, the stored classes kept at the default;
each IR and Raman number drawn beside its own channel's mark, PySCF and SIESTA alike.

The lessons: **ask what the person sees, not what the record holds** *(the user: "i thought we have explicit active marks
on IR and Raman, it is never an overall verdict")*: the record held each channel's mark all along, but the page drew only
SIESTA's Raman one, so the first build's box acted on nothing a person could see on the commonest run; two round-1 readers
found it, and the user's answer — every column marked — made the box act everywhere. **A rule's exception is the
person's**: the build read 2.92.0's Raman view files at the default share, an exception to the export family's
*refused — export again* that nobody had decided; two full-text readers found it, and it went. **A format named is a
format measured**: "three significant figures" by `%.3g` wrote 38.98 as `39` and 999.6 as `1e+03`; the user chose true
three figures.

## The user's decisions

- 2026-11-30: the threshold *"a sensible explicit parameter for the user to judge"*, set *"When reading results
  (Recommended)"*; each channel's mark — *"i thought we have explicit active marks on IR and Raman, it is never an overall
  verdict"*, *"Yes, mark each column (Recommended)"*; *"True three figures (Recommended)"*; each stage's fixes — *"Yes,
  apply all"*.
- **Mine, said to the user**: the name `activity_share` and its one reader; the stored classes at the default, never
  rewritten; the page's greyed default from the page's constants; the constant renamed `DEFAULT_ACTIVITY_SHARE`; PySCF's
  marks at another share in a script through `postprocess.activity_classes`; the export's refusal naming the Raman view;
  the infrared view's cut sentence not drawn on the page (no chapter asks it; the box states the share).

## What was built

`spectra/activity.py` (`read_share`, `DEFAULT_ACTIVITY_SHARE`, `channel_cut(…, share=)` reading it, `ChannelCut.share`,
`stated`, `relative`, `value_words` in true three figures, `words_beside`); `spectra/derived.py` (`activity_classes(…,
share=)`, the stored classes at the default); `spectra/results.py`; `spectra/infrared.py` (each mode's `ir_active`, the
view's `cut`, the share read first); `spectra/raman.py` (`raman-view@6`, `/verdict/share`, `@5` refused); `spectra/export.py`
(`--activity-share`, its refusals); `data/kind_table.toml` (the export ask); `postprocess.py` (`raman_view`,
`infrared_view` `activity_share=`, `activity_classes`); the load route (the share asked, said back, the classes and views
at it, the words served, the default among the page's constants); `core.js` and the inspector template (the box, each
cell's mark and words, the CSV's mark columns and unrounded numbers, the filter). Documents: `engines/vibration.md`
§ 5.10 ②, § 5.11 § 10, § 6.3, § 6.5, § 6.6, § 8.1, § 9, § 14; `engines/vibration-postprocessing.md` § 1–§ 3;
`model/datafiles.md` § 1, § 5a, § 9.4; `model/parse.md`; `execution/job-contracts.md` § 6.1; `execution/job-system.md`;
`web/spectra.md` § 2.1, § 3, § 3.2, § 3.3, § 6, § 7, § 10; `web/web-api.md`; `web/presenters.md` § 2, `web/results.md`,
`web/projects.md`; `science/vibrational-optical-response.md`.

## Round 1 — five readers (correctness, one-home, notes and tests, pages, API): about 20

No wrong answer at the default share. Fixed: the rule's own door taking any share (a share of 1 meant as 1 % judging every
mode inactive on the guide's road); the guide's PySCF example not running on the run it names; the export's refusal sending
a person round a circle; the box's greyed default; the CSV's verdict column not naming the share; five untested
behaviours; notes. **The user's decision** on the box showing where nothing answered it: every column marked.

## Round 2 — five new readers: about 20

No code defect. Fixed: a number reading `0.00` beside one reading `0.00 inactive` (every marked number in the door's
words); the export's circle on PySCF; the greyed default lost on a remembered share (from the page's constants); the
filter not matching *inactive*; the constant's name; five missing tests; facts stated twice.

## The full-text pair and the discipline reader: 1 the user's, about 14 low

Fixed: the `@5` read (the export family's rule, *"Yes, apply all"*); the CSV rounding a marked number to four decimals;
three figures not three (*"True three figures"*); the export wording the route's refusal itself; the guide importing
outside the one scripting layer; the infrared view reading the share last; a PySCF infrared mark untested on the page;
comments; facts stated twice. Left as is: the Update path's three class keys; the infrared cut sentence.

## The reader of the last fixes: 3 low, all fixed

No code defect; the three figures, the `@5` refusal, the CSV, the export's words, `postprocess.activity_classes` and the
infrared view's order each true. Fixed: a sentence describing `raman-view@4` as holding what it never held; "any other
refused" stated in `datafiles.md` § 1's row beside its owner; § 2.1 restating what the load door serves. Then the fast
suite, 7197 passed, and end to end 160 passed in five files, each alone — the vibration's, the results' and pages',
SIESTA's vibration, the 500 Ry step, and the vibration notebook's (still running as written; its catch-up to 2.89–2.93
is the next release, the user: *"we need always synced notebook to explain all the design api and considerations
involving the vibration module"*).

## Topic → test

| change | test | fails on the old code |
|---|---|---|
| the share's one reader, the rule at a share | `tests/spectra/test_activity.py` | a mutant ignoring the share; round 1's `channel_cut` taking any share |
| the load door at a share | `test_blueprint.py::test_the_load_door_serves_the_classes_at_the_share_asked` | 2.92.0 (mode 4 True) |
| a script's infrared view at a share | `test_blueprint.py::test_a_scripts_infrared_view_marks_each_mode_at_the_share_asked` | a mutant not passing the share |
| two channels' classes moving | `test_activity.py::test_a_class_changes_with_the_share_on_two_channels` | a mutant keeping IR at the default |
| the Raman and infrared views and export at a share | `test_siesta_vibration_e2e.py` Raman node | 2.92.0 (`{3: True}`) |
| the page: box, marks, words, CSV, remembered share | `test_siesta_vibration_e2e.py` page node; `test_spectrum_results_e2e.py` remembered-settings and infrared-cell nodes | the round-1/round-2 trees, a mutant `_irActiveOf` |
| the export's refusals | `test_spectrum_results_e2e.py` PySCF export node; the Raman node | the round-2 tree |
| three figures | `test_activity.py` words rows | the round-2 tree |
