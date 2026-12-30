# 2.119.0 review record — code help in JupyterLab, the examples in marimo's form, the layout's switch on the tab line in two tones, the vibration API named for what it does

Release 2.119.0 (2026-12-30). The person asked (2026-12-29) for marimo integrated with JupyterLab on the notebook
env and code help while typing; for the example notebooks in marimo's form too, about the API; for the layout's
switch on the tab line, *Split view* / *Full view*; for the drawer fixed and the line's first rank in a tone of its
own; for the vibration API named for what it does (2026-12-29, 2026-12-30). The review was asked for (2026-12-30:
"start the review round on this work"). Round 2 found that the marimo team's JupyterLab extension puts marimo's
password on its command line; the person held marimo out of Lab until the selector release (2026-12-30).

## The change

1. **Code help while typing** (`web/jupyter.md` § 7): the language server (`python-lsp-server-base`, `pyflakes`)
   and Lab's `jupyterlab-lsp` in `molbuilder-jupyternb`; its shadow copies in Lab's home
   (`LanguageServerManager.virtual_documents_dir`, a `[lab.home]` row), never in the projects tree.
2. **marimo held out of Lab** (`web/jupyter.md` § 7; `plans/plan.md`): `marimo` in the env, which makes the
   examples' forms; the marimo team's Lab extension not in the recipe, the env rebuilt from it.
3. **Each example in two forms, from one source** (`execution/job-contracts.md` § 2.5): `<name>.marimo.py` beside
   each `.ipynb`, made by marimo's own converter (`example_forms`), written by `molbuilder examples` and every
   installation; both notebooks written to marimo's rule, every printed output the same.
4. **The layout's switch on the tab line** (`web/jupyter.md` § 4.4; `web/tabs.md` § 1):
   `molbuilder.tabLine.control`, the JupyterLab page's *Split view* / *Full view* at the line's end.
5. **Two tones, one meaning each** (`web/tabs.md` § 1): the line's first rank bronze, the page open blue.
6. **The drawer** (`web/projects.md` § 4): the desktop collapse the docked sidebar's alone; the drawer's header
   leaving ☰ its room.
7. **The vibration API named for what it does — the documents** (`engines/vibration-frames.md` § 3.1, § 5, § 6,
   § 9.1; `execution/job-contracts.md` § 6.1b; `plans/plan.md`): `quantum_level_up/down`, `assign_state`,
   `mirrored_pairs`, `more_snapshots`, `mode_numbers()`, a printed `mode_table`; the selection's verbs
   (`select_wavenumber`, `select_freq`, `pick`, `add`, `drop`, `select(activity=…)`); `excitation_nm` and
   `relative_threshold` everywhere. The code is the plan's next step.
8. **Static, or at the laser — in plain words** (`science/vibrational-optical-response.md` § 3): why SIESTA's
   Raman needs a laser and PySCF's does not, SIESTA's Raman in four steps, the two engines side by side.

No file format, schema or version of a file changes. `molbuilder examples` writes one more file per example.

## Code review

Round 1 had 12 readers: correctness and one home for each of six parts (marimo and code help; the examples; the
pages; the vibration design in three slices). Round 2 had 14 new readers, the pages reader and the notes-and-tests
reader among them. Then came two independent readers of every touched file in each of two areas, one of them the
discipline reader, and finally a reader of the last fixes.

**Lessons.**
- A program a Jupyter extension starts is read for how it is handed its secret before the extension is added:
  marimo's came on its command line, which every account reads (the person, 2026-12-30: "hold marimo out of Lab
  until the selector release").
- A name a cell keeps for a function a later cell calls is not the cell's own: marimo drops a `_` name the
  function reads unless it is bound before the function, so the rule is "a name no other cell reads, directly
  or through a function the cell defines".

### Round 1 — 18 findings

| finding | verdict |
|---|---|
| marimo's converter rewrote every cell that repeated an import or a name, losing or moving its comments (vibration: 103 of 403 lost) | fixed by the person's choice: both notebooks written to marimo's rule, each cell copied as written; the form test reads each code cell back |
| The transport example's last part: `B` renamed `B_1`, and a path read from the notebook's folder | fixed: the calculation named through the tree, `structure_dir(...)`, the same in both programs |
| marimo outliving a server that stopped itself | fixed by the person's choice (the group stopped), then removed with marimo held out of Lab |
| The marimo extension finding `marimo` on PATH | fixed (by its path in the env), then removed with marimo held out of Lab |
| The `mode_table` example reusing `motion`, the examples after it printing other numbers | fixed: the table's example named apart |
| *Split view*'s edge turning blue on hover | fixed: the line draws its end |
| The two forms listed as modules; the path survey failing | fixed: each walk of the package's modules leaves the examples out |
| The tab-line test passing with the old blue head | fixed: hues compared |
| The form test blind to a link left unconverted | fixed |
| The switch left on the line once Lab stops, untested | fixed: tested |
| A frame set written before the rename, its step under the former name | fixed: read under today's name, the translation said |
| Notes and documents left untrue (section numbers, the Lab home's folders, "bound", an import, `warm_state`, comment columns, test lists) | fixed |
| What the activity step reads, which a `Vibration` does not hold | fixed by the person's choice: the strengths of the result it was read from |
| The vibration design's other points (21) | fixed |
| The tab line wrapping to two rows below about 1180 px on the JupyterLab page | accepted: a visible change, in § 4.4 |
| The form's `#cell-id=` link rewrite | left as is: JupyterLab's own fragment, working in both programs |
| marimo not pinned | left as is: the form's equality test names the command that makes it again |
| JupyterLab and marimo behind one selector | later: its own release, in the plan |

### Round 2 — 41 findings

| finding | verdict |
|---|---|
| marimo's password on its command line, and its port outside the gate | fixed by the person's choice: marimo held out of Lab; the extension out of the recipe, the env rebuilt |
| The proxy replacing the server's stop handler once marimo started | fixed by the same: no proxy in the env |
| The Lab settings' header list, the env-program lookup made public, the marimo test's wait | fixed by the same (3): removed with marimo |
| The group's members counted short in a note and the diagram | fixed |
| The transport example's `_recorded_folders` read through a function later cells call, dropped by marimo; five vibration names the same way | fixed: plain names; § 2.5's rule; the form run in marimo's kernel; a closure check |
| The examples' folder spelled in five places; a form's path built three times | fixed (2): `projects.shipped_examples_dir`, `example_forms.marimo_form_path` |
| The switch's hover taken by the shell's button rule | fixed: the line's end draws its cells' ground |
| A tone reached by overriding another | fixed: one rule per tone |
| The control's script section between a function and its listener | fixed |
| The test's drift message not typeable | fixed |
| The switch's place on the line untested | fixed |
| A test that the language server's folder lands in Lab's home | not a defect: the row goes out as every `[lab.home]` row does, pinned; the option is Jupyter's |
| `raman_view` refusing a PySCF result while `select` says and does not use the laser | not a defect: a view at a laser, and a setting that does not apply |
| The activity step's strengths handed by the folder road's door alone | fixed: by `SpectraResults.vibration`, both roads |
| `select_freq`'s conversion, rule, words and spelling without owners | fixed |
| The cut's line with no owner | fixed: one function of `spectra.activity` |
| § 9's diagram label, § 5's former-name read spelled out, the record's index row, the keyword rule against its examples, "the chapter" | fixed (5) |
| Signatures without defaults | fixed |
| The template's single-use names without `_` | fixed |
| One name for two kinds (`thermal_at_300_k`, `thermal_mean_1`); comment columns | fixed (2) |
| The plan renaming internal helper names; `modes` and `mode_numbers()` | fixed (2): internal names kept; `mode_numbers()` the one public answer |
| The page's remembered settings renamed, losing a person's laser once | fixed: the page's own names kept |
| The cut said back as `share` beside `relative_threshold` | fixed: renamed with it, older files read under the former name |
| Older-file rows saying "2.118 and earlier" for a release that still writes the old names | fixed: "before the release that renames it" |
| web-api § 5a's note of what 2.118 sends | fixed: dropped |
| The plain-words passage: a resonance test beside a metal; "at any laser"; a citation stretched; two references entered twice; steps loosely worded; α's factor read as the strength's; two comparison tables | fixed (7) |

### Two independent readers in each of two areas — 13 findings

| finding | verdict |
|---|---|
| The sidebar's collapse, docked only, stated as a width in one sheet and an override in the other | fixed: one width rule |
| The dock threshold written in two blocks | fixed: one |
| The line's buttons' border taken off twice | fixed: one rule |
| "Walks of the package's modules leave the examples out" in no document | fixed: § 2.5, the Documents tab's Modules row |
| § 3.2's "its own group"; the diagram's label taking in Lab's terminal; a leftover "— Jupyter's." | fixed (3) |
| The template's motions a person picks given `_` by the rule | fixed: a name meant to be changed to read keeps its plain name |
| A frame set's former step names translated in a module that travels and cannot say a note | fixed: `read_frame_set` translates and says it |
| A PySCF result's strengths said two ways | fixed: one sentence |
| The views not handed the result file's path | fixed |
| The former names `laser_nm` / `share` read in five places | fixed: in § 6.1b alone |
| THz's row in no table | fixed: with the code step, in both |

### The reader of the last fixes — none that breaks the workflow, 5 findings

| finding | verdict |
|---|---|
| § 2.5 naming the references index among the walks that leave the examples out; "an example's code" leaving out what it reads | fixed |
| `_stop_own_group`'s note keeping the phrase the diagram dropped | fixed: the language server |
| The plan still saying "the host's views" | fixed: the strengths § 3.1 states |
| § 2.5's rule naming the template's motions twice | fixed: once, as the rule's example |
| § 6.2 saying no cell reads a motion as shipped | fixed |

**Tally**: 77 findings: 71 fixed, 1 accepted, 2 left as is, 1 later, 2 not a defect. Every page rendered the
same before and after the last fixes (64 states, read in headless Chromium). Tests: the tab line, sidebar and
layout e2e; the notebook through one port e2e (14); the examples e2e (21); shipped examples, seeding, the
Jupyter contract, the env door, recipes, the documents.
