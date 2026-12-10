# Plan consolidation — 2026-12-10

`plans/plan.md` as it stood at 2.104.0, moved here whole on 2026-12-10 *(the user: "consolidate the plan, to-do list,
etc., as your discipline should ask you to do. Properly archive, clean up, and compact such that we have a detailed
yet up-to-date plan and to-do list, so we don't have to deal with historical shit, and correctly archive things as
they should")*. The new plan keeps what is open, said once, in the order it runs; what is history is here.

**Verdicts, section by section:**

- *Where we are* — **compacted**: the table of shipped parts (2.77.10–2.102.0, fifty rows) is history, kept here and
  in [`process/changelog.md`](?doc=process/changelog.md); the new plan says where things stand in a paragraph, with
  2.103.0 and 2.104.0 added.
- *What runs next* § 1 R3d2d — **closed** (2.90.1–2.95.1); its *Left* items **carried** as the new plan's
  *Vibration leftovers*.
- § 2 R3e and § 3 R3f — **closed** (2.95.2–2.98.4); nothing left.
- § 4 R4 — **carried** whole, its items unchanged, in its five releases by area (the user's order, 2026-12-05).
- § 4b — part 1 **closed** (2.102.0), its two open items **carried**; part 3's first release **closed** (2.104.0), its
  rest (the reserved label, the metadata history with the record lost on the way) **carried** first in the new order;
  part 2 (Raman in steps) **carried** after R4, its three open items with it.
- § 4c, § 4e — **carried** whole.
- § 4d (the Cell tab's origin) — already **closed** in 2.103.0 and removed by that release's plan commit.
- § 5 R5 — **carried**.
- *Waiting on the user* — **brought current**: its "Next" line (§ 4b parts 1 and 3 … ) is the new plan's order; the
  cluster's run reports and the plugin's wording **carried**; the machine's GPU driver (2026-12-10) **added**.
- *Rules in force*, *Open beside the finish line*, *The finish line*, *How a release closes*, *After the finish line*
  — **carried**, the 2.101.0 items under *Open beside* kept item by item.

---

# The plan — one file

**Role:** plan — **the only one** *(user, 2026-09-01: "We don't need ten plan
files scattered")*. Every open item lives here, said once; a document that
finds work records the evidence and sends the item here (R3,
[`README.md`](?doc=README.md)). Finished work is archived, every archived file
listed in [`archive/README.md`](?doc=archive/README.md); the plan as it stood
at 2.90.0, with where each open item sat in the code then, is
[`archive/2026-11-28-plan-consolidation.md`](?doc=archive/2026-11-28-plan-consolidation.md).
**Domain:** all · **Last consolidated:** 2026-11-28.

---

## ▶ Where we are *(2026-12-09)*

**2.102.0.** F0–F11 and F7a are closed (2.56.2–2.77.2). F12, *Proven*,
walked its three roads in the browser on real runs and ran the full batch
(6106 fast and 805 e2e tests, none failed, at 2.77.2); its two review rounds
([`archive/audits/2026-11-18-f12-review/`](?doc=archive/audits/2026-11-18-f12-review/TRIAGE-round1.md))
sorted every finding into the releases below. **The finish plan** *(the
user, 2026-11-19: "a consolidated plan to get things finished, not to drag
things along")*: five releases, R1–R5, each with its review rounds. R1 and R2
are done; R3, one home per fact on the server side, grew from one release
into parts as reviews and the user's decisions added work, forty-four of them (R4 adding five more so far)
shipped — R3 is done; R4 is under way:

| version | part | what it did | record |
|---|---|---|---|
| 2.77.10–2.77.12 | fix 6 (2.77.11) and the user's two asks | Plotly's toolbar back on every chart; MolView keeps what you picked; a mode's animation in view beside the spectrum | `fix6-review.md`, changelog |
| 2.77.13–2.77.15 | R1 | the viewers: the animation's export, the spectrum's picked mode, the spectra page keeps your view | `fix7a`–`fix7c-review.md` |
| 2.77.16 | R2 | your own lines in the run script run where you put them; the machine says what it does | `fix8-review.md` |
| 2.77.17 | R3a | one owner for each rule of the jobs and the run files | `fix9-review.md` |
| 2.77.18 | R3b | one owner for each rule of the run script, the envs and the server process | `fix10-review.md` |
| 2.77.19 | R3b2 | every bundle beside a job gathered from its members' own word | `fix11-review.md` |
| 2.77.20 | R3b3a | one record per bundle beside a job | `fix12-review.md` |
| 2.77.21 | R3b3b | a run keeps its files (a run of points' container holds its points' prepared files) | `fix13-review.md` |
| 2.77.22 | R3c1 | what runs in an environment is its own ([`ops/installation.md`](?doc=ops/installation.md) M6) | `fix14-review.md` |
| 2.77.23 | R3c2 | every printed command is one you can type, from any folder (the host env's path file, [`ops/deployment.md`](?doc=ops/deployment.md) § 0) | `fix15-review.md` |
| 2.77.24 | R3c3 | templates and engines, each fact in one home; every env command by the checkout's full path, in molbuilder's checkout in a file for another machine and in every run script | `fix16-review.md` |
| 2.77.25 | R3d1a | transport, each fact in one home; every data file names its engine in the engine table's words, a voltage said one way | `fix17-review.md` |
| 2.77.26 | R3d1b | the spectra, each fact in one home; the spectra page names its engine in the engine table's words | `fix18-review.md` |
| 2.78.0 | R3d2a | the vibration framework's module `vibration`, a mode's states and their frames, and the script door `postprocess.vibration` | `fix19-review.md` |
| 2.79.0 | R3d2b1 | a vibration's record states each mode's mechanics: each atom's share of the motion, the largest zero-point move, Gaussian's reduced mass and force constant, the spread and mean quanta at the modes' temperatures (schema 15, data file @11) | `fix20-review.md` |
| 2.80.0 | R3d2b2a | the molecule's motion in `vibration`: every state's own frames, draws and re-weighting; modes set apart and drive groups; snapshots, their error and pooling | `fix21-review.md` |
| 2.81.0 | R3d2b2b1 | transport reads each frame's weight alone and carries every other row as written (data file @14, record @19); a frame set's words and provenance the motion toolkit's, on every page that shows one, the Results tab's frame-set card new; `reaveraged` for any state | `fix22-review.md` |
| 2.81.1 | R3d2b2b2a | a structure's row says its unit once — a name that carries it leaves `unit` blank, any other number states one; held where a row is made (a script's doors, the Metadata page's Apply, which asks the server), every record already written read and carried as written; the units table one row per unit in `units.py` | `fix23-review.md` |
| 2.82.0 | R3d2b2b2b1 | the motion toolkit's Python door: a vibration read from its run's folder; its frame sets written by one writer — a mode's own in any state, snapshots, a person's own — and read back as written; the outermost move for any state | `fix24-review.md` |
| 2.83.0 | R3d2b2b2b2 | a mode's frame set in any state from the command line and the spectrum tab, the state asked every time and what it means said before the set is written; many quanta warned of, beyond 1 eV in a mode | `fix25-review.md` |
| 2.84.0 | R3d2b2b4a | a mode's state built in steps — the generic tools and their manual (each call's equation, pseudocode and a run example), the modes that move chosen in steps; the steady drive, joining snapshot sets and drive groups removed | `fix26-review.md` |
| 2.85.0 | R3d2b2b4b | one layer: every mode's state a chain or a distribution bound to the mode, a set read back by binding again, every old state type and keyword form removed; transport showing a cited frame set as the set stores it, interpreting none of it | `fix27-review.md` |
| 2.85.1 | R3d2b2b4b, the clean-up | the baseline review of 2.85.0: transport's assumptions split by owner, the science chapter naming each step's call, the oscillator's mechanics in one home, a chain built by hand checked, a set read back said where its state does not bind; what `level(n)` and `.add_quantum()` are, said plainly | `fix28-review.md` |
| 2.86.0 | R3d2b2b4b, the weights | every frame's weight required and their sum 1, refused by name otherwise wherever frames are averaged or cited; the weights assigned (`with_weights`, `equal_weights`); every analysis on the weights a set stores; a finished calculation's frames averaged at a person's own weights (`postprocess.averaged_at`) | `fix29-review.md` |
| 2.87.0 | R3d2b2b4b, the older files | every reader at its current version, an older file refused by name with its way on (vibration results before 2026-11-23, structure pairs and the calculations holding them before 2026-11-04); a file that does not read one refusal, said at the command line's and the web server's edge, each family of files with its own way on | `fix30-review.md` |
| 2.88.0 | R3d2b2c | the example notebook on a carried PySCF methanol vibration — every number computed, every check against the science, one photon on the C–O stretch, the soft torsion left out of every motion; molbuilder's examples in the projects tree's `notebooks/examples/` by every installation and `molbuilder examples`; a frame set read back carrying its rows; a result recording no machine's name | `fix31-review.md` |
| 2.89.0 | R3d2c | PySCF's orbital probe at the Gauss–Hermite nodes of each mode's thermal state — three by default, five or seven — its record what the weights alone give, its slope, coupling, Huang–Rhys factor, harmonicity and noise views, a marked level's shift blank; schema 16, a schema-15 result with no probe read; the PySCF decks' change said | `fix32-review.md` |
| 2.90.0 | the bond check | a mode's frames and the probe's nodes read against the molecule's bonds — each bond's change split into its first-order part and the straight-line stretch, read against that bond's own zero-point width, one sentence where it exceeds it, said, never refused; the bond rule, covalent radii × 1.2, by the nearest image | `fix33-review.md` |
| 2.90.1 | R3d2d1 | the imaginary flag and the projection of a derivative onto a mode each one rule in `vibration`; the vibration's data files on the shared writers, read back by their writers' tables — every data file the same data | `fix34-review.md` |
| 2.91.0 | R3d2d2 | isotopes: the force constants stored (schema 17, `@13`) and checked on read; `v.with_masses({atom: amu})` gives the modes and every per-mode mechanical number at other masses, no strengths or thermochemistry there; older results read, isotopes refused for them — the whole review program run again | `fix35-review.md` |
| 2.92.0 | R3d2d3 | SIESTA's Raman step a choice — the force-constant displacement or a fraction of each mode's zero-point width — stated in the result; one activity rule for both channels and engines (a ten-thousandth of the strongest real mode's, in a channel that holds a band; the widest gap reported), its verdict and cut in the Raman view and on the page; PySCF's polarizability and its Raman held to an outside check; every e2e task through the framework (schema 18, `@14`, optical `@6`, Raman view `@5`) | `fix36-review.md` |
| 2.93.0 | R3d2d4 | the activity share the person's to judge when reading results — a box on the Results tab, the scripts' and the export's `activity_share`, the stored classes kept at the default; each IR and Raman number beside its own channel's mark, PySCF and SIESTA alike; true three figures; the Raman view file `@6` | `fix37-review.md` |
| 2.94.0 | R3d2d5 | the vibration module explained by its notebook on two carried runs (a PySCF methanol, a SIESTA CO₂ at 500 Ry) — every API, design and consideration, every check an assert; the eight vibration chapters plain and current, every example run, diagrams drawn and checked, plans moved out; a script's export (`postprocess.export`), one composition for the command, a script and the Results tab, of the run the path names; `zero_point_amplitudes=` | `fix38-review.md` |
| 2.94.1 | R3d2d6 | one assembly of a vibration's modes for both engines (`results.result_modes`) and the free atoms one rule (`atom_permutation.free_atoms`); no number a person reads changed; a PySCF vibration launched before it refused when prepared again | `fix39-review.md` |
| 2.94.2 | R3d2d's close, the baseline review | the vibration area read whole by the full program (two rounds of 17 new readers, the full-text pair, a discipline reader, readers of the fixes): a PySCF vibration on the GPU with atoms held finishes, one holding every atom refused at prep; every door reading a folder says which run it read, a refusal after it too; the spectrum page decides nothing the server owns, a refused remembered value alone put back; one rule of a number (`units`); the shipped example runs made by this release; a PySCF vibration launched before it refused when prepared again | `fix40-review.md` |
| 2.94.3 | fix 41, the user's ask | each vibrational mode stated in one direction by one rule (the first Cartesian component, in the person's atom order, within 1 % of the largest is positive, [`engines/vibration.md`](?doc=engines/vibration.md) § 4.5), so a run made again states every signed number along a mode the same way; within one calculation, not across masses or methods; the shipped example runs, the notebook and the chapters made true to it | `fix41-review.md` |
| 2.95.0 | fix 42, the user's ask | the modes of one frequency marked, read from the structure's symmetry (each atom on one of its species and mass, held on held, within 0.01 Å; two modes one set where an operation mixes them by more than 0.2, [`engines/vibration.md`](?doc=engines/vibration.md) § 4.5), a table of their own checked on read; a set turned (`with_set_turned`) and two calculations' modes aligned (`aligned_to`) through one statement of every mode (`mode_coefficients`); each set's total; PySCF's dα/dQ per mode stored; the sweep matching sets by the alignment, their members rank for rank; each vibration file read at its writer's version alone (schema 19, `@15`, optical `@6`) | `fix42-review.md` |
| 2.95.1 | fix 43, the vibration area's last leftovers | one way a refusal quotes a value (`units.given_words`: a numpy number as the plain number it holds, an array as its list, cut as numpy prints one); a sweep's folder refused in words true before any stage has run; no old versions in the frame-set reader's words, its reading of a set that records no state kept — today a person's frames in the rule's rows | `fix43-review.md` |
| 2.95.2 | R3e1 | the charge rules on the one bond rule (the user: "One rule: radii × 1.2"), a large molecule's bonds by a neighbour search; a phosphate oxygen a metal touches counting none, said where it lowers the count; a metal's bonds sharing one bond's worth in the dipole estimate (the user: "Share one bond's worth"), each element by its own Pauling value; the axis kinds named, the vacuum floors in `cell`, the builders' rows by `runpoints.part`, the composition record in the versions' words | `fix44-review.md` |
| 2.95.3 | R3e2a | the charge's advisories one simple note (the user: "a simple note … a reported number reminder is fine") — the atoms a blank charge does not count named, an alkali or alkaline-earth metal among them ("Warn, don't count"), the charge the run takes reported; the P–O3′ link's two questions ("Two questions, two words"); the phosphorylated residues at −2 at pH 7.4; a phosphate group's charges said as one group | `fix45-review.md` |
| 2.96.0 | R3e2b | Minimize, an AMBER build relaxed by its own force field when asked (the user: "why not offer the option?"), each backend declaring it; tryptophan's and histidine's rings their canonical hydrogens; two residues bonded only by their backbone, a contact's displaced hydrogens given back | `fix46-review.md` |
| 2.97.0 | R3e2c | every check advisory (the user: "make sure that the current validation, check-in, etc., they're all advisory"): a mirrored cell, a cell shorter than the molecule, atoms outside the box, a charge on a transport calculation, a PySCF vibration's symmetry with its relaxation on — said, never refused; a title on one line and safe in a PySCF script; elements from ASE's table; the Cell page's fields read once; a notice the finding's own wire object | `fix47-review.md` |
| 2.98.0 | R3e2d | a peptide's clash said, and Minimize offered; one check for an atom index | `fix48-review.md` |
| 2.98.1 | fix 49, the user's ask | the Molbuilder tab's checkboxes line up | `fix49-review.md` |
| 2.98.2 | R3e3 | the parsers, one home each | `fix50-review.md` |
| 2.98.3 | fix 51, the user's ask | the Cell page's Add; the whole structure's reach along an axis said for reference | `fix51-review.md` |
| 2.98.4 | R3f | the web server one door each; Task setup's Preview and Prep with the code on disk, one prep of a calculation at a time, the wait counted on the cover; the This machine tab lists every report the server keeps, each naming its sender | `fix52-review.md` |
| 2.99.0 | fix 53, the user's ask | an admin cleans up the run reports older than a number of days on the This machine tab — a first click that only counts, any other click or typing cancelling it | `fix53-review.md` |
| 2.99.1 | R4, the side rail | the panel beside the page on Task setup and the Transport tab fits the window — its room measured by a small script on those two pages | `fix54-review.md` |
| 2.99.2 | R4, R3f's leftovers | the text save's dead options gone, the Slab panel's lattice references from the server, the command line's orient defaults from the operation, one plain folder message, long commands wrap in a rail; the Slab panel's empty box says so | `fix55-review.md` |
| 2.99.3 | R4, the describe pages part 1 | the describe pages say the server's words — switches on / off, file sizes, a node's memory, the Cell and Slab choices, *Selected*, the notebook's packages; a Cell refusal goes once an Apply lands | `fix56-review.md` |
| 2.99.4 | the user's request | the optical spectrum cutoff explained — `science/vibrational-optical-response.md` § 3.1a, two figures, the setting's help; a web page cited by its address | `2026-12-06-optical-cutoff-review.md` |
| 2.100.0 | the user's request | a SIESTA vibration's Raman points run in the order a person's `raman-order` weights set, read after every point — `engines/vibration.md` § 5.12, item 4 | `2026-12-06-raman-order-review.md` |
| 2.100.1 | R4, the describe pages part 2, release 1 | what the server owns, asked of it: short ids, Slab defaults, the preview's window and binary flag, the store's window, the channels file's mode (the doctor's sentence) and recipe, Task setup's file names, citations, suffixes, the name rule in words | `fix57-review.md` |
| 2.100.2 | R4, the describe pages part 2, release 2 | the pages' small shared parts one copy each — the loader of a vendored file, the element builder that takes attributes, `CSS.escape`, the colour fallbacks; the Molbuilder page's, Save panel's and save bar's tests on the real page | `fix58-review.md` |
| 2.101.0 | a kind's own setup, the user's request | a SIESTA vibration set up by its optical cutoff in eV, its own tiers and starting columns; Task setup judging the records as edited (*Before Prep*); `launch` and `status` reading a prepared stage from prep's records alone; older templates and plans refused by their version; Save writing what is described after a stage has run and saying what it means, prep never preparing a stage that has run as another calculation | `fix59-review.md`, `fix59-template3-review.md`, `fix59-prepared-review.md` |
| 2.101.1 | the holistic reading's R-10 | the shipped CO₂ and methanol examples made again on `template@3`, the CO₂'s optical spectrum to 20 eV; the documents' numbers read from them made again | changelog |
| 2.102.0 | § 4b part 1, the user's request | how a stage continues and takes over, said one way from one record per fact: a run of points launched again says what its walk takes over (and its relaxation, where it left files to continue from); the *Continues from* column; a finish alone runs the finish, no point; the steps file's `started_from` (`run-steps@2`), the transport file's `taken_from` (`transport-data@15`) | `2026-12-09-continuation-holistic-review.md` |

Records: `archive/audits/2026-11-18-f12-review/fix<N>-review.md`. Since
2.77.23 the host env holds `molbuilder-source.pth` on the development machine
(bootstrap run once, the user's yes, 2026-11-22); doctor: every env OK.

---

## ▶ What runs next — to the finish line, in order

Each release: its owning chapters first, the code, a test seen failing on the
last release, the review rounds, the fixes, one e2e run (§ *How a release
closes*). Sources: the findings files in
[`archive/audits/2026-11-18-f12-review/`](?doc=archive/audits/2026-11-18-f12-review/TRIAGE-round1.md)
(`r2-<n>-*.md`), named per item as `<file> <row>`; where each open item sits
in the code at 2.90.0 — the findings' line numbers have drifted — is the sweep
in [`archive/2026-11-28-plan-consolidation.md`](?doc=archive/2026-11-28-plan-consolidation.md),
read again in the code before the item is worked.

### 1. R3d2d — the vibration framework's last part

The vibration framework — designed 2026-11-22
([`engines/vibration.md`](?doc=engines/vibration.md) § 6.11, science
[`vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b), re-cut
2026-11-23 *(the user: "vibration calculation is the foundation that exposes
the fundamental data of all modes")*: the calculation and its record the
foundation, the motion toolkit
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)) making
frames from the modes, transport reading frames and weights alone — shipped
in 2.78.0–2.92.0 (the table above; R3d2d's first part, its rules each in one
home and its data files on the shared writers, in 2.90.1; its second,
isotopes, in 2.91.0; its third, SIESTA's Raman step, the one activity rule and
PySCF's outside check, in 2.92.0; its fourth, the activity share and each
channel's mark, in 2.93.0; its fifth, the notebook in step with the module and its documents
plain and current, in 2.94.0; its sixth, one assembly of the modes for both engines, in 2.94.1; its close, the baseline review of the whole area by the full
program, in 2.94.2 — from then on every release touching the vibration module updates the notebook in that release). **R3d2d is
closed.** Left, each read again in the code before it is worked (`fix40-review.md`, *Later*):

- **Not verified on a run**: SIESTA's ε₂ summed over spin channels (no spin-polarised run carried); a GPU-held against a
  CPU-held PySCF vibration's frequencies at one geometry (by construction the same CPU Hessian).
- **Named, the person's to change**: the snapshot line's wording; the `largest_move` / `largest_move_ang` name stem;
  `vibration_frames.SeveralResultsRefused`, which a sweep's folder raises before any stage holds a result
  (`fix43-review.md`, round 2).
- **The set check on a large crystal** (`fix42-review.md`, the final readers): reading a result runs the symmetry rule
  again, 2 to 23 ms on a molecule but 2.6 s on a gold(111) slab with 72 free atoms and 4.3 s on a 64-atom silicon cell
  with every atom free, each of the lattice's operations fitted on its own; a finder that finds the point operations
  once and adds the lattice's translations would make it a fraction of that.
- **Small refusals, each read again before it is worked** (`fix43-review.md`, *later*): a hand-built vibration's
  bond indices read by `int()` (`True` taken as atom 1); the export's ask comparing an array to `""` and taking a flag
  by `==` (1.0 sets it); three readings of "the weights given" (`sampling`, `frame_average`, `write_frame_set`);
  `Chain.on`'s conflict said by `:g`; numpy values passing a start's one-form check; an unhashable family or step name
  raising `TypeError`; `finite_number` reading a masked value as its data and a timedelta taken as a count;
  `classical_spread_amu12_ang` and `thermal_spread_amu12_ang` refusing in another door's words.

### 2. R3e — the checks, structure and builders, parse: three releases, in this order

Done. R3e1 shipped as 2.95.2 (`fix44-review.md`), R3e2a as 2.95.3 (`fix45-review.md`), R3e2b as 2.96.0 (`fix46-review.md`), R3e2c as 2.97.0 (`fix47-review.md`), R3e2d as 2.98.0 (`fix48-review.md`) and its checkboxes as 2.98.1 (`fix49-review.md`), R3e3 as 2.98.2 (`fix50-review.md`); the Cell page's Add as 2.98.3 (`fix51-review.md`).

### 3. R3f — the web server

Done. R3f shipped as 2.98.4 (`fix52-review.md`); its side rail item moved to R4, with the pages.

### 4. R4 — one home per fact, the pages and the tests

- **The element builders left** (`fix58-review.md` P-3/N-4, R2-2): the Transport tab's two attribute builders
  (`lib/transport/core.js` `_el`, `lib/transport/fit.js` `el`, r2-11 F11; each `setAttribute` alone, so `hidden: ""`
  must become `hidden: true` when they take `dom.node`), the frame-set card's `_el` (`lib/frameset/card.js`, taking its
  document) and the Spectrum page's `node` (`lib/spectra/core.js`), copies of `dom.el` — with the Transport and Results
  pages' release.
- **The stylesheets' token fallbacks** (`fix58-review.md` R2-5, R3-2; F26's rule, `lib/plot-theme.js`: "a token that is
  not there is said, never covered by a second copy of its value"): 86 `var(--token, <value>)` in six sheets, every token
  defined in `lib/tokens.css` — `projects/projects-sidebar.css`, `inspectors/markdown.css` (29), `system-load-monitor.css`,
  `form-schema.css`, `page-shell.css`, `form-components.css`; ten more are a component's own per-instance names with
  their defaults, kept (`--rail-room`, `--workflow-group-accent`, `--card-weight`/`--card-basis`/`--card-min`,
  `--spinner-size`; `ui-contract.md` § 2: "a name a component sets on its own element is not a token"); MolView's sealed
  sheet (`molview/molview.css`, 47) its own. **To settle with the person first**: `ui-contract.md` § 2's embed-safety
  paragraph asks for `var(--token, #fallback)` in "a component that can be dropped into a foreign host (the 3D embed,
  an inspector)" — the markdown inspector's 29 follow it; F26's rule and that paragraph are to be made one.
- **For the Results pages' release** (`fix56-review.md` P-4, P-5): the Run panel's switches say *yes* / *no*
  (`lib/results/run-panel.js`), not the server's *on* / *off*; the source viewer words sizes its own way
  (`lib/inspectors/source.js`, *256 KB of 18620 KB*), not `units.size_words`.
- **The DNA clash-relief test near its limit**: `test_structure_smiles_js.py::test_what_a_panel_asks_the_server[DNA with its clash relief recorded]`
  timed out at 20 s under the full suite's load at 2.98.4 and passed alone.
- **Carried from R3c** (`fix16-review.md`): the path tool's
  (`tools/classify_path_finders.py`) stale `launch` row — `runfiles.LAUNCH_DIR`
  exists — and its `--check` failure on `jobset/submit.py`'s `rglob`.
- **Carried from R3d1b** (`fix18-review.md` round 2 #5, #6, the full-text
  readers' D7/B2): the spectra page compares the route words as literals in
  its run summary; a point's words typed by the
  pages (`lib/state-chip.js`, `lib/trajectory/core.js`, the transport
  inspector's report head) and by the walk script's log lines
  (`jobset/submit._walk_script`); the transport inspector's *not ended*
  (`inspectors/transport.js` ≈204) beside `runpoints.NOT_ENDED`.
- **Round 2's items for the pages, MolView, the viewers and the test harness**,
  open at 2.90.0: `r2-10` 29 of 33 (F1, F23, T2, T4 done in 2.77.4); `r2-11`
  all 30 (F10's crash fixed in 2.77.9, its three mount copies left); `r2-12`
  all 27 (A8 is the user's question below); `r2-13` 28 of 29 (F10 done in
  2.77.14; F6, F9, F14 in part); `r2-14` 22 of 24 (#2 done in 2.77.7, #15 in
  2.77.24; #3 now retiring `tests/_deck.py` and `tests/test_deck_helpers.py`).
  The Results tab's file-menu pick copied in seven test files, its door
  `support.sidebar.result_picked`.
- **Every T row the verdicts send here**: `r2-1` T2–T7; `r2-2` T1–T3, T7;
  `r2-3` F12, F13 (isolation one door since 2.77.24, the bundling still per
  test); `r2-4` T1's helper half, T2–T7 and P19's `_emit` tests; `r2-5` T1 (in
  part), T2, T3, T5–T7; `r2-6` T1–T11 with the `gf_files.estimate_from` test;
  `r2-7` T1, T2; `r2-8` T-2…T-9 and `TestJsonSafe`; `r2-9` T1–T4 (T1 now 104
  `create_app(` calls in 62 files).
- **The status door's unreadable copy note** *(the user, 2026-11-28: "Move it
  to R4, with the pages")*: a `.copied-from` that does not read is said as
  where the run was copied from (`jobset/runstatus.py::_copied`, the points'
  `continuation.point_rows`) — on `jobset status`, the Results ladder and
  Task setup; *copied from* left blank and the words in a field of their own
  beside the row's state, as the transport record says `unreadable`
  (`engines/transport.md` § 2a.12), the three pages showing it.
- The warning that renaming a file to a name starting with a dot leaves the
  sidebar; the scratch-env maker written twice in the tests
  (`test_envs_install.py`'s `scratch_host_env`, the M6 file's
  `real_manager`/`_made_env`) made one suite door (`fix15-review.md`).
- **The user's question**: the selection route onto the structure envelope,
  with MolView's atom filter — one question (`r2-9` #4, `r2-12` A8).
- **The readers' proposed deletions**, each shown to the user before it goes:
  `test_blueprint_label_adoption.py`, `capture_on_fail`, MolView's
  `KIND`/`atomChannels`/`channelKinds`, the spectra page's five lifecycle
  aliases.
- **The trajectory page's `_wireBackcompatAliases`**: the name says *back-compat* where the aliases are on purpose, as the
  spectra page's was renamed `_wireFlatNamesToBuckets` in 2.94.2 (`fix40-review.md`).
- **F9's last items**: three page stand-ins without a named need — the
  checkpoint Cancel's signal, the Task setup save bar's refusal, the export
  door's answers (the first two in `test_checkpoint_sensor_js.py`,
  `test_task_setup_save_bar_js.py`; the third found at the release; the save
  door's page went with T1 in 2.100.2) — and the installer's repair audit.

### 4b. Continuations made visible — Raman in steps, the relaxed structure at the vibration, a structure's history — the user's requests (2026-12-06, 2026-12-09); part 1 shipped as 2.102.0, part 3's first release as 2.104.0; part 3's rest next, part 2 after R4

*(the person, 2026-12-09: "accept all eight, fix the text defects, also consolidate this with the meta data/vibration
related work, including how UI present this "continued calculation/refined stage" overall. the consistency between the
continuation etc should be visible and clarified otherwise")* — one program, because each part is work carried over
from earlier work: a stage taking a run's calls over, a structure carrying its relaxation's record, a launch taking
finished points. Its contract comes first, for the person's yes before any code; then the builds, each showing its
continuation the one way the contract says.

**1. One idea of a continuation, shown one way — shipped as 2.102.0** (2026-12-10): the contract
(`execution/job-system.md` § 5.4, *How a continuation is said*) and the holistic review's six fixes, G1–G6, built
through six review rounds — the record [`archive/audits/2026-12-09-continuation-holistic-review.md`](?doc=archive/audits/2026-12-09-continuation-holistic-review.md).
Open from it:

- **Later** (round 2, one-home-3 #11, the person's "fix one, plan one"): the transport report's *shares N of M
  energies with … — computes K here* is composed by the page (`inspectors/transport.js`, from the record's `shared`
  counts) beside the reuse's own words in the server; the record carries the sentence, the page shows it. Waits: a
  page and record change, no fault today.
- **Task setup § 7.2's *Restart files carried between runs*** (`web/task-setup.md` § 7.2, `task-setup/viewer.js`):
  its heading in the four words' terms — the words the person's to give.

**2. Raman in steps — `engines/vibration.md` § 5.12** (its item 4 shipped as 2.100.0; built after R4, the person's choice 2026-12-09): the rest built by § 5.12's
developer table, `status` naming the next point and its weight with it. Open beside it:

- **The junction's check of the ladder** (no new run; the person's leave given 2026-12-06): the AuBDTAu vibration's
  (`spectrum/siesta-vib-updated`, 3 Ry, 16 ranks, 8.1 h a point) finished modes' ±δQ spectra cut at 5–30 eV against
  3 Ry. Mode 26 (243 cm⁻¹), the first: its Raman strength 0.45 % off at 5 eV, 0.10 % at 10 eV, 0.02 % at 20 eV at
  633 nm (0.30, 0.07, 0.01 % at 785 nm); a cutoff swept ±0.5 eV spreads the change up to 1 % at 5 eV. To read again as
  more modes finish (the script: the session's scratch `order/cutcheck.py`, to be put where it is kept) — it checks the
  steps' cutoffs.
- **CO₂'s active stretch at 10 Ry against 3 Ry** (`2026-12-06-optical-cutoff-review.md` R-2): the chapter's small-cell
  row "CO₂, ∂α/∂Q, 1250 cm⁻¹" is likely the inactive antisymmetric stretch; measure the symmetric stretch's Raman change
  at 10 Ry against 3 Ry through one jobset run of the carried calculation at 10 Ry, its spectra cut at 3 Ry (§ 3.1a;
  the carried run itself is at 20 eV since 2.101.1), the person's yes first, and state it in
  `science/vibrational-optical-response.md` § 3.1a's table.
- **The Raman step's default: half of each mode's zero-point amplitude** *(the person, 2026-12-07: "Change it"; the
  share ½ theirs since 2026-11-29; "i believe we have fully measured this a long time ago" — § 3.2b's 500 Ry CO₂ under
  both rules, the symmetric stretch 45.385 and 45.323 Å⁴/amu, measured again at 20 eV, 2026-12-09)* — its own release after 2.101.0: the catalogue's `raman_step`
  default `zero_point_fraction`, f ½ as now, an imaginary mode keeping the force-constant displacement; the contract
  (`engines/vibration.md` § 5.11 part 9), § 3.2b's *The default is* paragraph and its reason (every mode pushed the
  same share of its own zero-point motion, where the force-constant displacement pushes methanol's torsion a ninth of
  its and CO₂'s stretches a whole one; the gold junction's ring mode 0.0253 Å at ½ against 0.0212 today, 2026-11-29),
  the tests that pin the default, the shipped CO₂ and methanol runs made on it; Figure 3-1's one typed number
  (`scripts/science_figures.py`'s `_CO2_STRETCH_AT_HALF_QZP_A4_AMU`, the half-zero-point strength): once the carried
  CO₂ is made at that step its band is the half step's own, 45.3231 typed against 45.323102… run, and
  `fig_vor_step_errors` draws ℓ ≈ 45 Å with no error — the typed number becomes the force-constant step's, measured
  beside it, and the function takes the carried band as the half step's, rel = (typed − band)/band; and the leftover's
  line and its crossing placed at that mode's own half-step push (`co2[RAMAN_STEPS[1]][k]`), not δ, Figure 3-1's
  caption (0.0212 and 0.0040 Å) with them (the 2.101.1 readers).

**3. The relaxed structure at the vibration, the reserved label, a structure's history** — the person's
requests of 2026-12-09:

- **Shipped as 2.104.0** (2026-12-10, the person's order "smallest first"): the ticked box with no record a warning;
  a different level of theory said with what it does and the chapter's numbers; each relaxation and level-of-theory
  record naming its run and saying itself in words, shown by MolView's Metadata page and the spectrum viewer; a
  frame set's record its relaxation call's. Next, in that order: the reserved label, then the metadata history (with
  the record lost on the way, below).

*(the person, 2026-12-09: "when a structure is brought to the vibrational calculation and the "already optimized" is
checked, we should detect the condition of the optimization from the meta data, and if no such meta data is detected,
there should be a warning, and if the meta data is present, then we should compare the k-grid and energyshift settings
and put a note there to remind the user, the impact as you explained here should be explained in more details (or
refer to a document right on this topic with all the details and numbers")* — what is left of it:

- **The record lost on the way.** The person's AuBDTAu: the relaxed pair `AuBDTAu_fine_optimized` carries the record
  (3×3×1 k-points, `PAO.EnergyShift` 0.005 Ry), and so does its labelled copy of 2026-10-04 (`…_vibonly`, more atoms
  held: the label edit kept it, as `model/structure.md` § 2.2a requires). The pair sent,
  `…_vibonly_updated` (2026-12-05, schema 17, the same coordinates), carries none, so the check fell to the no-record
  line and named no setting: the October pairs are schema 10, which 2.87.0 refuses, and a pair made again from the
  `.xyz` has no record to carry. To read (the person, 2026-12-09: "we should investigate the contract/rule when meta
  data, especially when it is a carried over meta data that indicates history of the structure, should be
  reserved/cleared. and the user should be notified"): what the older-pair refusal's way on says of the record and how
  to get it back; what the Molbuilder's edit mode tells a person when a record is marked outdated, or when a structure
  is saved without one.
- **A reserved label for the vibration's extra held atoms — the person's decision** (2026-12-09: "this allows me to
  create the structure from the start before relaxation without having to edit again after optimization … and then in
  the transport i would need to remember to cite the correct structure where this edit was not done because the
  frozen atoms would be different. if we have vibration to honor both frozen_atoms and a special label for any
  additional constrain of fixed atoms, all the information is reserved throughout the process, we only need to make
  sure during sorting/recovery of atom index during calculation is always correct in handling the labels associated
  with each atoms such that no errors/mixing of label happens through that process"). One structure from the start
  serves the relaxation, the vibration and the transport:
  - the label `frozen_for_spectrum` (the person's name) reserved in the one label store
    (`model/structure-annotations.md`), read by the vibration alone, on both engines: it holds `frozen_atoms` and
    `frozen_for_spectrum` together; the relaxation and the transport read `frozen_atoms` alone, as now;
  - the held set taken as that union wherever the vibration holds atoms — SIESTA's held-first deck order and its
    `FC.First … FC.Last` range, `Geometry.Constraints`, PySCF's Hessian over the free atoms, the free-atom rule
    (`atom_permutation.free_atoms`), the run's record of what it held, the record check of § 2.3a (holding more
    than the relaxation held stays an info line);
  - the labels carried atom by atom through every sort and its restore (`model/structure.md` § 2.2a,
    `Structure.restored()`): a test on a junction whose extra held atoms are not the first ones, every label read back
    on the same atoms after the run;
  - § 2.3 and § 2.3a rewritten: the common road is one structure, labelled once.
- **A historical record of metadata an edit wipes or updates — the person's request, fundamental design** (2026-12-09:
  "we consider reserve a "historical record" when meta data is wiped or updated. we can save some snapshot/record of
  old group of meta data when they are deleted/updated and only remove that when user confirms or only let user handle
  it by hand? they will not enter the fingerprint calculation of the meta data/structure so reserving them should not
  impact the logic of how the files would be used? make sure this is all handled through the unified module/api. this
  part is touch the fundamental design again so i want absolute discipline in how this is designed/implemented and
  should have vigorous review/validation"):
  - **what it is**: when an edit removes or replaces a group of a structure's metadata (a relaxation or calculation
    record, a label, a channel, a box field), the old group is kept as a dated snapshot in the structure's history,
    beside what replaced it; it leaves only when the person confirms, or by their own hand;
  - **what it never does**: enter a fingerprint (`Structure.geometry_fingerprint()`, the sidecar's `structure_hash` —
    read first which fields each covers), a deck, a calculation's reading of the structure, or a check's verdict —
    history informs the person, it decides nothing;
  - **one door**: every edit's metadata change goes through one owner of the structure's metadata (`structure.py`'s
    metadata fields, the codec, MolView's Metadata page and the command line on the same call) — no road that writes
    a structure keeps or drops history on its own;
  - **the contract first, for the person's yes before any code**: `model/structure.md` (§ 2.2a's "an edit is meant to
    OUTDATE the record … a record that is gone cannot carry a mark", which this extends), the sidecar's schema
    (`structure-molstruct.md`), `web/molview.md` § 8.4a — settling there: which changes make a snapshot; how each road
    that copies a structure (`replace`, `copy`, `frame_at`, `concat`, a run's read-back, an export) carries the
    history; how the person sees it, restores from it and clears it; how the person is told when an edit outdates or
    removes a record;
  - **the review**: the full program of *How a release closes* — round 1, round 2 by new readers, the full-text pair,
    a discipline reader, a reader of the last fixes; tests of the outcome on the person's own roads (the AuBDTAu
    labels added, a cell edited, a pair made again), each seen failing on the release before.
### 4c. The jobs verbs named where a person looks — the user's request (2026-12-06), its own small release

*(the person, 2026-12-06: "i think we should provide message in the returned jobset status or launch so that the user
knows the jobs verbe for the other operation. i don't think we need another add to jobset which would be duplicated
work")* — no `jobset stop`: stopping stays `molbuilder jobs stop <id>` alone (`execution/job-system.md` § 6.0a). What
is missing is the pointer from the calculation's own verbs:

- `jobset status`: beside a stage whose job is still going, that job's id and the two lines that act on it —
  `molbuilder jobs status` and `molbuilder jobs stop <id>` (today it names `jobs status` only when a run's end cannot be
  read);
- `jobset launch`: every job it leaves going names the same two lines — a run here in the background says *to stop it:
  `jobs stop <id>`* already (`submit.py`); a queue job's line and a walk's to be checked and made the same;
- the contract first: `execution/job-system.md` § 5.3 (the printed commands) and § 6.0a; the lines composed by
  `identity.jobs_as_typed`, the one spelling.
- *(the user, 2026-12-09: later, after 2.102.0; the round-5 reader's note f)* a run of points with a call that
  continues (a SIESTA vibration's relaxation) whose job ended before it left any file to continue from — failed at
  start, cancelled in the queue: `jobset status` prints the plain launch, and launch refuses it naming `--cold`
  (R-L17). The step prints the `--cold` launch where the run would take nothing from its last run, asked by the walk's
  own test.

### 4e. The installer, learning back from femkit — the user's choice (2026-12-10), its own release after § 4b part 3

*(the user, 2026-12-10: "we are working on a new software called femkit … it learns from molbuilder's script bootstrap
design etc. but it has its own improvements. see if we can learn a bit from that"; then, choosing: the four below and
"a local command such as molbuilder to invoke the python -m xxx and take care of the conda env (or other package
manager as installation figured out)")* — read side by side with femkit's `scripts/install-env.sh`,
`docs/contracts/envs.md`, its manual's install chapter and ADRs 0005, 0006, 0026, 0028, 0030. The contract first
(`ops/installation.md`, `ops/deployment.md`, `ops/env-framework.md`), for the person's yes before any code.

- **A plain re-run of `envs bootstrap` brings existing envs up to date.** Today it skips every env that exists
  (`--skip-existing` on by default, `envs/_cli.py` ~1712, ~1818), as its usage text (`scripts/install-env.sh` ~356)
  and `deployment.md` § 0 now say: a package a release adds to a recipe (`netcdf4` into `host-env.txt`) reaches an
  existing machine only through `bootstrap --no-skip-existing`, `install` or `repair`. An install on an existing env
  checks its conda set for nothing (`env-framework.md` § 4.4), but its pip and extra steps run every time — the
  PySCF env's `pyscf-properties` fetched and force-reinstalled (`envs/recipes.py` ~1408) — so the design settles
  what a plain re-run does when nothing is missing. molbuilder's install-into-the-env kept (M5), never femkit's
  remove-and-rebuild.
- **The setup questions asked before the installs**, not after up to forty minutes of them (`_seed_config`,
  `envs/_cli.py` ~1957): the answers gathered first, the configuration still written at the end, so a failed install
  loses no built env.
- **Which checkout molbuilder runs — `doctor` detects it, `bootstrap` checks and sets it up** *(the user,
  2026-12-10: "doctor should detect this, bootstrap should check and set this up")*. Today nothing compares: the
  shim sets `PYTHONPATH` to its own checkout for its own calls, `bootstrap` rewrites the host env's
  `molbuilder-source.pth` on every run without looking (`_point_the_host_env_here`, `envs/_cli.py` ~1680), so a second
  checkout's bootstrap re-points the env, naming the new checkout but not the one it replaced, and `doctor` checks
  none of it (`deployment.md` § 0: "doctor cannot
  tell you meant the other"); `molbuilder.json` records no checkout. `doctor`: one row naming the checkout the path
  file names, the one `doctor` runs from, the one the running server loaded and the one the `molbuilder` command
  calls (below), saying when they differ and how to point them back. `bootstrap`: checks the same, sets the path file
  and the command to the checkout it runs from, and says what it found and what it changed — from which checkout to
  which.
- **What each env was built with, kept; one rule for channels; no `--clean` under a running server**:
  `conda list --explicit` saved into an env after each install, so `doctor` can say what changed; the host env
  following `.condarc` and the engine envs always adding `-c conda-forge` (`envs/install.py` ~369) made one rule;
  the shim's `--clean` refused while `serve status` says the server runs (femkit holds a lock).
- **A `molbuilder` command** (the user's): a launcher that runs molbuilder on the host env's own Python, found as the
  installation found the manager — conda, mamba or micromamba, a module-loaded one by `envs.manager` — isolated
  (`-I`; femkit's `femkit` launcher, linked from `~/.local/bin`, the `export PATH` line printed where that folder is
  not on PATH). It changes molbuilder's one spelling of its own command (`identity.as_typed`, `job-system.md` § 5.3,
  2.77.23's *"Spell in full, one printer"*) and every printed line and test that quotes it — the contract settles how
  the printed commands read with it.
- Not taken, with their reasons: femkit's override of every channel (a site that requires a mirror is refused);
  rebuilding an env on any recipe change (hours of compiling); one home folder (the person's configuration and
  secrets would move).

### 5. R5 — the documents and the proof

- **One docs pass, no version**: `TRIAGE-round1.md` § I's chapter sentences —
  70 of its 84 left (11 done, 3 refuted: B-U2, I-U7, MB-U3) — most with no
  code; G-U4 and P-U1 (projects) need a code change and D-U3, E-U5, D-U8,
  I-U4 may; H-U6 picks one layer scheme (`architecture.md` and
  `execution/architecture.md` now use two). With them `r2-1` F2's CLI sentence,
  F3 (SIESTA keywords in a shared refusal, only a typed `--from`) and F14,
  `r2-9` #22, `r2-5` #14 (the two readers of a printed bias, each chapter
  naming the other), `r2-7` #15; § 7 step 4 of the document survey — what
  merges, nothing moved until what it says is written where it goes.
- **2.94.2's leftovers in the documents** (`fix40-review.md`): bare commands in `engines/transport.md` (≈1318) and
  `engines/siesta.md` (≈165–167); `engines/vibration.md` § 10's "the selector's four rules", *range* tested by no name; the
  `.gitignore` exception `!molbuilder/data/examples/**` re-including notebook checkpoints.
- **The finish line's proof**: the full batch, and the three roads walked
  again in the browser on real runs.

---

## Waiting on the user

- **Next**: § 4b parts 1 and 3, the contract first (the user, 2026-12-09: "put this as the next step after you finish the current task"; "consolidate this with the meta data/vibration related work"); § 4c; then R4 (§ 4) — the user, 2026-12-06: "The original
  roadmap: R4 part 2 next"; then § 4b part 2, Raman in steps' build (the person's choice, 2026-12-09). R4 goes
  in five releases by area, the user's order (2026-12-05): the
  describe pages (part 1 shipped as 2.99.3, part 2 as 2.100.1–2.100.2), the Results and
  Transport result pages, MolView, the vibration and spectrum viewers, the test
  harness.
- At their releases: R4's selection-route question; every deletion, listed
  before its commit.
- **Run reports from the cluster** (2026-12-05): the listener here holds 256
  reports, the cluster's newest from October 29, while the runs reach Slack
  and Discord — the machine that runs the jobs needs this server's listener
  among its channels, with a current key (its This machine tab, or its
  `secrets/notify`); the user to check there.
- Tooling, not molbuilder: the contract-discipline plugin
  (`Qing-LAB/claude-plugins`) made public once proven (the user's yes); its
  reviewer conduct (`reviewer-conduct.md`, and the plugin's own `PLAN.md`)
  still reads *a difference not listed as intended is a finding* — to be
  reworded to *correct against the chapters* *(the user, 2026-11-20: "check
  for correctness not for exact match")*.

## Rules in force

- **Nothing stops a calculation the person set** *(the user, 2026-11-18)*: a
  scientific finding is said and the run goes as set; an engine's own stop is
  said as information and the deck written as asked *(2026-11-02)*. What may
  still be an error is [`science/overview.md`](?doc=science/overview.md) § 4's.
  **Every check advisory, scientific and reasonable** *(the user, 2026-12-04:
  "You're not replacing the user or decide for the user. You are just a …
  tool to reduce the amount of work user needs to set up the engine to run
  it")*: a refusal only where molbuilder cannot write what the engine reads,
  or the person's statements conflict, or a value is stated nowhere; a note
  exists to show, before the run, what may be worth checking — whether to act
  is the person's *("that's entirely user's judgement")* — and a note that
  refuses nothing is left alone (`fix47-review.md`).
- **Every warning in plain words** *(2026-11-18)*: what happens to the
  calculation, then what to do, in the pages' words.
- **A fix is framework-level** *(2026-10-31, again 2026-11-19)*: one door, one
  API, one data shape per fact; a defect seen at several places is fixed in
  the door they share; a needed mechanism is extended where it lives, never
  patched beside it.
- **What runs in an env is its own** *(2026-11-21)*: named by its path, never
  `PATH`'s or the host's ([`ops/installation.md`](?doc=ops/installation.md)
  M6); **every printed command is typable as printed**, from any folder
  ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.3); an env
  command by the checkout's full path, and in a file for another machine or
  a run script as typed in molbuilder's checkout *(2026-11-22: "Launcher by
  full path", "Full path here, words there", "Run script: words
  everywhere")* ([`ops/installation.md`](?doc=ops/installation.md) § 2).
- **The job side and the result's reader change together**, with their
  documents and diagrams *(2026-11-21)*.
- **Off the plan** *(2026-10-18)*: every feature the three roads do not need;
  any check, warning or format the contracts do not state. The AuBDTAu
  workflow is the user's, on Sol.
- **The test suite never reaches the person's machine**
  ([`process/testing.md`](?doc=process/testing.md) § 2b).

## Open beside the finish line — low harm, waiting

- **`test_every_document_draws_e2e.py` loses its browser past about 390 documents** (found 2026-12-09, at 2.101.1;
  2.101.0 fails alike): one page walking every document, the archive's included, ends at `Target crashed` or
  `net::ERR_INSUFFICIENT_RESOURCES` among `archive/old_docs/protocols/`, so every document after it goes unread.
  Later the same day it ended within two minutes: `Page crashed` at document 106 of 425
  (`archive/2026-08-16-siesta-catalogue.md`) on 2.101.1, twice, and a 60 s wait at `execution/project-layout.md` on
  2.101.0. The test gathers each document's faults and says them at the end, so a crash hides the faults of the
  documents it did draw: 2.101.1's nine changed documents were checked by a copy of the test walking them alone.
- **2.101.0's open items** (piece 3, a prepared calculation read from what prep wrote; the review record
  `archive/audits/2026-11-18-f12-review/fix59-prepared-review.md`):
  - the engine tests after the person's SIESTA job ends: `test_transport_on_a_real_junction_e2e.py`
    (`test_an_upstream_changed_since_its_prep_is_taken_and_said`;
    `test_with_every_group_finished_a_change_to_the_last_is_still_said`, round 2's Ca2-FB, written and never run —
    seen failing on the tree before round 2's fixes first) and `test_transport_decks_e2e.py`; the data file's I–V
    axis and the selection's PDOS after a voltage removed since prep have no test without runs;
  - the removed stage's scratch tested on a file the project makes there (round 2, N2 low 3): a SIESTA vibration
    whose optical calls ran keeps `.contrib.EPSIMG` — the test puts a transport file in an optimization's run;
    needs the engine;
  - untested: prep giving an older job the next free number when a job it forms now takes its number (round 1, N's
    untested 7 — needs a three-stage ladder regrouped; no cheap road row);
  - the Results tab, Task setup and `molbuilder jobs` (`runstatus.py`, its calculation's open) still open a prepared
    folder strictly: one whose job request does not read shows the reader's refusal there (only `launch task` and
    `status` open as prepared);
  - a stage renamed in case after prep: `status`'s group step and the continuation's words spell it as the plan does
    (`coarse`), its row as the description does (`COARSE`) — one spelling for both;
  - the way back's `prep task --group N` (`commands.redo_launched`) names the job's number as prep last stamped it:
    after a renumber and another group's prep, the state restored can number the group otherwise, and the line
    prepares another group; the launch note `_state_before` finds holds the number the launch sent (the readers of
    the contract's fixes, D-8; there before 2.101.0, not made worse);
  - `jobset migrate` reaches nothing it translates: every file it rewrites belongs to a calculation described
    before 2.101.0, whose template it refuses first. 2.101.0 retired its template translations and the
    older-template rules; the whole verb goes in a release of its own — every way on that names it rewritten
    (`job-contracts.md` § 6.1's family table, `job-request.md` § 8, the readers' words), its tests and the CLI
    with it *(the user, 2026-12-08: "Template part now")*.
  - `jobset status` on a calculation whose template its reader refuses — one written before 2.101.0 or a later
    one's — says the version under each stage, as *what `coarse` continues from cannot be read: template schema
    mismatch …*, the file unnamed: a version said as a version, once, the file named, as prep now says it
    (`prep.template_read_first`; the notes-and-tests reader of the last fixes, there before 2.101.0; the user's rule,
    2026-12-08: a version mismatch reported as the version);
  - the regrouped note beside a member of a job whose launch R-L5 or R-L7 refuses says *it launches as prepared*
    (`ready.regrouped` does not ask whether the job's launch is refused; the third reading of the last fixes, A-1 —
    there before the round): a job holding a removed stage, its row kept or dropped; and a job prep formed, never
    launched, a member of which was removed, its row dropped by a later prep, then described again (the readers of
    the last fixes, again, A's weak spots); on that road also `launch task --stage`
    of that member points to `launch task --group N`, which R-L5 then refuses with the prep — two steps where one
    would do; *The states*' group diagram has no edge for a prepared job a member of which is described again;
  - the spectrum chart at 720–800 px tall windows: its two y-axis titles touch; a long refusal (*not given: a
    broadening of 0.001 eV …*) runs past a 640 px chart's plot and is clipped by the frame (the pages reader, there
    before the round);
  - the transport example's cells that read a calculation you name: which points and frames they read is held by
    `test_transport_notebook_reads_every_point.py`, on empty layouts; their reads of the files are run by nothing
    with `B` set — a run of them on the real-junction engine test's hydrogen chain (the points found, 21.987
    electrons) is a test to write after the SIESTA job; they read `run-0` alone and, on a polarized junction, the
    spin-up density and no `.TBT_UP/DN.nc` (the notes-and-tests reader, there before the round). With that test:
    every start read through `postprocess.list_runs` (each run's points, molbuilder's own answer — a relaunched
    device's `run-1` is read by nothing now), the provenance notes of cell 28 from each start's run folder, and the
    cell's `points_of` renamed off `jobset.points.points_of`'s name (the holistic reading's R-1, 2026-12-08; its
    empty-layout test cannot hold a calculation `list_runs` opens).
  - the holistic reading's later items (2026-12-08), each there before the release unless said:
    - Task setup's presets menu that failed to load shows its reason as an option of a disabled select cut at
      6.5rem, with no title (P2);
    - after a Preview, a hand edit that does not parse leaves the Prep box as drawn: its write button stays enabled
      and a click is refused with the save-first sentence — enabled and refusing, against `_syncPrepButtons`' own
      rule; no wrong run (P3);
    - the transport notebook's comment names `molbuilder atom-index` as typed by nobody (`as_typed`'s spelling, as
      the release spells the others; L-3);
    - `vibration_frames` reads a stage's folder by the description (`naming.stage_home`): a stage removed from it is
      refused, naming a run works (R-7);
    - the vibration-frames notebook's first cell imports `is_imaginary`, `largest_move` and `projected_on_mode` from
      `molbuilder.vibration`, none of them in `postprocess.__all__`, while `reading-results.md` says one import does
      (R-14);
    - `parse.md` § 3 lists the results layer's calls too (47 of the 48, `AtomIndexMap` missing), where
      `reading-results.md` is the one page listing them (R-15);
    - the transport notebook's change test
      (`test_the_transport_examples_checks_hold_for_a_number_a_person_changes`) lives in
      `test_vibration_frames_notebook_e2e.py`, whose name and contract are the vibration example's (N-6 i).
- **The trajectory viewer after a server restart** — the person's yes (2026-12-07, "option 1", after 2.101.0's
  review round): every open viewer says *No file loaded yet.* in red after `serve restart` or the page's Reload,
  until the page is reloaded — `/api/watch/data` takes no path and answers for the file the server process holds
  (`watch.py::_refresh_if_changed`), which a new process does not (seen 2026-12-07: a load at 17:20:17, the restart
  at 17:22:58, on a SIESTA vibration in its force constants). The fix: the poll names the file it shows, and a server
  holding no file opens it and answers as usual. Owners: `web/web-api.md` § 1, `web/trajectory.md` (the poll),
  `web/blueprints/watch.py`, `static/lib/trajectory/core.js`.
- **Old results stay presentable** — the user's request (2026-12-08: "it is ok to have old job to get re-prepped, but
  to leave old result not able to be presented is troublesome or inconvenient … this is not highest priority, but
  should be in the plan"). A calculation an earlier molbuilder wrote may be refused for prep and launch (describe it
  again, prep it again); its results are never left unreadable. For each kind — a structure, a calculation's run
  record, a vibration, a transport calculation, and the rest — a backup road that presents an old result honestly:
  what is known from the files it holds, what is unknown and why (a field an older release did not write, a unit it
  did not say), or a migration that brings its records forward where they can be — in the scripts and parsers (the
  readers, `jobset migrate`) and in the UI (the Results tab, Task setup). Where it stands at 2.101.0: a template
  before `template@3` is refused by Task setup and the transport reuse door; the Results readers still read the
  shipped `template@2` CO₂ run; `jobset migrate` refuses every calculation described before 2.101.0.
- `r2-4` P24(d), the SIESTA layout's two-line pair, and P24(e), its raw
  `systemlabel`/`numberofatoms` keys — the R3 triage left them (low harm).
- The page doors' rest — O-STATE's one save door, O-WORDS, O-KEYS with X-UI
  and X-PLOT — internal tidying no page shows; the test framework's TF3–TF10
  and the page tests on jsdom.
- The axis kinds' literals (`"periodic"`, `"isolated"`) in `structure.py`,
  `cell.py`, `chemistry.bonds_of` and some forty more beside their names, and
  "which axes repeat" derived in seven places beside `Structure.pbc()`
  (`fix44-review.md` round 1, one-home #8) — they agree; R4's one home per fact.
- "The vibration's bond rule" in some fifteen notes, chapters and one printed
  line (`vibration.py`, `spectra/results.py`, `web/blueprints/spectra.py`,
  `engines/vibration.md`, …) since the charge rules ask it too: "the bond rule"
  (`fix44-review.md`, the final readers) — R4.

---

## The finish line *(the user, 2026-10-30)*

molbuilder is finished when (1) every engine and kind fact is asked of its
record, every name and record goes through its owner, one reader and one
writer per format, one home for each vocabulary, default and rule (§ 1am
steps 2–8, F2–F12); (2) the three roads — an optimization, a vibration (SIESTA
and PySCF), a transport calculation — are proven start to finish in the
browser on real runs; (3) the documents are true and findable. New science,
and what only the user's Sol runs can show, come after it.

## How a release closes *(the user, 2026-09-27, 2026-10-31; as practised 2.77.16–2.77.23)*

1. Its owning contracts read end to end and its code whole; the design
   written into the contract first (a design change waits for the user's
   yes); the code; each new test seen failing on the last release at its
   assertion.
2. The fast batch (`tools/testrun.py run none2e` where a targeted set cannot
   bound the change); the package pyflakes-clean.
3. **Review**: round 1 and round 2 by new readers each (correctness, one home
   and the tests, a sweep of the whole repository where the rule is
   repository-wide, the pages where a page changed, the layer a person imports
   to read results — `molbuilder.postprocess` — where a result file, its
   writer or its reader changed); then two new
   independent readers of every touched module and chapter section in full
   text, and a discipline reader; then a reader of the fixes. Every finding
   judged against the chapters — *does it break molbuilder's own workflow?* —
   and re-read in the code before it is fixed; a design change goes to the
   user first.
4. One e2e run, last: the e2e files whose roads the code touches.
5. The deletions listed for the user before the commit; the plan, the
   changelog row and the review record (`fix<N>-review.md`, listed in
   `archive/README.md`) brought current; a secret scan of the staged lines;
   the user's yes; the release tagged `v<version>` and pushed; the dev server
   restarted.

---

## After the finish line

The design notes named here are in
[`archive/2026-11-19-plan-consolidation.md`](?doc=archive/2026-11-19-plan-consolidation.md),
each under its section; each new piece of science comes to the user as a
design with its science first.

- **New science**: § 1ag corrections to a junction's electronic structure (a
  framework before any one correction); § 1ah which modes get Raman (after
  the run, and by symmetry); M10 from a mode to the current; § 5e a person's
  own engine text as an input; § 9.2 ATOM as an optional extra layer; S13
  transport's convergence sweep; K22 per-atom starting spins; LEAD1; the V1
  rows; § 1ac's D-h, B and the measured intensity's factors — the
  finish-line ledger's *After — science* (28 rows,
  [`archive/2026-10-31-finish-line-review.md`](?doc=archive/2026-10-31-finish-line-review.md));
  F0c-R1-S, a fixed-spin optical frame's ε₂ against one Fermi level.
- **The vibration chapters' open designs**, moved out of them at 2.94.0 —
  [`archive/2026-12-01-vibration-designs-moved-out.md`](?doc=archive/2026-12-01-vibration-designs-moved-out.md),
  each item's full text: the electron–vibration coupling (`FC.Save.dHS`) and
  the electronic response along a mode (V1.25, V1.26), the response screen's
  unbuilt half (`rigid_share`, the `electronic` kind, its summary, the
  ranking table) and the projected density of states at displaced
  structures; the measured Raman intensity's laser and temperature factors
  (M4-d); Raman along any direction after the run; a joint state of two
  modes; SIESTA's infrared and Raman against PySCF's on one molecule; a
  mode-by-mode cross-check of intensities against an external code; the δ
  ladder's mesh rung on H₂; mode matching across runs; the reduced Hessian
  with a GPU mean field; the Breit–Wigner reference owed; the spectra page's
  last two classic scripts as ES modules.
- **Designed, not built**: § 5t's and § 5s's run-record pieces (the ledger's
  *Waits — run record*); N11 release 2, the page split; a deck naming the
  description that produced it (a hash in its PROVENANCE block); PDB and
  later `.cif` reading, a plan of its own (U-PDB).
- **Only the user's Sol runs can show** — E13, SCHED-HDR, BENCH-SHELF,
  SCHED-R, § 1ac's proofs 3a and 3b, the PySCF environment's `netcdf4`, the
  gcc 15 pin (the ledger's *After — Sol*, 13 rows), and the monitor's cgroup
  v1 readings (`tests/field/test_the_monitor_reads_its_job.py`), in one pass
  on Sol; and **each rank's cores** (`fix10-review.md`, round 2 #14): under
  `mpirun` with no binding flags — a GPU job under a scheduler, and every CPU
  launch — OpenMPI binds a rank to one core, so a rank's `-c`/`-omp` threads
  may share it; a Sol GPU run's session log says each rank's cores
  (`molbuilder[rank i/n] … cpus=`), and a hybrid CPU build has no such line
  yet. The binding is decided on that evidence (`running-a-job.md` § 3.3).
- **When needed**: a real fully relativistic pseudopotential — take one from
  PseudoDojo's `nc-fr` set into `tests/fixtures/psml/` and read
  `relativity="dirac"` as spin-orbit on it.

**Still the user's words** (no work waits on them): a result written before
2.49.0 keeps its stored Methods sentence beside the free atoms' sentence;
`PLACE_NOTE_UNKNOWN`'s words; `envs/recipes.py`'s comment calling ASE a
monitor reader.

**Do not "fix"** the structure API's confirmed non-findings (re-read
2026-10-08): they are listed in
[`archive/2026-11-19-plan-consolidation.md`](?doc=archive/2026-11-19-plan-consolidation.md),
*Confirmed non-findings*.
