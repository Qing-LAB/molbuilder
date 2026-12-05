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

## ▶ Where we are *(2026-12-04)*

**2.97.0.** F0–F11 and F7a are closed (2.56.2–2.77.2). F12, *Proven*,
walked its three roads in the browser on real runs and ran the full batch
(6106 fast and 805 e2e tests, none failed, at 2.77.2); its two review rounds
([`archive/audits/2026-11-18-f12-review/`](?doc=archive/audits/2026-11-18-f12-review/TRIAGE-round1.md))
sorted every finding into the releases below. **The finish plan** *(the
user, 2026-11-19: "a consolidated plan to get things finished, not to drag
things along")*: five releases, R1–R5, each with its review rounds. R1 and R2
are done; R3, one home per fact on the server side, grew from one release
into parts as reviews and the user's decisions added work, thirty-eight of them
shipped:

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

R3e1 shipped as 2.95.2 (`fix44-review.md`), R3e2a as 2.95.3 (`fix45-review.md`), R3e2b as 2.96.0 (`fix46-review.md`), R3e2c as 2.97.0 (`fix47-review.md`). What is left, ordered so no file is opened twice for one concern:

**2b. R3e2d — structure and builders, one home each** (`r2-8`), what a build
says said by R3e2c's rule (every check advisory):
- C-10, C-24 (`structure`); C-19
  concat (`modify.py` builds a `Structure` by hand); C-12 the bounds loops
  (`structure.py`, `modify.py`, `selection.py`, beside `atom_permutation`) and
  C-23 (`atom_permutation`); C-13 one plane table, C-20 `detect_layers`, C-22
  (`cell`); C-14 `pyscf_numbering` deleted (shown first, with
  `model/overview.md`'s two mentions) and the binding test it lacks; C-21
  residues — `_amber`'s `"D"` prefix.
- **A modified group beside a ring two residues on** (`fix46-review.md`, round 1):
  G[TPO]G[PTR]G, G[TPO]GYG, G[TPO]GFG, [TPO]xY put the phosphothreonine's
  phosphate 1.74–1.88 Å from the ring, as the rows place it; since 2.96.0
  every atom its formula's, but the hydrogens given back point into the
  contact — [TPO]xY's phosphate and Tyr hydrogens 0.65 Å apart, an O3P
  hydrogen 0.93–0.97 Å from CE1, G[TPO]xYG's 1.22–1.31 Å — said by no
  peptide check; a turn of the group lands it on its own methyl. The user:
  "Note it, offer Minimize" — the steric-clash note covers peptides as it
  does nucleic acids, and the peptide builder offers Minimize with a force
  field.

**2c. R3e3 — parse** (`r2-7`), last of R3e: it touches no check and no
structure door. #1 the parsers build `TrajectoryResult` directly (SIESTA's
`Trajectory` now made in `parse/engines/siesta_frames.py`; + T3); #18 one
`iso_z`; #2 the recorded contract set from the catalogue's citation tag,
lazily (+ T4 retired); #3 four unread `FdfParams` fields deleted (shown
first); #4 `targets_of(stage=)`; #5 `fortran_float` with D/d, one exponent
reader — `siesta_fc` reads capital D alone, `siesta_epsimg_reader` its own
(the `.FC` overflow still refused); #10 the FAILED tuple; #7 one series
tuple; #8 key tuples; #19 a narrow except; #9 `ENVELOPE_KEYS` (its reader now
`load_record`); #14 `siesta_reader`'s two methods.

### 3. R3f — the web server

- **The page's Prep runs `jobset prep` as its own process**, so it is never a
  server's stale code — designed and shown to the user first.
- **The side rail's height**: a held rail's cap is the window less a margin
  (`form-components.css` `.page-aside`, Task setup and Transport) while the
  pane under the header is shorter, so a rail taller than the pane holds its
  top and its end is reached with the page's end (measured 2026-11-19). A cap
  true to the pane needs the shell's content pane as a size container — a
  change to every page's shell: measured on the real pages, then the concrete
  change brought to the user before it is made *(the user, 2026-11-20)*.
- **Deletions, shown first** (`r2-9`): #6 `/api/files/write`'s
  overwrite/auto_rename/merge branch (its page side in R4); #26 the blueprints'
  `watch` re-export, and the package docstring's stale line
  (`/api/selection/atoms`, which no route serves) and incomplete blueprint list.
- **One door each** (`r2-9`): #1 checkpoint routes classify by
  `checkpoint.InputError` / NoSuchRef 404 / other 500, their blank checks
  and "set up" dropped (`Repo.init`'s default); #2 `modify` exports `_AXES`
  and the centre tuples; #3 the lattice's reference columns named once,
  `_lattice_notes` returning Issues; #4 the selection route reads only the
  labels and names it uses (moving it onto the structure envelope is R4's,
  with MolView); #7 one `notebook_env(caps)` (the env probed twice), one
  `ask_start(port)` (the config read twice), `serve_daemon` naming its
  START/STOP signals — the recipe name done in 2.77.18; #9 + #30
  `parse.types.trajectory_refusal`, one directory sentence; #10
  `engine_table` carries the form prefix; #11 `scheduler.record`
  `label_of`/`name_of`; #12 `runtime_config.email_key` everywhere; #13 the
  rate-limit row's type and default in one place; #14 the monitor exports
  its envelope keys, `notify._FIELDS` from them and `report_fields.NAMES`;
  #15 `notify.listener_path(seg)`; #16 `references.cited_keys(text)`; #17
  `watch`'s `_answer`; #18 OAuth, one record per kind; #19
  `build_google_entry`'s dead checks dropped; #21 `bibliography_keys` once;
  #23–#25, #27 the low ones (`is_loopback`, `request_hostname`, the auth
  callback path, the config folder's shell spelling, `bounded_int`,
  `said_yes`).

### 4. R4 — one home per fact, the pages and the tests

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
  `/api/files/write`'s branch and the `watch` re-export (R3f #6, #26),
  `test_blueprint_label_adoption.py`, `capture_on_fail`, `FdfParams`' four
  fields (R3e #3), MolView's `KIND`/`atomChannels`/`channelKinds`, the spectra
  page's five lifecycle aliases.
- **The trajectory page's `_wireBackcompatAliases`**: the name says *back-compat* where the aliases are on purpose, as the
  spectra page's was renamed `_wireFlatNamesToBuckets` in 2.94.2 (`fix40-review.md`).
- **A refusal's message stays in the message bar through a later successful Apply** on the Cell page (`modify/periodicity.js` `commitOp`; errors persist until dismissed, `app-notifications.js`) — 2.96.0's own, seen by R3e2c's round-2 pages reader.
- **F9's last items**: four page stand-ins without a named need — the save
  door's page, the checkpoint Cancel's signal, the Task setup save bar's
  refusal, the export door's answers (the first three in
  `test_structure_save_js.py`, `test_checkpoint_sensor_js.py`,
  `test_task_setup_save_bar_js.py`; the fourth found at the release) — and
  the installer's repair audit.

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

- **Next**: R3e2d, structure and builders (§ 2b), its decision answered 2026-12-04 (a peptide's clash noted, Minimize
  offered); then R3e3, the parsers (§ 2c).
- At their releases: R3f's
  Prep-as-a-process design, the side rail's change after measuring, and
  deletions #6, #26; R4's selection-route question; every deletion, listed
  before its commit.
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
   repository-wide, the pages where a page changed); then two new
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
