# The vibration chapters' open designs, moved out of them (2026-12-01)

When the vibration chapters were rewritten for 2.94.0 (plain words, every example run on the carried runs), every unbuilt design, to-do list and decision list in them moved here, as it stood at 2.93.0; the chapters keep what is built. [`plans/plan.md`](?doc=plans/plan.md) holds each open item as a row and points here for its full text.

## From `engines/vibration.md`

**What is open, for the plan's rows** (each item's full text follows):

1. The electronic response along a mode — the displaced pair at ±Q_zp written as its own structure pair (V1.25), the density-difference map Δρ (V1.26), the PDOS and resonances along a mode, and level two, the electron–vibration coupling from `FC.Save.dHS` (§ 1 below).
2. The response screen's unbuilt half — `rigid_share` (①), the `electronic` calculation kind with its `<label>.electronic.json` (④, D4, D5), its `summarize` record `<label>.mode-response.json` (⑤), the ranking table (⑥), their cost and validation plan, and V1.24's mode matching between the free molecule and the junction (§ 2 below).
3. M4-d's option later: the measured Raman intensity's laser-frequency and temperature factors (the Stokes factor), applied on request on both engines, the plain strength kept beside it (§ 3 below).
4. Not yet validated: a mode-by-mode cross-check of intensities against an external code (Gaussian, ORCA, Turbomole); the reduced Hessian with a GPU mean field; four of the five held systems through the whole road (acetylene with both carbons held, NH₃ with its three hydrogens held, an empty held list reproducing the free path exactly, the water dimer with one molecule held); the δ-convergence comparison with a mesh stage beside it; mode matching across runs (§ 6 below).

Items § 4 and § 5 below are records only (a documents list and a decision list whose rules the chapter keeps, § 6.11 § 8 and § 9); nothing in them is open.

### 1. From § 5.6 — what the discussion named, not built (V1.25, V1.26 and the response along a mode)

**Named since, from the discussion's update** ([`science/normal-modes.md`](?doc=science/normal-modes.md)
§ 4b.6 G, § 4b.7): the displaced pair at the zero-point amplitude written as
a structure pair of its own, the held atoms unmoved (V1.25); the
density-difference map $\Delta\rho_\nu(r) = \rho(r, +Q_\nu) - \rho(r, -Q_\nu)$ from SIESTA's
density grid at the two points — the discussion's intermediate quantity
before any oscillator strength, which says whether a mode polarises the
molecule, moves charge across the Au–S bond or drives the metal's screening
(V1.26); and the projected density of states, resonance energies and widths
along the mode, each a run of its own kind on that pair, with $T(E, Q)$ the
transport kind on it. Each is a feature to design as one — and how they
combine into a ranking of modes for the transport step is proposed in § 5.10,
whose decisions are recorded there.

Also from § 5.6, level two (not built): `FC.Save.dHS` writes how the Hamiltonian and overlap change when each atom moves; combined with a mode's pattern that is the electron–vibration coupling for the mode, the systematic route to inelastic tunnelling spectroscopy [Frederiksen2007, Galperin2007]. A research capability, recorded so the design does not foreclose it.

### 2. From § 5.10 — the response screen's unbuilt half: `rigid_share` (①), the `electronic` kind (④), its summary (⑤), the ranking table (⑥), their cost and validation, and the decisions D1–D8

The section's heading and status note, as they stood:

#### 5.10 From a mode to the current — the response screen *(②, ③, ①'s bond stretches and the PySCF arm built — ③'s sets the motion toolkit's; ①'s `rigid_share`, ④, ⑥ and the `electronic` half of ⑤ decided, not built)*

> **Built and not built.** ② (the charges' infrared) and ③'s sets are built
> — a mode's own set in any state and the snapshots, the motion toolkit's
> ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)), and described below — and the PySCF arm, the
> probe at the frame rule's nodes (2.89.0, § 6.11 § 4); sisl is in every SIESTA env
> (`envs/recipes.py`); ①'s element shares and its `bond_stretches` (2.90.0)
> are served. ①'s `rigid_share`, ④ the `electronic` kind, its
> part of ⑤ and ⑥ the ranking table are decided and not built
> (the plan's *After the finish line*, M10). The decisions are the table at
> the end: D1–D8 decided, D6 by the user against the recommendation — one
> mode per set, for a mode's own set; snapshots of every mode at once came
> with the motion toolkit (2026-11-23,
> [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)). The science — why the ranking is by the conductance and not
> by the HOMO–LUMO gap — is
> [`science/normal-modes.md`](?doc=science/normal-modes.md) § 4c.


From ①, the one piece not built:

- `rigid_share` — the part of the free atoms' mass-weighted motion that is whole-body: its projection onto the free part's three slides and three turns about its centre of mass — the extended molecule sliding or rocking as a unit against the held anchor, the molecule's tilt among it;

④ to ⑥, the cost, the validation and the decisions:

**④ The electronic response on a frame set — a run of its own kind** (D4, D5).
§ 5.6 already says so: "each a run of its own kind on that pair". Proposed: a
calculation kind `electronic` on SIESTA — one SCF per frame, in the cell and at
the settings of the vibration the frames came from, so the modes and the screen
share one model (taken the way transport takes its shared values from the
relaxation it cites, `engines/transport.md` § 2a.7), the frames on the axis
rule's sub-level inside one run (`01_scf/run-0/f000/`, `f001/…`, as transport's
frames sit, `engines/transport.md` § 2a.11). Each frame writes its
own result through a finish — § 5.5's pattern, its bundle under I23 — as
`<label>.electronic.json`:

| key | holds |
|---|---|
| `fermi_energy_ev` | $E_F$ |
| `charges` | the free atoms', and each element's among them: the Hirshfeld, Voronoi and Mulliken charge (e) |
| `pdos` | the DOS projected on the free atoms, and per element, on its energy grid relative to $E_F$, per spin — the raw curves — with the broadening they were computed at |
| `resonances` | the peaks of `pdos` in a window around $E_F$: position − $E_F$, width, weight, and each element's share of the peak; the nearest below and above $E_F$ named |
| `levels` | the free atoms' own states (the extended molecule's MPSH, science § 4c.2) in a window around $E_F$: energy − $E_F$, each state's weight per element, and its coefficient vector, so a level can be followed across frames — *only with sisl in the job env, D5* |
| `frame` | the frame's token and its `customized` rows (③), copied from the pair, so the file says where it stands |

Optionally the density grid for $\Delta\rho_\nu(r)$ (V1.26), which then rides on the same
frames. The Fermi level and the charges are text in the output, read by the
SIESTA reader the finish already carries, and `.PDOS` is XML the standard
library reads; only the levels need the Hamiltonian and overlap, SIESTA's
binary `.HSX`, whose reader is sisl (D5) — without it the record carries
the PDOS peaks and the charges, and no levels. Every new
keyword — `%block ProjectedDensityOfStates`, `PDOS.kgrid.MonkhorstPack`,
`SaveHS`, `Charge.*` — is checked against the manual-derived table before it
is written (I21).

**⑤ The response across the frames — `summarize`** (§ 5.9's pattern). **On
transport it is the transport record's** — each frame's curve beside its rows,
the frames' average and its change from frame 0, the set's reference
(`engines/transport.md` § 2a.12), and every frame's
values in the data file, from which a slope or a ranking is the analysis's;
what follows is the `electronic` kind's, when it is built — its derived
numbers (the slope, the curvature) to be revisited before it is, under the
ruling that the record saves each frame's values aligned with its rows and
leaves what is derived across them to the analysis (user, 2026-10-10).
`jobset summarize task` on an `electronic` calculation whose structure is a
frame set writes `<label>.mode-response.json` at the calculation root — a summary of results that exist, each frame's file named by its path and
none copied (I25's rule). It reads each frame's $Q$ and weight from the frame
rule, so the same writer serves both kinds and neither needs to know what a
mode is:

- per mode and per scalar $X$ — $E_F$; the free atoms' charge and each
  element's; $\mathrm{PDOS}_{\mathrm{free}}(E_F)$; each followed level's $\varepsilon - E_F$ (transport's
  values are the transport record's, each frame's aligned with its rows, and
  nothing is derived across them there, `engines/transport.md` § 2a.12) — the value at every node, the slope $X' = (X_+ - X_-)/2h$, the curvature
  $X'' = (X_+ + X_- - 2X_0)/h^2$ with $h$ the node's $Q$, the thermal average
  $\langle X\rangle = \sum_j w_j X_j$ and $\langle X\rangle - X_0$, and the three-node against the five-node
  average where both exist;
- the levels followed across frames one-to-one by the overlap of their
  coefficient vectors in the overlap-matrix metric — § 5.9's assignment, on
  orbitals instead of modes — so $\varepsilon_{\text{HOMO-like}}(Q)$ follows one state even where
  two cross;
- a transport quantity across frames — a thermal average of $T(E)$, a
  resonance fit, the rigid-shift estimate — is an analysis of the transport
  data file, never a row of this summary (`engines/transport.md` § 2a.12);
- frames without a result as `pending`, never a failure; flags only against a
  tolerance the person gives.

**⑥ One table, joined by the mode.** The response record's presenter is the
ranking table: per mode the frequency and the character (① — read from the
vibration run the frame rule cites) beside the level shift at $\sigma$ (meV), $g_\nu$
(meV) and $\langle\Delta G\rangle/G$ at the stated temperature, marked *explicit* or
*estimated*; sorted by any column, with no priority label unless the person
gives a threshold (§ 5.9's tolerance rule). A SIESTA mode then gets what a
PySCF mode has on its *Electronic structure* tab — the levels at $-Q$, $0$,
$+Q$, joined state by state — drawn from the response record instead of the
probe. The spectrum viewer itself shows ① and ②.


**What it costs** (R8). ① and ② nothing beyond a read and an output switch.
④ for every mode at three nodes: $2\,(3\,n_{\mathrm{free}} - n_{\mathrm{rigid}}) + 1$ whole-junction
SCFs, the order of the force-constant run's own $1 + 6\,n_{\mathrm{free}}$ (§ 5.7) — so
screening every mode is affordable wherever the modes were. The transport
frames: one device SCF each, for the modes chosen.

**Validation, before anything is claimed.** H₂ first, where the answer is known
independently: SIESTA's molecular levels of H₂ in a box against PySCF's
orbitals along its one stretch. Then the carbon-chain junction of the transport
walk; then Au–BDT–Au. Every record carries three built-in checks: the
three-node average against the five-node one; a symmetric junction's
antisymmetric modes, which must give $X_+ = X_-$ — their $X'$ is the record's
noise floor, as the asymmetry is the force constants' (§ 5.9); and the
rigid-shift estimate against the explicit curvature.

**Decisions — the user's**:

| # | the question | recommended | why |
|---|---|---|---|
| D1 | which atoms every projection is over | **decided 2026-09-28**: the free atoms — the anchor is the held atoms, and nothing new is labelled *(user: "the anchor is the fixed atoms. we don't specify the anchor")*; per element within them | the structure already says which atoms are held, and the result already carries it |
| D2 | how the result knows the regions | **not needed**: with the projection over the free atoms, the result already carries everything ① reads — the free and held atoms, the elements, the geometry | |
| D3 | the charge each mode moves (②) | **decided 2026-09-28: yes** — on for every force-constant run once SIESTA is measured to print the populations at every step, *"and result presentation should include the correct data and UI design to present it"*; built (②) | one switch and no extra SCF |
| D4 | where the electronic frames run | **decided 2026-09-28: yes**, a calculation kind of its own, `electronic` — *"make it clear the difference between pySCF and siesta, from setup and calculation and presentation"* | what § 5.6 already says; it serves $\Delta\rho_\nu$ (V1.26) too, and needs no leads |
| D5 | sisl in the SIESTA job envs | **decided 2026-09-28: in every SIESTA env**, through the env system's recipes — *"so it is always available when we need them"* (`envs/recipes.py`) | the levels are the junction's HOMO and LUMO, and sisl is SIESTA's own reader of the file they come from |
| D6 | one frame set for many modes | **one mode per set** *(the user, 2026-10-09: "i would rather let one multi-frame focus on one mode ... each vibration mode will have a separate prep and run as different task")*; how modes are weighed against each other is the person's post-processing. Widened 2026-11-23: D6 holds for a mode's own set; a snapshot set moves every mode at once (`engines/vibration-frames.md` § 3), and a set the person builds — a two-mode grid, a model of their own — is the person's (§ 3.4 there) | each mode's set is its own transport calculation |
| D7 | the amplitude rule — where the displaced structures the electronic and transport runs compute on sit (not the animation) | **decided 2026-09-28, its input the user's 2026-10-24, stated as a temperature 2026-10-28**: the Gauss–Hermite nodes of a Gaussian along the mode, three by default, five or seven on request, its spread set by the temperature the person states — the junction's, or a pumped mode's effective one — and the outermost frames' largest atom move reported (§ 5.10 ③). Widened 2026-11-23: a mode's own set in any state takes that state's own Gauss rule (`engines/vibration-frames.md` § 4) | the frames and weights are defined against σ, and one displacement is a different σ for each rule (`science/vibrational-averaging.md` § 5); the same frames give the curvature and the average (science § 4c.5) |
| D8 | the PySCF probe — how far its per-mode orbital check pushes the molecule (not the animation) | **decided 2026-09-28**: the same nodes; `electronic_structure.amplitude_ang` gives way to the node record | one amplitude rule on both engines, and a curvature needs frames above the noise |


From § 5.10's PySCF arm, the part not built (V1.24):

V1.24's matching maps the free molecule's modes onto the junction's by the overlap of their shapes over
the molecule's atoms, so the isolated-molecule screen (the discussion's first
stage) points at junction modes.

### 3. From § 5.11 § 13 — the Raman run's decision table (R-a, R-c, R1, R-e, D1, D2, C4, M4-a…M4-e)

Every rule these decided is stated in the chapter's body (§ 3.1, § 5.11 § 6, § 7a, § 9, § 10). The one open item among them is **M4-d's option later**: *"add the Stokes shift factor as an option later"* (the user, 2026-10-26) — the measured intensity's laser-frequency and temperature factors (the method's § 3.2a), applied to the strength on request, on both engines, the plain strength kept beside it. The table as it stood:

##### 13. Decisions — the user's

| # | question | recommended |
|---|---|---|
| R-a | how a form asks for Raman and infrared | **decided 2026-10-27** (the user: "raman and ir option is engine neutral, so why don't you make it explicit and clearly have it user accessible"; "there is a 'all mode' option? i think that should be by default"): `compute_ir`, `compute_raman` and *Raman for* (`raman_modes`, all modes by default, or a frequency range) are one setting each for both engines, drawn once before the engine is chosen, infrared on and Raman off by default on both; PySCF's mode selector stays the probe's ([`engines/template.md`](?doc=engines/template.md) § 6.2a; § 3.1) |
| R-c | the run's resolution, `optical_broaden` | **decided 2026-10-25, as recommended**: 0.002 Ry (0.027 eV): 15,001 energies up to the 3 Ry cutoff — 0.8 MB of `.EPSIMG` text a frame, 0.12 MB in the data file per spin; a junction's 121 frames, 96 MB and 15 MB; any presentation width from 0.03 eV up |
| R1 | a measurement of the Raman on the toy junction | not molbuilder's: the toy junction's free atoms are links of its metal, and the published work settles what the static value beside a metal is (the method's § 3.1, § 7); the Raman's science checks are the person's, on their machine |
| R-e | a run of points' monitors report as one run (§ 7a) — transport's points lose their per-point `start`/`finish` | taken: one run, one start, one finish — built for the vibration; for a transport sweep, its points' report steps through the monitor's bundle, a round its milestone (the user, 2026-10-29; `engines/transport.md` § 2a.11); both through one framework — every point's report steps send the run's events, a vibration's own steps run in their place, a phase its round ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md), the user, 2026-10-30) |
| D1 | `.contrib.EPSIMG`, SIESTA's scratch beside an optical call, where the vocabulary named scratch only with a folder of the run's own | **decided 2026-10-26, as recommended**: declared where it lies — `[optical]`'s `scratch` names it, and `scratch_dir` is stated only where a kind's scratch has a folder of the run's own (`job-contracts.md` § 4.2a) |
| D2 | every call done and the finish not: the last call runs again, its report step running the finish — or a verb that runs the finish alone | **decided 2026-10-26, as recommended**: the last call again (§ 6) |
| C4 | prep stating the count and the sizes beside the wall (§ 9) | **decided 2026-10-26, as recommended**: prep states them beside the wall, each `.EPSIMG`'s size among them (§ 9) |
| M4-a | the width the page starts at | **decided 2026-10-26, as recommended**: the run's own (`Optical.Broaden`, 0.027 eV by default) — a value the run states; wider is a keystroke, narrower impossible |
| M4-b | the laser before the person names one | **decided 2026-10-26, as recommended**: none — no Raman numbers until one is typed, 532, 633 and 785 nm offered |
| M4-c | what SIESTA's Raman column shows | **decided 2026-10-26, as recommended**: $R(\hat e)$ at the laser, named *Raman strength*, its view — the light along …, the laser, the width — in its note under the table, the static value beside it — never under PySCF's *activity* |
| M4-d | the measured intensity's laser and temperature factors | **decided 2026-10-26, as recommended**: not applied — strengths on both engines; **an option later** (the user, 2026-10-26: "add the Stokes shift factor as an option later"): the measured intensity's factors, the method's § 3.2a, applied to the strength on request, on both engines, the plain strength kept beside it |
| M4-e | an export and a script's reading of the Raman data | **asked by the user, 2026-10-26** ("need export, and api to support netcdf file reading"): the vibration calculation's export (§ 10) and `postprocess`'s three readers |

### 4. From § 6.11 § 8 — the record's documents list (a list of what each release documented)

Replaced in the chapter by a table of where each part is documented. The one open item it named: [`engines/vibration-postprocessing.md`] *given a diagram and an `outermost_move` example* — part 2 of this stage writes both. The text as it stood:

##### 8. Its documents

The theory, science § 2b, new; § 6.3, § 6.4, § 6.6 and the data file's
table ([`model/datafiles.md`](?doc=model/datafiles.md)) for the record,
§ 4.8 and § 4.10 for the probe (2.89.0); the catalogue's probe items and the Methods paragraph; § 8.2's
diagram and the road's diagram (§ 1) redrawn to show the Raman's optical
calls with the run's own copy of their files (2.77.21), the data files, and
the ways out — the Results tab's Export, the Python API, a frame set into a
transport calculation; invariant I16 and § 5.10 ① for the shares stored;
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.2 (the Raman step a choice) and § 6.5, § 6.6 and
[`web/spectra.md`](?doc=web/spectra.md) (SIESTA's Raman verdict at a laser);
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
given a diagram and an `outermost_move` example (its sections on the
zero-point fields, the states, frame sets and `reaveraged` written, 2.81–2.85).
The force constants and the modes at other masses (§ 9 item 3): § 4.1's
Phase 2, § 4.5, § 5.5's pseudocode, § 6.1–§ 6.8, § 6.10.5 and § 6 here; science
[`normal-modes.md`](?doc=science/normal-modes.md) § 3.2a; the data file's
table and its two axes and one unit
([`model/datafiles.md`](?doc=model/datafiles.md) § 2a, § 2c, § 9.2); the
result's row of [`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 6.1; what `v` answers and a frame set's masses
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1,
§ 5, § 5.1); the person's guide
([`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
§ 1, § 2a: `with_masses` and the stored force constants); the changelog's
row at the build.


### 5. From § 6.11 § 9 — the record's decision list, with its Decided/Designed/Built notes

The chapter keeps § 6.11 § 9 (code and tests cite its items 1, 2, 3 and 6) as the six rules the user set, each stated as it stands today, without its history. Nothing in the old list is open; the history is the changelog's (2.79.0, 2.89.0, 2.91.0, 2.92.0). The text as it stood:

##### 9. The user's decisions *(2026-11-22)*

1. **A description that states `displacement_amplitude_ang`** — every
   PySCF vibration's template does, at its default. **Decided** (the user,
   2026-11-22): `jobset migrate` removes it and says so — the rule that
   migrate removes a retired item only when its value runs as before
   (`template.RETIRED_ITEMS`) changed for this one — and writes the probe's
   temperature (item 6); prep then runs — built 2.89.0: `probe_temperature_K` written
   equal to the description's `temperature_K` (its default where the file
   left it blank), `probe_nodes` at three, each said, the old file kept as
   `<name>.pre-2.89.0`.
2. **The frame-set maker's distributions**. **Decided** (the user,
   2026-11-22; widened 2026-11-23 into the motion toolkit,
   [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md): a
   mode's own set in any state, and snapshots of every mode at once; the
   doors keep this decision — `frameset from-mode` and *Write frame set…*
   write a mode's own set in any state, § 6 there): a
   multi-frame structure carries each frame's weight, the one
   row a calculation reads, and its maker's rows say what motion the weights
   stand for ([`model/structure.md`](?doc=model/structure.md) § 2.2f) — the
   transport calculation is the same whatever the motion — and the maker
   (`frameset from-mode`, *Write frame set*) places the frames and writes
   their weights for a mode with $n$ quanta exactly beside the thermal bell
   curve D7 decided; the probe, which takes the
   maker's nodes (D8), follows.
3. **Isotopes**. **Decided** (the user, 2026-11-22): the result stores the
   force constants over the free atoms, on both engines, and
   `postprocess.vibration`'s `with_masses` recomputes the modes, $Q_{\mathrm{zp}}$
   and every per-mode quantity for other masses. **Decided** (the user,
   2026-11-28: *"Read them, isotopes refused"*): a result written before the
   force constants were stored opens as before, `with_masses` on it refused
   by name (§ 6.1). **Designed** (2026-11-28): the block, its check on read
   and the versions (§ 4.5, § 6.1, § 6.2, § 6.6), `with_masses` (§ 6), the
   science ([`science/normal-modes.md`](?doc=science/normal-modes.md)
   § 3.2a), a frame set at other masses
   ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1,
   § 5). The block is $(3N_{\mathrm{free}})^2$ numbers: 81 for a free water,
   3.3 KB of the JSON; 90,000 for 100 free atoms, 3.5 MB, beside the 10.7 MB
   the modes' own arrays take there (the JSON as the writer indents it,
   measured on arrays of these shapes; the data file 8 bytes a number before
   its compression, 648 B and 720 KB). **Decided** (the user, 2026-11-28):
   **no strength at other masses** — *"nobody gives a … to the intensity
   when different mass is there … none of it would be accurate anyway"*: an
   infrared or Raman strength is the result's, at its own masses, and a
   `Vibration` at other masses carries none, only its modes — the
   frequencies, the patterns, $Q_{\mathrm{zp}}$, $u_{\mathrm{zp}}$ and every
   mechanical number that follows from a frequency, a pattern and the
   masses; **and no
   thermochemistry at other masses** — *"Leave it out"*: the result's
   thermochemistry stays at its own masses, said in the manual (§ 6).
4. **SIESTA's Raman step**. **Decided** (the user, 2026-11-22, both):
   (i) the step is a choice — the force-constant run's own step, today's
   (2026-10-24), or a fraction of each mode's zero-point amplitude — stated in
   the result either way; (ii) SIESTA's Raman view at a laser gives each mode
   the same verdict PySCF's activities get, by the same relative rule
   (`spectra.activity`, § 6.6), and states the gap it cut at, so a step that
   brought the residue too near the bands shows. A forbidden mode's residue
   grows as $1/\delta Q^2$, which a fixed threshold would follow and the
   relative rule does not. **Decided** (the user, 2026-11-29: *"½
   (Recommended)"*): the fraction's default ½; and (*"Add a floor"*, then
   *"Keep it: one simple rule (Recommended)"*) the verdict a share of the
   strongest alone, the widest gap stated beside it as information, never
   deciding (§ 6.6). **Built**: the
   step — *Raman step* and *Zero-point fraction*, two items of the optical
   phase written into the `fc` deck's `vibration` block (v7), the force-constant
   displacement the default, carried over, $f$ ½, an imaginary mode taking the
   force-constant displacement (§ 5.3,
   § 5.11 § 3, § 9); stated in the result's `optical.step` (schema 18, a
   schema-17 file read as 18 under the force-constant displacement, § 6.1), the
   optical calls' data file (`@6`), the view and its file (`raman-view@5`), the
   Methods paragraph and prep's count line; what each rule pushes, the method's
   § 3.2b. The verdict — `activity.channel_cut` on the view's strengths at the
   laser, each mode's `raman_active` and the view's `cut` with its words (§ 6.6,
   § 5.11 § 10), shown beside the strength and under the table
   ([`web/spectra.md`](?doc=web/spectra.md) § 3.3). Its tests, § 5.11 § 13.
5. **The probe's numbers in its record**. **Decided** (the user,
   2026-11-22: *a*): the record holds what the weights alone give — the
   energies at the nodes, the nodes, the weights, $\langle\varepsilon\rangle$
   and its shift — as the 2026-10-10 ruling has it for every record; the
   slope, $g_\nu$, $S$, the even part's share and the harmonicity are
   `postprocess.vibration`'s views, computed on request with a degenerate or
   crossing level said, and the page shows them as the load door derives
   them.
6. **The probe's temperature**. **Decided** (the user, 2026-11-22:
   *"temperature should be a parameter and if possible can be
   changed/tuned in post-data processing to calibrate for different
   temperatures (if the parameter is not provided to api, then the stored
   temperature is used), either way the temperature should be an explicit
   value"*): the probe's temperature is an item of its own with an explicit
   value — `jobset migrate` writes it from the description's thermochemistry
   temperature and says so — and **every temperature the API takes is that
   rule's**: given, it is used; not given, the temperature the record states.
   The probe's node energies are re-weighted for another temperature within
   the nodes' reach (science § 5.4), the API saying so beyond it — the
   table of which call takes the record's temperature is
   [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2.

---


### 6. From § 9 — what is not validated yet (the *Not done* list), and § 4.6's *Not done*

**Not done:** a mode-by-mode cross-check of intensities against an external
code (Gaussian, ORCA, Turbomole) — absolute intensities carry that caveat;
the reduced Hessian with a GPU mean field; and four of the design's five held systems
through the whole road — acetylene with both carbons held (the collinear
trap), NH₃ with its three hydrogens held (nothing removed), an empty held
list reproducing the free path *exactly*, and the water dimer with one
molecule held (the over-removal guard) — which exist today as rank rows
only; the δ-convergence comparison run with a mesh rung beside it
(the sweep takes one, § 5.9); mode matching across runs.

From § 4.6, as it stood: **Not done**: a mode-by-mode cross-check against an external code.

## From `web/spectra.md`, and code facts found on the way

The guide, the motion toolkit's chapter and the data files' § 9 held no unbuilt design, only history, which the
changelog keeps.

1. **The page's last two classic scripts** (from `web/spectra.md`'s old § 9): convert `lib/spectra/core.js` (a classic
   script, `window.molbuilder.spectraInspector`) and `lib/inspectors/spectra.js` to ES modules together with the
   `inspectors` → `presenters` rename — one pass over the file-viewer registry and the engine cores it mounts, since
   converting them rewrites those files anyway; `web/overview.md` § 6 lists what remains.
2. **Code facts for the baseline review of the vibration area:**
   - `molbuilder/spectra/datafile.py` `_THERMO` declares `u_vib_eh` for `/thermo` (one temperature) and no writer
     fills it, so no file holds it there (the carried methanol's `.spectra.nc`: `/thermo` holds temperature_k,
     pressure_atm, zpe_eh, h_eh, s_eh_per_k, g_eh); `/thermo/grid`'s `u_vib_eh` is filled.
   - `molbuilder/web/blueprints/spectra.py`'s module docstring still calls the blueprint "the ARTIFACT reader".
   - `lib/spectra/core.js` shows a person "the load door answered no results" (`_barError`) — internal wording on the
     page; its route list at the top omits preflight and frameset; the in-page amplitude help links to
     `web/spectra.md` for "the full derivation", which `science/vibrational-averaging.md` now holds.

## From the science chapters

### 1. `science/vibrational-averaging.md` (VA)

VA held little plan matter of its own; what came out:

1. **The Breit–Wigner reference is owed** (from NM § 4c's header note, now VA § 5.7's): "The two textbook results it
   leans on that § 11 does not list are Gauss–Hermite quadrature [AbramowitzStegun1964] and the Breit–Wigner line shape,
   whose entry in `references.bib` is owed." VA § 5.7 now names the Breit–Wigner line shape without a citation; the
   entry in `docs/science/references.bib` (and a VA References row) is still to add. (NM's list, C below, holds the same
   item — one plan row.)
2. **Matching a free molecule's probed modes to a junction's** (from NM § 4c.7's last paragraph, "mapped onto the
   junction's modes by the overlap of their shapes over the molecule's atoms (§ 4b.9, V1.24)"): VA § 5.7.7 now says the
   match is left to the person. The work is NM's V1.24 (A below): mode matching across runs by the mass-weighted
   overlap of eigenvectors in the shared free subspace.
3. **The snapshot set's bond-check wording** (not moved text — a fact VA § 2b.6 now states): a snapshot set's line and
   sentence name its farthest snapshot, which grows with N (the carried methanol, stiff modes, 300 K, paired: 64 → none
   beyond, 0.80 widths; 512 → 1 (0.2 %), 1.05; 4000 → 13 (0.33 %), 1.32, median snapshot 0.22). The design report's Q4
   (wording such as "in 4 of 512 snapshots") stays the plan's baseline-review item; VA describes today's behaviour and
   shows the share in an example.
4. **Decision records dropped from VA's text** (dates and codes; the decisions stand, each reason kept in plain words):
   the header's Q17/D5 archive pointer and the "Written 2026-10-09 … widened … added" history paragraph; the section
   openers quoting the user's requests (§ 2a 2026-10-24/10-28, § 2b 2026-11-22, § 2c 2026-11-23, § 2d 2026-11-24, § 2e
   2026-11-25 with its heading's "decided 2026-11-25; built in 2.84.0 and 2.85.0"), each replaced by a plain statement of
   what the section answers; the tags "(the user's decision, 2026-11-25)", "(the user, 2026-11-24)", "(the user,
   2026-11-27: … next release; 2026-11-28 …)" (§ 2b.6's heading), "(the user, 2026-10-28)", "(the user, 2026-10-29)",
   "(the user, 2026-11-26)", "(user, 2026-10-09)", "(the user's ruling of 2026-10-10)", "computed 2026-11-25"; the codes
   "decision 1(b)", "decision 2", "§ 9.1 module 1/2/4" (now the module names); the history of 2.88.0's notebook plan in
   § 2b.6 (its numbers re-measured on the carried run, the state named).

### 2. `science/normal-modes.md` (NM) — from its writer

#### A. Open work — the former § 4b.9 "What this cross-check leaves owed" (each "registered under V1 … and needs a decision")

| was | what | why it is owed | chapter section it bears on |
|---|---|---|---|
| V1.22 | **a warning threshold** for the asymmetry `engine_metadata.fc_asymmetry_max_ev_ang2` records (today recorded, never judged) | on an axial block the off-diagonals vanish by symmetry (10⁻¹² eV/Å² on H₂ along its axis), so the number then says nothing; an atom at a low-symmetry site shows it from one free atom on | NM § 4b.6 C |
| V1.24 | **mode matching across runs**: the overlap of eigenvectors in the shared free subspace, mass-weighted, between Model A/B/C runs (the active region enlarged layer by layer) or between a PySCF and a SIESTA run of the same molecule | the active-region convergence test and the cross-engine comparison are both this one calculation | NM § 4b.6 F, § 4b.3 |
| V1.26 | **$\Delta\rho_\nu(r)$ maps**: SIESTA's density grid at $\pm Q_\nu$, differenced, $\Delta\rho_\nu(r) = \rho(r, +Q_\nu) - \rho(r, -Q_\nu)$ | the discussion's intermediate quantity — whether a mode polarises the molecule, moves charge across the Au–S bond, or drives the metal's screening; two SCFs per mode on the displaced pair | NM § 4b.7 point 4 |
| V1.27 | **the PySCF probe on a cluster**: a molecule-projected frontier quantity (the PySCF analogue of a projected density of states), since a metal cluster's HOMO and LUMO are metal states (the nodes — 3, 5 or 7 — and $g_\nu$ are built) | § 4b.5 G | NM § 4b.5 G |
| V1.15 | **Born-effective-charge infrared on SIESTA** (Berry-phase polarisation) — "a feature of its own"; SIESTA computes it for an insulator only, a junction is metallic | the infrared of an insulating crystal | NM § 4a.6 |

Also from the old § 4b.9: "§ 4c folds V1.24–V1.27 into one design for ranking modes by what they do to the current —
`engines/vibration.md` § 5.10." (§ 4c's science now lives at `science/vibrational-averaging.md` § 5.7; the design is
`engines/vibration.md` § 5.10's, whatever part 1 keeps of it.) And the old § 4b.8 rows that read "owed": "the Born-charge
route recorded, the density-difference maps owed" (V1.15, V1.26 above); "a molecule-projected quantity is owed" (V1.27
above).

#### B. Open design — the δ ladder with a mesh rung (old § 4b.6 C)

Old text: "V1.23's design pairs a mesh rung with the δ rung, and the sweep's summary compares whatever the stages vary
(`vibration.md` § 5.9)." Context: on the tightly relaxed SIESTA H₂ the frequency drifts 10 cm⁻¹ per doubling of δ, then
22 (δ = 0.0106 / 0.0212 / 0.0423 Å → 3012.1 / 3022.3 / 3044.7 cm⁻¹) — not the $O(\delta^2)$ signature; the real-space grid
(0.09 Å spacing against 0.01–0.04 Å nudges) is the usual suspect, not isolated; a δ-only ladder cannot separate the
harmonic region's edge from the grid. The chapter now says only that a ladder changing the mesh beside δ can, since the
summary compares whatever the stages vary.

#### C. Owed reference (old § 4c header note, now VA § 5.7's) — the same item as 1.1 above

#### D. Not done, stated as a limit in the chapter (old § 4a.7)

"not cross-checked mode by mode against an external code" — the chapter's § 4a.7 keeps it as "Not done: a mode-by-mode
comparison with another program's output"; a plan row if it is wanted.

#### E. Decision records removed from NM's text (dates and codes; the decisions themselves stand)

- Old § 3.3: "What this settled *(the reason Option A was chosen, recorded 2026-09-21 and worth keeping)*" — Option A:
  molbuilder writes the rank rule itself, there being no upstream held-atom implementation (PySCF none; ASE projects
  nothing; an ASE-based pull request projects all six); the testing weight sits on the rank rule. The reasoning stays in
  § 3.3 without the code and date.
- Old R3: "**At $q = \Gamma$ only** *(ruled 2026-09-23)*" — the rule stays, the date is gone.
- Old § 3.2a: "molbuilder gives none at other masses *(the user, 2026-11-28: "none of it would be accurate anyway")*"
  with the pointer `engines/vibration.md` § 6.11 § 9 item 3 — the decision list part 1 moves out; the chapter now states
  the reason (a result keeps no per-atom derivative to project on the new modes) and points to § 6.11 § 6.
- Old § 4b.5 A: "chosen knowingly for V1.30, because … one rule on both routes was the ruling" — the code V1.30 dropped,
  the reason kept.
- Old § 4b.6 G: "(V1.25; …)" and "(`vibration.md` § 5.6, "level one"; …)" dropped; old § 4b.3's column header "in this
  tool, 2026-10-09".

### 3. `science/vibrational-optical-response.md` (VOR) — from its writer

#### 1. SIESTA against PySCF on one molecule — the comparison owed (was VOR § 7, *Not yet shown — the comparison owed*)

Verbatim, with one stale fact corrected (marked):

> **Not yet shown — the comparison owed**, the person's to run on their machine: on a molecule whose answer is known
> independently, SIESTA's infrared (§ 2) and Raman (§ 3) against PySCF's, which molbuilder computes already
> (`engines/vibration.md` § 4): water in a box, the same modes, compared mode by mode and in rank. The infrared half needs
> only the two vibrations that exist; PySCF's `ir_intensity_km_mol` is the tumbling molecule's, so it is compared with
> ~~the mean of SIESTA's three axes, ⅓[A(x̂)+A(ŷ)+A(ẑ)] (§ 2.3)~~ **SIESTA's infrared of the same molecule with nothing
> held, which `infrared_view` already gives as the orientation average (no direction; `spectra.infrared.orientation_of`)
> — no three axes to average by hand**, the whole molecule being its free atoms. The Raman half needs the Raman runs (§ 5)
> and a comparison that is like for like: PySCF stores the orientation-averaged activity, 45a′²+7γ′², from
> coupled-perturbed theory, while R_ν(ê) is one component from independent states — what it is compared with is decided
> with the Raman route (§ 3.1). **What water cannot prove**: SIESTA takes the position operator only for a cell it judges
> a molecule, sampled at Γ alone, and the momentum formulation for a junction (§ 3.1), so the comparison checks the chain
> from the response to R_ν, not the junction's formulation.

The chapter keeps: "**Not compared yet**: SIESTA's infrared and Raman against PySCF's on one molecule whose answer is
known independently — the comparison is held in plans/plan.md", and the two facts it rests on (§ 2.3, § 3.2).

#### 2. Raman along any direction after the run (was VOR § 3.2, the light's-direction bullet)

Verbatim: "One optical run gives one direction's entry of the polarizability's change; any direction after the run would
need the whole table — six optical runs a geometry — new science, brought to the user as a design after the finish line
(plans/plan.md, *After the finish line*)." The chapter now says only that molbuilder does not compute it. (The plan's
*After the finish line* already holds it — check it is still there and keep this wording beside it.)

#### 3. The measured Raman intensity's two factors, an option later (was VOR § 3.1 and § 3.2a, citing `engines/vibration.md` § 5.11 § 13, M4-d)

Verbatim (§ 3.2a): "the measured intensity's factors, the scattered light's (ν̃_L − ν̃_ν)⁴ and the temperature's
1/(1 − e^(−hcν̃_ν/k_BT)) over ν̃_ν, are not applied: the strength is reported, on both engines — the factors an option
later (engines/vibration.md § 5.11 § 13, M4-d)." The chapter keeps "not applied: the strength is reported, on both
engines" (§ 3.1, § 3.2a). The option itself is the plan's (it was also in VOR's Companions line: "plans/plan.md, *After
the finish line* (the proofs on Sol, the polarizability table, the measured intensity's factors)" — that pointer was
dropped from the chapter's header; the three items are the plan's to keep).

#### 4. The `electronic` calculation kind — decided, not built (was VOR § 5's table row, § 5's last sentence, § 9's glossary row)

Verbatim:
- § 5 table row: "| `electronic` (decided, not built) | one self-consistent solution per frame of a frame set | each frame,
  as given | each frame's |"
- § 5: "The `electronic` kind (§ 5.10 ④) stays the design for the electronic response along a mode; Raman does not wait
  on it."
- § 9: "**the `electronic` kind** — the calculation kind that runs a single point at each frame of a frame set — decided,
  not built; not Raman's route (§ 5)"

The design itself is `engines/vibration.md` § 5.10 ④–⑥ (part 1 moves that out too); this is VOR's mention of it.

## Moved out in the review's fixes

### From `engines/vibration.md`
1. **§ 5.6, level two — the electron–vibration coupling and the electronic
   response along a mode (not built).** SIESTA's `FC.Save.dHS` writes how
   the Hamiltonian and overlap change when each atom moves; combined with a
   mode's pattern it is the electron–vibration coupling for the mode, the
   systematic route to inelastic tunnelling spectroscopy [Frederiksen2007,
   Galperin2007]. Nothing in the design stands in its way. With it, the
   electronic response along a mode (the density difference between ±Q, the
   projected density of states and its resonances) that would rank modes for
   the transport step. (The contract now says only "molbuilder does not
   compute it"; the § 5.1 keyword-table row for `FC.Save.dHS` — "not used,
   and its presence in the shipped binary is unverified" — was dropped with
   it: verify the keyword in the shipped SIESTA when this is taken up.)
2. **§ 9, not yet validated** (was § 9's closing paragraph): a mode-by-mode
   cross-check of intensities against an external code (absolute
   intensities carry this caveat, said in § 9); the reduced Hessian with a
   GPU mean field; four of the design's five held systems through the whole
   road; the δ-convergence comparison on H₂ with a mesh stage beside the δ
   stages (the measured δ+mesh comparison is not yet run — § 9's H₂ table
   shows most of the δ drift is the grid, not isolated); mode matching
   across runs.

### From the science chapters
1. **A joint state of two modes** — a quantum two modes of nearby frequencies share, or a degenerate
   pair under circularly polarised light. Was, in `science/vibrational-averaging.md` § 2c.2, § 2d.4 and
   § 2e.5 (each section's *Computed by*): "no call; it is left until a case needs it (the design record,
   `archive/2026-11-26-vibration-frames-steps-design.md`)" / "built when a case needs it". The chapters
   now say only "no call — it needs a joint state over both modes' levels". If the plan does not already
   hold it: *not built; a density matrix over both modes' levels; design record
   docs/archive/2026-11-26-vibration-frames-steps-design.md*.
2. **The photon-added state on the command line and the Spectrum tab's dialog.** Was, in
   `science/vibrational-averaging.md` § 2d.4: "the command line's choices stay three — thermal at a
   temperature, thermal of a mean, n quanta — and the spectrum tab's dialog two, thermal and n quanta,
   until a person asks for another". The chapter now states the offered states without "until a person
   asks for another". Plan candidate only if the person wants it offered.
3. **The calculation kind for § 5.7.7's third row** (E_F, PDOS of the free atoms, their levels and the
   charges at every frame — one periodic SCF per frame). Was "an open item of `plans/plan.md`" in
   `science/vibrational-averaging.md` § 5.7 (opening) and § 5.7.7; now "not built". Already a plan item.
4. **What `normal-modes.md` § 4b.9 lists as not computed** (asymmetry warning, matching a mode across
   runs, the density-difference map, a molecule-projected frontier quantity on PySCF, the Born-charge
   infrared). Was "(the work on each, where any is planned, is `plans/plan.md`'s)"; pointer removed.
5. **SIESTA's infrared and Raman against PySCF's on one molecule** (`vibrational-optical-response.md`
   § 7, *Not compared*). Was "the comparison is held in `plans/plan.md`"; pointer removed. Already a
   plan item.
