# Vibration — the calculation, on PySCF and on SIESTA

**Role:** contract — **the master document for the `vibration` calculation
kind.** What the calculation is, how each engine computes it, what the script
and the deck contain, what the result file holds, and which rules the code is
checked against. Where this document and the code disagree, the code is wrong
or this document is out of date — and the second is fixed first.
**Domain:** engines — with its science half in
[`science/normal-modes.md`](?doc=science/normal-modes.md) and its web half in
[`web/spectra.md`](?doc=web/spectra.md).
**Companions:** [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) (a run of points: its words, data, operations and doors); [`science/normal-modes.md`](?doc=science/normal-modes.md) (the
derivations, the rules R1–R8, the acceptance test);
[`web/spectra.md`](?doc=web/spectra.md) (the Spectrum tab and the Results-tab
viewer), [`web/spectrumchart.md`](?doc=web/spectrumchart.md) and
[`web/vibrationview.md`](?doc=web/vibrationview.md) (the chart and the
animation); [`engines/pyscf.md`](?doc=engines/pyscf.md) and
[`engines/siesta.md`](?doc=engines/siesta.md) (the two emitters this kind
rides); [`engines/stages.md`](?doc=engines/stages.md) (the description on
disk); [`engines/template.md`](?doc=engines/template.md) § 6.3 (how the
catalogue is narrowed to a kind);
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 4.2a and § 6.1
(warm files, the artifact registry);
[`model/overview.md`](?doc=model/overview.md) § 2.2 (what a reorder may do);
[`science/validation.md`](?doc=science/validation.md) (the gate the kind's
checks run in); [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
(the motion toolkit — frames from these modes);
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
(the theory of averaging over the modes' motion);
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
(reading a vibration's results in Python). **Open items:** the V1 rows, listed in
[`plans/plan.md`](?doc=plans/plan.md) under *After the finish line*.

---

## 0. How to read this document

Three documents share this subject, and each owns one kind of statement:

| document | owns | read it when you want to know |
|---|---|---|
| [`science/normal-modes.md`](?doc=science/normal-modes.md) | **why** — the derivations, the rank rule for the motions that are not vibrations, stationarity, masses, the rules R1–R8 and the acceptance test | why a held-atom run reports fewer modes than $3\,N_{\mathrm{free}}$, and why that number is a rank and not a table; and, in its § 4b, both engines' workflows step by step against the discussion this work started from — what the tool does at each step, where it differs, and what is owed |
| **this document** | **what and how** — what the calculation computes on each engine, what the script and the deck contain, what the result file holds, what the code must keep true, what is built and what is owed | how a run works end to end, where a number in the file comes from, what to check the code against |
| [`web/spectra.md`](?doc=web/spectra.md) | **the tab** — the Spectrum tab, the hand-over to Task setup, the viewer, the chart, the animation, and how an absent number is drawn | what a person sees and clicks |

**A student** reads § 1 (the calculation in one page, with the eight rules
in one line each), § 2 (the road), § 4 and § 5 (the two routes, with
pseudocode and pictures), then § 11 (worked examples), with § 12 (the
glossary) open beside them, and takes the science document for the
derivations. **A developer** reads § 2, § 3 (the parameters), § 6 (the result
file), § 7 (the invariants), § 8 (the pieces) and § 9 (validation and
tests), and checks the code against § 7. Words used before
they are defined — *kind*, *description*, *the pair*, *deck*, *phase*,
*rung*, *route* — are § 12's.

---

## 1. The calculation in one page

### 1.1 What a vibration calculation is

Near a geometry $R_0$, write every atom's displacement as one long vector $u$
(three numbers per atom). The energy is a quadratic bowl and the force is minus
its gradient — the many-coordinate form of Hooke's law:

$$
E(u) \approx E_0 + \tfrac12\,u^{\mathsf T} H\,u ,
\qquad
H_{I\alpha,J\beta} = \frac{\partial^2 E}{\partial R_{I\alpha}\,\partial R_{J\beta}}
\quad \text{(the Hessian)}
$$

$$
F = -\nabla E = -H\,u
$$

Moving one atom pushes on the others: that coupling IS the off-diagonal
Hessian.

Divide each entry by the square roots of the two atoms' masses and diagonalise:
each eigenvector is a **normal mode** — a pattern of atoms moving together at
one frequency $\omega = \sqrt{\lambda}$ — and the spectrum is the list of them. Six of the
eigenvectors of a free molecule are not vibrations (three slides, three turns;
five for a straight molecule), so they are removed before the diagonalisation.
Two more quantities ride on the modes: how strongly each absorbs or scatters
light (the **infrared** and **Raman** strengths, from how the dipole and the
polarizability change along the mode), and the harmonic **thermochemistry**
(zero-point energy, entropy, free energy) summed over them.

### 1.2 What holding atoms means

Hold some atoms — an anchor, a metal slab — and split the coordinates into free
$A$ and held $F$. Impose $u_F = 0$:

$$
\begin{pmatrix} F_A \\ F_F \end{pmatrix}
= -\begin{pmatrix} H_{AA} & H_{AF} \\ H_{FA} & H_{FF} \end{pmatrix}
\begin{pmatrix} u_A \\ 0 \end{pmatrix}
\quad\Longrightarrow\quad
F_A = -H_{AA}\,u_A , \qquad F_F = -H_{FA}\,u_A \neq 0
$$

Four consequences, each a rule in the science document:

1. **What is diagonalised is $H_{AA}$** — the free–free block of the Hessian of
   the *whole* system, with every held atom present in the energy. A held atom's
   displacement is zero; its interaction is not. This is the partial Hessian
   (PHVA) of Head, Li & Jensen and Besley [Head1997, LiJensen2002, Besley2008].
2. **Some eigenvectors of $H_{AA}$ are still not vibrations.** The free atoms can
   turn about one held atom, or about the line through two, at no cost. How
   many such motions survive is a **rank** computed from the geometry
   ([`science/normal-modes.md`](?doc=science/normal-modes.md) § 3.1 — six, five,
   three, one or zero, with two traps a table gets wrong), and they are
   removed **before** diagonalising (R3). With three held atoms not on one line,
   or any held atom in a cell that repeats along two or three axes, nothing
   survives and nothing is removed; in a wire, the turn about a line along its
   axis survives when every held atom lies on that line
   ([`science/normal-modes.md`](?doc=science/normal-modes.md) § 3.1a).
3. **Stationarity is asked of the free atoms only** (R5): $\nabla_A E = 0$. The
   held atoms carry the constraint force $-H_{FA}\,u_A$ by definition.
4. **One mass convention on every route** (§ 3.2 there): isotope-averaged
   masses (H = 1.008, not 1 — whole mass numbers move a stretch by 15 cm⁻¹),
   modes normalised $\sum_k m_k \lvert L_k\rvert^2 = 1$ in amu. Crossing the normalisations
   puts every infrared intensity out by 1823×.

**The eight rules of the science contract, one line each** — cited by number
throughout this document; the full statements and their reasons are
[`science/normal-modes.md`](?doc=science/normal-modes.md) § 6:

| rule | in one line |
|---|---|
| **R1** | the count of surviving whole-body motions is computed in one place, by a rank — never tabulated or branched on |
| **R2** | one formula for the mode count, $3\,N_{\mathrm{free}} - n_{\mathrm{rigid}}$, for every system; $3N - 6$ is the empty-held-set case |
| **R3** | project the surviving motions out, then diagonalise — on both engines, at the Γ point only |
| **R4** | what is reported is what is left: every mode in the file is a vibration, and no reader needs a filter |
| **R5** | stationarity is judged on the free atoms; held atoms carry the constraint force by definition |
| **R6** | a prediction that cannot match the run is not written: a stated count is R2's or the run's own list |
| **R7** | the person is told how many motions survive the hold and what they are, before paying for the run |
| **R8** | a cost claim is read from the code, and what the code cannot skip is stated beside it |

### 1.3 The two engines, and the one path after them

| | **PySCF** | **SIESTA** |
|---|---|---|
| suits | isolated molecules, small clusters | periodic slabs, surfaces, junctions |
| basis | Gaussian functions | numerical atomic orbitals |
| how it gets $H_{AA}$ | **analytic** second derivatives, for the free atoms (§ 4.4) | **central differences** of its analytic forces: nudge each free atom, read every force (§ 5) |
| frequencies + mode shapes | yes | yes |
| infrared / Raman strengths | yes (§ 4.6) | infrared from the run's charges, the free atoms' (§ 5.10 ②); Raman from the run's optical phase (§ 5.11), at a laser the person names after the run (§ 5.11 § 10) |
| thermochemistry | full RRHO (rigid-rotor harmonic-oscillator) for a free molecule; vibrational sums with atoms held | vibrational sums |
| per-mode electronic structure | yes (§ 4.8) | no |
| a gold electrode | must be faked as a finite cluster | its natural home — and the same pseudopotentials, orbitals and k-points as the transport step (§ 5.6) |

Only *how the block is obtained* differs. Everything after it is one function,
`spectra/normal_modes.py::vibrational_modes`, which both engines hand the same
things — the block, the masses, the geometry with its held set, and which
axes repeat (`axis_kind`, with the cell when one does) — and which returns the
modes with the surviving whole-body motions removed. The
PySCF deck imports it from `mb_pyscf.pyz`; the
SIESTA job's finish calls it beside the run (§ 5.5). There is no second path (R1–R4).

### 1.4 The smallest example, with real numbers

H₂ measured on a two-atom SIESTA force-constant run (2026-09-23): the bond's
force constant read from the `.FC` file is $k = 41.713\ \mathrm{eV}/\text{Å}^2$, $m = 1.008\ \mathrm{amu}$.

| | diagonalised | motions removed | modes | $\omega$ |
|---|---|---|---|---|
| both atoms free | the 6×6 block | 5 (three slides, two turns; the turn about the bond moves nothing) | 1 | $\sqrt{2k/m}$ = **4744 cm⁻¹** |
| one atom held | the free atom's 3×3 block, `[k]` along the bond | 2 (the free atom swinging about the held one) | 1 | $\sqrt{k/m}$ = **3355 cm⁻¹** |

*(The 2026-09-23 run of § 5.5, on the same unrelaxed bond, reported 3358 cm⁻¹:
the same mode from its own SCF and its own force constant, the fixture's from
a hand-set deck — one quantity, two SCF settings. On the relaxed bond the road
reports 3022, § 9.)* Holding one end lowers the stretch by exactly $\sqrt{2}$, because
the partner no longer recoils: the reduced mass is $m$ instead of `m/2`. Both numbers are
right for the question each asks — a constrained Hessian is a different
question, not a worse answer. The two swings of the free atom are the
surviving motions of point 2 above; without R3 they would be reported as two
modes near zero. [`science/normal-modes.md`](?doc=science/normal-modes.md)
§ 4b works the same example from the eigenvectors up.

---

## 2. The road — from a description to a result file

### 2.1 The whole road

```mermaid
flowchart LR
  M["Molbuilder tab<br/>build the structure,<br/>hold atoms in the viewer,<br/>Save to project (the pair)"] --> S["Spectrum tab<br/>load the structure, set what the calculation gives<br/>(once, for both engines), pick the engine on the strip<br/>(a periodic structure defaults to SIESTA) and set its own settings,<br/>read the live checks"]
  S -->|"Send to Task setup<br/>= the hand-over"| T["Task setup<br/>machine, the kind's ladder;<br/>Save writes task.json and job-request.json;<br/>the stage's tab prints the commands<br/>(--target when the CLI would refuse to guess)"]
  T -->|"prep task"| P["the deck<br/>PySCF: &lt;label&gt;_01_freq.py<br/>SIESTA, from a sorted copy: one stage, &lt;label&gt;_01_freq,<br/>its decks one per phase -- relax (box unticked), fc, optical (Compute Raman on)"]
  P -->|"launch task"| R["the run — the job writes the result itself<br/>PySCF: the script writes it<br/>SIESTA: the force-constant run leaves &lt;label&gt;.FC,<br/>then the finish (mb_vibration.pyz) derives the modes"]
  R --> A["&lt;label&gt;.spectra.json<br/>the one artifact,<br/>its data file .spectra.nc beside it"]
  A --> V["Results tab<br/>chart · modes table · animation ·<br/>electronic structure · thermochemistry"]
```

The CLI walks the same road without the browser:

```bash
molbuilder describe --structure P/structure/x.xyz --bundle P/spectrum/F \
    --engine pyscf|siesta --calculation vibration --name X
# SIESTA: its ranks and the cores per rank
molbuilder jobset prep task --bundle P/spectrum/F --target this \
    --np 2 --cpus-per-task 1
# PySCF: its threads alone -- a rank count (--np) is refused
molbuilder jobset prep task --bundle P/spectrum/F --target this \
    --cpus-per-task 2
molbuilder jobset launch task --bundle P/spectrum/F --mode direct --yes
```

`prep` states the launch shape — SIESTA's ranks and cores per rank, PySCF's
threads — on its line or in the job request's run card, or it refuses
(`placement.launch_refusal`, which also refuses a rank count for PySCF, an
engine that runs one process). On SIESTA the one stage `freq` is one run of points (§ 5.11): with the box
unticked its relaxation runs first, inside the run — one prep, one launch.
The measuring run — PySCF's one, SIESTA's `freq` — ends with
`<label>.spectra.json` in its attempt (§ 5.5 for SIESTA) — the launch, started in the background,
returns at once, and `jobset status` follows it; there is no step after it.

`molbuilder describe` refuses `--stage-strategy` for this kind (a *ladder* is a
description's list of stages, each a *rung* with its own parameter set; a
*tier* ladder — coarse, medium, tight — grades an optimisation's convergence,
and a vibration's ladder is its measurement, with the relaxation before it on
SIESTA when the box is unticked and, for a displacement sweep, more
force-constant stages, § 5.9) and any engine but the two named.

### 2.2 The description: the relaxation is the person's explicit choice

A vibration is an ordinary described job: `task.json` carries
`calculation: "vibration"`, the engine, and its ladder
(the pair's `ladder` in the kind table, `jobset/ladder.py::fresh_stages`;
[`engines/stages.md`](?doc=engines/stages.md)).
The parameters travel in `<label>.template.toml`, the catalogue narrowed to
the kind (§ 3) — **including the relaxation's convergence settings on both
engines**, shown and editable exactly as on the Structure-optimization tab,
with the kind's own recommended values, which are tight (§ 3.1).

**A harmonic analysis is only valid at a stationary point**, so the
relaxation is the measurement's precondition, and **whether it runs is the
person's explicit say** *(user rulings 2026-08-20, refined 2026-09-24: "this
is totally user's control and it is explicit")*, made with one box on both
engines, `already_relaxed`:

| the box | what the tool does, on either engine |
|---|---|
| **unticked** (the default) | the calculation **relaxes first**, at the template's convergence settings — recommended tight, a largest remaining force of about 0.01 eV/Å — and then takes the second derivatives at the relaxed geometry. On PySCF that is Phase 0 of the one script (§ 4.2); on SIESTA it is the **`relax` phase of the one run** (§ 5.11 § 1), the relaxed geometry written beside the force-constant call's deck as its coordinates by the run's own plan step (§ 5.11 § 3) |
| **ticked** | the person states the structure is already relaxed **at this level of theory**. Nothing is relaxed; the tool measures the forces at the starting geometry and, above the template's force tolerance, **warns in plain words that the frequencies will be off** — never refuses, because the statement is the person's to make. The hint beside the box says the same before the run is paid for. **And the structure keeps the engine's frame** when it was read back from a run: it is used as the force minimum on the grid it was found on, so it enters this calculation unmoved, where every other new calculation is centred ([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 6.0, *Entering a new calculation*; user, 2026-10-11) |

Why the warning is plain and the default is to relax *(measured 2026-09-24,
§ 9)*: the H₂ fixture at the experimental bond length, sent through the
SIESTA road unrelaxed, reported 3358 cm⁻¹ where the relaxed bond gives 3022 —
a tenth of the frequency — and the two relaxation tolerances 0.02 and
0.001 eV/Å differ by two wavenumbers. An unrelaxed structure is the one error
that looks like a result.

**How the tool answers the ticked box with numbers**: PySCF's deck checks
the gradient at the input geometry (§ 4.3); SIESTA's finish reads the
forces SIESTA evaluated at its FC step 0 (§ 5.5). Both judge the largest
absolute force component over the **free** atoms (R5) against the template's
own force tolerance — `geom_gmax` on PySCF, `relax_force_tol` on SIESTA — the
one the person set or left at the kind's recommendation; both write the
number and the verdict into the result, and the viewer shows them; above the
tolerance, the remedy is one text on both engines (§ 5.5).

**The structure can carry its own evidence** *(user direction 2026-09-24:
"if the info meta data is present, we should display it and check against
tolerance of calculation; if not present … we will just accept that but with
a warning/hint")*. A pair exported from the Results tab of a finished
relaxation carries `info.relaxation` — the run's engine, its force tolerance,
the largest force left on the atoms it moved, the atoms it held, and a
fingerprint of the geometry it describes
([`model/parse.md` § 5b.1](?doc=model/parse.md)) — beside `info.calculation`,
the level of theory the deck stated (on SIESTA). The vibration's gate reads
them on both engines (`validation/sidecar.py::check_relaxation_record`), and every finding
lands on the box's own card, so the record is displayed where the choice is
made; the Metadata pane shows the raw store.

| the box | the record | the finding |
|---|---|---|
| ticked | absent | the plain warning of the table above, and an info line that no record travels with this structure — the statement stands on its own and the finish measures it |
| ticked | present, for a different geometry (another frame of that run, or edited since — the fingerprint differs) | **warning**: the record does not vouch for these coordinates |
| any | edited by hand (`edited_by_hand`, a person's change on MolView's Metadata page — [`web/molview.md`](?doc=web/molview.md) § 8.4a) | an info line first: the record's values are the person's word, not the run's — then the findings below, read from those values |
| ticked | present, for these coordinates | the engine, the tolerance, the steps and the largest remaining force are shown; a different engine, a different level of theory (`info.calculation` against this form's basis, functional, mesh cutoff, electronic temperature, the k-point grid its deck will write, and the charge and spin it will carry, resolved), a largest force above **this calculation's** tolerance, or an atom the relaxation held left free here (§ 2.3a) is each a **warning** naming the number, the field or the atoms; within tolerance at the same level is an info line, and so is holding more atoms than the relaxation held (§ 2.3a) |
| unticked | present, for these coordinates, within this calculation's tolerance at the same level, holding every atom the relaxation held | an info line: the record already meets this calculation's criterion, so the box may be ticked and the relaxation skipped |
| unticked | anything else | the same facts as information; the calculation relaxes first regardless — the SIESTA run's `relax` phase, the PySCF deck's own Phase 0 |

Never a refusal: the record informs the person's explicit choice; it does not
make it. The PySCF deck's own `_optimized.xyz` pair records neither: the
relaxation record is the one reader's, written by the Results tab's export,
and a PySCF run's level of theory has no reader yet
([`pyscf.md`](?doc=engines/pyscf.md) § 2).

### 2.2a A structure relaxed under other settings — the force it shows, and what that force does *(user, 2026-10-28)*

**Why a relaxed structure shows a force here.** A force belongs to the
geometry *and* to the settings that compute it: the k-points, the mesh
cutoff, the reach of the basis orbitals (`PAO.EnergyShift`), the functional.
A relaxation leaves the atoms at rest under its own settings. The vibration
computes the forces again under its own (the reference step, § 2.2), and
where the two differ, the same coordinates are no longer at rest. Measured on
the AuBDTAu junction — the person's vibration of 2026-10-24, its 20 free atoms
the molecule and the eight gold atoms at its two contacts:

| | the relaxation | the vibration |
|---|---|---|
| k-points | 5×5×1 | 1×1×1 |
| `MeshCutoff` | 400 Ry | 300 Ry |
| `PAO.EnergyShift` | 0.005 Ry | 0.01 Ry |
| largest force on the free atoms, the same coordinates | 0.0047 eV/Å | 0.38 eV/Å |

The force sits at the contacts: 0.31–0.38 eV/Å on the gold atoms bonded to
sulfur and 0.26 eV/Å on each sulfur, all along z; at most 0.13 eV/Å on a
carbon and 0.15 eV/Å on a hydrogen. The gate names the settings that differ
before the run (§ 2.2, *a different level of theory*), and the finish reports
the force against the tolerance.

**What the force itself does to the force constants: nothing.** SIESTA keeps
the forces of the unmoved reference step and subtracts them from the forces
of every nudge (`Src/ofc.f90`), and the finish averages the two sides of each
nudge (`_two_sided_mean`, `parse/engines/siesta_fc.py`). The force constants
are the curvature of the energy at the geometry as given; the leftover force
is not in them.

**What the force says: how far the geometry is from rest under the
vibration's settings — and that is what moves the frequencies.** The
curvature is taken where the atoms are, not where the vibration's settings
would bring them to rest, and a curvature changes as the atoms move. Both
are sized from the same run's own files:

- *How far.* The run's force constants and its leftover force give the step
  to rest, $\Delta x = H^{-1}F$: the ring's C–C bonds change by at most
  0.001 Å, C–H by 0.003–0.004 Å, C–S by 0.010–0.012 Å, and Au–S by −0.02 to
  +0.09 Å; along the softest motions the whole molecule tilts and slides by up
  to 0.2 Å without changing a bond.
- *How much the frequencies move over that step.* The two sides of a nudge
  differ by how the curvature changes along it. From them, over the step
  along the stiff motions (every mode above 150 cm⁻¹; no atom moves more
  than 0.019 Å), every mode above 150 cm⁻¹ moves by −3.9 % to +1.6 %: the
  ring stretches at 1300–1530 cm⁻¹ by under 1 %, the C–H stretches by
  +1.3 to +1.6 % (+40 to +48 cm⁻¹). The one exception is a contact mode at
  327 cm⁻¹, by −11 %. Each mode keeps its shape (its overlap with itself
  0.75–1.00). The 30 modes below 150 cm⁻¹ — the gold, and the molecule's
  tilts — move by 0.6 cm⁻¹ in the median, but for the two softest (35 and
  52 cm⁻¹) the estimated change exceeds the curvature itself: they are
  fragile, and these numbers say nothing more about them. This is an estimate,
  not a run: the file holds the curvature's change along each nudged
  coordinate, not the cross terms among three different ones.

**Which modes are infrared- and Raman-active.** Which modes light sees is
set mostly by the shape of the molecule and of each mode, and neither
changes. The geometry is the one given — the BDT in it nearly centrosymmetric:
inverted through its centre, no atom misses by more than 0.07 Å — and the
mode shapes above hold. The heights are a separate matter: the infrared (from
the charges) and the Raman (from the optical calls) are computed under the
vibration's settings, and how much they move under the relaxation's has not
been measured.

**What is not measured — the settings' own effect.** Everything above
compares points under the vibration's settings. How far the curvature under
1×1×1 / 300 Ry / 0.01 Ry differs from the curvature under 5×5×1 / 400 Ry /
0.005 Ry at the same geometry is measured only by taking the force constants
under both. The leftover force shows where the two disagree: at the
gold–sulfur contacts, not inside the ring.

**For a frame set feeding transport** (§ 5.10 ③,
[`engines/transport.md`](?doc=engines/transport.md) § 2a.9): frame 0 is the
geometry as given, and the transport computes under its own settings. Where
those are the relaxation's — 5×5×1 / 400 Ry / 0.005 Ry on AuBDTAu — frame 0
is at rest for the transport, and relaxing first under the vibration's
settings would move it off that point. Whether to relax is the person's
choice, the box of § 2.2.

### 2.3 Held atoms travel with the structure, never as a form field

Which atoms are held is a fact about the **structure**: the `frozen_atoms`
region in its `.molstruct.json` half of the codec pair
([`model/structure-annotations.md`](?doc=model/structure-annotations.md)). Set
it in the viewer or load a structure that carries it; the Send button exports
the model in one read, so what is drawn held is what the calculation holds.
**Frozen means frozen through every phase** *(user, 2026-08-21)*: the PySCF
relaxation holds the same set (geomeTRIC's `$freeze` file, the optimisation
deck's own mechanism) and the Hessian is taken over the free atoms only; the
SIESTA deck writes the set into `Geometry.Constraints` and nudges the free
range only. No form field carries the held set: a form copy of a structure
fact could be edited into disagreement with the structure it describes. The
set is never second-guessed: nothing warns you off a choice you made on
purpose — the one finding about it is a fact the structure's own relaxation
record shows against it, an atom the relaxation held that this calculation
frees (§ 2.3a). What the run **says** about the choice is the point — the regime, the
motions removed, the Methods sentence (§ 4.10, § 6).

### 2.3a Holding more for the spectrum than for the relaxation — the label, and the record *(user, 2026-10-14)*

**The common road.** A junction is relaxed with its electrode blocks held and
every atom between them free; its relaxed geometry is exported from the
Results tab; and before the spectrum the person holds **more** — everything but
the molecule in the gap and a few surface metal atoms — and describes the
vibration with the box ticked. The Hessian is then taken over the smaller
region, with the rest fixed: a partial Hessian
([`science/normal-modes.md`](?doc=science/normal-modes.md) § 1). Holding more
is a choice with a cost the person weighs: the clamped neighbours stiffen the
contact modes ([`science/normal-modes.md`](?doc=science/normal-modes.md)
§ 4c.8).

**Two stores, and neither is the other.**

| | where | written by | changed by |
|---|---|---|---|
| **`frozen_atoms`** — the atoms **this calculation** holds | the structure's `regions`, the one label store ([`model/structure-annotations.md`](?doc=model/structure-annotations.md)); every label lives there, and nowhere else | the person, in the viewer | the person, any time — it is what each calculation reads |
| **`held_atom_keys`** — the atoms **the relaxation** held | the structure's `info.relaxation` record ([`model/parse.md`](?doc=model/parse.md) § 5b.1), beside the relaxation's steps, forces and verdict | the relaxation run, read back from its output when the structure is exported from it | nobody — a person may edit the record on MolView's Metadata page, which stamps it `edited_by_hand`, and the check then says whose word it is |

The record is history, not a label: nothing is held because of it. It names
the atoms by element and position (`Structure.geometry_lines`), never by an
index, so a reordering does not break it; changing the labels does not change
it; and its geometry fingerprint says whether the coordinates are still the
ones it describes (§ 2.2).

**The comparison** — at every vibration's gate (`check_relaxation_record`):

| the held sets | the finding |
|---|---|
| the same atoms | none |
| every atom the relaxation held is held here, and more | **information**: every atom this calculation moves was free, and balanced, in the relaxation — the partial Hessian over fewer atoms |
| an atom the relaxation held is **free** here | a **warning** when the box is ticked, naming the atoms — their forces were never balanced, so the geometry is not stationary for them; information when unticked, since the ladder relaxes this set first |

The last row is not on the common road. It is an atom the relaxation held let
go for the spectrum — the electrode's top layer, say, the gold the sulfur
binds to — or a structure relaxed elsewhere with a larger held set. Holding
more never asks for it: **the force judgment stays valid**, because the
record's largest force over the relaxation's free atoms bounds the largest
over this calculation's fewer free atoms. A structure with no relaxation
record has nothing to compare, and nothing is said.

**The result states what this calculation held** (§ 6.10.1): its
structure's `frozen_atoms` is the set the Hessian held. The record of what
the earlier relaxation held stays with the structure it came in on — the
result's `info` keeps none of the input's run records — so the comparison is
said at the gate, above, and only there. A SIESTA run's own `relax` call
rides the result whole (`relaxation.record`, § 6.2), and it held this
calculation's set (below). A transport calculation built from the result
needs only every electrode atom among the held ([`engines/transport.md`](?doc=engines/transport.md)
§ 1.1, Step 0, *what transport asks of the held set*).

**Within one calculation the held set is one.** Every stage of a ladder is
prepared from the calculation's one structure, which its description pins
(its fingerprint, [`engines/stages.md`](?doc=engines/stages.md) § 6.3): a
structure edited after it was described is refused at prep, so every stage
of the ladder holds the same atoms and lists them in one order, and within
the run the `relax` call's density is always in the force-constant call's
order (*user, 2026-10-14*).

### 2.4 Where results land — `spectrum/`

A vibration's topic is `spectrum/` — the kind table's `topic` for it, so
every new project lays the folder down
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5) —
whichever engine runs it and whichever results it asks: frequencies and
thermochemistry alone land there as infrared and Raman do. A person may
still put one under another topic; nothing moves or refuses a calculation by
its folder. There is no `frequency` calculation kind and no `frequency/`
topic.

---

## 3. The parameters

### 3.1 One catalogue, narrowed to the kind

Every parameter of every calculation lives in the one catalogue
(`molbuilder/data/catalogue.template.toml`;
[`engines/template.md`](?doc=engines/template.md)). An item declares which
engines it applies to (`engines`, absent = all) and which calculation kinds
select it (`calculations`, absent = every kind — § 6.3 there). The vibration
template, the Spectrum tab's form (`GET /api/build/schema/common?calculation=vibration&surface=state`,
the charge and spin both engines share, `GET /api/build/schema/common?calculation=vibration`,
the other settings they share, and `GET /api/build/schema/<engine>?calculation=vibration&surface=own`,
each engine's own) and the deck's own item lines are all the same narrowing of the same file, so
a parameter is defined once and rendered the same everywhere.

**Three kinds of item, and how each is shown** *(user, 2026-09-28: "there are
parameters that are only available for pyscf, and parameters that are engine
neutral. so you need to make this correct"; "we know that there are limits of
all engines, and the options and presentation just need to be clear about
that")*:

| kind | the items | on the forms | in the result |
|---|---|---|---|
| **one meaning on both engines** | `already_relaxed`, `compute_ir`, `compute_raman`, `raman_modes`, `raman_freq_min_cm1`, `raman_freq_max_cm1`, `net_charge`, `spin_treatment`, `unpaired_electrons`, `temperature_K` | drawn **once**, before the engine is chosen — the charge and spin in the chemistry card, the rest under *The calculation* ([`engines/template.md`](?doc=engines/template.md) § 6.2a); one default on both engines; both routes honour each — *Raman for* is SIESTA's to apply, and on PySCF, whose sweep gives every mode at once, the settings gate and the deck say a range narrows nothing | `thermo.temperature_K` and `relaxation.already_relaxed` in both results; the routes a result took (`ir_route`, `raman_route`); the charge and spin as resolved in PySCF's `electronic_state` block — a SIESTA result does not record its deck's state |
| **one idea, each engine's own setting** | the relaxation's criteria (`geom_*` on PySCF, `relax_*` on SIESTA — two optimisers), the SCF machinery, the basis, the functional | each form shows its own | each engine's own record |
| **a capability one route has** | PySCF's probe — `es_n_homo_below`, `es_n_lumo_above`, `probe_temperature_K`, `probe_nodes` — and the gas-phase pressure `pressure_atm`; SIESTA's `fc_displacement`, its optical items (`optical_*`, § 5.11 § 9) and its Raman step (`raman_step`, `raman_step_zero_point_fraction`, § 5.11 § 9). **The probe's mode selector** — `es_mode_selection`, `es_explicit_indices`, `freq_min_cm1`, `freq_max_cm1` — is PySCF's alone: the modes the orbital probe looks at, not tied to Raman — one meaning per setting *(the user, 2026-10-27)* | only that engine's form | the other route's file has no switch for it in its `config`, so the viewer reads the absence **by role** and says *not computed on this route* — it never asks a person to set an item that route does not have ([`web/spectra.md`](?doc=web/spectra.md) § 9b.3) |

**The vibration-only items**:

| item | engine | what it reaches | default | note |
|---|---|---|---|---|
| `already_relaxed` | both | the person's explicit say (§ 2.2). Unticked: PySCF runs Phase 0, SIESTA's run relaxes first, its `relax` call (§ 5.11). Ticked: nothing is relaxed; the forces at the starting geometry are measured against the template's force tolerance and a plain warning says the frequencies will be off when they fail | `false` | never refused; the hint beside the box carries the same warning |
| `compute_raman` | both | PySCF: `COMPUTE_RAMAN` — the polarizability sweep (§ 4.6), every mode at once. SIESTA: the optical phase — SIESTA's optical calculation at the equilibrium and at $\pm\delta Q$ along each mode *Raman for* picks (§ 5.11 § 9) | `false` | the expensive one: on PySCF $6\,N_{\mathrm{free}} + 1$ extra SCFs, each with a response calculation — the one more for the polarizability at the equilibrium (§ 4.6); on SIESTA $1 + 2N$ single points with their optical calculation, $N$ the modes picked |
| `raman_modes` | both | *Raman for*: `all` every mode, `range` the modes whose frequency lies in `raman_freq_min_cm1`–`raman_freq_max_cm1` — SIESTA's optical calls (`select_modes`); on PySCF nothing, its sweep gives every mode | `all` | live while `compute_raman` is on (`active_when`); a range is the one choice that can be made before the run, since a chemist knows where the bands are — no list of mode numbers, before there are modes to number. `range` with neither bound is refused at prep, a range stated nowhere; on PySCF `range` is said to narrow nothing |
| `raman_freq_min_cm1` · `raman_freq_max_cm1` | both | the range `range` keeps, either bound blank for none | unset | live under `range` with Raman on; with Raman on and a range asked, a minimum above the maximum is refused at prep — two ends that conflict |
| `compute_ir` | both | PySCF: `COMPUTE_IR` — dipole derivatives (§ 4.6). SIESTA: every atom's Hirshfeld and Voronoi charge at every force-constant step (`Charge.Hirshfeld`, `Charge.Voronoi`), from which the free atoms' infrared is derived after the run (§ 5.10 ②) | `true` | on PySCF nearly free when it is the only strength asked for and no atom is held, otherwise its own dipole sweep or the Raman sweep's; on SIESTA a grid integration per step, no extra SCF |
| `temperature_K` | both | the thermochemistry's temperature (§ 4.7): `THERMO_T_K` in the PySCF deck; on SIESTA the deck's `vibration` block, which the finish sums at (§ 5.3, § 5.5) | 298.15 K | greater than 0 by rule, on both engines — PySCF's thermochemistry divides by kT, and what 0 K would leave on the harmonic sums, the zero-point energy, every record carries at any temperature (`template.md` § 5.3) |
| `pressure_atm` | pyscf | `THERMO_P_ATM` — the pressure of the gas-phase translational term, which only the full RRHO regime has (PySCF, nothing held; § 4.7) | 1 atm | not on SIESTA's form: no SIESTA result has a translational term for it to enter. With atoms held it enters nothing either, and a value other than the default is **warned about** — kept on the form, so the form's shape does not follow the structure *(user, 2026-09-28)*; greater than 0 by rule — its entropy takes a logarithm of kT/P (`template.md` § 5.3) |
| `probe_temperature_K` | pyscf | `PROBE_TEMPERATURE_K` — the temperature of the thermal state whose nodes the probe computes at (§ 4.8, § 6.11 § 4) | 298.15 K | 0 K and up: at 0 K the state is the zero-point motion. `jobset migrate` writes it from `temperature_K` for a description written before 2.89.0 (§ 6.11 § 9 item 1) |
| `probe_nodes` | pyscf | `PROBE_NODES` — how many nodes of that state's rule the probe computes at (§ 4.8) | 3 | 3, 5 or 7 (`vibration.OFFERED_NODES`, the frame-set doors' counts too): each mode costs one SCF fewer than its nodes, node 0 being the equilibrium SCF |
| `es_mode_selection` | pyscf | `ES_MODE_SELECTION` — which modes get the probe (§ 4.8) | `skip` | three choices — `skip` · `all` · `explicit`; none ranks modes by Raman activity (§ 4.8 says why) |
| `es_explicit_indices` | pyscf | the list for `explicit` — mode numbers from an earlier run of the same structure | `""` | 1-based, `"3, 7, 12"` or `"3-7, 12"`; one format, read by one reader, `PySCFConfig.explicit_modes` — the atom index list's grammar (`selection.parse_index_list`), sorted, each mode once — for the deck's constant, the Methods count and the selector; text it cannot read (`"0, 2"`, `"3,,4"`) is refused at `prep`, before a deck is written |
| `freq_min_cm1` · `freq_max_cm1` | pyscf | the window `all` filters by | unset | `skip` selects nothing; ignored by `explicit` — naming a mode is saying *that one* — so the form **greys out** the window outside `all`, as it greys out the explicit list outside `explicit` — each field's `active_when` *(user, 2026-09-28)* |
| `es_n_homo_below` · `es_n_lumo_above` | pyscf | the orbital window recorded at each node | 5 · 5 | record size, not cost |
| `net_charge` | both | `NetCharge` / `gto.M(charge=)` | auto | shared with every kind; resolved once by the electronic state (a stated value wins, 0 included; else the charge of the run the structure came out of; else the phosphate rule — one negative charge per nucleic-acid backbone phosphate, [`model/chemistry.md`](?doc=model/chemistry.md); [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2a) |
| `fc_displacement` | siesta | `FC.Displacement` — the nudge of the force-constant run (§ 5.3) | 0.04 Bohr (0.0212 Å) | range 0.005–0.2 Bohr; smaller pushes the force difference toward the SCF noise floor, larger picks up anharmonic terms; greater than 0 by rule — SIESTA divides each force difference by it (`ofc.f90`, `template.md` § 5.3) |
| `relax_type` · `relax_steps` · `relax_force_tol` · `relax_max_displ` | siesta | the relaxation phase's driver, step cap, force tolerance and largest step (§ 5.11 § 9) — the same items the optimization kind shows; the driver offers the three relaxers only, CG · Broyden · FIRE (`offered`, [`template.md`](?doc=engines/template.md) § 6.3a): `none` relaxes nothing | the kind's **recommended** values are the tight tier: Broyden, 100 steps, **0.01 eV/Å**, 0.02 Å (`recommended = { vibration = … }` in the catalogue, [`engines/template.md`](?doc=engines/template.md) § 6.3a) | editable like every other item; the tolerance is also the yardstick the finish judges the reference geometry by (§ 5.5) |
| `write_hs` | siesta | `SaveHS` — every phase's `<label>.HSX`, the Hamiltonian and overlap at the end of each SCF | the kind's **recommended** value is **off** (`recommended = { vibration = false }`); SIESTA's own and every other kind's is on | nothing of a vibration reads an `.HSX`: the force-constant call's holds the last geometry it nudged (SIESTA writes it after every step, `final_H_f_stress.F`), an optical call's a structure pushed along a mode — 53 MB a call on a 312-atom gold junction, 6.4 GB over 121 optical calls, which a warm relaunch copies again (§ 5.11 § 6) *(the user, 2026-10-28)*. On, the relax call's is the relaxed structure's, for bands or DOS without another SCF |
| `geom_gmax` · `geom_grms` · `geom_dmax` · `geom_drms` · `geom_etol` · `geom_max_steps` | pyscf | Phase 0's geomeTRIC criteria (§ 4.2) — the optimization kind's own items | the kind's **recommended** values are the tight tier: `geom_gmax` **2·10⁻⁴ Eh/Bohr** (0.010 eV/Å), `geom_grms` 1·10⁻⁴, `geom_dmax` 1·10⁻³ Å, `geom_drms` 5·10⁻⁴ Å, `geom_etol` 1·10⁻⁶ Eh, 100 steps | the general default stays the medium tier for an optimization; the vibration kind recommends tight because a frequency deserves a real stationary point |

**Where each item sits on the form — by the result it is for** *(2026-10-27;
[`engines/template.md`](?doc=engines/template.md) § 6.2a)*. The vibration
lists its results, and a setting for one of them is drawn in that result's
card, the cards in the order a person decides them, before the method's:

| card | settings both engines share — drawn once | PySCF's own | SIESTA's own |
|---|---|---|---|
| **Frequencies and mode shapes** — relax first, then the modes | `already_relaxed` | geomeTRIC's criteria (`geom_gmax`, `geom_grms`, `geom_dmax`, `geom_drms`, `geom_etol`), `geom_max_steps`, `on_nonconvergence`, `geom_continue_retries` | `relax_type`, `relax_steps`, `relax_max_displ`, `relax_force_tol`, `fc_displacement` |
| **Infrared** | `compute_ir` | — | — |
| **Raman** | `compute_raman`, `raman_modes`, `raman_freq_min_cm1`, `raman_freq_max_cm1` | — | `optical_direction`, `optical_mesh`, `optical_broaden`, `optical_energy_max`, `optical_bands`, `raman_step`, `raman_step_zero_point_fraction` |
| **Thermochemistry** | `temperature_K` | `pressure_atm` | — |
| **Orbital energies along a mode** | — | `es_mode_selection`, `es_explicit_indices`, `freq_min_cm1`, `freq_max_cm1`, `probe_temperature_K`, `probe_nodes`, `es_n_homo_below`, `es_n_lumo_above` | — |

**A setting that takes effect only under another's value is greyed out
otherwise**, by its declaration (`active_when`,
[`engines/template.md`](?doc=engines/template.md) § 5): *Raman for* and
SIESTA's optical settings and Raman step while *Compute Raman* is off, the
range's ends outside *Modes in a frequency range*, *Zero-point fraction*
outside *A fraction of each mode's zero-point width*; PySCF's probe — its temperature, its
nodes and its orbital window — under `skip`, its list outside `explicit`, its window
outside `all`. The settings gate says a value given there enters nothing.

Every other setting keeps its `group`'s card — *Run profile*, *Convergence
targets*, *Compute & budget*, *Output files* — the shared ones drawn once
(`net_charge`, `spin_treatment`, `unpaired_electrons` in *Run profile*, in
the chemistry card; `verbose_comments`, `write_molwatch_log` in *Output
files*, with the results under *The calculation*), each engine's own under
its name (*SIESTA · Run profile*). Nothing about a
setting's value changes with its card: the template, the description and
every deck are what they were. `group` still decides that *vary per stage*
starts ticked on Task setup for the `stage` items and that the run-card
settings stay off this form.

**The engine is not an item.** Which program runs a described job is the
description's `engine` (`task.json`), chosen on the Spectrum tab's engine
strip the way the Structure-optimization tab has always chosen it, carried by
the hand-over, refused by `molbuilder describe` for anything but the two engines.
There is no `engine` form item: the engine is not a parameter of the deck.

> **The electronic state is inherited, and a PySCF vibration is restricted**
> *(decided 2026-09-25 and 2026-09-29; the catalogue's `offered` table for
> `spin_treatment`)*: a
> vibration built from a relaxed structure defaults to that relaxation's charge
> and spin, and a difference is warned; a PySCF vibration offers `restricted`
> alone — restricted-open has no analytic ROHF/ROKS Hessian to take, and
> unrestricted waits for the spectrum record's two spin channels (PS-C2: the
> orbital block is written one channel wide)
> ([`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) §§ 2a.2 ES7,
> 2a.3).

**The items the vibration shares with the optimization kind** — method, functional, basis, the spin treatment and count, dispersion, density
fitting, the implicit solvent (`solvent`, PCM — included in full on the
frequencies-only route, § 4.6), the SCF machinery, the
geometry-convergence criteria (`geom_gmax` family, whose values for this
kind are the tight tier through the catalogue's `recommended` key — the row
above), the relaxation's workflow knobs
(`on_nonconvergence`, `geom_max_steps`, `geom_continue_retries`,
`write_trajectory`, `write_molwatch_log`, `save_initial_xyz`,
`save_optimized_xyz` — § 4.2 says what each does here), the execution category
(threads, memory, GPU, `mpi_np`) — are the catalogue's ordinary rows, selected
into the vibration template with the kind's defaults; those one row serves on
both engines (the charge and spin, the output switches) are drawn once, in the
parts both engines share (above).

**Why infrared is on by default and Raman off, on both engines** *(the user,
2026-10-27: "both engine should share the same meaning and default
behavior")*: the infrared is the cheap result on both — PySCF's analytic
derivative costs about a seventh of the Hessian with no atom held, SIESTA's
charges a grid integration per step; with atoms held PySCF takes the dipole
at small pushes of each free atom instead, 6 whole-system SCFs per free atom,
and the settings gate says how many before the run (§ 3.3) — and Raman the
expensive one on both:
PySCF's polarizability sweep, SIESTA's optical calculations. One default on
both engines means a description reads the same whichever engine runs it.
**Ticked, Raman is for every mode on both engines** — *Raman for* starts at
*All modes* — so ticking it alone gives the same result whichever engine
runs; a frequency range is SIESTA's way to spend less, chosen from chemistry
before any calculation *(the user, 2026-10-27: "i think that should be by
default")*. A frequencies-only run turns both off; a solvated PySCF run must (§ 4.6). Their meaning is
[`engines/pyscf.md`](?doc=engines/pyscf.md) and
[`engines/siesta.md`](?doc=engines/siesta.md); the SCF knobs reach every mean
field the PySCF deck builds through one generated dresser (§ 4.3).

**Items the kind does NOT show, and why:** `restart` on a force-constant rung
(its start state is the kind's own, § 5.3; the `relax` phase reads it,
§ 5.11 § 3, and offers it; the PySCF deck carries no deck-level restart state);
no held-set field (the structure carries it, § 2.3); and **no "how many
layers should move" question**: the structure already carries the answer,
and comparing two freeze depths is two structures and two runs, which works
today (§ 11). The tool computes what it
is given and asks nothing new.

### 3.2 The honesty gate

A form that shows a knob the calculation ignores is a lie *(user, 2026-08-21)*.
`tests/test_every_form_field_reaches_the_deck.py` prepares the deck once per
offered parameter with a different, legal value and requires what the engine
runs to change; a parameter whose effect is real and elsewhere sits on an
explicit list beside it, each row naming why. The kind validator refuses by name
what the deck cannot honour (`validation/spectra.py`).

### 3.3 What the person is told before paying for the run

The live checks on the Spectrum tab and the settings gate at `prep` run the same
function, `validation.validate(struct, cfg, calculation="vibration")`, which
dispatches on the config class — `spectra_render_checks` for PySCF,
`siesta_vibration_checks` for SIESTA — and **refuses any other class by name**
rather than returning an empty verdict (an empty list reads as *checked,
nothing found* on every surface — the silent skip that finding **F4** of
[`science/validation.md`](?doc=science/validation.md) forbids: derived facts
are derived server-side, inside the one gate). Both say, from the one rank
rule: how many atoms are held, how many whole-body motions survive and will
be removed, and how many modes will be reported (R7) — counted on the axes the
engine computes with (`cell.engine_axis_kinds`,
[`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 2.1),
which on PySCF are a cluster's whatever the structure's: the count the deck
removes, the one its Methods paragraph states. PySCF's adds the
finite-difference checks and the cost of what was ticked — the probe's an SCF
at every node but the middle one, per mode (the
parity of the electron count is the electronic state's, asked for every engine), stated from what the code does (R8); SIESTA's
checks are § 5.8. **A structure with a repeating axis is computed as an
isolated cluster, and the check says so** — PySCF builds a molecule in free
space, so the periodicity is not respected (`cell.periodic_in_gas_phase`, the
engine's one note for every PySCF calculation). A note, not a refusal *(user,
2026-09-29: "just note that periodicity will not be respected in pySCF")*: the script's harmonic analysis removes the motions
of the free cluster it computes, so the result agrees with itself, and whether
a cluster is what the person means is theirs to judge.

---

## 4. The PySCF route — the generated script, phase by phase

The deck is a Python script generated by `pyscf/vibration_deck.py` (the
composer) from blocks in `pyscf/vibration_emitters.py`, through the same seam
every deck uses — `pyscf.input.spec_for(struct, cfg, calculation="vibration")`
→ `script_emit.prepare_deck` ([`execution/script-preparation.md`](?doc=execution/script-preparation.md)
§ 4). It runs in the `molbuilder-pySCF` env, where molbuilder is not installed,
and no molbuilder function is copied into it: the relaxation, the HOMO rule and
its orbital window, the Hessian rule, the harmonic path and the steps after it
(the wavenumbers, the display form, the thermochemistry and its grid), the
imaginary flag and the projection of a derivative onto a mode
(`is_imaginary`, `projected_on_mode`, § 6.11 § 2), the
infrared strength, the structure the result states, the result's record, its
writer and its scrub, the mode selector (§ 4.8), the probe's state, its
nodes, each node's geometry, the outer nodes' largest move and each
orbital's partner by overlap (`probe_state`, `probe_rule`, `mode_over_atoms`,
`displaced`, `largest_move`, `orbital_match`; § 4.8), the run's one clock
(`runrecord.stamp`), the progress-log writer and the structure codec it
imports from `mb_pyscf.pyz`
beside it ([`engines/pyscf.md`](?doc=engines/pyscf.md) § 3 lists what stays
written as text). It writes `<label>.spectra.json` beside itself after every
phase.

### 4.1 The script, top to bottom

```text
# constants from the description: JOB, ATOMS, ELEMENTS, N_ATOMS, FROZEN_INDICES_USER
# (the held set as the structure gave it) → FROZEN_ATOM_IDXS / FREE_ATOM_IDXS,
# AXIS_KIND (the axes gto.M computes on: a cluster's, cell.engine_axis_kinds),
# ALREADY_RELAXED, the _GEOM_* criteria and _ON_NONCONVERGENCE (the optimization
# deck's names, `pyscf.layout`), THERMO_T_K, THERMO_P_ATM, COMPUTE_IR,
# COMPUTE_RAMAN, RAMAN_FD_STEP_ANG, PROBE_TEMPERATURE_K, PROBE_NODES,
# ES_MODE_SELECTION, ...
# from mb_pyscf.pyz, imported as _mb_<name>: relax, homo_index, mo_window,
# dipole_derivatives, orbital_match, as_numpy, equilibrium_structure,
# vibrational_modes, probe_state, probe_rule, mode_over_atoms, displaced,
# largest_move, is_imaginary, projected_on_mode,
# signed_omega, frequencies_cm1, display_form, free_block, thermo_temperatures,
# vibrational_only_thermo, ir_strength_km_mol,
# write_spectra_payload, finite_or_none, SpectraResults, ModeData,
# ModeElectronicStructure, equilibrium_block, relaxation_block,
# removed_motions_of, thermo_block,
# select_modes, stop_if_past_wall,
# wall_deadline, stamp, AtomIndexMap, MolwatchEmitter, StructureCodec, and
# the constants module — each from its one home

mol = gto.M(atoms = EVERY atom, held ones included; basis, charge, spin, ...)
_mb_configure_scf / _mb_configure_theory   # the generated dressers (§ 4.3)
state = SpectraResults(schema_version=SCHEMA_VERSION, engine='pyscf', phases empty, ...).to_dict(); write the artifact

# Phase 0 — relaxation (§ 4.2)
if not ALREADY_RELAXED:
    mol = geomeTRIC(build_mf(mol), freeze = FROZEN_ATOM_IDXS).run()   # the free atoms relax
COORDS_EQ_ANG = mol.atom_coords(unit='Angstrom')                     # the Hessian's geometry

# Phase 1 — the equilibrium SCF (§ 4.3)
mf = build_mf(COORDS_EQ_ANG).run();  E_eq, MO_ENERGIES_EQ, HOMO_IDX
if ALREADY_RELAXED:
    check  max|F_a| over a ∈ FREE  <  _GEOM_GMAX   # R5 — warns with the numbers, never refuses

# Phase 2 — the Hessian and the one harmonic path (§ 4.4, § 4.5)
HESS, DMU_DR, IR_ROUTE = dipole_derivatives(mf_for_hess, FREE_ATOM_IDXS, want_analytic_ir)
λ, L, patterns = vibrational_modes(HESS, MASSES_AMU, COORDS_EQ_ANG, FROZEN_ATOM_IDXS, axis_kind)
                                   # cell= is optional and omitted: an isolated molecule
FREQ_CM1 = sign(λ)·√|λ|·5140.487 ;  state['modes'] (ModeData), state['removed_motions'] (removed_motions_of)
state['hessian_eh_per_bohr2'] = free_block(HESS, FREE_ATOM_IDXS)   # the force constants, as handed to the path (§ 6.2)

# thermochemistry (§ 4.7)
state['thermo'] = RRHO (nothing held) | vibrational sums above E_eq (atoms held), headline + grid

# Phase 3 — intensities (§ 4.6)
Raman: for each free Cartesian coordinate, ±RAMAN_FD_STEP_ANG: SCF + analytic polarizability
       (and the dipole, read for free) → dα/dR, dμ/dR → per-mode activities and intensities;
       then one more at the equilibrium → equilibrium.polarizability_ang3, in Å³ (§ 6.4)
IR alone: analytic dμ/dR from the Hessian's own response (no atom held), else the dipole sweep

# Phase 4 — per-mode electronic structure (§ 4.8)
for each selected mode: an SCF at each node of its thermal state at PROBE_TEMPERATURE_K
  (three: 0, ±√3·σ(T)), node 0 the equilibrium's → the orbital window around HOMO/LUMO
  at each, and each orbital's match across the geometries; a node that fails is recorded

write the artifact; print the summary
```

*(Every name above is explained in § 4.2–§ 4.10; a first reading can skip the
listing and return to it.)* Every construction site of a mean field calls the same generated
`_mb_configure_scf(mf)` and `_mb_configure_theory(mf)` —
[`engines/pyscf.md`](?doc=engines/pyscf.md) § 7a: the framework never spells an
SCF knob twice, and a deck that builds many mean fields (equilibrium,
displaced points, relaxation) inherits one definition with N call sites.

### 4.2 Phase 0 — the relaxation, the measurement's precondition

`geomeTRIC` runs in-process before the equilibrium SCF, on the free atoms,
with the held set written to its `$freeze` constraints file exactly as the
optimisation deck does. It is a **tracked phase**: `phase_relaxation` goes
`empty → running → complete`, and every step writes the artifact with the step
count and the current largest force, so the viewer's chip shows convergence
ticking down *(user, 2026-08-20: a silent gap while geomeTRIC works, likely the
longest part of the run, would betray "the viewer tracks all the steps")*.
When it ends, the phase records `relaxation.converged` — the judged force at
the geometry it reached (the free atoms' largest component, R5) against
`geom_gmax`, the one meaning that key has on every route (§ 4.3, § 5.5) —
while geomeTRIC's own verdict, all of its criteria, is what decides the
policy below.

What the phase honours from the description: the convergence criteria
(`geom_gmax`, `geom_grms`, `geom_dmax`, `geom_drms`, `geom_etol`,
`geom_max_steps` — the tight tier at the kind's recommendation, § 3.1), `on_nonconvergence`
(**this** is the phase that policy governs, through the one relaxation function
the optimisation deck relaxes with — [`pyscf.md` § 3](?doc=engines/pyscf.md),
which asks geomeTRIC whether it converged rather than assuming it: `halt` stops
the run before the Hessian; `continue` re-enters from the geometry reached, up to
the retry budget; `proceed` takes that geometry, with a warning that geomeTRIC's
criteria were not met beside `converged`, the judged force's verdict above),
`write_trajectory` (geomeTRIC's streaming XYZ), `write_molwatch_log` (the same
live-watch hooks the optimisation deck emits), `save_initial_xyz` /
`save_optimized_xyz` (`<job>_initial.xyz`, `<job>_optimized.xyz`, written as
**pairs**, geometry plus `.molstruct.json`, through the codec — a bare `.xyz`
carries no labels, no cell and no identity). The optimizer is geomeTRIC, the
engine's one ([`pyscf.md`](?doc=engines/pyscf.md) § 3).

`already_relaxed = true` skips the optimiser, and the phase is **`not
requested`** from the first write, as on SIESTA (§ 4.9): nothing was relaxed
here; the gradient check of § 4.3 carries the number the assertion is judged
by. The rule for what to freeze: the set held for the
spectrum should contain every atom held for the relaxation that produced
the geometry — holding *more* for the spectrum is always safe, holding *less*
puts the free atoms off a stationary point in the very subspace that is
diagonalised.

**The geometry in the file is the geometry the Hessian is taken at** —
`COORDS_EQ_ANG`, rebound by this phase — so the eigenvectors and the
coordinates of the result's `structure` (§ 6.10.1) belong to the same geometry.

### 4.3 Phase 1 — the equilibrium SCF, and the check on the geometry

One whole-system SCF at `COORDS_EQ_ANG`, the held atoms present, on the mean
field the dresser configured (chkfile written; built on gpu4pyscf's class when
the GPU probe at the run's start found the device
([`engines/pyscf.md`](?doc=engines/pyscf.md) § 2a); `newton()` when
`scf_soscf` is on). It **halts unconditionally**
on non-convergence: this density feeds the Hessian, every intensity and the
thermochemistry, so no policy makes it optional.

It records the **equilibrium block**: `scf_energy_eh` (the SCF's return value,
stored as is), `mo_energies_eh` (a non-finite entry written as null by
`spectra.results.finite_or_none`) and `homo_idx` (derived by `homo_index`: sum the
two spin channels of a 2-D `mo_occ`, take the highest index with occupancy
above 0.5 — a rule with a branch whose failure would be silent and would
affect only open-shell work, which is why it is a function the deck imports,
so one implementation runs and is tested), plus the masses
the modes are weighted by, `masses_amu`; the geometry is the structure's,
below.

**The stationarity check (R5)**, run when `already_relaxed` is ticked, takes
the SCF's nuclear gradient and judges
the largest absolute force component **over the free atoms** against the
template's own `geom_gmax` — 2·10⁻⁴ Eh/Bohr at the kind's recommendation —
the one rule both routes judge by (§ 2.2; SIESTA's finish judges the same
quantity against `relax_force_tol`, § 5.5),
recording it as `relaxation.max_force_eh_bohr` and the all-atom figure beside
it as `max_force_all_atoms_eh_bohr`, and the verdict as `relaxation.converged`
— the key the relaxation phase sets from the force at the geometry it reached
(§ 4.2) and SIESTA's finish from its reference step (§ 5.5), so it means one
thing on every route: the judged force within this calculation's criterion — the keys say their unit. Measured
2026-09-22, why the free-atom rule matters: water with O and one H held,
relaxed to the deck's own criterion, reads 3.35·10⁻² over all atoms against
7.01·10⁻⁵ on the free ones; CO₂ with both O held 7.2·10⁻² against
3.9·10⁻¹⁴. Judging every atom would warn on four of five correct
constrained minima.

**The structure the result states** (`structure`, § 6.10.1) is built at the
equilibrium write: the geometry the Hessian is taken at with the run's own
sidecar payload applied whole (`_MB_SIDECAR`, through
`molstruct.apply_to_structure` — `spectra.pyscf_vibration.equilibrium_structure`,
imported from `mb_pyscf.pyz`).

### 4.4 Phase 2 — the Hessian over the free atoms

**The rule** (R8): with atoms held, second derivatives are computed **for the
free atoms only**, and the run says so (`hessian_scope = 'free'`,
`n_atoms_in_hessian`). No option chooses it: holding atoms is what asks for
the reduced calculation, and the run states which way it went. The function
named `dipole_derivatives` is the one place this is decided — it returns the
Hessian, with $d\mu/dR$ beside it when the analytic route runs, and it is the
sole producer of the Hessian in the deck. With nothing held the
Hessian is the whole molecule's and `hessian_scope = 'all'`.
`spectra/pyscf_vibration.dipole_derivatives(mf, free_atom_idxs, want_ir)`,
which the deck imports, is the one place this is decided:

```text
if some atom is held:
    mf_h  = rebuild(COORDS_EQ_ANG, density_fit = False)      # PySCF's density-fitted Hessian
                                                              # class takes no atom list
    hobj  = mf_h.Hessian()
    H_AA  = hobj.hess_elec(atmlst = FREE) + hobj.hess_nuc(mol, atmlst = FREE)
            + hobj.get_dispersion()[FREE, FREE]               # kernel(atmlst=) adds this term FULL-SIZE
    H = zeros(N, N, 3, 3);  H[FREE, FREE] = H_AA              # the block is numbered by POSITION in the
                                                              # list passed, not by the atom's index, so it
                                                              # is placed back by index; held rows stay
                                                              # zero and are never read
    route = 'finite-difference' if IR is wanted else 'none'   # the analytic dμ/dR route takes no atom list
else:
    IR alone wanted → pyscf.prop.infrared: Hessian + dμ/dR from ONE response solve (§ 4.6)
    otherwise       → mf.Hessian().kernel()
```

Two corrections found by measurement and kept: PySCF 2.14's density-fitted
Hessian class fails on a partial list (`pyscf/df/hessian/rhf.py`,
`_partial_hess_ejk`, a shape mismatch), so the reduced route rebuilds a plain mean field and records
`hessian_density_fit = false`; and `kernel(atmlst=)` cannot be used because its
dispersion term is full-size, so the three pieces are summed by hand. The
block agrees with compute-everything-and-slice to **1·10⁻⁸ Hartree/Bohr² for
Hartree–Fock** and **7.5·10⁻⁶ for DFT at grid level 4** (1.5·10⁻⁵ at level 3) —
the difference entirely in the coupled-perturbed response part (the static
part agrees to 6·10⁻¹⁴, and the figure is unchanged by the solver's cycle
cap), whose tolerance PySCF scales with the number of atoms in a batch
(`pyscf/hessian/rhf.py`, `solve_mo1`: `conv_tol_cpscf` times the atoms in
the batch), so the full calculation converges its response
more loosely than the partial one; about 0.03 cm⁻¹ on a stretch. Pinned by `tests/test_vibration_e2e.py` with and
without a dispersion correction.

**GPU.** A run-time probe (`_emit_gpu_coverage_probe`) asks whether gpu4pyscf
covers the Hessian for this SCF type; if not, the mean field is rebuilt on the
CPU for this phase — one extra SCF, and the only path when the coverage is
absent. The reduced route with a GPU mean field is untested (§ 9).

**What the reduced calculation skips, read from PySCF's own code**
(`pyscf/hessian/rhf.py`, `rks.py`, version 2.14), not from a timing:

| piece of the analytic Hessian | runs over | 300 atoms, 50 free |
|---|---|---|
| the SCF, and one rebuild without density fitting when atoms are held | every atom, once each | a 300-atom SCF, twice |
| `_partial_hess_ejk`: the `int2e_ipip1` diagonal contraction | every atom, once | unchanged |
| `_partial_hess_ejk`: the `int2e_ip1ip2` / `int2e_ipvip1` contractions, one per atom with `shls_slice` on that atom's shells | **the free atoms** | 50 of 300 — about a sixth |
| `make_h1`: the `int2e_ip1` contraction, one per atom | **the free atoms** | about a sixth |
| `solve_mo1`: the coupled-perturbed equations, `3·len(atmlst)` perturbations in memory-sized batches | **the free atoms** | 150 perturbations instead of 900 |
| `hess_elec`: the final pair loop | free × free | a thirty-sixth |
| `hess_nuc` | every pair, then sliced | trivial |
| **DFT only** — `_get_vxc_diag`; `_get_vxc_deriv2` with `vmat = zeros((natm, 3, 3, nao, nao))` and `for ia in range(mol.natm)`; `_get_vxc_deriv1` with `(natm, 3, nao, nao)` | **every atom** | unchanged — and it is memory: `300 × 9 × nao²` doubles, about 200 GB at 3 000 basis functions |

So the pieces that dominate *time* — the response equations and the
two-electron derivative contractions — scale with the free atoms, and a
300-atom system with 250 held costs those pieces about what a 50-atom system
would. The exchange-correlation derivative matrices do not shrink: PySCF builds
them for every atom whatever list it is given, and at a few hundred atoms their
size is what stops the run. **Consequence:** the PySCF analytic route is for
molecules of tens of atoms, and for anything without a functional
(Hartree–Fock has no such term); a junction of hundreds of atoms goes to the
SIESTA route (§ 5.7).

### 4.5 The one harmonic path

`spectra/normal_modes.py::vibrational_modes(hessian, masses, positions, held, axis_kind, cell)`
— imported by the PySCF deck from `mb_pyscf.pyz`, called beside the run by the SIESTA finish (§ 5.5) —
is the only place modes are made. In order: take the free–free block; divide
by $\sqrt{m_i m_j}$ per 3×3; build the surviving whole-body motions with
`rigid_motions` (three slides, the turns the lattice permits, then only the
combinations that leave every held atom in place, then only those that move a
free atom — the rank of [`science/normal-modes.md`](?doc=science/normal-modes.md)
§ 3.1, tolerance 10⁻³ Å per unit motion); diagonalise in the **complement** of
those motions in the mass-weighted metric; return $3\,N_{\mathrm{free}} - n_{\mathrm{rigid}}$
eigenvalues (ascending; negative = imaginary), the modes in the canonical
normalisation $\sum m_k \lvert L_k\rvert^2 = 1$ (amu), and the removed patterns.

Conventions that must not fork: isotope-averaged masses, stated once
(`chemistry.atomic_mass` at prep, written into the deck and the result — I3,
§ 6.2; the table PySCF's `thermo` uses holds the same numbers, and the deck
checks it does); the wavenumber conversion
$\sqrt{\lambda}\times 5140.487\ldots$ for a Hessian in Hartree/Bohr² weighted in amu
(`constants.CM1_PER_SQRT_HARTREE_BOHR2_AMU`, derived from the two constants it
is made of); the display form `eigenvector_display` = the canonical vector
rescaled per mode so its largest absolute Cartesian component is 1, for the animation only (§ 6.3). Both
conventions were measured on 2026-09-22: the wavenumber constant agrees with
PySCF's own derivation to 1·10⁻⁹ relative, and $\sum m\lvert L\rvert^2$ comes out
1.00000000 on the free path and on every held system. The
artifact records what was removed (`removed_motions.count`, `patterns`), so a
reader can see the difference between $3\,N_{\mathrm{free}}$ and `len(modes)` (R7).

The gate this rests on: the rank rule reproduces PySCF's own
`harmonic_analysis` on free molecules — water, CO₂, HF, methane at
RHF/STO-3G: eigenvalues to 1·10⁻⁸ relative, wavenumbers to 1·10⁻⁴ cm⁻¹,
water's and HF's vectors to 1·10⁻⁶ in the mass metric (methane's degenerate
sets compared by frequency only).

**The block is kept, and the path runs on it again** *(from schema 17; the
user, 2026-11-22, § 6.11 § 9 item 3)*. Each route writes into the result the
free–free block it handed this function — `hessian_eh_per_bohr2`, § 6.2:
SIESTA's symmetrised central differences (§ 5.5), PySCF's analytic block as
PySCF returned it, whose symmetric part the function takes itself (it
symmetrises the mass-weighted block before diagonalising, so a block and its
symmetric part give one answer). The same function then runs twice more on
the stored block, and nowhere else: the result's reader, at the result's
own masses, to check that the stored modes are the block's (§ 6.6); and
`Vibration.with_masses`, at masses a person gives (§ 6.11 § 6). The path
does not depend on the order the atoms are listed in — listing them in
another order permutes the block's rows and columns, the masses and the
geometry, and gives the same frequencies and the same pattern on each atom
— so the block a SIESTA finish diagonalised in its held-first order (§ 5.2)
and the same block put back in the user order give one set of modes.

### 4.6 Phase 3 — infrared and Raman strengths

> **PCM reaches one route** *(ruled 2026-09-29)*. PySCF's PCM Hessian solves under equilibrium solvation and
> adds the solvent's own second derivative (`with_solvent.hess`); the deck's
> other routes are built without it — the held-atom Hessian
> (`hess_elec(atmlst=)` + `hess_nuc`), the analytic IR block, and Raman's
> polarizability loop. So the solvent is included in full only in the
> frequencies of a structure with no atoms held, with IR and Raman off. Held
> atoms, IR or Raman beside a solvent are said as a warning naming each and
> what turns it off, and the run goes as set — every SCF solvated, those
> routes without the solvent's response *(the user, 2026-11-18: "None of these
> things should stop any calculation…")*. **SMD and ddCOSMO are not offered**: PySCF's SMD
> needs a solvent library its build here was compiled without, and ddCOSMO has
> no Hessian in PySCF at all.

**What an intensity is.** An infrared band is strong when the vibration moves
charge: the quantity is the dipole's rate of change along the mode,

$$
I = 42.2561 \times \Bigl\lvert \frac{d\mu}{dQ} \Bigr\rvert^2 \ \mathrm{km/mol},
\qquad
\frac{d\mu}{dQ_n} = \sum_{k,\alpha} \frac{d\mu}{dR_{k,\alpha}}\, L^{\mathrm{canonical}}_{k,\alpha,n}
$$

with $\mu$ in Debye and $Q$ in Å·√amu — the one projection of a derivative onto a
mode (`vibration.projected_on_mode`, § 6.11 § 2); and a Raman band scatters when the mode changes the polarizability: $d\alpha/dQ$, projected the same way,
combined by Placzek's formula $S = 45\,a^2 + 7\,\gamma^2$ into an activity in Å⁴/amu.
The `42.2561` prefactor is derived for modes normalised in **amu** — the
convention of § 4.5; weighted in electron masses, every intensity would be
1823× off.

**Three ways to obtain $d\mu/dR$, and what each costs** (measured NH₃/PBE0/6-31G,
2026-09-11; the two tensors agree to 0.02 %, so the choice is cost, not
accuracy):

| route | how | cost | availability |
|---|---|---|---|
| **analytic** | the same coupled-perturbed response the Hessian solves, contracted with dipole integrals — one solve for both | **+14 %** over the Hessian alone | `pyscf.prop.infrared`, master branch only, never released to PyPI |
| **finite-difference dipoles** | nudge each free coordinate ±0.005 Å, read the converged dipole, difference | **+486 %** — $6\,N_{\mathrm{free}}$ extra SCFs | always |
| **rides with Raman** | the Raman sweep already runs those SCFs; the dipole at each point is a one-line read on a converged wavefunction | free | whenever Raman is on |

**The rule for which runs:** analytic **only when infrared is the only strength
asked for and no atom is held** — Raman's sweep would make it buy nothing, and
the analytic module takes no atom list. The choice is made **at run time**,
because `pyscf.prop.infrared` is a property of the environment the deck lands
in, not of the machine that wrote it: the deck tries the analytic route, falls
back loudly (the reason printed into the job log), and records which ran as
`ir_route` (`analytic` · `finite-difference` · `none`) with the step as
`ir_fd_step_ang` when a difference ran. **Asking for intensities must not move
the frequencies**, so the analytic route carries two corrections, both
measured: it is handed the SCF's own `mf.Hessian()` (upstream's class is
hardcoded non-DF, a 7.2·10⁻⁵ Hartree/Bohr² mismatch on a density-fitted SCF,
0.11 cm⁻¹) and the dispersion Hessian is added back (upstream drops it:
7.2·10⁻⁴ Hartree/Bohr², **3.7 cm⁻¹ on every frequency** of a B3LYP-D3BJ run).
With them the Hessian matches the no-infrared path to 3.6·10⁻¹² (density
fitting) and 5.7·10⁻¹² (dispersion) — $\max\lvert H(\text{analytic route}) - H(\text{plain})\rvert = 6.7\cdot10^{-16}$ on the corrected deck — **and the corrected route is faster**
(14.8 s against 14.4 s for the Hessian alone: still one solve). The tensor
layout is measured too: against the finite-difference tensor the emitted
$d\mu/dR$ differs by 8.4·10⁻⁵, its transpose by 5.2·10⁻¹.

**Raman** has one route: the static polarizability is analytic
(`pyscf.prop.polarizability`, coupled-perturbed; the polarizability points run
**without density fitting** because the module has no DF implementation) at
each displaced geometry, and its **derivative** is a central difference over
the free Cartesian coordinates at ±`RAMAN_FD_STEP_ANG` = 0.005 Å. PySCF reports the
polarizability in atomic units (Bohr³), so one global factor $(\mathrm{Bohr}/\text{Å})^6 \approx 0.021959$ is applied on the final scalar, and the stored value is genuine Å⁴/amu,
comparable to Gaussian's and ORCA's activity columns — without it the
spectrum's shape is right and every absolute activity is about 45.5× too large. The run records the
route as `raman_route = 'finite-difference'` with `raman_fd_step_ang`, and
the Methods text states the method one way: analytic
polarizability, finite-difference derivative.

**Where the numbers are not well defined.** The dipole is taken about the
fixed point (0, 0, 0), PySCF's default, so its derivative is the same from any
fixed origin. A charged molecule with no atom held has intensities as well
defined as a neutral one's. With atoms held, a charged molecule's intensity
carries $q\,d\mathbf R_{\mathrm{cm}}/dQ$, the net charge's own motion
([`science/normal-modes.md`](?doc=science/normal-modes.md) § 4a.5). With atoms held the formulas
consume the free-atom vectors and derivatives, both of which exist, but a held
atom contributes no dipole derivative: for a molecule anchored at one or two
atoms a small correction, for a molecule on a metal that screens and carries
the charge transfer, not small. The number is computed; how much it means is
the reader's judgement.

**What the file keeps, and how it is used — held or free** *(the user,
2026-10-24: "if no fix atoms are listed, that means gas phase, and you
can keep conventional average, but when we have fixed atoms that means we
have rigidity and surface effects, so it is correct to see specific peak
respond better in certain EM and the result is real"; "would need document
to be updated explaining how pyscf calculates, and how saved values are
used, justified by scientific arguments")*.

1. **What PySCF computes.** Whichever route above ran, the deck holds
   `DMU_DR`: the derivative of the whole system's dipole with respect to
   every free atom's Cartesian coordinates, in D/Å — each free atom moved,
   every electron answering, the held atoms' electrons among them, their
   nuclei fixed (§ 4.4). It projects that on each mode's canonical pattern,
   normalised in amu (§ 4.5):

   $$
   \frac{d\mu}{dQ_n} = \sum_{k\ \text{free},\ \alpha} \frac{d\mu}{dR_{k,\alpha}}\, L^{\mathrm{canonical}}_{k,\alpha,n}
   $$

   (a 3-vector, in D/(Å·√amu))

   This vector is the mode's **transition dipole** up to a constant: in the
   harmonic picture the fundamental's transition dipole is
   $(d\mu/dQ_n)\sqrt{\hbar/2\omega_n}$ [Wilson1955], and light whose field points along
   the unit vector $\hat e$ is absorbed at a rate proportional to the square of its
   projection, $(\hat e\cdot d\mu/dQ_n)^2$.

2. **What the file keeps.** For every mode, two things computed from the
   one vector:
   - `ir_intensity_km_mol` — $42.2561\times\lvert d\mu/dQ_n\rvert^2$, the **orientation
     average**: a molecule tumbling at random meets the field at every angle
     $\theta$, and $\langle\cos^2\theta\rangle = 1/3$, so the average of $(\hat e\cdot v)^2$ is $\lvert v\rvert^2/3$. It is
     the number Gaussian, ORCA and the literature report, comparable with
     them as it always was;
   - `dipole_derivative_d_per_ang_amu12` — **the vector itself**, its three
     components x, y, z (§ 6.2): what every direction is computed
     from.

3. **How the page uses them — by whether the result holds atoms**
   (`spectra.infrared.orientation_of`, the same rule as SIESTA's,
   [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
   § 2.3):
   - **nothing held — a free molecule**, the gas phase: it tumbles, and the
     infrared column shows the file's `ir_intensity_km_mol`, the orientation
     average, unchanged;
   - **atoms held — a molecule anchored to a cluster standing for a surface
     or a junction**: it is rigid, its orientation to the light fixed, and
     the column shows the strength along the light's direction the person
     picks (x, y, z or any vector, z by default):

     $$
     A_n(\hat e) = 3 \times 42.2561 \times \Bigl(\hat e\cdot\frac{d\mu}{dQ_n}\Bigr)^2 \ \mathrm{km/mol}
     $$

     A mode whose dipole change lies along $\hat e$ reads three times its average,
     one across it reads zero; the mean over x, y and z gives the average
     back, $[A(\hat x) + A(\hat y) + A(\hat z)]/3 = 42.2561\times\lvert d\mu/dQ_n\rvert^2$ — the two columns
     are one vector read two ways, so nothing is lost and nothing is made up.

4. **Why the held molecule is not averaged.** Averaging over orientations
   assumes the molecule takes every orientation with equal chance; one
   anchored to a surface does not, so its peaks answer one polarization more
   than another, and that is a measurement, not an artefact: at a metal
   surface only the field's component normal to the surface survives, so an
   adsorbed molecule's infrared shows the dipole changes along the normal
   and loses those in the plane [Greenler1966]. The held atoms are the
   model's statement that the molecule is anchored, which is why they decide
   the rule. What the anchoring does to the electrons — the charge moved
   across the contact, the cluster's own response — is in $d\mu/dR$ already,
   with the caveat above for what a held atom's fixed nucleus leaves out.

**What is validated** (§ 9): band-level — water at B3LYP/def2-SVP in the
literature windows with the right ordering; CO₂ reproducing the mutual
exclusion of a centrosymmetric molecule. **Not done**: a mode-by-mode
cross-check against an external code.

**The outside check of the Raman activities** *(plan § 1, from
`fix34-review.md`; the user, 2026-11-29: "Keep the polarizability
(Recommended)")*. Nothing holds PySCF's Raman numbers to
anything computed another way: a doubling of the projection passed every
end-to-end test, ratios and orderings unmoved by a factor on every mode. The
other way is SIESTA's rule (the method's § 3.2): PySCF's polarizability at the
two geometries $R_0 \pm \delta Q\,L$ along one mode, their central difference
against the script's projected $d\alpha/dQ$ — the same polarizability, at
geometries the sweep never visits, so the sweep's labels and its step's
division, the projection, Placzek's formula and the unit factor all lie
between the two.

- **Where**: the shared free water, *Compute Raman* on
  (`tests/support/real_runs.py` `water`, B3LYP/def2-SVP, one thread); its two
  stretches, which carry the activity.
- **What computes the two polarizabilities**: PySCF's Raman run states the
  static polarizability tensor at its own geometry — `equilibrium.polarizability_ang3`,
  3×3 in Å³ (schema 18; how it is computed, § 6.4): the molecule's
  polarizability, which a person reads, as SIESTA's Raman view states frame
  0's $\alpha$. The check, a module's fixture, makes four more water vibrations
  on the road, two per stretch — `describe → prep → launch`, each structure
  the shared run's water at $R_0 \pm \delta Q\,L$ of the mode
  (`postprocess.vibration(run)`, `modes[k].displaced(±δQ)`, saved as a
  structure pair), stated relaxed, the oxygen and the first hydrogen held so
  its own Hessian and sweep are one atom's, *Compute Raman* on — and reads
  each one's stated tensor.
- **The step**: SIESTA's default, the mode's most-moving atom pushed
  $\delta$ = 0.0212 Å, $\delta Q = \delta/\max_k\lvert L_k\rvert$ (`vibration.q_for_largest_move`)
  — four times the sweep's 0.005 Å per atom, so the check's own noise is a
  quarter of the script's.
- **What is compared**: Placzek's $45a'^2 + 7\gamma'^2$ of
  $[\alpha(+\delta Q) - \alpha(-\delta Q)]/2\delta Q$, the test's own arithmetic, in
  Å⁴/amu, against the shared run's stored `raman_activity_a4_amu` of the same
  mode — the mode its pushes were made along, matched by its index.
- **The tolerance, from the science** (the method's § 3.2b): the two
  derivatives differ by each one's curve term, $(d/\ell)^2/6$ — at either push
  under 0.2 % in an activity, by the curve the method's § 3.2b measured — and
  by the SCF's convergence: each
  polarizability is off by
  about the orbital-gradient tolerance, $\sqrt{\texttt{conv\_tol}} \approx
  3\times10^{-5}$ of itself at the default $10^{-9}$, which over a difference of
  $2d\,\partial\alpha/\partial r$ is about $3\times10^{-5}\,\alpha/(\sqrt2\,d\,\partial\alpha/\partial r)$
  of the derivative — with water's $\alpha$, 0.786 Å³ measured (below), and an
  O–H bond's $\partial\alpha/\partial r \approx 1$ Å² (an estimate), 0.3 % at
  the sweep's 0.005 Å and 0.08 % at 0.0212 Å, twice that in an activity.
  **Within 3 %** on both
  stretches; a doubling of the projection is 300 %, a step divided twice 75 %.
  Measured 2026-11-29: the stored activities 76.906 and 36.822 Å⁴/amu
  (3791 and 3886 cm⁻¹) against 76.894 and 36.808 from the pushed
  geometries — 0.016 % and 0.038 % apart; the water's polarizability
  0.786 Å³ on average (def2-SVP, no diffuse functions), the test holding the
  run's mean to it within $10^{-3}$ Å³ — PySCF's Bohr³ would read 5.30; the
  projection doubled, the check fails.

### 4.7 Thermochemistry

The harmonic sums run over the reported modes — every one a vibration (R4) —
minus the imaginary ones, which have no partition function and whose count is
**stated** (`thermo.n_imag_excluded`), never dropped in silence; the motions
removed before diagonalising are counted beside them (`n_rigid_removed`).
Two regimes, said out loud in `thermo.regime` and `thermo.note`:

| regime | when | what is summed |
|---|---|---|
| `rrho` | nothing held | PySCF's own `thermo.thermo`: electronic + translational + rotational + vibrational, at the headline (T, P) and at every point of the grid |
| `vibrational-only` | any atom held | the vibrational sums above the electronic energy, assembled by the one block both routes call, `normal_modes.vibrational_only_thermo` (its grid by `vibrational_thermo_grid`) — there is no gas-phase translational or rotational partition function to add, and no $kT$ (the ideal gas's $pV$) either |

**One quantity under one label**: the headline numbers and the curves the
viewer draws are the same sum, and the headline temperature is a point of the
grid (`THERMO_GRID_K` = 50–1500 K in 30 points, a documented presentation
default, plus the headline T). On SIESTA no total energy is reported, so `h_eh` and `g_eh`
there are the vibrational contributions alone, above an electronic minimum
taken as zero; the file's `note` says so. The deck computes, the viewer draws;
the viewer derives nothing — its electronic reference is the file's own
equilibrium energy, and zero where the route carries none
([`web/spectra.md`](?doc=web/spectra.md) § 3, which labels each regime).

**What the vibrational-only numbers are good for, and where they stop** *(user,
2026-09-28: "if thermochemistry is not really useful/correctly done in siesta,
then say so. the science must be correct and consistent")*. They are the
harmonic vibrational contributions of the free atoms at the stated
temperature — the zero-point energy, the thermal vibrational energy $U_{\mathrm{vib}}$,
the vibrational entropy $S_{\mathrm{vib}}$, and $F_{\mathrm{vib}} = \mathrm{ZPE} + U_{\mathrm{vib}} - T\,S_{\mathrm{vib}}$ — computed
correctly for what they are, and they are the standard harmonic limit for an
adsorbate or a junction: the zero-point and vibrational free-energy
correction of one structure against another computed the same way (two
adsorption sites; a molecule before and after binding, with the same held
set). They are **not** an enthalpy or a free energy of the system: SIESTA's
route carries no electronic energy (the reference is zero), and a free
molecule's translation and rotation are not added — for a gas-phase free
energy, PySCF's full RRHO with nothing held is the route. Modes below about
100 cm⁻¹ — an adsorbate's frustrated translations and rotations, torsions —
are anharmonic in practice and carry most of $S_{\mathrm{vib}}$, so the entropy is the
least reliable number here, and the partial Hessian's clamped atoms stiffen
the lowest contact modes besides (§ 1.2). **No pressure enters** any of them
— only the gas-phase translational term takes one — so a vibrational-only
result records `pressure_atm: null`, on both engines. The file's `note` says
this beside the numbers, on both engines and in both regimes: what they are
good for and where they stop, and, for a vibrational-only answer, why it is
one — atoms held, or a free molecule whose full RRHO PySCF could not give.
**Near 0 K** every sum is the zero-point energy: the thermal energy and the
entropy go to zero and the ZPE does not, which is what `vibrational_thermo`
returns at $T \le 0$; the item itself starts at 1 K, because the free
molecule's translational entropy has no value at 0 K.

### 4.8 Phase 4 — the electronic structure along a mode

For each selected mode the deck computes an SCF at each **node of the mode's
thermal state** at the probe's temperature, `probe_temperature_K` — the
Gauss–Hermite rule of the state's distribution of $Q$, `probe_nodes` of
them, three by default: $0$ and $\pm\sqrt3\,\sigma(T)$, weights $\tfrac23$,
$\tfrac16$, $\tfrac16$ (§ 6.11 § 4; science
[`vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5.1).
The nodes and weights come from the one rule a frame set's are made by
(`vibration.probe_rule`: `oscillator_state.thermal` placed on the mode's
oscillator, its Gauss rule in the set's order), each geometry from the one
displacement rule, $R_0 + Q\,L$ (`vibration.displaced` over the canonical
eigenvector, every atom's row, a held atom's zero). The middle node — the
record's first, node 0 in its order — is the equilibrium SCF the deck
already ran, so a mode costs an SCF at every node but the middle one:
**two SCFs per selected mode** at three nodes, four at five, six at seven.
A message names the nodes from 1, in the record's order: *node 1 of 3* the
equilibrium. At each node the deck records the orbital window
`[HOMO − es_n_homo_below, LUMO + es_n_lumo_above]` around that geometry's
own HOMO, the SCF energy, and which equilibrium orbital each of the window's
orbitals overlaps most (`spectra.pyscf_vibration.orbital_match`, over the
two geometries' basis functions, `gto.intor_cross('int1e_ovlp', …)`); and,
once per run, the SCF's tolerances as the solver holds them
(`input.emit_scf_criteria_readback`: `conv_tol`, and `conv_tol_grad` or
PySCF's own $\sqrt{\texttt{conv\_tol}}$). What the record holds, and the
numbers read from it — the levels' average over the state and its shift, the
slope, the coupling $g_\nu$, the Huang–Rhys factor, the even part's share,
the mode's harmonicity and the noise ratio — are § 6.11 § 4.

**An SCF that fails at a node does not stop the run** — one that does not
converge, or that stops with an error: the node is recorded with its
energies `null`, the run's output says *mode k, node j of n (q = …): the SCF
did not converge* (or *the SCF stopped: <the error>*) *-- recorded as
failed; the other nodes and modes go on*, and they do; the Raman sweep,
whose every point enters one derivative, still stops at one
(`_build_mf_at(..., must_converge=…)`), and so does the run at its wall. **The run's output
says each probed mode's nodes** and the largest atom move at its outer
nodes, the outermost-move rule's (`vibration.largest_move` × the outer
node's $|Q|$); an imaginary mode, the selection includes it, is said to be
probed at the width $|\omega|$ gives (§ 6.11 § 4).

Which modes get it is `es_mode_selection` with the frequency window
(`spectra/selection.py::select_modes`, which the deck imports from
`mb_pyscf.pyz`): `skip` (none), `all` (every mode inside the window), `explicit`
(the listed modes, `PySCFConfig.explicit_modes`, written into the deck as
numbers; the window is ignored — naming a mode is saying *that one*). A
window set outside `all` enters nothing and `prep` says so; the form locks it
there, but a locked field keeps its value and the hand-over carries it. No
selector ranks modes by Raman activity: the probe measures $\partial\varepsilon/\partial Q$, which
follows its own selection rule — in a centrosymmetric molecule the
Raman-bright modes are exactly the infrared-dark ones, so such a filter keeps
one symmetry class and drops the other every time, and for an engine that
computes no strengths it is undefined. The window is the
cost control, and `all` is cheap where it matters (8 SCFs for CO₂). A template
that still answers `es_top_n` or `es_threshold` is
refused at `prep` with the two named as retired (`template.RETIRED_ITEMS`) —
delete them: no value of theirs runs as before, so `molbuilder jobset migrate`
refuses one too, and takes out only a blank one, which asks nothing; one that
still selects `top_n` or `threshold` is refused as a
choice the item does not have. A template that still states
`displacement_amplitude_ang` — the fixed push of a probe before 2.89.0 — is
refused at `prep` the same way, naming `molbuilder jobset migrate`, which
takes it out at any value and writes the probe's temperature from the
thermochemistry's, `temperature_K`, saying both (§ 6.11 § 9 item 1). A run probes every mode its selection
names: it starts its `.spectra.json` afresh and takes nothing from an earlier
run's file. A listed number that names no mode is
dropped from the selection and said in the run's output.

### 4.9 The live artifact

The script writes `<label>.spectra.json` at the end of every phase, after
every relaxation step, and after every per-mode SCF, always by **atomic
replace** (a temporary file, then `os.replace`), so a reader polling every two
seconds never sees a torn file. Five phases, five flags — the Hessian and the
harmonic analysis (Phase 2) close `phase_frequencies`, which Phase 1 opened, and
the infrared intensities carry a flag of their own, closed by whichever sweep
computes them — are the reader's clock:

```text
phase_relaxation   empty → running (step count, max force ticking) → complete   (`not requested` from the first write when the box
                                                                                 `already_relaxed` was ticked, on both engines — nothing
                                                                                 relaxed here; on SIESTA `complete` when the run's `relax`
                                                                                 call ran — its record gives `n_steps`)
phase_frequencies  empty → running → complete
phase_raman        empty → running → complete      (`not requested` from the first write when the description
                                                    asked for no Raman (`compute_raman` off, on both engines); on
                                                    SIESTA, running while the optical calls run, § 5.11 § 8)
phase_ir           empty → running → complete      (running with the Raman sweep, which carries the dipole, or through
                                                    the dipole sweep alone; `not requested` when no infrared was asked for
                                                    (`compute_ir` off, on both engines); on SIESTA `complete` once the
                                                    run's charges are stored, § 5.11 § 8)
phase_es           empty → running → complete      (per-mode entries fill in one at a time; `not requested` under
                                                    `es_mode_selection = skip`, and on SIESTA)
```

**`not requested` is a fourth, terminal state**: a
phase the description never asked for is `not requested` from the first write
and never changes, so a reader cannot mistake *nothing was asked* for *nothing
has happened yet* (`empty`) or for *done with nothing behind it* (`complete`). The viewer counts it as finished when it
decides whether the run is done, draws its chip as such, and prints it as the
phase's status. Only a phase that was asked for is ever `running`.

**Why infrared has a flag of its own**: the dipole sweep writes nothing until
it ends, so without one a run asking for infrared alone would show its
frequencies complete, no intensity and no phase running, and the viewer would
call the run finished and stop watching it.

The Results-tab viewer polls the file while any phase is running and redraws as
modes arrive ([`web/spectra.md`](?doc=web/spectra.md) § 7).

### 4.10 The Methods paragraph

`spectra/methods.py::render_methods_md` composes one Markdown paragraph from
the config — level of theory, basis, dispersion, the atom clause (how many
free, how many held, how many modes by R2), the selector and window, the
probe's nodes and their temperature — takes the engine's own fragment as an argument
(`pyscf_methods_fragment`: the free-atom Hessian sentence citing
[Head1997, LiJensen2002, Besley2008], the density-fitting note, the Raman
sentence with its step), and extracts the bibliography keys back out of the
prose it rendered, so what is cited is what was said. It ships in the script's
header and beside the result. **Before the run it is route-neutral** for
infrared — which $d\mu/dR$ route runs is settled inside the job — and the load path
adds the route sentence from `ir_route` and `ir_fd_step_ang`
(`with_ir_route`, § 6). The count it states is R2 from the one derivation
(R6), equal to the run's by construction. **The level of theory is the one
answer `PySCFConfig.is_dft`** — asked by the deck's SCF construction, its
header, its constants and line spellings, the grid advisory and this
paragraph alike: under Hartree–Fock (RHF, UHF) the paragraph names the method
and the basis, never a functional, and a functional changed from its default
under Hartree–Fock is warned about, since it enters nothing (§ 3.1). **The
dispersion correction is not a DFT question**: Hartree–Fock has no electron
correlation, so it misses London dispersion entirely; D3 and D4 carry damping
parameters fitted for it; and PySCF carries `mf.disp` on an HF object through
the energy, the gradient and the Hessian, reading the method as `hf`
([`engines/pyscf.md`](?doc=engines/pyscf.md) § 7a). So the item is applied
as written on either method — RHF with `d3bj` is HF-D3(BJ) — and the
paragraph names it with its own papers: D3(BJ) [Grimme2010, Grimme2011],
D3(0) [Grimme2010], D4 [Caldeweyher2019].

---

## 5. The SIESTA route — force constants, a sorted copy, and the job's own finish

### 5.1 What SIESTA does

SIESTA takes no second derivative. A **force-constant run** nudges each atom of
one contiguous range by a fixed displacement along x, y and z, both ways, runs
an SCF at each displaced geometry, and writes the forces on every atom to
`<SystemLabel>.FC`. The keywords, with the spellings SIESTA 5.4.2 honours
(matched the way fdf matches, `parse/fdf.py::fdf_key` — never against `strings`
on the binary, whose concatenated keyword table matches any prefix; `FC.Displ`
"matched" four times and is not a keyword):

| what | keyword | note |
|---|---|---|
| ask for a force-constant run | `MD.TypeOfRun FC` | `PHONON` is retired |
| first / last atom to nudge | `FC.First` / `FC.Last` | 1-based, **one contiguous range**; `MD.FCFirst` / `MD.FCLast` are deprecated aliases |
| how far to nudge | `FC.Displacement` | Bohr; SIESTA's default 0.04; `MD.FCDispl` deprecated |
| the result | `<SystemLabel>.FC` (and `.FCC`) | § 5.4 |
| the derivatives of H and S | `FC.Save.dHS` | the manual's option for writing $\partial H/\partial R$ and $\partial S/\partial R$, the ingredient of the electron–vibration coupling (§ 5.6); not used, and its presence in the shipped binary is unverified |

SIESTA has no unrecognised-keyword diagnostic, so a misspelled keyword runs at
the engine's own default without a word. Every keyword this deck writes is a
catalogue anchor or a line of `siesta/vibration_deck.py`.

**`vibra` is not used.** SIESTA ships a utility that turns `.FC` into modes
(installed in the `molbuilder-siesta` env), and it was tried on the
measurement of 2026-09-23. It has its own, older fdf reader (`recoor`), not
SIESTA's: it requires `SystemLabel`, `NumberOfAtoms`, `LatticeConstant`,
`LatticeVectors` (or `LatticeParameters`), `SuperCell_1/2/3`, `BandLines` +
`BandLinesScale` and `Eigenvectors`, and its coordinate reader accepts exactly
four formats — `NotScaledCartesianBohr`, `NotScaledCartesianAng`,
`ScaledCartesian`, `ScaledByLatticeVectors` — none of them the
`AtomicCoordinatesFormat Ang` molbuilder writes; it refused the deck twice
(*"not enough values in Coords line"* after the format was changed to one it
names). So the *one deck, two binaries* trick that serves `tbtrans` is not
available: tbtrans shares SIESTA's reader, `vibra` does not. Nothing it
computes lies outside the one harmonic path, so the job reads the file itself
through that path (§ 5.5) and the deck carries none of `vibra`'s inputs.

**A standing obligation:** the keyword set above is re-verified against the
manual-derived table on **any SIESTA upgrade** — spellings have moved between
versions, and a stale one runs silently at the engine's default.

### 5.2 The contiguity constraint, and the sorted copy

`FC.First`..`FC.Last` nudges atoms *A through B*; it cannot take a scattered
list. The held set is whatever the person ticked in the viewer, so in general
the free atoms are not one run of atom numbers. Three ways out were weighed
(refuse and tell the person to reorder; nudge the smallest covering range and
discard the extra, which wastes exactly the compute the feature saves; reorder
invisibly with the permutation made a first-class fact) and **reorder was
decided** (2026-09-23), under the contract of
[`model/overview.md`](?doc=model/overview.md) § 2.2:

- `prep` sorts a **copy** with the `held-first` key — held atoms first, free
  atoms last, each in the user order among themselves — through the one sort
  machinery (`transport/sort.py`: `sort_by(struct, "held-first")` hands its
  order to the shared `apply_order`, which remaps every per-atom field, checks
  the bijection and records both directions; a second key over the same
  machine, never a second machine; the categorical `transport` key is the
  other);
- the copy carries its order record in itself — `atom_order`, the key that
  made it and both directions, set by `sort_by` ([`model/overview.md`](?doc=model/overview.md)
  § 2.2a) — none when the sort moved nothing (I2);
- the deck is rendered from the copy and **states its order record** in its
  ATOM-METADATA block (I5); the free range is the tail,
  `FC.First = n_held + 1`, `FC.Last = N`;
- the finish (§ 5.5) reads the order record from its own deck beside the job
  (`atom_permutation.order_record_of`) and puts every per-atom row back in the
  user order through `Permutation.map_rows_to_user_order` and `map_to_user_index` —
  the only way any reader may: **the user order never reaches the engine and
  the sorted order never reaches a person.** A deck stating none is in the
  user order (I2).

The deck writer checks the shape and refuses by name a copy whose free atoms
are not one trailing run (`vibration_deck.fc_facts`): a deck rendered from the
user order would nudge the wrong atoms and converge without complaint.
TranSIESTA's `elec-pos` demands consecutive atoms for the same reason, which
is why the machinery already existed. Two sorts are never composed: `sort_by`
refuses a structure already remapped, and a door restores before it sorts
again ([`model/overview.md`](?doc=model/overview.md) § 2.2a, I4). The sorted
order never reaches a person: a door that shows a reordered run marks it, and
a door that writes for a person restores it (I1).

```text
the user order:                    sorted copy (the engine's):
  user index 0  H  free              engine index 0  H  held   ← Geometry.Constraints: SIESTA's atom 1
  user index 1  H  held              engine index 1  H  free   ← FC.First = 2, FC.Last = 2 (SIESTA's atom 2)
                                     the deck's ATOM-METADATA block:
                                     "atom_order": {"key": "held-first",
                                       "sorted_to_original": [1, 0], "original_to_sorted": [1, 0]}
```

### 5.2a The relaxation — a phase of the one run

With the box unticked a SIESTA vibration relaxes first **inside its one
run**: the `relax` phase, an ordinary relaxation deck rendered from the
stage's one resolved configuration (`spec_for(part="relax")`, § 5.11 § 4)
— `MD.TypeOfRun` from `relax_type`, `MD.MaxForceTol` from
`relax_force_tol`, the held atoms in `Geometry.Constraints` — then the
force constants at the geometry it reached, which the run's own plan step
writes as the force-constant call's `coordinates.fdf` (§ 5.11 § 3). With
the box ticked the run has no `relax` phase and measures the structure as
given (§ 2.2). The stage carries every phase's role, so the stage table
offers the relaxation's driver, step cap, force tolerance and largest step
and the displacement on its one row (`template.stage_roles`,
[`template.md`](?doc=engines/template.md) § 6.4); prep reads no run, and no
stage hands its relaxation to another through prep (§ 5.11 § 1, § 6;
[`execution/job-system.md`](?doc=execution/job-system.md) § 5.4); a
displacement sweep's later stage takes the first stage's `relax` call over
when it is launched (§ 5.9). On
PySCF the one `freq` rung relaxes inside its deck (§ 4.2).

### 5.3 The deck

`siesta/input.py::spec_for(struct, cfg, calculation="vibration", part="fc")`
— the `fc` phase's deck (§ 5.11 § 4) — renders the optimisation deck's sections ([`engines/siesta.md`](?doc=engines/siesta.md)
§ 3) **without the geometry-optimisation section** (row 14 there: nothing
relaxes) and with two additions from `siesta/vibration_deck.py`, the kind's
own module: the catalogue section *Force constants* (the one item,
`fc_displacement`, with its unit and note) and the structural block the kind
derives from the structure:

```text
%block Geometry.Constraints
position 1 … n_held               # the held atoms, first in this numbering
%endblock Geometry.Constraints
FC.Displacement   0.04 Bohr       # the catalogue item, through the syntax door
MD.TypeOfRun      FC              # the force-constant run: nothing relaxes here
FC.First          n_held + 1      # the free range is the tail
FC.Last           N
Charge.Hirshfeld  geometry        # every atom's partial charge at every step, when
Charge.Voronoi    geometry        #   Compute IR is on (below)
DM.UseSaveDM      .true.          # the start state is the KIND's (below)
MD.UseSaveXV      .false.
```

**Every atom's partial charge at every step, by both partitions, when
*Compute IR* is on** — the output § 5.10 ② decided (D3; the user, 2026-10-24:
"both on"), asked by the setting both engines share (§ 3.1). With
`Charge.Hirshfeld geometry` and `Charge.Voronoi geometry`, SIESTA computes
every atom's Hirshfeld and Voronoi charge at the end of every geometry step —
the reference step and every displacement — and prints both to its output,
to 10⁻⁶ e, positive where electrons left the atom (SIESTA 5.4.2 `grdsam.F`,
`partial_charges.F90`): a grid integration each per step, no extra SCF.
Written by the force-constant block as its own text, beside the run type;
with *Compute IR* off the block writes neither and says so in one comment —
SIESTA then computes no Hirshfeld or Voronoi population (`read_options.F90`)
— and the result's infrared is *not requested*. The finish reads which were
asked from the deck's own two lines, and a partition asked whose charges the
output does not print is refused by name. What reads them is § 5.10 ②, and
what they give, [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 2.

The stage header line names the range, the counts and the displacement
(`siesta/vibration_deck.py::stage_science`); the relaxation call's is the
optimisation's own line after *the relaxation of the run:*
(`siesta/input._stage_science`), in the deck's units, a target nothing chases
left out; the record blocks that every deck
carries follow, and one more that only this kind's deck carries — the
**`vibration` block**, what the finish (§ 5.5) needs and no SIESTA keyword
states:

```text
# === molbuilder vibration BEGIN ===
# format: molbuilder-vibration/v7
# {
#   "stage":"freq",                   # the stage's name -> the result's config.stage
#   "force_criterion_ev_ang":0.01,    # the tolerance the relaxation runs to (§ 5.5)
#   "force_criterion_from":"...",     # where that tolerance came from: the stage's
#                                     #   relax_force_tol -- said, not read
#   "already_relaxed":false,          # the person's statement, as made
#   "relaxation":null,                # never written here: the relax call's record is the
#                                     #   run's own, read from its index at the finish (§ 5.11 § 3)
#   "relaxation_stage":null,          # null here too: the finish names, in the remedy, the
#                                     #   stage whose run relaxed -- this one, or the one its
#                                     #   relax call was taken over from (§ 5.9)
#   "raman":{"modes":"all",           # Raman for, as the optical phase applies it (§ 5.11 § 4):
#            "freq_min_cm1":null,     #   all or range, and the range's two ends (null for an
#            "freq_max_cm1":null,     #   open end, and under all) -- the whole key null when
#                                     #   Compute Raman is off
#            "step_rule":"force_constant_step",  # the Raman step (v7, § 5.11 § 9): or zero_point_fraction,
#            "zero_point_fraction":null},        #   and f under it -- null under the first
#   "temperature_K":298.15,           # the thermochemistry's temperature (§ 4.7)
#   "masses_amu":[1.008, 1.008],      # every atom's mass, the deck's order (I3)
#   "title":"...",                    # the structure's title -> the result's structure (§ 6.10.1)
#   "identity":{...},                 # the identity columns, the deck's order -- restored with the rest -> the result's structure
#   "info":{...},                     # the structure's notes, its earlier runs' records left behind (v6) -> the result's structure
#   "molbuilder_version":"1.1.0"      # the molbuilder that prepared it -> the result
# }
# === molbuilder vibration END ===
```

`relaxation` is `null` in the deck: the relaxation record
(`parse.contract.relaxation_of_output`) of the `relax` call — of its output
made the parser's trajectory by the parser's own conversion
(`siesta_frames.trajectory_of`) — is written into the run's index by that call's record step and carried into the result by the
finish (§ 5.11 § 3), so the finish never re-picks an attempt. `raman` is
*Raman for* as asked and the *Raman step* (below), the two facts of the
optical phase no SIESTA keyword states — `null` when *Compute Raman* is off, and the stage then runs no
optical phase; the record step applies it (`select_modes`) and the index
records what was applied. A block that states no `raman` is refused by the
record step after the force constants, naming *prepare the stage again*
(§ 5.11 § 4). **Format v7**: `raman` states the *Raman step* too —
`"step_rule"`, `"force_constant_step"` or `"zero_point_fraction"`, and
`"zero_point_fraction"`, $f$, `null` under the first — the optical phase's
second fact no keyword states, applied by the same record step to each
picked mode's $\delta Q$ (§ 5.11 § 3), which states the two as the run's
`step`, `{rule, zero_point_fraction}`; a `raman` that states no `step_rule` is
refused by that record step, *… states no Raman step -- a deck prepared
before the step was a choice (format v7): prepare the stage again*. The block is written by `script_emit.emit_vibration_record`, assembled by
the framework from `DeckSpec.vibration` — the engine places the values `prep`
built (`spectra.siesta_vibration.vibration_record`), as it does the bench
marks' — and read by `deck_record.extract_vibration_record`, beside the
`engine-offset` reader; the spec also names the finish, `DeckSpec.finish`,
which `prep` copies onto the stage's job (`Job.finish`).

**The start state is stated where it is read.** The catalogue offers
`restart` to optimisations and to **a vibration's relaxation**
(`[item.restart]`, `stages = ["relaxation"]`): the `relax`
phase's deck is the ordinary relaxation deck (§ 5.2a), which writes the
restart group from the field, so the field stands on the stage's cell and in
that deck's provenance like any other — its default `continue` (a relaxation launched
again picks up where its newest run stopped), `clean` if chosen. **A force-constant run**
has no optimiser history to
resume. The density is read when present — the reference step's
SCF starts from it — and SIESTA saves the reference step's converged density and
reloads it before **every** displacement, so each displacement's SCF starts from
the undisplaced density, not the previous displacement's (SIESTA 5.4.2
`save_density_matrix.F90`, `m_new_dm.F90`). The geometry is
**never** read back: an FC run leaves its *last displacement* in `<label>.XV` —
measured on the two-atom run, the last free atom sits `FC.Displacement` off the
input along z afterwards — so a deck that honoured that file would take a nudged
geometry as the stationary point and converge. SIESTA reads a density it finds
unless told `.false.` (`DM.UseSaveDM` defaults true) and a geometry only when
told `.true.` (`MD.UseSaveXV` defaults false), so both answers are written, not
left out (`start_state_lines`, from the restart group's own
declaration). `siesta/warm-files.toml` carries the `[vibration]` section under
the growth rule of [`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 4.2a (a new calculation type is a new section, never a branch) — `.FC` and `.FCC`, inventory-only, since a rerun restarts
at `FC.First`, which the section states as its one section-level fact,
`resumes = false`, so the stage's wrapper says a run launched again starts from
its first step rather than calling it a resume (`execution/job-contracts.md`
§ 4.4) — and says why the base `.XV` row means something else
under this kind. A vibration's `relax` phase reads `[optimization]` and
carries its `.CG`; its optical calls read `[optical]` (§ 5.11 § 6).

### 5.4 The run, and what it leaves

```text
SCF at R₀ (every atom present, the held ones too)
for a in FC.First .. FC.Last:
    for α in (x, y, z):
        for s in (−, +):
            R = R₀;  R[a, α] += s · δ
            SCF at R, started from the reference density  →  forces F_b on EVERY atom b
            one row per atom b  →  <SystemLabel>.FC
```

$1 + 6\,n_{\mathrm{free}}$ force evaluations (§ 5.7 counts what they cost). What is left:

| file | what it is | measured on a two-atom run (2026-09-23) |
|---|---|---|
| `<label>.FC` | one header (`n_atoms`, $\delta$ in Å), then $6\,n_{\mathrm{free}}\,N$ rows of three numbers in **eV/Å²**, in the order displaced atom → direction → side (−, +) → atom | the file's two sides average to 41.713 for the H₂ bond; two single points displaced by hand give $-\Delta F/2\delta$ = 41.713 |
| `<label>.FCC` | the same with the held atoms' force rows zeroed (SIESTA's "constrained" variant) | the free block is identical, so the reader takes `.FC` and slices |
| `<label>.XV` | the **last displaced** geometry, not the input | the last free atom `FC.Displacement` off along z |
| `<label>.DM`, the usual outputs | the reference (undisplaced) step's density (`save_density_matrix.F90` writes it at the first step only), the `.out` with the version line and, with *Compute IR* on, after every step's SCF, every atom's Hirshfeld and Voronoi charges (§ 5.3) | |
| `<label>.spectra.json` | **the result**, at the run's root (`run-<n>/`), not in this call's folder: written by this call's record step and again by the finish (§ 5.5, § 5.11 § 3) | |

The run script `prep` writes (the wrapper, `runwrap.py`) treats the run like
any SIESTA run: it activates the env, runs SIESTA on the ranks and cores per
rank `prep` stated — the launch starts it with them, `-np` / `-omp` from the
job (`submit._counts_of`), and computes none — and logs. **Around the engine it runs the run's own Python** — its
two report steps, `mb_monitor.pyz point started` and `point ended`, which
run the vibration's own steps in their place with the job's python:
`mb_vibration.pyz plan` beside the deck before SIESTA and `record` after it
(§ 5.5, § 5.11 § 3) — and, after a clean engine, marks the call concluded
with the record step's exit status: a failure of the step itself, never
whether a result was written. Whether the run computed its modes is the
run's state, read over its calls (§ 5.11 § 7).

### 5.5 The finish — the job derives its own modes

**A vibration calculation ends with its result, on both engines** *(user,
2026-09-28: "if the task is designed for vibration calculation why ... do we
need another step manually to get this information"; "summarize is something
that summarizes results, not another step to get the result")*. PySCF's deck
writes `<label>.spectra.json` itself. A SIESTA vibration's job walks its run
of points (§ 5.11): the force-constant call's **record step**,
`mb_vibration.pyz record <deck> <output> --exit <rc>`, run by the call's
report step after SIESTA (`mb_monitor.pyz point ended`) in the call's folder
with the job's own python, is **the finish's analysis**. It
reads what the call left and the deck that ran it, derives the modes through
the harmonic path the PySCF deck carries (§ 4.5), and writes
`<label>.spectra.json` at the run's root; the run's finish step
(`finish-run`) rewrites it once no call is left to run (§ 5.11 § 3). **Its failure is the job's**: the wrapper records the finish's exit
status in `<stem>.concluded`, naming the failed finish, and exits with it; the
session log holds its error; and `run_status` reads the job as **failed**
although SIESTA's output ended (`execution/project-layout.md` § 1.6.3) — a
force-constant run without its spectrum has not finished. While the finish
works, and if the job is stopped inside it, the attempt says so too: an ended
output with no marker yet, beside the session log's `finish started:` line,
reads **running**, and **failed** once the monitor saw the process go
(`execution/running-a-job.md` § 4.2). **And it is asked before the run is
paid for**: once the job's python is checked and before SIESTA starts, the wrapper
asks the bundle whether it loads on the job's python (`"$_mb_py" -I mb_vibration.pyz
loads`, which imports the finish with numpy and netCDF4 (§ 6.10.6);
`runwrap._finish_check_block`); a job env that cannot
run it stops there, with a marker saying so (`rc=1 at …; finish cannot load
(mb_vibration.pyz)`), and the attempt reads failed with no run lost. A dry run
has exited before the question. `jobset summarize` derives no run's result
for a vibration: it only summarizes results that exist — here, the
force-constant stages of a displacement sweep (§ 5.9).

**Every input is a record the attempt already holds, read by the reader that
owns it** — nothing is re-derived, and nothing molbuilder resolves on the host
is guessed at on the node:

| input | read from | through |
|---|---|---|
| `SystemLabel`; the species (atomic number per label); the atoms in the deck's order (held first, § 5.2); `FC.First` / `FC.Last` — the atoms the run nudged, read through the one door for engine numbering (`engine_atom_index`); the held atoms are the rest, which in the held-first copy is exactly the set `Geometry.Constraints` names (I6), and a range that is not the trailing run is refused | the deck | the fdf reader, `parse/fdf.py` |
| the axis kinds — which whole-body turns survive (R3) — and the box the run had, its cell | the deck's `engine-offset` block | the block's one reader, `deck_record.extract_engine_offset` — the grammar of every molbuilder block and its one JSON reader, below `script_emit`, which writes them; the box through `deck_record.box_of_run`, the one rule the structure the result states is built with |
| the stationarity criterion (the tolerance the reference geometry was relaxed to, § 5.5), the person's statement (`already_relaxed`), the thermochemistry's temperature (`temperature_K`), the stage's name, and the molbuilder that prepared the deck | the deck's `vibration` block, written by `prep` | its reader beside that one, `deck_record.extract_vibration_record` |
| the force constants | `<label>.FC` | `parse/engines/siesta_fc.py` |
| the reference geometry and its forces (FC step 0); SIESTA's version | the run's output | SIESTA's one reading pass, `siesta_reader` |
| the order back to the user order | the deck's ATOM-METADATA block, its `atom_order` (none for a deck in the user order — [`model/overview.md`](?doc=model/overview.md) § 2.2a, I2, I5) | the block's reader and the order record's, `deck_record.extract_atom_metadata` and `atom_permutation.order_record_of` |
| the masses | every atom's, as `prep` stated them — `chemistry.atomic_mass`, the isotope-averaged standard weights (I3) | the deck's `vibration` block, its reader `deck_record.extract_vibration_record`; written into the result as `equilibrium.masses_amu` (§ 6.2) |

**When the finish fails**, the session log names the reason and the
attempt reads failed. Fix the cause — most often the job env, which needs
numpy and netCDF4. The analysis can be run by hand in the force-constant
call's folder, with the job's env active, by that env's own python —
`"$CONDA_PREFIX/bin/python3" mb_vibration.pyz finish <deck> <output>` — which
writes the spectrum beside that call's deck in seconds; the run still reads
failed: its finish never ended, and its root holds no result (§ 5.11 § 7). To run the force constants again, launch the stage again cold
(`--cold`): launched again warm, the run takes over every call its last run
finished (§ 5.11 § 6); cold, every call runs again from the deck, the force
constants from `FC.First`
([`job-system.md`](?doc=execution/job-system.md) § 5.4, *A stage launched
again*); to change it first, go back to the state saved before its group's
first launch and prep it anew. A deck that carries no `vibration` block is
refused, naming *re-prep the stage*: prepare it again (never launched), or
from the state saved before its group's first launch ([`execution/job-system.md`](?doc=execution/job-system.md)
§ 5.0), and launch it. **A benchmark
trial of a force-constant stage is not finished**: it measures how long a
setting takes under capped SCFs, and modes derived from those would be a
spectrum of nothing, so its job carries no finish and its deck no `vibration`
block.

**What travels, and the env it needs.** The finish runs where molbuilder is
not installed, so its modules travel beside the job as ONE file,
`mb_vibration.pyz` (`runfiles.VIBRATION_BUNDLE`, built from its row in
`runwrap.BUNDLES` by the builder every bundle uses, `runwrap.build`): each
module's own file, imported two ways — from the package, or from the bundle —
like the monitor's readers ([`execution/run-reports.md`](?doc=execution/run-reports.md)
§ 2.3). Its imports are the standard library, **numpy** and **netCDF4** —
which the SIESTA job envs carry for it (`envs/recipes.py`) — and the other
members; the
masses it weights by are the deck's own statement (§ 5.3), so it reads no
mass table.
`prep` writes the bundle beside each phase's deck and marks the stage's
job with it (`Job.finish`, from the deck's own spec); each call's run script
runs its steps; every call is brought a copy (§ 5.11 § 2).

**The API, in layers** — each lower one knows nothing of the one above it:

| layer | module | what it answers |
|---|---|---|
| the oscillator | `oscillator.py`, `sampling.py`, `distribution.py` | one harmonic oscillator's mechanics — the zero-point amplitude, the occupation the thermo sums take — the seed's streams and one coordinate's distribution ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1); in both bundles, beside `vibration.py` |
| the math | `spectra/normal_modes.py` | the harmonic path and the steps after it -- the wavenumbers, the display form, the thermo sums and their grid (§ 4.5, § 4.7) -- which both routes call: the PySCF deck imports them from `mb_pyscf.pyz`; and the path on a stored block (`modes_of_block`), which the reader's check (§ 6.6) and the mechanics' `with_masses` ask |
| the mechanics | `vibration.py` | a mode's mechanics (§ 6.11 § 2) on the oscillator's: the mode geometry the SIESTA Raman phases displace by, the states, the motion, and the modes at other masses through the math's one path (`with_masses`, § 6.11 § 6); in both bundles |
| the analysis, engine-neutral | `spectra/vibrational_analysis.py` | a second-derivative block over the free atoms, the masses, the geometry with its held set and frame → the result (`SpectraResults`): frequencies, both eigenvector forms, the removed motions, the vibrational thermochemistry, the stationarity verdict, and every per-atom row back in the user order through the recorded permutation. The SIESTA finish calls it; the PySCF deck, holding its block in its own process, builds the same blocks from `normal_modes` (§ 4.5, the row below) |
| the PySCF route | `spectra/pyscf_vibration.py` | the rules the PySCF script calls inside its run, imported from `mb_pyscf.pyz`: the HOMO and its orbital window, the Hessian with $d\mu/dR$ (`dipole_derivatives`), the GPU array bridge |
| the SIESTA route | `spectra/siesta_vibration.py` | `read_force_constant_run(deck, output)` gathers the inputs above from the attempt the deck sits in; `_finished(deck, output)` runs the analysis and writes the file; `main`, which the bundle's entry runs |
| the prose | `spectra/methods.py` | the route's Methods paragraph (`siesta_methods_text`), beside every other Methods sentence |

```text
fdf      = the deck, through parse/fdf.py; its molbuilder blocks through deck_record
perm     = order_record_of(extract_atom_metadata(deck))            # held-first, stated by the deck
fc       = read_fc(<label>.FC)                                     # (n_free, 3, ±, N, 3), eV/Å²
ref      = the first step of the output with forces (FC step 0)    # sorted order, as the deck
H_AA     = mean over ± of fc[a, α, ·, b, β], a, b ∈ FREE           # the central difference
H_AA     = ½ (H_AA + H_AAᵀ);  × Bohr²/Hartree_eV                   # symmetrise; → Hartree/Bohr²
λ, L, patterns = vibrational_modes(H, masses_amu, R_ref, held, axis_kind, cell)
rows → user order through Permutation.map_rows_to_user_order          # the deck's order record, inverted once
hessian_eh_per_bohr2 = H_AA, both atom axes in the free list's order   # the block diagonalised, user order (§ 6.2)
write <label>.spectra.json at the run's root:  engine 'siesta', the SIESTA version from the output,
    hessian_eh_per_bohr2, intensities null, the MO block null,
    thermo = vibrational_only_thermo (§ 4.7's second regime),
    hessian_scope 'free'|'all', removed_motions, relaxation (the verdict below and the `relax` call's record),
    engine_metadata {fc_file, fc_displacement_ang, fc_range_engine_1based, fc_asymmetry_max_ev_ang2,
    reference_force_criterion_ev_ang}, config {engine, calculation, stage,
    deck {name, sha256, keywords, blocks, pseudopotentials}}
```

The finish refuses — as the job's failure, with the reason in the session log —
a `.FC` whose row count is not $6\,N\,n_{\mathrm{free}}$, a range whose length disagrees
with the free set, an order record that cannot be read (its two directions
not inverse bijections, its key not a sort's), a deck whose free atoms are not one trailing run, a `vibration`
block that states no `temperature_K` or no `masses_amu` — prepare the stage
anew from the state saved before its group's first launch — or a mass count
other than its atoms', and an output whose reference step describes other
atoms. The modes are at **Γ** (R3) — the
centre of the Brillouin zone, $q = 0$, where every cell moves in phase: a
force-constant run over the cell as given is the Γ matrix; a phonon
dispersion over $q \neq 0$ is a different feature and is not this one. The
thermochemistry is summed at the template's `temperature_K`, carried in the
deck's `vibration` block (§ 5.3), and records no pressure it did not use: a
SIESTA result has no translational term (§ 4.7). Measured end to end through jobset on this
workstation (`tests/test_siesta_vibration_e2e.py`, SIESTA 5.4.2): CO₂ listed
O O C with the carbon held, so the held-first deck is a 3-cycle of the input →
four modes — a degenerate bend pair moving the oxygens in the (x, y) plane, two
stretches along z — two motions removed (the turns about the carbon, about x
and about y), the oxygens reported as atom indices 0 and 1 and the carbon as atom index 2, the user order — the
spectrum written by the launch itself.

**What the finish judges.** Stationarity: SIESTA
evaluates the undisplaced geometry as its FC step 0 before the first nudge,
and its forces are the first `siesta: Atomic forces` block of the run's
output — printed because every SIESTA deck writes `WriteForces` and
`WriteCoorStep` true, which no form or stage may turn off (`role`,
[`template.md`](?doc=engines/template.md) § 6.4; SIESTA prints neither by
default, and without them the finish would fail after the whole
force-constant run). The finish reads them (SIESTA's one reading pass, `siesta_reader`, one pass over the run's output for the version, the geometry and the forces)
and writes `relaxation.max_force_eh_bohr` — the largest over the **free**
atoms (R5) — beside `max_force_all_atoms_eh_bohr`, and `converged` judged
against **the force the reference geometry was relaxed to** — the stage's
`relax_force_tol`, the one the `relax` phase runs to; for a displacement
sweep's later stage that took the relaxation over, the tolerance the first
stage's run relaxed to, which its relaxation record carries (§ 5.9); and,
when the structure is stated relaxed, the same `relax_force_tol` — the one
the statement is judged against — resolved by `prep` and
recorded in the deck's `vibration` block, so `prep` and the finish say one
thing; `engine_metadata.reference_force_criterion_ev_ang` records the
number used. The positions the projection and the artifact use are the run's own
reference geometry, its FC step 0 (§ 5.11 § 3). The judged
number is the **largest absolute Cartesian component** over the free atoms, the
convention the PySCF deck's own check uses (§ 4.3). Above it the block carries a warning naming the number and
the one remedy for how the geometry was reached — **one text,
`vibrational_analysis.nonstationary_remedy`, which `prep` (§ 5.8) and the
PySCF deck (§ 4.3) write too**, each leading with the step that can always
be taken first — if this stage has been launched, go back to the state saved
before its group's first launch (what a launched stage computes is not prepared again,
[`job-system.md`](?doc=execution/job-system.md) § 5.0; one never launched is
prepared again): when this stage's run relaxed it, give it more relaxation
steps (`relax_steps`) and prepare its group again — its run relaxes first —
or launch it again cold (`--cold`): every call again, the relaxation from
the structure at the steps it has (§ 5.11 § 5, § 6); when a displacement
sweep's later stage took the relaxation over from the first (§ 5.9), the
first stage is the one to relax again — from the state saved before *its*
group's first launch, which leaves every run made since behind, the later
stage's first launch then taking the new relaxation; or that stage launched
again cold, and the later stage launched again with `--from` naming its new
run;
when the person stated it relaxed, relax first — or keep the run knowing that.
The finish says it in the session log, and the viewer's relaxation row shows
the force. And the block's honesty about its own numerics:
`engine_metadata.fc_asymmetry_max_ev_ang2` is $\max\lvert H_{ij} - H_{ji}\rvert$ over the
free block **before** it is symmetrised — the first number to look at when
`FC.Displacement` is suspected of being too small (noise) or too large
(anharmonicity); on a block whose off-diagonals vanish by symmetry — H₂ on
its axis, measured 10⁻¹² eV/Å² — it says nothing, and an atom at a
low-symmetry site shows it from one free atom on.

**What the measurement taught** (H₂ with one atom held, GGA/DZP, § 9): the
unrelaxed experimental bond, 1.27 eV/Å on the reference step, gave 3358 cm⁻¹;
the same bond relaxed to 0.02 eV/Å gave 3024.4 and to 0.001 eV/Å gave 3022.3
at the same step — a tenth of the frequency from the missing relaxation, two
wavenumbers from the tolerance. The δ ladder is § 9's second table.

### 5.6 What is absent, never zero — and the transport connection

**Raman on SIESTA is the optical phase of the one vibration run** (§ 5.11),
the method's § 3
([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)):
asked by *Compute Raman* — the setting both engines share (§ 3.1) — for
the modes *Raman for* picks, every mode unless a frequency range is given:
SIESTA's optical calculation at $\pm\delta Q$ along each, and the strength
derived at a laser the person names after the run (§ 5.11 § 10). What its
numbers mean in a cell holding metal — the value at the laser defined, the
static one not — is the method's § 3.1
([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)). **The infrared comes from the force-constant run's own
charges** (§ 5.10 ②), asked by *Compute IR*: every atom's Hirshfeld and Voronoi charge at every
nudge, from which the spectrum viewer gives the free atoms' infrared — their
dipole by their charges, the free atoms being the system the vibration was
described for
([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 0, § 2). Born effective charges from the Berry-phase polarisation are the route
for an insulating crystal, and SIESTA computes them for an insulator only; a
junction is metallic. The molecular-orbital block is absent because a periodic
system has a Fermi level, not a HOMO. The force-constant call relaxes
nothing — the run's `relax` call does, before it, unless the box is ticked
(§ 2.2, § 5.11).

**Why the SIESTA route exists at all — consistency of the potential-energy
surface.** A junction study is a chain: relax → find the vibrations →
displace along one → compute transport. Done in one program, every step sees
the same pseudopotentials, the same numerical orbitals, the same functional,
the same slab and k-points; done in another, the mode displaced along is not a
mode of the system the transport runs through. One program is not by itself
one set of settings: a vibration under lighter settings than the relaxation
and the transport shows a leftover force at the relaxed geometry, and what
that force does and does not change is § 2.2a. And the modes differ in the way
that matters — a mode of BDT on gold includes the Au–S interface stretching,
`Au ⟷ S — C₆H₄ — S ⟷ Au`, which is what modulates the electrode–molecule
coupling and which an isolated-molecule calculation cannot produce.

Two levels of that connection — the first built (a mode's frame set,
§ 5.10 ③, and transport at every frame,
[`engines/transport.md`](?doc=engines/transport.md) § 2a.9), the second not:

- **Level one — displace along a mode and look.** $\mathrm{positions}(Q) = R_0 + Q\cdot L$
  swept from negative to positive gives real geometries caught at successive
  points of one vibration; transport at each gives how the current-carrying
  ability changes across it (`Q < 0`: Au–S shorter, stronger coupling). The
  PySCF deck already does the displacement half for its electronic-structure
  probe (§ 4.8). **How far is $Q$**: its reference is physical — the
  zero-point amplitude $Q_{\mathrm{rms}} = \sqrt{\hbar/2\omega}$ and its thermal growth, exactly the
  amplitudes [`web/spectra.md`](?doc=web/spectra.md) § 4.1 derives for the
  animation — and the extent a frame set samples is the person's, stated
  beside that reference (§ 5.10 ③); both pair with the **canonical**
  eigenvector only: paired with another eigenvector convention, every
  amplitude is out by a mass factor.
- **Level two — the coupling itself.** `FC.Save.dHS` writes how the Hamiltonian
  and overlap change when each atom moves; combined with a mode's pattern that
  is the electron–vibration coupling for the mode, the systematic route to
  inelastic tunnelling spectroscopy [Frederiksen2007, Galperin2007]. A research
  capability, recorded so the design does not foreclose it.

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

### 5.7 What it costs, by construction

$1 + 6\,n_{\mathrm{free}}$ force evaluations, each a whole-system SCF started from the
reference step's density, and the memory of one SIESTA SCF whatever $n_{\mathrm{free}}$ is.
For 300 atoms with 50 free: 301 evaluations instead of 1 801. There is no
all-atom matrix anywhere in the route, which is why it is the one that scales
to a junction (compare § 4.4's last row). Holding atoms buys exactly the
proportion of evaluations it removes, and nothing on the size of each.

### 5.8 The checks a SIESTA vibration is told before it runs

`validation/spectra.py::siesta_vibration_checks`: every atom held is an error
(nothing to nudge); an index outside the structure is an error; with atoms
held, the rank-derived count of surviving motions and how many modes will be
reported (R7), and the statement that the held atoms sit outside the FC range
so no force constant is taken with respect to them, that frequencies are those
of the free atoms in the static field of the held ones, that thermochemistry
is vibrational-only, that every atom's charge is recorded at every nudge
when *Compute IR* is on (the free atoms' infrared, § 5.10 ②) and that Raman comes from the optical calls *Compute Raman* asks
for (§ 5.11 § 10); *Raman for* at `range` with neither bound, or with the
minimum above the maximum, is refused — a range stated nowhere, two bounds
that conflict; the precondition
(§ 2.2): with the box unticked, an info line that the run relaxes first, its
`relax` phase, to
the template's force tolerance, before the force constants; with it ticked, a
**warning** that the frequencies will be off if the structure is not relaxed
at this level of theory, and that the finish measures the reference-step
forces against that tolerance (§ 5.5); the relaxation-record findings of
§ 2.2 when the structure carries one; and the
unconsumed-region-label notice every kind carries. With the box unticked
the relaxation's outcome is the run's own: the finish judges the largest
force on the moved atoms at the force constants' reference step — the
geometry the `relax` call reached — against this calculation's tolerance
(§ 5.5), as information when within it and as a **warning** when
above it, naming the one remedy (`vibrational_analysis.nonstationary_remedy`).
The SIESTA engine validator defers its own *held during relaxation* line on
this kind — one fact, one finding ([`science/validation.md`](?doc=science/validation.md) § 7).

### 5.9 The displacement sweep — how converged the force constants are

**Why** ([`science/normal-modes.md`](?doc=science/normal-modes.md) § 4b.6 C).
A force constant is a finite difference of forces: too small a nudge drowns
in the SCF's noise, too large picks up anharmonic terms. The check is to take
the force constants at two or more nudges and see them agree — the
frequencies, $\omega(\delta) \approx \omega(\delta/2)$, and the matrix they come from, $H(\delta) \approx H(\delta/2)$,
with the matrix's own symmetry $H_{ij} \approx H_{ji}$ as each run's internal
diagnostic. § 9's H₂ ladder is why a finer-mesh stage belongs beside the δ
stages: there, most of the drift was the grid.

**Describing it.** A sweep is a ladder with more than one stage, each with
its own `fc_displacement` (or `mesh_cutoff`) as a stage override. **Every
stage is one run of points** (§ 5.11), and **a later stage continues from
the first**: its first launch takes the first stage's `relax` call over
from that stage's newest run, which must have finished, so every stage's
force constants are taken at one relaxed geometry (§ 5.11 § 6) — `--from`
names another run to take it from, and `--cold` takes nothing, the stage
then relaxing on its own ([`execution/job-system.md`](?doc=execution/job-system.md)
§ 5.4). It builds on the first stage, so it never shares that stage's job:
the groups a new sweep is numbered with are 1 2 2 …
([`execution/job-request.md`](?doc=execution/job-request.md) § 3.3). Each stage's job writes its own result in its own run
(§ 5.5) — its `<label>.FC`, its output, its `<label>.spectra.json` — the raw
data at that displacement, never merged or moved.

**The summary: `jobset summarize task`** — `summarize` summarizes results that
exist (§ 5.5). On a SIESTA vibration with two or more stages it
reads each stage's newest attempt through the layout's doors, and each
spectrum through the one typed reader. It writes
**`<label>.fc-sweep.json`** at the calculation root (schema
`molbuilder/fc-displacement-sweep@2`, `spectra/displacement_sweep.py`) and
prints the same record as text; the Results tab opens the record at the
calculation root (the `fc-sweep` presenter), which draws every key below. A
stage without a result says why in its run's state, read over its calls
(§ 5.11 § 7), or, with no run yet, in the ready door's words: not launched,
queued or running is
**pending**, never a failure; a run that failed, one that finished without
its spectrum (its finish did not write it; the run's session log says why), or a
spectrum the reader refuses is **failed**, with the reason. A PySCF vibration
has no sweep: its pair in the kind table names none (`sum`), and `summarize
task` answers it as it answers every pair that adds nothing up.

**Nothing is lost and nothing is copied.** Each stage's files stay where its
run wrote them, and the record names each by its path from the calculation
root; it adds only what the comparison derives:

| the record's key | what it holds | how |
|---|---|---|
| `stages[]` | per stage: its name; the paths of its attempt, its spectrum and its `.FC`; what it varies (its own overrides of the template); the displacement SIESTA used (`fc_displacement_ang`, from the stage's spectrum, which read it from the `.FC` header) and the atoms it nudged, `fc_range_engine_1based` — `FC.First … FC.Last` in SIESTA's numbering, the deck's held-first order (§ 6.2); its asymmetry diagnostic; its stationarity verdict with the largest free-atom force and the criterion; its mode and removed-motion counts; SIESTA's version | read from the stage's spectrum |
| `modes[]` | per mode of the reference stage (the first with a result): its frequency at every stage, the matched mode's index there, the shapes' overlap, the change from the reference, the spread across stages, and a flag when a tolerance was given | modes matched **by shape**: the overlap of the mass-weighted eigenvectors over the free atoms, assigned one-to-one so the total overlap is largest (`scipy.optimize.linear_sum_assignment`) — ranks swap between displacements when two modes are near-degenerate, and matching by rank would compare different motions |
| `force_constants[]` | per stage against the reference: the largest change of any force constant over the block both nudged, in eV/Å², and that change relative to the largest constant | $H(\delta)$ from each stage's raw `.FC`, through the one reader (`parse/engines/siesta_fc.py`) |
| `tolerance_cm1` | the threshold a person gave (`summarize task --tolerance-cm1 X`), or `null` | a mode is flagged when its spread exceeds it; without one nothing is flagged — the numbers are stated and the judgement is the person's |
| `pending[]` | stages whose result is still to come: the stage, its attempt, its state (described; prepared and not launched — *ready to launch* or *waits for*, the ready door's; `queued`, `running`) and the detail of the door that answered | |
| `failed[]` | stages whose run ended without a readable result: the stage, its attempt, its state (`failed`, `finished` without the spectrum, `unreadable`) and why | |
| `generated_at` | when the record was written | by the clock every record of a run is stamped with (`runrecord.stamp`: UTC, to the second, `Z`) |

`stages[]` also carries `varies_units` — the catalogue's unit for each value
a stage varies (`fc_displacement` is in Bohr, the Å beside it is the
displacement SIESTA used). A sweep across stages that describe different
atoms or **were measured at different geometries** — an atom more than
10⁻⁶ Å from where the reference stage's result states it (§ 6.10 § 3) — is
refused by name, the last with
how far an atom moved between them: a relaxation's change reported as the
displacement's would be a wrong answer that looks right — its way out read
off the two results: where one relaxed and the other was stated relaxed,
`already_relaxed` stated alike on every stage, from the state saved before
their groups' first launch; else the later stage launched again with
`--from` naming the reference stage's run, whose relaxation it takes over. **Two modes a few
wavenumbers apart can mix between stages**: a low overlap there is the pair
turning within its own plane, not a changed motion, and the presenter says
so beside the table.

### 5.10 From a mode to the current — the response screen *(②, ③, ①'s bond stretches and the PySCF arm built — ③'s sets the motion toolkit's; ①'s `rigid_share`, ④, ⑥ and the `electronic` half of ⑤ decided, not built)*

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

**The question** *(user, 2026-09-28: "we fix most of the metal atoms, and
leave the molecule and the anchoring Au for vibrational mode calculation with
siesta, but need a way to find the best vibration mode for next step of
transport calculation")*. A junction's force-constant run gives 30–50 modes,
and transport along a mode costs a TranSIESTA device SCF per displaced
geometry, so a few modes are chosen. Science § 4c says what to choose them by —
the change of the conductance a mode's motion causes, $\langle\Delta G\rangle_\nu/G = \tfrac12\,T''_\nu\,\sigma_\nu^2/T_0$
at a stated temperature — and that cheaper electronic numbers can screen for
it. This section says how the tool computes each number. Every piece reuses one
that exists:

| exists | reused for |
|---|---|
| both eigenvector forms and the zero-point amplitude of every mode (§ 6.3) | the frames and the modes' character |
| the frame set — one multi-frame pair written by the motion toolkit — a mode's own set in any state, snapshots of every mode, or a set the person builds — each frame's weight and the maker's rows in its own (③; `engines/vibration-frames.md` § 5; `engines/transport.md` § 2a.9, V1.25) | the one interface between a vibration and every run along its modes |
| the axis rule — a stage carries a sub-level for each axis it varies over (`engines/transport.md` § 2a.11) | a level per frame inside one run, the shared runs once |
| the job's own finish, a bundle that travels (§ 5.5, I22, I23) | each frame's electronic result, written by its own job |
| `summarize` over results that exist — nothing lost, nothing copied, matching by shape (§ 5.9, I25) | the response of each mode across its frames |
| the PySCF probe (§ 4.8) | the free molecule's answer (V1.27) |

**The pieces, cheapest first.** Each is one addition with its own decision.

**① The character of each mode — derived when the result is read** (no
calculation, and no new label). **The anchor is the held atoms** *(user,
2026-09-28: "the anchor is the fixed atoms. we don't specify the anchor, the
atoms is labeled already with fixing or unfixed")*: the free atoms are what
the person let vibrate — the molecule and the gold left free with it — and
the result file already carries which atoms are free, their elements and the
geometry (§ 6.2). Served by `/api/spectra/load` beside the element shares
(`motion_share_by_element`, the per-atom shares the result states summed by
element, § 6.6) and never stored:

- the element shares among the free atoms — the result's `motion_share`
  summed by element, as the viewer shows it (`web/spectra.md` § 4.2);
- `rigid_share` — the part of the free atoms' mass-weighted motion that is
  whole-body: its projection onto the free part's three slides and three
  turns about its centre of mass — the extended molecule sliding or rocking
  as a unit against the held anchor, the molecule's tilt among it;
- `bond_stretches` *(built 2.90.0)* — for **every bond a mode can move**:
  every bond of the structure with a free atom at one end or both, a bond
  to a held atom among them (a held atom's $L$ is zero); a bond between two
  held atoms never moves — its change, its width and its straight-line
  stretch are zero in every mode — and is left out. **The bonds are the
  vibration's bond rule** *(the user, 2026-11-28: "Covalent radii × 1.2")*:
  two atoms are bonded when closer than $(r_a + r_b)\times 1.2$, the radii
  ASE's table (`ase.data.covalent_radii`, Cordero et al. 2008), the rule's
  one home `chemistry.bonds_of` — its measured cases there
  ([`model/chemistry.md`](?doc=model/chemistry.md) § 4) — computed on the
  host where the result is read (`SpectraResults.vibration`) and handed to
  `vibration`, which travels beside a job and holds no table. **A bond
  across the cell's boundary is found by its nearest image** along each
  axis the calculation repeats — which axes those are,
  [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md)
  § 2's, on the engine's kinds (`cell.engine_axis_kinds`: none on PySCF,
  one molecule in free space) — by the one image rule, `cell.nearest_image`;
  the bond's vector, its direction $\hat e_{ab}$ and the length its change is
  measured from, are that image's, its translation whole lattice steps.
  **One bond per pair**, the nearest image's: a pair bonded through two
  exactly opposite images (a 2×2 layer) loses nothing — their vectors are
  $\pm\mathbf s$, so their widths are equal and their straight-line
  stretches agree to second order — and a pair bonded through images at
  another angle keeps the nearest alone. Why the page's sentence under the viewer keeps its own
  nearest-neighbour yardstick is [`web/spectra.md`](?doc=web/spectra.md)
  § 4.2's. Per bond, the load door serves (a
  view, never stored): its length, its change per unit $Q$,
  $b = (\mathbf L_a - \mathbf L_b)\cdot\hat e_{ab}$, $\hat e_{ab}$ from $b$
  to $a$, its r.m.s. stretch at the thermal amplitude, $\lvert b\rvert\,\sigma(T)$,
  in Å, and **the bond's own zero-point width**,
  $w_{ab} = \sqrt{\sum_k b_k^2 Q_{\mathrm{zp},k}^2}$ over every real mode —
  the r.m.s. of that bond's length in the ground state, to first order,
  temperature-independent: the yardstick each frame's **straight-line
  stretch** — the bond's change less its first-order part — is read against
  (science [`vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
  § 2b.6 defines and derives both; the frames' check is
  [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4.1,
  the probe's § 6.11 § 4).

It says what kind of motion each mode is — internal, at the contact, the
free part rocking against the anchor, the gold moving — a filter and not a
ranking (science § 4c.3, the antisymmetric stretch).

**② The charge each mode moves — from the force-constant run itself**
(D3). The force-constant deck asks for the population analysis at
every step when *Compute IR* is on — `Charge.Hirshfeld` and
`Charge.Voronoi`, SIESTA 5.4.2's spellings (§ 5.3).
**Measured on the toy junction** (22 H, two free, 2026-10-24): 13 force-constant steps, 13 Hirshfeld and 13
Voronoi blocks — one of each per step, every atom in each — each block
summing to zero within 1.2 × 10⁻⁵ e; a free atom moved off the chain's axis
(along x or y) leaves the charges unchanged both ways, moved along it (along
z) changes them with opposite signs, as the chain's symmetry asks; molbuilder's reader reads the
output without a warning, and the modes are the earlier run's to the last
digit. **Both partitions are read, every
number carries the partition it came from, and the viewer shows Hirshfeld
unless the person picks Voronoi** *(user, 2026-10-24: "both on"; "default to
hirshfeld")* — how the two differ and why Hirshfeld is shown first is
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 1a, and the viewer's switch is [`web/spectra.md`](?doc=web/spectra.md)
§ 3.2.

**The finish stores the charges; what is asked of them is derived when
asked.** The finish reads each step's two blocks through SIESTA's one reading
pass (each step's `charges`, [`model/parse.md`](?doc=model/parse.md) § 4a) and
writes them into the result whole, in the user order through the deck's
order record — `partial_charges` (schema 11, § 6.2): every atom's charge at
every step, by partition, beside each step's displaced atom, axis and side,
and the step $\delta$. Nothing a person chooses is baked into the file. **The set
is the free atoms**, the system the vibration was described for — no other
set is offered, by any door *(the user, 2026-10-28: "whatever is free is the
whole thing that we're trying to calculate … whatever is fixed … is not
taking into consideration"; "I see no point at all to select any atoms")*.
What a person asks of the charges — light polarized along a direction
$\hat e$, a partition — is derived on request by **one function**,
`spectra.infrared.infrared_view`
([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 2): per mode, the free atoms' dipole change $\partial\mu/\partial Q$ (a vector, so any $\hat e$ is a dot
product after the run), its infrared strength along $\hat e$, $A(\hat e)$ — or, where
the result holds no atom, the orientation average, a free molecule tumbling
(science § 2.3) — its rank,
and its verdict at the share asked — each mode's `ir_active` and the view's
`cut`, by the one rule at the infrared band floor (`activity.channel_cut`,
§ 6.6), as the Raman view states its own (§ 5.11 § 10) — and the charge the
mode moves into or out of them, $\partial q_F/\partial Q$. Two doors
ask it, each through the one door that answers a result's infrared by where it
comes from (`spectra.infrared.infrared_view_of`: the charges' here, a PySCF
result's own dipole change through `dipole_view`), each with the share
(`activity_share`): the spectrum viewer's load (`web/spectra.md` § 3.2) and a person's
script (`molbuilder.postprocess.infrared_view`). The view has no file of its
own: no export writes it. A result from a deck that
asked for no charges — *Compute IR* off (§ 3.1), its `phase_ir` *not
requested* — states none — `partial_charges` null — and the view says why,
in the result's own facts (`spectra.infrared.no_charges_reason`); a PySCF
result states none, its infrared being the dipole's own (§ 4.6). It is the periodic
analogue of PySCF's $\partial\mu/\partial R$ (§ 6.4): a molecular dipole is undefined in a
periodic metal (science § 4b.7), the charge on the free atoms, by a stated
partition, is not.

**③ The frame set — the motion toolkit's** (D6, D7;
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)). A
vibration's frames are written by the motion toolkit, which reads this
calculation's modes and decides nothing a calculation over the frames needs
to know: **a mode's own set** — frame 0 the geometry the Hessian was taken
at, then the Gauss rule of the mode's state along it, a thermal set's spread
stated by a temperature (§ 4 there; science § 5) — and **snapshots of the
whole molecule**, every mode drawn from its own state (§ 3 there; science
§ 2c). Two doors ask for a mode's own set — `molbuilder frameset from-mode`
and the spectrum viewer's *Write frame set…* ([`web/spectra.md`](?doc=web/spectra.md)
§ 4.3); a script asks for either kind. What every set reads, keeps and writes
is the toolkit's (§ 5 there).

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

**The PySCF arm** (V1.27, D8; built 2.89.0). The probe computes at the same
nodes — the thermal state's at the probe's temperature, three by default — so
its SCFs give each orbital's average over the state and its shift, which the
record holds, and the slope, $g_\nu$ and the Huang–Rhys factor, which the load
door derives and the page shows (§ 6.11 § 4; D8's *"$g_\nu$ is written"* read
so, § 9 item 5). V1.24's matching maps the
free molecule's modes onto the junction's by the overlap of their shapes over
the molecule's atoms, so the isolated-molecule screen (the discussion's first
stage) points at junction modes.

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

### 5.11 One run of points — relaxation, force constants and Raman, each SIESTA call a point of the run

> **The user, 2026-10-25**: *"i don't see why pyscf can do all this in one
> run, while you struggle so much. there is no intrinsic difference"*; *"i
> choose B"* — one run for the relaxation, the force constants and Raman,
> PySCF's shape; *"consolidate how these steps are joint, and how output
> record/log are correctly unified to save in one place for parser"*; *"it
> should share the same structure as pySCF results … keep all consistency"*;
> *"make sure the monitor probe etc should be integrated correctly"*; and
> before that: warm start and continue, status, every SIESTA datum in a
> structured NetCDF with its meaning and parameters beside an index, the
> shell and Python each doing their part, every run's normal records kept,
> each deck with the right labels and held atoms, the broadening chosen when
> the result is presented. The science is the method's:
> [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
> § 3. The relaxation is the run's first phase, as PySCF's Phase 0
> is (§ 4.2). **Each call runs in a folder of its own**, a point of the
> run (§ 1 below): three SIESTA calls in one directory would write over each
> other's `.DM` and `.XV`.

**Why "optical".** The word is SIESTA's. A Raman *optical call* is one SIESTA
run with `OpticalCalculation` on, which computes the molecule's optical
response — ε₂(ω), the imaginary part of its dielectric function: how it
absorbs light at each photon energy. molbuilder runs one such call at the
reference geometry and one on each side of every picked mode, and a mode's
Raman strength is how that response changes as the molecule moves along it
([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3). So `optical/` is the folder holding those calls, `[optical]` the
settings they read, and `<label>.optical.nc` their one data file
([`model/datafiles.md`](?doc=model/datafiles.md) § 9.3).

#### 1. The shape — PySCF's run, in SIESTA's calls

**One stage, `freq`, on both engines: one prep, one launch, one run, one
job.** PySCF's run is one script whose phases call PySCF inside its own
process (§ 4.1). SIESTA is a separate program, so each of its phases is one
or more SIESTA calls, **each call a point of the run** — a run of points,
its words, data, walk, index, report steps and rules the framework's
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)), this
section only what is the vibration's own — walked in order by the run's
walk, with the vibration's own steps around each call's engine. Prep fixes
every setting in each phase's deck; the job works out only
coordinates, as PySCF's script does (`mol.set_geom_`), and SIESTA reads them
from a file beside the deck (`%block AtomicCoordinatesAndAtomicSpecies <
coordinates.fdf`, libfdf's own syntax — verified, § 12).

| phase | PySCF, in its process | SIESTA, its calls, each a point | runs when |
|---|---|---|---|
| `relax` | Phase 0, geomeTRIC (§ 4.2) | one relaxation — `relax_type`, `relax_steps`, `relax_force_tol`, the held atoms in `Geometry.Constraints` | the structure is not stated relaxed (`already_relaxed`, § 2.2) |
| `fc` | Phase 1–2: the equilibrium SCF, the Hessian (§ 4.3–4.5) | one force-constant run (§ 5.3–5.4), every step's charges with it when *Compute IR* is on; then Python: the modes (§ 5.5's analysis) and the infrared's charges | always |
| `optical` | Phase 3, the polarizability sweep (§ 4.6) | one single point with the optical calculation per frame: the equilibrium, then $+\delta Q$ and $-\delta Q$ along each mode *Raman for* picks | *Compute Raman* is on (§ 9) |
| the finish | the script writes the result | Python: the result pair and the data file | always |

The settings are one stage's, so every phase of **one calculation** computes
with one model — the relaxation at the basis, functional, mesh and k-grid of
the modes it serves (a relaxation at one k-grid and mesh — 5×5×1 and
400 Ry — serving modes taken at another — 1×1×1 and 300 Ry — cannot arise
in one stage). A
**displacement sweep** (§ 5.9) is the one case that measures several models
at one geometry, on purpose: its later stages take the first stage's
`relax` call over, so the relaxation is computed once (§ 6).

#### 2. On disk — the stage, and one run holding every record

Every name is the run's grammar's (`job-contracts.md` § 2.2a): the stage
segment is the token, `01_freq`; the walk's files are a run of points'
(`runfiles.GroupNames.of_points`, `<stem>-sweep`).

```text
<calculation>/
  task.json  job-request.json  job-set.json  prepared-with.json
  01_freq/                                  THE STAGE -- prep's, copied into each run's points
    relax/    <label>_01_freq.fdf  <label>_01_freq.run.sh  coordinates.fdf  <label>_01_freq.molwatch.log
    fc/       <label>_01_freq.fdf  <label>_01_freq.run.sh  coordinates.fdf  …
    optical/  <label>_01_freq.fdf  <label>_01_freq.run.sh  coordinates.fdf  …
              each phase's deck, every setting, by the one deck writer; its run script, rendered
              for the phase; the structure's coordinates (§ 4); the progress-log seed; and
              mb_vibration.pyz -- the vibration's own steps: plan, record, finish-run --
              and mb_monitor.pyz -- the monitor, and the report steps every point runs
    <species>.psml                          each species' pseudopotential (the calculation's
                                              `pseudos/`), brought into every call
    launch/   <label>_01_freq-sweep.sbatch  the header (prep); the walk script and its log (launch)
  01_freq/run-0/                            THE RUN -- one job; a run of points' container,
    run.json                                  its one launch record
    <label>_01_freq.points.json             THE INDEX, every run of points' one (runs-of-points.md
                                              2.3): every call -- what it is, what it needs and must
                                              hold, how it ended as the job saw it; the finish step's entry
    notified.json                           the run's notification record (§ 7, § 7a)
    <label>_01_freq.monitor.log             the run's own monitor log: the notify verb's lines,
                                              the run speaking as one run (§ 7a)
    <label>.spectra.json  <label>.spectra.nc the result: the force constants' record step's, then the finish step's (§ 8)
    <label>.optical.nc                      every optical call's values, rewritten as each ends (§ 8)
    relax/                                  A POINT -- a run folder, as a transport point is:
      calcdir.json                            its place record (run, below run-0)
      <label>_01_freq.fdf  coordinates.fdf    the deck (the stage's copy), its own coordinates
      <label>_01_freq.run.sh  mb_monitor.pyz  its run script and monitor (the stage's copies)
      <label>_01_freq.out  …scf-timing.log   its output and SCF timing
      …runwrap.log  …monitor.log  …util.csv  ….concluded   its own records
      <label>.XV  <label>.DM  <label>.CG …    SIESTA's
    fc/                                     … <label>.FC  <label>.FCC  <label>.DM
    optical/                                a container (stamped): the run's own copy of the stage's
                                              optical/ files -- its deck, run script, coordinates and
                                              bundles -- and the pseudopotentials, then the optical calls below it:
      f000/  f001/  f002/  …                … <label>.DM (the seed)  <label>.EPSIMG  <label>.contrib.EPSIMG
```

**Each call has its own folder** because SIESTA names its files by the
label: two calls in one folder would write over each other. **Each call is a
run folder** (`calcdir.json`, role run, below the run's `run-<n>/` — the
level `calcdirs.where` reads as a point; `optical/` between them a container,
stamped as every container is, invariant 6b), so everything a run has, it
has: its own run script, monitor, session log, SCF timing log and
conclusion, the call started once in its run (`execution/project-layout.md`
§ 1.6.1). **Once per run, at its root**: the launch record, the index,
the result pair and the data file. `coordinates.fdf` is a fixed name on no
label: a row of the catalogue (`runfiles.fixed`), so the file card and the
checkpoint know it.

**A run keeps its files** *(the user, 2026-11-21: "A run keeps its files")*.
The calls the force constants plan are opened while the run goes, so the run
holds its own copy of what they run from: its `optical/` container gets the
stage's `optical/` files — the deck, the run script, `coordinates.fdf` and
the bundles — and the calculation's pseudopotentials when the run is opened,
and every optical call is filled from that copy, on the node and by a launch
that opens one again. A prep of the stage while the run is queued or going
changes only the next launch
([`execution/job-request.md`](?doc=execution/job-request.md) § 5). The
steps that plan the calls are the run's own release's, the copy its
force-constant call holds: a stage prepared before 2.77.21 carries steps that
fill the calls from the stage's `optical/` when they are planned, as they
always were — so a prep meanwhile still reaches them — and a run opened before
2.77.21 holds no copy, so its calls' later steps read the stage too. A prep
meanwhile is the same calculation (prep refuses one that is not), so the deck
the data file cites and the one such calls ran differ only in lines that
compute nothing. The container's copy holds no
result: the Results tab opens nothing in it, and lists its files by their
catalogue rows.

**Who makes each folder and file** *(the user, 2026-10-25: "who take
charge in construction of the f* dirs")* — **every hand-over is launch's,
decided on this machine and recorded in the ledger, as every hand-over is**
(`job-system.md` § 5.4, *What a run takes from other runs is one
hand-over*); the node makes only what cannot be known before the force
constants exist — the optical calls, each with its start's record
(`.continued-from`, naming this run's `fc`), whose files the walk's loop
step copies:

| who | runs on | makes |
|---|---|---|
| **prep** | this machine | `01_freq/` and one folder per phase the stage's settings turn on (`vibration_phases.phases_on`: `relax/` unless the structure is stated relaxed, `fc/`, `optical/` when *Compute Raman* is on) — each with that phase's deck, its run script (its two report steps, the vibration's steps their arguments, § 3), the structure's `coordinates.fdf` and the progress-log seed; the bundles; `launch/` with the header; the stage's first run, `run-0/`, opened and stamped as every prepared stage's is (`materialize.open_sweep_run`: the run, its `optical/` container with the run's own copy of the optical phase's files, and the calls every run of it holds — `relax/` when on, `fc/` — each with its phase's files, as a transport prep opens its points) |
| **launch** | this machine | `run-<n>/` — the first launch takes the `run-0/` prep opened, a launch again opens the next through the same opener (`materialize.open_sweep_run`) — and its `run.json`; the walk script and its log in `launch/` (`submit._points_walk`, the one walk of a run of points); **the call folders it can know, through the one opener** (`open_run` + the copier, § 3): `relax/` and `fc/` on every launch, and on a warm launch every call taken over from the last run (its index names them, the optical ones included) — each taken-over call copied whole, its `.continued-from` written; a displacement sweep's later stage, the `relax` call taken over from the run it continues from, each file named for this stage (§ 6); a `relax` call not done, its warm files copied in; an optical call not done, opened again from the run's `optical/` copy with the `coordinates.fdf` its planning wrote and its start's `.continued-from`, naming this run's `fc` (§ 6); `fc`'s seed, one hand-over — its `.continued-from` written now, `relax`'s `.DM` copied by the walk just before `fc` runs; the index, every call it knows in the listing order ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 3, operations 2–7) |
| **the report step before the engine** — `mb_monitor.pyz point started`, every point's, which runs the vibration's **plan step**, `mb_vibration.pyz plan <deck>`, in its place | the node | the call's start into the index (the report step's); the call's coordinates where they are another call's result — the force constants' from the `relax` call's output — and what its entry keeps of it (the plan step's); the run's `start`, once (the report step's, § 7a) |
| **each call's run script**, bash | the node | in its own folder: the output, the SCF timing log, the session log, the monitor log and `util.csv`, the conclusion; SIESTA's own files |
| **the report step after the engine** — `mb_monitor.pyz point ended`, success or failure, which runs the vibration's **record step**, `mb_vibration.pyz record <deck> <output> --exit <rc>`, in its place | the node | the call's end, exit and verdict into the index (the report step's); the call's facts and outcome; the force constants' analysis — the result pair at the run's root — and the optical calls planned, each folder through the opener's travelling core (`calcdirs.record`, the copier) from the run's own copy in its `optical/` container with its `coordinates.fdf` and its start's `.continued-from`, naming the run's `fc`, and its index entry; an optical call's $\varepsilon_2$ and facts into `optical.nc` (the record step's); once no call is left to run, the index closed and the finish step run (the report step's) |
| **the finish step** — `mb_vibration.pyz finish-run <deck>`, run by the report step that leaves no call to run | the node | the result pair and the data file, final; the report step stamps its entry in the index — started, ended, exit — and sends the run's `finish` (§ 7a) |

**Where each datum is stored** — nothing derived in any file; `raman_view`
derives from `optical.nc` on request (§ 10):

| data | file | where |
|---|---|---|
| SIESTA's raw files of a call | `.out`, `.FC`, `.DM`, `.EPSIMG`, … | the call's folder, never moved |
| what each call is, from what, how it ended as the job saw it; the finish step | the index `<label>_01_freq.points.json` — one per run | `run-<n>/` root |
| the notifications sent for the run | `notified.json` | `run-<n>/` root |
| modes, charges, the relaxation record, Raman's citation | `<label>.spectra.json` + `.nc` | `run-<n>/` root |
| every optical frame's $\varepsilon_2(\omega)$, every parameter, its mode, side, $\delta Q$, positions, SCF facts | `<label>.optical.nc` | `run-<n>/` root |
| the walk's log | `<label>_01_freq-sweep.log` | `01_freq/launch/` |

#### 3. How the phases are joined — the walk, shell and Python

```text
launch/<label>_01_freq-sweep.run.sh       the run's WALK (bash), launch's -- the one walk of every
                                          run of points (`submit._points_walk`, its script
                                          `_walk_script`); it activates no environment and runs no
                                          python (the two-layer model, `scheduler.md` § 6a): the
                                          job's Python runs INSIDE each call's run script, with the
                                          job's own python; its log counts steps (`start steps=N`)
  export MB_JOB_STARTED (run here: now)   the run's start, once, for every call (§ 7a)
  run_member freq@relax run-0/relax bash <label>_01_freq.run.sh -np … -omp …
  cp run-0/relax/<label>.DM run-0/fc/ && run_member freq@fc run-0/fc …
                                          each call's SEED, copied by the walk just before it runs,
                                          from the PHASES row: fc from relax -- one hand-over, its
                                          .continued-from written by launch, as a device point's
                                          start is -- every optical call from fc, by the loop step,
                                          its .continued-from written by fc's record step as it
                                          planned the call (by launch, opening it again); the
                                          files never copied by a Python step
  for d in run-0/optical/*/; do           THE LOOP STEP -- the walk's step for the calls planned in the job: the
      [taken over]  && continue             folders launch could not know, walked as they stand;
      cp run-0/fc/<label>.DM "$d"/ && run_member "freq@optical@$(basename "$d")" "$d" …
  done                                    needs fc; one call failing stops no other
```

**Each call's run script** is prep's SIESTA run script for its phase — the
env, mpirun with the probed ranks and binding, MaxWalltime from what is left
of the job's wall, the output teed with its SCF timing log, its own monitor
(a member's, § 7a), the ending judged (`_mb_ending`), its conclusion — rendered
with the phase's `resumes` and **the two report steps every point of a run
of points runs around its engine** (`runwrap.PointOfRun`, `_point_block`;
[`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 3,
operations 9 and 10): `mb_monitor.pyz point started` before it and `point
ended` after it, success or failure, which stamp the run's index, send the
run's events and **run the vibration's own steps in their place** — verbs of
the job's bundle, `mb_vibration.pyz` (`Job.finish` names it), run with the
job's own python, as the kind table's record names them (`steps = { before =
"plan", after = "record", finish = "finish-run" }`,
[`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.1):

| step | runs | does |
|---|---|---|
| `plan <deck>` | before the engine, by `point started` (after the bundle's load check); **its failure is the call's**: no engine is started, `point ended` is told the step's exit, and the conclusion names the step (`finish failed (mb_vibration.pyz plan)`) | the call's coordinates where they are another call's result — `fc`'s from the `relax` call's output; an optical call's were written when it was planned (below) — and what the call's entry keeps of it (`runpoints.note`): its deck's and coordinates' sha256, where the coordinates came from, its seed and where from. The call's start and the run's `start` are the report step's (§ 7a) |
| `record <deck> <out> --exit <rc>` | after the engine, by `point ended`, **success or failure**, once the call's end, exit and verdict — what its output says it converged, § 6 — are stamped, so it asks the one rule whether its call is done; after a clean engine **its failure is the call's**, as a finish's is (`finish failed (mb_vibration.pyz record)`) | `relax`: the relaxation record and its outcome; `fc`, where it is done: the finish's analysis, the selection (`select_modes`), each picked mode's $\delta Q$, and **the optical calls planned** — each folder opened through the opener's travelling core (`calcdirs.record`, `planned.bring` from the run's own copy in its `optical/` container, which the opener filled from the stage's), its `coordinates.fdf` ($R_0 \pm \delta Q\cdot L$, `vibration.displaced`), its start's record — `.continued-from` naming the run's `fc` (`runrecord.write_continued_from`; [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 3, operation 11) — its index entry (`runpoints.add_point`, planned by `fc`) — then the result pair at the run's root, written once: `phase_raman` *running* where calls were planned; where none were, *not requested* with *Compute Raman* off and *complete* where Raman was asked and its range kept no mode — the Methods paragraph naming the range; and its outcome; an optical call: its facts into the data file (§ 8). What it could not do is its call's, stamped in the index (`step_error`); **it sends nothing** — the run's events are the report step's (§ 7a) |
| `finish-run <deck>` | by `point ended`, once no call the walk may still run is left — every call listed has ended, or needs a call that did not run (§ 5) — after the index is closed | the result pair final where the force constants are done, the Raman phase complete, and the data file final; the report step stamps its entry (started, ended, exit) and sends `finish` with the run's state from the one rule (§ 7) — a finish that exited non-zero makes the run failed |

No step knows whether it is first or last: the index and the notification
record decide, so a warm relaunch that runs three optical calls finishes
after its third and sends one `finish`. **The shell runs SIESTA, always
through a run script prep rendered; Python decides coordinates and writes
records.** No setting is chosen in the job: each is in the deck prep wrote.
The walk's steps name what each needs (`needs`): `fc` needs `relax`, the loop
step needs `fc`, no optical call needs another (§ 5) — each call's start and
needs from the `PHASES` table, through the pair's declaration
(`PointsOf.start_of`); a bias sweep's walk names its needs the same way —
each point, the point it starts from (`engines/transport.md` § 2a.11).

| phase | its coordinates | its seed | `record` adds to the index |
|---|---|---|---|
| `relax` | the structure, the held-first copy — prep's file, copied with the folder | none; launched again not done, its own warm files (§ 6) | its relaxation record — steps, largest force, the fingerprint of the geometry reached — from its output (`parse.contract.relaxation_of_output`); the geometry itself the `fc` call's plan step reads from that output |
| `fc` | the relaxed geometry, from the `relax` call's output; the structure itself when stated relaxed | `relax`'s `.DM` — one hand-over: its `.continued-from` written by launch, the file copied by the walk | the number of modes (the analysis, § 5.5, writes the modes and the charges into the result at the run's root); one entry per optical call it plans, for the modes *Raman for* picks (`select_modes`, § 3.1, § 5.11 § 4), each with its mode, side and $\delta Q$ by the block's *Raman step* (§ 9; `vibration.raman_step_q`): under `force_constant_step` $\delta Q = \delta / \max_k \lvert L_k\rvert$ (`vibration.q_for_largest_move`, over `largest_move`, the one $\max_k \lvert L_k\rvert$ a frame set's outermost move rests on too), $\delta$ the `.FC` header's displacement (one source, the one the finish reads); under `zero_point_fraction` $\delta Q = f\,Q_{\mathrm{zp}}$ at the mode's frequency (`oscillator.zero_point_amplitude_amu12_ang`, the width a frame set's `zero_point_widths` counts in), an imaginary mode, which has none, taking $\delta / \max_k \lvert L_k\rvert$ — said in the call's session log in the step's one wording (`vibration.raman_step_words`), *each picked mode pushed by half of each mode's zero-point width (mode k, imaginary, with no zero-point width: the force-constant displacement, 0.02117 Å for each mode's most-moving atom)*; the step's rule and $f$ in the index's `selection` beside $\delta$ |
| `optical` | frame 0 the force-constant run's reference geometry; then $R_0 \pm \delta Q\cdot L$, the displacement rule a frame set is written by (`vibration.displaced`, one function for both) | the force-constant run's `.DM` — its reference density, from which every displacement of that run started (§ 5.3; verified: one SCF iteration at frame 0, § 12) — one hand-over: its `.continued-from` written by `fc`'s record step as it plans the call (by launch, opening it again), the file copied by the walk's loop step | $\varepsilon_2(\omega)$ and the output's facts into the data file |

**Data, not code**: the phases table `siesta/vibration_phases.PHASES` —
each row its name, its deck part, the item that turns it on, its
coordinates' source and its seed (which call's file), what makes a call done
(§ 6), its warm-files section, the phases it needs, what a launch again does
with a call not done (`relaunch`) and the phase whose call plans its calls
(`planned_by`). Prep renders the decks and run scripts from it; the pair's
declaration (`spectra/vibration_points.py`, the kind table's
`[vibration.on.siesta.points]`) answers every reader of the run's calls from
it — launch's walk, `status`, the Results ladder — and each call's index
entry carries what it must hold and whether its verdict counts, by which the
job judges it (`vibration_phases.point_entry`;
[`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.2,
§ 2.3); what each phase's record step writes is its own branch of the verb
(`record_call`).

**What the plan and record steps call** *(the user, 2026-10-25: "is that a
unified api or this task specific code?")* — every door the finish and prep
use, in the bundle; nothing of their own but the verb that walks the table:

| what it does | module | who else calls it |
|---|---|---|
| reads the previous call's output — the relaxed geometry; the force-constant run's reference geometry, charges, version | `parse/engines/siesta_reader.py`, SIESTA's one reading pass, its steps made the parser's frames and structures by `parse/engines/siesta_frames.py` | every reader of a SIESTA output |
| reads `.FC` → the Hessian, and $\delta$ | `parse/engines/siesta_fc.py` (`read_fc`, `hessian_from_fc`) | the displacement sweep (§ 5.9) |
| the modes | `spectra/vibrational_analysis.py` → `normal_modes.vibrational_modes`, the analysis the finish runs | the PySCF route, its `normal_modes.vibrational_modes` (§ 4.5) |
| which modes | `spectra/selection.select_modes`, the one selector, on *Raman for* as the deck's `vibration` block carries it (§ 4) | the PySCF route; it travels in both bundles |
| the frames $R_0 \pm \delta Q\cdot L$ — $L$ over every atom, zero on held, $\delta Q$ by the Raman step: from the largest atom's move, or a fraction of the zero-point amplitude | `vibration.displaced`; `vibration.raman_step_q` — over `q_for_largest_move` and `oscillator.zero_point_amplitude_amu12_ang` | the frame-set maker (the motion toolkit's, `vibration_frames`; § 5.10 ③) |
| the coordinates file | `siesta/deck_lines.coordinates_rows` | every SIESTA deck (`siesta/input.py`) and TranSIESTA's (`transport/transiesta.py`) |
| a call folder: made, stamped, the phase folder's files copied | the opener's travelling core — `calcdirs.record` with `paths`, and the copier `planned.bring` | `materialize.open_run` and `bring_files` on this machine |
| every file's name — the seed, the output, the index | `runfiles.compose` / `RunNames` | every writer and reader of a run's files |
| the phases table, a call (`Call`), its index entry (`point_entry`), the count in the vibration's words (`count_words`) | `siesta/vibration_phases.py` — data | `status`, launch, prep, the monitor, the Results tab (§ 7) |
| the run's index, its stamps and its rules — ran, done, still to run, the run's state | `runpoints`, every run of points' ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.3, § 4) | launch, the report steps, the monitor, `status` |

The verbs themselves — `plan`, `record` and `finish-run` in
`spectra/siesta_vibration.py`, the SIESTA route's job-side module, where the
finish lives — read the call's `PHASES` row and call these doors: the
counterpart of the PySCF script's phase code (§ 4.1), one module reading a
table rather than text generated per deck.

#### 4. The one deck writer, every frame — nothing is a template

Each phase's deck is written at prep by `siesta/input.spec_for(…,
calculation="vibration", part=)`, the writer of every SIESTA deck, from the
held-first copy (§ 5.2): the labels, the held atoms in
`Geometry.Constraints`, the atom order record and the cell and placement in
the ATOM-METADATA and ENGINE-OFFSET blocks — **the same for every geometry
of one structure**, which is why one deck serves every call of a phase. What
differs per call is its coordinates, in `coordinates.fdf`, and what the call
is, in the index and the data file — as PySCF records its displacements in
its result, not in its script. **`part` chooses the sections** (each part is
one `DeckSpec`, the three decks sharing the stage's one name,
`RunNames.name(".fdf")`, each in its phase's folder):

| part | sections | the record blocks |
|---|---|---|
| `relax` | the optimization layout — the relaxation items (`relax_*`, `restart`), the vibration's catalogue narrowing | ATOM-METADATA, ENGINE-OFFSET; no `vibration` block; the bundle named, for its plan and record steps |
| `fc` | § 5.3's: the force-constant section and block — its charges when *Compute IR* is on — the start state | all three; the `vibration` block, format **v7**: § 5.3's keys, **`raman`** among them — *Raman for* and its range, the *Raman step* and its fraction, `null` with *Compute Raman* off — the facts no keyword states ($\delta$ is `FC.Displacement`; $\hat e$ the optical deck's `Optical.Vector`: nothing is stated twice, § 6.10.1) — and the structure's title, identity columns and notes, `info` (§ 6.10.1); the finish named |
| `optical` | the vibration's settings; a single point (`MD.TypeOfRun CG`, `MD.Steps 0`); the start state (`DM.UseSaveDM .true.`, `MD.UseSaveXV .false.`); the optical section from the catalogue items (§ 9), each checked against SIESTA's manual before it is written (I21) | ATOM-METADATA, ENGINE-OFFSET; no `vibration` block; the bundle named, for its plan and record steps |

The block's reader (`deck_record.extract_vibration_record`) refuses no key;
the version is the format comment, and **the record step after the force
constants refuses a block without `raman`** — a deck prepared before
*Raman for* — naming *prepare the stage again*, as the finish refuses one without `masses_amu` (§ 5.5). **Every reader of a deck's file follows the
include**: `parse/fdf.py`'s `read_deck` inlines `%block Label < Filename`
from beside the deck as libfdf's `fdf_read` does, and every reader of a
deck's file reads through it (`read_fdf`, given text that still holds an
include, refuses it naming `read_deck`) — `deck_atoms`, the engine atom index, `same_calculation`, the deck's
geometry difference, prep's own read-back check, the run script's "what the
engine will read" echo. Prep writes **the structure's** `coordinates.fdf`
beside every phase's deck, so each is a whole deck prep's two gates check;
every call's folder gets its own file, which is what SIESTA reads.

#### 5. When a call does not end normally

- **What builds on it does not run**: no force constants after a failed
  relaxation; no optical call after failed force constants; an optical call
  that failed leaves the others to run — each builds only on `fc`. The
  phases' dependency is the `PHASES` table's, rendered into the walk (§ 3).
  A call the walk never ran is stamped why once no call is left —
  *it builds on the relaxation, which failed* — and is **not run**, never
  *failed*: it did not run *(the user, 2026-10-30: "definitely not
  'failed'")*; the count says it beside the calls that failed
  ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.3,
  § 4.5).
- **A relaxation that ended without converging** — at its step cap — **is
  done** (§ 6: a `relax` call's done rule is
  *finished*, converged or not): the force constants run on it, and the
  finish's stationarity verdict says it, a warning (§ 5.5). To relax further: `--cold`, or the state saved
  before the first launch and a prep with more steps.
- **The finish runs whatever ended**, and the result states what exists: the
  modes when `fc` is done — with no force constants done it writes nothing,
  and the run's state says why; a mode's Raman when both its sides did, else
  the reason.
- **The run's state** (§ 7): *failed*, naming the first call short of done — or
  the finish — and why; a call the walk never started named *not run*.

#### 6. Launched again — warm takes over every call done

**The rule a run of points keeps**
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 3,
*Plan the walk*), read at the call, **decided by launch on this machine**
(§ 2). Every launch is a new run. **Warm** — the default — takes over each
call **done** in the stage's latest run: its folder whole but what no copy
carries — the engine's scratch and a transient file
(`warmfiles.never_carried`; an optical call's `.contrib.EPSIMG`,
`[optical]`'s `scratch`, § 8),
its `.continued-from` naming the run that computed it (one hop). **Done is
the phase's rule** (`PHASES`): `relax` — finished, converged or not (§ 5);
`fc` — finished, its SCF converged, its `.FC` beside it (the analysis refuses one whose
row count is not $6\,N\,n_{\mathrm{free}}$, § 5.5); an
optical call — finished, its SCF converged, its `.EPSIMG` beside it; and no call
whose own step failed — its conclusion names the failed step, so it did not
finish ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)
§ 4.1). **One rule on both sides**: this machine's done door
(`continuation.point_done`, for `status` and launch's take-over) and the
job's rule over the run's index (`runpoints.rows_of`, for what the record
and finish steps build on, the run's state the report step sends, and where
a member monitor says its run is, [`run-reports.md`](?doc=execution/run-reports.md) § 2.8) ask the same pieces — whether the
phase's verdict counts (`PhaseRule.verdict_counts`, carried in the call's
entry), the verdict read from the call's output by one reader
(`_run_ending.verdict_of`; `point ended` stamps it into the index), and the
sentence for a finished call not done
(`_run_ending.not_done_why`: *finished, not converged (SCF NO)*, *finished
without `<label>.FC`*) — so a call the job counts done is one `status`
counts done, and with `scf_must_converge` off an SCF that did not converge
is no call done on either. A call **not done** runs in the new run from
its phase's start, by its row's warm-files section — each phase's run script
is rendered with its own section's `resumes` (`Rung.wrapper_at`), and launch
carries a `relax` call's files by its row's section (`warm_kind`) — the warm
rows the job declares, so `STAGE-PLAN.md`'s warm column and `status <stage>`'s
*declares* say the relaxation's (`.XV .DM .CG`), and none where the run
relaxes nothing or the stage starts clean (`Job.warm`):

| phase | a call not done, launched again | its section |
|---|---|---|
| `relax` | continues from its own last geometry, density and optimiser history — copied into the new run's `relax/` by launch, a hand-over (`.continued-from`), as a relaxation launched again does (`restart`, `continue` by default); its row's `relaunch`, `continue` | `[optimization]` |
| `fc` | again from its first displacement — SIESTA cannot resume one | `[vibration]`, `resumes = false` |
| `optical` | again, from this run's `fc/` density, as the loop seeds it | `[optical]` — `.EPSIMG` inventory; `.contrib.EPSIMG` the engine's scratch, beside the call (`scratch` with no `scratch_dir`, `job-contracts.md` § 4.2a); `resumes = true` |

Which calls a run took over is launch's decision, recorded in the run's index
(`taken_from`), and `status` reads it there (`continuation.point_rows`,
each entry's `taken_from`): a
`relax` call continued warm ran in its own run — walked here, continued from
its last run's files — never taken over. A call taken over keeps its
entry's facts and outcome, and no stamp: it did not run in this run.
**The optical calls belong to the force constants that planned them**: a
launch again takes over only those its index lists as planned by an `fc`
call it takes over, and the selection they applied with them; an `fc` call
run again plans its calls anew
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 3,
*Plan the walk*). The optical calls taken over are
listed to the walk's loop step, which passes their folders over; a planned optical call **not done** runs again
from the run's `optical/` copy of the stage's files and the coordinates its planning wrote —
launch opens its folder with the last run's call folder's inputs (its
`coordinates.fdf`), never its outputs, and writes its start's record, its
`.continued-from` naming this run's `fc` — and the loop seeds it from this
run's `fc/`. **Cold** (`--cold`): nothing is taken over. Launch shows, and
asks once: *it takes over the relaxation, the force constants, the
equilibrium done in run-0; runs the calls planned by the force constants,
in run-1/optical/ (10 to run again)* — each call taken over in its words,
the calls still to run by the call that planned them, their folder and
how many.
A warm launch with every call done **and the finish done** — its index
entry ended with exit 0, and the result at the run's root — is refused,
naming `--cold`; with every call done and the finish not done (its entry
missing or not ended, its exit not 0, or no result at the root), the last
call runs again and its report step runs the finish — launch asks what the
run needs beyond its calls (`PointsOf.also_needs`, `submit._all_done`;
[`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 3,
operation 17), not the calls alone.

**A displacement sweep's later stage continues from the first stage**
(§ 5.9) — the stage its pair's rule names (the kind table's `continues`,
`vibration_phases.continues_from`: the first, where both stages relax) —
and takes over the calls a continuing stage carries (`PhaseRule.carried`:
the `relax` call),
as an independent stage takes its restart files
([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4): at its
first launch, from the first stage's newest run, which must have finished;
from a run named by `--from`, at a first launch or a launch again; nothing
with `--cold`, the stage then relaxing on its own. What is taken over is
one hand-over ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)
§ 3, operation 3): the call's folder whole but what no copy carries — the
engine's scratch and a transient file (`warmfiles.never_carried`),
**each file named for the stage it now lies in**
(`runfiles.RunNames.restaged` — its output, its conclusion and its logs
carry their stage's name, so this stage's readers find them), its
`.continued-from` and its index entry's `taken_from` naming the call that
computed it, and its entry carrying what that run knew of it — the
relaxation record the finish puts in the result; the remedy of a geometry
off its stationary point names the stage whose run relaxed and this
stage's own launch again (§ 5.5). A run that continues from another
stage's run takes nothing of its own stage's runs. Launched again warm,
the stage takes over its own calls done, the relaxation among them.
`ladder.independent` is false for the kind (a sweep's stages never
continue from each other's `.XV`, which is a force-constant run's last
displacement, § 5.3).

#### 7. The records, the state, and what the parser reads

**Every file is read by its own door**, a call as any point of a run of
points is read:

| what | read by | as |
|---|---|---|
| a call's folder | `calcdirs.where` → a point below the run; `runs.run_of`; `run_status` with the run's launch record (`launched_in` = `run-<n>/`) | a transport point is read: its own output, session log, monitor log, conclusion |
| a call's output | the SIESTA output parser — the trajectory viewer for `relax`, the force-constant reader for `fc`'s `.FC`, the `.EPSIMG` reader (`parse/engines/siesta_epsimg.py`, registered — [`model/parse.md`](?doc=model/parse.md) § 5f) | as any run's output |
| the run's state | **the run of points' rule** (`continuation.points_state`, [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 4.4), its rows each call's own files (`continuation.point_rows`) and its words **the kind table's `count` part, `vibration_phases.count_words`**, over `status`'s rows and the job's alike (`continuation.count_of`, `runpoints.count`) — it travels (stdlib), so the run's `finish` and this machine's `status` count in the same words. *pending* for a call the index lists whose folder is not opened; *queued* while no call the run walks itself has run and its job is not over; *running* while a call runs, or the walk is between two (the job going, `joblist`), or every call has ended and the job still goes — its last call's record step, or the finish, at work; *finished* when every call is done **and** the finish's entry says exit 0 **and** the result is on disk; *failed* naming the first call short of done, by its words and why where its own step said — *&lt;words&gt;: not run -- &lt;why&gt;* for a call the walk never started — or the finish — every call ended and the job gone: with no ended finish entry in the index (the finish never ran, or was stopped inside it: its entry is written once it has ended), *failed*, *the finish did not end*; a finish that exited N, *failed*, *the finish exited N*; a finish that ended and left no result at the root, *failed*, *the finish left no result at the run's root*. The index lists `relax` and `fc` from launch, so the window before the first call reads *queued*, never *finished, 0 of 0*; the optical calls appear as the `fc` call's record step plans them, so the count says *optical 3 of 10 done* once they exist — *(4 taken over)* beside it where a warm launch took calls over, *(2 failed)* where calls ran and ended with an error *(the user, 2026-10-29)* and *(1 not run)* where the ended walk never started calls — never counted failed *(the user, 2026-10-30: "definitely not 'failed'")* — all together as *(4 taken over, 2 failed, 1 not run)* ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.3, § 1.4) — and *optical: after fc* before — only where the run walks the optical phase (the index's `facts.phases`). A phase of one call says *done*, *not done* where it ran and is not done, else its call's state — *fc failed*, *fc not run* | `status`, Task setup, the Results ladder, the walk's monitor line |
| a call, in words and on the wire | the vibration's own point type, `vibration_phases.Call` — phase, name, mode, side; `rel`, `prepared`, `words`, `to_wire` — the shape every point has ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.2); the readers typed on it (`count_words`, `run_folders`, `_sweep_status`, `stage_run_state`, `every_run`'s wire form, the ladder's run rows) ask the rung's row | *relax done · fc done · optical 7 of 11 done (4 taken over)* |
| the index `<label>_01_freq.points.json`, one per run — every run of points' index ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.3) | a row of `runfiles.WRITTEN` with its one reader (`runpoints.read_index`) and a registry parser (`run-points-json`), so the Results tab lists it as an aspect of the run | **the vibration's part of it**: the run's facts — the phases it walks (its job's row at launch) and the selection as asked and as applied (the `fc` call's record step); per call, its words, its phase (its round too) and its facts — what it is (its name; frame 0, or mode $\nu$'s side at its frequency and $\delta Q$), its deck's sha256, its coordinates' sha256 and where they came from, its seed and where from (the plan step), the relaxation record (the `relax` call's record step), the modes (the `fc` call's) — and its outcome. **The rest is every point's**: what it needs and must hold, whether its verdict counts, the call that planned it, the run it was taken over from; its start, end and exit; its verdict, as its output states it (`{"of": "SCF", "converged": …}`, § 6); what its own step could not do (the call then not done); why the walk never ran it; **the finish step's entry** (started, ended, exit — written once the finish has ended). Written by launch (every call it knows), by the report steps (the stamps), by the plan and record steps (the call's facts and outcome; the `fc` call's adds the optical calls) — rewritten whole, atomically |
| the run's notification record `notified.json`, at the run's root beside its launch record (`runrecord.notified_path`) | a row of `runfiles.WRITTEN`, the monitor's own (`run-reports.md` § 2.5), its parser registered (`parse/sidecars/notified.py`): every event said for the run, when, and a failed part's reason — written by the `notify` verb, which the report steps call, and by a member monitor for every event it sends (`scf_converged`, `periodic`, `wall_near`); read by every member monitor for its N-hour clock and by the `notify` verb, which sends no second `start` and no second `part_failed` of one reason | kind-blind: every monitor writes its run's record; a member's is its run's — a vibration's calls, a transport sweep's points (§ 7a) |
| the run folder `run-<n>/` | `runs.folder_answer`, of the one folder: a container answers no state and no record. **A run of points' root** is read as its run of points by the view floor 6 composes (`runstatus.points_view`, [`execution/architecture.md`](?doc=execution/architecture.md) § 3.2): the run's state — its points' — its calls, the call at work and its record, and what the run opens: `.spectra.json` at the root once it is written, else the call at work's result; `run_answer` for a file at its root answers the run's, so a viewer of the result polls while the run goes | the Results tab follows the run |

#### 7a. The monitor — one per call, the run reporting as one run

*(The user, 2026-10-25: "make sure the monitor probe etc should be
integrated correctly with this new design".)* **Each call's run script
starts its own monitor**, as every run script does (`run-reports.md` § 2.3,
§ 2.4): it watches that script's PID, reads that call's output and SCF
timing log through the readers shipped beside it, writes that call's
`.monitor.log` and `util.csv` — `[MACHINE]`, `[STATUS]`, `[WALL]`,
`[UTIL-SUMMARY]` — and is stopped by the script's trap at the call's end
(SIGTERM). A call's folder reads
exactly as a transport point's does.

**What a member monitor takes from the run** (`monitor.py`;
[`run-reports.md`](?doc=execution/run-reports.md) § 2.1b): a
monitor reads the job's wall from the launch record **in its own folder**,
which a point has none of, and keeps its own N-hour clock and
`start`/`finish`. For a member of a walk:

- **the wall**: the run script's monitor block, rendered for a point,
  passes `--member`, and the monitor finds the run by its folder's record
  (`calcdirs.where`, `monitor._run_of`), so it reads the run's one launch
  record and counts the time left as a run's does; `MB_WALL_S` and
  `MB_JOB_STARTED` reach the engine as for any run;
- **the run's start**: on a queue the header sets `MB_JOB_STARTED` once; run
  here, **the walk exports it once at its start** (`running-a-job.md`
  § 3.6) — so every call's `MaxWalltime` counts what is left of the run's
  wall, and a run here is told its card's wall for the whole run, not per
  call;
- **where the run is**: the run's count and the call's own, from the
  run's index through its one reader and the one done rule
  (`runpoints.read_index`, `rows_of`) and the count's words the index names
  (`vibration_phases.count_words`), read again only
  when the index changes; the run's clock — from its first call this run
  computed — and the call's, each named; the pace of the phase underway's
  finished calls and the calls left — *each optical call takes 2h*, the
  phase before the unit since the run has more than one — and the wall
  warned of once when they need more than it leaves
  ([`run-reports.md`](?doc=execution/run-reports.md) § 2.1b, § 2.8);
- **the events** — the run speaks as **one run**, never as 121 calls, its
  events its calls' report steps', by the rules every run of points keeps
  ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 4.6);
  a round is a phase:

| occasion | sent by | how |
|---|---|---|
| **it started** | the report step before the engine (`point started`) of whichever call starts first, once | `mb_monitor.pyz notify start --dir <the run>` — the monitor bundle's `notify` verb, which the report step calls: one event through the same channels and card the monitor uses, with the run's identity; recorded in the run's notification record (§ 7), which is what says it was sent |
| **a step finished** (`notify.on_scf_converged`) | the call's monitor, for each step its engine states that moves the geometry: the `relax` call's moves (`run-reports.md` § 2.2) | the `fc` call's displacements move no geometry — their count and pace are the periodic report's; an optical call is a single point and states no step; so their monitors send none |
| **a phase ended, and the run goes on** | the report step after the engine (`point ended`) of the call that ends the phase, when the run still has calls to run (`runpoints.said`) | `mb_monitor.pyz notify milestone --dir <the run> --detail …` — the phase's outcome, as its calls' record steps wrote it into the index (the kind table's `outcome`, `runpoints.outcomes`): the relaxation's convergence, moves and largest force against its tolerance; the force constants' modes, imaginary ones, stationarity verdict and the optical calls planned (`run-reports.md` § 2.9). The optical calls' end is the run's, the `finish`'s |
| **a point short of done, and the run goes on** | `point ended` of a call short of done by the one rule (§ 7), when its phase still has calls to run | `mb_monitor.pyz notify part_failed --dir <the run> --detail … --reason …` — the call's words and why, once per reason: a failure whose reason the run has already reported is not sent again (`run-reports.md` § 2.9) |
| **every N hours** (`notify.every_hours`) | the call's monitor | **from the run's notification record**: the clock counts from the last event sent for the run — read from the record by the member monitor, which writes its own there — so a run of many short calls speaks every N hours, and never once per call |
| **its wall is near** | the call's monitor | from the run's launch record, its run found by its folder's record, once for the run, recorded |
| **it ended** | `point ended` of the call that leaves no call to run, once | the index closed — a call the walk never ran stamped why, *not run* (`runpoints.close`) — the finish step run and its entry stamped, then `mb_monitor.pyz notify finish --dir <the run> --state … --detail …` with the run's state from the one rule over the index (§ 7; `runpoints.run_state`) — failed, the first call not done and how many are, or *the finish exited N* — and the outcome of the phase that call ended (`run-reports.md` § 2.9) |

Every event carries the run's count — the start's, the calls launch
listed before any has ended — and, once a call has started, the run's
clock, which the verb reads from the index the step has just written
(`run-reports.md` § 2.4).

So each call's monitor is started as a **member** (`--member`): no `start`,
no `finish`, its clock and its wall the run's. **This rule is a run of
points' rule**, not Raman's *(R-e, the user, 2026-10-29)*: every point's run
script — a vibration's call, a transport sweep's point — runs the same two
report steps of the monitor's own bundle around its engine,
`mb_monitor.pyz point started` and `point ended`, which stamp the run's index
(`runpoints`), run the kind's own steps in their place and send the run's
events; the report never fails a point — the kind's own steps do
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 3,
operations 9 and 10). A call's or a point's run script carries `--member`
in its own text, so it reports as a member of its run without the walk
saying so.

**The walk's own log** (`launch/<label>_01_freq-sweep.log`) counts the
walk's steps (`start steps=N`) and holds one line per call — start, end,
exit — and the Python steps' lines; a monitor's log
is its call's. **The Results tab** follows a call's folder by that call's
state (`run_answer`) and the run's folder by the run's state (§ 7); the
ladder lists the run's own row — *run-0*, its state and count, opening its
result where its root holds one (`runs.openable`) — then every call under
it, each row named by its run and the call in its one wording, the words its
wire form carries (`Call.words`) — *run-0 · the force constants*, *run-0 · mode 3
(2548 cm⁻¹), +δQ* (`lib/results/point-words.js`, [`web/results.md`](?doc=web/results.md)
§ 2.5); the Run panel names the call at work the same way
([`web/results.md`](?doc=web/results.md) § 3a).

#### 8. The result — the structure PySCF's has, SIESTA's values in it

**One result type, two routes** (§ 6): a SIESTA result is a `SpectraResults`
like a PySCF result, and the viewer reads both **by role, never by the
engine's name** ([`web/spectra.md`](?doc=web/spectra.md) § 3.3, § 9b.3) —
**from the result's own record**, which both engines write the same way:
**whether a strength was asked** — Raman's by its phase, `phase_raman`
*not requested* a run that never asked (*Compute Raman* off), on either
engine. The infrared's is read once, by the load door
(`spectra.infrared.asked`, answered as `infrared_asked`): a result that
states an infrared asked for it; a config that states the setting,
`compute_ir` (PySCF's), says it; otherwise the phase does — *not requested*
is the run's choice, *Compute IR* off, and any other phase the run asked,
and why it carries none is the door's (`infrared_absent`);
**which way it was computed** by its route —
`ir_route` `charges` and `raman_route` `optical` are SIESTA's, derived at
load from what the run stored (the free atoms' charges at the light and
partition applied; the Raman at the laser applied),
`analytic`, `finite-difference` PySCF's. A PySCF run states `ir_route` from
its Hessian on — `none` until then — and `raman_route` once its sweep has ended
— `none` while it sweeps, beside its phase `running` — so a result reads as
asked. **The
probe** is PySCF's alone: by its `es_mode_selection`, which a SIESTA
`config` never holds, so on SIESTA it is *not computed on this route* — the
one capability one route lacks. A SIESTA result's `config` carries the
engine, the kind, the stage and the force-constant deck it was computed
from — its name, its sha256, every keyword and block it states as written
but its geometry (the functional, the basis, the mesh, the k-points, the
species) and each species' pseudopotential by name and sha256 (§ 6.2) — *Raman for* as asked and the modes
it picked are the optical citation's and the index's; its `phase_es` stays
`not requested`.

| field | PySCF | SIESTA, this run |
|---|---|---|
| `phase_relaxation` | `running` → `complete`; `not requested` under `already_relaxed` (§ 4.9) | the `relax` call: `complete` in every result the run writes — the first is written after the force constants; `not requested` when the structure was stated relaxed |
| `phase_frequencies` | `running` → `complete` | the `fc` call and its analysis |
| `phase_ir` · `ir_route` | the dipole sweep; `analytic` / `finite-difference` | `complete` once the charges are stored (`partial_charges`), `ir_route` `charges` — the infrared derived on request from them (§ 5.10 ②); `not requested` with *Compute IR* off, `ir_route` `none` |
| `phase_raman` · `raman_route` · `raman_fd_step_ang` | the polarizability sweep; `finite-difference`, `RAMAN_FD_STEP_ANG` | `running` while the optical calls run, `complete` when all ended — `complete` with no call and `raman_route` `none` where *Raman for*'s range kept no mode — `not requested` with *Compute Raman* off; `raman_route` **`optical`** — SIESTA's optical calculation at $\pm\delta Q$ along each mode; `raman_fd_step_ang` = $\delta$ under the force-constant displacement, `null` under the zero-point fraction, where each mode's step is its own $\delta Q$ in `optical` (schema 18) |
| a mode's `raman_activity_a4_amu` | the Placzek activity, stored | **null in the file**: $R(\hat e)$ depends on the laser and the width the person asks (§ 10), so it is derived on request and served beside the result — the load door's `raman` view, as its `infrared` view serves the charges' infrared; the viewer's one accessor `_ramanOf(m, r)` reads the view's value where the door derived one, else the file's (PySCF's) — `_irOf`'s pattern — and the modes table's Raman column and the chart's Raman lane read it |
| `optical` | — | the data file's name and sha256, $\hat e$, $\delta$, **the Raman step** — `step`, its rule and $f$ (schema 18) — the selection as applied, and per mode its $\delta Q$ and the state of its two sides — the citation a reader of the result needs; $\varepsilon_2$ lives in the data file alone |
| `partial_charges`, `engine_metadata`, `relaxation` | as § 6 states | as § 6 states; `relaxation` from the `relax` call's own record |

**The live artifact** (§ 4.9's rule, on SIESTA): the result pair is written
after the `fc` phase — the modes, the charges, `phase_raman` `running` — and
again by the finish, so the viewer follows the run as it follows a PySCF
run; and **`<label>.optical.nc`** is rewritten after each optical call, so
it is the record of the Raman phase so far. Each optical call's record step
puts its frames in the user order by the reference the run's `fc` call
gives — its structure, atom index map and masses — read from that call's
own files as the finish reads them, whether this run computed it or took it
over (§ 6): a run that took its force constants over has no result at its
root until its finish.

**Its variables** — the calculation in words, its title: *SIESTA's optical
calculation: ε₂(ω) for a field along ê, first-order perturbation over
independent states, at the equilibrium geometry and at ±δQ along each
selected mode*; every SIESTA parameter the calls read under `/settings`
(`spectra/optical_data.py`, schema
`molbuilder/optical-data@6`, the one its writer writes: `/settings` states
the Raman step — its rule and $f$ beside $\delta$ — and an `@5` file reads as
`@6` under the force-constant displacement, the only rule it could have run;
a file of any other version is refused by its version with the way on, *run
the vibration again*, as the result's own (§ 6.1, § 6.10.5); the framework's rules are [`model/datafiles.md`](?doc=model/datafiles.md), every group titled). Every
group, variable and attribute it holds, with what it is: [`model/datafiles.md`](?doc=model/datafiles.md) § 9.3.


A frame not run yet is a row of fills beside its state `pending`, and one
its run's ended walk never started beside `not run` — never `failed`
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.3);
a frame
whose spectrum lies on another grid of photon energies than the others', or
on other spin channels than the deck's spin computes, is refused by name —
the calls share one deck. New axis: `photon_energy_ev`,
the light's energy $\hbar\omega$ (a concept other than `energy_ev`, which is relative
to the leads' Fermi level) — a row of `model/datafiles.md` § 2a. Its size is the resolution's (§ 9). **The cost a
person owns**: at 0.002 Ry and the 3 Ry cutoff each `.EPSIMG` is about
0.8 MB of text (776.4 KiB, as prep says it), 96 MB for a junction's 121
frames, carried with every done call and saved by every
checkpoint; `.contrib.EPSIMG` — each band pair's share at each bin
(`Src/optical.F`) — is the engine's scratch (`[optical]`'s `scratch`),
beside the call, never carried and never saved; prep says the sizes beside
the count (§ 9).

#### 9. The settings — one stage's card, a section per phase

**The roles are the phases'.** The kind table names the vibration's three
roles, `relaxation`, `force_constants`, `optical`, each computing an SCF
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3), and
the `PHASES` row carries its `role`; with one stage, an item's
`stages = ["relaxation"]` names **the phase whose deck renders it**, and the
stage's one resolved configuration feeds every phase's deck, each part
taking its items (§ 4): a SIESTA vibration rung carries every role (its
part's `stage_roles = "every"`; `template.stage_roles`, a tuple — `reads` is
any-of), a PySCF rung `force_constants`; the named set `"scf"` holds
`optical`; a stage override applies to every phase; the stage table offers
one row. Prep holds the two tables to each other before any deck is
rendered: a phase whose role the kind does not name is a defect of the
shipped tables, raised as one (`spectra.siesta_rung`).

| phase | items |
|---|---|
| every phase | the vibration's settings: basis, functional, mesh, k-grid, SCF — one model |
| `relax` | the relaxation items: `relax_type`, `relax_steps`, `relax_force_tol`, `relax_max_displ`, `restart`; `already_relaxed` turns the phase off |
| `fc` | `fc_displacement`; the charges (`Charge.Hirshfeld`, `Charge.Voronoi`) written at every step when *Compute IR* is on, neither when it is off — the infrared's source (§ 5.10 ②); **the Raman step**, in this phase's `vibration` block, whose record step plans the optical calls (below) |
| `optical` | **planned when *Compute Raman* is on**, for the modes *Raman for* picks — `raman_modes` (`all` every mode · `range` within `raman_freq_min_cm1`–`raman_freq_max_cm1`), the setting both engines share (§ 3.1), applied by the one selector in the job (`select_modes`); `optical_direction` (`Optical.PolarizationType polarized`, `Optical.Vector`; z); `optical_mesh` (`Optical.Mesh`; unset, the deck writes the stage's own k-point grid — Γ alone, `1 1 1`, for a molecule, which is what SIESTA takes for a cell it judges one — so the optical sum runs over the k-points the SCF did); `optical_broaden` (`Optical.Broaden` — **the run's resolution** (§ 13, R-c): SIESTA spreads each transition as a Gaussian of this width on a grid a tenth of it and writes only the spread spectrum, SIESTA's `Src/optical.F`; the width a person reads is applied when the result is presented, § 10); `optical_energy_max` (`Optical.Energy.Maximum`, 3 Ry — a cutoff on the pairs of states the calculation couples, SIESTA's own 10 Ry reaching only its basis's artefacts, measured in the method's § 3.1, *The cutoff*; SIESTA's source reads `Optical.EnergyMaximum`, SIESTA's `Src/reoptical.F`, one label to fdf, which compares labels without `.`, `_`, `-` or case, `libfdf utils.F90 labeleq`); `optical_bands` (`Optical.NumberOfBands`, every band); **the Raman step** *(the user, 2026-11-22 and 2026-11-29, § 6.11 § 9 item 4)* — how far each optical call pushes along its mode, two items of molbuilder's own (`kind = "deck"`, SIESTA, `stages = ["force_constants"]`: rendered into the `fc` deck's `vibration` block, v7, § 5.3, which the force constants' record step reads as it plans the calls; `result = { vibration = "raman" }`, `active_when = { compute_raman = [true] }`): `raman_step`, *Raman step* — `force_constant_step`, *The force-constant displacement* (the default: every picked mode's most-moving atom pushed by $\delta$, `fc_displacement`, $\delta Q = \delta/\max_k\lvert L_k\rvert$) · `zero_point_fraction`, *A fraction of each mode's zero-point width* ($\delta Q = f\,Q_{\mathrm{zp}}$; an imaginary mode, which has none, takes $\delta/\max_k\lvert L_k\rvert$); `raman_step_zero_point_fraction`, *Zero-point fraction* — $f$, a number of zero-point widths, ½ *(the user, 2026-11-29: "½ (Recommended)")*, `above = { value = 0 }` (a step of nothing puts both frames at the equilibrium and divides by zero), `range = [0.1, 1.0]` as the recommendation every surface warns outside of, `active_when = { compute_raman = [true], raman_step = ["zero_point_fraction"] }`. Both set on Task setup's stage card with the other Raman settings, and in the description's template (`<label>.template.toml`); what each rule pushes, the method's § 3.2b |

Prep states the count and the sizes beside the wall, a line of its
request on both doors (`vibration_phases.run_size_words`, the rung's `said`):
the relaxation up to
`relax_steps` geometry steps; the force constants $1 + 6\,n_{\mathrm{free}}$
SCFs; Raman $1 + 2\,N$ calls, each pushed by the Raman step in its one
wording (`vibration.raman_step_words`) — *pushed by the force-constant
displacement, 0.02117 Å for each mode's most-moving atom* or *pushed by half
of each mode's zero-point width* — $N$ at most the modes the run reports — every one under `all`, those
inside the range under `range`, which only the run can count —
$3\,n_{\mathrm{free}}$ less the whole-body motions the held atoms leave (the
rank rule prep's check states, `science/normal-modes.md` § 3.1), and each
`.EPSIMG`'s size from its photon energies (`Optical.Energy.Maximum` over a
step of `Optical.Broaden / 10`), one spin channel's and what a second adds,
each in the one spelling of a file's size (`units.size_words`).
The run's one job is worded by the points declaration (`prep.walk_words`):
its calls prepared — where the stage runs its optical phase, the rest
planned by the job — one time limit for the whole run. The wall stays the person's.

**A SIESTA vibration description that states no *Compute IR*, *Compute
Raman* or *Raman for*** — its `es_mode_selection` deciding the Raman, its
charges always written — is refused by prep naming
`jobset migrate` — the selector's rows are retired on SIESTA
([`engines/template.md`](?doc=engines/template.md) § 3) — and migrate states
the three from what it said: `skip` → *Compute Raman* off; `all` →
*Compute Raman* on, *Raman for* `all`, or `range` with the window's bounds
where it gave one; *Compute IR* on — so the deck it renders computes what
it computed before. An `explicit` list is refused by name: mode numbers have
no range to become, so the person chooses *All modes* or a range.

**A calculation described before** — a `relax → freq` ladder — is read
as it is wherever it stands: its runs are runs, read by the run door, and a
launched one is never prepared again. **Before any verb writes** for such a
description — `prep`, a Save from Task setup — `jobset migrate` turns the two
stages into the one (the `relax` stage's overrides onto the relaxation
items, `freq`'s onto the rest, a conflict refused by name) and prep refuses
an unmigrated one naming migrate, as it refuses a retired item
(`template.RETIRED_ITEMS`). The retired stage — its name, the role it
played, 2.42.0 and why — is the kind table's, on SIESTA's part of the
vibration (`execution/architecture.md` § 3.3); both the refusal and the fold
read it. `status` and the Results ladder read an old
calculation's two stages by their folders.

#### 10. Raman, presented — at the laser and the width a person asks *(the user, 2026-10-26: "agree with your M4 recommendations … need export, and api to support netcdf file reading")*

**What it is**: after a SIESTA vibration whose optical phase ran, each picked
mode's Raman strength at a laser the person names, derived when asked from
the $\varepsilon_2$ the run stored (`<label>.optical.nc`) — no new calculation; a new
laser is a new number in a second. Nothing derived is written into the
calculation: the result keeps a SIESTA mode's `raman_activity_a4_amu`
null (§ 8), and the view is served beside it.

**The one derivation** — `spectra/raman.raman_view(result, optical, *,
laser_nm, broaden_ev, activity_share)`, the pattern of `infrared_view` (§ 5.10 ②), over the
data file read through its one reader (`spectra.optical_data.read_optical_data`,
through `ncdata.reading`); `raman_view_of(path, *, laser_nm, broaden_ev,
activity_share)`
reads the result at `path` and the data file it cites beside it, and names
both by their sha256 — the one door the load door, the export and
`postprocess` ask. **The physics, each formula, is the method's § 3.2a**
([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md));
here, the numerical choices and the refusals. The laser and the width are
each a positive number (`read_ask`); a laser whose photon energy lies
outside the stored spectrum is refused, naming its ends; a data file written
before any optical call ended — its photon energies none yet — is refused,
saying so. Per frame:

1. **The spectrum**, the spin channels summed, on the run's photon-energy
   grid.
2. **Broadened to the width asked** — a Gaussian of
   $\sqrt{\sigma^2-\sigma_{\mathrm{run}}^2}$, since two Gaussians make one,
   in SIESTA's own convention of `Optical.Broaden` — $\sigma$ the $s$ of
   $e^{-(E/s)^2}$, its full width at half height $2\sqrt{\ln 2}\,s \approx 1.665\,s$;
   exact for a transition a few widths above zero (§ 12), and not below:
   SIESTA stores only the part of each line above zero, so a line within a
   few widths of zero — a metal's near-Fermi pairs — keeps less weight when
   widened after the run than a run at the wider width would;
   $\sigma_{\mathrm{run}}$ the optical deck's, from the optical keywords the data
   file's `/settings` keeps, read by the deck's reader (`parse_fdf_params`) —
   a deck stating none is refused. The run's own width is the narrowest there
   is: a smaller one is refused, saying the run's.
3. **$\varepsilon_1$ by Kramers–Kronig** (the method's step 3), at the laser's
   energy (step 1, `constants.HC_EV_NM`) and at zero: the principal value
   taken by subtracting the pole's value — and its slope at a grid point —
   read from a cubic spline through the spectrum, and adding its
   closed-form integral, the trapezoid on the run's uniform grid up to its
   `Optical.Energy.Maximum`; the static integrand from the grid's first
   energy above zero.
4. **$\alpha$** (step 4) in Å³, $V$ the reference structure's cell volume —
   a data file whose structure has none is refused; complex at the laser,
   its imaginary part read from the same spline; static, real.

Per picked mode, from its two frames, $\partial\alpha/\partial Q$ and
$R(\hat e) = \lvert\partial\alpha/\partial Q\rvert^2$ (steps 5–6), at
the laser and static — the squared modulus of the complex polarizability's
change, as a Raman tensor at a laser is [Gillet2013] (the user, 2026-10-26:
*"Full complex"*); ranked by the laser's against the strongest real mode,
no rank at or below the Raman channel's band floor
(`activity.CHANNEL_PRESENT_FLOOR_RAMAN_A4_AMU`, $10^{-3}$ Å⁴/amu — set on the
activity's scale, $45a'^2+7\gamma'^2$, 45–79 times the orientation-averaged
$R$ (the method's § 3.2); as a gate of whether there is a band at all it serves $R$ too).
Frame 0's $\alpha$, at the laser and static, is said once. A mode with a side
not done is a row naming the side and its state — `not ended`, `failed`, `not run` or `not done` —
never a number from one side.

**Each mode's verdict, and the cut it was given by** *(the user, 2026-11-22,
§ 6.11 § 9 item 4 (ii))*. The strengths at the laser of
the picked modes whose two sides are done are one channel, judged by the rule
PySCF's stored activities are judged by (§ 6.6), asked of its one door,
`activity.channel_cut(values, real, present_floor=CHANNEL_PRESENT_FLOOR_RAMAN_A4_AMU, share=)`
once, `real` the modes whose frequency is real, `share` the one asked
(`activity_share`, read by `activity.read_share`, § 6.6), each mode's `relative`
ranked from that same cut (`ChannelCut.relative`): each mode `raman_active`
true or false, `null` for a mode with a side not done — it has no strength
to judge — and for every mode with no real strength to judge by (§ 6.6);
the view's **`cut`**, the line and its words: `share`, the share asked;
`cut_a4_amu`, the cut in
Å⁴/amu — that share of `strongest_a4_amu`, the strongest real mode's
strength (§ 6.6), under no band the band floor, `null` with no real
strength; `widest_gap_decades` and the two strengths it lies between,
`above_gap_a4_amu`, `below_gap_a4_amu` (`null` with fewer than two strengths
above zero, no band, or no real strength); and `words`, the sentence the
page shows as written, from the one wording (`activity.cut_words`); and the
view's **`band`**, what the strengths hold (`ChannelCut.band`) —
`holds_a_band`, and `found`, the rule's word (`activity.FOUND_WORDS`,
§ 6.6); `null` while no strength is computed — what the chart's Raman lane
draws by. The words, for
example, on the road's CO₂ at 150 Ry: *Raman-active above 0.00448 Å⁴/amu, a
ten-thousandth of the strongest; the widest gap among the strengths, 2.3
decades, between 44.8 and 0.231 Å⁴/amu, has its middle above a thousandth
of the strongest — too high to be taken as the line between bands and
leftovers* (what each run measured, the method's § 3.2b); asked at a
thousandth, *Raman-active above 0.0448 Å⁴/amu, a thousandth of the
strongest; …*, and at a share the table of shares does not name, its number
— *0.01 of the strongest*. The static
strength takes no verdict: beside a metal it is not defined (the method's
§ 3.1). The verdict is the view's, served beside the result and never
written into it: a SIESTA mode's stored class stays `partial`, its
infrared view's verdict served beside the result alike (§ 5.10 ②).

**The step it was derived with**: the view states the result's `step` — its
rule, $f$ under the zero-point fraction — its words, `step_words`
(`spectra.raman.step_words_of`, over `vibration.raman_step_words`, the
imaginary modes a zero-point rule pushed by the force-constant displacement
named; the load door serves the same words with a result before any laser,
`raman_step_words`), and $\delta$, and per mode its
$\delta Q$ and **`largest_move_ang`**, how far its two frames move its
most-moving atom, $\delta Q\max_k\lvert L_k\rvert$ (`vibration.largest_move` on
the mode over every atom) — $\delta$ for every mode under the force-constant
displacement, $f$ of the atom's zero-point move under the other rule, $\delta$
again for an imaginary mode there. **It answers**: the laser, the width asked and
the run's, $\hat e$, the step and $\delta$, the equilibrium $\alpha$, the cut,
and per mode its frequency, $\delta Q$, its most-moving atom's push,
$\partial\alpha/\partial Q$ and $R$ at the laser and static, its rank, its
verdict and its state.

**What the person sees** (the decisions, § 13): **the laser is the person's
to name** — no default; until one is typed the Raman lane says *type the
laser's wavelength — the strength depends on it*, with 532, 633 and 785 nm
offered (M4-b); **the width starts at the run's own** — any other starting
number would be one molbuilder invented (M4-a); **the quantity is named as
what it is** — *Raman strength*, the static value beside it *Raman strength,
static*, each with its note under the table naming the light's direction,
the laser and the width ([`web/spectra.md`](?doc=web/spectra.md) § 3.3) —
never under PySCF's *Raman activity*, the tumbling
molecule's $45a'^2 + 7\gamma'^2$, a different number (the method's § 3.2,
M4-c); **strengths, not intensities** — the laser-frequency and temperature
factors of a measured intensity are not applied, on either engine (M4-d);
**each mode's verdict beside its strength, and the cut under the table** in
the cut's words, the step in the note's ([`web/spectra.md`](?doc=web/spectra.md)
§ 3.3); **the share the verdicts are taken at is the person's**, a box
beside the laser's (§ 6.6; [`web/spectra.md`](?doc=web/spectra.md) § 2.1).
Every number states its width, and the laser's its laser: near a resonance,
and for a metal's near-Fermi transitions, the width changes $\alpha$ — the
static one too, since the static integral reads the smoothed spectrum. **The
Methods paragraph**: the result's, written by the run, says the route — its
optical calls, the strengths derived on request at a laser — or that none
were requested (`methods.siesta_raman_sentence`); a view shown adds its
sentence at load — the route, $\hat e$, the step, the laser, the width, and
*independent states, no local field* (the method's § 3.3,
`methods.raman_view_sentence`) — and its citation joins the result's
`bibliography_keys`; the run's sentence and the view's both name the step —
*… at ±δQ along each picked mode, pushed by the force-constant displacement*
or *… by half of each mode's zero-point width*, the view's with $\delta$
under the force-constant displacement (`vibration.raman_step_words`) — and
the view's ends with each mode's verdict taken against the strongest real
mode's strength, in the cut's words, or, with no real strength to judge by,
that no verdict is taken.

**The doors** — one derivation, asked four ways:

| door | asks | answers |
|---|---|---|
| the load door, `POST /api/spectra/load` | `raman: {laser_nm, broaden_ev?}` beside `infrared`, read by `spectra.raman.read_ask`; `activity_share` beside them, read by `activity.read_share` (§ 6.6) | `results.raman`, the view, its verdicts at the share asked; a view the result cannot give — no optical route, no optical call finished yet, a deck stating no width, a width below the run's, a laser outside the stored spectrum, a data file with no cell — `results.raman_said`, the result still loading |
| the export, `GET /api/export` and `molbuilder jobset export` | `format` `netcdf` or `csv`; the vibration's export asks, the kind table's rows ([`model/datafiles.md`](?doc=model/datafiles.md) § 5a) — the page's Raman view's, as it applied them | the calculation's vibration data files as they are, the view composed now (below), and its runs' steps and each step's SCF cycles, `<label>.steps.nc` ([`model/datafiles.md`](?doc=model/datafiles.md) § 9.5) |
| a script, `molbuilder.postprocess` | `raman_view(path, laser_nm=, broaden_ev=None, activity_share=None)`; `read_optical_data(path)`; `read_raman_data(path)` | the same view; the optical calls' data file as data, with its atom index map; an exported view as data |
| a notebook, with no molbuilder | `xarray.open_dataset(path, group="frames")` | every data file reads as NetCDF-4 alone (`model/datafiles.md` § 0) |

**The export of a vibration calculation** — one composition,
`spectra/export.export(calc, fmt, *, folder=None, laser_nm=None,
broaden_ev=None, activity_share=None)` of the calculation (`calculation.at` of the path asked)
and the result it holds — the one in `folder`, the run the viewer shows;
else its stage's newest run's (`result_path`) — through the one composer
both exports share (`ncdata.exported`, one `Exported` shape for both) —
**what is already there, and the view at the
laser named**: `<label>.spectra.nc` and, on a SIESTA run with an optical
phase, `<label>.optical.nc`, each copied as its writer wrote it;
`<label>.steps.nc`, its runs' steps and each step's SCF cycles — its
relaxation's, its force constants', its optical calls' — composed now
([`model/datafiles.md`](?doc=model/datafiles.md) § 9.5), the runs that give
none said, and where none has finished a step, the file not in it and that
said; and, when a laser is named, `<label>.raman.nc`, the view composed now
at the share named (§ 6.6) through the data-file framework ([`model/datafiles.md`](?doc=model/datafiles.md) § 1,
`molbuilder/raman-view@6`), stating it, citing the two files it was derived from by name
and sha256. **NetCDF**: the files; **CSV**: each file's tables and README
(`ncdata.as_tables`) — flat for one file, a folder each for several. A
download is one zip
(`<label>.vibration-netcdf.zip`, `<label>.vibration-csv.zip`); the command
writes into the folder named, outside the calculation, refused where the
name is there already. No laser named on a SIESTA result with optical calls:
the export holds the data files and says the view is not in it. **Refused by
name**: a form not one of the two; a calculation of another kind, or with no
run or no result yet; a displacement sweep named by its calculation, whose
several stages each hold a result; a width or a share named with no laser,
in the export's words — the Raman view's, at a laser — and, on a result
whose Raman is not the optical route, that its classes at another share are
the page's box or a script's
([`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
§ 3); a share that is not one (`activity.read_share`); a laser
named for a result whose Raman is not the optical route (a PySCF result
stores its activity); the view's own refusals (above); a data file that does
not read, in its reader's words. Nothing is written into the calculation, and the
ledger has no line of it.

**`<label>.raman.nc`** (`spectra/raman.py`'s variable table; written only by
an export):

Every group, variable and attribute it holds, with what it is: [`model/datafiles.md`](?doc=model/datafiles.md)
§ 9.4.

A view of any schema but `raman-view@6` is refused by its reader with the
way back: the view exported again.


#### 11. Where each piece lives

| piece | where |
|---|---|
| **one stage on both engines** | each pair's `stages` in the kind table (`ladder.fresh_stages`); the kind table's vibration roles, the phases' (§ 9); `ladder.independent` false for the kind (§ 6) |
| **a run of points** | the framework, [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md): the pair's record in the kind table, `[vibration.on.siesta.points]` (`kind_table.run_of_points`) — its declaration, its unit *call*, finished when every call is *done*, its calls sharing *one* wall, its count's words (`vibration_phases.count_words`) and a round's outcome (`runpoints.outcomes`), its steps `plan`, `record`, `finish-run`; its declaration, `spectra/vibration_points.py` (`POINTS`, a `jobset.points.PointsOf`): the calls prep prepares (`relax`, `fc`), the calls a run holds (its index's), a call's entry, what it must hold and whether its verdict counts, its start and needs, its relaunch, the `optical/` container planned by `fc`, the run's facts and what it needs beyond its calls (its finish); the run's index, its stamps and its rules, `runpoints`; prep, launch's walk (`submit._points_walk`), `materialize`, `continuation` (`point_rows`, `points_state`, `point_done`, `count_of`, `stage_run_state`), `runstatus` (`run_folders`, `_sweep_status`, `every_run`), `ready`, `prepared_with` and the run door ask it |
| **the phases** | `siesta/vibration_phases.py`: `PHASES`, `Call`, a call's index entry (`point_entry`), the count's words (`count_words`), the run's size in words (`run_size_words`); `runfiles.fixed`'s `coordinates.fdf` row |
| **the run door and the view** | `runs.folder_answer` of one folder; the run of points' view (`runstatus.points_view`, floor 6) at its root and its calls' folders, and `run_answer` for a file at its root, the run's state (§ 7); `materialize.open_sweep_run`; the opener's travelling core (`calcdirs` + `paths` in the bundle, `bring_files`' copier); the progress-log seed copied with the deck |
| **prep** | each phase's deck and run script in the stage's phase folder (`spec_for(part=)`, § 4); the structure's `coordinates.fdf` beside each; the count and sizes beside the wall; `Job.phases` the phases the run walks; each phase's run script with its own section's `resumes` |
| **launch** | the one walk of a run of points (`submit._points_walk`, its script `_walk_script`: a loop step per container, `needs`, `MB_JOB_STARTED` exported once for a run here — `running-a-job.md` § 3.6); `run-<n>/`, its `optical/` container and the known calls opened (`materialize.open_sweep_run`); the calls a warm launch takes over (`submit._take_over`), and a `relax` not done's warm files, through `materialize.HandOver`; `fc`'s seed one hand-over the walk copies, an optical call's the loop step's copy — its record written by `fc`'s record step, and by launch opening the call again; the refusal asking what the run needs beyond its calls (`submit._all_done`); `warm-files.toml`'s `[optical]` section |
| **the monitor** | `--member`, its run found by its folder's record (`monitor._run_of`); the report steps (`point started`, `point ended` — `monitor._point_main`) and the `notify` verb; the run's notification record (`notified.json`); the N-hour clock and `wall_near` from that record and the run's launch record (`run-reports.md` § 2, § 2.1b, § 2.6) |
| **the job's Python** | `spectra/siesta_vibration.py` (`plan`, `record`, `finish-run` — the vibration's own steps, run by each call's report steps, `runwrap.PointOfRun`; `finish`, the analysis by hand), the `.EPSIMG`'s one reader (`parse/engines/siesta_epsimg_reader.py`, travelling) and its registered parser (`parse/engines/siesta_epsimg.py`), the coordinates writer (`siesta/deck_lines.py`), the displacement rule's one function; `selection`, `calcdirs`, `paths`, `vibration_phases`, `runpoints` in the bundle |
| **the result** | `spectra/results.py`: `optical`, `raman_route` `optical`, `raman_fd_step_ang`, `phase_raman` on SIESTA (schema 13; an optical frame `not done` or `not run`, schema 14; the Raman step, `optical.step`, schema 18) — `phase_ir` and `ir_route` `charges`; `spectra/datafile.py`; `spectra/optical_data.py` (its `Var` table); `ncdata.AXES`; the record step's refusal of a `vibration` block without `raman`, or a `raman` without `step_rule` |
| **the reader of decks** | `parse/fdf.py`: `read_deck` inlines `%block Label < Filename`, as libfdf reads it, for every reader of a deck's file |
| **the view** | `spectra/raman.py` (the derivation, its ask's reader, the `raman.nc` variable table); `spectra/activity.py` (`channel_cut`, the verdict's one rule and what it did, `cut_words` its sentence — `channel_cuts` and `classify_modes`, PySCF's classes, its answer's verdicts; `read_share`, the share asked); the load door (`raman` view, its asks, the share); `spectra/export.py` and `GET /api/export`, `jobset export` for a vibration; `postprocess.raman_view`, `read_optical_data`, `read_raman_data`; `methods`; the viewer — `_ramanOf`, the two boxes and the share's, what it hands the Results tab's Export (`ctx.exportAsks`, [`web/presenters.md`](?doc=web/presenters.md) § 2), and every gate read by route (§ 8) |
| **the catalogue** | the optical items; the Raman step's two (`raman_step`, `raman_step_zero_point_fraction`, § 9); *Compute IR*, *Compute Raman* and *Raman for* on both engines, under their results' cards (§ 3.1) |
| **the sweep** | `displacement_sweep.collect_sweep` reads each stage's `fc` call below its run; `jobset migrate` turns a description of the earlier `relax → freq` ladder into the one stage (§ 9) |

#### 12. Verified — the proof of concept *(2026-10-25, H₂ in a 10 Å box, SIESTA 5.4.2 of the packaged env, by hand in scratch, outside jobset)*

One shell script ran the three phases through one call function, each
SIESTA call in its own folder, every deck's coordinates read from
`coordinates.fdf` beside it; molbuilder's own readers between the phases
(`siesta_reader`, `read_fc` + `hessian_from_fc`, `vibrational_modes`). 46 s
in all on 2 ranks:

| checked | measured |
|---|---|
| `%block AtomicCoordinatesAndAtomicSpecies < coordinates.fdf` | honoured: every output's first geometry is its coordinates file's, to the printed digits |
| the phases chained by the density | `fc` read `relax`'s `.DM` (*Attempting to read DM from file... Succeeded*); frame 0 read the force-constant run's `.DM` and converged in **one** SCF iteration — that file is the reference step's density (§ 5.3) — a displaced frame in four |
| the relaxation | 6 steps, 25 SCF iterations, 11 s; the bond 0.775 Å |
| the force constants | 13 steps, 41 SCF iterations, 19 s; 13 Hirshfeld and 13 Voronoi blocks; one mode, 4271 cm⁻¹ |
| the optical single points | 3.5–5.4 s each; `.EPSIMG` 100,001 rows (5.3 MB) at `Optical.Broaden` 0.001 Ry, 10,001 (0.53 MB) at 0.01, 1,001 at 0.1; `.contrib.EPSIMG` 30 kB; `Optical.NumberOfBands` defaulted to every band (10) |
| the polarizability | $\alpha_{zz}(0)$ = 1.32 Å³ at frame 0, 1.36 Å³ at 633 nm (the molecule's measured 0.80 Å³ mean, 1.0 Å³ along the bond — independent states, no local field, § 3.3 of the method) |
| the Raman strength | $\partial\alpha_{zz}/\partial Q$ = 4.84 Å²/amu^½ static, 5.08 at 633 nm; $R(\hat z)$ = 23.4 and 25.8 Å⁴/amu — non-zero for H₂'s one mode, which is Raman-active and infrared-silent |
| the broadening composed after the run (§ 10, step 2) | **exact**: the 0.001 Ry run's $\varepsilon_2$ convolved with a Gaussian of $\sqrt{\sigma^2 - \sigma_{\mathrm{run}}^2}$ gives, at 0.01 Ry, $\alpha(0)$ 1.3208 and $\alpha(633\ \mathrm{nm})$ 1.3552 Å³ against the direct 0.01 Ry run's 1.3208 and 1.3552; at 0.1 Ry, 1.3290 and 1.3648 against 1.3290 and 1.3648; the integral of $\varepsilon_2$ 0.3290 either way; the f-sum 1.0027. (The width itself moves $\alpha$ — 0.6 % between 0.0136 and 1.36 eV — which is why every number states it) |

Not measured here: a junction's optical cost and its `.contrib.EPSIMG` size
(every transition at every energy bin above 10⁻⁵) — measured on one junction
frame, on the machine that runs it (the method's § 5.1).

#### 13. Decisions — the user's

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

#### 14. Tests — each with the silent failure it catches

| test | category | catches |
|---|---|---|
| CO₂, carbon held, not stated relaxed, *Compute Raman* on for all modes, through `jobset init → prep → launch` — the SIESTA vibration e2e | e2e | a phase not joined to the one before (the index's `fc` coordinates' sha256 is `relax`'s output's); a call not made through its run script (its output, session log, monitor log and conclusion in its folder, each read by the run door as a point); the index, the result and the data file disagreeing; the data file not reading (its reader and `xarray.load_dataset`); the result's phases and route wrong for the run (`phase_relaxation` complete, `phase_raman` complete, `raman_route` `optical`); the run's state read *queued* before the first call and *finished* only with the finish's entry; the run's notification record holding its start, a milestone after the relaxation and after the force constants — each saying its phase's outcome and the run's count — and its finish (`run-reports.md` § 2.9); a failed part reported once per reason; **the symmetry**: the stretch whose oxygens move together reads $R(\hat z)$ ≈ 0 against the one whose oxygens move apart — CO₂'s mutual exclusion |
| the same, launched again warm after the person stopped it once an optical call started (`molbuilder jobs stop`) — a copy of it launched again cold, stopped, then launched warm | e2e | a relaunch running a done call again (`relax` and `fc` taken over, each `.continued-from` and index entry naming the run that computed it, the entry keeping that run's facts and no stamp of its own; the launch runs only the optical calls); an optical call's record standing on what only a run computing its own force constants writes |
| `raman_view`'s Kramers–Kronig on a Lorentz oscillator's $\varepsilon_2$ (closed-form $\varepsilon_1$); Gaussian sticks spread at $\sigma_{\mathrm{run}}$ then to $\sigma_{\mathrm{view}}$ equal the same spread at $\sigma_{\mathrm{view}}$ | API | the principal value, the units or the broadening's composition wrong |
| the CO₂ run exported at a laser — NetCDF and CSV — its files read back through `postprocess.read_optical_data` and `read_raman_data` and through `xarray`: the view read back equals the load door's for the same laser and width, `derived_from` names the two files by their sha256, and the stretch whose oxygens move together reads $R(\hat z)$ ≈ 0 | e2e (the CO₂ run) | an export that writes another number than the page shows; a data file a notebook cannot open; a view cut from its source |
| a deck with `%block … < coordinates.fdf` read through the fdf reader equals the same deck written inline; `deck_atoms` on it | API | the include not read: every deck reader would see no atoms |
| a displacement sweep's later stage, added on Task setup in a group of its own, through `describe → prep → launch --dry-run` (the prep protocol's rows): its prep says it takes the relaxation over from the first stage; in the first stage's group it is refused; its first launch waits for the first stage; `--cold` takes nothing; `--from` names a run, refused when that run holds no relaxation done | API | a later stage that relaxes on its own by default, or shares a job with the stage it builds on |
| a file of one stage's run named for another stage (`RunNames.restaged`), over the name generator's whole product | API | the call taken over keeping the first stage's names, so the later stage's readers find no output in it |
| the same sweep on the CO₂ run (the vibration e2e): `freq_half`'s run takes `freq`'s `relax` call over, its record naming the call that computed it, its output found by the run door | e2e | the take-over not made, or made with names no reader finds |
| the CO₂ run's calculation opened in the Results tab: the ladder's rows (`tests/test_siesta_vibration_e2e.py`) | e2e | every call's row reading `run-0` alone — eight rows a person cannot tell apart |
| the CO₂ run stated relaxed, its structure saved with a note of the person's and an earlier run's `calculation` and `relaxation` records: the result's structure (§ 6.10.1) | e2e | the person's notes dropped, or the earlier run's records carried as this run's |
| the shared CO₂ run, its view at 633 nm: the result's `optical.step` the force-constant displacement and `raman_fd_step_ang` the `.FC` header's $\delta$; each picked mode's $\delta Q$ that $\delta$ over the largest row of the result's own mode, its `largest_move_ang` $\delta$; each optical frame's geometry in `<label>.optical.nc` the result's structure moved by $\pm\delta Q\,L$; the verdict both stretches Raman-active, above a ten-thousandth of the strongest, `band.found` `gap too high`, its words naming the widest gap — the mixing of the method's § 3.2b and § 7, which the rule does not call a symmetry; the exported view read back with its `cut` and its step as the door served them; asked at a hundredth of the strongest (`activity_share`), the stretch whose oxygens move together — 5.1·10⁻³ of the other — inactive, the cut's words naming 0.01, the script's view at it the door's, and the export at that share (`--activity-share`) read back with it, a share named with no laser refused in the export's words; the free atoms' infrared along z at that share, each mode's `ir_active` its strength against a hundredth of the strongest — the stretch whose oxygens move apart, 0.5 % of the other at this mesh, inactive — and its `cut` naming the share; the Methods paragraph the run's step words, and with the view its sentence ending in the cut's words; on the page each picked mode's number in the words the door serves beside it, each IR cell its number in the door's words and its mark, and the share's box greyed at the door's default, then at 0.01 and *Update*, the together stretch's Raman cell and the apart one's IR cell reading *inactive*, the table's CSV each channel's mark under a column naming the share, and the page's Export carrying the share | e2e (the CO₂ run) | the step not stated, or stated and not taken; a verdict by a fixed cut, which would call the mixed stretch forbidden and hide that the mesh mixed it; a file or a paragraph saying another cut or step than the view took; a number rounded away; a share asked and the verdicts taken at the default, or a file not saying the share it was judged at |
| `tests/test_siesta_raman_step_e2e.py`: the road's CO₂ at `MeshCutoff` 500 Ry — its two stretches nearly the symmetric pair (the method's § 7) — carbon held, *Raman for* all four modes, launched twice, under the force-constant displacement and under half of each mode's zero-point width, on eight ranks, about seven minutes (`process/testing.md` § 6.1a), each viewed at 633 nm along z. Each: the stretch whose oxygens move apart the one Raman-active mode, the cut a ten-thousandth of the strongest, the widest gap stated beside it (`gap`, between the mixed stretch and the bends' rounding, the method's § 3.2b), each verdict its strength against the stated cut; the mixed stretch's strength its mixed share squared of the band's, within 10 %; under the zero-point rule each frame at $R_0 \pm \tfrac12 Q_{\mathrm{zp}}\,L$, the step stated, the band the same as under the force-constant step within 1 %; on the page, the force-constant run's view: each mode's ‡ cell its strength in the words the door serves beside it, the three inactive modes with *inactive* after it, and the table's CSV each strength unrounded, `raman_active_along_z_633nm_…eV_share_0.0001` and `raman_largest_move_ang` the door's | e2e | a cut at the widest gap's middle — the mixed stretch read Raman-active, the run that made the user add the floor (the widest-gap rule fails here); the frames pushed by one step and the derivative divided by another (the band off by the steps' ratio squared, the method's § 3.2b); a verdict moving with the step; an inactive mode's number rounded away to 0.00, or a verdict the CSV leaves out |
| the road's H₂, its one free atom displaced, stated relaxed, on a coarse mesh and the smallest basis, its one mode's Raman asked under *half of each mode's zero-point width* — its `fc` call and three optical calls, some 50 s (`tests/test_siesta_vibration_e2e.py`, `by_half_its_zero_point_width`): the result's `optical.step` the rule and ½, `raman_fd_step_ang` `null`, the optical calls' file the same; each frame's position, read back along the mode by the mass-weighted projection (`vibration.coordinate_of`), half the mode's zero-point amplitude at its own frequency; the view's step words and each frame's push of the most-moving atom; on the page, the run summary's Raman line naming the step in the load door's words before a laser and after, the ‡ note the same; the run's Methods paragraph the step; the view exported at the laser (`jobset export`) read back with its step | e2e | the frames pushed by the force-constant step while the result states the zero-point one — the mutant tried: the zero-point rule returning the force-constant $\delta Q$, the frame read 0.0213 against 0.0336 amu$^{1/2}$ Å; the step stated nowhere a reader looks, or a δ the run never pushed by said beside its Raman |
| `describe → prep` of the road's CO₂ with *Compute Raman* on and the Raman step set on Task setup's card — the force-constant displacement, then a quarter of each mode's zero-point width: the `fc` deck's `vibration` block, read by its reader (`deck_record.extract_vibration_record`), states the rule and the fraction as set, the fraction `null` under the first; prep's count line names the step its modes' calls are pushed by; *Compute Raman* off, `raman` `null`, and with the two items set each said to have no effect here (§ 3.1) — rows beside `tests/test_siesta_vibration_deck.py`'s | API | a step set on the page that never reaches the job, which then plans by the default; one set with Raman off, silently ignored |
| `vibration.raman_step_q` and `raman_step_words` on H₂'s stretch, real and imaginary, under each rule (`tests/test_vibration_mechanics.py`): $\delta Q$ the rule's closed form from CODATA, the rule each mode took, and the words naming the imaginary mode; and `modes_the_step_could_not_take`, from a result's optical citation: the imaginary picked modes under the zero-point rule, none under the force-constant step | API | an imaginary mode pushed by a width it has not got while the words say it took the force-constant displacement; a Methods paragraph or view saying every picked mode was pushed by half its zero-point width |
| the catalogue's `raman_step` choices and default against `vibration.RAMAN_STEPS` and the config class's (`tests/test_catalogue_agreement.py`) | API | a rule renamed on one side, the form offering a name the record step refuses after the force constants |
| `activity.channel_cut` on each of its outcomes — a gap, none two decades wide, one whose middle lies above a thousandth, one strength, no band — and an imaginary mode beside the bands, on the measured runs' strengths (ethylene's Raman, PySCF's CO₂ and water, SIESTA's CO₂ at 150 and 500 Ry; `tests/spectra/test_activity.py`): the verdict first as a result states it (`derived.mode_derivations`), then the cut, the gap's name and its two strengths; with every mode computed imaginary, or none computed, no real strength — no line and every verdict `null`; `cut_words`' sentence on each; at another share, the 500 Ry mixed stretch (3.6·10⁻⁶ of the band) inactive at a ten-thousandth and active at a millionth, the cut that share of the strongest and its words naming it; at a thousandth and a hundredth, the 150 Ry stretches; `read_share`'s default and its refusals in one sentence — 0 and 1, the rule's two ends, and a word — and `channel_cut` handed them, refused alike; a class changing with the share on two channels, PySCF's CO₂ at a tenth, its bends silent | API | the stated cut not the one the verdict took — two functions deciding one rule; the mixed stretch at 500 Ry read Raman-active (the widest-gap rule fails here); an imaginary mode taken as the reference; a share asked and not taken, or not said; a share outside (0, 1) taken — by a script asking `channel_cut` itself too |

**No row holds a forbidden mode's residue to $1/\delta Q^2$ on a run.** The law
is the central difference's over a residue of one size (the method's § 3.2b);
a run's residue is not of one size — CO₂'s is the mesh's mixing, a share of
the allowed stretch the same at any step (measured at 150 and 500 Ry, the
method's § 3.2b, § 7), and a symmetric pair's is the two mirror-image calls'
rounding — so such a row would test which residue the run has, not what
molbuilder computes. What the step must hold — taken as stated — the rows
above hold; that an allowed strength and the verdict do not move with it was
measured on CO₂ at 500 Ry under both rules (the method's § 3.2b).

---

## 6. The result file — `<label>.spectra.json`

One file, every engine, **written by the job itself** — by the PySCF deck,
and on SIESTA at the run's root by its own Python, the force-constant call's
record step and then the finish (§ 5.5, § 5.11 § 3); read by `sidecars.spectra.parse_spectra_json` →
`SpectraResults.from_dict` (`spectra/results.py`), and served to the browser by
`POST /api/spectra/load` with what is derived at load added (§ 6.6): each
mode's element shares, its thermal spread at the temperature the tab asks
and its frame-set row, each probed mode's probe — the record's values and
its views, `modes[].probe` (`vibration.Probe.to_wire`, § 6.11 § 4) — and
the Methods paragraph's infrared route. The views
a person asks are served beside it: the free atoms' infrared and the Raman
at a laser (§ 5.10 ②, § 5.11 § 10). It is
registered in [`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 6.1.

### 6.1 The schema versions — the one this molbuilder writes, and the ones it translates

The table is the history of the shape, each version's change; the reader
reads **the version this molbuilder writes** (`spectra.results.SCHEMA_VERSION`,
18) **and translates three older ones**, where their
translation is known (`spectra.results.translated`; the translations
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1
allows):

- **17** (2.91.0) is 18 before the Raman step was a choice: read as 18 with
  its optical calls' `optical.step` the force-constant displacement, where it
  cites any — the only rule they could have been taken by
  (`vibration.STEP_BEFORE_THE_CHOICE`), nothing guessed — no polarizability
  stated, as no PySCF run before kept one, and its activity classes, which
  the widest-gap rule made, derived again by schema 18's rule from its own
  stored strengths (§ 6.6) — as every older version read is; it opens as
  before on every door. Its data file and its optical calls' file read
  alike (§ 6.10.5, § 5.11 § 8);
- **16** (2.89.0–2.90.1) is 17 without the force constants: read as 17 with
  `hessian_eh_per_bohr2` `null` — it opens as before on every door, the
  Results tab, the views, the motion toolkit and the probe — and
  `with_masses` on it is refused by name where a free atom's mass changes:
  *the result stores no force constants: it was written before molbuilder
  2.91.0 kept them -- run the vibration again* *(the user, 2026-11-28:
  "Read them, isotopes refused")*. Its stored modes cannot stand in for the
  block: with their frequencies they give back $M L\Lambda L^{\mathsf T}M$,
  the block with its coupling to the removed motions taken out in its own
  masses' metric — the block itself only where that coupling is zero, an
  exact Hessian at a minimum; a real engine's keeps some (the road's SIESTA
  CO₂: 0.312 cm⁻¹ on ¹⁶O¹²C¹⁸O's bend with ¹⁸O on the first-listed oxygen,
  0.006 on the other; off a minimum far more), and the
  stored force constants give the isotopologue as the run's own path would
  ([`science/normal-modes.md`](?doc=science/normal-modes.md) § 3.2a);
- **15** (2.79.0, 2026-11-23) whose `electronic_structure` is `null` on every
  mode — every SIESTA result, every PySCF run that asked for no probe — is
  16 with another number, and is read as 16 is *(the user, 2026-11-27:
  "Read those without an old probe")*. A schema-15 file holding a probe on
  any mode holds the fixed push of § 4.8 before 2.89.0, which the record of
  § 6.11 § 4 cannot be made from: it is refused by name — *… its orbital
  check pushed each mode a fixed length; this molbuilder's checks at the
  nodes of each mode's state -- run the vibration again*.

| version | change |
|---|---|
| 4 | `runtime_info` (CPU, threads, GPU, host) |
| 5 | the optional `relaxation` and `thermo` blocks and `phase_relaxation` |
| 6 | `removed_motions`, `hessian_scope`, `n_atoms_in_hessian`, `hessian_density_fit`; the equilibrium block optional as a whole |
| **7** | `equilibrium.masses_amu` — every atom's mass, as the deck stated it and the analysis weighted by it (I3); the derived per-mode keys — the activity classes, the zero-point amplitude and displacement — **written by both engines** through one function and checked on read (§ 6.6) |
| **8** | the SIESTA route's `engine_metadata` names its force-constant range in SIESTA's numbering, `fc_range_engine_1based` — the deck's held-first order, an engine fact and not an atom's identity ([`model/overview.md`](?doc=model/overview.md) § 2.2a) |
| **9** | **the result states its structure whole** — `structure`, `Structure.to_dict(view=False)` of the equilibrium structure (§ 6.10.1): the geometry, the box, the labels with the held atoms as `frozen_atoms`, the identity columns, `info`, in place of `equilibrium.{elements, positions_ang}` and a structure's hash (`frozen_atom_idxs` still in a PySCF file written before any geometry exists, § 6.10.2); `relaxation.record` carries the relaxing stage's record whole |
| **10** | **the result states its atom index map** — `atom_index_map` ([`model/overview.md`](?doc=model/overview.md) § 2.2b): listed by user index, each atom's engine index its stages' deck order (held atoms first for SIESTA's; the user order for PySCF's) — always written, each column where it is known |
| **11** | **the force-constant run's charges** — `partial_charges`: every atom's Hirshfeld and Voronoi charge at every step, in the user order, beside each step's displaced atom, axis and side (§ 5.10 ②); `null` on PySCF and from a deck that asked for none |
| **12** | **each mode's dipole change, whole** — `modes[].dipole_derivative_d_per_ang_amu12`, $d\mu/dQ$ in D/(Å·√amu), three components, on PySCF where infrared was computed (§ 4.6); `null` on SIESTA, whose infrared is derived from the charges (§ 5.10 ②) |
| **13** | **the optical calls' citation** — `optical`, on a SIESTA run in phases whose optical calls were planned (§ 5.11 § 8): the data file the calls are recorded in, `<label>.optical.nc`, and its sha256; the light's direction; $\delta$; the selection as asked and as applied; frame 0's state and, per mode the selection applied, its frequency, $\delta Q$ and each side's state. The Raman strength itself stays derived on request (§ 5.11 § 10); `null` where no optical call was planned and on PySCF |
| **14** | **an optical frame's state may be `not run`** — its run's walk ended before it started the call, never `failed`, which is a call that ran and ended with an error — **or `not done`** — it ran to its end and is not done ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.3; *the user, 2026-10-30: "definitely not 'failed'"*) |
| **15** | **each mode's mechanics, stated** (§ 6.11 § 3) — `motion_share` (each free atom's share of the mode's motion), `largest_zero_point_move_ang`, `reduced_mass_amu` and `force_constant_mdyn_per_ang` on every mode, and the block `modes_thermal` (each mode's spread and mean quanta at the modes' own temperatures), **written by both engines** through the one derivation and checked on read (§ 6.6) |
| **16** | **the probe at the frame rule's nodes** (§ 6.11 § 4) — each probed mode's `electronic_structure` is the node record: the state, the nodes and their weights, the orbital and SCF energies at each node, each orbital's match across the geometries, the levels' average and shift, the marks and the SCF's tolerances, in place of the push $A$ and its three geometries; a schema-15 file with no probe read as 16 |
| **17** | **the force constants** — `hessian_eh_per_bohr2`, the free–free block of the Hessian each route handed the one harmonic path, in Eh/bohr², over the free atoms in the user order (§ 4.5, § 6.2), written by both engines with the modes; the modes checked on read against it at the result's own masses (§ 6.6); the modes at other masses a view, `Vibration.with_masses` (§ 6.11 § 6); a schema-16 file, and a schema-15 file with no probe, read as 17 with none stored, `with_masses` refused on it |
| **18** | **the activity classes by a share of the strongest real mode's strength** (§ 6.6), an older file's derived again from its own strengths on read; **the Raman step** — `optical.step`, `{rule, zero_point_fraction}`: `force_constant_step` with `null`, or `zero_point_fraction` with $f$ (§ 5.11 § 3, § 9; § 6.11 § 9 item 4); `raman_fd_step_ang` `null` on SIESTA under the zero-point rule, each mode's step its own $\delta Q$; on PySCF, with Raman, `equilibrium.polarizability_ang3`, the static polarizability at the run's geometry (§ 6.2). Its data file `@14`, the optical calls' `@6`; how a schema-17 file, `@13` and `@5` read, the bullets above |

`READABLE_SCHEMA_VERSIONS` (`spectra.results`) holds the four; any other
version is refused by name, by the one rule (`readable_version`), in the words
a person reads — the file, its version, the ones this molbuilder reads and the
way on: *… the result is schema N, written by a molbuilder before 2.79.0
(2026-11-23): this molbuilder reads schema 18, 17 and 16, and 15 without a probe
-- run the vibration again* (N the file's version); a later version, *… written by a
later molbuilder than this one … -- open it with the molbuilder that wrote
it*. *(The user, 2026-11-26, asked
whether every vibration result before 2026-11-23 should stop opening, with no
rewrite command and the run made again: "Drop all as asked".)* No command
rewrites an older file: its run is made again.

### 6.2 The keys, and who writes each

| key | written by | meaning |
|---|---|---|
| `schema_version` · `engine` · `engine_version` · `molbuilder_version` · `timestamp` | both | provenance; `engine` is `pyscf` or `siesta`; `timestamp` by the clock every record of a run is stamped with (`runrecord.stamp`: UTC, to the second, `Z`) on both engines — the SIESTA finish's and the PySCF script's, which imports it from `mb_pyscf.pyz` — so it compares with its run's |
| `structure` | both (§ 6.10.1) | the equilibrium structure whole, `Structure.to_dict(view=False)`: the geometry the Hessian is taken at, in the user order, its box, its labels — the held atoms as `frozen_atoms` — its identity columns and `info` |
| `n_atoms_total` · `free_atom_idxs` · `frozen_atom_idxs` | both | 0-based, in the **user** order (SIESTA: mapped back through the record); the two lists partition `range(n_atoms_total)` and the reader refuses otherwise. The held list is the structure's label, and `frozen_atom_idxs` is written only before any geometry exists (§ 6.10.2) |
| `atom_index_map` | both | which index the result's atoms are listed by — `user_index` — and each atom's user and engine index (`model/overview.md` § 2.2b); the SIESTA finish from its deck's order record, the PySCF deck the identity |
| `equilibrium.{scf_energy_eh, mo_energies_eh, homo_idx}` | PySCF | the reference SCF and its orbital ladder — the **energy subgroup** of the equilibrium block, which travels whole or not at all: **`null` in all three on SIESTA** (a periodic engine has a Fermi level, not a HOMO), and `null` in one slot only is a broken file. The masses below are separate, stated with the geometry |
| `equilibrium.masses_amu` | both, wherever the geometry is | every atom's mass in amu, in the user order — the masses the analysis weighted by, as the deck states them (I3): one positive finite number per atom, refused otherwise (§ 6.7). What a vibration's frame set's `mass_amu` channel is copied from ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5) |
| `equilibrium.polarizability_ang3` | PySCF, with Raman | **the static polarizability at the run's geometry** (schema 18): the 3×3 tensor $\alpha_{ij}$, the dipole induced along $i$ by a unit static field along $j$, in Å³ (§ 6.4) — the outside check's door (§ 4.6; the user, 2026-11-29: "Keep the polarizability (Recommended)"); not stated — the key absent — with Raman off, before the sweep ends, on SIESTA, and in a file of schema 17 or older (§ 6.5); one that is not a finite 3×3 refused (§ 6.7) |
| `modes[]` | both | ascending frequency; every entry a vibration (§ 6.3) |
| `removed_motions.{count, patterns}` | both | what the harmonic analysis removed before diagonalising: the count and the orthonormal Cartesian patterns over the free atoms; `len(modes) = 3·n_free − count` by construction |
| `hessian_scope` · `n_atoms_in_hessian` · `hessian_density_fit` | both | `free` (second derivatives for the free atoms only) or `all`; how many; whether the Hessian itself was density-fitted (`false` on the reduced route, `null` on SIESTA) |
| `hessian_eh_per_bohr2` | both | **the force constants** (v17): the free–free block of the Hessian the route handed the one harmonic path (§ 4.5), $H_{a\alpha,b\beta} = \partial^2E/\partial R_{a\alpha}\,\partial R_{b\beta}$ — a list of shape `(n_free, 3, n_free, 3)`: free atom $a$, its axis $\alpha$ (x, y, z), free atom $b$, its axis $\beta$, both atom axes in the order of `free_atom_idxs`, the user order (SIESTA's put back through its deck's order record, § 5.2), in Eh/bohr² — SIESTA's the two-sided central differences symmetrised (§ 5.5), PySCF's the analytic block as PySCF returned it (§ 4.4). Written with the modes — PySCF's Phase 2, SIESTA's force-constant record step and finish — `null` before them (§ 6.5) and in a file read from schema 16 or 15 (§ 6.1). The modes are checked against it on read (§ 6.6); `with_masses` diagonalises it at other masses (§ 6.11 § 6) |
| `ir_route` · `ir_fd_step_ang` · `raman_route` · `raman_fd_step_ang` | both | which route produced each strength and the step of a difference (§ 4.6) — on SIESTA `ir_route` `charges` (the infrared derived from the stored charges, § 5.10 ②) and `raman_route` `optical` (§ 5.11 § 10), its `raman_fd_step_ang` $\delta$ under the force-constant displacement and — v18 — `null` under the zero-point fraction, where no one step serves every mode (`optical.step`); `none` when not computed |
| `phase_relaxation` · `phase_frequencies` · `phase_raman` · `phase_ir` · `phase_es` | both | `empty` · `running` · `complete` · `not requested` (§ 4.9); the SIESTA writer writes `complete` for the frequencies, `not requested` for the probe, and for Raman `running` once its optical calls are planned and `complete` at the finish — `not requested` with *Compute Raman* off, `complete` with no call where the range kept no mode (§ 5.11 § 8); for the relaxation `complete` when the run's `relax` call ran (its record's `n_steps` in `relaxation.n_steps`, `enabled` true) or `not requested` when the box was ticked |
| `relaxation.{enabled, already_relaxed, n_steps, record, max_force_eh_bohr, max_force_all_atoms_eh_bohr, converged, warning}` | both | the tracked precondition; the judged force is over the free atoms, in Eh/Bohr (§ 4.3), and `converged` is its verdict against the criterion on every route — after the relaxation, under the person's statement, at SIESTA's reference step (§ 4.2, § 4.3, § 5.5); SIESTA writes `enabled` true when the run's `relax` call ran, or was taken over from the first stage of a displacement sweep (§ 5.9) — its relaxation record, from the run's index (§ 5.11 § 3), gives `n_steps`, and `record` is that `relax` call's record whole, `null` when no call relaxed — and PySCF's always `null`: it relaxes inside its one deck, whose relaxation the row's other keys state — and false when the box was ticked, `already_relaxed` as the person's statement, the judged force and verdict of § 5.5, and the warning the viewer shows in the phase's row |
| `modes_thermal` | both | **derived** (§ 6.6): `{temperature_k, thermal_spread_amu12_ang, mean_quanta}` (a mode's thermal row's names, `vibration.THERMAL_ROW_KEYS`) — the modes' temperatures — the file's own (§ 6.6; today's list, § 6.11 § 3) — and for each mode in order its spread and mean quanta at each of them; an imaginary mode's row `null`. `null` before the modes exist, stated so from the run's first write (§ 6.5) |
| `thermo` | both | `regime`, the headline temperature — and pressure for `rrho`, `null` for `vibrational-only` — with `zpe_eh`, `h_eh`, `s_eh_k`, `g_eh`, `n_modes`, `n_imag_excluded`, `n_rigid_removed`, `note`, and `grid` (§ 4.7) |
| `selected_mode_idxs_1based` | PySCF | the modes that got the electronic-structure probe |
| `config` | both | how it was computed: what the description held (the PySCF config as a dict); on SIESTA the engine, the kind (`calculation`) and the stage, and `deck` — the force-constant deck: its `name` and `sha256` (the deck file's alone); its `keywords` and `blocks`, every keyword and block it states as written, by their spelling, but its geometry (`parse.fdf.GEOMETRY_KEYS`: the coordinates and the lattice, which the result states from the structure) — the functional, the basis, the mesh, the k-points, the species; and its `pseudopotentials`, each species' `<label>.psml` SIESTA opened beside the deck, by name and sha256 |
| `methods_text` · `bibliography_keys` | both | the composed paragraph and the keys it cites (§ 4.10) — at load, a view shown adds its sentence (§ 5.10 ②, § 5.11 § 10), the Raman's with its citation among the keys |
| `engine_metadata` | both | engine-specific facts; SIESTA: `fc_file`, `fc_displacement_ang`, `fc_range_engine_1based`, `fc_asymmetry_max_ev_ang2`, `reference_force_criterion_ev_ang` (§ 5.5). `fc_range_engine_1based` is `FC.First … FC.Last` in SIESTA's numbering — the deck's held-first order, 1-based — named as the engine's here and in `fc-sweep.json`'s stage rows: an engine fact, not an atom's identity ([`model/overview.md`](?doc=model/overview.md) § 2.2a) |
| `optical` | SIESTA | `{data_file, data_sha256, direction, displacement_ang, step, selection, reference, modes}` — the optical calls' citation (§ 5.11 § 8): `data_file` the calls' data file at the run's root and `data_sha256` its bytes', `direction` the light's three components (`Optical.Vector`), `displacement_ang` $\delta$, the force-constant run's step, `step` the Raman step `{rule, zero_point_fraction}` — `force_constant_step` and `null`, or `zero_point_fraction` and $f$ (v18; the rule each mode's $\delta Q$ was taken by, § 5.11 § 3), `selection` `{asked, applied}`, `reference` frame 0's state, `modes[]` `{mode, frequency_cm1, dq_amu12_ang, plus, minus}` — each side's state `finished`, `not done` (it ran to its end and is not done), `failed`, `not run` (its run's ended walk never started it) or `pending`, by the run's one done rule (`OPTICAL_STATES`). `null` where no optical call was planned, and on PySCF; refused when a key is not one of these or a state not one of the five |
| `partial_charges` | SIESTA | `{displacement_ang, steps, charges_e}` — the force-constant run's steps in SIESTA's order (§ 5.4): `steps[i]` is `{atom, axis, side}`, the displaced atom by user index, `x`/`y`/`z`, −1 or +1, step 0 the reference `{null, null, 0}`; `charges_e.hirshfeld[i]` and `charges_e.voronoi[i]` every atom's charge at step `i`, in e, positive where electrons left the atom, in the user order (§ 5.10 ②). `null` when the deck asked for none (*Compute IR* off), and on PySCF; a deck that asked and an output that printed none is the record step's error, the force-constant call then not done |
| `runtime_info` | PySCF | CPU, threads, GPU — the run's set-up as it started (`runtime_info.runtime_facts`), and never the machine's name *(the user, 2026-11-27: "Keep host names out")*: which machine a run ran on is the run's own records' — its session log, the run panel's *Host* ([`web/results.md`](?doc=web/results.md), *Computation*) — not its result's, which is shared and kept. A result written before states a `hostname` here and is read as before: the block is open, and no version moves |

### 6.3 A mode

| key | meaning |
|---|---|
| `index_1based` · `frequency_cm1` | a negative wavenumber **is** an imaginary mode (a saddle, not a minimum), reported, never dropped; `has_imag` says so. Checked on read against the force constants at the result's masses (v17, § 6.6) |
| `eigenvector_canonical` | `(n_free, 3)` Cartesian, $\sum m_k\lvert L_k\rvert^2 = 1$ in amu — the science form: intensities, the physical amplitudes and the element shares pair with **this** one. Checked on read against the force constants, up to its sign and, within a degenerate set, a turn among the set (v17, § 6.6) |
| `eigenvector_display` | the same, rescaled so its **largest absolute Cartesian component** is 1 (not the largest per-atom length: an atom moving off-axis swings up to $\sqrt{3}$ of it) — the animation's exaggerated form only |
| `ir_intensity_km_mol` · `raman_activity_a4_amu` | `null` when the channel was not computed (not requested, or the engine has none); **`0.0` is a measured absence**, a symmetry-forbidden band's residue |
| `dipole_derivative_d_per_ang_amu12` | each mode's dipole change $d\mu/dQ$, three components x, y, z in D/(Å·√amu) (PySCF where infrared was computed; `null` otherwise): the vector `ir_intensity_km_mol` is the orientation average of, and every light direction's strength is computed from (§ 4.6) |
| `electronic_structure` | the probe of § 4.8, the node record of § 6.11 § 4: the state its nodes are of, the nodes and their weights, the orbital window's energies and the SCF energy at each node, each orbital's match across the geometries, `homo_index_in_window`, the levels' average over the state and its shift, the marks, and the SCF's two tolerances; `null` when the mode was not selected |
| `ir_active` · `raman_active` · `activity_class` | **derived**, **written by both engines** through one function and checked on read, at the default share; served at the share a person asks (§ 6.6) |
| `motion_share` · `largest_zero_point_move_ang` · `reduced_mass_amu` · `force_constant_mdyn_per_ang` | **derived**, **written by both engines** through one function and checked on read (§ 6.6, § 6.11 § 3): each free atom's share of the mode's motion, $m_A\lvert\mathbf L_A\rvert^2/\sum_B m_B\lvert\mathbf L_B\rvert^2$ — the canonical form's sum being 1 — one per free atom in the free list's order; the largest single-atom move at $Q_{\mathrm{zp}}$, Å (`null` for an imaginary mode); the reduced mass $1/\sum_A\lvert\mathbf L_A\rvert^2$, amu, and the force constant $\mu\lvert\omega\rvert^2$, mdyn/Å, by Gaussian's convention [Ochterski1999] — both `null` for a mode with no motion, every row zero, which has neither |
| `zero_point_amplitude_amu12_ang` · `zero_point_displacement_ang` | **derived**, **written by both engines** through one function and checked on read (§ 6.6): the zero-point amplitude of the mode, $Q_{\mathrm{zp}} = \sqrt{\hbar/2\omega}$ in amu^½·Å — $\sqrt{\texttt{ZERO\_POINT\_Q2\_AMU\_ANG2\_CM1}/\tilde\nu}$, the constant 16.858 amu·Å²·cm⁻¹ derived in `constants.py` from the two constants the wavenumber conversion uses plus the Bohr radius — and the Cartesian displacement of every free atom at that amplitude, $Q_{\mathrm{zp}}\cdot L_{\mathrm{canonical}}$ in Å: the **mass-calibrated displacement** a vibration-coupled transport step moves the structure along (the thermal amplitude is this times $\sqrt{\coth(\hbar\omega/2k_BT)}$, [`web/spectra.md`](?doc=web/spectra.md) § 4.1). `null` for an imaginary mode, which has no amplitude |

**The two normalisations must never be crossed** — the exaggerated amplitude
(Å) pairs with the display form, the physical amplitudes (√amu·Å) with the
canonical form, and an export records which pairing produced it
([`web/spectra.md`](?doc=web/spectra.md) § 4.1, [`web/vibrationview.md`](?doc=web/vibrationview.md) § 12.2).

### 6.4 Where every number comes from

The chain from the engine to the key, so a reader can see what molbuilder only
passes through and what it **derives** — the derived half is the only part its
tests can meaningfully guard:

| key | the engine reports | what molbuilder does | units |
|---|---|---|---|
| `equilibrium.scf_energy_eh` | `mf.kernel()`'s return | stored as is | Hartree |
| `equilibrium.mo_energies_eh` | `mf.mo_energy` | a non-finite entry written as null (`spectra.results.finite_or_none`) | Hartree |
| `equilibrium.homo_idx` | `mf.mo_occ` | **derived** — `homo_index` (§ 4.3) | index |
| `equilibrium.polarizability_ang3` (with Raman) | `_polarizability(mf)` at the equilibrium — PySCF's coupled-perturbed polarizability, one more call by the sweep's own function, no density fitting, on the CPU | Bohr³ times $(\text{Bohr}/\text{Å})^3$, written as a 3×3 list | Å³ |
| `structure`'s coordinates | the relaxed (or asserted) geometry | the Hessian's geometry, `COORDS_EQ_ANG` | Å |
| `equilibrium.masses_amu` | — | **stated** by molbuilder at prep — `chemistry.atomic_mass`, the isotope-averaged standard weights — in the deck (the PySCF deck's `MASSES_AMU`, the SIESTA deck's `vibration` block), and written as the analysis used them (I3) | amu |
| `modes[].frequency_cm1` | the eigenvalues of § 4.5 | $\operatorname{sign}(\lambda)\cdot\sqrt{\lvert\lambda\rvert}\cdot 5140.487$; imaginary → negative wavenumber, never dropped | cm⁻¹ |
| `modes[].eigenvector_canonical` | the eigenvectors of § 4.5 | the canonical normalisation, from the one path on both engines — for $\sum m\lvert L\rvert^2 = 1$ in amu, its unit is 1/√amu | 1/√amu |
| `modes[].eigenvector_display` | — | **derived** — per-mode rescale to its largest absolute Cartesian component 1 | dimensionless |
| `modes[].ir_intensity_km_mol` | $d\mu/dR$ (analytic response, or dipoles at displaced geometries) | **derived** — $d\mu/dQ = \sum (d\mu/dR)\cdot L_{\mathrm{canonical}}$ (`vibration.projected_on_mode(DMU_DR, L_canonical)`, § 6.11 § 2), then $42.2561\cdot\lvert d\mu/dQ\rvert^2$ | km/mol |
| `modes[].dipole_derivative_d_per_ang_amu12` | the same $d\mu/dR$ | **derived** — $d\mu/dQ = \sum (d\mu/dR)\cdot L_{\mathrm{canonical}}$, the vector itself, before it is squared (§ 4.6) | D/(Å·√amu) |
| `modes[].raman_activity_a4_amu` | polarizabilities at displaced geometries, in Bohr³ | **derived** — central differences, the Placzek scalar, one global $(\mathrm{Bohr}/\text{Å})^6 \approx 0.021959$ | Å⁴/amu |
| `modes[].zero_point_amplitude_amu12_ang` · `zero_point_displacement_ang` | the mode's frequency and canonical vector | **derived** by the one function both writers call (§ 6.6), each by `vibration`'s own — `zero_point_amplitude_amu12_ang`, `zero_point_displacement_ang`: $\sqrt{16.858/\tilde\nu}$, times $L_{\mathrm{canonical}}$ per free atom (§ 6.3) | amu^½·Å · Å |
| `modes[].motion_share` · `largest_zero_point_move_ang` · `reduced_mass_amu` · `force_constant_mdyn_per_ang` | the mode's frequency and canonical vector, and the masses of § 6.2 | **derived** by the same function (§ 6.6), each by `vibration`'s own — `motion_shares_of`, `largest_zero_point_move_ang`, `reduced_mass_amu`, `force_constant_mdyn_per_ang` (§ 6.3, § 6.11 § 3) | 1 · Å · amu · mdyn/Å |
| `modes_thermal` | the modes' frequencies | **derived** by the same function (§ 6.6) — `vibration.thermal_row` at each of the modes' temperatures, the file's own (§ 6.6) | K · amu^½·Å · 1 |
| `relaxation.max_force_eh_bohr` (SIESTA) | the first `siesta: Atomic forces` block of the run's output, its FC step 0 | **read** by the finish (§ 5.5) — the largest over the free atoms, eV/Å → Eh/Bohr; `converged` against the tolerance the reference geometry was relaxed to (§ 5.5) | Eh/Bohr |
| `engine_metadata.fc_asymmetry_max_ev_ang2` (SIESTA) | the `.FC` file | **derived** — $\max\lvert H_{ij} - H_{ji}\rvert$ over the free block before symmetrisation (§ 5.5) | eV/Å² |
| `engine_metadata.reference_force_criterion_ev_ang` (SIESTA) | the tolerance the reference geometry was relaxed to (§ 5.5) | **read** by the finish from the deck's `vibration` block — the criterion the verdict used, so the verdict carries its provenance (§ 5.5) | eV/Å |
| `modes[].electronic_structure.state` · `q_amu12_ang` · `weights` | — | the state is the person's temperature on the mode's oscillator (`probe_temperature_K`); the nodes and weights **derived** from it, the frequency and the node count by the one rule (`vibration.probe_rule`, § 6.11 § 4) | — · amu^½·Å · 1 |
| `modes[].electronic_structure.mo_energies_eh`, `scf_energies_eh` | `mf.mo_energy`, `mf.e_tot` at each node | stored as is, node by node, node 0 the equilibrium's; an orbital energy not finite written as null (`spectra.results.finite_or_none`); a node whose SCF failed (did not converge, or stopped) `null` throughout (§ 6.11 § 4) | Hartree |
| `modes[].electronic_structure.orbital_match` | the overlap of the two geometries' orbitals, $C_0^{\mathsf T} S(R_0, R_j)\,C_j$ | **derived** in the deck (`spectra.pyscf_vibration.orbital_match`): each window orbital's equilibrium partner, its place in the window, `null` outside it | index |
| `modes[].electronic_structure.average_eh` · `shift_eh` · `marks` | — | **derived** from the node energies, the weights and the tolerances (`vibration.probe_average`, `probe_marks`), written beside them and checked on read (§ 6.6) | Hartree · Hartree · words |
| `modes[].electronic_structure.scf_conv_tol` · `scf_conv_tol_grad` | the solver's `conv_tol` and `conv_tol_grad` | read back off the solver once per run (`input.emit_scf_criteria_readback`); the gradient's PySCF's own $\sqrt{\texttt{conv\_tol}}$ where none is set | Hartree |
| `removed_motions` | — | **derived** by the one rule (§ 4.5), on both engines | count · (count, n_free, 3) |
| `thermo` | PySCF's `thermo.thermo` (rrho) or the one home's vibrational sums | the deck computes, the viewer draws; the headline is a row of the grid (§ 4.7) | Eh, Eh/K |
| `relaxation.max_force_eh_bohr` (PySCF) | the nuclear gradient at the judged geometry | the largest force over the **free** atoms; the all-atom figure beside it | Eh/Bohr |
| `hessian_eh_per_bohr2` (v17) | PySCF: `hess_elec` + `hess_nuc` + the dispersion block over the free atoms where atoms are held; with none held, the analytic infrared route's Hessian (IR alone wanted, § 4.6) or `mf.Hessian().kernel()`'s (§ 4.4's three branches); SIESTA: `.FC` rows in eV/Å² | **stored as handed to the one path** (§ 4.5): PySCF's as returned; SIESTA's the mean of the two sides, symmetrised, converted (§ 5.5); both atom axes in the free list's order, SIESTA's put back in the user order (§ 5.2) | Eh/bohr² |
| `partial_charges.charges_e` (SIESTA) | each step's *Hirshfeld* and *Voronoi Atomic Populations* blocks of the run's output | **read** by the finish through SIESTA's one reading pass, put in the user order through the deck's order record; the free atoms' infrared is **derived** from them when asked (§ 6.6) | e |

**Two rules this table enforces** *(2026-09-09)*: a number molbuilder only
passes through is not ours to test — a test asserting the magnitude of
`scf_energy_eh` asserts PySCF; what is ours is that it reaches the right key in
the right unit, unrounded. And a number molbuilder **derives** must have its
rule callable, not embedded in script text: `homo_index`, the harmonic path,
the thermo sums, the structure the result states (`equilibrium_structure`),
the imaginary flag and the projection of a derivative onto a mode
(`vibration.is_imaginary`, `projected_on_mode`, § 6.11 § 2)
and the infrared strength are imported by the deck from `mb_pyscf.pyz`, so
one implementation runs and is tested — the infrared strength a callable,
`activity.ir_strength_km_mol`, since it grew its branch (averaged over
orientations, or along the light). The Raman scalar is still inline, because
it has no branch — the trigger `siesta/makov_payne.py` states: copy a branchless
formula if you must, make it a callable that travels as its module once it has a branch; the same ruling
covers the free/held index bookkeeping, branchless. If any of them grows a branch — a second
polarizability convention, a per-mode prefactor — it moves to a callable the
way `homo_index` did.

### 6.5 What a SIESTA file looks like beside a PySCF file

| | PySCF | SIESTA |
|---|---|---|
| `equilibrium.scf_energy_eh`, `mo_energies_eh`, `homo_idx` | numbers | **`null`, all three** |
| `modes[].ir_intensity_km_mol`, `raman_activity_a4_amu` | numbers, or `null` when not requested | **`null` on every mode** |
| `modes[].dipole_derivative_d_per_ang_amu12` | the vector, where infrared was computed (v12) | `null` — the free atoms' infrared is derived from `partial_charges` |
| `modes[].electronic_structure` | present on selected modes | `null` |
| `ir_route` / `raman_route` | `ir_route` `analytic` · `finite-difference` · `none`; `raman_route` `finite-difference` · `none` | `ir_route` `charges` once the charges are stored, else `none`; `raman_route` `optical` where the run's optical calls were planned (§ 5.11 § 8), else `none` |
| `thermo.regime` | `rrho` or `vibrational-only` | `vibrational-only`, the vibrational contributions alone (no total energy is reported, so `h_eh` and `g_eh` are sums above an electronic minimum taken as zero) |
| `relaxation` | the tracked phase | the force-constant run relaxes nothing: `enabled` says whether the run's `relax` call did (§ 5.11 § 3), and the verdict is the force at FC step 0 (§ 5.5) |
| `hessian_density_fit` | `true` / `false` | `null` |
| `hessian_eh_per_bohr2` | the analytic block as PySCF returned it; the one path takes its symmetric part (§ 4.5) | the central differences, symmetrised by the finish; the asymmetry before it is `engine_metadata.fc_asymmetry_max_ev_ang2` |
| `equilibrium.masses_amu` | the deck's `MASSES_AMU`, every atom | the deck's `vibration` block, every atom |
| `modes[].ir_active` · `raman_active` · `activity_class` | from the strengths computed, at the default share (§ 6.6) | `partial` — no strength is computed (§ 6.6) |
| `engine_metadata` | `{}` | `fc_file`, `fc_displacement_ang`, `fc_range_engine_1based` (SIESTA's numbering), `fc_asymmetry_max_ev_ang2`, `reference_force_criterion_ev_ang` |
| `partial_charges` | `null` — the infrared is the dipole's own | every atom's charge at every force-constant step (v11): the free atoms' infrared along a direction is derived from them when asked (§ 5.10 ②), `ir_intensity_km_mol` staying `null` |
| what the viewer shows | the spectrum of the strengths computed, the modes table, the animation, the probe's level diagrams, the thermochemistry | **the mode positions** — one line of one height at each mode, picked like a stick, with no width ([`web/spectrumchart.md`](?doc=web/spectrumchart.md) § 6.2) — and, where the result states its charges, the free atoms' infrared lane and columns ([`web/spectra.md`](?doc=web/spectra.md) § 3.2); on a run with optical calls, the laser and width boxes, the Raman column and lane at the laser named, and the export of its data files ([`web/spectra.md`](?doc=web/spectra.md) § 3.3); the modes table and the animation; the electronic-structure tab says the route's electronic response is the projected density of states along a mode, planned (§ 5.10); the thermochemistry as vibrational contributions ([`web/spectra.md`](?doc=web/spectra.md) § 2, § 9b.3) |

**One record, both engines.** Both build the file by `spectra/results.py`
(`SpectraResults`, `ModeData`, `ModeElectronicStructure`, `equilibrium_block`,
`removed_motions_of`) and `spectra/normal_modes.py` (`thermo_block`), the PySCF
script importing them from `mb_pyscf.pyz`. So a key its route or its phase gives
no value is stated from the run's first write: `null`, `none` for a route, empty
for `hessian_scope`, `thermo`, `removed_motions`. Only what the geometry states
comes later: `structure`, in place of `frozen_atom_idxs` (§ 6.10.2), and
`equilibrium.masses_amu`; and what only a finished sweep computes,
`equilibrium.polarizability_ang3` — PySCF's with Raman, absent until its
sweep ends, and wherever none is computed (§ 6.2).

**A missing number is absent, never zero.** A key an engine cannot produce is
`null`, and a reader treats it as *not computed* — a different statement from
`0.0`, which is a measured absence (a symmetry-forbidden band). How each
surface draws an absent number is [`web/spectra.md`](?doc=web/spectra.md)
§ 9b.3: mode positions instead of a spectrum when no mode carries a
strength (a SIESTA result that states no charges, until its Raman is asked at a laser) — one line at each mode, no heights, no
broadening, no width control — no column for a channel the route cannot
compute, a `—` in a column it can, the `partial` colour on the rug, and a
write-up that names what was computed.

### 6.6 Derived values — written beside what they come from, checked on read *(user, 2026-10-10: "explicit is always better than implicit in data science")*

The activity classes (`ir_active`, `raman_active`, `activity_class`) and a
mode's zero-point amplitude and displacement are **derived** — from the
strengths, the frequency and the canonical vector — and **both writers
store them**, computed by one function both bundles carry
(`spectra/derived.py`, which the SIESTA finish reaches through
`SpectraResults` and the PySCF deck imports from `mb_pyscf.pyz`): a result
file is a full record a person reads without molbuilder (§ 6.8). The reader
computes them again with the same function and refuses a file whose stored
value disagrees (§ 6.7) — a file never carries a number its own inputs
contradict.

**The activity class is a decision, so its rule is part of the file's
definition**: changing the rule below is a new schema version. A file keeps
on disk the classes it was written with, and is read with them derived
again by the rule of the schema that reads it (§ 6.1). Whether a band is
active is decided, not read, because a symmetry-forbidden mode's stored
strength is floating-point residue (measured on CO₂: 4.8·10⁻⁹ to 7.5·10⁻⁸
beside bands of 32.85 and 613.04 km/mol). The rule *(the user, 2026-11-29:
"Keep it: one simple rule (Recommended)" — asked, once a share floor decided
every verdict, whether that floor should be the rule and the widest gap only
reported)*: a mode whose channel was not computed is `partial` — every
SIESTA mode, whose infrared and Raman are derived at load from what the run
stored, never classified into the file (§ 6.5); otherwise **a mode is active
when its strength is above a share of the strongest — the default, or the
person's (below) — in a channel that holds a band**.
The strongest is the strongest real mode's — an
imaginary mode is never the reference, as it is never the one a mode's rank
is taken against (`activity.ChannelCut.relative`; the method's § 2.3). A
channel whose strongest is at or below an absolute floor (10⁻³ km/mol,
10⁻³ Å⁴/amu) holds no band: every mode with a strength is inactive, there
being nothing to be a share of. Where no real mode's strength is computed —
none yet, or every one computed imaginary — there is nothing to judge by:
no line, and no mode's verdict (`null`), never *inactive*; a stored class
is then `partial`.

A share, because the channels carry incommensurate units and a share does
not move with the run's scale; this share, because it lies between where the
residue sits and where the weakest real bands do on the runs measured: the
residue at most 3.6·10⁻⁶ of its channel's strongest — CO₂'s forbidden modes
on PySCF under 10⁻⁸, ethylene's leakage on an RDKit geometry 1.5·10⁻⁶ and
3.3·10⁻⁶ of its Raman peak, SIESTA's CO₂ at 500 Ry 3.6·10⁻⁶ (its stretches'
mixed share squared) and 10⁻¹⁹ to 10⁻¹⁷ (rounding) — and the weakest real
band 6.4·10⁻³ (methanol's infrared, the carried example) and 6.5·10⁻³
(ethylene's Raman). A mesh that mixes two modes more — CO₂'s at 150 Ry,
5·10⁻³ (the method's § 3.2b) — is read as the run is, both modes active. A
real band fainter than a ten-thousandth of its channel's strongest reads
inactive, its number shown; a larger molecule of lower symmetry, whose
faintest bands may lie lower, is not yet measured.

**The share is the person's to judge, when the results are read** *(the
user, 2026-11-30, asked whether it could be changed: "i think this is
trivial to add and this is a sensible explicit parameter for the user to
judge"; where: "When reading results (Recommended)")*: `activity_share`, a
ten-thousandth by default (`activity.DEFAULT_ACTIVITY_SHARE`), any number
strictly between 0 and 1 asked of a finished run — no run again. One reader
reads it, `activity.read_share`: absent, the default; anything else refused
by name — *activity_share is a share of the strongest real mode's strength,
between 0 and 1 -- a ten-thousandth by default -- not 2* — by every door
that takes it: the load door, as its other asks (a 400, `kind` `field`), a
script's `infrared_view` and `raman_view`, the export (§ 5.11 § 10), and the
rule's own door, `channel_cut`, which reads every share it is handed
through it — a script asking the rule directly is held to it alike. What
the load door serves at the share asked is
[`web/web-api.md`](?doc=web/web-api.md)'s load row's
(`derived.activity_classes(modes, share=)`); the infrared and Raman views
take their marks at it and state it (`cut.share`). **The stored
classes are the default's**: both writers and the check on read take it,
named (`DEFAULT_ACTIVITY_SHARE`), so a file means the same
whoever reads it and is never written again for a share asked when reading
— the classes at another share are a view, served beside the file. The
band floors and the widest gap's names are not the share, and do not move
with it. **Each channel's own mark is what the person sees** *(the user,
2026-11-30: "i thought we have explicit active marks on IR and Raman, it is
never an overall verdict"; asked whether the page should draw each
channel's mark as SIESTA's Raman table does: "Yes, mark each column
(Recommended)")*: each infrared and Raman number is drawn beside its own
channel's mark, and the CSV with it — which mark a cell shows,
[`web/spectra.md`](?doc=web/spectra.md) § 3; the ticks under the spectrum
keep the combined class.

**The widest gap is reported, never deciding**: each strength over the
strongest, sorted on a log scale, and the widest gap between neighbours —
its width in decades and the two strengths it lies between — say how near
the leftovers came to the bands. It is named `gap` where it is at least two
decades wide and its middle lies at or below a thousandth of the strongest,
`gap too high` where its middle lies above — too high to be taken as the
line between bands and leftovers — `no gap` where none is two decades wide,
and `one strength` with fewer than two strengths above zero. Before schema
18 such a gap was the cut, at its middle: a gap two decades wide whose middle
lies at or below a thousandth has its lower strength at or below a
ten-thousandth, so wherever its middle lay above a ten-thousandth it gave the
verdict the share gives. Pinned on CO₂ and the other measured runs by
`tests/spectra/test_activity.py`. **The rule is schema 18's**: an older
file's classes, the widest-gap rule's, are derived again by it on read, as
§ 6.1 says — an exact translation, the classes being the file's own stored
strengths' function.

**What the rule did is stated, and asked of one door**:
`activity.channel_cut(values, real, present_floor=, share=)` answers the
verdict and what it was given by — the strongest real value, the share
(`share`, asked by every caller: the person's, or the stored classes'
`DEFAULT_ACTIVITY_SHARE`) and the cut, that share of it, `found` — `gap`, `no gap`, `gap too high`,
`one strength`, `no band` or `no real strength` (`FOUND_WORDS`), and whether
the channel holds a band (`holds_a_band`; `band`, as a page is answered,
`null` for a channel no mode states a value in) — and the widest gap's width
in decades and the two values it lies between; the ranking is that cut's
(`ChannelCut.relative`), and the classes are its verdicts, each
channel at its own floor and the one share (`activity.channel_cuts`,
`classify_modes`, `derived.activity_classes`, each taking `share`) — so the
cut said and the cut taken are one; `activity.cut_words` says it in the
page's words, the share by the one table of shares (`share_words`: *a
thousandth*, *a ten-thousandth*; any other as its number).
**SIESTA's Raman view takes the same verdict** *(the user, 2026-11-22,
§ 6.11 § 9 item 4 (ii))*: on its strengths at the laser, the modes the run
computed (§ 5.11 § 10) — a view's, served beside the result and never
written into it, the file's SIESTA modes staying `partial` — stating its
cut and the widest gap, so a step that brought the residue near the bands
shows (the method's § 3.2b). Its infrared view takes the same verdict at
the share asked — each mode's `ir_active` and the view's `cut` (§ 5.10 ②;
the user, 2026-11-30, above) — a view's, never written into the result.

**Each mode's mechanics are stored** (§ 6.11 § 3): each free atom's
share of the motion (`motion_share`), the largest zero-point move, the
reduced mass and force constant, and the block `modes_thermal`, written by
the same one derivation as the classes and checked on read alike.

**A probed mode's probe values are stored too** (v16, § 6.11 § 4): the
nodes and their weights, from the frequency, the state and the node count;
each orbital's average over the state and its shift, at those weights; and
each orbital's mark — a decision, its rule part of the file's definition —
written by the one derivation (`vibration.probe_derivations`, through
`spectra.derived`) and checked on read alike. What the probe's numbers say
across the nodes — the slope, $g_\nu$, $S$, the even share, the noise ratio,
the harmonicity, the gap and its shift — are views (`vibration.Probe`, `m.probe`),
served by the load door, never stored; beside `degenerate` or `reordered`
the views leave the average and shift blank too, as a level's, which the
record keeps as the weights give them.

**The modes are the force constants'** *(v17; § 6.11 § 9 item 3)*. The
result stores the block its modes were diagonalised from
(`hessian_eh_per_bohr2`, § 6.2), so the modes themselves — each frequency,
each canonical eigenvector, the removed motions — are derived values of it,
and the reader checks them as it checks every other: it runs the one
harmonic path on the stored block (`normal_modes.modes_of_block`, which
hands `vibrational_modes` the block, § 4.5)
at the result's own masses (`equilibrium.masses_amu`), its geometry and held
atoms (the structure), and the axes its engine computed on
(`cell.engine_axis_kinds`, the one door, with the structure's cell where an
axis repeats), and compares. An eigenvector is fixed only up to its sign,
and the modes of a degenerate set only up to a turn among themselves — two
machines' eigensolvers may answer either — so the comparison asks only what
those choices leave alone. With $\lambda_n = \operatorname{sign}(\tilde\nu_n)\,(\tilde\nu_n/c)^2$
each stored mode's eigenvalue ($c$ = 5140.487…, the wavenumber constant of
§ 4.5), $\lambda'_k$ and $\mathbf L'_k$ the path's, $\Lambda = \max_k\lvert\lambda'_k\rvert$,
and each stored mode's overlap with each of the path's in the mass metric,

$$
O_{nk} = \sum_{A\ \text{free}} m_A\,\mathbf L_{n,A}\cdot\mathbf L'_{k,A},
$$

the file's modes are the block's when

1. **there are as many**: `len(modes)` is the path's
   $3N_{\mathrm{free}} - n_{\mathrm{rigid}}$, and `removed_motions` is what
   the path removes — its count, and its orthonormal patterns $P$ spanning
   the path's $P'$: $\lvert(PP'^{\mathsf T}P'P^{\mathsf T} - I)_{ij}\rvert \le r$;
2. **each stored mode lies among the path's, normalised**:
   $\lvert(OO^{\mathsf T} - I)_{nm}\rvert \le r$;
3. **each stored frequency is its mode's, and no two stored modes mix**:
   $\lvert(O\,\mathrm{diag}(\lambda')\,O^{\mathsf T})_{nm} - \delta_{nm}\lambda_n\rvert \le r\,\Lambda$;

$r$ = `derived.DERIVED_RTOL` ($10^{-6}$), the one tolerance of § 6.7. Each
condition holds whatever sign or turn either side chose: $O$ is then a sign
or a turn, and $O\,\mathrm{diag}(\lambda')\,O^{\mathsf T}$ over a degenerate
set is its eigenvalue times the identity. **A frequency is compared through
its eigenvalue, against the largest**: rounding moves every eigenvalue of a
symmetric matrix by at most the size of the rounding error (Weyl's
inequality) — the same amount for a stiff mode and a soft one, so a soft
mode's frequency moves the most in relative terms. $r\Lambda$ on a spectrum
reaching 4000 cm⁻¹ is 16 cm⁻² in $\tilde\nu^2$: 0.002 cm⁻¹ at 4000 cm⁻¹,
0.08 cm⁻¹ at 100 cm⁻¹ — below any meaning a harmonic frequency carries, and
far above what another machine's eigensolver moves (of order $n\varepsilon\Lambda$
for $n$ coordinates, $\varepsilon = 2.2\cdot10^{-16}$: about $10^{-13}\Lambda$
for a few hundred — an estimate from the solver's backward stability, not a
measurement). The stored derived values of § 3 are checked from the stored
frequencies and eigenvectors as before, so the chain from the block to every
per-mode number is checked whole. A disagreement names its mode, as every
derived value's refusal does (§ 6.7), in these words
(`spectra.derived.modes_disagreements`): *mode 7: frequency_cm1 is 1595.31,
the force constants at the result's masses give 1596.02*; *mode 7:
eigenvector_canonical is not a mode of the force constants at the result's
masses -- 3.1e-03 of it lies outside them* (or *-- its mass-weighted length
squared is 1.002, not 1*); *modes 7 and 9 are mixed in the force constants
at the result's masses*; *the result reports 9 modes, the force constants
at the result's masses give 7*; *the result removed 2 whole-body motions,
the force constants at the result's masses remove 3*, or *removed_motions
are not the motions the force constants at the result's masses remove*. A result that stores no
block — read from schema 16 or 15 (§ 6.1) — has its modes read as stored,
unchecked against a block it does not have. The check is one
diagonalisation of $3N_{\mathrm{free}}$ coordinates per read, on the host:
the reader's, never beside a job.

**The modes' temperatures are a choice, and the file's own** — the one
statement of the rule; § 6.2, § 6.7, § 6.11 § 3 and
[`model/datafiles.md`](?doc=model/datafiles.md) § 9.2 point here. The one
writer states the payload's own list where it states one, else today's list
(§ 6.11 § 3), through the list's one door, `normal_modes.mode_temperatures`;
the writer and the reader read a block's list one way,
`derived.stated_temperatures`. The reader checks
each row of `modes_thermal` at the temperatures the file states and never
rebuilds the list, so a later list — the thermochemistry's grid is a display
choice (§ 4.7) — changes new files only, never the reading of one already
written; a file read and written again keeps its list
(`SpectraResults.mode_temperatures_k`).

**The element shares are a view over the per-atom shares**: each free
atom's `motion_share` is the result's own — stored, checked on read
against the one derivation and worked out again by it — and
`motion_share_by_element` sums them by each atom's
element, its species label's name (`Structure.chemical_symbols`), at load
([`web/spectra.md`](?doc=web/spectra.md) § 4.2); by species label or by
region on request (§ 6.11 § 6). The sums weight nothing: they add the
shares. **The masses are the file's own** (§ 6.2): the writer and the
reader's check take the free atoms' through `derived.free_masses_of`,
refused by name where a free atom has none; everything that weights a mode
on reading — the load door's element shares, the free atoms' infrared, a
displacement sweep's mode matching (§ 5.9), `vibration()` — through
`SpectraResults.atoms_weighted`, the file's own masses.

**The free atoms' infrared, and how far a mode's frames reach in a
state, are views too** — each asked with its inputs and derived by one
function, never stored: `spectra.infrared.infrared_view`, from
`partial_charges`, for a direction and a partition (§ 5.10 ②); and
the motion toolkit's outermost move, for any state (its rule
`vibration.ModeDistribution.outermost_move`; [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
§ 4; the page's readout, `vibration_frames.readout`, for the state the
dialog asks) — the outermost frames' largest atom move for a rule,
from the mode's zero-point amplitude and its pattern
(`science/vibrational-averaging.md` § 5). The load door serves each
(`web/spectra.md` § 3.2, § 4.3).

### 6.7 What the reader refuses

`SpectraResults` is built at the boundary and refuses, by name: a schema
version it neither reads nor translates — any but 18, 17, 16 and 15 — and a
schema-15 file holding a probe (`READABLE_SCHEMA_VERSIONS`, `translated`,
§ 6.1), or one written as
anything but a whole number (`readable_version`, the reader's rule and the
typed decoder's, in the words § 6.1 gives); a phase's state not one of its words, and an
`ir_route` not `analytic`, `finite-difference`, `charges` or `none`
(`IR_ROUTES`), a `raman_route` not `finite-difference`, `optical` or `none`
(`RAMAN_ROUTES`) — the words the writers write, from one home; an `optical` citation with a key not its own or missing, a mode row likewise, a `step` whose rule is not one of `vibration.RAMAN_STEPS` or whose zero-point fraction is stated under any but `zero_point_fraction` or missing under it, a direction not three numbers, no `displacement_ang`, or a frame state not `finished`, `not done`, `failed`, `not run` or `pending` (`checked_optical`, `OPTICAL_STATES`, § 6.2);
`partial_charges` whose steps are not the force-constant run's — $1 + 6\,n_{\mathrm{free}}$
of them, step 0 the reference, then each free atom along x, y, z, side −1
before +1 — or whose charges are not one finite number per atom at every
step, or name a partition other than `hirshfeld` and `voronoi`; a stated
`hessian_eh_per_bohr2` that is not a `(n_free, 3, n_free, 3)` list, that
holds a number that is not finite, each said in its own words, or that
comes without the geometry it was taken at, and modes that are not its own at the result's masses — by the
three conditions of § 6.6, each disagreement naming its mode; masses that are not one positive finite
number per atom, or that come without the geometry they belong to; the
geometry without its masses — `equilibrium.masses_amu` travels with the
structure, so an in-progress file not yet at its geometry states neither —
and modes without them; a mode that does not state one of its derived
values (each mode's mechanics among them, and the result its
`modes_thermal` — a block stating every key of a mode's thermal row and no
other, § 6.2), a probe that does not state its nodes, weights, average, shift
or marks, or whose node energies, matches and nodes are not one per node
(§ 6.11 § 4), and a
stored derived value (§ 6.6) that disagrees with its derivation beyond a
relative $10^{-6}$ (`derived.DERIVED_RTOL`) — far below any physical meaning,
so a hand edit, a wrong formula or a wrong unit is refused; far above what a
constant's last digits or another machine's rounding move, for a mode's mean
quanta in the cold moves by $x = hc\tilde\nu/k_BT$ times a constant's
relative change, $x$ up to 745 (the Boltzmann constant typed to ten digits
moves it 1.1·10⁻⁸), so a later correction of the constants changes new files
only, as a later list of temperatures does (§ 6.6) — each `modes_thermal` row
checked at the temperatures the file states, the list never rebuilt (§ 6.6),
and two numbers closer than the smallest normal double ($2.2\cdot10^{-308}$,
`derived.DERIVED_FLOOR`, an absolute tolerance) the same whatever their
ratio: below it a last bit is no longer a small part of the number, and
`exp` is not rounded alike on every machine — the job's node writes a stiff
mode's mean quanta in the cold, the server reads it; a free list not in ascending order, the order of every
mode's eigenvector rows; a `hessian_scope` that disagrees with the held set,
or an `n_atoms_in_hessian` that disagrees with its scope; a structure whose
atom count, held atoms or coordinates disagree with the file's own; a file
stating neither a structure nor `frozen_atom_idxs`; a key every writer
states from the run's first write missing — a route, a phase, a block, the
atom index map, a mode's display form or dipole change (§ 6.2, § 6.3);
free and frozen lists that do not partition
`range(n_atoms_total)`, since an index outside the structure would drop that
atom's displacement in the viewer — checked without building a range of the
claimed size, so a file claiming 10¹² atoms is refused rather than answered
with a `MemoryError`; a mode whose
eigenvector does not carry one row per free atom; an equilibrium energy
subgroup (`scf_energy_eh`, `mo_energies_eh`, `homo_idx`) with `null` in some
slots and numbers in others; an `equilibrium.polarizability_ang3` that is not
a 3×3 tensor of finite numbers; and a key it does not know, at the top level and in every block it reads
field by field — `equilibrium`, each mode and its probe, `partial_charges`,
`optical` — because a misspelled
`ir_intesity_km_mol` would otherwise be read as absent: a chart titled *not
computed* with every number present and thrown away. A derived value's
refusal names its place: the mode and the temperature
(`modes_thermal.thermal_spread_amu12_ang of mode 18 at 298.15 K is …, its
derivation …`), or the first element that differs (`mode 1:
motion_share[2] is …, its derivation …`). `/api/spectra/load` turns each refusal into a
typed error (missing → 404, wrong version → 422, malformed → 400) so the viewer
reacts without parsing a message.

### 6.8 Reading the file yourself

The result is **plain JSON** (UTF-8, `indent=2`, no `NaN`: a non-finite number
is refused before the file is written), so any language reads it, and it sits
where the run ran: `<attempt>/<label>.spectra.json` — `run-N/` under the
stage's folder. It stays one JSON file rather than a table because a mode is not one row:
its frequency sits with an `(n_free, 3)` displacement pattern and the
thermochemistry with its temperature curves, which a CSV would split across
files. *(A NetCDF is written beside it, the same result as structured data
for analysis and fast loading — § 6.10.5.)*
The units are in the key names (`_cm1`, `_ang`, `_eh`, `_km_mol`,
`_a4_amu`); § 6.2–6.4 say what each key is and where its number comes from.

```python
import json
d = json.load(open("siesta_PDT.spectra.json"))
for m in d["modes"]:                        # ascending; a negative wavenumber is imaginary
    print(m["index_1based"], m["frequency_cm1"], m["ir_intensity_km_mol"])   # None: not computed
L = d["modes"][0]["eigenvector_canonical"]  # one row per FREE atom, in the order of:
free = d["free_atom_idxs"]                  # atom indices, from 0, by the file's map:
atoms = d["atom_index_map"]                 # atoms_listed_by "user_index", each atom's engine index
xyz = d["structure"]["positions"]           # every atom, the geometry the modes are taken at
m = d["equilibrium"]["masses_amu"]          # every atom's mass, amu -- what L is weighted by
q_zp = d["modes"][0]["zero_point_amplitude_amu12_ang"]   # sqrt(hbar / 2 omega), None if imaginary
H = d["hessian_eh_per_bohr2"]               # the force constants, (n_free, 3, n_free, 3), Eh/bohr^2:
                                            #   numpy.array(H).reshape(3 * len(free), 3 * len(free))
```

With molbuilder importable, a script's one import is the post-processing
layer, `molbuilder.postprocess` ([`model/parse.md`](?doc=model/parse.md) § 3):
`read_spectra_data("<label>.spectra.nc")` the same result as data with its
atom index map, and `atom_index_map(path)` the map of either file — the
reader's answer, which adds what the run's deck states (F3) to what the file
states of itself (`SpectraResults.atom_index_map_stated`). molbuilder's own read,
`molbuilder.sidecars.spectra.parse_spectra_json(path)`, returns the typed
`SpectraResults`, through the gates of § 6.7.

**A SIESTA run's optical calls and its Raman** (§ 5.11 § 8, § 10): the
optical calls' data file `<label>.optical.nc` beside the result, every
frame's $\varepsilon_2$ on the light's energies, and an exported view
`<label>.raman.nc`, each a NetCDF-4 file any reader opens:

```python
from molbuilder.postprocess import raman_view, read_optical_data, read_raman_data
v = raman_view("siesta_PDT.spectra.json", laser_nm=633)   # the run's own width
for m in v.modes:
    print(m.index_1based, m.frequency_cm1, m.strength_laser_a4_amu, m.relative)
opt = read_optical_data("siesta_PDT.optical.nc")         # every frame, its eps2
r = read_raman_data("siesta_PDT.raman.nc")               # an export, as data

import xarray as xr                                       # no molbuilder needed
frames = xr.open_dataset("siesta_PDT.optical.nc", group="frames")
eps2 = frames.eps2.sel(frame=0).sum("spin")               # frame 0, both spins
```

### 6.9 What each file of a vibration holds

Where the data of a vibration calculation is, file by file — what a person
opens, and what a program reads. Every name molbuilder composes comes from
the run-file catalogue (`runfiles.WRITTEN`), which Task setup's *what this
calculation writes* card lists; SIESTA's own `.FC` / `.FCC` are named by
SIESTA from the label (§ 5.4).

| file | where | holds | written by |
|---|---|---|---|
| `<label>.spectra.json` | the run's root on SIESTA (§ 5.11 § 2); the run on PySCF | **the result**: every mode's frequency and both eigenvector forms, the strengths the engine computes (`null` where not computed), the removed motions, the thermochemistry, the stationarity verdict, the steps of every finite difference (§ 6.2–6.4); read it as § 6.8 says | the run itself (§ 5.5) |
| `<label>.spectra.nc` | beside the `.spectra.json`, written with it at every write | **the same result as structured data** (§ 6.10.5): NetCDF-4 groups `/structure`, `/equilibrium`, `/modes` (`/modes/thermal`, `/modes/electronic_structure`), `/thermo` (`/thermo/grid`), `/partial_charges` where the result states them, every variable stating its units, long name, definition and kind, the scalar blocks' numbers as variables of no dimension and their texts, counts and flags as attributes, the structure whole as JSON text beside its arrays, the JSON's sha256 | the run itself, through the one writer (`sidecars.spectra.write_spectra_payload`) |
| `<label>.optical.nc` | the run's root, a SIESTA run whose optical calls were planned | **the optical calls as data** (§ 5.11 § 8): every frame's $\varepsilon_2$ over the photon energies, its mode, side, $\delta Q$ and geometry, its state and the run that computed it, its SCF facts, and the settings the calls read; the result cites it by name and sha256 | the force constants' record step, every frame pending; each optical call's record step; the finish (`spectra.optical_data.write_optical_data`) |
| `<label>.fc-sweep.json` | the calculation root | a SIESTA displacement sweep's comparison: each stage and what it varied (with units), every mode's frequency per stage matched by shape, how far the force constants moved, the paths of every stage's own files, and the stages without a result with their state (§ 5.9) | `jobset summarize task` |
| `<label>.FC` · `<label>.FCC` | the `fc` call's folder, `run-<n>/fc/` | **the raw force constants**: one header (atoms, the displacement in Å), then one row of three numbers in eV/Å² per displaced atom, direction, side and atom (§ 5.4); `.FCC` the same with the held atoms' rows zeroed | SIESTA |
| `<label>_<NN>_<stage>.out` | each SIESTA call's folder — `relax/`, `fc/`, `optical/f<NNN>/` under `run-<n>/` | the engine's own account — every displacement's SCF and forces; FC step 0, in the `fc` call's, is the reference geometry and its forces (§ 5.5) | SIESTA's stdout |
| `<label>_<NN>_<stage>.pyscf.log` · `<label>_<NN>_<stage>.log` · `<label>_<NN>_<stage>_geom_optim.xyz` | the PySCF run | the engine's own account; PySCF's own log; geomeTRIC's trajectory | PySCF |
| `<label>_<NN>_<stage>.fdf` | the stage's phase folders, copied into each call's folder and into the run's `optical/`, from which each optical call's is copied (§ 5.11 § 2) | the deck, and in its record the `engine-offset` and `vibration` blocks and the ATOM-METADATA block's order record — the order the deck is written in and the way back to the user order — which the finish reads (§ 5.2, § 5.3; `model/overview.md` § 2.2a, I5) | `prep` |
| `<label>_<NN>_<stage>.runwrap.log` | each SIESTA call's folder; the run on PySCF | the session log: the wrapper's lines, the monitor's start, and the finish's (§ 5.5) | the wrapper |
| `<label>_<NN>_<stage>.points.json` · `notified.json` · `<label>_<NN>_<stage>.monitor.log` | a SIESTA run's root, `run-<n>/` | the run's index (every call, what it is and how it ended, the finish step's entry), its notifications, its monitor log (§ 5.11 § 2, § 7a) | launch, and the calls' report steps |

### 6.10 The result states its structure, in a JSON and a NetCDF *(decided with the user, 2026-10-14)*

> **Decided with the user on 2026-10-14.** The user's words: *"why
> not save the whole structure with labels all in that json rather than just
> having the fingerprint? the single json would then contain all the
> information … having one single json file storing everything removes the
> requirement of having a fingerprint of a structure that needs to be found
> somewhere that could be unreliable"*; *"this would also make the later
> planned step of generating a multi-frame structure data for series of
> transport calculation from a vibration result easy, because a single .json
> file would be enough for citation"*; and *"add both netcdf and json writing,
> make sure netcdf contains meta data and are structurally clean and
> organized with hierarchical structure"*.

**Why.** A fingerprint names a structure kept elsewhere, which may be
missing or may not match, and it states no cell, axis kinds, labels or
identity columns. So a periodic SIESTA result could not be opened as its
structure from the file alone, and the frame-set maker (§ 5.10 ③) would
have to read the labels (the transport partition among them) and the cell
from another file, trusting it to match. **A result that states its structure
whole needs no fingerprint, and the one file is the whole citation.**

#### 1. The structure, whole

`structure` is `Structure.to_dict(view=False)` of the **equilibrium structure** — the
one loss-free serialiser, read back by `Structure.from_dict`
([`model/structure.md`](?doc=model/structure.md) § 2.1):

| part | what it is |
|---|---|
| the coordinates | the geometry the Hessian is taken at (§ 4.2): on PySCF `COORDS_EQ_ANG` — the relaxed geometry when the deck relaxed, the input otherwise; on SIESTA the force-constant reference geometry, FC step 0 (§ 5.5) — **in the user order**, SIESTA's put back through its deck's order record (§ 5.2) |
| the labels | as the run was given them: the reserved `frozen_atoms` — **the atoms this calculation held**, the partial Hessian's fixed set ([`science/normal-modes.md`](?doc=science/normal-modes.md) § 1) — the transport partition, every other label |
| the box | the cell, the axis kinds, the stated engine offset and whose it is, the vacuum — the run's |
| the identity columns and channels | as the run was given them |
| `info` | as the run was given it, on both engines *(the user, 2026-11-18: "Keep them, as PySCF does")*: **the input's own run records stay behind** — its `relaxation` and `calculation` describe the run the input came out of, at the input's coordinates, not these — by the one filter both decks apply (`parse.dirs.run_info.info_without_run_records`) |

**What is not in it, and where it is.** The masses the analysis weighted by
stay the result's own, `equilibrium.masses_amu` (§ 6.2): they are the
analysis's input; the structure's `mass_amu` channel is a vibration's frame
set's maker's ([`model/structure.md`](?doc=model/structure.md) § 2.2f; the
motion toolkit copies them there, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
§ 5). The relaxation that made the
geometry is the result's `relaxation` block (§ 6.2) — on SIESTA it
carries the `relax` call's record **whole**, `relaxation.record`, from the
run's index (§ 5.11 § 3).

**How each writer builds it — from what its deck already carries, once:**

- **PySCF**: the deck holds the run's structure as its sidecar payload,
  `_MB_SIDECAR` (`engines/pyscf.md` § 3); the structure is the Hessian's
  elements and coordinates with that payload applied by
  `molstruct.apply_to_structure` — the envelope's door, which takes the
  payload whole. `molstruct.py` imports the structure two ways, so it loads
  in the bundle.
- **SIESTA**: the deck already states the labels, channels and customized
  rows (its ATOM-METADATA block) and the box (its ENGINE-OFFSET block), in the
  deck's held-first order; the finish builds the structure from them and the
  reference geometry, puts it back in the user order through the recorded
  permutation (§ 5.2), and takes from the `vibration` block **only what no
  block carries** — the title, the identity columns and the notes (none from
  a deck an earlier molbuilder wrote, format v5). Nothing is stated
  twice in the deck: the ATOM-METADATA block states every metadata field but
  the box, which belongs to the ENGINE-OFFSET block
  (`script_emit.emit_atom_metadata`). **Checked**: the
  atoms outside `FC.First … FC.Last`, mapped back, are the structure's
  `frozen_atoms` — a deck whose two statements of the held set disagree is
  refused by the finish.
- `mb_vibration.pyz` carries `structure.py`, `persist.py`, `ncdata.py` and
  `spectra/datafile.py` with the result's keys it checks its tables against
  (`spectra/result_keys.py`) (the finish applies the deck's labels through
  `Structure.apply_atom_metadata` and needs no sidecar codec).
  `mb_pyscf.pyz` carries `persist.py`, `ncdata.py`, `spectra/datafile.py`
  with the result's keys it checks its tables against
  (`spectra/result_keys.py`) and
  `runfiles.py`, beside the structure and the sidecar codec.

#### 2. One home for each fact

| schema 8 | schema 9 |
|---|---|
| `structure_hash` | the structure itself, stated in place of the hash of one kept elsewhere |
| `equilibrium.elements` · `equilibrium.positions_ang` | the structure's elements and coordinates |
| `frozen_atom_idxs` | the structure's `frozen_atoms` label, once the structure is stated; **its own key until then** — a file written before any geometry exists (below) states its held atoms as this list. The held set is stated, never derived from the count |
| `n_atoms_total` · `free_atom_idxs` · `n_atoms_in_hessian` · `hessian_scope` | **stated and checked** (§ 6.6): the structure's atom count; the complement of its held label in ascending order — the order of every mode's eigenvector rows; the count of free atoms on the reduced route; `free` when atoms are held. A file whose stated value disagrees with its structure is refused (§ 6.7) |
| `equilibrium.masses_amu` | **kept**, beside the structure (§ 1) |

**In-progress files.** A PySCF result is written before any geometry exists
(§ 4.9); `structure` appears with the first write that knows the geometry
the Hessian is taken at, and the checked values are checked from then on,
as `equilibrium.masses_amu` travels with the geometry (§ 6.7).
Until then the file carries `frozen_atom_idxs`, and a file stating neither is
refused.

#### 3. The sweep compares the structures

§ 5.9's *one geometry* is a comparison of what each stage states: the
same elements in the same order, and every atom within **10⁻⁶ Å** of the
reference stage's; otherwise the sweep is refused, naming the largest move.
A SIESTA sweep's later stage takes the first stage's `relax`
call over (§ 5.11 § 6), so its stages agree exactly and the tolerance only
absorbs the float formatting of the two files; two relaxations — a later
stage launched `--cold`, or one that took the relaxation before the first
stage relaxed again — are refused here, naming the launch that takes the
reference stage's (`--from`) — or, where one stage relaxed and the other
was stated relaxed, `already_relaxed` stated alike on every stage. (The
sweep is SIESTA's alone: PySCF's second derivatives are analytic, § 5.9.)

#### 4. A frame set cites one file

§ 5.10 ③'s maker reads the result alone — the base structure with its
labels and box, the masses, the modes. The set's `vibration_result_sha256`
row, the sha256 of the result's JSON bytes, says which file it was made from; like
every row of a frame set it is the maker's, carried and shown, and no
calculation compares it ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
§ 5.1; [`model/structure.md`](?doc=model/structure.md) § 2.2f; the user,
2026-10-18).

#### 5. The data file — `<label>.spectra.nc`

**The same result, as structured data**: NetCDF-4 — one of the data-file
framework's files ([`model/datafiles.md`](?doc=model/datafiles.md): each
variable stating itself, the one writer, the one door; its groups and
variables, with what each is: [`model/datafiles.md`](?doc=model/datafiles.md) § 9.2) — written by the result's one writer
(`write_spectra_payload`) at every write, from the payload the JSON is written
from — one source, two files, both through `persist`'s one atomic writer (a
temporary beside each, then a rename): no writer of its own writes the
result file. The `.nc` states the sha256
of the JSON bytes written with it, which ties each to its pair at every
phase's rewrite. The JSON stays the result a person reads and the Results tab
loads (§ 6.8); molbuilder itself reads the `.nc` in its round-trip test and
for its atom index map (`model/overview.md` § 2.2b), as a person's script
does.
The NetCDF is for analysis and for loading a large result fast —
`xarray.load_dataset(path, group="modes")`: read whole and the file closed,
so a molbuilder read of the same file in the same kernel is never refused
(one handle at a time, [`model/datafiles.md`](?doc=model/datafiles.md) § 4).

Every axis is a coordinate of its own name, each a row of
[`model/datafiles.md`](?doc=model/datafiles.md) § 2a, so a reader selects by
value — `.sel(mode=7)`, `.sel(temperature_k=298.15)`.

Every group, variable and attribute it holds, with what it is: [`model/datafiles.md`](?doc=model/datafiles.md)
§ 9.2.

Every group states its title, and every number its unit
([`model/datafiles.md`](?doc=model/datafiles.md) § 2b–2c): the canonical
eigenvector in `amu^-1/2`, the dipole change in `D/(angstrom amu^1/2)`.

The reader reads `molbuilder/spectra-data@14`, the schema this molbuilder
writes, and `@13`, `@12` and `@11` where it translates them, as the JSON's 17,
16 and 15 (`spectra.datafile.READABLE_DATA_SCHEMAS`, § 6.1): an `@13` file
holds no polarizability at the equilibrium (`/equilibrium`'s
`polarizability_ang3`, from `@14`) and reads as `@14` with none, its result
schema 17 then read as 18; an `@12` file holds no force constants either and
reads as `@13` with none, its result schema 16 read as 17; an `@11` file
whose `/modes/electronic_structure` holds no probed mode reads the same, its
result schema 15; one holding a probed mode is refused by name, as its JSON
is. A file of any other schema is refused by its version, naming it and the
way on — *… schema mismatch: it says 'molbuilder/spectra-data@10', this
molbuilder reads molbuilder/spectra-data@14, molbuilder/spectra-data@13,
molbuilder/spectra-data@12, molbuilder/spectra-data@11 -- run the vibration
again*.

**The atoms are listed by user index, and the file says so**
*([`model/overview.md`](?doc=model/overview.md) § 2.2b)*: `/structure`
carries the atom index map — each atom's user and engine index, the engine's
the stages' deck order (held atoms first for SIESTA's, the user order for
PySCF's, which sorts nothing) — made by the finish from the deck's order
record and handed to the one writer with the atoms; `free_atom` counts
by user index, marked so. The JSON states the same map,
`atom_index_map`, at its top.

**The structure has one serialiser**: `/structure` holds the arrays an
analysis reaches for and `Structure.to_dict(view=False)` whole — the
structure's own fields, a view's mark left out ([`model/overview.md`](?doc=model/overview.md) § 2.2b, F4) — as JSON text — never
a second encoding of the labels, channels or `info` by hand
([`model/structure.md`](?doc=model/structure.md) § 2.1: *outside this class
nobody assembles or picks apart a structure dict*), so a field the structure
gains later reaches the `.nc` with no edit here. **What was not computed
says so once**, as in the JSON: a fill value where the JSON has `null`, and
the phase and route attributes that already state what ran (§ 6.5) — no
second flag beside them. **Every variable states itself** — `units`,
`long_name`, `definition` and its kind (given, raw, derived) — through the
variable record, the writing loop, the copy of a record's values onto the
grid at each variable's record key and the list of the attributes that hold
a record, which the transport data file uses too (`ncdata.Var`,
`ncdata.write_group`, `ncdata.copy_stated`, `ncdata.json_attrs` — the
module both data files and both job bundles share); each file keeps its own
table of variables and its own list (`spectra/datafile.py`,
`RECORD_ATTRS`).  A key of the result, its `relaxation`, its
`thermo`, its `equilibrium`, a mode, a mode's probe or its `modes_thermal`
that the file's tables do not know is refused by name — a fact the writer thinks it saved and the
file would drop. **The result's keys are one table** (`spectra/result_keys.py`):
the reader refuses a key outside it, and the data file, as it loads, checks that
its tables state every key a writer states — every key the reader takes —
so a key that starts being written has a row in the data file or nothing
that writes the result loads.
**Encoding**, so the round trip is exact: `null` is the fill value (a
number's NaN, a text's empty string, an integer's stated fill); a boolean is
an `int8` with `flag_values 0 1`; an empty list is a dimension of length 0; a
nested dict is JSON text. **Read back, the NetCDF gives the payload the JSON
holds**, and that round trip is the file's test.

#### 6. Where it is written, and what that needs

Both files are written **by the job**, beside each other in the attempt: a
run is not written into after it ends ([`execution/project-layout.md`](?doc=execution/project-layout.md)
§ 1.5), so nothing on this machine adds the NetCDF later. The writer imports
`netCDF4` in every job environment that writes a result, and each lists it in
its recipe — `molbuilder-pySCF`, `molbuilder-siesta` and
`molbuilder-siesta-gpu` (`envs/recipes.py`; approved by the user,
2026-10-14). The PySCF env's self-test imports it (`import numpy, pyscf,
geometric, netCDF4`), and the SIESTA envs' self-tests import numpy and netCDF4
before `siesta --version` (approved by the user, 2026-10-26), so an env that
lacks them fails when it is installed or checked. **A job is stopped early,
never after the expensive part**: the PySCF deck writes its first result
before any heavy work (§ 4.9), and the SIESTA job's `loads` check
(`runwrap._finish_check_block`, § 5.5) imports the finish with numpy and
`netCDF4` before the force-constant run starts — that check is what stops a
SIESTA job whose env lacks them.
The bundle rule — `configuration.md` § 2.3, I23 and the PySCF bundle's rule in
`runwrap.py` — holds `netCDF4` beside numpy, imported at load by `ncdata`,
the data-file framework the result is written through.

**Registered** where every file molbuilder writes is: `runfiles.WRITTEN`'s
`.spectra.nc` row, § 6.9's table and `execution/job-contracts.md` § 6.1.

### 6.11 The vibration record — every per-mode quantity in the file, from one module *(designed 2026-11-22, the user's decisions in § 9; built in parts, [`plans/plan.md`](?doc=plans/plan.md) § 2)*

*The user, 2026-11-21: "why not make sure these calculation results are part
of the netcdf results?"; "you can use a module either called vibration or
something to unify these vibration related calculation"; of the probe's
fixed 0.02–0.20 Å window (`r2-4` P2): "why should we have an arbitrary
amplitude range?". 2026-11-22: "offer the theory and api for recalculation of
zero-point amplitude and different distribution/probability distribution
function for mode at different excitation state"; "those theory /
calculation api should be scientifically validated in tests"; "the
displacement of atoms from a given mode's displacement should be able to be
calculated with clear theory/document".* The theory is
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b; built with the data files' writers
([`plans/plan.md`](?doc=plans/plan.md) § 1, § 2), after the user's yes.

#### 1. What the file holds, and what is a view

The result states, per mode, what the engine gave and what § 6.6 derives
from it: the frequency, both eigenvector forms, the strengths, the dipole
change, the activity classes, the zero-point amplitude $Q_{\mathrm{zp}}$ and
displacement, and from v15 each free atom's share of the motion, the largest
zero-point move, the reduced mass and force constant, and each mode's spread
and mean quanta at the modes' own temperatures (§ 3) — and, on PySCF, the
probe's node record (§ 4): the orbital and SCF energies at the nodes of each
probed mode's thermal state, the nodes and weights, the levels' average over
the state and its shift. From v17 it states the force constants the modes
were diagonalised from (`hessian_eh_per_bohr2`, § 6.2), so the modes are
checked against them on read (§ 6.6), and the modes at other masses — an
isotope — are a view (§ 6).
**Each per-mode quantity, where it is derived, and whether the file stores
it**:

| quantity | where it is derived | stored |
|---|---|---|
| the modes at other masses — every frequency and canonical eigenvector, and every quantity below derived from them | `Vibration.with_masses`, the one harmonic path (§ 4.5) on the result's force constants at the masses a person gives (§ 6) | no — a view; the force constants it is diagonalised from, from v17 (§ 3) |
| each free atom's share of a mode's motion, $m_A\lvert L_A\rvert^2/\sum_B m_B\lvert L_B\rvert^2$, and its sums by element, label or region | `vibration.motion_shares_of`, written by both engines; the element shares summed at load | per atom from v15 (§ 3) |
| the largest single-atom zero-point move, $\max_A\lvert u_{\mathrm{zp},A}\rvert$ | `vibration.largest_zero_point_move_ang`, written by both engines; the spectra page reads it (`onWriteFrameSet`) | from v15 (§ 3) |
| a mode's spread $\sigma(T) = Q_{\mathrm{zp}}\sqrt{\coth(\hbar\omega/2k_BT)}$ and mean quanta $n(T)$ | `vibration.thermal_row`, written by both engines; `vibration`, at load for the temperature the tab asks | at the modes' own temperatures from v15 (§ 3); at another, no — a view |
| a frame set's outermost move for a rule, in any state | `vibration.ModeDistribution.outermost_move` (its one rule), asked by the motion toolkit (`vibration_frames.outermost_move_of`) and the load door's readout for a state (`vibration_frames.readout`) | in the frame set's own record only |
| the distribution of a mode's coordinate in any state — a chain of steps or a distribution bound to the mode | `vibration.Mode.bind` on the generic tools ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2), asked through `postprocess.vibration` (§ 6) | no — a view |
| each atom's move for a mode coordinate the person gives | `vibration.Mode.displacement`, and the coordinate back (`coordinate`), through `postprocess.vibration` (§ 6) | no — a view |
| the probe's nodes and weights, the levels' average over the state and its shift | `vibration.probe_rule`, `vibration.probe_average`, written by the PySCF deck through `spectra.derived` | **yes**, PySCF, the probed modes (§ 4), checked on read |
| the probe's marks — `degenerate`, `reordered`, `noise` — a decision, its rule part of the file's definition | `vibration.probe_marks`, written by the PySCF deck through `spectra.derived` | **yes**, checked on read |
| the probe's slope $\partial\varepsilon/\partial Q$, the coupling $g_\nu$, the Huang–Rhys factor, the even part's share, the harmonicity, the noise ratio, the gap and its shift, the largest move at the outer nodes, each bond's straight-line stretch at the outer nodes; the average and shift as a level's, blank beside a mark that says they are not | `vibration.Probe` (`m.probe`, § 6), served by the load door (`modes[].probe`) | no — views |
| the bonds a mode can move (the vibration's bond rule, `chemistry.bonds_of`), each bond's change per unit $Q$, its r.m.s. stretch at a temperature and its zero-point width $\sqrt{\sum_k b_k^2Q_{\mathrm{zp},k}^2}$; at a frame or a node, each bond's change split into its first-order part $\sum_k b_kq_k$ and its straight-line stretch, and the sentence where a straight-line stretch exceeds its bond's width (§ 5.10 ①) | `vibration` — `Vibration.bonds`, `bond_zero_point_widths_ang`, `bond_stretches_of` (the one per-bond rule) and `bond_rates` (its first-order part), `BondStretches`; asked by a mode's own set, a snapshot set, the probe, the motion toolkit's readout and writer ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4.1) and the load door (`results.bonds`, `modes[].bond_stretches`) | no — views |

#### 2. One module, `vibration`, on one oscillator's

`molbuilder/vibration.py` owns **every per-mode quantity of a harmonic
mode** — the mechanics of one oscillator its definitions take, the
zero-point amplitude, the mean quanta and the spreads, defined once in
`molbuilder/oscillator.py`, which the record's writers and the load door
ask directly ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1)
— and the one door the writers, the
reader's check (§ 6.7), the load door, the motion toolkit
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)), the
probe and `postprocess` ask for the rest: the zero-point displacement,
each atom's share of the motion and its sums by any
grouping, the reduced mass and force constant, the mode geometry (`mode_over_atoms`,
`largest_move`, `q_for_largest_move`, `atom_moves`, `displaced` — over one
mode, and over several at once, `Vibration.displaced({...})` — `coordinate_of`),
a chain or a distribution of the generic tools bound to a mode — its
draws on the mode's own stream, its frames as geometries and the weights of
frames placed elsewhere (`Mode.bind`, `weights_of_frames`) — the molecule's
motion and its snapshots (`Motion`, `Snapshots`), the states of § 2b of the
science chapter made by the generic tools' chains, the probe's derivations (§ 4 below),
and what a straight line does to each bond — its first-order change, its
straight-line stretch and the bond's zero-point width (`bond_stretches_of`,
`bond_rates`, `BondStretches`, § 5.10 ①), over the bonds its caller hands
it: **which atoms are bonded is `chemistry`'s rule** (`chemistry.bonds_of`,
covalent radii × 1.2), found on the host where the result is read and given to the
`Vibration` as `bonds`, so no table of radii travels beside a job. The activity classes stay `spectra.activity`'s — a spectroscopic
decision, not a mechanical quantity. It travels in both bundles with numpy,
which both allow, its siblings imported two ways; the masses it weighs by
are the record's — or those `with_masses` gives (§ 6), its modes then
diagonalised again through the one harmonic path, `spectra.normal_modes`,
which travels beside it. Each quantity's names are
§ 5's, its definition and what it depends on in § 3 and § 6.3. The
page computes none of them: it draws what the record states, and asks the
load door for a temperature or a state the record does not hold.

**One rule for each**: the displaced geometry $R_0 + Q\,L$
(`vibration.displaced`, the PySCF probe's nodes included — VibrationView's
drawn frames stay its own, sealed); **one meaning of "the largest move"**, the
length of the atom's displacement vector (the display form keeps its
component scale for drawing alone); the thermal
occupation $n(T)$ (`oscillator.bose_einstein_mean_quanta`, which the thermochemistry's sums ask);
and $Q_{\mathrm{zp}}$, worked out from the frequency by the one function
(`oscillator.zero_point_amplitude_amu12_ang`), written beside it in the record
and checked on read (§ 6.6); **the imaginary flag**
(`vibration.is_imaginary`): a mode is imaginary where its wavenumber is
negative, $\tilde\nu < 0$ — the sign every route carries a frequency in,
$\omega = \operatorname{sign}(\lambda)\sqrt{\lvert\lambda\rvert}$ of the
mass-weighted Hessian's eigenvalue (`normal_modes.signed_omega`), so a
saddle's mode is a negative number and a zero frequency is not imaginary —
which the SIESTA finish (`spectra.vibrational_analysis`) and the PySCF deck
(`HAS_IMAG`) ask for each mode's `has_imag`, and a probe's views for a mode
set at another frequency, by the result's own (`Probe`, § 4); and **the
projection of a derivative onto a mode** (`vibration.projected_on_mode`),
$\partial X/\partial Q = \sum_k (\partial X/\partial R_k)\cdot L_k$ —
$\partial X/\partial R_k$ the quantity's derivative with respect to each
free atom's $x$, $y$, $z$, a number, a vector or a tensor per coordinate, and
$L_k$ that atom's row of the mode's canonical eigenvector, per amu^½
($\sum_k m_k\lvert L_k\rvert^2 = 1$), so the change is per amu^½·Å —
which the PySCF deck asks for the infrared ($d\mu/dQ$ from its `DMU_DR`) and
the Raman ($d\alpha/dQ$ from its `DALPHA_DR`, § 4.6), and the free atoms'
infrared view for its $\partial\mu/\partial Q$ and $\partial q/\partial Q$
from SIESTA's charges (`spectra.infrared`, § 5.10 ②). **SIESTA's Raman is
not this projection**: its $\partial\alpha/\partial Q$ is a central
difference of the polarizability along the mode itself,
$[\alpha(+\delta Q) - \alpha(-\delta Q)]/2\delta Q$, from the optical calls
at $\pm\delta Q$ (§ 5.11 § 10) — no derivative with respect to an atom is
taken — and stays `spectra.raman`'s.

**What it holds today**: the mechanics, one mode's geometry and several
modes' at once (`Vibration.displaced`), each atom's share of the motion, the
reduced mass and force constant, a mode's row of spreads, any state bound
to a mode (`Mode.bind`) with its draws, its own frames and the weights of
frames placed elsewhere (`weights_at`), the molecule's motion and its
snapshots, and the one view a person computes with, `Vibration` and its
`Mode`s; the thermochemistry's sums take the occupation from
`oscillator`, and `spectra/derived.py` states the derived values a result carries — from v15
the record of § 3 — their mechanics the module's (§ 6.6) — and the probe's
rule, its record's derived values and its views (§ 4). A frame set's re-average asks the
module's `weights_of_frames` through the motion toolkit's `weights_for_set`
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 7). The outermost move's rule is the
module's (`ModeDistribution.outermost_move`: $\lvert q_{\mathrm{out}}\rvert \max_A \lvert L_A\rvert$, the outermost node of
the mode's state's own rule times the largest atom's row of the mode), the motion toolkit and the load door asking it. What a
state means for a mode before its set is written — a frame set's numbers, not a mode's mechanics — is the motion
toolkit's (`vibration_frames.readout`, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6).

#### 3. The per-mode record

| quantity | unit | definition | depends on | stored |
|---|---|---|---|---|
| **the force constants**, `hessian_eh_per_bohr2` *(the user, 2026-11-22, § 9 item 3)* | Eh/bohr² | § 6.2: the free–free block of the Hessian each route handed the one harmonic path (§ 4.5) | — | **yes**, from v17, (free atom, axis, free atom, axis) |
| frequency, `has_imag`, both eigenvectors, strengths, $d\mu/dQ$ | as § 6.3 | the engine's, § 6.4; the frequency and canonical eigenvector the force constants' at the result's masses | the masses | yes; from v17 the modes checked against the force constants on read (§ 6.6) |
| activity classes | — | § 6.6 | — | yes (as today) |
| $Q_{\mathrm{zp}}$, $u_{\mathrm{zp}}$ | amu^½·Å, Å | § 6.3; science § 2b.1 | — | yes (as today) |
| **each free atom's share of the motion**, `motion_share` *(the user, 2026-11-23: per atom)* | 1 | § 6.3; per atom, so the shares by element, by species label and by region are its sums, on request (§ 6), each atom's element its species label's name (`Structure.chemical_symbols`), which prep has made an element | — | **yes**, (mode, free_atom), derived and checked on read |
| **largest zero-point move**, `largest_zero_point_move_ang` | Å | § 6.3: the length of the atom's move that is longest; for an imaginary mode `null` in the JSON (whose writer refuses a number that is not finite) and NaN in the data file, as $Q_{\mathrm{zp}}$ is | — | **yes**, derived and checked |
| **reduced mass** `reduced_mass_amu` and **force constant** `force_constant_mdyn_per_ang` *(the user, 2026-11-23: "Yes, Gaussian's convention")* | amu, mdyn/Å | § 6.3, Gaussian's convention [Ochterski1999] — what Gaussian prints beside every frequency, chosen so a person compares with it directly: $k = \mu\,\omega^2$ is $5.8918\times10^{-7}$ mdyn/Å per amu·cm⁻²; for H₂'s stretch $\mu$ = 1.008 amu, the atom's own mass, by this convention, and $k$ twice the bond's spring constant; an imaginary mode's $k$ positive, $\mu\lvert\omega\rvert^2$, as Gaussian prints it (a transition state's Gaussian 16 log among GoodVibes' examples: +0.3210 mdyn/Å at −426.41 cm⁻¹, $\mu$ 2.9965 amu), `has_imag` saying the mode is imaginary; `null` for a mode with no motion | — | **yes**, derived and checked |
| **spread** `thermal_spread_amu12_ang` and **mean quanta** `mean_quanta` | amu^½·Å, 1 | science § 2, § 2a; an imaginary mode's `null` in the JSON and NaN in the data file, a state it has not (`oscillator.bose_einstein_mean_quanta` refuses a frequency that is not positive) | **the modes' temperatures** *(the user, 2026-11-23: "Add 0 K and low ones")* — today's list, `normal_modes.mode_temperatures`: 0, 4, 10, 20, 30 and 40 K below the thermochemistry grid's 50–1500 K (§ 4.7), and the record's temperature where it is not among them — ascending, each once; a file keeps its own list (§ 6.6) | **yes**, (mode, temperature) |
| a state's distribution, its moments and frames; each atom's move at a coordinate; the spread at another temperature | — | science § 2b; as today | the person's choice | **no** — a view asked with its inputs, derived by the same module; a frame set's outermost move is the motion toolkit's view ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1) |
| the free atoms' infrared at a direction; the Raman at a laser | — | § 5.11 | the person's choice | **no** — views asked with their inputs, `spectra.infrared`'s and `spectra.raman`'s |
| every row above at other masses — the modes, $Q_{\mathrm{zp}}$, $u_{\mathrm{zp}}$, the shares, the largest move, the reduced mass and force constant, the spreads and quanta | as above | the one harmonic path on the force constants at the masses given, each row then by its own definition (§ 6) | the masses a person gives | **no** — a view, `v.with_masses`; the probe's record stays the run's modes' (§ 6) |
| the probe's node energies, nodes, weights, average and shift, each orbital's match and mark (§ 4) | — | § 4 | the probe's state | **yes**, PySCF, the probed modes; its slope, $g_\nu$, $S$ and checks a view, the average and shift blank there beside `degenerate` or `reordered` |

A derived value is written beside what it comes from and checked on read,
as § 6.6 rules.

#### 4. The probe, at the frame rule's nodes *(D7, D8 — the user's, 2026-09-28; settles `r2-4` P2; built 2.89.0)*

**The frame rule's nodes are the one amplitude rule both engines share** (§ 5.10, D7 and
D8): the Gauss–Hermite nodes of the mode's thermal state at the temperature
the person states, `probe_temperature_K` — three by default, $\tfrac23$ at $0$
and $\tfrac16$ each at $\pm\sqrt3\,\sigma(T)$, five or seven on request,
`probe_nodes` (the counts the frame-set doors offer too, one home:
`vibration.OFFERED_NODES`). The rule is `vibration.probe_rule(frequency_cm1,
state, nodes)`: the state (`oscillator_state.thermal(temperature_k=T)`)
placed on the oscillator of the mode's frequency, its distribution of $Q$ in
amu^½·Å, its Gauss rule made exactly symmetric and put in the set's order —
$(0, +q_1, -q_1, +q_2, -q_2, \dots)$, node 0 the equilibrium — as a mode's
own frame set's (`ModeDistribution.frames`). Each mode is pushed by its own
spread, a soft mode further than a stiff one, so no length in Å is right or
wrong for every mode, and no window of lengths stands over it. A state
other than thermal (science § 2b) places the nodes by its own Gauss rule
(§ 9 item 2; [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4).

**An imaginary mode the selection includes** — `all` with no lower bound,
a negative minimum, or an explicit list (`spectra/selection.py`) — is probed
at the width $|\omega|$ gives, its state placed on the oscillator of
$|\tilde\nu|$, and the run's output says so: nothing the person asked is
dropped. Its slope is stated, and its coupling, Huang–Rhys factor and
harmonicity are `null` — an unstable mode has no harmonic width or energy.
**The largest atom move at the outer nodes is stated** with the probe — the
outermost-move rule, $|q_{\mathrm{out}}|\max_A\lvert L_A\rvert$, as a frame
set's — the number a person reads against that atom's bond length
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2, § 5). **The probe is for modes stiff against $k_BT$**: there each node
is a small, nearly straight move. A soft mode's nodes reach far, and along a
straight line where the motion turns — methanol's methyl torsion
(338 cm⁻¹, the carried run) at 300 K, three nodes, moves the hydroxyl H
0.40 Å at its outer nodes and lengthens O–H from 0.965 to 1.058 Å, all of it
from the straight path; its C–O stretch (1108 cm⁻¹) moves an atom 0.057 Å.
**So each bond's change at the nodes is stated with the probe, split**
(§ 5.10 ①; science [`vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.6): its first-order part $b\,q$, the mode's own motion of that bond,
and its straight-line stretch — the actual change less $b\,q$, second
order, about $d^2/2r$ for a move $d$ across a bond of length $r$ — read
against that bond's own zero-point width (`p.bond_stretches`, the motion
toolkit's check, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
§ 4.1). The probe's `said` states the largest straight-line stretch against
its bond's width in one line, and where it exceeds that width the line says
the nodes leave the harmonic picture there: on the torsion, O–H stretched
0.093 Å against its width 0.068 Å, said; on the C–O stretch every
straight-line stretch ≈ 0, its change all first order (±0.072 Å on C–O),
nothing beyond. The load door serves each bond's straight-line stretch at
the outer nodes (`outer_straight_line_stretch_ang`, one per bond of
`results.bonds`). On a soft mode the harmonicity below reads the
energy the straight-line nodes cost against the harmonic one, which a
stretched bond raises above 1: said with the numbers, never refused.

**An SCF that fails at a node — not converged, or stopped with an error — is
recorded as failed and said**, and the other nodes and modes go on (§ 4.8): its orbital energies, its SCF
energy and its orbital matches are `null` — the record's shape of a failed
node — and every number across the nodes, the average and the shift among
them, is `null` beside it, each view saying which node failed.

From the SCFs at the nodes — orbital energies $\varepsilon_j$ per orbital of
the window, SCF energies $E_j$, at the nodes $Q_j$ with weights $w_j$ — follow
these numbers, each **an estimate from those points, named so**; the record
holds the average and its shift, and the rest are views (below):

| number | definition (three nodes: $Q_\pm = \pm\sqrt3\,\sigma$) | unit | meaning |
|---|---|---|---|
| the level's average over the state | $\langle\varepsilon\rangle = \sum_j w_j\,\varepsilon_j$ | Eh | exact for a response polynomial to degree $2m-1$ ($m$ nodes): degree 5 for three |
| its shift | $\langle\varepsilon\rangle - \varepsilon_0$ | Eh | one mode's adiabatic, frozen-mode contribution to the level's renormalisation at that state — Fan and Debye–Waller together, in Kohn–Sham eigenvalues; not the non-adiabatic, the polaron ($\pm g^2/\hbar\omega$, its sign by the level's occupation) or the anharmonic terms. At 0 K, the mode's zero-point shift |
| the slope $\partial\varepsilon/\partial Q$ | $\sum_j w_j\varepsilon_jQ_j\big/\sum_j w_jQ_j^2$ — for three nodes $(\varepsilon_+ - \varepsilon_-)/(2Q_+)$ | Eh/(amu^½·Å) | the state's own regression of the level on $Q$; its error is $\varepsilon'''\langle Q^4\rangle/6\langle Q^2\rangle$, $\varepsilon'''Q_+^2/6$ for three nodes |
| the coupling $g_\nu$ | slope $\times\,Q_{\mathrm{zp}}$ | Eh | Frederiksen's and Galperin's $M$ for a coupling written $g\,(b+b^\dagger)$ |
| the Huang–Rhys factor $S$ | $(g_\nu/\hbar\omega)^2$ | 1 | no ½ for that convention (Mahan writes $g$ for this $S$); the linear, eigenvalue estimate — not a $\Delta$SCF displacement |
| the even part's share | $\lvert\varepsilon_+ + \varepsilon_- - 2\varepsilon_0\rvert/\lvert\varepsilon_+ - \varepsilon_-\rvert$ at the outermost pair; `null` where the two sides differ by no more than the SCF's noise (the `noise` mark) | 1 | how much of the level's change over the push is even in $Q$, read at the outermost pair, so it grows with the node count — at thermal nodes it can be the larger part (water's symmetric stretch at 300 K, three nodes, a real B3LYP run: 2.43 for its LUMO+5, against 0.16 for its HOMO), which the average and the shift carry; a cubic part shows only in the slope (its leading error); five nodes show it as the inner pair's slope against the outer pair's, and the three- and five-node averages differ only by even terms of degree 6 and above |
| the mode's harmonicity | $\bigl(\sum_j w_j E_j - E_0\bigr)/(\tfrac12\omega^2\sigma^2)$, $\sigma^2 = \sum_j w_jQ_j^2$ | 1 | the energy the motion costs against the harmonic $\tfrac12\omega^2\langle Q^2\rangle$: 1 for a harmonic mode, where the probe's SCF is the Hessian's own model; blind to a cubic term, it reads $1 + \kappa_4\sigma^2/4\omega^2$ for a quartic one (not on the reduced route, which rebuilt its mean field without density fitting, § 4.4) |
| the noise ratio | $\lvert\varepsilon_+ - \varepsilon_-\rvert$ at the outermost pair over the SCF's orbital-gradient tolerance, `scf_conv_tol_grad` — PySCF's $\sqrt{\texttt{scf\_conv\_tol}}$ where none is set | 1 | an orbital energy's error is first order in that gradient (the energy's is second order); the grid's noise is not in it. The record states both tolerances, so the check is made again on read |

**The marks — what the numbers do not claim.** The orbitals at each node are
the window around that geometry's own HOMO, ordered by energy, so a
degenerate level a mode splits, two levels crossing inside the push, or a
level whose two sides do not differ beyond the SCF's noise give a slope, a
share or a shift that is not the level's. Two scenarios measured on the
record's own rule: water's bend at 300 K, whose LUMO+2 and LUMO+3 cross
between its nodes, reads a shift of −162 meV by energy order where
following each of the two orbitals gives +50 and −188 meV; a degenerate pair
the bend splits as $\mp g\lvert Q\rvert$ ($g$ = 0.02 Eh per amu½·Å) reads
±31.9 meV at three nodes where the upper level's true average shift is
$g\langle\lvert Q\rvert\rangle$ = 44.1 meV.
Each orbital of the window carries **one mark or none**
(`vibration.probe_marks`), the first that holds:

1. `degenerate` — at the equilibrium it lies within the SCF's noise
   (`scf_conv_tol_grad`) of a neighbour in the window;
2. `reordered` — at some node it overlaps most an equilibrium orbital other
   than itself (`orbital_match`: each window orbital's equilibrium partner,
   by the largest $\lvert C_0^{\mathsf T}S(R_0,R_j)\,C_j\rvert$ over every
   equilibrium orbital, its place in the window, `null` outside it);
3. `noise` — its outer two sides differ by no more than the SCF's noise.

Beside `degenerate` or `reordered`, its slope, coupling, Huang–Rhys factor,
even share, average and shift are blank in the views — and the gap's shift
beside a HOMO or LUMO so marked — its energies at the nodes, and the
average and shift the weights give, kept in the record *(the user,
2026-11-27: "Blank in views, keep record")*; beside `noise`,
its even share is `null` and its slope stated — a slope that is zero by
symmetry, a mode that is not totally symmetric against a level that is not
degenerate, is **expected, not noise**, and a symmetric system's
antisymmetric modes give the record's noise floor (§ 5.10): water's
antisymmetric stretch at its 300 K nodes moves its HOMO and LUMO by
2.4·10⁻⁸ and 4.6·10⁻⁸ Eh between its two sides, against a noise of
3.2·10⁻⁵ Eh, where the raw share would read 5.2·10⁴ and 3.0·10⁵ (a real
B3LYP/def2-SVP run; its bend, stiff against $k_BT$, reads a harmonicity of
0.997). **The marks are a decision, so their rule is
part of the file's definition**, as the activity class's is (§ 6.6). The
noise ratio, the share and the harmonicity are information, never a
refusal or a fixed range.

**What the record holds** (§ 9 item 5, decided): what the weights alone
give — the state, the nodes and their weights, the energies at the nodes,
each orbital's match, $\langle\varepsilon\rangle$ and its shift, the marks and
the two tolerances. The nodes and the weights (from the frequency, the state
and the node count), the average, the shift and the marks are derived —
written beside what they come from by the one derivation
(`spectra.derived`, which asks `vibration`) and checked on read (§ 6.6). The
slope, $g_\nu$, $S$, the even part's share, the harmonicity, the noise ratio,
the gap and its shift and the largest move are derived *across* the nodes,
so they are `postprocess.vibration`'s views, `m.probe` (§ 6), computed on
request with the marks above — the user's ruling of 2026-10-10 for every
record: *"a number shaped like one would mislead"* (science § 8). D8's
*"$g_\nu$ is written"* (2026-09-28) is read so: the page shows $g_\nu$, as the
load door derives it.

**Another temperature, after the run** (§ 9 item 6): `m.probe.at(temperature_k=T)`
re-weights the same node energies for the thermal state at $T$ by the
toolkit's one rule for frames placed elsewhere (`vibration.weights_of_frames`,
science § 5.4) — the average, the shift, the slope and the harmonicity at the
new weights — and says the share of that state's motion beyond the outer
nodes, and, for three nodes, that they are blind to the state's shape; no
temperature given, the record's own weights.

#### 5. The data files and the reader

The JSON's keys are § 6.2 and § 6.3's (from v15). The data file
([`model/datafiles.md`](?doc=model/datafiles.md) § 9.2, from `@11`) holds
the per-mode values in `/modes` on the axes it has — `motion_share` over
(`mode`, `free_atom`), no new axis — and the block in a child group
`/modes/thermal` over its own `temperature_k` axis, holding
`thermal_spread_amu12_ang` and `mean_quanta` over (`mode`, `temperature_k`)
and repeating the `mode` coordinate on its parent's dimension — a group
states its own axes ([`model/datafiles.md`](?doc=model/datafiles.md) § 3);
`force_constant_mdyn_per_ang`'s unit, `mdyn/angstrom`, a row of § 2c there.
**The force constants** (from `@13`) are `/modes`' `hessian_eh_per_bohr2`
over (`free_atom`, `xyz`, `force_free_atom`, `force_xyz`): its rows the
coordinate moved, on the axes the eigenvectors run over, its columns two
axes of their own — the free atom the force acts on and the force's
component, $H_{a\alpha,b\beta} = -\partial F_{b\beta}/\partial R_{a\alpha}$ —
because over one axis twice xarray warns that it does not support it, and a
selection takes both at once — `.sel(free_atom=3)` gives the diagonal entry,
not atom 3's row (measured with xarray 2026.7.0)
([`model/datafiles.md`](?doc=model/datafiles.md) § 2a); its unit
`Eh/bohr^2`, a row of § 2c there.
A group of its own, so the probe's group, `/modes/electronic_structure`,
inherits no temperature axis, and no axis named `element` shadows
`/structure`'s per-atom element ([`model/datafiles.md`](?doc=model/datafiles.md)
§ 2a, rule 1). Each states its unit, meaning, definition and kind through the
file's one variable table (`spectra/datafile.py`); one name per quantity, the
JSON key, the `.nc` variable and the `postprocess.vibration` field alike. **The probe's layout** is the node record's
(v16, § 4): in the JSON `electronic_structure.{state, q_amu12_ang, weights,
mo_energies_eh, scf_energies_eh, orbital_match, homo_index_in_window,
average_eh, shift_eh, marks, scf_conv_tol, scf_conv_tol_grad}` — `state` the
state's record (`ModeDistribution.to_record`'s shape: the chain, its
temperature and where it came from), the nodes and weights in the set's
order, the energies and matches by node, then orbital, node 0 the
equilibrium's, a failed node's rows `null`; the average, the shift and the
marks one per orbital of the window, a mark `null` where none holds — and in
`/modes/electronic_structure` (`@12`) a `node` axis beside `probed_mode` and
`window`, the state as JSON text per probed mode. The reader refuses a stored
derived value that disagrees with its derivation (§ 6.7). **The writer refuses a mode,
probe or `modes_thermal` key it has no variable for** (§ 6.10.5).

#### 6. Reading it, and computing with it — `postprocess.vibration`

```python
from molbuilder.postprocess import vibration, states
v = vibration("01_freq/run-0")                        # the run's folder; or its .spectra.nc / .spectra.json
m = v.modes[6]                                        # mode 7
m.frequency_cm1, m.zero_point_amplitude_amu12_ang, m.motion_shares(by="element")

u = m.displacement(0.05)                    # each atom's move (Å, xyz) at Q = 0.05 amu^1/2·Å
u = m.displacement(zero_point_widths=1.0)   # ... at Q = Q_zp
q = m.coordinate(u)                         # back: Q = Σ_A m_A L_A·u_A

s = m.bind(states.thermal(temperature_k=300.0))   # or states.level(2), states.thermal(mean_quanta=0.5),
                                            #    states.classical_thermal(temperature_k=300),
                                            #    states.thermal(temperature_k=300).add_quantum(), ...
s.distribution.pdf(q), s.distribution.moment(4), s.spread_amu12_ang, s.mean_quanta, s.words
s.atom_rms_ang                              # each atom's r.m.s. move in that state
f = s.frames(nodes=5)                       # for averaging over it: f.q_amu12_ang,
                                            #   f.weights, f.positions_ang (each frame's geometry)
x = s.draw(1000, seed=7)                    # coordinates drawn from it, the mode's own stream
w = m.bind(states.thermal(temperature_k=77.0)).weights_at(f.q_amu12_ang[:, 0])   # these frames re-weighted to 77 K

m.with_frequency(1517.0)                    # Q_zp, u_zp and every spread at a frequency given
v.mode(7), v.displaced({7: 0.12, 9: -0.05}), v.with_frequency_scale(0.96)
vd = v.with_masses({3: 2.01410177812})     # atom 3 (from 0, the user's order) a deuterium, the rest
vd.mode(7).frequency_cm1, vd.mass_source    #   as they were: every mode diagonalised again (below)
snaps = (v.motion(states.thermal(temperature_k=300.0)).with_mode(7, states.level(1))
         .sample(64, seed=1, antithetic=True))
snaps.standard_error(values), snaps.parts(values)    # values one per frame, frame 0 first
p = m.probe                                 # a probed mode's probe (§ 4); None for a mode not probed
p.temperature_k, p.q_amu12_ang, p.weights   # its state's temperature, nodes and weights, the record's
p.average_eh, p.shift_eh, p.marks           # each orbital of the window, the record's
p.slope_eh_per_amu12_ang, p.coupling_eh, p.huang_rhys, p.even_share, p.noise_ratio
p.harmonicity, p.largest_move_ang, p.gap_eh, p.gap_shift_eh, p.said
p.bond_stretches, p.outer_straight_line_stretch_ang   # each bond's change at the nodes, split; at the outer nodes
p.at(temperature_k=77.0)                    # the node energies re-weighted to 77 K, said

v.bonds, v.bond_zero_point_widths_ang       # the bonds a mode can move (chemistry's rule); each one's width
m.bond_change_per_q_per_amu12               # each bond's change per unit Q, b = (L_a - L_b) . e_ab
m.bond_stretches(0.4725)                    # each bond at Q = 0.4725: first order, straight-line stretch, said
```

`vibration(path)` reads the vibration run's folder — through the motion
toolkit's run door, which adds the run, the result's sha256 and frame 0's
relaxation record ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
§ 1; `vibration_frames.vibration_of`, asking the one rule telling the two
forms apart, `result_file_of`, as `postprocess.raman_view` and
`infrared_view` ask it) — or either result file through the result's one reader
(`sidecars.spectra.read_vibration_result`) into the result's modes
(`SpectraResults.vibration`, `v.result_sha256` the JSON's whichever file):
a `vibration.Vibration` holding what every
mode shares — `free_atom_idxs`, every atom's `masses_amu` and element
(`element_symbols`, its species label's name, `Structure.chemical_symbols`),
`positions_ang`, the record's temperature, the labels, regions and the
modes' temperatures, the structure the result states (`v.structure`), the
path read, as given (`v.read_path`), the force constants the result stores
(`v.hessian_eh_per_bohr2`, `None` for a result that stores none), the
axes its engine computed on (`v.engine_axis_kinds` — a cluster's for PySCF)
and the box where one repeats (`v.engine_cell_ang`), the reader's one
answer (`spectra.results.computed_on`, `cell.engine_axis_kinds`), which
`with_masses` diagonalises with — and its
modes, each a
`vibration.Mode` — its number, frequency, imaginary flag and
`eigenvector_canonical_per_amu12` (a row per free atom), the shared fields
reached through its vibration (`m.vibration`, `m.masses_amu`, …), the
pattern over every atom (`eigenvector_canonical_over_atoms_per_amu12`, held
rows zero) — with `displacement`, `coordinate`, `oscillator`, `bind`,
`with_frequency` and `zero_point_*`; and on the `Vibration`, `mode(n)`,
`displaced({...})`, `with_frequency_scale(...)`, `with_masses({...})` and
`motion(...)`. **What `v`,
`m` and a bound `d` answer, field by field, is
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1's and
§ 2's** — one home; the molecule's motion and its snapshots, their rules the
motion toolkit's — a temperature not given ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
§ 2's one table), a mode set apart and the modes that move chosen in steps
(§ 3.1), the seed and the analyses (§ 3.3, § 7). **The record's stored
values** (§ 3, from v15), each by its record name: `m.motion_share` (each free
atom's share), `m.largest_zero_point_move_ang`, `m.reduced_mass_amu`,
`m.force_constant_mdyn_per_ang` (`None` for a mode with no motion), and
the stored spreads and quanta, `m.thermal` — `{temperature_k,
thermal_spread_amu12_ang, mean_quanta}` over the temperatures the file
states (`m.mode_temperatures_k`) — each worked out by the function the record was written with, which
the reader has checked agrees with the stored value (§ 6.6); the shares summed by group,
`m.motion_shares(by="element" | "label" | "region")` — by element, by species
label as written, or by the structure's region labels as written (a
junction's `L-electrode`, `bridge` and `R-electrode` among them, so the
travelling module needs no transport vocabulary): the three alike, each
group's free atoms' shares summed (`vibration.shares_by`), largest first, a
group holding no free atom left out; regions may overlap, so their sums may
add to more than 1; `{}` for a mode with no motion, and by region for a
structure with no region labels. **A probed mode's probe**, `m.probe`
(`vibration.Probe`, § 4) — `None` for a mode the run did not probe: the
record's values by their names (`state`, `q_amu12_ang`, `weights`,
`mo_energies_eh`, `scf_energies_eh`, `orbital_match`, `homo_index_in_window`,
`average_eh`, `shift_eh`, `marks`, `scf_conv_tol`, `scf_conv_tol_grad`) and
`temperature_k`, the state's; the views, each a list over the window's
orbitals where it is per orbital, `None` where § 4 says so —
`slope_eh_per_amu12_ang`, `coupling_eh`, `huang_rhys`, `even_share`,
`noise_ratio`, `harmonicity`, `largest_move_ang`, the equilibrium gap
`gap_eh` and its shift `gap_shift_eh`, and `said`, what is said of them (a
failed node, an imaginary mode, the share beyond the nodes, the largest
straight-line stretch against its bond's width); `bond_stretches`, each
bond's change at the nodes split into its first-order part and its
straight-line stretch (`vibration.BondStretches`, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
§ 4.1), and `outer_straight_line_stretch_ang`, each bond's at the outermost
pair of nodes, the larger of the two; `at(temperature_k=…)`
the probe re-weighted (§ 4). **The bonds** (§ 5.10 ①): `v.bonds`, the bonds
a mode can move as `(a, b)` pairs of atom indices, $a < b$, from 0 in the
user's order — `None` for a `Vibration` built by hand without them, whose
bond calls, the widths among them, are refused by name; `v.bond_images_ang`, the translation of
$b$'s image each bond reaches, zero inside the cell (§ 5.10 ①, the nearest
image across a repeating axis); `v.bond_zero_point_widths_ang`, each bond's
zero-point width; `m.bond_change_per_q_per_amu12`, each bond's change per
unit $Q$; `m.bond_stretches(q)`, each bond at the coordinate `q` (one number
or a list of them, a frame each), split and said, as § 4.1 there states.
**The modes at other masses**, `v.with_masses({...})`, are the entry below.
**A mode's state — a
chain or a distribution — and which call takes the record's temperature**
are [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2's, and
what each release changes in a built call is its row in
[`process/changelog.md`](?doc=process/changelog.md). A mode's `motion_share` and its
`zero_point_displacement_ang` are over its free atoms, as the record's
(§ 6.3); its moves are every atom's.

Every field is the record's, in the user's atom order, its unit in its name;
a temperature or a state the record does not hold is derived by the same
module. **Every temperature is explicit** (§ 9 item 6). `read_spectra_data`
stays the whole result as data; frames from the modes are the motion
toolkit's ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)).

##### `v.with_masses(masses)` — the modes at other masses *(the user's decision of 2026-11-22, § 9 item 3; built 2.91.0)*

**What it is.** The same molecule with other isotopes on some of its atoms:
the vibration at the masses given, every mode diagonalised again from the
force constants the result stores — the frequencies, the patterns, and
every quantity a mode derives from them. Within the Born–Oppenheimer
approximation the force constants do not depend on the nuclei's masses
([`science/normal-modes.md`](?doc=science/normal-modes.md) § 3.2a), so the
result's block is the isotopologue's too. A view: nothing is written.

**Its argument.** `masses`, a mapping from an atom's index — from 0, in the
user's order, the index every door of the result uses — to its mass in amu,
`{3: 2.01410177812}`. Every atom not named keeps the mass it has: the
result's own, or one an earlier `with_masses` gave, so two calls compound as
two frequency scales do. Any atom may be named, a held one too. **One form**:
every atom of an element is one line of the script,
`{i: 2.01410177812 for i, e in enumerate(v.element_symbols) if e == "H"}`.
The mass is the person's number — molbuilder keeps no table of isotopes;
the deuterium atom is 2.01410177812 amu, the protium atom 1.00782503223 amu
(NIST, *Atomic Weights and Isotopic Compositions*, read 2026-11-28), and
the standard atomic weight the result states for hydrogen 1.008.

**Its equation** — the one harmonic path's (§ 4.5) at the new masses $m'$:

$$
D'_{AA} = M'^{-1/2}_A\,H_{AA}\,M'^{-1/2}_A ,
\qquad
P'D'_{AA}P'\,e'_\nu = \omega'^2_\nu\,e'_\nu ,
\qquad
\mathbf L'_\nu = M'^{-1/2}_A\,e'_\nu ,
\quad \sum_{A} m'_A\,\lvert\mathbf L'_{\nu,A}\rvert^2 = 1 ,
$$

$H_{AA}$ the result's force constants over the free atoms, $M'_A$ the free
atoms' new masses three times each on the diagonal, and $P'$ the projection
onto the complement of the whole-body motions the held geometry permits —
the same motions as the run's, built from the geometry alone (§ 4.5),
their complement taken in the new masses' metric. A held atom's mass is in
neither: the partial Hessian holds it still, as an infinitely heavy atom is
([`science/normal-modes.md`](?doc=science/normal-modes.md) § 3).

**What it does, in the code's order:**

```text
with_masses(masses):
    refuse  masses that are not a mapping {atom index: mass}
    refuse  an index that is not an atom of the vibration -- a whole number (oscillator._whole: never
            True/False), at most n_atoms − 1
    refuse  a mass that is not one positive finite number
    refuse  v.modes empty -- "the result holds no modes yet -- its vibration is still running, or
            stopped before its force constants"                       # nothing to diagonalise
    m' = v.masses_amu, each atom named at its mass                    # every other keeps its own
    if m'[free] == v.masses_amu[free]:     # THE ONE RULE of "at other masses": no free atom's mass differs
        modes = v.modes, as they are       #   -- only held atoms', or the masses they have: probe and all
    else:
        refuse  v.hessian_eh_per_bohr2 is None -- "the result stores no force constants: it was
                written before molbuilder 2.91.0 kept them -- run the vibration again"
        refuse  v.engine_axis_kinds is None -- no axes its engine computed on
        refuse  v.engine_cell_ang is None where an axis of v.engine_axis_kinds repeats -- no box
        λ, L, _ = normal_modes.modes_of_block(v.hessian_eh_per_bohr2, free, m', v.positions_ang,
                                              v.engine_axis_kinds, cell)
                  # the path on a stored block: H[free, free] = the block, (a, α, b, β) → (a, b, α, β),
                  # every other atom held (§ 4.5); cell: v.engine_cell_ang (the reader's box, None
                  # where no axis repeats)
        ν = normal_modes.frequencies_cm1(λ)                                   # sign(λ)·√|λ|·5140.487…
        modes = mode k + 1: its pattern L_k, its frequency ν_k, imaginary where ν_k < 0
                (vibration.is_imaginary), no probe
        then set at the vibration's scale s = v.frequency_scale by Vibration._at_total, the one place
                a scale is set: each frequency s·ν_k, ν_k kept beside it where s ≠ 1
    return v with masses_amu = m', modes   # result_masses_amu kept; masses_given_amu each atom whose
                                           #   m' is not v.result_masses_amu, with its mass
```

**What it returns.** A `Vibration`, as `with_frequency_scale` does —
everything the result's has: the structure, the free atoms, the geometry,
the bonds, the record's temperature, the modes' temperatures, the run and
the result's sha256, at the frequency scale it had — at the masses given
(`masses_amu`), the result's own kept beside them (`result_masses_amu`), and
saying which: `masses_given_amu`, each atom whose mass is not the result's,
with its mass in amu (`{}` at the result's own; an atom given its own mass
again — the result's, exactly — not listed), and `mass_source`, the same in
words — *standard atomic weights but atom index 3 (H) 2.01410177812 amu*
(`standard atomic weights` for the result's own, the words a frame set's
row states, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
§ 5.1). Each mode's frequency, pattern, $Q_{\mathrm{zp}}$, $u_{\mathrm{zp}}$,
shares of the motion, largest zero-point move, reduced mass and force
constant, spreads and quanta at the modes' temperatures, and each bond's
change and width are the new modes', by the definitions of § 3 — Gaussian's
per-mode force constant $\mu\omega^2$ (§ 3) among them, which follows the
masses as its reduced mass and frequency do (on the road's H₂, 11.2837
mdyn/Å for H₂ and D₂ alike, 10.1579 for HD) while the block, the bond's own
constant, is the same in all three: every call
of `m` and `v` above works on it, `motion`, `bind` and the frame-set writer
among them. Two things it does not carry: **the probe**, where a free
atom's mass changes — its nodes were placed along the run's own modes, so
a mode at other masses has none (`m.probe` is `None`); where no free atom's
mass changes — held atoms' alone, or an atom given the mass it has — the
modes are kept, probe and all; and **a mode's number
across masses** — modes are
numbered by ascending frequency, so the isotopologue's mode 7 need not be
the pattern of the result's mode 7. Each mode's sign, and within a
degenerate set its turn among the set, are the eigensolver's, as for any
diagonalisation. **No strength and no thermochemistry at other masses**
(§ 9 item 3): the infrared and Raman strengths and the thermochemistry are
the result's, at its own masses: a `Vibration` holds neither, and the views
`infrared_view` and `raman_view` take the result as it was run.

**It refuses**, by name: masses that are not a mapping; an index that is
not an atom of the vibration; a mass that is not a positive finite number;
a result that holds no modes yet — a run still going, or stopped before its
force constants — in words of its own (above);
a result that stores no force constants, where a free atom's mass changes
(the words above — the user's *"isotopes refused"* for a result written
before them, § 6.1); a vibration built by hand that holds force constants
and states no axes its engine computed on (`engine_axis_kinds`), or no box
(`engine_cell_ang`) where one of those axes repeats.

**Example** — the road's H₂ (both atoms free; PySCF, 4358.83 cm⁻¹) and its
isotopologues, HD at 3775.45 and D₂ at 3083.61 cm⁻¹. Every output below was
printed by molbuilder 2.91.0 running the block on that result; the ratios
are the closed form's ([`science/normal-modes.md`](?doc=science/normal-modes.md)
§ 3.2a), whatever H₂'s own frequency is:

```python
>>> from molbuilder.postprocess import vibration
>>> v = vibration("01_freq/run-0")
>>> v.mass_source
'standard atomic weights'
>>> D = 2.01410177812                                    # the deuterium atom, amu
>>> hd, d2 = v.with_masses({1: D}), v.with_masses({0: D, 1: D})
>>> hd.mass_source
'standard atomic weights but atom index 1 (H) 2.01410177812 amu'
>>> round(hd.mode(1).frequency_cm1 / v.mode(1).frequency_cm1, 6)    # sqrt(mu_H2 / mu_HD)
0.866161
>>> round(d2.mode(1).frequency_cm1 / v.mode(1).frequency_cm1, 6)    # sqrt(mu_H2 / mu_D2)
0.70744
>>> [round(s, 4) for s in hd.mode(1).motion_share.tolist()]   # m_D / (m_H + m_D), m_H / (m_H + m_D)
[0.6665, 0.3335]
>>> hd.mode(1).probe is None
True
>>> v.with_masses({0: "D"})
Traceback (most recent call last):
  ...
ValueError: a mass is one positive number, in amu -- not 'D' for atom index 0 (H)
```

#### 7. How it is validated *(the user, 2026-11-22)*

Every test's expected numbers come from the science, never from molbuilder's
own constants, and a row holding two of its answers together holds them to the
relation the science or this contract states between them (Mehler's sum and
the hot limit, science § 2b.3; the record's temperature, § 9 item 6). They
are the closed forms, the textbook numbers and the sum rules of science
§ 2b.5 — the H₂ zero-point amplitude; a harmonic diatomic built from a spring
constant and two masses; each state's normalisation, moments, nodes and
limits; Mehler's sum; each rule's exactness for the
state it samples; the displacement and its projection back — and, end to
end, a real PySCF H₂ run against CODATA's constants: the bond's r.m.s.
$\sqrt{\hbar/2\mu\omega}$ from the file's frequency and masses, each atom
moving half of it, and the projection giving $Q_{\mathrm{zp}}$ back. Each is
seen failing on the release before. `postprocess.reaveraged` takes a chain
or a distribution, joining the toolkit's weights for the set's rows and
transport's averaging door, and says the share beyond the frames
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 7);
`postprocess.outermost_move` takes a chain or a distribution, its rule the
motion toolkit's. The
snapshots' tests are the motion toolkit's (§ 8 there). The tests: `tests/test_vibration_mechanics.py` — H₂'s
zero-point amplitude and bond move, a spring between two masses through the
road's diagonalisation, each state's density, distribution, moments, zeros,
turning-point weight and limits, Mehler's sum, every rule's
frames at its degree, the explicit temperature; the largest zero-point move
on a bond along no axis, Gaussian's reduced mass and force constant, the
shares by element, label and region, a mode's thermal row over today's
temperatures; the imaginary flag at a negative, a zero and a positive
wavenumber; the projection onto a diatomic's stretch along no axis, known on
paper — a charge flowing with the bond's length, $\kappa/\sqrt\mu$; a
point-charge pair's dipole, $-(q/\sqrt\mu)\,\hat e$; a bond's polarizability
written whole, $\alpha(r)\,\hat e\hat e^{\mathsf T}$ — its turn in the
derivative, which the stretch does not feel —
$(\alpha'/\sqrt\mu)\,\hat e\hat e^{\mathsf T}$; the probe's nodes and weights (three exact, five and seven
against science § 5.1's table, an imaginary mode at $|\omega|$), its average
exact to degree 5, its slope's error, $g$, $S$, the harmonicity on a quartic
energy, the marks and the noise floor, a marked level's shift blank, the
re-weighting, the outer move, a failed node; the bond check (§ 5.10 ①) on a
hydroxyl hydrogen free on a held oxygen, its modes known on paper — the
stretch's change all first order, the turn's none and its straight-line
stretch $\sqrt{r^2 + d^2} - r$, the bond's zero-point width from CODATA at
any temperature, the held atom's bond kept and two held atoms' left out,
the sentence at 300 K and none at 0 K, a snapshot's straight-line stretch
less every mode's first-order part, the probe's outer nodes, a bond across
a cell's boundary by its nearest image
(`test_a_bond_across_the_cells_boundary_is_found_by_its_nearest_image`) and
a molecule inside a periodic cell reaching none, the line naming the bond
furthest past its own width; `tests/test_chemistry.py` — the bond rule's
measured cases; `tests/test_the_bond_check.py` — the carried methanol run
through every door, the load door at an asked temperature among them: the
torsion's O–H stretch against its width said, the C–O stretch silent;
`tests/spectra/test_methods.py` — each window orbital's partner by overlap;
`tests/test_spectrum_results_e2e.py` — a real PySCF water's probe: its
nodes the rule's, the bend's harmonicity ≈ 1, the antisymmetric stretch
marked `noise`, the load door's view, a stored average its energies
contradict refused, schema 15 and `@11` read or refused by their probe
(`test_an_older_file_reads_with_no_force_constants_and_isotopes_refused`, a
row each, beside 16 and `@12`, a probed result among them);
`tests/test_vibration_mechanics_e2e.py` — a real PySCF H₂, from both of its
files, the record's temperature among them, its stored mechanics held to
CODATA; a file its own inputs contradict refused (one example, a share), the
file's own temperatures kept and read, a mean quanta one unit away in its
last place read.

**The force constants and the modes at other masses** (§ 9 item 3) — each
expectation from the science and the masses NIST lists, never from
molbuilder's constants; each new one seen failing on the release before or
on a mutant of this one:

- `tests/test_vibration_mechanics.py`, no engine — a spring between two
  masses through the one path, then `with_masses`: H₂ at the standard 1.008
  to HD and D₂, each frequency $\sqrt{\mu/\mu'}$ of H₂'s (0.866161,
  0.707440), each atom's share of the stretch $m_B/(m_A + m_B)$,
  $Q_{\mathrm{zp}}$ at $(\mu'/\mu)^{1/4}$ of H₂'s, and $\sum m'\lvert\mathbf L'\rvert^2 = 1$;
  one atom held — its mass changed, every mode the vibration's own and the
  masses and `mass_source` saying it; the free atom's changed, the frequency
  at $\sqrt{m/m'}$; every free atom's mass times one factor $s$, every
  frequency and pattern over $\sqrt s$, at the vibration's scale kept;
  **the Teller–Redlich product rule** on a water of three springs at rest
  (its Hessian exactly unchanged by a slide or a turn):
  $\prod\tilde\nu'^2/\prod\tilde\nu^2 = \prod_A(m_A/m'_A)^3\,(M'/M)^3\,I'_1I'_2I'_3/I_1I_2I_3$
  for D₂O and HOD — measured on this design's arithmetic to $7\cdot10^{-15}$
  — which only a path taking the whole-body motions' complement in the new
  masses' metric meets; two calls compounding, the masses and their words
  both; a result with no force constants keeping its modes where only a
  held atom's mass changes, refusing a free atom's in the run-again words;
  a result with no modes yet refused in words of its own; an atom given its
  own mass again at the result's masses, unlisted, its modes kept; masses
  that are no mapping, a mass that is no number, an index that is no whole
  number and one past the atoms refused by name (a row each); and, unchanged,
  the removed motions' span on every geometry of the rank's table
  (`tests/spectra/test_normal_modes.py`), which holds the null space's
  change of 2.91.0 to the answer it gave before;
- `tests/test_vibration_mechanics_e2e.py` — a real PySCF H₂, from both of
  its files: HD and D₂ from its own stored block at $\sqrt{\mu/\mu'}$ of
  its own frequency — a block stored in another unit or layout misses; its
  result reads, so its modes are its block's at its masses (the round trip,
  on every read), and a copy whose block is scaled by $1 + 10r$ (1.00001)
  is refused, naming its mode and both frequencies;
- `tests/test_spectrum_results_e2e.py` — every real run's result it reads
  passes the check on read (the round trip); its data file gives the block
  back (the file's round trip); the road's CO₂, its bend pair turned by
  0.6 rad within itself and a stretch's sign flipped, reads; the SIESTA
  CO₂'s result and the probed PySCF water's written as schema 16, the CO₂'s
  as 15, each data file as `@12` or `@11` — as those versions state them,
  the JSON without the key, the data file without the variable or its two
  axes — open, the probed water with its probe: the reader, the load door
  and `vibration` read them, their modes as stored, and `with_masses` on
  each is refused in the run-again words; the probed water's hydrogen made
  deuterium leaves no mode with a probe, and given its own mass keeps every
  probe;
- `tests/test_siesta_vibration_e2e.py` — the road's CO₂ with its carbon held
  (listed O O C, the held-first copy a cycle of it, its relaxed geometry
  asymmetric): its result reads, so its stored block is the one its modes
  came from; both oxygens at ¹⁸O (17.99915961286 amu), every frequency at
  $\sqrt{15.999/17.99916} = 0.942802$ of the result's — one factor on every
  free atom, the masses set by the user's index on the user's atoms, on a
  real engine's block; a tilted H₂ in a
  cell repeating along z, nothing held: its result reads with the cell's
  axes and box (the three slides and the turn about z removed), and both
  atoms deuterium scale both modes by one root;
- `tests/test_vibration_frames.py` — a mode's own set written from
  `v.with_masses(...)` states the atoms and masses in `mass_source` and its
  mass channel; read back with the run's vibration, it is bound to the mode
  at the set's masses, its frequency the set's `frequency_cm1`; at other
  masses and a scale, its `result_frequency_cm1` is the harmonic one at the
  set's masses and each row's meaning says so, as a motion's
  `set_apart_modes` does; a snapshot set at other masses read back on its
  motion at those masses, a redraw giving the file's frames; a set whose
  writer turned a degenerate pair otherwise — a snapshot set and a mode's
  own — read back with the file's geometries, the frames made again said;
  a mode's frequency one unit in the last place off this process's read as
  the mode's own, no scale written again (vibration-frames § 5).

#### 8. Its documents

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

#### 9. The user's decisions *(2026-11-22)*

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
   (2026-10-24), or a fraction of each mode's zero-point width — stated in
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
   ([`web/spectra.md`](?doc=web/spectra.md) § 3.3). Its tests, § 5.11 § 14.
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

## 7. The invariants — what the code must keep true

These are the statements a code review checks the implementation against.
Each names where it holds and what pins it.

| # | invariant | where it holds | pinned by |
|---|---|---|---|
| I1 | **One derivation of the surviving motions** (R1): `rigid_motions` is the only place $n_{\mathrm{rigid}}$ is computed; no call site tabulates it, branches on `len(F)`, or asks whether a molecule is straight | `spectra/normal_modes.py`; the deck imports it; the count said before a run is `normal_modes.mode_count`, asked through `validation.spectra.modes_of` by both preflights, prep's size line and the Methods text; the SIESTA finish calls it | `tests/spectra/test_normal_modes.py` (every row of the science § 7 table, three mutations each); review |
| I2 | **One harmonic path** (R3, R4): both engines hand `vibrational_modes` the block, the masses and the geometry; there is no free-molecule branch and no engine branch after the block. From v17 the result keeps that block, and the path runs on it again only through the same function: the reader's check at the result's masses, and `with_masses` at others (§ 4.5) | the PySCF deck (imported from `mb_pyscf.pyz`), `spectra/vibrational_analysis.py` (the SIESTA finish), the reader's check (`spectra/derived.py`), `Vibration.with_masses` | the rank gate against PySCF on free molecules; the held-water and H₂ end-to-end runs; the real runs' results reading (the round trip), and their isotopologues against the closed forms (§ 6.11 § 7) |
| I3 | **One mass convention, stated once**: isotope-averaged masses, decided at prep by `chemistry.atomic_mass` and written into the deck — the PySCF deck's `MASSES_AMU`, which the deck checks against the masses PySCF's own routines use and refuses to run on a difference; the SIESTA deck's `vibration` block, which the finish reads — weighted by, and stated in the result (`equilibrium.masses_amu`); $\sum m\lvert L\rvert^2 = 1$ in amu; one wavenumber constant derived from its parts — one table for both engines, so their masses cannot come from two. Other masses are a view the person asks after the run (`with_masses`, § 6.11 § 6), stated wherever it travels (`mass_source`) and never written into the result | `chemistry.atomic_mass`, the two deck renderers, `constants.CM1_PER_SQRT_HARTREE_BOHR2_AMU` | the BDT pair (C–H stretches equal to 0.001 cm⁻¹ free vs held); the end-to-end runs, SIESTA's and PySCF's, read the result's masses and every mode's $\sum m\lvert L\rvert^2 = 1$ in them |
| I4 | **The Hessian is over the free atoms**, and the run says so (R8): `hessian_scope`, `n_atoms_in_hessian`, `hessian_density_fit` | `spectra/pyscf_vibration.dipole_derivatives`; the FC range on SIESTA | the free-atom-block check in `tests/test_vibration_e2e.py`; `tests/test_siesta_vibration_deck.py` |
| I5 | **Stationarity is judged on the free atoms** (R5), and the number is recorded beside the all-atom one | `_vib_gradient_check`; the relax callback | the held-water run's `relaxation` block |
| I6 | **The held set has one source** — the structure's `frozen_atoms` region — and reaches every phase from it: the PySCF `$freeze` file, the free-atom Hessian, the SIESTA `Geometry.Constraints` and FC range | `VibrationConfigView.frozen_indices`; `fc_facts` | `tests/test_vibration_render_gate.py`; the wrapper's constraint banner reads the deck's one spelling |
| I7 | **The reorder is recorded once and inverted once**: the sorted copy's own `atom_order`, made by `sort_by` and stated by its deck, crossed back only by `Structure.restored()` and the record's own methods (`Permutation.map_rows_to_user_order`); the user order never reaches the engine, the sorted order never reaches a person (`model/overview.md` § 2.2a, I3, I5) | `atom_permutation.py` (the record and its one reader), `transport/sort.py`, `deck_record.py`, `spectra/vibrational_analysis.py` | `tests/test_siesta_vibration_e2e.py` (the road's CO2, its carbon last in the user order → the result's oxygens atom indices 0 and 1, the carbon 2) |
| I8 | **One start state per kind on SIESTA**: the density read, the geometry declined out loud; the vibration warm-file section names `.FC`/`.FCC` inventory-only; the optical section names `.EPSIMG`, its product, an optical call starting from the `.DM` its run's `fc` seeds | `siesta/vibration_deck.start_state_lines`, `siesta/warm-files.toml` | `tests/test_siesta_vibration_deck.py` |
| I9 | **Every mean field the PySCF deck builds is dressed by the one generated door** (`_mb_configure_scf`, `_mb_configure_theory`), on either method; no SCF knob is spelled twice | `pyscf/scf_setup.py`; every `_build_mf_at` | `tests/test_vibration_render_gate.py::test_the_level_of_theory_is_set_in_one_place_every_mean_field_goes_through`; `tests/test_every_form_field_reaches_the_deck.py` |
| I10 | **Every parameter the form shows is honoured by the deck, or refused by name** | `tests/test_every_form_field_reaches_the_deck.py`; `validation/spectra.py` | the same test |
| I11 | **The kind's science gate fails closed**: an engine config the dispatch does not name is refused, never given an empty verdict | `validation/spectra.validate_vibration_kind` | `tests/test_vibration_render_gate.py` |
| I12 | **A cost claim is read from the code** (R8): the advisories say what the code skips, and what it cannot | `validation/spectra.py`; § 4.4, § 5.7 | review |
| I13 | **The Methods paragraph is composed once**, route-neutral before the run, the route added at load; the count it states is R2's, and the level of theory `is_dft`'s | `spectra/methods.py`, `_loaded` in `web/blueprints/spectra.py` | `tests/spectra/test_methods.py`; the IR-only and solvated runs assert the text; `tests/data/the_deck.toml` the level of theory |
| I14 | **Absent is never zero** in the file, on both engines; the equilibrium energy subgroup travels whole or not at all | `SpectraResults.__post_init__`, `spectra/vibrational_analysis.py` | `tests/test_spectrum_results_e2e.py`, on both engines' runs |
| I15 | **One structure**: the result states its structure through the one serialiser (`Structure.to_dict(view=False)`), each writer building it from what its deck already carries once (§ 6.10.1) — never a hash of a structure kept elsewhere | `spectra/pyscf_vibration.py`, `spectra/siesta_vibration.py` | review; the reader checks the structure against the result's own count, coordinates and held list (§ 6.7) |
| I16 | **The derived per-mode values are written by one function, beside what they come from, on both engines, and checked on read** — the classes, the zero-point amplitude and displacement, and from v15 each mode's mechanics (§ 6.11 § 3), and from v16 a probed mode's nodes, weights, average, shift and marks (§ 6.11 § 4), and from v17 the modes themselves against the force constants at the result's masses (§ 6.6); the element shares a view over the per-atom shares the result states (§ 6.6) | `spectra/derived.py`, `SpectraResults` (the check), `_loaded` | `tests/spectra/test_activity.py`, `test_motion_share.py`; the probe's derived values `test_vibration_mechanics.py`, and a stored average its energies contradict refused, `test_spectrum_results_e2e.py`; the end-to-end runs read them from each engine's file |
| I17 | **Every catalogue citation resolves** in `science/references.bib`, and every key the prose cites is an entry | the catalogue-refs test | `tests/spectra/test_methods.py` |
| I18 | **No second producer**: a deck is written by `prep` from a description, through `spec_for`; there is no engine verb and the tab renders nothing | [`engines/pyscf.md`](?doc=engines/pyscf.md) § 1 | review |
| I19 | **A vibration's topic is the kind table's** (`spectrum/`), as every run topic is its kind's; nothing places or refuses a calculation by its folder | `kind_table.toml`, `projects.py` | review |
| I20 | **Nothing of molbuilder's is spliced into a deck**: what the PySCF script runs it imports from `mb_pyscf.pyz`, whose members load with molbuilder absent. A rule spliced as source could read a name from its module that the deck never defines, so nothing is spliced | `runwrap.members` | `tests/test_pyscf_bundle_runs_alone.py` and the end-to-end runs |
| I21 | **The SIESTA keyword set is re-verified on any SIESTA upgrade** against the manual-derived table, never `strings` | § 5.1 | review, on every upgrade |
| I22 | **The job writes the result, on both engines**: a vibration's `launch` ends with `<label>.spectra.json` in the attempt — the PySCF deck writes it. On SIESTA the run's own steps write it: the force constants' record step writes the result pair at the run's root, and the finish step, run once no call is left, writes it final (§ 5.11 § 3); a failure of either is the job's. Nothing after `launch` derives a run's result: `summarize` only compares the results of a displacement sweep's stages (§ 5.9) | `runwrap` (the finish step), `DeckSpec.finish` → `Job.finish` | `tests/test_siesta_vibration_e2e.py` (the launch alone leaves the spectrum) |
| I23 | **What travels is one declared set that imports only what the job env carries**: the finish's modules are its row's members in `runwrap.BUNDLES` (`runwrap.members`) — its starting module and what each member says it imports beside the job (`TRAVELS_WITH`), gathered by one closure — each its own file imported two ways; at load, and in every function the finish calls, they import only the standard library, numpy and netCDF4 — the SIESTA job envs' own packages (`envs/recipes.py`; netCDF4 for the result's data file, § 6.10.5–6, imported at load so a job whose env lacks it stops at the `loads` check, before the engine runs) — and each other. A member's code the finish never reaches may import what the host has: the host's typed reader | `runwrap.BUNDLES` (its `packages`), `runwrap.members`, `envs/recipes.py` | the SIESTA end-to-end run, whose job python cannot import molbuilder; on every batch, `test_every_module_a_member_imports_beside_the_job_travels_with_it` (every one of molbuilder's modules a member imports by a bare name, in any function — by its name beside the job or its own last name — is in the bundle, and no member imports molbuilder itself), `test_each_bundle_loads_on_the_packages_its_row_allows_alone` (every member loads from the bundle alone on an isolated python that may import only the standard library, numpy, netCDF4 and the members) and `test_the_shipped_vibration_finish_loads_its_readers_from_the_bundle_alone`, which imports the readers from the bundle alone and calls the result's charges check — a function's import of a package that does not travel is seen only when it is called |
| I24 | **The force constants are taken at the relaxed geometry**: the run's plan step writes the `relax` call's last geometry as the force-constant call's `coordinates.fdf`, in that call's cell (§ 5.11 § 3); a sweep's later stage takes the first stage's `relax` call over, each file named for its stage (§ 5.11 § 6) | `spectra/siesta_vibration.plan_call`, `jobset/submit._points_walk` | `tests/test_siesta_vibration_e2e.py` |
| I25 | **A sweep's summary loses nothing and copies nothing**: every stage's files stay in its attempt and the record names them; it adds only the comparison — modes matched by shape, the frequency changes, the force-constant changes read from the raw `.FC` — and flags only against a tolerance the person gave (§ 5.9) | `spectra/displacement_sweep.py` | `tests/test_siesta_vibration_e2e.py` (the sweep's record) |

---

## 8. The pieces, and how the data flows

### 8.1 The file map

| file | role |
|---|---|
| `molbuilder/spectra/normal_modes.py` | `rigid_motions`, `vibrational_modes`, the force constants' layout both ways, the path on a stored block — which the reader's check and `Vibration.with_masses` ask — and a stored frequency's eigenvalue (`free_block`, `over_atoms`, `modes_of_block`, `eigenvalues_of`, § 6.2, § 6.6, § 6.11 § 6), `vibrational_thermo`, `vibrational_thermo_grid`, `thermo_block`, `vibrational_only_thermo`, `THERMO_GRID_K`, `MODE_TEMPERATURES_BELOW_GRID_K`, `mode_temperatures` — the one harmonic path, the thermo sums and the vibrational-only block both routes write, and the modes' temperatures' one door (§ 6.6); travels in both bundles, `mb_pyscf.pyz` and `mb_vibration.pyz` |
| `molbuilder/spectra/pyscf_vibration.py` | `homo_index`, `mo_window`, `dipole_derivatives`, `as_numpy` — the PySCF route's rules, which the vibration script calls inside its run, imported from `mb_pyscf.pyz` |
| `molbuilder/spectra/results.py` | `equilibrium_block`, `removed_motions_of`, `finite_or_none`, `SpectraResults`, `ModeData`, `ModeElectronicStructure`; the schema, the version it writes and the three it translates (`translated`: 17, read with its optical calls' step the force-constant displacement; 16, and 15 with no probe, read with no force constants; each older file's activity classes derived again by this schema's rule); the force constants (`hessian_eh_per_bohr2`) and the axes the engine computed on (`computed_on`, `cell.engine_axis_kinds`, the host's) the reader's check is run with; the reader's gates; the activity classes at serialisation; `atoms_weighted()`, each atom's element and mass as the modes weight it (the species label's name, `Structure.chemical_symbols`, no lookup; the mass the result states), the one reading the load door's shares, the derived values' masses, the free atoms' infrared, a displacement sweep's mode matching and `vibration()` ask; the modes' temperatures the file states (`mode_temperatures_k`); `vibration()`, its modes as `vibration.Mode`s |
| `molbuilder/oscillator.py`, `molbuilder/oscillator_state.py`, `molbuilder/distribution.py`, `molbuilder/sampling.py` | the generic tools ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1): one oscillator's mechanics and levels, a state built in steps, one coordinate's distribution, random streams and the statistics of arrays — all four in both bundles, beside `vibration.py` |
| `molbuilder/vibration.py` | a harmonic mode's numbers (§ 6.11), on the oscillator's mechanics: the zero-point amplitude from any frequency, the mean quanta and spread, the mode's geometry (`mode_over_atoms`, `largest_move`, `q_for_largest_move`, `atom_moves`, `displaced`, `coordinate_of`), each atom's share of the motion and its sums (`motion_shares_of`, `shares_by`), the zero-point displacement and the largest zero-point move (`zero_point_displacement_ang`, `largest_zero_point_move_ang`), the reduced mass and force constant (`reduced_mass_amu`, `force_constant_mdyn_per_ang`), a mode's row of spreads and quanta and its names (`thermal_row`, `THERMAL_ROW_KEYS`), the imaginary flag and the projection of a derivative onto a mode (`is_imaginary`, `projected_on_mode`, § 6.11 § 2), a chain or a distribution bound to a mode — its draws, its own frames and the weights of frames placed elsewhere (`Mode.bind`, `ModeDistribution`, `Frames`, `weights_of_frames`), the probe's rule, its record's derived values and its views (`OFFERED_NODES`, `probe_rule`, `probe_average`, `probe_marks`, `Probe`, `Mode.probe`, § 6.11 § 4), `Mode`, `Vibration` (`mode`, `displaced`, `with_frequency_scale`, `with_masses` — the modes at other masses through the one harmonic path, `result_masses_amu`, `masses_given_amu`, `mass_source` — `motion`), the molecule's motion and its snapshots (`Motion`, `ModeSelection`, `Snapshots`, `Estimate`, `Parts`), and the Raman step — its two rules and the one a record written before the choice took (`RAMAN_STEPS`, `STEP_BEFORE_THE_CHOICE`), each mode's δQ by the rule (`raman_step_q`), the picked modes the rule could not take (`modes_the_step_could_not_take`) and the step in words (`raman_step_words`, § 5.11 § 3, § 9); asked by the result's derived values (`spectra/derived.py`), the SIESTA finish's analysis (`spectra/vibrational_analysis.py`) and the PySCF script, the free atoms' infrared (`spectra/infrared.py`), the frame-set maker, the SIESTA Raman phases, the Raman step's readers — prep's count line (`siesta/vibration_phases.py`), the Raman view (`spectra/raman.py`), the Methods paragraph (`spectra/methods.py`) and the readers of a record written before the choice (`spectra/results.py`, `spectra/optical_data.py`) — the load door, `SpectraResults.vibration` and `postprocess.vibration`; travels in both bundles, `mb_pyscf.pyz` and `mb_vibration.pyz` |
| `molbuilder/spectra/result_keys.py` | the result's keys, each block's, and what a writer states of each (`WRITTEN_KEYS`) — the reader's refusal and the data file's load check (§ 6.10.5) |
| `molbuilder/spectra/activity.py` | the active/inactive decision per channel (§ 6.6): `channel_cut`, the verdict's one door and what it did at the share asked — `ChannelCut`, its `share`, `holds_a_band`, `band` and the cut as a view states it (`stated`) — `channel_cuts`, each channel at its own floor, the classes' (`classify_modes`); the share's default and its one reader (`DEFAULT_ACTIVITY_SHARE`, `read_share`); the widest gap's names (`FOUND_WORDS`); the cut in words (`cut_words`), a strength's (`value_words`) and a share's (`share_words`); travels in both bundles |
| `molbuilder/spectra/derived.py` | the derived values a result states — each mode's activity classes, zero-point amplitude and displacement (v7), its share of the motion per free atom, largest zero-point move, reduced mass and force constant, and the `modes_thermal` block at the modes' temperatures (v15), and a probed mode's nodes and weights, the levels' average and shift and the marks (v16, `vibration.PROBE_DERIVED_KEYS`), and the modes against the force constants the result stores (v17, `modes_disagreements`: the one harmonic path at the result's masses, § 6.6) — stated once for both writers and the reader's check, each composed by `vibration`; a block's stated list read one way (`stated_temperatures`), a block that is not one or states a key outside a mode's thermal row's refused (§ 6.7); the masses the file states (`free_masses_of`); the check's tolerance and its floor (`DERIVED_RTOL`, `DERIVED_FLOOR`, § 6.7) (§ 6.6, § 6.11 § 3); the one rule of two frequencies (`eigenvalues_agree`, § 6.6), which a frame set read back at other masses asks too ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5); the classes from a mode row's strengths at a share (`activity_classes`: the writers', the reader's and the translation's at the default, the load door's at the share asked) and each stored channel's band (`channel_bands`, the load door's); travels in both bundles |
| `molbuilder/spectra/selection.py` | the mode selectors and the window (§ 4.8) — and a motion's mode selection's window (`vibration.ModeSelection`); travels as `mode_selection` |
| `molbuilder/spectra/methods.py` | `render_methods_md`, `with_ir_route`, `extract_citation_keys` (§ 4.10); `siesta_methods_text`, the force-constant route's paragraph (§ 5.5), and its Raman sentence, `siesta_raman_sentence`; the views' sentences at load, `with_infrared_view` and `with_raman_view` (§ 5.10 ②, § 5.11 § 10) |
| `molbuilder/spectra/infrared.py` | the free atoms' infrared from the run's charges, or a PySCF result's from its dipole change, each mode marked at the share asked and the cut stated — `infrared_view_of`, the one door, over `infrared_view` and `dipole_view`; `read_ask` (§ 5.10 ②) |
| `molbuilder/spectra/optical_data.py` | the optical calls' data file, `<label>.optical.nc` — its variable table, writer and reader, `read_optical_data` (§ 5.11 § 8); the Raman step's variable and attribute, the Raman view's file's too (`RAMAN_STEP_VARS`, `step_attrs`, `step_of`) |
| `molbuilder/spectra/raman.py` | the Raman at a laser — `raman_view`, `raman_view_of`, `read_ask`; `<label>.raman.nc`'s variable table and `read_raman_data` (§ 5.11 § 10) |
| `molbuilder/spectra/export.py` | a vibration calculation's export — `export`, `result_path`, `name_of` (§ 5.11 § 10) |
| `molbuilder/siesta/vibration_phases.py` | the phases of a SIESTA vibration run — `PHASES`, `Call`, a call's index entry and the count's words (§ 5.11 § 3, § 7); the run's index and its rules are `molbuilder/runpoints.py`, its declaration `molbuilder/spectra/vibration_points.py` ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)) |
| `molbuilder/postprocess.py` | a script's doors — `infrared_view`, `raman_view`, `read_spectra_data`, `read_optical_data`, `read_raman_data`, `outermost_move`, `vibration`, and the generic tools `Oscillator`, `states`, `dist`, `oscillator`, `sampling` ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1) |
| `molbuilder/spectra/vibrational_analysis.py` | the analysis, engine-neutral: `vibrational_analysis` — a free-atom block, masses, geometry, held set and frame → `SpectraResults` (§ 5.5) |
| `molbuilder/spectra/siesta_vibration.py` | the SIESTA run's Python: `plan`, `record` and `finish-run`, the vibration's own steps, which each call's report steps run around its engine and once no call is left; `read_force_constant_run`; `main`, which the entry of `mb_vibration.pyz` runs, and `VERBS`, the steps it runs, which a kind's record may name (`finish`, the analysis by hand, is none) (§ 5.5, § 5.11 § 3) |
| `molbuilder/parse/engines/siesta_epsimg_reader.py` · `parse/engines/siesta_epsimg.py` | an optical call's `.EPSIMG`: its one reader, travelling, and its registered parser (§ 5.11 § 7) |
| `molbuilder/parse/engines/siesta_frames.py` | a SIESTA reading made the parser's Frames — `trajectory_of`, `structure_of`, travelling: the `relax` call's record is of its trajectory, and the record step's geometry rows its structures (§ 5.11 § 3) |
| `molbuilder/jobset/submit.py` · `jobset/materialize.py` · `monitor.py` | the one walk of a run of points (`_points_walk`, `_walk_script`); the run and its calls opened, a warm launch's take-over (`open_sweep_run`, `HandOver`); each call's member monitor, its report steps (`_point_main`) and the run's `notify` (§ 5.11 §§ 3, 6, 7a) |
| `molbuilder/spectra/displacement_sweep.py` | a SIESTA displacement sweep's summary: `match_modes` (by shape), `collect_sweep`, `sweep_path`, `write_sweep`, `sweep_table_text` — `<label>.fc-sweep.json` (§ 5.9); which stages take part is `sweep_stages` |
| `molbuilder/parse/engines/siesta_fc.py` | `read_fc`, `hessian_from_fc` — the `.FC` reader (§ 5.4) |
| `molbuilder/sidecars/spectra.py` | `write_spectra_payload` (the one writer of the file: a payload built phase by phase, as the PySCF script does) and `dump_spectra_json` (a results object, through it), `parse_spectra_json`, `read_vibration_result` (a result from either of its files) |
| `molbuilder/pyscf/vibration_deck.py` | the PySCF deck composer, the `VibrationConfigView`, the relaxation / gradient / thermo / IR-only blocks |
| `molbuilder/pyscf/vibration_emitters.py` | the emitted blocks: constants, the molecule, the equilibrium SCF, the Hessian, the Raman sweep, the IR projection, the electronic-structure loop, the Methods fragment |
| `molbuilder/pyscf/scf_setup.py` | the generated SCF and DFT dressers (I9) |
| `molbuilder/siesta/vibration_deck.py` · `siesta/input.py::spec_for` · `siesta/layout.py::FC_SECTION` · `siesta/warm-files.toml` | the SIESTA deck (§ 5.3) |
| `molbuilder/config/pyscf.py` · `config/siesta.py` · `data/catalogue.template.toml` | the fields and the catalogue rows of § 3 |
| `molbuilder/transport/sort.py` · `molbuilder/atom_permutation.py` | `sort_by`, `SORT_KEYS`, `apply_order` — `sort_by` sets the copy's `atom_order` and refuses a remapped input; the record itself — `Permutation`, the type of the structure's `atom_order`, read from a dict by its one reader (`Permutation.from_dict`), `map_to_user_index` and `map_to_engine_index` — in `atom_permutation`, which travels with the finish (§ 5.2; `model/overview.md` § 2.2a) |
| `molbuilder/deck_record.py` | the molbuilder blocks' grammar and their one JSON reader, with `extract_engine_offset`, `extract_vibration_record`, and `extract_atom_metadata`, the ATOM-METADATA block, whose order record `atom_permutation.order_record_of` reads (`model/overview.md` § 2.2a, I5) — below `script_emit`, which writes the blocks, so the finish can read the three beside the job (§ 5.3) |
| `molbuilder/validation/spectra.py` · `validation/__init__.py` | the two kinds' checks and the dispatch (§ 3.3) |
| `molbuilder/jobset/prep.py` · `jobset/_cli.py` · `jobset/materialize.py` | the sort at prep, the phases' decks and the finish onto the stage's job; `molbuilder describe`'s kind gate; the bundle brought into each attempt |
| `molbuilder/runwrap.py` | the run wrapper — its banner names the held atoms from the deck's one spelling, and it runs each call's two report steps, which run its plan and record steps, the finish among them (`PointOfRun`, `_point_block`); `BUNDLES`, one row per bundle — `VIBRATION_BUNDLE`'s, what travels for the finish and the verbs its entry answers (§ 5.5), `PYSCF_BUNDLE`'s, what the PySCF script imports (`engines/pyscf.md` § 3) — and its doors `bundle`, `members`, `build` and `verbs`; `bundles_for`, the one list of what travels beside a deck |
| `molbuilder/web/blueprints/spectra.py` · `build.py` · `results.py` | the tab page, `/api/spectra/load` and `_loaded`; the schema, preflight and hand-over doors; the one export route, `/api/export` (`model/datafiles.md` § 5a) |
| `molbuilder/web/static/lib/inspectors/fc-sweep.js` | the sweep record's presenter on the Results tab (§ 5.9) |
| `molbuilder/web/static/spectra/viewer.js` · `lib/spectra/core.js` · `lib/inspectors/spectra.js` · `lib/spectrumchart/` · `lib/vibrationview/` · `lib/task-handover.js` · `task-setup/viewer.js` | the tab, the shared engine, the presenter, the chart, the animation, the hand-over, the rung tab that prints the commands |

### 8.2 The data flow

```mermaid
flowchart TB
  subgraph describe["describe (browser or CLI)"]
    ST["structure + frozen_atoms region<br/>(.xyz + .molstruct.json)"]
    CAT["catalogue narrowed to (engine, vibration)<br/>→ the form · → &lt;label&gt;.template.toml"]
    TJ["task.json: calculation vibration,<br/>engine, the ladder (one stage, freq)"]
  end
  subgraph prep["prep task"]
    G["validate(struct, cfg, calculation)<br/>PySCF checks #124; SIESTA checks #124; refuse"]
    SORT["SIESTA: sort a copy held-first,<br/>its deck states the order record"]
    D["spec_for(…, calculation='vibration') → prepare_deck<br/>PySCF: the script · SIESTA: the .fdf"]
  end
  subgraph run["launch task"]
    PY["PySCF script: relax → SCF → Hessian(free) →<br/>modes → strengths → thermo → the probe's nodes → .spectra.json"]
    SR["SIESTA's run of points, one job (§ 5.11):<br/>its relax call (box unticked) → its fc call,<br/>the relaxed geometry written by the plan step →<br/>SCF + 6·n_free displaced SCFs → .FC"]
  end
  SUM["the record step after the fc call (SIESTA):<br/>mb_vibration.pyz — read .FC → H_AA → vibrational_modes →<br/>invert the permutation → .spectra.json"]
  LOAD["POST /api/spectra/load → SpectraResults.from_dict<br/>+ with_ir_route + the stored motion_share summed by element<br/>+ each probed mode's probe (Probe.to_wire)<br/>+ the views asked: infrared_view_of, raman_view_of"]
  VIEW["Results tab: chart · table · animation ·<br/>electronic structure · thermochemistry"]
  ST --> G; CAT --> G; TJ --> G; G --> SORT --> D; G --> D
  D --> PY; D --> SR
  SR --> SUM; PY --> LOAD; SUM --> LOAD; LOAD --> VIEW
```

*(The sort writes no file: the copy carries its order record, each deck states it, and the finish reads it from its deck — `model/overview.md` § 2.2a.)*

### 8.3 The doors

| door | does |
|---|---|
| `GET /api/build/schema/common?calculation=vibration&surface=state` · `GET /api/build/schema/common?calculation=vibration` · `GET /api/build/schema/<engine>?calculation=vibration&surface=own` | the form schema from the catalogue narrowed to the kind: the charge and spin both engines share, their other shared settings, and each engine's own |
| `POST /api/build/preflight` | the live checks: `validate(struct, cfg, calculation="vibration")` |
| `POST /api/structure/analyze` | the charge and spin each form's vibration will carry — the one electronic state, for exactly what the form says, about the structure the viewer holds; the chemistry card shows it and fills nothing in |
| `POST /api/task-setup/handover` | render and write `<label>.template.toml`, `task.1st.json` and the structure pair for the kind into the folder the person chose, every file or none |
| `POST /api/task-setup/save` · `/prep` | write `task.json` and `job-request.json`; run `prep` for the groups picked, each one job, on a named machine — the function the terminal's `prep task` runs |
| `POST /api/spectra/load` | parse an existing `.spectra.json` into display data, with each probed mode's probe (`modes[].probe`, § 6.11 § 4) and the infrared and Raman views asked (§ 5.10 ②, § 5.11 § 10); typed errors |
| `GET /api/export` · `molbuilder jobset export` | a vibration calculation's data files and its Raman view at a laser, one zip or a folder (§ 5.11 § 10) |
| `molbuilder.postprocess` | a script's readers of the result, its data files and the views (§ 5.11 § 10) |
| `molbuilder describe / prep / launch` | the same road from a terminal (§ 2.1); the run ends with the result |
| `molbuilder jobset summarize task [--tolerance-cm1 X]` | a SIESTA displacement sweep's comparison, `<label>.fc-sweep.json` (§ 5.9) |

---

## 9. Validation status, and the tests

**Validated, with numbers:**

- the rank rule against PySCF's own analysis on free molecules (§ 4.5);
- water with its oxygen held through the whole road: three modes, three motions
  removed, every mode orthogonal to every removed pattern in the mass metric;
- the free-atom Hessian against compute-everything-and-slice, Hartree–Fock
  and DFT, with and without dispersion (§ 4.4); the wavenumber constant
  against PySCF's derivation to 1·10⁻⁹, $\sum m\lvert L\rvert^2$ at 1.00000000 on every
  path, the $d\mu/dR$ tensor layout (8.4·10⁻⁵ as emitted against 5.2·10⁻¹
  transposed), the two analytic-route corrections at 6.7·10⁻¹⁶ (§ 4.5, § 4.6);
  both rendered decks parse, import their bundle and run to exit 0 (I20);
- BDT free against BDT with both sulfurs held at one geometry (§ 11;
  [`science/normal-modes.md`](?doc=science/normal-modes.md) § 9);
- infrared at band level: water at B3LYP/def2-SVP inside the literature windows
  with bend > asymmetric > symmetric; CO₂ reproducing mutual exclusion (the
  numbers are § 11);
- the `.FC` units and the `.FCC` shape on H₂ (§ 5.4); CO₂ with its carbon
  held, listed last, on SIESTA through jobset — the held-first deck a 3-cycle
  of the input, the result back in the user order (§ 5.5).
- SIESTA's infrared from the charges (§ 5.10 ②, 2.36.0) on that CO₂: a
  field along z sees neither bend, along x neither stretch, each stretch's
  dipole change opposes the oxygens' net motion, no bend moves charge into
  or out of the free oxygens and the stretch whose oxygens move apart does;
  the stretch whose oxygens move apart reads 0.5 % of the other at
  `MeshCutoff` 150 Ry and $6.5\times10^{-8}$ (Hirshfeld) at 500 Ry — the mesh
  tells the two oxygens apart, the relaxation tolerance does not
  ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) § 7).
- **the convergence condition and the step, measured 2026-09-24** on H₂ with
  one atom held (GGA/DZP, the road end to end: an optimization calculation,
  its final frame exported from the Results tab, the vibration on the pair):

  | input geometry | largest force component on the **free** atom at the reference step (eV/Å) | $\delta$ (Å) | $\omega$ (cm⁻¹) |
  |---|---|---|---|
  | the experimental 0.741 Å, unrelaxed | 1.274 (1.274 on the held atom) | 0.0212 | 3358.0 |
  | relaxed to `MD.MaxForceTol` 0.02 eV/Å (0.7744 Å) | 0.0068 (0.011 on the held atom) | 0.0212 | 3024.4 |
  | relaxed to 0.001 eV/Å (0.7745 Å) | 0.00006 (0.004 on the held atom) | 0.0106 | 3012.1 |
  | the same | 0.00006 | 0.0212 (the default 0.04 Bohr) | 3022.3 |
  | the same | 0.00006 | 0.0423 | 3044.7 |

  The missing relaxation costs a tenth of the frequency; the tolerance, two
  wavenumbers (the held atom keeps its constraint force, which is not judged —
  R5). The one-sided constants differ by 2.4, 4.7 and 9.0 eV/Å², linearly in
  $\delta$: the bond's cubic term, which the central difference cancels (every odd
  order; its leading error is $O(\delta^2)$). The frequency drift — 10 cm⁻¹ between
  the default and its half, 22 more at its double — is **not** that $O(\delta^2)$
  signature: a Morse estimate of the bond's quartic term gives a few
  wavenumbers with the wrong power of $\delta$, so most of the drift is numerical, and
  the real-space grid (0.09 Å spacing against 0.01–0.04 Å nudges) is the usual
  suspect, not isolated here. So the plateau $\omega(\delta) \approx \omega(\delta/2)$ of
  [`science/normal-modes.md`](?doc=science/normal-modes.md) § 4b.6 C is not
  reached at the default, and a δ-only ladder cannot say why; the sweep takes
  a mesh rung beside the δ rung (§ 5.9), and the measured δ+mesh
  comparison on H₂ is not yet run. The block's asymmetry is 10⁻¹² eV/Å² throughout:
  on this axial block the off-diagonals vanish by symmetry, so it shows nothing
  here.

**Not done:** a mode-by-mode cross-check of intensities against an external
code (Gaussian, ORCA, Turbomole) — absolute intensities carry that caveat;
the reduced Hessian with a GPU mean field; and four of the design's five held systems
through the whole road — acetylene with both carbons held (the collinear
trap), NH₃ with its three hydrogens held (nothing removed), an empty held
list reproducing the free path *exactly*, and the water dimer with one
molecule held (the over-removal guard) — which exist today as rank rows
only; the δ-convergence comparison run with a mesh rung beside it
(the sweep takes one, § 5.9); mode matching across runs.

**The tests**, by what each proves:

| file | proves |
|---|---|
| `tests/spectra/test_normal_modes.py` | every row of the science acceptance table — the rank rule alone, no engine |
| `tests/test_vibration_e2e.py` | the rank gate against PySCF; the water loop (relaxation, three modes, thermo, the viewer loads it; the file states every atom's mass, `chemistry.atomic_mass`'s, and every mode's derived values, which its reader checks — red with the writer's derivation removed, and the deck refusing to run on masses other than PySCF's own); IR alone in water's windows with the route recorded; the solvated chain; frequencies unmoved by asking for IR; water with O held; the free-atom block check; the probe on the modes an explicit list names and no other. At prep alone, in `tests/data/the_deck.toml`: a list the reader cannot take refused, a setting that enters nothing said to (a pressure with atoms held, a window outside `all`), and a Hartree–Fock deck naming no functional and no grid, the warnings that say so, and its dispersion correction applied as written (§ 4.10) |
| `tests/test_pyscf_raman_outside_check_e2e.py`, on the shared water's run | the outside check of § 4.6: each stretch's stored Raman activity against the central difference of PySCF's polarizability at $\pm\delta Q$ along it, from two water vibrations made on the road at those geometries, within 3 %; the shared water's polarizability its measured mean, 0.786 Å³, within $10^{-3}$ Å³ — red with the projection doubled, a step divided twice, the unit factor dropped, or the tensor left in Bohr³ |
| `tests/test_siesta_vibration_deck.py` · `tests/test_siesta_relax_run_e2e.py` · `tests/test_siesta_vibration_e2e.py` | the force-constant deck prep writes for the `fc` phase on the road's CO₂ (O O C, the carbon held — the held-first deck a 3-cycle of the input), read as the engine reads it: the free atoms the trailing range, nothing relaxing, the start state the kind's, both charge partitions at every step; the record table of § 2.2 on a relaxation run on the road (a matching record's info line, a looser record's warning, another geometry, another level of theory or engine, the unticked offer to skip, no record accepted with a hint); the whole SIESTA road through jobset on the road's CO₂ — one run of points, its calls, index, result and notifications |
| `tests/test_siesta_vibration_e2e.py::test_the_results_tab_shows_a_siesta_vibrations_free_atoms_infrared` | the ticked SIESTA road on CO2 and then the Results tab, read against `web/spectra.md`: the free atoms' infrared shown on open — a spectrum, the IR and charge-moved columns filled, their notes naming the free atoms (2), the light and the charges, the summary saying the same, no choice of atoms anywhere; the bar holding *Light along*, *Charges* and *Active above*, a change asking nothing until *Update*, and *Update* taking the page busy fence once and redrawing the view along x (`web/spectra.md` § 2.1, § 3.2); no Raman or orbital column, no Raman boxes, and the summary saying *not requested* for the Raman — the box unticked ran no optical calls — and *not computed on this route* for the probe, no Raman or probe dot, the electronic-structure tab naming the planned projected density of states, the thermochemistry labelled vibrational-only with no pressure and its bars summing to $F_{\mathrm{vib}}$ — every hiding read from the computed style (red against the width control shown whatever the strengths, the `.spectra-phase[hidden]` guard removed, the notice's route branch removed, the RRHO labels forced) |
| `tests/spectra/test_raman.py` · `tests/test_siesta_vibration_e2e.py::test_the_raman_at_a_laser_holds_co2s_symmetry_and_exports_whole` · `::test_the_page_asks_the_raman_at_a_laser_and_exports_it` | the Raman at a laser (§ 5.11 § 10): Kramers–Kronig against a Lorentz oscillator's closed form and beside a narrow line, a run widened after it against the wider spread; on CO₂ at 633 nm, light along z, the stretch whose oxygens move together reads 0.5 % of the one whose oxygens move apart — 0.23 against 45.1 Å⁴/amu; the export, NetCDF and CSV, read back through `postprocess` and `xarray` equal to the load door's view, each source named by its sha256, nothing written into the calculation; the view and the export at a hundredth of the strongest, the together stretch inactive; the page asking the laser, its columns and summary, the share's box, and its Export |
| `tests/test_engine_offset_reaches_every_deck.py` | a vibration's force-constant deck keeping the engine's frame when its input is stated relaxed, placed by the rule otherwise — read from the `fc` phase's deck as the engine reads it; the input's relaxation record left behind while its calculation record still sets the electronic state |
| `tests/test_vibration_e2e.py` · `tests/test_displacement_sweep.py` | matching by shape on free water made on the road (atoms of unequal mass): a rank swap found, a mixed pair's overlap the mass-weighted cosine; a PySCF vibration refused by `summarize task` on the road |
| `tests/data/the_deck.toml` · `tests/test_vibration_render_gate.py` | the deck runs the science gate; an unknown engine class is refused |
| `tests/test_every_form_field_reaches_the_deck.py` | every offered parameter changes what the engine runs |
| `tests/test_spectrum_results_e2e.py` | what a real run's file holds and the load door serves, on each state a run leaves; the round trip; the free-atom invariant; a file of another version refused by that version with the way on — the result, older and later, through the load door, its data file and the optical calls' file through the script's readers — and schema 16 and `@12` read as 17 with no force constants, schema 15 and `@11` the same with no probe and refused with one, `with_masses` on each refused; the probe at the nodes on a real water (§ 6.11 § 7), its panel and table reading the served view; the water's Raman cells each its number in the door's words and its mark at a share typed in the box, the CSV's `raman_active_share_0.1`, kept through a reload, and the box cleared greyed at the default again (`web/spectra.md` § 2.1, § 3, § 7); the probed water's IR cells the same, the CSV's numbers as served beside `ir_active_share_0.1`; a share named alone for the water's export refused, its marks' place named, no laser asked (§ 5.11 § 10) |
| `tests/test_vibration_mechanics.py` · `test_vibration_mechanics_e2e.py` | a mode's mechanics and the probe's views against the science's closed forms and CODATA, and a real PySCF H₂ end to end (§ 6.11 § 7) |
| `tests/spectra/test_activity.py` · `test_motion_share.py` · `test_selection.py` · `test_methods.py` · `test_config.py` · `test_blueprint.py` | the derived classes; the element shares; the selector's four rules -- the one the script imports; the prose, its citations and the provenance rows of § 6.4, the run's Raman sentence for each step; the defaults; the page and the door's refusals, and on the carried methanol the load door's band answers (a channel no mode states answers none), a script's infrared view marked at a share, and the load door's classes at a share asked — the weakest infrared band, 6.4·10⁻³ of the strongest, inactive at a hundredth, the share said back, the file unchanged, a share outside (0, 1) a 400 |
| `tests/spectra/test_spectrumchart_*.py` · `tests/test_vibrationview_*_js.py` · `test_spectra_transition_js.py` · `test_the_viewers_follow_a_real_run_e2e.py` · `test_spectra_no_spectrum_sentence_e2e.py` · `test_task_setup_tab.py` · `test_spectrum_form_e2e.py` | the chart's maths, seal and box — the mode positions among them, several modes with an imaginary one, and the switch to heights when strengths land; the animation's maths and mount; the viewer's state; the phase indicator; the sentence where no strength is drawn; the send flow, and `dispersion = "none"` reaching the deck as no correction; the form's locks, at load and on each change, and every finding its live check returns drawn on the page |
| `tests/test_warmfiles.py` · `tests/validation/test_siesta.py` | the carry rows; the keyword table the deck is checked against |
| fixtures: `tests/fixtures/psml/` -- an input, the H, C and O pseudopotentials a live run needs; no run is saved (`process/testing.md` § 6, 2026-10-06) | |

---

## 11. Worked examples

**Water with its oxygen held — the demonstrator.** Six numbers come out of the
free atoms' 6×6 block. Three are the hydrogens swinging about the nailed-down
oxygen: kept, at RHF/STO-3G, they sit at 15.7, 19.4 and 23.7 cm⁻¹
with infrared intensities of 0.0, **62.5 and 151.5 km/mol** against 45.1 for
the real O–H stretch at 4054 cm⁻¹ (the others: 2088 at 6.0 and 4236 at 32.9)
— the two loudest bands of the "spectrum" are rotations, because turning a
polar molecule turns its dipole, and 15.7–23.7 cm⁻¹ is a real far-infrared
window where no threshold could find them — and they carry
20.1 cal/mol/K of entropy, −6.0 kcal/mol in $-TS$.
Removed: `removed_motions.count = 3`, three modes (bend, symmetric and
asymmetric stretch), every one orthogonal to every removed pattern. It runs
in a second and half its raw output is not a vibration, which is why it is the
test and the teaching case.

**BDT free and with both sulfurs held — the real case.** One RHF/STO-3G
geometry, 14 atoms. Free: $3\cdot14 - 6 = 36$ modes. Held: one surviving turn
about the S···S line (the sulfurs sit *on* it), $3\cdot12 - 1 = 35$ modes. The
ring C–H stretches agree to 0.001 cm⁻¹ between the two runs; the S–H
stretches fall by $\sqrt{\mu_{\mathrm{free}}/\mu_{\mathrm{held}}} = 0.984641$ (measured 0.984673 and
0.984664); kept, the turn is a 36th number, at
−0.93 cm⁻¹ at the minimum and **96.78 cm⁻¹ off it**, in the middle of the real
vibrations, which is why it is removed before the solve and never spotted
after ([`science/normal-modes.md`](?doc=science/normal-modes.md) §§ 1, 4.1, 9).

**CO₂ on SIESTA — the road.** § 1.4 and § 5.5: listed O O C with the carbon
held, the held-first deck a 3-cycle of the input, four modes — a degenerate
bend pair in the (x, y) plane, two stretches along z — two motions removed,
every atom reported by its own index in the user order.

**CO₂ — mutual exclusion.** A centrosymmetric molecule's infrared-active
modes are Raman-silent and vice versa. The run: 653.45 cm⁻¹ (×2) infrared
32.85 km/mol and Raman-silent; 1388.81 Raman 14.74 Å⁴/amu and infrared-silent;
2460.11 infrared 613.04 km/mol. The silent entries came back as 10⁻⁹ to 10⁻⁸
residue, which is what § 6.6's classifier exists for. With both oxygens held
the free carbon sits *on* the O···O line, the surviving turn moves nothing,
and $n_{\mathrm{rigid}} = 0$ — the trap a table of cases gets wrong.

**A molecule on a metal — the layered model, and the test the person owns.**
The discussion this work started from set out the model in three layers:

```text
             molecule                ← free
       Au atoms bonded to it         ← free (the "active" layer)
       deeper Au layers              ← held
       bulk-like Au                  ← held
```

Every Au atom stays in the quantum calculation; only the free ones enter the
Hessian. Holding the substrate makes it infinitely rigid, so the answer is
converged the way the discussion recommends: molecule only, then +1 active Au
layer, +2, +3, comparing the modes that are mostly molecular. The artifact
makes two such runs comparable by their own files — `free_atom_idxs`,
`hessian_scope`, `removed_motions` — and with three or more held atoms not on
a line nothing is removed. For a periodic slab the calculation goes to SIESTA
(§ 1.3), and the held-first sort makes any tick pattern a legal FC range
(§ 5.2).

**What the thermochemistry headline contains.** Free water, `regime = rrho`:
$G = E_{\mathrm{elec}} + \mathrm{ZPE} + H_{\mathrm{thermal}}(\text{trans} + \text{rot} + \text{vib}) - T\,S(\text{trans} + \text{rot} + \text{vib})$, from
PySCF's `thermo.thermo`, and the same at every point of the curve. Water with
its oxygen held, `regime = vibrational-only`: $G = E_{\mathrm{elec}} + \mathrm{ZPE} + U_{\mathrm{vib}} - T\,S_{\mathrm{vib}}$
— no translation, no rotation, no $pV$; the note in the file says so, and the
three removed motions carry no entropy because they are not in the sum.

---

## 12. Glossary

The physics terms — Hessian, partial Hessian, mass-weighting, stationary point,
constrained minimum, whole-body motion, rank — are
[`science/normal-modes.md`](?doc=science/normal-modes.md) § 10; SCF, DFT, CPHF
are the [`science/overview.md`](?doc=science/overview.md) glossary. The words
this document adds:

| term | meaning here |
|---|---|
| **kind** | which calculation a description asks for: `optimization`, `vibration`, `transport` |
| **description** | `task.json` plus `<label>.template.toml`: what is computed, on which engine, with which parameters and stages |
| **the pair** | a structure's `.xyz` and its `.molstruct.json` half, written together by the codec; the held set lives in the second |
| **hand-over** | the Spectrum tab rendering the template and `task.1st.json` for Task setup to finish |
| **deck** | the engine input `prep` writes: the PySCF script, the SIESTA `.fdf` |
| **dresser** | the generated function every mean field of the PySCF deck is configured by |
| **phase** | one of the tracked steps of a run, each with its flag in the file (§ 4.9) — on PySCF the script's, on SIESTA the run's calls: `relax`, `fc`, `optical` (§ 5.11) |
| **the sorted copy** · **the order record** | the structure SIESTA is given, and the `atom_order` its deck states that undoes it |
| **artifact** | `<label>.spectra.json` |
| **route** | which way a strength was obtained (`ir_route`, `raman_route`); and, in the titles of §§ 4–5, an engine's whole way to the block |
| **rung** · **ladder** · **tier** | one stage of a description, the list of them, and the coarse/medium/tight grades an optimisation's stages take; a vibration's ladder is one rung on both engines — on SIESTA one run of points (§ 5.11) — or several in a displacement sweep (§ 5.9) |
| **RRHO** | rigid-rotor harmonic-oscillator: the gas-phase thermochemistry of a free molecule — electronic, translational, rotational and vibrational sums |
| **`axis_kind`** | the structure's own statement, per axis, of `isolated`, `periodic` or `transport`; with the cell it decides which turns cost nothing |
| **Γ** | the centre of the Brillouin zone, $q = 0$: every repeated cell moving in phase — the only point this calculation computes at |

---

## 13. References

Cited by key; entries and their verification records are in
`science/references.bib`, the science
document's § 11 annotates the ones the rules rest on. Used here:
[Head1997], [LiJensen2002], [Besley2008], [Ghysels2008], [Vester2024],
[Tao2021], [QChemPHVA], [ASE2017], [Ghysels2010], [Wilson1955],
[Komornicki1979] (dipole and polarizability derivatives), [Greenler1966]
(the surface selection rule, § 4.6), [Grimme2010]
(the D3 dispersion correction), [Grimme2011] (its Becke–Johnson damping),
[Caldeweyher2019] (D4), [Sun2018], [Sun2020] (PySCF),
[Galperin2007], [Frederiksen2007] (vibrations in molecular junctions and
inelastic transport, the transport connection of § 5.6), [Gillet2013] (the
Raman tensor at a laser, complex, § 5.11 § 10), [Ochterski1999] (the reduced
mass and force constant by Gaussian's convention, § 6.11 § 3).
