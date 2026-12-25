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
(warm files, the registry of the files a run writes);
[`model/overview.md`](?doc=model/overview.md) § 2.2 (what a reorder may do);
[`science/validation.md`](?doc=science/validation.md) (the gate the kind's
checks run in); [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
(the motion toolkit — frames from these modes);
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
(the theory of averaging over the modes' motion);
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
(reading a vibration's results in Python). **Open items:** [`plans/plan.md`](?doc=plans/plan.md).

---

## 0. How to read this document

Three documents share this subject, and each owns one kind of statement:

| document | owns | read it when you want to know |
|---|---|---|
| [`science/normal-modes.md`](?doc=science/normal-modes.md) | **why** — the derivations, the rank rule for the motions that are not vibrations, stationarity, masses, the rules R1–R8 and the acceptance test | why a held-atom run reports fewer modes than $3\,N_{\mathrm{free}}$, and why that number is a rank and not a table; and, in its § 4b, both engines' workflows step by step |
| **this document** | **what and how** — what the calculation computes on each engine, what the script and the deck contain, what the result file holds, what the code must keep true | how a run works end to end, where a number in the file comes from, what to check the code against |
| [`web/spectra.md`](?doc=web/spectra.md) | **the tab** — the Spectrum tab, its *Send to Task setup*, the viewer, the chart, the animation, and how an absent number is drawn | what a person sees and clicks |

**A student** reads § 1 (the calculation in one page, with the eight rules
in one line each), § 2 (the road), § 4 and § 5 (the two routes, with
pseudocode and diagrams), then § 11 (worked examples), and takes the
science documents for the derivations. **A developer** reads § 2, § 3 (the
parameters), § 6 (the result file), § 7 (the invariants), § 8 (the pieces),
§ 9 (validation) and § 10 (the tests), and checks the code against § 7. **A
person computing with a result** reads § 6.11, part 6 (*Reading it, and
computing with it*) and the guide,
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md).

**Section numbers.** Three sections are long and split into numbered
parts: § 5.11 (one SIESTA run of calls), § 6.10 (the structure the result
states, and its data file) and § 6.11 (the vibration record).
"§ 6.11, part 4" is part 4 of § 6.11, whose heading starts "4."; a bare
"§ 4" is always this document's § 4.

**Words.** Each word this document gives a meaning of its own — *kind*,
*description*, *structure pair*, *deck*, *phase*, *call*, *stage*, *route*,
*view*, *door*, *probe*, *node* and the rest — is defined once, in the
glossary (§ 12), and in a line where it is first used.

**Commands.** A command to type is spelled as molbuilder prints it,
`molbuilder <verb> …` ([`execution/job-system.md`](?doc=execution/job-system.md)
§ 5.3). A command named inside a sentence is named by its verb alone —
`jobset prep`.

**The examples run on two real runs molbuilder ships** in its package —
what each was computed with, which of its files are carried and why, and
the example notebook that runs them are
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6.1:

- `methanol/` — **the carried methanol**, a PySCF run with nothing held;
- `CO2/` — **the carried CO₂**, a SIESTA run at a 500 Ry mesh, its carbon
  held.

**Other CO₂ runs** give some of the numbers quoted here, and each number
names its run:

- **the test suite's CO₂** — the same molecule, its carbon held, at a
  150 Ry mesh, with Raman for its two stretches only; it is made again by
  every run of the SIESTA end-to-end tests
  (`tests/test_siesta_vibration_e2e.py`), whose numbers are the tests';
- **the carried CO₂ made again**, and beside it **the same calculation
  pushed by the other Raman step** (the force-constant displacement) — both
  made by `tests/test_siesta_raman_step_e2e.py` to hold
  the Raman step's two rules (§ 5.11, part 13), their numbers in
  [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
  § 3.2b;
- **a 500 Ry CO₂ relaxed more tightly** (to 0.001 eV/Å) — an older run made
  by hand, whose numbers are kept in that chapter's § 7.

Each `>>>` example runs on copies of the two carried runs in a scratch
folder — never your projects folder — made by these lines. On a run of
your own, give the folder of the run that holds its result in place of
`methanol/01_freq/run-0`: `01_freq/run-<n>`, `run-0` after a first launch
and a new run at every launch (§ 5.11, part 6).

```python
>>> import os, shutil, tempfile
>>> from molbuilder import data_dir
>>> os.chdir(tempfile.mkdtemp())                     # a scratch folder
>>> carried = data_dir() / "examples" / "vibration-frames-run"
>>> for name in ("methanol", "CO2"):
...     _ = shutil.copytree(carried / name, name)
>>> sorted(os.listdir("."))
['CO2', 'methanol']
```

---

## 1. The calculation in one page

### 1.1 What a vibration calculation is

Near a geometry, the energy is a bowl in the atoms' displacements. Its
curvature is the **Hessian** $H$ — the second derivatives of the energy
with respect to every pair of atomic coordinates; moving one atom pushes on
the others, and that coupling is the Hessian's off-diagonal part. Divide
each entry by the square roots of the two atoms' masses and diagonalise:
each eigenvector is a **normal mode** — a pattern of atoms moving together
at one frequency — and the spectrum is the list of them. Six directions of
motion of a free molecule are not vibrations — three slides and three
turns, five for a straight molecule — and they are known before the
diagonalisation, so they are projected out first. Two more quantities ride
on the modes: how strongly each absorbs or scatters light (the
**infrared** and **Raman** strengths, from how the dipole and the
polarizability change along the mode), and the harmonic
**thermochemistry** (zero-point energy, entropy, free energy) summed over
them. The equations, step by step, are
[`science/normal-modes.md`](?doc=science/normal-modes.md) § 4b.1.

### 1.2 What holding atoms means

Hold some atoms — an anchor, a metal slab — and only the **free–free block**
$H_{AA}$ of the Hessian is diagonalised ($A$ the free atoms' coordinates):
the Hessian of the *whole* system, every held atom present in the energy,
cut down to the free atoms. A held atom does not move; its pull on the free
atoms stays. This is the partial Hessian of Head, Li & Jensen and Besley
[Head1997, LiJensen2002, Besley2008]. Three consequences, each a rule of
the science chapter
([`science/normal-modes.md`](?doc=science/normal-modes.md) § 4b.1 derives
them):

1. **Some motions of the free atoms still cost no energy** — a turn about
   one held atom, or about the line through two. How many survive is a
   **rank** computed from the geometry
   ([`science/normal-modes.md`](?doc=science/normal-modes.md) § 3.1, § 3.1a:
   six, five, three, one or zero, and why a table of cases gets two of them
   wrong), and they are projected out **before** diagonalising (R3).
2. **Stationarity is asked of the free atoms only** (R5): the held atoms
   carry the force that keeps them in place.
3. **One mass convention on every route**: isotope-averaged masses
   (H = 1.008), and modes normalised so that $\sum_k m_k \lvert L_k\rvert^2 = 1$
   with the masses in amu ($L_k$ atom $k$'s row of the mode's pattern) —
   why, and what mixing the conventions costs, is
   [`science/normal-modes.md`](?doc=science/normal-modes.md) § 3.2.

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
| infrared / Raman strengths | yes (§ 4.6) | infrared from the run's charges, the free atoms' (§ 5.10 ②); Raman from the run's optical phase (§ 5.11), at a laser the person names after the run (§ 5.11, part 10) |
| thermochemistry | full RRHO (rigid-rotor harmonic-oscillator) for a free molecule; vibrational sums with atoms held | vibrational sums |
| per-mode electronic structure | yes (§ 4.8) | no |
| a gold electrode | must be faked as a finite cluster | its natural home — and the same pseudopotentials, orbitals and k-points as the transport step (§ 5.6) |

Only *how the block is obtained* differs. Everything after it is one
function, the **one harmonic path** (`vibrational_modes`, § 4.5): both
engines hand it the same things — the block, the masses, the geometry with
its held set, and which axes of the box repeat — and it returns the modes
with the surviving whole-body motions removed. Both reach it through one
assembly, which takes the steps after it too — each mode's record, the
removed motions, the force constants, in the user order (`result_modes`,
§ 4.5). The PySCF script imports that assembly from `mb_pyscf.pyz` — a zip
of molbuilder's own modules that travels beside the script, since
molbuilder is not installed where the script runs (§ 4) — and the SIESTA
job's own last step calls it beside the run (§ 5.5). There is no second
path (R1–R4).

### 1.4 The smallest example, with real numbers

H₂ on SIESTA, its bond's force constant read from the run's `.FC` file,
$k = 41.713\ \mathrm{eV}/\text{Å}^2$, each atom 1.008 amu: with both atoms
free the one stretch is at $\sqrt{2k/m}$ = **4744 cm⁻¹** (five motions
removed — three slides and two turns); with one atom held, at
$\sqrt{k/m}$ = **3355 cm⁻¹** (two removed — the free atom swinging about
the held one). Holding one end lowers the stretch by exactly $\sqrt{2}$,
because the partner no longer recoils; both numbers are right for the
question each asks. Without R3 the two swings would be reported as two
modes near zero.
[`science/normal-modes.md`](?doc=science/normal-modes.md) § 4b.2 works
this example from the eigenvectors up; what the same bond gives relaxed and
unrelaxed is § 9.

### 1.5 The two runs the examples read

The count of point 1 of § 1.2, on the two runs molbuilder ships (§ 0):
methanol, nothing held, keeps $3\cdot6 - 6 = 12$ modes; CO₂ with its carbon
held has two free oxygens, which can turn about the carbon around the two
axes across the molecule at no cost (the turn about the molecule's own axis
moves nothing), so it keeps $3\cdot2 - 2 = 4$:

```python
>>> from molbuilder.postprocess import vibration
>>> v = vibration("methanol/01_freq/run-0")       # the run's folder
>>> len(v.modes), v.free_atom_idxs
(12, (0, 1, 2, 3, 4, 5))
>>> [round(m.frequency_cm1, 2) for m in v.modes[:3]]
[338.09, 1070.61, 1107.89]
>>> w = vibration("CO2/01_freq/run-0")
>>> w.element_symbols, w.free_atom_idxs           # atom indices from 0
(('O', 'O', 'C'), (0, 1))
>>> [round(m.frequency_cm1, 2) for m in w.modes]  # a bend pair, two stretches
[324.7, 324.7, 1244.62, 1305.31]
```

Methanol's mode 1, at 338 cm⁻¹, is the torsion about the C–O bond that
turns the hydroxyl hydrogen (73.8 % of its motion is that hydrogen's) — a
soft mode, which the examples use only to show where the harmonic picture
stops (§ 6.11, part 4); its mode 3, at 1108 cm⁻¹, is the C–O stretch.
CO₂'s mode 3, at 1245 cm⁻¹, is the **antisymmetric stretch** — one C–O
bond shortens as the other lengthens — and mode 4, at 1305 cm⁻¹, the
**symmetric stretch**, both bonds lengthening together; the two lie close
because the carbon is held, so neither stretch moves it.

---

## 2. The road — from a description to a result file

### 2.1 The whole road

```mermaid
flowchart TB
  subgraph DESCRIBE["1 · Describe"]
    direction TB
    MB["Molbuilder tab<br/>build the structure, hold atoms in the viewer,<br/>Save to project (the structure pair)"]
    SP["Spectrum tab<br/>the result cards, drawn once for both engines:<br/>Frequencies · Infrared · Raman (on SIESTA, its Raman step) ·<br/>Thermochemistry · Orbital energies along a mode (PySCF)<br/>then the engine strip and the live checks"]
    TS["Task setup<br/>the machine and the run card;<br/>Save writes task.json and job-request.json"]
    MB --> SP -->|"Send to Task setup"| TS
  end
  subgraph PREP["2 · prep task"]
    direction TB
    PP["PySCF: one script, &lt;label&gt;_01_freq.py"]
    PS["SIESTA: a copy of the structure with the held atoms first,<br/>01_freq/relax/, fc/ and optical/, one deck per phase,<br/>run-0/ opened with its own copy of the optical files"]
  end
  subgraph RUN["3 · launch task — one job"]
    direction TB
    RP["PySCF script: relax (unless stated relaxed) →<br/>equilibrium SCF → Hessian and modes →<br/>infrared and Raman → the probe's nodes"]
    R1["SIESTA relax call<br/>(unless stated relaxed)"] --> R2["fc call, then molbuilder's step after it:<br/>the modes written, the optical calls planned"]
    R2 --> R3["optical calls<br/>at ±δQ along each mode on"] --> R4["molbuilder's last step:<br/>the result written final"]
    OUT["&lt;label&gt;.spectra.json and .spectra.nc<br/>on SIESTA also &lt;label&gt;.optical.nc"]
    RP --> OUT
    R2 --> OUT
    R4 --> OUT
  end
  subgraph WAYS["4 · The ways out"]
    direction TB
    RT["Results tab<br/>it asks: the laser, the width, the light's direction,<br/>which charges, the share that marks a mode active"]
    EX["Export<br/>.spectra.nc, .optical.nc, .steps.nc,<br/>.raman.nc at a laser — or CSV"]
    PY["molbuilder.postprocess<br/>a person's script"]
    FS["a frame set<br/>frameset from-mode, or Write frame set…"] --> TR["a transport calculation<br/>on the frames"] --> RA["postprocess.reaveraged<br/>the frames averaged for another state"]
  end
  TS --> PREP
  PP --> RP
  PS --> R1
  OUT --> RT
  OUT --> EX
  OUT --> PY
  OUT --> FS
```

On SIESTA the result is written twice by molbuilder's own steps inside the
job: first right after the force-constant call, with the modes, and again,
final, once no call is left to run (§ 5.5; § 5.11, part 3); the PySCF
script writes it after every phase (§ 4.9).

A terminal walks the same road without the browser — here for a structure
pair saved as `P/structure/water.xyz` in project `P`, described as the
calculation `P/spectrum/water` (every path is from the projects folder):

```bash
molbuilder describe --structure P/structure/water.xyz \
    --bundle P/spectrum/water --engine siesta --calculation vibration --name water
# SIESTA: its ranks and the cores per rank
molbuilder jobset prep task --bundle P/spectrum/water \
    --target this --np 2 --cpus-per-task 1
# PySCF (--engine pyscf above): its threads alone -- a rank count (--np) is refused
#   molbuilder jobset prep task --bundle P/spectrum/water \
#       --target this --cpus-per-task 2
molbuilder jobset launch task --bundle P/spectrum/water \
    --mode direct --yes
```

`prep` states the launch shape — SIESTA's ranks and cores per rank, PySCF's
threads — on its line or in the job request's run card, or it refuses; a
rank count for PySCF, which runs one process, is refused too. On SIESTA
the one stage, `freq`, is one run of SIESTA calls (§ 5.11): unless the
structure is stated relaxed (*Structure is already relaxed*, § 2.2), its
relaxation runs first, inside the run — one prep, one launch. The run ends
with `<label>.spectra.json` in its folder, `01_freq/run-0/` (§ 5.5 for
SIESTA). The launch, started in the background, returns at once, and
`jobset status` follows it; there is no step after it.

A **stage** (the code's `Rung`) is one entry of a description's list of
stages, the *ladder*, each with its own settings. `describe` refuses
`--stage-strategy` for a vibration, which takes no shipped ladder: it has one
stage — on SIESTA its relaxation runs inside that stage's one run — plus
more force-constant stages only for a displacement sweep (§ 5.9), and on
SIESTA *Refine Raman* stages, which compute no force constants of their own
(§ 5.12). It refuses any engine but the two named.

### 2.2 The description: the relaxation is the person's explicit choice

A vibration is an ordinary described job: `task.json` carries
`calculation: "vibration"`, the engine, and its stages, which the kind's
entry in the kind table sets
([`engines/stages.md`](?doc=engines/stages.md)). The parameters travel in
`<label>.template.toml`, the catalogue narrowed to the kind (§ 3) —
**including the relaxation's convergence settings on both engines**, shown
and editable exactly as on the Structure-optimization tab, with the kind's
own recommended values, which are tight (§ 3.1).

**A harmonic analysis is only valid at a stationary point**, so the
relaxation is the measurement's precondition, and **whether it runs is the
person's explicit say**, never the tool's guess: one tick box on both
engines, *Structure is already relaxed* (`already_relaxed`):

| the box | what the tool does, on either engine |
|---|---|
| **unticked** (the default) | the calculation **relaxes first**, at the template's convergence settings — recommended tight, a largest remaining force of about 0.01 eV/Å — and then takes the second derivatives at the relaxed geometry. On PySCF that is Phase 0 of the one script (§ 4.2); on SIESTA it is the **`relax` call of the one run** (§ 5.11, part 1), whose last geometry the run's step before the force-constant call writes as that call's coordinates (§ 5.11, part 3) |
| **ticked** | the person states the structure is already relaxed **at this level of theory**. Nothing is relaxed; the tool measures the forces at the starting geometry and, above the template's force tolerance, **warns in plain words that the frequencies will be off** — never refuses, because the statement is the person's to make. The hint beside the box says the same before the run is paid for. A structure read back from a run enters unmoved, in the engine's frame, as every stated origin does ([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 6.0, *Every stated origin is kept*): the force minimum on the grid it was found on |

Why the warning is plain and the default is to relax: an unrelaxed
structure is the one error that looks like a result — H₂ sent through
unrelaxed is off by a tenth of its frequency, while two relaxation
tolerances differ by two wavenumbers (§ 9 holds the measurement).

**How the tool answers the ticked box with numbers**: PySCF's script checks
the forces at the input geometry (§ 4.3); on SIESTA the job's last step
reads the forces SIESTA evaluated at the force-constant run's first,
undisplaced step (§ 5.5) — both by the one rule of § 4.3, against the
template's own force tolerance; both write the number and the verdict into
the result, the viewer shows them, and above the tolerance the remedy is
one text on both engines (§ 5.5).

**The structure can carry its own evidence**, and the tool shows it where
the choice is made; with none, it accepts the statement and warns that
nothing vouches for it. A
structure pair exported from the Results tab of a finished relaxation
carries a **relaxation record**, `info.relaxation` — the run's engine, the
run it came from, its force tolerance, the largest force left on the atoms
it moved, the atoms it held, a fingerprint of the geometry it describes, and
the record in words naming its run
([`model/parse.md` § 5b.1](?doc=model/parse.md)) — beside `info.calculation`,
the level of theory the deck stated (on SIESTA), which names its run's deck
the same way. The vibration's checks
before the run read them on both engines (`check_relaxation_record`), and
every finding lands on the box's own card, so the record is displayed where
the choice is made, its run named in the same words; the Metadata pane shows
the record, its words among its fields.

| the box | the record | the finding |
|---|---|---|
| ticked | absent | the plain warning of the table above, and a **warning** that no relaxation record travels with this structure, so nothing shows it was relaxed at this calculation's level of theory — *Structure is already relaxed* stands on the person's word, and the run measures the forces at the starting geometry; a structure saved from a finished relaxation on the Results tab carries its record *(the user, 2026-12-09: "if no such meta data is detected, there should be a warning")* |
| ticked | present, for a different geometry (another frame of that run, or edited since — the fingerprint differs) | **warning**: the record does not vouch for these coordinates |
| any | edited by hand (`edited_by_hand`, a person's change on MolView's Metadata page — [`web/molview.md`](?doc=web/molview.md) § 8.4a) | an info line first: the record's values are the person's word, not the run's — then the findings below, read from those values |
| ticked | present, for these coordinates | the engine, the run it came from, the tolerance, the steps and the largest remaining force are shown. Each of these is a **warning** naming the number, the setting or the atoms: <br/>• a different engine; <br/>• a different level of theory — `info.calculation` against every setting a record compares (`contract_fields_of`: the catalogue's, [`model/parse.md`](?doc=model/parse.md) § 5b — the basis's reach, SIESTA's `PAO.EnergyShift`, among them; the k-point grid as this calculation's deck will write it; the charge and spin it will carry) — each that differs named, and **what the difference does** said after them (`sidecar.LEVEL_DIFFERENCE_DOES`): the force constants are the curvature at these coordinates, not where this calculation's settings would bring them to rest, with what was estimated from one gold–benzenedithiol–gold junction's own run whose settings differed in k-points, mesh cutoff and the basis's reach — its numbers, that the settings' own effect is not measured, and the chapter it names, with all its numbers, [`science/relaxation-to-spectrum.md`](?doc=science/relaxation-to-spectrum.md) § 4–§ 5 *(the user, 2026-12-09: "the impact as you explained here should be explained in more details (or refer to a document right on this topic with all the details and numbers)")*; <br/>• a largest force above **this calculation's** tolerance; <br/>• an atom the relaxation held left free here (§ 2.3a). <br/>Within tolerance at the same level is an info line, and so is holding more atoms than the relaxation held (§ 2.3a) |
| unticked | present, for these coordinates, within this calculation's tolerance at the same level, holding every atom the relaxation held | an info line: the record already meets this calculation's criterion, so *Structure is already relaxed* may be ticked and the relaxation skipped |
| unticked | anything else | the same facts as information; the calculation relaxes first regardless — the SIESTA run's `relax` call, the PySCF script's own Phase 0 |

Never a refusal: the record informs the person's explicit choice; it does
not make it. A PySCF run's own `_optimized.xyz` structure pair carries no
record: only the Results tab's export writes one, and nothing reads a PySCF
run's level of theory yet ([`pyscf.md`](?doc=engines/pyscf.md) § 2).

### 2.2a A structure relaxed under other settings

A force belongs to the geometry **and** to the settings that compute it —
the k-points, the mesh, the reach of the basis orbitals, the functional. A
structure relaxed under one set of settings and measured under another can
show a force at the very coordinates its relaxation left at rest. What the
tool does about it:

- **before the run**, the checks name each setting that differs between the
  structure's relaxation record and this calculation, and say what that does,
  with the measured junction's numbers of
  [`science/relaxation-to-spectrum.md`](?doc=science/relaxation-to-spectrum.md)
  § 4–§ 5 (§ 2.2, *a different level of theory*) — a warning, never a
  refusal;
- **after the run**, the result states the largest force on the free atoms
  at the reference geometry, against this calculation's tolerance (§ 5.5);
- **the force itself does not enter the force constants**: SIESTA
  subtracts the unmoved reference step's forces from every nudge's
  (`Src/ofc.f90`), and the job's last step averages the two sides of each
  nudge (§ 5.5). What it does change, where the curvature is taken, is
  [`science/relaxation-to-spectrum.md`](?doc=science/relaxation-to-spectrum.md) § 5.1–§ 5.2;
- **a frame set for transport** — the geometries a transport calculation
  computes at, one per frame — starts from frame 0, the geometry as given
  (§ 5.10 ③). Whether to relax is the person's choice, the box of § 2.2;
  what each choice does to frame 0 and to the transport's model is
  [`science/relaxation-to-spectrum.md`](?doc=science/relaxation-to-spectrum.md) § 7.

How far such a geometry is from rest, and how much that moves the
frequencies — measured and estimated on a gold–benzenedithiol–gold junction
whose relaxation used 5×5×1 k-points at 400 Ry and whose vibration used
1×1×1 at 300 Ry — is the science chapter's:
[`science/relaxation-to-spectrum.md`](?doc=science/relaxation-to-spectrum.md),
which also weighs the choices for a geometry that must not move (§ 7) and
what reaches the frames (§ 8).

### 2.3 Held atoms travel with the structure, never as a form field

Which atoms are held is a fact about the **structure**: two labels in its
`.molstruct.json` half of the codec pair
([`model/structure-annotations.md`](?doc=model/structure-annotations.md) § 2) —
`frozen_atoms`, held by every calculation that holds atoms, and
`frozen_for_spectrum`, held by the vibration alone. **A vibration holds both**:
its held set is both (`Structure.held_atoms(for_spectrum=True)`). Set them in the
viewer or load a structure that carries them; the Send button exports the model
in one read, so what is drawn held is what the calculation holds.
**Held means held through the whole run**: the PySCF
relaxation holds the same set (geomeTRIC's `$freeze` file, the optimisation
deck's own mechanism) and the Hessian is taken over the free atoms only; the
SIESTA decks list the held atoms first, write them into every call's
`Geometry.Constraints`, and nudge the free range only. No form field carries the held set: a form copy of a structure
fact could be edited into disagreement with the structure it describes. The
set is never second-guessed: nothing warns you off a choice you made on
purpose — the one finding about it is a fact the structure's own relaxation
record shows against it, an atom the relaxation held that this calculation
frees (§ 2.3a). What the run **says** about the choice is the point — the regime, the
motions removed, the Methods sentence (§ 4.10, § 6).

### 2.3a Holding more for the spectrum than for the relaxation — the labels, and the record

**The common road: one structure, labelled once** *(the user, 2026-12-09:
"this allows me to create the structure from the start before relaxation
without having to edit again after optimization … and then in the transport i
would need to remember to cite the correct structure where this edit was not
done because the frozen atoms would be different")*. A junction is built with
its electrode blocks labelled `frozen_atoms` and, from the start, the atoms the
spectrum holds **more** — everything but the molecule in the gap and a few
surface metal atoms — labelled `frozen_for_spectrum`. Its relaxation holds
`frozen_atoms` alone, every atom between the electrodes free; its relaxed
geometry, exported from the Results tab, carries both labels; the vibration,
described on it with the box ticked, holds both; and a transport calculation
cites the same structure, reading `frozen_atoms` alone. Nothing is labelled
again between the steps, and no second copy of the structure differs in what
it holds. The vibration's Hessian is taken over the smaller
region, with the rest fixed: a partial Hessian
([`science/normal-modes.md`](?doc=science/normal-modes.md) § 1). Holding more
is a choice with a cost the person weighs: the clamped neighbours stiffen the
contact modes ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.7.8).

**Each atom keeps its labels through every sort.** The SIESTA decks list the
held atoms — the union — first (the held-first order), and the result is put back
in the user order (`Structure.restored()`): each label, the two held ones among
them, rides its atoms both ways by the one remap
([`model/structure-annotations.md`](?doc=model/structure-annotations.md) § 2.1),
so after the run every label is read back on the atoms it was set on — wherever
those atoms stood, the extra held ones never assumed to come first.

**Where the person sees them.** In the viewer, `frozen_for_spectrum` is offered
beside `frozen_atoms` with what it does, its chip in a warning tone of its own
([`web/molview.md`](?doc=web/molview.md) § 6.6); a vibration's checks before the
run, Task setup's and the spectrum page's say the held set with each label's
share — *N atom(s) held (M `frozen_atoms`, K `frozen_for_spectrum`)* — and the
result's view says the same of what the run held: its *Free / frozen* row
names each label's share beside the counts, from the result's structure.

**Two stores, and neither is the other.**

| | where | written by | changed by |
|---|---|---|---|
| **`frozen_atoms`** and **`frozen_for_spectrum`** — the atoms **this calculation** holds: a vibration both, every other calculation the first alone | the structure's `regions`, the one label store ([`model/structure-annotations.md`](?doc=model/structure-annotations.md) § 2); every label lives there, and nowhere else | the person, in the viewer | the person, any time — they are what each calculation reads |
| **`held_atom_keys`** — the atoms **the relaxation** held | the structure's `info.relaxation` record ([`model/parse.md`](?doc=model/parse.md) § 5b.1), beside the relaxation's steps, forces and verdict | the relaxation run, read back from its output when the structure is exported from it | nobody — a person may edit the record on MolView's Metadata page, which stamps it `edited_by_hand`, and the check then says whose word it is |

The record is history, not a label: nothing is held because of it. It names
the atoms by element and position, never by an
index, so a reordering does not break it; changing the labels does not change
it; and its geometry fingerprint says whether the coordinates are still the
ones it describes (§ 2.2).

**The comparison** — in every vibration's checks before the run, its held set
the union of the two labels:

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

**The result states what this calculation held** (§ 6.10, part 1): its
structure carries both labels on the atoms they were set on, and the set the
Hessian held is their union — the result's held list, and the free atoms its
complement (§ 6.7). The record of what
the earlier relaxation held stays with the structure it came in on — the
result's `info` keeps none of the input's run records — so the comparison is
said in the checks before the run, above, and only there. A SIESTA run's own `relax` call
rides the result whole (`relaxation.record`, § 6.2), and it held this
calculation's set (below). A transport calculation built from the result
needs only every electrode atom among the held ([`engines/transport.md`](?doc=engines/transport.md)
§ 1.1, Step 0, *what transport asks of the held set*).

**Within one calculation the held set is one.** Every stage of a ladder is
prepared from the calculation's one structure, which its description pins
(its fingerprint, [`engines/stages.md`](?doc=engines/stages.md) § 6.3): a
structure edited after it was described is refused at prep, so every stage
of the ladder holds the same atoms and lists them in one order, and within
the run the density the `relax` call leaves, which the force-constant call
starts from, lists the atoms in the order the force-constant call does.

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
select it (`calculations`, absent = every kind — § 6.3 there). Three things
are the same narrowing of that one file, so a parameter is defined once and
rendered the same everywhere:

- the vibration template, `<label>.template.toml`;
- the Spectrum tab's form — its three parts served by the build schema
  (§ 8.3): the charge and spin both engines share, the other settings they
  share, and each engine's own;
- the item lines each deck writes.

**Three kinds of item, and how each is shown** — some settings mean the same
on both engines, some are one idea that each engine sets its own way, and
some exist on one engine only; the form says which:

| kind | the items | on the forms | in the result |
|---|---|---|---|
| **one meaning on both engines** | `already_relaxed`, `compute_ir`, `compute_raman`, `raman_modes`, `raman_freq_min_cm1`, `raman_freq_max_cm1`, `net_charge`, `spin_treatment`, `unpaired_electrons`, `temperature_K` | drawn **once**, before the engine is chosen — the charge and spin in the chemistry card, the rest under *The calculation* ([`engines/template.md`](?doc=engines/template.md) § 6.2a); one default on both engines; both routes honour each — *Raman for* is SIESTA's to apply, and on PySCF, whose sweep gives every mode at once, prep's checks and the deck say a range narrows nothing | `thermo.temperature_K` and `relaxation.already_relaxed` in both results; the routes a result took (`ir_route`, `raman_route`); the charge and spin as resolved in PySCF's `electronic_state` block — a SIESTA result does not record its deck's state |
| **one idea, each engine's own setting** | the relaxation's criteria (`geom_*` on PySCF, `relax_*` on SIESTA — two optimisers), the SCF machinery, the basis, the functional | each form shows its own | each engine's own record |
| **a capability one route has** | PySCF's probe — `es_n_homo_below`, `es_n_lumo_above`, `probe_temperature_K`, `probe_nodes` — and the gas-phase pressure `pressure_atm`; SIESTA's `fc_displacement`, its optical items (`optical_*`, § 5.11, part 9) and its Raman step (`raman_step`, `raman_step_zero_point_fraction`, § 5.11, part 9). **The probe's mode selector** — `es_mode_selection`, `es_explicit_indices`, `freq_min_cm1`, `freq_max_cm1` — is PySCF's alone: the modes the orbital probe looks at, not tied to Raman — one meaning per setting | only that engine's form | the other route's file has no switch for it in its `config`, so the viewer reads the absence **by role** and says *not computed on this route* — it never asks a person to set an item that route does not have ([`web/spectra.md`](?doc=web/spectra.md) § 9b.3) |

**The vibration-only items**:

| item | engine | what it reaches | default | note |
|---|---|---|---|---|
| `already_relaxed` | both | the person's explicit say (§ 2.2). Unticked: PySCF runs Phase 0, SIESTA's run relaxes first, its `relax` call (§ 5.11). Ticked: nothing is relaxed; the forces at the starting geometry are measured against the template's force tolerance and a plain warning says the frequencies will be off when they fail | `false` | never refused; the hint beside the box carries the same warning |
| `compute_raman` | both | PySCF: `COMPUTE_RAMAN` — the polarizability sweep (§ 4.6), every mode at once. SIESTA: the optical calls — SIESTA's optical calculation at the equilibrium and at $\pm\delta Q$ along every mode, those of the modes the stage's weights put on run (*Raman for* where `raman-order` gives no line; § 5.11, part 9; § 5.12, part 0) | `false` | the expensive one: on PySCF $6\,N_{\mathrm{free}} + 1$ extra SCFs, each with a response calculation — the one more for the polarizability at the equilibrium (§ 4.6); on SIESTA $1 + 2N$ single points with their optical calculation planned, $N$ every mode, those of the modes off left out |
| `raman_modes` | both | *Raman for*: `all` every mode, `range` the modes whose frequency lies in `raman_freq_min_cm1`–`raman_freq_max_cm1` — SIESTA's optical calls (`select_modes`); on PySCF nothing, its sweep gives every mode | `all` | live while `compute_raman` is on (`active_when`); a range is the one choice that can be made before the run, since a chemist knows where the bands are — no list of mode numbers, before there are modes to number. `range` with neither bound is refused at prep, a range stated nowhere; on PySCF `range` is said to narrow nothing |
| `raman_freq_min_cm1` · `raman_freq_max_cm1` | both | the range `range` keeps, either bound blank for none | unset | live under `range` with Raman on; with Raman on and a range asked, a minimum above the maximum is refused at prep — two ends that conflict |
| `compute_ir` | both | PySCF: `COMPUTE_IR` — dipole derivatives (§ 4.6). SIESTA: every atom's Hirshfeld and Voronoi charge at every force-constant step (`Charge.Hirshfeld`, `Charge.Voronoi`), from which the free atoms' infrared is derived after the run (§ 5.10 ②) | `true` | on PySCF nearly free when it is the only strength asked for and no atom is held, otherwise its own dipole sweep or the Raman sweep's; on SIESTA a grid integration per step, no extra SCF |
| `temperature_K` | both | the thermochemistry's temperature (§ 4.7): `THERMO_T_K` in the PySCF deck; on SIESTA the deck's `vibration` block, which the finish sums at (§ 5.3, § 5.5) | 298.15 K | greater than 0 by rule, on both engines — PySCF's thermochemistry divides by kT, and what 0 K would leave on the harmonic sums, the zero-point energy, every record carries at any temperature (`template.md` § 5.3) |
| `pressure_atm` | pyscf | `THERMO_P_ATM` — the pressure of the gas-phase translational term, which only the full RRHO regime has (PySCF, nothing held; § 4.7) | 1 atm | not on SIESTA's form: no SIESTA result has a translational term for it to enter. With atoms held it enters nothing either, and a value the person stated is **warned about**, whatever it holds — kept on the form, so the form's shape does not follow the structure; greater than 0 by rule — its entropy takes a logarithm of kT/P (`template.md` § 5.3) |
| `probe_temperature_K` | pyscf | `PROBE_TEMPERATURE_K` — the temperature of the thermal state whose nodes the probe computes at (§ 4.8, § 6.11, part 4) | 298.15 K | from 0 to 5000 K: at 0 K the state is the zero-point motion |
| `probe_nodes` | pyscf | `PROBE_NODES` — how many **nodes** the probe computes at: the geometries along a mode, placed by its thermal state's own rule, where the probe runs an SCF (§ 4.8) | 3 | 3, 5 or 7 — the counts a mode's frame set offers too, one list in the code (`OFFERED_NODES`); what each costs per mode is § 4.8's |
| `es_mode_selection` | pyscf | `ES_MODE_SELECTION` — which modes get the probe (§ 4.8) | `skip` | three choices — `skip` · `all` · `explicit`; none ranks modes by Raman activity (§ 4.8 says why) |
| `es_explicit_indices` | pyscf | the list for `explicit` — mode numbers from an earlier run of the same structure | `""` | 1-based, `"3, 7, 12"` or `"3-7, 12"`; one format, read by one reader — an atom index list's grammar, sorted, each mode once — for the deck's constant, the Methods count and the selector; text it cannot read (`"0, 2"`, `"3,,4"`) is refused at `prep`, before a deck is written |
| `freq_min_cm1` · `freq_max_cm1` | pyscf | the window `all` filters by | unset | `skip` selects nothing; ignored by `explicit` — naming a mode is saying *that one* — so the form **greys out** the window outside `all`, as it greys out the explicit list outside `explicit` — each field's `active_when` |
| `es_n_homo_below` · `es_n_lumo_above` | pyscf | the orbital window recorded at each node | 5 · 5 | record size, not cost |
| `net_charge` | both | `NetCharge` / `gto.M(charge=)` | auto | shared with every kind; resolved once by the electronic state (a stated value wins, 0 included; else the charge of the run the structure came out of; else the phosphate rule — one negative charge per nucleic-acid backbone phosphate, [`model/chemistry.md`](?doc=model/chemistry.md); [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2a) |
| `fc_displacement` | siesta | `FC.Displacement` — the nudge of the force-constant run (§ 5.3) | 0.04 Bohr (0.0212 Å) | range 0.005–0.2 Bohr; smaller pushes the force difference toward the SCF noise floor, larger picks up anharmonic terms; greater than 0 by rule — SIESTA divides each force difference by it (`ofc.f90`, `template.md` § 5.3) |
| `relax_type` · `relax_steps` · `relax_force_tol` · `relax_max_displ` | siesta | the `relax` call's driver, step cap, force tolerance and largest step (§ 5.11, part 9) — the same items the optimization kind shows; the driver offers the three relaxers only, CG · Broyden · FIRE (`offered`, [`template.md`](?doc=engines/template.md) § 6.3a): `none` relaxes nothing | the kind's **recommended** values are the tight tier: Broyden, 100 steps, **0.01 eV/Å**, 0.02 Å (`recommended = { vibration = … }` in the catalogue, [`engines/template.md`](?doc=engines/template.md) § 6.3a) | editable like every other item; the tolerance is also the yardstick the job's last step judges the reference geometry by (§ 5.5) |
| `write_hs` | siesta | `SaveHS` — every call's `<label>.HSX`, the Hamiltonian and overlap at the end of each SCF | the kind's **recommended** value is **off** (`recommended = { vibration = false }`); SIESTA's own and every other kind's is on | nothing of a vibration reads an `.HSX`: the force-constant call's holds the last geometry it nudged (SIESTA writes it after every step, `final_H_f_stress.F`), an optical call's a structure pushed along a mode — 53 MB a call on a 312-atom gold junction, 6.4 GB over 121 optical calls, which a warm relaunch copies again (§ 5.11, part 6). On, the relax call's is the relaxed structure's, for bands or DOS without another SCF |
| `geom_gmax` · `geom_grms` · `geom_dmax` · `geom_drms` · `geom_etol` · `geom_max_steps` | pyscf | Phase 0's geomeTRIC criteria (§ 4.2) — the optimization kind's own items | the kind's **recommended** values are the tight tier: `geom_gmax` **2·10⁻⁴ Eh/Bohr** (0.010 eV/Å), `geom_grms` 1·10⁻⁴, `geom_dmax` 1·10⁻³ Å, `geom_drms` 5·10⁻⁴ Å, `geom_etol` 1·10⁻⁶ Eh, 100 steps | the general default stays the medium tier for an optimization; the vibration kind recommends tight because a frequency deserves a real stationary point |

**Its tiers — the optical cutoff, coarse to tight** *(the person,
2026-12-06)*. A SIESTA vibration's pair carries its own tiers
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3,
`presets`): `coarse` / `medium` / `tight` set the *Optical spectrum cutoff*
to 5 / 10 / 20 eV — the junction's ladder
([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.1a) — and nothing else. The cutoff touches only the polarizability and
the Raman strengths, never the frequencies, the modes or the infrared, so it
is the one setting a vibration grades; its relaxation is the kind's
recommendation above, the optimization's tight tier, whichever tier a stage
takes, and Task setup never offers a vibration a relaxation's coarse tier
([`tuning.md`](?doc=engines/tuning.md) § 4). The cutoff's default, 20 eV, is
the tight tier. A fresh SIESTA vibration's stage table starts with the
cutoff's column ([`stages.md`](?doc=engines/stages.md) § 1.3), greyed on a
row that runs with *Compute Raman* off
([`web/task-setup.md`](?doc=web/task-setup.md) § 5). **On a molecule, a stage
takes a tier above its gap** — the person's choice: its pairs start at the
gap, and a cutoff below it counts none; CO₂'s, 8.4 eV, lies above the coarse
tier's 5 eV ([`vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.1a). **Above the gap is not enough: the window must hold a transition
the light's direction drives** *(the Sol run of 2026-12-18,
`molbuilder-proof/spectrum/CO2`; [`raman.md`](?doc=engines/raman.md) R17)*.
CO₂'s pairs from 8.4 to 10 eV are its π→π\* transitions, which only light
along the molecule's axis drives; with the light across it (*Light along*
(0, 0, 1), the molecule along x) the medium tier saw no absorption — ε₂ about
3×10⁻¹⁰, an f-sum of 0 in every call — and every Raman strength was about
zero. A CO₂ stage takes the tight tier, or light along its axis. A PySCF vibration's polarizability sweep has no
cutoff to grade, and it has no tiers. A later stage that takes the first
stage's modes over and runs only the Raman points at a finer tier is § 5.12's
design, *Refine Raman*.

**Where each item sits on the form — by the result it is for**
([`engines/template.md`](?doc=engines/template.md) § 6.2a). The vibration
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
outside *A fraction of each mode's zero-point amplitude*; PySCF's probe — its temperature, its
nodes and its orbital window — under `skip`, its list outside `explicit`, its window
outside `all`. prep's checks say a value given there enters nothing.

Every other setting keeps its `group`'s card — *Run profile*, *Convergence
targets*, *Compute & budget*, *Output files* — the shared ones drawn once
(`net_charge`, `spin_treatment`, `unpaired_electrons` in *Run profile*, in
the chemistry card; `verbose_comments`, `write_molwatch_log` in *Output
files*, with the results under *The calculation*), each engine's own under
its name (*SIESTA · Run profile*). Nothing about a
setting's value changes with its card: the template, the description and
every deck stay as they are. `group` still decides that the run-card
settings stay off this form.

**The engine is not an item.** Which program runs a described job is the
description's `engine` (`task.json`), chosen on the Spectrum tab's engine
strip the way the Structure-optimization tab chooses it, carried by
*Send to Task setup*, refused by `describe` for anything but the two engines.
There is no `engine` form item: the engine is not a parameter of the deck.

> **The electronic state is inherited, and a PySCF vibration is restricted**
> (the catalogue's `offered` table for `spin_treatment`): a vibration built
> from a relaxed structure defaults to that relaxation's charge and spin, and
> a difference is warned; a PySCF vibration offers `restricted` alone —
> restricted-open has no analytic ROHF/ROKS Hessian to take, and
> unrestricted waits for the result to hold two spin channels (its orbital
> block is written one channel wide)
> ([`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md)
> §§ 2a.2, 2a.3).

**The items the vibration shares with the optimization kind** are the
catalogue's ordinary rows, selected into the vibration template with the
kind's defaults; those one row serves on both engines (the charge and spin,
the output switches) are drawn once, in the parts both engines share
(above). They are:

- the method, functional, basis, spin treatment and count, dispersion and
  density fitting;
- the implicit solvent (`solvent`, PCM — included in full only on the
  frequencies-only route, § 4.6);
- the SCF machinery;
- the geometry-convergence criteria (the `geom_gmax` family, whose values
  for this kind are the tight tier, the row above);
- the relaxation's workflow settings — `on_nonconvergence`,
  `geom_max_steps`, `geom_continue_retries`, `write_trajectory`,
  `write_molwatch_log`, `save_initial_xyz`, `save_optimized_xyz` (§ 4.2 says
  what each does here);
- the execution settings (threads, memory, GPU, `mpi_np`).

**Why infrared is on by default and Raman off, on both engines** — one
meaning and one default on both, so a description reads the same whichever
engine runs it. The infrared is the cheap result on both: PySCF's analytic
derivative adds about 14 % to the Hessian when no atom is held (§ 4.6's
table), SIESTA's charges a grid integration per step; with atoms held PySCF
takes the dipole at small pushes of each free atom instead, 6 whole-system
SCFs per free atom, and prep's checks say how many before the run (§ 3.3).
Raman is the expensive one on both: PySCF's polarizability sweep, SIESTA's
optical calls. **Ticked, Raman is for every mode on both engines** —
*Raman for* starts at *All modes* — so ticking it alone gives the same
result whichever engine runs; a frequency range is SIESTA's way to spend
less, chosen from chemistry before any calculation. A frequencies-only run
turns both off; a solvated PySCF run must (§ 4.6). What each setting means
to its engine is [`engines/pyscf.md`](?doc=engines/pyscf.md) and
[`engines/siesta.md`](?doc=engines/siesta.md); the SCF settings reach every
mean field the PySCF script builds through two generated functions, the
*dresser* (§ 4.1).

**Items the kind does NOT show, and why:**

- `restart` for the force-constant call — SIESTA's start state there is
  fixed by the kind (§ 5.3); the `relax` call's `restart` is shown, on the
  stage's row in Task setup, because that call reads it (§ 5.3); the PySCF
  script keeps no restart state;
- a held-set field — the structure carries it (§ 2.3);
- **a "how many layers should move" question** — the structure already
  carries the answer, and comparing two depths of held atoms is two
  structures and two runs (§ 11). The tool computes what it is given and
  asks nothing new.

### 3.2 The honesty gate

A form that shows a setting the calculation ignores is a lie.
`tests/test_every_form_field_reaches_the_deck.py` prepares the deck once per
offered parameter with a different, legal value and requires what the engine
runs to change; a parameter whose effect is real and elsewhere sits on an
explicit list beside it, each row naming why. The kind validator refuses by name
what the deck cannot honour (`validation/spectra.py`).

### 3.3 What the person is told before paying for the run

The live checks on the Spectrum tab and the checks `prep` runs before it
writes a deck — its *settings gate* — are one function,
`validation.validate(struct, cfg, calculation="vibration")`. It hands the
engine's settings to that engine's checks (`spectra_render_checks` for
PySCF, `siesta_vibration_checks` for SIESTA) and **refuses any other
engine's settings by name**: an empty list of findings would read as
*checked, nothing found*, the silent skip
[`science/validation.md`](?doc=science/validation.md) forbids.

Both engines' checks say, from the one rank rule, how many atoms are held,
how many whole-body motions survive and will be removed, and how many modes
will be reported (R7) — counted on the axes the engine computes with
([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md)
§ 2.1; on PySCF a cluster's, whatever the structure's), so the count is the
one the script removes and its Methods paragraph states. On the carried CO₂
the count reads *Holding 1 atom(s) leaves 2 whole-body motion(s) of the
free atoms that cost no energy (a turn about the held atoms). They are not
vibrations: they are removed before diagonalising, so 4 modes will be
reported, not 6, and the count removed is recorded with the results* —
§ 5.8 runs the checks on it. **Both refuse, by one check each, what no
run could compute**: held indices that are none of the structure's atoms,
and a structure whose every atom is held — *every atom is held: a vibration
needs at least one free atom -- with all 2 held, nothing moves and no mode
would be reported* — before a deck exists, rather than a run that relaxes,
then stops at its Hessian with no mode to report and a Methods paragraph
counting none (R6). **Such a refusal is said alone**, on both engines:
nothing describing the run it refuses — its frozen set, its whole-body
motions, its cost — comes before it.

PySCF's checks add the finite-difference checks and the cost of what was
ticked — the probe's as § 4.8 counts it, a listed mode number the run does
not have named —
stated from what the code does (R8); the parity of the electron count is
the electronic state's, asked for every engine. SIESTA's checks are § 5.8.
**A structure with a repeating axis is computed as an isolated cluster on
PySCF, and the check says so** — PySCF builds a molecule in free space, so
the periodicity is not respected. A note, not a refusal: the script removes
the whole-body motions of the cluster it computes, so the result agrees with
itself, and whether a cluster is what the person means is theirs to judge.

---

## 4. The PySCF route — the generated script, phase by phase

The deck is a Python script that `prep` generates
(`pyscf/vibration_deck.py`, from the blocks in `pyscf/vibration_emitters.py`,
through the seam every deck uses,
[`execution/script-preparation.md`](?doc=execution/script-preparation.md)
§ 4). It runs in the PySCF environment, `molbuilder-pySCF`, where molbuilder
is not installed; every rule of molbuilder's it needs — the relaxation, the
Hessian rule, the one harmonic path, the thermochemistry, the strengths, the
structure the result states, the result's writer, the mode selector and the
probe — travels beside it in `mb_pyscf.pyz`, a zip of molbuilder's own
modules, and is imported from there, never copied in as text
([`engines/pyscf.md`](?doc=engines/pyscf.md) § 3 lists the few lines the
script does write out). The script's work comes in numbered blocks, Phase 0
to Phase 4 — the words its own printed lines use — each closing one or two
of the result's tracked phases (§ 4.9). It writes `<label>.spectra.json`
beside itself after every phase.

### 4.1 The script, top to bottom

The phases in the order the script runs them — it writes the result after
each one, so the viewer follows the run (§ 4.9):

```mermaid
flowchart TD
  C["the script's constants, from the description,<br/>and the rules it imports from mb_pyscf.pyz"] --> W0["first write of &lt;label&gt;.spectra.json:<br/>every phase empty, or not requested"]
  W0 --> Q0{"structure stated relaxed?"}
  Q0 -->|"no"| P0["Phase 0 · relaxation<br/>geomeTRIC on the free atoms,<br/>the file written after every step"]
  Q0 -->|"yes"| P1
  P0 --> P1["Phase 1 · the equilibrium SCF<br/>orbital energies and the HOMO,<br/>and, when stated relaxed, the force check on the free atoms"]
  P1 --> P2["Phase 2 · the Hessian over the free atoms<br/>(infrared alone, nothing held: dμ/dR from the same solve)<br/>→ the one harmonic path → modes, force constants,<br/>thermochemistry"]
  P2 --> Q3{"Phase 3 · strengths left?"}
  Q3 -->|"Raman asked"| R["each free coordinate pushed ±0.005 Å:<br/>polarizability and dipole at every point →<br/>Raman activities and infrared intensities,<br/>then α once more at the equilibrium"]
  Q3 -->|"infrared, not given by Phase 2"| I["each free coordinate pushed ±0.005 Å:<br/>the dipole at every point → intensities"]
  Q3 -->|"none"| P4
  R --> P4
  I --> P4
  P4["Phase 4 · the probe<br/>an SCF at each node of each selected mode"] --> E["the last write, and the summary printed"]
```

The same script as pseudocode, every name it uses:

```text
# constants from the description: JOB, ATOMS, ELEMENTS, N_ATOMS, FROZEN_INDICES_USER
# (the held set as the structure gave it) → FROZEN_ATOM_IDXS / FREE_ATOM_IDXS
# (free_atoms, § 4.5),
# AXIS_KIND (the axes gto.M computes on: a cluster's, cell.engine_axis_kinds),
# ALREADY_RELAXED, the _GEOM_* criteria and _ON_NONCONVERGENCE (the optimization
# deck's names, `pyscf.layout`), THERMO_T_K, THERMO_P_ATM, COMPUTE_IR,
# COMPUTE_RAMAN, SWEEP_STEP_ANG, PROBE_TEMPERATURE_K, PROBE_NODES,
# ES_MODE_SELECTION, ...
# from mb_pyscf.pyz, imported as _mb_<name>: relax, criteria_unmet_words,
# homo_index, mo_window,
# dipole_derivatives, orbital_match, as_numpy, equilibrium_structure,
# free_atoms, result_modes, probe_state, probe_rule, mode_over_atoms, displaced,
# outermost_move_ang, outer_nodes_words, node_words, imaginary_probe_words,
# projected_on_mode, atom_words, signed_omega, thermo_temperatures, thermo_grid,
# vibrational_only_thermo, ir_strength_km_mol,
# write_spectra_payload, finite_or_none, SpectraResults,
# ModeElectronicStructure, equilibrium_block, relaxation_block, thermo_block,
# judged_force, not_stationary_words, hessian_scope_of,
# select_modes, listed_modes, stop_if_past_wall,
# wall_deadline, stamp, AtomIndexMap, MolwatchEmitter, StructureCodec, and
# the constants module — each from its one home; the one list of the
# vibration's own (the head's thread and GPU set-up: engines/pyscf.md § 3)

mol = gto.M(atoms = EVERY atom, held ones included; basis, charge, spin, ...)
_mb_configure_scf / _mb_configure_theory   # the generated dressers (§ 4.3)
state = SpectraResults(schema_version=SCHEMA_VERSION, engine='pyscf', phases empty, ...).to_dict(); write the result

# Phase 0 — relaxation (§ 4.2)
if not ALREADY_RELAXED:
    mol = geomeTRIC(build_mf(mol), freeze = FROZEN_ATOM_IDXS).run()   # the free atoms relax,
                                   # each step's force judged by judged_force (§ 4.3)
COORDS_EQ_ANG = mol.atom_coords(unit='Angstrom')                     # the Hessian's geometry

# Phase 1 — the equilibrium SCF (§ 4.3)
mf = build_mf(COORDS_EQ_ANG).run();  E_eq, MO_ENERGIES_EQ, HOMO_IDX
if ALREADY_RELAXED:
    judged_force(gradient, N_ATOMS, FREE, _GEOM_GMAX)   # R5: max|F| over the free atoms ≤ _GEOM_GMAX,
                                                        # else warns with the numbers, never refuses

# Phase 2 — the Hessian and the one harmonic path (§ 4.4, § 4.5)
HESSIAN_SCOPE = hessian_scope_of(FROZEN_ATOM_IDXS)   # 'free' with atoms held, else 'all' -- asked once
mf_for_hess = mf, or one rebuild: on the CPU without density fitting when atoms are held,
              on the CPU when gpu4pyscf takes no Hessian of this SCF's class
HESS, DMU_DR, IR_ROUTE = dipole_derivatives(mf_for_hess, FREE_ATOM_IDXS,
                                            hessian_scope=HESSIAN_SCOPE,
                                            compute_ir=COMPUTE_IR, compute_raman=COMPUTE_RAMAN,
                                            repair=...)   # the Hessian over that scope; the route (§ 4.6)
state['hessian_scope'] = HESSIAN_SCOPE
modes = result_modes(HESS, MASSES_AMU, COORDS_EQ_ANG, FROZEN_ATOM_IDXS, axis_kind,
                     species=ELEMENTS)
                                   # the one path and the steps after it, the SIESTA finish's too (§ 4.5);
                                   # cell= is optional and omitted: an isolated molecule; the labels
                                   # as PySCF is handed them, for the degenerate sets
state['modes'], state['removed_motions'] = modes.modes, modes.removed_motions
state['hessian_eh_per_bohr2'] = modes.hessian_eh_per_bohr2   # the force constants, as handed to the path (§ 6.2)
state['degenerate_sets'] = modes.degenerate_sets             # the modes of one frequency (§ 4.5)
NORM_MODES_CANONICAL = modes.eigenvectors_canonical          # what Phase 3 projects onto

# thermochemistry (§ 4.7)
state['thermo'] = RRHO (nothing held, at signed_omega(modes.eigenvalues))
                | vibrational sums above E_eq (atoms held), headline + grid

# Phase 3 — intensities (§ 4.6), one displaced-point sweep for both
Raman: for each free Cartesian coordinate, ±SWEEP_STEP_ANG: SCF + analytic polarizability
       (and the dipole, read for free) → dα/dR, dμ/dR → per-mode activities and intensities;
       then one more at the equilibrium → equilibrium.polarizability_ang3, in Å³ (§ 6.4)
IR alone: analytic dμ/dR from the Hessian's own response (no atom held), else the same sweep
          reading the dipole alone

# Phase 4 — per-mode electronic structure (§ 4.8)
for each selected mode: an SCF at each node of its thermal state at PROBE_TEMPERATURE_K
  (three by default, σ(T) the mode's spread at T, § 4.8), node 0 the equilibrium's
  → the orbital window around HOMO/LUMO at each (mo_window; a node's held to the
  equilibrium's length -- cut to it, or, cut short at the basis's top, padded
  with null), and each orbital's match across the geometries; a node that
  fails is recorded

write the result; print the summary
```

*(Every name above is explained in § 4.2–§ 4.10; a first reading can skip the
listing and return to it.)* Every mean field the script builds — at the
equilibrium, at each pushed geometry, in the relaxation — is configured by
the same two generated functions, the *dresser*
([`engines/pyscf.md`](?doc=engines/pyscf.md) § 7a), so no SCF setting is
spelled twice.

### 4.2 Phase 0 — the relaxation, the measurement's precondition

`geomeTRIC` runs in-process before the equilibrium SCF, on the free atoms,
with the held set written to its `$freeze` constraints file exactly as the
optimisation deck does. It is a **tracked phase**: `phase_relaxation` goes
`empty → running → complete`, and every step writes the result with the step
count and the current largest force, so the viewer's relaxation row shows
the force falling while geomeTRIC works — often the longest part of the run.
When it ends, the phase records `relaxation.converged`, the force judged by
§ 4.3's rule at the geometry it reached, with the same over every atom beside
it (`max_force_all_atoms_eh_bohr`); geomeTRIC's own verdict, on all of its
criteria, is what decides the policy below.

What the phase honours from the description:

- the convergence criteria — `geom_gmax`, `geom_grms`, `geom_dmax`,
  `geom_drms`, `geom_etol`, `geom_max_steps`, the tight tier at the kind's
  recommendation (§ 3.1);
- `on_nonconvergence` — **this** is the phase that policy governs, through
  the one relaxation function the optimisation deck relaxes with
  ([`pyscf.md` § 3](?doc=engines/pyscf.md)), which asks geomeTRIC whether
  it converged rather than assuming it:
  - `halt` stops the run before the Hessian;
  - `continue` re-enters from the geometry reached, up to the retry budget;
  - `proceed` takes that geometry, with a warning that geomeTRIC's
    criteria were not met — in the sentence the relaxation's stop and its
    other warnings open with (`relax_policy.criteria_unmet_words`: *the
    relaxation did not meet geomeTRIC's criteria in 1 step*, *in 40
    steps*) — beside `converged`, the judged force's verdict above. The warning names those criteria alone — geomeTRIC may stop on
    its displacement or energy criteria with the force within `geom_gmax` —
    and only where the judged force is above it too does it go on, in the
    words of § 4.3's check: *…kept the geometry it reached, and the geometry
    the frequencies are taken at is not a stationary point …*;
- `write_trajectory` — geomeTRIC's streaming XYZ;
- `write_molwatch_log` — the same live-watch hooks the optimisation deck
  emits;
- `save_initial_xyz` / `save_optimized_xyz` — `<job>_initial.xyz` and
  `<job>_optimized.xyz`, written as **pairs**, geometry plus
  `.molstruct.json`, through the codec: a bare `.xyz` carries no labels, no
  cell and no identity.

The optimizer is geomeTRIC, the engine's one
([`pyscf.md`](?doc=engines/pyscf.md) § 3).

**Point-group symmetry** (`symmetry`) is off for the relaxation, as it is for
every displaced point (§ 4.6, § 4.8): a geometry step leaves the point group. It is
turned on again at the geometry the relaxation reached, for the equilibrium
SCF, and PySCF uses the group it finds there (its own detection,
`gto.Mole._build_symmetry`, which moves no atom) — a lower one if the
relaxation broke a symmetry by more than PySCF's tolerance. The Hessian keeps
it where it is taken from that SCF; a mean field the script rebuilds for the
Hessian (§ 4.4: atoms held under density fitting, or a Hessian moved off the
GPU) is built without it, and gpu4pyscf's SCF uses no point group at all (its
`scf/hf.py` has none) — the results are the same, only without the group's
saving. Said as information, never refused *(the user, 2026-12-04: "Relax
without, Hessian with"; "Fix the words")*.

`already_relaxed = true` skips the optimiser, and the phase is **`not
requested`** from the first write, as on SIESTA (§ 4.9): nothing was relaxed
here; the gradient check of § 4.3 carries the number the assertion is judged
by. Which atoms to hold for the spectrum against the relaxation that made
the geometry — more is information, fewer a warning — is § 2.3a's table.

**The geometry in the file is the geometry the Hessian is taken at** —
`COORDS_EQ_ANG`, rebound by this phase — so the eigenvectors and the
coordinates of the result's `structure` (§ 6.10, part 1) belong to the same geometry.

### 4.3 Phase 1 — the equilibrium SCF, and the check on the geometry

One whole-system SCF at `COORDS_EQ_ANG`, the held atoms present, on the mean
field the dresser configured (chkfile written; built on gpu4pyscf's class when
the GPU probe at the run's start found the device
([`engines/pyscf.md`](?doc=engines/pyscf.md) § 2a); `newton()` when
`scf_soscf` is on). It **halts unconditionally**
on non-convergence: this density feeds the Hessian, every intensity and the
thermochemistry, so no policy makes it optional. The stop is an error, as
every SCF of the script that must converge stops with one naming it — a
pushed point by its atom as every message names one
(`structure.atom_words`): *the SCF of atom index 2 (H) pushed +x did not
converge* — so the progress log closes with the error and the run reads
*failed* with that reason
([`engines/pyscf.md`](?doc=engines/pyscf.md) § 3: a `SystemExit` would
close it as a clean end). Which SCF it is, is held in the script's words
(`_MB_WORDS`) and handed to the build by its keyword, so a rewording
changes nothing the same-calculation reading compares
([`execution/job-request.md`](?doc=execution/job-request.md) § 6).

It records the **equilibrium block**: `scf_energy_eh` (the SCF's return value,
stored as is), `mo_energies_eh` (a non-finite entry written as null by
`spectra.results.finite_or_none`) and `homo_idx` (derived by `homo_index`:
the highest index with occupancy above 0.5 of the restricted reference's
`mo_occ` — a vibration runs restricted references only, § 3.1 — an index
the level diagram and the gap are drawn around, where one off would look
like another answer rather than an error, which is why it is a function the
deck imports, so one implementation runs and is tested), plus the masses
the modes are weighted by, `masses_amu`; the geometry is the structure's,
below.

**The stationarity check (R5)** runs when `already_relaxed` is ticked. It
takes the SCF's nuclear gradient and judges the largest absolute force
component **over the free atoms** against the template's own `geom_gmax` —
2·10⁻⁴ Eh/Bohr at the kind's recommendation; within it when it is at most
that. It is the one rule both routes judge by (§ 2.2), one function
(`spectra.results.judged_force`, imported from `mb_pyscf.pyz`, which the
relaxation's every step asks too): SIESTA's finish judges the same quantity
against `relax_force_tol` (§ 5.5). Above it, the run warns in the words
both routes say it in (`results.not_stationary_words`: the force and the
criterion, each in Eₕ/bohr as every page spells it, `units.UNIT_ON_A_PAGE`
— *the largest force on the free atoms is … Eₕ/bohr against this
calculation's largest-force criterion (geom_gmax) of … Eₕ/bohr* —
and that *the frequencies are the curvature at this point, not at the
minimum, and will be off*), says it carries on, and names the way on
(`nonstationary_remedy`). It records, each key saying its unit:

- `relaxation.max_force_eh_bohr`, the judged force, and
  `max_force_all_atoms_eh_bohr`, the same over every atom;
- `relaxation.converged`, the verdict: the judged force within this
  calculation's criterion. The relaxation phase sets the same keys from the
  forces at the geometry it reached (§ 4.2), and SIESTA's finish from its
  reference step (§ 5.5), so each means one thing on every route.

**Why the free atoms alone**: a held atom keeps the force that holds it in
place, so a check over every atom warns on a correct constrained minimum.
Measured on 2026-09-22 on five held-atom minima, each relaxed to the deck's
own criterion, such a check warned on four. Two of them, in Eh/Bohr: water
with its O and one H held reads 3.35·10⁻² over all atoms against 7.01·10⁻⁵
on its free H; CO₂ with both O held, 7.2·10⁻² against 3.9·10⁻¹⁴ on its free
C.

**The structure the result states** (`structure`, § 6.10, part 1) is built at the
equilibrium write: the geometry the Hessian is taken at, with the labels,
box and notes the structure came with applied whole
(`equilibrium_structure`, imported from `mb_pyscf.pyz`; § 6.10, part 1 says
how).

### 4.4 Phase 2 — the Hessian over the free atoms

**The rule**: when atoms are held, the second derivatives are computed **for
the free atoms only**. No setting chooses this — holding atoms is what asks
for it — and the run states which way it went (R8, § 1.2):

- `hessian_scope` — `'free'` with atoms held; `'all'` with none held, the
  Hessian then the whole molecule's;
- `n_atoms_in_hessian` — how many atoms the Hessian covers;
- `hessian_density_fit` — whether its mean field used density fitting
  (below).

**Who decides what.** Whether atoms are held — the scope — is decided once
per run, by the one decider both routes and the reader ask
(`spectra.results.hessian_scope_of`): the script asks it once, as
`HESSIAN_SCOPE`, and the mean field below, the Hessian and the record all
read that answer. The Hessian itself has one producer,
`spectra/pyscf_vibration.dipole_derivatives(mf, free_atom_idxs, *, hessian_scope, compute_ir, compute_raman, repair)`,
which the deck imports: it computes the Hessian over the scope it is handed
and decides the infrared's route with it (§ 4.6) — when the analytic route
runs, it returns $d\mu/dR$ beside the Hessian; otherwise the route the
sweep will take, or none. ``repair`` is the PySCF env's one repair command,
said when the analytic route's package is missing. The mean field it is
handed is the SCF's own, or rebuilt once, before the call — the one
statement of which mean field, its reasons the first limit below:

```text
HESSIAN_SCOPE = hessian_scope_of(FROZEN_ATOM_IDXS)            # asked once
mf_h = mf                                                     # the SCF's own, unless
if HESSIAN_SCOPE == 'free' and mf is on the GPU or density fitted:
    mf_h = rebuild(COORDS_EQ_ANG, on the CPU, density_fit = False)
elif on a GPU whose gpu4pyscf takes no Hessian of this SCF's class:
    mf_h = rebuild(COORDS_EQ_ANG, on the CPU)

if HESSIAN_SCOPE == 'free':
    hobj  = mf_h.Hessian()
    H_AA  = hobj.hess_elec(atmlst = FREE) + hobj.hess_nuc(mol, atmlst = FREE)
            + hobj.get_dispersion()[FREE, FREE]               # kernel(atmlst=) adds this term FULL-SIZE
    H = zeros(N, N, 3, 3);  H[FREE, FREE] = H_AA              # the block is numbered by POSITION in the
                                                              # list passed, not by the atom's index, so it
                                                              # is placed back by index; held rows stay
                                                              # zero and are never read
    route = 'finite-difference' if IR is asked else 'none'    # the analytic dμ/dR route takes no atom list
else:
    IR alone asked → pyscf.prop.infrared: Hessian + dμ/dR from ONE response solve (§ 4.6),
                     route 'analytic' -- where the env lacks it, or it fails, said and
                     as below
    otherwise      → mf_h.Hessian().kernel(), route 'finite-difference' if IR is asked
                     (the sweep computes it) else 'none'
```

**Two limits of PySCF shape the reduced route**, each found by measurement:

1. PySCF 2.14's density-fitted Hessian class fails when it is given a list
   of atoms (`pyscf/df/hessian/rhf.py`, `_partial_hess_ejk`: a shape
   mismatch). So the reduced route rebuilds a plain mean field, without
   density fitting, and records `hessian_density_fit = false`. gpu4pyscf's
   Hessian takes no list either — its `hess_elec` asserts the list is
   every atom (gpu4pyscf 1.8.1, `hessian/rhf.py`) — so that mean field is
   the CPU's, on a GPU run too: one rebuild, whatever else is asked.
2. `kernel(atmlst=)` adds the dispersion term for every atom, not only the
   listed ones. So the three pieces — electronic, nuclear, dispersion — are
   summed by hand over the free atoms.

**How close the reduced block is to the full one** — measured against
computing the whole Hessian and keeping its free–free block:

- Hartree–Fock: within **1·10⁻⁸ Hartree/Bohr²**;
- DFT: within **7.5·10⁻⁶** at grid level 4 (1.5·10⁻⁵ at level 3) — about
  0.03 cm⁻¹ on a stretch.

The DFT difference lies entirely in the coupled-perturbed part — the
orbitals' response to the nuclei's moves; the rest agrees to 6·10⁻¹⁴, and
the solver's cycle cap does not change the figure. Its cause: PySCF
multiplies the response's convergence tolerance by the number of atoms in a
batch (`pyscf/hessian/rhf.py`, `solve_mo1`: `conv_tol_cpscf` times the
batch's atoms), so the full calculation, with more atoms per batch,
converges more loosely than the reduced one. `tests/test_vibration_e2e.py`
holds both agreements, with and without a dispersion correction.

**On a GPU** with nothing held, a check before the Hessian asks whether
gpu4pyscf covers the Hessian for this kind of SCF; if it does not, the mean
field is rebuilt on the CPU for this phase — one extra SCF. Either way the
mean field is rebuilt at most once, and the run prints what it rebuilt. Run on an RTX 3060 Ti (gpu4pyscf 1.8.1, B3LYP/def2-SVP, water;
`tests/test_vibration_e2e.py`): with its oxygen held, the run relaxes and
takes its SCFs on the GPU, says *rebuilding the mean field for the Hessian
on the CPU without density fitting*, and reports its three modes; with
nothing held, gpu4pyscf takes the Hessian of `RKS` and the Hessian runs on
the GPU, density fitted, with nothing rebuilt.

**What the reduced calculation saves** — read from PySCF's own code
(`pyscf/hessian/rhf.py`, `rks.py`, version 2.14), not from a timing. The
last column is a 300-atom system with 50 atoms free:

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

So the pieces that take the most *time* — the response equations and the
two-electron derivative contractions — shrink with the free atoms: on a
300-atom system with 250 held they cost about a sixth of the whole
Hessian's, the table's last column. They do not cost what a 50-atom system
would: each still works in the whole 300-atom system's basis. The
exchange–correlation derivative matrices do not shrink:
PySCF builds them for every atom, whatever list it is given, and at a few
hundred atoms their size is what stops the run. **So the PySCF route is for
molecules of tens of atoms**, or for a method without a functional
(Hartree–Fock has no such term); a junction of hundreds of atoms goes to
the SIESTA route (§ 5.7).

### 4.5 The one harmonic path

`spectra/normal_modes.py::vibrational_modes(hessian, masses, positions, held, axis_kind, cell)`
— run inside the PySCF script from `mb_pyscf.pyz` and beside the run by the SIESTA finish (§ 5.5),
both through the one assembly below —
is the only place modes are made. In order: take the free–free block; divide
by $\sqrt{m_i m_j}$ per 3×3; build the surviving whole-body motions with
`rigid_motions` (three slides, the turns the lattice permits, then only the
combinations that leave every held atom in place, then only those that move a
free atom — the rank of [`science/normal-modes.md`](?doc=science/normal-modes.md)
§ 3.1, tolerance 10⁻³ Å per unit motion); diagonalise in the **complement** of
those motions in the mass-weighted metric; return $3\,N_{\mathrm{free}} - n_{\mathrm{rigid}}$
eigenvalues (ascending; negative = imaginary), the modes in the canonical
normalisation $\sum m_k \lvert L_k\rvert^2 = 1$ (amu), and the removed patterns.

**The free atoms, one function.** `molbuilder/atom_permutation.py::free_atoms(n_atoms, held)`
— every atom not held, ascending, a held index that is no atom refused by
the map doors' one bounds check (`checked_indices`,
[`model/overview.md`](?doc=model/overview.md) § 2.2a) — is an atom-order
fact, the held-first order's tail (§ 5.2), so it lives beside the sort keys
and the order record, in the module both bundles carry. It is the list
everything above is taken over: the path's block, masses and
whole-body motions, and the count said before a run (`mode_count`); the
rows of a result's modes, removed motions and force constants (the assembly
below); the PySCF script's frozen mask (§ 4.1), whose list its Hessian,
infrared and Raman derivatives are taken over, so each derivative's rows
meet the modes' rows atom for atom; the SIESTA finish's analysis (§ 5.5);
and, before a SIESTA run, the held-first sort's free tail and the
force-constant deck's `FC.First`..`FC.Last` (§ 5.2, § 5.3). No caller on
the vibration path lists the free atoms itself. The one other spelling is
the relaxation record's force over the free atoms
(`parse.contract.force_figures`, [`model/parse.md`](?doc=model/parse.md)
§ 5b.1), which reads any engine's output and takes a held index beyond the
frame as its file states it — foreign input read, never refused — so it
does not ask this refusing function. Its size of a force is the engines'
own convention, the largest absolute Cartesian component
([`model/parse.md`](?doc=model/parse.md) § 5b.1), the one a vibration's
geometry is judged by (`results.judged_force`, § 4.3, § 5.5):
written twice, a step's frame there and a force table here, because the
record reader falls back to the engine's own `Max` lines where a step's
block is cut short and travels in the SIESTA finish's bundle alone, while
the judge travels in both.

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
result records what was removed (`removed_motions.count`, `patterns`), so a
reader can see the difference between $3\,N_{\mathrm{free}}$ and `len(modes)` (R7).

**The steps after it, from one assembly both routes call.**
`spectra/results.py::result_modes(hessian, masses_amu, positions_ang, held, axis_kind, cell=None, permutation=None, *, species)`
— `species` each atom's label as the engine is handed it — runs this path and takes every step after it that the result stores: each
mode's sign by the rule below, in the user order (`normal_modes.signs_fixed`),
its wavenumber by the conversion above (`normal_modes.frequencies_cm1`),
its imaginary flag (`vibration.is_imaginary`, § 6.11, part 2), its display
form (`normal_modes.display_form`) and its record (`ModeData`, the strengths
and the probe left to the later phases); the removed motions; and the force
constants as § 6.2 states them (`normal_modes.free_block`). Where the block
was computed in a sorted copy — SIESTA's held-first deck (§ 5.2) —
`permutation` is the copy's order record, and every row goes back to the
user order through its one inversion (I7). In the code's order:

```text
λ, L, patterns = vibrational_modes(hessian, masses_amu, positions_ang, held, axis_kind, cell)
                                         # every per-atom input in the block's order
free = free_atoms(n_atoms, held)         # the block's own rows of the free atoms
sets = degenerate_sets(L, masses_amu, positions_ang, held, axis_kind, cell, species=species)
                                         # the modes of one frequency, by the structure's symmetry
                                         #   (below): which modes an operation mixes does not depend
                                         #   on the order the atoms are listed in
L, free_atom_idxs = map_rows_to_user_order(permutation, L, free)    # no record: the block's order is the user's
L      = signs_fixed(L)                  # each mode's sign, in the user order (below)
patterns          = map_rows_to_user_order(permutation, patterns, free)
ν      = frequencies_cm1(λ)
modes  = ModeData(k + 1, ν_k, canonical L_k, display display_form(L)_k,
                  has_imag is_imaginary(ν_k), no strength, no probe)   for each k
removed_motions      = {count: len(patterns), patterns}
hessian_eh_per_bohr2 = free_block(hessian, the free rows in the user order)          # both atom axes
degenerate_sets      = degenerate_set_rows(sets, ν)        # each set's modes, mean frequency, spread
return ResultModes(modes, removed_motions, hessian_eh_per_bohr2, free_atom_idxs,
                   eigenvalues λ, eigenvectors_canonical L, degenerate_sets)
```

The first three fields and the last are what each route stores, under the
result's own keys (§ 6.2). The fourth, `free_atom_idxs` — the free atoms'
user indices, ascending, which the rows of the modes, the removed motions
and the force constants follow — is the SIESTA finish's to store; the PySCF
script states the same list from its first write, its frozen mask asking
the same function (`free_atoms`, above). The fifth and sixth are what the
PySCF script reads after it — the eigenvalues, whose signed square roots
its full RRHO takes (§ 4.7), and the canonical modes as one array, which
its infrared and Raman project onto (§ 4.6). The PySCF script's Phase 2,
once its Hessian is computed (§ 4.4), is this one call, imported from
`mb_pyscf.pyz`, and the writes of the four it stores; the SIESTA finish's
analysis calls it beside the job (§ 5.5).
Neither route assembles a mode, the removed motions or the force constants
itself.

**Each mode's sign, one rule** *(the user, 2026-12-03: "you can make the
rule such that the direction of vibration is more consistent")*. An eigenvector is fixed only up to its sign —
$\mathbf L$ and $-\mathbf L$ are one motion, half a period apart — and a
diagonalisation returns either: left to it, the last digits of a run turn a
mode over, and with it every signed number taken along it — a bond's change
per unit $Q$, a level's slope and coupling, which node or snapshot stands at
$+Q$ (§ 6.11). The assembly fixes it, `normal_modes.signs_fixed(modes)`:
**of each mode's Cartesian components, atom by atom in the user order, x, y,
z, the first whose size is within 1 % of the largest is positive**. The 1 %
(`normal_modes.SIGN_TIE_RTOL`) makes the components a symmetry makes equal
count as equal where the numbers do not quite — the carried methanol's
mirrored hydrogens differ by 4·10⁻⁵ of the largest, the carried CO₂'s two
oxygens by 4·10⁻³ at its 500 Ry mesh — so where two such components are
opposite (the CO₂'s symmetric stretch; the methanol's mirrored hydrogens in
its modes 4 and 9) the first in the person's order decides, never the
numerical noise: listing the other oxygen first states that stretch the
other way. A re-make moves a component by about 10⁻⁸ of the largest (two
makes of the carried methanol), far from the 1 %.

**What it fixes, and what it does not.** It fixes each mode's direction
within one calculation and its re-makes: one block states one sign in
whatever order it was computed — SIESTA's held-first route is put back in
the user order before the rule — and the path's other caller,
`modes_of_block` (below), applies it too. It does not make one motion point
the same way in another calculation: another mass, method, geometry or atom
order changes a mode's components, and where its leading components are nearly
equal and of opposite sign, a change that reorders them states the mode
the other way — the carried methanol's C–O
stretch is decided between three hydrogens within 0.1 % of each other, and
with ¹³C its hydroxyl hydrogen leads, the stretch stated the other way
(overlap −0.98 with the result's, each mode a unit vector in its own
masses' metric, $\sqrt{m}\,\mathbf L$). To compare a signed number across
calculations, match the modes by that overlap and turn each by its sign
first — where each overlap is near ±1; modes that share a frequency are
matched as a set, the one set turned onto the other by the orthogonal part
of their overlap block (`aligned_to`, § 6.11, part 6); modes whose motion
the change of masses mixed (CD₃OD's modes 4, 5 and 8 against the result's)
are matched one to one, their overlaps — 0.53 to 0.73 — saying the motion
itself changed. Two limits: a mesh coarser than
the carried CO₂'s may break a symmetry by more than 1 %, and then the mesh,
not the order, picks the leading component — the same on every re-make of
that deck, but for a break of about 1 % itself, where the noise picks; and
within a degenerate set (below) the turn among the set stays the
eigensolver's — the set is marked, and a person turns it as they need
(§ 6.11, part 6).

**Modes of one frequency — the degenerate sets, by the structure's
symmetry** *(the user, 2026-12-03: "mark them as "degenerated" with the
paired mode so that when we need special treatment in either polarized or
non-polarized situation we can always do some customized process (our api
should support such combination). the mark can be a separate list/table in
the data")*. Where a structure is symmetric, some of its modes share one
frequency — a bend pair of a linear molecule, the pairs of a threefold axis,
the triples of a tetrahedron — and any turn of such a set is as much its
modes as the one the eigensolver returned: each member's direction, its
dipole change's direction and its polarizability change are the turn's,
only the set's own totals are not. Which modes form a set is read **from the
structure, never from how close their frequencies came out**:
`normal_modes.degenerate_sets(modes, masses, positions, held, axis_kind, cell=None, *, species)`
—

1. **the structure's operations**: every rotation or reflection $R$, with
   whatever translation it takes, that puts each atom on an atom of the
   same species and mass — the species the label the engine is handed,
   since two labels of one element (`Au1`, `Au2`) may carry different basis
   sets or pseudopotentials ([`model/chemistry.md`](?doc=model/chemistry.md)
   § 3) — so where two labels carry the same basis, the modes they would
   pair are not read as one set: one label for atoms the calculation treats
   alike — and an isotope breaks the symmetry it breaks — held atoms on held
   atoms, every atom within
   `normal_modes.SYMMETRY_TOL_ANG` (0.01 Å) of its image, by the nearest
   image along an axis that repeats, whose lattice $R$ must map onto
   itself — each repeating cell vector within 0.01 Å of a whole-number
   combination of them, so a hexagonal Au(111) cell keeps its threefold
   axis. No centre is assumed: a molecule written across a cell face, or a
   free layer that repeats, has its operations whatever the cell's wrap,
   and a screw or a glide is found as its rotation with its translation.
   Each candidate is fixed by where it puts one atom of the free atoms'
   rarest kind and the vectors to its two nearest neighbours not in line
   (their periodic images among them) — another atom of that kind, two of
   its neighbours at the same distances within twice the tolerance and
   as far apart within four times it, in either handedness — and, where
   every atom then lies within five times the tolerance of an image,
   fitted again to every atom's image — and the repeating cell vectors' —
   before it is judged at the tolerance, so a
   relaxation's leftover in two atoms is not carried, magnified, onto the
   far ones: the six operations of a pyramid in a hexagonal cell, centred
   or written across a face, are found with every atom 2·10⁻³ Å off. A
   structure with no other operation than the identity has no set;
2. **how each operation acts on the modes**: $D_{kl}(R) = \sum_{A\
   \text{free}} m_A\,\mathbf L_{k,\pi(A)}\cdot R\,\mathbf L_{l,A}$, $\pi$ the
   atom map $R$ makes — the overlap, in the mass metric, of mode $k$ with
   mode $l$ carried by the operation;
3. **the sets**: two modes are of one set where some operation mixes them,
   $\lvert D_{kl}\rvert$ above `normal_modes.SET_MIXING` (0.2) — the sets
   are the groups so joined, two modes or more, each listed by its modes'
   numbers.

Why a mixing, and why 0.2: modes of different symmetry are never mixed by
an operation, $D_{kl} = 0$ but for the run's noise; within a set of $d$
modes, Schur's orthogonality puts some operation's mixing of any part of
the set with the rest at $1/\sqrt d$ or more — 0.71 for a pair, 0.58 for a
triple, 0.45 for five, the largest set a point group has. A repeating
structure, its lattice's translations among its operations, can make larger
sets, past 25 members of which the bound falls below 0.2 (0.18 for 32): the
rule joins such a set through its members each operation mixes by more,
and on spring models with force constants across the cell — a 64-atom
silicon cell (sets of 3, 4, 6, 12 and 32), an eight-atom one and a gold(111)
slab with its top two layers free — its sets are the groups of equal
eigenvalues exactly. Measured on six
runs: the noise across sets at most 0.054 (SIESTA's ethane at 300 Ry),
0.004 (the carried CO₂) and 0.001 (PySCF's NH₃, CH₄ and CH₃CN); every
relaxed structure within 2.2·10⁻⁴ Å of its images on SIESTA's mesh and
1.0·10⁻⁶ Å on PySCF. Why not a frequency
tolerance: PySCF splits a set by at most 0.1 cm⁻¹ (NH₃'s stretch pair;
CH₃CN's soft bend pair at 380 cm⁻¹ by 0.005), but SIESTA's mesh, which
keeps a threefold axis only roughly, splits ethane's pairs by up to
3.4 cm⁻¹ at its default 300 Ry — more than the 2.1 cm⁻¹ between its two
single C–H stretches, which are no set. Where the mesh mixed two sets of
other symmetry — ethane's two deformation pairs, one even and one odd
under its inversion and 0.18 cm⁻¹ apart once its force constants are made
symmetric, their members interleaved within 3.2 cm⁻¹ and two of them mixed
nearly half and half across the two symmetries — the four are one set,
said with their spread: this calculation does not tell them apart. So the
frequencies enter only through how the noise mixed the modes: a set of
other symmetries merges only where modes of them lie within the noise of
each other. Likewise where the force constants themselves break the
structure's symmetry far beyond a calculation's noise — one spring 3 %
stiffer in the suite's pyramid of springs — the modes they mix are one
set, said with their spread. A linear molecule's operations are its finite
ones that act on the bends — the quarter turns about its axis, the mirrors
through and across it and the inversion — each taken as built, since a fit
to atoms on one line cannot fix a turn about it.

Each set is stated with its modes' numbers, its mean frequency and its
spread — highest less lowest — as a table of its own beside the modes
(`degenerate_sets`, § 6.2), derived and checked on read (§ 6.6). The
modes are unchanged by it: the turn the eigensolver chose is stored, and
a person turns a set (`with_set_turned`) or lines two calculations' sets up
(`aligned_to`) as § 6.11, part 6 says.

The gate this rests on: the rank rule reproduces PySCF's own
`harmonic_analysis` on free molecules — water, CO₂, HF, methane at
RHF/STO-3G: eigenvalues to 1·10⁻⁸ relative, wavenumbers to 1·10⁻⁴ cm⁻¹,
water's and HF's vectors to 1·10⁻⁶ in the mass metric (methane's degenerate
sets compared by frequency only).

**The block is kept, and the path runs on it again** (§ 6.11, part 9,
item 3). Each route writes into the result the
free–free block it handed this function — `hessian_eh_per_bohr2`, § 6.2:
SIESTA's symmetrised central differences (§ 5.5), PySCF's analytic block as
PySCF returned it, whose symmetric part the function takes itself (it
symmetrises the mass-weighted block before diagonalising, so a block and its
symmetric part give one answer). The same function then runs twice more on
the stored block, and nowhere else, through `normal_modes.modes_of_block`,
which fixes each mode's sign by the rule above: the result's reader, at the
result's own masses, to check that the stored modes are the block's
(§ 6.6); and `Vibration.with_masses`, at masses a person gives (§ 6.11,
part 6). The path
does not depend on the order the atoms are listed in — listing them in
another order permutes the block's rows and columns, the masses and the
geometry, and gives the same frequencies and the same pattern on each atom
up to its sign, which the rule above then fixes in the user order — so the
block a SIESTA finish diagonalised in its held-first order (§ 5.2) and the
same block put back in the user order give one set of modes, signs
included.

### 4.6 Phase 3 — infrared and Raman strengths

> **PCM reaches one route.** PySCF's PCM Hessian solves under equilibrium solvation and
> adds the solvent's own second derivative (`with_solvent.hess`); the deck's
> other routes are built without it — the held-atom Hessian
> (`hess_elec(atmlst=)` + `hess_nuc`), the analytic IR block, and Raman's
> polarizability loop. So the solvent is included in full only in the
> frequencies of a structure with no atoms held, with IR and Raman off. Held
> atoms, IR or Raman beside a solvent are said as a warning naming each and
> what turns it off, and the run goes as set — every SCF solvated, those
> routes without the solvent's response: nothing here stops a calculation.
> **SMD and ddCOSMO are not offered**: PySCF's SMD
> needs a solvent library its build here was compiled without, and ddCOSMO has
> no Hessian in PySCF at all.

**The two stored numbers.** An infrared band is strong when the vibration
moves charge, a Raman band when it changes the polarizability. The result
stores, per mode:

- `ir_intensity_km_mol` $= 42.2561\,\lvert d\mu/dQ\rvert^2$ km/mol, with
  $d\mu/dQ = \sum_{k,\alpha} (d\mu/dR_{k\alpha})\,L_{k\alpha}$ the
  dipole's change along the mode — $\mu$ in Debye, $Q$ in amu½·Å, $L$ the
  mode's canonical pattern (§ 4.5), projected by the one rule
  (`vibration.projected_on_mode`, § 6.11, part 2);
- `raman_activity_a4_amu` $= 45\,a'^2 + 7\,\gamma'^2$ Å⁴/amu, Placzek's
  activity of the polarizability's change along the mode,
  $\alpha' = d\alpha/dQ$ (a 3×3 tensor projected the same way): $a'$ the
  change of its mean, $\gamma'^2$ of its anisotropy;
- `polarizability_derivative_ang2_per_amu12` — on PySCF, $\alpha'$ itself,
  its nine components in Å³ per amu½·Å: what every polarized Raman number
  is computed from, the activity Placzek's invariant of it (§ 6.3).

Where 42.2561 and its form along one light direction come from is
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 2.3; Placzek's two invariants, written out,
[`science/normal-modes.md`](?doc=science/normal-modes.md) § 4a.1; and why
both hold only for modes normalised in amu,
[`science/normal-modes.md`](?doc=science/normal-modes.md) § 3.2.

**Three ways to obtain $d\mu/dR$, and what each costs** (measured on
NH₃ at PBE0/6-31G; the analytic and finite-difference tensors agree to
0.02 %, so the choice is cost, not accuracy):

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
`ir_fd_step_ang` when a difference ran.

**Asking for intensities must not move the frequencies**, so the analytic
route carries two corrections, both measured:

- it is handed the SCF's own `mf.Hessian()` — PySCF's infrared module builds
  one without density fitting, which on a density-fitted SCF differs by
  7.2·10⁻⁵ Hartree/Bohr², 0.11 cm⁻¹;
- the dispersion Hessian is added back — the module leaves it out:
  7.2·10⁻⁴ Hartree/Bohr², **3.7 cm⁻¹ on every frequency** of a B3LYP-D3BJ
  run.

With both, the Hessian matches the no-infrared path to 3.6·10⁻¹² (density
fitting) and 5.7·10⁻¹² (dispersion), and to 6.7·10⁻¹⁶ on the corrected
script; and it still costs one response solve — a later timing of the
corrected script, 14.8 s against 14.4 s for the Hessian alone, 3 % more
where the table's measurement read 14 %. The tensor's layout is measured
too: the
emitted $d\mu/dR$ matches the finite-difference one to 8.4·10⁻⁵, so its
axes are in the right order (read transposed, it would differ by 0.52).

**Raman** has one route: the static polarizability is analytic
(`pyscf.prop.polarizability`, coupled-perturbed; the polarizability points run
**without density fitting** because the module has no DF implementation) at
each displaced geometry, and its **derivative** is a central difference over
the free Cartesian coordinates at ±`SWEEP_STEP_ANG` = 0.005 Å. PySCF reports the
polarizability in atomic units (Bohr³), so each mode's $d\alpha/dQ$ is made
Å³ per amu½·Å once, by $(\mathrm{Bohr}/\text{Å})^3$ (`BOHR_ANGSTROM`, the
constants module), and stored so; the activity, Placzek's invariant of it,
is then genuine Å⁴/amu — the factor $(\mathrm{Bohr}/\text{Å})^6 \approx
0.021959$ on the square — comparable to Gaussian's and ORCA's activity
columns: without it the spectrum's shape is right and every absolute
activity is about 45.5× too large. The run records the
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

**What the file keeps, and how it is used — held or free.** With no atom
held, the molecule is a gas and tumbles, so the infrared is the
conventional average over orientations; with atoms held, it is anchored —
rigid, its orientation to the light fixed — so a peak answers one direction
of the light more than another, and that is a real result:

1. **What PySCF computes.** Whichever route above ran, the deck holds
   `DMU_DR`: the derivative of the whole system's dipole with respect to
   every free atom's Cartesian coordinates, in D/Å — each free atom moved,
   every electron answering, the held atoms' electrons among them, their
   nuclei fixed (§ 4.4). It projects that on each mode's canonical pattern,
   normalised in amu (§ 4.5):

   $$
   \frac{d\mu}{dQ_n} = \sum_{k\ \text{free},\ \alpha} \frac{d\mu}{dR_{k,\alpha}}\, L^{\mathrm{canonical}}_{k,\alpha,n}
   $$

   (a 3-vector, in D/(Å·amu½))

   This vector is the mode's **transition dipole** up to a constant: in the
   harmonic picture the fundamental's transition dipole is
   $(d\mu/dQ_n)\sqrt{\hbar/2\omega_n}$ [Wilson1955], and light whose field points along
   the unit vector $\hat e$ is absorbed at a rate proportional to the square of its
   projection, $(\hat e\cdot d\mu/dQ_n)^2$.

2. **What the file keeps.** For every mode, two things computed from the
   one vector:
   - `ir_intensity_km_mol` — the stored number above, the **average over
     orientations** a tumbling molecule takes: the number Gaussian, ORCA
     and the literature report;
   - `dipole_derivative_d_per_ang_amu12` — **the vector itself**, its three
     components x, y, z (§ 6.2): what every direction is computed
     from.

3. **How the page uses them — by whether the result holds atoms**
   (`spectra.infrared.orientation_of`, the same rule as SIESTA's,
   [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
   § 2.3):
   - **nothing held — a free molecule**, the gas phase: it tumbles, and the
     page shows the file's `ir_intensity_km_mol`, the orientation average,
     with no choice of direction; a script's `postprocess.infrared_view`
     gives the same numbers;
   - **atoms held — a molecule anchored to a cluster standing for a surface
     or a junction**: the page asks the infrared view (the one function the
     page and a script's `postprocess.infrared_view` share) for the strength
     along the light's direction $\hat e$ the person picks (x, y, z or any
     vector, z by default), computed from the stored vector; that
     strength's mean over x, y and z is the stored average — one vector
     read two ways
     ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
     § 2.3 derives both).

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

5. **Which modes are active.** Held or free, each mode carries its
   channel's **mark** beside its number: *active* when its strength is
   above a **share** of the strongest real mode's in that **channel** (the
   infrared, or the Raman) — a ten-thousandth by default, or what the
   person asks. A stored activity class (`ir_active`, `raman_active`,
   `activity_class`) is that verdict at the default share; the page, the
   views and a script judge again at the share a person asks, without
   touching the file (`postprocess.activity_classes(modes, activity_share=)`). The
   rule, one for both channels and both engines, is § 6.6's.

**On the carried methanol** (§ 0) — Raman on, so the infrared rode the
Raman sweep (`ir_route` `finite-difference`); mode 3, the C–O stretch, its
dipole change almost all along y; the molecule's polarizability at its
geometry; the view along no direction, nothing being held, with its rule
said in words (`cut`: the strength above which a mode is active, and the
widest gap between neighbouring strengths, in decades on a log scale —
reported, never deciding, § 6.6). The same classes at another share are
§ 6.6's example:

```python
>>> import json
>>> from molbuilder.postprocess import infrared_view
>>> d = json.load(open("methanol/01_freq/run-0/methanol.spectra.json"))
>>> d["ir_route"], d["ir_fd_step_ang"], d["raman_route"], d["raman_fd_step_ang"]
('finite-difference', 0.005, 'finite-difference', 0.005)
>>> for m in d["modes"][:4]:        # km/mol, Å⁴/amu, the classes stored at the default share
...     print(m["index_1based"], round(m["frequency_cm1"], 2), round(m["ir_intensity_km_mol"], 3),
...           round(m["raman_activity_a4_amu"], 3), m["activity_class"])
1 338.09 123.887 3.676 both
2 1070.61 89.513 1.079 both
3 1107.89 38.979 6.039 both
4 1171.79 0.795 6.184 both
>>> [round(x, 4) + 0.0 for x in d["modes"][2]["dipole_derivative_d_per_ang_amu12"]]   # mode 3's dμ/dQ; + 0.0 prints a zero by symmetry unsigned
[0.0027, 0.9604, 0.0]
>>> [[round(x, 4) + 0.0 for x in row] for row in d["equilibrium"]["polarizability_ang3"]]   # Å³
[[2.4351, -0.158, 0.0], [-0.158, 2.5733, 0.0], [0.0, 0.0, 2.1731]]
>>> view = infrared_view("methanol/01_freq/run-0")     # nothing held: the orientation average
>>> view.orientation, round(view.modes[2].intensity_km_mol, 3)
('free', 38.979)
>>> view.cut["words"]
'IR-active above 0.0124 km/mol, a ten-thousandth of the strongest; no gap of 2 decades separates the strengths (the widest, 0.5 decades, between 26.4 and 7.55 km/mol)'
```

**What is validated** (§ 9): band-level — water at B3LYP/def2-SVP in the
literature windows with the right ordering; CO₂ reproducing the mutual
exclusion of a centrosymmetric molecule; the Raman activities against
PySCF's own polarizability at pushed geometries, below.

**The outside check of the Raman activities.** Without it, nothing would
hold PySCF's Raman numbers to anything computed another way: a doubling of
the projection would pass every end-to-end test, ratios and orderings
unmoved by a factor on every mode. The
other way is SIESTA's rule
([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.2): PySCF's polarizability at the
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
  3×3 in Å³ (how it is computed, § 6.4): the molecule's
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
- **The tolerance, from the science**
  ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
  § 3.2b): the two derivatives differ by each one's curve term,
  $(d/\ell)^2/6$ — $d$ the push of the most-moving atom, $\ell$ the length
  over which the polarizability's slope changes — at either push under
  0.2 % in an activity, by the curve measured there — and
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
default, plus the headline T). Both regimes' grids are built by one
assembly, `normal_modes.thermo_grid`, over the grid's one list of keys
(`THERMO_GRID_KEYS`: the temperatures, `zpe_eh`, `u_vib_eh`, `h_eh`,
`s_eh_k`, `g_eh`) — the vibrational-only one through
`vibrational_thermo_grid`, PySCF's full RRHO in its script, imported from
`mb_pyscf.pyz` — each temperature's row read by those names, never by
position, a row naming other keys refused — and the headline is a row of it
(`thermo_block`). On SIESTA no total energy is reported, so `h_eh` and `g_eh`
there are the vibrational contributions alone, above an electronic minimum
taken as zero; the file's `note` says so. The deck computes, the viewer draws;
the viewer derives nothing — its electronic reference is the file's own
equilibrium energy, and zero where the route carries none
([`web/spectra.md`](?doc=web/spectra.md) § 3, which labels each regime).

**What the vibrational-only numbers are good for, and where they stop.** They are the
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
the lowest contact modes besides (§ 2.3a). **No pressure enters** any of them
— only the gas-phase translational term takes one — so a vibrational-only
result records `pressure_atm: null`, on both engines. The file's `note` says
this beside the numbers, on both engines and in both regimes: what they are
good for and where they stop — the entropy's caveat in one wording,
`normal_modes.LOW_MODES_CAVEAT` — and, for a vibrational-only answer, why it
is one — on SIESTA, that its route hands in the force constants alone and
carries no electronic energy; on PySCF, atoms held, or a free molecule whose
full RRHO PySCF could not give.
**Near 0 K** every sum is the zero-point energy: the thermal energy and the
entropy go to zero and the ZPE does not, which is what `vibrational_thermo`
returns at $T \le 0$; the item itself starts at 1 K, because the free
molecule's translational entropy has no value at 0 K.

On the carried runs (§ 0) — the methanol's full RRHO at its 300 K and
1 atm, its six whole-body motions removed; the CO₂'s vibrational sums alone,
with no pressure, two motions removed:

```python
>>> import json
>>> t = json.load(open("methanol/01_freq/run-0/methanol.spectra.json"))["thermo"]
>>> t["regime"], t["temperature_K"], t["pressure_atm"], round(t["zpe_eh"], 5), t["n_modes"], t["n_rigid_removed"]
('rrho', 300.0, 1.0, 0.05102, 12, 6)
>>> c = json.load(open("CO2/01_freq/run-0/CO2.spectra.json"))["thermo"]
>>> c["regime"], c["temperature_K"], c["pressure_atm"], round(c["zpe_eh"], 6), c["n_rigid_removed"]
('vibrational-only', 298.15, None, 0.007289, 2)
```

### 4.8 Phase 4 — the electronic structure along a mode

**The probe** computes, for each selected mode, the orbital energies at a
few geometries along the mode — its **nodes** — and records how they move.
The nodes are those of the mode's **thermal state** at the probe's
temperature, `probe_temperature_K`: at temperature $T$ the mode's coordinate
$Q$ is spread with the width $\sigma(T) = Q_{\mathrm{zp}}\sqrt{\coth(\hbar\omega/2k_BT)}$
($Q_{\mathrm{zp}}$ the zero-point amplitude, § 6.3), and the
**Gauss–Hermite rule** places `probe_nodes` points and weights so that a
weighted sum over them gives the state's average of any polynomial in $Q$
up to degree $2m - 1$ for $m$ nodes — three by default; the places and
weights of three, five and seven are
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.1's table. The nodes and weights come from the one rule a frame set's are made
by (`vibration.probe_rule`), each geometry from the one displacement rule,
$R_0 + Q\,L$ (`vibration.displaced`, a held atom's row zero). **Nodes are
counted in one order**: the record lists the middle node first — index 0,
the equilibrium — then each pair, and a message counts from 1, so the
equilibrium is *node 1 of 3*. The middle node is the equilibrium SCF the
script already ran, so a mode costs **two SCFs** at three nodes, four at
five, six at seven. At each node the script records the orbital window
`[HOMO − es_n_homo_below, LUMO + es_n_lumo_above]` around that geometry's
own HOMO, the SCF energy, and which equilibrium orbital each of the window's
orbitals overlaps most (`spectra.pyscf_vibration.orbital_match`, over the
two geometries' basis functions, `gto.intor_cross('int1e_ovlp', …)`); and,
once per run, the SCF's tolerances as the solver holds them
(`input.emit_scf_criteria_readback`: `conv_tol`, and `conv_tol_grad` or
PySCF's own $\sqrt{\texttt{conv\_tol}}$). What the record holds, and the
numbers read from it — the levels' average over the state and its shift, the
slope, the coupling $g_\nu$, the Huang–Rhys factor, the even part's share,
the mode's harmonicity and the noise ratio — are § 6.11, part 4.

**An SCF that fails at a node does not stop the run** — one that does not
converge, or that stops with an error: the node is recorded with its
energies `null`, the run's output says *mode k, node j of n (q = …): the SCF
did not converge* (or *the SCF stopped: <the error>*) *-- recorded as
failed; the other nodes and modes go on*, and they do. The Raman sweep,
whose every point enters one derivative, still stops at a failed SCF, and
so does the run at its time limit. **The run's output says each probed
mode's nodes** and the largest atom move at its outer nodes (§ 6.11,
part 4; its one formula,
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4). An
imaginary mode the selection includes is probed at the spread its $|\omega|$
gives, and the output says so (§ 6.11, part 4).

Which modes get it is `es_mode_selection` with the frequency window
(`select_modes`, which the script imports from `mb_pyscf.pyz`): `skip`
(none), `all` (every mode inside the window), `explicit` (the listed modes,
written into the script as numbers; the window is ignored — naming a mode
is saying *that one*). A
window set outside `all` enters nothing and `prep` says so; the form locks it
there, but a locked field keeps its value and *Send to Task setup* carries it. No
selector ranks modes by Raman activity: the probe measures $\partial\varepsilon/\partial Q$, which
follows its own selection rule — in a centrosymmetric molecule the
Raman-bright modes are exactly the infrared-dark ones, so such a filter keeps
one symmetry class and drops the other every time, and for an engine that
computes no strengths it is undefined. The window is the
cost control, and `all` is cheap where it matters (8 SCFs for a free CO₂'s
four modes at three nodes).

**The probe's retired items** — `es_top_n`, `es_threshold` and
`displacement_amplitude_ang`, a fixed push length — are in no template this
molbuilder writes. A template written before 2.89.0 holding the push is read
as the person decided *(2026-11-22)*: the push not read, at any value, and
the probe at the nodes of each mode's thermal state at the
thermochemistry's temperature — its `temperature_K`, else that item's
default — stated as its `probe_temperature_K`, said. The two selectors, and
the push in a stage's overrides, are said with their values and not read;
where the selectors chose the modes, the selection held `top_n` or
`threshold`, which is no choice of `es_mode_selection` and refused by name
(the item history, [`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 6.1b; [`engines/template.md`](?doc=engines/template.md) § 3).

A run probes every mode its selection
names: it starts its `.spectra.json` afresh and takes nothing from an earlier
run's file. A listed number that names no mode is
dropped from the selection and said in the run's output — and before the run
`prep` names it, from the count of modes it states (R2), by the one count the
run's selector asks (`selection.listed_modes`): *The probe's list names modes
2 and 3, which this run does not have: it reports 1 mode, numbered 1. Modes 2
and 3 are left out; the probe runs for mode 1.* A list left naming none is
warned: no per-mode data will be computed.

### 4.9 The live result — five tracked phases

The script writes `<label>.spectra.json` at the end of every phase, after
every relaxation step, and after each probed mode, always by **atomic
replace** (a temporary file, then `os.replace`), so a reader polling every two
seconds never sees a torn file. A **phase** is one of five things a result
tracks, each with its own flag — the reader's clock. The script's numbered
blocks close them: Phase 0 the relaxation; Phases 1 and 2 (the equilibrium
SCF, then the Hessian and the harmonic analysis) the frequencies; Phase 3's
sweep the infrared and the Raman, the infrared with a flag of its own,
closed by whichever sweep computes it; Phase 4 the probe:

```mermaid
stateDiagram-v2
  direction LR
  state "not requested" as NR
  [*] --> empty: first write, the phase asked for
  [*] --> NR: first write, the phase never asked for
  empty --> running: its work starts
  running --> complete: its work ends
  complete --> [*]
  NR --> [*]
```

| flag | `running` while | `not requested` when | on SIESTA |
|---|---|---|---|
| `phase_relaxation` | geomeTRIC steps, the step count and largest force ticking | the box `already_relaxed` is ticked, on both engines — nothing relaxed here | `complete` when the run's `relax` call ran, its record giving `n_steps` |
| `phase_frequencies` | from the equilibrium SCF to the end of the harmonic analysis (Phases 1–2) | never | the `fc` call and its analysis |
| `phase_ir` | the Raman sweep, which carries the dipole, or the dipole sweep alone | no infrared was asked (`compute_ir` off, on both engines) | `complete` once the run's charges are stored (§ 5.11, part 8) |
| `phase_raman` | the polarizability sweep | no Raman was asked (`compute_raman` off, on both engines) | `running` while the optical calls run (§ 5.11, part 8) |
| `phase_es` | the probe, its per-mode entries filling in one at a time | `es_mode_selection = skip`, and always on SIESTA | — |

**`not requested` is a fourth, terminal state**: a
phase the description never asked for is `not requested` from the first write
and never changes, so a reader cannot mistake *nothing was asked* for *nothing
has happened yet* (`empty`) or for *done with nothing behind it* (`complete`). The viewer counts it as finished when it
decides whether the run is done, draws its phase row as such, and prints it as the
phase's status. Only a phase that was asked for is ever `running`.

**Why infrared has a flag of its own**: the dipole sweep writes nothing until
it ends, so without one a run asking for infrared alone would show its
frequencies complete, no intensity and no phase running, and the viewer would
call the run finished and stop watching it.

The Results-tab viewer polls the file while any phase is running and redraws as
modes arrive ([`web/spectra.md`](?doc=web/spectra.md) § 7). The flags of the
carried runs (§ 0), each finished — the CO₂'s probe *not requested*, as on
every SIESTA run, and its relaxation the run's `relax` call, five steps:

```python
>>> import json
>>> d = json.load(open("methanol/01_freq/run-0/methanol.spectra.json"))
>>> {k: d[k] for k in sorted(d) if k.startswith("phase_")}
{'phase_es': 'complete', 'phase_frequencies': 'complete', 'phase_ir': 'complete', 'phase_raman': 'complete', 'phase_relaxation': 'complete'}
>>> c = json.load(open("CO2/01_freq/run-0/CO2.spectra.json"))
>>> c["phase_es"], c["phase_relaxation"], c["relaxation"]["n_steps"]
('not requested', 'complete', 5)
```

### 4.10 The Methods paragraph

The result carries a **Methods paragraph** — what was done, in words a
paper can use (`methods_text`, and the keys it cites, `bibliography_keys`).
Two moments write it, and each writes only what it knows:

- **before the result exists**, one composer per engine says what is done:
  PySCF's at `prep` (`render_methods_md`), shipped in the script's header and
  copied into the result; SIESTA's by the job's last step, once the run has
  said its version, how many motions it removed and which charges it
  printed (`siesta_methods_text`, § 5.5);
- **at load**, the server adds what only the result settles: which infrared
  route ran, from `ir_route` and `ir_fd_step_ang` (`with_ir_route`; a
  SIESTA paragraph already says its charges), and the sentence of each
  infrared or Raman view the page shows (`with_infrared_view`,
  `with_raman_view`; § 5.10 ②, § 5.11, part 10), the Raman view's citation
  joining the keys. Nothing the load adds is written into the file. Each
  added sentence lands at the paragraph's end, after the probe's sentences
  on a probe run, so **each names its subject**: *The dipole-moment
  derivatives were evaluated …*; a view's light direction is named as the
  page names it (`infrared.direction_words`: its axis, else its unit vector
  to three decimals, [`web/spectra.md`](?doc=web/spectra.md) § 3.2).

PySCF's composer writes the level of theory, basis, dispersion; the atom
clause — how many free, how many held, how many modes by R2 — which is
**the one statement that the whole-body motions were projected out**, how
many; the infrared's method —
dipole-moment derivatives projected onto the normal coordinates
[Komornicki1979, Wilson1955], the route left to the load's sentence; the
selector and window, and the probe's nodes and their temperature, an
explicit list counted as the modes it names, by the one count the run's
selector asks (`selection.listed_modes`; a listed number that names no
mode is dropped by the run, § 4.8) — a list naming none of the run's modes
said as no per-mode data computed, never *a set of 0 modes*, and, with no
structure to count from, the list said as listed. **The sentence that the
whole-body motions were projected out cites the mobile block Hessian
[Ghysels2007] where atoms are held, on both engines** — PySCF's count
clause and SIESTA's paragraph (§ 5.5) alike — its stated concern the
global translations and rotations of a partially held system; a molecule
with nothing held cites nothing there (the user, 2026-12-02). The engine's
own fragment adds what is the engine's: the Hessian's sentence — over the
free atoms, citing [Head1997, LiJensen2002, Besley2008] and Q-Chem's
implementation of the same block [QChemPHVA], where atoms are held — the
density-fitting note, and **the Raman sentence, with its step, the one
statement of the Raman's method**; the composer says nothing of Raman. The
bibliography keys are read back out of the prose it rendered, so what is
cited is what was said. The counts it states are R2's, from the one
derivation (R6), equal to the run's by construction. **The level of theory is the one
answer `PySCFConfig.is_dft`** — asked by the deck's SCF construction, its
header, its constants and line spellings, the grid advisory and this
paragraph alike: under Hartree–Fock (RHF, UHF) the paragraph names the method
and the basis, never a functional, and a functional the person stated
under Hartree–Fock is warned about, since it enters nothing (§ 3.1). **The
dispersion correction is not a DFT question**: Hartree–Fock has no electron
correlation, so it misses London dispersion entirely; D3 and D4 carry damping
parameters fitted for it; and PySCF carries `mf.disp` on an HF object through
the energy, the gradient and the Hessian, reading the method as `hf`
([`engines/pyscf.md`](?doc=engines/pyscf.md) § 7a). So the item is applied
as written on either method — RHF with `d3bj` is HF-D3(BJ) — and the
paragraph names it with its own papers: D3(BJ) [Grimme2010, Grimme2011],
D3(0) [Grimme2010], D4 [Caldeweyher2019].

On the carried methanol (§ 0) — the paragraph's first sentence, the keys it
cites, and the sentence the load adds for the infrared route that ran:

```python
>>> import json
>>> from molbuilder.spectra.methods import with_ir_route, ir_route_sentence
>>> d = json.load(open("methanol/01_freq/run-0/methanol.spectra.json"))
>>> d["methods_text"].splitlines()[3].split(" [")[0]
'Harmonic vibrational analysis was performed at the B3LYP/def2-SVP'
>>> d["bibliography_keys"][:4]
['Becke1993', 'Grimme2010', 'Grimme2011', 'Komornicki1979']
>>> said = ir_route_sentence(d["ir_route"], d["ir_fd_step_ang"])   # what the load adds
>>> said
'The dipole-moment derivatives were evaluated by central finite differences (±0.005 Å per Cartesian coordinate).'
>>> said in with_ir_route(d["methods_text"], d["ir_route"], d["ir_fd_step_ang"]), said in d["methods_text"]
(True, False)
```

---

## 5. The SIESTA route — force constants, a sorted copy, and the job's own finish

### 5.1 What SIESTA does

SIESTA takes no second derivative. A **force-constant run** nudges each atom of
one contiguous range by a fixed displacement along x, y and z, both ways, runs
an SCF at each displaced geometry, and writes the forces on every atom to
`<SystemLabel>.FC`. The keywords, with the spellings SIESTA 5.4.2 honours
(checked as SIESTA's own reader matches them, § 7's I21):

| what | keyword | note |
|---|---|---|
| ask for a force-constant run | `MD.TypeOfRun FC` | `PHONON` is retired |
| first / last atom to nudge | `FC.First` / `FC.Last` | 1-based, **one contiguous range**; `MD.FCFirst` / `MD.FCLast` are deprecated aliases |
| how far to nudge | `FC.Displacement` | Bohr; SIESTA's default 0.04; `MD.FCDispl` deprecated |
| the result | `<SystemLabel>.FC` (and `.FCC`) | § 5.4 |

SIESTA has no unrecognised-keyword diagnostic, so a misspelled keyword runs at
the engine's own default without a word. Every keyword this deck writes is a
catalogue anchor or a line of `siesta/vibration_deck.py`.

**`vibra` is not used.** SIESTA ships a utility that turns `.FC` into modes
(installed in the `molbuilder-siesta` env), but it reads decks with its own,
older reader, not SIESTA's: it requires `SystemLabel`, `NumberOfAtoms`,
`LatticeConstant`, `LatticeVectors` (or `LatticeParameters`),
`SuperCell_1/2/3`, `BandLines` + `BandLinesScale` and `Eigenvectors`, and
accepts four coordinate formats — `NotScaledCartesianBohr`,
`NotScaledCartesianAng`, `ScaledCartesian`, `ScaledByLatticeVectors` — none
of them the `AtomicCoordinatesFormat Ang` molbuilder writes, so it refuses
molbuilder's deck. One deck cannot serve SIESTA and `vibra` as it serves
SIESTA and `tbtrans`, which shares SIESTA's reader. Nothing `vibra`
computes lies outside the one harmonic path, so the job reads `.FC` itself
through that path (§ 5.5) and the deck carries none of `vibra`'s inputs.

**A standing obligation:** the keyword set above is re-verified against the
manual-derived table on **any SIESTA upgrade** — spellings have moved between
versions, and a stale one runs silently at the engine's default.

### 5.2 The contiguity constraint, and the sorted copy

`FC.First`..`FC.Last` nudges atoms *A through B*; it cannot take a scattered
list. The held set is whatever the person ticked in the viewer, so in general
the free atoms are not one run of atom numbers. **molbuilder reorders a
copy** and records the reorder, under the contract of
[`model/overview.md`](?doc=model/overview.md) § 2.2 — refusing would make
the person reorder by hand, and nudging the smallest range that covers the
free atoms would spend exactly the compute holding atoms saves:

- `prep` sorts a **copy** with the `held-first` key — held atoms first, free
  atoms last, each in the user order among themselves — through the one sort
  machinery (`transport/sort.py`: `sort_by(struct, "held-first")` hands its
  order to the shared `apply_order`, which remaps every per-atom field, checks
  the bijection and records both directions; a second key over the same
  machine, never a second machine; the categorical `transport` key is the
  other);
- the copy carries its **order record** in itself — `atom_order`, the key
  that made it and both directions, set by `sort_by`
  ([`model/overview.md`](?doc=model/overview.md) § 2.2a) — and none when the
  sort moved nothing;
- the deck is rendered from the copy and **states its order record** in its
  atom-metadata block, the block of the deck's comments that carries the
  structure's labels; the free range is the tail,
  `FC.First = n_held + 1`, `FC.Last = N`;
- the job's last step (§ 5.5) reads the order record from its own deck
  beside the job and puts every per-atom row back in the **user order** —
  the order the person's structure lists the atoms in — through the record's
  own methods (`Permutation.map_rows_to_user_order`, `map_to_user_index`),
  the only way any reader may: **the user order never reaches the engine and
  the sorted order never reaches a person.** A deck stating no record is in
  the user order.

The deck writer checks the shape and refuses by name a copy whose free atoms
are not one trailing run (`vibration_deck.fc_facts`): a deck rendered from the
user order would nudge the wrong atoms and converge without complaint.
TranSIESTA's `elec-pos` demands consecutive atoms for the same reason, which
is why the machinery already existed. Two sorts are never composed: `sort_by`
refuses a structure already remapped, and every caller restores before it
sorts again. A function that shows a reordered run marks it, and one that
writes for a person restores it (the rules are
[`model/overview.md`](?doc=model/overview.md) § 2.2a's).

Five atoms with atoms 1 and 3 held — the free atoms 0, 2 and 4 are no one
range of atom numbers until the copy is sorted:

```text
the user order:                  the sorted copy (the engine's order):
  user index 0  C  free            engine index 0  O  held  <- user 1   Geometry.Constraints:
  user index 1  O  held            engine index 1  H  held  <- user 3   SIESTA's atoms 1 and 2
  user index 2  C  free            engine index 2  C  free  <- user 0
  user index 3  H  held            engine index 3  C  free  <- user 2   FC.First = 3, FC.Last = 5
  user index 4  H  free            engine index 4  H  free  <- user 4

the deck's atom-metadata block:  "atom_order": {"key": "held-first",
                                   "sorted_to_original": [1, 3, 0, 2, 4],
                                   "original_to_sorted": [2, 0, 3, 1, 4]}
```

The carried CO₂ (§ 0), listed O O C with its carbon held, is written C O O,
and its deck states `"sorted_to_original":[2,0,1]`,
`"original_to_sorted":[1,2,0]`.

### 5.2a The relaxation — a call of the one run

With the box unticked a SIESTA vibration relaxes first **inside its one
run**, in its `relax` call:

- the call's deck is an ordinary relaxation deck, rendered from the stage's
  one set of settings (§ 5.11, part 4) — `MD.TypeOfRun` from `relax_type`,
  `MD.MaxForceTol` from `relax_force_tol`, the held atoms in
  `Geometry.Constraints`;
- the force constants are then taken at the geometry it reached: the run's
  step before the force-constant call writes that geometry as the call's
  `coordinates.fdf` (§ 5.11, part 3);
- with the box ticked the run has no `relax` call and measures the
  structure as given (§ 2.2).

The stage carries every call's settings, so Task setup's stage table offers
the relaxation's driver, step cap, force tolerance and largest step and the
displacement on the stage's one row
([`template.md`](?doc=engines/template.md) § 6.4). `prep` reads no run, and
no stage hands its relaxation to another through `prep` (§ 5.11, parts 1
and 6; [`execution/job-system.md`](?doc=execution/job-system.md) § 5.4); a
displacement sweep's later stage takes the first stage's `relax` call over
when it is launched (§ 5.9). On PySCF the one `freq` stage relaxes inside
its script (§ 4.2).

### 5.3 The deck

The force-constant call's deck,
`siesta/input.py::spec_for(struct, config, calculation="vibration", part="fc")`
(§ 5.11, part 4), is the optimisation deck's sections
([`engines/siesta.md`](?doc=engines/siesta.md) § 3) **without the
geometry-optimisation section** (row 14 there: nothing relaxes), plus two
from the kind's own module, `siesta/vibration_deck.py`: the catalogue
section *Force constants* (its one item, `fc_displacement`, with its unit
and note) and the lines the kind derives from the structure. The carried
CO₂'s deck (§ 0; `CO2/01_freq/run-0/fc/CO2_01_freq.fdf`), its carbon held
and so SIESTA's atom 1, its two oxygens atoms 2 and 3 — these lines as it
holds them, its comments left out:

```text
SystemLabel       CO2
AtomicCoordinatesFormat Ang
%block AtomicCoordinatesAndAtomicSpecies < coordinates.fdf
%block Geometry.Constraints
position 1
%endblock Geometry.Constraints
DM.UseSaveDM      .true.
MD.UseSaveXV      .false.
FC.Displacement 0.04 Bohr
MD.TypeOfRun      FC
FC.First          2
FC.Last           3
Charge.Hirshfeld  geometry
Charge.Voronoi    geometry
```

The held atoms come first, so `Geometry.Constraints` names atoms 1 to
$n_{\mathrm{held}}$ and the free range is the tail, `FC.First` =
$n_{\mathrm{held}} + 1$ to `FC.Last` = $N$; `MD.TypeOfRun FC` relaxes
nothing; the two `Charge` lines appear when *Compute IR* is on (below); the
two start-state lines are the kind's (below); and the geometry is the
call's own `coordinates.fdf` (§ 5.11, part 3, says who writes it).

**Every atom's partial charge at every step, by both partitions, when
*Compute IR* is on** — the output § 5.10 ② reads, asked by the setting both
engines share (§ 3.1). With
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

**The deck's comment blocks.** A deck's opening comments — first the *Run
with* block, how to launch it — include a line naming what its stage does:
on the carried CO₂, *Stage 01_freq -- force constants over SIESTA's atoms
2..3 -- its own numbering, of the deck's held-first order (2 free, 1 held),
FC.Displacement 0.04 Bohr, MeshCutoff 500.0 Ry*; the `relax` call's line
says *the relaxation of the run:* and the optimisation's own words; an
optical call's names the optical single point, its field, k-points and
broadening. At its end it carries molbuilder's record blocks — comment blocks SIESTA ignores
and molbuilder reads back, each between `BEGIN` and `END` lines: every deck's
(its provenance, its atom metadata with the order record, its
**engine-offset** block with the box and which axes repeat), and one only
this kind's deck carries, the **`vibration` block** — what the job's last
step (§ 5.5) needs and no SIESTA keyword states. The carried CO₂'s, as it
holds it (the version that prepared it left out):

```text
# === molbuilder vibration BEGIN ===
# format: molbuilder-vibration/v7
# {
#   "stage":"freq",
#   "force_criterion_ev_ang":0.01,
#   "force_criterion_from":"the stage's relax_force_tol",
#   "already_relaxed":false,
#   "temperature_K":298.15,
#   "masses_amu":[12.011,15.999,15.999],
#   "molbuilder_version":"…",
#   "raman":{"modes":"all","freq_min_cm1":null,"freq_max_cm1":null,"step_rule":"zero_point_fraction","zero_point_fraction":0.5},
#   "title":"Built by molbuilder",
#   "identity":{"atom_names":["C","O","O"],"residue_ids":[1,1,1],"residue_names":["MOL","MOL","MOL"],"chain_ids":["A","A","A"]},
#   "info":{}
# }
# === molbuilder vibration END ===
```

| key | what it states |
|---|---|
| `stage` | the stage's name → the result's `config.stage` |
| `force_criterion_ev_ang`, `force_criterion_from` | the force tolerance the reference geometry is judged against, and the setting it was taken from: `prep` resolves it and writes it here, so the finish reads it rather than working it out again (§ 5.5) |
| `already_relaxed` | the person's statement, as made (§ 2.2) |
| `temperature_K` | the thermochemistry's temperature (§ 4.7) |
| `masses_amu` | every atom's mass, in the deck's order — here C first (§ 7's I3) |
| `molbuilder_version` | the molbuilder that prepared the deck → the result |
| `raman` | the two facts of the optical calls no SIESTA keyword states: *Raman for* as asked (`modes`, and the range's two ends, `null` for an open end), and the *Raman step* (`step_rule`, and `zero_point_fraction` under the second rule, § 5.11, part 9). The whole key is `null` when *Compute Raman* is off, the run then making no optical call |
| `title`, `identity`, `info` | the structure's title, identity columns (in the deck's order) and notes — what no other block carries — for the structure the result states (§ 6.10, part 1) |

**The relaxation is not in the block.** The `relax` call's record, and the
stage whose `relax` call it is — this one, or in a displacement sweep the
first stage, whose call this one took over (§ 5.9) — are written by the
record step after that call into the run's index; the finish copies them
into the result (§ 5.11, part 3) and names the stage in its remedy (§ 5.5).

The step after the force-constant call applies `raman`: it picks the modes
(`select_modes`) and pushes each by the step, and the run's index records
what was applied. It reads the block as `prep` wrote it beside the step's
own bundle: one prep writes both, and the run carries both (§ 5.11,
parts 2 and 4). The block is written
from the deck's specification when `prep` renders it, and read back by
`deck_record.extract_vibration_record`, beside the engine-offset block's
reader; the specification also names the job's last step, which `prep`
copies onto the stage's job (`Job.finish`).

**The start state is stated where it is read.**

- **The `relax` call** is the ordinary relaxation deck (§ 5.2a), which writes
  its restart group from the `restart` setting, so the setting stands on the
  stage's row in Task setup and in that deck's record like any other: its
  default `continue` — a relaxation launched again picks up where its newest
  run stopped — or `clean` if chosen.
- **The force-constant call** has no optimiser history to resume; its two
  start-state lines are fixed by the kind. The density is read when present
  — the reference step's SCF starts from it — and SIESTA saves the reference
  step's converged density and reloads it before **every** displacement, so
  each displacement's SCF starts from the undisplaced density, not the
  previous displacement's (SIESTA 5.4.2 `save_density_matrix.F90`,
  `m_new_dm.F90`). The geometry is **never** read back: a force-constant
  run leaves its *last displacement* in `<label>.XV` (§ 5.4), so a deck that
  read that file would take a nudged geometry for the stationary point.
  SIESTA reads a density it finds unless told `.false.` (`DM.UseSaveDM`
  defaults true) and a geometry only when told `.true.` (`MD.UseSaveXV`
  defaults false), so both answers are written, never left to the default.
  A call continued from its last run (§ 5.11, part 6) starts the same way,
  from that run's `.DM` — its reference density, converged, since a call
  continues only where an atom was finished whole (§ 5.4).

What a stage launched again carries over is `siesta/warm-files.toml`'s
`[vibration]` section ([`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 4.2a): `[base]`'s `.DM` and `.XV` — the density read, the geometry never
(above) — and `.FC` and `.FCC`, listed but never copied: SIESTA writes
`.FC` afresh at its reference step, so a copy would be overwritten before it
is read. The section states `resumes = true`: a force-constant call short of
done continues from the atoms its last run finished, read where they lie
(§ 5.11, part 6), and the run's script says it continues
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 4.4).
The `relax` call reads the `[optimization]` section and carries its `.CG`;
the optical calls read `[optical]` (§ 5.11, part 6).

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
| `<label>.FC` | one header (`n_atoms`, $\delta$ in Å), then $6\,n_{\mathrm{free}}\,N$ rows of three numbers in **eV/Å²**, in the order displaced atom → direction → side (−, +) → atom | the file's two sides average to 41.713 eV/Å² for the H₂ bond; two single points displaced by hand give $-\Delta F/2\delta$ = 41.713 eV/Å² |
| `<label>.FCC` | the same with the held atoms' force rows zeroed (SIESTA's "constrained" variant) | the free block is identical, so the reader takes `.FC` and slices |
| `<label>.XV` | the **last displaced** geometry, not the input | the last free atom `FC.Displacement` off along z |
| `<label>.DM`, the usual outputs | the reference (undisplaced) step's density (`save_density_matrix.F90` writes it at the first step only), the `.out` with the version line and, with *Compute IR* on, the charges SIESTA prints at every step (§ 5.3) | |
| `<label>.spectra.json` | **the result**, at the run's root (`run-<n>/`), not in this call's folder: written by the step after this call and again by the job's last step (§ 5.5; § 5.11, part 3) | |

**What a stopped run leaves.** SIESTA writes a displacement's rows as soon as
its SCF ends, and closes the file (`ofc.f90`): whenever the run stops — at
its own stop before the time limit (it checks the clock inside the SCF
loop, `siesta_forces.F90`, and stops once less than the run card's
time-limit slack is left, 600 s by default,
[`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 3.6), or
killed — the `.FC` holds the header and one block of $N$ rows for each
displacement finished, in the order above. The displacement whose SCF was
running leaves nothing. The output holds each finished step — its geometry,
its forces and, with *Compute IR* on, its charges — and the `.DM` the
reference density, converged once the reference step has ended. What a later
run continues from is the stopped run's **whole atoms** (§ 5.11, part 6).

The run script `prep` writes treats each call like any SIESTA run: it
activates the environment, runs SIESTA on the ranks and cores per rank
`prep` stated, and logs. Around the engine it runs the vibration's own
Python steps — one before SIESTA, one after it, with the job's own Python —
and marks the call concluded with the step's exit status: a failure of the
step itself, never whether a result was written. Which steps those are, and
what each writes, is § 5.11, part 3; whether the run computed its modes is
the run's state, read over its calls (§ 5.11, part 7).

### 5.5 The finish — the job derives its own modes

**A vibration calculation ends with its result, on both engines**: the
job that computes the modes writes them, and no step after it is needed.
PySCF's script writes `<label>.spectra.json` itself. A SIESTA vibration's
job walks its run of calls (§ 5.11) and derives the modes in two steps of
its own, run with the job's own Python beside SIESTA — what each runs and
when is § 5.11, part 3:

- **the record step after the force-constant call** — *the finish's
  analysis*: it reads what the call left and the deck that ran it, derives
  the modes through the one harmonic path the PySCF script uses too
  (§ 4.5), and writes `<label>.spectra.json` at the run's root;
- **the finish step**, which writes the result again, final, once no call
  is left to run.

This section calls the two together **the finish**.

`jobset summarize` derives no vibration's result: it only summarizes
results that exist — here, the force-constant stages of a displacement
sweep (§ 5.9), and the Raman across the *Refine Raman* stages at a laser
(§ 5.12, part 0.1, item 7).

**A failed finish is the job's failure** — a force-constant run without its
spectrum has not finished:

- the wrapper records the finish's exit status in `<stem>.concluded`,
  naming the failed finish, and exits with it;
- the session log holds the error;
- `run_status` reads the job as **failed**, although SIESTA's output ended
  ([`execution/project-layout.md`](?doc=execution/project-layout.md)
  § 1.6.3).

While the finish works, and if the job is stopped inside it, the state says
so too: an ended output with no marker yet, beside the session log's
`finish started:` line, reads **running**, and **failed** once the monitor
saw the process go
([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2).

**It is checked before the run is paid for.** Once the job's Python is
checked and before SIESTA starts, the wrapper asks the bundle whether it
loads on that Python — `"$_mb_py" -I mb_vibration.pyz loads`, which imports
the finish with numpy and netCDF4 (§ 6.10, part 6). A job environment that
cannot run it stops there, with a marker saying so
(`rc=1 at …; finish cannot load (mb_vibration.pyz)`): the run reads failed,
before any SIESTA time is spent. A dry run (`jobset launch --dry-run`, which
prints the launch and sends nothing) has exited before this check.

**What it reads.** Every input is a record the attempt already holds, read
by the reader that owns it: nothing is derived again, and nothing molbuilder
works out on the host is guessed at on the compute node.

| input | read from | through |
|---|---|---|
| `SystemLabel`; the species (atomic number per label); the atoms in the deck's order (held first, § 5.2); `FC.First` / `FC.Last`, the atoms the run nudged, read through the one function for engine numbering (`engine_atom_index`). The held atoms are the rest — in the held-first copy, exactly the set `Geometry.Constraints` names (§ 7's I6). A range that is not the trailing run of atoms is refused | the deck — of a call continued over runs, each run's its own; the call's range is its first run's `FC.First` to `FC.Last` (§ 5.11, part 6) | the fdf reader, `parse/fdf.py` |
| which axes of the box repeat — which whole-body turns survive (R3) — and the box the run had | the deck's engine-offset block | the block's one reader, `deck_record.extract_engine_offset`; the box it states through `deck_record.engine_box_in`, and applied to the result's structure by the structure's one rule, `Structure.in_engine_box` |
| the tolerance the reference geometry was relaxed to (*What the finish judges*, below); the person's statement, `already_relaxed`; the thermochemistry's temperature, `temperature_K`; the stage's name; the molbuilder that prepared the deck | the deck's `vibration` block, written by `prep` | its reader beside that one, `deck_record.extract_vibration_record` |
| the force constants | `<label>.FC` — of a call continued over runs, each run's for the atoms it gives, a stopped run's read to its whole atoms (§ 5.4) | `parse/engines/siesta_fc.py` |
| the reference geometry and its forces (FC step 0); SIESTA's version; with *Compute IR* on, every step's charges | the run's output — of a call continued over runs, the reference from the first of its runs that gives an atom, each movement's charges from the run that gave its atom | SIESTA's one reading pass, `siesta_reader` |
| the order back to the user order | the deck's atom-metadata block, its `atom_order` — none for a deck in the user order ([`model/overview.md`](?doc=model/overview.md) § 2.2a) | the block's reader and the structure module's read of its order record, `deck_record.extract_atom_metadata` and `structure.order_record_in` |
| the masses: every atom's, as `prep` stated them — `chemistry.atomic_mass`, the isotope-averaged standard weights (§ 7's I3) | the deck's `vibration` block | `deck_record.extract_vibration_record`; written into the result as `equilibrium.masses_amu` (§ 6.2) |

**A force-constant call continued over runs is read whole** by this
reader, `read_force_constant_run`, which asks the call's parts (§ 5.11,
part 6) — for every reader of the force constants: the record step after
the call, the optical calls' record steps, this finish, the finish by hand
and the displacement sweep alike. The deck's `vibration` block is read from
the call's last run's deck; the result's `config.deck` cites its first
run's, whose range is the call's.

**When the finish fails**, the session log names the reason and the run
reads failed. Then — the commands written for a calculation
`P/spectrum/CO2` (paths from the projects folder):

1. **Fix the cause** — most often the job's environment, which needs numpy
   and netCDF4.
2. **To finish the run**, launch the stage again warm: every call is taken
   over and the run's finish runs alone, in seconds, no call computed again
   (§ 5.11, part 6;
   [`runs-of-points.md`](?doc=execution/runs-of-points.md) § 3, op. 17);
   the run reads finished once its finish succeeds:

   ```bash
   molbuilder jobset launch task --bundle P/spectrum/CO2 \
       --stage freq --mode direct --yes
   ```

3. **To see the spectrum at once**, run the analysis by hand in the
   force-constant call's folder, the job's environment active, with that
   environment's own Python:

   ```bash
   cd P/spectrum/CO2/01_freq/run-0/fc
   "${CONDA_PREFIX:?}/bin/python" mb_vibration.pyz finish CO2_01_freq.fdf CO2_01_freq.out
   ```

   It writes the spectrum beside that call's deck in seconds. The run still
   reads failed: its finish never ended, and its root holds no result
   (§ 5.11, part 7).
4. **To compute the force constants again**, launch the stage again cold:
   every call runs again from the deck, the force constants from `FC.First`
   ([`job-system.md`](?doc=execution/job-system.md) § 5.4, *A stage
   launched again*); launched warm, the run would take over every call its
   last run finished, and continue a force-constant call from the atoms its
   runs finished (§ 5.11, part 6):

   ```bash
   molbuilder jobset launch task --bundle P/spectrum/CO2 \
       --stage freq --cold --mode direct --yes
   ```

5. **To change what the stage computes first**, start its group from the
   beginning — this document calls it **going back to the state saved
   before the group's first launch**
   ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.0,
   *Changed since prepared*). Every group's first launch saves the
   calculation's folder first (a *checkpoint*); you save the folder as it
   stands, so its runs are kept, restore that earlier state, change the
   stage, and prepare the group again. molbuilder prints the three lines,
   the state's id filled in, wherever it refuses such a change (`jobset
   prep`, Task setup's Save):

   ```bash
   molbuilder checkpoint save -p /…/projects/P/spectrum/CO2 -m 'group 1 (freq) as launched, before going back'
   molbuilder checkpoint restore -p /…/projects/P/spectrum/CO2 <its id>
   molbuilder jobset prep task --group 1 --bundle P/spectrum/CO2
   ```

A deck that carries no `vibration` block — one an older molbuilder
prepared — is refused, naming *prepare the stage again*: prepared again if
never launched, or after going back to the state saved before its group's
first launch, and launched.

**A benchmark trial of a force-constant stage has no finish.** A benchmark
trial is a short run `jobset prep bench` sets up to measure how long a
setting takes, its SCFs capped; modes derived from it would be a spectrum
of nothing — so its job carries no finish, and its deck no `vibration`
block.

**What travels, and the environment it needs.** The finish runs where
molbuilder is not installed, so its modules travel beside the job as one
file, `mb_vibration.pyz` (`runfiles.VIBRATION_BUNDLE`):

- it is built from its row in `runwrap.BUNDLES` by the builder every bundle
  uses (`runwrap.build`);
- each module is its own file, imported two ways — from the package, or
  from the bundle — like the monitor's readers
  ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.3);
- its imports are the standard library, **numpy** and **netCDF4** — which
  the SIESTA job environments carry for it (`envs/recipes.py`) — and the
  bundle's other members;
- it reads no mass table: the masses it weights by are the deck's own
  statement (§ 5.3).

`prep` writes the bundle beside each call's deck and marks the stage's job
with it (`Job.finish`, from the deck's own specification); each call's run
script runs its steps, and every call is brought a copy (§ 5.11, part 2).

The modules this route runs, and what each answers, are § 8.1's file map.

**The analysis, in the code's order:**

```text
fdf      = the deck, through parse/fdf.py; its molbuilder blocks through deck_record
perm     = order_record_in(extract_atom_metadata(deck))            # held-first, stated by the deck
parts    = call_parts(the call's folder)                           # one run, or the runs of a call continued (§ 5.11, part 6)
fc       = each part's read_fc(<label>.FC), the atoms it gives     # (n_free, 3, ±, N, 3), eV/Å²
ref      = the reference step of the first part that gives an atom  # its FC step 0; sorted order, as the deck
H_AA     = mean over ± of fc[a, α, ·, b, β], a, b ∈ FREE           # the central difference
H_AA     = ½ (H_AA + H_AAᵀ);  × Bohr²/Hartree_eV                   # symmetrise; → Hartree/Bohr²
modes    = result_modes(H_AA, masses_amu, R_ref, held, axis_kind, cell, perm,
                        species=the deck's labels)       # each in the deck's order
                         # the one path and the steps after it, the PySCF script's too (§ 4.5):
                         # the modes, the removed motions, the degenerate sets, and
                         # hessian_eh_per_bohr2 = H_AA,
                         # every row in the user order through the deck's order record, inverted once
the equilibrium's positions, masses, elements → user order through the same record's rows
write <label>.spectra.json at the run's root:  engine 'siesta', the SIESTA version from the output,
    hessian_eh_per_bohr2, degenerate_sets, intensities null, the MO block null,
    thermo = vibrational_only_thermo (§ 4.7's second regime),
    hessian_scope 'free'|'all', removed_motions, relaxation (the verdict below and the `relax` call's record),
    engine_metadata {fc_file, fc_displacement_ang, fc_range_engine_1based, fc_asymmetry_max_ev_ang2,
    reference_force_criterion_ev_ang}, config {engine, calculation, stage,
    deck {name, sha256, keywords, blocks, pseudopotentials}}
```

**What it refuses** — each as the job's failure, its reason in the session
log:

- force constants whose rows are not $6\,N\,n_{\mathrm{free}}$ — of a call
  continued over runs, its runs together not covering the free atoms;
- a range of nudged atoms whose length disagrees with the free set;
- an order record that cannot be read — its two directions not inverse
  one-to-one maps, or its key not a sort's;
- a deck whose free atoms are not one trailing run;
- a `vibration` block stating a count of masses other than its atoms';
- an output whose reference step describes other atoms.

**The modes are at Γ** (R3) — the centre of the Brillouin zone, $q = 0$,
where every repeated cell moves in phase. A force-constant run over the
cell as given is the Γ matrix; a phonon dispersion over $q \neq 0$ is a
different calculation, not this one.

**The thermochemistry** is summed at the template's `temperature_K`,
carried in the deck's `vibration` block (§ 5.3), and states no pressure it
did not use: a SIESTA result has no translational term (§ 4.7).

**Measured end to end** on the test suite's CO₂ (§ 0;
`tests/test_siesta_vibration_e2e.py`, SIESTA 5.4.2), listed O O C with the
carbon held — so the held-first deck lists the atoms C O O, each moved one
place round: four modes, a degenerate bend pair moving the oxygens in the
(x, y) plane and two stretches along z; two motions removed, the turns
about the carbon about x and about y; the oxygens reported as atom indices
0 and 1 and the carbon as atom index 2, the user order; and the spectrum
written by the launch itself. The carried CO₂ gives the same four modes and
two motions (§ 1.5).

**What the finish judges: whether the reference geometry is at rest.**

- **The forces.** SIESTA evaluates the undisplaced geometry as its FC step
  0, before the first nudge, and its forces are the first `siesta: Atomic
  forces` block of the run's output. They are printed because every SIESTA
  deck writes `WriteForces` and `WriteCoorStep` true, which no form or
  stage may turn off (`role`, [`template.md`](?doc=engines/template.md)
  § 6.4) — SIESTA prints neither by default, and without them the finish
  would fail after the whole force-constant run. The finish reads them
  through SIESTA's one reading pass (`siesta_reader`: one pass over the
  output for the version, the geometry and the forces).
- **The number judged** is the **largest absolute Cartesian force
  component** over the **free** atoms (R5) — the convention the PySCF
  script's own check uses (§ 4.3) — written as
  `relaxation.max_force_eh_bohr`, beside `max_force_all_atoms_eh_bohr` over
  every atom.
- **The tolerance it is judged against** (`converged`) is the force the
  reference geometry was relaxed to, recorded as
  `engine_metadata.reference_force_criterion_ev_ang`:
  - the stage's `relax_force_tol`, the tolerance the `relax` call runs to;
  - for a displacement sweep's later stage that took the relaxation over,
    the tolerance the first stage's run relaxed to, which its relaxation
    record carries (§ 5.9);
  - for a structure stated relaxed, the same `relax_force_tol` — the one
    the statement is judged against.

  `prep` resolves it and records it in the deck's `vibration` block, so
  `prep` and the finish say one thing.
- **The positions** the projection and the result use are the run's own
  reference geometry, its FC step 0 (§ 5.11, part 3).

**Above the tolerance**, the block carries a warning naming the force and
the one remedy for how the geometry was reached. It is one text
(`vibrational_analysis.nonstationary_remedy`), which `prep` (§ 5.8) and the
PySCF script (§ 4.3) write too. It leads with the step that can always be
taken first: if this stage has been launched, go back to the state saved
before its group's first launch (above); a stage never launched is
prepared again. Then, by how the geometry was reached:

- **this stage's run relaxed it**: give it more relaxation steps
  (`relax_steps`) and prepare its group again — its run relaxes first — or
  launch it again cold (`--cold`): every call again, the relaxation from
  the structure, at the steps it has (§ 5.11, parts 5 and 6);
- **a displacement sweep's later stage took the relaxation over** from the
  first (§ 5.9): the first stage is the one to relax again — from the state
  saved before *its* group's first launch, which leaves every run made
  since behind, the later stage's first launch then taking the new
  relaxation; or launch that first stage again cold, and the later stage
  again with `--from` naming its new run;
- **the person stated it relaxed**: relax first — or keep the run, knowing
  that.

The finish says it in the session log, and the viewer's relaxation row
shows the force.

**How symmetric the force constants are.**
`engine_metadata.fc_asymmetry_max_ev_ang2` is $\max\lvert H_{ij} -
H_{ji}\rvert$ over the free block, taken **before** it is symmetrised —
recorded, never judged. It is the first number to look at when
`FC.Displacement` may be too small (noise) or too large (the bond's
anharmonicity); what it says, and the block on which it says nothing, are
[`science/normal-modes.md`](?doc=science/normal-modes.md) § 4b.6 C.

**What the measurement taught**: on H₂ with one atom held, the missing
relaxation moved the frequency by a tenth and the relaxation tolerance by
two wavenumbers — § 9's table. The same bond at three displacement steps δ
is [`science/normal-modes.md`](?doc=science/normal-modes.md) § 4b.6 C.

### 5.6 What is absent, never zero — and the transport connection

**Raman on SIESTA comes from the optical calls of the one vibration run**
(§ 5.11; the method is
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3): asked by *Compute Raman* — the setting both engines share (§ 3.1) —
for the modes on — those *Raman for* picks, every mode unless a frequency
range is given, unless the stage's weights say otherwise (§ 5.12, part 0):
SIESTA's optical calculation at $\pm\delta Q$ along each, and the
strength derived at a laser the person names after the run (§ 5.11, part
10). What its numbers mean in a cell holding metal — the value at the laser
defined, the static one not — is
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.1. **The infrared comes from the force-constant run's own charges**
(§ 5.10 ②), asked by *Compute IR*: the charges SIESTA prints at every step
(§ 5.3), from which the spectrum viewer gives the free atoms' infrared — their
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
that matters — a mode of benzene-1,4-dithiol (BDT) between gold electrodes
includes the Au–S interface stretching,
`Au ⟷ S — C₆H₄ — S ⟷ Au`, which is what modulates the electrode–molecule
coupling and which an isolated-molecule calculation cannot produce.

Two levels of that connection:

- **Level one — displace along a mode and look.** $\mathrm{positions}(Q) = R_0 + Q\cdot L$
  swept from negative to positive gives real geometries caught at successive
  points of one vibration; transport at each gives how the current-carrying
  ability changes across it (on the side where Au–S is shorter, the
  stronger coupling — which side that is, the mode's sign, § 4.5). This
  is built: a mode's frame set (§ 5.10 ③) and a transport calculation at
  every frame ([`engines/transport.md`](?doc=engines/transport.md) § 2a.9);
  the PySCF probe displaces the same way for its orbital energies (§ 4.8).
  **How far is $Q$**: its reference is physical — the
  zero-point amplitude $Q_{\mathrm{zp}} = \sqrt{\hbar/2\omega}$ and its thermal growth, exactly the
  amplitudes [`web/spectra.md`](?doc=web/spectra.md) § 4.1 derives for the
  animation — and the extent a frame set samples is the person's, stated
  beside that reference (§ 5.10 ③); both pair with the **canonical**
  eigenvector only: paired with another eigenvector convention, every
  amplitude is out by a mass factor.
- **Level two — the coupling itself.** SIESTA's `FC.Save.dHS` option writes
  how the Hamiltonian and overlap change when each atom moves; combined with
  a mode's pattern that is the electron–vibration coupling for the mode, the
  systematic route to inelastic tunnelling spectroscopy [Frederiksen2007,
  Galperin2007]. molbuilder does not compute it, nor the electronic
  response along a mode (the density difference between $\pm Q$, the
  projected density of states and its resonances).

### 5.7 What it costs, by construction

§ 5.4's $1 + 6\,n_{\mathrm{free}}$ force evaluations, each a whole-system SCF
started from the reference step's density, and the memory of one SIESTA SCF
whatever $n_{\mathrm{free}}$ is. For 300 atoms with 50 free: 301
evaluations instead of 1 801. There is no all-atom matrix anywhere in the
route, which is why it is the one that scales to a junction (compare
§ 4.4's last row). Holding atoms buys exactly the proportion of evaluations
it removes, and nothing on the size of each.

### 5.8 The checks a SIESTA vibration is told before it runs

The checks of § 3.3 on SIESTA (`siesta_vibration_checks`), each a finding
of one of three kinds — an *error*, which `prep` refuses on; a *warning*;
an *info* line:

| check | when | said as | what it says |
|---|---|---|---|
| every atom held | always | error | nothing moves, so no mode would be reported — the one check both engines ask (§ 3.3); the deck writer never meets such a structure, whichever deck prep writes first — the relaxation's, or, stated relaxed, the force constants', whose range a structure with no free atom leaves out (`vibration_deck.fc_facts`) |
| an atom index outside the structure | always | error | an index the structure does not have |
| the motions removed, the modes left | atoms held | info | how many whole-body motions survive and are removed, and how many modes will be reported (R7) |
| what holding means here | atoms held | info | the held atoms sit outside the `FC.First`..`FC.Last` range, so no force constant is taken with respect to them; the frequencies are those of the free atoms in the still field of the held ones; the thermochemistry is vibrational only; with *Compute IR* on, every atom's charge is recorded at every nudge (§ 5.10 ②); with *Compute Raman* on, Raman comes from the optical calls (§ 5.11, part 10) |
| *Raman for* at `range` with neither end, or its minimum above its maximum | *Compute Raman* on | error | a range stated nowhere; two ends that conflict |
| the relaxation | box unticked | info | the run relaxes first, in its `relax` call, to this calculation's force tolerance, before the force constants |
| the relaxation | box ticked | warning | the frequencies will be off if the structure is not relaxed at this level of theory; the job measures the forces at the force-constant run's undisplaced step against that tolerance (§ 5.5) |
| the relaxation record | the structure carries one, or the box is ticked and it carries none | as § 2.2's table says | § 2.2's table |

After the run, with the box unticked, the relaxation's outcome is the run's
own: the job's last step judges the largest force on the free atoms at the
force-constant run's undisplaced step — the geometry the `relax` call
reached — against this calculation's tolerance (§ 5.5), as information
within it and as a **warning** above it, with the one remedy. SIESTA's own
engine check leaves out its *held during relaxation* line on this kind —
one fact, one finding
([`science/validation.md`](?doc=science/validation.md) § 7).

**On the carried CO₂** (§ 0) — the same function `prep` calls, given the
calculation's settings for its stage, which of them its template records
the person stated, and the structure its result states, its carbon held and the
box unticked:

```python
>>> from pathlib import Path
>>> from molbuilder.task import of as task_of
>>> from molbuilder.jobset.ladder import stage_config
>>> from molbuilder.template import read_template, stated_items
>>> from molbuilder.validation import validate
>>> from molbuilder.postprocess import vibration
>>> text = Path("CO2/CO2.template.toml").read_text()
>>> settings = stage_config(task_of(Path("CO2")), "freq", text)
>>> stated = stated_items(read_template(text))
>>> found = validate(vibration("CO2/01_freq/run-0").structure, settings, calculation="vibration", stated=stated)
>>> for finding in found:
...     if finding.where in ("structure.regions", "config.already_relaxed"):
...         print(finding.severity, "|", finding.message)
info | Holding 1 atom(s) leaves 2 whole-body motion(s) of the free atoms that
  cost no energy (a turn about the held atoms).  They are not vibrations: they
  are removed before diagonalising, so 4 modes will be reported, not 6, and the
  count removed is recorded with the results.
info | 1 atom(s) held (1 frozen_atoms): atom index 2 (C).  They sit in
  Geometry.Constraints outside the FC.First..FC.Last range, so no force
  constant is taken with respect to them and the run nudges the 2 free atom(s)
  only (6 force evaluations per free atom, each a whole-system SCF).
  Frequencies are those of the free atoms moving in the static field of the
  held ones; thermochemistry is vibrational-only.  With Compute IR
  intensities on, every atom's Hirshfeld and Voronoi charge is recorded at
  every nudge, so the spectrum viewer gives the free atoms' infrared; with
  Compute Raman intensities on, Raman comes from the optical calls at the
  modes Raman for picks.
info | Structure is already relaxed is off, so the run relaxes the structure
  first: its relaxation phase runs before the force constants, to this
  calculation's own force tolerance (0.01 eV/Å, the relaxation settings on this form), and
  the force constants are taken at the relaxed geometry.
```

### 5.9 The displacement sweep — how converged the force constants are

**Why.** A force constant is a finite difference of forces, so the check is
to take the force constants at two or more nudges and see them agree; what
the check asks, and the H₂ ladder that shows why a stage changing the mesh
belongs beside the δ stages — there most of the frequency's drift is
numerical, the grid the likely cause, not isolated — are
[`science/normal-modes.md`](?doc=science/normal-modes.md) § 4b.6 C.

**Describing it.** A sweep is a description with more than one stage that
computes its own force constants, each with its own `fc_displacement` (or
`mesh_cutoff`) set on the stage -- a *Refine Raman* stage, which takes the
first stage's over, is none of them (§ 5.12; `displacement_sweep.sweep_stages`). **Every
stage is one run of calls** (§ 5.11), and **a later stage continues from
the first**: its first launch takes the first stage's `relax` call over
from that stage's newest run, which must have finished, so every stage's
force constants are taken at one relaxed geometry (§ 5.11, part 6) —
`--from` names another run to take it from, and `--cold` takes nothing, the
stage then relaxing on its own
([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4). It
builds on the first stage, so it never shares that stage's job: the groups
a new sweep is numbered with are 1, 2, 2, …
([`execution/job-request.md`](?doc=execution/job-request.md) § 3.3). Each
stage's job writes its own result in its own run (§ 5.5) — its
`<label>.FC`, its output, its `<label>.spectra.json` — the raw data at that
displacement, never merged or moved; a stage's force-constant call continued
over runs is read whole by the call's one reader (§ 5.11, part 6), the
sweep's comparison of the force constants among its readers.

```mermaid
flowchart LR
  S1["stage freq: the relax call,<br/>then the force constants at δ₁ = 0.04 Bohr"] -->|"its relaxation taken over"| S2["stage freq_half:<br/>the force constants at δ₂ = 0.02 Bohr"]
  S1 --> SUM["jobset summarize task:<br/>modes matched by shape,<br/>frequencies and force constants compared"]
  S2 --> SUM
  SUM --> REC["&lt;label&gt;.fc-sweep.json<br/>at the calculation's root"]
```

**A worked sweep**, on a SIESTA vibration of your own, `P/spectrum/CO2`,
whose one stage `freq` has run at the default displacement (paths from the
projects folder):

1. **Add the second stage** on Task setup: add the *FC displacement* column
   to the stage table if it is not there (every stage takes the template's
   0.04 Bohr), add a stage — call it `freq_half`; it starts as a copy of the
   stage before it — set its *FC displacement* cell to 0.02, and Save
   ([`web/task-setup.md`](?doc=web/task-setup.md) § 9). The description now
   lists `freq_half` after `freq`, in group 2, with `fc_displacement = 0.02`
   as its own setting.
2. **Prepare and launch it** — its first launch takes `freq`'s relaxation
   over:

   ```bash
   molbuilder jobset prep task --group 2 --bundle P/spectrum/CO2 --target this
   molbuilder jobset launch task --stage freq_half --bundle P/spectrum/CO2 \
       --mode direct --yes
   ```

3. **Compare the stages** once it has finished, flagging a mode whose
   frequency spreads by more than 2 cm⁻¹ across them:

   ```bash
   molbuilder jobset summarize task --bundle P/spectrum/CO2 --tolerance-cm1 2
   ```

   It prints the record as a table and writes `CO2.fc-sweep.json` at the
   calculation's root, which the Results tab draws; its keys are the table
   below.

**What such a sweep gives** — the record the SIESTA end-to-end tests write
on the test suite's CO₂ (§ 0; `tests/test_siesta_vibration_e2e.py`), its
stage `freq` at 0.04 Bohr and its stage `freq_half` at 0.02 Bohr;
`freq_half` also states a relaxation tolerance of its own, 0.02 eV/Å
(`relax_force_tol`), which the relaxation it takes over did not run to
(`freq`'s 0.01). The numbers below are that record's. It was written at
the test's own tolerance, 10⁻⁶ cm⁻¹, so it flags every mode. An excerpt,
`…` marking keys and rows left out:

```text
{
  "schema": "molbuilder/fc-displacement-sweep@2",
  "label": "CO2",
  "reference_stage": "freq",
  "tolerance_cm1": 1e-06,
  "stages": [
    {"name": "freq", "attempt": "01_freq/run-0", "varies": {},
     "fc_displacement_ang": 0.02116708843612, "fc_asymmetry_max_ev_ang2": 0.0011913699999990257, …},
    {"name": "freq_half", "attempt": "02_freq_half/run-0", "varies": {"fc_displacement": 0.02, "relax_force_tol": 0.02},
     "varies_units": {"fc_displacement": "Bohr", "relax_force_tol": "eV/Å"},
     "fc_displacement_ang": 0.01058354421806, "fc_asymmetry_max_ev_ang2": 0.0016225849999997877, …}
  ],
  "modes": [
    {"index_1based": 1,
     "frequency_cm1": {"freq": 280.77209797874895, "freq_half": 272.85800963349664},
     "matched_index_1based": {"freq": 1, "freq_half": 1},
     "overlap": {"freq": 1.0, "freq_half": 1.0},
     "spread_cm1": 7.91408834525231, "flagged": true, …},
    …
  ],
  "force_constants": [
    {"stage": "freq_half", "against": "freq",
     "max_abs_change_ev_ang2": 0.26876091000000013, "relative_change": 0.0027622864933003746}
  ],
  "pending": [],
  "failed": []
}
```

Its four modes, rounded:

| mode | at δ = 0.04 Bohr (cm⁻¹) | at δ = 0.02 Bohr (cm⁻¹) | overlap of the two shapes | spread (cm⁻¹) | flagged at `--tolerance-cm1 2` |
|---|---|---|---|---|---|
| 1 and 2, the bend pair | 280.77 | 272.86 | 1.000 | 7.91 | yes |
| 3, a stretch | 1250.49 | 1249.44 | 1.000 | 1.05 | no |
| 4, the other stretch | 1311.88 | 1311.13 | 1.000 | 0.75 | no |

At `--tolerance-cm1 2`, as in step 3, the record would flag modes 1 and 2 —
the bend, 7.9 cm⁻¹ apart between the two steps — and neither stretch, 1.05
and 0.75 cm⁻¹ apart. The bend pair, a degenerate set, is matched as a set:
whatever turn each stage's eigensolver gave it, its overlap is its span's,
whole, and its members are compared lowest with lowest (below). No force constant changed by more than 0.269 eV/Å² between the
two steps, 0.28 % of the largest constant.

**The summary: `jobset summarize task`** — `summarize` summarizes results that
exist (§ 5.5). On a SIESTA vibration with two or more stages that compute
their own force constants (`displacement_sweep.sweep_stages`: no *Refine
Raman* stage, § 5.12) it reads each stage's newest attempt through the layout's doors, and each
spectrum through the one typed reader. It writes
**`<label>.fc-sweep.json`** at the calculation root (schema
`molbuilder/fc-displacement-sweep@2`, `spectra/displacement_sweep.py`; every
version read by key, no floor — a version-1 record's `fc_range_1based` read
as `fc_range_engine_1based`, the same numbers, its name said) and prints the
same record as text; the Results tab opens the record at the
calculation root (the `fc-sweep` presenter), which draws every key below. A
stage without a result says why in its run's state, read over its calls
(§ 5.11, part 7), or, with no run yet, in the words `jobset status` uses:
not launched, queued or running is **pending**, never a failure; a run
that failed, one that finished without its spectrum, or a spectrum the
reader refuses is **failed**, with the reason — and so is a run whose
state does not read. A run that holds no result is said in the one
sentence for it, naming the run and the state its state was read as, once
(`vibration_frames.no_result_words`,
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1):
*CO2/02_freq/run-0 holds no vibration result (CO2.spectra.json): its state
is finished (…) -- it ended without one; the run's session log says why*,
or, not ended, *… holds no vibration result yet … -- its finish writes
it*, or *…, and its state cannot be read: …*. **Each such row says its
state once** (`displacement_sweep.row_words`, the printed record's and
the Results tab's): a run's row by that sentence alone, a stage with no
run yet by its state and the ready door's words. A PySCF vibration has no sweep: the kind
table's entry for a PySCF vibration names no summary, and `summarize task`
answers it as it answers every calculation that adds nothing up.

**Nothing is lost and nothing is copied.** Each stage's files stay where its
run wrote them, and the record names each by its path from the calculation
root; it adds only what the comparison derives:

| the record's key | what it holds | how |
|---|---|---|
| `stages[]` | per stage: its name; the paths of its attempt, its spectrum and its `.FC` — of a force-constant call continued over runs, its last run's, the call read whole from there (§ 5.11, part 6); what it varies (the names its description overrides of the template, each at the value its prep recorded, `prepared-with.json` — the value its runs computed, never the description's value since, [`job-system.md`](?doc=execution/job-system.md), *Changed after it ran*); the displacement SIESTA used (`fc_displacement_ang`, from the stage's spectrum, which read it from the `.FC` header) and the atoms it nudged, `fc_range_engine_1based` — `FC.First … FC.Last` in SIESTA's numbering, the deck's held-first order (§ 6.2); its asymmetry diagnostic; its stationarity verdict with the largest free-atom force and the criterion; its mode and removed-motion counts; SIESTA's version | read from the stage's spectrum; what it varies from its prep's record |
| `modes[]` | per mode of the reference stage (the first with a result): its frequency at every stage — for a member of a degenerate set, each stage's member of the same rank within the set — the matched mode's index there, the shapes' overlap, the change from the reference, the spread across stages, and a flag when a tolerance was given | modes matched **by shape**, by the one alignment of two calculations' modes (`normal_modes.aligned_modes`, § 6.11, part 6): the mass-weighted eigenvectors over the free atoms, assigned one to one so the total is largest, a degenerate set matched as a set and turned onto the reference stage's — its overlap, after the turn, with the span of the reference mode's set (`overlap_with_set` of § 6.11, part 6), and a set's rows the least of its members', one number for the set. A mode of no set is never compared by rank: ranks swap between displacements when two modes are near-degenerate, and by rank two different motions would be compared. A member of a set is: it meets each stage's member of the same rank within the set, lowest with lowest — which member meets which is the eigensolvers' turn, the set's sorted frequencies are not, so a change of the set's split is seen (`displacement_sweep.mode_rows`) |
| `force_constants[]` | per stage against the reference: the largest change of any force constant over the block both nudged, in eV/Å², and that change relative to the largest constant | $H(\delta)$ from each stage's raw `.FC`, through the force-constant call's one reader (`read_force_constant_run`, § 5.5), which reads each `.FC` by `parse/engines/siesta_fc.py` |
| `tolerance_cm1` | the threshold a person gave (`summarize task --tolerance-cm1 X`), or `null` | a mode is flagged when its spread exceeds it; without one nothing is flagged — the numbers are stated and the judgement is the person's |
| `pending[]` | stages whose result is still to come: the stage, its attempt, its state (described; prepared and not launched — *ready to launch* or *waits for*, the ready door's; `pending`, `queued`, `running`) and its words — a run's, the one sentence for a run holding no result; a stage with no run, the ready door's detail | the run's state read once (`continuation.stage_run_state`) |
| `failed[]` | stages whose run ended without a readable result, or whose state does not read: the stage, its attempt, its state (`failed`, `finished` without the spectrum, `unreadable`) and its words — the one sentence, or the result's reader's refusal | as `pending[]` |
| `generated_at` | when the record was written | by the clock every record of a run is stamped with (`runrecord.stamp`: UTC, to the second, `Z`) |

`stages[]` also carries `varies_units` — the catalogue's unit for each value
a stage varies (`fc_displacement` is in Bohr, the Å beside it is the
displacement SIESTA used).

**What the sweep refuses**, by name:

- stages that describe different atoms;
- stages **measured at different geometries** — an atom farther from where
  the reference stage's result states it than the structure's rule of two
  places allows (§ 6.10, part 3) — saying how far an atom moved: a
  relaxation's change reported as the
  displacement's would be a wrong answer that looks right. The way out, read
  off the two results:
  - where one stage relaxed and the other was stated relaxed: tick
    *Structure is already relaxed* alike on every stage, after going back
    to the state saved before their groups' first launch (§ 5.5);
  - where both relaxed, each on its own: launch the later stage again with
    `--from` naming the reference stage's run, whose relaxation it then
    takes over.

**Two modes a few wavenumbers apart can mix between stages**: a degenerate
set is matched as a set (§ 4.5), so its overlap is its span's, and its
members are compared rank for rank — which member meets which is the two
eigensolvers' turn, the set's sorted frequencies are not, and a mesh that
widens the set's split shows as a change; two modes of no set that the
stages mix read a low overlap, and the Results tab says so beside the
table.

### 5.10 From a mode to the current — what the result gives for choosing modes

**The question.** A junction is computed with most of its metal atoms
held, the molecule and the gold anchoring it free; its force-constant run
gives 30–50 modes, and transport along a mode costs a TranSIESTA device SCF
per displaced geometry, so a few modes are chosen for the transport step.
What to choose them by — the change of the conductance a mode's motion
causes, and the cheaper electronic numbers that screen for it — is
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.7. This section says what the tool gives: three pieces read from a
finished run on either engine, and the PySCF probe, a part of the PySCF
run itself:

```mermaid
flowchart LR
  R["a vibration's result:<br/>modes, masses, structure"] --> C1["① each mode's character<br/>element shares, the bonds it moves"]
  Q["SIESTA, Compute IR on:<br/>the charges at every step"] --> C2["② the charge each mode moves<br/>the infrared view, along a light direction"]
  R --> C2
  R --> C3["③ frame sets<br/>a mode's own set, or snapshots"]
  C3 --> T["a transport calculation<br/>at every frame"]
  PY["a PySCF run, its probe asked"] --> P["the probe's record<br/>orbital energies at a mode's nodes"]
```

**① The character of each mode — computed when the result is read** (no
calculation, and no new label). **The anchor is the held atoms**, which the
structure already labels — no anchor is named anywhere else: the free atoms
are what the person let vibrate — the molecule and the gold left free with
it — and the result already states which atoms are free, their elements and
the geometry (§ 6.2). The **load** — the server's answer when a page opens
a result (`POST /api/spectra/load`, § 6) — serves, never storing:

- **the element shares among the free atoms** — each free atom's stored
  share of the mode's motion (`motion_share`, § 6.6) summed by element
  (`motion_share_by_element`), as the viewer shows it
  ([`web/spectra.md`](?doc=web/spectra.md) § 4.2);
- **the bonds a mode can move**, and what each mode does to each — every
  bond with a free atom at one end or both (a bond between two held atoms
  never moves and is left out), found where the result is read by the
  vibration's bond rule, covalent radii × 1.2 (`chemistry.bonds_of`, its
  one home [`model/chemistry.md`](?doc=model/chemistry.md) § 4). Per bond:
  its change per unit $Q$, $s$ (for mode $k$, $s_k$); its r.m.s. stretch at a temperature; its
  **zero-point width**; and, at a frame or a node, its **straight-line
  stretch**, read against that width — where the stretch exceeds the
  width, a warning that the frames leave the harmonic picture there. What
  each of these is, the rule across a cell's boundary and the check are
  [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4.1;
  the derivation,
  [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
  § 2b.6; the check in use on the carried methanol,
  [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
  § 2c; and why the page's sentence under the viewer keeps its own
  nearest-neighbour yardstick, [`web/spectra.md`](?doc=web/spectra.md)
  § 4.2.

These say what kind of motion each mode is — inside the molecule, at the
contact, the free part rocking against the anchor, the gold moving: a
filter, not a ranking.

**② The charge each mode moves — from the force-constant run itself.** The
force-constant deck asks SIESTA for every atom's Hirshfeld and Voronoi
charge at every step when *Compute IR* is on (`Charge.Hirshfeld`,
`Charge.Voronoi`, § 5.3).

- **One block of each partition at every step**, every atom in each,
  each block summing to zero — measured on a chain of hydrogen atoms
  ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
  § 7).
- **Both partitions are read, every number carries the one it came from,
  and the viewer shows Hirshfeld unless the person picks Voronoi** — how the two differ
  and why Hirshfeld comes first is
  [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
  § 1a; the viewer's switch, [`web/spectra.md`](?doc=web/spectra.md) § 3.2.
- **The result stores the charges; what is asked of them is a view.** The
  record step and the finish read each step's two blocks through SIESTA's
  one reading pass ([`model/parse.md`](?doc=model/parse.md) § 4a) and write
  them whole, in the user order through the deck's order record —
  `partial_charges` (§ 6.2): every atom's charge at every step, by
  partition, beside each step's displaced atom, axis and side, and the step
  $\delta$. Nothing a person chooses is written into the file.
- **The set is the free atoms**, the system the vibration was described
  for — what is held is the still surroundings, not part of the answer —
  and no other set is offered.
- **The infrared view** — one function, `spectra.infrared.infrared_view`
  ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
  § 2) — gives per mode:
  - the free atoms' dipole change $\partial\mu/\partial Q$, a vector, so
    any light direction $\hat e$ is a dot product after the run;
  - its strength along $\hat e$, $A(\hat e)$ — or, where no atom is held,
    the average over a tumbling molecule's orientations
    ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
    § 2.3);
  - its rank, and its mark at the share asked: each mode's `ir_active`, and
    the view's `cut`, by § 6.6's rule — a channel whose strongest strength is
    at or below the infrared's **band floor** (10⁻³ km/mol) holds *no
    band*, and every mode in it reads inactive;
  - the charge the mode moves into or out of the free atoms,
    $\partial q_F/\partial Q$.

  The page's load and a script's `postprocess.infrared_view` ask it through
  one function that answers a result's infrared by where it comes from
  (`spectra.infrared.infrared_view_of`: the charges here, a PySCF result's
  stored dipole change, § 4.6). The view has no file of its own.
- **A result with no charges** — *Compute IR* off (§ 3.1), its `phase_ir`
  *not requested* — states `partial_charges` `null`, and the view says why
  in the result's own facts (`spectra.infrared.no_charges_reason`).

It is the periodic analogue of PySCF's $\partial\mu/\partial R$ (§ 6.4): a
molecular dipole is undefined in a periodic metal
([`science/normal-modes.md`](?doc=science/normal-modes.md) § 4b.7), the
charge on the free atoms, by a stated partition, is not. **On the carried
CO₂** (§ 0) — the carbon held, so the molecule cannot tumble and the
light's direction matters:

- along z, the axis, only mode 3 is active, the antisymmetric stretch
  (§ 1.5); mode 4, the symmetric stretch, reads 8.4·10⁻⁴ km/mol — the
  slight mixing of the two stretches the mesh leaves;
- along x, only the bends; which of the two reads more is arbitrary, since
  a degenerate pair may turn by any angle in the x–y plane — only their sum
  is fixed, which the view states (`degenerate_set_totals`, § 4.5);
- by Voronoi's charges mode 3 reads twice Hirshfeld's: a partition is a
  choice, not a measurement.

The view's own words and numbers:

```python
>>> from molbuilder.postprocess import infrared_view
>>> z = infrared_view("CO2/01_freq/run-0")       # light along z, Hirshfeld charges: the defaults
>>> z.source, z.orientation, z.atoms_label, z.atoms, z.direction_name, z.partition
('charges', 'held', 'the free atoms', (0, 1), 'z', 'hirshfeld')
>>> [(m.index_1based, round(m.intensity_km_mol, 6), m.ir_active) for m in z.modes]
[(1, 0.0, False), (2, 0.0, False), (3, 216.464733, True), (4, 0.000843, False)]
>>> z.cut["words"]
'IR-active above 0.0216 km/mol, a ten-thousandth of the strongest; the widest gap among the strengths, 11.2 decades, lies between 0.000843 and 4.87e-15 km/mol'
>>> x = infrared_view("CO2/01_freq/run-0", direction="x", partition="voronoi")
>>> [(m.index_1based, round(m.intensity_km_mol, 6), m.ir_active) for m in x.modes]
[(1, 0.602095, True), (2, 5.321088, True), (3, 0.0, False), (4, 0.0, False)]
>>> round(infrared_view("CO2/01_freq/run-0", partition="voronoi").modes[2].intensity_km_mol, 3)
433.89
```

**③ The frame set — the motion toolkit's**
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)). A
vibration's **frames** — geometries along its modes, each with the weight
it carries in an average — are written by the motion toolkit, which reads
this calculation's modes and decides nothing a calculation over the frames
needs to know. Two kinds of **frame set**:

- **a mode's own set**, one mode per set — frame 0 the geometry the Hessian
  was taken at, then the frames its state's own rule places along the mode,
  a thermal set's spread stated by a temperature
  ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4;
  [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
  § 5);
- **snapshots of the whole molecule**, every mode drawn from its own state
  ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 3;
  [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
  § 2c).

A mode's own set is asked for by the command `frameset from-mode` or the
spectrum viewer's *Write frame set…*
([`web/spectra.md`](?doc=web/spectra.md) § 4.3); a script asks for either
kind. What every set reads, keeps and writes is the toolkit's
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5); a
transport calculation at every frame is
[`engines/transport.md`](?doc=engines/transport.md) § 2a.9's.

**The PySCF probe** computes at the same nodes a mode's own thermal set is
written at — the thermal state's at the probe's temperature, three by
default — so its SCFs give each orbital's average over the state and its
shift, which the record holds, and the slope, the coupling $g_\nu$ and the
Huang–Rhys factor, which are views the load and a script compute (§ 6.11,
part 4).

**What it costs** (R8): ① and ② nothing beyond reading the result and one
output switch on the force-constant deck; ③ nothing until a calculation is
made of the frames — one device SCF per frame, for the modes chosen.

### 5.11 One run of points — relaxation, force constants and Raman, each SIESTA call a point of the run

A SIESTA vibration is **one run**, as a PySCF vibration is: its relaxation,
its force constants and its Raman are phases of one job — one prep, one
launch, one result in PySCF's shape. SIESTA is a separate program, so each
phase is one or more **SIESTA calls**, and each call runs in a folder of its
own (part 2 says why). The run keeps every call's own records, writes one
result and reports as one run. The science of the Raman is
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.

This section's parts are numbered 1 to 13, with a 7a. Below, *part 3* means
§ 5.11's part 3, and a bare § number means the chapter's own section (§ 6
is the result file).

**The words of this section:**

- **call** — one run of the SIESTA program, in a folder of its own. The
  run machinery calls it a **point**, and a run made of such calls a **run
  of points**: [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)
  owns those words, the run's index and the rules every such run keeps;
  this section says only what is the vibration's own.
- **phase** — one of the run's three kinds of call: `relax`, `fc` (the
  force constants) and `optical`. `relax` and `fc` are one call each;
  `optical` is one call per frame. The result's flags say how far each
  has come: `phase_relaxation` for `relax`, `phase_frequencies` (and
  `phase_ir`) for `fc`, `phase_raman` for `optical` (part 8).
- **optical call** — a SIESTA call with its optical calculation on
  (`OpticalCalculation`). It computes the molecule's optical response at
  one geometry: ε₂(ω), the imaginary part of its dielectric function — how
  strongly it absorbs light at each photon energy. The run makes one at the
  reference geometry and two for every mode, pushed $+\delta Q$ and
  $-\delta Q$ along it, and runs those of the modes the stage's weights put
  on (§ 5.12, part 0); a mode's Raman strength is how the response changes
  between the two. The word *optical* is SIESTA's: `optical/` is the folder
  of these calls, `[optical]` the settings they read.
- **frame** — one optical call's geometry and its ε₂, one row of the data
  file `<label>.optical.nc`. Frame 0 is the reference geometry.
- **the walk** — the job's own bash script: it runs `relax` and `fc`, then
  each optical call the pick names, until it names none (part 3; § 5.12,
  part 0).
- **this machine** — the one where prep and launch run; **the node** — the
  one the job runs on (the same machine when it runs here).
- **the run's index** — `<label>_01_freq.points.json`, at the run's root:
  the run's one record of its calls as the job saw them (part 2).
- **the bundles** — `mb_vibration.pyz` and `mb_monitor.pyz`: zips of
  molbuilder's own code that travel beside every prepared deck — an optical
  call runs its container's copy — since the job's Python has no molbuilder
  installed. `mb_vibration.pyz` holds the vibration's own steps (`plan`,
  `record`, `pick`, `finish-run`); `mb_monitor.pyz`
  the monitor and the two **report steps** every call runs around SIESTA
  (part 3).
- **a call's start** — the file a call starts from, its **seed** (a
  density, `.DM`, from the call before it), and `.continued-from`, the small
  record in its folder naming the call that file came from. Whatever a call
  or a run takes from another run is one **hand-over**: the files copied,
  and that record written
  ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4, *One
  hand-over*).
- **taken over** — a call done in an earlier run, copied whole into a new
  run instead of run again (part 6).
- **the result** — `<label>.spectra.json` and its NetCDF twin
  `<label>.spectra.nc`, at the run's root (§ 6).
- **the kind table** — `molbuilder/data/kind_table.toml`: what each kind of
  calculation is on each engine; here, the vibration's run of points, its
  steps and its export's asks.
- **the ledger** — `jobset-decisions.log`, at the calculation's root: every
  decision a verb took, in order
  ([`execution/checkpointing.md`](?doc=execution/checkpointing.md)).

#### 1. The shape — PySCF's run, in SIESTA's calls

**One stage, `freq`, on both engines: one prep, one launch, one run, one
job.** PySCF's run is one script whose phases call PySCF inside its own
process (§ 4.1). SIESTA's run is a list of calls, walked in order by one
job. Prep fixes every setting in each phase's deck — but the force
constants' first atom, which launch writes where a call continues over runs
(part 6); the job works out only
coordinates — as PySCF's script does with `mol.set_geom_` — and writes them
into `coordinates.fdf` beside the deck, which the deck reads with libfdf's
own include syntax, `%block AtomicCoordinatesAndAtomicSpecies <
coordinates.fdf` (checked on H₂, part 12).

| phase | PySCF, inside its one process | SIESTA, its calls | runs when |
|---|---|---|---|
| `relax` | Phase 0, geomeTRIC (§ 4.2) | one relaxation, the held atoms fixed; its settings are part 9's | the structure is not stated relaxed (`already_relaxed`, § 2.2) |
| `fc` | Phases 1–2: the equilibrium SCF, the Hessian (§ 4.3–4.5) | one force-constant call (§ 5.3–5.4), with the charges SIESTA prints at every step when *Compute IR* is on (§ 5.3); then Python: the modes (§ 5.5) | always |
| `optical` | Phase 3, the polarizability sweep (§ 4.6) | one single point with the optical calculation per frame: the reference geometry, then $+\delta Q$ and $-\delta Q$ along every mode, those of the modes off left out (§ 5.12, part 0) | *Compute Raman* is on (part 9) |
| the finish | the script writes the result | Python: the result and the optical data file, final | always |

**One stage, one model.** Every phase of one calculation computes with the
same basis, functional, mesh and k-points, so a relaxation never serves
modes taken at another model — say, a relaxation at a 5×5×1 k-grid and
400 Ry serving modes at 1×1×1 and 300 Ry. A **displacement sweep** (§ 5.9)
is the one case that measures several models at one geometry, on purpose:
its later stages take the first stage's `relax` call over, so the
relaxation is computed once (part 6). A **Refine Raman** stage (§ 5.12) takes
the first stage's `fc` call over too, and its optical calls alone run at its
own optical settings: one model, the Raman refined.

#### 2. On disk — the stage, and one run holding every record

**The carried CO₂** (§ 0) keeps only what a reader of its result needs;
which files, and why each, is
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6.1.
**A run you make holds the whole tree.** Below, a run made from the
carried CO₂'s description on 2026-11-30 (the label is `CO2`, the stage
`01_freq`; `…` marks files left out):

```text
CO2/                                    THE CALCULATION
  task.json  job-request.json  job-set.json  prepared-with.json
  CO2.template.toml  CO2.source.xyz  CO2.source.molstruct.json
  STAGE-PLAN.md                         prep's plan of the stage, in words
  jobset-decisions.log                  the ledger
  pseudos/  C.psml  O.psml              the pseudopotentials
  01_freq/                              THE STAGE -- prep writes it
    C.psml  O.psml
    relax/  fc/  optical/               one folder per phase the settings turn on, each with:
                                          CO2_01_freq.fdf             the phase's deck (part 4)
                                          CO2_01_freq.run.sh          its run script
                                          CO2_01_freq.finish.sh       the run's end alone (part 6; a copy in the run's relax/, fc/ and optical/)
                                          CO2_01_freq.pick.sh         the pick, before each optical call (§ 5.12, part 0)
                                          CO2_01_freq.plan.sh         the fc call's record step alone (§ 5.12; beside each call with a step after it)
                                          coordinates.fdf             the structure's coordinates
                                          CO2_01_freq.validation.txt  prep's checks of the deck
                                          mb_vibration.pyz  mb_monitor.pyz    the bundles
    launch/
      CO2_01_freq-sweep.run.sh          the walk -- launch writes it (part 3)
      CO2_01_freq-sweep.log             the walk's log
    run-0/                              THE RUN -- one job
      calcdir.json  run.json            the folder's record; the launch record
      CO2_01_freq.points.json           the run's index (below)
      notified.json                     the notifications sent for the run (part 7a)
      CO2_01_freq.monitor.log           the run's own monitor log (part 7a)
      CO2.spectra.json  CO2.spectra.nc  the result (part 8)
      CO2.optical.nc                    every optical call's ε₂, rewritten as each ends (part 8)
      relax/                            A CALL -- a run folder of its own:
        CO2_01_freq.fdf  CO2_01_freq.run.sh  coordinates.fdf  mb_*.pyz  *.psml   the stage's copies
                                        (an optical call holds no mb_*.pyz: it runs optical/'s)
        CO2_01_freq.out                 SIESTA's output
        CO2_01_freq.runwrap.log         the session log
        CO2_01_freq.monitor.log  CO2_01_freq.util.csv  CO2_01_freq.scf-timing.log
        CO2_01_freq.molwatch.log        the run as it happens
        CO2_01_freq.concluded           how the call ended
        CO2.XV  CO2.DM  …               SIESTA's own files
      fc/                               the same, with .continued-from and CO2.FC
      optical/                          a container: the run's own copy of the stage's optical/ files,
                                        the programs its calls run, and next-point, the call the
                                        pick named (§ 5.12, part 0)
        f000/  f001/  …  f008/          one folder per optical call, 1 + 2 × 4 modes: the same, with CO2.EPSIMG
```

**Each call has its own folder** because SIESTA names its files by the
label: two calls in one folder would write over each other's `.DM` and
`.XV`. **Each call is a run folder** (its `calcdir.json` says so,
[`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.1),
so it has what any run has: its own run script, monitor, session log, SCF
timing log and conclusion. The `optical/` folder between the run and its
optical calls is a **container**: no SIESTA call runs in it — only the
pick, before each call, and the run's end where no call's end ran it, a
call never picked (§ 5.12, part 0). **Once per run,
at its root**: the launch record, the index, the result and the optical
data file. `coordinates.fdf` carries no label: its name is fixed, and the
list of a run's files names it, so the file card and the checkpoint know it.

**A run keeps its files.** The optical calls are opened while the run goes,
so the run holds its own copy of what they run from: when the run is
opened, its `optical/` container gets the stage's `optical/` files — the
deck, the run script, `coordinates.fdf`, the bundles — and the calculation's
pseudopotentials, and every optical call is filled from that copy. A prep of
the stage while the run is queued or going therefore changes only the next
launch ([`execution/job-request.md`](?doc=execution/job-request.md) § 5).
The code that plans the optical calls is the run's own too: the `fc` call's
record step runs from the bundle in the run's `fc/` folder. The container's
copy holds no result: the Results tab opens nothing in it, and lists its
files by their rows in the run-file catalogue (`runfiles`).

**The run's index** holds one entry per call. An optical call's, from the
run above (abridged: `…` marks keys left out):

```text
{
  "rel": "optical/f005",
  "words": "mode 3 (1245 cm⁻¹), +δQ",
  "phase": "optical",
  "round": "optical",
  "needs": ["fc"],
  "must_hold": [["CO2.EPSIMG", "CO2.EPSIMG"]],
  "verdict_counts": true,
  "planned_by": "fc",
  "taken_from": null,
  "started": "2026-12-01T05:38:48Z",  "ended": "2026-12-01T05:38:57Z",  "exit": 0,
  "verdict": {"of": "SCF", "converged": true},
  …
  "facts": {
    "mode": 3,  "side": 1,  "frequency_cm1": 1244.6154290282764,
    "dq_amu12_ang": 0.11950605856944498,
    "coordinates_from": "the reference geometry displaced by +1 δQ along mode 3",
    "seed": "CO2.DM",  "seed_from": "fc, copied by the walk",
    …
  }
}
```

Every key but `facts` is every point's (its round — the points walked and
reported together, a vibration's call's round its phase — what it needs,
what it must leave, whether its verdict counts, who planned it, the stamps
the report steps write, and the keys left out here, `step_error`, `not_run`
and `outcome`; [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)
§ 2.3). The **facts** are the vibration's: the call's mode and side, its
frequency and $\delta Q$, where its coordinates and its seed came from, and
its deck's and coordinates' sha256; the `relax` call's entry adds the
relaxation record, the `fc` call's the number of modes. The run's own facts,
at the index's top, are the phases it walks and the selection as asked and
as applied, with $\delta$ and the Raman step:
`{"phases": ["relax", "fc", "optical"], "selection": {"asked": {"modes": "all", …}, "applied": [1, 2, 3, 4], "delta_ang": 0.02116708843612, "step": {"rule": "force_constant_step", "zero_point_fraction": null}}}`.

**Who makes each folder and file.** Everything that can be known before the
job runs is made on this machine, by prep or launch, and every hand-over is
launch's decision, written in the ledger
([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4). The node
makes only what cannot be known before the force constants exist: the
optical calls.

| who | where | makes |
|---|---|---|
| **prep** | this machine | the stage folder, `01_freq/`: one folder per phase the settings turn on — `relax/` unless the structure is stated relaxed, `fc/`, and `optical/` when *Compute Raman* is on — each with its deck, run script, `coordinates.fdf`, deck checks and bundles; `launch/`, with the queue's header where the job is queued; and the first run, `run-0/`, opened: its `relax/` (when on) and `fc/` calls and its `optical/` container, each filled from the stage |
| **launch** | this machine | each later run, `run-<n>/`, opened the same way; the run's launch record, `run.json`; the walk and its log in `launch/`; the run's index, listing every call it can know; each prepared call's `.continued-from` where it starts from another call; on a launch again, the calls it takes over, copied whole (part 6), and the rest opened again with what is their own — a force-constant call it continues, the first atom it goes on from, written into its deck (part 6); where its dry pick finds nothing, how the pick ended (§ 5.12, part 0) |
| **the walk** | the node | each call's run script, in order; each call's seed, copied into its folder just before it runs (part 3) |
| **each call's run script** | the node | SIESTA's run in the call's folder — its output, its logs, its conclusion, SIESTA's own files — with the two report steps around it (part 3) |
| **the record step after the `fc` call** | the node | the modes and the result; each optical call planned, every mode's — its folder filled from the run's `optical/` copy with what is its own, its coordinates, its `.continued-from` and its index entry (part 3's per-phase table) |
| **the pick, before each optical call** | the node | the call to run next, `optical/next-point`, its stamps in the index; nothing when no mode on is left (§ 5.12, part 0) |
| **the record step after each optical call** | the node | its ε₂ into the optical data file |
| **you** | the machine the job runs on | the stage's `raman-order`, any time — the weights the next pick reads (§ 5.12) |
| **the finish step** | the node | the result and the optical data file, final |

**Where each datum is stored.** The run stores what it computed; what is
computed from that when asked — the Raman strength at a laser — is never
written into the run (part 10).

| data | file | where |
|---|---|---|
| SIESTA's own files of a call | `.out`, `.FC`, `.DM`, `.EPSIMG`, … | the call's folder, never moved |
| what each call is, what it starts from, how it ended as the job saw it; the finish's end | the run's index, `<label>_01_freq.points.json` | the run's root |
| the notifications sent for the run | `notified.json` | the run's root |
| the modes, the charges, the relaxation record, the optical calls' citation | the result, `<label>.spectra.json` and `.spectra.nc` | the run's root |
| every optical frame's ε₂(ω); the settings the calls read; each frame's mode, side, $\delta Q$, positions and SCF facts | `<label>.optical.nc` | the run's root |
| the walk's log | `<label>_01_freq-sweep.log` | `01_freq/launch/` |

**Why `-sweep` in the walk's names.** Every run of points' walk is named
`<label>_<stage>-sweep…` — a transport bias sweep's too. The name has
nothing to do with the displacement sweep of § 5.9.

#### 3. How the phases are joined — the walk, shell and Python

One run, in the order its steps happen: launch on this machine, then the
job's walk running each call's run script, whose report steps run the
vibration's own steps around SIESTA and write the run's index:

```mermaid
sequenceDiagram
  autonumber
  participant L as launch, on this machine
  participant W as the walk, bash
  participant R as the relax call
  participant F as the fc call
  participant O as each optical call
  participant X as the run's index
  participant D as the run's result files
  L->>X: every call it can know, relax and fc
  L->>W: the job starts
  W->>R: its run script
  Note over R: the plan step, then SIESTA relaxes,<br/>then the record step
  R->>X: its end, and the relaxation record
  W->>F: relax's .DM copied in, then its run script
  Note over F: the plan step writes coordinates.fdf<br/>from relax's last geometry,<br/>then SIESTA nudges every free atom
  F->>D: the record step: the modes, into the result
  F->>X: its end, and each optical call planned at ±δQ
  loop the walk's loop, each optical call the pick names
    W->>X: the pick, in optical/: the call to run next, by the weights
    W->>O: fc's .DM copied in, then its run script
    O->>D: the record step: its ε₂, into optical.nc
    O->>X: its end
  end
  Note over O,D: the run's end, once: at the last call's end,<br/>or, a call never picked, when the pick names none —<br/>the index closed, those calls left out,<br/>then the finish step writes the result final
```

**The walk** is a bash script launch writes into `launch/`. It activates no
environment and runs no Python itself: the job's Python runs inside each
call's run script, with the job's own environment
([`execution/scheduler.md`](?doc=execution/scheduler.md) § 6a). An excerpt
of the run above's walk, its logging left out:

```bash
: "${MB_JOB_STARTED:=$(date +%s)}"
export MB_JOB_STARTED
run_member "freq@relax" "run-0/relax" bash "CO2_01_freq.run.sh" -np 8 -omp 1 && _ok_0=1 || …
if [ "${_ok_0}" -eq 1 ]; then
    if cp -f run-0/relax/CO2.DM run-0/fc/; then
        run_member "freq@fc" "run-0/fc" bash "CO2_01_freq.run.sh" -np 8 -omp 1 && _ok_1=1 || …
    …
fi
if [ "${_ok_1}" -eq 1 ]; then
    while :; do
        if ! ( cd run-0/optical && bash CO2_01_freq.pick.sh ) >> "$LOG" 2>&1; then …; break; fi
        _want=""
        if [ -f run-0/optical/next-point ]; then IFS= read -r _want < run-0/optical/next-point || true; fi
        [ -n "${_want}" ] || break     # the pick named none: the calls end
        _d=run-0/optical/"${_want}"/
        …
        if ! cp -f run-0/fc/CO2.DM "$_d"/; then …; continue; fi
        run_member "freq@optical@$_n" "$_d" bash "CO2_01_freq.run.sh" -np 8 -omp 1 || true
    done
    ( cd run-0/optical && bash CO2_01_freq.finish.sh ) >> "$LOG" 2>&1 || …   # the run's end, once
fi
```

- `MB_JOB_STARTED` is the run's start, set once, so every call's time
  limit counts what is left of the whole run's (part 7a).
- Each call is one `run_member` line: its name, its folder, its run script.
- **Each call's seed is copied by the walk just before it runs**: `fc` gets
  the relaxation's `.DM`, every optical call the force constants' `.DM`. A
  force-constant call continued from its last run gets that run's own
  instead, handed over by launch with the plan (part 6). No Python step
  copies a file.
- **The loop** walks the optical calls the force constants planned —
  folders that did not exist when launch wrote the walk — **as the pick
  names them**: before each call the pick script, in `optical/`, names the
  next by the stage's weights in `next-point`, and the loop runs it; naming
  none ends the calls, and the run's end runs in `optical/`
  ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2,
  *The kind's pick*; § 5.12, part 0).
  On a launch again it passes over the calls taken over. It runs only after
  `fc` -- on a *Refine Raman* stage, after the `fc` call it took over has
  planned this stage's calls again (§ 5.12); one optical call failing stops
  no other (`|| true`).
- What builds on a failed call does not run (part 5).

Its log counts the walk's three steps — `relax`, `fc` and the loop — and
holds a line as each call starts and ends; the run of part 2's:

```text
[walk] 2026-11-30T22:36:19 start steps=3 per-step-bound=none job=none node=… alloc_ntasks=unset alloc_cpus=unset
[walk] 2026-11-30T22:36:19 -> freq@relax starts
[walk] 2026-11-30T22:36:45 <- freq@relax finished rc=0 took=26s
[walk] freq@fc: starts from run-0/relax/CO2.DM
[walk] 2026-11-30T22:36:45 -> freq@fc starts
[walk] 2026-11-30T22:37:33 <- freq@fc finished rc=0 took=48s
[walk] 2026-11-30T22:37:33 -> freq@optical@f000 starts
…
[walk] 2026-11-30T22:39:48 done fails=0
```

**Each call's run script** is prep's SIESTA run script for its phase: the
environment, `mpirun` with its ranks and binding, `MaxWalltime` from what is
left of the job's time limit, the output copied to its SCF timing log, its
own monitor (part 7a), its ending judged, its conclusion. Around SIESTA it
runs **the two report steps** every point of a run of points runs
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 3):
`mb_monitor.pyz point started` before SIESTA and `point ended` after it,
whether SIESTA succeeded or not. They stamp the run's index, send the run's
events, and **run the vibration's own steps in their place** — verbs of
`mb_vibration.pyz`, run with the job's own Python, as the kind table names
them (`steps = { before = "plan", after = "record", finish = "finish-run", pick = "pick" }`):

| step | runs | does |
|---|---|---|
| `plan <deck>` | before SIESTA, from `point started` | writes the call's coordinates where they come from another call (the per-phase table below), and records in the call's index entry its deck's and coordinates' sha256, where the coordinates came from and its seed — a continued call's, its last run's, handed over by launch. **If it fails, the call fails**: SIESTA is not started, and the conclusion names the step — *finish failed (mb_vibration.pyz plan)* |
| `record <deck> <out> --exit <rc>` | after SIESTA, from `point ended`, whether SIESTA succeeded or not, once the call's end, exit code and verdict are stamped | writes what the call came to (the per-phase table below), asking the one done rule whether the call is done (part 6). After a clean SIESTA, **if it fails, the call fails** — *finish failed (mb_vibration.pyz record)*. It sends nothing: the run's events are the report step's |
| `pick <deck>` | in the run's `optical/`, from `point pick`, before each optical call (the pick script) | names the call to run next by the stage's weights in `optical/next-point`, stamping it picked and each call's turn; nothing when no mode on is left, its end recorded (§ 5.12, part 0; [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2, *The kind's pick*). It sends nothing |
| `finish-run <deck>` | once: from `point ended` of the call that leaves none to run — every call listed has ended, or builds on a call that did not run (part 5) — or, at the optical loop's end, from `point finish` in `optical/`; after the index is closed, the calls never picked stamped *left out* | writes the result and the optical data file final. The report step then stamps the finish's entry in the index (started, ended, exit code) and sends the run's `finish` (part 7a); a finish that exits non-zero makes the run failed |

No step knows whether it is first or last: the index and the notification
record decide, so a launch again that runs three optical calls finishes
after its third and sends one `finish`. **The shell runs SIESTA, always
through a run script prep wrote; Python decides coordinates and writes
records.** No setting is chosen in the job: each is in the deck prep wrote,
or launch wrote — a continued force-constant call's first atom (part 6).

**Each phase, step by step.** Here $R_0$ is the force-constant run's
reference geometry, $Q$ a mode's coordinate (in amu½·Å), $\delta Q$ the
push along it (part 9), and $L$ the mode's vector: each atom's move per unit
$Q$, a row of x, y and z per atom, zero on a held atom (§ 6.11, parts 2
and 6). This table is the one statement of what each phase's call reads
and writes:

| phase | its coordinates (the plan step) | its seed (copied by the walk) | what the record step writes |
|---|---|---|---|
| `relax` | the structure, its held atoms listed first (§ 5.2) — prep's `coordinates.fdf`, copied with the folder | none — or, when a launch again runs a `relax` call that was not done, that call's own last files (part 6) | into its index entry, the relaxation record — its moves, its largest force, the fingerprint of the geometry reached — read from its output. The `fc` call's plan step reads the geometry itself from that output |
| `fc` | the relaxed geometry, read from the `relax` call's output; the structure itself when it is stated relaxed | `relax`'s `.DM`; its `.continued-from` written by launch — or, when a launch again continues an `fc` call not done, that call's own last `.DM`, handed over by launch, which also writes its first atom (part 6) | the modes, the result and the optical calls (below), read from the call whole (part 6) |
| `optical` | frame 0: $R_0$; each other frame: $R_0 \pm \delta Q\,L$, written by the `fc` call's record step as it planned the call (`vibration.displaced`, the rule a frame set is written by too) | `fc`'s `.DM` — $R_0$'s density, from which every displacement of the force-constant run started (§ 5.3; frame 0 then converges in one SCF iteration, part 12); its `.continued-from` written by the `fc` call's record step, or by launch when it opens the call again | its ε₂(ω) and its SCF facts, into `<label>.optical.nc` |

**The `fc` call's record step**, in order — the result written last, so a
planning that fails leaves no result on disk for an analysis it never
finished:

1. **The modes.** The analysis (§ 5.5) derives the modes and the charges,
   read once from the force-constant call.
2. **The optical calls planned** — one per frame, for every mode (§ 5.12,
   part 0), each mode pushed $\pm\delta Q$ by the Raman step (part 9). For
   each call: its folder, opened and filled from the run's `optical/` copy
   with what is its own — its deck, its run script, the pseudopotentials,
   never the programs; its `coordinates.fdf`, $R_0 \pm \delta Q\,L$;
   its `.continued-from`, naming this run's `fc`; its index entry, with its
   mode, side and $\delta Q$.
3. **The step**, its rule, $f$ and $\delta$, into the index's `selection`;
   a mode the zero-point rule could not take is named in the call's
   session log.
4. **The optical data file**, `<label>.optical.nc` at the run's root, every
   frame pending — where calls are planned.
5. **The result**, at the run's root: the modes and the charges, with
   `phase_raman` *running* where optical calls are planned (part 8), and
   where none is, *not requested* (*Compute Raman* off).
   The first call to run is the pick's, before it (§ 5.12, part 0).

**What the steps rest on.** The phases table,
`siesta/vibration_phases.PHASES`, is data: each row holds the phase's name,
its deck part, the setting that turns it on, where its coordinates and its
seed come from, what makes its call done (part 6), its warm-files section,
the phases it needs, what a launch again does with a call not done, and the
phase whose call plans its calls. Prep writes the decks and run scripts from
it. The SIESTA vibration's points declaration
(`spectra/vibration_points.py`, named in the kind table) answers every
reader of the run's calls from it — the walk, `status`, the Results tab.
Each call's index entry carries what it must hold and whether its verdict
counts, so the job judges it with no molbuilder installed
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.2,
§ 2.3). The steps read the call's row and call the same functions prep and
the finish use, with nothing of their own but the verb that walks the table:

| what it does | module | who else calls it |
|---|---|---|
| reads the previous call's output: the relaxed geometry; the force-constant run's reference geometry, charges and version | `parse/engines/siesta_reader.py`, SIESTA's one reading pass, with `siesta_frames.py` | every reader of a SIESTA output |
| reads the force-constant call whole — its parts (`call_parts`), each run's `.FC` into the Hessian, and $\delta$ | `spectra/siesta_vibration.read_force_constant_run`, each `.FC` by `parse/engines/siesta_fc.py` | the record step after the force constants, each optical call's record step, the finish, the finish by hand, the displacement sweep (§ 5.9) |
| the modes | `spectra/vibrational_analysis.py` → `results.result_modes` → `normal_modes.vibrational_modes` | the PySCF route (§ 4.5) |
| which modes | `spectra/selection.select_modes`, on *Raman for* as the deck's `vibration` block states it — on SIESTA, which modes are on where the stage's `raman-order` gives no line (`selection.mode_weight`, § 5.12, part 0) | the PySCF route |
| the frames $R_0 \pm \delta Q\,L$, and $\delta Q$ | `vibration.displaced`; `vibration.raman_step_q` (part 9) | the frame-set maker (§ 5.10 ③) |
| the coordinates file | `siesta/deck_lines.coordinates_rows` | every SIESTA deck, TranSIESTA's too |
| a call's folder: made, stamped, filled from the run's copy | `calcdirs.record` and the copier, `jobset/planned.bring` | launch, on this machine |
| every file's name | `runfiles` | every writer and reader of a run's files |
| the phases table, a call, its index entry, the count's words | `siesta/vibration_phases.py` | `status`, launch, prep, the monitor, the Results tab |
| the run's index and its rules — ran, done, still to run, the run's state | `runpoints` ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.3, § 4) | launch, the report steps, the monitor, `status` |

The verbs live in `spectra/siesta_vibration.py`, the SIESTA route's
job-side module: the counterpart of the PySCF script's phase code (§ 4.1),
one module reading a table rather than code written per deck.

#### 4. The one deck writer, every frame — nothing is a template

Each phase's deck is written at prep by the writer of every SIESTA deck,
`siesta/input.spec_for(…, calculation="vibration", part=)`, from the
structure with its held atoms listed first (§ 5.2). What every geometry of
one structure shares is written once: the labels, the held atoms in
`Geometry.Constraints`, the atom-order record, and the cell and placement in
the `ATOM-METADATA` and `engine-offset` record blocks (§ 5.3). So one deck
serves every call of a phase. What differs per call is its coordinates, in
`coordinates.fdf`, and what the call is, in the index and the data file — a
force-constant call continued over runs its first atom too, in its run's
copy of the deck (part 6) — as
PySCF records its displacements in its result, not in its script. The three
decks share the stage's one name, `<label>_01_freq.fdf`, each in its phase's
folder, and `part` chooses their sections:

| part | its sections | its record blocks |
|---|---|---|
| `relax` | the relaxation settings (part 9) | atom metadata and engine offset; no `vibration` block |
| `fc` | § 5.3's force-constant section and block — with the charges at every step when *Compute IR* is on — and the start state | atom metadata, engine offset and the `vibration` block (below) |
| `optical` | a single point (`MD.TypeOfRun CG`, `MD.Steps 0`) that reads the density it finds and never a saved geometry (`DM.UseSaveDM .true.`, `MD.UseSaveXV .false.`); the optical section from part 9's settings, each keyword checked against SIESTA's manual before it is written (§ 7, I21) | atom metadata and engine offset; no `vibration` block |

Each deck names the bundle its steps run from.

**The `vibration` block** states what no SIESTA keyword states, so nothing
is stated twice (§ 6.10, part 1): $\delta$ is `FC.Displacement`, the
light's direction the optical deck's `Optical.Vector`. The carried CO₂'s
`fc` deck holds it as § 5.3 shows, with each key's meaning.
`raman` holds *Raman for* and its range, the Raman step and its fraction
(part 9) — `null` with *Compute Raman* off. The block's reader
(`deck_record.extract_vibration_record`) refuses no key; the force
constants' reader (`read_force_constant_run`), which the record step and the
finish both read through, refuses a block with no `raman` or no
`masses_amu` (`VIBRATION_RECORD_ASKED`), naming *prepare the stage again*.

**Every reader of a deck follows its include.** `parse/fdf.py`'s
`read_deck` inlines `%block Label < Filename` from beside the deck, as
SIESTA's own fdf reader does, and every reader of a deck's file reads
through it: the atoms a deck holds, the engine atom index, the
same-calculation check, the deck's geometry difference, prep's read-back
check, and the run script's echo of what SIESTA will read. `read_fdf`,
handed text that still holds an include, refuses it, naming `read_deck`.
Prep writes **the structure's** `coordinates.fdf` beside every phase's deck,
so each is a whole deck prep's checks read; every call's folder gets its own
file, which is what SIESTA reads.

#### 5. When a call does not end normally

The words for a call's state — *failed*, *not run*, *not done* and the
rest — are [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)
§ 1.3's.

- **What builds on a failed call does not run.** No force constants after a
  failed relaxation; no optical call after failed force constants. An
  optical call that fails leaves the others to run, since each builds only
  on `fc`. Which phase builds on which is the phases table's, written into
  the walk (part 3).
- **A call the walk never ran is *not run*, never *failed***: it did not
  run. Once no call is left it is stamped with why — *it builds on the
  relaxation, which failed* — and the count says it beside the calls that
  failed (runs-of-points § 4.5).
- **A relaxation that stopped at its step cap without converging is done**
  — a `relax` call is done once it finished, converged or not (part 6). The
  force constants run on it, and the finish's stationarity verdict warns
  (§ 5.5). To relax further: launch again with `--cold`, or restore the
  state saved before the first launch
  ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.0) and
  prepare it with more steps.
- **The finish runs on whatever ended**, and the result states what exists:
  the modes when `fc` is done — with no force constants done it writes
  nothing, and the run's state says why; a mode's Raman when both its sides
  are done, else the reason.
- **The run's state** (part 7) is *failed*, naming the first call short of
  done — or the finish — and why; a call the walk never started is named
  *not run*.

#### 6. Launched again — warm takes over every call done

**Every launch is a new run.** What a new run reuses is the rule every run
of points keeps ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)
§ 3, *Plan the walk*); launch decides it on this machine (part 2), and each
call reads the decision:

- **warm**, the default, **takes over** each call that is **done** in the
  stage's latest run: the call's folder is copied whole into the new run,
  except the engine's scratch and passing files no copy carries (an optical
  call's `.contrib.EPSIMG`, part 8), and the run's index names the call that
  computed it (`taken_from`, one hop) — the one record;
- **cold** (`--cold`) takes nothing over.

**When a call is done** is its phase's rule:

| phase | done when |
|---|---|
| `relax` | it finished, converged or not (part 5) |
| `fc` | it finished, its SCF converged, and its `.FC` lies beside it — the analysis refuses force constants whose rows are not 6 × (free atoms) × (all atoms) (§ 5.5); of a call continued over runs, its last run so, its runs together covering the free atoms (below) |
| `optical` | it finished, its SCF converged, and its `.EPSIMG` lies beside it |

In every phase, a call whose own step failed is not done: its conclusion
names the failed step, so it did not finish (runs-of-points § 4.1).

**One rule, asked in two places.** This machine asks it, for `status` and
for launch's take-over; the job asks it over the run's index, for what the
record and finish steps build on, for the run's state the report step
sends, and for where a call's monitor says its run is
([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.8). Both
read the same three things, each carried in the call's index entry:

- whether the phase's verdict counts;
- the verdict, read from the call's output by one reader and stamped into
  the index by `point ended`;
- the sentence for a call that finished but is not done: *finished, not
  converged (SCF NO)*, *finished without `<label>.FC`*.

So a call the job counts done is one `status` counts done. **A call needs a
converged SCF to be done even when *Abort if the SCF hits its cycle cap*
(`scf_must_converge`) is off**: that setting only lets SIESTA carry on past
an SCF that did not converge; the call is still not done, in both places.

**A call not done runs again in the new run** as its phase's row below
says — from its start, or continued from its last run, launch copying that
run's files by the row's warm-files section. **The stage's job lists the
files a launch again hands over, for each phase that continues**
(`siesta_rung.job_facts`, from each phase's warm-files section): the
relaxation's `.XV .DM .CG` where the stage relaxes, the force constants'
`.XV .DM` in every stage — a stage stated relaxed too — and none where the
stage starts clean. Prep's plan of the stage (`STAGE-PLAN.md`, its *restart
files it declares* column) and `status <stage>` name them:

| phase | a call not done, launched again | its warm-files section |
|---|---|---|
| `relax` | continues from its own last geometry, density and optimiser history, copied into the new run's `relax/` by launch — one hand-over, its `.continued-from` naming the last run's call: *continued from* — as any relaxation launched again does (`restart`, `continue` by default) | `[optimization]` |
| `fc` | continues from the whole atoms the runs before it finished, at the atom launch writes into its deck (below) — one hand-over, its `.continued-from` naming the last run's call: *continued from*; a call with nothing to go on from walked from its start (below) | `[vibration]` (§ 5.3), `resumes = true` |
| `optical` | again, from this run's `fc/` density, as the loop seeds it | `[optical]`: `.EPSIMG` its product; `.contrib.EPSIMG` the engine's scratch, kept beside the call ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 4.2a); `resumes = true` |

**A force-constant call continued over runs** *(the person, 2026-12-22:
"force constant is a designed step by ourselves … there is no reason why we
cannot continue a fc calculation from one of the designed movement"; "we
should not bump up version or change file/dir format"; "for fc calculation,
all position and the fc calculation for each movement of atoms should show
up in the result tab and also for the next optical calculation")*. A
force-constant call is $1 + 6\,n_{\mathrm{free}}$ SCFs (§ 5.4): on a junction
of 12 free atoms at about 80 min an SCF, about 97 h, past a 72 h time limit. A
call not done continues from the **whole atoms** the runs before it
finished:

- **Why the parts join exactly.** Each block of `.FC` is one movement's
  $(F_{\mathrm{ref}} - F)/(\pm\delta)$, and an atom's force constant along
  an axis is the mean of its two sides, $-[F(+) - F(-)]/2\delta$ (§ 5.5): the
  reference force cancels within each pair of sides, and an atom's six
  movements are made in one run. Every movement's SCF starts from the
  reference density (§ 5.3), so two runs at one geometry, of one
  calculation but for their range, give the table one run gives, to the
  SCF's tolerance.
- **Where it goes on is launch's decision** — what can be known before the
  job runs is made on this machine (part 2). SIESTA starts a force-constant
  run at an atom (`FC.First`) and moves each atom six times, so the next run
  starts at the first free atom the runs before it did not finish whole: its
  last run's `FC.First` and the whole atoms that run's `.FC` holds (§ 5.4).
  Launch, as it hands the call its last run's files, writes that atom into
  this run's copy of the deck — the `FC.First` line as the deck writer
  spells it (`siesta/vibration_deck`), with a comment beside it,
  *continues 01_freq/run-0/fc: 8 of 12 free atoms done*; `FC.Last` as
  prepared — one of its planned writes beside the files it hands over
  (`materialize.hand_over`). It is the one line launch writes into a deck
  ([`execution/architecture.md`](?doc=execution/architecture.md) § 2.2).
  The atom, the comment and launch's words are one answer, the
  declaration's `continues_at` (`spectra/vibration_points`, over the call's
  parts below;
  [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.2),
  so they cannot disagree; launch's line says it, and the ledger keeps that
  line. The atom is said as SIESTA's — its number in the deck, held atoms
  first, never the person's own (`model/overview.md` § 2.2a). The movements
  the stopped atom finished, five at most, run again;
  launch's words count them — *the stopped atom's 1 movement runs again*,
  *… 3 movements run again* — and say nothing of them where the run stopped
  before its next atom's first movement ended.
  Each run's deck says what its SIESTA ran. Nothing else is compared: a
  launched stage's runs are one calculation — prep refuses another
  ([`execution/job-system.md`](?doc=execution/job-system.md) R-P5, *Every
  refusal*) — and the call's coordinates are the relaxation's, taken over
  whole.
- **What it starts from**: the files launch hands over — the last run's
  `.DM`, the reference density converged (§ 5.3) — and the coordinates every
  force-constant call has: the relaxation's, or the structure's where the
  stage is stated relaxed (part 3).
- **Nothing to go on from: it starts over, and says so.** A call whose
  runs hold no free atom whole — its last run stopped in the reference SCF
  or the first atom's movements, which run again either way — or hold every
  one (their last SIESTA ended, its record step did not) starts over. So
  does a call its last run left none of the files — the job ended before
  it, or the stage is set to start clean — as any point of a run of points
  does ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)
  § 1.2). Each is walked from its start, as in a first run: nothing handed
  over, its range whole, its start the relaxation's density, recorded as a
  first run's is (*started from* the relaxation's call; *from what prep
  wrote* where the stage is stated relaxed). One question decides it,
  `continuation.warm_left`, which asks the kind's `continues_at`, so the
  walk, the words and the run's record agree. A call that ran is said with
  its reason — *the force constants, not done, start over -- 01_freq/run-0
  finished none of them*; *…, start over -- every free atom is in
  01_freq/run-0, but the call was not recorded done*; a call that never
  began, its relaxation having used the time, is said no more than in a
  first run. Never a refusal.
- **Each run keeps what its SIESTA did.** No file is copied, merged or
  rewritten. run-0's `fc/` holds its whole atoms and the movements of the
  atom it stopped in, and reads *failed* as it ended; run-1's holds its own
  reference step and the atoms it moved, its `.continued-from` naming
  run-0's call. A run whose force constants a later run continues is part
  of that call, and is kept with it.
- **The call's parts** are one function's, which travels with the job
  (`siesta_vibration.call_parts`): from a call's folder back — a call taken
  over to the call it was taken from (its index entry's `taken_from`, one
  hop), then each run's `.continued-from` while it reads *continued from*
  (`runrecord.point_source`), never past *started from*, the call's start
  in its first run — the call's runs in order, **each giving its whole atoms
  from its `FC.First`, up to the next run's `FC.First` or as far as its
  `.FC` holds whole atoms, whichever comes first**. A run that finished no
  whole atom gives none. A call one run gave whole — taken over or not — is
  read where it is opened, as before: it has no parts to say, and its
  result cites its own deck. Launch's count is read from the parts, and so
  are the Results tab's frames of the runs before the one opened — that run
  shows each of its own movements, the one it is in or stopped inside too
  ([`web/trajectory.md`](?doc=web/trajectory.md) § 4).
- **The call is read whole, by its one reader**, `read_force_constant_run`
  (§ 5.5), which asks the parts: each run's force constants for the atoms it
  gives; the reference geometry and forces from the reference step of the
  first of its runs that gives an atom (the same geometry in every run, so
  the Results tab's frames and the analysis share one reference); each
  movement's charges from the run that gave its atom; the nudged range the
  call's whole; the deck's `vibration` block — the masses, *Raman for*, the
  temperature, the molbuilder that prepared it — from its last run's deck,
  the one prepared for the run that computes now. Every reader of the force
  constants reads through it: the record step after the call (the modes,
  the optical calls planned), each optical call's record step, the finish
  and the finish by hand (§ 5.5), and the displacement sweep (§ 5.9). Its
  identity, wherever force-constant calls are compared (the merged Raman
  table's *one call*, § 5.12), is its last run's call; its result cites its
  first run's deck, whose range is the call's (§ 6.2, `config`).
- **The range is the run's**: SIESTA's own reading of *the same
  calculation* sets `FC.First` aside, as it sets the run settings aside —
  two decks that differ only in the atom a force-constant run starts at are
  one calculation ([`execution/job-request.md`](?doc=execution/job-request.md)
  § 6, its owner). So a continued run's deck is still the stage's: the Run
  panel's *Deck* row and its *check report* read as before (`runs.Run.current`,
  [`model/parse.md`](?doc=model/parse.md) § 5d.4). Prep's check of a
  launched stage is unchanged by it: a changed set of held atoms changes
  `Geometry.Constraints` and the coordinates, which it still reads.
- **Done** is the last run's, by the table above, and the runs together
  covering the free atoms: the record step's reading refuses runs that do
  not, its failure the call's `step_error`.
- **On the Results tab** each run's `fc/` stays on the ladder as its own
  call, the result at the run's root is the whole call's, and the call's
  frames are the steps its force constants are read from in the runs
  before — the reference, then the movements — then every movement of the
  run opened
  ([`web/trajectory.md`](?doc=web/trajectory.md) § 4).

**An example, step by step** — the junction this was made for. Say its deck
has 40 atoms: 28 gold atoms held, listed first, and 12 free, SIESTA's atoms
29–40. Say each SCF takes 82 minutes; the run card's time limit is 72 hours,
and SIESTA stops itself 10 minutes before it.

1. **run-0 runs out of time.** Its force constants start with `FC.First 29`,
   `FC.Last 40`. In its time SIESTA finishes 52 SCFs — the reference, the
   six movements of each of the first 8 free atoms (48), and 3 movements of
   the 9th — and stops during the 9th atom's fourth movement. `run-0/fc/`
   holds its output, steps 0–51 (the reference and 51 movements); its
   `JUNC.FC`, the header and 51 blocks of 40 rows — 8 whole atoms and 3
   blocks of the 9th; and its `JUNC.DM`, the reference density. The call
   reads *failed*, stopped at its time limit, and the run has no result.
2. **You prepare the stage again with the same settings, and launch.** The
   prep is needed once, because run-0 was prepared by a release before force
   constants could continue: launched without it, launch refuses, naming
   the prep, and `status` gives the prep as its group's step
   ([`job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b, *Refused
   at acting*). A stage prepared since is launched again as it is. Launch reads run-0's `fc/`: its deck starts at SIESTA's atom 29 and
   its `.FC` holds 8 whole atoms, so the call goes on at SIESTA's atom 37.
   Its line says *runs the force constants (from run-0/fc: JUNC.XV, JUNC.DM;
   8 of 12 free atoms done, goes on at SIESTA's atom 37 -- the stopped
   atom's 3 movements run again)*. It writes `FC.First 37`, with its comment, into
   `run-1/fc/`'s copy of the deck, and hands it run-0's `JUNC.DM`.
3. **run-1 runs.** SIESTA reads that density, so its reference SCF
   converges in a few iterations, then moves atoms 37–40: 24 movements,
   about 33 hours. `run-1/fc/` holds its own output (steps 0–24), its own
   `JUNC.FC` (24 blocks) and its `.continued-from`, naming
   `01_freq/run-0/fc`. Nothing in run-0 is changed.
4. **The record step reads the call whole** — atoms 29–36 from run-0's
   `.FC`, 37–40 from run-1's, the reference from run-0's step 0 — computes
   the modes, writes the result at `run-1/` and plans the optical calls. The
   result states `fc_range_engine_1based` `[29, 40]` and cites run-0's deck,
   which starts at 29.
5. **On the Results tab**, run-1's `fc` shows 73 frames, steps 0–72: steps
   0–48 from run-0, the rest run-1's, as its status line says — *steps 0–48
   from 01_freq/run-0/fc; the rest this run's*. Run-0's 3 movements of atom
   37, made again in run-1, are not shown. Run-0's `fc`, opened, shows its
   own 52 steps and the movement it stopped inside, *Stopped*. While run-1
   works, its movements appear one by one after run-0's 49 frames. In a notebook, `read_steps(".../run-1/fc")` gives the same 73
   steps, and `read_steps(".../run-0/fc")` run-0's 52 finished ones.
6. **If the optical calls run out of time in run-1**, the next launch takes
   the force constants over into run-2, and run-2's `fc` still shows the
   whole call, its status line *steps 0–48 from 01_freq/run-0/fc, 49–72 from
   01_freq/run-1/fc*.

**Which calls a run took over** is launch's decision, recorded in the run's
index (each entry's `taken_from`), and `status` reads it there. A `relax`
call or an `fc` call continued warm ran in its own run — walked here,
continued from its last run's files — so it was not taken over. A call taken over keeps its
entry's facts and outcome, and no stamp: it did not run in this run — a
*Refine Raman* stage's taken-over `fc` call runs its step after the engine
alone, to plan the stage's optical calls: it writes its outcome anew, and
that step's failure is the call's `step_error`, which makes it failed
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.3,
§ 4.1; § 5.12).

**The optical calls belong to the force constants that planned them.**

- A launch again takes over only the optical calls its index lists as
  planned by an `fc` call it takes over, with the selection they applied; an
  `fc` call run again plans its optical calls anew.
- The walk's loop passes over the optical calls taken over.
- A planned optical call **not done** runs again from the run's `optical/`
  copy of the stage's files and the coordinates its planning wrote: launch
  opens its folder with the last run's call's inputs (its
  `coordinates.fdf`), never its outputs, and writes its `.continued-from`,
  naming this run's `fc`; the loop seeds it from this run's `fc/`.

**What launch says.** It shows its plan and asks once. For example, a run
of eleven optical calls (five modes) stopped after its first optical
call: *it takes over the relaxation, the force constants, the equilibrium
from 01_freq/run-0; runs the calls planned by the force constants, in
run-1/optical/ (10 not done, its pick choosing which run)* — each call taken over in its words and
the run it is taken over from (`runrecord.took_over_said`), then
the calls still to run by the call that planned them, their folder and how
many. `status` counts the calls taken over in the run's count: *relax taken
over · fc taken over · optical 11 of 11 done (1 taken over)* once the run
ends (`vibration_phases.count_words`; `job-system.md` § 5.4, *the count*).
A force-constant call continued is said with how far it got, the
declaration's `continues_at` (runs-of-points § 2.2) — on launch's own line,
the walk's, *runs the force constants (from run-0/fc: JUNC.XV, JUNC.DM; 8
of 12 free atoms done, goes on at SIESTA's atom 37 -- the stopped atom's 3
movements run again)*; on `status`, prep's preview and Task setup's
*Continues from*, as a relaxation continued is (`continuation.resumed_in`),
the same words after it — `status`'s line for the failed group, *the force
constants, not done, continuing from it: 8 of 12 free atoms done, goes on at
SIESTA's atom 37 -- the stopped atom's 3 movements run again*. A call that
starts over is said on launch's line with the start a first run's walk
names, then its reason, *runs the force constants (from the relaxation's
JUNC.DM; the force constants, not done, start over -- 01_freq/run-0
finished none of them)*; on `status`,
prep and Task setup's *Continues from*, its reason after the run's sentence
(above).

**When nothing is left to run** — every call done, or, its weights putting
no unfinished mode on, nothing left to pick (§ 5.12, part 0;
[`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2,
*The kind's pick*, rule 10):

- **and the run finished** — the finish's index entry ended with exit code
  0, and the result lies at the run's root — a warm launch is refused:
  where some call was left out, saying *no mode on is left to run: raise a
  weight in `<NN>_<stage>/raman-order`*; where every call is done, naming
  `--cold`;
- **and the run did not finish** — its finish entry missing or not ended,
  its exit code not 0, no result at the root, or a call of a mode now off
  failed — the calls done are taken over, the rest opened again, and no
  call runs: the walk's one step is the run's end alone, in `optical/`,
  which stamps the calls not done *left out* *(the person, 2026-12-09)*.
  Launch asks what the run needs beyond its calls (runs-of-points § 3), not
  the calls alone.

**A displacement sweep's later stage continues from the first stage**
(§ 5.9) — the stage the kind table's `continues` names: the first, where
both stages relax. It takes over the `relax` call, as an independent stage
takes its restart files
([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4):

- at its first launch, from the first stage's newest run, which must have
  finished;
- from a run named by `--from`, at a first launch or a launch again;
- nothing with `--cold`: the stage then relaxes on its own.

What is taken over is one hand-over:

- the call's folder whole, except the engine's scratch and passing files;
- **each file renamed for the stage it now lies in**: its output, its
  conclusion and its logs carry this stage's name, so this stage's readers
  find them;
- its index entry's `taken_from` naming the call that computed it, the entry
  carrying what that run knew of it — the relaxation record the finish puts in
  the result.

The remedy for a geometry off its stationary point names the stage whose
run relaxed, and this stage's own launch again (§ 5.5). A run that
continues from another stage's run takes nothing of its own stage's runs;
launched again warm, the stage takes over its own calls done, the
relaxation among them. A sweep's stages never continue from each other's
`.XV`: a force-constant run's `.XV` holds its last displacement, not the
relaxed geometry (§ 5.3).

#### 7. The records, the state, and what the parser reads

**Every file is read by its own reader**, as any point of a run of points
is ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 5);
this table names only what is the vibration's:

| what | read by | the vibration's part |
|---|---|---|
| a call's folder | its folder record (`calcdirs.where`) says it is a point below the run; its state comes from its own files and the run's launch record | none: it reads as a transport point does — its own output, session log, monitor log, conclusion; but the frames of a force-constant call continued over runs, which the Results tab reads across the call's runs (part 6; [`web/trajectory.md`](?doc=web/trajectory.md) § 4) |
| a call's output | the SIESTA output parser: the trajectory for `relax`, the force-constant reader for `fc`'s `.FC`, the `.EPSIMG` reader ([`model/parse.md`](?doc=model/parse.md) § 5f) | the `.EPSIMG` reader |
| the run's state | the run of points' rule (runs-of-points § 4.4), over each call's own files | its words: the count (below), composed by `vibration_phases.count_words`, which travels beside the job, so the run's `finish` and this machine's `status` count alike |
| a call, in words | the vibration's call type, `vibration_phases.Call`: its phase, name, mode, side and words, the same on the wire | *the relaxation*, *the force constants*, *the equilibrium*, *mode 3 (1245 cm⁻¹), +δQ* |
| the run's index | its one reader, `runpoints.read_index`; the Results tab lists it as a part of the run | the run's facts and each call's (part 2) |
| `notified.json`, at the run's root | the monitor's own reader ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.5) | none: every event sent for the run (part 7a) |
| the run's folder, `run-<n>/` | the run reader ([`execution/architecture.md`](?doc=execution/architecture.md) § 3.2) | what the run opens: its result at the root once written, else the result of the call at work. A file at the root answers as the run, so a viewer of the result follows the run while it goes |

**The run's state, in the vibration's words** — the run of points' rule
says which state; the vibration says it so:

- **pending** — a call the index lists whose folder is not opened yet.
- **queued** — no call the run walks has run, and its job is not over. The
  index lists `relax` and `fc` from launch, so the time before the first
  call reads *queued*, never *finished, 0 of 0*.
- **running** — a call runs; or the walk is between two calls; or every
  call has ended and the job still goes — the last call's record step, or
  the finish, at work.
- **finished** — every call is done or *left out* (its mode off, § 5.12,
  part 0), **and** the finish's entry in the index says exit code 0,
  **and** the result is on disk.
- **failed** — naming the first call short of done, in its words, and why,
  where its own step said; a call the walk never started reads
  *&lt;words&gt;: not run -- &lt;why&gt;*. With every call ended and the job
  gone: no ended finish entry reads *the finish did not end* (the entry is
  written once the finish has ended); a finish that exited with code 1,
  *the finish exited 1*; a finish that left no result, *the finish left no
  result at the run's root*.

**The count.** The optical calls appear as the `fc` call's record step plans
them, so the count says *optical: after fc* before and *optical 3 of 11
done* once they exist; where `fc`'s planning is done and recorded (the
index's `facts.selection`) and no optical call was planned — a run of no
mode, or one planned before every mode was — *optical: no call planned*.
It ends with what is to come, by each call's turn (§ 5.12, part 0): the
next call in its own words and its weight, and how many modes on are
left — *next mode 2 (200 cm⁻¹), −δQ (weight 5) · 3 modes on left*; after
the walk has ended, as a launch again would run them. Beside the calls
done it says, where there are any,
how many a warm launch took over, how many failed (ran and ended with an
error), how many are not run (the ended walk never started them — never
counted failed) and how many were left out (the pick never chose them, their
mode off): *(4 taken over, 2 failed, 1 not run, 4 left out)* (runs-of-points
§ 1.3, § 1.4). A phase of one call says *done*, *taken over* where a launch
took it over, *not done* where it ran and is not done, else its call's state —
*relax taken over*, *fc failed*, *fc not run*. The count of
the run above, as it went: *relax running · fc queued · optical: after fc*,
then *relax done · fc queued · optical: after fc*, and at its end *relax
done · fc done · optical 9 of 9 done*.

#### 7a. The monitor — one per call, the run reporting as one run

**Each call's run script starts its own monitor**, as every run script does
([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.3, § 2.4).
The monitor:

- watches that script's process;
- reads that call's output and SCF timing log, through the readers shipped
  beside it;
- writes that call's `.monitor.log` and `util.csv` — `[MACHINE]`,
  `[STATUS]`, `[WALL]`, `[UTIL-SUMMARY]`;
- is stopped by the script's trap at the call's end (SIGTERM).

So a call's folder reads exactly as a transport point's does.

**A member of its run.** A monitor on its own reads the job's time limit
from the launch record in its own folder, keeps its own clock, and sends its
own `start` and `finish`. A call has no launch record of its own, so each
call's monitor is started as a **member** of its run (`--member`, written in
the call's run script): no `start`, no `finish`, its clock and its time
limit the run's (run-reports § 2.1b). For a member:

- **the time limit**: the monitor finds the run by its folder's record,
  reads the run's one launch record, and counts the time left as a run's
  monitor does. `MB_WALL_S` and `MB_JOB_STARTED` reach SIESTA as for any
  run.
- **the run's start**: on a queue the job's header sets `MB_JOB_STARTED`
  once; run here, the walk sets it once, at its start
  ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 3.6).
  So every call's `MaxWalltime` counts what is left of the run's time
  limit, and a run here is given its card's time limit for the whole run,
  not per call.
- **where the run is**:
  - the run's count and the call's own, from the run's index, through its
    one reader and the one done rule, in the count's words (part 7) — read
    again only when the index changes;
  - the run's clock, from its first call this run computed, and the call's
    own clock, each named;
  - the pace of the current phase's finished calls and the calls left —
    *each optical call takes 2h*, the phase named since the run has more
    than one — and one warning when they need more time than the run has
    left (run-reports § 2.1b, § 2.8).
- **the events**: the run speaks as **one run**, never once per call,
  however many calls it has (a junction's run has 121). Its events are its calls' report steps', by the rules every run of points
  keeps ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)
  § 4.6); a phase is one round:

| occasion | sent by | how |
|---|---|---|
| **it started** | `point started` of whichever call starts first, once | `mb_monitor.pyz notify start --dir <the run>`: one event, through the channels and card the monitor uses, with the run's identity, written into the run's notification record (part 7), which is what says it was sent |
| **a step finished** (`notify.on_scf_converged`) | the `relax` call's monitor, for each move of the geometry SIESTA states (run-reports § 2.2) | the other calls send none: the `fc` call's nudges move no geometry — their count and pace are the periodic report's — and an optical call is a single point |
| **a phase ended, and the run goes on** | `point ended` of the call that ends the phase, when the run still has calls to run | `mb_monitor.pyz notify milestone --dir <the run> --detail …`, with the phase's outcome as its calls' record steps wrote it into the index: for the relaxation, whether it converged, its moves and its largest force against its tolerance; for the force constants, the modes, the imaginary ones, the stationarity verdict and the optical calls planned (run-reports § 2.9). The optical phase's end is the run's end, sent as `finish` |
| **a call short of done, and the run goes on** | `point ended` of a call short of done by the one rule (part 6), when its phase still has calls to run | `mb_monitor.pyz notify part_failed --dir <the run> --detail … --reason …`: the call's words and why, once per reason — a reason the run has already reported is not sent again (run-reports § 2.9) |
| **every few hours** (`notify.every_hours`) | the call's monitor | timed **from the run's notification record**: the clock counts from the last event sent for the run, which the member monitor reads there and writes its own into — so a run of many short calls speaks every few hours, never once per call |
| **its time limit is near** | the call's monitor | from the run's launch record, the run found by its folder's record; once for the run, recorded |
| **it ended** | `point ended` of the call that leaves none to run, or `point finish` at the optical loop's end — once | in order: the index closed — a call the walk never ran stamped *not run*, with why, one the pick never chose *left out*; the finish step run and its entry stamped; then `mb_monitor.pyz notify finish --dir <the run> --state … --detail …`, with the run's state from the one rule over the index (part 7) — *failed* with the first call not done and how many are, or *the finish exited 1* — and the outcome of the phase that call ended (run-reports § 2.9) |

Every event carries the run's count — at the start, the calls launch
listed, before any has ended — and, once a call has started, the run's
clock, which the `notify` verb reads from the index the step has just
written (run-reports § 2.4). The run's own monitor log records each event
the run sent, as a `[NOTIFY] (stub)` line — the log's own record of the
event, written whether or not a channel is set up to receive it
(run-reports § 2.5). From the run of part 2 (its milestone after the force
constants cut short here):

```text
[2026-11-30T22:36:24-0700] [NOTIFY] (stub) start: running | the run: relax running · fc queued · optical: after fc | the run 2s
[2026-11-30T22:36:45-0700] [NOTIFY] (stub) milestone: running (the relaxation converged in 5 moves: the largest force on the free atoms 0.003498 eV/Å (tol 0.01)) | the run: relax done · fc queued · optical: after fc | the run 22s
[2026-11-30T22:37:33-0700] [NOTIFY] (stub) milestone: running (the force constants: 4 modes, none imaginary; … 9 optical calls planned) | …
[2026-11-30T22:39:47-0700] [NOTIFY] (stub) finish: finished | the run: relax done · fc done · optical 9 of 9 done | the run 3m
```

**This is a run of points' rule, not Raman's.** Every point's run script —
a vibration's call, a transport sweep's point — runs the same two report
steps of the monitor's own bundle around its engine, `point started` and
`point ended`. They stamp the run's index, run the kind's own steps in their
place, and send the run's events. The report never fails a point; only the
kind's own steps can (runs-of-points § 3).

**The walk's own log** (`launch/<label>_01_freq-sweep.log`, part 3) counts
the walk's steps and holds one line per call — start, end, exit code — and
the Python steps' lines; a monitor's log is its call's.

**The Results tab** follows a call's folder by that call's state, and the
run's folder by the run's state (part 7):

- its list of runs shows the run's own row — *run-0*, its state and count,
  opening its result where its root holds one — then every call under it;
- each call's row is named by its run and the call in its one wording, the
  words the index carries: *run-0 · the force constants*, *run-0 · mode 3
  (1245 cm⁻¹), +δQ* on the carried CO₂
  ([`web/results.md`](?doc=web/results.md) § 2.5);
- the Run panel names the call at work the same way
  ([`web/results.md`](?doc=web/results.md) § 3a).

#### 8. The result — the structure PySCF's has, SIESTA's values in it

**One result type, two routes** (§ 6): a SIESTA result is a `SpectraResults`
like a PySCF result. The viewer reads three things from the result's own
record, which both engines write the same way, and never the engine's name
([`web/spectra.md`](?doc=web/spectra.md) § 3.3, § 9b.3):

- **whether each strength was asked.** The Raman's from `phase_raman`:
  *not requested* is a run that never asked (*Compute Raman* off), on
  either engine. The infrared's is read once, by the load
  (`spectra.infrared.asked`, served as `infrared_asked`), from the first of
  these the result holds:
  - an infrared the result states — then it was asked;
  - a `config` that states the setting, `compute_ir` (PySCF's) — then that
    setting;
  - otherwise `phase_ir` — *not requested* is *Compute IR* off, any other
    state an infrared asked.

  Why a result carries no infrared, from its own facts, is served as
  `infrared_absent`.
- **how each strength was computed**, by its route. SIESTA's are
  `ir_route` `charges` and `raman_route` `optical`, derived at load from what
  the run stored (the free atoms' charges at the light direction and
  partition asked; the Raman at the laser asked); PySCF's are `analytic` or
  `finite-difference`. A PySCF run states `ir_route` `none` until its
  Hessian is done, and `raman_route` `none` while it sweeps, beside its
  phase *running*, so a result reads as asked.
- **the probe**: PySCF's alone, asked by its `es_mode_selection`, which a
  SIESTA `config` never holds. On SIESTA it reads *not computed on this
  route*, and its `phase_es` stays *not requested* — the one capability one
  route lacks.

**A SIESTA result's `config`** names the engine, the kind and the stage, and
the force-constant deck it was computed from: its name and sha256, every
keyword and block the deck states except the geometry (the functional, the
basis, the mesh, the k-points, the species…), and each species'
pseudopotential by name and sha256 (§ 6.2). *Raman for* as asked and the
modes planned are the optical citation's and the index's (`selection`'s
`asked` and `applied`); each frame's state says which were left out.

| field | PySCF | SIESTA, this run |
|---|---|---|
| `phase_relaxation` | *running* → *complete*; *not requested* under *Structure is already relaxed* (§ 4.9) | the `relax` call: *complete* in every result the run writes — the first is written after the force constants; *not requested* under *Structure is already relaxed* |
| `phase_frequencies` | *running* → *complete* | the `fc` call and its analysis |
| `phase_ir` · `ir_route` | the dipole sweep; `analytic` or `finite-difference` | *complete* once the charges are stored (`partial_charges`), `ir_route` `charges`: the infrared derived from them when asked (§ 5.10 ②). *not requested* with *Compute IR* off, `ir_route` `none` |
| `phase_raman` · `raman_route` · `raman_fd_step_ang` | the polarizability sweep; `finite-difference`; `SWEEP_STEP_ANG` | *running* while the optical calls run, *complete* when all ended — and *complete* with `raman_route` `none` where every call was left out, no mode on (§ 5.12, part 0), or, a run planned before every mode was, where *Raman for*'s range kept no mode; *not requested* with *Compute Raman* off. `raman_route` **`optical`**: SIESTA's optical calculation at $\pm\delta Q$ along each mode. `raman_fd_step_ang` is $\delta$ under the force-constant displacement, `null` under the zero-point fraction, where each mode's push is its own $\delta Q$ in `optical` (part 9) |
| a mode's `raman_activity_a4_amu` | the Placzek activity, stored | **null in the file**: the strength depends on the laser and the width the person asks (part 10), so it is computed when asked and served beside the result — the load's `raman` view, as its `infrared` view serves the charges' infrared. The page shows the view's value where the load computed one, else the file's (PySCF's) — in the modes table's Raman column and the chart's Raman lane |
| `optical` | — | the citation a reader of the result needs: the data file's name and sha256, the light's direction, $\delta$, **the Raman step** (`step`: its rule and $f$, part 9), the selection as applied, and per mode its $\delta Q$ and the state of its two sides. $\varepsilon_2$ lives in the data file alone |
| `partial_charges`, `engine_metadata`, `relaxation` | as § 6 states | as § 6 states; `relaxation` from the `relax` call's own record |

**The result while the run goes** (§ 4.9's rule, on SIESTA):

- The result is written twice: by the `fc` call's record step — the modes,
  the charges, `phase_raman` *running* — and again by the finish. So the
  viewer follows the run as it follows a PySCF run.
- A run that took its `fc` call over from an earlier run did not run that
  record step, so its root holds no result until its finish.
- **`<label>.optical.nc`** is rewritten after each optical call, so it is
  the record of the Raman phase so far.
- Each optical call's record step writes its frame in the person's atom
  order — the order of the structure they gave — using the reference the
  run's `fc` call gives: its structure, atom index map and masses, read
  from that call's own files as the finish reads them, whether this run
  computed it or took it over (part 6).

**The optical calls' data file, `<label>.optical.nc`.** Its title states the
calculation in words, as the file holds it: *SIESTA's optical calculation:
the imaginary part of the dielectric function, eps2, for a field along the
direction /settings states -- first-order perturbation over the
self-consistent states, with no local field (independent states) -- at the
force-constant run's reference geometry and at +dQ and -dQ along every
mode planned, those of the modes off left out*, and the sections that say
more. Under `/settings`
it holds every SIESTA parameter the calls read, and the Raman step — its rule
and $f$ beside $\delta$. Its schema is `molbuilder/optical-data@6`, every version from the floor, molbuilder 2.72.3, read by key ([`model/datafiles.md`](?doc=model/datafiles.md) § 9.0.7), and every group,
variable and attribute it holds is § 9.3 there.

- **Each frame's state**: `finished`; `not done`, `failed`, `not run` or
  `left out`, in the run's words (part 5; § 5.12, part 0); and `pending` — no
  result yet, its row the
  file's fill value. The Raman view calls the same no-result-yet state *not
  ended* (part 10).
- **Refused by name**: a frame whose spectrum lies on another grid of photon
  energies than the others', or on other spin channels than the deck's spin
  computes — the calls share one deck.
- **Its photon-energy axis**, `photon_energy_ev`, is the light's energy
  $\hbar\omega$, a different quantity from `energy_ev`, which is measured from
  the leads' Fermi level ([`model/datafiles.md`](?doc=model/datafiles.md)
  § 2a). Its length is set by the run's resolution (part 9).
- **The disk it costs**, the person's to own: at the default resolution and
  cutoff each `.EPSIMG` is about 383.4 KB of text (part 9), 45.3 MB for a
  junction's 121 frames, carried with every done call and saved by every checkpoint.
  `.contrib.EPSIMG` — each pair of electronic states' share at each energy
  (SIESTA's `Src/optical.F`) — is SIESTA's scratch (`[optical]`'s
  `scratch`): kept beside the call, never carried and never saved. Prep
  says the sizes beside the count (part 9).

#### 9. The settings — one stage's card, a section per phase

**The phases and the catalogue's roles.** The kind table names the
vibration's three roles, each computing an SCF
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3); each
phase has one, and a catalogue item's `stages` list names the role, so the
**phase whose deck writes it**:

| phase | role (an item's `stages`) | what it computes |
|---|---|---|
| `relax` | `relaxation` | the relaxed geometry |
| `fc` | `force_constants` | the force constants, and the charges at every step |
| `optical` | `optical` | each frame's ε₂(ω) |

An item whose `stages` is the named set `"scf"` reaches every phase. The
stage's one resolved configuration feeds every phase's deck, each part
taking its items (part 4); an override on the stage applies to every phase,
and Task setup offers the stage as one row. A SIESTA vibration's stage
carries every role (`stage_roles = "every"` in the kind table), a PySCF
vibration's `force_constants` alone. Prep holds the kind table and the
phases table to each other before any deck is written: a phase whose role
the kind does not name is an error in the shipped tables, raised as one.

| phase | its settings |
|---|---|
| every phase | the vibration's model: basis, functional, mesh, k-points, SCF |
| `relax` | `relax_type`, `relax_steps`, `relax_force_tol`, `relax_max_displ`, `restart`; *Structure is already relaxed* (`already_relaxed`) turns the phase off |
| `fc` | `fc_displacement`; with *Compute IR* on, the charges SIESTA prints at every step (`Charge.Hirshfeld`, `Charge.Voronoi`), the infrared's source (§ 5.3, § 5.10 ②); **the Raman step** and *Raman for*, written in this phase's `vibration` block, since its record step plans the optical calls (below) — a *Refine Raman* stage's own block too, read in place of the taken-over call's (§ 5.12, item 2); *Refine Raman* (`raman_refine`), a later stage's switch that takes this phase over instead of computing it (§ 5.12) |
| `optical` | planned when *Compute Raman* is on, for every mode — those on run (§ 5.12, part 0); its settings below |

**The optical phase's settings** — each a catalogue item, written into the
optical deck, and each keyword checked against SIESTA's manual before it is
written (§ 7, I21):

- **Raman for**, `raman_modes` — `all`, every mode, or `range`, the modes
  within `raman_freq_min_cm1`–`raman_freq_max_cm1`: the setting both engines
  share (§ 3.1), applied in the job by the one selector (`select_modes`).
- **Light along**, `optical_direction` — `Optical.PolarizationType
  polarized` and `Optical.Vector`; z by default.
- **Optical k-point grid**, `optical_mesh` — `Optical.Mesh`. Unset, the
  deck writes the stage's own k-point grid's counts (Γ alone, `1 1 1`, for a
  molecule — what SIESTA takes for a cell it judges one), Γ-centred: no
  `Optical.OffsetMesh` is written, SIESTA's default is no offset, so a k-point
  grid offset is not carried and the optical sum runs over the SCF's
  k-points only where that offset is 0.
- **Optical resolution**, `optical_broaden` — `Optical.Broaden`, 0.027 eV
  by default, written in eV, which SIESTA reads in any energy unit. SIESTA
  spreads each transition as a Gaussian of this width, on a grid a tenth of
  it, and writes only the spread spectrum (`Src/optical.F`). The width a
  person reads is applied when the result is presented, never narrower than
  this (part 10). At the defaults: 7,408 photon energies up to the cutoff,
  about 383.4 KB of `.EPSIMG` text a call, and 57.9 KB in the data file per
  spin channel. It shares the cutoff's unit, so the count line divides one by
  the other (`siesta.vibration_phases.run_size_words`).
- **Optical spectrum cutoff**, `optical_energy_max` —
  `Optical.Energy.Maximum`, 20 eV, the tight tier (§ 3.1), written in eV, a
  basic setting (the form never dims it, [`web/form-schema.md`](?doc=web/form-schema.md)
  § 1.2: the tiers' own setting, the first a person decides): the
  top of the photon-energy axis the calculation runs on; a pair of states
  whose energy gap lies above it is skipped, and the spectrum ends there. It
  lies well above the laser and at what a fuller basis describes (DZP about
  10 eV, a fuller one about 20 eV); SIESTA's own default, 10 Ry (136 eV),
  adds only transitions into the basis's unphysical high states. The optical
  step's time is the number of pairs it computes: on a 312-atom gold
  junction, 40.8 eV took 8.1 h at its equilibrium point on 16 ranks, and
  20 eV would compute 42 % of those pairs, 10 eV 15 %
  ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
  § 3.1a). SIESTA's source spells it `Optical.EnergyMaximum`;
  fdf ignores `.`, `_`, `-` and case in a label, so both spellings are one
  keyword.
- **Optical bands**, `optical_bands` — `Optical.NumberOfBands`: how many
  electronic states the optical sum takes; every one by default.
- **The Raman step** — how far each optical call pushes along its mode: the
  next subsection.

##### The Raman step — how far each optical call pushes along its mode

**What it is.** A SIESTA mode's Raman strength is a central difference: the
polarizability $\alpha$ at the two geometries $R_0 \pm \delta Q\,L$ along
the mode ($L$ the mode's vector, part 3), $[\alpha(+\delta Q) -
\alpha(-\delta Q)]/2\delta Q$ (part 10). The **push** $\delta Q$, in
amu½·Å, is chosen before the run, by one of two rules — why there are two
is *Why two rules*, below.

| rule (`raman_step`) | on the form | $\delta Q$ for each mode |
|---|---|---|
| `force_constant_step` | *The force-constant displacement* | $\delta Q = \delta/\max_A\lvert L_A\rvert$: the mode's most-moving atom pushed by $\delta$, the force-constant run's own step (`fc_displacement`, 0.04 Bohr = 0.02117 Å by default), read from the `.FC` file's header |
| `zero_point_fraction`, the default | *A fraction of each mode's zero-point amplitude* | $\delta Q = f\,Q_{\mathrm{zp}}$, with $Q_{\mathrm{zp}} = \sqrt{\hbar/2\omega}$ at the mode's own frequency and $f$ the item `raman_step_zero_point_fraction` (*Zero-point fraction*): ½ by default, above 0, warned outside 0.1–1 on every surface. **An imaginary mode** has no zero-point amplitude: it takes the force-constant displacement, and the words name it |

**Why two rules.** The central difference carries two errors that pull
opposite ways:

- its own curve error grows as $\delta Q^2$;
- a symmetry-forbidden mode's numerical **residue** — the small strength
  left where symmetry allows none — is a small difference in $\alpha$
  divided by $2\delta Q$, so its strength grows as $1/\delta Q^2$ as the
  push shrinks.

The force-constant rule pushes every mode's most-moving atom the same
length. Measured in the mode's own zero-point amplitude, that push is
$\delta\,\sqrt{2\omega/\hbar}\,/\max_A\lvert L_A\rvert$: it grows with the
frequency and with the mass of the atom that moves most (a light atom's
$\lvert L_A\rvert$ is large). On the carried methanol, as the example below
prints: the soft torsion 0.111, the C–O stretch 0.641, the O–H stretch only
0.33, its hydrogen being light. The zero-point rule pushes every mode the
same share of its own amplitude. The science, with both errors measured on
the carried CO₂'s calculation under both rules and on the test suite's CO₂
at 150 Ry, is
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.2b.

```mermaid
flowchart TD
  A["the fc deck's vibration block:<br/>the Raman step, and its fraction f"] --> B{"which Raman step?"}
  B -->|"The force-constant displacement"| FC["δQ = δ / max over atoms of ‖L_A‖:<br/>the most-moving atom pushed δ,<br/>the force-constant run's own step"]
  B -->|"A fraction of each mode's zero-point amplitude, the default"| Z{"is the mode imaginary?"}
  Z -->|"no"| ZP["δQ = f · Q_zp,<br/>Q_zp = √(ħ/2ω) at the mode's frequency"]
  Z -->|"yes: it has no zero-point amplitude"| FC
  FC --> OUT["two optical calls, at R₀ + δQ·L and R₀ − δQ·L,<br/>the rule each mode took recorded"]
  ZP --> OUT
```

**Where it lives, start to end:**

1. **Set** on Task setup's stage card with the other Raman settings, or in
   the description's template (`<label>.template.toml`): two items of
   molbuilder's own (`kind = "deck"`, SIESTA only, `stages =
   ["force_constants"]`), live while *Compute Raman* is on, the fraction
   live under its rule.
2. **Written** by prep into the `fc` deck's `vibration` block (part 4), as
   `raman.step_rule` and `raman.zero_point_fraction` (`null` under the
   force-constant rule).
3. **Applied** by the `fc` call's record step, which plans each optical call
   at $R_0 \pm \delta Q\,L$ (`vibration.raman_step_q`), reading the block
   as the same prep wrote it beside the step's bundle (§ 5.3).
4. **Stated** wherever a reader looks, in one wording
   (`vibration.raman_step_words`): prep's count line (below), the result's
   `optical.step` (§ 6.2), the optical data file's `/settings` (part 8), the
   Raman view's `step` and `step_words` and its file (part 10), and the
   Methods paragraph. The modes computed that a zero-point rule could not take are
   named (`vibration.modes_the_step_could_not_take`).

**The words**, as each place says them: *the force-constant displacement,
0.02117 Å for each mode's most-moving atom*, or *half of each mode's
zero-point amplitude* — the fraction said by the one table of shares
(`activity.share_words`: *the whole*, *half*, *a quarter*, *a tenth*, …;
any other as its number), and one past the whole amplitude, which a script
may ask (the catalogue offers 0.1 to 1), as a multiple, *2 times each
mode's zero-point amplitude* — an imaginary mode named — *(mode 1,
imaginary, with no zero-point amplitude: the force-constant
displacement)*.

**From a script**, through `molbuilder.postprocess`:

- `RAMAN_STEPS` — the two rules;
- `raman_step_q(rule, mode_rows, *, delta_ang, frequency_cm1, has_imag,
  zero_point_fraction=None)` → `(δQ, the rule taken)`. `mode_rows` is the
  mode's $L$, a row of x, y, z per atom: the free atoms'
  (`Mode.eigenvector_canonical_per_amu12`) or every atom's
  (`Mode.eigenvector_canonical_over_atoms_per_amu12`) — either gives the
  same $\delta Q$, since a held atom's row is zero;
- `raman_step_words(rule, *, delta_ang=None, zero_point_fraction=None,
  imaginary_modes=())` → the words.

Both refuse a rule that is not one of the two, and a fraction that is not a
number above 0 under its rule, with the same check and the same words. On
the carried runs (§ 0): methanol's modes, as if pushed by the carried CO₂'s
$\delta$, under each rule, each push in units of the mode's own
$Q_{\mathrm{zp}}$; an imaginary mode falling back; a rule refused; and the
CO₂ view's own $\delta Q$ for mode 4 equal to the rule's, from either
array:

```python
>>> from molbuilder.postprocess import vibration, raman_view, raman_step_q, raman_step_words, RAMAN_STEPS
>>> RAMAN_STEPS
('force_constant_step', 'zero_point_fraction')
>>> delta = 0.02116708843612       # Å: the carried CO₂'s fc_displacement, 0.04 Bohr
>>> v = vibration("methanol/01_freq/run-0")
>>> for k in (1, 3, 12):           # the torsion, the C–O stretch, the O–H stretch
...     m = v.mode(k)
...     fc, _ = raman_step_q("force_constant_step", m.eigenvector_canonical_per_amu12,
...                          delta_ang=delta, frequency_cm1=m.frequency_cm1, has_imag=m.has_imag)
...     zp, _ = raman_step_q("zero_point_fraction", m.eigenvector_canonical_per_amu12,
...                          delta_ang=delta, frequency_cm1=m.frequency_cm1, has_imag=m.has_imag,
...                          zero_point_fraction=0.5)
...     q_zp = m.zero_point_amplitude_amu12_ang
...     print(k, round(fc / q_zp, 3), round(zp / q_zp, 3))      # each push in units of Q_zp
1 0.111 0.5
3 0.641 0.5
12 0.33 0.5
>>> raman_step_q("zero_point_fraction", m.eigenvector_canonical_per_amu12, delta_ang=delta,
...              frequency_cm1=-150.0, has_imag=True, zero_point_fraction=0.5)[1]
'force_constant_step'
>>> raman_step_words("force_constant_step", delta_ang=delta)
"the force-constant displacement, 0.02117 Å for each mode's most-moving atom"
>>> raman_step_words("zero_point_fraction", zero_point_fraction=0.5, imaginary_modes=[1])
"half of each mode's zero-point amplitude (mode 1, imaginary, with no zero-point amplitude: the force-constant displacement)"
>>> raman_step_words("half")
Traceback (most recent call last):
  ...
ValueError: the Raman step is one of force_constant_step, zero_point_fraction, not 'half'
>>> r = raman_view("CO2/01_freq/run-0", laser_nm=633)        # the carried CO₂'s own step
>>> r.step, r.delta_ang
({'rule': 'zero_point_fraction', 'zero_point_fraction': 0.5}, 0.02116708843612)
>>> m = vibration("CO2/01_freq/run-0").mode(4)               # its symmetric stretch
>>> m.eigenvector_canonical_per_amu12.shape, m.eigenvector_canonical_over_atoms_per_amu12.shape
((2, 3), (3, 3))
>>> [round(raman_step_q(r.step["rule"], rows, delta_ang=r.delta_ang, frequency_cm1=m.frequency_cm1,
...                     has_imag=m.has_imag, zero_point_fraction=r.step["zero_point_fraction"])[0], 6)
...  for rows in (m.eigenvector_canonical_per_amu12, m.eigenvector_canonical_over_atoms_per_amu12)]
[0.056821, 0.056821]
>>> round(r.modes[3].dq_amu12_ang, 6), round(r.modes[3].largest_move_ang, 6)
(0.056821, 0.010064)
```

**Prep states the run's count and sizes** beside its time limit, on the
command line and on Task setup alike (`vibration_phases.run_size_words`;
the one job worded by `prep.walk_words`). For the carried CO₂'s description,
prep prints:

```text
  one job walking its calls -- 2 prepared, the rest planned by the job (one time limit for the whole run)
  the run: relax up to 100 geometry steps · fc 13 SCFs (1 + 6 × 2 free atoms) · optical 9 calls planned (1 + 2 × 4 modes, each mode's two pushed by half of each mode's zero-point amplitude; every mode on unless the stage's raman-order says otherwise), each .EPSIMG about 383.4 KB (7,408 photon energies, one spin channel; 188.1 KB more with two)
```

- **2 prepared**: the `relax` and `fc` calls, opened by prep; the optical
  calls are planned by the job.
- **relax**: up to `relax_steps` geometry steps — a displacement sweep's
  later stage, which takes the relaxation over from the first (§ 5.9), says
  so in the one composer's words (`runrecord.took_over_said`): *would take
  over relax from `freq` (with --cold, up to 100 geometry steps)*.
- **fc**: $1 + 6 \times$ (free atoms) SCFs.
- **optical**: $1 + 2 \times$ (modes) calls planned, each pushed by the
  Raman step in its one wording — every mode the run will report, 3 × (free
  atoms) less the whole-body motions the held atoms leave, by the rank rule
  prep's check states ([`science/normal-modes.md`](?doc=science/normal-modes.md)
  § 3.1): 4 here — and which are on: under *Raman for* `all` every mode,
  under `range` the modes within it, the rest off, unless the stage's
  `raman-order` says otherwise (§ 5.12, part 0); the calls of a mode off end
  *left out*.
- **each `.EPSIMG`'s size**, from its photon energies
  (`Optical.Energy.Maximum` over a step of `Optical.Broaden / 10`): one spin
  channel's, and what a second adds.

The time limit stays the person's: prep does not judge it.

**Descriptions an older molbuilder wrote** are read by key
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b): a
template written before 2.101.0 states its optical cutoff and broadening in
Ry, each item saying so, and is read in eV. What prep cannot act on it
refuses, by name, the way on Task setup: a setting a release retired, at a
value that decided the run (the item history, § 6.1b there) — a SIESTA
vibration's Raman modes chosen by `es_mode_selection`, which SIESTA's form
no longer offers, among them — and
a vibration described as two stages, `relax` then `freq`, whose relaxation
is now the one stage's: the stage folded away, its role and why recorded in
the kind table (`retired`,
[`execution/architecture.md`](?doc=execution/architecture.md) § 3.3), its
overrides set on the one stage and saved. A launched run is never prepared
again, and runs already made stay as they are, read where they stand:
`status` and the Results tab read such a calculation's two stages by their
folders.

#### 10. Raman, presented — at the laser and the width a person asks

**What it is.** After a SIESTA vibration whose optical phase ran, each
computed mode's Raman strength at a laser the person names, computed when
asked from the ε₂ the run stored (`<label>.optical.nc`): no new calculation,
and a new laser is a new number in a second. It is a **view** (§ 12): nothing
it computes is written into the calculation — the result keeps a SIESTA
mode's `raman_activity_a4_amu` null (part 8) — and it is served beside the
result, or written into a file of its own only by an export (below).

- **There is no default laser**: the strength depends on it, so a number at
  a laser nobody chose would be one molbuilder invented.
- **The width starts at the run's own** (`Optical.Broaden`) and is never
  narrower (step 2 below).
- **Strengths, not intensities**: the laser-frequency and temperature
  factors of a measured intensity are not applied, on either engine.

What a person sees on the page — the laser box, the width, the names
*Raman strength* and *Raman strength, static*, each verdict beside its
strength, the cut under the table, the share's box — is
[`web/spectra.md`](?doc=web/spectra.md) § 3.3.

```mermaid
flowchart LR
  O["the optical calls' file:<br/>ε₂(ω) of every frame,<br/>at the run's width σ_run"] --> B["each frame's ε₂ widened<br/>to the width asked σ:<br/>a Gaussian of √(σ² − σ_run²)"]
  B --> K["ε₁ by Kramers–Kronig,<br/>at the laser's energy and at zero"]
  K --> A["α at the laser, complex,<br/>and static, in Å³"]
  A --> D["∂α/∂Q = [α(+δQ) − α(−δQ)] / 2δQ,<br/>for each mode computed"]
  D --> RL["R at the laser = ‖∂α/∂Q‖²:<br/>judged"]
  D --> RS["R static:<br/>shown, never judged"]
  RL --> V["each mode's verdict:<br/>active when R is above the cut,<br/>the share asked × the strongest"]
  V --> G["the widest gap among the strengths,<br/>stated beside it, never deciding"]
```

**The one derivation** — `spectra/raman.raman_view(result, optical, *,
laser_nm, broaden_ev, activity_share, cut_ev=None)`, built as
`infrared_view` is (§ 5.10 ②), over the data file read through its one
reader (`spectra.optical_data.read_optical_data`); `cut_ev` the energy the
run's spectra are cut at, `None` the whole spectrum (§ 5.12, *the lower
cuts*). `raman_view_of(path, *, laser_nm, broaden_ev, activity_share,
cut_ev=None)` reads the result at `path` and the
data file it cites beside it, and names both by their sha256: the one
function the load, the export and `postprocess` ask. **The physics, each
formula, is
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.2a**; here, the numerical choices and the refusals. The laser and the
width are each a positive number (`read_ask`). Refused, saying so: a laser
whose photon energy lies outside the stored spectrum (naming its ends); a
data file written before any optical call ended, its photon energies none
yet; a cut above the run's own cutoff, nothing lying there to cut (the
refusal's `key` `cut_ev`). Per frame:

1. **The spectrum**, the spin channels summed, on the run's photon-energy
   grid.
2. **Broadened to the width asked**, by a Gaussian of
   $\sqrt{\sigma^2-\sigma_{\mathrm{run}}^2}$, since two Gaussians make one.
   $\sigma$ is SIESTA's own convention for `Optical.Broaden`: the $s$ of
   $e^{-(E/s)^2}$, whose full width at half height is
   $2\sqrt{\ln 2}\,s \approx 1.665\,s$. $\sigma_{\mathrm{run}}$ is the
   optical deck's, read from the optical keywords the data file's
   `/settings` keeps (a deck stating none is refused). The run's own width
   is the narrowest there is: a smaller one is refused, saying the run's.
   This is exact for a transition a few widths above zero (checked on H₂,
   part 12), and not below: SIESTA stores only the part of each line above
   zero, so a line within a few widths of zero — a metal's near-Fermi pairs
   — keeps less weight when widened after the run than a run at the wider
   width would.
3. **$\varepsilon_1$ by Kramers–Kronig** (step 3 of that chapter's § 3.2a),
   at the laser's energy (its step 1, `constants.HC_EV_NM`) and at zero. The
   principal value is taken by subtracting the pole's value — and its slope
   at a grid point — read from a cubic spline through the spectrum, and adding its
   closed-form integral; the trapezoid rule on the run's uniform grid, up to
   its `Optical.Energy.Maximum`; the static integrand from the grid's first
   energy above zero.
4. **$\alpha$** (step 4) in Å³, with $V$ the reference structure's cell
   volume (a data file whose structure has no cell is refused): complex at
   the laser, its imaginary part read from the same spline; static, real.

Per mode computed, from its two frames: $\partial\alpha/\partial Q$ and
$R(\hat e) = \lvert\partial\alpha/\partial Q\rvert^2$ (steps 5–6), at the
laser and static — the squared modulus of the complex polarizability's
change, as a Raman tensor at a laser is [Gillet2013]. Frame 0's $\alpha$, at
the laser and static, is stated once. A mode with a side that has no result
is a row naming the side and its state, never a number from one side: *not
ended* (no result yet — the data file's `pending`), *failed*, *not run*,
*not done* or *left out* (part 8).

**Each mode's verdict.** The strengths at the laser of the modes computed
whose two sides are done are one channel, judged by the rule PySCF's stored
activities are judged by, which § 6.6 owns: a mode is Raman-active when its
strength is above the **cut**, a share of the strongest real mode's strength
— a ten-thousandth, unless the person asks another (`activity_share`, read
by `activity.read_share`). The rule is asked of its one function,
`activity.channel_cut`, once, and the view states what it did:

- each mode's `raman_active` — true or false; `null` for a mode with a side
  not done (it has no strength to judge), and for every mode when no real
  mode's strength is computed;
- each mode's `relative` — its strength over the strongest;
- **`cut`** — `share`, the share asked; `strongest_a4_amu`, the strongest
  real mode's strength; `cut_a4_amu`, that share of it (the band floor where
  the channel holds no band, `null` with no real strength);
  `widest_gap_decades` and the two strengths it lies between,
  `above_gap_a4_amu` and `below_gap_a4_amu` (`null` with fewer than two
  strengths above zero, no band, or no real strength); `words`, the
  sentence the page shows as written;
- **`band`** — `holds_a_band`, and `found`, the rule's word for what the
  strengths hold (§ 6.6); `null` while no strength is computed. The chart's
  Raman lane draws by it.

**A channel holds no band** when its strongest real strength is at or below
the **band floor**, $10^{-3}$ Å⁴/amu for Raman (§ 6.6): there is nothing to
take a share of, and every mode with a strength is inactive. That number was
set for PySCF's Raman activity, $45a'^2+7\gamma'^2$, which runs 45 to 79
times the strength $R$ averaged over the molecule's orientations (both
formulas:
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.2). It is used for $R$ unchanged, since it decides only whether the
channel holds anything at all.

**The static strength takes no verdict**: beside a metal it is not defined
([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.1). The verdict is the view's, served beside the result
and never written into it: a SIESTA mode's stored class stays `partial`
(§ 6.6), as with its infrared view (§ 5.10 ②).

**The step it was computed with.** The view states the result's Raman step
— `step`, its rule and $f$ under the zero-point fraction; `step_words`, in
its one wording (part 9), naming the imaginary modes a zero-point rule
pushed by the force-constant displacement; and `delta_ang`, $\delta$. Per
mode it states $\delta Q$ and **`largest_move_ang`**, how far its two frames
move its most-moving atom, $\delta Q\max_A\lvert L_A\rvert$ over every atom
(`vibration.largest_move`): $\delta$ for every mode under the force-constant
displacement; $f$ of that atom's zero-point move under the zero-point
fraction; $\delta$ again for an imaginary mode there. The load serves the
same words as `raman_step_words` with a result before any laser is named.

**What the view answers** (a `RamanView`): the laser and its photon energy,
the width asked and the run's, the light's direction — its three
components, its axis by name and in words (`infrared.direction_words`, the
one way every view names it) — the step and
$\delta$, the reference geometry's $\alpha$ (static, and at the laser, real
and imaginary), the cell volume, the cut and the band, the energy its
spectra were cut at (`spectra_cut_ev`, `None` uncut), the two files it was
computed from with their sha256, and per mode its frequency,
$\delta Q$, its most-moving atom's push, $\partial\alpha/\partial Q$ and $R$
at the laser and static, its `relative`, its verdict and its state; and
`said`, which run was read where a script named a folder that is not the
run's own — *read CO2/01_freq/run-0, the stage's newest run* (§ 6.11,
part 6) — `()` for a run's own folder or a result file, and never on the
wire: the page always names a run's own file.

Every number states its width, and each strength at the laser its laser:
near a resonance, and for a metal's near-Fermi transitions, the width
changes $\alpha$ — the static one too, since the static integral reads the
smoothed spectrum.

**The Methods paragraph.** The result's own, written by the run, says the
route — its optical calls, the strengths computed when asked at a laser — or
that none were requested (`methods.siesta_raman_sentence`). A view shown
adds its sentence at load (`methods.raman_view_sentence`): the route, the
light's direction, the step, the laser, the width, and *independent states,
no local field*
([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.3); its citation joins the result's `bibliography_keys`. Both sentences
name the step in its one wording (part 9), and the view's ends with each
mode's verdict taken against the strongest real mode's strength, in the
cut's words — the table's across the stages where the page serves it, the
cut the marks shown follow (§ 5.12, item 5) — or, with no real strength to
judge by, that no verdict is taken.

**On the carried CO₂** (§ 0) at 633 nm, along z. The held carbon is the
molecule's centre of inversion, so only a mode symmetric under it can be
Raman-active: mode 4, the symmetric stretch (§ 1.5). Mode 3, the
antisymmetric stretch, and the two bends, modes 1 and 2, are forbidden:
what they read is residue. The antisymmetric stretch keeps 3.7·10⁻⁶ of the
symmetric one's strength: the 500 Ry mesh mixes the two stretches a little.
Below: the photon's energy $hc/\lambda$;
the run's own width; each mode's strength at the laser and static (the
static below the laser's), its verdict and its state; the cut's words and
the band; the two files the view was computed from; and, at a millionth of
the strongest, the antisymmetric stretch's residue read active — the share
is the person's to judge:

```python
>>> from molbuilder.postprocess import raman_view
>>> r = raman_view("CO2/01_freq/run-0", laser_nm=633)        # at the run's own width
>>> round(r.photon_energy_ev, 5), round(r.broaden_ev, 4), r.direction_name
(1.95868, 0.027, 'z')
>>> for m in r.modes:                                        # Å⁴/amu at the laser, and static
...     print(m.index_1based, round(m.frequency_cm1, 2), f"{m.strength_laser_a4_amu:.3g}",
...           f"{m.strength_static_a4_amu:.3g}", m.raman_active, m.state)
1 324.7 7.08e-18 5.03e-18 False finished
2 324.7 6.63e-16 5.37e-16 False finished
3 1244.62 0.000168 0.000136 False finished
4 1305.31 45.3 36.6 True finished
>>> r.cut["words"]
'Raman-active above 0.00453 Å⁴/amu, a ten-thousandth of the strongest; the widest gap among the strengths, 11.4 decades, lies between 0.000168 and 6.63e-16 Å⁴/amu'
>>> r.band
{'holds_a_band': True, 'found': 'gap'}
>>> [n["name"] for n in r.derived_from]
['CO2.spectra.json', 'CO2.optical.nc']
>>> loose = raman_view("CO2/01_freq/run-0", laser_nm=633, activity_share=1e-6)
>>> [m.raman_active for m in loose.modes], loose.cut["words"]
([False, False, True, True], 'Raman-active above 4.53e-05 Å⁴/amu, 1e-06 of the strongest; the widest gap among the strengths, 11.4 decades, lies between 0.000168 and 6.63e-16 Å⁴/amu')
```

**Where it is asked** — one derivation, four ways:

| from | asks | answers |
|---|---|---|
| the load, `POST /api/spectra/load` | `raman: {laser_nm, broaden_ev?}` beside `infrared`, read by `spectra.raman.read_ask`; `activity_share` beside them, read by `activity.read_share` (§ 6.6) | `results.raman`, the view, its verdicts at the share asked. A view the result cannot give — no optical route, no optical call finished yet, a deck stating no width, a width below the run's, a laser outside the stored spectrum, a data file with no cell — is served as `results.raman_said`, the refusal in its words, and the rest of the result loads as usual |
| the export (below) | the laser, the width and the share, by the names of the export's asks | the view composed now, as `<label>.raman.nc` |
| a script, `molbuilder.postprocess` | `raman_view(path, *, laser_nm, broaden_ev=None, activity_share=None, cut_ev=None)`, `path` a folder of the calculation — its run's, or another read as the run it names, as `vibration(path)` reads it (§ 6.11, part 6) — or `<label>.spectra.json` or `<label>.spectra.nc`; `read_optical_data(path)`; `read_raman_data(path)` | the same view, a `RamanView` (its fields above), which run was read said first in its `said` and in what that run then refuses; the optical calls' data file as data, with its atom index map; an exported view as data. Beside it, the same module asks the other views the page shows, read alike: `infrared_view(path, *, direction=None, partition=None, activity_share=None)` (§ 5.10 ②) and `activity_classes(modes, *, activity_share=None)`, the stored classes at another share (§ 6.6) |
| a notebook with no molbuilder | `xarray.open_dataset(path, group="frames")` | every data file reads as NetCDF-4 alone ([`model/datafiles.md`](?doc=model/datafiles.md) § 0) |

**The export of a vibration calculation.** The export — its one composer
for every kind, the three ways it is reached (the Results tab's *Export*,
the command `jobset export`, a script's `postprocess.export`), its asks and
how each is named, its NetCDF and CSV forms, the names of what it writes,
the sentences it says and its own refusals — is
[`model/datafiles.md`](?doc=model/datafiles.md) § 5a; a worked example on
the carried CO₂ is
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
§ 9. Here, what is the vibration's own:

- **The result it is of** — the run the path names *(the user,
  2026-12-01: "The run the path names")*, read by the one rule every
  vibration door reads a folder by (`vibration_frames.result_file_of`) —
  a file named, the export asks it of the folder the file lies in
  ([`model/datafiles.md`](?doc=model/datafiles.md) § 5a, `asked_at`): a
  path inside a run — its folder, its result, a file of one of its calls —
  exports that run, from the Results tab (the run it shows) and from a
  script alike; a stage's folder exports that stage's newest run — a
  displacement sweep's stage too — and the calculation's folder its first
  stage's newest, as the command does (its `--bundle` is the calculation's
  folder). **Which run it read is said** *(the user, 2026-12-02: "it has to
  be explicit")*, first among what the export says, wherever the path
  named is not the run's own folder or its result — *read
  CO2/01_freq/run-0, the stage's newest run*; *…, the newest run of CO2's
  first stage*; *…, the run CO2/01_freq/run-0/fc lies in* — a script's
  `said`, the command's first `note:` line, the page's line. **A
  calculation with *Refine Raman* stages** exports one stage's run as any
  run, no file of the table across them, and says where that table is —
  *this exports one stage's run; the calculation's Raman across its stages
  -- freq's, refined by refine -- is postprocess.raman_stages over the
  calculation, or CO2.raman-stages.json where it is written* (§ 5.12, items
  5 and 7). A run read
  that holds no result is refused, naming it and its state — *not ended*
  (pending, queued, running): its finish writes it; ended: it ended without
  one, its session log saying why — never another run's result exported in
  its place. On the carried CO₂, whose stage ran
  once, its run and its stage's folder name the same run: each export's
  Raman view cites that run's result by its sha256, and the stage's says
  which run it read:

```python
>>> import hashlib, tempfile
>>> from pathlib import Path
>>> from molbuilder.postprocess import export, read_raman_data
>>> out = Path(tempfile.mkdtemp())                         # a folder outside the calculation
>>> by_run = export("CO2/01_freq/run-0", out / "run", laser_nm=633)      # a path inside a run: that run
>>> by_stage = export("CO2/01_freq", out / "stage", laser_nm=633)        # the stage's folder: its newest run
>>> result = hashlib.sha256(Path("CO2/01_freq/run-0/CO2.spectra.json").read_bytes()).hexdigest()
>>> [read_raman_data(w.path / "CO2.raman.nc")["derived_from"][0]["sha256"] == result
...  for w in (by_run, by_stage)]
[True, True]
>>> by_run.said[0].startswith("read "), by_stage.said[0]
(False, "read CO2/01_freq/run-0, the stage's newest run")
```

- **Its asks**: the laser, the width and the share of the Raman view.
- **Its files**, in a folder `<label>.vibration-netcdf/` (`<label>.vibration-csv/`
  as CSV; one zip from the Results tab):
  - `<label>.spectra.nc` and, on a SIESTA run with optical calls,
    `<label>.optical.nc`, each copied as its writer wrote it — an older
    one too: what its reader works out on read (its degenerate sets, its
    verdicts by today's rule, § 6.1) is the reader's of the copy, as of the
    file, and is in none of the CSV's tables, which hold what the file
    holds;
  - `<label>.steps.nc`, the steps of every run of the calculation,
    whichever run the export is of, and each step's SCF cycles — its
    relaxation's, its force constants', its optical calls' — composed now
    from the runs' own output files
    ([`model/datafiles.md`](?doc=model/datafiles.md) § 9.5). Where no run
    has an output with a step in it, the file is not in the export, and the
    export says so — on the carried CO₂, *no CO2.steps.nc: it is made from
    the runs' own output files, and none of CO2's runs has one with a step
    in it* (why the carried copy keeps no output,
    [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
    § 6.1);
  - with a laser named, `<label>.raman.nc`: the view composed now at the
    width and the share named, citing the two files it was computed from by
    name and sha256. With no laser named on a SIESTA result with optical
    calls, the export holds the data files and says the view is not in it.
- **Refused by name, nothing written** — the vibration's own refusals,
  in the words of the one rule of a path (`vibration_frames.result_file_of`):
  - a stage with no run yet; a stage's folder the description no longer
    holds; the run read with no result, named with its state;
  - a displacement sweep named by its calculation's folder — its stages,
    each a run of its own, so no one result is the folder's, whether or not
    a stage has run yet — in the export's own words *(the user,
    2026-12-02: the export command does not grow; its `--bundle` is a
    calculation's folder)*: the sweep's fact and the two ways to the export
    of one of its results, the Results tab's Export of the run it shows or
    a script's `postprocess.export` naming that run's folder — *CO2 sweeps
    the displacement over 2 stages, each a run of its own: an export
    is of one result -- open one run in the Results tab and use its Export,
    or name that run's folder in a script (postprocess.export)*;
  - a width or a share named with no laser — on a result whose Raman is not
    the optical route, a share named adds where its marks at another share
    are asked: the Results tab's box or a script's
    ([`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
    § 3);
  - a share that is not one (`activity.read_share`);
  - a laser named for a result whose Raman is not the optical route (a
    PySCF result stores its activity);
  - the view's own refusals (above);
  - a data file that does not read, in its reader's words.

  **A refusal of what the run read holds says which run it read, first**
  *(the user, 2026-12-02)*, as the export's notes do, wherever the path
  named is not the run's own folder or its result — *read
  CO2/01_freq/run-1, the newest run of CO2's first stage: CO2.spectra.json
  cites CO2.optical.nc, which is not beside it* — its result, its data
  files, the asks read against it and its Raman view
  (`vibration_frames.NamedResult.refusals_name_the_run`); the steps file is
  every run's, never the one read, and its words name no run.

**`<label>.raman.nc`** is written only by an export; every group, variable
and attribute it holds is [`model/datafiles.md`](?doc=model/datafiles.md)
§ 9.4. Its reader, `read_raman_data`, hands each mode's row back keyed as
the view keys its modes, `index_1based`. A view file written before its
floor, version 5 (molbuilder 2.92.0, when its verdict, its modes' verdicts
and its Raman step were added), is refused by its reader with the way on:
export the view again; one since is read key by key, its version said — a
version 5 view, which states no share, cut at the default, the only share
there was; a file of another schema is named so
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b).

#### 11. Where each piece lives

The run's pieces — the kind table's record of the run of points, the phases
table, the walk, the folder opener, the monitor's report steps, the job's
own steps, the result, the view and the export — are in § 8.1's file map,
one table for the whole calculation.

#### 12. What the design was checked against — H₂ in a 10 Å box

One shell script ran the three phases through one call function on SIESTA
5.4.2 of the packaged environment, each SIESTA call in its own folder,
every deck's coordinates read from `coordinates.fdf` beside it, and
molbuilder's own readers between the phases (`siesta_reader`, `read_fc` and
`hessian_from_fc`, `vibrational_modes`): 46 s in all, on 2 ranks.

| checked | measured |
|---|---|
| `%block AtomicCoordinatesAndAtomicSpecies < coordinates.fdf` | honoured: every output's first geometry is its coordinates file's, to the printed digits |
| the phases chained by the density | `fc` read `relax`'s `.DM` (*Attempting to read DM from file... Succeeded*); frame 0 read the force-constant run's `.DM` and converged in **one** SCF iteration — that file is the reference step's density (§ 5.3) — a displaced frame in four |
| the relaxation | 6 steps, 25 SCF iterations, 11 s; the bond 0.775 Å |
| the force constants | 13 steps, 41 SCF iterations, 19 s; 13 Hirshfeld and 13 Voronoi blocks; one mode, 4271 cm⁻¹ |
| the optical single points | 3.5–5.4 s each. `.EPSIMG`: 100,001 rows (5.3 MB) at `Optical.Broaden` 0.001 Ry, 10,001 (0.53 MB) at 0.01, 1,001 at 0.1. `.contrib.EPSIMG` 30 kB. `Optical.NumberOfBands` defaulted to every electronic state (10) |
| the polarizability | $\alpha_{zz}(0)$ = 1.32 Å³ at frame 0, 1.36 Å³ at 633 nm — against the molecule's measured 0.80 Å³ mean and 1.0 Å³ along the bond: independent states, no local field ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) § 3.3) |
| the Raman strength | $\partial\alpha_{zz}/\partial Q$ = 4.84 Å²/amu½ static, 5.08 at 633 nm; $R(\hat z)$ = 23.4 and 25.8 Å⁴/amu — not zero for H₂'s one mode, which is Raman-active and infrared-silent |
| the broadening composed after the run (part 10, step 2) | **exact**: the 0.001 Ry run's $\varepsilon_2$ widened by a Gaussian of $\sqrt{\sigma^2 - \sigma_{\mathrm{run}}^2}$ gives, at 0.01 Ry, $\alpha(0)$ 1.3208 and $\alpha(633\ \mathrm{nm})$ 1.3552 Å³, the direct 0.01 Ry run's 1.3208 and 1.3552; at 0.1 Ry, 1.3290 and 1.3648, against 1.3290 and 1.3648. The integral of $\varepsilon_2$ is 0.3290 either way; the f-sum 1.0027. The width itself moves $\alpha$ — by 0.6 % between 0.0136 and 1.36 eV — which is why every number states it |

Not measured here: a junction's optical cost and its `.contrib.EPSIMG` size
(every transition at every energy bin above 10⁻⁵), measured on one junction
frame on the machine that runs it
([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 5.1).

#### 13. Tests — each with the silent failure it catches

Each test below says what it runs and its kind — **e2e**, a real SIESTA run
made through `jobset init → prep → launch`, or **API**, molbuilder's own
calls with no engine — and the failure it catches, which would otherwise
pass unseen. The runs they make: the test suite's CO₂ at 150 Ry (§ 0;
`tests/test_siesta_vibration_e2e.py` — the carbon held, *Raman for* the
modes above 1000 cm⁻¹, the two stretches, so five optical calls); the
carried CO₂'s 500 Ry calculation, made again by
`tests/test_siesta_raman_step_e2e.py`; and the test suite's H₂, in
`tests/test_siesta_vibration_e2e.py` too.

1. **The SIESTA vibration run** — the test suite's CO₂ at 150 Ry, not
   stated relaxed (e2e). Catches:
   - a phase not joined to the one before: the index's `fc` coordinates'
     sha256 must be `relax`'s output's;
   - a call not made through its run script: its output, session log,
     monitor log and conclusion must be in its folder, each read as a point
     of the run;
   - the index, the result and the data file disagreeing;
   - a data file that does not read, by its reader and by
     `xarray.load_dataset`;
   - the result's phases and route wrong for the run: `phase_relaxation`
     *complete*, `phase_raman` *complete*, `raman_route` `optical`;
   - the run's state read *queued* before the first call, and *finished*
     only with the finish's entry;
   - the run's notification record missing its start, a milestone after the
     relaxation and after the force constants — each saying its phase's
     outcome and the run's count — or its finish (run-reports § 2.9); a
     failed part reported more than once per reason;
   - **the symmetry** lost: the antisymmetric stretch must read $R(\hat z)$
     ≈ 0 beside the symmetric one — CO₂'s mutual exclusion.
2. **The same run, launched again warm** after the person stopped it once an
   optical call had started (`jobs stop`) — and a copy of it launched again
   cold, stopped, then launched warm (e2e). Catches:
   - a launch again running a done call again: `relax` and `fc` must be
     taken over, each index entry naming the run that computed it
     (`taken_from`), the entry keeping that run's facts and no stamp of its
     own, no `.continued-from` in the call's folder, and the launch running
     only the optical calls;
   - an optical call's record standing on what only a run computing its own
     force constants writes.
3. **`raman_view`'s Kramers–Kronig transform** on a Lorentz oscillator's
   $\varepsilon_2$, against the closed-form $\varepsilon_1$; Gaussian lines
   spread at $\sigma_{\mathrm{run}}$ and then to $\sigma_{\mathrm{view}}$,
   against the same lines spread at $\sigma_{\mathrm{view}}$ at once (API).
   Catches the principal value, the units or the composed broadening wrong.
4. **The test suite's CO₂ exported at a laser**, NetCDF and CSV, its files
   read back through `postprocess.read_optical_data` and `read_raman_data`
   and through `xarray` (e2e). The view read back must equal the load's for
   the same laser and width, `derived_from` must name the two files by their
   sha256, and the antisymmetric stretch must read $R(\hat z)$ ≈ 0. Catches
   an export that writes another number than the page shows, a data file a
   notebook cannot open, and a view cut off from its source.
5. **A deck with `%block … < coordinates.fdf`**, read through the fdf
   reader, against the same deck written inline, and the atoms read from it
   (API). Catches the include not read — every deck reader would see no
   atoms.
6. **A displacement sweep's later stage**, added on Task setup in a group of
   its own, through `describe → prep → launch --dry-run` (the prep
   protocol's rows; API). Its prep says it takes the relaxation over from
   the first stage; in the first stage's group it is refused; its first
   launch waits for the first stage; `--cold` takes nothing; `--from` names
   a run, refused when that run holds no relaxation done. Catches a later
   stage that relaxes on its own by default, or shares a job with the stage
   it builds on.
7. **A file of one stage's run renamed for another stage**, over every name
   the name generator makes (API). Catches a call taken over keeping the
   first stage's names, so the later stage's readers find no output in it.
8. **The same sweep on the test suite's CO₂** (e2e): its `freq_half` stage's
   run takes `freq`'s `relax` call over, its record naming the call that
   computed it, its output found by the run reader. Catches the take-over
   not made, or made with names no reader finds.
9. **The test suite's CO₂ opened in the Results tab**: its list of runs
   (`tests/test_siesta_vibration_e2e.py`; e2e). Catches every call's row
   reading `run-0` alone — eight rows a person cannot tell apart.
10. **The test suite's CO₂ stated relaxed**, its structure saved with a note
    of the person's and an earlier run's `calculation` and `relaxation`
    records: the result's structure (§ 6.10, part 1; e2e). Catches the person's
    notes dropped, or the earlier run's records carried as this run's.
11. **The test suite's CO₂ at 150 Ry, viewed at 633 nm** (e2e). At this
    mesh its two stretches mix, so both read Raman-active. It checks, in
    order:
    - the step: the result's `optical.step` the force-constant
      displacement, and `raman_fd_step_ang` the `.FC` header's $\delta$;
      each mode's $\delta Q$ that $\delta$ over the largest row of
      the result's own mode, its `largest_move_ang` $\delta$; each optical
      frame's geometry in `<label>.optical.nc` the result's structure moved
      by $\pm\delta Q\,L$;
    - the verdict: both stretches Raman-active, above a ten-thousandth of
      the strongest; `band.found` *gap too high*, its words naming the
      widest gap — the mixing that
      [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
      § 3.2b and § 7 measure, which the rule does not call a symmetry; the
      exported view read back with its `cut` and its step as the load served
      them;
    - at a hundredth of the strongest (`activity_share`): the antisymmetric
      stretch — 5.1·10⁻³ of the symmetric one — inactive, the cut's words
      naming 0.01, the script's view at that share the load's, and the
      export at that share (`--activity-share`) read back with it; a share
      named with no laser refused, in the export's words;
    - the free atoms' infrared along z at that share: each mode's
      `ir_active` its strength against a hundredth of the strongest — the
      symmetric stretch, 0.5 % of the antisymmetric one at this mesh,
      inactive — and its `cut` naming the share;
    - the Methods paragraph: the run's step words, and with the view, its
      sentence ending in the cut's words;
    - on the page: each computed mode's number in the words the load serves
      beside it; each infrared cell its number in the load's words and its
      mark; the share's box greyed at the default, then at 0.01 and
      *Update* the antisymmetric stretch's Raman cell and the symmetric
      one's infrared cell reading *inactive*; the table's CSV each channel's
      mark under a column naming the share; and the page's Export carrying
      the share.

    Catches: the step not stated, or stated and not taken; a verdict by a
    fixed cut, which would call the mixed stretch forbidden and hide that
    the mesh mixed it; a file or a paragraph saying another cut or step than
    the view took; a number rounded away; a share asked and the verdicts
    taken at the default, or a file not saying the share it was judged at.
12. **`tests/test_siesta_raman_step_e2e.py`** — the carried CO₂'s
    calculation made again: `MeshCutoff` 500 Ry, at which its two stretches
    are nearly the symmetric pair
    ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
    § 7), the carbon held, *Raman for* all four modes, launched twice —
    under the force-constant displacement and under half of each mode's
    zero-point amplitude (its ranks and its time,
    [`process/testing.md`](?doc=process/testing.md) § 6.1a), each viewed at
    633 nm along z (e2e). Each run:
    - the symmetric stretch is the one Raman-active mode, the cut a
      ten-thousandth of the strongest, the widest gap stated beside it
      (*gap*, between the antisymmetric stretch's residue and the bends'
      rounding, that chapter's § 3.2b), each verdict its strength against
      the stated cut;
    - the antisymmetric stretch's strength is its mixed share squared of the
      symmetric one's, within 10 %;
    - under the zero-point rule each frame lies at
      $R_0 \pm \tfrac12 Q_{\mathrm{zp}}\,L$, the step stated, and the
      symmetric stretch's strength is the same as under the force-constant
      step within 1 %;
    - on the page, the force-constant run's view: each mode's Raman cell its
      strength in the words the load serves beside it, the three inactive
      modes with *inactive* after it, and the table's CSV each strength
      unrounded, with `raman_active_along_z_633nm_…eV_share_0.0001` and
      `raman_largest_move_ang` the load's.

    Catches: a verdict taken at the widest gap's middle, which reads the
    antisymmetric stretch Raman-active on this run; the frames pushed by one
    step and the derivative divided by another (the band off by the steps'
    ratio squared, that chapter's § 3.2b); a verdict moving with the step;
    an inactive mode's number rounded away to 0.00, or a verdict the CSV
    leaves out.
13. **The test suite's H₂ under half its zero-point amplitude** — its one
    free atom displaced, stated relaxed, on a coarse mesh and the smallest
    basis, its one mode's Raman asked under *half of each mode's zero-point
    amplitude*: its `fc` call and three optical calls, some 50 s
    (`tests/test_siesta_vibration_e2e.py`, `by_half_its_zero_point_amplitude`;
    e2e). It checks:
    - the result's `optical.step` the rule and ½, `raman_fd_step_ang`
      `null`, the optical calls' file the same;
    - each frame's position, read back along the mode by the mass-weighted
      projection (`vibration.coordinate_of`): half the mode's zero-point
      amplitude at its own frequency;
    - the view's step words and each frame's push of the most-moving atom;
    - on the page, the run summary's Raman line naming the step in the
      load's words, before a laser and after, and the Raman column's note
      the same;
    - the run's Methods paragraph naming the step; the view exported at the
      laser (`jobset export`) read back with its step.

    Catches the frames pushed by the force-constant step while the result
    states the zero-point one — the mutant tried: the zero-point rule
    returning the force-constant $\delta Q$, the frame read at 0.0213
    against 0.0336 amu½·Å — and the step stated nowhere a reader
    looks, or a $\delta$ the run never pushed by said beside its Raman.
14. **`describe → prep` of the test suite's CO₂ with the Raman step set** on
    Task setup's card — *Compute Raman* on, the force-constant
    displacement, then a quarter of each mode's zero-point amplitude (API;
    rows beside `tests/test_siesta_vibration_deck.py`'s). The `fc` deck's
    `vibration` block, read by its reader
    (`deck_record.extract_vibration_record`), states the rule and the
    fraction as set, the fraction `null` under the first; prep's count line
    names the step its modes' calls are pushed by; with *Compute Raman* off,
    `raman` is `null`, and the two items set are each said to have no
    effect here (§ 3.1). Catches a step set on the page that never reaches
    the job, which then plans by the default; and one set with Raman off,
    silently ignored.
15. **`vibration.raman_step_q` and `raman_step_words`** on H₂'s stretch,
    real and imaginary, under each rule (`tests/test_vibration_mechanics.py`;
    API): $\delta Q$ the rule's closed form from CODATA, the rule each mode
    took, the words naming the imaginary mode, and both refusing a rule or a
    fraction alike; and `modes_the_step_could_not_take`, from a result's
    optical citation: the imaginary modes computed under the zero-point rule,
    none under the force-constant step. Catches an imaginary mode pushed by
    a width it does not have while the words say it took the force-constant
    displacement; and a Methods paragraph or view saying every mode computed
    was pushed by half its zero-point amplitude.
16. **The catalogue's `raman_step` choices and default** against
    `vibration.RAMAN_STEPS` (`tests/test_catalogue_agreement.py`; API).
    Catches a rule renamed on
    one side — the form offering a name the record step refuses after the
    force constants.
17. **`activity.channel_cut` on each of its outcomes** — a gap; none two
    decades wide; one whose middle lies above a thousandth; one strength; no
    band — and an imaginary mode beside the bands, on measured strengths kept
    as the test's rows: ethylene's Raman, PySCF's CO₂ and water, the test
    suite's CO₂ at 150 Ry and a CO₂ at 500 Ry, the carried calculation
    computed to 3 Ry (`tests/spectra/test_activity.py`; API). It checks:
    - the verdict first as a result states it, then the cut, the gap's name
      and its two strengths;
    - with every mode computed imaginary, or none computed: no real
      strength — no line, and every verdict `null`;
    - the cut's sentence on each outcome;
    - at another share: that CO₂'s antisymmetric stretch (3.6·10⁻⁶
      of the symmetric one) inactive at a ten-thousandth and active at a
      millionth, the cut that share of the strongest and its words naming
      it; at a thousandth and a hundredth, the 150 Ry stretches;
    - `read_share`'s default and its refusals in one sentence — 0 and 1, the
      rule's two ends, and a word — and `channel_cut` refusing them alike;
    - a class changing with the share on two channels: PySCF's CO₂ at a
      tenth, its bends silent.

    Catches: the stated cut not the one the verdict took — two functions
    deciding one rule; that CO₂'s antisymmetric stretch read
    Raman-active (the widest-gap rule fails here); an imaginary mode taken
    as the reference; a share asked and not taken, or not said; a share
    outside (0, 1) taken — by a script asking `channel_cut` itself too.
18. **The finish by hand** on a copy of the test suite's CO₂ at 150 Ry (e2e;
    `tests/test_siesta_vibration_e2e.py`), run as § 5.5 tells a person:
    `mb_vibration.pyz finish` in the force-constant call's folder, with the
    job environment's own Python. Its result states the run's own
    relaxation and Raman phase, its optical data lies beside it and the
    run's root is left alone, and it says the reference geometry's largest
    force against the tolerance the result's verdict was taken against
    (`engine_metadata.reference_force_criterion_ev_ang`), in the force
    constants' milestone's one sentence. On the sweep's later stage, its
    deck stating a tolerance of its own, it says the one the relaxation it
    took over ran to. Catches a run
    that relaxed written *not requested*, a Raman asked written as none, the
    root written over, a later stage's own tolerance printed beside a
    verdict taken against its relaxation's — and the step checked on
    molbuilder's own Python, where a job's would not run it.
19. **The view's asks and its width** (`tests/spectra/test_raman.py`; API):
    `read_ask` reads a laser or a width given as numpy's numbers as
    Python's, and refuses a truth value or a text naming the ask; a width a
    hair below the run's is refused naming the width as asked and the run's
    as shown, two different numbers. Catches a script's `np.int64(532)`
    refused as no positive number, and a refusal printing two equal widths.
20. **A force-constant call stopped and continued over runs** (part 6) —
    the test suite's CO₂ stated relaxed, its run stopped by its line once
    its `fc` call has eight or more movements (run-0), again after two more
    (run-1), then once the call is done and an optical call has begun
    (run-2), and launched once more to its end (run-3)
    (`tests/test_siesta_vibration_e2e.py`, `continued_fc`; e2e). It checks:
    - **where it goes on**, launched again from run-0 and from run-1: the
      new run's deck's `FC.First` the first free atom not whole, its
      `FC.Last` the same; launch's line and `status` saying how far the
      call got; the run's `.continued-from` naming the call it continues;
      the deck still *the same calculation*. Catches a call walked from its
      start again — every atom done computed again — or going on inside an
      atom;
    - **the result one run gives**: run-3's result read across the runs —
      its nudged range the call's whole, the deck it cites the first run's,
      its Hessian and its frequencies within what the SCF tolerance allows
      of the same call one run made. Catches a call read from its last run
      alone, an atom's force constants missing or counted twice.

    The Results tab's side of the same runs is
    [`web/trajectory.md`](?doc=web/trajectory.md) § 8's.
21. **A force-constant call that finished no atom** — the test suite's
    CO₂, relaxing, its run stopped once its `fc` call has begun and before
    a free atom is whole (`tests/test_siesta_vibration_e2e.py`,
    `stopped_in_fc`; e2e): `status` says *the force constants, not done,
    start over -- 01_freq/run-1 finished none of them*, and launch's dry
    run takes the relaxation over and says the same inside the start's
    parentheses. Catches a call said to continue from nothing, and a run
    whose relaxation is done said to have left nothing to go on from.

**No test holds a forbidden mode's residue to $1/\delta Q^2$ on a real
run.** That law is the central difference's, for a residue of one fixed
size (part 9; [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.2b). A real run's residue is not of one size: CO₂'s comes from the
mesh mixing its two stretches, a share of the allowed stretch that is the
same at any step (measured on the test suite's CO₂ at 150 Ry and on the
carried 500 Ry calculation, that chapter's § 3.2b and § 7); a bend's, whose
two pushed geometries are mirror images of each other, is only the rounding
of those two calls. Such a test would
check which residue the run has, not what molbuilder computes. What the step
must hold — that it is taken as stated — the tests above hold; that an
allowed strength and the verdict do not move with it was measured on the
carried CO₂'s calculation under both rules (that chapter's § 3.2b).

---

### 5.12 Raman in steps — a later stage refines picked modes, and the order the points run in

> **Built: the stages, the table, the gap and the cuts, 2.110.0; refining selected modes live — the weights, the pick — 2.115.0 (part 0)** — the person's yes given (2026-12-06; 2026-12-09: "yes
> confirmed"), and the eight decisions below theirs (2026-12-09: "accept all
> eight"); what is still open of the Raman, with its context, [`engines/raman.md`](?doc=engines/raman.md), each item in [`plans/plan.md`](?doc=plans/plan.md).
> **The reading side — the gap, the lower cuts, the table across stages,
> what a script reads — every piece on the door that already answers its
> question; the gap read as each optical call is recorded (the person,
> 2026-12-15: "go ahead with (a)")** *(the person, 2026-12-14: "discipline
> your design work on Raman, make sure it is based on existing framework and
> jobset design, instead of reinventing wheels unnecessarily"; "make sure
> parser would be updated to provide api and support for the extended Raman
> work"; 2026-12-15: "discipline your design/coding, do not reinvent wheels,
> handcrafting code that are not unified or based on existing framework")*.
> *(The person, 2026-12-06: "qualitative -> coars quantitative -> accurate
> quantitative steps to fully update the result"; "the cutoff as the only
> parameter (or maybe some others if make sense and correct)"; "can we have
> the stage to allow user to adjust which mode gets calculated first … a few
> numbers is fine, first largest weight of unfinished mode gets picked"; and,
> choosing the weights over a pick by number: "it's an arbitrary number user
> can change in real time and only the unfinished ones will be compared so no
> back tracing effect".)*

**Why.** A SIESTA Raman point costs its optical calculation, and that cost is
the number of pairs of states it sums, set by the *Optical spectrum cutoff*
([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.1a). On a 312-atom gold–BDT–gold junction a point at 3 Ry took 8.1 h on
16 ranks — 25 modes, 51 points, about 17 days — where 5 eV would take about
18 min a point and 20 eV about 3.4 h. **The cutoff touches only the
polarizability and the Raman strengths**, never the frequencies, the modes or
the infrared (§ 3.1a there). So a run can screen every mode cheaply and spend
the hours on the few that matter, as an optimization goes coarse to tight.

#### 0. Refining selected modes, live — the design

> **Built: the run, the command line and a script** (2.115.0), **the
> pages** (2.115.1) **and the table as a file** (2.115.2) — items 1–7; the
> table's three writers and the summary's options judged per calculation
> with the person's yes (2026-12-20: "yes, write it in and start the
> review"; the laser asked for in words, "Ask in words"). The
> person's yes on it, on
> three reviews' fixes — the second's every mode's calls planned at the force
> constants, the weights choosing which run — and on the fix readers' (2026-12-19:
> "1, write them in and run the narrow fix reader"), with a call's folder
> holding only what is its own, the programs the run's one copy ("consolidate,
> and check again for logic, practical and framework level design … update
> contract, and the implement when all contracts are in order"); its last
> reading, then the code. This part is the single source
> of truth for refining selected modes; the items below point to it.

*(The person, 2026-12-06: "we can design the vibration /spectrum calculation
the same way/workflow as the structure optimization … with the cutoff as the
only parameter"; "can we add some arbitrary weight that we can put into a
refreshable file which the script would read when it tries to find the next
mode for calculation? … first largest weight of unfinished mode gets picked".
2026-12-19: "the two stages of coarse and refine can be designed together, and
refine does not have to be submitted and can pending on the confirmed list,
which can be updated further during running. this list can be updated during
coarse running, after coarse running or during refine stage running"; "it's
not the stage/prep that will need re-work, it's the continueous real-time
update of the selected mode or selection condition that will let the run of
refinement stage or continued/repeated run of the refinement stage to pick up
these information (and during its running this can be updated too) and act";
"whether a mode is "selected" or "unselected" should be differentiated in the
weight value itself, and also in UI this can be clearer so user know what's
coming"; "the weight is assigned to a mode by the user, and if this is an
unfinished mode in the current running, it will participate in the next round
of weight-based selection"; "the table can have a "sorting" which lists things
by wave number, or "selection weight""; "changing weight on a finished mode of
the current run/stage will not do anything because it is already done. only
unfinished modes will be involved in real-time next-round weight selection".
The four choices, 2026-12-19: weight 0 off, 1 on, above 1 first; a mode with no
line weighs as its stage's *Raman for* picks it; nothing left, the run ends;
the weight decides, the preparation of a mode's calls is the code's.)*

##### 0.1 For the person — what you do, and what you see

1. **Describe the first stage and its refinements together** on Task setup —
   each refinement a stage with *Refine Raman* on and its own optical cutoff —
   and prepare them together. Launch the first stage; launch a refinement when
   you choose: alone, or behind the first stage in one *sequence of groups*
   ([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0). A
   refinement takes the first stage's force constants over, and its
   relaxation, so its modes are the calculation's: mode 3 is one mode in
   every stage's table (items 2, 3; built).
2. **Every stage — the first and each refinement — has one weight per mode**,
   read from its `raman-order`: a file in the stage's folder, on the machine
   the job runs on, a mode and its weight a line:
   - **0** — off: the mode does not run while it holds 0;
   - **1** — on: the mode runs, in mode order among the others at 1;
   - **above 1** — on and ahead: the largest runs first;
   - **a mode with no line** weighs 1 where the stage's *Raman for* picks it —
     every mode, or its frequency in the range — and 0 where it does not. So
     with no file a stage runs what *Raman for* picks, in mode order — a
     refinement too: set its weights before you launch it, by hand or on the
     Results tab.
3. **Change the weights at any moment** — before a stage is launched, while
   it runs, after it. **Every run of the stage reads them before every call it
   starts**: of the modes **not finished** in that run, the one weighing most
   above 0 runs next; equal weights go by mode number. A mode finished in the
   run — computed there, or taken over computed — is out, whatever its
   weight. A call running is never interrupted, and a mode's two calls run
   one after the other. The equilibrium runs first, once some mode is on. A
   call that failed waits for the next launch.
4. **When no unfinished mode weighs above 0, the run ends** — at once, if none
   is on when it starts. Every finished call is kept, and the calls of the
   modes off are *left out*. The run is *finished* when every call is done or
   left out; a call of a mode on that failed leaves it *failed*. **Launch it
   again** — after raising a weight, or after setting a failed mode to 0 —
   and the finished calls are kept: every unfinished mode on runs, one whose
   call failed included; with none on, the launch runs only the run's end,
   which marks the calls of the modes off *left out*. A launch with nothing to
   do, the run finished, is refused: where some calls were left out, saying to
   raise a weight in `<NN>_<stage>/raman-order`; where every call is done, to
   start over with `--cold` (§ 5.11, part 6). After you raise a weight on a
   finished run, `jobset status` and the Results tab name *launch it again* as
   the next step — a stage prepared before 2.116.0, its group's prep
   ([`job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b, *Refused at
   acting*).
   No queue allocation is held waiting.
5. **What is coming is shown everywhere the run is.** Each mode shows its
   weight and where it comes from (its line, or *Raman for*), and two things:
   - **what happened to it** in the run, in the run's own words — *done*,
     *running*, *failed* (a call of it failed), *not done* (a call of it ran
     to its end and did not converge), *not run*, *left out*, *queued* (not
     reached yet);
   - **its place in what is coming** — *next*, then 2, 3, … in the order it
     will run; *off* for a mode not done at 0; nothing for a mode with no
     call to come at a weight above 0 — done, its last call running, or
     failed while its run goes. `jobset status` says it of each call: *off*
     for a call still to pick of a mode at 0.
     For a run that has ended, the places are those a launch again would run:
     a run stopped at its time limit shows mode 9 *not run* and *next*.

   Places are shown for each stage's newest run; an older run shows how it
   ended. Where:
   - `jobset status <stage>` lists every mode;
   - the Results tab's Run panel keeps its one line — the next mode, its
     weight, and how many on are left — read from the file as it is now;
   - the Results tab's modes table: a weight column for each stage whose
     modes are the shown result's — its own stage, and where it is a stage
     the merged table reads, every stage merged
     ([`web/spectra.md`](?doc=web/spectra.md) § 3.4) — and each mode's state
     and place;
   - a script: `postprocess.raman_queue(stage)`.
6. **Set the weights on the Results tab** — no laser needed: in the modes
   table, each stage's column holds a number per mode — blank, as *Raman for*
   gives it; 0 off; 1 on; above 1 ahead. Sort the table by wavenumber or by
   weight, a blank sorting at the weight *Raman for* gives it. Numbers you
   type stay yours until you write or discard them, while the page follows a
   running run and redraws the table. *Write weights* asks once, then writes that stage's `raman-order`
   whole — a line per mode with a weight, comments typed in it not kept *(the person, 2026-12-20)* —
   on the machine the page's server runs on — the job's, where the server
   runs there; a calculation copied to another machine runs on the copy's
   file there. The table's CSV and its filter carry each weight, state and place.
7. **The table as a file** — `<label>.raman-stages.json` in the
   calculation's folder: the merged table as it stands when written, the
   runs staying the data. Three ways write it, all through one writer, so
   the same table gives the same file *(the person, 2026-12-20: "add the
   button on the Results tab too, and the api for user script")*. A
   calculation with no *Refine Raman* stage has no table: the command line
   and a script refuse it in one sentence (`why_no_refinement`'s); the
   Results tab shows the button only beside the merged table, its route
   refusing a result the table does not merge:
   - **the command line**: `jobset summarize task --laser-nm <wavelength>`
     writes it at that laser, each stage at its run's own width, and prints
     it, as it writes and prints `<label>.fc-sweep.json`. Without
     `--laser-nm` it writes no table and prints the line that asks for one —
     a calculation with refinements and no displacement sweep then writing
     nothing, which is no refusal. A calculation with a displacement sweep
     and refinements gets both files, each composed before either is
     written, so a refusal of either leaves both as the last summarize wrote
     them. Each option is refused where the calculation has nothing it
     applies to: `--laser-nm` with no refinement, `--tolerance-cm1` with no
     displacement sweep. `status`'s next step prints a line you can run —
     `jobset summarize task` and the calculation — and asks for the laser in
     words: *then the same with `--laser-nm` and your laser's wavelength in
     nm, for the Raman across the stages* *(the person, 2026-12-20: "Ask in
     words": a value only the person knows, asked for in words as
     [`execution/job-system.md`](?doc=execution/job-system.md) § 5.3 asks a
     machine's name)*;
   - **the Results tab**: *Write the table*, on the merged table wherever it
     is shown, writes the table at the laser, the width and the share
     applied on the bar, from the runs as they stand at the click; a line
     beside the button names the file written until the table is drawn
     again; no confirm, the file being molbuilder's own summary that no run
     reads;
   - **a script**: `postprocess.write_raman_stages(calculation, laser_nm=…)`
     writes it from the runs as they are at that moment and answers the
     file's path — the way a script makes sure the file it reads is
     current: write it, then read it, `postprocess.parse(path).payload`. A
     script that wants the numbers alone asks `postprocess.raman_stages(…)`,
     which is always current and writes nothing.

   **Writing it again is the refresh**: nothing rewrites it on its own. The
   Results tab composes the table itself on every load, never reads the
   file and lists it nowhere, as it lists no `<label>.transport.json`; its
   catalogue row is a *record*, so no folder opens at it. The file says what
   it was composed at and from: the laser, each stage's run and width, the
   cut, the stages pending or failed, when it was written and by which
   molbuilder. **No lock**: the file is written whole — a temporary file
   renamed over it — so a reader sees the file before or after, never half
   of one; two writes at once leave one of them whole, the one renamed
   last, which may have been composed first; and nothing is lost that the
   runs do not hold, the file being composed from them alone. One file a
   calculation: a write at another laser replaces it; the file states its
   laser.

**What changes for a file written for the rule before 2.115.0**: **0 now
means off** — before, a mode at 0 ran, in mode order; **1 now means on** —
before, it ran ahead of the modes at 0; a negative weight and a line for mode 0 (the
equilibrium) are lines read wrong, said and skipped. **Every mode's two calls
are planned** at the force constants, whatever *Raman for* picks — a run's
`optical/` holds a folder for each, and those of modes off end *left out*.
**A call's folder holds what is its own** — its coordinates, its records, its
deck and run script — and the pseudopotentials SIESTA reads beside it; the
programs are the run's one copy in `optical/`
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2,
*What a planned point's folder holds*). A run planned before 2.115.0 lists
only the calls its *Raman for* planned, and its weights choose among those: a
mode with no call there has no place and is not counted on, and its words
point to `--cold`, which plans every mode, never to raising a weight; a
refinement plans its own anew, every mode.

##### 0.2 For developers — the design, level by level

**The framework — a run of points**: *The kind's pick*,
[`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2 — the
one home of its rules, which this part does not restate.

**The framework — what `summarize task` adds up**: a kind's summary
on its engine, `jobset.summarize.TaskSum`, the kind table's `sum` part
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3) —
extended, never a second one beside it. **Each option it reads is declared
with the rule that says why a calculation has nothing it applies to**
(`summarize.SumOption`: the option's name, its help, that rule — a function
of the calculation answering the sentence, `None` where the option
applies — and, where a file needs the option, the words the next step asks
for it in). The verb's options are built from the declared ones, each flag
the option's name with dashes by the one rule the export's options follow
(`commands.option_flag`, `laser_nm` → `--laser-nm`): the verb refuses an
option by its rule, in its words; an option the calculation's pair's
summary does not read is refused, naming the pairs whose summary reads
it — a benchmark's summary among the refusers. The next step's line
(`runstatus._steps`) stays a line you can run, `summarize task` and the
calculation, and after its `#` asks in words for each option the
calculation needs — one composer, `commands.summarize_line`, which a
summary's own asking line takes too, keeping the options the person typed
as typed — a value only the person knows asked for in words, as
[`execution/job-system.md`](?doc=execution/job-system.md) § 5.3 says. A
transport calculation's summary reads no option.

**The kind — a SIESTA vibration** — each piece on the door that owns it:

| piece | owner, extended | what it does |
|---|---|---|
| the weights | `spectra.selection.read_order` (a mode ≥ 1, a weight a finite number ≥ 0); `siesta.vibration_phases.stage_weights` (the file, read each time) | one line, one mode's weight; a line read wrong said and skipped, never a stop |
| a mode's weight | `spectra.selection.mode_weight`, one rule beside `select_modes` | part 0.1, item 2 — what the pick, the queue and the page ask |
| planning | the `fc` call's record step, `spectra/siesta_vibration._plan_optical`, the layout `siesta.vibration_phases.optical_calls`; a planner carried plans again (the plan script) | the equilibrium and both calls of every mode; the optical data file and the result's citation written, every frame pending, the Raman phase *running*; each call's folder what is its own (`runfiles.beside_the_deck(…, planned=True)`; [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2, *What a planned point's folder holds*) |
| the pick | `spectra.selection.optical_queue` (the order); `siesta.vibration_phases.queue_of` (the composer), which travels; `spectra.siesta_vibration.pick_call`, the bundle's `pick` verb, run by the pick script's step (the kind table's `steps`, the moment `pick`); its stamps `runpoints.pick`, its file `runpoints.write_next_point` | among the calls not ended in this run and not picked in it, the next by part 0.1, item 3 — +δQ before −δQ; none — nothing. Stamps the call `picked`; writes each call's `turn` (runs-of-points § 1.2, rules 3, 4) and `facts.next`, the call it names; an empty pick writes `pick_ended: empty` with the kind's reason, *its mode is off* |
| left out | the kind's reason, in `siesta.vibration_phases`, carried by `pick_ended` to the shared close | *its mode is off*. A state of a frame and of a side wherever those are written and read: the result's (`spectra.results.OPTICAL_STATES`, which `checked_optical` holds to), the optical data file's (`spectra.optical_data`, its `state`), the Raman view's and its export's (`raman._mode_vars`) — written by `_optical_state`, read by the Raman view (`raman.raman_view_of`) and so by the merged table's rows, never *not ended*; `_optical_state` reads it from the index, as the run's words do (runs-of-points § 1.2, rule 9) |
| the queue — what is coming | one composer in `siesta.vibration_phases`, the declaration's `queue` part (runs-of-points § 1.2, rule 4), given the run's rows and the stage's file — it travels and asks nothing of this machine; its callers hand it what they read | each call's turn, and beside it its mode's weight and where that comes from, and the weight *Raman for* gives it (`selection.mode_weight(mode, freq, {}, asked)`, *raman_for* — what a blank cell shows) — for the stage's newest run alone, as runs-of-points § 1.2, rule 4 says; an older run's rows carry none. For a stage not run yet: its *Raman for* from its prepared force-constant deck (the `vibration` block the declaration's `run_facts` reads), its modes from the first stage's newest run whose `fc` is done — that run's result, every mode. Asked by `continuation.points_state`, `jobset status <stage>`, the load door (`raman_stages.weights_of`) and `postprocess.raman_queue`; a stage's calls read by one door, `continuation.stage_rows(calc, stage, run=None, reading=None)` → `(run, reading, to_come)`: the stage's newest launched run (`None` for none), its reading (`reading`, the reading of `run` a caller read already, used only where `run` is that newest run), and — no run launched, or its run took its planner over and lists no point it planned yet (`runpoints.taken_over_unplanned`) — the declaration's `to_come`, else `[]` (a refinement launched cold computes its own force constants, its calls coming with them; a run that does not read lists none); which `runstatus` (its `to_come`, its points kept its own), `postprocess.raman_queue` and `weights_of` ask; a kind that is no run of points has none |
| the count | `vibration_phases.count_words(rows, facts)` | § 5.11, part 7, its words — on the job from the turns the pick wrote, on this machine from the composer's, so the Run panel's line follows the file as it is now |
| a mode's state and place | `siesta.vibration_phases.mode_queue(calls)`, beside the composer | from its two calls' rows as the queue gives them: its weight and where it comes from; its **state** — *done* where both calls are, else the first of *left out* (a mode with a side left out reads *left out* everywhere), *failed*, *not run*, *not done*, *running* a call of it holds — the one order, `vibration_phases.MODE_STATE_ORDER`, which the Raman view's side not done asks too (`raman.raman_view_of`) — else *queued*; its **place** — the modes ranked by the first of their calls with a turn, *next* then 2, 3, …; else *off* for a mode not done at weight 0; else none — a mode with no call to come at a weight above 0: done, its last call running, or failed while its run goes |
| the weights served | `spectra.raman_stages.weights_of(calc, path, reading=None)`, floor 6 beside `raman_stages_of`, `calc` the calculation its caller opened (A16) — the stages: the shown result's own, and, where the shown run is one the merged table reads — its stage's newest attempt (`materialize.latest_attempt`, the run the table reads a stage's result from), of a stage merged — every stage it merges, by the one merge rule `raman_stages.merges_of(calc)` — merged only where the force constants are one call: each stage judged by its newest run, a stage with a result by its result's run, one launched with no result by the `fc` its newest launched run took over (`runpoints.taken_from`, read from the index), one not launched as merged (its launch takes over the first stage's, `to_come`); whether it merges with the first stage's shown run or stands apart and why; asked by `raman_stages` too; a displacement sweep's later stage alone, on its own result; each stage's calls by `continuation.stage_rows`; each mode by `mode_queue`; the shown run's reading handed in (`reading`) only where the shown run is its stage's newest launched run, the load taking it from the run door (`runstatus.run_reading(path)`, which `run_answer(path, reading=)` composes its answer from, and the calculation it opened), never read twice. The load door's `results.raman_weights`, with or without a laser; none for a result in no calculation, or whose stage plans no optical call; one that cannot be composed said (`raman_weights_said`, on the bar's line), the result still loading | for each stage, its `raman-order` below the calculation (`file`), its newest run, whether that run is live, and each mode's weight, where from, its *Raman for* weight, state and place, each column on any of the stage's results speaking of its newest run *(the person, 2026-12-20)*; a stage with nothing — a refinement not prepared yet among them — `modes: []` and its words why ([`web/web-api.md`](?doc=web/web-api.md), the load's row) |
| the weights written | `siesta.vibration_phases.write_stage_weights(stage_dir, weights)`, the one writer beside the one reader (`stage_weights`), through `persist.write_bytes` — imported as the module's other imports are where it travels (its `TRAVELS_WITH`); asked by `POST /api/spectra/weights` (its row in the path fence's table), which refuses a stage the shown result shows no column for — one that lists no mode yet among them — and a mode outside that column's modes, by `weights_of`'s answer | the stage's `raman-order` whole: a line per mode with a weight, by mode number, a mode with none no line; the writer refuses what the file's grammar refuses, each mode read by the one whole-number door (`units.whole_number`), each weight by the one number door (`units.finite_number`), and the text composed read back by the file's one reader (`selection.read_order`) — a mode not a whole number from 1, a weight not a finite number from 0 — before anything is written; the route answers the file written, whose folder the page announces ([`web/projects.md`](?doc=web/projects.md) § 2), and the column read back |
| the page | `web/static/lib/spectra/core.js` (the modes table), drawn from the load's `results.raman_weights`; the app's one confirm (`warningModal.confirm`); the follow (`watchTick`), its change check reading the weights too | [`web/spectra.md`](?doc=web/spectra.md) § 3.4 — a weight column for each stage the shown result shows, each mode's state and place under its weight; a click in a cell edits it, the redraw keeping its focus; numbers typed held in the viewer's per-file view and drawn over the follow's redraws until *Write weights* or *Discard*, the write's answer over a follow's that left before it; the follow going on while any column's stage's newest run is live; sort by a stage's weight; the CSV and filter reading the cells as shown |
| a launch again | the declaration's `queue` part, as the next walk will see the run (runs-of-points § 1.2, rule 10) — asked by `submit._points_walk` (the dry pick, its refusal `_all_done` in the kind's words) and, through the rows' turns, `runstatus._steps` | § 5.11, part 6, words the refusal and the run's end alone; the next step's row is [`execution/job-system.md`](?doc=execution/job-system.md)'s, *The next step* |
| the record of what ran | `facts.selection`: *Raman for* as asked, and the modes planned — every mode | *selection* keeps this one sense; the live file is *the weights* |
| prep's count | `vibration_phases.run_size_words` | 1 + 2N calls planned, N every mode the run reports; *Raman for*'s modes on unless a line says otherwise |
| a run whose optical calls all ended left out | the finish (`_with_raman_phase`): `raman_route` none, `phase_raman` complete — what `raman.none_computed` and the view's refusal read; `raman._way_on_without_a_spectrum`, `methods.siesta_raman_sentence` | *no mode was on, so no optical calculation ran — raise a weight in the stage's `raman-order` and launch it again*. A run with some modes computed keeps the route `optical`. A run planned before 2.115.0 that planned no call says its range kept no mode |
| the modes computed — the words | `vibration.modes_the_step_could_not_take`, `raman.step_words_of` (the load's `raman_step_words`, the view's `step_words`, the merged table's `alike`), the finish's Methods sentence, `methods.RAMAN_ROUTE_WORDS["optical"]` | every word about the modes pushed names the modes **computed**, never those planned: a mode left out — an imaginary one at 0 among them — is never said pushed or stepped; the route's words and the Methods sentence alike, *along each mode computed*, and the Methods sentence names the modes left out |
| the summary | `spectra.vibration_sum.SUM`, the vibration's one `TaskSum`: its `run` composes the displacement sweep where the calculation has one (`displacement_sweep.why_no_sweep` none) and the merged table where it has a *Refine Raman* stage (`raman_stages.why_no_refinement` none, beside `refining` — the twin of `why_no_sweep`) and a laser is given (`raman_stages.raman_stages`; its `ValueError` and `OSError`, the ones the load door catches, said as a `SumError`), then writes each, the table through the one writer; `why_none` — neither, its sentence the two rules' sentences; its options `tolerance_cm1` (rule: `why_no_sweep`) and `laser_nm` (rule: `why_no_refinement`; the next step asks for it in words); its ledger event `vibration-summary`, naming each file written (none, where nothing was) and the laser | part 0.1, item 7 — each option refused in its rule's words; without `--laser-nm` the table not written and the line that asks for it printed, nothing written being no refusal; with both, each composed before either is written, a refusal leaving both as they were; a calculation with neither refused in one sentence naming both |
| the table as a file | `spectra.raman_stages.write_raman_stages(calc, table)`, beside the composer (`raman_stages`), the one writer of the table its caller composed — the summary's `run` and `postprocess.write_raman_stages` with `raman_stages`, `POST /api/spectra/raman-stages` with `raman_stages_of`; each caller refusing a calculation with no refinement by `why_no_refinement` (the route: `raman_stages_of` none); through `persist.write_json` (a unique temporary file renamed over the file: no lock, part 0.1, item 7); its name `runfiles.ROLE_RAMAN_STAGES` composed by `runfiles.compose`; its record composed by one function, `raman_stages.raman_stages_record(calc, table)`, which the writer writes and the summary prints; its printed form `raman_stages.raman_stages_text(record)`, beside it as `sweep_table_text` is beside the sweep's | `<label>.raman-stages.json` at the calculation's root, `molbuilder/raman-stages@1`: `schema`, `label`, `generated_at` (`runrecord.stamp`), the writer under `written_by` (`persist.written_by()`, as the transport record states it), and the composer's answer as it is served (`RamanStages.to_wire()` — the laser, each stage's run, width and why it stands apart, each mode's row, the cut and its share, the band, the stages pending and failed) — nothing derived that the page is not served; its reader `parse/sidecars/raman_stages.py` (`RamanStagesRecordFileParser`, its `FAMILY` with `written_by_key=persist.WRITTEN_BY`, read by key — the sweep's reader's twin in how it claims and reads the file), so `postprocess.parse(path)` reads it; its catalogue row kind *record*, level *calculation*, its writer the command, the Results tab and a script, *only* a *Refine Raman* stage — so no folder opens at it; printed in the words it is served with (`cutoff_words`, `strength_laser_a4_amu_words`, `broaden_words`, `cut.words`, the pending's and failed's `words`): each stage (its run, merged or apart and why, its cutoff), then the table's cut, then each mode (its wavenumber to 0.1 cm⁻¹ as `sweep_table_text` prints one, the merged strength in its words — the mode's state where it has none — and the stage it is from, `raman.ACTIVE_WORD` where the cut marks it), then the stages pending or failed |
| the page's *Write the table* | `POST /api/spectra/raman-stages` (`web/blueprints/spectra.py`, its row in the path fence's table): the result's path and the bar's applied laser, width and share, as the load takes them — the calculation opened once (A16) and handed to `raman_stages_of(calc, result_path, …)`, which takes the calculation its caller opened as `weights_of` does (the load door handing it the one it opened), the table it composes written by `write_raman_stages`, composed once; a result whose run the table does not merge refused (*read alone -- no table across the stages to write*); `web/static/lib/spectra/core.js` draws the button with the merged table's note ([`web/spectra.md`](?doc=web/spectra.md) § 3.3), its server door announcing the folder ([`web/projects.md`](?doc=web/projects.md) § 2) | the table at the bar's laser, width and share, from the runs as they stand at the click, as the file; the route answers `{ok, written}`, `written` the file's absolute path, as the weights route's is — the page announces its folder and a line beside the button names it until the table is drawn again; a refusal on the bar's line |

**The API — what a person and a script reach:**

| surface | what it is |
|---|---|
| the file, on the machine the job runs on | `<NN>_<stage>/raman-order`, the weights of part 0.1, item 2; its catalogue row (`runfiles.RAMAN_ORDER_FILE`): written by the person — or by the Results tab once confirmed |
| the pick script | `<label>_<NN>_<stage>.pick.sh`, prep's, beside the plan and finish scripts; its catalogue row |
| Python | `postprocess.read_raman_order(stage)` (the lines); `postprocess.raman_queue(stage)`, the composer's answer — the one answer to *what runs next*; `postprocess.next_optical_call(run)`, the call the pick named last (`facts.next`) — while the run goes, the call running; `postprocess.raman_stages(calculation, laser_nm=…)`, `postprocess.raman_view(…)`; `postprocess.write_raman_stages(calculation, laser_nm=…, broaden_ev=None, activity_share=None)` — the table composed from the runs as they are now and written, its path answered, a calculation with no refinement refused (`ValueError`, `why_no_refinement`'s words); the file read back by `postprocess.parse(path).payload` (part 0.1, item 7) |
| command line | `jobset status <stage>`: each call's weight, state and place; `jobset status`'s next step, *launch it again* on a finished run whose weights put a mode on; `jobset summarize task --laser-nm <wavelength>` (part 0.1, item 7), each option refused where the calculation has nothing it applies to, and the next step asking for the laser in words where it has a refinement |
| server | `POST /api/spectra/load`, the merged table (`raman_stages`) at a laser — and each stage's weights, states and places with the modes (`raman_weights`, `raman_stages.weights_of`), whenever a stage of the calculation runs optical calls, no laser needed; `POST /api/spectra/weights`, one door writing a stage's weights through the one writer (`vibration_phases.write_stage_weights`), as `POST /api/results/notify` writes the switch through `runrecord`; `POST /api/spectra/raman-stages`, the merged table at the bar's laser, width and share, from the runs as they stand at the click, written through the one writer (`raman_stages.write_raman_stages`) |
| pages | Task setup: the *Refine Raman* column, *Continue from*. The Results tab: the merged table (*Raman from*, *Cut lower*), the Run panel's line from the count; the modes table: a weight column for each stage whose modes are the shown result's (part 0.1, item 5; [`web/spectra.md`](?doc=web/spectra.md) § 3.4), set there — numbers typed kept through the follow's redraws until written or discarded — and written once confirmed; sortable by wavenumber or by weight, a blank at its *Raman for* weight; the CSV and the filter carrying weights, states and places; *Write the table* on the merged table (part 0.1, item 7) |
| the summary file | `<label>.raman-stages.json`, `molbuilder/raman-stages@1`: a record (its catalogue row, kind *record*, its reader in `parse/sidecars/`), never a result role — no folder opens at it; written by the command, the Results tab and a script through one writer, whole, no lock (part 0.1, item 7); its row in `job-contracts.md` § 6.1's Results table |

The open work, each item with its evidence, is the plan's 2.115 items.

#### 1. What a person does

1. **The first stage, coarse**: the vibration as today — relaxation, force
   constants, modes, infrared — with Raman for every mode *Raman for* picks,
   at a coarse tier that still counts the structure's pairs (the tiers, § 3.1;
   why a junction's pairs are counted there, the science chapter's § 3.1a).
2. **A later stage, finer — *Refine Raman***: on Task setup, add a stage after
   it and turn on its *Refine Raman* (`raman_refine`). It **takes over the
   first stage's force constants, and its relaxation where it ran one** — its
   `fc` call, and its `relax` call unless the structure was stated relaxed
   (§ 2.2), copied whole, each recording where it was taken from — and so its
   modes, computed once; it never takes the first stage's optical calls. The
   run it takes them from is the first stage's newest run, which must have
   finished: the one rule of every continuing stage
   ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4), shown
   and chosen on the stage's tab as *Continue from*
   ([`web/task-setup.md`](?doc=web/task-setup.md)), as a displacement sweep's
   later stage takes the relaxation (§ 5.9): `--from` names another of the
   first stage's runs to take them from, and `--cold` takes nothing, the
   stage then computing its own. Its own force-constant deck
   carries its own *Raman for* and *Raman step*, so its `fc` call's record
   step — in its own job, on the taken-over force constants — plans its
   optical points: the equilibrium and $\pm\delta Q$ for every mode, at its
   own optical settings, **its own weights choosing which run and when**
   (item 4; part 0). **Each *Refine Raman* stage is a job of its own**
   (`job-request.md` § 3.3: a *Refine Raman* stage joins no group above it,
   so a first stage and two refinements are grouped 1, 2, 3), so each is launched, read and stopped alone. The person stops
   the job once the modes they care about are done: every finished point is
   kept, the table shows it (item 5), and a launch again takes the finished
   points over (§ 5.11, part 6). A further stage refines at the next tier.
   **Where its planning fails** — its `fc` call's record step, run alone on
   the call taken over by the plan script — the run ends failed, that step's
   words said; a launch again takes the force constants over from that run,
   which planned nothing, and plans again, as it does for a run whose job was
   stopped before its planning ran (`execution/runs-of-points.md` § 1.2).
3. **What a *Refine Raman* stage may change**: what its optical points alone
   read — the *Optical spectrum cutoff* (`optical_energy_max`), the *Optical
   k-point grid* (`optical_mesh`), the *Optical resolution*
   (`optical_broaden`), the *Optical bands* (`optical_bands`) — and its
   force-constant deck's *Raman for* (`raman_modes` and its range) and *Raman
   step* (`raman_step`, `raman_step_zero_point_fraction`). **Not the model**:
   every setting the level of theory is compared by
   (`parse.contract.contract_fields_of` — the basis and its energy shift, the
   functional, the mesh cutoff, the electronic temperature, the SCF's
   k-points): a different one would leave the first stage's modes not its
   own — one stage, one model (§ 5.11, part 1). The relaxation and the force
   constants come with their calls, the first stage's; the pseudopotentials,
   the charge and the spin are the calculation's, one for every stage. **Nor
   the light's direction** (*Light along*, `optical_direction`): a refinement
   refines the same quantity. Prep says, as a note, a level-of-theory setting
   or a light direction that differs from the first stage's; it stops
   nothing. On the first stage itself the switch has nothing to take over,
   and prep says so.
4. **Which calls run, and in what order — a weight per mode, set while the
   run goes** — any stage with optical calls (built 2.115.0; the design,
   part 0, items 2–5). A file the person writes in the stage's folder, on
   the machine the job runs on, `raman-order`: one mode and its weight a
   line:

   ```text
   # mode  weight — 0 off, 1 on, above 1 on and ahead
   12  5
   7   3
   3   0
   ```

   **Every mode's calls are planned; the weights choose which run** — what a
   weight means, the order the pick takes and when the calls end are part
   0.1, items 2–4. `#` begins a
   comment, and a blank line or a comment alone is passed over; a line is a
   mode — a whole number from 1 — and a weight — a finite number from 0; a
   mode listed twice takes its last line; any other line is skipped, and
   the walk's log says which.
5. **The table — the calculation read as one vibration.** A *Refine Raman*
   stage is no displacement sweep's stage (§ 5.9): the calculation's modes,
   frequencies and infrared are its first stage's, and the Results tab's
   spectra viewer ([`web/spectra.md`](?doc=web/spectra.md)), opened on the
   first stage's shown run or a refinement's whose force constants are that
   run's, shows each mode's Raman strength **from the stage with the
   finest cutoff that computed it** — the later stage where two share a
   cutoff — that stage and its cutoff named, every other stage's value kept
   beside it, and each stage's run named with the run it took its force
   constants from. The infrared and Raman cells are shaded by strength
   against the strongest of their column — one hue each, light to dark — the
   verdict's words kept. Beside the Raman column: the cutoff and the laser, a
   molecule's HOMO–LUMO gap (item 6), and for each mode **how far its strength moves
   when its spectra are cut lower** — an estimate of what the cutoff still
   leaves out, read from the run's own spectra at three cuts, shown where
   they say something and else said why, by the science chapter's rule
   (§ 3.1a there). Information, never a refusal.
6. **The HOMO–LUMO gap — what it is, why the table needs it, and where it is
   read.**

   *What it is.* SIESTA solves the molecule's electrons as independent
   one-electron states, the Kohn–Sham states, each with its energy (its
   eigenvalue). In the ground state they are filled from the bottom up to
   the Fermi level: the highest filled one is the HOMO (highest occupied
   molecular orbital), the lowest empty one the LUMO (lowest unoccupied).
   **The HOMO–LUMO gap is the energy between the two** — the smallest
   energy an electron can take up by moving from a filled state to an
   empty one, in this picture. molbuilder reads it from each optical
   call's own `<label>.EIG`, the list of eigenvalues SIESTA writes after
   its SCF: per spin channel, the lowest eigenvalue above that channel's
   Fermi level less the highest below, over the call's k-points
   ([`model/parse.md`](?doc=model/parse.md) § 5g).

   *Why it matters to the Raman.* SIESTA's optical calculation builds the
   absorption spectrum ε₂(ω) — and from it the polarizability α — as a sum
   over pairs of states, one filled and one empty, each pair placed at the
   energy between them and weighing about one over that energy squared
   ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
   § 3.1). **On a molecule no pair lies below the HOMO–LUMO gap**: the sum
   starts there, and the pairs just above it are the ones α is mostly made
   of. The *Optical spectrum cutoff* drops every pair above it; how much
   that leaves out is what the table estimates, by reading each mode's
   strength again with the run's own spectra cut at 0.45, 0.50 and 0.55 of
   its cutoff (item 5). **That estimate only means something where the
   cuts fall in the far tail** — where the pairs a cut drops are the
   distant ones the cutoff itself drops. A cut at or below the gap removes
   the very pairs α is made of, and the strength moves because the cut
   broke it, not because the cutoff left something out. So the cuts are
   shown only where every one lies above the molecule's gap — and above
   twice the laser's photon energy, the other place where the pairs a cut
   drops still weigh most (the laser's pre-resonance, § 3.1a there) — and
   else the table says which of the two the lowest cut is not above.

   *Which gap, and which not.* It is the Kohn–Sham gap, because SIESTA's
   sum runs over Kohn–Sham states, so this is where its pairs begin. It is
   **not the optical gap** — the energy at which light along the run's
   direction first absorbs, which can lie higher because some pairs do
   not couple to that light (the carried CO₂ first absorbs along $z$ at
   8.4 eV, § 3.1a there) — and not the fundamental gap of ionization and
   affinity, which Kohn–Sham states are known to underestimate. **A
   junction has no gap**: its gold's states run through the Fermi level,
   so the number there is just the spacing of the levels at the Fermi
   level, and the rule reads the laser alone (a molecule is a structure
   whose three axes the engine computes as isolated,
   `cell.computes_a_molecule`).

   *Where it is read.* Each optical call's record step reads the call's
   `.EIG` beside its Fermi level and keeps the gap in the optical data
   file, per frame and spin channel (`homo_lumo_gap_ev`,
   [`model/datafiles.md`](?doc=model/datafiles.md) § 9.3); the cuts'
   rule reads the equilibrium frame's, its smallest channel's
   (`spectra.raman.cut_estimate`), for the table on the Results tab and in
   `postprocess.raman_stages`. A script reads it with
   `postprocess.read_optical_data` (each frame's `homo_lumo_gap_ev`), or
   any call's `.EIG` through `postprocess.parse`. A data file written
   before 2.110.0 holds none; there the cuts on a molecule say so.

**What it does not do**: merge the runs' files. Each stage's run keeps its own
result, its own `<label>.optical.nc`; the table is a view of them, and
`<label>.raman-stages.json` that view as it stood when written (part 0.1,
item 7), never read back by a run or the page.

#### 2. For developers — how it is built, owner by owner

| piece | owner | what it is |
|---|---|---|
| *Refine Raman* | `data/catalogue.template.toml` | `raman_refine`: a stage item, bool, off; `group = "staging"` (Task setup's stage table, as `restart`), `engines = ["siesta"]`, `calculations = ["vibration"]`, `active_when = {compute_raman = [true]}`; counted among `engines/stages.md`'s staging items |
| a *Refine Raman* stage's calls | `siesta/vibration_phases`: `PHASES`, `continues_from`; prep | **which phases a later stage takes over is the table's data, as which it runs is** (`PhaseRule.switch`, read by `phases_on`): `PhaseRule.carried` says a phase may be carried and `PhaseRule.carried_when` the switch that carries it — `relax` by every later stage; `fc` by a stage whose `raman_refine` is on — read off a resolved config by one function, `carried_phases(cfg)`, beside `phases_on`, the kind table's `carried` part. The kind table's `continues` rule is asked with each stage's phases and the phases it takes over: the first stage named for a stage that takes `fc` over whether or not that stage relaxed. Prep resolves both once and records them on the stage's job, `Job.carried` beside `Job.phases` and `Job.continues_from` (one record per fact) — `job-set.json`'s `jobs[].carried` (`jobset.model.JOB_KEYS`); a plan written before 2.110.0 holds none, read by key — one run in phases as the relaxation alone, what every later stage took then, said; any other as none, unsaid (`execution/job-contracts.md` § 6.1b, a plan row). Prep prepares its `relax` and `fc` decks as any stage's, its `fc` deck's `vibration` block its own *Raman for*, *Raman step*, stage and temperature |
| what it takes over | the declaration's `carried` (`jobset/points.PointsOf`), asked by `points.carried_of` — through it `continuation.carried_points`, `ready.first_launch_takes` and `submit._points_walk` — and the one copier, `jobset/materialize.take_over` | `carried(calc, stage, point)`: whether *this* stage takes the point over — the vibration's answer its job's `Job.carried` holding the point's phase, transport's none. The first stage's `fc` call, and its `relax` call where it ran one, from the run the one rule names (`job-system.md` § 5.4), copied whole by `take_over`, `taken_from` in the index — never its optical calls. Every caller asks `carried_of` alike |
| planning its optical calls | the shared walk ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 3), `jobset/submit._points_walk`; the plan script, `runwrap.render_step_alone` (one renderer with the finish script's) and the monitor's `point planned`; the kind's after-step, `spectra/siesta_vibration.record_call`, its force constants read once (`_force_constants`) | **when, the shared walk's own rule** ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2; item 2 above), no part declared, decided once at launch (`_plans_again`; `continuation.carried_points` takes the declared points alone), its launch again saying *the force constants taken over, planning this stage's calls again*. The walk runs, before its container's loop step, which needs it, that call's step after the engine alone -- no engine, no SCF -- in the taken-over folder, from the script prep writes beside every call's run script as it writes the finish script (`<base>.plan.sh`, travelling as it does; what it is, its catalogue row's words, which its own header and the Results tab give, `runfiles.row_of`), copied in with this prep's bundles: the monitor's `point planned` runs the kind's `record` on the call as computed, told a clean exit, its failure the call's `step_error`, and ends the run where it failed or planned none; the first pick after it, its `optical/next-point` written, is the walk begun, so a requeued job never plans twice (`started`). **The planning's input is the stage's own `vibration` block** -- *Raman for*, *Raman step*, the stage, the temperature -- handed to the run by launch in its index's facts (`facts.vibration`, the declaration's `run_facts`, read off the stage's prepared force-constant deck by the block's one reader), which the record step reads in place of the taken-over deck's block wherever it reads the force constants -- planning, the optical data, the finish; the force constants, the geometry and the atoms are the call's as computed, its deck kept as it ran. What it applied is recorded in `facts.selection`, as every run's. No planning at launch: the record step is planning's one home |
| prep's count of the run's size | `siesta/vibration_phases.run_size_words` | the calls a *Refine Raman* stage takes over said as taken over, from the stage it continues from, and counted as a launch `--cold` would run them; its optical calls counted |
| the model's and the light's notes | the vibration kind's description checks (the kind table's `description_checks`, `validation/spectra.check_vibration_description`, run by `validation.task.preflight`), through `parse.contract.contract_fields_of` and the k-point settings, compared as a record's are (`validation.sidecar.same_setting`) | a note naming each level-of-theory and k-point setting, and the light's direction, a *Refine Raman* stage states otherwise than the first stage (item 3); on the first stage with the switch on, that it takes nothing over. Notes, never refusals |
| its job | the default grouping's one rule, `jobset/group.why_not_join` (asked through `may_join` by `default_groups`; `job-request.md` § 3.3), and the kind table's `own_job` part, `vibration_phases.own_job_words`, asked of the stage's resolved config | a *Refine Raman* stage joins no group above it, its reason the sentence the stage table shows -- a first stage and two refinements 1, 2, 3; two displacement-sweep stages still 1, 2, 2 |
| no sweep stage | `spectra/displacement_sweep.sweep_stages`, the one place, asked of the calculation (`sweep_stages(calc)`, `why_no_sweep(calc)`, and so the summary's `why_none`, `jobset.summarize.TaskSum`) | the stages that compute their own force constants: the first, and every later stage that takes none over -- a prepared stage as its prep recorded on its job (`Job.carried`), one not prepared by its resolved config, through the kind table's `carried` part (`kind_table.part_of`; none on an engine that names none); `why_no_sweep` and `vibration(calc)` -- the first stage's result -- read it |
| the weights, the pick, what is to come, the count | part 0.2's kind table, each piece on its owner, and the framework's *The kind's pick* ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2) — the one home of each | built 2.115.0: the stage's `raman-order` (`RAMAN_ORDER_FILE`, read by `spectra.selection.read_order`), the run's `optical/next-point` (`NEXT_POINT_FILE`), written by the pick alone |
| each stage's newest result | `spectra/displacement_sweep.stage_results(calc, names)`, the one loop `collect_sweep` and the table read a calculation's stages by | each stage's newest attempt and its result, or the words for why none — through the sweep's own doors: `materialize.newest_on_label`, `ready.readiness`, `continuation.stage_run_state`, `vibration_frames.no_result_words`, the result's reader; the sweep reads its stages by it |
| the table across stages | `spectra/raman_stages.raman_stages(calc, *, laser_nm, broaden_ev=None, activity_share=None)`, floor 6, beside `spectra/displacement_sweep` — a composition of the doors in this table, no reader of its own | each stage's result by `stage_results`; each stage's Raman by the one-result view (`raman.raman_view_of`, its laser, width and share the table's) and its cutoff (below), from its optical data file's bytes read once; a *Refine Raman* stage's run paired with the run its `fc` call was taken from, its index's `taken_from` (`runpoints.taken_from`). **Merged only where the force constants are one call**: per mode the finest cutoff's strength — the later stage where two share one — its stage, run and cutoff named, the others kept beside, a mode with one side done in the view's own words; a stage whose `fc` is not the first stage's shown run's (launched `--cold`, or taken from an older run) is listed by its own run, not merged, and said so. **The merged column judged once**, by the judgement a view judges its own by (`raman.judged_raman`): each mode's share of the column's strongest real mode and its verdict, the table's `cut` and `band`. Then each stage's three cuts (below), shown or said why by § 3.1a's rule, a merged stage's moves given for the modes the merged column marks active. A stage with no result yet, or one that failed, served with the sweep's words (`displacement_sweep.row_words`). Its answer a frozen record with `to_wire()`, as every view's; asked by the export's words and `postprocess`, and for a result on disk by `raman_stages_of(calc, result_path, …)` -- the table where that result's run is one it merges, else none -- the Results tab's load door's and its *Write the table*'s; written as a file by `write_raman_stages` (part 0.2, *the table as a file*) |
| the lower cuts | `spectra/raman.raman_view(…, cut_ev=None)`, through `raman_view_of` and `postprocess.raman_view` | the same view of the run's own spectra **cut at `cut_ev`**: each frame's ε₂ on the stored grid up to it, then the one Kramers–Kronig integral (`eps1_minus_one`) and the one strength — the science chapter's *spectrum cut at each energy* (§ 3.1a there), in the code once; refused by name above the run's own cutoff, where there is nothing to cut. The three cuts are this view at 0.45, 0.50 and 0.55 of the run's cutoff, the largest move taken, shown only where all three lie above the molecule's gap and twice the laser's photon energy, else said why — the rule's one home a function beside the view (`raman.cut_estimate`), asked by the table |
| the run's cutoff | `parse/fdf.parse_fdf_params` (`FdfParams.optical_energy_max_ry`, beside `optical_broaden_ry`); `spectra/raman.run_cutoff_ev`, beside `run_broaden_ev` — one reading of the data file's `/settings` for both | the cutoff the run computed to, from the optical deck the data file keeps (`Optical.Energy.Maximum`), as its width is read — never the description's value since |
| a molecule's gap | **a reader of the parse framework** ([`model/parse.md`](?doc=model/parse.md) § 4a: one reader per file): `parse/engines/siesta_eig_reader` — numpy and the standard library, travelling in `mb_vibration.pyz` as `siesta_epsimg_reader` does — its `FileParser` registered (`parse.registry`), and `runfiles.ENGINE_FILES`' `.EIG` row naming it as its `door`; each optical call's record step; `spectra/optical_data`, a variable of its frames — a key added, so no version moves (`execution/job-contracts.md` § 6.1b) | SIESTA's `<label>.EIG` read once: the Fermi level and every eigenvalue by k-point and spin; **the Kohn–Sham HOMO–LUMO gap per spin channel — the lowest eigenvalue above the call's Fermi level less the highest below, over its k-points** (a molecule's, at Γ): where the optical sum's pairs begin, since SIESTA sums independent Kohn–Sham states — never the optical onset, which can lie higher (the carried CO₂ first absorbs along $z$ at 8.4 eV); on a metal the level spacing at the Fermi level, which the cuts' rule never reads. Each optical call's record step reads it beside the Fermi level, and the data file keeps it per frame and spin (`homo_lumo_gap_ev`, beside `fermi_level_ev`, the same shape); `read_optical_data` gives it. A data file written before 2.110.0 holds none: read by key, the variable said missing (`spectra.optical_data.FAMILY`'s `added`, `execution/job-contracts.md` § 6.1b), its gaps *not recorded*, and the cuts' rule then says why. A molecule is a structure whose three axes are isolated (`cell.computes_a_molecule`). sisl reads `.EIG` too, but a job's bundle carries numpy alone |
| what a script reads | `molbuilder.postprocess` — thin doors over the ones above, as `raman_view` is over `raman_view_of` ([`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md), its table of calls) | `raman_stages(calculation, laser_nm=, broaden_ev=, activity_share=)`, the table, the calculation named by any folder or file in it (`calculation.at`, as `export`); `raman_view(path, …, cut_ev=)`, a run's Raman with its spectra cut lower; `read_optical_data(path)`, each frame's gap beside its Fermi level; `read_raman_order(stage)`, the stage's weights as the walk reads them and the lines it skipped (`siesta.vibration_phases.stage_weights`) -- the stage a folder or file lies in (`calcdirs.where`), the calculation's own folder refused; `raman_queue(stage)`, what is to come -- each optical call's state, turn, weight and where it comes from, composed from the file as it is now; `next_optical_call(run)`, the call the pick named last -- while the run goes, the call running -- from the run's index (`facts.next`) -- the run named by its folder, or a folder or file in it; a path not there refused by each |
| the page and the export | the Spectra page's load door (`web/blueprints/spectra.py`, where it composes `payload["raman"]`), `spectra/raman_stages.raman_stages_of` and `refining`; `spectra/export` | the load door, opened on a run the table merges -- the first stage's shown run, or a refinement's whose force constants are that run's -- where that run's own view is answered, serves the table beside it at the laser asked (`payload["raman_stages"]`; one that cannot be composed, `raman_stages_said`), each mode's marks, the lane's band and the Methods paragraph's cut the table's -- the column shown chosen once, the Methods sentence told it (`methods.with_raman_view(…, judged=)`), naming each merged stage's step and width where they differ (a refinement may set its own, item 3); the export writes each stage's run as it writes any run -- **no new file family** -- and says the table is `postprocess.raman_stages` over the calculation, or `<label>.raman-stages.json` where it is written (part 0.1, item 7) |
| the shading, the columns | `web/static/lib/spectra/core.js` (`_ramanColumn`, the column shown chosen once -- the table where it is served, else the run's view -- read by `_ramanModeOf`, the one accessor, the ‡ note, the run summary and the lane; `_ramanStageOf`; `_shade`; the run summary's Raman line and the ‡ note stating the table's cut where it is served), `templates/_spectra_inspector.html`, `lib/inspectors/spectra.css`; the two channels' hues, `lib/tokens.css` (`--channel-raman`, `--channel-ir`; the chart holds the same two in its own stylesheet) | two columns where the table is served, *Raman from* (the stage and its cutoff, the others on hover) and *Cut lower* (the move, or why the cuts say nothing, on hover); a note under the table, the stages in words -- each stage's run, cutoff, step and width, the ‡ note naming the step and the width once where the stages share each, else pointing there ([`web/spectra.md`](?doc=web/spectra.md) § 3.3's table); every view's Raman and infrared cells shaded by each mode's served share of the strongest of its column, one hue each, never past 40 %; the CSV carries the stage, its cutoff and the move. The page draws the server's words and numbers; it computes nothing ([`web/spectra.md`](?doc=web/spectra.md) § 3.3) |

**Tests.** **Part 0 (2.115.0)**, each failing on 2.114.2 at its check --
the new doors' at their import -- unless said a guard. The kind's pick
(`tests/test_raman_order.py`): the weights file read, a mode from 1 and a
weight from 0, a comment and a blank line nothing, a line for mode 0, a
negative weight, one not a number or short of its weight said and skipped
(a guard for the comment, the blank line and the number);
what is to come by the weights and *Raman for* -- 0 off, the largest first,
+δQ before −δQ, a mode begun running its other side next, a call ended out
-- each call's weight, where it comes from and its place in words; the
pick stamping the call it names, the count naming the next with its
weight, and a pick that finds nothing ending the calls never picked *left
out*, the run finished; a pick that fails leaving them *not run*, the run
failed; the pick's step on the job writing `next-point` -- read by a
script from the run's folder (`postprocess.next_optical_call`) -- the
weights read by the stage a path lies in (`postprocess.read_raman_order`),
a path not there refused, and what is to come by `postprocess.raman_queue`;
a launch again writing no pick, its reopened call holding none of the
programs, and with no mode on the run's end alone; `jobset status` saying
each call's weight and place, a call left out with its reason, and the
count's next; the pace counting only the calls with a turn; `point pick`
on the job recording a pick that fails; the run's end at the loop's end
doing nothing where the last call's end ran it. The walk's loop running
the point its pick names until it names none, a pick that fails ending it,
the finish script then run once (`tests/test_walk_script.py`, the last); a planned point's folder holding
its run script and coordinates and none of the programs, the pick script's
name (`tests/test_runfile_names.py`); the deck's scripts reading the
programs from `_mb_programs`, the pick script written at prep
(`tests/test_siesta_vibration_deck.py`); a kind's row naming a pick with no
finish refused (`tests/test_kind_table.py`); *no call planned* once the
planning is recorded (`tests/test_a_count_says_what_was_taken_over.py`, the
last); the Methods sentence naming the modes left out, and a run with none
on and why (`tests/spectra/test_methods.py`); a mode with one side left
out not computed (`tests/test_vibration_mechanics.py`). On the real CO₂
(`tests/test_siesta_vibration_e2e.py`): every mode's calls planned, the
bends left out by *Raman for*, the run finished and its count saying so, a
launch again refused in the kind's words, the Methods sentence, the page's
cells *left out*, a left-out call's folder read alone with its reason,
the ladder's rows of the calls left out with it, the export's steps file
saying it and no note naming it;
with `raman-order` putting mode 4 ahead and mode 1 on, the calls in that
order, mode 2 never run, and the result read back as the run by *Raman
for* alone (`test_the_optical_calls_run_in_the_weights_order_and_read_back_the_same`);
a mode raised after the run finished making its next step a launch again;
a refinement not launched, what it will run by its weights and its own
*Raman for* over the first stage's modes, and the calculation's ladder
opening (`tests/test_refine_raman_e2e.py`); the page's
sentence for a run with no mode on
(`tests/test_spectra_no_spectrum_sentence_e2e.py`). Points finished in any
order read back by mode and side, a guard
(`tests/spectra/test_raman.py::test_points_finished_in_any_order_read_back_by_mode_and_side`).
**Part 0, the pages (2.115.1):** a mode's state and place from its two
calls (`tests/test_raman_order.py::test_a_modes_state_and_place_come_from_its_two_calls`);
*Write weights*' route creating the stage's file on its first write,
rewriting it after, a hand-written line for a mode sent blank gone, and
answering the column read back
(`…::test_write_weights_writes_the_file_the_run_reads_and_answers_it_read_back`);
a refinement launched and not yet planned listing what it will run in
`jobset status` and `postprocess.raman_queue` where it took the first
stage's force constants over, and nothing where launched cold, its
run's own rows apart, and the first stage's finished
result following while the refinement runs, and a stage that lists no
mode yet saying why with no cell to type in
(`tests/test_refine_raman.py`); the weights typed and written dropped on a
file switch (`tests/test_spectra_transition_js.py`). On the real CO₂: the
refinement's column set by clicks -- typed, cancelled, written as shown,
drawn as read back, sorted -- and the ‡ note naming the one step and each
stage's width (`tests/test_refine_raman_e2e.py`); an older run's result
showing its stage's newest run (`tests/test_siesta_vibration_e2e.py`); a
run with every call left out served its column
(`tests/test_spectra_no_spectrum_sentence_e2e.py`); a weight being typed
keeping the keys and its cursor when the table is drawn again
(`tests/test_refine_raman_e2e.py`), the one list keeping them on a
control inside a row by its id (`tests/test_one_stop_list_js.py`).
**Part 0.1, item 7, the table as a file (2.115.2):** a script's write read
back through `postprocess.parse` and written again at another laser, the
same file now that table
(`tests/test_refine_raman.py::test_a_script_writes_the_table_and_reads_it_back`;
on 2.115.1 the door is not there, and a writer that keeps a file already
there fails it at its second write); on the real CO₂, *Write the table* by
clicks at the laser, width and share applied, the file the load's table at
the same ask (`tests/test_refine_raman_e2e.py::test_write_the_table_writes_the_table_as_shown`),
and `status`'s next step naming `summarize task` in a line that runs as
printed, the laser asked for after its `#`, that line writing no table and
with `--laser-nm` the file
(`…::test_summarize_writes_the_table_at_the_laser_the_next_step_asks_for`);
a one-stage vibration's `summarize` refused naming both ways
(`tests/test_siesta_vibration_e2e.py`).
**Built with the rest (2.110.0)**, new doors, so each fails on 2.109.2 at
its call or its stage's Save: on a real CO₂ vibration
(`tests/test_refine_raman_e2e.py`) a *Refine Raman* stage added through
Save, prepared and launched, takes the first stage's `relax` and `fc` calls
over -- each entry's `taken_from` that run's -- runs neither, and plans
every mode's optical calls at its own cutoff, its own *Raman for* choosing
those that run, each computed frame's HOMO–LUMO gap recorded, its launch
saying the force constants planned again; the calculation read across its
stages, the higher stretch from the refinement at 25 eV with the first
stage's 20 eV beside it, the lower from the first stage alone, each stage
cut lower at 0.45, 0.50 and 0.55 of its cutoff above the molecule's gap,
each mode it computed that the merged column marks Raman-active given its
move, and no other; a script's export of the calculation saying where the
table is; the Spectra page's load door serving that table for the first
stage's result and for the refinement's, the merged column judged once --
each share of the column's strongest -- each mode's mark the table's and
the Methods paragraph stating its cut. On the road
(`tests/test_refine_raman.py`): prep recording the phases taken over and
saying them, the force constants' SCFs counted as `--cold` would run them,
the plan script beside the call; a launch again of a refinement's run that
took the force constants over and planned nothing planning again, never its
finish alone; a stage with Raman off taking the relaxation alone; two
refinements grouped 1, 2, 3 where two sweep stages share one job, and a
sweep's stage after a refinement not joining it; the description's notes
on another model, other k-points or another light, none for a refinement
changing only its cutoff, and the switch on a first stage said; no sweep
stage; the carried CO₂ with a refinement not prepared, the load door
serving the table with that stage in the sweep's words and the Methods
paragraph stating its cut (a guard there: with one stage shown, the
table's cut and the run's are one -- the end-to-end pins it), a script
reading the same table by the result file, and its export saying where the
table is. The plan script runnable, read by bash without an error, handing
on the notification policy (`tests/test_siesta_vibration_deck.py`); a
taken-over planner whose planning failed counted failed
(`tests/test_a_count_says_what_was_taken_over.py`); the spectra cut lower
the run's own truncated by hand, a cut above the cutoff refused, the three
cuts' answers on the carried CO₂ -- an equilibrium whose call failed said
so -- and a stage's moves given by the merged column's verdicts
(`tests/spectra/test_raman.py`, the last four); a
plan written before 2.110.0 run in phases read as the relaxation alone, one
of no run in phases as none, unsaid (a guard), and an optical data file
written before the gap, said missing, each frame's gap not recorded
(`tests/test_reading_by_key.py`); each frame's gap against sisl's reading
of the call's own `.EIG` (`tests/test_siesta_vibration_e2e.py`'s optical
record), and read back as written, a frame with none `None`
(`tests/spectra/test_raman.py::test_each_frames_homo_lumo_gap_is_read_back_as_written`);
the Methods paragraph naming each stage's step and width where they differ
(`tests/spectra/test_methods.py`). **Untested,
said**: a refinement launched `--from` another run or `--cold`; one stopped
part-way, its finished points in the table; a refinement queued read
*queued*; a requeued job not planning twice; a first stage stated relaxed
under a refinement; a junction's gap (no optical run on one in the suite);
an `.EIG` of two spin channels or several k-points (reading engine output
is the end-to-end's, and the suite runs none); the two columns, the notes
and the run summary's cut drawn in a browser (the page's load checked, the
door's answer tested); a stage listed apart in the table.

## 6. The result file — `<label>.spectra.json`

One file, every engine, **written by the job itself** — by the PySCF deck,
and on SIESTA at the run's root by its own Python, the force-constant call's
record step and then the finish step (§ 5.5, § 5.11, part 3); read by
`sidecars.spectra.parse_spectra_json` → `SpectraResults.from_dict`
(`spectra/results.py`) — or, from either of its two files, by
`sidecars.spectra.read_vibration_result` — and registered in
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1.

**What the page is served.** The page opens a result through the **load**
(`POST /api/spectra/load`), which answers the file's own fields — each
mode's marks and class served as the page shows them, a view's where one is
shown ([`web/spectra.md`](?doc=web/spectra.md) § 2) — and adds what only the
server computes — each a view, never written into the file:

- the activity classes at the share the page asks, each number in words
  beside its mark (§ 6.6);
- each mode's element shares, its thermal spread at the tab's temperature
  and the frame-set readout for the state the dialog asks (§ 6.6);
- each probed mode's probe (§ 6.11, part 4);
- each mode's swing — how far the atom that moves most goes per unit of
  amplitude, and that atom's nearest neighbour
  ([`web/spectra.md`](?doc=web/spectra.md) § 4.2) — and, in the frame-set
  readout, the bond check's lines; never a bond's numbers, which are a
  script's (`v.bonds`, `m.bond_stretches`; § 5.10 ①, § 6.11, part 1);
- the Methods paragraph's added sentences (§ 4.10);
- the infrared and Raman views a person asks (§ 5.10 ②; § 5.11, part 10).

A view the result cannot give is served as its refusal, in words, and the
rest of the result loads as usual. Each field on the wire is
[`web/web-api.md`](?doc=web/web-api.md)'s load row.

### 6.1 The schema version — every version from the floor, read by key

The result states its version (`schema_version`; this molbuilder writes 19,
`spectra.results.SCHEMA_VERSION`) and the molbuilder that wrote it
(`molbuilder_version`). The reader reads **every version from the floor key
by key** (`spectra.results.FAMILY`, through `persist.by_key`;
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b): the
version is a note said beside what was read, and a key whose meaning changed
is read as its row in § 6.1b's table says — a result before 18 that holds
modes has its activity verdicts worked out again by today's rule (before 15,
every value a mode's row derives, and its modes' thermal block) and its
Raman step read as the force-constant step, one before 19 its degenerate
sets worked out from its modes and structure, a PySCF mode's probe before 16
is said and not read; the force constants (17) and a mode's polarizability
change (19), where an older result states none, are said missing. A result a later molbuilder wrote is read for the
keys this molbuilder knows, the rest said, not read.

Its floor is its own version 9 (molbuilder 2.14.0, 2026-10-18), when it
took its present layout: the structure stated whole, the atoms' elements and
positions no longer the equilibrium's. Since, each change is a key added or
a row: a result before version 10 states no atom index map, read as listed
by user index as 2.32.0's reader made it; its charges (11), a mode's dipole
change (12) and its optical calls (13), said missing where it states none;
before version 14 an optical call's `failed` said any call that ended
without its spectrum — failed, not done or not run — read as written, said.

| written as | read |
|---|---|
| version 9 and later | key by key, its version said where it is not 19 |
| before version 9, the floor | not read: *run the vibration again* |

Each data file a vibration writes beside its result — `.spectra.nc`,
`.optical.nc` — and the exported Raman view, `.raman.nc`, is read the same
way, by its own declaration and floor
([`model/datafiles.md`](?doc=model/datafiles.md) § 9.0.7).

### 6.2 The keys, and who writes each

| key | written by | meaning |
|---|---|---|
| `schema_version` · `engine` · `engine_version` · `molbuilder_version` · `timestamp` | both | provenance; `engine` is `pyscf` or `siesta`; `timestamp` by the clock every record of a run is stamped with (`runrecord.stamp`: UTC, to the second, `Z`) on both engines — the SIESTA finish's and the PySCF script's, which imports it from `mb_pyscf.pyz` — so it compares with its run's |
| `structure` | both (§ 6.10, part 1) | the equilibrium structure whole, `Structure.to_dict(view=False)`: the geometry the Hessian is taken at, in the user order, its box, its labels — the held atoms as its two held labels, `frozen_atoms` and `frozen_for_spectrum` — its identity columns and `info` |
| `n_atoms_total` · `free_atom_idxs` · `frozen_atom_idxs` | both | 0-based, in the **user** order (SIESTA's mapped back through the deck's order record); the two lists partition `range(n_atoms_total)` and the reader refuses otherwise. `frozen_atom_idxs` is written only in a file that has no geometry yet, a PySCF result's first writes; once the structure is stated, the held list is its two held labels together (`Structure.held_atoms(for_spectrum=True)`; § 6.10, part 2) |
| `atom_index_map` | both | which index the result's atoms are listed by — `user_index` — and each atom's user and engine index (`model/overview.md` § 2.2b); the SIESTA finish from its deck's order record, the PySCF deck the identity |
| `equilibrium.{scf_energy_eh, mo_energies_eh, homo_idx}` | PySCF | the reference SCF and its orbital ladder — the **energy subgroup** of the equilibrium block, which travels whole or not at all: **`null` in all three on SIESTA** (a periodic engine has a Fermi level, not a HOMO), and `null` in one slot only is a broken file. The masses below are separate, stated with the geometry |
| `equilibrium.masses_amu` | both, wherever the geometry is | every atom's mass in amu, in the user order — the masses the analysis weighted by, as the deck states them (I3): one positive finite number per atom, refused otherwise (§ 6.7). What a vibration's frame set's `mass_amu` channel is copied from ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5) |
| `equilibrium.polarizability_ang3` | PySCF, with Raman | **the static polarizability at the run's geometry**: the 3×3 tensor $\alpha_{ij}$, the dipole induced along $i$ by a unit static field along $j$, in Å³ (§ 6.4) — the one number the outside check of § 4.6 compares against. The key is absent with Raman off, before the sweep ends, and on SIESTA; one that is not a finite 3×3 is refused (§ 6.7) |
| `modes[]` | both | ascending frequency; every entry a vibration (§ 6.3) |
| `degenerate_sets` | both | **derived** (§ 4.5, § 6.6): the modes of one frequency, read from the structure's symmetry — a list, one entry per set, `{modes, frequency_cm1, spread_cm1}`: its modes' numbers ascending, their mean frequency and highest less lowest, in cm⁻¹; the sets in the order of their first mode; `[]` where the structure has none, and before the modes exist |
| `removed_motions.{count, patterns}` | both | what the harmonic analysis removed before diagonalising: the count and the orthonormal Cartesian patterns over the free atoms; `len(modes) = 3·n_free − count` by construction |
| `hessian_scope` · `n_atoms_in_hessian` · `hessian_density_fit` | both | `free` (second derivatives for the free atoms only, atoms being held) or `all` (nothing held) — the one decider's word, which both routes write and the reader checks against the held set (`results.hessian_scope_of`); how many; whether the Hessian itself was density-fitted (`false` on the reduced route, `null` on SIESTA) |
| `hessian_eh_per_bohr2` | both | **the force constants**: the free–free block of the Hessian the route handed the one harmonic path (§ 4.5), $H_{a\alpha,b\beta} = \partial^2E/\partial R_{a\alpha}\,\partial R_{b\beta}$, in Eh/bohr²: <br/>• a list of shape `(n_free, 3, n_free, 3)` — free atom $a$, its axis $\alpha$ (x, y, z), free atom $b$, its axis $\beta$ — both atom axes in the order of `free_atom_idxs`, the user order (SIESTA's put back through its deck's order record, § 5.2); <br/>• SIESTA's the two-sided central differences symmetrised (§ 5.5); PySCF's the analytic block as PySCF returned it (§ 4.4); <br/>• written with the modes — PySCF's Phase 2, SIESTA's force-constant record step and finish — and `null` before them (§ 6.5); <br/>• the modes are checked against it on read (§ 6.6); `with_masses` diagonalises it at other masses (§ 6.11, part 6) |
| `ir_route` · `ir_fd_step_ang` · `raman_route` · `raman_fd_step_ang` | both | which route produced each strength and the step of a difference (§ 4.6) — on SIESTA `ir_route` `charges` (the infrared derived from the stored charges, § 5.10 ②) and `raman_route` `optical` (§ 5.11, part 10), its `raman_fd_step_ang` $\delta$ under the force-constant displacement and `null` under the zero-point fraction, where no one step serves every mode (`optical.step`); `none` when not computed |
| `phase_relaxation` · `phase_frequencies` · `phase_raman` · `phase_ir` · `phase_es` | both | `empty` · `running` · `complete` · `not requested` (§ 4.9); the SIESTA writer writes `complete` for the frequencies, `not requested` for the probe, and for Raman `running` once its optical calls are planned and `complete` at the finish — `not requested` with *Compute Raman* off, `complete` with no call where the range kept no mode (§ 5.11, part 8); for the relaxation `complete` when the run's `relax` call ran (its record's `n_steps` in `relaxation.n_steps`, `enabled` true) or `not requested` when the box was ticked |
| `relaxation` — the relaxation before the measurement, and the force judged at the measured geometry | both | <br/>• `enabled` — a relaxation ran: PySCF's in its script, or SIESTA's `relax` call, its own or one taken over from a sweep's first stage (§ 5.9); false when *Structure is already relaxed* was ticked; <br/>• `already_relaxed` — the person's statement, as made; <br/>• `n_steps` — the relaxation's steps (on SIESTA, from its `relax` call's record); <br/>• `record` — on SIESTA, the `relax` call's relaxation record whole, from the run's index (§ 5.11, part 3), `null` when no call relaxed; always `null` on PySCF, whose relaxation the other keys state; <br/>• `max_force_eh_bohr` — the largest force component over the free atoms, the one judged; `max_force_all_atoms_eh_bohr` — the same over every atom; both Eh/Bohr (§ 4.3, § 5.5); <br/>• `converged` — the judged force within this calculation's criterion, one meaning on every route (§ 4.2, § 4.3, § 5.5) — the two forces and the verdict by the one rule both routes ask (`results.judged_force`, R5); <br/>• `warning` — the route's words on the geometry the modes were taken at. On SIESTA always a sentence: that the force-constant run relaxes nothing and takes its reference geometry as the stationary point, then the force read back within the criterion — or, above it, the warning that the geometry is not a stationary point, with its remedy (§ 5.5), in the words both routes' warnings share (`results.not_stationary_words`: *the geometry the frequencies are taken at is not a stationary point at this level of theory: the largest force on the free atoms is … against …. The frequencies are the curvature at this point, not at the minimum, and will be off.*). On PySCF `null`, or a warning where the relaxation missed geomeTRIC's criteria (§ 4.2) or a structure stated relaxed has a force above the criterion (§ 4.3). The viewer's relaxation row shows it where no relaxation ran, and where one ran only when `converged` is not true |
| `modes_thermal` | both | **derived** (§ 6.6): `{temperature_k, thermal_spread_amu12_ang, mean_quanta}` — the modes' temperatures, the file's own list (§ 6.6), and each mode's spread and mean quanta at each; an imaginary mode's row `null`; the block `null` before the modes exist, stated so from the run's first write (§ 6.5) |
| `thermo` | both | `regime`, the headline temperature — and pressure for `rrho`, `null` for `vibrational-only` — with `zpe_eh`, `h_eh`, `s_eh_k`, `g_eh`, `n_modes`, `n_imag_excluded`, `n_rigid_removed`, `note`, and `grid` (§ 4.7) |
| `selected_mode_idxs_1based` | PySCF | the modes that got the electronic-structure probe |
| `config` | both | how it was computed. PySCF: what the description held, as a dict. SIESTA: the engine, the kind (`calculation`), the stage, and `deck` — the force-constant call's deck, of a call continued over runs its first run's, whose range is the call's (§ 5.11, part 6): its `name` and the file's `sha256`; its `keywords` and `blocks`, every keyword and block it states, as written — the functional, the basis, the mesh, the k-points, the species — **all except the geometry** (the coordinates and the lattice, which the result states as its structure); and its `pseudopotentials`, each species' `<label>.psml` SIESTA opened beside the deck, by name and sha256 |
| `methods_text` · `bibliography_keys` | both | the composed paragraph and the keys it cites (§ 4.10) — at load, a view shown adds its sentence (§ 5.10 ②, § 5.11, part 10), the Raman's with its citation among the keys |
| `engine_metadata` | both | engine-specific facts; SIESTA: `fc_file`, `fc_displacement_ang`, `fc_range_engine_1based`, `fc_asymmetry_max_ev_ang2`, `reference_force_criterion_ev_ang` (§ 5.5). `fc_range_engine_1based` is `FC.First … FC.Last` in SIESTA's numbering — the deck's held-first order, 1-based — named as the engine's here and in `fc-sweep.json`'s stage rows: an engine fact, not an atom's identity ([`model/overview.md`](?doc=model/overview.md) § 2.2a). Of a force-constant call continued over runs (§ 5.11, part 6), `fc_range_engine_1based` is the call's whole range — its free atoms — and `fc_file` its last run's `.FC` |
| `optical` | SIESTA | the optical calls' citation (§ 5.11, part 8); `null` where no optical call was planned, and on PySCF: <br/>• `data_file` · `data_sha256` — the calls' data file at the run's root, and its bytes' sha256; <br/>• `direction` — the light's three components (`Optical.Vector`); <br/>• `displacement_ang` — $\delta$, the force-constant run's step; <br/>• `step` — the Raman step, `{rule, zero_point_fraction}`: `force_constant_step` with `null`, or `zero_point_fraction` with $f$ — the rule each mode's $\delta Q$ was taken by (§ 5.11, part 9); <br/>• `selection` — `{asked, applied}`; <br/>• `reference` — frame 0's state; <br/>• `modes[]` — `{mode, frequency_cm1, dq_amu12_ang, plus, minus}`, each side's state one of the six of `OPTICAL_STATES` — `finished`; `not done`, it ran to its end but does not count (its SCF not converged, or a file it must leave missing); `failed`; `not run`, the run stopped before reaching it; `left out`, its mode was off and the run ended without picking it (§ 5.12, part 0); `pending`, no result yet. <br/>A key not one of these is said and not read (§ 6.7); one missing, or a state not one of the six, is refused |
| `partial_charges` | SIESTA | `{displacement_ang, steps, charges_e}` — the force-constant run's steps in SIESTA's order (§ 5.4): `steps[i]` is `{atom, axis, side}`, the displaced atom by user index, `x`/`y`/`z`, −1 or +1, step 0 the reference `{null, null, 0}`; `charges_e.hirshfeld[i]` and `charges_e.voronoi[i]` every atom's charge at step `i`, in e, positive where electrons left the atom, in the user order (§ 5.10 ②). `null` when the deck asked for none (*Compute IR* off), and on PySCF; a deck that asked and an output that printed none is the record step's error, the force-constant call then not done |
| `runtime_info` | PySCF | CPU, threads, GPU — the run's set-up as it started (`runtime_info.runtime_facts`), never the machine's name: which machine a run ran on is the run's own records' — its session log, the run panel's *Host* ([`web/results.md`](?doc=web/results.md), *Computation*)  — not its result's, which is shared and kept |

### 6.3 A mode

| key | meaning |
|---|---|
| `index_1based` · `frequency_cm1` · `has_imag` | a negative wavenumber **is** an imaginary mode (a saddle, not a minimum), reported, never dropped; the frequency checked on read against the force constants at the result's masses (§ 6.6). `has_imag` says so — **derived**, the frequency's sign by the one rule (`vibration.is_imaginary`: negative, never zero), written by both engines and checked on read, and the one rule every derived value of the mode reads it by (§ 6.6) |
| `eigenvector_canonical` | `(n_free, 3)` Cartesian, $\sum m_k\lvert L_k\rvert^2 = 1$ in amu — the science form: intensities, the physical amplitudes and the element shares pair with **this** one. Checked on read against the force constants, up to its sign and, within a degenerate set, a turn among the set (§ 6.6) |
| `eigenvector_display` | the same, rescaled so its **largest absolute Cartesian component** is 1 (not the largest per-atom length: an atom moving off-axis swings up to $\sqrt{3}$ of it) — the animation's exaggerated form only |
| `ir_intensity_km_mol` · `raman_activity_a4_amu` | `null` when the channel was not computed (not requested, or the engine has none); **`0.0` is a measured absence**, a symmetry-forbidden band's residue |
| `dipole_derivative_d_per_ang_amu12` | each mode's dipole change $d\mu/dQ$, three components x, y, z in D/(Å·amu½) (PySCF where infrared was computed; `null` otherwise): the vector `ir_intensity_km_mol` is the orientation average of, and every light direction's strength is computed from (§ 4.6) |
| `polarizability_derivative_ang2_per_amu12` | each mode's polarizability change $d\alpha/dQ$, the 3×3 tensor $(d\alpha/dQ)_{ij}$ in Å³ per amu½·Å, so Å²/amu½ (PySCF where Raman was computed; `null` otherwise): the tensor `raman_activity_a4_amu` is Placzek's invariant of (§ 4.6), and every polarized Raman number — a light along one direction, scattered along another, a combination of a degenerate set's members (§ 6.11, part 6) — is computed from |
| `electronic_structure` | the probe of § 4.8, the node record of § 6.11, part 4: the state its nodes are of, the nodes and their weights, the orbital window's energies and the SCF energy at each node, each orbital's match across the geometries, `homo_index_in_window`, the levels' average over the state and its shift, the marks, and the SCF's two tolerances; `null` when the mode was not selected |
| `ir_active` · `raman_active` · `activity_class` | **derived**, **written by both engines** through one function and checked on read, at the default share; served at the share a person asks (§ 6.6) |
| `motion_share` · `largest_zero_point_move_ang` · `reduced_mass_amu` · `force_constant_mdyn_per_ang` | **derived**, **written by both engines** through one function and checked on read (§ 6.6, § 6.11, part 3): each free atom's share of the mode's motion, $m_A\lvert\mathbf L_A\rvert^2/\sum_B m_B\lvert\mathbf L_B\rvert^2$ — the canonical form's sum being 1 — one per free atom in the free list's order; the largest single-atom move at $Q_{\mathrm{zp}}$, Å (`null` for an imaginary mode); the reduced mass $1/\sum_A\lvert\mathbf L_A\rvert^2$, amu, and the force constant $\mu\lvert\omega\rvert^2$, mdyn/Å, by Gaussian's convention [Ochterski1999] — both `null` for a mode with no motion, every row zero, which has neither |
| `zero_point_amplitude_amu12_ang` · `zero_point_displacement_ang` | **derived**, **written by both engines** through one function and checked on read (§ 6.6): the zero-point amplitude of the mode, $Q_{\mathrm{zp}} = \sqrt{\hbar/2\omega}$ in amu½·Å — $\sqrt{\texttt{ZERO\_POINT\_Q2\_AMU\_ANG2\_CM1}/\tilde\nu}$, the constant 16.858 amu·Å²·cm⁻¹ derived in `constants.py` from the two constants the wavenumber conversion uses plus the Bohr radius — and the Cartesian displacement of every free atom at that amplitude, $Q_{\mathrm{zp}}\cdot L_{\mathrm{canonical}}$ in Å: the **mass-calibrated displacement** a vibration-coupled transport step moves the structure along (the thermal amplitude is this times $\sqrt{\coth(\hbar\omega/2k_BT)}$, [`web/spectra.md`](?doc=web/spectra.md) § 4.1). `null` for an imaginary mode, which has no amplitude |

**The two normalisations must never be crossed** — the exaggerated amplitude
(Å) pairs with the display form, the physical amplitudes (amu½·Å) with the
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
| `modes[].frequency_cm1` | the eigenvalues of § 4.5 | **derived** — by § 4.5's conversion (`normal_modes.frequencies_cm1`); imaginary → negative wavenumber, never dropped | cm⁻¹ |
| `modes[].eigenvector_canonical` | the eigenvectors of § 4.5 | the canonical normalisation, from the one path on both engines — for $\sum m\lvert L\rvert^2 = 1$ in amu, its unit is amu⁻½ | amu⁻½ |
| `modes[].eigenvector_display` | — | **derived** — per-mode rescale to its largest absolute Cartesian component 1 | dimensionless |
| `modes[].ir_intensity_km_mol` | $d\mu/dR$ (analytic response, or dipoles at displaced geometries) | **derived** — $d\mu/dQ = \sum (d\mu/dR)\cdot L_{\mathrm{canonical}}$ (`vibration.projected_on_mode(DMU_DR, L_canonical)`, § 6.11, part 2), then its average over orientations (§ 4.6) | km/mol |
| `modes[].dipole_derivative_d_per_ang_amu12` | the same $d\mu/dR$ | **derived** — $d\mu/dQ = \sum (d\mu/dR)\cdot L_{\mathrm{canonical}}$, the vector itself, before it is squared (§ 4.6) | D/(Å·amu½) |
| `modes[].polarizability_derivative_ang2_per_amu12` | the same polarizabilities at displaced geometries | **derived** — $d\alpha/dQ = \sum (d\alpha/dR)\cdot L_{\mathrm{canonical}}$, the tensor itself, before Placzek's invariants are taken of it (§ 4.6) | Å³/(Å·amu½) |
| `degenerate_sets` | the modes and the structure | **derived** — the structure's operations, each atom on an atom of its species and mass, and the modes they mix (§ 4.5); each set's mean frequency and spread from its modes' | 1 · cm⁻¹ |
| `modes[].raman_activity_a4_amu` | polarizabilities at displaced geometries, in Bohr³ | **derived** — central differences over the free Cartesian coordinates, $d\alpha/dR$; projected onto the mode, $d\alpha/dQ = \sum (d\alpha/dR)\cdot L_{\mathrm{canonical}}$ (`vibration.projected_on_mode`, § 6.11, part 2); the tensor made Å³ per amu½·Å by $(\mathrm{Bohr}/\text{Å})^3$, then Placzek's $45a'^2 + 7\gamma'^2$ of it (§ 4.6) | Å⁴/amu |
| `modes[].zero_point_amplitude_amu12_ang` · `zero_point_displacement_ang` | the mode's frequency and canonical vector | **derived** by the one function both writers call (§ 6.6), each by `vibration`'s own — `zero_point_amplitude_amu12_ang`, `zero_point_displacement_ang`: $\sqrt{16.858/\tilde\nu}$, times $L_{\mathrm{canonical}}$ per free atom (§ 6.3) | amu½·Å · Å |
| `modes[].motion_share` · `largest_zero_point_move_ang` · `reduced_mass_amu` · `force_constant_mdyn_per_ang` | the mode's frequency and canonical vector, and the masses of § 6.2 | **derived** by the same function (§ 6.6), each by `vibration`'s own — `motion_shares_of`, `largest_zero_point_move_ang`, `reduced_mass_amu`, `force_constant_mdyn_per_ang` (§ 6.3, § 6.11, part 3) | 1 · Å · amu · mdyn/Å |
| `modes_thermal` | the modes' frequencies | **derived** by the same function (§ 6.6) — `vibration.thermal_row` at each of the modes' temperatures, the file's own (§ 6.6) | K · amu½·Å · 1 |
| `relaxation.max_force_eh_bohr` (SIESTA) | the first `siesta: Atomic forces` block of the run's output, its FC step 0 | **read** by the finish (§ 5.5) — the largest over the free atoms, eV/Å → Eh/Bohr; `converged` against the tolerance the reference geometry was relaxed to (§ 5.5) | Eh/Bohr |
| `engine_metadata.fc_asymmetry_max_ev_ang2` (SIESTA) | the `.FC` file | **derived** — $\max\lvert H_{ij} - H_{ji}\rvert$ over the free block before symmetrisation (§ 5.5) | eV/Å² |
| `engine_metadata.reference_force_criterion_ev_ang` (SIESTA) | the tolerance the reference geometry was relaxed to (§ 5.5) | **read** by the finish from the deck's `vibration` block — the criterion the verdict used, so the verdict carries its provenance (§ 5.5) | eV/Å |
| `modes[].electronic_structure.state` · `q_amu12_ang` · `weights` | — | the state is the person's temperature on the mode's oscillator (`probe_temperature_K`); the nodes and weights **derived** from it, the frequency and the node count by the one rule (`vibration.probe_rule`, § 6.11, part 4) | — · amu½·Å · 1 |
| `modes[].electronic_structure.mo_energies_eh`, `scf_energies_eh` | `mf.mo_energy`, `mf.e_tot` at each node | stored as is, node by node, node 0 the equilibrium's; an orbital energy not finite written as null (`spectra.results.finite_or_none`); a node whose SCF failed (did not converge, or stopped) `null` throughout (§ 6.11, part 4) | Hartree |
| `modes[].electronic_structure.orbital_match` | the overlap of the two geometries' orbitals, $C_0^{\mathsf T} S(R_0, R_j)\,C_j$ | **derived** in the deck (`spectra.pyscf_vibration.orbital_match`): each window orbital's equilibrium partner, its place in the window, `null` outside it | index |
| `modes[].electronic_structure.average_eh` · `shift_eh` · `marks` | — | **derived** from the node energies, the weights and the tolerances (`vibration.probe_average`, `probe_marks`), written beside them and checked on read (§ 6.6) | Hartree · Hartree · words |
| `modes[].electronic_structure.scf_conv_tol` · `scf_conv_tol_grad` | the solver's `conv_tol` and `conv_tol_grad` | read back off the solver once per run (`input.emit_scf_criteria_readback`); the gradient's PySCF's own $\sqrt{\texttt{conv\_tol}}$ where none is set | Hartree |
| `removed_motions` | — | **derived** by the one rule (§ 4.5), on both engines | count · (count, n_free, 3) |
| `thermo` | PySCF's `thermo.thermo` (rrho) or the one home's vibrational sums | the deck computes, the viewer draws; the headline is a row of the grid (§ 4.7) | Eh, Eh/K |
| `relaxation.max_force_eh_bohr` (PySCF) | the nuclear gradient at the judged geometry | the largest force over the **free** atoms; the all-atom figure beside it | Eh/Bohr |
| `hessian_eh_per_bohr2` | PySCF: the analytic Hessian over the free atoms (§ 4.4's three branches); SIESTA: the `.FC` rows in eV/Å² | **stored as handed to the one path** (§ 4.5) — what each route hands it is § 6.2's row | Eh/bohr² |
| `partial_charges.charges_e` (SIESTA) | each step's *Hirshfeld* and *Voronoi Atomic Populations* blocks of the run's output | **read** by the finish through SIESTA's one reading pass, put in the user order through the deck's order record; the free atoms' infrared is **derived** from them when asked (§ 6.6) | e |

**What a test of this table can guard.** A number molbuilder only passes
through is the engine's to answer for — a test asserting the size of
`scf_energy_eh` tests PySCF; what is molbuilder's is that it reaches the
right key in the right unit, unrounded. A number molbuilder **derives** has
its rule in a function the PySCF script imports from `mb_pyscf.pyz` —
`homo_index`, the modes' one assembly (§ 4.5) with the harmonic path, the
wavenumbers and the imaginary flag in it, the thermochemistry's sums, the
structure the result states, the projection onto a mode (§ 6.11, part 2)
and the infrared strength — so one implementation runs and is tested. The
Raman activity's formula, which has no branch, is written into the script
as it stands; a derivation with a branch is an imported function, as
`homo_index` is.

### 6.5 What a SIESTA file looks like beside a PySCF file

| | PySCF | SIESTA |
|---|---|---|
| `equilibrium.scf_energy_eh`, `mo_energies_eh`, `homo_idx` | numbers | **`null`, all three** |
| `modes[].ir_intensity_km_mol`, `raman_activity_a4_amu` | numbers, or `null` when not requested | **`null` on every mode** |
| `modes[].dipole_derivative_d_per_ang_amu12` | the vector, where infrared was computed | `null` — the free atoms' infrared is derived from `partial_charges` |
| `modes[].polarizability_derivative_ang2_per_amu12` | the tensor, where Raman was computed | `null` — SIESTA's Raman is the optical calls' (§ 5.11) |
| `degenerate_sets` | the structure's, by the one rule (§ 4.5) | the same rule, in the deck's held-first order, as the force constants were computed — which modes an operation mixes does not depend on the order |
| `modes[].electronic_structure` | present on selected modes | `null` |
| `ir_route` / `raman_route` | `ir_route` `analytic` · `finite-difference` · `none`; `raman_route` `finite-difference` · `none` | `ir_route` `charges` once the charges are stored, else `none`; `raman_route` `optical` where the run's optical calls were planned (§ 5.11, part 8), else `none` |
| `thermo.regime` | `rrho` or `vibrational-only` | `vibrational-only`, the vibrational contributions alone (no total energy is reported, so `h_eh` and `g_eh` are sums above an electronic minimum taken as zero) |
| `relaxation` | the tracked phase | the force-constant run relaxes nothing: `enabled` says whether the run's `relax` call did (§ 5.11, part 3), and the verdict is the force at FC step 0 (§ 5.5) |
| `hessian_density_fit` | `true` / `false` | `null` |
| `hessian_eh_per_bohr2` | the analytic block as PySCF returned it; the one path takes its symmetric part (§ 4.5) | the central differences, symmetrised by the finish; the asymmetry before it is `engine_metadata.fc_asymmetry_max_ev_ang2` |
| `equilibrium.masses_amu` | the deck's `MASSES_AMU`, every atom | the deck's `vibration` block, every atom |
| `modes[].ir_active` · `raman_active` · `activity_class` | from the strengths computed, at the default share (§ 6.6) | `partial` — no strength is computed (§ 6.6) |
| `engine_metadata` | `{}` | `fc_file`, `fc_displacement_ang`, `fc_range_engine_1based` (SIESTA's numbering), `fc_asymmetry_max_ev_ang2`, `reference_force_criterion_ev_ang` |
| `partial_charges` | `null` — the infrared is the dipole's own | every atom's charge at every force-constant step: the free atoms' infrared along a direction is derived from them when asked (§ 5.10 ②), `ir_intensity_km_mol` staying `null` |
| what the viewer shows | the spectrum of the strengths computed, the modes table, the animation, the probe's level diagrams, the thermochemistry | **the mode positions** — one line of one height at each mode, with no width ([`web/spectrumchart.md`](?doc=web/spectrumchart.md) § 6.2) — until a view gives heights: the free atoms' infrared where the result states its charges, the Raman at a laser on a run with optical calls; the modes table and the animation; the thermochemistry as vibrational contributions ([`web/spectra.md`](?doc=web/spectra.md) § 2, § 3.2, § 3.3, § 9b.3) |

**One record, both engines.** Both build the file from
`spectra/results.py` and `spectra/normal_modes.py`, each part by one
function: the modes, the removed motions, the force constants and the
degenerate sets by the one assembly (`result_modes`, § 4.5), the relaxation block by
`relaxation_block`, the thermochemistry's by `thermo_block` — the
vibrational-only one through `vibrational_only_thermo`, its grid by
`thermo_grid` — the relaxation's forces judged by `judged_force` and the
Hessian's scope by `hessian_scope_of`, and the equilibrium block by
`equilibrium_block`. The PySCF script imports them
from `mb_pyscf.pyz` and writes the record phase by phase: its first write
is a `SpectraResults`' own, each later block is written as its phase gives
it, and a probed mode's record is a `ModeElectronicStructure`. The SIESTA
finish's analysis (`vibrational_analysis`, § 5.5) builds one
`SpectraResults` whole, whose dict states its equilibrium block by the same
function. So a key its route or its phase gives
no value is stated from the run's first write: `null`, `none` for a route, empty
for `hessian_scope`, `thermo`, `removed_motions`. Only what the geometry states
comes later: `structure`, in place of `frozen_atom_idxs` (§ 6.10, part 2), and
`equilibrium.masses_amu`; and what only a finished sweep computes,
`equilibrium.polarizability_ang3` — PySCF's with Raman, absent until its
sweep ends, and wherever none is computed (§ 6.2).

**A missing number is absent, never zero.** A key an engine cannot produce is
`null`, and a reader treats it as *not computed* — a different statement from
`0.0`, which is a measured absence (a symmetry-forbidden band). How each
surface draws an absent number is [`web/spectra.md`](?doc=web/spectra.md)
§ 9b.3's.

### 6.6 Derived values — written beside what they come from, checked on read

Explicit is better than implicit: whether a mode is imaginary
(`has_imag`, its frequency's sign), the activity classes (`ir_active`,
`raman_active`, `activity_class`) and a mode's zero-point amplitude and
displacement are
**derived** — from the strengths, the frequency and the canonical vector —
and **both writers store them**, computed by one function both bundles carry
(`spectra/derived.py`, which the SIESTA finish reaches through
`SpectraResults` and the PySCF deck imports from `mb_pyscf.pyz`): a result
file is a full record a person reads without molbuilder (§ 6.8). The reader
computes them again with the same function and refuses a file whose stored
value disagrees (§ 6.7) — a file never carries a number its own inputs
contradict.

**The activity rule — one for both channels and both engines.** Whether a
band is active is decided, not read, because a symmetry-forbidden mode's
stored strength is floating-point residue, never an exact zero (a free CO₂
computed on PySCF is the measured case, its numbers § 11's). The rule is
one simple rule: a mode whose
channel was not computed is `partial`; otherwise **a mode is active when its
strength is above a share of the strongest real mode's strength, in a
channel that holds a band**. A **channel** is one kind of strength — the
infrared, or the Raman; each mode's verdict in each channel is its
**mark**, active or not:

```mermaid
flowchart TD
  S["one channel's strengths, one per mode:<br/>infrared in km/mol, or Raman in Å⁴/amu,<br/>and the share s asked, a ten-thousandth by default"] --> R{"is any real mode's<br/>strength computed?"}
  R -->|"no: none yet, or every one imaginary"| N["no real strength:<br/>no line, every verdict null, never inactive"]
  R -->|"yes"| B{"is the strongest real one above<br/>the band floor, 10⁻³ in its unit?"}
  B -->|"no"| NB["no band:<br/>every mode with a strength inactive"]
  B -->|"yes"| C["the cut = s × the strongest real strength"]
  C --> A["each mode active when its strength is above the cut,<br/>inactive when not, null where not computed"]
  C --> G["stated beside it, never deciding:<br/>the widest gap between neighbouring strengths on a log scale,<br/>named gap, gap too high, no gap or one strength"]
  A --> K["each mode's class from its two channels' verdicts:<br/>both, ir-only, raman-only, silent,<br/>or partial where a verdict is null"]
  NB --> K
  N --> K
```

- **The verdicts and the class.** `ir_active` and `raman_active` are each
  channel's verdict — true, false, or `null` where the channel was not
  computed; `activity_class` combines the two: `both`, `ir-only`,
  `raman-only`, `silent` (neither), or `partial` where a verdict is
  `null`.

- **The strongest is the strongest real mode's** — an imaginary mode is
  never the reference, as it is never the one a mode's rank is taken
  against (`activity.ChannelCut.relative`;
  [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
  § 2.3).
- **The band floor, and *no band*.** Each channel has a **band floor**, an
  absolute strength — 10⁻³ km/mol for the infrared, 10⁻³ Å⁴/amu for the
  Raman — at or below which a strength is no band at all. A channel whose
  strongest real strength is at or below its floor **holds no band**: there
  is nothing to take a share of, so the ranking against the strongest
  (`relative`) is NaN and every mode with a strength is inactive.
- **With no real mode's strength computed** — none yet, or every one
  imaginary — there is nothing to judge by: no line, and every verdict
  `null`, never *inactive*; a stored class is then `partial`.
- **A SIESTA result stores `partial` on every mode**: its infrared and
  Raman are views computed when asked (§ 6.5), each taking this same rule
  and stating its cut — the Raman at a laser on the modes the run computed
  (§ 5.11, part 10), the infrared from the charges (§ 5.10 ②) — never
  written into the file.

**Why a ten-thousandth** — why a share at all, against a fixed strength,
is [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.2b. A ten-thousandth lies between where the residue sits and where the
weakest real bands do on every run measured. The residue, as a share of
its channel's strongest, stays under 3·10⁻⁵ on every run measured:

- a free CO₂'s forbidden modes on PySCF, under 10⁻⁸ (§ 11);
- ethylene's leakage on an RDKit geometry, 1.5·10⁻⁶ and 3.3·10⁻⁶ of its
  Raman peak;
- the carried CO₂'s forbidden stretch in each channel — the symmetric one
  in the infrared, the antisymmetric one in the Raman at 633 nm — the two
  stretches' slight mixing, squared: its infrared numbers, by each
  partition, are
  [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
  § 7's, its Raman number that chapter's § 3.2b's; and its bends, 10⁻¹⁹
  to 10⁻¹⁷ (rounding).

The weakest real bands are 6.4·10⁻³ (the carried methanol's infrared,
mode 4) and 6.5·10⁻³ (ethylene's Raman). A mesh that mixes the two
stretches more — the test suite's CO₂ at 150 Ry, 5·10⁻³ — is read as the
run is, both modes active. A real band fainter than a ten-thousandth of its
channel's strongest reads inactive, its number shown; a larger molecule of
lower symmetry, whose faintest bands may lie lower, has not been
measured.

**The share is the person's to judge, when the results are read** — an
explicit setting asked of a finished run, never a run setting:
`activity_share`, a ten-thousandth by default
(`activity.DEFAULT_ACTIVITY_SHARE`), any number strictly between 0 and 1,
asked of a finished run — no run again.

- **One reader reads it**, `activity.read_share`: absent, the default; one
  real number strictly between 0 and 1 — numpy's among them, by the one
  reading of a number (`units.finite_number`); anything else, a truth
  value and text among them, refused by name — *activity_share is a share
  of the strongest real mode's strength, between 0 and 1 -- a
  ten-thousandth by default -- not 2* — by every door that takes it, each
  by the one keyword, `activity_share=None`: the load (a 400 of the ask's
  own kind, `kind` `ask`, the box named by its label —
  [`web/spectra.md`](?doc=web/spectra.md) § 2.1, § 6), a script's
  `infrared_view`, `raman_view` and
  `activity_classes`, the export (§ 5.11, part 10), and the rule's own
  doors, `channel_cut`, `channel_cuts` and `classify_modes`, so a script
  asking the rule directly is held to it alike.
- **The stored classes are the default's**: both writers and the check on
  read take it, named (`DEFAULT_ACTIVITY_SHARE`), so a file means the same
  whoever reads it and is never written again for a share asked when
  reading — the classes at another share are a view, served beside the
  file (`derived.activity_classes(modes, activity_share=)`, which the load
  and `postprocess.activity_classes` ask; the load serving each mode the
  marks a page shows, a view's where one is shown, and the class they make,
  `activity.marks_and_class` — [`web/spectra.md`](?doc=web/spectra.md)
  § 2.1).
- **The band floors and the widest gap's names are not the share**, and do
  not move with it.
- **Each channel's own mark is what the person sees** — never one overall
  verdict: each infrared and Raman number is drawn beside its own channel's
  mark, and
  the CSV with it ([`web/spectra.md`](?doc=web/spectra.md) § 3); the ticks
  under the spectrum keep the combined class.

**The widest gap is reported, never deciding**: each strength over the
strongest, sorted on a log scale, and the widest gap between neighbours —
its width in decades and the two strengths it lies between — say how near
the leftovers came to the bands. It is named `gap` where it is at least two
decades wide and its middle lies at or below a thousandth of the strongest;
`gap too high` where its middle lies above — too high to be taken as the
line between bands and leftovers; `no gap` where none is two decades wide;
and `one strength` with fewer than two strengths above zero. Pinned on the
free PySCF CO₂ of § 11 and the other measured runs by
`tests/spectra/test_activity.py`.

**The rule is part of the file's definition**: the class is a decision, so
changing the rule is a new schema version (§ 6.1).

**What the rule did is stated, and asked of one door**:
`activity.channel_cut(values, real, *, present_floor, activity_share=None)`
answers the
verdict and what it was given by — the strongest real value, the share
(asked by every caller: the person's, or the stored classes'
`DEFAULT_ACTIVITY_SHARE`), the cut, that share of it, `found` — `gap`,
`no gap`, `gap too high`, `one strength`, `no band` or `no real strength`
(`FOUND_WORDS`) — whether the channel holds a band (`holds_a_band`; `band`,
as a page is answered, `null` for a channel no mode states a value in), and
the widest gap's width in decades and the two values it lies between. The
ranking is that cut's (`ChannelCut.relative`), and the classes are its
verdicts, each channel at its own floor and the one share
(`activity.channel_cuts`, `classify_modes`, `derived.activity_classes`) —
so the cut said and the cut taken are one; `activity.cut_words` says it in
the page's words, the share by the one table of shares (`share_words`: *the
whole*, *half*, *a quarter*, *a tenth*, *a hundredth*, *a thousandth*, *a
ten-thousandth*; any other as its number).

**The cut in words** — one sentence for each thing the rule can find, the
numbers in exactly three significant figures (`activity.value_words`),
*Raman-active* and *Å⁴/amu* standing for the channel's word and unit:

- a gap: *Raman-active above ⟨cut⟩ Å⁴/amu, ⟨share⟩ of the strongest; the
  widest gap among the strengths, ⟨w⟩ decades, lies between ⟨above⟩ and
  ⟨below⟩ Å⁴/amu*;
- no gap two decades wide: *…; no gap of 2 decades separates the strengths
  (the widest, ⟨w⟩ decades, between ⟨above⟩ and ⟨below⟩ Å⁴/amu)*;
- a gap too high: *…; the widest gap among the strengths, ⟨w⟩ decades,
  between ⟨above⟩ and ⟨below⟩ Å⁴/amu, has its middle above a thousandth of
  the strongest — too high to be taken as the line between bands and
  leftovers*;
- one strength above zero: *…; one strength above zero, no gap among the
  strengths to state*;
- no band: *no band: the strongest, ⟨strongest⟩ Å⁴/amu, is at or below
  ⟨floor⟩ Å⁴/amu — every mode with a strength inactive*;
- no real strength: *no real mode's strength to judge by*.

**On the carried methanol** (§ 0): each channel's weakest band, as a share
of its strongest; the modes inactive at a ten-thousandth, a hundredth and a
tenth; the rule asked directly, and in the page's words; and a share that
is no share refused:

```python
>>> import json
>>> from molbuilder.postprocess import activity_classes
>>> from molbuilder.spectra.activity import channel_cut, cut_words, CHANNEL_PRESENT_FLOOR_IR_KM_MOL
>>> modes = json.load(open("methanol/01_freq/run-0/methanol.spectra.json"))["modes"]
>>> ir = [m["ir_intensity_km_mol"] for m in modes]
>>> ra = [m["raman_activity_a4_amu"] for m in modes]
>>> round(min(ir) / max(ir), 5), round(min(ra) / max(ra), 5)   # each channel's weakest, a share of its strongest
(0.00642, 0.0071)
>>> for share in (1e-4, 1e-2, 0.1):                             # the modes inactive at each share
...     rows = activity_classes(modes, activity_share=share)
...     print(share, [k for k, r in enumerate(rows, 1) if not r["ir_active"]],
...           [k for k, r in enumerate(rows, 1) if not r["raman_active"]])
0.0001 [] []
0.01 [4] [2]
0.1 [4, 6, 7, 8] [1, 2, 3, 4, 5, 7]
>>> c = channel_cut(ir, [not m["has_imag"] for m in modes],
...                 present_floor=CHANNEL_PRESENT_FLOOR_IR_KM_MOL, activity_share=1e-2)
>>> c.found, round(c.strongest, 3), round(c.cut, 4), round(c.widest_gap_decades, 3)
('no gap', 123.887, 1.2389, 0.544)
>>> cut_words(c, unit="km/mol", active_word="IR-active")
'IR-active above 1.24 km/mol, a hundredth of the strongest; no gap of 2 decades separates the strengths (the widest, 0.5 decades, between 26.4 and 7.55 km/mol)'
>>> activity_classes(modes, activity_share=1)
Traceback (most recent call last):
  ...
ValueError: activity_share is a share of the strongest real mode's strength, between 0 and 1 -- a ten-thousandth by default -- not 1
```

**Each mode's mechanics are stored** (§ 6.11, part 3): each free atom's
share of the motion (`motion_share`), the largest zero-point move, the
reduced mass and force constant, and the block `modes_thermal`, written by
the same one derivation as the classes and checked on read alike.

**A probed mode's probe values are stored too** — its nodes and weights,
each orbital's average over the state and its shift, and each orbital's
mark — written by the one derivation (`vibration.probe_derivations`,
through `spectra.derived`) and checked on read alike; which of the probe's
numbers are stored and which are views is § 6.11, part 4.

**The modes are the force constants'** (§ 6.11, part 9, item 3). The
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
measurement). The stored derived values of § 6.11, part 3 are checked from
the stored frequencies and eigenvectors as before, so the chain from the
block to every derived per-mode number is checked whole — all but
`eigenvector_display`, the animation's rescaled form (§ 6.3), which the
reader takes as stored.

A disagreement names its mode, as every derived value's refusal does
(§ 6.7), in these words (`spectra.derived.modes_disagreements`):

- *mode 7: frequency_cm1 is 1595.31, the force constants at the result's
  masses give 1596.02*;
- *mode 7: eigenvector_canonical is not a mode of the force constants at
  the result's masses -- 3.1e-03 of it lies outside them* (or *-- its
  mass-weighted length squared is 1.002, not 1*);
- *modes 7 and 9 are mixed in the force constants at the result's masses*;
- *the result reports 9 modes, the force constants at the result's masses
  give 7*;
- *the result removed 2 whole-body motions, the force constants at the
  result's masses remove 3*, or *removed_motions are not the motions the
  force constants at the result's masses remove*.

The check is one diagonalisation of $3N_{\mathrm{free}}$ coordinates per
read, on the host: the reader's, never beside a job.

**The degenerate sets are the structure's and the modes'** (§ 4.5): the
reader reads them again from the stored modes, at the file's masses, its
geometry and held atoms and the axes its engine computed on, by the same
rule (`normal_modes.degenerate_sets`), and each set's mean frequency and
spread from the stored frequencies (`derived.sets_disagreements`): a file
stating other sets, or another frequency or spread, is refused, in words
naming both — *degenerate_sets are the modes [[9]], the structure's
symmetry makes them [[2, 3], [5, 6]]*. The rule runs on the host beside
the modes' check: 2 to 23 ms on the six runs measured, under a second on a
C₆₀'s 120 operations; on a repeating structure with many free atoms of one
kind it fits each of the lattice's operations — 2.6 s on a 6×6×4 gold(111)
slab with its top two layers free (216 operations), 4.3 s on a 64-atom
silicon cell with every atom free (1536).

**The modes' temperatures are a choice, and the file's own** — the one
statement of the rule; § 6.2, § 6.7, § 6.11, part 3 and
[`model/datafiles.md`](?doc=model/datafiles.md) § 9.2 point here. The list
this molbuilder writes is 0, 4, 10, 20, 30 and 40 K, then 50 to 1500 K in
steps of 50 (the thermochemistry's grid, § 4.7), and the record's own
temperature where it is not among them — ascending, each once: 36
temperatures on the carried methanol (its 300 K is on the grid), 37 on the
carried CO₂ (adding 298.15 K). The one writer states the payload's own list
where it states one, else this list, through the list's one function,
`normal_modes.mode_temperatures`; the writer and the reader read a block's
list one way, `derived.stated_temperatures`. The reader checks
each row of `modes_thermal` at the temperatures the file states and never
rebuilds the list, so a later list — the thermochemistry's grid is a display
choice (§ 4.7) — changes new files only, never the reading of one already
written; a file read and written again keeps its list
(`SpectraResults.mode_temperatures_k`).

**The element shares are a view over the per-atom shares**: each free
atom's `motion_share` is the result's own — stored, checked on read
against the one derivation and worked out again by it — and
`motion_share_by_element`, served at load, is the mode's own sums of them
by each atom's element, its species label's name
(`vibration.Mode.motion_shares`, `Structure.chemical_symbols`;
[`web/spectra.md`](?doc=web/spectra.md) § 4.2); by species label or by
region on request (§ 6.11, part 6). The sums weight nothing: they add the
shares. **The masses are the file's own** (§ 6.2): the writer and the
reader's check take the free atoms' through `derived.free_masses_of`,
refused by name where a free atom has none; everything that weights a mode
on reading — the load door's element shares, the free atoms' infrared, a
displacement sweep's mode matching (§ 5.9), `vibration()` — through
`SpectraResults.atoms_weighted`, the file's own masses.

**The free atoms' infrared, and how far a mode's frames reach in a
state, are views too** — each asked with its inputs and derived by one
function, never stored: `spectra.infrared.infrared_view`, from
`partial_charges`, for a direction and a partition (§ 5.10 ②); and the
motion toolkit's outermost move, for any state
(`vibration.ModeDistribution.outermost_move`, its one formula
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4; the
page's readout, `vibration_frames.readout`, for the state the dialog asks).
The load door serves each ([`web/spectra.md`](?doc=web/spectra.md) § 3.2,
§ 4.3).

### 6.7 What the reader refuses

`SpectraResults` is built at the boundary and refuses, by name:

- **a version below the floor, or none** — a result written before
  version 9 (§ 6.1), with its way on, or a `schema_version` that is
  not a whole number (`spectra.results.FAMILY`, by `persist.by_key`);
- **a word not its own** — a phase's state not one of its words; an
  `ir_route` not `analytic`, `finite-difference`, `charges` or `none`
  (`IR_ROUTES`); a `raman_route` not `finite-difference`, `optical` or
  `none` (`RAMAN_ROUTES`); a `hessian_scope` other than the one decider's
  word for the held set (`hessian_scope_of`) — the words the writers write,
  from one home;
- **an `optical` citation not its own** — a key missing, in it or a mode
  row (a key not its own is said, below), a `step` whose rule is not one of
  `vibration.RAMAN_STEPS` or whose zero-point fraction is not a number above
  0 under `zero_point_fraction` — the step's one check,
  `vibration.raman_step_fraction` — or is stated under the force-constant
  rule, the record's own condition, a direction not three
  numbers, no `displacement_ang`, or a frame state not `finished`,
  `not done`, `failed`, `not run`, `left out` or `pending` (`checked_optical`,
  `OPTICAL_STATES`, § 6.2);
- **`partial_charges` not the force-constant run's** — steps that are not
  $1 + 6\,n_{\mathrm{free}}$ (step 0 the reference, then each free atom
  along x, y, z, side −1 before +1), charges that are not one finite number
  per atom at every step, or a partition other than `hirshfeld` and
  `voronoi`;
- **force constants that are not a block** — a stated
  `hessian_eh_per_bohr2` that is not a `(n_free, 3, n_free, 3)` list, that
  holds a number that is not finite, each said in its own words, or that
  comes without the geometry it was taken at — **and modes that are not
  its own** at the result's masses, by the three conditions of § 6.6, each
  disagreement naming its mode;
- **degenerate sets that are not its own** — sets other than the rule of
  § 4.5 reads from the file's structure (its atoms' labels, masses and
  held set, on the axes its engine computed on) and its stored modes, or a
  set's mean frequency or spread other than its modes' (§ 6.6), naming
  both — *degenerate_sets are the modes [[9]], the structure's symmetry
  makes them []*;
- **masses that do not belong** — masses that are not one positive finite
  number per atom, or that come without the geometry they belong to; the
  geometry without its masses (`equilibrium.masses_amu` travels with the
  structure, so an in-progress file not yet at its geometry states neither);
  modes without them;
- **a derived value missing or disagreeing** — a mode that does not state
  one of its derived values (its `has_imag` and each mode's mechanics among
  them, and the
  result its `modes_thermal` — a block stating every key of a mode's
  thermal row and no other, § 6.2); a probe that does not state its nodes,
  weights, average, shift or marks, or whose node energies, matches and
  nodes are not one per node (§ 6.11, part 4); and a stored derived value
  (§ 6.6) that disagrees with its derivation beyond a relative $10^{-6}$
  (`derived.DERIVED_RTOL`), each `modes_thermal` row checked at the
  temperatures the file states, the list never rebuilt (§ 6.6);
- **a geometry that does not agree with itself** — a geometry stated
  without its structure, which is the geometry whole (§ 6.10); a free list
  not in ascending order (the order of every mode's eigenvector rows); a
  `hessian_scope` that disagrees with the held set, or an
  `n_atoms_in_hessian` that disagrees with its scope; a structure whose atom
  count, held atoms or coordinates disagree with the file's own; a file
  stating neither a structure nor `frozen_atom_idxs`; free and frozen lists
  that do not partition `range(n_atoms_total)` — checked without building a
  range of the claimed size, so a file claiming 10¹² atoms is refused rather
  than answered with a `MemoryError`; a mode whose eigenvector does not
  carry one row per free atom;
- **a key missing** — a key every writer states from the run's
  first write (a route, a phase, a block, the atom index map, the modes'
  thermal block, a mode's frequency, display form, strengths, probe or
  dipole change, § 6.2, § 6.3), each read by its name and never as a
  default, its refusal naming its file, its block and, for a mode's, the
  mode — *P/spectrum/CO2/01_freq/run-0/CO2.spectra.json: mode 3: no
  'frequency_cm1'* — each mode's row
  checked before its values are; all but the keys a writer states only where
  they are known (`result_keys.STATED_WHERE_KNOWN`: the held atoms, as the
  structure's label or their own list, and the equilibrium's masses and
  polarizability); an equilibrium energy
  subgroup (`scf_energy_eh`, `mo_energies_eh`, `homo_idx`) with `null` in
  some slots and numbers in others; an `equilibrium.polarizability_ang3`
  that is not a 3×3 tensor of finite numbers, nor a mode's
  `polarizability_derivative_ang2_per_amu12`.

**A key it does not know is said, not read** — at the top level and in every
block it reads field by field: `equilibrium`, each mode and its probe, each
degenerate set's row (*P/spectrum/CO2/01_freq/run-0/CO2.spectra.json:
degenerate set 1: …*),
`partial_charges`, `optical` (`persist.check_keys`;
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b). Each
is named, with the known key it is close to, so a misspelled
`ir_intesity_km_mol` is told beside the answer rather than read as absent in
silence; and a key every writer states, misspelled, is the key missing
above.

**Why $10^{-6}$.** It is far below any physical meaning, so a hand edit, a
wrong formula or a wrong unit is refused. It is far above what a constant's
last digits or another machine's rounding move: a mode's mean quanta in the
cold moves by $x = hc\tilde\nu/k_BT$ times a constant's relative change,
with $x$ up to 745 — the Boltzmann constant typed to ten digits moves it by
1.1·10⁻⁸. So a later correction of the constants changes new files only, as
a later list of temperatures does (§ 6.6). **Below the smallest normal
double**, $2.2\cdot10^{-308}$ (`derived.DERIVED_FLOOR`, an absolute
tolerance), two numbers are the same whatever their ratio: there a last bit
is no longer a small part of the number, and `exp` is not rounded alike on
every machine — and the job's node writes a stiff mode's mean quanta in the
cold, which the server then reads.

A derived value's refusal names its place: the mode and the temperature
(`modes_thermal.thermal_spread_amu12_ang of mode 18 at 298.15 K is …, its
derivation …`), or the first element that differs (`mode 1:
motion_share[2] is …, its derivation …`). `/api/spectra/load` turns each
refusal into a typed error (missing → 404, malformed or a field that does
not read → 400) so the viewer reacts without parsing a message; a result of
another version is read by key, its rows applied and its version said, one
written before version 9 refused with its way on
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b).

### 6.8 Reading the file yourself

The result is **plain JSON** (UTF-8, `indent=2`, no `NaN`: a non-finite number
is refused before the file is written), so any language reads it, and it sits
where the run ran: `<label>.spectra.json` in the run's folder, `run-N/`
under the stage's folder. It stays one JSON file rather than a table because
a mode is not one row: its frequency sits with an `(n_free, 3)` displacement
pattern and the thermochemistry with its temperature curves, which a CSV
would split across files. A NetCDF is written beside it, the same result as
structured data for analysis and fast loading (§ 6.10, part 5). The units are in
the key names (`_cm1`, `_ang`, `_eh`, `_km_mol`, `_a4_amu`); § 6.2–6.4 say
what each key is and where its number comes from.

On the carried runs (§ 0) — the methanol's modes, a mode's pattern and its
normalisation in the masses the file states, its zero-point amplitude, the
force constants; and the SIESTA CO₂'s strengths, `null` in the file because
they are views:

```python
>>> import json
>>> import numpy as np
>>> d = json.load(open("methanol/01_freq/run-0/methanol.spectra.json"))
>>> d["schema_version"], d["engine"], len(d["modes"])
(19, 'pyscf', 12)
>>> for m in d["modes"][:3]:                     # ascending; a negative wavenumber is imaginary
...     print(m["index_1based"], round(m["frequency_cm1"], 2), round(m["ir_intensity_km_mol"], 2))
1 338.09 123.89
2 1070.61 89.51
3 1107.89 38.98
>>> free = d["free_atom_idxs"]                   # atom indices from 0, by the file's map:
>>> d["atom_index_map"]["atoms_listed_by"]
'user_index'
>>> L = np.array(d["modes"][2]["eigenvector_canonical"])   # one row per free atom, in amu⁻½
>>> masses = np.array(d["equilibrium"]["masses_amu"])[free]  # what L is weighted by, amu
>>> L.shape, round(float((masses[:, None] * L**2).sum()), 8)  # Σ m|L|² = 1
((6, 3), 1.0)
>>> round(d["modes"][2]["zero_point_amplitude_amu12_ang"], 4)   # √(ħ/2ω), None if imaginary
0.1234
>>> np.array(d["hessian_eh_per_bohr2"]).shape    # the force constants, (n_free, 3, n_free, 3), Eh/bohr²
(6, 3, 6, 3)
>>> c = json.load(open("CO2/01_freq/run-0/CO2.spectra.json"))
>>> [m["ir_intensity_km_mol"] for m in c["modes"]], c["ir_route"], c["raman_route"]   # views on SIESTA
([None, None, None, None], 'charges', 'optical')
```

With molbuilder importable, a script's one import is the post-processing
layer, `molbuilder.postprocess` ([`model/parse.md`](?doc=model/parse.md) § 3):
`vibration(path)` the vibration a script computes with (§ 6.11, part 6);
`read_spectra_data("<label>.spectra.nc")` the same result as data with its
atom index map; `atom_index_map(path)` the map of either file — the
reader's answer, which adds what the run's deck states to what the file
states of itself (`SpectraResults.atom_index_map_stated`). molbuilder's own
read, `molbuilder.sidecars.spectra.parse_spectra_json(path)`, returns the
typed `SpectraResults`, through the gates of § 6.7.

**A SIESTA run's optical calls and its Raman** (§ 5.11, parts 8 and 10): the
optical calls' data file `<label>.optical.nc` beside the result — every
frame's $\varepsilon_2$ on the light's energies, its mode, side, $\delta Q$
and geometry — and an exported view `<label>.raman.nc` (§ 5.11, part 10), each
a NetCDF-4 file any reader opens, with molbuilder or without:

```python
>>> from molbuilder.postprocess import read_spectra_data, read_optical_data
>>> s = read_spectra_data("methanol/01_freq/run-0/methanol.spectra.nc")   # the same result, as data
>>> s["schema_version"], s["engine"]
(19, 'pyscf')
>>> o = read_optical_data("CO2/01_freq/run-0/CO2.optical.nc")             # every optical call
>>> len(o["frames"]), len(o["photon_energy_ev"]), o["settings"]["step"]
(9, 7408, {'rule': 'zero_point_fraction', 'zero_point_fraction': 0.5})
>>> import xarray as xr                                                   # no molbuilder needed
>>> frames = xr.open_dataset("CO2/01_freq/run-0/CO2.optical.nc", group="frames")
>>> frames.sizes["frame"], frames.eps2.sel(frame=0).sum("spin").shape
(9, (7408,))
```

### 6.9 What each file of a vibration holds

Where the data of a vibration calculation is, file by file — what a person
opens, and what a program reads. Every name molbuilder composes comes from
the run-file catalogue (`runfiles.WRITTEN`), which Task setup's *what this
calculation writes* card lists; SIESTA's own `.FC` / `.FCC` are named by
SIESTA from the label (§ 5.4).

| file | where | holds | written by |
|---|---|---|---|
| `<label>.spectra.json` | the run's root on SIESTA (§ 5.11, part 2); the run on PySCF | **the result**: every mode's frequency and both eigenvector forms, the strengths the engine computes (`null` where not computed), the removed motions, the thermochemistry, the stationarity verdict, the steps of every finite difference (§ 6.2–6.4); read it as § 6.8 says | the run itself (§ 5.5) |
| `<label>.spectra.nc` | beside the `.spectra.json`, written with it at every write | **the same result as structured data** (§ 6.10, part 5): NetCDF-4 groups `/structure`, `/equilibrium`, `/modes` (`/modes/thermal`, `/modes/electronic_structure`, `/modes/degenerate_sets`), `/thermo` (`/thermo/grid`), `/partial_charges` where the result states them, every variable stating its units, long name, definition and kind, the scalar blocks' numbers as variables of no dimension and their texts, counts and flags as attributes, the structure whole as JSON text beside its arrays, the JSON's sha256 | the run itself, through the one writer (`sidecars.spectra.write_spectra_payload`) |
| `<label>.optical.nc` | the run's root, a SIESTA run whose optical calls were planned | **the optical calls as data** (§ 5.11, part 8): every frame's $\varepsilon_2$ over the photon energies, its mode, side, $\delta Q$ and geometry, its state and the run that computed it, its SCF facts, and the settings the calls read; the result cites it by name and sha256 | the force constants' record step, every frame pending; each optical call's record step; the finish (`spectra.optical_data.write_optical_data`) |
| `<label>.fc-sweep.json` | the calculation root | a SIESTA displacement sweep's comparison: each stage and what it varied (with units), every mode's frequency per stage matched by shape, how far the force constants moved, the paths of every stage's own files, and the stages without a result with their state (§ 5.9) | `jobset summarize task` |
| `<label>.raman-stages.json` | the calculation root | the Raman across the *Refine Raman* stages at one laser, as it stood when written: each stage's run and width, each mode's merged row, the cut, the stages pending or failed (§ 5.12, part 0.1, item 7) | `jobset summarize task --laser-nm`, the Results tab's *Write the table*, `postprocess.write_raman_stages` |
| `<label>.FC` · `<label>.FCC` | the `fc` call's folder, `run-<n>/fc/` | **the raw force constants**: one header (atoms, the displacement in Å), then one row of three numbers in eV/Å² per displaced atom, direction, side and atom (§ 5.4); `.FCC` the same with the held atoms' rows zeroed. Of a call continued over runs, each run's holds the atoms its SIESTA moved, the call read whole by its one reader (§ 5.11, part 6) | SIESTA |
| `<label>_<NN>_<stage>.out` | each SIESTA call's folder — `relax/`, `fc/`, `optical/f<NNN>/` under `run-<n>/` | the engine's own account — every displacement's SCF and forces; FC step 0, in the `fc` call's, is the reference geometry and its forces (§ 5.5) | SIESTA's stdout |
| `<label>_<NN>_<stage>.pyscf.log` · `<label>_<NN>_<stage>.log` · `<label>_<NN>_<stage>_geom_optim.xyz` | the PySCF run | the engine's own account; PySCF's own log; geomeTRIC's trajectory | PySCF |
| `<label>_<NN>_<stage>.fdf` | the stage's call folders, copied into each call's folder and into the run's `optical/`, from which each optical call's is copied (§ 5.11, part 2) | the deck, and in its record the engine-offset and `vibration` blocks and the atom-metadata block's order record — the order the deck is written in and the way back to the user order — which the finish reads (§ 5.2, § 5.3; `model/overview.md` § 2.2a) | `prep`; a continued force-constant call's `FC.First`, launch (§ 5.11, part 6) |
| `<label>_<NN>_<stage>.runwrap.log` | each SIESTA call's folder; the run on PySCF | the session log: the wrapper's lines, the monitor's start, and the finish's (§ 5.5) | the wrapper |
| `<label>_<NN>_<stage>.points.json` · `notified.json` · `<label>_<NN>_<stage>.monitor.log` | a SIESTA run's root, `run-<n>/` | the run's index (every call, what it is and how it ended, the finish step's entry), its notifications, its monitor log (§ 5.11, parts 2 and 7a) | launch, and the calls' report steps |

On the carried CO₂ (§ 0) the label is `CO2` and the stage `01_freq`: its
result is `CO2/01_freq/run-0/CO2.spectra.json` beside `CO2.spectra.nc` and
`CO2.optical.nc` and the run's index `CO2_01_freq.points.json`, its force-constant deck
`CO2/01_freq/run-0/fc/CO2_01_freq.fdf` and its relaxation's,
`CO2/01_freq/run-0/relax/CO2_01_freq.fdf`, each with its `calcdir.json` and
`coordinates.fdf` ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
§ 6.1). A run you make holds the rest of
the table too — `fc/CO2_01_freq.out`, `fc/CO2.FC` — which the carried copy
leaves out.

### 6.10 The result states its structure, in a JSON and a NetCDF

The result is written twice — as JSON and as structured data in NetCDF —
and both state the structure whole.

**Why whole.** A fingerprint names a structure kept elsewhere, which may be
missing or may not match, and it states no cell, axis kinds, labels or
identity columns: a periodic SIESTA result would not open as its structure
from the file alone, and the frame-set maker (§ 5.10 ③) would have to read
the labels (the transport partition among them) and the cell from another
file, trusting it to match. **A result that states its structure whole
needs no fingerprint, and the one file is the whole citation.**

#### 1. The structure, whole

`structure` is `Structure.to_dict(view=False)` of the **equilibrium structure** — the
one loss-free serialiser, read back by `Structure.from_dict`
([`model/structure.md`](?doc=model/structure.md) § 2.1):

| part | what it is |
|---|---|
| the coordinates | the geometry the Hessian is taken at (§ 4.2): on PySCF `COORDS_EQ_ANG` — the relaxed geometry when the deck relaxed, the input otherwise; on SIESTA the force-constant reference geometry, FC step 0 (§ 5.5) — **in the user order**, SIESTA's put back through its deck's order record (§ 5.2) |
| the labels | as the run was given them: the two reserved held labels, `frozen_atoms` and `frozen_for_spectrum`, whose union is **the atoms this calculation held**, the partial Hessian's fixed set ([`science/normal-modes.md`](?doc=science/normal-modes.md) § 1) — the transport partition, every other label |
| the box | the cell, the axis kinds, the stated engine offset and whose it is, the vacuum — the run's |
| the identity columns and channels | as the run was given them |
| `info` | the structure's notes, as the run was given them, on both engines — **except the input's own run records, which are removed**: its `relaxation` and `calculation` describe the run the input came out of, at the input's coordinates, not these — and its `record_history` with them (the one filter both decks apply, `parse.dirs.run_info.info_without_run_records`) — so the result's structure carries none; a structure opened from the run holds the record history, written by the run's view with the input's records in it ([`model/structure.md`](?doc=model/structure.md) § 2.2a) |

**What is not in it, and where it is.** The masses the analysis weighted by
stay the result's own, `equilibrium.masses_amu` (§ 6.2): they are the
analysis's input; the structure's `mass_amu` channel is a vibration's frame
set's maker's ([`model/structure.md`](?doc=model/structure.md) § 2.2f; the
motion toolkit copies them there, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
§ 5). The relaxation that made the
geometry is the result's `relaxation` block (§ 6.2) — on SIESTA it
carries the `relax` call's record **whole**, `relaxation.record`, from the
run's index (§ 5.11, part 3).

**How each writer builds it — from what its deck already carries, once:**

- **PySCF**: the script holds the run's structure — its labels, box and
  notes — as written by `prep` ([`engines/pyscf.md`](?doc=engines/pyscf.md)
  § 3); the structure is the Hessian's elements and coordinates with those
  applied whole by the structure envelope's own function
  (`molstruct.apply_to_structure`).
- **SIESTA**: the deck already states the labels, channels and customized
  rows (its atom-metadata block) and the box (its engine-offset block), in
  the deck's held-first order; the job's last step builds the structure
  from them and the reference geometry, puts it back in the user order
  through the recorded order (§ 5.2), and takes from the `vibration` block
  **only what no block carries** — the title, the identity columns and the
  notes. Nothing is stated twice in the deck. **Checked**: the atoms
  outside `FC.First … FC.Last`, mapped back, are the structure's two held
  labels' union — a deck whose two statements of the held set disagree is
  refused by the job's last step.

What each bundle carries for this is its member list, gathered by one rule
and never listed by hand
([`configuration.md`](?doc=configuration.md) § 2.3, *What ships beside a
job*).

#### 2. One home for each fact

| fact | where the result states it |
|---|---|
| the structure | `structure`, whole (part 1 above) — its elements, coordinates, labels and box |
| the held atoms | the structure's two held labels together (`Structure.held_atoms(for_spectrum=True)`), once the structure is stated; **`frozen_atom_idxs` until then** — a PySCF result written before any geometry exists (below) states its held atoms as this list. The held set is stated, never derived from a count |
| `n_atoms_total` · `free_atom_idxs` · `n_atoms_in_hessian` · `hessian_scope` | **stated and checked** (§ 6.7): the structure's atom count; the complement of its held atoms (both held labels) in ascending order — the order of every mode's eigenvector rows; the count of free atoms on the reduced route; `free` when atoms are held. A file whose stated value disagrees with its structure is refused |
| the masses | `equilibrium.masses_amu`, beside the structure (part 1 above) |

A PySCF result's first writes come before any geometry exists (§ 4.9):
`structure` appears with the first write that knows the geometry the
Hessian is taken at, `equilibrium.masses_amu` with it (§ 6.7), and the
checked values are checked from then on; what such a file states of its
held atoms meanwhile is § 6.2's `frozen_atom_idxs` row.

#### 3. The sweep compares the structures

§ 5.9's *one geometry* is a comparison of what each stage's result states:
the same elements in the same order, and every atom within **10⁻⁶ Å** of
the reference stage's — the structure's one rule of two places
(`structure.SAME_PLACE_ANG`, measured by `structure.farthest_apart`), which
only absorbs the two files' float formatting, since a later stage that took
the first stage's relaxation over agrees exactly. What is refused, and the way out, is § 5.9's. (The sweep is
SIESTA's alone: PySCF's second derivatives are analytic.)

#### 4. A frame set cites one file

§ 5.10 ③'s maker reads the result alone — the base structure with its
labels and box, the masses, the modes. The set's `vibration_result_sha256`
row, the sha256 of the result's JSON bytes, says which file it was made from; like
every row of a frame set it is the maker's, carried and shown, and no
calculation compares it ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
§ 5.1; [`model/structure.md`](?doc=model/structure.md) § 2.2f).

#### 5. The data file — `<label>.spectra.nc`

**The same result, as structured data**: NetCDF-4 — one of the data-file
framework's files ([`model/datafiles.md`](?doc=model/datafiles.md): each
variable stating itself, the one writer, the one door; every group,
variable and attribute it holds, with what each is: [`model/datafiles.md`](?doc=model/datafiles.md) § 9.2) — written by the result's one writer
(`write_spectra_payload`) at every write, from the payload the JSON is written
from — one source, two files, both through `persist`'s one atomic writer (a
temporary beside each, then a rename): no writer of its own writes the
result file. The `.nc` states the sha256
of the JSON bytes written with it, which ties each to its pair at every
phase's rewrite. The JSON stays the result a person reads and the Results tab
loads (§ 6.8). Either file is the result to molbuilder's one reader of a
vibration result, `sidecars.spectra.read_vibration_result` — so
`postprocess.vibration`, `infrared_view` and `raman_view` take the `.nc` as
they take the JSON (§ 6.11, part 6), `v.result_sha256` the JSON's either way —
and the `.nc` gives its atom index map (`model/overview.md` § 2.2b), as a
person's script reads it.
The NetCDF is for analysis and for loading a large result fast —
`xarray.load_dataset(path, group="modes")`: read whole and the file closed,
so a molbuilder read of the same file in the same kernel is never refused
(one handle at a time, [`model/datafiles.md`](?doc=model/datafiles.md) § 4).

Every axis is a coordinate of its own name, each a row of
[`model/datafiles.md`](?doc=model/datafiles.md) § 2a, so a reader selects by
value — `.sel(mode=7)`, `.sel(temperature_k=298.15)`.

Every group states its title, and every number its unit
([`model/datafiles.md`](?doc=model/datafiles.md) § 2b–2c): the canonical
eigenvector in `amu^-1/2`, the dipole change in `D/(angstrom amu^1/2)`.

The data file's version is `molbuilder/spectra-data@15`; its reader reads
every version from the floor, molbuilder 2.72.3, key by key, and refuses one
below it with its way on, *run the vibration again*
([`model/datafiles.md`](?doc=model/datafiles.md) § 9.0.7).

**The atoms are listed by user index, and the file says so**
*([`model/overview.md`](?doc=model/overview.md) § 2.2b)*: `/structure`
carries the atom index map — each atom's user index and engine index, the
engine index being its place in the decks' order (held atoms first on
SIESTA; the user order on PySCF, which sorts nothing). The SIESTA job's last
step makes it from the deck's order record and hands it to the one writer
with the atoms; `free_atom` counts by user index, and says so. The JSON
states the same map, `atom_index_map`, at its top.

**The structure has one serialiser**: `/structure` holds the arrays an
analysis reaches for and `Structure.to_dict(view=False)` whole, as JSON text
— never a second encoding of the labels, channels or `info` by hand
([`model/structure.md`](?doc=model/structure.md) § 2.1), so a field the
structure gains later reaches the `.nc` with no edit here. **What was not
computed says so once**, as in the JSON: a fill value where the JSON has
`null`, and the phase and route attributes that already state what ran
(§ 6.5). **Every variable states its unit, meaning, definition and kind**
(given, raw, derived), and **the result's keys are one table**
(`spectra/result_keys.py`): a key the file's tables do not know is refused
by name when written — a fact the writer thinks it saved and the file would
drop — and the data file checks, as it loads, that its tables hold every
key a writer states. How a file states itself, how `null`, a boolean, an
empty list and a nested dict are written so the round trip is exact, and
the machinery both data files share, are the data-file framework's
([`model/datafiles.md`](?doc=model/datafiles.md) § 2–§ 3a). **Read back,
the NetCDF gives the payload the JSON holds**, and that round trip is the
file's test.

#### 6. Where it is written, and what that needs

Both files are written **by the job**, beside each other in the run's
folder: a run is not written into after it ends
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.5),
so nothing on this machine adds the NetCDF later. The writer needs `netCDF4`
in every job environment that writes a result, and each lists it in its
recipe — `molbuilder-pySCF`, `molbuilder-siesta` and `molbuilder-siesta-gpu`
(`envs/recipes.py`) — and checks it when it is installed or checked: the
PySCF environment's self-test imports numpy, pyscf, geomeTRIC and netCDF4,
the SIESTA environments' import numpy and netCDF4 before
`siesta --version`. **A job is stopped early, never after the expensive
part**: the PySCF script writes its first result before any heavy work
(§ 4.9), and the SIESTA job's `loads` check (§ 5.5) imports the finish with
numpy and `netCDF4` before the force-constant run starts. The bundles carry
`netCDF4` beside numpy by their rule
([`configuration.md`](?doc=configuration.md) § 2.3; § 7's I23).

**Registered** where every file molbuilder writes is: `runfiles.WRITTEN`'s
`.spectra.nc` row, § 6.9's table and `execution/job-contracts.md` § 6.1.

### 6.11 The vibration record — every per-mode quantity in the file, from one module

Every number a harmonic mode carries — stored in the result, or computed
when a person asks — comes from one module, `vibration`, and a script
reaches it all through one call, `postprocess.vibration` (part 6 below).
Each is defined with its theory, and validated against it in tests
(part 7). The theory is
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b; the rules set for the record are part 9 below. This section's parts
are numbered 1 to 9; inside it, "part 3" is its own part 3, and "§ 3" the
chapter's § 3.

#### 1. What the file holds, and what is a view

The result states, per mode, what the engine gave and what § 6.6 derives
from it: the frequency, both eigenvector forms, the strengths, the dipole
change and, on PySCF, the polarizability change, the activity classes, the zero-point amplitude $Q_{\mathrm{zp}}$ and
displacement, each free atom's share of the motion, the largest
zero-point move, the reduced mass and force constant, and each mode's spread
and mean quanta at the modes' own temperatures (part 3) — and, on PySCF, the
probe's node record (part 4): the orbital and SCF energies at the nodes of each
probed mode's thermal state, the nodes and weights, the levels' average over
the state and its shift. It states the force constants the modes
were diagonalised from (`hessian_eh_per_bohr2`, § 6.2), so the modes are
checked against them on read (§ 6.6), and the modes at other masses — an
isotope — are a view (part 6). Beside the modes it states their
degenerate sets (`degenerate_sets`, § 4.5), a table of their own, checked
on read against the structure and the modes; a set turned
(`with_set_turned`) and two calculations' modes aligned (`aligned_to`) are
views (part 6).

**Each per-mode quantity, where it is derived, and whether the file stores
it**:

| quantity | where it is derived | stored |
|---|---|---|
| the modes at other masses — every frequency and canonical eigenvector, and every quantity below derived from them | `Vibration.with_masses`, the one harmonic path (§ 4.5) on the result's force constants at the masses a person gives (part 6) | no — a view; the force constants it is diagonalised from are stored (part 3) |
| each free atom's share of a mode's motion, $m_A\lvert L_A\rvert^2/\sum_B m_B\lvert L_B\rvert^2$, and its sums by element, label or region | `vibration.motion_shares_of`, written by both engines; the element shares summed at load | per atom (part 3) |
| the largest single-atom zero-point move, $\max_A\lvert u_{\mathrm{zp},A}\rvert$ | `vibration.largest_zero_point_move_ang`, written by both engines; the page's *Write frame set…* dialog reads it | yes (part 3) |
| a mode's spread $\sigma(T) = Q_{\mathrm{zp}}\sqrt{\coth(\hbar\omega/2k_BT)}$ and mean quanta $n(T)$ | `vibration.thermal_row`, written by both engines; `vibration`, at load for the temperature the tab asks | at the modes' own temperatures (part 3); at another, no — a view |
| a frame set's outermost move for a rule, in any state; the probe's at its nodes | `vibration.outermost_move_ang` (its one formula, `ModeDistribution.outermost_move` at a state's own rule, `Probe.largest_move_ang` at the nodes), asked by the motion toolkit (`vibration_frames.outermost_move_of`), the load door's readout for a state (`vibration_frames.readout`) and the PySCF script as it probes | in the frame set's own record only |
| the distribution of a mode's coordinate in any state — a chain of steps or a distribution bound to the mode | `vibration.Mode.bind` on the generic tools ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2), asked through `postprocess.vibration` (part 6) | no — a view |
| each atom's move for a mode coordinate the person gives | `vibration.Mode.displacement`, and the coordinate back (`coordinate`), through `postprocess.vibration` (part 6) | no — a view |
| the probe's nodes and weights, the levels' average over the state and its shift | `vibration.probe_rule`, `vibration.probe_average`, written by the PySCF deck through `spectra.derived` | **yes**, PySCF, the probed modes (part 4), checked on read |
| the probe's marks — `degenerate`, `reordered`, `noise` — a decision, its rule part of the file's definition | `vibration.probe_marks`, written by the PySCF deck through `spectra.derived` | **yes**, checked on read |
| the probe's slope $\partial\varepsilon/\partial Q$, the coupling $g_\nu$, the Huang–Rhys factor, the even part's share, the harmonicity, the noise ratio, the gap and its shift, the largest move at the outer nodes, each bond's straight-line stretch at the outer nodes; the average and shift as a level's, blank beside a mark that says they are not | `vibration.Probe` (`m.probe`, part 6), served by the load door (`modes[].probe`) but each bond's straight-line stretch — the load serves no bond's numbers, the bond check's line in the probe's `said` | no — views |
| the bonds a mode can move (the vibration's bond rule, `chemistry.bonds_of`), each bond's change per unit $Q$ ($s$), its r.m.s. stretch at a temperature and its zero-point width; at a frame or a node, each bond's change split into its first-order part and its straight-line stretch, and the sentence where a straight-line stretch exceeds its bond's width — each defined in [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4.1 (§ 5.10 ①) | `vibration` — `Vibration.bonds`, `bond_zero_point_widths_ang`, `bond_stretches_of` (the one per-bond rule) and `bond_rates` (its first-order part), `BondStretches`; asked by a mode's own set, a snapshot set, the probe, the motion toolkit's readout and writer ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4.1) — a script's numbers; the load serves the lines, never the numbers (the user, 2026-12-02) | no — views |

#### 2. One module, `vibration`, built on the oscillator's mechanics

`molbuilder/vibration.py` owns **every per-mode quantity of a harmonic
mode**. One oscillator's mechanics — the zero-point amplitude, the mean
quanta and the spreads — are defined once in `molbuilder/oscillator.py`
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1),
which `vibration` builds on. `vibration` is the one module the result's
writers, the reader's check (§ 6.7), the load, the motion toolkit, the
probe and `postprocess` ask for the rest:

- the zero-point displacement, each atom's share of the motion and its sums
  by any grouping, the reduced mass and force constant, and a mode's row of
  spreads;
- the one view a person computes with, `Vibration` and its `Mode`s
  (part 6);
- the mode's geometry — `mode_over_atoms`, `largest_move` and the atom it
  is (`most_moving_atom`), the outermost move of a set of coordinates
  (`outermost_move_ang`) and the probe's sentence of it
  (`outer_nodes_words`), `q_for_largest_move`, `atom_moves`, `displaced`
  over one mode, `Vibration.displaced({...})` over several at once, and
  `coordinate_of`;
- a state of the generic tools bound to a mode (`Mode.bind`): its draws on
  the mode's own random stream, its frames as geometries, and the weights
  of frames placed elsewhere (`weights_of_frames`);
- the molecule's motion and its snapshots (`Motion`, `Snapshots`);
- the probe's derivations (part 4 below);
- what a straight line does to each bond — its first-order change, its
  straight-line stretch and the bond's zero-point width (`bond_stretches_of`,
  `bond_rates`, `BondStretches`; § 5.10 ①) — over the bonds its caller
  hands it. **Which atoms are bonded is `chemistry`'s rule**
  (`chemistry.bonds_of`), found on the host where the result is read and
  given to the `Vibration` as `bonds`, so no table of radii travels beside
  a job.

The activity classes stay `spectra.activity`'s — a spectroscopic decision,
not a mechanical quantity. `vibration` travels in both bundles with numpy;
the masses it weighs by are the record's — or those `with_masses` gives
(part 6), its modes then diagonalised again through the one harmonic path,
`spectra.normal_modes`, which travels beside it. Each quantity's name is
part 5's; its definition and what it depends on, part 3's and § 6.3's. The
page computes none of them: it draws what the record states, and asks the
load for a temperature or a state the record does not hold.

**One rule for each:**

- **the displaced geometry**, $R_0 + Q\,L$ (`vibration.displaced`), the
  PySCF probe's nodes included — the animation's drawn frames stay its own;
- **"the largest move"**, the length of the atom's displacement vector (the
  display form keeps its component scale for drawing alone) — per unit $Q$
  `largest_move`, its atom `most_moving_atom`;
- **the outermost move**, $\lvert q_{\mathrm{out}}\rvert\max_A\lvert
  L_A\rvert$ over a set of coordinates (`vibration.outermost_move_ang`):
  a state's frames', the probe's nodes', the PySCF script's as it probes
  ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4);
- **the thermal occupation** $n(T)$ (`oscillator.bose_einstein_mean_quanta`,
  which the thermochemistry's sums ask too);
- **$Q_{\mathrm{zp}}$**, worked out from the frequency by one function
  (`oscillator.zero_point_amplitude_amu12_ang`), written beside it in the
  record and checked on read (§ 6.6);
- **the imaginary flag** (`vibration.is_imaginary`): a mode is imaginary
  where its wavenumber is negative, $\tilde\nu < 0$ — the sign every route
  carries a frequency in, $\omega = \operatorname{sign}(\lambda)\sqrt{\lvert\lambda\rvert}$
  of the mass-weighted Hessian's eigenvalue — so a zero frequency is not
  imaginary; such a mode, like an imaginary one, has no positive frequency,
  so no zero-point amplitude and no harmonic state, refused in one wording
  for both, the mode named at its frequency — *mode 1, at -120 cm⁻¹, has
  no positive frequency (imaginary, or zero)* (part 6). The modes' one
  assembly both routes call (`results.result_modes`, § 4.5) asks it for
  each mode's `has_imag`; the
  result's derived values (`spectra/derived.py`, § 6.6) for every value
  they derive from a mode's frequency — `has_imag` checked on read, the
  real modes a strength's verdict is taken against, the zero-point values
  and the `modes_thermal` rows; the data file's reader
  (`spectra/datafile.py`) for an imaginary mode's thermal row, `null`;
  `Vibration.with_masses` for each mode at other masses (part 6); and a
  probe's views for a mode set at another frequency (part 4);
- **the projection of a derivative onto a mode**
  (`vibration.projected_on_mode`),
  $\partial X/\partial Q = \sum_k (\partial X/\partial R_k)\cdot L_k$:
  $\partial X/\partial R_k$ the quantity's derivative with respect to free
  atom $k$'s $x$, $y$, $z$ — a number, a vector or a tensor per coordinate —
  and $L_k$ that atom's row of the mode's canonical pattern, per amu½, so
  the change is per amu½·Å. The PySCF script asks it for the infrared
  ($d\mu/dQ$) and the Raman ($d\alpha/dQ$, § 4.6), and the free atoms'
  infrared view for its $\partial\mu/\partial Q$ and $\partial q/\partial Q$
  from SIESTA's charges (§ 5.10 ②). **SIESTA's Raman is not this
  projection**: its $\partial\alpha/\partial Q$ is a central difference of
  the polarizability along the mode itself,
  $[\alpha(+\delta Q) - \alpha(-\delta Q)]/2\delta Q$, from the optical
  calls at $\pm\delta Q$ (§ 5.11, part 10).

Both rules on the carried methanol (§ 0): the sign rule at a negative, a
zero and a positive wavenumber; and the projection of a quantity known on
paper — the C–O bond's length, whose derivative is the unit vector along the
bond on C and its opposite on O — onto the C–O stretch, which gives the
bond's change per unit $Q$, $s$, the bond check states (§ 5.10 ①) — its
sign the mode's, which § 4.5's rule fixes:

```python
>>> import numpy as np
>>> from molbuilder.postprocess import vibration
>>> from molbuilder.vibration import is_imaginary, projected_on_mode
>>> is_imaginary(-12.5), is_imaginary(0.0), is_imaginary(338.09)
(True, False, False)
>>> v = vibration("methanol/01_freq/run-0")
>>> r = v.positions_ang                              # C is atom 0, O atom 1
>>> e = (r[0] - r[1]) / np.linalg.norm(r[0] - r[1])  # the unit vector from O to C
>>> dR = np.zeros((6, 3)); dR[0], dR[1] = e, -e      # d|R_C - R_O| / dR_k, each atom's x, y, z
>>> m = v.mode(3)                                    # the C–O stretch
>>> round(float(projected_on_mode(dR, m.eigenvector_canonical_over_atoms_per_amu12)), 4)
0.3352
>>> round(float(m.bond_change_per_q_per_amu12[0]), 4)   # C–O's s, its change per unit Q, as the bond check states it
0.3352
```

**Who asks it for what**:

- the thermochemistry's sums take the occupation from `oscillator`;
- `spectra/derived.py` states the derived values a result carries — the
  record of part 3, their mechanics the module's (§ 6.6) — and the probe's
  rule, its record's derived values and its views (part 4);
- a frame set's re-average asks the module's `weights_of_frames` through
  the motion toolkit's `weights_for_set`
  ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 7);
- the motion toolkit and the load door ask the outermost move at a
  state's rule, `ModeDistribution.outermost_move`; it, the probe's views
  and the PySCF script ask its one formula, `outermost_move_ang`
  ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4).

What a state means for a mode before its set is written — a frame set's
numbers, not a mode's mechanics — is the motion toolkit's
(`vibration_frames.readout`,
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6).

#### 3. The per-mode record

| quantity | unit | definition | depends on | stored |
|---|---|---|---|---|
| **the force constants**, `hessian_eh_per_bohr2` (part 9, item 3) | Eh/bohr² | § 6.2: the free–free block of the Hessian each route handed the one harmonic path (§ 4.5) | — | **yes**, (free atom, axis, free atom, axis) |
| frequency, `has_imag`, both eigenvectors, strengths, $d\mu/dQ$, and on PySCF $d\alpha/dQ$ | as § 6.3 | the engine's, § 6.4; the frequency and canonical eigenvector the force constants' at the result's masses | the masses | yes; the modes checked against the force constants on read (§ 6.6) |
| activity classes | — | § 6.6 | — | yes |
| **the degenerate sets**, `degenerate_sets` — the modes of one frequency, each set's mean frequency and spread | 1, cm⁻¹ | § 4.5: the structure's operations and the modes they mix | the structure, its labels and masses | **yes**, a table of their own beside the modes, checked on read (§ 6.6) |
| $Q_{\mathrm{zp}}$, $u_{\mathrm{zp}}$ | amu½·Å, Å | § 6.3; [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b.1 | — | yes |
| **each free atom's share of the motion**, `motion_share`, per atom | 1 | § 6.3; per atom, so the shares by element, by species label and by region are its sums, on request (part 6), each atom's element its species label's name (`Structure.chemical_symbols`), which prep has made an element | — | **yes**, (mode, free_atom), derived and checked on read |
| **largest zero-point move**, `largest_zero_point_move_ang` | Å | § 6.3: the length of the atom's move that is longest; for an imaginary mode `null` in the JSON (whose writer refuses a number that is not finite) and NaN in the data file, as $Q_{\mathrm{zp}}$ is | — | **yes**, derived and checked |
| **reduced mass** `reduced_mass_amu` and **force constant** `force_constant_mdyn_per_ang` | amu, mdyn/Å | § 6.3, by Gaussian's convention [Ochterski1999] — what Gaussian prints beside every frequency, so a person compares with it directly: $k = \mu\,\omega^2$, $5.8918\times10^{-7}$ mdyn/Å per amu·cm⁻². For H₂'s stretch $\mu$ is 1.008 amu, the atom's own mass, by this convention, and $k$ twice the bond's spring constant. An imaginary mode's $k$ is positive, $\mu\lvert\omega\rvert^2$, as Gaussian prints it (a transition state's Gaussian 16 log among GoodVibes' examples: +0.3210 mdyn/Å at −426.41 cm⁻¹, $\mu$ 2.9965 amu), `has_imag` saying the mode is imaginary; both `null` for a mode with no motion | — | **yes**, derived and checked |
| **spread** `thermal_spread_amu12_ang` and **mean quanta** `mean_quanta` | amu½·Å, 1 | [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2, § 2a; an imaginary mode's `null` in the JSON and NaN in the data file — a state it does not have | **the modes' temperatures** — the list § 6.6 states (0 K and the low ones, then the thermochemistry's grid, and the record's temperature); a file keeps its own list | **yes**, (mode, temperature) |
| a state's distribution, its moments and frames; each atom's move at a coordinate; the spread at another temperature | — | [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b | the person's choice | **no** — a view asked with its inputs, derived by the same module; a frame set's outermost move is the motion toolkit's view ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4) |
| the free atoms' infrared at a direction; the Raman at a laser | — | § 5.11 | the person's choice | **no** — views asked with their inputs, `spectra.infrared`'s and `spectra.raman`'s |
| every row above at other masses — the modes, $Q_{\mathrm{zp}}$, $u_{\mathrm{zp}}$, the shares, the largest move, the reduced mass and force constant, the spreads and quanta | as above | the one harmonic path on the force constants at the masses given, each row then by its own definition (part 6) | the masses a person gives | **no** — a view, `v.with_masses`; the probe's record stays the run's modes' (part 6) |
| the probe's node energies, nodes, weights, average and shift, each orbital's match and mark (part 4) | — | part 4 | the probe's state | **yes**, PySCF, the probed modes; its slope, $g_\nu$, $S$ and checks a view, the average and shift blank there beside `degenerate` or `reordered` |

A derived value is written beside what it comes from and checked on read,
as § 6.6 rules.

#### 4. The probe, at the nodes of each mode's thermal state

**One rule places the nodes — the rule a mode's own frame set is written
by**: the probe computes at the Gauss–Hermite nodes of the mode's thermal
state at the temperature the person states, `probe_temperature_K` — three
by default, five or seven on request, `probe_nodes` (the counts a mode's
frame set offers too, one list: `vibration.OFFERED_NODES`) — the same nodes
a mode's own thermal frame set is written at (§ 5.10 ③), never a fixed
window of push lengths. The rule is
`vibration.probe_rule(frequency_cm1, state, nodes)`:
the state (`oscillator_state.thermal(temperature_k=T)`) placed on the
oscillator of the mode's frequency, its distribution of $Q$ in amu½·Å,
its Gauss rule made exactly symmetric and put in the set's order —
$(0, +q_1, -q_1, +q_2, -q_2, \dots)$, node 0 the equilibrium — as a mode's
own frame set's (`ModeDistribution.frames`). Each mode is pushed by its own
spread, a soft mode further than a stiff one, so no length in Å is right or
wrong for every mode. The nodes, their weights and how far beyond them a
state reaches are
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.1; what the probe's numbers mean is its § 5.6.

**An imaginary mode the selection includes** — `all` with no lower bound,
a negative minimum, or an explicit list (`spectra/selection.py`) — is probed
at the spread $|\omega|$ gives, its state placed on the oscillator of
$|\tilde\nu|$, and the run's output says so: nothing the person asked is
dropped. Its slope is stated, and its coupling, Huang–Rhys factor and
harmonicity are `null` — an unstable mode has no harmonic width or energy.

**The largest atom move at the outer nodes is stated** with the probe —
a frame set's outermost move, by its one formula
(`vibration.outermost_move_ang`,
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4),
in one sentence the views and the PySCF script both say
(`vibration.outer_nodes_words`): *the outer nodes move an atom by at most
0.0575 Å*. **The probe suits modes stiff against $k_BT$**, where each node is a small,
nearly straight move; a soft mode's nodes reach far, along a straight line
where the motion turns. **So each bond's change at the nodes is stated** by
the bond check of § 5.10 ① (`p.bond_stretches`; the check is
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4.1,
its numbers on the carried methanol's torsion
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.6's): the probe's `said` gives the largest straight-line stretch
against its bond's width in one line, and says where the nodes leave the
harmonic picture; a script reads each bond's straight-line stretch at the
outer nodes (`p.outer_straight_line_stretch_ang`, one per bond of
`v.bonds`) — the load serves the line, not the numbers. The bonds' widths
are the vibration's own, at its frequency scale where it has one, while
the nodes stay where the run placed them. On a
soft mode the harmonicity below reads the energy the straight-line nodes
cost against the harmonic one, which a stretched bond raises above 1: said
with the numbers, never refused.

**An SCF that fails at a node — not converged, or stopped with an error — is
recorded as failed and said**, and the other nodes and modes go on (§ 4.8):
its orbital energies, its SCF energy and its orbital matches are `null` —
the record's shape of a failed node — and every number across the nodes,
the average and the shift among them, is `null` beside it, each view saying
which node failed.

**The numbers.** From the SCFs at the nodes — orbital energies
$\varepsilon_j$ per orbital of the window, SCF energies $E_j$, at the nodes
$Q_j$ with weights $w_j$ — follow these numbers, each **an estimate from
those points, named so**; the record holds the average and its shift, and
the rest are views:

| number | definition ($Q_\pm$ the outermost pair of nodes; for three nodes, the pair beside $Q_0 = 0$) | unit |
|---|---|---|
| the level's average over the state | $\langle\varepsilon\rangle = \sum_j w_j\,\varepsilon_j$ — exact for a response polynomial to degree $2m-1$ ($m$ nodes): degree 5 for three | Eh |
| its shift | $\langle\varepsilon\rangle - \varepsilon_0$ | Eh |
| the slope $\partial\varepsilon/\partial Q$ | $\sum_j w_j\varepsilon_jQ_j\big/\sum_j w_jQ_j^2$ — for three nodes $(\varepsilon_+ - \varepsilon_-)/(2Q_+)$ | Eh/(amu½·Å) |
| the coupling $g_\nu$ | slope $\times\,Q_{\mathrm{zp}}$ | Eh |
| the Huang–Rhys factor $S$ | $(g_\nu/\hbar\omega)^2$ | 1 |
| the even part's share | $\lvert\varepsilon_+ + \varepsilon_- - 2\varepsilon_0\rvert/\lvert\varepsilon_+ - \varepsilon_-\rvert$ at the outermost pair; `null` where the two sides differ by no more than the SCF's noise (the `noise` mark) | 1 |
| the mode's harmonicity | $\bigl(\sum_j w_j E_j - E_0\bigr)/(\tfrac12\omega^2\sigma^2)$, $\sigma^2 = \sum_j w_jQ_j^2$ — 1 for a harmonic mode where the probe's SCF is the Hessian's own model, which it is not on the reduced route (its Hessian taken without density fitting, § 4.4) | 1 |
| the noise ratio | $\lvert\varepsilon_+ - \varepsilon_-\rvert$ at the outermost pair over the SCF's orbital-gradient tolerance, `scf_conv_tol_grad` — PySCF's $\sqrt{\texttt{scf\_conv\_tol}}$ where none is set; the record states both tolerances, so the check is made again on read | 1 |

What each means physically, the terms it leaves out and the runs that
measured it are [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.6.

**The marks — what the numbers do not claim.** The orbitals at each node
are the window around that geometry's own HOMO, ordered by energy, so a
degenerate level a mode splits, two levels crossing inside the push, or a
level whose two sides do not differ beyond the SCF's noise give a slope, a
share or a shift that is not the level's (measured on the carried
methanol's C–O stretch, whose LUMO+2 and LUMO+3 cross between its nodes:
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.6). Each orbital of the
window carries **one mark or none** (`vibration.probe_marks`), the first
that holds:

1. `degenerate` — at the equilibrium it lies within the SCF's noise
   (`scf_conv_tol_grad`) of a neighbour in the window;
2. `reordered` — at some node it overlaps most an equilibrium orbital other
   than itself (`orbital_match`: each window orbital's equilibrium partner,
   by the largest $\lvert C_0^{\mathsf T}S(R_0,R_j)\,C_j\rvert$ over every
   equilibrium orbital, its place in the window, `null` outside it);
3. `noise` — its outer two sides differ by no more than the SCF's noise.

Beside `degenerate` or `reordered`, the views leave the level's slope,
coupling, Huang–Rhys factor, even part's share, average and shift blank —
and the gap's shift, where the level is the HOMO or the LUMO. The record
keeps the level's energies at the nodes, and the average and shift the
weights give. Beside `noise`, the level's even part's share is `null` and
its slope stated: a slope that is zero by symmetry — a mode
that is not totally symmetric against a level that is not degenerate — is
**expected, not noise**, and a symmetric system's antisymmetric modes give
the record's noise floor. **The marks are a decision, so their rule is part
of the file's definition**, as the activity class's is (§ 6.6). The noise
ratio, the share and the harmonicity are information, never a refusal or a
fixed range.

**What the record holds** (part 9, item 5): what the weights alone give — the
state, the nodes and their weights, the energies at the nodes, each
orbital's match, $\langle\varepsilon\rangle$ and its shift, the marks and the
two tolerances. The nodes and the weights (from the frequency, the state
and the node count), the average, the shift and the marks are derived —
written beside what they come from by the one derivation
(`spectra.derived`, which asks `vibration`) and checked on read (§ 6.6). The
slope, $g_\nu$, $S$, the even part's share, the harmonicity, the noise ratio,
the gap and its shift and the largest move are derived *across* the nodes,
so they are views (`m.probe`, part 6), computed on request with the marks
above: a number derived across the nodes, stored beside the measured ones,
would read as one of them and mislead
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 8). The page shows them as the load derives them.

**A probed mode at another frequency keeps the run's nodes.** A mode set
at a measured frequency (`m.with_frequency(f)`) or a scaled one
(`v.with_frequency_scale(f)`) has its probe still, and the views take the
result's own frequency — the one the nodes were placed by: its magnitude
for $Q_{\mathrm{zp}}$, $\hbar\omega$ and the coupling, its sign for the
imaginary flag (`vibration.is_imaginary`, part 2) — so a mode the run
found imaginary stays without a coupling at any frequency it is set to.

**Another temperature, after the run** (part 9, item 6):
`m.probe.at(temperature_k=T)` re-weights the same node energies for the
thermal state at $T$ by the toolkit's one rule for frames placed elsewhere
(`vibration.weights_of_frames`, in the nodes' words, `noun="node"`;
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.4) — the average, the shift,
the slope and the harmonicity at the new weights — and says the share of
that state's motion beyond the outer nodes, and, for three nodes, that they
are blind to the state's shape. The temperature is the call's one argument,
always named; `m.probe` itself holds the record's own weights, and `.at` at
the record's temperature gives them back.

**On the carried methanol** (§ 0), every mode probed at 300 K with three
nodes: the C–O stretch's nodes and weights; its HOMO's average, shift and
slope, the coupling and the Huang–Rhys factor (the slope's and the
coupling's sign the mode's, which § 4.5's rule fixes); a harmonicity near 1 and two
levels marked `reordered`; what is said of it; its node energies weighted
again for 600 K, with the share of that state beyond the nodes said; and
the soft torsion, whose harmonicity of 4.79 and stretched O–H say its
nodes are outside the harmonic picture:

```python
>>> from molbuilder.postprocess import vibration
>>> v = vibration("methanol/01_freq/run-0")
>>> p = v.mode(3).probe                      # the C–O stretch, probed at 300 K
>>> p.temperature_k, [round(q, 4) for q in p.q_amu12_ang], [round(float(w), 4) for w in p.weights]
(300.0, [0.0, 0.2147, -0.2147], [0.6667, 0.1667, 0.1667])
>>> h = p.homo_index_in_window               # the window's HOMO
>>> round(p.average_eh[h], 6), round(p.shift_eh[h], 6), round(p.slope_eh_per_amu12_ang[h], 5)
(-0.267197, 0.000319, -0.01362)
>>> round(p.coupling_eh[h], 6), round(p.huang_rhys[h], 4)
(-0.00168, 0.1107)
>>> round(p.harmonicity, 4), p.marks
(1.0124, [None, None, None, None, None, None, None, None, 'reordered', 'reordered', None, None])
>>> p.said
('the outer nodes move an atom by at most 0.0575 Å', "the straight-line move of mode 3 stretches C–H (atom indices 0 (C), 2 (H)) by 0.0015 Å beyond its first-order change at node 2 of 3, 0.02 times that bond's zero-point width (0.0765 Å)")
>>> warm = p.at(temperature_k=600.0)         # the same node energies, weighted for 600 K
>>> [round(float(w), 4) for w in warm.weights], warm.said[0]
([0.6201, 0.1899, 0.1899], "10.5 % of the state's motion lies beyond the outermost nodes (q from -0.2147 to +0.2147 amu½·Å), averaged by values the nodes never computed")
>>> t = v.mode(1).probe                      # the soft torsion turning the hydroxyl H
>>> round(t.harmonicity, 2), t.said[1]
(4.79, "the straight-line move of mode 1 stretches O–H (atom indices 1 (O), 5 (H)) by 0.0929 Å beyond its first-order change at node 2 of 3, 1.36 times that bond's zero-point width (0.0682 Å): more than that width, so the nodes leave the harmonic picture there, in 2 of 3 nodes")
```

#### 5. The data files and the reader

The JSON's keys are § 6.2 and § 6.3's. The data file
([`model/datafiles.md`](?doc=model/datafiles.md) § 9.2, where every
variable's row is) holds:

- the per-mode values in `/modes`, on the axes it has — `motion_share` over
  (`mode`, `free_atom`), no new axis;
- the block in a child group, `/modes/thermal`, over its own `temperature_k`
  axis: `thermal_spread_amu12_ang` and `mean_quanta` over (`mode`,
  `temperature_k`), the `mode` coordinate repeated, since a group states its
  own axes ([`model/datafiles.md`](?doc=model/datafiles.md) § 3);
- **the force constants**, `/modes`' `hessian_eh_per_bohr2` over
  (`free_atom`, `xyz`, `force_free_atom`, `force_xyz`): its rows the
  coordinate moved, on the axes the eigenvectors run over, its columns two
  axes of their own — the free atom the force acts on and the force's
  component, $H_{a\alpha,b\beta} = -\partial F_{b\beta}/\partial R_{a\alpha}$
  — because a variable never runs over one axis twice
  ([`model/datafiles.md`](?doc=model/datafiles.md) § 2a says why).

A group of its own, so the probe's group, `/modes/electronic_structure`,
inherits no temperature axis, and no axis named `element` shadows
`/structure`'s per-atom element ([`model/datafiles.md`](?doc=model/datafiles.md)
§ 2a, rule 1). Each states its unit, meaning, definition and kind through the
file's one variable table (`spectra/datafile.py`); each quantity goes by one
name as the JSON key and the `postprocess.vibration` field, and by the same
as the `.nc` variable but where a variable's row there names the JSON key
beside it ([`model/datafiles.md`](?doc=model/datafiles.md) § 9.2: the
probe's `total_energy_eh` and `mo_energy_eh`, keyed `scf_energies_eh` and
`mo_energies_eh`, and its two tolerances). **The probe's layout** is the node record's
(part 4): in the JSON `electronic_structure.{state, q_amu12_ang, weights,
mo_energies_eh, scf_energies_eh, orbital_match, homo_index_in_window,
average_eh, shift_eh, marks, scf_conv_tol, scf_conv_tol_grad}` — `state` the
state's record (`ModeDistribution.to_record`'s shape: the chain, its
temperature and where it came from), the nodes and weights in the set's
order, the energies and matches by node, then orbital, node 0 the
equilibrium's, a failed node's rows `null`; the average, the shift and the
marks one per orbital of the window, a mark `null` where none holds — and in
`/modes/electronic_structure` a `node` axis beside `probed_mode` and
`window`, the state as JSON text per probed mode. The reader refuses a stored
derived value that disagrees with its derivation (§ 6.7). **The writer refuses a mode,
probe or `modes_thermal` key it has no variable for** (§ 6.10, part 5).

#### 6. Reading it, and computing with it — `postprocess.vibration`

**This section owns the record-level API** — what `v = vibration(path)`
and each of its modes answer. What the motion toolkit adds on top — a
mode's state and its frames (`m.bind`), the molecule's motion and its
snapshots (`v.motion`), frame sets written and read — is
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2–§ 5,
and its generic tools (`states`, `dist`, `oscillator`, `sampling`) § 9.1
there.

**What it reads.** `vibration(path)` takes a folder of the vibration
calculation — its run's, or another, read as the run it names — or either
result file — `<label>.spectra.json` or `<label>.spectra.nc`, one answer.
A folder is read through the motion toolkit's run door
(`vibration_frames.vibration_of_run`) as the run it names — a folder inside
a run, that run; a stage's folder, its newest run; the calculation's, its
first stage's newest — which adds the run, the result's sha256 and frame 0's
relaxation record, and says which run it read in `v.said` where the folder
named is not the run's own (*read CO2/01_freq/run-0, the stage's newest
run*), and first in what reading that run refuses; a result file is read
through the result's one reader (`sidecars.spectra.read_vibration_result`),
`v.said` empty. One rule tells the forms apart and finds the run a folder
names (`vibration_frames.result_file_of`), the one `raman_view`,
`infrared_view` and the export ask too, and a path that is neither is
refused naming both; what a folder is refused for — no run in it yet, a run
holding no result, a displacement sweep's folder, its stages each a run
of its own — and the rule
itself are
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1's,
*Which paths it reads*.
**Every field is the record's, in the user's atom order, its unit in its
name**; a temperature or a state the record does not hold is computed by
the same module, and every temperature is explicit — given, or the
record's (part 9, item 6).

```mermaid
classDiagram
  direction LR
  class Vibration {
    stored modes, free_atom_idxs, masses_amu
    stored element_symbols, positions_ang, structure
    stored record_temperature_k, mode_temperatures_k
    stored hessian_eh_per_bohr2
    stored degenerate_sets
    read bonds, bond_images_ang
    read read_path, result_sha256, said
    view bond_zero_point_widths_ang
    view mass_source, masses_given_amu
    mode(n) Mode
    displaced(coordinates) geometry
    with_frequency_scale(f) Vibration
    with_masses(masses) Vibration
    view mode_coefficients, alignment
    with_set_turned(modes, rotation) Vibration
    aligned_to(reference) Vibration
    motion(chain_or_distribution) Motion
  }
  class Mode {
    stored index_1based, frequency_cm1, has_imag
    stored eigenvector_canonical_per_amu12
    stored zero_point_amplitude_amu12_ang
    stored motion_share, largest_zero_point_move_ang
    stored reduced_mass_amu, force_constant_mdyn_per_ang
    stored thermal
    view degenerate_partners
    view bond_change_per_q_per_amu12
    displacement(q) moves
    coordinate(moves) q
    bond_stretches(q) BondStretches
    bind(chain_or_distribution) ModeDistribution
    with_frequency(cm1) Mode
    probe Probe
  }
  class Probe {
    stored q_amu12_ang, weights, mo_energies_eh
    stored average_eh, shift_eh, marks
    view slope_eh_per_amu12_ang, coupling_eh, huang_rhys
    view even_share, noise_ratio, harmonicity
    view largest_move_ang, gap_shift_eh, said
    view bond_stretches
    at(temperature_k) Probe
  }
  class BondStretches {
    view first_order_ang
    view straight_line_stretch_ang
    view zero_point_width_ang, beyond, said
  }
  class ModeDistribution {
    view distribution, spread_amu12_ang, mean_quanta
    draw(n, seed) q
    frames(nodes) Frames
    weights_at(q) weights
    outermost_move(nodes) Å
  }
  class Motion {
    view the state of every mode
    with_mode(n, state) Motion
    sample(n, seed) Snapshots
  }
  class Snapshots {
    view q_amu12_ang, positions_ang, weights
    standard_error(values)
    parts(values)
  }
  Vibration "1" *-- "many" Mode
  Mode --> Probe : probe, PySCF
  Mode --> ModeDistribution : bind
  Mode --> BondStretches : bond_stretches
  Probe --> BondStretches : at its nodes
  Vibration --> Motion : motion
  Motion --> Snapshots : sample
```

*stored* — the result states it (and the reader has checked it against its
derivation, § 6.6); *view* — computed when asked, never written; *read* —
filled by the read itself. The arrows are the calls that give one object
from another.

**What `v` answers** — a `vibration.Vibration`:

| attribute or call | what | from |
|---|---|---|
| `v.modes`, `v.mode(n)` | each mode, a `Mode` (below). `v.modes` is a Python list, counted from 0 — `v.modes[6]` is mode 7; every call takes a mode by its number, counted from 1 (`v.mode(7)`); atoms are counted from 0 everywhere | the result's modes (§ 6.3) |
| `v.free_atom_idxs`, `v.masses_amu`, `v.element_symbols`, `v.positions_ang`, `v.species_labels`, `v.regions`, `v.mode_temperatures_k` | what every mode shares: the free atoms; every atom's mass, element (its species label's name, `Structure.chemical_symbols`) and position at the geometry the modes were taken at; the labels and regions as written; the temperatures the file states its spreads at. A mode reaches each through its vibration (`m.masses_amu`, …) | the result's `equilibrium.masses_amu` — or the masses `with_masses` gave — its structure, its `modes_thermal` |
| `v.structure` | the geometry the modes were taken at, in the user order, its labels, held atoms and box | the result's `structure` (§ 6.10, part 1) |
| `v.record_temperature_k` | the record's temperature, which every call given none takes, saying so ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2's table) | `thermo.temperature_K` |
| `v.hessian_eh_per_bohr2`, `v.engine_axis_kinds`, `v.engine_cell_ang` | the force constants the result stores, `(n_free, 3, n_free, 3)` in Eh/bohr² — `None` only for a vibration built by hand without them — the axes its engine computed on (a cluster's for PySCF) and the box where one of them repeats: what `with_masses` diagonalises with | the result's `hessian_eh_per_bohr2` (§ 6.2); the reader's one answer of the axes and the box, `spectra.results.computed_on` |
| `v.result_masses_amu`, `v.masses_given_amu`, `v.mass_source` | the masses the result states; the atoms whose mass is not the result's, each with its mass in amu (`{}` at the result's own); the masses in words, a frame set's `mass_source` row | the result; `with_masses` |
| `v.bonds`, `v.bond_images_ang`, `v.bond_zero_point_widths_ang` | the bonds a mode can move, `(a, b)` atom indices from 0, $a < b$, by the vibration's bond rule (§ 5.10 ①); the translation of $b$'s image each reaches, zero inside the cell; each bond's zero-point width. `None` on a `Vibration` built by hand without them, every bond call then refused by name | the result's reader, on the host |
| `v.read_path`, `v.result_sha256`, `v.run`, `v.relaxation_calculation`, `v.relaxation_said`, `v.said` | where the vibration was read from: the path as given, the result JSON's sha256, the run's folder and frame 0's relaxation record, and which run a folder named was read as, said — each field's meaning is [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1's, *What `v` knows*. A view of the same read — `with_frequency_scale`, `with_masses` — keeps them all, `said` too: it is the same path read | the read, and the motion toolkit's run door where a folder was read |
| `v.mode(n)` | mode `n`, by its number, `index_1based` — an integer, Python's or numpy's: `v.mode(3.0)`, a truth value or a text is refused by name, never read as mode 3 ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1, *Four facts*) | — |
| `v.displaced({n: q, …})` | every atom at $\mathbf R^0 + \sum_k Q_k\mathbf L_k$, the one displacement rule (part 2); each $Q$ a number, a truth value, a text or NaN refused by name | — |
| `v.with_frequency_scale(f)` | every mode at $f$ × its frequency, its pattern kept, its unscaled frequency kept beside it (`m.result_frequency_cm1`), the factor stated (`v.frequency_scale`); scales compound; $f$ a positive number — a truth value or a text refused by name | [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b.1 |
| `v.with_masses({atom: mass})` | the modes at other masses — the manual below | the stored force constants |
| `v.degenerate_sets` | the modes of one frequency, each set a `DegenerateSet` — its modes' numbers (`modes`), its mean frequency (`frequency_cm1`) and its spread (`spread_cm1`), and its modes' places in `v.modes` (`positions`, mode $k$ at $k-1$); `()` where the structure has no set (§ 4.5). The vibration keeps the sets as diagonalised (`diagonalised_sets`, what `SpectraResults.vibration` builds it with) and, where a turn or an alignment made its modes, the modes as diagonalised with each mode's coefficients on them (`combination`), and numbers the sets as its own modes | the result's `degenerate_sets` (§ 6.2); at other masses, the rule run again on the new modes |
| `v.with_set_turned(modes, rotation)` | the vibration with a set's modes turned among themselves — the manual below | the stored modes |
| `v.aligned_to(reference)`, `v.alignment` | this vibration's modes put in another's order and turned onto its modes, and per mode where it came from and its overlaps (`AlignedMode`) — the manual below | the two vibrations' modes |
| `v.mode_coefficients` | each mode's coefficients on the modes as diagonalised — a row per mode, a column per mode as diagonalised; the identity where nothing was turned or aligned (the manual of `with_set_turned` below) | the turns and the alignment made |
| `v.motion(…)`, `v.mode_selection()` | the molecule's motion and its snapshots | [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 3 |

**What a mode answers** — a `vibration.Mode`:

| attribute or call | what |
|---|---|
| `m.index_1based`, `m.frequency_cm1`, `m.has_imag` | its number, its frequency (scaled, where its vibration is), whether it is imaginary (part 2) |
| `m.eigenvector_canonical_per_amu12`, `m.eigenvector_canonical_over_atoms_per_amu12` | its canonical pattern, a row per free atom ($\sum_A m_A\lvert\mathbf L_A\rvert^2 = 1$); the same over every atom, held rows zero |
| `m.zero_point_amplitude_amu12_ang`, `m.zero_point_displacement_ang`, `m.largest_zero_point_move_ang` | $Q_{\mathrm{zp}} = \sqrt{\hbar/2\omega}$; each free atom's move at $Q_{\mathrm{zp}}$; the longest of those moves — `None` for an imaginary mode |
| `m.motion_share`, `m.motion_shares(by="element" \| "label" \| "region")` | each free atom's share of the motion; their sums by element, by species label or by region label as written (largest first, a group holding no free atom left out; regions may overlap, so their sums may add to more than 1; `{}` for a mode with no motion, and by region for a structure with no region labels) |
| `m.reduced_mass_amu`, `m.force_constant_mdyn_per_ang` | Gaussian's reduced mass and force constant (part 3); `None` for a mode with no motion |
| `m.thermal` | `{temperature_k, thermal_spread_amu12_ang, mean_quanta}` over the temperatures the file states |
| `m.displacement(q)`, `m.displacement(zero_point_amplitudes=x)`, `m.displaced(…)`, `m.coordinate(moves)` | each atom's move, $\mathbf u_A = Q\,\mathbf L_A$, at the coordinate $q$ (amu½·Å) or at $x$ times $Q_{\mathrm{zp}}$, either a number (a truth value, a text or NaN refused by name); the geometry there; and the coordinate a set of moves gives back, $Q = \sum_A m_A\mathbf L_A\cdot\mathbf u_A$ |
| `m.bond_change_per_q_per_amu12`, `m.bond_stretches(q)` | each bond's change per unit $Q$, $s$; each bond at the coordinate `q` (one number or a list, a frame each), split into its first-order part and its straight-line stretch, and said ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4.1) |
| `m.probe` | a probed mode's probe, a `vibration.Probe` — the record's values by their names and the views across its nodes (part 4); `None` for a mode the run did not probe |
| `m.degenerate_partners` | the other modes of its degenerate set, by their numbers; `()` for a mode of no set |
| `m.oscillator`, `m.with_frequency(cm1)`, `m.bind(chain_or_distribution)` | its oscillator; the mode at another frequency, $Q_{\mathrm{zp}}$ and every spread with it, its probe at the run's own (part 4); the mode bound to a state ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2). A mode of no positive frequency — imaginary, or at 0 cm⁻¹ — has no oscillator, no state and no zero-point amplitude, refused as *mode 1, at -120 cm⁻¹, has no positive frequency (imaginary, or zero): it has no harmonic state* |

A mode's `motion_share` and `zero_point_displacement_ang` are over its free
atoms, as the record's (§ 6.3); its moves are every atom's.

**On the carried methanol** (§ 0) — the record's values of the C–O stretch;
an atom's move for a coordinate and back; its state at 300 K, the state's
own frames, how far they move an atom, and the same frames weighted for
77 K with the share of that state beyond them; the bonds and what the
stretch does to each, and the soft torsion's outer node said; two modes at
once; every frequency scaled; and snapshots of every mode from 500 cm⁻¹ up:

```python
>>> import numpy as np
>>> from molbuilder.postprocess import vibration, states
>>> v = vibration("methanol/01_freq/run-0")      # the run's folder; or its .spectra.json or .spectra.nc
>>> v.read_path, v.said, v.record_temperature_k, len(v.mode_temperatures_k)
('methanol/01_freq/run-0', (), 300.0, 36)
>>> vibration("methanol/01_freq").said           # the stage's folder: its newest run, said
("read methanol/01_freq/run-0, the stage's newest run",)
>>> m = v.mode(3)                                 # the C–O stretch; v.modes[2] is the same mode
>>> round(m.frequency_cm1, 2), round(m.zero_point_amplitude_amu12_ang, 4), round(m.largest_zero_point_move_ang, 4)
(1107.89, 0.1234, 0.033)
>>> {k: round(s, 3) for k, s in m.motion_shares(by="element").items()}
{'C': 0.423, 'O': 0.361, 'H': 0.216}
>>> round(m.reduced_mass_amu, 4), round(m.force_constant_mdyn_per_ang, 4)   # Gaussian's convention
(3.6705, 2.6544)
>>> u = m.displacement(0.05)                      # each atom's move (Å, x y z) at Q = 0.05 amu½·Å
>>> u.shape, round(m.coordinate(u), 6)            # and back: Q = Σ_A m_A L_A · u_A
((6, 3), 0.05)
>>> round(float(np.linalg.norm(m.displacement(zero_point_amplitudes=1.0), axis=1).max()), 4)   # at Q = Q_zp
0.033
>>> s = m.bind(states.thermal(temperature_k=300.0))   # the mode's state: a distribution of Q
>>> round(s.spread_amu12_ang, 4), s.words
(0.124, 'thermal at 300 K (0.00495 mean quanta)')
>>> f = s.frames(nodes=3)                         # the state's own frames, for averaging over it
>>> [round(float(q), 4) for q in f.q_amu12_ang[:, 0]], [round(float(w), 4) for w in f.weights], f.positions_ang.shape
([0.0, 0.2147, -0.2147], [0.6667, 0.1667, 0.1667], (3, 6, 3))
>>> round(s.outermost_move(3), 4)                 # how far its outer frames move the atom that moves most, Å
0.0575
>>> cold = m.bind(states.thermal(temperature_k=77.0)).weights_at(f.q_amu12_ang[:, 0])
>>> [round(float(w), 4) for w in cold.weights], round(cold.beyond, 4)   # those frames weighted for 77 K
([0.6699, 0.165, 0.165], 0.0818)
>>> sorted(m.thermal), round(m.thermal["mean_quanta"][m.mode_temperatures_k.index(300.0)], 5)
(['mean_quanta', 'temperature_k', 'thermal_spread_amu12_ang'], 0.00495)
>>> v.bonds, np.round(v.bond_zero_point_widths_ang, 4).tolist()
(((0, 1), (0, 2), (0, 3), (0, 4), (1, 5)), [0.0466, 0.0765, 0.0779, 0.0779, 0.0682])
>>> np.round(m.bond_change_per_q_per_amu12, 4).tolist()   # each bond's s, its change per unit Q, Å per amu½·Å
[0.3352, -0.0044, -0.0118, -0.0118, 0.0084]
>>> v.mode(1).bond_stretches(0.4725).said      # the torsion at its outer node at 300 K
("the straight-line move of mode 1 stretches O–H (atom indices 1 (O), 5 (H)) by 0.0929 Å beyond its first-order change at frame 1 of 1, 1.36 times that bond's zero-point width (0.0682 Å): more than that width, so the frames leave the harmonic picture there, in 1 of 1 frame",)
>>> v.displaced({3: 0.12, 9: -0.05}).shape        # every atom moved along two modes at once
(6, 3)
>>> scaled = v.with_frequency_scale(0.96)
>>> round(scaled.mode(3).frequency_cm1, 2), round(scaled.mode(3).result_frequency_cm1, 2)
(1063.58, 1107.89)
>>> motion = v.motion(states.thermal(temperature_k=300.0), modes=v.mode_selection().window(500.0))
>>> snaps = motion.sample(64, seed=1, antithetic=True)
>>> snaps.q_amu12_ang.shape, float(snaps.weights[0]), float(snaps.weights[1])   # frame 0 the geometry, weight 0
((65, 11), 0.0, 0.015625)
```

##### `v.with_masses(masses)` — the modes at other masses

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

**What it does** — the decisions, then the same in the code's order:

```mermaid
flowchart TD
  A["v.with_masses with atom index and mass in amu"] --> C{"a mapping of this vibration's atoms<br/>to positive finite numbers?"}
  C -->|"no"| X1["refused by name"]
  C -->|"yes"| M{"does the result hold modes?"}
  M -->|"no"| X2["refused: the result holds no modes yet"]
  M -->|"yes"| D{"does any free atom's mass change?"}
  D -->|"no: only held atoms', or a mass an atom has"| K["the modes kept as they are, probe and all"]
  D -->|"yes"| H{"does the vibration state force constants?"}
  H -->|"no: built by hand without them"| X3["refused: its modes cannot be diagonalised again"]
  H -->|"yes"| P["the one harmonic path on the stored block at the new masses:<br/>new frequencies and patterns, no probe,<br/>at the vibration's frequency scale;<br/>the degenerate sets read again on the new modes,<br/>a turn or an alignment not carried"]
  K --> R["a Vibration at those masses,<br/>masses_given_amu and mass_source saying which"]
  P --> R
```


```text
with_masses(masses):
    refuse  masses that are not a mapping {atom index: mass}
    refuse  an index that is not an atom of the vibration -- a whole number (never True or
            False), at most n_atoms − 1
    refuse  a mass that is not one positive finite number
    refuse  v.modes empty -- "the result holds no modes yet -- its vibration is still running, or
            stopped before its force constants"                       # nothing to diagonalise
    m' = v.masses_amu, each atom named at its mass                    # every other keeps its own
    if m'[free] == v.masses_amu[free]:     # THE ONE RULE of "at other masses": no free atom's mass differs
        modes = v.modes, as they are       #   -- only held atoms', or the masses they have: probe and all
    else:
        refuse  v.hessian_eh_per_bohr2 is None -- "this vibration states no force constants
                (hessian_eh_per_bohr2): its modes cannot be diagonalised again"
        refuse  v.engine_axis_kinds is None -- no axes its engine computed on
        refuse  v.engine_cell_ang is None where an axis of v.engine_axis_kinds repeats -- no box
        refuse  v.species_labels not one per atom -- no species labels: the sets are read by them
        λ, L, _ = normal_modes.modes_of_block(v.hessian_eh_per_bohr2, free, m', v.positions_ang,
                                              v.engine_axis_kinds, cell)
                  # the path on a stored block: H[free, free] = the block, (a, α, b, β) → (a, b, α, β),
                  # every other atom held (§ 4.5); cell: v.engine_cell_ang (the reader's box, None
                  # where no axis repeats)
        ν = normal_modes.frequencies_cm1(λ)                                   # § 4.5's conversion
        modes = mode k + 1: its pattern L_k, its frequency ν_k, imaginary where ν_k < 0
                (vibration.is_imaginary), no probe
        sets  = normal_modes.degenerate_sets(L, m', v.positions_ang, held, v.engine_axis_kinds, cell,
                                             species=v.species_labels)      # § 4.5: an isotope
                                                                            #   breaks what it breaks
        the new modes are the modes as diagonalised: mode_coefficients the identity, alignment
                none                                 # a turn or an alignment of the old ones not carried
        then set at the vibration's scale s = v.frequency_scale, by the one place a scale is
                set: each frequency s·ν_k, ν_k kept beside it where s ≠ 1
    return v with masses_amu = m', modes   # result_masses_amu kept; masses_given_amu each atom whose
                                           #   m' is not v.result_masses_amu, with its mass
```

**What it returns.** A `Vibration`, as `with_frequency_scale` does —
everything the result's has (the structure, the free atoms, the geometry,
the bonds, the record's temperature, the modes' temperatures, the run and
the result's sha256, at the frequency scale it had), at the masses given,
saying which:

- `masses_amu`, the masses given, with the result's own kept beside them
  (`result_masses_amu`);
- `masses_given_amu`, each atom whose mass is not the result's, with its
  mass in amu — `{}` at the result's own; an atom given its own mass again,
  the result's exactly, is not listed;
- `mass_source`, the same in words — *standard atomic weights but atom
  index 3 (H) 2.01410177812 amu*, or `standard atomic weights` for the
  result's own: the words a frame set's row states
  ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
  § 5.1);
- where a free atom's mass changed, a new diagonalisation: its modes the
  modes as diagonalised (`mode_coefficients` the identity, a turn or an
  alignment of the old modes dropped), and its degenerate sets the rule's
  on them (§ 4.5) — an isotope breaks the symmetry it breaks: methane with
  one deuterium keeps a pair where it had a triple.

Each mode's frequency, pattern, $Q_{\mathrm{zp}}$, $u_{\mathrm{zp}}$,
shares of the motion, largest zero-point move, reduced mass and force
constant, spreads and quanta at the modes' temperatures, and each bond's
change and width are the new modes', by the definitions of part 3.
Gaussian's per-mode force constant $\mu\omega^2$ (part 3) follows the
masses as its reduced mass and frequency do (methanol's O–H stretch,
9.1906 mdyn/Å at 1.0668 amu; CH₃OD's O–D stretch, 10.2034 mdyn/Å at
2.2342 amu), while the block, the molecule's own force constants, is the
same for both. Every call of `m` and `v` above works on it, `motion`,
`bind` and the frame-set writer among them.

Three things it does not carry:

- **the probe**, where a free atom's mass changes — its nodes were placed
  along the run's own modes, so a mode at other masses has none (`m.probe`
  is `None`); where no free atom's mass changes — held atoms' alone, or an
  atom given the mass it has — the modes are kept, probe and all. **A
  vibration once at other masses carries no probe after**, even given the
  result's masses back (`v.with_masses({5: D}).with_masses({5: 1.008})`):
  its modes were diagonalised again — the same frequencies within the
  rounding, the masses said as the result's — and the probe stays the run's
  own modes', which `v` itself still holds (the user, 2026-12-02);
- **a mode's number across masses** — modes are numbered by ascending
  frequency, so the isotopologue's mode 7 need not be the pattern of the
  result's mode 7;
- **a mode's direction across masses** — each mode's sign at other masses
  is § 4.5's rule, from its own components, so the isotopologue may state a
  motion the other way: the carried methanol's C–O stretch, with ¹³C, at
  overlap −0.98 with the result's; a signed number is compared across
  masses as § 4.5 says (*What it fixes, and what it does not*). Within a
  degenerate set the turn among the set is the eigensolver's, as for any
  diagonalisation.

**No strength and no
thermochemistry at other masses**
(part 9, item 3): the infrared and Raman strengths and the thermochemistry are
the result's, at its own masses: a `Vibration` holds neither, and the views
`infrared_view` and `raman_view` take the result as it was run.

**It refuses**, by name: masses that are not a mapping; an index that is
not an atom of the vibration; a mass that is not a positive finite number
(a truth value or a text is none: `units.finite_number`);
a result that holds no modes yet — a run still going, or stopped before its
force constants — in words of its own (above);
and, where a free atom's mass changes, a vibration built by hand that
states no force constants, or holds them and states no axes its engine
computed on (`engine_axis_kinds`), no box (`engine_cell_ang`) where one
of those axes repeats, or no species label per atom (`species_labels`),
which its degenerate sets are read by.

**Example** — the carried runs (§ 0) and their isotopologues: CH₃OD, the
hydroxyl hydrogen made deuterium — its O–D stretch now mode 9, at
0.7281 of the O–H stretch's frequency, against the two-body estimate
$\sqrt{\mu_{\mathrm{OH}}/\mu_{\mathrm{OD}}} = 0.7281$, and no probe on
any mode; the CO₂ with both oxygens ¹⁸O, every mode at exactly
$\sqrt{15.999/17.99916}$ of its own, since only the oxygens move; the held
carbon made ¹³C, which moves no mode; and a mass that is not a number
refused (the deuterium atom's mass, 2.01410177812 amu, and ¹⁸O's,
17.99915961286 amu, from NIST's *Atomic Weights and Isotopic
Compositions*):

```python
>>> from molbuilder.postprocess import vibration
>>> v = vibration("methanol/01_freq/run-0")
>>> v.mass_source
'standard atomic weights'
>>> D = 2.01410177812                                   # the deuterium atom, amu
>>> od = v.with_masses({5: D})                          # CH₃OD: the hydroxyl H made deuterium
>>> od.mass_source, od.masses_given_amu
('standard atomic weights but atom index 5 (H) 2.01410177812 amu', {5: 2.01410177812})
>>> [round(m.frequency_cm1, 2) for m in od.modes]
[268.55, 872.13, 1099.81, 1171.78, 1247.91, 1469.05, 1474.26, 1491.64, 2784.12, 2961.87, 3012.39, 3105.84]
>>> round(od.mode(9).frequency_cm1 / v.mode(12).frequency_cm1, 4)   # the O–D stretch against the O–H
0.7281
>>> od.mode(9).probe is None, v.mode(12).probe is None  # no probe at other masses
(True, False)
>>> back = od.with_masses({5: 1.008})                   # the result's masses again
>>> back.mass_source, back.mode(12).probe is None       # its modes diagonalised again: no probe
('standard atomic weights', True)
>>> w = vibration("CO2/01_freq/run-0")
>>> O18 = 17.99915961286
>>> [round(a.frequency_cm1 / b.frequency_cm1, 6) for a, b in zip(w.with_masses({0: O18, 1: O18}).modes, w.modes)]
[0.942802, 0.942802, 0.942802, 0.942802]
>>> round((15.999 / O18) ** 0.5, 6)                     # only the oxygens move: √(m/m′)
0.942802
>>> c13 = w.with_masses({2: 13.00335483507})            # the held carbon: no mode changes
>>> [round(m.frequency_cm1, 3) for m in c13.modes], c13.mass_source
([324.703, 324.703, 1244.615, 1305.307], 'standard atomic weights but atom index 2 (C) 13.00335483507 amu')
>>> v.with_masses({0: "D"})
Traceback (most recent call last):
  ...
ValueError: a mass is one positive number, in amu -- not 'D' for atom index 0 (C)
```

##### `v.with_set_turned(modes, rotation)` — a degenerate set turned

**What it is.** Within a degenerate set (§ 4.5) every turn of the set is
as much its modes as the one the eigensolver returned. A person who needs
a particular one — the member that carries a field's whole response, a
photon on one combination, the members a symmetry adapts — turns the set:
the vibration with the set's modes replaced by the combinations given. A
view, as `with_masses` is: nothing is written, and every call of `m` and
`v` works on it — `motion`, `bind`, a photon on one member, the frames and
a frame set written from it, the bond check.

**Its arguments.** `modes`, a list of two or more mode numbers all of one
degenerate set of this vibration, in the order the rows of `rotation`
combine them; `rotation`, either a $k\times k$ orthogonal matrix — row $j$
the $j$-th new mode's coefficients on the modes given — or $k$
coefficients, the first new mode, the others the given modes in their
order, each made orthogonal to the rows before it and normalised, one
lying in their span left out (Gram–Schmidt).

**Its equation**, with $R$ the rotation, $\mathbf L_i$ the given modes,
$C$ the vibration's coefficients on the modes as diagonalised
$\mathbf L^{(0)}_c$ and $\lambda_c$ their eigenvalues (below):

$$
\mathbf L'_j = \sum_i R_{ji}\,\mathbf L_i ,
\qquad
C'_{j\cdot} = \sum_i R_{ji}\,C_{i\cdot} ,
\qquad
\lambda'_j = \sum_c C'^{\,2}_{jc}\,\lambda_c ,
$$

— on a vibration not yet turned or aligned, $C$ the identity and
$\lambda'_j = \sum_i R_{ji}^2\lambda_i$ — each new mode under the number of
the $j$-th mode given, its frequency the signed square root of
$\lambda'_j$ in cm⁻¹ — within the set's spread, and
the set's own where the set is exact; every quantity a mode derives from
its pattern and frequency the new mode's (part 3).

**One statement of every mode: `v.mode_coefficients`.** A vibration keeps
its modes as diagonalised — the result's own, or at the masses
`with_masses` gave — and states each of its modes as coefficients on them:
a row per mode, in the order of `v.modes`, a column per mode as
diagonalised, in its number's order; the identity where nothing was
turned or aligned. Every turn compounds into it, and every mode is rebuilt
from it, its eigenvalue the Rayleigh quotient $\sum_c C_{jc}^2\lambda_c$
of the stored block: the set's own where the set is exact, within the
set's spread where noise split it — a turned mode is then an eigenvector
to within half that spread — and, where the force constants merged modes
they split far beyond the noise (§ 4.5's 3 % spring), an average of
distinct frequencies, which the set's spread says. The set's own numbers
— `v.degenerate_sets`, its mean frequency and spread — stay the
diagonalisation's: a turn leaves the spread the calculation gave the set,
and the set's modes are numbered as this vibration's.

```text
with_set_turned(modes, rotation):
    refuse  modes not a list of mode numbers; a mode given twice; fewer than two;
            modes not all of one degenerate set -- naming the vibration's sets
    R = rotation, k x k, orthogonal within 1e-8   # refused otherwise, by name
        or k coefficients -> R completed by Gram-Schmidt from them   # all zero, or not numbers, refused
    C = v.mode_coefficients
    C[rows of the modes given] = R @ C[those rows]  # turns compound
    return v with every mode rebuilt from C on the modes as diagonalised (no probe on a
           combination), its alignment dropped -- no longer its modes'
```

**The strengths of a combination** are the same combination of the
members': $\partial\mu/\partial Q'_j = \sum_i R_{ji}\,\partial\mu/\partial Q_i$
and $\partial\alpha/\partial Q'_j = \sum_i R_{ji}\,\partial\alpha/\partial Q_i$
— each mode's stated dipole change (`dipole_derivative_d_per_ang_amu12`)
and polarizability change (`polarizability_derivative_ang2_per_amu12`,
PySCF with Raman, § 6.3), or SIESTA's per-mode changes along its light
(`infrared_view`, `raman_view`): at the result's own masses, each mode's
row of `v.mode_coefficients` times the result's per-mode changes. The
set's totals — its infrared and Raman summed over its members, along any
one direction or averaged over all — are the same in every turn
(`degenerate_set_totals` in each view, and `postprocess.degenerate_set_totals`
for any per-mode number a script holds); each member's are the turn's.
**Turned toward a light's direction** $\hat{\mathbf e}$: the coefficients
$c_i = \hat{\mathbf e}\cdot\partial\mu/\partial Q_i$ give the one member
that carries the set's whole dipole change along $\hat{\mathbf e}$, the
others none.

**It refuses**, by name: modes that are not a list; a mode given twice;
fewer than two modes; modes not all of one degenerate set, naming the
vibration's sets; a matrix not orthogonal within 10⁻⁸, or of another size;
coefficients all zero, or not numbers — a truth value or a text among them.

**A frame set written from it** records each mode's coefficients
(`info.mode_coefficients`, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
§ 5), and read back — with the run's own vibration or with this one — is
bound to the very combination it moved. It does not carry the probe of a
turned mode: its nodes were placed along the run's own mode (`m.probe` is
`None`), the set's untouched modes keeping theirs.

**Example** — the carried CO₂'s bend pair turned toward a light along x,
from the free atoms' infrared along x (§ 5.10 ②), each bend's dipole change
along x as the run turned them and as turned, and the pair's total:

```python
>>> import numpy as np
>>> from molbuilder.postprocess import vibration, infrared_view
>>> w = vibration("CO2/01_freq/run-0")
>>> [(s.modes, round(s.frequency_cm1, 3)) for s in w.degenerate_sets]
[((1, 2), 324.703)]
>>> ir_x = infrared_view("CO2/01_freq/run-0", direction="x")
>>> dmu = np.array([r.dmu_dq_e_per_amu12 for r in ir_x.modes[:2]])   # the bends' dipole changes, e per amu½
>>> turned = w.with_set_turned((1, 2), dmu[:, 0])
>>> C = turned.mode_coefficients[:2, :2]
>>> np.round((C @ dmu)[:, 0] ** 2 / np.sum(dmu[:, 0] ** 2), 6) + 0.0   # each turned bend's share along x
array([1., 0.])
>>> [round(r.intensity_km_mol, 3) for r in ir_x.modes[:2]], ir_x.degenerate_set_totals[0][0]
([0.461, 4.077], (1, 2))
>>> round(ir_x.degenerate_set_totals[0][1], 3)
4.538
>>> w.with_set_turned((1, 3), [1, 0])
Traceback (most recent call last):
  ...
ValueError: modes 1 and 3 are not of one degenerate set of this vibration: its sets are (1, 2)
```

##### `v.aligned_to(reference)` — two calculations' modes, one by one

**What it is.** Two calculations of one structure — another isotope,
another method, another displacement step — number their modes by
frequency, state each by § 4.5's sign rule from its own components, and
turn each degenerate set as their eigensolvers did: mode $k$ of one need
not be mode $k$ of the other, nor point the same way. `aligned_to` puts
this vibration's modes in the reference's order, each turned onto the
reference's mode it matches, so a signed number per mode compares directly.

**The rule**, each mode a unit vector in its own masses' metric,
$\mathbf u_k = \sqrt m\,\mathbf L_k / \lVert\sqrt m\,\mathbf L_k\rVert$, and
$O_{kj} = \mathbf u_k\cdot\mathbf u^{\mathrm{ref}}_j$
(`normal_modes.aligned_modes`):

1. **each mode to the reference's**: one to one, so the total is largest
   (`scipy.optimize.linear_sum_assignment`), on each mode's weight in the
   span of the reference mode's degenerate set, $\sum_{j'\in B(j)}O_{kj'}^2$
   — a set's members matched as a set, whatever turn either side chose;
2. **each mode turned onto its match**: a mode of no set by its overlap's
   sign; a degenerate set of this vibration as a whole, by the orthogonal
   $T$ nearest its overlap block with the modes it matched
   ($M = U\Sigma V^{\mathsf T}$, $T = VU^{\mathsf T}$) — only modes of one
   set are ever mixed, so every aligned mode is a mode of this vibration
   within its set's spread;
3. **each match's overlaps stated**, after the turn: with the reference's
   mode (`overlap`), and with the span of that mode's set
   (`overlap_with_set`, the same where it is in none). Near 1, one motion;
   lower, a motion the two calculations do not share — stated in
   `alignment`, never hidden.
   Where the reference holds a set this vibration does not — an isotope
   broke the symmetry — `overlap` is the reference's turn's and
   `overlap_with_set` the motion's: align the vibration holding the set to
   the other to have its set turned onto the other's modes.

**What it returns.** A `Vibration` at its own masses and frequencies, its
modes numbered as the reference's — so not ascending where the order
changed — each mode's coefficients on this vibration's modes as
diagonalised in `v.mode_coefficients` (a turn made before compounding into
them), its sets numbered as the modes they went to, and `v.alignment`: per
mode, an `AlignedMode` — its number, the modes of this vibration it came
from (`from_modes`, ascending), `overlap` and `overlap_with_set`;
`v.alignment` is `None` on a vibration not aligned, and a vibration
aligned to itself is itself, every coefficient a whole number. A frame set written
from it reads back bound to the aligned mode, as a turned set's does. The
displacement sweep's matching (§ 5.9) is step 1 and its overlaps step 3's
`overlap_with_set`.

```text
aligned_to(reference):
    refuse  a reference that is not a vibration, with other free atoms, or another count of modes
    rows = normal_modes.aligned_modes(this vibration's modes, its masses, its sets,
                                      the reference's modes, its masses, its sets)
    for each reference mode j: C_j = coefficients_j @ this vibration's mode_coefficients[its sources]
    return this vibration with every mode rebuilt from C (no probe on a combination or a mode
           turned over), numbered as the reference's, its sets renumbered, alignment the rows
```

**It refuses**, by name: a reference that is not a vibration, or holds
other free atoms or another count of modes.

**Example** — A9's ¹³C methanol (part 6, `with_masses`) aligned to the
result: its C–O stretch, mode 3, comes from its own mode 3 turned over, and
its change of the C–O bond per unit $Q$ then has the result's sign:

```python
>>> from molbuilder.postprocess import vibration
>>> v = vibration("methanol/01_freq/run-0")
>>> c13 = v.with_masses({0: 13.00335483507}).aligned_to(v)
>>> row = c13.alignment[2]
>>> row.from_modes, round(row.overlap, 2), float(c13.mode_coefficients[2, 2])
((3,), 0.98, -1.0)
>>> round(float(c13.mode(3).bond_change_per_q_per_amu12[0]), 4), round(float(v.mode(3).bond_change_per_q_per_amu12[0]), 4)
(0.2961, 0.3352)
```

#### 7. How it is validated

Every test's expected numbers come from the science, never from molbuilder's
own constants. Where a test checks two of molbuilder's answers against each
other, it holds them to the relation the science or this contract states
between them — Mehler's sum and the hot limit
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.3), or the record's temperature (part 9, item 6). The expected numbers
are the closed forms, the textbook numbers and the sum rules of
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b.5 — the H₂ zero-point amplitude; a harmonic diatomic built from a
spring constant and two masses; each state's normalisation, moments, nodes
and limits; Mehler's sum; each rule's exactness for the state it samples;
the displacement and its projection back — and, end to end, a real PySCF H₂
run against CODATA's constants: the bond's r.m.s. $\sqrt{\hbar/2\mu\omega}$
from the file's frequency and masses, each atom moving half of it, and the
projection giving $Q_{\mathrm{zp}}$ back. Each test is seen failing on the
code before the change it holds. `postprocess.reaveraged` and
`postprocess.outermost_move` take a chain or a distribution; their rules
are the motion toolkit's, and so are the snapshots' tests
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 7,
§ 8). The tests, by file:

- **`tests/test_vibration_mechanics.py`** (no engine):
  - H₂'s zero-point amplitude and bond move; a spring between two masses
    through the one diagonalisation;
  - each state's density, distribution, moments, zeros, turning-point
    weight and limits; Mehler's sum; every rule's frames at its degree; the
    explicit temperature;
  - the largest zero-point move on a bond along no axis; Gaussian's reduced
    mass and force constant; the shares by element, label and region; a
    mode's thermal row over this molbuilder's temperatures;
  - the imaginary flag at a negative, a zero and a positive wavenumber;
  - the projection onto a diatomic's stretch along no axis, known on paper:
    a charge flowing with the bond's length, $\kappa/\sqrt\mu$; a
    point-charge pair's dipole, $-(q/\sqrt\mu)\,\hat e$; a bond's
    polarizability written whole, $\alpha(r)\,\hat e\hat e^{\mathsf T}$ —
    its turn in the derivative, which the stretch does not feel —
    $(\alpha'/\sqrt\mu)\,\hat e\hat e^{\mathsf T}$;
  - the probe: its nodes and weights (three exact; five and seven against
    [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5.1's table; an imaginary mode at $|\omega|$), its average exact
    to degree 5, its slope's error, $g$, $S$, the harmonicity on a quartic
    energy, the marks and the noise floor, a marked level's shift blank, the
    re-weighting in the nodes' words, the outer move by its one formula and
    its sentence, a failed node, a probed mode at a measured frequency keeping
    the run's width and imaginary flag;
  - what a call refuses by name: a coordinate, a count of zero-point
    amplitudes, a frequency scale, a mass or a Raman step's fraction that is
    a truth value, a text or NaN; a mode's number that is no integer
    (`v.mode(2.0)`); a count of zero-point amplitudes, or a state, of a mode
    of no positive frequency — imaginary or at 0 cm⁻¹ — in one wording; two
    frames or nodes at one position in their own words — and numpy's
    numbers taken (`test_a_value_a_vibrations_calls_cannot_take_is_refused_by_name`,
    `test_a_number_numpy_holds_is_taken_at_every_door`); `v.said` kept by
    its views;
  - the bond check (§ 5.10 ①) on a hydroxyl hydrogen free on a held oxygen,
    its modes known on paper: the stretch's change all first order; the
    turn's none, and its straight-line stretch $\sqrt{r^2 + d^2} - r$; the
    bond's zero-point width from CODATA at any temperature; the held atom's
    bond kept and two held atoms' left out; the sentence at 300 K and none
    at 0 K; a snapshot's straight-line stretch less every mode's first-order
    part; the probe's outer nodes; a bond across a cell's boundary by its
    nearest image
    (`test_a_bond_across_the_cells_boundary_is_found_by_its_nearest_image`)
    and a molecule inside a periodic cell reaching none; the line naming the
    bond furthest past its own width;
- **`tests/test_chemistry.py`** — the bond rule's measured cases;
- **`tests/test_the_bond_check.py`** — the carried methanol run through
  every function a person reaches, the load at an asked temperature among
  them: the torsion's O–H stretch against its width said, the C–O stretch
  silent;
- **`tests/spectra/test_methods.py`** — each window orbital's partner by
  overlap;
- **`tests/test_spectrum_results_e2e.py`** — a real PySCF water's probe: its
  nodes the rule's, the bend's harmonicity ≈ 1, the antisymmetric stretch
  marked `noise`, the load's view, a stored average its energies contradict
  refused;
- **`tests/test_vibration_mechanics_e2e.py`** — a real PySCF H₂, from both
  of its files, the record's temperature among them, its stored mechanics
  held to CODATA; a file its own inputs contradict refused (one example, a
  share); the file's own temperatures kept and read; a mean quanta one unit
  away in its last place read.

**The force constants and the modes at other masses** (part 9, item 3) — each
expectation from the science and the masses NIST lists, never from
molbuilder's constants; each seen failing on the code before the change, or
on a mutant of it:

- `tests/test_vibration_mechanics.py`, no engine:
  - a spring between two masses through the one path, then `with_masses`:
    H₂ at the standard 1.008 to HD and D₂, each frequency
    $\sqrt{\mu/\mu'}$ of H₂'s (0.866161, 0.707440), each atom's share of
    the stretch $m_B/(m_A + m_B)$, $Q_{\mathrm{zp}}$ at $(\mu'/\mu)^{1/4}$
    of H₂'s, and $\sum m'\lvert\mathbf L'\rvert^2 = 1$;
  - one atom held: its mass changed, every mode the vibration's own, and
    the masses and `mass_source` saying it; the free atom's changed, the
    frequency at $\sqrt{m/m'}$;
  - every free atom's mass times one factor $s$: every frequency and
    pattern over $\sqrt s$, at the vibration's scale kept;
  - **the Teller–Redlich product rule** on a water of three springs at rest
    (its Hessian exactly unchanged by a slide or a turn),
    $\prod\tilde\nu'^2/\prod\tilde\nu^2 = \prod_A(m_A/m'_A)^3\,(M'/M)^3\,I'_1I'_2I'_3/I_1I_2I_3$,
    for D₂O and HOD — measured on this design's arithmetic to
    $7\cdot10^{-15}$ — which only a path taking the whole-body motions'
    complement in the new masses' metric meets;
  - two calls compounding, the masses and their words both;
  - a vibration built by hand with no force constants keeping its modes
    where only a held atom's mass changes, and refusing a free atom's by
    name, as one stating no species labels is refused;
    a result with no modes yet refused in words of its own;
  - an atom given its own mass again at the result's masses: unlisted, its
    modes kept;
  - masses that are no mapping, a mass that is no number, an index that is
    no whole number and one past the atoms, each refused by name (a row
    each);
  - the removed motions' span on every geometry of the rank's table
    (`tests/spectra/test_normal_modes.py`): the motions a geometry permits
    are the geometry's alone, whatever the masses;
- `tests/test_vibration_mechanics_e2e.py` — a real PySCF H₂, from both of
  its files: HD and D₂ from its own stored block at $\sqrt{\mu/\mu'}$ of
  its own frequency — a block stored in another unit or layout misses; its
  result reads, so its modes are its block's at its masses (the round trip,
  on every read), and a copy whose block is scaled by $1 + 10r$ (1.00001)
  is refused, naming its mode and both frequencies;
- `tests/test_spectrum_results_e2e.py`:
  - every real run's result it reads passes the check on read (the round
    trip), and its data file gives the block back (the file's round trip);
  - the test suite's CO₂, its bend pair turned by 0.6 rad within itself and
    a stretch's sign flipped, reads;
  - the probed water's hydrogen made deuterium leaves no mode with a probe,
    and given its own mass keeps every probe;
- `tests/test_siesta_vibration_e2e.py` — the test suite's CO₂ with its
  carbon held (listed O O C, the held-first copy a cycle of it, its relaxed
  geometry asymmetric): its result reads, so its stored block is the one its
  modes came from; both oxygens at ¹⁸O, every frequency at the one factor
  $\sqrt{m/m'}$ (part 6's example) — the masses set by the user's index on
  the user's atoms, on a real engine's block; a tilted H₂ in a
  cell repeating along z, nothing held: its result reads with the cell's
  axes and box (the three slides and the turn about z removed), and both
  atoms deuterium scale both modes by one root;
- `tests/test_vibration_frames.py`
  ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5):
  - a mode's own set written from `v.with_masses(...)` states the atoms and
    masses in `mass_source` and its mass channel; read back with the run's
    vibration, it is bound to the mode at the set's masses, its frequency
    the set's `frequency_cm1`;
  - at other masses and a scale, its `result_frequency_cm1` is the harmonic
    one at the set's masses, and each row's meaning says so, as a motion's
    `set_apart_modes` does;
  - a snapshot set at other masses is read back on its motion at those
    masses, a redraw giving the file's frames;
  - a set whose writer turned a degenerate pair otherwise — a snapshot set
    and a mode's own — is read back with the file's geometries, the frames
    made again said;
  - a mode's frequency that differs from this process's in its last digit
    is read as the mode's own, with no frequency scale written for it;
  - a mode's own set written from a vibration turned or aligned — a pair
    turned, a deuterium aligned to the pyramid, the pyramid aligned to its
    two-deuterium form's order, its stretch pair numbered there (4, 6) —
    read back bound to the motion it moved, its sets numbered as the
    written vibration's modes; a set of the modes as diagonalised read
    with a turned vibration bound to the mode it moved.

**The modes of one frequency** (§ 4.5, part 6) — on the suite's pyramid of
springs and the carried runs, each seen failing on the code before the
change, or on a mutant of it:

- `tests/spectra/test_normal_modes.py`, no engine:
  - the sets the structure's symmetry makes, a row each: the pyramid
    exact; one spring stiffer by 10⁻³, 10⁻² (a pair split by 10 cm⁻¹, still
    one set) and 3 % (one set of three, its spread said); a hydrogen
    0.003 Å off; ¹⁵N keeping the axis and a deuterium taking it, through
    `with_masses`; a hydrogen under a label of its own, its spring 3 %
    stiffer, no set — and every set's mean and partners
    (`::test_the_degenerate_sets_are_the_structures_symmetrys`);
  - a pyramid in a hexagonal cell, centred, written across a face and off
    by 2·10⁻⁴ and 2·10⁻³ Å, its six operations every time;
  - a set turned: orthonormal, in the set's span, at the set's frequency,
    the rest untouched, a turn and a scale in either order, other masses
    starting afresh, an alignment dropped, and two turns the one turn by
    their product — coefficients, patterns and frequencies; each refusal a
    row;
  - two calculations aligned, and each refusal a row;
  - a set's total of a squared strength its members' sum, the same in
    every turn where each member's is the turn's, and the totals' wrong
    arguments each refused by name;
  - the reader refusing a file whose sets its structure and modes
    contradict, and a set row's unknown key; the atom map through the one
    version rule;
  - the sweep's matching of a pair turned by 0.6 rad — every overlap
    whole — and its rows of a pair split by 2 cm⁻¹ and turned past the
    half turn, each member against the other stage's member of its rank,
    the set's overlap one number
    (`::test_the_sweep_compares_a_sets_members_rank_for_rank`);
  - the data file's set table holding sets of unequal size, and a key it
    does not know refused at the write;
- `tests/test_pyscf_raman_outside_check_e2e.py` — the stored
  polarizability change per mode against PySCF's own central difference,
  component by component, within 3 % of its largest;
- `tests/test_siesta_vibration_e2e.py` — the displacement sweep on a real
  CO₂: every mode's overlap whole, the bend pair compared rank for rank.

#### 8. Where each part is documented

| part | its home | pointed to from |
|---|---|---|
| the theory of a mode's motion, its states and their frames | [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b, § 5 | § 6.11 here |
| the record — each stored key, its unit, its derivation and its check | § 6.2–§ 6.6 here; the data file's variables, [`model/datafiles.md`](?doc=model/datafiles.md) § 9.2 | [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1 |
| the probe — the phase, its settings and its Methods sentence | § 4.8, § 3.1 and § 4.10 here; its record and views § 6.11, part 4; what its numbers mean, [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5.6 | [`web/spectra.md`](?doc=web/spectra.md) § 3.1 |
| the force constants and the modes at other masses | § 4.5, § 5.5, § 6.1–§ 6.6 and § 6.11, part 6 here; the science, [`science/normal-modes.md`](?doc=science/normal-modes.md) § 3.2a | [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1, § 5 |
| the vibration a script computes with — `v`, its modes, the probe, the bonds, `with_masses` | § 6.11, part 6 here | [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1; the guide, [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) |
| a mode's states, its frames, the motion, its snapshots, frame sets | [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2–§ 7 | § 5.10 ③ here |
| the bond check | [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4.1; its derivation, [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b.6 | § 5.10 ①, § 6.11, part 4 here |
| the activity rule and the share | § 6.6 here | [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) § 3.2b; [`web/spectra.md`](?doc=web/spectra.md) § 2.1, § 3 |
| the Raman step | § 5.11, part 9 here; what each rule pushes, [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) § 3.2b | § 3.1, § 5.3, § 5.11, part 10 here |
| the Raman at a laser, and the export | § 5.11, part 10 here; the files, [`model/datafiles.md`](?doc=model/datafiles.md) § 9.3–§ 9.5 | [`web/spectra.md`](?doc=web/spectra.md) § 3.3 |
| the page | [`web/spectra.md`](?doc=web/spectra.md) | — |

#### 9. The rules for the record

Six rules, cited by number from the code and the tests:

1. **An older probe's item is no item.** A template written before 2.89.0
   that states `displacement_amplitude_ang` — the fixed push an earlier
   probe took — is read without it, at any value, and its probe at the
   nodes of each mode's thermal state at the thermochemistry's
   `temperature_K`, stated as its `probe_temperature_K`, both said *(the
   user, 2026-11-22)* (§ 4.8; [`engines/template.md`](?doc=engines/template.md)
   § 3).
2. **A frame set states each frame's weight, and its maker's rows say what
   motion the weights stand for** ([`model/structure.md`](?doc=model/structure.md)
   § 2.2f) — the transport calculation is the same whatever the motion. A
   mode's own set may be of any state, each written by that state's own
   rule (`frameset from-mode` and *Write frame set…*), and snapshots move
   every mode at once ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
   § 3, § 4, § 6); the probe takes the same nodes (part 4).
3. **Isotopes: the force constants are stored, the modes at other masses
   are a view.** The result stores the force constants over the free atoms,
   on both engines, and `with_masses` recomputes the modes, $Q_{\mathrm{zp}}$
   and every per-mode quantity at the masses given (part 6). **No strength and no thermochemistry at other
   masses** — none of them would be right without computing them again: an
   infrared or Raman strength and the thermochemistry are the result's, at
   its own masses. The block is $(3N_{\mathrm{free}})^2$ numbers: 81 for a free
   water, 3.3 KB of the JSON; 90,000 for 100 free atoms, 3.5 MB, beside the
   10.7 MB the modes' own arrays take there.
4. **SIESTA's Raman step is a choice, stated wherever it is read, and
   SIESTA's Raman takes PySCF's verdict rule.** The two rules of the step,
   and why there are two, are § 5.11, part 9 (*Why two rules*); why a
   mode's verdict is a share of the strongest and not a fixed strength,
   [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
   § 3.2b; the verdict's rule and its default share, § 6.6 (*Why a
   ten-thousandth*).
5. **The probe's record holds what the weights alone give** — the energies
   at the nodes, the nodes, the weights, $\langle\varepsilon\rangle$ and its
   shift — and the slope, $g_\nu$, $S$, the even part's share and the
   harmonicity are views, computed on request with a degenerate or crossing
   level said; the page shows them as the load computes them (part 4).
6. **Every temperature is explicit** — a setting, changed after the run
   where it can be, and where a call is given none, the stored temperature
   is used and said: the probe's temperature is an item of its
   own (§ 3.1); every temperature the API takes is used where given, and
   where not given the record's temperature is, said so — which call takes
   it is [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
   § 2's table; the probe's node energies are weighted again for another
   temperature within the nodes' reach, the API saying so beyond it (part 4).

---

## 7. The invariants — what the code must keep true

These are the statements a code review checks the implementation against.
Each says what must hold, where in the code it holds, and what pins it —
the test, or the review, that would see it broken. The numbers I1–I25 are
this chapter's own, cited by the code and the tests (the structure model's
sort rules, `model/overview.md` § 2.2a, are cited in words here, never by
number); the rules R1–R8 are the science chapter's
([`science/normal-modes.md`](?doc=science/normal-modes.md) § 6), one line
each in § 1.2.

- **I1 — One derivation of the surviving motions** (R1). `rigid_motions`
  is the only place $n_{\mathrm{rigid}}$ — the number of whole-body motions
  the held geometry leaves — is computed. No caller tabulates it, branches
  on `len(F)`, or asks whether a molecule is straight.
  - *Holds in*: `spectra/normal_modes.py`; both routes reach it through the
    one harmonic path, inside the modes' one assembly (`results.result_modes`,
    § 4.5), which the PySCF script imports from `mb_pyscf.pyz` and the SIESTA
    finish calls; the count said before a run is `normal_modes.mode_count`,
    asked through `validation.spectra.modes_of` by both checks before a run,
    prep's size line and the Methods text.
  - *Pinned by*: `tests/spectra/test_normal_modes.py` — every row of the
    science chapter's § 7 table, three mutations each; review.
- **I2 — One harmonic path** (R3, R4). Both engines hand
  `vibrational_modes` the block, the masses and the geometry, through the
  one assembly both call, which takes the steps after it too
  (`result_modes`, § 4.5); there is no branch for a free molecule and no
  branch by engine after the block. The result keeps that block, and the
  path runs on it again only through the same function: the reader's check
  at the result's masses, and `with_masses` at others (§ 4.5).
  - *Holds in*: `spectra/results.py::result_modes`, which the PySCF script
    (imported from `mb_pyscf.pyz`) and `spectra/vibrational_analysis.py`
    (the SIESTA finish) call; the reader's check (`spectra/derived.py`);
    `Vibration.with_masses`.
  - *Pinned by*: the mode count checked against PySCF's own analysis on
    free molecules; the held-water and H₂ end-to-end runs; the real runs'
    results read back (the round trip), and their isotopologues against
    the closed forms (§ 6.11, part 7); the one assembly as each route calls
    it, and the PySCF script's own lines after its call
    (`tests/spectra/test_normal_modes.py`, `tests/test_vibration_e2e.py` —
    § 10 says what each states).
- **I3 — One mass convention, stated once.** Isotope-averaged masses,
  decided at prep by `chemistry.atomic_mass` and written into the deck:
  - the PySCF script's `MASSES_AMU`, which the script checks against the
    masses PySCF's own routines use, refusing to run on a difference;
  - the SIESTA deck's `vibration` block, which the finish reads.

  The modes are weighted by them and the result states them
  (`equilibrium.masses_amu`); $\sum m\lvert L\rvert^2 = 1$ in amu; one
  wavenumber constant, derived from its parts. One table serves both
  engines, so their masses cannot come from two. Other masses are a view a
  person asks for after the run (`with_masses`, § 6.11, part 6), stated
  wherever it travels (`mass_source`) and never written into the result.
  - *Holds in*: `chemistry.atomic_mass`; the two deck writers;
    `constants.CM1_PER_SQRT_HARTREE_BOHR2_AMU`.
  - *Pinned by*: the BDT pair (C–H stretches equal to 0.001 cm⁻¹ free and
    held); the end-to-end runs, SIESTA's and PySCF's, which read the
    result's masses and every mode's $\sum m\lvert L\rvert^2 = 1$ in them.
- **I4 — The Hessian is over the free atoms, and the run says so** (R8):
  `hessian_scope`, `n_atoms_in_hessian`, `hessian_density_fit` (§ 4.4).
  - *Holds in*: `spectra/pyscf_vibration.dipole_derivatives`; on SIESTA,
    the range of atoms the force-constant run nudges.
  - *Pinned by*: the free-atom block check in `tests/test_vibration_e2e.py`;
    `tests/test_siesta_vibration_deck.py`.
- **I5 — Stationarity is judged on the free atoms** (R5), and the number is
  recorded beside the one over every atom.
  - *Holds in*: the PySCF script's gradient check (§ 4.3); the relaxation's callback.
  - *Pinned by*: the held-water run's `relaxation` block.
- **I6 — The held set has one source**, the structure's two held labels
  (`Structure.held_atoms(for_spectrum=True)`: `frozen_atoms` and `frozen_for_spectrum`),
  and reaches every phase from it: the PySCF `$freeze` file, the
  free-atom Hessian, SIESTA's `Geometry.Constraints` and its range of
  nudged atoms.
  - *Holds in*: `VibrationConfigView.frozen_indices`; `fc_facts`.
  - *Pinned by*: `tests/test_vibration_render_gate.py`; the wrapper's
    constraint banner, which reads the deck's one spelling.
- **I7 — The reorder is recorded once and undone once.** The sorted copy's
  own `atom_order`, made by `sort_by` and stated by its deck, is crossed
  back only by `Structure.restored()` and the record's own methods
  (`Permutation.map_rows_to_user_order`). The user's order never reaches
  the engine; the sorted order never reaches a person
  ([`model/overview.md`](?doc=model/overview.md) § 2.2a).
  - *Holds in*: `atom_permutation.py` (the record and its one reader);
    `transport/sort.py`; `deck_record.py`; `spectra/vibrational_analysis.py`;
    `spectra/results.py::result_modes` (the modes' rows).
  - *Pinned by*: `tests/test_siesta_vibration_e2e.py` — the test suite's
    CO₂, its carbon last in the user order, gives the result's oxygens as atom
    indices 0 and 1 and the carbon as 2; `tests/spectra/test_normal_modes.py`
    — a held-first copy's modes named by the free atoms' user indices.
- **I8 — One start state per kind on SIESTA.** The density is read and the
  geometry is not, and the deck writes both answers (§ 5.3). The
  vibration's warm-file section lists
  `.FC` and `.FCC` and never carries them — inventory only, since SIESTA
  writes `.FC` afresh at its reference step, and a call continued reads each
  run's `.FC` where it lies (§ 5.3; § 5.11, part 6); the optical
  section names `.EPSIMG`, its product, and an optical call starts from the
  `.DM` its run's `fc` call seeds.
  - *Holds in*: `siesta/vibration_deck.start_state_lines`;
    `siesta/warm-files.toml`.
  - *Pinned by*: `tests/test_siesta_vibration_deck.py`.
- **I9 — Every mean field the PySCF script builds is configured by the
  dresser** — its two generated functions, `_mb_configure_scf` and
  `_mb_configure_theory` (§ 4.1, § 12) — on either method; no SCF setting
  is spelled twice.
  - *Holds in*: `pyscf/scf_setup.py`; every place the script builds a mean field.
  - *Pinned by*:
    `tests/test_vibration_render_gate.py::test_the_level_of_theory_is_set_in_one_place_every_mean_field_goes_through`;
    `tests/test_every_form_field_reaches_the_deck.py`.
- **I10 — Every parameter the form shows is honoured by the deck, or
  refused by name.**
  - *Holds in*: `validation/spectra.py`; checked by
    `tests/test_every_form_field_reaches_the_deck.py`.
  - *Pinned by*: the same test.
- **I11 — The kind's science check refuses what it does not know.** An
  engine configuration the dispatch does not name is refused, never given
  an empty verdict.
  - *Holds in*: `validation/spectra.validate_vibration_kind`.
  - *Pinned by*: `tests/test_vibration_render_gate.py`.
- **I12 — A cost claim is read from the code** (R8): the advisories say
  what the code skips, and what it cannot.
  - *Holds in*: `validation/spectra.py`; § 4.4, § 5.7.
  - *Pinned by*: review.
- **I13 — The Methods paragraph is composed once**: before the result
  exists, by one composer per engine; at load, only what the result settles
  is added — which infrared route ran, and the sentence of each infrared or
  Raman view shown (§ 4.10). The count it states is R2's, and the level of
  theory is `is_dft`'s.
  - *Holds in*: `spectra/methods.py`; `_loaded` in
    `web/blueprints/spectra.py`.
  - *Pinned by*: `tests/spectra/test_methods.py`; the infrared-only and
    solvated runs assert the text; `tests/data/the_deck.toml` the level of
    theory.
- **I14 — Absent is never zero** in the file, on both engines; the
  equilibrium energy's subgroup travels whole or not at all.
  - *Holds in*: `SpectraResults.__post_init__`;
    `spectra/vibrational_analysis.py`.
  - *Pinned by*: `tests/test_spectrum_results_e2e.py`, on both engines'
    runs.
- **I15 — One structure.** The result states its structure through the
  one serialiser (`Structure.to_dict(view=False)`), each writer building it
  once from what its deck already carries (§ 6.10, part 1) — never a hash of a
  structure kept elsewhere.
  - *Holds in*: `spectra/pyscf_vibration.py`; `spectra/siesta_vibration.py`.
  - *Pinned by*: review; the reader checks the structure against the
    result's own atom count, coordinates and held list (§ 6.7).
- **I16 — The derived per-mode values are written by one function, beside
  what they come from, on both engines, and checked on read**: the activity
  classes; the zero-point amplitude and displacement; each mode's
  mechanics (§ 6.11, part 3); a probed mode's nodes, weights, average, shift
  and marks (§ 6.11, part 4); and the modes themselves, against the force
  constants at the result's masses (§ 6.6). The element shares are a view
  over the per-atom shares the result states (§ 6.6).
  - *Holds in*: `spectra/derived.py`; `SpectraResults` (the check);
    `_loaded`.
  - *Pinned by*: `tests/spectra/test_activity.py`, `test_motion_share.py`;
    the probe's derived values by `test_vibration_mechanics.py`, and a
    stored average its energies contradict refused by
    `test_spectrum_results_e2e.py`; the end-to-end runs read them from each
    engine's file.
- **I17 — Every catalogue citation resolves** in `science/references.bib`,
  and every key the prose cites is an entry.
  - *Holds in*: the catalogue's citations, as the catalogue-refs test
    reads them.
  - *Pinned by*: `tests/spectra/test_methods.py`.
- **I18 — No second producer.** A deck is written by `prep` from a
  description, through `spec_for`; there is no engine command, and the
  Spectrum tab writes no deck.
  - *Holds in*: [`engines/pyscf.md`](?doc=engines/pyscf.md) § 1.
  - *Pinned by*: review.
- **I19 — A vibration's topic is the kind table's** — its folder in a
  project, `spectrum/` — as every calculation's topic is its kind's;
  nothing places or refuses a calculation by its folder.
  - *Holds in*: `kind_table.toml`; `projects.py`.
  - *Pinned by*: review.
- **I20 — Nothing of molbuilder's is pasted into a deck.** What the PySCF
  script runs, it imports from `mb_pyscf.pyz`, whose members load with
  molbuilder absent. A rule pasted in as source could read a name from its
  module that the deck never defines — so nothing is pasted.
  - *Holds in*: `runwrap.members`.
  - *Pinned by*: `tests/test_pyscf_bundle_runs_alone.py` and the
    end-to-end runs.
- **I21 — The SIESTA keyword set is verified again on any SIESTA upgrade**,
  against the table taken from the manual, each spelling matched as
  SIESTA's own reader matches it (`parse/fdf.py::fdf_key`) — never by
  `strings` on the program, whose joined keyword table matches any prefix
  (`FC.Displ` "matches" four times and is not a keyword).
  - *Holds in*: § 5.1.
  - *Pinned by*: review, on every upgrade.
- **I22 — The job writes the result, on both engines.** A vibration's
  `launch` ends with `<label>.spectra.json` in the attempt. The PySCF
  script writes it. On SIESTA the run's own steps write it: the force
  constants' record step writes the result files at the run's root, and the
  finish step, run once no call is left, writes it final (§ 5.11, part 3); a
  failure of either is the job's. Nothing after `launch` derives a run's
  result: `summarize` only reads results that exist — a displacement
  sweep's stages compared (§ 5.9), the Raman across the *Refine Raman*
  stages at a laser (§ 5.12, part 0.1, item 7).
  - *Holds in*: `runwrap` (the finish step); `DeckSpec.finish` →
    `Job.finish`.
  - *Pinned by*: `tests/test_siesta_vibration_e2e.py` — the launch alone
    leaves the spectrum.
- **I23 — What travels is one declared set, and it imports only what the
  job's environment carries.**
  - The finish's modules are its row's members in `runwrap.BUNDLES`
    (`runwrap.members`): its starting module and what each member says it
    imports beside the job (`TRAVELS_WITH`), gathered by one closure. Each
    is its own file, imported two ways.
  - At load, and in every function the finish calls, they import only the
    standard library, numpy and netCDF4 — the SIESTA job environments' own
    packages (`envs/recipes.py`) — and each other. netCDF4 writes the
    result's data file (§ 6.10, parts 5 and 6) and is imported at load, so a job whose
    environment lacks it stops at the `loads` check, before the engine
    runs.
  - A member's code that the finish never reaches may import what the host
    has: the host's typed reader.
  - *Holds in*: `runwrap.BUNDLES` (its `packages`); `runwrap.members`;
    `envs/recipes.py`.
  - *Pinned by*: the SIESTA end-to-end run, whose job's Python cannot
    import molbuilder; and on every batch:
    `test_every_module_a_member_imports_beside_the_job_travels_with_it`
    (every molbuilder module a member imports by a bare name, in any
    function — by its name beside the job or its own last name — is in the
    bundle, and no member imports molbuilder itself);
    `test_each_bundle_loads_on_the_packages_its_row_allows_alone` (every
    member loads from the bundle alone, on an isolated Python that may
    import only the standard library, numpy, netCDF4 and the members); and
    `test_the_shipped_vibration_finish_loads_its_readers_from_the_bundle_alone`,
    which imports the readers from the bundle alone and calls the result's
    charges check — a function's import of a package that does not travel
    is seen only when the function is called.
- **I24 — The force constants are taken at the relaxed geometry.** The
  run's plan step writes the `relax` call's last geometry as the
  force-constant call's `coordinates.fdf`, in that call's cell
  (§ 5.11, part 3); a sweep's later stage takes the first stage's `relax` call
  over, each file named for its stage (§ 5.11, part 6).
  - *Holds in*: `spectra/siesta_vibration.plan_call`;
    `jobset/submit._points_walk`.
  - *Pinned by*: `tests/test_siesta_vibration_e2e.py`.
- **I25 — A sweep's summary loses nothing and copies nothing.** Every
  stage's files stay in its attempt, and the record names them. The summary
  adds only the comparison — modes matched by shape, the frequency changes,
  the force-constant changes read from the raw `.FC` through the
  force-constant call's one reader (§ 5.11, part 6) — and flags only
  against a tolerance the person gave (§ 5.9).
  - *Holds in*: `spectra/displacement_sweep.py`.
  - *Pinned by*: `tests/test_siesta_vibration_e2e.py` (the sweep's record).

---

## 8. The pieces, and how the data flows

### 8.1 The file map

| file | role |
|---|---|
| `molbuilder/spectra/normal_modes.py` | `rigid_motions`, `vibrational_modes`, the force constants' layout both ways, the path on a stored block — which the reader's check and `Vibration.with_masses` ask — and a stored frequency's eigenvalue (`free_block`, `over_atoms`, `modes_of_block`, `eigenvalues_of`, § 6.2, § 6.6, § 6.11, part 6), each mode's sign by one rule (`signs_fixed`, `SIGN_TIE_RTOL`, § 4.5), which the assembly and `modes_of_block` apply, the modes of one frequency by the structure's symmetry and the table a result states them in (`symmetry_operations`, `degenerate_sets`, `SYMMETRY_TOL_ANG`, `SET_MIXING`, `degenerate_set_rows` by `DEGENERATE_SET_KEYS`, § 4.5), two calculations' modes one by one (`aligned_modes`, § 6.11, part 6), `vibrational_thermo`, `thermo_grid` over `THERMO_GRID_KEYS` (each row by those names), `vibrational_thermo_grid`, `thermo_block`, `vibrational_only_thermo`, `LOW_MODES_CAVEAT`, `THERMO_GRID_K`, `MODE_TEMPERATURES_BELOW_GRID_K`, `mode_temperatures` — the one harmonic path, the thermo sums, the grid's one assembly both regimes' grids are built by, the vibrational-only block both routes write and the entropy's one caveat (§ 4.7), and the modes' temperatures' one door (§ 6.6); travels in both bundles, `mb_pyscf.pyz` and `mb_vibration.pyz` |
| `molbuilder/spectra/pyscf_vibration.py` | `equilibrium_structure`, `homo_index`, `dipole_derivatives`, `mo_window`, `orbital_match`, `as_numpy` — the PySCF route's rules, which the vibration script calls inside its run, imported from `mb_pyscf.pyz` |
| `molbuilder/spectra/results.py` | `equilibrium_block`, `finite_or_none`, `SpectraResults`, `ModeData`, `ModeElectronicStructure`: <br/>• the relaxation's block both routes write (`relaxation_block`), the one rule its forces are judged by (`judged_force` → `JudgedForce`, R5, § 4.3, § 5.5), the warning a geometry above its criterion carries (`not_stationary_words`, `NOT_STATIONARY_CONSEQUENCE`) and the one decider of what the Hessian covered (`hessian_scope_of`) — the SIESTA finish's analysis and the PySCF script, from `mb_pyscf.pyz`, ask them; the one sentence a vibration holding every atom is refused in (`every_atom_held_words`, § 3.3), prep's check's and the SIESTA finish's own guard's; <br/>• the modes' one assembly both routes call, `result_modes` → `ResultModes` — the one harmonic path and the steps after it: each mode's record, the removed motions, the force constants, every row in the user order, and the degenerate sets the structure's symmetry makes (§ 4.5); <br/>• the schema, the version it writes (`SCHEMA_VERSION`) and what its reader declares of every version from the floor, read by key (`FAMILY`, § 6.1); <br/>• the reader's gates, and its check run with the force constants (`hessian_eh_per_bohr2`) and the axes the engine computed on (`computed_on`, `cell.engine_axis_kinds`, the host's); <br/>• the activity classes at serialisation; <br/>• `atoms_weighted()`, each atom's element and mass as the modes weight it (the species label's name, `Structure.chemical_symbols`, no lookup; the mass the result states) — the one reading the load door's shares, the derived values' masses, the free atoms' infrared, a displacement sweep's mode matching and `vibration()` ask; <br/>• the modes' temperatures the file states (`mode_temperatures_k`); <br/>• `vibration()`, its modes as `vibration.Mode`s; <br/>• an optical citation's states (`OPTICAL_STATES`, *left out* among them), the modes it computed (`modes_computed`) and whether it ran none, no mode on (`none_on`), § 5.12, part 0 |
| `molbuilder/oscillator.py`, `molbuilder/oscillator_state.py`, `molbuilder/distribution.py`, `molbuilder/sampling.py` | the generic tools ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1): one oscillator's mechanics and levels, a state built in steps, one coordinate's distribution, random streams and the statistics of arrays — all four in both bundles, beside `vibration.py` |
| `molbuilder/vibration.py` | a harmonic mode's numbers (§ 6.11), on the oscillator's mechanics: <br/>• the zero-point amplitude from any frequency, the mean quanta and spread; a mode's row of spreads and quanta and its names (`thermal_row`, `THERMAL_ROW_KEYS`); <br/>• the mode's geometry (`mode_over_atoms`, `largest_move`, `most_moving_atom`, `outermost_move_ang` and `outer_nodes_words` — the outermost move's one formula and the probe's sentence of it — `q_for_largest_move`, `atom_moves`, `displaced`, `coordinate_of`); <br/>• each atom's share of the motion and its sums (`motion_shares_of`, `shares_by`); the zero-point displacement and the largest zero-point move (`zero_point_displacement_ang`, `largest_zero_point_move_ang`); the reduced mass and force constant (`reduced_mass_amu`, `force_constant_mdyn_per_ang`); <br/>• the imaginary flag and the projection of a derivative onto a mode (`is_imaginary`, `projected_on_mode`, § 6.11, part 2); <br/>• a chain or a distribution bound to a mode — its draws, its own frames and the weights of frames placed elsewhere (`Mode.bind`, `ModeDistribution`, `Frames`, `weights_of_frames`); <br/>• the probe's rule, its record's derived values and its views (`OFFERED_NODES`, `probe_rule`, `probe_average`, `probe_marks`, `Probe`, `Mode.probe`, § 6.11, part 4); <br/>• `Mode`, `Vibration` (`mode`, `displaced`, `with_frequency_scale`, `with_masses` — the modes at other masses through the one harmonic path, `result_masses_amu`, `masses_given_amu`, `mass_source` — the degenerate sets, `degenerate_sets` (`DegenerateSet`), `Mode.degenerate_partners`, a set turned, `with_set_turned`, and two calculations' modes aligned, `aligned_to` (`AlignedMode`), each set's total of a strength, `degenerate_set_totals` — `motion`); the molecule's motion and its snapshots (`Motion`, `ModeSelection`, `Snapshots`, `Estimate`, `Parts`); <br/>• the bond check over the bonds its reader hands it — each bond's first-order part and straight-line stretch, the bonds' zero-point widths (`bond_rates`, `bond_stretches_of`, `BondStretches`, `Vibration.bonds`, `bond_zero_point_widths_ang`, § 5.10 ①); <br/>• the Raman step — its two rules (`RAMAN_STEPS`), its shape checked (`raman_step_fraction`), each mode's δQ by the rule (`raman_step_q`), the modes computed the rule could not take (`modes_the_step_could_not_take`) and the step in words (`raman_step_words`, § 5.11, parts 3 and 9); <br/>• the words a node, a probe of an imaginary mode and a list of modes are said in (`node_words`, `imaginary_probe_words`, `modes_words`). <br/>Asked by the result's derived values (`spectra/derived.py`), the displacement sweep (`spectra/displacement_sweep.py`: `DegenerateSet.of_rows`), the views (`spectra/infrared.py`, `spectra/raman.py`: the sets and their totals), its keys (`spectra/result_keys.py`: the probe's derived keys) and its data file (`spectra/datafile.py`: a thermal row's keys, the imaginary flag), the modes' one assembly both routes call (`spectra/results.py`, `result_modes`: the imaginary flag) and the PySCF script (its probe's node and imaginary-mode lines among them), the node counts the `frameset from-mode` command offers (`cli.py`: `OFFERED_NODES`, `DEFAULT_NODES`), the free atoms' infrared (`spectra/infrared.py`), the frame-set maker, the SIESTA Raman phases, the Raman step's readers — prep's count line (`siesta/vibration_phases.py`), the Raman view (`spectra/raman.py`), the Methods paragraph (`spectra/methods.py`, which names modes by `modes_words`, as prep's probe list does, `validation/spectra.py`)  and the reader of a result's optical citation (`spectra/results.py`) — the load door, `SpectraResults.vibration` and `postprocess.vibration`. Travels in both bundles, `mb_pyscf.pyz` and `mb_vibration.pyz` |
| `molbuilder/spectra/result_keys.py` | the result's keys, each block's, and what a writer states of each (`WRITTEN_KEYS`) — the reader's refusal and the data file's load check (§ 6.10, part 5) — and those a writer states only where known (`STATED_WHERE_KNOWN`, § 6.7); the force constants' key (`FORCE_CONSTANTS_KEY`); the way on a refused result names (`REFUSED_WAY`, the vibration's one wording of it: the reader's, the data file's and the optical calls' file's) |
| `molbuilder/spectra/activity.py` | the active/inactive decision per channel (§ 6.6): `channel_cut`, the verdict's one door and what it did at the share asked — `ChannelCut`, its `share`, `holds_a_band`, `band` and the cut as a view states it (`stated`) — `channel_cuts`, each channel at its own floor, the classes' (`classify_modes`); a mode's two marks and the class they make, the one combining rule (`marks_and_class`, over `classify_mode`) — the stored classes' and the load door's for the marks a page shows; the share's default and its one reader (`DEFAULT_ACTIVITY_SHARE`, `read_share`); the widest gap's names (`FOUND_WORDS`); the cut in words (`cut_words`), a strength's (`value_words`) and a share's (`share_words`); travels in both bundles |
| `molbuilder/spectra/derived.py` | the derived values a result states, stated once for both writers and the reader's check, each composed by `vibration` (§ 6.6, § 6.11, part 3): <br/>• each mode's imaginary flag (its frequency's sign, `vibration.is_imaginary`, which every derivation here reads), activity classes, zero-point amplitude and displacement, its share of the motion per free atom, largest zero-point move, reduced mass and force constant, and the `modes_thermal` block at the modes' temperatures; <br/>• a probed mode's nodes and weights, the levels' average and shift and the marks (`vibration.PROBE_DERIVED_KEYS`); <br/>• the modes against the force constants the result stores (`modes_disagreements`: the one harmonic path at the result's masses, § 6.6); <br/>• a block's stated list read one way (`stated_temperatures`), and a block that is not one, or states a key outside a mode's thermal row, refused (§ 6.7); <br/>• the masses the file states (`free_masses_of`); <br/>• the check's tolerance and its floor (`DERIVED_RTOL`, `DERIVED_FLOOR`, § 6.7); <br/>• the one rule of two frequencies (`eigenvalues_agree`, § 6.6), which a frame set read back at other masses asks too ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5); <br/>• the classes from a mode row's strengths at a share (`activity_classes`: the writers' and the reader's at the default, the load door's at the share asked); the degenerate sets checked against the structure and the modes (`sets_disagreements`, § 6.6), and each stored channel's band (`channel_bands`, the load door's). <br/>Travels in both bundles |
| `molbuilder/vibration_frames.py` · `molbuilder/chemistry.py` | the motion toolkit's host module — a run's folder read as a `Vibration` (`vibration_of_run`, `vibration_of`), which form a path is (`result_file_of`), the frame-set writer and reader, a mode's outermost move by its number (`outermost_move_of`), the page's readout ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1); the bond rule — `bonds_of`, covalent radii × `BOND_RADII_FACTOR` (1.2), `covalent_radius` — and the masses every deck states, `atomic_mass` ([`model/chemistry.md`](?doc=model/chemistry.md) § 4) |
| `molbuilder/spectra/selection.py` | the mode selectors and the window (§ 4.8); the weights of a SIESTA vibration's optical calls and their order — `read_order`, a mode's weight `mode_weight` (its line, else *Raman for*'s, `raman_for_picks`), and the pick's order `optical_queue` (§ 5.12, part 0) — and a motion's mode selection's window (`vibration.ModeSelection`); the modes an explicit list names of a run's count, and those it names that are none (`listed_modes`) — the one answer the run's selector, the PySCF script's word on the numbers it drops, prep's count and the Methods paragraph ask; a window in words, `frequency_range_words`, the one wording a selection's window step, the Methods paragraph and the PySCF deck say a window in; travels as `mode_selection` |
| `molbuilder/spectra/methods.py` | `render_methods_md`, `with_ir_route` and its sentence `ir_route_sentence` (§ 4.10), its keys read by `references.cited_keys`; `siesta_methods_text`, the force-constant route's paragraph (§ 5.5), and its Raman sentence, `siesta_raman_sentence`, `with_siesta_raman_route`; the views' sentences at load, `with_infrared_view` and `with_raman_view` (§ 5.10 ②, § 5.11, part 10); travels in `mb_vibration.pyz` |
| `molbuilder/spectra/infrared.py` | the free atoms' infrared from the run's charges, or a PySCF result's from its dipole change, each mode marked at the share asked and the cut stated — `infrared_view_of`, the one door, over `infrared_view` and `dipole_view`; `read_ask` (§ 5.10 ②); a light's direction in words, the one way every view names it (`direction_words`), and the view's `partition_words` on the wire, the partition as every page names it, SIESTA's table's words (`siesta_grammar.CHARGE_PARTITIONS`) |
| `molbuilder/spectra/datafile.py` · `molbuilder/ncdata.py` · `molbuilder/stepsdata.py` | the result's data file, `<label>.spectra.nc` — its variable table, its schema and its reader's declaration (`FAMILY`), every version from the floor read by key (§ 6.10, part 5); the data-file framework every file is written and read through (`ncdata.Var`, `write_group`, `exported`, `as_tables`, [`model/datafiles.md`](?doc=model/datafiles.md)); the runs' steps an export composes, `<label>.steps.nc` (`stepsdata`, [`model/datafiles.md`](?doc=model/datafiles.md) § 9.5) |
| `molbuilder/spectra/optical_data.py` | the optical calls' data file, `<label>.optical.nc` — its variable table, writer and reader, `read_optical_data` (§ 5.11, part 8), each frame's HOMO–LUMO gap among them (§ 5.12); the Raman step's variable and attribute, the Raman view's file's too (`RAMAN_STEP_VARS`, `step_attrs`, `step_of`) |
| `molbuilder/spectra/raman.py` | the Raman at a laser — `raman_view` (its spectra cut lower with `cut_ev`), `raman_view_of`, `read_ask`; the run's width and cutoff (`run_broaden_ev`, `run_cutoff_ev`), a column's verdicts judged by the one relative rule (`judged_raman`, `RamanJudged` -- a view's own and the table's merged column) and the three cuts lower (`cut_estimate`, `CUT_SHARES`, § 5.12), their energies in words by `units.energy_words`; `<label>.raman.nc`'s variable table and `read_raman_data` (§ 5.11, part 10) |
| `molbuilder/spectra/raman_stages.py` | a calculation's Raman across its *Refine Raman* stages — `raman_stages`, `refining` and `why_no_refinement`, and for a result on disk `raman_stages_of`, the load door's and *Write the table*'s (§ 5.12, item 5); the table as a file — `raman_stages_path`, its record `raman_stages_record`, the one writer `write_raman_stages`, its printed form `raman_stages_text` (§ 5.12, part 0.1, item 7); the one merge rule, `merges_of`; each stage's weights, states and places for the page, `weights_of` (§ 5.12, part 0.2): a composition of the one-result view, the sweep's stage reader and the run's index, no reader of its own |
| `molbuilder/spectra/export.py` · `molbuilder/calculation_export.py` | a vibration calculation's export — `export`, `result_path`, `name_of` (§ 5.11, part 10); the one composition of an export — `asked_export` → `AskedExport` — which the command, `postprocess.export` and the Results tab's route all take; the one road to an export on disk, which the command and `postprocess.export` share — `export_into` → `WrittenExport`; the Results tab sends the composition as one attachment, writing nothing on disk |
| `molbuilder/siesta/vibration_phases.py` · `molbuilder/spectra/vibration_points.py` · `molbuilder/runpoints.py` | the phases of a SIESTA vibration run — `PHASES`, `Call`, the optical calls' one layout (`optical_calls`), what is to come (`queue_of`, `raman_for`, `LEFT_OUT_WHY`, § 5.12, part 0), a stage's weights read and written (`stage_weights`, `write_stage_weights`), each mode's state and place (`mode_queue`, part 0.2) and its states' one order (`MODE_STATE_ORDER`, which the Raman view asks too), a call's index entry (`point_entry`), an optical call's side in words (`SIDE_WORDS`, the one spelling `Call.words` and the Raman view's side not done say it by), the count's words (`count_words`) and the run's size in words (`run_size_words`) (§ 5.11, parts 3, 7 and 9); the run of points' declaration (`POINTS`, a `jobset.points.PointsOf`, the kind table's `[vibration.on.siesta.points]`); the run's index, its stamps and its rules (`runpoints`, [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)) — what prep, launch's walk, `status`, the Results ladder and the run door read |
| `molbuilder/postprocess.py` | a script's one import ([`model/parse.md`](?doc=model/parse.md) § 3): the vibration — `vibration`; its views — `infrared_view`, `raman_view`, `activity_classes`, `degenerate_set_totals`; a mode's rows — `is_imaginary`, `largest_move`, `projected_on_mode`; across *Refine Raman* stages — `raman_stages`, `write_raman_stages`, `read_raman_order`, `raman_queue`, `next_optical_call`; the Raman step — `RAMAN_STEPS`, `raman_step_q`, `raman_step_words`; its files — `read_spectra_data`, `read_optical_data`, `read_raman_data`, `read_steps_data`, `atom_index_map`, and `export`; the motion toolkit's — `write_frame_set`, `read_frame_set`, `outermost_move`, `frame_rows`, `weights_for_set`, `reaveraged`; and the generic tools `Oscillator`, `states`, `dist`, `oscillator`, `sampling` ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1) — each handing its question to the module that owns it |
| `molbuilder/spectra/vibrational_analysis.py` | the analysis, engine-neutral: `vibrational_analysis` — a free-atom block, masses, geometry, held set, frame and the structure whole → `SpectraResults`, its modes from `results.result_modes`, its forces judged by `results.judged_force` (§ 4.5, § 5.5); the one remedy for a geometry off its stationary point, `nonstationary_remedy`, which prep and the PySCF deck write too (§ 5.5) |
| `molbuilder/spectra/siesta_vibration.py` | the SIESTA run's Python: `plan`, `record`, `pick` and `finish-run`, the vibration's own steps — `plan` and `record` run by each call's report steps around its engine, `pick` by the pick script before each optical call, `finish-run` once no call is left; `read_force_constant_run`, and a force-constant call's runs, `call_parts` (§ 5.11, part 6); `main`, which the entry of `mb_vibration.pyz` runs, and `VERBS`, the steps it runs, which a kind's record may name (`finish`, the analysis by hand, is none) (§ 5.5, § 5.11, part 3) |
| `molbuilder/parse/engines/siesta_epsimg_reader.py` · `parse/engines/siesta_epsimg.py` | an optical call's `.EPSIMG`: its one reader, travelling, and its registered parser (§ 5.11, part 7) |
| `molbuilder/parse/engines/siesta_eig_reader.py` · `parse/engines/siesta_eig.py` | an SCF's `.EIG`: its one reader (`read_eig`, `Eig.homo_lumo_gap_ev`), travelling, and its registered parser (§ 5.12) |
| `molbuilder/parse/engines/siesta_frames.py` | a SIESTA reading made the parser's Frames — `trajectory_of`, `structure_of`, travelling: the `relax` call's record is of its trajectory, and the record step's geometry rows its structures (§ 5.11, part 3) |
| `molbuilder/jobset/submit.py` · `jobset/materialize.py` · `monitor.py` | the one walk of a run of points (`_points_walk`, `_walk_script`, its loop step following a container's next-point, § 5.12); the run and its calls opened, a warm launch's take-over (`open_sweep_run`, `HandOver`); each call's member monitor, its report steps (`_point_main`) and the run's `notify` (§ 5.11, parts 3, 6 and 7a) |
| `molbuilder/spectra/displacement_sweep.py` | a SIESTA displacement sweep's summary: `match_modes` (by shape), each mode's row `mode_rows` (a set's members rank for rank), `collect_sweep`, `sweep_path`, `write_sweep`, `sweep_table_text` — `<label>.fc-sweep.json` (§ 5.9); which stages take part is `sweep_stages`, each stage's newest result `stage_results` |
| `molbuilder/parse/sidecars/raman_stages.py` | the table file's one reader, the registry's parser of `<label>.raman-stages.json`, claiming the file by its role (`runfiles.ROLE_RAMAN_STAGES`), reading it by key (`FAMILY`) and refusing a record of another schema in its words (`RamanStagesRecordFileParser`, `RamanStagesRecordError`); the record's schema, which the writer writes (`RAMAN_STAGES_SCHEMA`) — `postprocess.parse(path)` reads it (§ 5.12, part 0.1, item 7) |
| `molbuilder/parse/sidecars/fc_sweep.py` | the sweep record's one reader, the registry's parser of `<label>.fc-sweep.json`, claiming the file by its role (`runfiles.ROLE_FC_SWEEP`), reading every version by key (`FAMILY`) and refusing a record of another schema in its words, its way on `jobset summarize task` writing it again (`FcSweepRecordFileParser`, `FcSweepRecordError`); the record's schema, which the summary writes (`SWEEP_SCHEMA`); `/api/spectra/sweep` reads the record through it for the Results tab's sweep page (§ 5.9) |
| `molbuilder/spectra/vibration_sum.py` | the summary `jobset summarize task` adds up for a vibration, the kind table's `sum` part (`SUM`): a SIESTA displacement sweep, from `displacement_sweep`'s reader and writer (§ 5.9), and the Raman across the *Refine Raman* stages at the laser asked, through `raman_stages`'s composer and writer (§ 5.12, part 0.1, item 7); its options, each with the rule it applies by (`jobset.summarize.SumOption`) |
| `molbuilder/parse/fdf.py` | the reader of decks: `read_deck` inlines `%block Label < Filename` as libfdf reads it, for every reader of a deck's file (§ 5.11, part 4) |
| `molbuilder/parse/engines/siesta_fc.py` | `read_fc`, `hessian_from_fc` — the `.FC` reader (§ 5.4) |
| `molbuilder/sidecars/spectra.py` | `write_spectra_payload` (the one writer of the file: a payload built phase by phase, as the PySCF script does) and `dump_spectra_json` (a results object, through it), `parse_spectra_json`, `read_vibration_result` (a result from either of its files) |
| `molbuilder/pyscf/vibration_deck.py` | the PySCF deck composer, the `VibrationConfigView`, the relaxation / gradient / thermo / IR-only blocks |
| `molbuilder/pyscf/vibration_emitters.py` | the emitted blocks: constants, the molecule, the equilibrium SCF, the Hessian, the displaced-point sweep, the IR projection, the electronic-structure loop, the Methods fragment |
| `molbuilder/pyscf/scf_setup.py` | the generated SCF and DFT dressers (I9) |
| `molbuilder/siesta/vibration_deck.py` · `siesta/input.py::spec_for` · `siesta/layout.py::FC_SECTION` · `siesta/warm-files.toml` | the SIESTA deck (§ 5.3) |
| `molbuilder/config/pyscf.py` · `config/siesta.py` · `data/catalogue.template.toml` | the fields and the catalogue rows of § 3 |
| `molbuilder/transport/sort.py` · `molbuilder/atom_permutation.py` | `sort_by`, `SORT_KEYS`, `apply_order` — `sort_by` sets the copy's `atom_order` and refuses a remapped input; the record itself — `Permutation`, the type of the structure's `atom_order`, read from a dict by its one reader (`Permutation.from_dict`), `map_to_user_index` and `map_to_engine_index` — and the free atoms, the held-first order's tail, which the path, both routes' results, the PySCF script's frozen mask and the SIESTA deck's force-constant range ask too (`free_atoms`, § 4.5) — in `atom_permutation`, which travels with the finish and the PySCF script (§ 5.2; `model/overview.md` § 2.2a) |
| `molbuilder/deck_record.py` | the molbuilder blocks' grammar and their one JSON reader, with `extract_engine_offset`, `extract_vibration_record`, and `extract_atom_metadata`, the atom-metadata block, whose order record the structure module reads (`structure.order_record_in`) (`model/overview.md` § 2.2a) — below `script_emit`, which writes the blocks, so the finish can read the three beside the job (§ 5.3) |
| `molbuilder/validation/spectra.py` · `validation/__init__.py` | the two kinds' checks and the dispatch (§ 3.3): the count before the run on the axes the engine computes on (`modes_of`, through `results.computed_on`), held indices outside the structure and every atom held refused by one check each, both engines', the refusal said alone — every atom held in the vibration's one sentence of it (`results.every_atom_held_words`); the probe's listed modes the run does not have, named (§ 4.8) |
| `molbuilder/spectra/siesta_rung.py` | a SIESTA vibration's stage, the kind's `rung` part prep asks (`siesta_vibration_rung_of`): the held-first copy (`transport/sort.sort_by`), its run of points in phases, and the force-constant deck's `vibration` block (§ 5.2, § 5.3, § 5.11) |
| `molbuilder/jobset/prep.py` · `jobset/_cli.py` · `jobset/materialize.py` | prep's conductor, which asks the kind's stage for the structure the decks describe (`spectra/siesta_rung.py`, above), the phases' decks and the finish onto the stage's job; `describe`'s kind gate; the bundle brought into each attempt |
| `molbuilder/runwrap.py` | the run wrapper — its banner names the held atoms from the deck's one spelling, and it runs each call's two report steps, which run its plan and record steps, the finish among them (`PointOfRun`, `_point_block`); `BUNDLES`, one row per bundle — `VIBRATION_BUNDLE`'s, what travels for the finish and the verbs its entry answers (§ 5.5), `PYSCF_BUNDLE`'s, what the PySCF script imports (`engines/pyscf.md` § 3) — and its doors `bundle`, `members`, `build` and `verbs`; `bundles_for`, the one list of what travels beside a deck |
| `molbuilder/web/blueprints/spectra.py` · `build.py` · `results.py` | the tab page, `/api/spectra/load` and `_loaded`; *Write the table*'s `/api/spectra/raman-stages` (§ 5.12, part 0.1, item 7); the schema, preflight and *Send to Task setup* doors; the one export route, `/api/export` (`model/datafiles.md` § 5a) |
| `molbuilder/web/templates/_spectra_inspector.html` | the spectrum tab's page, served by `GET /partials/spectra-inspector` (`web/blueprints/results.py`) into the Results tab: the elements `lib/spectra/core.js` reads and fills; the bar's boxes labelled by the export's asks' rows, the animation's temperature box by the load route's label, and the infrared's choices the view's own ([`web/spectra.md`](?doc=web/spectra.md) § 2.1, § 3.2) |
| `molbuilder/web/static/lib/inspectors/fc-sweep.js` | the sweep record's presenter on the Results tab (§ 5.9) |
| `molbuilder/web/static/spectra/viewer.js` · `lib/spectra/core.js` · `lib/inspectors/spectra.js` · `lib/spectrumchart/` · `lib/vibrationview/` · `lib/task-handover.js` · `task-setup/viewer.js` | the tab, the shared engine, the presenter, the chart, the animation, the hand-over, the stage tab that prints the commands |

### 8.2 The data flow

The road of § 2.1 at the level of the modules that carry it:

```mermaid
flowchart TB
  subgraph DESCRIBE["describe — the browser or the CLI"]
    ST["the structure pair<br/>.xyz and .molstruct.json, its held labels"]
    CAT["the catalogue narrowed to the kind<br/>→ the form → &lt;label&gt;.template.toml"]
    TJ["task.json: calculation vibration,<br/>the engine, one stage, freq"]
  end
  subgraph PREP["prep task — jobset/prep.py"]
    G["validation.validate: the kind's checks,<br/>spectra_render_checks or siesta_vibration_checks"]
    SORT["SIESTA: transport/sort.sort_by held-first,<br/>the copy carrying its order record"]
    D["spec_for → prepare_deck<br/>PySCF: pyscf/vibration_deck.py, one script<br/>SIESTA: siesta/input.py, one deck per phase"]
  end
  subgraph JOB["launch task — one job"]
    PY["the PySCF script, its rules from mb_pyscf.pyz:<br/>relax → SCF → the Hessian over the free atoms<br/>(dipole_derivatives) → results.result_modes, the one path →<br/>thermochemistry → strengths and α → the probe"]
    SR["SIESTA's run of points, submit._points_walk:<br/>the relax call → the fc call → the optical calls"]
    REC["mb_vibration.pyz record, after the fc call:<br/>read_force_constant_run, the call whole<br/>(each part's siesta_fc.read_fc) → the Hessian's free block →<br/>vibrational_analysis → results.result_modes, the user order back →<br/>the optical calls planned by the Raman step"]
    FIN["mb_vibration.pyz finish-run, once no call is left"]
    W["sidecars.spectra.write_spectra_payload:<br/>.spectra.json and .spectra.nc<br/>optical_data: .optical.nc"]
  end
  subgraph READ["reading — on the host"]
    RD["read_vibration_result → SpectraResults:<br/>every version from the floor, by key,<br/>every derived value checked"]
    LOAD["POST /api/spectra/load:<br/>classes at the share, the numbers in words,<br/>each mode's swing, the probe's views,<br/>the infrared and Raman views"]
    VIEW["the Results tab"]
    PP["molbuilder.postprocess:<br/>vibration, infrared_view, raman_view"]
    EXP["the export, spectra/export.export:<br/>the data files, .steps.nc, .raman.nc"]
  end
  ST --> G
  CAT --> G
  TJ --> G
  G --> SORT --> D
  G --> D
  D --> PY
  D --> SR
  SR --> REC --> FIN
  PY --> W
  REC --> W
  FIN --> W
  W --> RD
  RD --> LOAD --> VIEW
  RD --> PP
  RD --> EXP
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
| `POST /api/spectra/load` | parse an existing `.spectra.json` into display data (`{ok, results, run}`), with what only the server computes (§ 6): each mode's classes at the share asked (`activity_share`, said back) and each number's words beside its mark; the element shares; each mode's swing (`modes[].swing`, [`web/spectra.md`](?doc=web/spectra.md) § 4.2); each probed mode's probe (`modes[].probe`, § 6.11, part 4); the frame-set readout for the state the dialog asks, the bond check's lines with it — no bond's numbers (§ 6.11, part 1); the infrared and Raman views asked (§ 5.10 ②, § 5.11, part 10), and the Raman across the stages where the result is a merged run of a calculation with *Refine Raman* stages (`raman_stages`, `raman_stages_said`, § 5.12, item 5); typed errors |
| `POST /api/spectra/frameset` · `frameset from-mode` | a mode's own frame set in any state, written as one pair by the motion toolkit's one writer — the page's *Write frame set…* and the command ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6) |
| `GET /api/spectra/sweep` | a SIESTA displacement sweep's record, `<label>.fc-sweep.json`, read through its parser for the Results tab's sweep page (§ 5.9) |
| `POST /api/spectra/raman-stages` · `postprocess.write_raman_stages` | the Raman across the *Refine Raman* stages written as `<label>.raman-stages.json` — the page's *Write the table* and a script, through the one writer the summary writes it by (`raman_stages.write_raman_stages`; § 5.12, part 0.1, item 7) |
| `GET /api/export` · `jobset export` · `postprocess.export` | a vibration calculation's data files, its runs' steps and its Raman view at a laser, one zip or a folder outside the calculation (§ 5.11, part 10) |
| `molbuilder.postprocess` | a script's one import: the vibration it computes with (§ 6.11, part 6), the views (§ 5.10 ②, § 5.11, part 10, § 6.6), the Raman step (§ 5.11, part 9), the data files' readers (§ 6.8) |
| `describe` · `jobset prep` · `jobset launch` | the same road from a terminal (§ 2.1); the run ends with the result |
| `jobset summarize task [--tolerance-cm1 X] [--laser-nm NM]` | a SIESTA displacement sweep's comparison, `<label>.fc-sweep.json` (§ 5.9); the Raman across the *Refine Raman* stages at the laser named, `<label>.raman-stages.json` (§ 5.12, part 0.1, item 7) |

---

## 9. Validation status

What has been measured against an outside answer; the tests that hold each
rule are § 10.

**Validated, with numbers:**

- the rank rule against PySCF's own analysis on free molecules (§ 4.5);
- water with its oxygen held through the whole road: three modes, three motions
  removed, every mode orthogonal to every removed pattern in the mass metric;
- the free-atom Hessian against compute-everything-and-slice, Hartree–Fock
  and DFT, with and without dispersion (§ 4.4); the wavenumber constant
  against PySCF's derivation to 1·10⁻⁹, $\sum m\lvert L\rvert^2$ at 1.00000000 on every
  path; the analytic $d\mu/dR$ matching the finite-difference one to
  8.4·10⁻⁵, so its axes are in the right order (transposed it would differ
  by 0.52); the analytic route's Hessian, with its two corrections, the
  plain one's to 6.7·10⁻¹⁶ (§ 4.5, § 4.6);
  both rendered decks parse, import their bundle and run to exit 0 (I20);
- benzene-1,4-dithiol (BDT) free against BDT with both sulfurs held, at
  one geometry (§ 11;
  [`science/normal-modes.md`](?doc=science/normal-modes.md) § 9);
- infrared at band level: water at B3LYP/def2-SVP inside the literature
  windows, with bend > asymmetric > symmetric; a free CO₂ reproducing
  mutual exclusion (its numbers are § 11's);
- the `.FC` units and the `.FCC` shape on H₂ (§ 5.4); the test suite's CO₂
  (§ 0) with its carbon held, listed last, on SIESTA through `jobset` — its
  held-first deck a cyclic reorder of the input, the result back in the
  user order (§ 5.5);
- SIESTA's infrared from the charges (§ 5.10 ②) on CO₂ with its carbon
  held: a field along z sees neither bend, along x neither stretch; each
  stretch's dipole change opposes the oxygens' net motion; no bend moves
  charge into or out of the free oxygens, and the symmetric stretch does;
  how much of the other stretch the symmetric one keeps depends on the
  mesh, not the relaxation's tolerance — the runs and their numbers are
  [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
  § 7;
- **the relaxation, measured** on H₂ with one atom held (GGA/DZP, SIESTA,
  the road end to end: an optimization calculation, its final frame
  exported from the Results tab, the vibration on the structure pair), at
  the default step $\delta$ = 0.0212 Å (0.04 Bohr):

  | input geometry | largest force component on the **free** atom at the reference step (eV/Å) | $\omega$ (cm⁻¹) |
  |---|---|---|
  | the experimental 0.741 Å, unrelaxed | 1.274 (1.274 on the held atom) | 3358.0 |
  | relaxed to `MD.MaxForceTol` 0.02 eV/Å (0.7744 Å) | 0.0068 (0.011 on the held atom) | 3024.4 |
  | relaxed to 0.001 eV/Å (0.7745 Å) | 0.00006 (0.004 on the held atom) | 3022.3 |

  The missing relaxation costs a tenth of the frequency; the tolerance, two
  wavenumbers (the held atom keeps the force that holds it, which is not
  judged — R5). The same relaxed bond at three steps $\delta$ — most of the
  frequency's drift with $\delta$ numerical, the grid the likely cause, not
  isolated — and the block's asymmetry on this axial bond are
  [`science/normal-modes.md`](?doc=science/normal-modes.md) § 4b.6 C.

**Not checked**: the infrared and Raman strengths have not been compared
mode by mode with another code's, so absolute strengths carry that caveat;
what is still to be validated is the plan's
([`plans/plan.md`](?doc=plans/plan.md)).

---

## 10. The tests, by what each proves

The Raman run's own tests are § 5.11, part 13, the order its calls run in
and its *Refine Raman* stages § 5.12, and the record's § 6.11, part 7; this
list maps the rest.

- **The two held labels** (§ 2.3a): the decks hold both, every other kind
  `frozen_atoms` alone, geomeTRIC's `$freeze` and the checks' shares
  (`tests/test_siesta_vibration_deck.py::test_a_vibration_holds_both_held_labels_and_every_other_kind_the_first`);
  an atom in both held once (`::test_an_atom_in_both_held_labels_is_held_once`);
  the progress log before the run and the run script's banner
  (`tests/data/held_atoms.toml`, its last three rows); each label back on
  its atoms through a real SIESTA run
  (`tests/test_siesta_vibration_e2e.py::test_a_vibration_holding_both_held_labels_gives_each_back_on_its_atoms`);
  the result's reader and its two data files' `held` columns
  (`tests/spectra/test_normal_modes.py::test_a_vibrations_result_holds_both_held_labels_and_its_data_file_says_so`,
  `::test_a_vibrations_optical_data_file_marks_both_held_labels_held`); the
  relaxation record compared by the spectrum's own label
  (`tests/test_transport_on_a_real_junction_e2e.py::test_a_vibration_of_the_relaxed_pair_is_judged_by_what_it_held`).

- **`tests/spectra/test_normal_modes.py`** — every row of the science
  chapter's acceptance table: the rank rule alone, no engine; and the modes'
  one assembly (§ 4.5) on a model block — the assembly as the PySCF script
  calls it (the user order, no record) and the SIESTA finish's analysis
  (`vibrational_analysis`, § 5.5) on a held-first copy with its order
  record stating one record: the free list, the modes,
  the removed motions and the force constants in the user order, the
  finish's thermochemistry counting the motions removed (§ 4.7). The
  script's own lines after its call — the rigid count its thermochemistry
  states, the signed ω its full RRHO takes — are the PySCF end-to-end
  runs' below (`tests/test_vibration_e2e.py`: the held water's
  `n_rigid_removed`, the free water's full-RRHO zero-point energy). And
  what a result's reader and its doors ask of its rows: a thermochemistry
  row read by its names, whatever their order, and one naming them
  otherwise refused
  (`::test_a_thermochemistry_row_is_read_by_its_names`, § 4.7, § 6.2); the
  classes at another share asked of a result's mode rows, a `Mode` or a
  row stating no frequency refused naming what holds one
  (`::test_the_classes_at_a_share_take_the_files_mode_rows_and_name_what_else`,
  § 6.6). Each mode in one direction (§ 4.5): one block states one sign in
  whichever order it was computed, every mode by the rule, on the model with
  no symmetry above; the assembly on a mirrored water in either listing of
  its hydrogens, and the carried methanol at other masses, state each by
  the rule
  (`::test_each_mode_is_stated_in_one_direction`); mirrored components
  broken by 4·10⁻⁵, as the carried methanol's, and by 4·10⁻³, as the
  carried CO₂'s, turn no mode
  (`::test_a_symmetry_broken_in_the_last_digits_turns_no_mode`). The
  modes of one frequency (§ 4.5): a pyramid of springs' two pairs read from
  its threefold axis, kept where a spring the mesh stiffens splits a pair
  by 10 cm⁻¹ — beyond any frequency tolerance that keeps two modes apart —
  where an atom sits 0.003 Å off and with ¹⁵N, merged into one set of three
  where a spring is 3 % stiffer, and gone with a deuterium or with a
  hydrogen under a label of its own
  (`::test_the_degenerate_sets_are_the_structures_symmetrys`); a pyramid in
  a hexagonal cell, however written, its six operations
  (`::test_a_structure_in_a_cell_has_its_operations_however_written`); a
  set turned by coefficients or a rotation, orthonormal, spanning the set,
  at its frequency, its spread the calculation's, two turns the one turn
  by their product (`::test_a_set_turned_is_the_same_set_at_its_frequency`),
  and each turn that is none refused by name
  (`::test_a_turn_that_is_no_turn_of_a_set_is_refused`); a turned and
  flipped copy aligned back whole, and the deuterated pyramid aligned to it
  by sign alone, each of its pairs met within its span
  (`::test_two_calculations_are_aligned_mode_for_mode`), an alignment to no
  like vibration refused
  (`::test_an_alignment_to_no_like_vibration_is_refused`); the carried
  CO₂'s atom map read from its result file and a copy stating other sets
  refused (`::test_a_results_atom_map_and_its_sets_are_read_from_the_file`);
  the sweep's matching of a turned pair, whole
  (`::test_the_sweep_matches_a_turned_pair_as_one_set`), and a split pair
  turned past the half turn compared rank for rank
  (`::test_the_sweep_compares_a_sets_members_rank_for_rank`); the data
  file's set table holding sets of unequal size, a key it does not know
  refused at the write
  (`::test_the_data_files_sets_table_holds_sets_of_any_size`); a mode set
  apart in a turned vibration's motion at a scale, its unscaled frequency
  said as the result's or as its combination's, by its own coefficients
  (`::test_a_modes_unscaled_frequency_is_said_as_whose_it_is`); a set's
  total the same in every turn
  (`::test_a_sets_total_is_the_same_in_every_turn`), its wrong arguments
  refused by name (`::test_totals_given_wrongly_are_refused_by_name`).
- **`tests/test_transport_sort.py`** — beside TranSIESTA's sort, the
  held-first order's tail: the free atoms of a held set, ascending, and an
  index that is no atom refused (`atom_permutation.free_atoms`, § 4.5).
- **`tests/test_vibration_e2e.py`**, on PySCF runs:
  - the mode count against PySCF's own analysis (the rank gate);
  - the water run: the relaxation, three modes, the thermochemistry, and
    the viewer loading it. The file states every atom's mass
    (`chemistry.atomic_mass`'s) and every mode's derived values, which its
    reader checks — red with the writer's derivation removed, and with the
    script made to run on masses other than PySCF's own, which it refuses;
  - infrared alone, inside water's windows, with its route recorded;
  - the solvated chain;
  - frequencies unmoved by asking for infrared;
  - water with its oxygen held, every mode stated by § 4.5's rule, and the
    free-atom block check;
  - the probe on the modes an explicit list names, and no other;
  - an equilibrium SCF that cannot converge: the run read *failed*, its
    reason the stop naming that SCF, never a clean end
    (`::test_a_run_whose_scf_cannot_converge_ends_failed_saying_which`,
    § 4.3);
  - on this machine's GPU (§ 4.4): a held water's Hessian from one rebuild
    on the CPU without density fitting, its SCFs on the GPU, the run saying
    what it rebuilt
    (`::test_a_held_water_on_the_gpu_takes_its_hessian_on_the_cpu`); a free
    water's where its SCF ran when gpu4pyscf takes the Hessian of its
    class, rebuilt on the CPU only where it does not, the check before the
    Hessian saying which
    (`::test_a_free_water_on_the_gpu_takes_its_hessian_where_its_scf_ran`)
    — each finishing with three modes, neither saying *coverage gap*;
  - at prep alone, in `tests/data/the_deck.toml`: a list the reader cannot
    take, refused; a setting that enters nothing, said to (a pressure with
    atoms held, a window outside `all`); a Hartree–Fock deck naming no
    functional and no grid, and the warnings that say so; its dispersion
    correction applied as written (§ 4.10); a probe list naming modes the
    run lacks counted at prep and in the Methods paragraph by the modes it
    names, the others named, and one naming none warned, its Methods saying
    no per-mode data were computed (§ 4.8, § 4.10); every atom held refused
    at prep before a deck exists, saying nothing of the run it refuses
    (§ 3.3).
- **`tests/test_pyscf_relaxation_outcome_e2e.py`**, on H₂ started at
  0.95 Å, far from its minimum, made on the road with the real PySCF, its
  stage's values set as Task setup saves them — a vibration's relaxation
  and where its run stops:
  - under `proceed`, one step allowed, the Hessian taken at the geometry
    reached, the result's `relaxation.converged` the judged force against
    `geom_gmax` — false — and its warning saying *in 1 step*
    (`::test_proceed_keeps_the_geometry_and_the_result_says_so`, § 4.2,
    § 4.3);
  - a structure stated relaxed: no relaxation run — the phase *not
    requested* from the first write, no step taken — and the gradient
    check measuring the statement, H₂ there not stationary, its warning the
    one remedy (`::test_a_structure_stated_relaxed_is_measured_not_relaxed`,
    § 4.3, § 4.9);
  - past the job's time limit, no spectrum: the run ends *failed*, saying it
    stopped before the time limit before the spectrum was written, a
    launch again starting it over from its deck
    (`::test_the_wall_stops_a_vibration_before_its_spectrum`,
    [`engines/pyscf.md`](?doc=engines/pyscf.md) § 3.9); the probe past its
    time limit the same, the stop never written as a node's failed SCF
    (`::test_the_wall_stops_a_probe_and_its_node_is_not_a_failed_scf`,
    § 4.8);
  - a relaxation that ran out of steps, its geometry checked for a
    vibration: *against a target of …, not reaching it*
    (`::test_halt_stops_the_rung_and_keeps_the_geometry_it_reached`, § 2.2);
    the policies its optimization runs show — `halt`, `continue` — are
    [`engines/pyscf.md`](?doc=engines/pyscf.md) § 3's.
- **`tests/test_pyscf_raman_outside_check_e2e.py`**, on the shared water's
  run — the outside check of § 4.6: each stretch's stored Raman activity
  against the central difference of PySCF's polarizability at
  $\pm\delta Q$ along it, from two water vibrations made on the road at
  those geometries, within 3 %; the shared water's polarizability its
  measured mean, 0.786 Å³, within $10^{-3}$ Å³; and each stretch's stored
  polarizability change (`polarizability_derivative_ang2_per_amu12`) that
  central difference itself, component by component, within 3 % of its
  largest. Red with the projection doubled, a step divided twice, the unit
  factor dropped, the tensor left in Bohr³, or a stored tensor turned or of
  the wrong sign. And R5 on those pushed waters, each stated relaxed with
  its oxygen and first hydrogen held: its largest force judged over its one
  free atom alone against `geom_gmax`, the figure over every atom recorded
  beside it and never judged
  (`::test_a_geometry_off_its_minimum_is_judged_on_its_free_atoms_alone`,
  § 4.3).
- **`tests/test_siesta_vibration_deck.py` ·
  `tests/test_siesta_relax_run_e2e.py` ·
  `tests/test_siesta_vibration_e2e.py`**:
  - the force-constant deck prep writes for the `fc` call on the test
    suite's CO₂ (§ 0; O O C, the carbon held — the held-first deck a cyclic
    reorder of the input), read as the engine reads it: the free atoms the trailing range,
    nothing relaxing, the kind's start state, both charge partitions at
    every step;
  - the record table of § 2.2 on a relaxation run made on the road: a
    matching record's information line, a looser record's warning, another
    geometry, another level of theory or engine — what the difference does
    said, the basis's reach among the settings — the unticked offer to skip
    naming the run that relaxed it, and no record accepted with a warning, at
    prep too (`tests/test_siesta_vibration_deck.py`); the record naming its
    run and saying it in words, a relaxation taken over naming the run that
    computed it, and the spectrum viewer's *Relaxation* line showing those
    words;
  - the whole SIESTA road through `jobset` on the test suite's CO₂ — one
    run of calls, its calls, index, result and notifications; the force it
    judges the free atoms', as SIESTA printed them at the force-constant
    run's undisplaced step, beside every atom's, the held carbon's larger
    and never judged (§ 5.5);
  - every atom held refused by prep in the check's one sentence, no deck
    written — the box unticked, or the structure stated relaxed
    (`test_siesta_vibration_deck.py::test_every_atom_held_is_refused_by_prep`,
    § 5.8, § 3.3);
  - every mode of a SIESTA result stated by § 4.5's rule, its held-first
    run put back in the user order; every optical push along its result's
    own mode, its coordinate side × δQ (`_the_optical_record`, on the CO₂
    run and on its relaunch after a stop; § 4.5, § 5.11, part 10);
  - a displacement sweep's later stage finished by hand saying the
    tolerance its relaxation ran to, the result's own, never its stage's
    (`test_siesta_vibration_e2e.py::test_a_later_stage_finished_by_hand_says_the_tolerance_its_relaxation_ran_to`,
    § 5.5, § 5.9); a sweep's row naming its run and state once (§ 5.9);
    the sweep's two stages of the CO₂ matched by the one alignment, every
    overlap whole, the bend pair's members compared rank for rank
    (`::test_a_displacement_sweep_compares_every_stages_force_constants`,
    § 5.9).
- **`tests/test_siesta_vibration_e2e.py::test_the_results_tab_shows_a_siesta_vibrations_free_atoms_infrared`**
  — the test suite's CO₂ with the box ticked, then the Results tab: the
  free atoms' infrared shown on open, its bar and *Update*, what a run with
  no Raman and no probe shows and hides, and the thermochemistry's labels —
  a page test, listed with the others in
  [`web/spectra.md`](?doc=web/spectra.md) § 10.
- **`tests/spectra/test_raman.py` ·
  `tests/test_siesta_vibration_e2e.py::test_the_raman_at_a_laser_holds_co2s_symmetry_and_exports_whole`
  · `::test_the_page_asks_the_raman_at_a_laser_and_exports_it`** — the
  Raman at a laser (§ 5.11, part 10):
  - Kramers–Kronig against a Lorentz oscillator's closed form and beside a
    narrow line; a run widened after it against the wider spread;
  - on the test suite's CO₂ at 150 Ry (§ 0), at 633 nm, light along z: the
    antisymmetric stretch reads 0.5 % of the symmetric one — 0.231 against
    44.8 Å⁴/amu, the two stretches' mixing at that mesh;
  - the export, NetCDF and CSV, read back through `postprocess` and
    `xarray` equal to the load door's view, each source named by its
    sha256, nothing written into the calculation;
  - the view and the export at a hundredth of the strongest, the
    antisymmetric stretch inactive;
  - the page asking the laser: its columns and summary, the share's box,
    and its Export;
  - the laser and the width read as every door reads a number, numpy's
    among them, a truth value or a text refused naming the ask
    (`test_raman.py::test_an_asked_laser_or_width_is_read_as_every_door_reads_a_number`);
    a width a hair below the run's refused naming the two apart
    (`test_raman.py::test_a_width_below_the_runs_is_refused_naming_both_apart`);
    a Raman
    view asked of a result with no spectrum to take a laser to saying what
    the result offers — a PySCF result's stored activities, on the carried
    methanol
    (`test_raman.py::test_a_result_with_no_spectrum_to_take_a_laser_to_says_what_it_offers`);
    a run with Raman off the setting that turns it on, on the test suite's
    CO₂ run with *Compute Raman* left off, its default
    (`tests/test_siesta_vibration_e2e.py::test_a_raman_view_of_a_run_with_compute_raman_off_names_the_setting`,
    the ticked run).
- **`tests/test_engine_offset_reaches_every_deck.py`** — a vibration's
  force-constant deck keeps the engine's frame of a structure read back from
  a run, its input stated relaxed or not, read from the `fc` call's deck as
  the engine reads it; the input's relaxation record left out, while its
  calculation record still sets the electronic state.
- **`tests/test_vibration_e2e.py` · `tests/test_displacement_sweep.py`** —
  modes matched by shape on free water made on the road (atoms of unequal
  mass): two modes that swap places found, a mixed pair's overlap the
  mass-weighted cosine; a PySCF vibration refused by `summarize task` on
  the road.
- **`tests/data/the_deck.toml` · `tests/test_vibration_render_gate.py`** —
  the deck runs the science check; an unknown engine class is refused.
- **`tests/test_every_form_field_reaches_the_deck.py`** — every offered
  parameter changes what the engine runs.
- **`tests/test_spectrum_results_e2e.py`** — what a real run's file holds
  and the load door serves, on each state a run leaves:
  - the round trip; the free-atom invariant;
  - a file of another version read key by key, its version said — the
    result, a later molbuilder's and 2.92.0's (its degenerate sets worked
    out from its modes and structure), through the load door, its notes the
    answer's `X-Molbuilder-Said`, and a script's reader; its data file and
    the optical calls' file, a later molbuilder's, through the script's
    readers (`::test_a_file_of_another_version_is_read_its_version_said`);
  - the probe at the nodes on a real water (§ 6.11, part 7), its panel and
    table reading the served view;
  - the water's Raman cells, each its number in the door's words and its
    mark at a share typed in the box; the CSV's `raman_active_share_0.1`;
    kept through a reload; and the box cleared, greyed at the default again
    (`web/spectra.md` § 2.1, § 3, § 7);
  - the probed water's infrared cells the same, the CSV's numbers as served
    beside `ir_active_share_0.1`;
  - a share named alone for the water's export refused, its marks' place
    named, no laser asked (§ 5.11, part 10).
- **`tests/test_vibration_mechanics.py` · `test_vibration_mechanics_e2e.py`**
  — a mode's mechanics and the probe's views against the science's closed
  forms and CODATA, and a real PySCF H₂ end to end (§ 6.11, part 7). A
  vibration's script door (§ 6.11, part 6): a value its calls cannot take —
  a coordinate, a frequency scale, a mode's number of `2.0` — refused by
  name (`::test_a_value_a_vibrations_calls_cannot_take_is_refused_by_name`),
  a number numpy holds taken at every door
  (`::test_a_number_numpy_holds_is_taken_at_every_door`), and which run a
  folder was read as kept by the views of that read
  (`::test_what_reading_a_vibration_said_is_kept_by_its_views`); frames at
  one position refused in their own words
  (`::test_frames_at_one_position_are_refused_in_their_own_words`,
  [`vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1).
- **`tests/spectra/test_activity.py` · `test_motion_share.py` ·
  `test_selection.py` · `test_methods.py` · `test_config.py` ·
  `test_blueprint.py`**:
  - the derived classes; the element shares; the selector's rules — `skip`
    none, `all` every mode inside the window (`range` the same arm), an explicit
    list ignoring it — the one the script imports — and the order of the optical calls
    (`read_order`, § 5.12, part 0); the prose, its citations and the
    provenance rows of § 6.4; the run's Raman sentence for each step; the
    defaults; the page and the load's refusals;
  - the Methods paragraph (§ 4.10): the whole-body projection said once,
    citing [Ghysels2007] only where atoms are held, on both engines
    (`test_methods.py::test_the_whole_body_projection_is_said_once_cited_where_atoms_are_held`);
    the Raman method said once, in the engine's own sentence
    (`::TestRenderMethodsMdPreRun::test_the_raman_method_is_said_once_by_the_engines_sentence`);
    an explicit list counted as the modes it names of the run's, and said
    as listed where no structure counts them
    (`::TestRenderMethodsMdPreRun::test_an_explicit_list_is_counted_as_the_modes_it_names`,
    `::TestRenderMethodsMdPreRun::test_with_no_structure_an_explicit_list_is_said_as_listed`);
    the infrared route's sentence naming its subject, after the probe's
    (`::test_the_infrared_routes_sentence_names_its_subject`); a view's
    sentence naming the light as the page does, on the carried CO₂
    (`::test_a_views_sentence_names_the_light_as_the_page_does`);
  - the probe's orbital window (§ 4.8): each node's the equilibrium's
    length, cut to it or padded with null, by the rule the script imports
    (`test_methods.py::test_each_nodes_window_has_the_equilibriums_length`);
  - on the carried methanol, a script's infrared view marked at a share,
    and the load's classes at a share asked: the weakest infrared band
    (mode 4, 6.4·10⁻³ of the strongest) and the weakest Raman band (mode 2,
    7.1·10⁻³) inactive at a hundredth, each in its own channel, each class
    the two verdicts', the share said back, the file unchanged, a share
    outside (0, 1) a 400; a partition asked of its infrared — the engine's
    own dipole change — read by the one rule of a partition, one SIESTA's
    table holds unused, a misspelled one refused by name
    (`test_blueprint.py::test_a_dipole_results_infrared_reads_the_partition_by_its_rule`,
    § 5.10 ②);
  - a channel the run never asked answering no band
    (`tests/test_spectrum_results_e2e.py`, on a water with Raman off).
- **Which run a folder is read as, and what is refused after it** (the
  user, 2026-12-02: a refusal after a folder's resolution names the run
  too), on the carried runs:
  - every folder of a calculation read as the run it names and said; the
    outermost move refusing a folder that is not a run's own; a run holding
    no result refused naming it and its state; a path the run door cannot
    read refused by name — a file where its folder goes, a stage the
    description no longer holds — and a calculation of another kind, or
    with no run yet; a refusal after the resolution naming that run first
    (`tests/test_vibration_frames.py`:
    `::test_a_folder_of_a_vibration_calculation_is_read_as_the_run_it_names`,
    `::test_the_outermost_move_refuses_a_folder_that_is_not_a_runs_own`,
    `::test_a_run_that_holds_no_result_is_refused_naming_it_and_its_state`,
    `::test_the_run_door_refuses_a_path_it_cannot_read_by_name`,
    `::test_a_calculation_the_run_door_cannot_read_a_run_of_is_refused_by_name`,
    `::test_a_refusal_after_a_folder_is_read_as_its_run_names_that_run_first`;
    [`vibration-frames.md`](?doc=engines/vibration-frames.md) § 1); the
    sentence of a run whose launch record does not read, its state never
    called ended, is seen by no test: no run of the road leaves such a
    record;
  - the export's: a run read with no result refused, never another
    exported, and the which-run sentence first in a refusal after it, at a
    script, the command and the Results tab alike
    (`tests/test_a_scripts_export.py::test_a_run_read_with_no_result_is_refused_never_another_exported`,
    `::test_a_refusal_after_a_folder_was_read_as_a_run_names_that_run`;
    § 5.11, part 10);
  - a path in no calculation refused in one door's words, at a script and
    the command; `atom_index_map` on a carried run saying what it cannot
    map, its way on; a script's door loading as its first import
    (`tests/spectra/test_script_doors.py`:
    `::test_an_export_of_a_path_in_no_calculation_is_refused_in_one_doors_words`,
    `::test_the_atom_index_map_of_a_carried_run_says_why_it_has_none`,
    `::test_a_scripts_door_loads_as_its_first_import`; § 6.8).
- **The number rule's rows** — one finite real number, numpy's too, never a
  truth value or a text, a count a whole number
  ([`vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1, *Four
  facts*; `units.finite_number`, `units.whole_number`): its one door and
  the toolkit's doors (`tests/test_oscillator_states.py`, mapped in
  [`vibration-frames.md`](?doc=engines/vibration-frames.md) § 8); a frame
  set whose count rows are no whole numbers read as a person's is seen by
  no test (no writer of the road writes one);
  the frame-set write route's mode and frame count
  (`tests/spectra/test_blueprint.py::test_a_frame_sets_mode_or_count_that_is_no_whole_number_is_refused`);
  a chart's export, its numbers finite and its gaps the fill
  (`tests/test_chart_table.py::test_a_charts_export_takes_finite_numbers_and_gaps_alone`).
- **The version words of a vibration's files**
  ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b):
  a data file of another schema handed to each
  reader — the optical calls' file to the result's, the result's to the
  optical calls' and the Raman view's, a Raman view to the runs' steps' —
  named as what it is, no way on; a JSON handed to a data file's reader
  refused in its own kind, a run's folder said a folder
  (`tests/test_a_file_that_does_not_read.py::test_a_data_file_of_another_schema_is_named_as_what_it_is`,
  the carried CO₂); each file below its floor — the result before its
  version 9, its data file and the optical calls' file before molbuilder
  2.72.3, the Raman view before its version 5 — refused with the family's
  way on, and each of them a
  later molbuilder wrote read, its version said
  (`tests/test_reading_by_key.py::test_a_file_is_read_by_key_and_acted_on_by_what_it_holds`,
  its rows *vibration result*, *vibration data*, *optical calls*, *Raman
  view*).
  The atom index asked of a data file cut short — said in the same
  opener's words (`ncdata.opened`) — is seen by no test: no run writes
  one.
- **The page's tests** — the chart, the animation, the viewer's state, the
  phase indicator, the send to Task setup and the form's locks
  (`tests/spectra/test_spectrumchart_*.py`, `tests/test_vibrationview_*_js.py`,
  `test_spectra_transition_js.py`, `test_the_viewers_follow_a_real_run_e2e.py`,
  `test_spectra_no_spectrum_sentence_e2e.py`, `test_task_setup_tab.py`,
  `test_spectrum_form_e2e.py`) — are [`web/spectra.md`](?doc=web/spectra.md)
  § 10's, and so are the load route's and the frame-set routes' answers
  to what the page asks (`tests/spectra/test_blueprint.py`): a refused ask
  its own kind, naming its box by its label; the dialog's refused state
  naming its box.
- **`tests/test_warmfiles.py` · `tests/validation/test_siesta.py`** — the
  carry rows; the keyword table the deck is checked against.
- **Fixtures**: `tests/fixtures/psml/` — the H, C and O pseudopotentials a
  live run needs. The saved runs a test may read are the carried methanol
  and CO₂ and the model molecules whose modes are known on paper
  ([`process/testing.md`](?doc=process/testing.md) § 0); every other run a
  test needs, it makes.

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

**Benzene-1,4-dithiol (BDT) free and with both sulfurs held — the real
case.** One RHF/STO-3G
geometry, 14 atoms. Free: $3\cdot14 - 6 = 36$ modes. Held: one surviving turn
about the S···S line (the sulfurs sit *on* it), $3\cdot12 - 1 = 35$ modes. The
ring C–H stretches agree to 0.001 cm⁻¹ between the two runs; the S–H
stretches fall by $\sqrt{\mu_{\mathrm{free}}/\mu_{\mathrm{held}}} = 0.984641$ (measured 0.984673 and
0.984664); kept, the turn is a 36th number, at
−0.93 cm⁻¹ at the minimum and **96.78 cm⁻¹ off it**, in the middle of the real
vibrations, which is why it is removed before the solve and never spotted
after ([`science/normal-modes.md`](?doc=science/normal-modes.md) §§ 1, 4.1, 9).

**CO₂ on SIESTA — the road.** The test suite's CO₂ (§ 0, § 5.5) and the
carried CO₂ (§ 1.5): listed O O C with the carbon held, the held-first deck
a cyclic reorder of the input, four modes — a degenerate bend pair in the
(x, y) plane, two stretches along z — two motions removed, every atom
reported by its own index in the user order.

**CO₂ — mutual exclusion.** A centrosymmetric molecule's infrared-active
modes are Raman-silent and vice versa. On a free CO₂ computed on PySCF,
nothing held — the run the activity rule was designed on, whose numbers
`tests/spectra/test_activity.py` holds the rule to: 653.45 cm⁻¹ (×2) infrared
32.85 km/mol and Raman-silent; 1388.81 Raman 14.74 Å⁴/amu and infrared-silent;
2460.11 infrared 613.04 km/mol. The silent entries came back as residue —
4.8·10⁻⁹ km/mol in the infrared, 3.6·10⁻⁹ to 7.5·10⁻⁸ Å⁴/amu in the
Raman — which is what § 6.6's activity rule exists for. With both oxygens held
the free carbon sits *on* the O···O line, the surviving turn moves nothing,
and $n_{\mathrm{rigid}} = 0$ — the trap a table of cases gets wrong.

**A molecule on a metal — the layered model, and the test the person owns.**
The model has three layers:

```text
             molecule                ← free
       Au atoms bonded to it         ← free (the "active" layer)
       deeper Au layers              ← held
       bulk-like Au                  ← held
```

Every Au atom stays in the quantum calculation; only the free ones enter the
Hessian. Holding the substrate makes it infinitely rigid, so the answer is
converged layer by layer: molecule only, then +1 active Au layer, +2, +3,
comparing the modes that are mostly molecular. The result files make two
such runs comparable by their own contents — `free_atom_idxs`,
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
| **stage** · **ladder** · **tier** | a stage (the code's `Rung`) is one entry of a description's list of stages, each with its own settings; the ladder is that list; a tier — coarse, medium, tight — is a preset of convergence settings a stage can take. A vibration has one stage, `freq` — on SIESTA one run of calls (§ 5.11) — or several in a displacement sweep (§ 5.9) |
| **the structure pair** | a structure's `.xyz` and its `.molstruct.json`, written together by the structure codec; the second holds the labels, the held atoms among them |
| **user order** | the order the person's structure lists its atoms in — the order every result, file and message counts atoms by, from 0 (§ 5.2) |
| **the sorted copy** · **the order record** | the copy of the structure SIESTA is given, its held atoms first, and the `atom_order` its deck states that undoes the sort (§ 5.2) |
| **deck** | the engine input `prep` writes: the PySCF script, the SIESTA `.fdf` |
| **dresser** | the two generated functions every mean field of the PySCF script is configured by, `_mb_configure_scf` and `_mb_configure_theory` (§ 4.1) |
| **bundle** | a zip of molbuilder's own modules that travels beside a job, since the job's Python has no molbuilder installed: `mb_pyscf.pyz` beside a PySCF script, `mb_vibration.pyz` beside a SIESTA vibration's calls ([`configuration.md`](?doc=configuration.md) § 2.3) |
| **settings gate** | the checks `prep` runs before it writes a deck — the same function as the Spectrum tab's live checks (§ 3.3) |
| **phase** | two related senses. **(1)** one of the five things a result tracks, each with its flag — `phase_relaxation`, `phase_frequencies`, `phase_ir`, `phase_raman`, `phase_es`: `empty`, `running`, `complete` or `not requested` (§ 4.9); the PySCF script's numbered blocks, *Phase 0* to *Phase 4*, close them. **(2)** on SIESTA, one of the run's three kinds of call — `relax`, `fc`, `optical` — the code's word (`PHASES`) and § 5.11's; each closes its own flags: `relax` `phase_relaxation`, `fc` both `phase_frequencies` and `phase_ir`, `optical` `phase_raman` (§ 5.11). Outside § 5.11 this document says *the `relax` call*, *the `fc` call*, *the optical calls* |
| **call** | one SIESTA run inside a vibration's run, in a folder of its own — the `relax` call, the `fc` (force-constant) call, each **optical call** (one SIESTA run with its optical calculation on, at the equilibrium or at $\pm\delta Q$ along a mode, § 5.11) |
| **run of points** | one run made of several engine runs — its calls — walked by one job; its words, data and steps are [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)'s (§ 5.11) |
| **the walk** | the job's script that runs a run's calls one after another, each in its own folder, with the vibration's own steps between them (§ 5.11, part 3) |
| **the index** | `<label>_01_freq.points.json` at a run's root: every call the run holds — what it is, where its inputs came from, its outcome (§ 5.11, part 7) |
| **record step** · **finish step** · **the finish** | the vibration's own steps beside SIESTA (§ 5.11, part 3): the record step runs after each call — after the `fc` call it writes the modes into the result and plans the optical calls; the finish step runs once no call is left and writes the result final. *The finish* is the two together, as § 5.5 says |
| **report step** | the monitor bundle's two steps around each call's engine, `point started` and `point ended`: they stamp the index, run the vibration's own steps and send the run's events (§ 5.11, part 7a) |
| **warm** · **cold** · **take over** | a stage launched again: warm, the default, takes over each call done in the stage's last run — copies it into the new run as it is — and runs the rest; cold (`--cold`) takes nothing over and runs every call again (§ 5.11, part 6) |
| **hand-over** | whatever a call or a run takes from another run: the files copied, and the record naming where they came from ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4; § 5.11). The Spectrum tab's own passing of a description to Task setup is its button, *Send to Task setup* |
| **the state saved before the group's first launch** | the checkpoint of the calculation's folder every group's first launch saves; *going back* to it is restoring that checkpoint and preparing the group again — the commands, § 5.5 |
| **way on** | what a refusal or a warning says to do next |
| **result** · **result files** | `<label>.spectra.json`, and beside it `<label>.spectra.nc` and, on SIESTA, `<label>.optical.nc` (§ 6.9) |
| **the load** | the server's answer when a page opens a result, `POST /api/spectra/load`: the file's own fields, and the views only the server computes (§ 6) |
| **route** | the way a number was obtained: an engine's whole way to the modes (§ 4, § 5), and within it the way each strength was obtained (`ir_route`, `raman_route`, § 4.6) |
| **view** | a number computed when it is asked, from what the result stores, and never written into the result: the infrared along a direction, the Raman at a laser, the classes at another share, a mode at another temperature or at other masses, the probe's slope and coupling (§ 6.6, § 6.11, part 1). An export may write a view into a file of its own (`<label>.raman.nc`), outside the calculation |
| **door** | the one function every caller asks for one fact, so the fact has one answer — the load's, a script's and an export's alike (`infrared_view_of`, `raman_view_of`, `channel_cut`, `read_share`) |
| **zero-point amplitude** · **zero-point width** | a **mode's** $Q_{\mathrm{zp}} = \sqrt{\hbar/2\omega}$, in amu½·Å — the unit the Raman step's fraction counts in (§ 5.11, part 9); a **bond's** r.m.s. spread of its length in the ground state, in Å — the yardstick of the bond check (§ 5.10 ①). Both formulas, and where they come from, are [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b.1 and § 2b.6 |
| **$Q$** · **$L$** | a mode's coordinate, in amu½·Å, and its canonical pattern — each atom's move per unit $Q$, in amu⁻½, zero on a held atom, normalised so $\sum_k m_k\lvert L_k\rvert^2 = 1$; the geometry at $Q$ is $R_0 + Q\,L$ (§ 4.5, § 6.3) |
| **thermal spread** $\sigma(T)$ | the spread of a mode's coordinate $Q$ in its thermal state at temperature $T$, $Q_{\mathrm{zp}}\sqrt{\coth(\hbar\omega/2k_BT)}$ — $Q_{\mathrm{zp}}$ at 0 K ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2) |
| **frame** · **frame set** | a geometry along one or more modes with the weight it carries in an average; a set of them, written as one structure pair ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5). In § 5.11 a frame is also an optical call's geometry and its ε₂, one row of `<label>.optical.nc`, frame 0 the reference geometry |
| **probe** | PySCF's per-mode electronic-structure check: an SCF at each node of a mode, its orbital energies recorded, and how they move with the mode read from them (§ 4.8; § 6.11, part 4) |
| **node** | one of the probe's geometries along a mode — the points of the mode's thermal state that the Gauss–Hermite rule places; the record lists the middle one (the equilibrium) first, index 0, and a message counts from 1, *node 1 of 3*. In § 5.11, *the node* is also the machine a job runs on |
| **Gauss–Hermite rule** | $m$ points and weights that give a Gaussian distribution's average of any polynomial up to degree $2m-1$ exactly; the places and weights for three, five and seven are [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5.1's table |
| **channel** | one kind of strength: the infrared, or the Raman |
| **share** | three different numbers: a free atom's **share of a mode's motion** (`motion_share`, § 6.3); the **activity share**, the share of the strongest real mode's strength above which a mode is active (`activity_share`, § 6.6); and **the even part's share** of a probe level's change, the part of it even in $Q$ against the part odd in it (`even_share`, § 6.11, part 4) |
| **mark** | a channel's verdict on one mode — *active* or *inactive* — drawn beside its number (§ 6.6); and a probe orbital's `degenerate`, `reordered` or `noise` (§ 6.11, part 4) |
| **band floor** · **no band** | the absolute strength — 10⁻³ km/mol for the infrared, 10⁻³ Å⁴/amu for the Raman — at or below which a channel's strongest strength means the channel **holds no band**: nothing to take a share of, every mode with a strength inactive (§ 6.6) |
| **the carried runs** | the PySCF methanol and the SIESTA CO₂ molbuilder ships with its examples, which every `>>>` example reads (§ 0) |
| **the test suite's CO₂** | the same CO₂ at a 150 Ry mesh, made again by the SIESTA end-to-end tests; the numbers it gives are the tests' (§ 0) |
| **RRHO** | rigid-rotor harmonic-oscillator: the gas-phase thermochemistry of a free molecule — electronic, translational, rotational and vibrational sums |
| **`axis_kind`** | the structure's own statement, per axis, of `isolated`, `periodic` or `transport`; with the cell it decides which turns cost nothing |
| **Γ** | the centre of the Brillouin zone, $q = 0$: every repeated cell moving in phase — the only point this calculation computes at |

---

## 13. References

Cited by key; entries and their verification records are in
`science/references.bib`, the science
document's § 11 annotates the ones the rules rest on. Used here:
[Head1997], [LiJensen2002], [Besley2008], [Ghysels2007], [Vester2024],
[Tao2021], [QChemPHVA], [ASE2017], [Ghysels2010], [Wilson1955],
[Komornicki1979] (dipole and polarizability derivatives), [Greenler1966]
(the surface selection rule, § 4.6), [Grimme2010]
(the D3 dispersion correction), [Grimme2011] (its Becke–Johnson damping),
[Caldeweyher2019] (D4), [Sun2018], [Sun2020] (PySCF),
[Galperin2007], [Frederiksen2007] (vibrations in molecular junctions and
inelastic transport, the transport connection of § 5.6), [Gillet2013] (the
Raman tensor at a laser, complex, § 5.11, part 10), [Ochterski1999] (the reduced
mass and force constant by Gaussian's convention, § 6.11, part 3).
