# Vibration — the calculation, on PySCF and on SIESTA

**Role:** contract — **the master document for the `vibration` calculation
kind.** What the calculation is, how each engine computes it, what the script
and the deck contain, what the result file holds, and which rules the code is
checked against. Where this document and the code disagree, the code is wrong
or this document is out of date — and the second is fixed first. Three
sub-documents hold parts of it whole (§ 0): the SIESTA run of points
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)),
that run's Raman ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md))
and the vibration record
([`engines/vibration-record.md`](?doc=engines/vibration-record.md)).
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
[`model/atom-index.md`](?doc=model/atom-index.md) § 3 (what a reorder may do);
[`science/validation.md`](?doc=science/validation.md) (the gate the kind's
checks run in); [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
(the motion toolkit — frames from these modes);
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
(the theory of averaging over the modes' motion);
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
(reading a vibration's results in Python). **Open items:** [`plans/plan.md`](?doc=plans/plan.md).

---

## 0. How to read this document

These documents share this subject, and each owns one kind of statement:

| document | owns | read it when you want to know |
|---|---|---|
| [`science/normal-modes.md`](?doc=science/normal-modes.md) | **why** — the derivations, the rank rule for the motions that are not vibrations, stationarity, masses, the rules R1–R8 and the acceptance test | why a held-atom run reports fewer modes than $3\,N_{\mathrm{free}}$, and why that number is a rank and not a table; and, in its § 4b, both engines' workflows step by step |
| **this document** | **what and how** — what the calculation computes on each engine, what the script and the deck contain, what the result file holds, what the code must keep true; its three sub-documents below hold the SIESTA run, its Raman and the vibration record | how a run works end to end, where a number in the file comes from, what to check the code against |
| [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) | **the SIESTA run of points** — the run's shape, its folders and files, the walk, the one deck writer, a call that does not end normally, a launch again, the records and the monitor, the result, each phase's settings, its tests | how a SIESTA vibration's one run goes, call by call |
| [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) | **a SIESTA vibration's Raman** — the Raman step, the strength at a laser and its export, Raman in steps (the weights, the *Refine Raman* stage, the table across the stages), its tests | how far each optical call pushes, how a Raman strength at a laser is computed, how to refine the Raman in steps |
| [`engines/vibration-record.md`](?doc=engines/vibration-record.md) | **the vibration record** — the `vibration` module: what the file holds and what is a view, the per-mode record, the probe, the data files and the reader, `postprocess.vibration` and its calls, its validation and its rules | where each per-mode number comes from, and how to compute with a result's modes in a script |
| [`web/spectra.md`](?doc=web/spectra.md) | **the tab** — the Spectrum tab, its *Send to Task setup*, the viewer, the chart, the animation, and how an absent number is drawn | what a person sees and clicks |
| [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) | **the method of a SIESTA vibration's infrared and Raman** — the charges, the infrared, the Raman step and the optical calls, the strength at a laser, the verdict, what is measured and what the method assumes | why a SIESTA run computes its infrared and Raman the way [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) and [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) run them, and how far those numbers hold |
| [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) | **the theory of averaging over the modes' motion** — one mode in each of its states, the whole molecule as independent modes, the frames that compute the average | why a set of frames averages a property correctly |
| [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) | **frames from the modes** — the motion toolkit: a state for each mode, snapshots of the whole molecule, one mode's own frames, the frame set they are written as; the generic tools' rules (its § 9.1; their worked examples, [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) § 10) | how to make frames from a vibration's modes, and what a calculation over frames reads of them |
| [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) | **reading a finished vibration in Python** — a guide with worked examples, binding nothing | how to compute with a result in a script |

**A student** reads § 1 (the calculation in one page, with the eight rules
in one line each), § 2 (the road), § 4 and § 5 (the two routes, with
pseudocode and diagrams), then § 11 (worked examples), and takes the
science documents for the derivations. **A developer** reads § 2, § 3 (the
parameters), § 6 (the result file), § 7 (the invariants), § 8 (the pieces),
§ 9 (validation) and § 10 (the tests) — and, for the parts they own, the
three sub-documents and their tests — and checks the code against § 7. **A
person computing with a result** reads [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6 (*Reading it, and
computing with it*) and the guide,
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md).

**Section numbers.** One section is long and split into numbered parts:
§ 6.10 (the structure the result states, and its data file). "§ 6.10,
part 4" is part 4 of § 6.10, whose heading starts "4."; a bare "§ 4" is
always this document's § 4. A section of another document is named with
its document — the three sub-documents number their own sections from § 1.

**Words.** A word of the project's — its tabs, files and steps — is in the
README's word index ([`README.md`](?doc=README.md)); a science term (SCF,
DFT, CPHF), in [`science/overview.md`](?doc=science/overview.md) § 8. Each
word this document gives a meaning of its own — *kind*, *phase*, *call*,
*stage*, *route*, *view*, *probe*, *node* and the rest — is defined once, in
the glossary (§ 12), and in a line where it is first used.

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
  the Raman step's two rules ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 6), their numbers in
  [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
  § 3.2b;
- **a 500 Ry CO₂ relaxed more tightly** (to 0.001 eV/Å) — an older run made
  by hand, whose numbers are kept in that chapter's § 7.

Each `>>>` example runs on copies of the two carried runs in a scratch
folder — never your projects folder — made by these lines. On a run of
your own, give the folder of the run that holds its result in place of
`methanol/01_freq/run-0`: `01_freq/run-<n>`, `run-0` after a first launch
and a new run at every launch ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6).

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

| | **PySCF** [Sun2018, Sun2020] | **SIESTA** [Soler2002, Garcia2020] |
|---|---|---|
| suits | isolated molecules, small clusters | periodic slabs, surfaces, junctions |
| basis | Gaussian functions | numerical atomic orbitals |
| how it gets $H_{AA}$ | **analytic** second derivatives, for the free atoms (§ 4.4) | **central differences** of its analytic forces: nudge each free atom, read every force (§ 5) |
| frequencies + mode shapes | yes | yes |
| infrared / Raman strengths | yes (§ 4.6) | infrared from the run's charges, the free atoms' (§ 5.10 ②); Raman from the run's optical phase ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)), at a laser the person names after the run ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2) |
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
run's result writer calls it wherever it runs (§ 5.5;
[`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8). There is no second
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
stops ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4); its mode 3, at 1108 cm⁻¹, is the C–O stretch.
CO₂'s mode 3, at 1245 cm⁻¹, is the **antisymmetric stretch** — one C–O
bond shortens as the other lengthens, both oxygens moving the same way
along z — and mode 4, at 1305 cm⁻¹, the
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
    R2 --> R3["optical calls<br/>at ±δQ along each mode on"] --> R4["the run's end"]
    OUT["&lt;label&gt;.spectra.json and .spectra.nc<br/>on SIESTA also &lt;label&gt;.optical.nc,<br/>by the run's result writer as the run stands"]
    RP --> OUT
    R2 --> OUT
    R3 --> OUT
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

On SIESTA the run's result writer writes the result as the run stands,
when [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8 says; the PySCF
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
the one stage, `freq`, is one run of SIESTA calls ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)): unless the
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
([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4). It refuses any engine but the two named.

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
| **unticked** (the default) | the calculation **relaxes first**, at the template's convergence settings — recommended tight, a largest remaining force of about 0.01 eV/Å — and then takes the second derivatives at the relaxed geometry. On PySCF that is Phase 0 of the one script (§ 4.2); on SIESTA it is the **`relax` call of the one run** ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 1), whose last geometry the run's step before the force-constant call writes as that call's coordinates ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3) |
| **ticked** | the person states the structure is already relaxed **at this level of theory**. Nothing is relaxed; the tool measures the forces at the starting geometry and, above the template's force tolerance, **warns in plain words that the frequencies will be off** — never refuses, because the statement is the person's to make. The hint beside the box says the same before the run is paid for. A structure read back from a run enters unmoved, in the engine's frame, as every stated origin does ([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 6.0, *Every stated origin is kept*): the force minimum on the grid it was found on |

Why the warning is plain and the default is to relax: an unrelaxed
structure is the one error that looks like a result — H₂ sent through
unrelaxed is off by a tenth of its frequency, while two relaxation
tolerances differ by two wavenumbers (§ 9 holds the measurement).

**How the tool answers the ticked box with numbers**: PySCF's script checks
the forces at the input geometry (§ 4.3); on SIESTA the run's result writer ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8)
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
([`model/parse.md`](?doc=model/parse.md) § 5b.1) — beside `info.calculation`,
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
| ticked | present, for these coordinates | the engine, the run it came from, the tolerance, the steps and the largest remaining force are shown; each item of *For these coordinates* below a **warning**, and two info lines |
| unticked | present, for these coordinates, within this calculation's tolerance at the same level, holding every atom the relaxation held | an info line: the record already meets this calculation's criterion, so *Structure is already relaxed* may be ticked and the relaxation skipped |
| unticked | anything else | the same facts as information; the calculation relaxes first regardless — the SIESTA run's `relax` call, the PySCF script's own Phase 0 |

**For these coordinates** — the box ticked, the record for these
coordinates. Each of these is a **warning** naming the number, the setting or
the atoms:

- a different engine;
- a different level of theory — `info.calculation` against every setting a
  record compares (`contract_fields_of`: the catalogue's,
  [`model/parse.md`](?doc=model/parse.md) § 5b — the basis's reach,
  SIESTA's `PAO.EnergyShift`, among them; the k-point grid as this
  calculation's deck will write it; the charge and spin it will carry) — each
  that differs named, and **what the difference does** said after them
  (`sidecar.LEVEL_DIFFERENCE_DOES`): the force constants are the curvature
  at these coordinates, not where this calculation's settings would bring
  them to rest, with what was estimated from one gold–benzenedithiol–gold
  junction's own run whose settings differed in k-points, mesh cutoff and
  the basis's reach — its numbers, that the settings' own effect is not
  measured, and the chapter it names, with all its numbers,
  [`science/relaxation-to-spectrum.md`](?doc=science/relaxation-to-spectrum.md)
  § 4–§ 5 *(the user, 2026-12-09: "the impact as you explained here should
  be explained in more details (or refer to a document right on this topic
  with all the details and numbers)")*;
- a largest force above **this calculation's** tolerance;
- an atom the relaxation held left free here (§ 2.3a).

Within tolerance at the same level is an info line, and so is holding more
atoms than the relaxation held (§ 2.3a).

Never a refusal: the record informs the person's explicit choice; it does
not make it. A PySCF run's own `_optimized.xyz` structure pair carries no
record: only the Results tab's export writes one, and nothing reads a PySCF
run's level of theory yet ([`engines/pyscf.md`](?doc=engines/pyscf.md) § 2).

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
  (`Src/ofc.f90`), and the run's result writer averages the two sides of
  each nudge (§ 5.5). What it does change, where the curvature is taken, is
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
its held set is both (`Structure.held_atoms(for_spectrum=True)`). Set them in
the viewer, or load a structure that carries them; the held set is a structure
fact for every engine and never a form field — what is drawn held is what the
calculation holds ([`engines/overview.md`](?doc=engines/overview.md) § 3,
Stage 1; which labels each engine reads, its Stage 2). The Spectrum tab names them *Frozen atoms*; the documents say held.

**Held means held through the whole run** *(the user's ruling, 2026-08-21)*.
When the PySCF script relaxes, the relaxation holds the same set (geomeTRIC's
`$freeze` file, the optimisation deck's own mechanism); under
`already_relaxed` there is no relaxation and no constraints file — and the
Hessian is taken over the free atoms only either way. The SIESTA decks list
the held atoms first, write them into every call's `Geometry.Constraints`, and
nudge the free range only. The set is never second-guessed: nothing warns you
off a choice you made on purpose — the one finding about it is a fact the
structure's own relaxation record shows against it, an atom the relaxation
held that this calculation frees (§ 2.3a). What the run **says** about the
choice is the point — the regime, the motions removed, and, in the PySCF
script's Methods paragraph, that *the reported frequencies are those of the
free atoms moving in the static field of the fixed ones*
(`pyscf/vibration_emitters.py`; the checks before the run say the same,
`validation/spectra.py`; § 4.10, § 6).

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
([`science/normal-modes.md`](?doc=science/normal-modes.md) § 3). Holding more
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
| **a capability one route has** | PySCF's probe — `es_n_homo_below`, `es_n_lumo_above`, `probe_temperature_K`, `probe_nodes` — and the gas-phase pressure `pressure_atm`; SIESTA's `fc_displacement`, its optical items (`optical_*`, [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 9) and its Raman step (`raman_step`, `raman_step_zero_point_fraction`, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1). **The probe's mode selector** — `es_mode_selection`, `es_explicit_indices`, `freq_min_cm1`, `freq_max_cm1` — is PySCF's alone: the modes the orbital probe looks at, not tied to Raman — one meaning per setting | only that engine's form | the other route's file has no switch for it in its `config`, so the viewer reads the absence **by role** and says *not computed on this route* — it never asks a person to set an item that route does not have ([`web/spectra.md`](?doc=web/spectra.md) § 9b.3) |

**The vibration-only items**:

| item | engine | what it reaches | default | note |
|---|---|---|---|---|
| `already_relaxed` | both | the person's explicit say (§ 2.2). Unticked: PySCF runs Phase 0, SIESTA's run relaxes first, its `relax` call ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)). Ticked: nothing is relaxed; the forces at the starting geometry are measured against the template's force tolerance and a plain warning says the frequencies will be off when they fail | `false` | never refused; the hint beside the box carries the same warning |
| `compute_raman` | both | PySCF: `COMPUTE_RAMAN` — the polarizability sweep (§ 4.6), every mode at once. SIESTA: the optical calls — SIESTA's optical calculation at the equilibrium and at $\pm\delta Q$ along every mode, those of the modes the stage's weights put on run (*Raman for* where `raman-order` gives no line; [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 9; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3) | `false` | the expensive one: on PySCF $6\,N_{\mathrm{free}} + 1$ extra SCFs, each with a response calculation — the one more for the polarizability at the equilibrium (§ 4.6); on SIESTA $1 + 2N$ single points with their optical calculation planned, $N$ every mode, those of the modes off left out |
| `raman_modes` | both | *Raman for*: `all` every mode, `range` the modes whose frequency lies in `raman_freq_min_cm1`–`raman_freq_max_cm1` — SIESTA's optical calls (`select_modes`); on PySCF nothing, its sweep gives every mode | `all` | live while `compute_raman` is on (`active_when`); a range is the one choice that can be made before the run, since a chemist knows where the bands are — no list of mode numbers, before there are modes to number. molbuilder does not pick Raman modes from a finished spectrum, nor leave out the modes symmetry forbids. `range` with neither bound is refused at prep, a range stated nowhere; on PySCF `range` is said to narrow nothing |
| `raman_freq_min_cm1` · `raman_freq_max_cm1` | both | the range `range` keeps, either bound blank for none | unset | live under `range` with Raman on; with Raman on and a range asked, a minimum above the maximum is refused at prep — two ends that conflict |
| `compute_ir` | both | PySCF: `COMPUTE_IR` — dipole derivatives (§ 4.6). SIESTA: every atom's Hirshfeld and Voronoi charge at every force-constant step (`Charge.Hirshfeld`, `Charge.Voronoi`), from which the free atoms' infrared is derived after the run (§ 5.10 ②) | `true` | on PySCF nearly free when it is the only strength asked for and no atom is held, otherwise its own dipole sweep or the Raman sweep's; on SIESTA a grid integration per step, no extra SCF |
| `temperature_K` | both | the thermochemistry's temperature (§ 4.7): `THERMO_T_K` in the PySCF deck; on SIESTA the deck's `vibration` block, which the run's result writer sums at (§ 5.3, § 5.5) | 298.15 K | greater than 0 by rule, on both engines — PySCF's thermochemistry divides by kT, and what 0 K would leave on the harmonic sums, the zero-point energy, every record carries at any temperature ([`engines/template.md`](?doc=engines/template.md) § 5.3) |
| `pressure_atm` | pyscf | `THERMO_P_ATM` — the pressure of the gas-phase translational term, which only the full RRHO regime has (PySCF, nothing held; § 4.7) | 1 atm | not on SIESTA's form: no SIESTA result has a translational term for it to enter. With atoms held it enters nothing either, and a value the person stated is **warned about**, whatever it holds — kept on the form, so the form's shape does not follow the structure; greater than 0 by rule — its entropy takes a logarithm of kT/P ([`engines/template.md`](?doc=engines/template.md) § 5.3) |
| `probe_temperature_K` | pyscf | `PROBE_TEMPERATURE_K` — the temperature of the thermal state whose nodes the probe computes at (§ 4.8, [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4) | 298.15 K | from 0 to 5000 K: at 0 K the state is the zero-point motion |
| `probe_nodes` | pyscf | `PROBE_NODES` — how many **nodes** the probe computes at: the geometries along a mode, placed by its thermal state's own rule, where the probe runs an SCF (§ 4.8) | 3 | 3, 5 or 7 — the counts a mode's frame set offers too, one list in the code (`OFFERED_NODES`); what each costs per mode is § 4.8's |
| `es_mode_selection` | pyscf | `ES_MODE_SELECTION` — which modes get the probe (§ 4.8) | `skip` | three choices — `skip` · `all` · `explicit`; none ranks modes by Raman activity (§ 4.8 says why) |
| `es_explicit_indices` | pyscf | the list for `explicit` — mode numbers from an earlier run of the same structure | `""` | 1-based, `"3, 7, 12"` or `"3-7, 12"`; one format, read by one reader — an atom index list's grammar, sorted, each mode once — for the deck's constant, the Methods count and the selector; text it cannot read (`"0, 2"`, `"3,,4"`) is refused at `prep`, before a deck is written |
| `freq_min_cm1` · `freq_max_cm1` | pyscf | the window `all` filters by | unset | `skip` selects nothing; ignored by `explicit` — naming a mode is saying *that one* — so the form **greys out** the window outside `all`, as it greys out the explicit list outside `explicit` — each field's `active_when` *(the user, 2026-09-28)* |
| `es_n_homo_below` · `es_n_lumo_above` | pyscf | the orbital window recorded at each node | 5 · 5 | record size, not cost |
| `net_charge` | both | `NetCharge` / `gto.M(charge=)` | auto | shared with every kind; resolved once by the electronic state (a stated value wins, 0 included; else the charge of the run the structure came out of; else the phosphate rule — one negative charge per nucleic-acid backbone phosphate, [`model/chemistry.md`](?doc=model/chemistry.md); [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2a) |
| `fc_displacement` | siesta | `FC.Displacement` — the nudge of the force-constant run (§ 5.3) | 0.04 Bohr (0.0212 Å) | range 0.005–0.2 Bohr; smaller pushes the force difference toward the SCF noise floor, larger picks up anharmonic terms; greater than 0 by rule — SIESTA divides each force difference by it (`ofc.f90`, [`engines/template.md`](?doc=engines/template.md) § 5.3) |
| `relax_type` · `relax_steps` · `relax_force_tol` · `relax_max_displ` | siesta | the `relax` call's driver, step cap, force tolerance and largest step ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 9) — the same items the optimization kind shows; the driver offers the three relaxers only, CG · Broyden · FIRE (`offered`, [`engines/template.md`](?doc=engines/template.md) § 6.3a): `none` relaxes nothing | the kind's **recommended** values are the tight tier: Broyden, 100 steps, **0.01 eV/Å**, 0.02 Å (`recommended = { vibration = … }` in the catalogue, [`engines/template.md`](?doc=engines/template.md) § 6.3a) | editable like every other item; the tolerance is also the yardstick the run's result writer judges the reference geometry by (§ 5.5) |
| `write_hs` | siesta | `SaveHS` — every call's `<label>.HSX`, the Hamiltonian and overlap at the end of each SCF | the kind's **recommended** value is **off** (`recommended = { vibration = false }`); SIESTA's own and every other kind's is on | nothing of a vibration reads an `.HSX`: the force-constant call's holds the last geometry it nudged (SIESTA writes it after every step, `final_H_f_stress.F`), an optical call's a structure pushed along a mode — 53 MB a call on a 312-atom gold junction, 6.4 GB over 121 optical calls, which a warm relaunch copies again ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6). On, the relax call's is the relaxed structure's, for bands or DOS without another SCF |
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
([`engines/tuning.md`](?doc=engines/tuning.md) § 4). The cutoff's default, 20 eV, is
the tight tier. A fresh SIESTA vibration's stage table starts with the
cutoff's column ([`engines/stages.md`](?doc=engines/stages.md) § 1.3), greyed on a
row that runs with *Compute Raman* off
([`web/task-setup.md`](?doc=web/task-setup.md) § 5). **On a molecule, a stage
takes a tier above its gap** — the person's choice: its pairs start at the
gap, and a cutoff below it counts none; CO₂'s, 8.4 eV, lies above the coarse
tier's 5 eV ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.1a). **Above the gap is not enough: the window must hold a transition
the light's direction drives** *(the Sol run of 2026-12-18,
`molbuilder-proof/spectrum/CO2`; claim 17 of
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) § 8a)*.
CO₂'s pairs from 8.4 to 10 eV are its π→π\* transitions, which only light
along the molecule's axis drives; with the light across it (*Light along*
(0, 0, 1), the molecule along x) the medium tier saw no absorption — ε₂ about
3×10⁻¹⁰, an f-sum of 0 in every call — and every Raman strength was about
zero. A CO₂ stage takes the tight tier, or light along its axis. A PySCF vibration's polarizability sweep has no
cutoff to grade, and it has no tiers. A later stage that takes the first
stage's modes over and runs only the Raman points at a finer tier is [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4's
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
derivative adds 3–14 % to the Hessian when no atom is held (§ 4.6), SIESTA's charges a grid integration per step; with atoms held PySCF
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

### 3.2 Every setting shown reaches the deck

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
nothing describing the run it refuses — its held set, its whole-body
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

The deck is a Python script for PySCF [Sun2018, Sun2020] that `prep` generates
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
  Q3 -->|"Raman asked"| R["each free coordinate pushed ±0.005 Å:<br/>polarizability and dipole at every point →<br/>Raman activities and infrared strengths,<br/>then α once more at the equilibrium"]
  Q3 -->|"infrared, not given by Phase 2"| I["each free coordinate pushed ±0.005 Å:<br/>the dipole at every point → strengths"]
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
_mb_configure_scf / _mb_configure_theory   # the generated dressers (§ 4.1; engines/pyscf.md § 7a)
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
                                   # the one path and the steps after it, the SIESTA writer's too (§ 4.5);
                                   # cell= is optional and omitted: an isolated molecule; the labels
                                   # as PySCF is handed them, for the degenerate sets
state['modes'], state['removed_motions'] = modes.modes, modes.removed_motions
state['hessian_eh_per_bohr2'] = modes.hessian_eh_per_bohr2   # the force constants, as handed to the path (§ 6.2)
state['degenerate_sets'] = modes.degenerate_sets             # the modes of one frequency (§ 4.5)
NORM_MODES_CANONICAL = modes.eigenvectors_canonical          # what Phase 3 projects onto

# thermochemistry (§ 4.7)
state['thermo'] = RRHO (nothing held, at signed_omega(modes.eigenvalues))
                | vibrational sums above E_eq (atoms held), headline + grid

# Phase 3 — strengths (§ 4.6), one displaced-point sweep for both
Raman: for each free Cartesian coordinate, ±SWEEP_STEP_ANG: SCF + analytic polarizability
       (and the dipole, read for free) → dα/dR, dμ/dR → per-mode activities and strengths;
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
spelled twice; what each site adds on top of it — a pushed point starting
from its own guess and writing no checkpoint file, among them — is that
section's role table.

### 4.2 Phase 0 — the relaxation, the measurement's precondition

`geomeTRIC` runs in-process before the equilibrium SCF, on the free atoms,
with the held set written to its `$freeze` constraints file exactly as the
optimisation deck does. It is a **tracked phase**: `phase_relaxation` goes
`empty → complete` (§ 4.9), and every step writes the result with the step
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
  ([`engines/pyscf.md`](?doc=engines/pyscf.md) § 3), which asks geomeTRIC whether
  it converged rather than assuming it:
  - `halt` stops the run before the Hessian;
  - `continue` re-enters from the geometry reached, up to the retry budget;
  - `proceed` takes that geometry, with a warning that geomeTRIC's
    criteria were not met — in the sentence the relaxation's stop and its
    other warnings open with (`relax_policy.criteria_unmet_words`: *the
    relaxation did not meet geomeTRIC's criteria in 1 step*, *in 40
    steps*) — beside `converged`, the judged force's verdict above.
    The warning names geomeTRIC's criteria alone, since geomeTRIC may stop
    on its displacement or energy criteria with the force within
    `geom_gmax`. Only where the judged force is above `geom_gmax` too does
    it go on, in the words of § 4.3's check: *…kept the geometry it reached,
    and the geometry the frequencies are taken at is not a stationary point
    …*;
- `write_trajectory` — geomeTRIC's streaming XYZ;
- `write_molwatch_log` — the same live-watch hooks the optimisation deck
  emits;
- `save_initial_xyz` / `save_optimized_xyz` — `<job>_initial.xyz` and
  `<job>_optimized.xyz`, written as **pairs**, geometry plus
  `.molstruct.json`, through the codec: a bare `.xyz` carries no labels, no
  cell and no identity.

The optimizer is geomeTRIC, the engine's one
([`engines/pyscf.md`](?doc=engines/pyscf.md) § 3).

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
on non-convergence: this density feeds the Hessian, every strength and the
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
relaxation's every step asks too): SIESTA's run's result writer judges the same quantity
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
  forces at the geometry it reached (§ 4.2), and SIESTA's run's result writer from its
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
— run inside the PySCF script from `mb_pyscf.pyz` and beside the run by the SIESTA run's result writer (§ 5.5),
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
[`model/atom-index.md`](?doc=model/atom-index.md) § 4.4) — is an atom-order
fact, the held-first order's tail (§ 5.2), so it lives beside the sort keys
and the order record, in the module both bundles carry. It is the list
everything above is taken over: the path's block, masses and
whole-body motions, and the count said before a run (`mode_count`); the
rows of a result's modes, removed motions and force constants (the assembly
below); the PySCF script's mask of the held atoms (`_emit_frozen_mask`,
§ 4.1), whose list its Hessian,
infrared and Raman derivatives are taken over, so each derivative's rows
meet the modes' rows atom for atom; the SIESTA run's result writer's analysis (§ 5.5);
and, before a SIESTA run, the held-first sort's free tail and the
force-constant deck's `FC.First`..`FC.Last` (§ 5.2, § 5.3). No caller on
the vibration path lists the free atoms itself.

**One other spelling, and why.** The relaxation record's force over the free
atoms (`parse.contract.force_figures`,
[`model/parse.md`](?doc=model/parse.md) § 5b.1) reads any engine's output
and takes a held index beyond the frame as its file states it — foreign
input read, never refused — so it does not ask this refusing function. Its
size of a force is the engines' own convention, the largest absolute
Cartesian component ([`model/parse.md`](?doc=model/parse.md) § 5b.1), the
one a vibration's geometry is judged
by (`results.judged_force`, § 4.3, § 5.5). It is written twice, a step's
frame there and a force table here, because the record reader falls back to
the engine's own `Max` lines where a step's block is cut short and travels
in the SIESTA steps' bundle alone, while the judge travels in both.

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
its imaginary flag (`vibration.is_imaginary`, [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 2), its display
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
and the force constants follow — is the SIESTA run's result writer's to store; the PySCF
script states the same list from its first write, its mask of the held atoms asking
the same function (`free_atoms`, above). The fifth and sixth are what the
PySCF script reads after it — the eigenvalues, whose signed square roots
its full RRHO takes (§ 4.7), and the canonical modes as one array, which
its infrared and Raman project onto (§ 4.6). The PySCF script's Phase 2,
once its Hessian is computed (§ 4.4), is this one call, imported from
`mb_pyscf.pyz`, and the writes of the four it stores; the SIESTA run's
result writer calls it wherever it runs (§ 5.5).
Neither route assembles a mode, the removed motions or the force constants
itself.

**Each mode's sign, one rule** *(the user, 2026-12-03: "you can make the
rule such that the direction of vibration is more consistent")*. An eigenvector is fixed only up to its sign —
$\mathbf L$ and $-\mathbf L$ are one motion, half a period apart — and a
diagonalisation returns either: left to it, the last digits of a run turn a
mode over, and with it every signed number taken along it — a bond's change
per unit $Q$, a level's slope and coupling, which node or snapshot stands at
$+Q$ ([`engines/vibration-record.md`](?doc=engines/vibration-record.md)). The assembly fixes it, `normal_modes.signs_fixed(modes)`:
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
of their overlap block (`aligned_to`, [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6); modes whose motion
the change of masses mixed (CD₃OD's modes 4, 5 and 8 against the result's)
are matched one to one, their overlaps — 0.53 to 0.73 — saying the motion
itself changed. Two limits: a mesh coarser than
the carried CO₂'s may break a symmetry by more than 1 %, and then the mesh,
not the order, picks the leading component — the same on every re-make of
that deck, but for a break of about 1 % itself, where the noise picks; and
within a degenerate set (below) the turn among the set stays the
eigensolver's — the set is marked, and a person turns it as they need
([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6).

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

1. **the structure's operations** — each operation $R$ a rotation or
   reflection with whatever translation it takes:
   1. **what an operation must do**: put each atom on an atom of the same
      species and mass, held atoms on held atoms. The species is the label
      the engine is handed, since two labels of one element (`Au1`, `Au2`)
      may carry different basis sets or pseudopotentials
      ([`model/chemistry.md`](?doc=model/chemistry.md) § 3) — so where two
      labels carry the same basis, the modes they would pair are not read as
      one set: one label for atoms the calculation treats alike. An isotope
      breaks the symmetry it breaks;
   2. **the tolerance, and a cell**: every atom within
      `normal_modes.SYMMETRY_TOL_ANG` (0.01 Å) of its image, by the nearest
      image along an axis that repeats, whose lattice $R$ must map onto
      itself — each repeating cell vector within 0.01 Å of a whole-number
      combination of them, so a hexagonal Au(111) cell keeps its threefold
      axis. No centre is assumed: a molecule written across a cell face, or
      a free layer that repeats, has its operations whatever the cell's
      wrap, and a screw or a glide is found as its rotation with its
      translation;
   3. **how a candidate is found, and fitted again**: each candidate is
      fixed by where it puts one atom of the free atoms' rarest kind and the
      vectors to its two nearest neighbours not in line (their periodic
      images among them) — another atom of that kind, two of its neighbours
      at the same distances within twice the tolerance and as far apart
      within four times it, in either handedness. Where every atom then lies
      within five times the tolerance of an image, the operation is fitted
      again to every atom's image — and the repeating cell vectors' — before
      it is judged at the tolerance, so a relaxation's leftover in two atoms
      is not carried, magnified, onto the far ones: the six operations of a
      pyramid in a hexagonal cell, centred or written across a face, are
      found with every atom 2·10⁻³ Å off;
   4. a structure with no other operation than the identity has no set;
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
triple, 0.45 for five, the largest set a point group has (why modes share a
frequency, why any turn of a set is as good, and this bound derived from
Schur's orthogonality relations:
[`science/normal-modes.md`](?doc=science/normal-modes.md) § 3.2b). A repeating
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
(`aligned_to`) as [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6 says.

The gate this rests on: the rank rule reproduces PySCF's own
`harmonic_analysis` on free molecules — water, CO₂, HF, methane at
RHF/STO-3G: eigenvalues to 1·10⁻⁸ relative, wavenumbers to 1·10⁻⁴ cm⁻¹,
water's and HF's vectors to 1·10⁻⁶ in the mass metric (methane's degenerate
sets compared by frequency only).

**The block is kept, and the path runs on it again** ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 9,
item 3). Each route writes into the result the
free–free block it handed this function — `hessian_eh_per_bohr2`, § 6.2:
SIESTA's symmetrised central differences (§ 5.5), PySCF's analytic block as
PySCF returned it, whose symmetric part the function takes itself (it
symmetrises the mass-weighted block before diagonalising, so a block and its
symmetric part give one answer). The same function then runs twice more on
the stored block, and nowhere else, through `normal_modes.modes_of_block`,
which fixes each mode's sign by the rule above: the result's reader, at the
result's own masses, to check that the stored modes are the block's
(§ 6.6); and `Vibration.with_masses`, at masses a person gives ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6). The path
does not depend on the order the atoms are listed in — listing them in
another order permutes the block's rows and columns, the masses and the
geometry, and gives the same frequencies and the same pattern on each atom
up to its sign, which the rule above then fixes in the user order — so the
block a SIESTA run's result writer diagonalised in its held-first order (§ 5.2) and the
same block put back in the user order give one set of modes, signs
included.

**In the code** — `spectra/normal_modes.py`, the one harmonic path's module,
which travels in both bundles (`mb_pyscf.pyz`, `mb_vibration.pyz`):

- the path: `rigid_motions`, `vibrational_modes`;
- the force constants' layout both ways and the path on a stored block,
  which the reader's check and `Vibration.with_masses` ask, and a stored
  frequency's eigenvalue: `free_block`, `over_atoms`, `modes_of_block`,
  `eigenvalues_of` (§ 6.2, § 6.6, [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6);
- each mode's sign by one rule, which the assembly and `modes_of_block`
  apply: `signs_fixed`, `SIGN_TIE_RTOL` (above);
- the modes of one frequency by the structure's symmetry and the table a
  result states them in: `symmetry_operations`, `degenerate_sets`,
  `SYMMETRY_TOL_ANG`, `SET_MIXING`, `degenerate_set_rows` by
  `DEGENERATE_SET_KEYS` (above);
- two calculations' modes one by one: `aligned_modes` ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6);
- the thermochemistry's sums, the grid's one assembly both regimes' grids
  are built by, the vibrational-only block both routes write and the
  entropy's one caveat: `vibrational_thermo`, `thermo_grid` over
  `THERMO_GRID_KEYS` (each row by those names), `vibrational_thermo_grid`,
  `thermo_block`, `vibrational_only_thermo`, `LOW_MODES_CAVEAT`,
  `THERMO_GRID_K` (§ 4.7);
- the modes' temperatures' one door: `mode_temperatures`,
  `MODE_TEMPERATURES_BELOW_GRID_K` (§ 6.6).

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
  (`vibration.projected_on_mode`, [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 2);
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
| **analytic** | the same coupled-perturbed response the Hessian solves, contracted with dipole integrals — one solve for both | **+3–14 %** over the Hessian alone (two timings, below) | `pyscf.prop.infrared`, master branch only, never released to PyPI |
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

**Where the numbers are not well defined.** The dipole is PySCF's, about
the fixed point (0, 0, 0); an ion's strength with atoms held carries the net
charge's own motion, and a held atom's fixed nucleus gives no dipole
derivative — computed, and said; what each means,
[`science/normal-modes.md`](?doc=science/normal-modes.md) § 4a.5 (an ion) and § 4b.7,
point 6 (a held atom).

**What the file keeps, and how it is used — held or free.** Held atoms say
the molecule is anchored, so its strength is taken along the light; none,
that it tumbles, so its strength is the orientation average — the reason,
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) § 2.3:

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
   § 2.3; the page, [`web/spectra.md`](?doc=web/spectra.md) § 3.2, *A PySCF
   result's infrared is its own*):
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

4. **What the anchoring does to the electrons** — the charge moved across
   the contact, the cluster's own response — is in $d\mu/dR$ already, with
   the caveat above for what a held atom's fixed nucleus leaves out.

5. **Which modes are active.** Held or free, each mode carries its
   channel's **mark** beside its number: *active* when its strength is
   above a **share** of the strongest real mode's in that **channel** (the
   infrared, or the Raman) — a ten-thousandth by default, or what the
   person asks. A stored activity class (`ir_active`, `raman_active`,
   `activity_class`) is that verdict at the default share; the page, the
   views and a script judge again at the share a person asks, without
   touching the file (`postprocess.activity_classes(modes, relative_threshold=)`). The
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
([`web/spectra.md`](?doc=web/spectra.md) § 3.1, *A third, run-level tab:
Thermochemistry*, which labels each regime).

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
are anharmonic in practice and carry most of $S_{\mathrm{vib}}$ *(source needed)*, so the entropy is the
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
The nodes are the **Gauss–Hermite** nodes of the mode's **thermal state** at
the probe's temperature, `probe_temperature_K` — the coordinate $Q$ spread
with the width $\sigma(T) = Q_{\mathrm{zp}}\sqrt{\coth(\hbar\omega/2k_BT)}$
($Q_{\mathrm{zp}}$ the zero-point amplitude, § 6.3) — `probe_nodes` of
them, three by default. The nodes, their order, the rule that places them
(`vibration.probe_rule`, the one a frame set's are made by) and each node's
geometry are [`engines/vibration-record.md`](?doc=engines/vibration-record.md)
§ 4; the places and weights of three, five and seven nodes,
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.1's table. The middle node is the equilibrium SCF the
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
the mode's harmonicity and the noise ratio — are [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4.

**An SCF that fails at a node does not stop the run** — one that does not
converge, or that stops with an error: the node is recorded with its
energies `null`, the run's output says *mode k, node j of n (q = …): the SCF
did not converge* (or *the SCF stopped: <the error>*) *-- recorded as
failed; the other nodes and modes go on*, and they do. The Raman sweep,
whose every point enters one derivative, still stops at a failed SCF, and
so does the run at its time limit. **The run's output says each probed
mode's nodes** and the largest atom move at its outer nodes ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4; its one formula,
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4). An
imaginary mode the selection includes is probed at the spread its $|\omega|$
gives, and the output says so ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4).

Which modes get it is `es_mode_selection` with the frequency window
(`select_modes`, which the script imports from `mb_pyscf.pyz`): `skip`
(none), `all` (every mode inside the window), `explicit` (the listed modes,
written into the script as numbers; the window is ignored — naming a mode
is saying *that one*). A
window set outside `all` enters nothing and `prep` says so; the form locks it
there, but a locked field keeps its value and *Send to Task setup* carries it. No
selector ranks modes by Raman activity: the probe measures $\partial\varepsilon/\partial Q$, which
follows its own selection rule — in a centrosymmetric molecule a
Raman-bright mode is infrared-dark, the rule of mutual exclusion [Wilson1955],
so such a filter keeps one symmetry class and drops the other every time, and for an engine that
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
tracks, each with its own flag — **what the result holds of it**: whether it
was asked, and whether the result holds it whole. The script's numbered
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
  empty --> complete: the write that holds it whole
  complete --> [*]
  NR --> [*]
```

| flag | underway while | `not requested` when | on SIESTA |
|---|---|---|---|
| `phase_relaxation` | geomeTRIC steps, the step count and largest force ticking | the box `already_relaxed` is ticked, on both engines — nothing relaxed here | `complete` when the run's `relax` call ran, its record giving `n_steps` |
| `phase_frequencies` | from the equilibrium SCF to the end of the harmonic analysis (Phases 1–2) | never | `complete`: the `fc` call and its analysis |
| `phase_ir` | the Raman sweep, which carries the dipole, or the dipole sweep alone | no infrared was asked (`compute_ir` off, on both engines) | `complete` once the run's charges are stored ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8) |
| `phase_raman` | the polarizability sweep | no Raman was asked (`compute_raman` off, on both engines) | at every write of the run's result writer, by its one rule ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8, *The Raman phase*) |
| `phase_es` | the probe, its per-mode entries filling in one at a time | `es_mode_selection = skip`, and always on SIESTA | — |

**Three values, each a fact of the file**: `not requested` — the description
never asked for the phase, from the first write, never changing; `empty` —
asked, and the result does not hold it whole yet; `complete` — the result
holds it whole. So a reader cannot mistake *nothing was asked* for *not held
yet* or for *done with nothing behind it*. The viewer counts `not requested`
as finished when it decides whether the result is whole, draws its phase row
as such, and prints it as the phase's status. **A reader asks `complete` and
`not requested` alone, and reads any other word as not held**: reading
refuses no phase word, so a file an older molbuilder wrote reads by
the same rule as any other, with no case of its own.

**Which phase is underway is never a flag** *(the person, 2026-12-30: "Why
would there be two truths?")*: it is the run's state
([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2), and
what the result holds. While the run is `running`, the phase underway is the
first step of the order above whose asked phases the result does not hold
yet — Phase 3's sweep one step, its Raman and the infrared it carries underway
together — and the phases after it are still to come. **A `queued` run**
— one whose result its launch wrote before its job started
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8) — has no phase underway, and
each phase it does not hold is still to come. A run in any other state has
no phase underway: a run stopped mid-phase leaves that phase `empty`, and
its state says it has ended.

**One door answers it** *(the person, 2026-12-31: "One shared function")*:
`spectra.results.phases_of(result, run_state)` → `Phases`, each phase's
**standing** — `held` (its flag `complete` or `not requested`), `underway`,
`to come` (its run running, a step after the one underway; or its run
`queued`, every phase it does not hold), or `not held` (its run neither —
stopped or ended short of it, or no run's state handed: no *yet* is said of
it) — the order (`PHASE_STEPS`, the table's) and
the flags read from the result, `run_state` the run's state as its door
answers it (`runstatus.run_answer`'s `state`, `continuation.RunResult.state`;
`None`, none handed). The relaxation has no case of its own: both writers
write it `not requested` exactly where the run relaxes nothing. Every reader
asks the door, and none works the rule out again:

- the Spectra page draws what its load serves (`phases`,
  [`web/web-api.md`](?doc=web/web-api.md) § 5a) — its phase dots, its
  status line, *all phases complete*, the sentence above the mode lines, the
  run summary's rows and its infrared line, the probe's *yet*
  ([`web/spectra.md`](?doc=web/spectra.md) § 2, § 3.1, § 7) — composing
  none of it;
- a sentence that says *yet* says it only of a phase underway or still to
  come, and otherwise case 4's words, *the run recorded none — its log says
  why*: the infrared's (`infrared.no_charges_reason`,
  [`web/spectra.md`](?doc=web/spectra.md) § 3.2) and the Raman's — a view
  asked of a result with no optical route, and of a data file no optical
  call has left a spectrum in yet
  ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2).

**Why infrared has a flag of its own**: the dipole sweep writes nothing until
it ends, so without one a result asking for infrared alone could not say it
is asked and not held yet — its frequencies complete and no strength would
read as a result whole.

The Results-tab viewer polls the file while its run
is live and redraws as modes arrive ([`web/spectra.md`](?doc=web/spectra.md) § 7). The flags of the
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
  copied into the result; SIESTA's by the run's result writer ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8), once the run has
  said its version, how many motions it removed and which charges it
  printed (`siesta_methods_text`, § 5.5), and the Raman route's sentence
  (`with_siesta_raman_route`,
  [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2, *The
  Methods paragraph*);
- **at load**, the server adds what only the result settles: which infrared
  route ran, from `ir_route` and `ir_fd_step_ang` (`with_ir_route`; a
  SIESTA paragraph already says its charges), and the sentence of each
  infrared or Raman view the page shows (`with_infrared_view`,
  `with_raman_view`; § 5.10 ②, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2), the Raman view's citation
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

## 5. The SIESTA route — force constants, a sorted copy, and the run's own result

### 5.1 What SIESTA does

SIESTA [Soler2002, Garcia2020] takes no second derivative. A **force-constant run** nudges each atom of
one contiguous range by a fixed displacement along x, y and z, both ways, runs
an SCF at each displaced geometry, and writes the forces on every atom to
`<SystemLabel>.FC`. The keywords, with the spellings SIESTA 5.4.2 honours
[SiestaManual542] (checked as SIESTA's own reader matches them, § 7's I21):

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
list. The held set is whatever the person labelled in the viewer (both held
labels, `Structure.held_atoms(for_spectrum=True)`), so in general
the free atoms are not one run of atom numbers. **molbuilder reorders a
copy** and records the reorder, under the contract of
[`model/atom-index.md`](?doc=model/atom-index.md) § 3 — refusing would make
the person reorder by hand, and nudging the smallest range that covers the
free atoms would spend exactly the compute holding atoms saves:

- `prep` sorts a **copy** with the `held-first` key — held atoms first, free
  atoms last, each in the user order among themselves — and the copy carries
  its order record, `atom_order`, which its deck states in the atom-metadata
  block (the sort, the record and the bijection check:
  [`model/atom-index.md`](?doc=model/atom-index.md) § 3, § 4); the free range is the tail,
  `FC.First = n_held + 1`, `FC.Last = N`;
- the run's result writer (§ 5.5) reads the record from the run's own deck,
  wherever it runs, and puts every per-atom row back in the **user order** through the
  record's own methods: **the user order never reaches the engine and the
  sorted order never reaches a person.** A deck stating no record is in the
  user order.

The deck writer checks the shape and refuses by name a copy whose free atoms
are not one trailing run (`vibration_deck.fc_facts`): a deck rendered from the
user order would nudge the wrong atoms and converge without complaint.
TranSIESTA's `elec-pos` demands consecutive atoms for the same reason, which
is why the machinery already existed. A function that shows a reordered run marks it, and one that
writes for a person restores it (the rules are
[`model/atom-index.md`](?doc=model/atom-index.md) § 4's).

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
  one set of settings ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 4) — `MD.TypeOfRun` from `relax_type`,
  `MD.MaxForceTol` from `relax_force_tol`, the held atoms in
  `Geometry.Constraints`;
- the force constants are then taken at the geometry it reached: the run's
  step before the force-constant call writes that geometry as the call's
  `coordinates.fdf` ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3);
- with the box ticked the run has no `relax` call and measures the
  structure as given (§ 2.2).

The stage carries every call's settings, so Task setup's stage table offers
the relaxation's driver, step cap, force tolerance and largest step and the
displacement on the stage's one row
([`engines/template.md`](?doc=engines/template.md) § 6.4). `prep` reads no run, and
no stage hands its relaxation to another through `prep` ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 1
and § 6; [`execution/job-system.md`](?doc=execution/job-system.md) § 5.4); a
displacement sweep's later stage takes the first stage's `relax` call over
when it is launched (§ 5.9). On PySCF the one `freq` stage relaxes inside
its script (§ 4.2).

### 5.3 The deck

The force-constant call's deck,
`siesta/input.py::spec_for(struct, config, calculation="vibration", part="fc")`
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 4), is the optimisation deck's sections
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
call's own `coordinates.fdf` ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3, says who writes it).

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
— and the result's infrared is *not requested*. The run's result writer reads which
were asked from the deck's own two lines, and a partition asked whose charges the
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
this kind's deck carries, the **`vibration` block** — what the run's
result writer (§ 5.5) needs and no SIESTA keyword states. The carried CO₂'s, as it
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
| `force_criterion_ev_ang`, `force_criterion_from` | the force tolerance the reference geometry is judged against, and the setting it was taken from: `prep` resolves it and writes it here, so the run's result writer reads it rather than working it out again (§ 5.5) |
| `already_relaxed` | the person's statement, as made (§ 2.2) |
| `temperature_K` | the thermochemistry's temperature (§ 4.7) |
| `masses_amu` | every atom's mass, in the deck's order — here C first (§ 7's I3) |
| `molbuilder_version` | the molbuilder that prepared the deck → the result |
| `raman` | the two facts of the optical calls no SIESTA keyword states: *Raman for* as asked (`modes`, and the range's two ends, `null` for an open end), and the *Raman step* (`step_rule`, and `zero_point_fraction` under the second rule, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1). The whole key is `null` when *Compute Raman* is off, the run then making no optical call |
| `title`, `identity`, `info` | the structure's title, identity columns (in the deck's order) and notes — what no other block carries — for the structure the result states (§ 6.10, part 1) |

**The relaxation is not in the block.** The `relax` call's record, and the
stage whose `relax` call it is — this one, or in a displacement sweep the
first stage, whose call this one took over (§ 5.9) — are written by the
record step after that call into the run's index; the run's result writer copies them
into the result ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3) and names the stage in its remedy (§ 5.5).

The step after the force-constant call applies `raman`: it picks the modes
(`select_modes`) and pushes each by the step, and the run's index records
what was applied. It reads the block as `prep` wrote it beside the step's
own bundle: one prep writes both, and the run carries both ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 2 and § 4). The block is written
from the deck's specification when `prep` renders it, and read back by
`deck_record.extract_vibration_record`, beside the engine-offset block's
reader; the specification also names the bundle of the run's steps — the
run's result writer among them — which `prep` marks the stage's job with
(`Job.finish`, the bundle each call's run script runs its steps from,
§ 5.5).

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
  A call continued from its last run ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6) starts the same way,
  from that run's `.DM` — its reference density, converged, since a call
  continues only where an atom was finished whole (§ 5.4).

What a stage launched again carries over is `siesta/warm-files.toml`'s
`[vibration]` section ([`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 4.2a): `[base]`'s `.DM` and `.XV` — the density read, the geometry never
(above) — and `.FC` and `.FCC`, listed but never copied: SIESTA writes
`.FC` afresh at its reference step, so a copy would be overwritten before it
is read. The section states `resumes = true`: a force-constant call short of
done continues from the atoms its last run finished, read where they lie
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6), and the run's script says it continues
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 4.4).
The `relax` call reads the `[optimization]` section and carries its `.CG`;
the optical calls read `[optical]` ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6).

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
| `<label>.spectra.json` | **the result**, at the run's root (`run-<n>/`), not in this call's folder: written by the run's result writer once the force constants are in hand (§ 5.5; [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8) | |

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
run continues from is the stopped run's **whole atoms** ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6).

The run script `prep` writes treats each call like any SIESTA run: it
activates the environment, runs SIESTA on the ranks and cores per rank
`prep` stated, and logs. Around the engine it runs the vibration's own
Python steps — one before SIESTA, one after it, with the job's own Python —
and marks the call concluded with the step's exit status: a failure of the
step itself, never whether a result was written. Which steps those are, and
what each writes, is [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3; whether the run computed its modes is
the run's state, read over its calls ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 7).

### 5.5 The run's result writer — each run derives its own modes

**A vibration calculation ends with its result, on both engines**: the
job that computes the modes writes them, and no step after it is needed.
PySCF's script writes `<label>.spectra.json` itself. A SIESTA vibration's
job walks its run of calls ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)) and writes its result through
**the run's result writer**, run with the job's own Python beside SIESTA —
when it runs is [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8: it reads what the
run's force-constant call left and the deck that ran it, derives the modes
through the one harmonic path the PySCF script uses too (§ 4.5), and
writes the run's result as it stands at the run's root —
`<label>.spectra.json`, its `.spectra.nc` and the optical data file.

`jobset summarize` derives no vibration's result: it only summarizes
results that exist — here, the force-constant stages of a displacement
sweep (§ 5.9), and the Raman across the *Refine Raman* stages at a laser
([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3.1, item 7).

**A result that could not be written is not a failed calculation.** The
run's state is its calls' alone
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 7); the failure is logged and said in
the run's summary, the writer's next moment tries again, and after the last
one `jobset consolidate` writes it, with no launch.

**A call's own step is the call's**: a plan or record step that fails makes
its call failed. The run script records the step's exit status in
`<stem>.concluded`, naming it, and exits with it; the session log holds the
error; `run_status` reads the call as **failed**, although SIESTA's output
ended ([`execution/project-layout.md`](?doc=execution/project-layout.md)
§ 1.6.3). While the step works, and if the job is stopped inside it, an
ended output with no marker yet, beside the session log's `finish started:`
line, reads **running**, and **failed** once the monitor saw the process go
([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2).

**It is checked before the run is paid for.** Once the job's Python is
checked and before SIESTA starts, the run script asks the bundle whether it
loads on that Python — `"$_mb_py" -I "$_mb_programs/mb_vibration.pyz" loads`, which imports
the run's result writer with numpy and netCDF4 (§ 6.10, part 6). A job environment that
cannot run it stops there, with a marker saying so
(`rc=1 at …; finish cannot load (mb_vibration.pyz)`): the run reads failed,
before any SIESTA time is spent. A dry run (`jobset launch --dry-run`, which
prints the launch and sends nothing) has exited before this check.

**What it reads.** Every input is a record the run already holds, read
by the reader that owns it: nothing is derived again, and nothing molbuilder
works out on the host is guessed at on the compute node.

| input | read from | through |
|---|---|---|
| `SystemLabel`; the species (atomic number per label); the atoms in the deck's order (held first, § 5.2); `FC.First` / `FC.Last`, the atoms the run nudged, read through the one function for engine numbering (`engine_atom_index`). The held atoms are the rest — in the held-first copy, exactly the set `Geometry.Constraints` names (§ 7's I6). A range that is not the trailing run of atoms is refused | the deck — of a call continued over runs, each run's its own; the call's range is its first run's `FC.First` to `FC.Last` ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6) | the fdf reader, `parse/fdf.py` |
| which axes of the box repeat — which whole-body turns survive (R3) — and the box the run had | the deck's engine-offset block | the block's one reader, `deck_record.extract_engine_offset`; the box it states through `deck_record.engine_box_in`, and applied to the result's structure by the structure's one rule, `Structure.in_engine_box` |
| the tolerance the reference geometry was relaxed to (*What the run's result writer judges*, below); the person's statement, `already_relaxed`; the thermochemistry's temperature, `temperature_K`; the stage's name; the molbuilder that prepared the deck | the deck's `vibration` block, written by `prep` | its reader beside that one, `deck_record.extract_vibration_record` |
| the force constants | `<label>.FC` — of a call continued over runs, each run's for the atoms it gives, a stopped run's read to its whole atoms (§ 5.4) | `parse/engines/siesta_fc.py` |
| the reference geometry and its forces (FC step 0); SIESTA's version; with *Compute IR* on, every step's charges | the run's output — of a call continued over runs, the reference from the first of its runs that gives an atom, each movement's charges from the run that gave its atom | SIESTA's one reading pass, `siesta_reader` |
| the order back to the user order | the deck's atom-metadata block, its `atom_order` — none for a deck in the user order ([`model/atom-index.md`](?doc=model/atom-index.md) § 4.2, I2, I5) | the block's reader and the structure module's read of its order record, `deck_record.extract_atom_metadata` and `structure.order_record_in` |
| the masses: every atom's, as `prep` stated them — `chemistry.atomic_mass`, the isotope-averaged standard weights (§ 7's I3) | the deck's `vibration` block | `deck_record.extract_vibration_record`; written into the result as `equilibrium.masses_amu` (§ 6.2) |

**A force-constant call continued over runs is read whole** by this
reader, `read_force_constant_run`, which asks the call's parts ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6) — for every reader of the force constants: the record step after
the call, which plans the optical calls; the run's result writer, once the
call is done; and the displacement sweep alike. The deck's `vibration` block is read from
the call's last run's deck; the result's `config.deck` cites its first
run's, whose range is the call's.

**`consolidate` — the run's result written from the run's own files.** The
verb is the framework's, every kind's — its home, and the definite rule of
when a run needs it, are
[`execution/job-system.md`](?doc=execution/job-system.md) § 5.3; for a SIESTA
vibration it runs the pair's `spectrum` plugin
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8), on the machine
the calculation's folder is on, with this release's code in molbuilder's
own process — never the job's copied bundle, and none of the job's
environment needed:

```bash
molbuilder jobset consolidate --stage freq --bundle P/spectrum/CO2
```

It writes the stage's newest run's result at that run's root from the
run's own calls — where no job still keeps it
([`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) § 6) — wherever its force
constants are in hand; no call's file is changed, moved or deleted, and
nothing is written beside a call's deck. Where the force constants are
not in hand it writes nothing and says so, in the words the stage's folder
says it (the pair's `no_result`, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1).

*A worked case* *(the person, 2026-12-31: "you need (1) correct framework
done, (2) correct way to fucking clean this shit up for done jobs and not
fucking lose any progress"; 2027-01-01: "i am not going to launch again if
there is no need. i need a definite answer to fix any situation")*: a
312-atom gold–BDET–gold stage, `coarse`, plans 145 Raman calls. Its run-0
and run-1 each stopped at the 3-day limit inside the force-constant call;
run-2 finished it and 7 Raman calls, then stopped; run-3 took the force
constants and those calls over, 14 of the 145 done now — its job prepared
before 2.120.0, so it writes no result at its points
and its root holds none.

- **Now**, while run-3 runs:

  ```bash
  molbuilder jobset consolidate --stage coarse --bundle 1_4_BDET/spectrum/AuBDETAu_spectrum_kgrid551_Ry0_005_400Ry
  ```

  writes run-3's result: run-2's force constants and every Raman call done
  so far, the 7 taken over among them, the Raman phase `empty`. The job's
  own next call rewrites only the optical data file
  ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8); run again at any time,
  `consolidate` brings the result up to the last call ended.
- **After the wall stops run-3**, the same line once more: its result
  holds every call run-3 ended, nothing launched, nothing computed again.
- **Only to compute the calls still to come**, launch again: launch refuses
  run-3's older job and names its group's prep
  ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b);
  prepared again and launched warm, run-4 takes every done call over, and
  launch writes its result as it fills it, before the job starts; its job
  writes it at every point after — nothing to consolidate from then on.

**Other ways on**, the commands written for a calculation
`P/spectrum/CO2` (paths from the projects folder) — the one way a run has
ended short so far is its time limit, the worked case above *(the person,
2027-01-01: "The only reason for fail so far is wall time out")*:

1. **To compute the force constants again**, launch the stage again cold:
   every call runs again from the deck, the force constants from `FC.First`
   ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4, *A stage
   launched again*); launched warm, the run would take over every call its
   last run finished, and continue a force-constant call from the atoms its
   runs finished ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6):

   ```bash
   molbuilder jobset launch task --bundle P/spectrum/CO2 \
       --stage freq --cold --mode direct --yes
   ```

2. **To change what the stage computes first**, start its group from the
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

**A benchmark trial of a force-constant stage writes no result.** A benchmark
trial is a short run `jobset prep bench` sets up to measure how long a
setting takes, its SCFs capped; modes derived from it would be a spectrum
of nothing — so its job carries no bundle of steps (`Job.finish` `null`),
and its deck no `vibration` block.

**What travels, and the environment it needs.** The run's result writer
and its steps run where molbuilder is not installed, so its modules travel beside the job as one
file, `mb_vibration.pyz` (`runfiles.VIBRATION_BUNDLE`): its row in
`runwrap.BUNDLES`, how its members are gathered and imported, and its
packages — the standard library, numpy and netCDF4, which the SIESTA job
environments carry for it — are
[`execution/architecture.md`](?doc=execution/architecture.md) § 3.3, *What
ships beside a job*, held here as I23 (§ 7). It reads no mass table: the
masses it weights by are the deck's own statement (§ 5.3).

`prep` writes the bundle beside each call's deck and marks the stage's job
with it (`Job.finish`, from the deck's own specification); each call's run
script runs its steps, and every call is brought a copy ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 2).

The modules this route runs, and what each answers, are § 8.1's file map.

**The analysis, in the code's order:**

```text
fdf      = the deck, through parse/fdf.py; its molbuilder blocks through deck_record
perm     = order_record_in(extract_atom_metadata(deck))            # held-first, stated by the deck
parts    = call_parts(the call's folder)                           # one run, or the runs of a call continued (engines/vibration-siesta-run.md § 6)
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
    hessian_eh_per_bohr2, degenerate_sets, strengths null, the MO block null,
    thermo = vibrational_only_thermo (§ 4.7's second regime),
    hessian_scope 'free'|'all', removed_motions, relaxation (the verdict below and the `relax` call's record),
    engine_metadata {fc_file, fc_displacement_ang, fc_range_engine_1based, fc_asymmetry_max_ev_ang2,
    reference_force_criterion_ev_ang}, config {engine, calculation, stage,
    deck {name, sha256, keywords, blocks, pseudopotentials}}
```

**What it refuses** — each in the session log, or, in molbuilder's own
process, on launch's or `consolidate`'s line
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8), its reason named: at the `fc` call's record step, the call's
failure, since that step's own analysis plans the optical calls
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3, *The `fc` call's record step*);
at any other moment, logged and said in the run's summary, the calculation
going on, as a failed write fails nothing ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8):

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

**What the run's result writer judges: whether the reference geometry is at rest.**

- **The forces.** SIESTA evaluates the undisplaced geometry as its FC step
  0, before the first nudge, and its forces are the first `siesta: Atomic
  forces` block of the run's output. They are printed because every SIESTA
  deck writes `WriteForces` and `WriteCoorStep` true, which no form or
  stage may turn off (`role`, [`engines/template.md`](?doc=engines/template.md)
  § 6.4) — SIESTA prints neither by default, and without them the writer
  would fail after the whole force-constant run. It reads them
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
  `prep` and the run's result writer say one thing.
- **The positions** the projection and the result use are the run's own
  reference geometry, its FC step 0 ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3).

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
  the structure, at the steps it has ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 5 and § 6);
- **a displacement sweep's later stage took the relaxation over** from the
  first (§ 5.9): the first stage is the one to relax again — from the state
  saved before *its* group's first launch, which leaves every run made
  since behind, the later stage's first launch then taking the new
  relaxation; or launch that first stage again cold, and the later stage
  again with `--from` naming its new run;
- **the person stated it relaxed**: relax first — or keep the run, knowing
  that.

The run's result writer says it in the session log, and the viewer's relaxation row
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

### 5.6 Where SIESTA's infrared and Raman come from, the orbital block it lacks — and the transport connection

**Raman on SIESTA comes from the optical calls of the one vibration run**
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md); the method is
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3): asked by *Compute Raman* — the setting both engines share (§ 3.1) —
for the modes on — those *Raman for* picks, every mode unless a frequency
range is given, unless the stage's weights say otherwise ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3):
SIESTA's optical calculation at $\pm\delta Q$ along each, and the
strength derived at a laser the person names after the run ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2). What its numbers mean in a cell holding metal — the value at the laser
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
(§ 2.2, [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)).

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
  stronger coupling — which side that is, the mode's sign, § 4.5); what an
  average over those geometries measures, and why only a lopsided response
  moves it, is
  [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
  § 3 and § 4. This is built: a mode's frame set (§ 5.10 ③) and a transport calculation at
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
| what holding means here | atoms held | info | the held atoms sit outside the `FC.First`..`FC.Last` range, so no force constant is taken with respect to them; the frequencies are those of the free atoms in the still field of the held ones; the thermochemistry is vibrational only; with *Compute IR* on, every atom's charge is recorded at every nudge (§ 5.10 ②); with *Compute Raman* on, Raman comes from the optical calls ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2) |
| *Raman for* at `range` with neither end, or its minimum above its maximum | *Compute Raman* on | error | a range stated nowhere; two ends that conflict |
| a held spin count | *Compute Raman* on, *unrestricted* with a count held (`Spin.Fix` written) | warning | with a fixed number of unpaired electrons, SIESTA's Raman step can mistake which orbitals hold electrons, so the Raman peak heights may be wrong; the frequencies, the mode shapes and the IR are fine. For Raman, *Unpaired electrons (2S)* set to `free` instead, and SIESTA's output searched for "spin moment" after the run: the number set, and every result is fine; another, and back to that number, the Raman peak heights not trusted ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2, *A held spin count*) |
| the relaxation | box unticked | info | the run relaxes first, in its `relax` call, to this calculation's force tolerance, before the force constants |
| the relaxation | box ticked | warning | the frequencies will be off if the structure is not relaxed at this level of theory; the job measures the forces at the force-constant run's undisplaced step against that tolerance (§ 5.5) |
| the relaxation record | the structure carries one, or the box is ticked and it carries none | as § 2.2's table says | § 2.2's table |

After the run, with the box unticked, the relaxation's outcome is the run's
own: the run's result writer ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8) judges the largest force on the free atoms at the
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
first stage's over, is none of them ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4; `displacement_sweep.sweep_stages`). **Every
stage is one run of calls** ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)), and **a later stage continues from
the first**: its first launch takes the first stage's `relax` call over
from that stage's newest run, which must have finished, so every stage's
force constants are taken at one relaxed geometry ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6) —
`--from` names another run to take it from, and `--cold` takes nothing, the
stage then relaxing on its own
([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4). It
builds on the first stage, so it never shares that stage's job: the groups
a new sweep is numbered with are 1, 2, 2, …
([`execution/job-request.md`](?doc=execution/job-request.md) § 3.3). Each
stage's job writes its own result in its own run (§ 5.5) — its
`<label>.FC`, its output, its `<label>.spectra.json` — the raw data at that
displacement, never merged or moved; a stage's force-constant call continued
over runs is read whole by the call's one reader ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6), the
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
Raman* stage, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4) it reads each stage's newest run through the layout's doors, and each
spectrum through the one typed reader. It writes
**`<label>.fc-sweep.json`** at the calculation root (schema
`molbuilder/fc-displacement-sweep@2`, `spectra/displacement_sweep.py`; every
version read by key, no version floor — a version-1 record's `fc_range_1based` read
as `fc_range_engine_1based`, the same numbers, its name said) and prints the
same record as text; the Results tab opens the record at the
calculation root (the `fc-sweep` presenter), which draws every key below.
**Each stage is read state first** — its newest run's state, then its
spectrum, through the one answer to *this stage's result*
(`continuation.stage_result`,
[`execution/architecture.md`](?doc=execution/architecture.md) § 3.2;
[`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2, *What a
run's result is fit for*): a stage whose newest run holds its spectrum is
compared as any other, its run's state where not *complete* said beside its
numbers (`stages[]`, below; `continuation.RunResult.state_not_complete`) in
the one wording, *; its run: …* (`job.its_run_words`), wherever the record
is printed or shown. A
stage without a result says why in its run's state, read over its calls
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 7), or, with no run yet, in the words `jobset status` uses:
not launched, queued or running is **pending**, never a failure; a run
that failed, one that finished without its spectrum, or a spectrum the
reader refuses is **failed**, with the reason — and so is a run whose
state does not read. A run that holds no result is said in the one
sentence for it, naming the run and the state its state was read as, once
— the kind's `no_result`, whose cases
and words are [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1's. **Each such row says its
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
| `stages[]` | per stage: its name; the paths of its run (the record's `attempt` key, the code's word for a run), its spectrum and its `.FC` — of a force-constant call continued over runs, its last run's, the call read whole from there ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6); what it varies (the names its description overrides of the template, each at the value its prep recorded, `prepared-with.json` — the value its runs computed, never the description's value since, [`execution/job-system.md`](?doc=execution/job-system.md), *Changed after it ran*); the displacement SIESTA used (`fc_displacement_ang`, from the stage's spectrum, which read it from the `.FC` header) and the atoms it nudged, `fc_range_engine_1based` — `FC.First … FC.Last` in SIESTA's numbering, the deck's held-first order (§ 6.2); its asymmetry diagnostic; its stationarity verdict with the largest free-atom force and the criterion; its mode and removed-motion counts; SIESTA's version; and its run's `state` and `detail` where not *complete* — a key added, read by key | read from the stage's spectrum, after its run's state (`continuation.stage_result`); what it varies from its prep's record |
| `modes[]` | per mode of the reference stage (the first with a result): its frequency at every stage — for a member of a degenerate set, each stage's member of the same rank within the set — the matched mode's index there, the shapes' overlap, the change from the reference, the spread across stages, and a flag when a tolerance was given | modes matched **by shape**, by the one alignment of two calculations' modes (`normal_modes.aligned_modes`, [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6): the mass-weighted eigenvectors over the free atoms, assigned one to one so the total is largest, a degenerate set matched as a set and turned onto the reference stage's — its overlap, after the turn, with the span of the reference mode's set (`overlap_with_set` of [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6), and a set's rows the least of its members', one number for the set. A mode of no set is never compared by rank: ranks swap between displacements when two modes are near-degenerate, and by rank two different motions would be compared. A member of a set is: it meets each stage's member of the same rank within the set, lowest with lowest — which member meets which is the eigensolvers' turn, the set's sorted frequencies are not, so a change of the set's split is seen (`displacement_sweep.mode_rows`) |
| `force_constants[]` | per stage against the reference: the largest change of any force constant over the block both nudged, in eV/Å², and that change relative to the largest constant | $H(\delta)$ from each stage's raw `.FC`, through the force-constant call's one reader (`read_force_constant_run`, § 5.5), which reads each `.FC` by `parse/engines/siesta_fc.py` |
| `tolerance_cm1` | the threshold a person gave (`summarize task --tolerance-cm1 X`), or `null` | a mode is flagged when its spread exceeds it; without one nothing is flagged — the numbers are stated and the judgement is the person's |
| `pending[]` | stages whose result is still to come: the stage, its run, its state (described; prepared and not launched — *ready to launch* or *waits for*, the ready door's; `pending`, `queued`, `running`) and its words — a run's, the one sentence for a run holding no result; a stage with no run, the ready door's detail | the run's state read once, before its result (`continuation.stage_result`) |
| `failed[]` | stages whose run ended without a readable result, or whose state does not read: the stage, its run, its state (`failed`, `finished` without the spectrum, `unreadable`) and its words — the one sentence, or the result's reader's refusal | as `pending[]` |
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
a result (`POST /api/spectra/load`, § 6) — serves the element shares, never
storing them; the bonds' numbers are a script's, the load serving only the
line said of them *(the user, 2026-12-02)*:

- **the element shares among the free atoms** — each free atom's stored
  share of the mode's motion (`motion_share`, § 6.6) summed by element
  (`motion_share_by_element`), as the viewer shows it
  ([`web/spectra.md`](?doc=web/spectra.md) § 4.2);
- **the bonds a mode can move**, and what each mode does to each — every
  bond with a free atom at one end or both (a bond between two held atoms
  never moves and is left out), found where the result is read by the
  vibration's bond rule, covalent radii × 1.2 (`chemistry.bonds_of`, its
  one home [`model/chemistry.md`](?doc=model/chemistry.md) § 4). Per bond:
  its change per unit $Q$, $s$ (for mode $k$, $s_k$); its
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
filter, not a ranking. How much of the free atoms' motion is whole-body —
the free part sliding or rocking as a unit against the held anchor, the
second quantity of [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5.7.7's first row — is not computed
([`plans/plan.md`](?doc=plans/plan.md)).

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
  run's result writer reads each step's two blocks through SIESTA's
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
    $\partial q_A/\partial Q$.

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
charge on the free atoms, by a stated partition, is not. On the carried CO₂ (§ 0), held by its carbon, light along z sees only the
antisymmetric stretch and light along x only the bends, whose sum alone is
fixed (`degenerate_set_totals`, § 4.5); the view's numbers by both
partitions, and why each mode absorbs or not, are
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) § 2.3.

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
[`engines/transport.md`](?doc=engines/transport.md) § 2a.9's. No
calculation kind computes [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5.7.7's third row — one periodic SCF per
frame, in the force-constant run's own cell and settings, giving $E_F$, the
free atoms' projected density of states and their levels at each frame
([`plans/plan.md`](?doc=plans/plan.md)).

**The PySCF probe** computes at the same nodes a mode's own thermal set is
written at — the thermal state's at the probe's temperature, three by
default — so its SCFs give each orbital's average over the state and its
shift, which the record holds, and the slope, the coupling $g_\nu$ and the
Huang–Rhys factor, which are views the load and a script compute ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4).

**What it costs** (R8): ① and ② nothing beyond reading the result and one
output switch on the force-constant deck; ③ nothing until a calculation is
made of the frames — one device SCF per frame, for the modes chosen.

### 5.11 One run of points — relaxation, force constants and Raman, each SIESTA call a point of the run

A SIESTA vibration is **one run**, as a PySCF vibration is: its relaxation,
its force constants and its Raman are phases of one job — one prep, one
launch, one result in PySCF's shape. SIESTA is a separate program, so each
phase is one or more SIESTA calls — one `relax` call, one `fc` call, and an
optical call per frame — each in a folder of its own, walked in order by
the job's own script; the run keeps every call's own records, writes one
result and reports as one run. Its shape, its files on disk, the walk, the
one deck writer, a call that does not end normally, a launch again, the
records, the monitor, the result, each phase's settings, the check its
design was drawn against and its tests are
[`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md).

### 5.12 The Raman of a SIESTA vibration — the step, the strength at a laser, and Raman in steps

A SIESTA mode's Raman strength is a central difference between two optical
calls pushed $\pm\delta Q$ along the mode, the push chosen before the run by
one of two rules; the strength at a laser the person names is computed
when asked from the spectra the run stored, and never written into the
run; and the Raman can be computed in steps — a weight per mode choosing
which optical calls run and in what order, and a later *Refine Raman*
stage taking the first stage's force constants over to compute the Raman
at its own, finer optical settings. Those rules — the Raman step, the
Raman at a laser and its export, the weights, the *Refine Raman* stage and
the table across the stages — and their tests are
[`engines/vibration-raman.md`](?doc=engines/vibration-raman.md).

## 6. The result file — `<label>.spectra.json`

One file, every engine — written by the PySCF deck, and on SIESTA at the
run's root by the run's result writer ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8); read by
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
- each probed mode's probe ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4);
- each mode's swing — how far the atom that moves most goes per unit of
  amplitude, and that atom's nearest neighbour
  ([`web/spectra.md`](?doc=web/spectra.md) § 4.2) — and, in the frame-set
  readout, the bond check's lines; never a bond's numbers, which are a
  script's (`v.bonds`, `m.bond_stretches`; § 5.10 ①, [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 3, the bonds row);
- the Methods paragraph's added sentences (§ 4.10);
- the infrared and Raman views a person asks (§ 5.10 ②; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2);
- the Raman across the stages, where the result is a merged run of a
  calculation with *Refine Raman* stages (`raman_stages`,
  `raman_stages_said`; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 5).

A view the result cannot give is served as its refusal, in words, and the
rest of the result loads as usual. Each field on the wire is
[`web/web-api.md`](?doc=web/web-api.md) § 5a.

### 6.1 The schema version — every version from the version floor, read by key

The result states its version (`schema_version`; this molbuilder writes 19,
`spectra.results.SCHEMA_VERSION`) and the molbuilder that wrote it
(`molbuilder_version`). The reader reads **every version from the version
floor key by key** (`spectra.results.FAMILY`, through `persist.by_key`;
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b): the version is a note said beside what was read. A result a
later molbuilder wrote is read for the keys this molbuilder knows, the rest
said, not read.

Its version floor is its own version 9 (molbuilder 2.14.0, 2026-10-18), when
it took its present layout: the structure stated whole, the atoms' elements
and positions no longer the equilibrium's. Since, each change is a key added
or a row:

| key | since version | in an older result |
|---|---|---|
| **measured** — the atom index map | 10 | read as listed by user index, as 2.32.0's reader made it |
| the charges | 11 | said missing |
| a mode's dipole change | 12 | said missing |
| the optical calls | 13 | said missing |
| the force constants | 17 | said missing |
| a mode's polarizability change | 19 | said missing |
| **derived** — every value a mode's row derives, and the modes' thermal block | 15 | worked out again on read |
| the activity verdicts | 18 | worked out again by today's rule |
| the degenerate sets | 19 | worked out again from the modes and the structure |

A key whose meaning changed — the atom index map before 10, a PySCF mode's
probe before 16 (said, not read),
the activity verdicts and the Raman step's rule before 18 — is read as
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b's *vibration result* rows say.

| written as | read |
|---|---|
| version 9 and later | key by key, its version said where it is not 19 |
| before version 9, the version floor | not read: *run the vibration again* |

Each data file a vibration writes beside its result — `.spectra.nc`,
`.optical.nc` — and the exported Raman view, `.raman.nc`, is read the same
way, by its own declaration and version floor
([`model/datafiles.md`](?doc=model/datafiles.md) § 9.0.8).

### 6.2 The keys, and who writes each

| key | written by | meaning |
|---|---|---|
| `schema_version` · `engine` · `engine_version` · `molbuilder_version` · `timestamp` | both | provenance; `engine` is `pyscf` or `siesta`; `timestamp` by the clock every record of a run is stamped with (`runrecord.stamp`: UTC, to the second, `Z`) on both engines — the SIESTA run's result writer's and the PySCF script's, which imports it from `mb_pyscf.pyz` — so it compares with its run's |
| `structure` | both (§ 6.10, part 1) | the equilibrium structure whole, `Structure.to_dict(view=False)`: the geometry the Hessian is taken at, in the user order, its box, its labels — the held atoms as its two held labels, `frozen_atoms` and `frozen_for_spectrum` — its identity columns and `info` |
| `n_atoms_total` · `free_atom_idxs` · `frozen_atom_idxs` | both | 0-based, in the **user** order (SIESTA's mapped back through the deck's order record); the two lists partition `range(n_atoms_total)` and the reader refuses otherwise. `frozen_atom_idxs` is written only in a file that has no geometry yet, a PySCF result's first writes; once the structure is stated, the held list is its two held labels together (`Structure.held_atoms(for_spectrum=True)`; § 6.10, part 2) |
| `atom_index_map` | both | which index the result's atoms are listed by — `user_index` — and each atom's user and engine index ([`model/atom-index.md`](?doc=model/atom-index.md) § 5.1); the SIESTA run's result writer from its deck's order record, the PySCF deck the identity |
| `equilibrium.{scf_energy_eh, mo_energies_eh, homo_idx}` | PySCF | the reference SCF and its orbital ladder — the **energy subgroup** of the equilibrium block, which travels whole or not at all: **`null` in all three on SIESTA** (a periodic engine has a Fermi level, not a HOMO), and `null` in one slot only is a broken file. The masses below are separate, stated with the geometry |
| `equilibrium.masses_amu` | both, wherever the geometry is | every atom's mass in amu, in the user order — the masses the analysis weighted by, as the deck states them (I3): one positive finite number per atom, refused otherwise (§ 6.7). What a vibration's frame set's `mass_amu` channel is copied from ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5) |
| `equilibrium.polarizability_ang3` | PySCF, with Raman | **the static polarizability at the run's geometry**: the 3×3 tensor $\alpha_{ij}$, the dipole induced along $i$ by a unit static field along $j$, in Å³ (§ 6.4) — the one number the outside check of § 4.6 compares against. The key is absent with Raman off, before the sweep ends, and on SIESTA; one that is not a finite 3×3 is refused (§ 6.7) |
| `modes[]` | both | ascending frequency; every entry a vibration (§ 6.3) |
| `degenerate_sets` | both | **derived** (§ 4.5, § 6.6): the modes of one frequency, read from the structure's symmetry — a list, one entry per set, `{modes, frequency_cm1, spread_cm1}`: its modes' numbers ascending, their mean frequency and highest less lowest, in cm⁻¹; the sets in the order of their first mode; `[]` where the structure has none, and before the modes exist |
| `removed_motions.{count, patterns}` | both | what the harmonic analysis removed before diagonalising: the count and the orthonormal Cartesian patterns over the free atoms; `len(modes) = 3·n_free − count` by construction |
| `hessian_scope` · `n_atoms_in_hessian` · `hessian_density_fit` | both | `free` (second derivatives for the free atoms only, atoms being held) or `all` (nothing held) — the one decider's word, which both routes write and the reader checks against the held set (`results.hessian_scope_of`); how many; whether the Hessian itself was density-fitted (`false` on the reduced route, `null` on SIESTA) |
| `hessian_eh_per_bohr2` | both | **the force constants**: the free–free block of the Hessian the route handed the one harmonic path (§ 4.5), $H_{a\alpha,b\beta} = \partial^2E/\partial R_{a\alpha}\,\partial R_{b\beta}$, in Eh/bohr²: <br/>• a list of shape `(n_free, 3, n_free, 3)` — free atom $a$, its axis $\alpha$ (x, y, z), free atom $b$, its axis $\beta$ — both atom axes in the order of `free_atom_idxs`, the user order (SIESTA's put back through its deck's order record, § 5.2); <br/>• SIESTA's the two-sided central differences symmetrised (§ 5.5); PySCF's the analytic block as PySCF returned it (§ 4.4); <br/>• written with the modes — PySCF's Phase 2, SIESTA's run's result writer ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8) — and `null` before them (§ 6.5); <br/>• the modes are checked against it on read (§ 6.6); `with_masses` diagonalises it at other masses ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6) |
| `ir_route` · `ir_fd_step_ang` · `raman_route` · `raman_fd_step_ang` | both | which route produced each strength and the step of a difference (§ 4.6) — on SIESTA `ir_route` `charges` (the infrared derived from the stored charges, § 5.10 ②) and `raman_route` `optical` ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2), its `raman_fd_step_ang` $\delta$ under the force-constant displacement and `null` under the zero-point fraction, where no one step serves every mode (`optical.step`); `none` when not computed |
| `phase_relaxation` · `phase_frequencies` · `phase_raman` · `phase_ir` · `phase_es` | both | what the result holds of each phase: `not requested` · `empty` (asked, not held whole yet) · `complete` (§ 4.9); the SIESTA writer's values: [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8 |
| `relaxation` | both | the relaxation before the measurement, and the force judged at the measured geometry — its keys, *The `relaxation` block*, below the table |
| `modes_thermal` | both | **derived** (§ 6.6): `{temperature_k, thermal_spread_amu12_ang, mean_quanta}` — the modes' temperatures, the file's own list (§ 6.6), and each mode's spread and mean quanta at each; an imaginary mode's row `null`; the block `null` before the modes exist, stated so from the run's first write (§ 6.5) |
| `thermo` | both | `regime`, the headline temperature — and pressure for `rrho`, `null` for `vibrational-only` — with `zpe_eh`, `h_eh`, `s_eh_k`, `g_eh`, `n_modes`, `n_imag_excluded`, `n_rigid_removed`, `note`, and `grid` (§ 4.7) |
| `selected_mode_idxs_1based` | PySCF | the modes that got the electronic-structure probe |
| `config` | both | how it was computed. PySCF: what the description held, as a dict. SIESTA: the engine, the kind (`calculation`), the stage, and `deck` — the force-constant call's deck, of a call continued over runs its first run's, whose range is the call's ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6): its `name` and the file's `sha256`; its `keywords` and `blocks`, every keyword and block it states, as written — the functional, the basis, the mesh, the k-points, the species — **all except the geometry** (the coordinates and the lattice, which the result states as its structure); and its `pseudopotentials`, each species' `<label>.psml` SIESTA opened beside the deck, by name and sha256 |
| `methods_text` · `bibliography_keys` | both | the composed paragraph and the keys it cites (§ 4.10) — at load, a view shown adds its sentence (§ 5.10 ②, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2), the Raman's with its citation among the keys |
| `engine_metadata` | both | engine-specific facts; SIESTA: `fc_file`, `fc_displacement_ang`, `fc_range_engine_1based`, `fc_asymmetry_max_ev_ang2`, `reference_force_criterion_ev_ang` (§ 5.5). `fc_range_engine_1based` is `FC.First … FC.Last` in SIESTA's numbering — the deck's held-first order, 1-based — named as the engine's here and in `fc-sweep.json`'s stage rows: an engine fact, not an atom's identity ([`model/atom-index.md`](?doc=model/atom-index.md) § 4.1). Of a force-constant call continued over runs ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6), `fc_range_engine_1based` is the call's whole range — its free atoms — and `fc_file` its last run's `.FC` |
| `optical` | SIESTA | the optical calls' citation ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8); `null` where no optical call was planned, and on PySCF — its keys, *The `optical` block*, below the table |
| `partial_charges` | SIESTA | `{displacement_ang, steps, charges_e}` — the force-constant run's steps in SIESTA's order (§ 5.4): `steps[i]` is `{atom, axis, side}`, the displaced atom by user index, `x`/`y`/`z`, −1 or +1, step 0 the reference `{null, null, 0}`; `charges_e.hirshfeld[i]` and `charges_e.voronoi[i]` every atom's charge at step `i`, in e, positive where electrons left the atom, in the user order (§ 5.10 ②). `null` when the deck asked for none (*Compute IR* off), and on PySCF; a deck that asked and an output that printed none is the record step's error, the force-constant call then not done |
| `runtime_info` | PySCF | CPU, threads, GPU — the run's set-up as it started (`runtime_info.runtime_facts`), never the machine's name: which machine a run ran on is the run's own records' — its session log, the run panel's *Host* ([`web/results.md`](?doc=web/results.md), *Computation*)  — not its result's, which is shared and kept |

**The `relaxation` block** — the relaxation before the measurement, and the
force judged at the measured geometry, on both engines:

- `enabled` — a relaxation ran: PySCF's in its script, or SIESTA's `relax`
  call, its own or one taken over from a sweep's first stage (§ 5.9); false
  when *Structure is already relaxed* was ticked;
- `already_relaxed` — the person's statement, as made;
- `n_steps` — the relaxation's steps (on SIESTA, from its `relax` call's
  record);
- `record` — on SIESTA, the `relax` call's relaxation record whole, from the
  run's index ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3), `null` when no call relaxed; always `null` on
  PySCF, whose relaxation the other keys state;
- `max_force_eh_bohr` — the largest force component over the free atoms, the
  one judged; `max_force_all_atoms_eh_bohr` — the same over every atom; both
  Eh/Bohr (§ 4.3, § 5.5);
- `converged` — the judged force within this calculation's criterion, one
  meaning on every route (§ 4.2, § 4.3, § 5.5) — the two forces and the
  verdict by the one rule both routes ask (`results.judged_force`, R5);
- `warning` — the route's words on the geometry the modes were taken at:
  - on SIESTA always a sentence: that the force-constant run relaxes nothing
    and takes its reference geometry as the stationary point, then the force
    read back within the criterion — or, above it, the warning that the
    geometry is not a stationary point, with its remedy (§ 5.5), in the
    words both routes' warnings share (`results.not_stationary_words`: *the
    geometry the frequencies are taken at is not a stationary point at this
    level of theory: the largest force on the free atoms is … against ….
    The frequencies are the curvature at this point, not at the minimum, and
    will be off.*);
  - on PySCF `null`, or a warning where the relaxation missed geomeTRIC's
    criteria (§ 4.2) or a structure stated relaxed has a force above the
    criterion (§ 4.3);
  - the viewer's relaxation row shows it where no relaxation ran, and where
    one ran only when `converged` is not true.

**The `optical` block** — the optical calls' citation, on SIESTA:

- `data_file` · `data_sha256` — the calls' data file at the run's root, and
  its bytes' sha256;
- `direction` — the light's three components (`Optical.Vector`);
- `displacement_ang` — $\delta$, the force-constant run's step;
- `step` — the Raman step, `{rule, zero_point_fraction}`:
  `force_constant_step` with `null`, or `zero_point_fraction` with $f$ — the
  rule each mode's $\delta Q$ was taken by ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1);
- `selection` — `{asked, applied}`;
- `modes[]` — `{mode, frequency_cm1, dq_amu12_ang}`.

A key not one of these is said and not read (§ 6.7); one missing is
refused.

### 6.3 A mode

| key | meaning |
|---|---|
| `index_1based` · `frequency_cm1` · `has_imag` | a negative wavenumber **is** an imaginary mode (a saddle, not a minimum), reported, never dropped; the frequency checked on read against the force constants at the result's masses (§ 6.6). `has_imag` says so — **derived**, the frequency's sign by the one rule (`vibration.is_imaginary`: negative, never zero), written by both engines and checked on read, and the one rule every derived value of the mode reads it by (§ 6.6) |
| `eigenvector_canonical` | `(n_free, 3)` Cartesian, $\sum m_k\lvert L_k\rvert^2 = 1$ in amu — the science form: strengths, the physical amplitudes and the element shares pair with **this** one. Checked on read against the force constants, up to its sign and, within a degenerate set, a turn among the set (§ 6.6) |
| `eigenvector_display` | the same, rescaled so its **largest absolute Cartesian component** is 1 (not the largest per-atom length: an atom moving off-axis swings up to $\sqrt{3}$ of it) — the animation's exaggerated form only |
| `ir_intensity_km_mol` · `raman_activity_a4_amu` | `null` when the channel was not computed (not requested, or the engine has none); **`0.0` is a measured absence**, a symmetry-forbidden band's leftover |
| `dipole_derivative_d_per_ang_amu12` | each mode's dipole change $d\mu/dQ$, three components x, y, z in D/(Å·amu½) (PySCF where infrared was computed; `null` otherwise): the vector `ir_intensity_km_mol` is the orientation average of, and every light direction's strength is computed from (§ 4.6) |
| `polarizability_derivative_ang2_per_amu12` | each mode's polarizability change $d\alpha/dQ$, the 3×3 tensor $(d\alpha/dQ)_{ij}$ in Å³ per amu½·Å, so Å²/amu½ (PySCF where Raman was computed; `null` otherwise): the tensor `raman_activity_a4_amu` is Placzek's invariant of (§ 4.6), and every polarized Raman number — a light along one direction, scattered along another, a combination of a degenerate set's members ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6) — is computed from |
| `electronic_structure` | the probe of § 4.8, the node record of [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4: the state its nodes are of, the nodes and their weights, the orbital window's energies and the SCF energy at each node, each orbital's match across the geometries, `homo_index_in_window`, the levels' average over the state and its shift, the marks, and the SCF's two tolerances; `null` when the mode was not selected |
| `ir_active` · `raman_active` · `activity_class` | **derived**, **written by both engines** through one function and checked on read, at the default share; served at the share a person asks (§ 6.6) |
| `motion_share` · `largest_zero_point_move_ang` · `reduced_mass_amu` · `force_constant_mdyn_per_ang` | **derived**, **written by both engines** through one function and checked on read (§ 6.6): each free atom's share of the mode's motion (1, one per free atom in the free list's order), the largest single-atom move at $Q_{\mathrm{zp}}$ (Å), the reduced mass (amu) and the force constant (mdyn/Å, by Gaussian's convention [Ochterski1999]) — each one's definition, and when it is `null`: [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 3 |
| `zero_point_amplitude_amu12_ang` · `zero_point_displacement_ang` | **derived**, **written by both engines** through one function and checked on read (§ 6.6): the mode's zero-point amplitude $Q_{\mathrm{zp}}$, amu½·Å ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b.1), and every free atom's displacement at it, Å — their definitions: [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 3. `null` for an imaginary mode, which has no amplitude |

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
| `modes[].ir_intensity_km_mol` | $d\mu/dR$ (analytic response, or dipoles at displaced geometries) | **derived** — $d\mu/dQ = \sum (d\mu/dR)\cdot L_{\mathrm{canonical}}$ (`vibration.projected_on_mode(DMU_DR, L_canonical)`, [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 2), then its average over orientations (§ 4.6) | km/mol |
| `modes[].dipole_derivative_d_per_ang_amu12` | the same $d\mu/dR$ | **derived** — $d\mu/dQ = \sum (d\mu/dR)\cdot L_{\mathrm{canonical}}$, the vector itself, before it is squared (§ 4.6) | D/(Å·amu½) |
| `modes[].polarizability_derivative_ang2_per_amu12` | the same polarizabilities at displaced geometries | **derived** — $d\alpha/dQ = \sum (d\alpha/dR)\cdot L_{\mathrm{canonical}}$, the tensor itself, before Placzek's invariants are taken of it (§ 4.6) | Å³/(Å·amu½) |
| `degenerate_sets` | the modes and the structure | **derived** — the structure's operations, each atom on an atom of its species and mass, and the modes they mix (§ 4.5); each set's mean frequency and spread from its modes' | 1 · cm⁻¹ |
| `modes[].raman_activity_a4_amu` | polarizabilities at displaced geometries, in Bohr³ | **derived** — central differences over the free Cartesian coordinates, $d\alpha/dR$; projected onto the mode, $d\alpha/dQ = \sum (d\alpha/dR)\cdot L_{\mathrm{canonical}}$ (`vibration.projected_on_mode`, [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 2); the tensor made Å³ per amu½·Å by $(\mathrm{Bohr}/\text{Å})^3$, then Placzek's $45a'^2 + 7\gamma'^2$ of it (§ 4.6) | Å⁴/amu |
| `modes[].zero_point_amplitude_amu12_ang` · `zero_point_displacement_ang` | the mode's frequency and canonical vector | **derived** by the one function both writers call (§ 6.6), each by `vibration`'s own — `zero_point_amplitude_amu12_ang`, `zero_point_displacement_ang`: $\sqrt{16.858/\tilde\nu}$, times $L_{\mathrm{canonical}}$ per free atom (§ 6.3) | amu½·Å · Å |
| `modes[].motion_share` · `largest_zero_point_move_ang` · `reduced_mass_amu` · `force_constant_mdyn_per_ang` | the mode's frequency and canonical vector, and the masses of § 6.2 | **derived** by the same function (§ 6.6), each by `vibration`'s own — `motion_shares_of`, `largest_zero_point_move_ang`, `reduced_mass_amu`, `force_constant_mdyn_per_ang` (§ 6.3, [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 3) | 1 · Å · amu · mdyn/Å |
| `modes_thermal` | the modes' frequencies | **derived** by the same function (§ 6.6) — `vibration.thermal_row` at each of the modes' temperatures, the file's own (§ 6.6) | K · amu½·Å · 1 |
| `relaxation.max_force_eh_bohr` (SIESTA) | the first `siesta: Atomic forces` block of the run's output, its FC step 0 | **read** by the run's result writer (§ 5.5) — the largest over the free atoms, eV/Å → Eh/Bohr; `converged` against the tolerance the reference geometry was relaxed to (§ 5.5) | Eh/Bohr |
| `engine_metadata.fc_asymmetry_max_ev_ang2` (SIESTA) | the `.FC` file | **derived** — $\max\lvert H_{ij} - H_{ji}\rvert$ over the free block before symmetrisation (§ 5.5) | eV/Å² |
| `engine_metadata.reference_force_criterion_ev_ang` (SIESTA) | the tolerance the reference geometry was relaxed to (§ 5.5) | **read** by the run's result writer from the deck's `vibration` block — the criterion the verdict used, so the verdict carries its provenance (§ 5.5) | eV/Å |
| `modes[].electronic_structure.state` · `q_amu12_ang` · `weights` | — | the state is the person's temperature on the mode's oscillator (`probe_temperature_K`); the nodes and weights **derived** from it, the frequency and the node count by the one rule (`vibration.probe_rule`, [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4) | — · amu½·Å · 1 |
| `modes[].electronic_structure.mo_energies_eh`, `scf_energies_eh` | `mf.mo_energy`, `mf.e_tot` at each node | stored as is, node by node, node 0 the equilibrium's; an orbital energy not finite written as null (`spectra.results.finite_or_none`); a node whose SCF failed (did not converge, or stopped) `null` throughout ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4) | Hartree |
| `modes[].electronic_structure.orbital_match` | the overlap of the two geometries' orbitals, $C_0^{\mathsf T} S(R_0, R_j)\,C_j$ | **derived** in the deck (`spectra.pyscf_vibration.orbital_match`): each window orbital's equilibrium partner, its place in the window, `null` outside it | index |
| `modes[].electronic_structure.average_eh` · `shift_eh` · `marks` | — | **derived** from the node energies, the weights and the tolerances (`vibration.probe_average`, `probe_marks`), written beside them and checked on read (§ 6.6) | Hartree · Hartree · words |
| `modes[].electronic_structure.scf_conv_tol` · `scf_conv_tol_grad` | the solver's `conv_tol` and `conv_tol_grad` | read back off the solver once per run (`input.emit_scf_criteria_readback`); the gradient's PySCF's own $\sqrt{\texttt{conv\_tol}}$ where none is set | Hartree |
| `removed_motions` | — | **derived** by the one rule (§ 4.5), on both engines | count · (count, n_free, 3) |
| `thermo` | PySCF's `thermo.thermo` (rrho) or the one home's vibrational sums | the deck computes, the viewer draws; the headline is a row of the grid (§ 4.7) | Eh, Eh/K |
| `relaxation.max_force_eh_bohr` (PySCF) | the nuclear gradient at the judged geometry | the largest force over the **free** atoms; the all-atom figure beside it | Eh/Bohr |
| `hessian_eh_per_bohr2` | PySCF: the analytic Hessian over the free atoms (§ 4.4's three branches); SIESTA: the `.FC` rows in eV/Å² | **stored as handed to the one path** (§ 4.5) — what each route hands it is § 6.2's row | Eh/bohr² |
| `partial_charges.charges_e` (SIESTA) | each step's *Hirshfeld* and *Voronoi Atomic Populations* blocks of the run's output | **read** by the run's result writer through SIESTA's one reading pass, put in the user order through the deck's order record; the free atoms' infrared is **derived** from them when asked (§ 6.6) | e |

**What a test of this table can guard.** A number molbuilder only passes
through is the engine's to answer for — a test asserting the size of
`scf_energy_eh` tests PySCF; what is molbuilder's is that it reaches the
right key in the right unit, unrounded. A number molbuilder **derives** has
its rule in a function the PySCF script imports from `mb_pyscf.pyz` —
`homo_index`, the modes' one assembly (§ 4.5) with the harmonic path, the
wavenumbers and the imaginary flag in it, the thermochemistry's sums, the
structure the result states, the projection onto a mode ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 2)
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
| `modes[].polarizability_derivative_ang2_per_amu12` | the tensor, where Raman was computed | `null` — SIESTA's Raman is the optical calls' ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)) |
| `degenerate_sets` | the structure's, by the one rule (§ 4.5) | the same rule, in the deck's held-first order, as the force constants were computed — which modes an operation mixes does not depend on the order |
| `modes[].electronic_structure` | present on selected modes | `null` |
| `ir_route` / `raman_route` | `ir_route` `analytic` · `finite-difference` · `none`; `raman_route` `finite-difference` · `none` | `ir_route` `charges` once the charges are stored, else `none`; `raman_route` `optical` where the run's optical calls were planned ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8), else `none` |
| `thermo.regime` | `rrho` or `vibrational-only` | `vibrational-only`, the vibrational contributions alone (no total energy is reported, so `h_eh` and `g_eh` are sums above an electronic minimum taken as zero) |
| `relaxation` | the tracked phase | the force-constant run relaxes nothing: `enabled` says whether the run's `relax` call did ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3), and the verdict is the force at FC step 0 (§ 5.5) |
| `hessian_density_fit` | `true` / `false` | `null` |
| `hessian_eh_per_bohr2` | the analytic block as PySCF returned it; the one path takes its symmetric part (§ 4.5) | the central differences, symmetrised by the run's result writer; the asymmetry before it is `engine_metadata.fc_asymmetry_max_ev_ang2` |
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
run's result writer's analysis (`vibrational_analysis`, § 5.5) builds one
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
(`spectra/derived.py`, which the SIESTA run's result writer reaches through
`SpectraResults` and the PySCF deck imports from `mb_pyscf.pyz`): a result
file is a full record a person reads without molbuilder (§ 6.8). The reader
computes them again with the same function and refuses a file whose stored
value disagrees (§ 6.7) — a file never carries a number its own inputs
contradict.

**The activity rule — one for both channels and both engines.** Whether a
band is active is decided, not read, because a symmetry-forbidden mode's
stored strength is a floating-point leftover, never an exact zero (a free CO₂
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
  Raman (`present_floor`: `activity.CHANNEL_PRESENT_FLOOR_IR_KM_MOL`,
  `CHANNEL_PRESENT_FLOOR_RAMAN_A4_AMU`) — at or below which a strength is no
  band at all. A channel whose
  strongest real strength is at or below its floor **holds no band**: there
  is nothing to take a share of, so the ranking against the strongest
  (`relative`) is NaN and every mode with a strength is inactive.
- **With no real mode's strength computed** — none yet, or every one
  imaginary — there is nothing to judge by: no line, and every verdict
  `null`, never *inactive*; a stored class is then `partial`.
- **A SIESTA result stores `partial` on every mode**: its infrared and
  Raman are views computed when asked (§ 6.5), each taking this same rule
  and stating its cut — the Raman at a laser on the modes the run computed
  ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2), the infrared from the charges (§ 5.10 ②) — never
  written into the file.

**Why a ten-thousandth** — why a share at all, against a fixed strength,
is [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.2b. A ten-thousandth lies between where the leftover sits and where the
weakest real bands do on every run measured. The leftover, as a share of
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
`relative_threshold`, a ten-thousandth by default
(`activity.DEFAULT_ACTIVITY_SHARE`), any number strictly between 0 and 1,
asked of a finished run — no run again.

- **One reader reads it**, `activity.read_share`: absent, the default; one
  real number strictly between 0 and 1 — numpy's among them, by the one
  reading of a number (`units.finite_number`); anything else, a truth
  value and text among them, refused by name — *relative_threshold is a share
  of the strongest real mode's strength, between 0 and 1 -- a
  ten-thousandth by default -- not 2* — by every door that takes it, each
  by the one keyword, `relative_threshold=None`: the load (a 400 of the ask's
  own kind, `kind` `ask`, the box named by its label —
  [`web/spectra.md`](?doc=web/spectra.md) § 2.1, § 6), a script's
  `infrared_view`, `raman_view` and
  `activity_classes`, the mode selection's `select`
  ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
  § 3.1), the export ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2), and the rule's own
  doors, `channel_cut`, `channel_cuts` and `classify_modes`, so a script
  asking the rule directly is held to it alike.
- **The stored classes are the default's**: both writers and the check on
  read take it, named (`DEFAULT_ACTIVITY_SHARE`), so a file means the same
  whoever reads it and is never written again for a share asked when
  reading — the classes at another share are a view, served beside the
  file (`derived.activity_classes(modes, relative_threshold=)`, which the load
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
`activity.channel_cut(values, real, *, present_floor, relative_threshold=None)`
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
...     rows = activity_classes(modes, relative_threshold=share)
...     print(share, [k for k, r in enumerate(rows, 1) if not r["ir_active"]],
...           [k for k, r in enumerate(rows, 1) if not r["raman_active"]])
0.0001 [] []
0.01 [4] [2]
0.1 [4, 6, 7, 8] [1, 2, 3, 4, 5, 7]
>>> c = channel_cut(ir, [not m["has_imag"] for m in modes],
...                 present_floor=CHANNEL_PRESENT_FLOOR_IR_KM_MOL, relative_threshold=1e-2)
>>> c.found, round(c.strongest, 3), round(c.cut, 4), round(c.widest_gap_decades, 3)
('no gap', 123.887, 1.2389, 0.544)
>>> cut_words(c, unit="km/mol", active_word="IR-active")
'IR-active above 1.24 km/mol, a hundredth of the strongest; no gap of 2 decades separates the strengths (the widest, 0.5 decades, between 26.4 and 7.55 km/mol)'
>>> activity_classes(modes, relative_threshold=1)
Traceback (most recent call last):
  ...
ValueError: relative_threshold is a share of the strongest real mode's strength, between 0 and 1 -- a ten-thousandth by default -- not 1
```

**Each mode's mechanics are stored** ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 3): each free atom's
share of the motion (`motion_share`), the largest zero-point move, the
reduced mass and force constant, and the block `modes_thermal`, written by
the same one derivation as the classes and checked on read alike.

**A probed mode's probe values are stored too** — its nodes and weights,
each orbital's average over the state and its shift, and each orbital's
mark — written by the one derivation (`vibration.probe_derivations`,
through `spectra.derived`) and checked on read alike; which of the probe's
numbers are stored and which are views is [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4.

**The modes are the force constants'** ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 9, item 3). The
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
measurement). The stored derived values of [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 3 are checked from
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
statement of the rule; § 6.2, § 6.7, [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 3 and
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
region on request ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6). The sums weight nothing: they add the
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

**In the code** — `spectra/derived.py`, the derived values a result states,
stated once for both writers and the reader's check, each composed by
`vibration` ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 3); it travels in both bundles:

- each mode's imaginary flag (its frequency's sign, `vibration.is_imaginary`,
  which every derivation here reads), activity classes, zero-point amplitude
  and displacement, its share of the motion per free atom, largest
  zero-point move, reduced mass and force constant, and the `modes_thermal`
  block at the modes' temperatures;
- a probed mode's nodes and weights, the levels' average and shift and the
  marks (`vibration.PROBE_DERIVED_KEYS`);
- the modes against the force constants the result stores
  (`modes_disagreements`: the one harmonic path at the result's masses);
- a block's stated list read one way (`stated_temperatures`), and a block
  that is not one, or states a key outside a mode's thermal row, refused
  (§ 6.7);
- the masses the file states (`free_masses_of`);
- the check's tolerance and its floor (`DERIVED_RTOL`, `DERIVED_FLOOR`,
  § 6.7);
- the one rule of two frequencies (`eigenvalues_agree`), which a frame set
  read back at other masses asks too
  ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5);
- the classes from a mode row's strengths at a share (`activity_classes`:
  the writers' and the reader's at the default, the load door's at the share
  asked); the degenerate sets checked against the structure and the modes
  (`sets_disagreements`), and each stored channel's band (`channel_bands`,
  the load door's).

### 6.7 What the reader refuses

`SpectraResults` is built at the boundary and refuses, by name:

- **a version below the version floor, or none** — a result written before
  version 9 (§ 6.1), with its way on, or a `schema_version` that is
  not a whole number (`spectra.results.FAMILY`, by `persist.by_key`);
- **a word not its own** — an `ir_route` not `analytic`,
  `finite-difference`, `charges` or `none` (`IR_ROUTES`); a `raman_route`
  not `finite-difference`, `optical` or `none` (`RAMAN_ROUTES`); a
  `hessian_scope` other than the one decider's word for the held set
  (`hessian_scope_of`) — the words the writers write, from one home;
- **an `optical` citation not its own** — a key missing, in it or a mode
  row (a key not its own is said, below), a `step` whose rule is not one of
  `vibration.RAMAN_STEPS` or whose zero-point fraction is not a number above
  0 under `zero_point_fraction` — the step's one check,
  `vibration.raman_step_fraction` — or is stated under the force-constant
  rule, the record's own condition, a direction not three
  numbers, or no `displacement_ang` (`checked_optical`, § 6.2);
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
  nodes are not one per node ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4); and a stored derived value
  (§ 6.6) that disagrees with its derivation beyond a relative $10^{-6}$
  (`derived.DERIVED_RTOL`), each `modes_thermal` row checked at the
  temperatures the file states, the list never rebuilt (§ 6.6);
- **a geometry that does not agree with itself**:
  - a geometry stated without its structure, which is the geometry whole
    (§ 6.10);
  - a free list not in ascending order (the order of every mode's
    eigenvector rows);
  - a `hessian_scope` that disagrees with the held set, or an
    `n_atoms_in_hessian` that disagrees with its scope;
  - a structure whose atom count, held atoms or coordinates disagree with
    the file's own;
  - a file stating neither a structure nor `frozen_atom_idxs`;
  - free and held lists that do not partition `range(n_atoms_total)` —
    checked without building a range of the claimed size, so a file
    claiming 10¹² atoms is refused rather than answered with a
    `MemoryError`;
  - a mode whose eigenvector does not carry one row per free atom;
- **a key missing**:
  - a key every writer states from the run's first write (a route, a phase,
    a block, the atom index map, the modes' thermal block, a mode's
    frequency, display form, strengths, probe or dipole change, § 6.2,
    § 6.3), each read by its name and never as a default, its refusal
    naming its file, its block and, for a mode's, the mode —
    *P/spectrum/CO2/01_freq/run-0/CO2.spectra.json: mode 3: no
    'frequency_cm1'* — each mode's row checked before its values are; all
    but the keys a writer states only where they are known
    (`result_keys.STATED_WHERE_KNOWN`: the held atoms, as the structure's
    label or their own list, and the equilibrium's masses and
    polarizability);
  - an equilibrium energy subgroup (`scf_energy_eh`, `mo_energies_eh`,
    `homo_idx`) with `null` in some slots and numbers in others;
  - an `equilibrium.polarizability_ang3` that is not a 3×3 tensor of finite
    numbers, nor a mode's `polarizability_derivative_ang2_per_amu12`.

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
every machine — and the compute node writes a stiff mode's mean quanta in
the cold, which the server then reads.

A derived value's refusal names its place: the mode and the temperature
(`modes_thermal.thermal_spread_amu12_ang of mode 18 at 298.15 K is …, its
derivation …`), or the first element that differs (`mode 1:
motion_share[2] is …, its derivation …`). `/api/spectra/load` turns each
refusal into a typed error (missing → 404, malformed or a field that does
not read → 400) so the viewer reacts without parsing a message; a result of
another version is read by key, its rows applied and its version said, one
written before version 9 refused with its way on
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b).

**In the code** — `spectra/results.py`, the result's one module:
`equilibrium_block`, `finite_or_none`, `SpectraResults`, `ModeData`,
`ModeElectronicStructure`, and

- the relaxation's block both routes write (`relaxation_block`), the one
  rule its forces are judged by (`judged_force` → `JudgedForce`, R5, § 4.3,
  § 5.5), the warning a geometry above its criterion carries
  (`not_stationary_words`, `NOT_STATIONARY_CONSEQUENCE`) and the one decider
  of what the Hessian covered (`hessian_scope_of`) — the SIESTA run's
  result writer and the PySCF script, from `mb_pyscf.pyz`, ask them; the
  one sentence a vibration holding every atom is refused in
  (`every_atom_held_words`, § 3.3), prep's check's and the SIESTA writer's
  own guard's;
- the modes' one assembly both routes call, `result_modes` → `ResultModes`
  — the one harmonic path and the steps after it: each mode's record, the
  removed motions, the force constants, every row in the user order, and the
  degenerate sets the structure's symmetry makes (§ 4.5);
- the schema, the version it writes (`SCHEMA_VERSION`) and what its reader
  declares of every version from the version floor, read by key (`FAMILY`,
  § 6.1);
- the reader's gates (above), and its check run with the force constants
  (`hessian_eh_per_bohr2`) and the axes the engine computed on
  (`computed_on`, `cell.engine_axis_kinds`, the host's);
- the activity classes at serialisation;
- `atoms_weighted()`, each atom's element and mass as the modes weight it
  (the species label's name, `Structure.chemical_symbols`, no lookup; the
  mass the result states) — the one reading the load door's shares, the
  derived values' masses, the free atoms' infrared, a displacement sweep's
  mode matching and `vibration()` ask;
- the modes' temperatures the file states (`mode_temperatures_k`);
- `vibration()`, its modes as `vibration.Mode`s;
- each phase's standing, from what the result holds and its run's state —
  held, underway, still to come or not held — the one door every reader of
  the phase underway asks (`phases_of` → `Phases`, each `PhaseStanding`; the
  order, `PHASE_STEPS`; § 4.9);
- the modes an optical citation computed (`modes_computed`), those its run
  left out (`modes_left_out`, the modes the Methods sentence names left out)
  and whether it ran none, no mode on (`none_on`), each from the side states
  of the run's calls it is handed
  ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3,
  § 3.2).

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
what each key is and where its number comes from. Computing with a result in
Python, worked through, is the guide:
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
§ 2 (the modes, atom by atom) and § 6 (the optical calls).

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
`vibration(path)` the vibration a script computes with ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6);
`read_spectra_data("<label>.spectra.nc")` the same result as data with its
atom index map; `atom_index_map(path)` the map of either file — the
reader's answer, which adds what the run's deck states to what the file
states of itself (`SpectraResults.atom_index_map_stated`). molbuilder's own
read, `molbuilder.sidecars.spectra.parse_spectra_json(path)`, returns the
typed `SpectraResults`, through the gates of § 6.7.

**A SIESTA run's optical calls and its Raman** ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8 and [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2): the
optical calls' data file `<label>.optical.nc` beside the result — every
frame's $\varepsilon_2$ on the light's energies, its mode, side, $\delta Q$
and geometry — and an exported view `<label>.raman.nc` ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2), each
a NetCDF-4 file any reader opens, with molbuilder or without (the files
together — the two an export alone writes, `.raman.nc` and `.steps.nc`, and
which file cites which by its sha256:
[`model/datafiles.md`](?doc=model/datafiles.md) § 9.0.7):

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
| `<label>.spectra.json` | the run's root on SIESTA ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 2); the run on PySCF | **the result**: every mode's frequency and both eigenvector forms, the strengths the engine computes (`null` where not computed), the removed motions, the thermochemistry, the stationarity verdict, the steps of every finite difference (§ 6.2–6.4); read it as § 6.8 says | the PySCF script; on SIESTA the run's result writer ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8) |
| `<label>.spectra.nc` | beside the `.spectra.json`, written with it at every write | **the same result as structured data** (§ 6.10, part 5): NetCDF-4 groups `/structure`, `/equilibrium`, `/modes` (`/modes/thermal`, `/modes/electronic_structure`, `/modes/degenerate_sets`), `/thermo` (`/thermo/grid`), `/partial_charges` where the result states them, every variable stating its units, long name, definition and kind, the scalar blocks' numbers as variables of no dimension and their texts, counts and flags as attributes, the structure whole as JSON text beside its arrays, the JSON's sha256 | with the `.spectra.json`, through the result's one writer (`sidecars.spectra.write_spectra_payload`) |
| `<label>.optical.nc` | the run's root, a SIESTA run whose optical calls were planned | **the optical calls as data** ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8; what it holds, [`model/datafiles.md`](?doc=model/datafiles.md) § 9.3); the result cites it by name and sha256 | the run's result writer, each call added as it ends ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8; `spectra.optical_data.write_optical_data`) |
| `<label>.fc-sweep.json` | the calculation root | a SIESTA displacement sweep's comparison: each stage and what it varied (with units), every mode's frequency per stage matched by shape, how far the force constants moved, the paths of every stage's own files, and the stages without a result with their state (§ 5.9) | `jobset summarize task` |
| `<label>.raman-stages.json` | the calculation root | the Raman across the *Refine Raman* stages at one laser, as it stood when written: each stage's run and width, each mode's merged row, the cut, the stages pending or failed ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3.1, item 7) | `jobset summarize task --excitation-nm`, the Results tab's *Write the table*, `postprocess.write_raman_stages` |
| `<label>.FC` · `<label>.FCC` | the `fc` call's folder, `run-<n>/fc/` | **the raw force constants**: one header (atoms, the displacement in Å), then one row of three numbers in eV/Å² per displaced atom, direction, side and atom (§ 5.4); `.FCC` the same with the held atoms' rows zeroed. Of a call continued over runs, each run's holds the atoms its SIESTA moved, the call read whole by its one reader ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6) | SIESTA |
| `<label>_<NN>_<stage>.out` | each SIESTA call's folder — `relax/`, `fc/`, `optical/f<NNN>/` under `run-<n>/` | the engine's own account — every displacement's SCF and forces; FC step 0, in the `fc` call's, is the reference geometry and its forces (§ 5.5) | SIESTA's stdout |
| `<label>_<NN>_<stage>.pyscf.log` · `<label>_<NN>_<stage>.log` · `<label>_<NN>_<stage>_geom_optim.xyz` | the PySCF run | the engine's own account; PySCF's own log; geomeTRIC's trajectory | PySCF |
| `<label>_<NN>_<stage>.fdf` | the stage's call folders, copied into each call's folder and into the run's `optical/`, from which each optical call's is copied ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 2) | the deck, and in its record the engine-offset and `vibration` blocks and the atom-metadata block's order record — the order the deck is written in and the way back to the user order — which the run's result writer reads (§ 5.2, § 5.3; [`model/atom-index.md`](?doc=model/atom-index.md) § 4.2, I5) | `prep`; a continued force-constant call's `FC.First`, launch ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6) |
| `<label>_<NN>_<stage>.runwrap.log` | each SIESTA call's folder; the run on PySCF | the session log: the run script's lines, the monitor's start, and the steps' and the plugins' own lines (§ 5.5) | the run script |
| `<label>_<NN>_<stage>.points.json` · `notified.json` · `<label>_<NN>_<stage>.monitor.log` | a SIESTA run's root, `run-<n>/` | the run's index (every call, what it is and how it ended, and when the run's end ran), its notifications, its monitor log ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 2 and § 7a) | launch, and the calls' report steps |

On the carried CO₂ (§ 0) the label is `CO2` and the stage `01_freq`: its
result is `CO2/01_freq/run-0/CO2.spectra.json` beside `CO2.spectra.nc` and
`CO2.optical.nc` and the run's index `CO2_01_freq.points.json`, its force-constant deck
`CO2/01_freq/run-0/fc/CO2_01_freq.fdf` and its relaxation's,
`CO2/01_freq/run-0/relax/CO2_01_freq.fdf`, each with its `calcdir.json` and
`coordinates.fdf`, and what its state is read from
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6.1). A
run you make holds its calls' output too — `fc/CO2_01_freq.out` — which the
carried copy leaves out.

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
| the labels | as the run was given them: the two reserved held labels, `frozen_atoms` and `frozen_for_spectrum`, whose union is **the atoms this calculation held**, the partial Hessian's fixed set ([`science/normal-modes.md`](?doc=science/normal-modes.md) § 3) — the transport partition, every other label |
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
run's index ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3).

**How each writer builds it — from what its deck already carries, once:**

- **PySCF**: the script holds the run's structure — its labels, box and
  notes — as written by `prep` ([`engines/pyscf.md`](?doc=engines/pyscf.md)
  § 3); the structure is the Hessian's elements and coordinates with those
  applied whole by the structure envelope's own function
  (`molstruct.apply_to_structure`).
- **SIESTA**: the deck already states the labels, channels and customized
  rows (its atom-metadata block) and the box (its engine-offset block), in
  the deck's held-first order; the run's result writer builds the structure
  from them and the reference geometry, puts it back in the user order
  through the recorded order (§ 5.2), and takes from the `vibration` block
  **only what no block carries** — the title, the identity columns and the
  notes. Nothing is stated twice in the deck. **Checked**: the atoms
  outside `FC.First … FC.Last`, mapped back, are the structure's two held
  labels' union — a deck whose two statements of the held set disagree is
  refused by the run's result writer
  ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8).

What each bundle carries for this is its member list, gathered by one rule
and never listed by hand
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3, *What ships beside a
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
they take the JSON ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6), `v.result_sha256` the JSON's either way —
and the `.nc` gives its atom index map ([`model/atom-index.md`](?doc=model/atom-index.md) § 5.4), as a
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
every version from the version floor, molbuilder 2.72.3, key by key, and refuses one
below it with its way on, *run the vibration again*
([`model/datafiles.md`](?doc=model/datafiles.md) § 9.0.8).

**The atoms are listed by user index, and the file says so**
*([`model/atom-index.md`](?doc=model/atom-index.md) § 5)*: `/structure`
carries the atom index map — each atom's user index and engine index, the
engine index being its place in the decks' order (held atoms first on
SIESTA; the user order on PySCF, which sorts nothing). On SIESTA
the run's result writer ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8) makes it from the deck's order record and hands it to the one writer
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

Both files are written together, beside each other at the run's root —
on PySCF by its script, on SIESTA by the run's result writer, whose moments
are [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8's. What a run may receive
after it ends is [`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.5's list;
nothing on this machine adds the NetCDF on its own. The writer needs `netCDF4`
in every job environment that writes a result, and each lists it in its
recipe — `molbuilder-pySCF`, `molbuilder-siesta` and `molbuilder-siesta-gpu`
(`envs/recipes.py`) — and checks it when it is installed or checked: the
PySCF environment's self-test imports numpy, pyscf, geomeTRIC and netCDF4,
the SIESTA environments' import numpy and netCDF4 before
`siesta --version`. **A job is stopped early, never after the expensive
part**: the PySCF script writes its first result before any heavy work
(§ 4.9), and the SIESTA job's `loads` check (§ 5.5) imports the run's result writer with
numpy and `netCDF4` before the force-constant run starts. The bundles carry
`netCDF4` beside numpy by their rule
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3, *What ships beside a job*; § 7's I23).

**Registered** where every file molbuilder writes is: `runfiles.WRITTEN`'s
`.spectra.nc` row, § 6.9's table and [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1.

### 6.11 The vibration record — every per-mode quantity in the file, from one module

Every number a harmonic mode carries — stored in the result, or computed
when a person asks — comes from one module, `vibration`, and a script
reaches it all through one call, `postprocess.vibration`. What the file
holds and what is a view, the module, the per-mode record, the probe at the
nodes of each mode's thermal state, the data files and the reader, the
script's calls — the modes at other masses, a degenerate set turned, two
calculations' modes aligned — how each is validated, and the rules for the
record are [`engines/vibration-record.md`](?doc=engines/vibration-record.md).

---

## 7. The invariants — what the code must keep true

These are the statements a code review checks the implementation against.
Each says what must hold, where in the code it holds, and what pins it —
the test, or the review, that would see it broken. The numbers I1–I25 are
this chapter's own, cited by the code and the tests (the structure model's
sort rules, [`model/atom-index.md`](?doc=model/atom-index.md) § 4, are cited in words here, never by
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
    run's result writer calls; the count said before a run is `normal_modes.mode_count`,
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
    (the SIESTA run's result writer) call; the reader's check (`spectra/derived.py`);
    `Vibration.with_masses`.
  - *Pinned by*: the mode count checked against PySCF's own analysis on
    free molecules; the held-water and H₂ end-to-end runs; the real runs'
    results read back (the round trip), and their isotopologues against
    the closed forms ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 7); the one assembly as each route calls
    it, and the PySCF script's own lines after its call
    (`tests/spectra/test_normal_modes.py`, `tests/test_vibration_e2e.py` —
    § 10 says what each states).
- **I3 — One mass convention, stated once.** Isotope-averaged masses,
  decided at prep by `chemistry.atomic_mass` and written into the deck:
  - the PySCF script's `MASSES_AMU`, which the script checks against the
    masses PySCF's own routines use, refusing to run on a difference;
  - the SIESTA deck's `vibration` block, which the run's result writer reads.

  The modes are weighted by them and the result states them
  (`equilibrium.masses_amu`); $\sum m\lvert L\rvert^2 = 1$ in amu; one
  wavenumber constant, derived from its parts. One table serves both
  engines, so their masses cannot come from two. Other masses are a view a
  person asks for after the run (`with_masses`, [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6), stated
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
  - *Pinned by*: `tests/test_vibration_render_gate.py`; the run script's
    constraint banner, which reads the deck's one spelling.
- **I7 — The reorder is recorded once and undone once.** The sorted copy's
  own `atom_order`, made by `sort_by` and stated by its deck, is crossed
  back only by `Structure.restored()` and the record's own methods
  (`Permutation.map_rows_to_user_order`). The user's order never reaches
  the engine; the sorted order never reaches a person
  ([`model/atom-index.md`](?doc=model/atom-index.md) § 4.2, I1, I3).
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
  run's `.FC` where it lies (§ 5.3; [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6); the optical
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
  mechanics ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 3); a probed mode's nodes, weights, average, shift
  and marks ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4); and the modes themselves, against the force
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
- **I22 — The run writes its own result, on both engines.** A vibration's
  `launch` ends with `<label>.spectra.json` in the run. The PySCF
  script writes it. On SIESTA the run's result writer writes it as the run
  stands, at the run's root — its moments, and that a failed write fails nothing, are
  [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8's. Nothing else derives a run's result:
  launch and `jobset consolidate` run the same writer ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.3, § 6.0):
  `summarize` only reads results that exist — a displacement
  sweep's stages compared (§ 5.9), the Raman across the *Refine Raman*
  stages at a laser ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3.1, item 7).
  - *Holds in*: the run's result writer
    ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8), the pair's monitor
    plugin ([`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) § 3).
  - *Pinned by*: `tests/test_siesta_vibration_e2e.py` — the launch alone
    leaves the spectrum.
- **I23 — What travels is one declared set, and it imports only what the
  job's environment carries.**
  - The bundle's modules — the SIESTA steps' and the run's result writer's — are its row's members in `runwrap.BUNDLES`
    (`runwrap.members`): its starting module and what each member says it
    imports beside the job (`TRAVELS_WITH`), gathered by one closure. Each
    is its own file, imported two ways.
  - At load, and in every function the bundle's steps call, they import only the
    standard library, numpy and netCDF4 — the SIESTA job environments' own
    packages (`envs/recipes.py`) — and each other. netCDF4 writes the
    result's data file (§ 6.10, parts 5 and 6) and is imported at load, so a job whose
    environment lacks it stops at the `loads` check, before the engine
    runs.
  - A member's code that the steps never reach may import what the host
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
    `test_the_shipped_vibration_steps_load_their_readers_from_the_bundle_alone`,
    which imports the readers from the bundle alone and calls the result's
    charges check — a function's import of a package that does not travel
    is seen only when the function is called.
- **I24 — The force constants are taken at the relaxed geometry.** The
  run's plan step writes the `relax` call's last geometry as the
  force-constant call's `coordinates.fdf`, in that call's cell
  ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3); a sweep's later stage takes the first stage's `relax` call
  over, each file named for its stage ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6).
  - *Holds in*: `spectra/siesta_vibration.plan_call`;
    `jobset/submit._points_walk`.
  - *Pinned by*: `tests/test_siesta_vibration_e2e.py`.
- **I25 — A sweep's summary loses nothing and copies nothing.** Every
  stage's files stay in its run, and the record names them. The summary
  adds only the comparison — modes matched by shape, the frequency changes,
  the force-constant changes read from the raw `.FC` through the
  force-constant call's one reader ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6) — and flags only
  against a tolerance the person gave (§ 5.9).
  - *Holds in*: `spectra/displacement_sweep.py`.
  - *Pinned by*: `tests/test_siesta_vibration_e2e.py` (the sweep's record).

---

## 8. The pieces, and how the data flows

### 8.1 The file map

| file | role |
|---|---|
| `molbuilder/spectra/normal_modes.py` | the one harmonic path, each mode's sign, the modes of one frequency by the structure's symmetry, two calculations' modes aligned, the thermochemistry's sums and grid, the modes' temperatures — its parts: § 4.5, *In the code*. Travels in both bundles, `mb_pyscf.pyz` and `mb_vibration.pyz` |
| `molbuilder/spectra/pyscf_vibration.py` | `equilibrium_structure`, `homo_index`, `dipole_derivatives`, `mo_window`, `orbital_match`, `as_numpy` — the PySCF route's rules, which the vibration script calls inside its run, imported from `mb_pyscf.pyz` |
| `molbuilder/spectra/results.py` | the result's one module — `SpectraResults` and its modes, the blocks both routes write, the modes' one assembly, the schema and the reader — its parts: § 6.7, *In the code* |
| `molbuilder/oscillator.py`, `molbuilder/oscillator_state.py`, `molbuilder/distribution.py`, `molbuilder/sampling.py` | the generic tools ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1): one oscillator's mechanics and levels, a state built in steps, one coordinate's distribution, random streams and the statistics of arrays — all four in both bundles, beside `vibration.py` |
| `molbuilder/vibration.py` | the vibration record — every per-mode quantity of a harmonic mode, its views and who asks for each: [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 2. Travels in both bundles, `mb_pyscf.pyz` and `mb_vibration.pyz` |
| `molbuilder/spectra/result_keys.py` | the result's keys, each block's, and what a writer states of each (`WRITTEN_KEYS`) — the reader's refusal and the data file's load check (§ 6.10, part 5) — and those a writer states only where known (`STATED_WHERE_KNOWN`, § 6.7); the force constants' key (`FORCE_CONSTANTS_KEY`); the way on a refused result names (`REFUSED_WAY`, the vibration's one wording of it: the reader's, the data file's and the optical calls' file's) |
| `molbuilder/spectra/activity.py` | the active/inactive decision per channel (§ 6.6): `channel_cut`, the verdict's one door and what it did at the share asked — `ChannelCut`, its `share`, `holds_a_band`, `band` and the cut as a view states it (`stated`) — `channel_cuts`, each channel at its own floor, the classes' (`classify_modes`); a mode's two marks and the class they make, the one combining rule (`marks_and_class`, over `classify_mode`) — the stored classes' and the load door's for the marks a page shows; the share's default and its one reader (`DEFAULT_ACTIVITY_SHARE`, `read_share`); the widest gap's names (`FOUND_WORDS`); the cut in words (`cut_words`), a strength's (`value_words`) and a share's (`share_words`); travels in both bundles |
| `molbuilder/spectra/derived.py` | the derived values a result states, stated once for both writers and the reader's check, each composed by `vibration` — its parts: § 6.6, *In the code*. Travels in both bundles |
| `molbuilder/vibration_frames.py` · `molbuilder/chemistry.py` | the motion toolkit's host module — a run's folder read as a `Vibration` (`vibration_of_run`, `vibration_of`), which form a path is (`result_file_of`), the frame-set writer and reader, a mode's outermost move by its number (`outermost_move_of`), the page's readout ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1); the sentences the two vibration pairs' `no_result` parts ask (SIESTA's `no_result_words`, PySCF's; § 1 there, *Where they live*); the bond rule — `bonds_of`, covalent radii × `BOND_RADII_FACTOR` (1.2), `covalent_radius` — and the masses every deck states, `atomic_mass` ([`model/chemistry.md`](?doc=model/chemistry.md) § 4) |
| `molbuilder/spectra/selection.py` | the mode selectors and the window (§ 4.8); the weights of a SIESTA vibration's optical calls and their order — `read_order`, a mode's weight `mode_weight` (its line, else *Raman for*'s, `raman_for_picks`), and the pick's order `optical_queue` ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3) — and a motion's mode selection's window (`vibration.ModeSelection`); the modes an explicit list names of a run's count, and those it names that are none (`listed_modes`) — the one answer the run's selector, the PySCF script's word on the numbers it drops, prep's count and the Methods paragraph ask; a window in words, `frequency_range_words`, the one wording a selection's window step, the Methods paragraph and the PySCF deck say a window in; travels as `mode_selection` |
| `molbuilder/spectra/methods.py` | `render_methods_md`, `with_ir_route` and its sentence `ir_route_sentence` (§ 4.10), its keys read by `references.cited_keys`; `siesta_methods_text`, the force-constant route's paragraph (§ 5.5), and its Raman sentence, `siesta_raman_sentence`, `with_siesta_raman_route`; the views' sentences at load, `with_infrared_view` and `with_raman_view` (§ 5.10 ②, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2); travels in `mb_vibration.pyz` |
| `molbuilder/spectra/infrared.py` | the free atoms' infrared from the run's charges, or a PySCF result's from its dipole change, each mode marked at the share asked and the cut stated — `infrared_view_of`, the one door, over `infrared_view` and `dipole_view`; `read_ask` (§ 5.10 ②); a light's direction in words, the one way every view names it (`direction_words`), and the view's `partition_words` on the wire, the partition as every page names it, SIESTA's table's words (`siesta_grammar.CHARGE_PARTITIONS`) |
| `molbuilder/spectra/datafile.py` · `molbuilder/ncdata.py` · `molbuilder/stepsdata.py` | the result's data file, `<label>.spectra.nc` — its variable table, its schema and its reader's declaration (`FAMILY`), every version from the version floor read by key (§ 6.10, part 5); the data-file framework every file is written and read through (`ncdata.Var`, `write_group`, `exported`, `as_tables`, [`model/datafiles.md`](?doc=model/datafiles.md)); the runs' steps an export composes, `<label>.steps.nc` (`stepsdata`, [`model/datafiles.md`](?doc=model/datafiles.md) § 9.5) |
| `molbuilder/spectra/optical_data.py` | the optical calls' data file, `<label>.optical.nc` — its variable table, writer and reader, `read_optical_data` ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8), each frame's HOMO–LUMO gap among them ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 6); the Raman step's variable and attribute, the Raman view's file's too (`RAMAN_STEP_VARS`, `step_attrs`, `step_of`) |
| `molbuilder/spectra/raman.py` | the Raman at a laser — `raman_view` (its spectra cut lower with `cut_ev`), `raman_view_of`, `read_ask`; the run's width and cutoff (`run_broaden_ev`, `run_cutoff_ev`), a column's verdicts judged by the one relative rule (`judged_raman`, `RamanJudged` -- a view's own and the table's merged column) and the three cuts lower (`cut_estimate`, `CUT_SHARES`, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 5), their energies in words by `units.energy_words`; `<label>.raman.nc`'s variable table and `read_raman_data` ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2) |
| `molbuilder/spectra/raman_stages.py` | a calculation's Raman across its *Refine Raman* stages — `raman_stages`, `refining` and `why_no_refinement`, and for a result on disk `raman_stages_of`, the load door's and *Write the table*'s ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 5); the table as a file — `raman_stages_path`, its record `raman_stages_record`, the one writer `write_raman_stages`, its printed form `raman_stages_text` ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3.1, item 7); the one merge rule, `merges_of`; each stage's weights, states and places for the page, `weights_of` ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3.2): a composition of the one-result view, the sweep's stage reader and the run's index, no reader of its own |
| `molbuilder/spectra/export.py` · `molbuilder/calculation_export.py` | a vibration calculation's export — `export`, `result_path`, `name_of` ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2); the one composition of an export — `asked_export` → `AskedExport` — which the command, `postprocess.export` and the Results tab's route all take; the one road to an export on disk, which the command and `postprocess.export` share — `export_into` → `WrittenExport`; the Results tab sends the composition as one attachment, writing nothing on disk |
| `molbuilder/siesta/vibration_phases.py` · `molbuilder/spectra/vibration_points.py` · `molbuilder/runpoints.py` | the phases of a SIESTA vibration run — `PHASES`, `Call`, the optical calls' one layout (`optical_calls`), what is to come (`queue_of`, `raman_for`, `LEFT_OUT_WHY`, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3), a stage's weights read and written (`stage_weights`, `write_stage_weights`), each mode's state and place (`mode_queue`, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3.2) and its states' one order (`MODE_STATE_ORDER`, which the Raman view asks too), each optical call's state as the run's calls answer it (`side_states`, what the Raman view says a side with no result by, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2), a call's index entry (`point_entry`), an optical call's side in words (`SIDE_WORDS`, the one spelling `Call.words` and the Raman view's side not done say it by), the count's words (`count_words`) and the run's size in words (`run_size_words`) ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3, § 7 and § 9); the run of points' declaration (`POINTS`, a `jobset.points.PointsOf`, the kind table's `[vibration.on.siesta.points]`); the run's index, its stamps and its rules (`runpoints`, [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)) — what prep, launch's walk, `status`, the Results ladder and the run door read |
| `molbuilder/postprocess.py` | a script's one import ([`model/parse.md`](?doc=model/parse.md) § 3): the vibration — `vibration`; its views — `infrared_view`, `raman_view`, `activity_classes`, `degenerate_set_totals`; a mode's rows — `is_imaginary`, `largest_move`, `projected_on_mode`; across *Refine Raman* stages — `raman_stages`, `write_raman_stages`, `read_raman_order`, `raman_queue`, `next_optical_call`; the Raman step — `RAMAN_STEPS`, `raman_step_q`, `raman_step_words`; its files — `read_spectra_data`, `read_optical_data`, `read_raman_data`, `read_steps_data`, `atom_index_map`, and `export`; the motion toolkit's — `write_frame_set`, `read_frame_set`, `outermost_move`, `frame_rows`, `weights_for_set`, `reaveraged`; and the generic tools `Oscillator`, `states`, `dist`, `oscillator`, `sampling` ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1) — each handing its question to the module that owns it |
| `molbuilder/spectra/vibrational_analysis.py` | the analysis, engine-neutral: `vibrational_analysis` — a free-atom block, masses, geometry, held set, frame and the structure whole → `SpectraResults`, its modes from `results.result_modes`, its forces judged by `results.judged_force` (§ 4.5, § 5.5); the one remedy for a geometry off its stationary point, `nonstationary_remedy`, which prep and the PySCF deck write too (§ 5.5) |
| `molbuilder/spectra/siesta_vibration.py` | the SIESTA run's Python: `plan`, `record` and `pick`, the vibration's own steps — `plan` and `record` run by each call's report steps around its engine, `pick` by the pick script before each optical call; the run's result writer, its monitor plugin ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8); `read_force_constant_run`, and a force-constant call's runs, `call_parts` ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6); `main`, which the entry of `mb_vibration.pyz` runs, and `VERBS`, the steps it runs, which a kind's record may name (§ 5.5, [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3, [`execution/job-system.md`](?doc=execution/job-system.md) § 5.3) |
| `molbuilder/parse/engines/siesta_epsimg_reader.py` · `parse/engines/siesta_epsimg.py` | an optical call's `.EPSIMG`: its one reader, travelling, and its registered parser ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 7) |
| `molbuilder/parse/engines/siesta_eig_reader.py` · `parse/engines/siesta_eig.py` | an SCF's `.EIG`: its one reader (`read_eig`, `Eig.homo_lumo_gap_ev`), travelling, and its registered parser ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 6) |
| `molbuilder/parse/engines/siesta_frames.py` | a SIESTA reading made the parser's Frames — `trajectory_of`, `structure_of`, travelling: the `relax` call's record is of its trajectory, and the record step's geometry rows its structures ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3) |
| `molbuilder/jobset/submit.py` · `jobset/materialize.py` · `monitor.py` | the one walk of a run of points (`_points_walk`, `_walk_script`, its loop step following a container's next-point, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3); the run and its calls opened, a warm launch's take-over (`open_sweep_run`, `HandOver`); each call's member monitor, its report steps (`_point_main`) and the run's `notify` ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3, § 6 and § 7a) |
| `molbuilder/spectra/displacement_sweep.py` | a SIESTA displacement sweep's summary: `match_modes` (by shape), each mode's row `mode_rows` (a set's members rank for rank), `collect_sweep`, `sweep_path`, `write_sweep`, `sweep_table_text` — `<label>.fc-sweep.json` (§ 5.9); which stages take part is `sweep_stages`, each stage's newest result `stage_results` |
| `molbuilder/parse/sidecars/raman_stages.py` | the table file's one reader, the registry's parser of `<label>.raman-stages.json`, claiming the file by its role (`runfiles.ROLE_RAMAN_STAGES`), reading it by key (`FAMILY`) and refusing a record of another schema in its words (`RamanStagesRecordFileParser`, `RamanStagesRecordError`); the record's schema, which the writer writes (`RAMAN_STAGES_SCHEMA`) — `postprocess.parse(path)` reads it ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3.1, item 7) |
| `molbuilder/parse/sidecars/fc_sweep.py` | the sweep record's one reader, the registry's parser of `<label>.fc-sweep.json`, claiming the file by its role (`runfiles.ROLE_FC_SWEEP`), reading every version by key (`FAMILY`) and refusing a record of another schema in its words, its way on `jobset summarize task` writing it again (`FcSweepRecordFileParser`, `FcSweepRecordError`); the record's schema, which the summary writes (`SWEEP_SCHEMA`); `/api/spectra/sweep` reads the record through it for the Results tab's sweep page (§ 5.9) |
| `molbuilder/spectra/ladder_line.py` | the vibration pairs' ladder parts, the kind table's `result_line` and `no_result` on SIESTA and on PySCF — a stage's one line from its result, and the sentence of a run that holds none, its words asked of `vibration_frames` ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1, *Where they live*; [`web/results.md`](?doc=web/results.md) § 2.4) |
| `molbuilder/spectra/vibration_sum.py` | the summary `jobset summarize task` adds up for a vibration, the kind table's `sum` part (`SUM`): a SIESTA displacement sweep, from `displacement_sweep`'s reader and writer (§ 5.9), and the Raman across the *Refine Raman* stages at the laser asked, through `raman_stages`'s composer and writer ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3.1, item 7); its options, each with the rule it applies by (`jobset.summarize.SumOption`) |
| `molbuilder/parse/fdf.py` | the reader of decks: `read_deck` inlines `%block Label < Filename` as libfdf reads it, for every reader of a deck's file ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 4) |
| `molbuilder/parse/engines/siesta_fc.py` | `read_fc`, `hessian_from_fc` — the `.FC` reader (§ 5.4) |
| `molbuilder/sidecars/spectra.py` | `write_spectra_payload` (the one writer of the file: a payload built phase by phase, as the PySCF script does) and `dump_spectra_json` (a results object, through it), `parse_spectra_json`, `read_vibration_result` (a result from either of its files) |
| `molbuilder/pyscf/vibration_deck.py` | the PySCF deck composer, the `VibrationConfigView`, the relaxation / gradient / thermo / IR-only blocks |
| `molbuilder/pyscf/vibration_emitters.py` | the emitted blocks: constants, the molecule, the equilibrium SCF, the Hessian, the displaced-point sweep, the IR projection, the electronic-structure loop, the Methods fragment |
| `molbuilder/pyscf/scf_setup.py` | the generated SCF and DFT dressers (I9) |
| `molbuilder/siesta/vibration_deck.py` · `siesta/input.py::spec_for` · `siesta/layout.py::FC_SECTION` · `siesta/warm-files.toml` | the SIESTA deck (§ 5.3) |
| `molbuilder/config/pyscf.py` · `config/siesta.py` · `data/catalogue.template.toml` | the fields and the catalogue rows of § 3 |
| `molbuilder/transport/sort.py` · `molbuilder/atom_permutation.py` | `sort_by`, `SORT_KEYS`, `apply_order` — `sort_by` sets the copy's `atom_order` and refuses a remapped input; the record itself — `Permutation`, the type of the structure's `atom_order`, read from a dict by its one reader (`Permutation.from_dict`), `map_to_user_index` and `map_to_engine_index` — and the free atoms, the held-first order's tail, which the path, both routes' results, the PySCF script's mask of the held atoms and the SIESTA deck's force-constant range ask too (`free_atoms`, § 4.5) — in `atom_permutation`, which travels with the SIESTA steps' bundle and the PySCF script (§ 5.2; [`model/atom-index.md`](?doc=model/atom-index.md) § 3) |
| `molbuilder/deck_record.py` | the molbuilder blocks' grammar and their one JSON reader, with `extract_engine_offset`, `extract_vibration_record`, and `extract_atom_metadata`, the atom-metadata block, whose order record the structure module reads (`structure.order_record_in`) ([`model/atom-index.md`](?doc=model/atom-index.md) § 4.2, I5) — below `script_emit`, which writes the blocks, so the run's result writer can read the three beside the job (§ 5.3) |
| `molbuilder/validation/spectra.py` · `validation/__init__.py` | the two kinds' checks and the dispatch (§ 3.3): the count before the run on the axes the engine computes on (`modes_of`, through `results.computed_on`), held indices outside the structure and every atom held refused by one check each, both engines', the refusal said alone — every atom held in the vibration's one sentence of it (`results.every_atom_held_words`); the probe's listed modes the run does not have, named (§ 4.8) |
| `molbuilder/spectra/siesta_rung.py` | a SIESTA vibration's stage, the kind's `rung` part prep asks (`siesta_vibration_rung_of`): the held-first copy (`transport/sort.sort_by`), its run of points in phases, and the force-constant deck's `vibration` block (§ 5.2, § 5.3, [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)) |
| `molbuilder/jobset/prep.py` · `jobset/_cli.py` · `jobset/materialize.py` | prep's conductor, which asks the kind's stage for the structure the decks describe (`spectra/siesta_rung.py`, above), the phases' decks and the bundle of steps onto the stage's job (`Job.finish`); `describe`'s kind gate; the bundle brought into each attempt |
| `molbuilder/runwrap.py` | the run script (the code's older name for it, *wrapper*, survives in `runwrap`) — its banner names the held atoms from the deck's one spelling, and it runs each call's two report steps, which run its plan and record steps (`PointOfRun`, `_point_block`); `BUNDLES`, one row per bundle — `VIBRATION_BUNDLE`'s, what travels for the SIESTA steps and the verbs its entry answers (§ 5.5), `PYSCF_BUNDLE`'s, what the PySCF script imports ([`engines/pyscf.md`](?doc=engines/pyscf.md) § 3) — and its doors `bundle`, `members`, `build` and `verbs`; `bundles_for`, the one list of what travels beside a deck |
| `molbuilder/web/blueprints/spectra.py` · `build.py` · `results.py` | the tab page, `/api/spectra/load` and `_loaded`; *Write the table*'s `/api/spectra/raman-stages` ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3.1, item 7); the schema, live preflight and *Send to Task setup* doors; the one export route, `/api/export` ([`model/datafiles.md`](?doc=model/datafiles.md) § 5a) |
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
    FIN["the run's result writer, its monitor plugin,<br/>at each call's end and the run's"]
    W["the result's one writer, write_spectra_payload:<br/>.spectra.json and .spectra.nc;<br/>optical_data: .optical.nc —<br/>on SIESTA through the run's result writer,<br/>when it writes: vibration-siesta-run § 8"]
  end
  subgraph READ["reading — on the host"]
    RD["read_vibration_result → SpectraResults:<br/>every version from the version floor, by key,<br/>every derived value checked"]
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

*(The sort writes no file: the copy carries its order record, each deck states it, and the run's result writer reads it from its deck — [`model/atom-index.md`](?doc=model/atom-index.md) § 3.)*

### 8.3 The doors

| door | does |
|---|---|
| `GET /api/build/schema/common?calculation=vibration&surface=state` · `GET /api/build/schema/common?calculation=vibration` · `GET /api/build/schema/<engine>?calculation=vibration&surface=own` | the form schema from the catalogue narrowed to the kind: the charge and spin both engines share, their other shared settings, and each engine's own |
| `POST /api/build/preflight` | the live checks (the live preflight): `validate(struct, cfg, calculation="vibration")` |
| `POST /api/structure/analyze` | the charge and spin each form's vibration will carry — the one electronic state, for exactly what the form says, about the structure the viewer holds; the chemistry card shows it and fills nothing in |
| `POST /api/task-setup/handover` | render and write `<label>.template.toml`, `task.1st.json` and the structure pair for the kind into the folder the person chose, every file or none |
| `POST /api/task-setup/save` · `/prep` | write `task.json` and `job-request.json`; run `prep` for the groups picked, each one job, on a named machine — the function the terminal's `prep task` runs |
| `POST /api/spectra/load` | parse an existing `.spectra.json` into display data, with what only the server computes — § 6's opening list; each field on the wire: [`web/web-api.md`](?doc=web/web-api.md) § 5a |
| `POST /api/spectra/frameset` · `frameset from-mode` | a mode's own frame set in any state, written as one pair by the motion toolkit's one writer — the page's *Write frame set…* and the command ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6) |
| `GET /api/spectra/sweep` | a SIESTA displacement sweep's record, `<label>.fc-sweep.json`, read through its parser for the Results tab's sweep page (§ 5.9) |
| `POST /api/spectra/raman-stages` · `postprocess.write_raman_stages` | the Raman across the *Refine Raman* stages written as `<label>.raman-stages.json` — the page's *Write the table* and a script, through the one writer the summary writes it by (`raman_stages.write_raman_stages`; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3.1, item 7) |
| `GET /api/export` · `jobset export` · `postprocess.export` | a vibration calculation's data files, its runs' steps and its Raman view at a laser, one zip or a folder outside the calculation ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2) |
| `molbuilder.postprocess` | a script's one import: the vibration it computes with ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6), the views (§ 5.10 ②, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2; § 6.6), the Raman step ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1), the data files' readers (§ 6.8) |
| `describe` · `jobset prep` · `jobset launch` | the same road from a terminal (§ 2.1); the run ends with the result |
| `jobset consolidate [--stage NAME]` | the stage's newest run's result — no stage named, each stage's — written from the run's own files, at that run's root, by the run's result writer in molbuilder's own process ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.3; § 5.5) |
| `jobset summarize task [--tolerance-cm1 X] [--excitation-nm NM]` | a SIESTA displacement sweep's comparison, `<label>.fc-sweep.json` (§ 5.9); the Raman across the *Refine Raman* stages at the laser named, `<label>.raman-stages.json` ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3.1, item 7) |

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
- PySCF's Raman activities against PySCF's own polarizability at
  $\pm\delta Q$ along each of water's two stretches — 76.906 and
  36.822 Å⁴/amu stored against 76.894 and 36.808 from the pushed geometries,
  0.016 % and 0.038 % apart (2026-11-29; the check and its tolerance, § 4.6,
  *The outside check of the Raman activities*);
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

Each sub-document lists the tests of its own rules: the SIESTA run's,
[`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 12; its Raman's — the Raman step, the strength at a laser, the
weights and the *Refine Raman* stages — [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 6; and the record's,
[`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 7. This list maps the rest.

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

- **`tests/spectra/test_normal_modes.py`**:
  - **the rank rule** — every row of the science chapter's acceptance
    table, the rank rule alone, no engine;
  - **the modes' one assembly** (§ 4.5) on a model block — the assembly as
    the PySCF script calls it (the user order, no record) and the SIESTA
    run's result writer's analysis (`vibrational_analysis`, § 5.5) on a
    held-first copy with its order record stating one record: the free list,
    the modes, the removed motions and the force constants in the user
    order, the writer's thermochemistry counting the motions removed (§ 4.7). The script's own
    lines after its call — the rigid count its thermochemistry states, the
    signed ω its full RRHO takes — are the PySCF end-to-end runs' below
    (`tests/test_vibration_e2e.py`: the held water's `n_rigid_removed`, the
    free water's full-RRHO zero-point energy);
  - **what a result's reader and its doors ask of its rows**: a
    thermochemistry row read by its names, whatever their order, and one
    naming them otherwise refused
    (`::test_a_thermochemistry_row_is_read_by_its_names`, § 4.7, § 6.2); the
    classes at another share asked of a result's mode rows, a `Mode` or a
    row stating no frequency refused naming what holds one
    (`::test_the_classes_at_a_share_take_the_files_mode_rows_and_name_what_else`,
    § 6.6);
  - **each mode in one direction** (§ 4.5): one block states one sign in
    whichever order it was computed, every mode by the rule, on the model
    with no symmetry above; the assembly on a mirrored water in either
    listing of its hydrogens, and the carried methanol at other masses,
    state each by the rule (`::test_each_mode_is_stated_in_one_direction`);
    mirrored components broken by 4·10⁻⁵, as the carried methanol's, and by
    4·10⁻³, as the carried CO₂'s, turn no mode
    (`::test_a_symmetry_broken_in_the_last_digits_turns_no_mode`);
  - **the modes of one frequency** (§ 4.5), on the suite's pyramid of
    springs and the carried runs:
    - the sets the structure's symmetry makes, a row each: the pyramid's
      two pairs read from its threefold axis, exact; one spring stiffer by
      10⁻³ and by 10⁻² — a spring the mesh stiffens splitting a pair by
      10 cm⁻¹, beyond any frequency tolerance that keeps two modes apart,
      still one set; an atom 0.003 Å off; ¹⁵N keeping the axis (through
      `with_masses`); one set of three where a spring is 3 % stiffer, its
      spread said; no set where a deuterium takes the axis (through
      `with_masses`), or where a hydrogen under a label of its own has its
      spring 3 % stiffer — and every set's mean and partners
      (`::test_the_degenerate_sets_are_the_structures_symmetrys`);
    - a pyramid in a hexagonal cell — centred, written across a face, and
      off by 2·10⁻⁴ and 2·10⁻³ Å — its six operations every time
      (`::test_a_structure_in_a_cell_has_its_operations_however_written`);
    - the reader refusing a file whose sets its structure and modes
      contradict, and a set row's unknown key; the carried CO₂'s atom map
      read from its result file through the one version rule, and a copy
      stating other sets refused
      (`::test_a_results_atom_map_and_its_sets_are_read_from_the_file`);
    - the sweep's matching of a pair turned by 0.6 rad, every overlap whole
      (`::test_the_sweep_matches_a_turned_pair_as_one_set`), and its rows of
      a pair split by 2 cm⁻¹ and turned past the half turn, each member
      against the other stage's member of its rank, the set's overlap one
      number (`::test_the_sweep_compares_a_sets_members_rank_for_rank`);
    - the data file's set table holding sets of unequal size, a key it does
      not know refused at the write
      (`::test_the_data_files_sets_table_holds_sets_of_any_size`);
  - **the record's calls on a set** — a set turned, two calculations
    aligned, a set's total, a mode's unscaled frequency — are
    [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 7's, with their test names.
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
  - a Raman run with the count held warned at its prep, once, on the held
    O₂ triplet
    (`test_siesta_vibration_e2e.py::test_a_fixed_spin_raman_is_warned_at_prep`,
    § 5.8; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md)
    § 2, *A held spin count*);
  - every mode of a SIESTA result stated by § 4.5's rule, its held-first
    run put back in the user order; every optical push along its result's
    own mode, its coordinate side × δQ (`_the_optical_record`, on the CO₂
    run and on its relaunch after a stop; § 4.5, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2);
  - `jobset consolidate` on a stopped run without its result, as its own
    job leaves it, rebuilt by the Results tab's *Rebuild*, and as an earlier
    molbuilder's leaves it, by the typed line
    (`::test_consolidate_writes_a_stopped_runs_result_from_its_calls`;
    [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)
    § 12, item 9); a sweep's row naming its run and state once (§ 5.9);
    the sweep's two stages of the CO₂ matched by the one alignment, every
    overlap whole, the bend pair's members compared rank for rank, and
    the force-constant milestone's guard of 2.94.1 re-homed there — the
    later stage's milestone saying the tolerance its relaxation ran to,
    never its own stage's
    (`::test_a_displacement_sweep_compares_every_stages_force_constants`,
    § 5.5, § 5.9).
- **`tests/test_siesta_vibration_e2e.py::test_the_results_tab_shows_a_siesta_vibrations_free_atoms_infrared`**
  — the test suite's CO₂ with the box ticked, then the Results tab: the
  free atoms' infrared shown on open, its bar and *Update*, what a run with
  no Raman and no probe shows and hides, and the thermochemistry's labels —
  a page test, listed with the others in
  [`web/spectra.md`](?doc=web/spectra.md) § 10.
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
- **`tests/test_spectrum_results_e2e.py`** — what a real run's file holds,
  on each state a run leaves — a version kept as it went read by the record
  readers alone, in no run ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1) — and
  what the load door serves of each run's own result:
  - the round trip; the free-atom invariant;
  - a file of another version read key by key, its version said — the
    result, a later molbuilder's and 2.92.0's (its degenerate sets worked
    out from its modes and structure), through the load door — in a copy
    of its run, the load reading a result in its run — its notes the
    answer's `X-Molbuilder-Said`, and a script's reader; its data file and
    the optical calls' file, a later molbuilder's, through the script's
    readers (`::test_a_file_of_another_version_is_read_its_version_said`);
  - the probe at the nodes on a real water ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 7), its panel and
    table reading the served view;
  - the water's Raman cells, each its number in the door's words and its
    mark at a share typed in the box; the CSV's `raman_active_relative_threshold_0.1`;
    kept through a reload; and the box cleared, greyed at the default again
    ([`web/spectra.md`](?doc=web/spectra.md) § 2.1, § 3, § 7);
  - the probed water's infrared cells the same, the CSV's numbers as served
    beside `ir_active_relative_threshold_0.1`;
  - a share named alone for the water's export refused, its marks' place
    named, no laser asked ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2).
- **`tests/spectra/test_activity.py` · `test_motion_share.py` ·
  `test_selection.py` · `test_methods.py` · `test_config.py` ·
  `test_blueprint.py`**:
  - the derived classes; the element shares; the selector's rules — `skip`
    none, `all` every mode inside the window (`range` the same arm), an explicit
    list ignoring it — the one the script imports — and the order of the optical calls
    (`read_order`, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3); the prose, its citations and the
    provenance rows of § 6.4; the run's Raman sentence for each step; the
    defaults; the page and the load's refusals;
  - the Methods paragraph (§ 4.10): the whole-body projection said once,
    citing [Ghysels2007] only where atoms are held, on both engines
    (`test_methods.py::test_the_whole_body_projection_is_said_once_cited_where_atoms_are_held`);
    the Raman method said once, in the engine's own sentence
    (`::TestRenderMethodsMdPreRun::test_the_raman_method_is_said_once_by_the_engines_sentence`);
  - a `queued` run's standings (§ 4.9): `spectra.results.phases_of` over a
    result with Raman `empty` and the run's state `"queued"` stands the
    Raman phase *to come*, no phase underway
    (`::test_a_queued_runs_phases_it_does_not_hold_are_to_come`);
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
    [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1); the
    sentence of a run whose launch record does not read, its state never
    called ended, is seen by no test: no run of the road leaves such a
    record;
  - the export's: a run read with no result refused, never another
    exported, and the which-run sentence first in a refusal after it, at a
    script, the command and the Results tab alike
    (`tests/test_a_scripts_export.py::test_a_run_read_with_no_result_is_refused_never_another_exported`,
    `::test_a_refusal_after_a_folder_was_read_as_a_run_names_that_run`;
    [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2);
  - a path in no calculation refused in one door's words, at a script and
    the command; `atom_index_map` on a carried run saying what it cannot
    map, its way on; a script's door loading as its first import; a result
    file named relative, the Raman view the one named in full; a result
    file in no run refused at a run's doors and the Spectra page's load,
    its way on said, and read as a record by its reader
    (`tests/spectra/test_script_doors.py`:
    `::test_an_export_of_a_path_in_no_calculation_is_refused_in_one_doors_words`,
    `::test_the_atom_index_map_of_a_carried_run_says_why_it_has_none`,
    `::test_a_scripts_door_loads_as_its_first_import`,
    `::test_a_result_named_by_a_relative_path_reads_the_view_named_in_full`,
    `::test_a_result_file_in_no_run_is_refused_and_read_as_a_record`;
    § 6.8; [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1).
- **The number rule's rows** — one finite real number, numpy's too, never a
  truth value or a text, a count a whole number
  ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1, *Four
  facts*; `units.finite_number`, `units.whole_number`): its one door and
  the toolkit's doors (`tests/test_oscillator_states.py`, mapped in
  [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 8); a frame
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
  the carried CO₂); each file below its version floor — the result before its
  version 9, its data file and the optical calls' file before molbuilder
  2.72.3, the Raman view before its version 5 — refused with the family's
  way on, and each of them a
  later molbuilder wrote read, its version said
  (`tests/test_reading_by_key.py::test_a_file_is_read_by_key_and_acted_on_by_what_it_holds`,
  its rows *vibration result*, *vibration data*, *optical calls*, *Raman
  view*); and a run that takes its `relax` call over from a run whose
  index holds that call's record as 2.119.0 wrote it writes its result's
  record as today's, read with no older record's note
  ([`model/parse.md`](?doc=model/parse.md) § 5b.1;
  `tests/test_siesta_vibration_e2e.py::test_a_relaxation_taken_over_from_an_older_record_is_written_as_today`,
  the shared CO₂ launched again on a copy; e2e).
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
with infrared strengths of 0.0, **62.5 and 151.5 km/mol** against 45.1 for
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
2460.11 infrared 613.04 km/mol. The silent entries came back as leftovers —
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

The project's words are the README's word index ([`README.md`](?doc=README.md))
and [`science/overview.md`](?doc=science/overview.md) § 8 (SCF, DFT, CPHF —
coupled-perturbed Hartree–Fock or Kohn–Sham, the response PySCF solves for
the Hessian and the polarizability, § 4.4, § 4.6); the physics terms —
Hessian, partial Hessian, mass-weighting, stationary point, constrained
minimum, whole-body motion, rank — are
[`science/normal-modes.md`](?doc=science/normal-modes.md) § 10. This list
holds only the words this document adds:

| term | meaning here |
|---|---|
| **kind** | which calculation a description asks for: `optimization`, `vibration`, `transport` |
| **stage** · **ladder** · **tier** | a stage (the code's `Rung`) is one entry of a description's list of stages, each with its own settings; the ladder is that list; a tier — coarse, medium, tight — is a preset of convergence settings a stage can take. A vibration has one stage, `freq` — on SIESTA one run of calls ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)) — or several in a displacement sweep (§ 5.9) |
| **the sorted copy** · **the order record** | the copy of the structure SIESTA is given, its held atoms first, and the `atom_order` its deck states that undoes the sort (§ 5.2) |
| **dresser** | the two generated functions every mean field of the PySCF script is configured by, `_mb_configure_scf` and `_mb_configure_theory` (§ 4.1) |
| **bundle** | a zip of molbuilder's own modules that travels beside a job, since the job's Python has no molbuilder installed: `mb_pyscf.pyz` beside a PySCF script, `mb_vibration.pyz` beside a SIESTA vibration's calls ([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3, *What ships beside a job*) |
| **settings gate** | the checks `prep` runs before it writes a deck — the same function as the Spectrum tab's live checks (§ 3.3) |
| **phase** | two related senses. **(1)** one of the five things a result tracks, each with its flag — `phase_relaxation`, `phase_frequencies`, `phase_ir`, `phase_raman`, `phase_es`: `not requested`, `empty` or `complete`, what the result holds of it — the phase underway the run's state's (§ 4.9); the PySCF script's numbered blocks, *Phase 0* to *Phase 4*, close them. **(2)** on SIESTA, one of the run's three kinds of call — `relax`, `fc`, `optical` — the code's word (`PHASES`) and [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)'s; each closes its own flags: `relax` `phase_relaxation`, `fc` both `phase_frequencies` and `phase_ir`, `optical` `phase_raman` ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)). [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) names them bare; this document says *the `relax` call*, *the `fc` call*, *the optical calls* |
| **call** | one SIESTA run inside a vibration's run, in a folder of its own — the `relax` call, the `fc` (force-constant) call, each **optical call** (one SIESTA run with its optical calculation on, at the equilibrium or at $\pm\delta Q$ along a mode, [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)) |
| **run of points** | one run made of several engine runs — its calls — walked by one job; its words, data and steps are [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)'s ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)) |
| **the walk** | the job's script that runs a run's calls one after another, each in its own folder, with the vibration's own steps between them ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3) |
| **the index** | `<label>_01_freq.points.json` at a run's root: every call the run holds — what it is, where its inputs came from, its outcome ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 7) |
| **record step** | the vibration's own step beside SIESTA after each call ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3): after the `fc` call it plans the optical calls. When the run's result is written is § 8's there |
| **report step** | the monitor bundle's two steps around each call's engine, `point started` and `point ended`: they stamp the index, run the vibration's own steps and send the run's events ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 7a) |
| **warm** · **cold** · **take over** | a stage launched again: warm, the default, takes over each call done in the stage's last run — copies it into the new run as it is — and runs the rest; cold (`--cold`) takes nothing over and runs every call again ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6) |
| **hand-over** | whatever a call or a run takes from another run: the files copied, and the record naming where they came from ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4) — except a call taken over, which is copied whole and is no hand-over ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6). The Spectrum tab's own passing of a description to Task setup is its button, *Send to Task setup* |
| **the state saved before the group's first launch** | the checkpoint of the calculation's folder every group's first launch saves; *going back* to it is restoring that checkpoint and preparing the group again — the commands, § 5.5 |
| **way on** | what a refusal or a warning says to do next |
| **result** · **result files** | `<label>.spectra.json`, and beside it `<label>.spectra.nc` and, on SIESTA, `<label>.optical.nc` (§ 6.9) |
| **the load** | the server's answer when a page opens a result, `POST /api/spectra/load`: the file's own fields, and the views only the server computes (§ 6) |
| **route** | the way a number was obtained: an engine's whole way to the modes (§ 4, § 5), and within it the way each strength was obtained (`ir_route`, `raman_route`, § 4.6) |
| **view** | a number computed when it is asked, from what the result stores, and never written into the result: the infrared along a direction, the Raman at a laser, the classes at another share, a mode at another temperature or at other masses, the probe's slope and coupling (§ 6.6, [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 1). An export may write a view into a file of its own (`<label>.raman.nc`), outside the calculation |
| **zero-point amplitude** · **zero-point width** | a **mode's** $Q_{\mathrm{zp}} = \sqrt{\hbar/2\omega}$, in amu½·Å — the unit the Raman step's fraction counts in ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1); a **bond's** r.m.s. spread of its length in the ground state, in Å — the yardstick of the bond check (§ 5.10 ①). Both formulas, and where they come from, are [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b.1 and § 2b.6 |
| **$Q$** · **$L$** | a mode's coordinate, in amu½·Å, and its canonical pattern — each atom's move per unit $Q$, in amu⁻½, zero on a held atom, normalised so $\sum_k m_k\lvert L_k\rvert^2 = 1$; the geometry at $Q$ is $R_0 + Q\,L$ (§ 4.5, § 6.3) |
| **thermal spread** $\sigma(T)$ | the spread of a mode's coordinate $Q$ in its thermal state at temperature $T$, $Q_{\mathrm{zp}}\sqrt{\coth(\hbar\omega/2k_BT)}$ — $Q_{\mathrm{zp}}$ at 0 K ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2) |
| **frame** · **frame set** | a geometry along one or more modes with the weight it carries in an average; a set of them, written as one structure pair ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5). In [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) and [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) a frame is also an optical call's geometry and its ε₂, one row of `<label>.optical.nc`, frame 0 the reference geometry |
| **probe** | PySCF's per-mode electronic-structure check: an SCF at each node of a mode, its orbital energies recorded, and how they move with the mode read from them (§ 4.8; [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4) |
| **node** | one of the probe's geometries along a mode — the points of the mode's thermal state that the Gauss–Hermite rule places; the record lists the middle one (the equilibrium) first, index 0, and a message counts from 1, *node 1 of 3* |
| **Gauss–Hermite rule** | $m$ points and weights that give a Gaussian distribution's average of any polynomial up to degree $2m-1$ exactly; the places and weights for three, five and seven are [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5.1's table |
| **channel** | one kind of strength: the infrared, or the Raman |
| **share** | three different numbers: a free atom's **share of a mode's motion** (`motion_share`, § 6.3); the **activity share**, the share of the strongest real mode's strength above which a mode is active (`relative_threshold`, § 6.6); and **the even part's share** of a probe level's change, the part of it even in $Q$ against the part odd in it (`even_share`, [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4) |
| **mark** | a channel's verdict on one mode — *active* or *inactive* — drawn beside its number (§ 6.6); and a probe orbital's `degenerate`, `reordered` or `noise` ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4) |
| **band floor** · **no band** | the absolute strength — 10⁻³ km/mol for the infrared, 10⁻³ Å⁴/amu for the Raman — at or below which a channel's strongest strength means the channel **holds no band**: nothing to take a share of, every mode with a strength inactive (§ 6.6) |
| **the carried runs** | the PySCF methanol and the SIESTA CO₂ molbuilder ships with its examples, which every `>>>` example reads (§ 0) |
| **the test suite's CO₂** | the same CO₂ at a 150 Ry mesh, made again by the SIESTA end-to-end tests; the numbers it gives are the tests' (§ 0) |
| **RRHO** | rigid-rotor harmonic-oscillator: the gas-phase thermochemistry of a free molecule — electronic, translational, rotational and vibrational sums |
| **`axis_kind`** | the structure's own statement, per axis, of `isolated`, `periodic` or `transport`; with the cell it decides which turns cost nothing |
| **Γ** | the centre of the Brillouin zone, $q = 0$: every repeated cell moving in phase — the only point this calculation computes at |

---

## 13. References

Cited by key; entries and their verification records are in
`science/references.bib`;
[`science/normal-modes.md`](?doc=science/normal-modes.md) § 11 annotates the ones the rules rest on. Used here:
[Head1997], [LiJensen2002], [Besley2008], [Ghysels2007], [QChemPHVA],
[Wilson1955],
[Komornicki1979] (dipole and polarizability derivatives), [Grimme2010]
(the D3 dispersion correction), [Grimme2011] (its Becke–Johnson damping),
[Caldeweyher2019] (D4), [Sun2018], [Sun2020] (PySCF), [Soler2002],
[Garcia2020] (SIESTA), [SiestaManual542] (SIESTA 5.4.2's keywords, § 5.1),
[Galperin2007], [Frederiksen2007] (vibrations in molecular junctions and
inelastic transport, the transport connection of § 5.6), [Ochterski1999]
(the reduced mass and force constant by Gaussian's convention, § 6.3, and
[`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 3). [Gillet2013], the Raman tensor at a laser, is cited by
[`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2, which lists it.
