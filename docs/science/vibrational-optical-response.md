# The optical activity of a SIESTA vibration — infrared and Raman

**Role:** science reference — the method behind a SIESTA vibration's infrared
and Raman: the charges, the infrared, the Raman step and the optical calls,
the strength at a laser, the verdict, the displacement
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) and
[`engines/vibration-raman.md`](?doc=engines/vibration-raman.md)); and the claims
the chapters make about the Raman numbers, on both engines, still to be
investigated — each with what it rests on (§ 8a)
**Domain:** science
**Companions:** [`engines/vibration.md`](?doc=engines/vibration.md) — the
contract: § 5.3 (the force-constant input), § 5.10 (the charge each mode
moves, a mode's frames), § 6.6 (the activity rule, its steps and its
flowchart); [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)
(one run of points, Raman its optical phase; § 9, *The settings*);
[`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1 (the Raman step); [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5 and § 2a (the displacement); [`science/normal-modes.md`](?doc=science/normal-modes.md)
§ 4a.6, § 4b.7 (the infrared of the free atoms, and Raman on SIESTA at
a metal surface); [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
(reading the views from a script).

> **In short**
>
> - **The question.** Light in vacuum, its field a unit strength along a
>   direction $\hat e$ you choose: which modes of a SIESTA vibration absorb
>   it (infrared) or scatter it (Raman), and how strong is each against the
>   others? No field is applied in any calculation; everything comes from
>   SIESTA's own electrons at the mode's geometries.
> - **Infrared** (§ 2) — from the charges SIESTA prints at every step of
>   the force-constant run: the free atoms' dipole change along each mode,
>   its strength $A_\nu(\hat e)$ a constant times that change's square
>   along $\hat e$ (§ 2.3). No extra calculation, and any direction after
>   the run.
> - **Raman** (§ 3) — from SIESTA's optical calculation at the equilibrium
>   and at $\pm\delta Q$ along each chosen mode: the whole cell's
>   polarizability at the laser, $R_\nu(\hat e) = \lvert\partial\alpha_{\hat e\hat e}/\partial Q_\nu\rvert^2$.
>   How far $\delta Q$ pushes is one of two rules, chosen before the run
>   (§ 3.2).
> - **Active or not** — one rule for both channels and both engines: a mode
>   is active when its strength is above a share of the strongest real
>   mode's — a ten-thousandth unless you ask — in a channel that holds a
>   band. The widest gap among the strengths is stated beside it and decides
>   nothing. No real mode's strength, no verdict. Steps:
>   [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6; reasons:
>   § 3.2b.
> - **What you choose**: the free atoms (when you describe the vibration),
>   the light's direction, the charge partition, the modes to compute Raman
>   for, the Raman step, the laser and its broadening (the width each
>   optical line is smoothed to), the share (§ 0.1).
> - **On the carried CO₂** (carbon held, 500 Ry): along z only mode 3, the
>   antisymmetric stretch (one C–O shortens as the other lengthens), absorbs
>   (216 km/mol); at 633 nm only mode 4, the symmetric stretch (both
>   lengthen together), scatters (45.3 Å⁴/amu) — a centre of inversion's
>   mutual exclusion, read from the numbers.
> - **Still to be investigated** (§ 8a): seventeen claims the chapters make
>   about the Raman numbers, on both engines, each with what it rests on —
>   the code, an argument, a paper, an estimate, an assumption, not shown,
>   or refuted by a run — and what is open for each.

---

## 0. The question, and the workflow

A SIESTA [Soler2002, Garcia2020] vibration gives a junction's modes: the
molecule and the metal atoms left free beside it move, the electrodes are
held.

```mermaid
flowchart LR
    subgraph H1["held electrode"]
        A1["Au ● ● ●"]
    end
    subgraph FREE["the free set A: every atom that moves"]
        A2["Au ○"] --- S1["S"] --- M["the molecule, C6H4"] --- S2["S"] --- A3["Au ○"]
    end
    subgraph H2["held electrode"]
        A4["● ● ● Au"]
    end
    A1 --- A2
    A3 --- A4
    E["light in vacuum, its field along a direction ê the person chooses: z, the gap's axis, for one"]
```

*(● a held metal atom, ○ a free one.)*

**Which modes are infrared- or Raman-active, and how strong is each relative
to the others**, for light polarized along $\hat e$? And **how far should the
frames along a mode reach** — the motion they average over?

Everything comes from SIESTA's own electronic structure at the mode's
geometries. **No field is applied in any calculation.** In the infrared, the
dipole is the free atoms' — the system the person described by what they
freed — and the held atoms are not in it; for Raman, the polarizability is
the whole cell's (§ 3.1, § 3.4).

| | a mode shows in the spectrum when it changes … | read from |
|---|---|---|
| **infrared** | the free atoms' **dipole** — how their charge sits | the charges SIESTA prints at every step of the vibration itself |
| **Raman** | the **polarizability** — how easily light shifts the electrons | SIESTA's optical calculation at the mode's displaced geometries |

### 0.1 What the person gives

| input | for | default |
|---|---|---|
| the relaxed junction — its structure, labels and held atoms | everything | — |
| the free atoms — every atom not held, the person's choice when describing the vibration | the modes and the infrared dipole | the structure's held atoms (`frozen_atoms` and `frozen_for_spectrum`) |
| the light's direction $\hat e$ | infrared and Raman | z, the gap's axis (below) |
| the charge partition | infrared | Hirshfeld (§ 1a) |
| the modes to compute Raman for — *Raman for*, with the stage's weights | Raman | every mode; or those in a frequency range — every mode's calculations planned, those on run, a weight turning a mode on or off before the run or while it goes ([`engines/vibration.md`](?doc=engines/vibration.md) § 3.1; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3) |
| how far each Raman frame is pushed along its mode — *Raman step*, fixed before the run | Raman | half of each mode's zero-point amplitude; or the force-constant run's own step (§ 3.2) |
| the laser's wavelength, and the broadening | Raman, after the run — the polarizability is taken at the laser's frequency (§ 3.1) | no wavelength: the person enters one; the run's own broadening, never narrower |
| the share a mode's verdict is taken at | infrared and Raman, after the run | a ten-thousandth of the strongest real mode's strength (§ 3.2b); the stored classes always at that default |
| the mode's state the frames sample ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2) | the spread of the frames along a mode ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2a, § 5) | asked every time; the dialog opens thermal at the run's thermochemistry temperature ([`web/spectra.md`](?doc=web/spectra.md) § 4.3) |

**The light's direction.** The infrared takes any direction after the run,
at no cost: x, y, z or any vector on the spectrum viewer, or a script's
own. A free molecule — nothing held — takes none: its infrared is the
orientation average (§ 2.3). Raman takes one direction per run: z by
default, another chosen before the run (the item *Light along*,
[`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 9 (*The settings*)).

### 0.2 The workflow

| step | what runs | where a person reads it |
|---|---|---|
| **1. The vibration** | SIESTA's force-constant run on the relaxed junction: each free atom nudged ±0.0212 Å along x, y and z, $1 + 6\,n_{\mathrm{free}}$ self-consistent solutions; with *Compute IR* on (the default), every atom's Hirshfeld and Voronoi charge after each | the result file, `<label>.spectra.json` |
| **2. Infrared, every mode** | nothing more: from step 1's charges, each mode's dipole change, and from it its strength $A_\nu(\hat e)$, rank and mark (§ 2; an example, § 2.4) | the spectrum viewer; `infrared_view` |
| **3. Raman, the chosen modes** | the run's optical phase: at $0$ and $\pm\delta Q$ along each chosen mode, one SIESTA single point with its optical calculation → the polarizability at the laser entered after the run → its change → the Raman strength $R_\nu(\hat e)$, rank and verdict (§ 3) | the spectrum viewer; `raman_view` ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2 (*Raman, presented*)) |
| **4. The displacement** | nothing: the frames' spread in the state asked, and the outermost move, from the result (§ 4) | the *Write frame set…* dialog, the command line's `frameset from-mode`, `outermost_move` ([`web/spectra.md`](?doc=web/spectra.md) § 4.3; [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2, § 6) |

Step 3's polarizability is the whole cell's (§ 3.4), its static value shown
beside the laser's; in a cell holding metal the static one is not defined
(§ 3.1), and the laser's is the steadier of the two, read for how the modes
compare, not shown to be a property of the cell (§ 3.2a; claim 4, § 8a).

```mermaid
flowchart TD
    J["the relaxed junction: its structure, labels and held atoms"] --> FC["1. SIESTA force-constant run: each free atom nudged ±δ, the Hirshfeld and Voronoi charges at every step"]
    FC --> MODES["the modes: frequencies ω_ν and patterns L^(ν)"]
    FC --> QS["every atom's charge at every step"]
    QS --> IR["2. infrared, every mode: ∂μ_A/∂Q_ν → A_ν(ê)"]
    MODES --> IR
    MODES --> STEP["the Raman step, chosen before the run: δQ_ν = δ / max|L| (the force-constant displacement) or f · Q_zp (a fraction of the zero-point amplitude)"]
    STEP --> FR["3. Raman, each chosen mode: frames 0 and ±δQ_ν, the run's optical phase"]
    FR --> EL["one SIESTA single point per frame, with OpticalCalculation along ê"]
    EL --> AL["ε₂(ω) → α_êê at the laser the person enters after the run, and static"]
    AL --> RA["∂α_êê/∂Q_ν → R_ν(ê)"]
    IR --> V{"the verdict, one rule for both channels: above the share asked of the strongest real mode, in a channel that holds a band? (engines/vibration.md § 6.6)"}
    RA --> V
    V -->|"yes"| ACT["active, its mark beside its number"]
    V -->|"no"| INA["inactive, its number still shown"]
    MODES --> DISP["4. the displacement: the frames' spread in the state asked, the outermost move d_out"]
```

**What it costs** (§ 5.1, measured on a gold–BDT–gold junction):

- the infrared and the displacement: nothing beyond the vibration already
  run;
- keeping the held gold in Raman: nothing either — its electrons are in
  every SCF already;
- Raman: $1 + 2\times$(the number of modes) SIESTA runs — frame 0 once,
  $\pm\delta Q$ for each mode — each one junction SCF with SIESTA's optical
  calculation. For five modes, about 16–40 min of SCF on 64 ranks against
  the vibration's 3.3 h, plus the optical calculation itself, about two
  hours a call on that junction's Raman run (its cutoff and ranks not
  recorded, § 0.3; § 5.1); at the default 20 eV, the 2026-12-05 run's
  point takes about 3.4 h on 16 ranks (§ 3.1b).

**Which atoms.** The modes are defined on the **free set** $A$, every atom the
vibration moves, and **the infrared is $A$'s**: its dipole made of the free
atoms' charges. $A$ is the system the person described — they chose what to
free when they described the vibration. What is free is the whole of what
they chose to calculate; what is held is left out of it. No other set is
offered: a set other than the one the vibration was
described for is not the calculation's intention. How much another set would
change the numbers is measured in § 2.5, as information.

### 0.3 Where each number comes from

| number | file | written by |
|---|---|---|
| the modes $\omega_\nu$, $\mathbf L^{(\nu)}$, the masses | `<label>.spectra.json` | the vibration run, from its force-constant call ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.5) |
| every atom's charge at every force-constant step | `<label>.spectra.json` (`partial_charges`), read from the run's output's *Hirshfeld* and *Voronoi Atomic Populations* blocks; the same in its data file `<label>.spectra.nc` | SIESTA (asked by the input with *Compute IR* on), kept by the vibration run |
| $\varepsilon_{2,\hat e\hat e}(\omega)$ at a frame | `<label>.optical.nc` (`eps2`), read from each call's `<label>.EPSIMG` | SIESTA's optical calculation, at each frame of the vibration run's optical phase, kept by the run as each call ends ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8 (*The result*)) |
| the zero-point amplitude $Q_{\mathrm{zp}}$ | `<label>.spectra.json` (`zero_point_amplitude_amu12_ang`) | the vibration run |
| the infrared and Raman strengths, their marks and the cut | nowhere: each is a **view**, computed from the files above when asked and never stored ([`engines/vibration.md`](?doc=engines/vibration.md) § 12); an export writes the Raman view as `<label>.raman.nc` ([`model/datafiles.md`](?doc=model/datafiles.md) § 9) | `infrared_view`, `raman_view` |

**The examples** in this chapter run on the CO₂ molbuilder carries — what
it is, how it was made, and why it is carried:
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6.1 —
copied first into a folder of your own:

```python
>>> import shutil, tempfile
>>> from pathlib import Path
>>> from molbuilder import data_dir
>>> from molbuilder.postprocess import read_spectra_data, infrared_view
>>> tree = Path(tempfile.mkdtemp())             # a folder of your own, not your projects
>>> _ = shutil.copytree(data_dir() / "examples" / "vibration-frames-run" / "CO2", tree / "P/spectrum/CO2")
>>> run = tree / "P/spectrum/CO2/01_freq/run-0"  # the carried CO2's vibration run
```

Its atoms are O (0), O (1) and the held C (2). Its modes are the two bends
(1 and 2), mode 3 the **antisymmetric stretch** and mode 4 the **symmetric
stretch** — what each moves, and why the two stretches lie close:
[`engines/vibration.md`](?doc=engines/vibration.md) § 1.5.

**The runs measured.** Every measured number below names its run by the
name in this table; each is a person's run unless it is carried.

| run | what it is | atoms, ranks | its settings | where used |
|---|---|---|---|---|
| **the carried CO₂** | the SIESTA vibration molbuilder ships, its carbon held | 3: 2 free | a 500 Ry mesh; what else it was computed with, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6.1 | the examples, every section |
| **CO₂ at 10 Ry** | a CO₂ run with its optical spectrum to 10 Ry, not carried — the small cells' table's CO₂ rows | 3 | `Optical.Energy.Maximum` 10 Ry | § 3.1b |
| the other CO₂ runs | the test suite's CO₂, the carried CO₂ made again and pushed by the other Raman step, a 500 Ry CO₂ relaxed more tightly | 3 | each named in [`engines/vibration.md`](?doc=engines/vibration.md) § 0 | § 3.2b, § 7 |
| **the junction's vibration** | a gold–BDT–gold junction's force-constant run | 312: 20 free (BDT's 12 and 8 Au at its two contacts), 292 held; 64 ranks | a 1×1×1 k-point grid, a 300 Ry mesh; light along z, Hirshfeld charges; 121 steps in 3.3 h | § 2.5, § 5.1 |
| **the junction's Raman run** | the same junction's optical calls | — | about two hours an optical call; its cutoff and rank count *(source needed)* | § 0.2, § 3.2, § 5.1 |
| **the 2026-12-05 run** | the junction's vibration with Raman | 312: 18 free (BDT's 12 and 6 Au), 5,824 orbitals; 16 ranks | optical cutoff 3 Ry (40.8 eV), broadening 0.027 eV, a 1×1×1 optical k-point grid, 300 K; the equilibrium's optical call 8.1 h | § 3.1b, § 3.1c, § 3.2a, § 5.1 |
| **the 2026-12-07 run** | the same junction, the same modes and push | 312: 18 free | optical cutoff 5 eV, broadening 0.002 eV, a 1×1×1 optical k-point grid | § 3.2a |

---

## 1. The quantities

| symbol | what it is | unit |
|---|---|---|
| $A$ | the free set: every atom the vibration moves; the held atoms are $F$, as in [`science/normal-modes.md`](?doc=science/normal-modes.md) § 3 (a mode's infrared strength $A_\nu(\hat e)$, § 2.3, is another symbol) | — |
| $m_k$ | atom $k$'s mass, as the vibration result states it | amu |
| $\omega_\nu$ | mode $\nu$'s frequency, as the result states it | cm$^{-1}$ |
| $\mathbf L^{(\nu)}$ | mode $\nu$'s displacement pattern over $A$, normalised with the masses, $\sum_{k\in A} m_k\,\lvert\mathbf L_k^{(\nu)}\rvert^2 = 1$ ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.3); zero on every held atom | amu⁻½ |
| $Q_\nu$ | how far the structure is moved along mode $\nu$: atom $k$ moves by $Q_\nu\,\mathbf L_k^{(\nu)}$ | amu½·Å |
| $q_a$ | atom $a$'s partial charge: its valence charge less the electrons a partition gives it — positive where electrons left it; by Hirshfeld [Hirshfeld1977] or Voronoi [FonsecaGuerra2004], both computed (§ 1a) | $e$ |
| $\bar{\mathbf r}_A^{\,0}$ | the free atoms' centre of mass at equilibrium, $\sum_{a\in A} m_a\mathbf r_a^0 \big/ \sum_{a\in A} m_a$, the masses the result states — a fixed point | Å |
| $\hat e$ | the direction of the light's field, the person's choice | — |
| $\varepsilon_{\hat e\hat e}(\omega)$ | the cell's dielectric function for a field along $\hat e$, $\varepsilon_1 + i\varepsilon_2$ | — |
| $V_{\mathrm{cell}}$ | the cell's volume | Å³ |

### 1a. The two charge partitions — Hirshfeld and Voronoi

**Both are computed, every number is stated with the partition it came from,
and Hirshfeld is the one shown unless the person picks Voronoi.**

**What they share.** Both give each atom a charge, and both start from the
same thing — how the electrons moved when the atoms bonded: the real electron
density $\rho$ less the density the same atoms would have as neutral, isolated
atoms,

$$
\Delta\rho(\mathbf r) = \rho(\mathbf r) - \sum_{b} \rho_b^{\mathrm{free}}(\mathbf r) .
$$

(SIESTA works with the valence electrons; $\rho_b^{\mathrm{free}}$ is atom
$b$'s neutral valence density on its own basis.) A charge of $+0.1\,e$ means
the atom ended with 0.1 electron fewer than it had alone. **The two differ
only in how they share $\Delta\rho$ between neighbouring atoms**:

$$
q_a^{\mathrm{Hirshfeld}} = -\int w_a(\mathbf r)\,\Delta\rho(\mathbf r)\,d\mathbf r,
\quad w_a(\mathbf r) = \frac{\rho_a^{\mathrm{free}}(\mathbf r)}{\sum_b \rho_b^{\mathrm{free}}(\mathbf r)} ;
\qquad
q_a^{\mathrm{Voronoi}} = -\int_{V_a} \Delta\rho(\mathbf r)\,d\mathbf r ,
$$

$V_a$ the points nearer to atom $a$'s nucleus than to any other.

- **Voronoi draws a hard wall.** Every point belongs to the nearest nucleus —
  by distance alone, whatever the atoms' sizes — so on the S–Au bond the wall
  sits exactly halfway between the two nuclei, and each atom takes all the
  moved charge on its side (a point exactly on the wall is shared equally).
- **Hirshfeld shares softly.** At each point it asks how much density a lone
  neutral S and a lone neutral Au would each have there, and splits the moved
  charge in that ratio: near S, S takes nearly all of it; at the bond's middle
  it is shared; near Au, Au takes it — no wall, a split that changes smoothly
  through the bond.

**The two splits along a bond, drawn.** The fraction of the moved charge that
goes to S, at points along an S–Au bond 2.4 Å long. *An illustration with
model densities* — one-dimensional Gaussians for the two neutral atoms (S: 6
valence electrons, width 0.8 Å; Au: 11, width 1.3 Å), not SIESTA's:

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#1971c2, #d9480f"}}}}%%
xychart-beta
    title "fraction of the moved charge given to S, along S (0 Å) – Au (2.4 Å)"
    x-axis "position along the bond (Å)" [0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4]
    y-axis "fraction to S" 0 --> 1
    line [0.830, 0.753, 0.636, 0.478, 0.306, 0.163, 0.073, 0.028, 0.010]
    line [1.0, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0]
```

*(Blue: Hirshfeld — a smooth hand-over through the bond, set by the two atoms'
own densities. Orange: Voronoi — everything on S's side of the midpoint, a
step.)*

Both are read in SIESTA 5.4.2's source (`partial_charges.F90`: Voronoi
subtracts the neutral-atom density at each grid point and gives the rest to
the nearest atom; Hirshfeld weights the density by $w_a$); the Hirshfeld form
above follows because $w_a\sum_b\rho_b^{\mathrm{free}} = \rho_a^{\mathrm{free}}$
integrates to the atom's valence charge.

**What it means for this method.**

1. **Every number changes with the partition.** The free atoms' charge
   depends on where the boundary between them and the held atoms is drawn,
   and that boundary is a convention — no partition is the true one. Where
   the ranking of the modes changes with it, the ranking is set by how the
   bond is split. (In the worked example of § 2.4 the one bright mode reads
   0.13 km/mol by Hirshfeld and 47.2 by Voronoi; on the carried CO₂, § 2.3,
   the two partitions give the same ranking, the band 2.0 times apart and
   the bends 1.3 times.)
2. **Smoothness as atoms move.** The derivatives compare charges at
   geometries $2\delta$ = 0.042 Å apart. Under Voronoi the wall moves with the
   atoms and points of SIESTA's grid jump from one atom to the other; under
   Hirshfeld the split changes gradually, so its derivatives are expected to
   be less noisy — the reason it is shown first. This is expected, not yet
   measured; a displacement sweep (§ 6) shows it, where one is run.
3. **The cost is the same and small**: each is a sum over SIESTA's grid after
   every step, with no extra self-consistent solution, and both are asked for
   in the same run.

**Computed by** — SIESTA, at every force-constant step; kept in the result
as `partial_charges` — `displacement_ang` ($\delta$), the `steps` in their
order (§ 2.2), and `charges_e`, one table per partition, a row per step and
a column per atom — and read back here from the run's data file
(`molbuilder.postprocess.read_spectra_data`). On the carried CO₂, the
relaxed geometry's charges by both partitions, each summing to zero:

```python
>>> pc = read_spectra_data(run / "CO2.spectra.nc")["partial_charges"]
>>> for name in ("hirshfeld", "voronoi"):
...     q0 = pc["charges_e"][name][0]              # step 0, the relaxed geometry: atoms O, O, C
...     print(name, [round(float(x), 4) for x in q0], "sum", round(float(sum(q0)), 6) + 0.0)
...
hirshfeld [-0.1113, -0.1114, 0.2227] sum 0.0
voronoi [-0.1224, -0.132, 0.2544] sum 0.0
```

The two partitions give the oxygens charges 10–20 % apart. Voronoi also
tells the two oxygens apart, by 0.0096 $e$, where Hirshfeld finds 0.0001 $e$,
though their bonds to the carbon differ by 0.0002 Å (1.1846 and 1.1847 Å):
Voronoi's hard wall cuts SIESTA's mesh where Hirshfeld's split changes
smoothly (point 2 above) — the likely reason, not measured apart.

---

## 2. Infrared — the dipole change along a mode (workflow step 2)

**The idea.** Light whose field points along $\hat e$ pushes positive and
negative charge apart along $\hat e$. A mode absorbs it when moving along the
mode changes the dipole along $\hat e$ — the charges move, or the
charged atoms move, or both. How strongly is the square of that change.

```mermaid
flowchart LR
    EQ["equilibrium: charges δ− and δ+ on two atoms"] --> Q["the mode at +Q: the bond longer, the charge shifted"]
    Q --> D{"does the dipole along ê change?"}
    D -->|"yes, Δμ ≠ 0"| ACT["infrared-active"]
    D -->|"no, Δμ = 0"| SIL["infrared-silent"]
```

### 2.1 The free atoms' charge and dipole

**Why partial charges.** The cell's own dipole is not defined for a periodic
metal, and the Born effective charges SIESTA can compute come from the
Berry-phase polarization, which is defined for an insulator [KingSmith1993]
(SIESTA 5.4.2 manual, `BornCharge` and `PolarizationGrids`: the system "must be
an insulator"; [`science/normal-modes.md`](?doc=science/normal-modes.md) § 4b.7); the charges of the atoms are
defined in any cell. From the free atoms' charges, at any geometry $R$:

$$
q_A(R) = \sum_{a\in A} q_a(R),
\qquad
\boldsymbol\mu_A(R) = \sum_{a\in A} q_a(R)\,\bigl(\mathbf r_a(R) - \bar{\mathbf r}_A^{\,0}\bigr).
$$

As the free atoms move, charge moves between them and the held atoms, so
$q_A$ changes along a mode. Two numbers are given for each mode by the one
derivation — the dipole change as the full vector; the
spectrum viewer shows the strength it gives along $\hat e$ (§ 2.3) and the
charge moved:

- **the dipole change** $\partial\boldsymbol\mu_A/\partial Q_\nu$, taken about
  the free atoms' own centre of mass at equilibrium, $\bar{\mathbf r}_A^{\,0}$, a fixed point — no point outside
  them enters it. Where the mode moves charge, the number depends on
  that centre: moving it by $\Delta\mathbf r$ changes
  $\partial\boldsymbol\mu_A/\partial Q_\nu$ by
  $-(\partial q_A/\partial Q_\nu)\,\Delta\mathbf r$, which is why the
  charge moved is reported beside it;
- **the charge the mode moves** $\partial q_A/\partial Q_\nu$ into or out
  of the free atoms — beside the dipole change, not folded in.

**Computed by** — `molbuilder.postprocess.infrared_view(path)`, `path` the
vibration run's folder or either of its result files: per mode
`dmu_dq_e_per_amu12`, the vector $\partial\boldsymbol\mu_A/\partial Q_\nu$ in
$e$/amu½ (a charge of $e$ moved 1 Å per amu½·Å), and
`charge_moved_e_per_amu12_ang`, $\partial q_A/\partial Q_\nu$; the atoms it
is of, `atoms`, and whether they are held in place, `orientation` (§ 2.3).
On the carried CO₂:

```python
>>> iv = infrared_view(run)                       # light along z, Hirshfeld charges: the defaults
>>> iv.source, iv.atoms_label, iv.atoms, iv.orientation, iv.direction_name
('charges', 'the free atoms', (0, 1), 'held', 'z')
>>> for m in iv.modes:
...     print(m.index_1based, round(m.frequency_cm1, 1), [round(x, 4) + 0.0 for x in m.dmu_dq_e_per_amu12], f"{m.charge_moved_e_per_amu12_ang:.1e}")
...
1 324.7 [-0.0126, -0.0373, 0.0] 4.6e-12
2 324.7 [-0.0373, 0.0126, 0.0] 3.5e-11
3 1244.6 [0.0, 0.0, -0.2721] -4.2e-05
4 1305.3 [0.0, 0.0, -0.0005] 2.2e-02
```

The bends' dipole changes lie across the molecule's axis, the stretches'
along it. The symmetric stretch (mode 4) moves charge between the free
oxygens and the held carbon ($+0.022\,e$/(amu½·Å), § 3.4); the
antisymmetric one (mode 3), whose charge flow the mirror through the carbon
forbids, reads $4\times10^{-5}$ — the mesh's grain (§ 6).

### 2.2 Read from the force-constant run, with no extra calculation

SIESTA's force-constant run moves each free atom $k$ by $\pm\delta$ along x,
y and z in turn (`FC.Displacement`, 0.04 bohr = 0.0212 Å by default,
[`engines/vibration.md`](?doc=engines/vibration.md) § 3.1) and
solves the electrons self-consistently at each step. With
`Charge.Hirshfeld geometry` and `Charge.Voronoi geometry` in its input —
written there when *Compute IR* is on ([`engines/vibration.md`](?doc=engines/vibration.md) § 3.1, § 5.3)
— SIESTA prints
every atom's partial charge, by both partitions, "at the end of every geometry
step" (SIESTA 5.4.2 manual, `Charge.Hirshfeld`; `grdsam.F`), to $10^{-6}\,e$
(`partial_charges.F90`), each column summing to zero for a neutral cell.

The steps come in a fixed order — displaced atom, then direction, then side,
$-$ before $+$ ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.4):

| steps | geometry |
|---|---|
| 0 | the relaxed geometry |
| 1–6 | free atom 1: −x, +x, −y, +y, −z, +z |
| 7–12 | free atom 2: −x, +x, −y, +y, −z, +z |
| … | every free atom in turn: $1 + 6\,n_{\mathrm{free}}$ steps |

By central differences, each displaced geometry's dipole taken at that
geometry's own positions — so both the charges changing and the charged
atoms moving are counted:

$$
\frac{\partial\boldsymbol\mu_A}{\partial R_{k\beta}}
\approx \frac{\boldsymbol\mu_A(R^{+}_{k\beta}) - \boldsymbol\mu_A(R^{-}_{k\beta})}{2\delta},
\qquad
\frac{\partial q_A}{\partial R_{k\beta}}
\approx \frac{q_A(R^{+}_{k\beta}) - q_A(R^{-}_{k\beta})}{2\delta},
$$

where $R^{\pm}_{k\beta}$ is the geometry with free atom $k$ moved by
$\pm\delta$ along $\beta \in \{x, y, z\}$. Every free atom counts, by its own
charge and by its motion. Projected onto each mode,

$$
\frac{\partial\boldsymbol\mu_A}{\partial Q_\nu}
= \sum_{k\in A}\sum_{\beta} \frac{\partial\boldsymbol\mu_A}{\partial R_{k\beta}}\;L^{(\nu)}_{k\beta},
\qquad
\frac{\partial q_A}{\partial Q_\nu}
= \sum_{k\in A}\sum_{\beta} \frac{\partial q_A}{\partial R_{k\beta}}\;L^{(\nu)}_{k\beta}
$$

— molbuilder's one projection of a derivative onto a mode
(`molbuilder.vibration.projected_on_mode`), the same PySCF's infrared and
Raman take their Cartesian derivatives onto the modes by. Every mode's
values come out of the one run that gave the modes, once for each
partition.

```mermaid
flowchart LR
    S["the steps' charges: q_a at each ±δ"] --> MU["the free atoms' dipole μ_A and charge q_A at each step"]
    MU --> D["∂μ_A/∂R and ∂q_A/∂R for each free atom and direction"]
    L["each mode's pattern L^(ν), from the result"] --> P
    D --> P["projected on the mode: ∂μ_A/∂Q_ν, ∂q_A/∂Q_ν"]
    P --> A["A_ν(ê), its rank and its mark"]
```

**Computed by** — the steps and $\delta$ the result keeps beside the charges
(§ 1a), read here from the carried CO₂'s data file: two free oxygens, so
$1 + 6\times2 = 13$ steps.

```python
>>> round(pc["displacement_ang"], 5), len(pc["steps"])  # delta, and 1 + 6 x 2 free oxygens
(0.02117, 13)
>>> for s in pc["steps"][:7]:
...     print(s)
...
{'atom': None, 'axis': None, 'side': 0}
{'atom': 0, 'axis': 'x', 'side': -1}
{'atom': 0, 'axis': 'x', 'side': 1}
{'atom': 0, 'axis': 'y', 'side': -1}
{'atom': 0, 'axis': 'y', 'side': 1}
{'atom': 0, 'axis': 'z', 'side': -1}
{'atom': 0, 'axis': 'z', 'side': 1}
```

### 2.3 The infrared strength for a unit field along $\hat e$

For a molecule held in one orientation, in light whose field points along
$\hat e$, mode $\nu$'s integrated absorption is

$$
A_\nu(\hat e) = \frac{N_A}{4\varepsilon_0 c^2}\,
\Bigl(\hat e\cdot\frac{\partial\boldsymbol\mu_A}{\partial Q_\nu}\Bigr)^{2}
= 126.768\ \tfrac{\mathrm{km}}{\mathrm{mol}}
\times \Bigl(\hat e\cdot\frac{\partial\boldsymbol\mu_A}{\partial Q_\nu}\Bigr)^{2} ,
$$

with the derivative in D/(Å·amu½) (a charge of $e$ moved 1 Å is
4.8032 D, so a derivative in $e$/amu½ is multiplied by 4.8032). A free
molecule tumbles in the light, and its average over orientations is the
familiar $\frac{N_A}{12\varepsilon_0 c^2}\lvert\partial\boldsymbol\mu/\partial Q\rvert^2 = 42.256\ \mathrm{km/mol}$
per $(\mathrm D/\text{Å})^2/\mathrm{amu}$
[Porezag1996] — a third of the value above, since $\cos^2\theta$ between a
dipole and the field averages to $1/3$ over orientations; held in the
junction, it does not tumble. (Both prefactors computed from the CODATA
constants.)

**Held or free — the result decides**, by the atoms the person held: held
atoms say the molecule is rigid, in a junction or on a surface; none, that it
is a molecule in the gas. Where the vibration held atoms, the molecule meets
the light in one orientation: its strength
is $A_\nu(\hat e)$ above, along the light's direction, and a peak that
answers one polarization more than another is a real result. Averaging over
orientations assumes the molecule takes every orientation with equal chance;
one anchored to a surface does not: at a metal surface only the field's
component normal to the surface survives, so an adsorbed molecule's infrared
shows the dipole changes along the normal and loses those in the plane
[Greenler1966]. The held atoms are the model's statement that the molecule
is anchored, which is why they decide the rule. Where nothing
was held, the molecule is free and tumbles: its strength is the conventional
orientation average, $42.256\ \mathrm{km/mol}\times\lvert\partial\boldsymbol\mu/\partial Q_\nu\rvert^2$,
with no direction — the mean of the three axes' $A_\nu$, the number a free
molecule's infrared reports. `infrared_view` takes that average itself where
nothing was held: no direction to name, and no three axes to average by hand.

**The direction is applied after the run.** The light's field enters only
through the projection $\hat e\cdot\partial\boldsymbol\mu_A/\partial Q_\nu$:
the coupling is first order in the field, so the run needs no field, and the
force-constant charges give the whole vector $\partial\boldsymbol\mu_A/\partial Q_\nu$
— one run answers every direction, each a dot product (the viewer's *Light
along*, [`web/spectra.md`](?doc=web/spectra.md) § 3.2).

**Ranked, and marked.** Each mode's $A_\nu(\hat e)$ is also given relative
to the strongest real mode's — an imaginary mode is never the reference —
and marked infrared-active or not by the one rule every strength goes by,
at the share the person asks: above that share of the strongest real
mode's strength, in a channel that holds a band
([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6 holds the rule's
steps; why it is built so is § 3.2b). Beside the marks the view states its
**cut** — the share asked, the line in km/mol, the strongest, and the widest
gap among the strengths with the two strengths it lies between — and its
**band**: whether the channel holds one at all, and the rule's word for
what the widest gap is. The number is never hidden: an inactive mode's
strength is shown beside its mark.

**Computed by** — `molbuilder.postprocess.infrared_view(path, direction=,
partition=, relative_threshold=)`: `direction` `x`, `y`, `z` or any vector (z
when unsaid, read and not used where nothing is held), `partition`
`hirshfeld` (when unsaid) or `voronoi`, `relative_threshold` the share (a
ten-thousandth when unsaid); per mode `intensity_km_mol` ($A_\nu(\hat e)$),
`relative` and `ir_active`; the view's `cut` and `band`. On the carried CO₂,
held by its carbon, so in one orientation:

```python
>>> for m in iv.modes:
...     print(m.index_1based, f"{m.intensity_km_mol:.4g} km/mol", m.ir_active)
...
1 2.179e-16 km/mol False
2 4.865e-15 km/mol False
3 216.5 km/mol True
4 0.0008427 km/mol False
>>> iv.cut["words"]
'IR-active above 0.0216 km/mol, a ten-thousandth of the strongest; the widest gap among the strengths, 11.2 decades, lies between 0.000843 and 4.87e-15 km/mol'
>>> iv.band
{'holds_a_band': True, 'found': 'gap'}
>>> round(126.768 * (iv.modes[2].dmu_dq_e_per_amu12[2] * 4.80320) ** 2, 2)   # A(z) by hand, D = 4.8032 e·Å
216.46
>>> ivx = infrared_view(run, direction="x")
>>> [(m.index_1based, round(m.intensity_km_mol, 3), m.ir_active) for m in ivx.modes]
[(1, 0.461, True), (2, 4.077, True), (3, 0.0, False), (4, 0.0, False)]
>>> ivv = infrared_view(run, partition="voronoi")
>>> [(m.index_1based, f"{m.intensity_km_mol:.4g}", m.ir_active) for m in ivv.modes]
[(1, '4.579e-15', False), (2, '3.011e-15', False), (3, '433.9', True), (4, '0.01195', False)]
>>> ivvx = infrared_view(run, direction="x", partition="voronoi")
>>> [(m.index_1based, round(m.intensity_km_mol, 6), m.ir_active) for m in ivvx.modes]
[(1, 0.602095, True), (2, 5.321088, True), (3, 0.0, False), (4, 0.0, False)]
>>> [round(sum(m.intensity_km_mol for m in view.modes[:2]), 2) for view in (ivx, ivvx)]   # the bends along x: Hirshfeld, Voronoi
[4.54, 5.92]
>>> [(m.index_1based, m.ir_active) for m in infrared_view(run, relative_threshold=1e-6).modes]
[(1, False), (2, False), (3, True), (4, True)]
```

Along z only the antisymmetric stretch (mode 3) absorbs: the bends move the
dipole across the axis, and the symmetric stretch (mode 4) keeps it — its
$8.4\times10^{-4}$ km/mol, $3.9\times10^{-6}$ of the band, is the two
oxygens' slight difference on the mesh (§ 7). Along x the bends absorb
and the stretches do not; how the two bends split x and y between them is
where the run's degenerate pair happened to point, and their sum is the same
along any direction across the axis, which the view states
(`degenerate_set_totals`, [`engines/vibration.md`](?doc=engines/vibration.md)
§ 4.5). The two partitions agree on which modes absorb
and give the band a factor of two apart, 216 against 434 km/mol, and the
bends 1.3 times, 4.54 against 5.92 km/mol along x: a partition is a
choice, not a measurement (§ 1a). At a share of a millionth, the person's
to ask, the leftover reads active too — the cut moved, the numbers did not.
The widest gap, 11.2 decades, says how far below the band the leftovers lie.

### 2.4 A worked example — the toy junction, from its real run

The charges are those the force-constant run of § 7 printed: the toy junction,
a straight chain of 22 hydrogen atoms, ten held on
each side and the middle two (user indices 10, 11) free, the set $A$;
$\hat e = \hat z$, along the chain. Its result keeps no charges; they were
read from its SIESTA output by the same reader the vibration run uses, and
the numbers derived as § 2.1–2.3 state.

**The modes** (the run's result): two free hydrogen atoms give six modes. The
four that move them off the chain's axis (along x or y) are imaginary (−666.35 and
−481.53 cm⁻¹, each twice) — a straight hydrogen chain is not a minimum
sideways; their dipole change along z is zero. The two along the chain:

| mode | frequency | the two free atoms | $\partial\mu_{A,z}/\partial Q$ ($e$/amu½), Hirshfeld / Voronoi | $A_\nu(\hat z)$ (km/mol), Hirshfeld / Voronoi | $\partial q_A/\partial Q$ ($e$/(amu½·Å)), Hirshfeld / Voronoi |
|---|---|---|---|---|---|
| 5 | 2023.77 cm⁻¹ | move together, both along −z | −0.0067 / −0.1270 | **0.1 / 47.2** | 0 / 0 |
| 6 | 2548.37 cm⁻¹ | move apart, mirror images | 0 / 0 | **0 / 0** | −0.0128 / −0.0206 |

**Why — the symmetry, and what it checks.** The chain is the same on both
sides of a mirror plane through the free pair's centre ($z$ = 11 Å).

- **Mode 6** is its own mirror image: the two atoms move apart as each
  other's reflection. The dipole along z changes sign under that mirror, so
  it cannot change in this mode — **infrared-silent**, under either
  partition. The pair's total charge does not change sign under the
  mirror, so it *can* change — and does: the mode moves charge between the
  free pair and the held atoms. Its dipole change reads zero about the pair's
  centre, which lies on the mirror plane; about a centre $\Delta z$ away it
  would read $-(\partial q_A/\partial Q)\,\Delta z$ (§ 2.1).
- **Mode 5** turns into its own reverse under the mirror (both atoms shift the
  same way). Now the dipole along z can change — **infrared-active** — and
  the total charge cannot change at first order.

Both zeros come out of the numbers, not out of an assumption: the method
reads symmetry correctly. The two partitions agree on which mode is dark and
put mode 5's strength far apart (0.1 against 47.2 km/mol): for two hydrogen
atoms in a chain, how the electrons between them are shared is most of the
answer — § 1a's point, in numbers.

### 2.5 What another set of atoms would give — measured, for information

The set is the free atoms because they are the system the vibration was
described for (§ 0, *Which atoms*). The numbers below say how much the
strengths move when the same arithmetic sums the dipole over another set —
the junction's vibration (§ 0.3: 312 atoms, 20 free; light along z;
Hirshfeld), every number
from the run's stored charges by the arithmetic of § 2.1–2.3 summed over
each set, the free atoms' row `infrared_view`'s own:

| the set the dipole is summed over | atoms | 498 cm⁻¹ | 1040 cm⁻¹ | 1073 cm⁻¹ | 125 cm⁻¹ | 3071 cm⁻¹ | every mode |
|---|---|---|---|---|---|---|---|
| BDT | 12 | 26.8 | 29.1 | 6.1 | 2.0 | 0.15 | 74.5 |
| **the free atoms** | 20 | 3.1 | 4.0 | 0.03 | 29.3 | 28.2 | 103.2 |
| BDT and the Au within 5 Å of it | 36 | 0.2 | 1.1 | 2.9 | 5.9 | 56.9 | 122.2 |
| BDT and the Au within 11 Å of it | 188 | 9.0 | 2.3 | 12.5 | 1.9 | 68.6 | 149.4 |
| every atom of the cell | 312 | 9.5 | 4.2 | 13.9 | 1.6 | 54.8 | 144.2 |
| the held atoms alone | 292 | 23.4 | 0.0 | 15.1 | 44.7 | 4.4 | 180.8 |

(km/mol.) The strengths move with the set's edge — taking in more of the
gold changes them, up to the whole cell — and atoms that never move still
give a strength, from the charge induced on them (the held atoms' row).

**What the literature says** — references, not a verdict on any
calculation:

- For a molecule on one metal surface with vacuum above it, a measured
  infrared band follows the dipole change perpendicular to the surface, the
  metal's image response included [Greenler1966, Hoffmann1983];
  first-principles studies compute the infrared of adsorbates on metal slabs
  [Zaitsev2018, Zhou2021], a slab's dipole taken in a cell with a vacuum gap
  and a dipole correction [Bengtsson1999].
- The polarization of a cell periodic in every direction is defined for an
  insulator, through the geometric phase of its states [Resta1994,
  RestaVanderbilt2007]; a charge moving near conductors induces a current in
  them [Shockley1938, Ramo1939].
- A molecular junction's vibrations have been measured by Raman scattering
  together with its conduction [Ward2008]; which modes inelastic electron
  tunnelling shows is described by propensity rules [TroisiRatner2006,
  Paulsson2008].
- A dipole derivative splits into a charge term, a charge-flux term and a
  dipole-flux term; atomic charges alone carry the first two
  [HaidukeBruns2005].
- With atoms held, the modes are a partial Hessian's, an approximation
  assessed against the full Hessian [Vester2024].

---

## 3. Raman — the polarizability change along a mode (workflow step 3)

**What is measured.** Light scattered by a molecule comes back mostly at the
colour it came in, and a little of it shifted — by exactly the frequency of
one of the molecule's vibrations. That shifted light is the Raman spectrum:
one line per vibration.

**The idea.** Light's field shifts the electrons; the polarizability says how
easily. A mode is Raman-active when moving along it makes the electrons
easier or harder to shift — when the polarizability changes along the mode;
a mode that leaves it unchanged is *Raman-silent*, whatever else it does.
How strongly is the square of that change, $\partial\alpha/\partial Q$: the
polarizability at the atoms pushed slightly each way along the mode, the
difference of the two divided by the distance between them (a *finite
difference*, § 3.2).

**An example — carbon dioxide** (O=C=O). In its *symmetric* stretch both
oxygens move out together: the molecule swells and shrinks, its electron
cloud with it, so $\alpha$ changes — Raman-active — while its dipole stays
zero, invisible in the infrared. In its *antisymmetric* stretch one oxygen
moves in as the other moves out: $\alpha$ barely changes, but the dipole
does — infrared-active, Raman-silent. This is the textbook *mutual
exclusion* of a molecule with a centre of symmetry, and the SIESTA route
reproduces it, up to what the calculation's mesh leaves (§ 3.2b, § 7).

**Static, or at the laser — in plain words** *(the person, 2026-12-30:
"enhance the spectrum document with your explanation of the difference
between pyscf and siesta, particularly how the siesta calculate the raman")*.
The electrons answer light's field like a weight on springs: one spring for
each pair of a filled and an empty state, its natural frequency the pair's
gap. A field that holds still — a *static* field — shifts the cloud until the
springs balance it, and that shift per unit field is the *static*
polarizability. Light's field reverses about $10^{15}$ times a second. Driven
far below every gap, the cloud follows it almost as it would a steady push,
and the polarizability at the laser is nearly the static one; driven near
one gap, that pair swings far more (*pre-resonance*); at a gap the light is
absorbed (*resonance*). Off resonance no electron moves from one state to
another: the field mixes a little of each empty state into the filled ones,
each pair the more the nearer its gap lies to the laser's energy, and that
mixing is the cloud's change of shape. § 3.1 gives each pair's weight,
static and at the laser, and its table what that does at 633 nm.

**Why it matters for Raman.** A mode's Raman strength is how much the
polarizability changes along it (§ 3.2). A pair's weight at the laser is its
static one times $\Delta\varepsilon^2/(\Delta\varepsilon^2-(\hbar\omega_L)^2)$
(§ 3.1a, *Against the laser, the gap and the basis*):

| the nearest gap $\Delta\varepsilon$, a 532 nm laser ($\hbar\omega_L$ = 2.33 eV) | a pair's weight at the laser, against static | what it does to the modes |
|---|---|---|
| 6 eV — a colourless molecule | 1.18 | every mode about alike: the polarizability a little larger at the laser, its change along a mode more (the carried CO₂, its first absorption at 8.4 eV: at 633 nm $\alpha$ 5 % above static, its symmetric stretch's strength 24 %, § 3.1 and § 3.2a), yet alike enough between modes that which are active does not move |
| 2.5 eV — a coloured one | 7.6 | that pair takes over, and its change along a mode more still (its denominator squared in the derivative): the modes that move the atoms as that excitation distorts the molecule light up, the others do not. Here the laser is 0.17 eV from the gap, about one stretch's quantum — the edge of what the method holds (below) |

**The two engines, side by side** — the one table of the chapter's
comparison (§ 8a points here):

| | PySCF — a molecule on its own ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.6) | SIESTA — a junction, a crystal or a molecule in a box (§ 3 here) |
|---|---|---|
| $\alpha$ at one geometry | analytic, from the molecule's response to a steady field — **static**, no laser colour | from SIESTA's optical calculation: the absorption at every photon energy up to the cutoff, turned into $\alpha$ at the laser by Kramers–Kronig (§ 3.1, § 3.1a), and at zero colour beside it, shown, never judged |
| the laser | none: the same strengths at every laser | the person's, typed after the run, with no default ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2) |
| the field the electrons' own shift creates | included — the coupled-perturbed equations | left out — independent states (§ 3.3) |
| its change along a mode | each free atom pushed ±0.005 Å along x, y and z, the Cartesian changes projected on the modes | two optical calls for each mode on, the atoms pushed $\pm\delta Q$ along the mode itself; how far is the *Raman step* (§ 3.2) |
| what it stores | each mode's Raman **activity**, Å⁴/amu — averaged over every way the molecule could be turned, Placzek's $45a'^2+7\gamma'^2$ — and the full change of $\alpha$ | every call's absorption, in `<label>.optical.nc`; the strength is a view, computed when asked (§ 0.3) |
| what a person reads | the activity, in the result | each mode's Raman **strength** for light along **one direction**, fixed before the run, at the laser and broadening typed after it — a new laser is a new number in a second, no new calculation (§ 3.2a) |
| which modes | all of them | every mode's calls planned; those of the modes on run — the ones *Raman for* picks, unless the stage's weights turn a mode on or off, before the run or while it goes ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3) |
| where it holds | far from every absorption: a colourless molecule under a visible or near-infrared laser | pre-resonance included — the laser more than a vibration's energy and the width from a transition (§ 3.2a, *What the laser does not change*); beside a metal, the steadier of the two values, not shown to be the cell's (claim 4, § 8a) |

So PySCF's strengths are not wrong: they are the far-from-resonance values a
quantum-chemistry code reports by default, and they hold while the laser
lies well below the molecule's first absorption. Which case a calculation is
in: the laser's photon energy, $1239.842/\lambda\,[\mathrm{nm}]$ eV (§ 3.2a),
against the molecule's first excitation. On a SIESTA run of a molecule with
a gap the two strengths side by side say it — far from resonance, the ratios
between modes nearly the same in both. Beside a metal they say nothing of
resonance: the static value is not defined there (§ 3.1), and on the
junction it is about a million times the laser's from the gold's pairs at the
Fermi level alone (§ 3.2a). Neither engine's number is a measured intensity:
the laser's frequency factor and the temperature's are not applied
([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2).

**How SIESTA's Raman is made, step by step** — the math of each step in the
section it names:

1. **The structures.** For each mode, the structure pushed a small step each
   way along it, the *Raman step* (§ 3.2;
   [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1).
2. **SIESTA, at each structure.** It solves the electrons, then takes every
   pair of a filled and an empty state up to the cutoff (§ 3.1a) with how
   strongly light along $\hat e$ couples the two, each placed at its gap: the
   structure's absorption spectrum, $\varepsilon_2(\omega)$, which SIESTA
   writes as `<label>.EPSIMG` and the run keeps in `<label>.optical.nc`
   (§ 0.3, § 3.1).
3. **molbuilder, after the run.** It adds the pairs back up, each with its
   spring's weight at the laser's energy — the Kramers–Kronig integral,
   which is that pair sum line by line (§ 3.1a) — giving the polarizability at
   the laser, and at zero the static one (§ 3.2a).
4. **The strength.** The polarizabilities of the two pushed structures,
   their difference over the distance between them: $\partial\alpha/\partial
   Q$, its squared size the Raman strength (§ 3.2). A new laser weighs the
   same stored pairs again — a new number in a second, with no new
   calculation (§ 3.2a).

**The gap is the calculation's.** SIESTA's pairs are Kohn–Sham states, and a
Kohn–Sham gap is neither the optical gap a molecule absorbs at nor the
fundamental gap of ionization and affinity, which it is known to
underestimate [PerdewLevy1983, ShamSchluter1983]
([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 6):
how near resonance a laser sits in the run can differ from where it sits for
the molecule. On a molecule with a gap, where the strength at the laser and
the static one differ much, compare the laser with a measured absorption
spectrum of the molecule before reading the enhancement as the molecule's.

### 3.1 The static polarizability at one geometry, from SIESTA's own states

The polarizability is a property of the electrons at a geometry: how far
light of a given polarization would shift them. **It is computed from the
states SIESTA has already solved — no field is applied.**

**What "the optical calculation" is.** After SIESTA has solved the electrons
at a geometry it holds every occupied and every empty state. Its
`OpticalCalculation` option then computes, for each pair of an occupied and
an empty state, how strongly light polarized along $\hat e$ couples the two
(the dipole transition between them), and from those couplings the
structure's light-absorption spectrum, $\varepsilon_2(\omega)$. The static
polarizability is the same couplings, each weighted by one over the energy
between its two states — one integral over that spectrum (below).

```mermaid
flowchart LR
    OCC["an occupied state"] -->|"one pair: its coupling to light along ê, at the energy of its gap"| EMP["an empty state"]
    EMP --> E2["ε₂(ω): every pair's coupling, placed at its gap ħω — the absorption spectrum"]
    EMP --> AS["the static polarizability: the couplings weighted by one over the gap, summed"]
```

In the input it is:

```text
OpticalCalculation        true
Optical.PolarizationType  polarized
%block Optical.Vector
  0.0  0.0  1.0           # e, here along z
%endblock Optical.Vector
```

with `Optical.Mesh` (its k-points), `Optical.NumberOfBands` (all bands by
default) and `Optical.Energy.Maximum` (SIESTA's default 10 Ry; molbuilder
writes 20 eV, § 3.1c). In SIESTA's words:

- `OpticalCalculation true`, with `Optical.PolarizationType polarized` and
  `Optical.Vector` $\hat e$: the imaginary part of the dielectric function for
  a field along $\hat e$, $\varepsilon_{2,\hat e\hat e}(\omega)$, "using first
  order perturbation theory" from "the dipolar transition matrix elements
  between different eigenfunctions of the self-consistent Hamiltonian" —
  with the position operator only for a cell SIESTA judges an atom or a
  molecule and samples at Γ alone, and with the momentum operator
  otherwise: a junction, its atoms joined across the cell's boundary, takes
  the momentum formulation and needs `Optical.Mesh` (SIESTA 5.4.2 manual,
  `OpticalCalculation`; `Src/optical.F`). It covers the transitions between
  different states (interband) and is written to `<label>.EPSIMG`.
- The real part at any frequency is one integral of it — the
  Kramers–Kronig relation, its principal value taken:

  $$
  \varepsilon_{1,\hat e\hat e}(\omega) = 1 + \frac{2}{\pi}\,
  \mathrm{P}\!\int_0^{\infty}
  \frac{\omega'\,\varepsilon_{2,\hat e\hat e}(\omega')}{\omega'^2-\omega^2}\,d\omega' ,
  $$

  which at $\omega = 0$ is the static one,
  $1 + \frac{2}{\pi}\int_0^\infty \varepsilon_2(\omega')/\omega'\,d\omega'$.

**At the laser's frequency, the static value beside it.** In the pair sum of the optical calculation each pair of
states a gap $\Delta\varepsilon$ apart adds to $\alpha$ with the weight
$2/\Delta\varepsilon$ at $\omega = 0$ and
$2\Delta\varepsilon/(\Delta\varepsilon^2-\omega_L^2)$ at the laser's
$\omega_L$. For a 633 nm laser, $\hbar\omega_L$ = 1.96 eV:

| a pair | static weight | at the laser | what it means |
|---|---|---|---|
| the molecule's, a 3 eV gap | 0.67 | 1.16 | 1.7 times larger — the laser near enough to the gap to count (pre-resonance) |
| the gold's at the Fermi level, a 0.05 eV gap | 40 | −0.026 | from dominant to negligible |
| a gap equal to the laser's energy | — | very large | resonance Raman, a real effect the static number cannot show |

So the polarizability at the laser weighs the pairs as the light does: the
near-Fermi gold pairs shrink to almost nothing, the molecule's pairs near the
laser are enhanced, and the result moves with the laser as a measured
spectrum does — beside a metal the steadier value, not shown to be a
property of the cell (claim 4, § 8a). **The static value** — the far-from-resonance limit in which
the textbook Raman activity is defined [Porezag1996], independent of the
laser — is shown beside it, always; for a molecule with a gap it is
defined, and beside a metal it is not (below), which the reader judges with
the cell in view. (molbuilder's PySCF Raman
takes its static polarizability from coupled-perturbed theory, and its
result keeps the equilibrium's whole tensor, `equilibrium.polarizability_ang3`
in Å³ ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.6); this one comes from independent
states, § 3.3, so the two differ by construction.)

**The laser costs no calculation.** Each frame's optical calculation writes
the whole absorption spectrum $\varepsilon_2(\omega)$, up to
`Optical.Energy.Maximum`, in one run; the polarizability at zero or at any
laser is one integral over that saved spectrum, done after the run — so the
wavelength is entered afterwards, like the infrared's light direction, and
changed or compared on the same runs. It asks only a broadening above zero
(`Optical.Broaden`), which near a resonance is a setting to check, not a
constant. (The measured signal's laser and temperature factors are not
applied; molbuilder reports the strength, on both engines, § 3.2a.)

**The cutoff** — `Optical.Energy.Maximum`, the largest gap a pair of states
may have to be computed: where the integral comes from, what the cutoff
leaves out, how it compares with the laser and the basis, and what it costs,
§ 3.1a; measured on the junction and the small cells, § 3.1b; the default
and the tiers, § 3.1c; what a run's own cutoff still leaves out, read from
the run, § 3.1d.

The cell's polarizability along $\hat e$ at the frequency $\omega$, as a
polarizability volume:

$$
\alpha_{\hat e\hat e}(\omega) = \frac{V_{\mathrm{cell}}}{4\pi}\,
\bigl[\varepsilon_{1,\hat e\hat e}(\omega) - 1\bigr]
$$

(from $\mathbf P = \varepsilon_0(\varepsilon_r - 1)\mathbf E$, a dipole
$\mathbf P V_{\mathrm{cell}}$, divided by $4\pi\varepsilon_0$).

**This is the whole cell's polarizability**, the held gold's electrons in it,
and it is kept: what is reported from it, and why, is § 3.4.

**Beside a metal — what the published work says, and what one test showed.**
SIESTA's $\varepsilon_2$ keeps every pair of states more than
$10^{-3}$ Ry apart, each weighted by $f_i(1-f_j)$ — the lower state's
occupation times the upper's emptiness (`Src/optical.F`), no emission
term — and its momentum element divided by the gap (`Src/transition_rate.F`,
`Src/optical.F`). A metal's response within one band, the free-electron
(Drude) part, is not in it: SIESTA reports its plasma frequency apart, in
the `.EPSIMG` header, counted over the states within the broadening of the
Fermi level and printed to four decimals in Ha² — so a coarse k-point grid counts
none, and reads 0. `Optical.Broaden` 0, SIESTA's default, makes its
frequency step zero (`dw = smooth/10`, `Src/optical.F`).

- **The static polarizability of a cell holding a periodic metal does not
  exist**: the free-electron part diverges as $\omega\to0$ [Prandini2019].
  What SIESTA's spectrum gives at $\omega = 0$ is the remainder, set by the
  near-Fermi pairs the k-point grid and the broadening happen to keep; no published
  method uses it.
- **The derivative at the laser's frequency, with a finite broadening, is
  the published object** — for molecules with a lifetime broadening
  [Jensen2005a, Jensen2005b], for solids [Gillet2013, Taghizadeh2020]: about
  0.1–0.2 eV, at least the spacing between the discrete transitions
  [Gillet2013]; near a resonance the value scales strongly with it
  [Saikin2009]. A metal's near-Fermi pairs weigh almost nothing at a laser
  (the table above).
- **A molecule on or between metal, as others compute it**:
  - a metal cluster and time-dependent theory, static or at the laser
    [Zhao2006, Aikens2006, Saikin2009];
  - a periodic slab with a static field along the surface normal, the
    modes those of the molecule and its S-bonded gold, the other gold
    infinitely heavy — the held-set choice molbuilder's vibration makes —
    and the component along the normal alone [Zayak2011];
  - junction theory that projects the polarizability on the molecule
    [Galperin2008].

  **None differentiates the independent-state dielectric function of a
  periodic metal–molecule–metal cell**, molbuilder's route: it is untested
  in the literature.
- **What is compared with experiment** is the ratio between the molecule's
  modes: a junction's or a surface's measured Raman is dominated by the
  field enhancement of the metal's gap, which no small cell holds
  [Zhao2006, Ward2007], and the absolute values of the cell's derivative
  depend on the binding site [Zayak2011].
- **k-points**: a Raman derivative converges far more slowly with the k-point grid
  than $\varepsilon$ itself [Gillet2013], and a metal's optics needs dense
  k-point grids [Prandini2019]; no published test of a molecule-on-metal
  derivative's convergence was found.
- **A free atom that is part of the metal** — measured on a hydrogen
  chain whose two free atoms are links of the chain (§ 7): at the
  equilibrium the chain's one band gives no interband pair, $\alpha\approx0$;
  either displacement opens a gap at the Fermi level, so $\alpha$ jumps to a
  finite value at $+\delta Q$ and $-\delta Q$ alike — not a smooth function
  of the displacement, its central difference a remainder — as a half-filled
  chain's dimerization does [Heeger1988]. Widening the broadening from 0.027
  to 0.1 eV moved the static $\alpha$ by 48 % on a 1×1×8 optical k-point grid and the
  value at 633 nm by 3 %. In a junction the free gold beside the anchors is
  where this can enter, the static value first.

**Computed by** — `molbuilder.postprocess.raman_view(path, excitation_nm=,
broaden_ev=None, relative_threshold=None)`, from the optical calls' data file
beside the result (`<label>.optical.nc`): the equilibrium frame's
polarizability along $\hat e$, static (`alpha_static_a3`) and at the laser
(`alpha_laser_real_a3`, `alpha_laser_imag_a3`), in Å³; the photon energy, the
broadening it was taken at — the run's own when unsaid, never narrower — and
the cell's volume $V_{\mathrm{cell}}$. On the carried CO₂ in its 10 Å box:

```python
>>> from molbuilder.postprocess import raman_view
>>> rv = raman_view(run, excitation_nm=633)     # light along z, the run's own broadening
>>> round(rv.photon_energy_ev, 5), round(rv.broaden_ev, 4), rv.direction_name, round(rv.cell_volume_a3, 1)
(1.95868, 0.027, 'z', 1000.0)
>>> round(rv.alpha_static_a3, 3), round(rv.alpha_laser_real_a3, 3), rv.alpha_laser_imag_a3
(8.626, 9.09, 0.0)
```

The laser lies far below CO₂'s first transition, so its polarizability along
the molecule's axis moves only 5 % from the static value, and the imaginary
part — the absorption at the laser itself — is zero.

### 3.1a What the cutoff leaves out — where the integral comes from

**One pair, one line.** In the independent-state picture (§ 3.3) light of
photon energy $\hbar\omega$ lifts an electron from a filled state $i$ to an
empty state $j$ only when $\hbar\omega$ equals their gap,
$\Delta\varepsilon_{ij} = \varepsilon_j - \varepsilon_i$. How strongly is
the pair's **oscillator strength**, $f_{ij} \ge 0$: its coupling to light
along $\hat e$ (§ 3.1) times its gap,
$f_{ij} = 2\,\Delta\varepsilon_{ij}\,\lvert\langle j\rvert\hat e\cdot\mathbf r\lvert i\rangle\rvert^2$
per electron in atomic units — one electron's strengths sum to one (the
f-sum rule). The absorption spectrum is these lines, each at its gap, spread
by SIESTA's Gaussian (`Optical.Broaden`):

$$
\varepsilon_2(\omega) = \frac{2\pi^2}{V}\sum_{i\ \mathrm{filled}}\
\sum_{j\ \mathrm{empty}} \frac{f_{ij}}{\Delta\varepsilon_{ij}}\,
\delta(\omega-\Delta\varepsilon_{ij})
$$

(atomic units, $V$ the cell's volume; each pair weighted by its states'
occupations, § 3.1, *Beside a metal*).

**Two routes to the polarizability, one sum.**

- *From the states.* A weak field mixes each filled state with the empty
  ones (second-order perturbation theory); the dipole it induces is the sum
  over states — each pair an oscillator at its gap:

  $$
  \alpha_{\hat e\hat e}(\omega) = \sum_{i\ \mathrm{filled}}\
  \sum_{j\ \mathrm{empty}} \frac{f_{ij}}{\Delta\varepsilon_{ij}^2-\omega^2} .
  $$

- *From the spectrum.* The electrons cannot answer a field before it
  arrives; that alone ties the real part of the response at every frequency
  to the whole absorption spectrum — the Kramers–Kronig relation of § 3.1.
  One line of the spectrum put into it,

  $$
  \frac{2}{\pi}\int_0^{\infty}\frac{\omega'}{\omega'^2-\omega^2}\,
  \frac{2\pi^2}{V}\,\frac{f}{\Delta\varepsilon}\,
  \delta(\omega'-\Delta\varepsilon)\,d\omega'
  = \frac{4\pi}{V}\,\frac{f}{\Delta\varepsilon^2-\omega^2} ,
  $$

  is that pair's term, once $\alpha = \frac{V}{4\pi}(\varepsilon_1-1)$
  (§ 3.1).

So **molbuilder's integral over the saved spectrum is the pair sum**, line
by line — taken after the run, at any laser.

```mermaid
flowchart LR
    P["every filled × empty pair<br/>with its gap up to the cutoff"] -->|"SIESTA, in the run:<br/>one pass over all orbitals per pair — the cost"| E2["ε₂(ω): each pair a line at its gap<br/>(&lt;label&gt;.EPSIMG)"]
    E2 -->|"molbuilder, after the run:<br/>Kramers–Kronig, at any laser"| A["α(ω) = Σ f / (Δε² − ω²)"]
    A -->|"at +δQ and −δQ"| R["∂α/∂Q, the Raman strength (§ 3.2)"]
```

**What one pair weighs.** Per unit of strength a pair weighs
$1/(\Delta\varepsilon^2-\omega^2)$ — per unit of its coupling, as § 3.1's
table counts it, $2\Delta\varepsilon/(\Delta\varepsilon^2-\omega^2)$:

- static ($\omega = 0$): $1/\Delta\varepsilon^2$ — a pair at 40 eV counts a
  four-hundredth of one at 2 eV of the same strength;
- at a laser $\omega_L$: against (negative) for a pair below the laser's
  energy, very large near it — resonance — and far above it about
  $1/\Delta\varepsilon^2$ again: **a pair far above the laser weighs alike at
  every laser**.

![What one pair of states weighs in the polarizability, static and at 633 nm, against its gap](img/vibrational-optical-response/pair-weight.svg)

**What the cutoff does.** `Optical.Energy.Maximum` is the top of the
photon-energy axis the calculation runs on — not a field, and not an energy
given to the molecule: no field is applied (§ 3.1). A pair whose gap lies
more than two broadenings above it is skipped — SIESTA computes no coupling
for it (`Src/transition_rate.F`) — and the spectrum is written up to it. So
the integral ends there, and **a run with a lower cutoff gives what the full
run's spectrum gives cut at that energy**: the same pairs below it, with the
same couplings. What any lower cutoff would give is read from a finished
run's `.EPSIMG` files, with no new calculation: `postprocess.raman_view`'s
`cut_ev` cuts the run's spectra there (`spectra.raman.raman_view`;
[`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2). The one
difference is the tails, below the
cutoff, of the pairs just above it: SIESTA spreads each pair over ±20
broadenings (`Src/optical.F`), at most about 0.2 % of such a pair.

**What it touches, and what it does not.** The frequencies, the modes and
the infrared come from the force-constant run — its forces and its charges
(§ 2.2) — before any optical point. The cutoff enters only the optical
points: it moves the polarizability and the Raman strengths, and nothing
else.

**Against the laser, the gap and the basis.** 1 Ry = 13.606 eV: 3 Ry is
40.8 eV, 1.5 Ry 20.4 eV, 0.75 Ry 10.2 eV.

- **The laser.** Raman lasers lie at about 1.2–3 eV (1064 nm is 1.17 eV,
  785 nm 1.58 eV, 633 nm 1.96 eV, 532 nm 2.33 eV, 405 nm 3.06 eV). At the
  laser a pair weighs $\Delta\varepsilon^2/(\Delta\varepsilon^2-\omega_L^2)$
  times its static weight: 4/3 at twice the laser's energy, 9/8 at three
  times, 1.04 at five. So a cutoff near the laser leaves out pairs whose
  weight still depends on the laser, and its error differs from laser to
  laser: twice the laser's energy is too near — cut at 4 eV, the junction's
  α at 633 nm is 23 % off; cut at 3 eV, its α at 785 nm 14 % (the figure
  below).
- **The gap.** A molecule's pairs start at its gap — its Kohn–Sham
  HOMO–LUMO gap, the energy between its highest filled state and its
  lowest empty one; below it there is nothing to absorb, and the pairs
  just above it are the ones α is mostly made of — so for a
  molecule the cutoff is set against the gap, read free from the run's own
  states (`<label>.EIG`; what it is and where molbuilder reads it,
  [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 6). The carried CO₂
  first absorbs light along $z$ at 8.4 eV: against the same run computed to 3 Ry, its
  symmetric stretch's Raman change at 633 nm is 18 % off cut at 10.2 eV and
  0.35 % off at 20.4 eV. A junction has no gap — the gold's states run through the
  Fermi level — so there the laser and the basis set the scale.
- **The basis.** A localized basis has no continuum: a DZP basis describes
  optical properties reasonably below about 10 eV, a more complete one to
  about 20 eV [SiestaOptical2021], and its empty states far above are
  artefacts of the confined orbitals — on CO₂'s DZP basis the highest empty
  state lies 116 eV above $E_F$, on the junction's 138 eV. Pairs
  reaching them add no accuracy.

**What it costs.** Each pair is one pass over every pair of orbitals of the
cell — for each pair of states SIESTA sums the orbitals on its rank against
all the cell's orbitals (`Src/transition_rate.F`) — so the optical step's
time is the number of pairs it computes, times a fixed cost per pair. And
the pairs crowd at large gaps: a deep filled state and a high empty one can
be picked in far more ways than two states near the Fermi level.

### 3.1b Measured on the junction and the small cells

**On a gold–BDT–gold junction** — the 2026-12-05 run (§ 0.3): 312 atoms,
5,824 orbitals, at Γ (2,870 filled and 2,954 empty states, 300 K). Its
equilibrium point's optical call at 3 Ry took **8.1 h on 16 ranks**, its SCF
under a minute of it. Its pairs counted from its `.EIG` by SIESTA's own rule
(`Src/transition_rate.F`: the lower state filled and the upper one empty by
their 300 K occupations — so states within about 0.6 eV of the Fermi level
count on both sides), its polarizability volume read from its `.EPSIMG`
through molbuilder's own integral, the spectrum cut at each energy:

| cutoff | pairs computed | time, 16 ranks | α static (Å³) | α at 633 nm (Å³) | α at 785 nm (Å³) |
|---|---|---|---|---|---|
| 3 eV | 28,130 (0.8 %) | about 5 min | 228,119 | −8,837 | −15,995 |
| 5 eV | 113,783 (3.4 %) | about 18 min | 228,928 | −7,764 | −15,034 |
| 10 eV | 482,065 (14.6 %) | about 1.2 h | 229,617 | −7,005 | −14,301 |
| 15 eV | 937,680 (28.3 %) | about 2.3 h | 229,811 | −6,805 | −14,103 |
| 20 eV | 1,393,492 (42.1 %) | about 3.4 h | 229,869 | −6,747 | −14,045 |
| 40.8 eV (3 Ry, the run's) | 3,311,801 | 8.1 h, measured | 229,900 | −6,715 | −14,013 |

The times under 3 Ry are estimated: the run's time spent on pairs times
their share, plus about a minute the call spends outside them (its setup and
its SCF). Its α is read at the run's own broadening, 0.027 eV, and the
laser columns give α's real part *(source needed: neither is recorded with the numbers,
`scripts/science_figures.py` `_JUNCTION_CUTS`)*; read at 0.1 eV, the static
value is 150,045 Å³ (§ 3.2a) — the broadening moves the static value most.

![A 312-atom gold–BDT–gold junction: the pairs computed up to each cutoff, and the polarizability each cutoff leaves out](img/vibrational-optical-response/junction-cutoff.svg)

**What the table says.**

- **Most pairs are where the polarizability is not**: 85 % of the pairs lie
  above 10 eV, and together they add 283 Å³ to the static α — 0.12 %.
- **The part left out is the same at every laser**: from 40.8 to 10 eV,
  283 Å³ static, 290 at 633 nm, 288 at 785 nm — the pairs it drops lie far
  above any laser (the weight above).
- **Its share depends on what it is measured against**: at a laser this
  cell's α is a small net — the pairs below the laser's energy weigh
  against, those above for — so about the same amount is 4.3 % of the value
  at 633 nm, 2.1 % at 785 nm and 0.12 % of the static.
- **Under about 6 eV** the cutoff nears the lasers, and the part left out grows
  fast and differently at each.

**How fast the part left out falls — a power of the cutoff, not an
exponential.** Above a cutoff $W$ the part left out is
$\sum_{\Delta\varepsilon>W} f/(\Delta\varepsilon^2-\omega^2)$. Each pair
weighs one over its gap squared, but the pairs grow with the gap — on the
junction about 48 thousand per eV below 10 eV, 106 thousand per eV between
30 and 41 eV. Were the strength per eV constant above $W$, the part left out
would fall as $1/W$; it falls faster as the strength thins out: on the
junction each doubling of the cutoff cuts it about 3.5 times from 5 to 10 eV
and 9 times from 10 to 20 eV, alike at every laser. Nothing falls
exponentially, so a cutoff at twice the laser's energy leaves a large part
out (above).

On the small cells, read through molbuilder's own reader and its
Kramers–Kronig integral (`spectra.raman.eps1_minus_one`), the spectrum cut at
each energy against the full 10 Ry:

| | where the spectrum ends | cut at 2 Ry | 3 Ry (41 eV) | 5 Ry (68 eV) |
|---|---|---|---|---|
| CO₂, $\alpha$ at 633 nm | 126 eV | −6.4 % | −1.1 % | −0.12 % |
| CO₂, $\partial\alpha/\partial Q$, 1250 cm⁻¹, at 633 nm | — | +0.05 % | −0.34 % | −0.06 % |
| a toy junction (H, periodic), $\partial\alpha/\partial Q$, 2548 cm⁻¹ | 34 eV | +0.17 % | 0.00 % | 0.00 % |
| H₂, $\alpha$ at 633 nm | 65 eV | −0.05 % | −0.05 % | 0.00 % |

The static values move the same way. The small cells' Raman derivatives
measured within 0.34 % of 10 Ry at 3 Ry, and in CO₂ half the pairs SIESTA
computes at 10 Ry lie between 41 and 136 eV (from its eigenvalues,
`<label>.EIG`). CO₂'s row is its 1250 cm⁻¹ mode, of CO₂ at 10 Ry (§ 0.3):
in every CO₂ this chapter names, 1250 cm⁻¹ is the antisymmetric stretch,
Raman-inactive, its derivative a leftover (§ 3.2b) — so for CO₂'s active
stretch the measure is the carried CO₂ computed to 3 Ry (§ 3.1a, *The gap*).

### 3.1c The default and the tiers

**A ladder of cutoffs — the SIESTA vibration's tiers, coarse, medium, tight — on the junction:**

| tier | cutoff | a point, 16 ranks | the run's 25 modes (51 points) | α off at 633 nm | at 785 nm |
|---|---|---|---|---|---|
| coarse | 5 eV | about 18 min | about 15 h | 15.6 % | 7.3 % |
| medium | 10 eV | about 1.2 h | about 2.5 days | 4.3 % | 2.1 % |
| tight | 20 eV | about 3.4 h | about 7 days | 0.5 % | 0.2 % |
| the run's | 40.8 eV (3 Ry) | 8.1 h, measured | about 17 days | — | — |

The times are estimated as in § 3.1b, the run's measured point times the
share of its pairs, and the days 51 such points. Each tier's error here is
α's; how far it moves the Raman strengths — and whether the coarse tier
ranks the modes as the tight one does — is read from the run itself
(§ 3.1d). Which tier a stage on a molecule takes, set against its gap, and
the settings each tier writes are
[`engines/vibration.md`](?doc=engines/vibration.md) § 3.1's.

**molbuilder writes 20 eV, the tight tier** *(the person, 2026-12-06: the
default "20 eV, the tight step")*: the Raman change CO₂'s active stretch is
taken from moves 0.35 % between 20.4 and 40.8 eV, and the junction's α at
633 nm 0.5 % between 20 and 40.8 eV, far inside what the method's own
approximations (independent states, no local field, a DZP basis) leave — a
DZP basis describes optical properties below about 10 eV and a fuller one to
about 20 eV, and the pairs above add the basis's artefacts — while the
junction's point takes about 3.4 h where 40.8 eV took 8.1 h. **α itself
moves more than the Raman change** (§ 3.1d). A person lowers the cutoff for
a large cell after checking a few modes' strengths at two cutoffs — the
medium and coarse tiers — and raises it for a basis with many more empty
states, or to check a result against it.

### 3.1d Reading the estimate — what a run's own cutoff still leaves out

**The Raman strength is a difference — and its error is read from the run
itself.** A mode's strength is the square of α's change between
$+\delta Q$ and $-\delta Q$, per step (§ 3.2). The cutoff leaves out the far
pairs' part at both pushes; what reaches the strength is only how much that
part *changes* between them, which the tables of § 3.1b cannot show — and it
is often much smaller than the part itself: cut at about 20 eV, CO₂'s α at
633 nm is 5.6 % off, its symmetric stretch's Raman change at 633 nm 0.35 %.

Since a lower cutoff gives the run's spectrum cut there, each mode's
strength can be recomputed from the run's own spectra cut at half its
cutoff, with no new calculation — the data file, `<label>.optical.nc`,
keeps every frame's spectrum. How much it moves estimates what the cutoff
still leaves out:

- **for α it is a bound** where the part left out shrinks at least twofold
  per doubling of the cutoff, as on the junction (§ 3.1b): the move from
  half the cutoff to the cutoff is then at least what lies above;
- **for a strength it is an estimate of the size, not a bound**: a strength
  need not settle smoothly — CO₂'s symmetric stretch's Raman change at
  633 nm, 18 % off at 10.2 eV and 0.35 % at 20.4 eV on the carried CO₂
  computed to 3 Ry (§ 3.1a, *The gap*), changes the sign of its error
  between (its strength, the square, about twice as far off);
- **a line moves between the two pushes, and a cutoff that falls between its
  two places counts it at one push alone**: among the lines of the same
  3 Ry run, one sits at 26.32 eV at $+\delta Q$ and 26.24 eV at
  $-\delta Q$, one at 27.65 and 28.23 eV, one at 29.10 and 30.49 eV, one at
  30.16 and 30.87 eV. So CO₂'s stretch's Raman change at 633 nm, 0.34–0.35 % off at every cutoff from 19.5 to 27.5 eV
  clear of the first, swings to −0.8 % cut at 26.28 eV, and is 8.4 % off cut
  at 28.0 eV and 13.7 % at 30.3 eV. A run at such a cutoff does the
  same — SIESTA keeps the pair at one push and skips it at the other — so a
  cutoff, and the estimate's half of it, are read where neither falls on a
  moving line: one mode's strength over a few nearby cutoffs shows it;
- **on a mode whose strength is a leftover** (§ 3.2b) the move means
  nothing.

**Where the estimate says something** *(the person's decision, 2026-12-09)*:
read at three cuts, 0.45, 0.50 and 0.55 of the cutoff, the largest move
taken — one cut landing on a line that moves between the two pushes misleads
(above) — and **only where all three cuts lie above the molecule's gap and
above twice the laser's photon energy**: below either, the pairs a cut drops
weigh most (*the gap* and *the laser*, § 3.1a), and the move says nothing of
what the cutoff leaves out — a cut at or below the gap removes the very
pairs α is made of, so the strength moves because the cut broke it, not
because the cutoff left something out; there the table of
[`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 5 says why.

molbuilder's view computes it from the run's data file
(`spectra.raman.cut_estimate`): the same Raman view with every frame's
spectrum cut at each of the three energies (`postprocess.raman_view`'s
`cut_ev`), shown in the Results tab's table across a calculation's stages and
by `postprocess.raman_stages`.

**The f-sum in the `.EPSIMG` header reads lower under a cutoff, by
design**: it weighs each pair by its energy, so the pairs the cutoff drops
are the ones it counts most — CO₂'s, 0.92 at 10 Ry, is 76 % of that within
3 Ry — and it is not a check of $\alpha$; the check of the range is how far
the Raman derivative moves when the cutoff is raised.

### 3.2 Its change along a mode, and the Raman strength

**What the Raman calculation asks, and what it takes itself:**

- **The step is one of two rules, the person's choice before the run, and
  stated in the result either way.** Every free atom is moved by
  $\pm\delta Q_\nu\,\mathbf L_k^{(\nu)}$, and the rule — *Raman step* —
  gives $\delta Q_\nu$: **the force-constant displacement**, which moves
  every mode's most-moving atom by the force-constant run's own step
  $\delta$; or **a fraction $f$ of each mode's zero-point amplitude**
  $Q_{\mathrm{zp},\nu}$ (§ 4), the default at $f = ½$, every mode pushed
  the same share of its own zero-point motion. The two rules' formulas and defaults, what an
  imaginary mode takes, and why there are two are the contract's
  ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1,
  *The Raman step*); how far each pushes, and the two errors a step trades,
  are § 3.2b below. The step is not a frame set's spread, which is the
  motion to average over (§ 4), and its averaging weights do not enter.
- **The derivative is taken along the mode itself.** Two optical calls per
  mode, at $\pm\delta Q_\nu$ along its whole pattern — not the Cartesian
  derivatives of $\alpha$ projected onto the modes, as PySCF's Raman and
  both engines' infrared are (§ 2.2, `molbuilder.vibration.projected_on_mode`).
  The Cartesian route would need $6\,n_{\mathrm{free}}$ optical calls before
  any mode is read; along the mode, $2N$ for the $N$ modes chosen.
- **The modes are the person's; the equilibrium is shared.** The optical
  phase plans every mode's two displaced geometries and runs those of the
  modes on — those *Raman for* picks, every mode or those in a frequency
  range, unless the stage's weights turn a mode on or off, before the run or
  while it goes ([`engines/vibration.md`](?doc=engines/vibration.md) § 3.1;
  [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3) — and the undisplaced geometry once: $1 + 2N$ runs for the
  $N$ modes on (§ 5.1).
- **No mode is skipped for its symmetry** *(the person, 2026-12-24,
  accepting the recommendation)*: molbuilder finds no point group, and such
  a skip would save nothing on a junction, which has little or no symmetry
  — there *Raman for*'s frequency range is the cost control; on a molecule
  a first stage at a coarse tier shows its near-zero modes cheaply
  ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3), and a
  forbidden mode's leftover is read by the verdict (§ 3.2b).
- **The light's direction: z by default, another chosen before the run.** One
  optical run gives one direction's entry of the polarizability's change; any
  direction after the run would need the whole table — six optical runs a
  geometry — which molbuilder does not compute. The infrared, by contrast,
  takes any direction after the run at no cost (§ 2.3). **One direction
  fixed before the run, by decision** *(the person, 2026-12-24, accepting
  the recommendation)*: the whole table would cost about 12 h a geometry on
  the gold–BDT–gold junction, six calls of about two hours each on the
  junction's Raman run (its cutoff and ranks not recorded, § 0.3; § 5.1;
  at the default 20 eV, the 2026-12-05 run's point takes about 3.4 h on 16
  ranks, § 3.1b), and
  a junction's light direction is the experiment's, known before the run.
- **The settings the runs read are declared** — the optical keywords and
  *Compute IR*'s charges alike shown on Task setup and in each deck's
  provenance, as every input is ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 9 (*The settings*)).

Each geometry is one SIESTA single point with the optical calculation in
its input — a call of the vibration run's optical phase (§ 5).

```mermaid
flowchart LR
    M["frame 2: every free atom moved by −δQ·L, its most-moving atom by δQ·max|L| (δ under the force-constant step)"] --> RM["one SIESTA run: α(−δQ)"]
    Z["frame 0: the equilibrium, as relaxed"] --> R0["one SIESTA run: α(0), the equilibrium polarizability"]
    P["frame 1: every free atom moved by +δQ·L"] --> RP["one SIESTA run: α(+δQ)"]
    RM --> D["∂α/∂Q ≈ [α(+δQ) − α(−δQ)] / 2δQ"]
    RP --> D
    D --> R["R_ν(ê) = |∂α_êê/∂Q_ν|²"]
```

$$
\frac{\partial\alpha_{\hat e\hat e}}{\partial Q_\nu}
\approx \frac{\alpha_{\hat e\hat e}(+\delta Q) - \alpha_{\hat e\hat e}(-\delta Q)}{2\,\delta Q},
\qquad
R_\nu(\hat e) = \Bigl\lvert\frac{\partial\alpha_{\hat e\hat e}}{\partial Q_\nu}\Bigr\rvert^{2}
\quad[\text{Å}^4/\mathrm{amu}] ,
$$

the squared modulus of a complex change at a laser (§ 3.2a, step 4).

$R_\nu(\hat e)$ is the Raman strength for light polarized along $\hat e$,
incoming and scattered. The textbook Raman activity, Placzek's
$45a'^2 + 7\gamma'^2$ [Porezag1996] — $a'$ the change of the
polarizability's mean along the mode, $\gamma'$ of its anisotropy, both
defined in [`science/normal-modes.md`](?doc=science/normal-modes.md) § 4a.1 — is a
tumbling molecule's, averaged over orientations and summed over both
scattered polarizations. The same $\hat e\hat e$ component, averaged over
orientations, is $\langle\alpha'^{\,2}_{\hat e\hat e}\rangle =
(45a'^2 + 4\gamma'^2)/45$ (checked by sampling random rotations of a random
tensor): related, not the same number — and the engines differ besides in
theory (independent states against coupled-perturbed) and in colour (the
laser against static), so the two are not compared like for like; no
molecule has been run on both (§ 7, *Not compared*; claim 10, § 8a).

**Reported**: for each chosen mode, $R_\nu(\hat e)$ from the whole cell's
change (§ 3.4), $R_\nu(\hat e)/\max_{\nu'}R_{\nu'}(\hat e)$, whether it is
Raman-active by the relative rule and the cut that rule took (§ 3.2b), its
$\delta Q_\nu$ and how far that moves its most-moving atom; the step's rule
and $f$ or $\delta$, once. Frame 0's $\alpha$ is the equilibrium
polarizability, the same for every mode, reported once.

**Computed by** — the view's `step` (the rule and $f$), `delta_ang`
($\delta$) and `step_words`, and each mode's `dq_amu12_ang` ($\delta Q_\nu$)
and `largest_move_ang`; the rule itself, for any mode, by
`molbuilder.postprocess.raman_step_q(rule, mode_rows, delta_ang=,
frequency_cm1=, has_imag=, zero_point_fraction=)` — `(δQ, the rule it
took)` — its words by `raman_step_words`, the two rules' names
`RAMAN_STEPS`. On the carried CO₂, run at half the zero-point amplitude, with
what the force-constant step would have pushed beside it:

```python
>>> from molbuilder.postprocess import vibration, raman_step_q
>>> rv.step, rv.step_words
({'rule': 'zero_point_fraction', 'zero_point_fraction': 0.5}, "half of each mode's zero-point amplitude")
>>> v = vibration(run)
>>> for m in v.modes:
...     L = m.eigenvector_canonical_over_atoms_per_amu12
...     fc, _ = raman_step_q("force_constant_step", L, delta_ang=rv.delta_ang, frequency_cm1=m.frequency_cm1, has_imag=m.has_imag)
...     zp, _ = raman_step_q("zero_point_fraction", L, delta_ang=rv.delta_ang, frequency_cm1=m.frequency_cm1, has_imag=m.has_imag, zero_point_fraction=0.5)
...     r = rv.modes[m.index_1based - 1]
...     print(m.index_1based, round(r.dq_amu12_ang, 4), round(r.largest_move_ang, 5), "| rules:", round(fc, 4), round(zp, 4))
...
1 0.1139 0.02014 | rules: 0.1197 0.1139
2 0.1139 0.02014 | rules: 0.1197 0.1139
3 0.0582 0.01031 | rules: 0.1195 0.0582
4 0.0568 0.01006 | rules: 0.1195 0.0568
```

Under half the zero-point amplitude, the run's step, the bends are pushed
about as far as the force-constant step would push them and the two stiff
stretches half as far; the force-constant step would move every mode's
most-moving atom the same 0.02117 Å. The two rules' names, and the words an
imaginary mode gets, are the contract's session
([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1, *From a
script*); the pushes of both carried runs under both rules, with what each
costs, are § 3.2b's (*How far each rule pushes*).

**On the toy junction of § 2.4**, the step would be
$\delta Q$ = 0.0301 amu½·Å for both real modes under the
force-constant displacement (each free atom carries $\lvert\mathbf L\rvert$ =
0.7043 amu⁻½), and 0.0456 and 0.0407 amu½·Å for modes 5 and 6 at
half their zero-point amplitudes; no Raman number is given here: the hydrogen
chain's free atoms are links of its metal, which the derivative cannot
follow (§ 3.1, § 7).

### 3.2a From a laser wavelength to a Raman strength — the steps

**A new wavelength costs no calculation** (§ 3.1): every step reads the absorption
spectra the run already stored (`<label>.optical.nc`, one file holding each geometry's spectrum), so
a laser changed on the page is a new number in a second
([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2 (*Raman, presented*)).

1. **The wavelength as a photon energy**:

   $$
   \hbar\omega_L\,[\mathrm{eV}] = \frac{1239.842}{\lambda\,[\mathrm{nm}]}
   $$

   | laser | $\hbar\omega_L$ |
   |---|---|
   | 532 nm | 2.331 eV |
   | 633 nm | 1.959 eV |
   | 785 nm | 1.579 eV |

2. **Each geometry's spectrum smoothed to the broadening asked** — the run
   spread every transition as a Gaussian of its own width
   $\sigma_{\mathrm{run}}$, `Optical.Broaden` (SIESTA 5.4.2 `Src/optical.F`:
   each transition is spread as
   $e^{-((\Delta\varepsilon-\omega)/s)^2}/(\sqrt\pi\,s)$, $s$ =
   `Optical.Broaden`; its full width at half maximum about $1.665\,s$);
   a wider $\sigma$ is one more Gaussian of
   $\sqrt{\sigma^2-\sigma_{\mathrm{run}}^2}$ — exact for a transition a few
   widths above zero, not below: SIESTA keeps only the part of each line
   above zero (`Src/optical.F`), so a line within a few widths of zero — a
   metal's near-Fermi pairs — keeps less weight widened after the run than a
   run at the wider width would. The laser does not enter here.
3. **The real part at the laser's energy**, by Kramers–Kronig (§ 3.1):

   $$
   \varepsilon_1(\omega_L) - 1 = \frac{2}{\pi}\,
   \mathrm{P}\!\int_0^{E_{\max}}
   \frac{\omega'\,\varepsilon_2(\omega')}{\omega'^2-\omega_L^2}\,d\omega' .
   $$

   This is where the laser acts: a transition whose energy is near
   $\hbar\omega_L$ weighs heavily (pre-resonance), one far below it almost
   nothing; $\omega_L = 0$ gives the static value shown beside.
4. **The polarizability at the laser**, complex:
   $\alpha_{\hat e\hat e}(\omega_L) = \frac{V_{\mathrm{cell}}}{4\pi}\,[\varepsilon(\omega_L)-1]$
   in Å³ — its real part $\frac{V_{\mathrm{cell}}}{4\pi}[\varepsilon_1(\omega_L)-1]$, its
   imaginary part $\frac{V_{\mathrm{cell}}}{4\pi}\,\varepsilon_2(\omega_L)$, the absorption at
   the laser itself. Off any transition the imaginary part is zero; near
   one, and in a cell holding metal, it is not, and the Raman tensor is the
   complex susceptibility's change [Gillet2013].
5. **Its change along each mode**, both sides at the same $\omega_L$:

   $$
   \frac{\partial\alpha_{\hat e\hat e}}{\partial Q_\nu}(\omega_L) =
   \frac{\alpha_{\hat e\hat e}(+\delta Q;\,\omega_L) - \alpha_{\hat e\hat e}(-\delta Q;\,\omega_L)}{2\,\delta Q}
   $$

6. **The strength** $R_\nu(\hat e;\omega_L) = \bigl\lvert\partial\alpha_{\hat e\hat e}/\partial Q_\nu\bigr\rvert^2$
   in Å⁴/amu — the real part's change squared plus the imaginary part's —
   ranked against the strongest real mode and judged by the verdict's rule
   (§ 3.2b); the static strength beside it gets no verdict.

**Computed by** — the view at the wavelength asked: each mode's
`strength_laser_a4_amu` and `strength_static_a4_amu`, the change itself
(`dalpha_dq_laser_real_a2_per_amu12`, `dalpha_dq_laser_imag_a2_per_amu12`,
`dalpha_dq_static_a2_per_amu12`), `relative`, `raman_active` and `state` —
`finished`, or which side is not, and why. On the carried CO₂ at 633 nm:

```python
>>> for m in rv.modes:
...     print(m.index_1based, round(m.frequency_cm1, 1), f"{m.strength_laser_a4_amu:.3g}", f"{m.strength_static_a4_amu:.3g}", f"{m.relative:.2g}", m.raman_active, m.state)
...
1 324.7 7.08e-18 5.03e-18 1.6e-19 False finished
2 324.7 6.63e-16 5.37e-16 1.5e-17 False finished
3 1244.6 0.000168 0.000136 3.7e-06 False finished
4 1305.3 45.3 36.6 1 True finished
```

The symmetric stretch (mode 4) is the one band: 45.3 Å⁴/amu at
633 nm against 36.6 static — the laser's pre-resonance weight (§ 3.1)
raises it a quarter where it raised the polarizability itself 5 %. The other
three lie at a few millionths of it and far below; what each is, § 3.2b
says.

**On H₂** (the route's first run, by hand, § 7): $\alpha$ = 1.32 Å³ static and 1.36 Å³ at 633 nm; $R$ = 23.4
and 25.8 Å⁴/amu — its gap is far from the laser, so the laser moves it
little. In a junction the gold's near-Fermi transitions fall to almost
nothing at 633 nm while the molecule's near 2 eV grow (the table of § 3.1).

**The two strengths side by side — one formula, two weights.** Each mode
has two Raman strengths, the static one and the one at the laser. They
share everything except which pairs of states weigh most:

| | static | at the laser |
|---|---|---|
| the electrons counted | the whole cell's, the held gold's included (§ 3.4) | the same |
| what moves | the free atoms alone, $\pm\delta Q$ along the mode (§ 3.2) | the same two optical calls |
| the formula | $R = \lvert\partial\alpha/\partial Q\rvert^2$ | the same |
| a pair of states' weight (§ 3.1's table) | one over its gap: the smallest gaps weigh most | largest for a gap near the laser's energy; a gap far below it, almost nothing |
| $\alpha$, Å³ | real | complex: its imaginary part is the absorption at the laser |
| $\partial\alpha/\partial Q$, Å²/amu½ | real | complex |
| $R$, Å⁴/amu | its square | its real part's square plus its imaginary part's |

On a molecule with a gap the two are close: the carried CO₂'s symmetric
stretch, 36.6 and 45.3 Å⁴/amu (above). Beside a metal, the smallest gaps
are the gold's pairs at the Fermi level, a hundredth of an eV and more
apart: SIESTA keeps none closer than 10⁻³ Ry, 0.0136 eV (§ 3.1), and the
junction below has its lowest at 0.014 eV, its strongest at 0.027 eV.
They decide the static number and barely touch the laser's. The infrared
is neither: it reads the free atoms' charges alone (§ 3.4).

**Measured on a junction.** The gold–BDT–gold junction (312 atoms, 18 free:
the molecule's 12 and 6 gold) was run twice with the same modes, the same
push and a 1×1×1 optical k-point grid (§ 0.3): the 2026-12-05 run, at a
cutoff of 40.8 eV and its own broadening of 0.027 eV, and the 2026-12-07
run, at 5 eV and 0.002 eV. Mode 26 at 243 cm⁻¹, pushed $\delta Q$ = 0.1317
amu½·Å, light along z, both runs read at a width of 0.1 eV (first
run / second run):

| | static | at 633 nm |
|---|---|---|
| $\alpha$ (Å³) | 150,045 / 202,172 | −6,451 + 1,396i / −7,514 + 1,396i |
| $\partial\alpha/\partial Q$ (Å²/amu½) | 39,300 / 75,939 | −40.0 − 10.8i / −41.4 − 10.8i |
| $R$ (Å⁴/amu) | 1.54 × 10⁹ / 5.77 × 10⁹ | 1,717 / 1,829 |

- **The static strength is about a million times the laser's, and it moves
  3.7-fold between the runs.** It is the remainder of the near-Fermi pairs
  (§ 3.1), and the two runs keep different amounts of them.
- **At 633 nm the runs agree within 6.5 %.** The cutoff is not the
  difference: the first run's spectra, cut at 5 eV, give 1,703 Å⁴/amu,
  under 1 % from its own 1,717. The difference is the lines near zero
  (step 2). Each run's own width decided
  how much of such a line SIESTA kept, and widened to 0.1 eV after the run
  the two keep different amounts. Read at the first run's own width,
  0.027 eV, the runs are 0.6 % apart: 3,942 and 3,967 Å⁴/amu.
- **So the strength at the laser is the steadier one, and the one ranked.**
  It is taken at a width of 0.1–0.2 eV, as published work takes it (§ 3.1).
  In a cell holding a metal, the static column is a number the settings
  make, not a property of the cell; the laser's is not shown to be one
  either — the junction's polarizability at 633 nm is negative (§ 3.1b).

**What the laser does not change**: the polarizability is taken at the
laser's frequency for the light going in and coming out — the usual
approximation while the vibration's energy is small beside the laser's
distance from the nearest electronic transition, its width included
[Gillet2013] — and
the measured signal's factors, the scattered light's
$(\tilde\nu_L-\tilde\nu_\nu)^4$ and the temperature's
$1/\bigl(1-e^{-hc\tilde\nu_\nu/k_BT}\bigr)$ over $\tilde\nu_\nu$, are not
applied: the strength is reported, on both engines.

### 3.2b The step's two rules, what the step does to the derivative, and the verdict

**What the step does.** Along a mode the polarizability is a smooth function
of $Q$; written about the equilibrium, with $\varepsilon_\pm$ whatever each
frame's calculation adds that is not the physics — the SCF stopped at its
tolerance, the mesh —

$$
\alpha(\pm\delta Q) = \alpha_0 \pm \alpha'\,\delta Q + \tfrac12\alpha''\,\delta Q^2
\pm \tfrac16\alpha'''\,\delta Q^3 + \dots + \varepsilon_\pm ,
\qquad
\frac{\alpha(+\delta Q)-\alpha(-\delta Q)}{2\,\delta Q}
= \alpha' + \tfrac16\alpha'''\,\delta Q^2 + \frac{\varepsilon_+-\varepsilon_-}{2\,\delta Q} + \dots
$$

($\alpha'$ the derivative sought, in Å²/amu½; every even power cancels).
Two errors, pulling opposite ways:

- **the curve** — $\tfrac16\alpha'''\delta Q^2$, relative to $\alpha'$
  $(d/\ell)^2/6$ for a push $d$ of the most-moving atom, $\ell$ the length
  over which the slope of the polarizability changes — and twice that,
  $(d/\ell)^2/3$, relative to $R = \alpha'^2$. Measured on the symmetric
  stretch, from a 500 Ry CO₂'s strength at the force-constant step and the
  carried CO₂'s, pushed by the other Raman step, half the zero-point
  amplitude (below: 45.385 and 45.323 Å⁴/amu at pushes of 0.0212 and
  0.0101 Å, the second the carried run's):
  $8.8\times10^{-4}$ of $\alpha'$ at 0.0212 Å, so $\ell \approx$ 0.29 Å, and
  about 1 % of $R$ at 0.05 Å — small at either rule's pushes on the stiff
  modes;
- **the leftover** — $(\varepsilon_+-\varepsilon_-)/2\delta Q$. For a mode
  the structure's symmetry forbids, $\alpha$ is even in $Q$, so
  $\alpha' = \alpha''' = 0$ and this is all its derivative holds. Where
  $\varepsilon_\pm$ is where each SCF stopped and the rounding of its sums —
  of a size that does not shrink with the step — its strength is
  $R_{\mathrm{res}} = \lvert\varepsilon_+-\varepsilon_-\rvert^2/4\,\delta Q^2$,
  **growing as $1/\delta Q^2$**, while an allowed mode's $R \approx \lvert\alpha'\rvert^2$
  does not move with the step. Halving the step quadruples such a leftover
  and leaves the band: the two come $\log_{10}4$ = 0.6 decades closer. **The
  mesh's own error is not of that kind**: it is periodic in the atoms'
  positions with the mesh's spacing (0.069 Å at 500 Ry, 0.125 Å at 150 Ry),
  far longer than either rule's push, so across $\pm\delta Q$ it is nearly
  linear — a slope added to $\alpha'$, the same at any step, as is the
  mesh mixing two modes of different symmetry: a fixed part of the allowed
  mode's own change (CO₂'s stretches, § 7).

![The two errors of the central difference against the push, with the carried runs' pushes under both rules](img/vibrational-optical-response/raman-step-errors.svg)

*Figure 3-1. The two errors of a central difference against the push of
the most-moving atom, relative to the band's strength. The curve's term
(blue) grows as the push squared. A leftover that does not shrink with the
step (red dashed) grows as one over it — drawn here as large as the largest
leftover the carried CO₂ holds, $3.7\times10^{-6}$ of its band at its push
of 0.0103 Å, as if it were one; it would cross the default share (black) at
a push of 0.0020 Å. That leftover is in fact a mixing of the two stretches,
the same at every push (red dotted; below). Under the curves, the pushes
the two rules give the carried runs' modes. Drawn by
`scripts/science_figures.py` from the carried runs.*

**How far each rule pushes** — the most-moving atom's push, in Å, on real
modes; $Q_{\mathrm{zp}}\max_k\lvert\mathbf L_k\rvert$ is that atom's move at one
zero-point amplitude ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b), $\delta$ = 0.04 Bohr = 0.02117 Å, SIESTA's and molbuilder's default
(`fc_displacement`), and the last column a symmetry-forbidden mode's
leftover under the zero-point rule at $f = ½$ over the force-constant
displacement's, $(\delta/\text{push})^2$. The CO₂ rows are the carried run's;
the methanol rows are the carried PySCF run's modes, pushed as a SIESTA run
would push them (PySCF's own Raman moves each atom along x, y and z instead,
`raman_fd_step_ang`, [`engines/vibration.md`](?doc=engines/vibration.md)
§ 4.6):

| mode | $\tilde\nu$ (cm⁻¹) | $\max_k\lvert\mathbf L_k\rvert$ (amu⁻½) | $Q_{\mathrm{zp}}$ (amu½·Å) | one zero-point amplitude | push, force-constant displacement | push, $f = ½$ | push, $f = 1$ | leftover at $f = ½$ |
|---|---|---|---|---|---|---|---|---|
| the carried CO₂'s bend (mode 1) | 324.7 | 0.1768 | 0.2279 | 0.0403 | 0.0212 | 0.0201 | 0.0403 | ×1.1 |
| its antisymmetric stretch (mode 3) | 1244.6 | 0.1771 | 0.1164 | 0.0206 | 0.0212 | 0.0103 | 0.0206 | ×4.2 |
| its symmetric stretch (mode 4) | 1305.3 | 0.1771 | 0.1136 | 0.0201 | 0.0212 | 0.0101 | 0.0201 | ×4.4 |
| methanol's torsion, the hydroxyl H turning about C–O (mode 1) | 338.1 | 0.8559 | 0.2233 | 0.1911 | 0.0212 | 0.0956 | 0.1911 | ×0.049 |
| methanol's C–O stretch (mode 3) | 1107.9 | 0.2676 | 0.1234 | 0.0330 | 0.0212 | 0.0165 | 0.0330 | ×1.6 |
| methanol's O–H stretch (mode 12) | 3824.0 | 0.9662 | 0.0664 | 0.0642 | 0.0212 | 0.0321 | 0.0642 | ×0.44 |
| H₂'s stretch (§ 7) | 4271 | 0.7043 | 0.0628 | 0.0442 | 0.0212 | 0.0221 | 0.0442 | ×0.92 |

(The H₂ row computed with `oscillator.zero_point_amplitude_amu12_ang`,
$Q_{\mathrm{zp}}^2 = \hbar/4\pi c\tilde\nu$; the others printed by the
example below.)

**What the table shows.** The force-constant displacement pushes CO₂'s
stretches a whole zero-point amplitude, its bend and H₂'s stretch about
half, and methanol's modes a ninth (the torsion) to two thirds (the C–O
stretch): two heavy atoms on a stiff bond move least in their zero-point
motion, so the same 0.0212 Å is most of it. The zero-point rule evens that
out:

- **at $f = ½$** every mode is pushed half its own zero-point motion. That
  is about the force-constant displacement's push on the bend and H₂; half
  of it on the stiff heavy-atom stretches, whose leftover it raises
  4.2–4.4-fold (0.6 decades nearer the bands); and further on the light or
  soft modes, whose leftover it lowers — methanol's torsion is pushed
  0.096 Å, its leftover twenty times smaller;
- **at $f = 1$**, a whole zero-point amplitude: CO₂'s stretches about where
  the force-constant displacement put them, the others one and a half to
  nine times further.

The curve's term stays about 1 % of $R$ or less up to pushes of 0.05 Å (on
CO₂'s $\ell$). A soft mode — a torsion, or tens of cm⁻¹, a whole molecule
rocking on its anchors — is pushed further under the zero-point rule, as
$\tilde\nu^{-1/2}$, where its curve may not be small. *Raman for*'s
frequency range is what leaves such modes out
([`engines/vibration.md`](?doc=engines/vibration.md) § 3.1), and every
mode's push is stated beside its strength.

**The default is half of each mode's zero-point amplitude** *(the person,
2026-12-07: "Change it")*: every mode pushed the same share of its own
zero-point motion, where the force-constant displacement pushes methanol's
torsion a ninth of its and CO₂'s stretches a whole one (the table above). An
imaginary mode, which has no zero-point amplitude, keeps the force-constant
displacement. The force-constant displacement stays the other rule, the
step the modes themselves were measured with, the same length for every
mode.

**Computed by** — `raman_step_q` under each rule and
`molbuilder.vibration.largest_move` ($\max_k\lvert\mathbf L_k\rvert$), on the
two carried runs, the methanol copied beside the CO₂ first (the carried
CO₂'s pushes as its own Raman view states them, § 3.2):

```python
>>> _ = shutil.copytree(data_dir() / "examples" / "vibration-frames-run" / "methanol", tree / "P/spectrum/methanol")
>>> from molbuilder.vibration import largest_move
>>> delta = rv.delta_ang
>>> def pushes(v, modes):
...     for k in modes:
...         m = v.mode(k)
...         L = m.eigenvector_canonical_over_atoms_per_amu12
...         half, _ = raman_step_q("zero_point_fraction", L, delta_ang=delta, frequency_cm1=m.frequency_cm1, has_imag=m.has_imag, zero_point_fraction=0.5)
...         p = half * largest_move(L)
...         print(k, round(m.frequency_cm1, 1), round(largest_move(L), 4), round(m.zero_point_amplitude_amu12_ang, 4), round(m.largest_zero_point_move_ang, 4), round(delta, 4), round(p, 4), round(2 * p, 4), f"x{(delta / p) ** 2:.2g}")
...
>>> pushes(vibration(run), (1, 3, 4))                     # the carried CO2
1 324.7 0.1768 0.2279 0.0403 0.0212 0.0201 0.0403 x1.1
3 1244.6 0.1771 0.1164 0.0206 0.0212 0.0103 0.0206 x4.2
4 1305.3 0.1771 0.1136 0.0201 0.0212 0.0101 0.0201 x4.4
>>> pushes(vibration(tree / "P/spectrum/methanol/01_freq/run-0"), (1, 3, 12))   # the carried methanol, as SIESTA would push it
1 338.1 0.8559 0.2233 0.1911 0.0212 0.0956 0.1911 x0.049
3 1107.9 0.2676 0.1234 0.033 0.0212 0.0165 0.033 x1.6
12 3824.0 0.9662 0.0664 0.0642 0.0212 0.0321 0.0642 x0.44
```

**The verdict — Raman-active or not, by the rule PySCF's activities get.**
The strengths at the laser of the modes the run computed Raman for are
judged together, as one run's channel, by the one rule both channels and
both engines take; the static strength gets no verdict, since beside a
metal it is not defined (§ 3.1). The rule itself — its steps, its
flowchart, its default share and where a person asks another — is
[`engines/vibration.md`](?doc=engines/vibration.md) § 6.6's. Why it is
built so:

- **A share of the strongest, not a fixed number**: across runs a
  molecule's bands and its leftovers scale together, and a share moves with
  them; and the two channels' units, Å⁴/amu and km/mol, never meet, so one
  fixed number could not serve both.
- **A band floor for the band itself**: a channel holding no band — a
  homonuclear diatomic's infrared, say — holds only leftovers, and without
  a band floor the largest of them would become "the strongest", and a share of
  it would mark other leftovers active.
- **No real strength, no verdict**: an imaginary mode's strength is no band
  to take a share of; with no real mode's strength computed there is
  nothing to judge by, so no mode is judged, rather than every one called
  inactive.
- **The widest gap stated, never deciding**: it says how far below the
  bands the leftovers lie, and shows when a step or a coarse mesh has
  brought a leftover near them (below) — but where it falls follows the
  run's leftovers, so it cannot draw the line itself.

**The share against the step.** On one run the band's strength does not
move with the step (45.385 and 45.323 Å⁴/amu under the two rules, below), so
there the share stands against a forbidden mode's leftover as a fixed cut
would: at a small enough step the leftover, growing as $1/\delta Q^2$,
crosses it — $f$ = 0.1 on CO₂'s stretch would raise a leftover 25-fold
from the run's half, 1.40 decades, against the share's 1.43 decades above
the largest leftover the carried CO₂ holds, $3.7\times10^{-6}$ of the band:
it crosses near $f \approx 0.1$, at a push of 0.0020 Å (Figure 3-1). What shows it is the
stated widest gap, which shrinks as the leftover climbs — a step that
brought the leftover near the bands shows as a narrow gap, or as none two
decades wide.

**On the test suite's CO₂ (150 Ry), Raman for its two stretches** (§ 7;
[`engines/vibration.md`](?doc=engines/vibration.md) § 0 names each CO₂ run
quoted here): 44.8 Å⁴/amu for the symmetric stretch and 0.231 for the
antisymmetric one, at 633 nm along z. Both lie above a ten-thousandth of
the strongest, and both read Raman-active; the widest gap, 2.3 decades, has
its middle at 7 % of the strongest, and the view says so: *Raman-active above 0.00448 Å⁴/amu, a ten-thousandth of the
strongest; the widest gap among the strengths, 2.3 decades, between 44.8 and
0.231 Å⁴/amu, has its middle above a thousandth of the strongest — too high
to be taken as the line between bands and leftovers*. The antisymmetric
stretch's 0.5 % of the band (0.231 against 44.8) is the mesh mixing the two
stretches (§ 7), not the step: no step removes it, and the verdict reads
the run as it is, not the symmetry the mesh blurred.

**The carried CO₂ (500 Ry), Raman for all four modes**, at half the
zero-point amplitude, beside a 500 Ry CO₂ pushed by the other Raman step, the
force-constant displacement (the carried calculation made again and the
second, both by
`tests/test_siesta_raman_step_e2e.py`, the second not carried; eight ranks,
about 3.6 minutes a run):

- **the symmetric stretch**: 45.385 Å⁴/amu under the force-constant
  displacement and 45.323 at half the zero-point amplitude — 0.14 % apart,
  the curve's $\delta Q^2$ term at pushes of 0.0212 and 0.0101 Å;
- **the antisymmetric stretch**: $1.63\times10^{-4}$ and
  $1.68\times10^{-4}$, $3.6\times10^{-6}$ and $3.7\times10^{-6}$ of the band. That is the square
  of the two stretches' mixing, $\eta = (z_2-z_1)/(z_1+z_2)$ from its oxygens'
  z components 0.17644 and 0.17712, $\eta^2 = 3.7\times10^{-6}$ — the same at
  both steps, as a mixing is and a $1/\delta Q^2$ leftover is not (that
  would be 4.2 times larger at the smaller push);
- **the bends**: $5\times10^{-18}$ to $7\times10^{-16}$, the two
  mirror-image calls' rounding.

The mixed stretch lies under a ten-thousandth of the strongest, the cut
$4.5\times10^{-3}$ Å⁴/amu, so the symmetric stretch is the one
Raman-active mode under both steps — the centre of inversion's verdict. The widest gap, stated beside it, lies between the mixed stretch
and the bends' rounding — 12.9 and 11.4 decades, its middle some
$10^{-12}$ of the strongest. Asked at a share of a millionth, the mixed
stretch reads Raman-active: the cut moved, the numbers did not — the
person's to judge.

![The carried CO₂'s Raman strengths at 633 nm, with the cut, the band floor and the widest gap](img/vibrational-optical-response/co2-raman-strengths.svg)

*Figure 3-2. The carried CO₂'s Raman strengths along z on a log axis — at
633 nm (filled), the strength the verdict reads, and static (open) beside
it — with the cut a ten-thousandth of the strongest draws (solid), the line
a share of a millionth would draw (dashed), the band floor (dotted) and the
widest gap (the arrow): one Raman-active mode, the symmetric stretch. Every
number is the view's. Drawn by `scripts/science_figures.py` from the
carried run.*

**Computed by** — `molbuilder.postprocess.raman_view(path, excitation_nm=,
broaden_ev=None, relative_threshold=None)`, `path` the vibration run's folder or
either of its result files: the view of § 3.2a with, beside the strengths,
the step (§ 3.2), each mode's verdict (`raman_active`), and the cut (`cut`:
the share asked, the line, the strongest, the widest gap and the two
strengths it lies between, and the sentence the page shows) and the band
(`band`: whether the channel holds one, and the rule's word for what the
widest gap is) — the rule `molbuilder.spectra.activity.channel_cut`, the one
both engines' classes take. On the carried CO₂:

```python
>>> rv.cut["words"]
'Raman-active above 0.00453 Å⁴/amu, a ten-thousandth of the strongest; the widest gap among the strengths, 11.4 decades, lies between 0.000168 and 6.63e-16 Å⁴/amu'
>>> rv.band
{'holds_a_band': True, 'found': 'gap'}
>>> [(m.index_1based, m.raman_active) for m in raman_view(run, excitation_nm=633, relative_threshold=1e-6).modes]
[(1, False), (2, False), (3, True), (4, True)]
>>> z = v.mode(3).eigenvector_canonical_over_atoms_per_amu12[:2, 2]   # the two oxygens' z in mode 3, the antisymmetric stretch
>>> eta = float((z[1] - z[0]) / (z[0] + z[1]))                       # the two stretches' mixing, η
>>> round(eta, 5), f"{eta * eta:.2g}", f"{rv.modes[2].relative:.2g}"
(0.00192, '3.7e-06', '3.7e-06')
```

### 3.3 What the optical calculation is, and is not

- **Independent states.** SIESTA's "simplest approach": transitions between
  the self-consistent states, with no correction for the field the response
  itself creates (no local-field effects). For aromatic molecules on their
  own such uncoupled polarizabilities run about twice the coupled ones, an
  error largely the same for every mode [Apra2020]; coupled
  density-functional Raman activities of small molecules match experiment
  well [Halls1999]. Whether the error is the same for every mode of a
  molecule between gold — so that the ratios between modes carry more than
  the absolute values — is not shown (claims 2 and 3, § 8a).
- **A difference of large numbers.** The metal's transitions are large; the
  contact's change is kept, the far gold's cancels only where it is computed
  alike at both displacements (§ 3.1), so the derivative is a small difference
  of large numbers; how far it stands above the k-point mesh, the broadening
  and the band count is the person's judgement, with the settings stated
  beside the value.
- **The integral needs the spectrum that weighs at the laser**: every pair
  of states up to the cutoff, `Optical.Energy.Maximum`, over enough bands
  (`Optical.NumberOfBands`) — a pair weighs about one over its energy
  squared, so 20 eV, the default, keeps all a DZP basis describes (§ 3.1c).

### 3.4 What is reported — the whole cell's response, the held gold's kept

**The question.** Most of a junction's gold is held. In the gold–BDT–gold
junction of § 2.5, 20 atoms are free — the 12 of BDT and 8 Au, four at each
contact — and 292 are held. **Held means the nucleus
stays where it is**: no held atom is nudged and no force constant is taken
for it. **It does not mean its electrons are left out**: every step of the
force-constant run solves the electrons of all 312 atoms — the run's output
reads 312 atoms, 5,824 orbitals and 5,740 electrons — which is how the held
gold shapes the free atoms' forces, and so the modes. SIESTA's optical
calculation reads that same whole-cell solution and cannot leave atoms out,
so the polarizability of § 3.1 is the whole cell's, the held gold's electrons
in it.

**A held atom's electrons answer its neighbours — measured.** In the carried
CO₂ (§ 0.3, § 7) the carbon is held and never moves, yet its charge changes as
the oxygens do: over the run's 13 steps its Hirshfeld charge ranges from
0.2215 to 0.2241 $e$. Along each mode:

| mode | what the oxygens do at $+Q$, the atoms listed as the carried run lists them | the held carbon's charge change ($e$/(amu½·Å)), Hirshfeld / Voronoi |
|---|---|---|
| 1, 2 — the bends | move off the axis | 0 / 0 |
| 3 — the antisymmetric stretch | both shift the same way along z: one bond shorter, the other longer | 0 / 0.003 |
| 4 — the symmetric stretch | each moves away from the carbon along z: both bonds longer | −0.022 / +0.037 |

Where symmetry forbids a change it reads zero (Voronoi's 0.003 is the mesh's
leftover, § 6); where it allows one, the carbon's electrons rearrange though
the carbon stays put. (The two partitions disagree on its sign: how electrons
are assigned to atoms is a convention, § 1a — that they move is not.) **In the
junction the held gold next to the contact answers the anchors the same
way**: charge moves across the Au–S contact and the states there shift. That
is what gives a molecule on a metal surface its own Raman strengths and even
its own peak positions: charge transfer and shifted states at the contact,
felt most by the gold nearest the molecule. Gold farther from the contact
barely changes.

**So the whole cell's number is reported** — the whole cell's
$\partial\alpha_{\hat e\hat e}/\partial Q_\nu$, and $R_\nu(\hat e)$ from it:
every electron's response, the molecule's, the free gold's and the held
gold's — the contact's charge transfer and shifted states are the physics,
not background. No part of it on a set of atoms is reported: the free atoms
are the system the person described (§ 0).

**Why the held gold's electrons are not left out.** Leaving them out would
drop the contact's physics above, and where it drew the line between the
molecule and the metal would be arbitrary.

**The infrared** has no whole-cell number — a periodic metal's dipole is
not defined (§ 2.1, § 2.5) — so it reads the charges of the free atoms, the
system the vibration was described for; the charge each mode moves into or
out of them is reported beside the strength (§ 2.1).

**What it does not settle** (§ 3.1): whether the far gold's part cancels in
the whole cell's difference at the settings a person can afford — the
person's check, refining the optical k-point grid and seeing the mode ratios hold.
Published work holds the far metal fixed as this does [Zayak2011,
Frederiksen2007]; it finds the substrate's own response changing with the
mode part of the signal, not noise [Zayak2011, Oren2012], and splits no
periodic cell's derivative into a molecule's part — junction theory
projects the polarizability on the molecule instead [Galperin2008]. $\alpha$
is taken both static and at the laser's frequency, the laser's the one the
strength is ranked by (§ 3.1) — beside a metal the static one is not
defined, and the laser's is the steadier, not shown to be a property of the
cell (claim 4, § 8a). How much of a mode's strength is the molecule's and how
much the gold's is not known on any junction (claim 5, § 8a).

**Computed by** — the held carbon's charge at every step, from the charges
the result keeps (§ 1a); its change along each mode, from the free atoms'
(`charge_moved_e_per_amu12_ang`, § 2.1): the cell's charge sums to zero at
every step, so what the free oxygens lose the held carbon gains. On the
carried CO₂, the table above:

```python
>>> q = pc["charges_e"]["hirshfeld"]
>>> round(min(row[2] for row in q), 4), round(max(row[2] for row in q), 4)   # the held carbon over the 13 steps
(0.2215, 0.2241)
>>> for part in ("hirshfeld", "voronoi"):
...     print(part, [round(-m.charge_moved_e_per_amu12_ang, 3) + 0.0 for m in infrared_view(run, partition=part).modes])
...
hirshfeld [0.0, 0.0, 0.0, -0.022]
voronoi [0.0, 0.0, 0.003, 0.037]
```

---

## 4. The displacement (workflow step 4)

The frames along a mode sample its motion at a **temperature the person
states** — the junction's, or a pumped mode's effective one, known from its
anti-Stokes to Stokes ratio
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2a.1).
Its spread $\sigma = Q_{\mathrm{zp}}\sqrt{2n+1}$, $n$ its mean number of
quanta, and why a temperature names it are
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5;
the **outermost move**, $\lvert q_{\mathrm{out}}\rvert\max_k\lvert\mathbf L_k\rvert$
— $\sqrt3\,\sigma$ for three thermal frames; the positions of five and seven,
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5.1
— has its one formula in
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4.
$Q_{\mathrm{zp}}$ is the mode's zero-point amplitude, which every result
states. A mode holding $n$ quanta exactly is not a bell curve; its frames are
another rule ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b.4).
Raman's $\pm\delta Q$ (§ 3.2) is a different thing: a step for a derivative,
not a motion to average over — under its zero-point rule measured in the same
$Q_{\mathrm{zp}}$, a fraction of it, never weighted.

### 4.1 An example — the toy junction's two real modes, and the carried CO₂

From the result of § 2.4's run, computed with the vibration code's own
functions (`vibration`):

| mode | frequency | $Q_{\mathrm{zp}}$ (amu½·Å) | largest atom's zero-point move | $d_{\mathrm{out}}$, three frames, 4 K / 300 K | $d_{\mathrm{out}}$, five frames, 300 K |
|---|---|---|---|---|---|
| 5 | 2023.77 cm⁻¹ | 0.0913 | 0.0643 Å | 0.111 / 0.111 Å | 0.184 Å |
| 6 | 2548.37 cm⁻¹ | 0.0813 | 0.0573 Å | 0.099 / 0.099 Å | 0.164 Å |

Both modes are stiff — $\hbar\omega$ is about ten times $k_BT$ at room
temperature (0.251 and 0.316 eV against 0.026 eV) —
so their thermal spread is their zero-point spread at 4 K and at 300 K alike
($\sigma_T/Q_{\mathrm{zp}}$ = 1.000 at both). A soft mode, tens of cm⁻¹ — a
contact or a whole-molecule rocking — widens several-fold by room
temperature ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2).

**Computed by** — `molbuilder.postprocess.outermost_move(path, mode=,
chain_or_distribution=, nodes=None)`: $d_{\mathrm{out}}$ for one mode in the
state given (`states.thermal(temperature_k=T)` here), three nodes unless
asked; each mode's $Q_{\mathrm{zp}}$ and its largest atom's zero-point move
from the vibration (`zero_point_amplitude_amu12_ang`,
`largest_zero_point_move_ang`). On the carried CO₂ — a bend, and the two
stretches:

```python
>>> from molbuilder.postprocess import outermost_move, states
>>> for k in (1, 3, 4):
...     m = v.mode(k)
...     d = [outermost_move(run, mode=k, chain_or_distribution=states.thermal(temperature_k=t)) for t in (4.0, 300.0)]
...     d5 = outermost_move(run, mode=k, chain_or_distribution=states.thermal(temperature_k=300.0), nodes=5)
...     print(k, round(m.frequency_cm1, 1), round(m.zero_point_amplitude_amu12_ang, 4), round(m.largest_zero_point_move_ang, 4), [round(x, 4) for x in d], round(d5, 4))
...
1 324.7 0.2279 0.0403 [0.0698, 0.0864] 0.1425
3 1244.6 0.1164 0.0206 [0.0357, 0.0358] 0.059
4 1305.3 0.1136 0.0201 [0.0349, 0.0349] 0.0576
```

The stretches are stiff, their outermost move the same at 4 K and 300 K;
the bend, at 324.7 cm⁻¹ about one and a half $k_BT$ at 300 K, holds a
quarter of a quantum there, its spread 1.24 times its zero-point amplitude
and its outermost move with it, 0.0698 → 0.0864 Å. Each is
$\sqrt3\,\sigma\max_k\lvert\mathbf L_k\rvert$ for three frames: for the bend
at 300 K, $\sqrt3\times1.2385\times0.2279\times0.1768$ = 0.0864 Å.

---

## 5. Why Raman is a phase of the vibration run

molbuilder runs SIESTA in three kinds of calculation — an optimization, a
vibration and a transport calculation. Raman's step 3 needs
something none of them does: **SIESTA run once at a fixed geometry — a single
point — at each frame of a mode, with the optical calculation in its input.**

| kind | what SIESTA does | the geometry | the optical response it could give |
|---|---|---|---|
| optimization | relaxes the structure | moves, step by step | the final geometry's only |
| vibration | the force-constant run: $1 + 6\,n_{\mathrm{free}}$ nudged geometries | nudged and restored | the last displacement's only |
| transport | electrodes and the device, for a current | fixed | not this question |
| **the vibration run's optical phase** | **one single point per frame** | **$R_0$ and $R_0 \pm \delta Q\,\mathbf L$, from the force-constant run's modes** | **each frame's — what Raman needs** |

- **The vibration cannot give it.** Its force-constant run does visit
  displaced geometries, but SIESTA computes the optical response once, after a
  run's last step, for its final geometry — `siesta.F` calls
  `siesta_analysis`, where `optical` is called, once, after the run. One
  force-constant run would give one geometry's response, its last
  displacement's, and not the mode's.

**So Raman is a phase of the vibration run** — one run of points, PySCF's
shape: the
relaxation, the force constants, then the optical phase: one SIESTA single
point per frame, the equilibrium once and $\pm\delta Q$ along every mode —
those of the modes off left out — each SIESTA call in its own folder of the
run. molbuilder's preparation
writes every deck
with every setting, the optical keywords among them (`OpticalCalculation`,
`Optical.PolarizationType polarized`, `Optical.Vector`, `Optical.Mesh`,
`Optical.Broaden`, `Optical.NumberOfBands`, `Optical.Energy.Maximum`, each
checked against SIESTA's manual before it is written); the run writes only
each call's coordinates, which SIESTA reads from a file beside the deck. How
the phases are joined and where every record lies: [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md).

### 5.1 What it costs — measured on a gold–BDT–gold junction

**The reference** is the junction's vibration (§ 0.3, used in § 2.5):
312 atoms, 20 free, 64 MPI ranks, at the vibration's settings — a 1×1×1
k-point grid and a 300 Ry mesh.
Read from the run's own SCF timer log (its `.scf-timing.log`), each step's
time its iterations times the run's average iteration:

| measured | value |
|---|---|
| one SCF iteration, on average | 5.7 s — the run's 2,072 iterations over 3.30 h |
| the first step, from scratch | 37 iterations, about 3.5 min |
| every later step, starting from the step before | 17 iterations on average (11 to 21), about 1.6 min |
| the whole force-constant run | 121 steps, 3.3 h |

**What each part adds:**

| part | SIESTA runs it adds | its cost |
|---|---|---|
| the infrared, every mode | none | read from the vibration's own steps (§ 2.2) |
| keeping the held gold in Raman (§ 3.4) | none | it is in every run already: all 312 atoms' electrons are solved at every step |
| Raman for $N$ chosen modes | $1 + 2N$ — frame 0 once, $\pm\delta Q$ for each mode | each run one junction SCF and SIESTA's optical calculation |

**The calculation for five modes**: $1 + 2\times5 = 11$ runs, each started
from the force-constant run's reference density
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3 (*How the phases are joined*)): frame 0,
at that same geometry, converges almost at once (one SCF iteration on H₂,
§ 7); each $\pm\delta Q$ run, a small displacement from it,
about 1.6 min, as a force-constant step is — $10\times1.6 \approx 16$ min —
or about $11\times3.5 \approx 40$ min if every run started from scratch. So
**about 16–40 min of SCF on 64 ranks, a twelfth to a fifth of the
vibration's 3.3 h**,
at the vibration's settings; a denser k-point grid for the SCF multiplies it.

**The optical calculation itself**, measured on the junction's Raman run
(§ 0.3; its cutoff and rank count *(source needed)*): about two hours a
call, nearly all in SIESTA's loop over pairs of states — it diagonalizes
the 5,824-orbital Hamiltonian at every k-point of its own optical k-point
grid (`Optical.Mesh`) and couples each occupied state with each empty one
up to the cutoff (§ 3.1a); a metal wants more k-points there than the
vibration's single one. The 2026-12-05 run (§ 0.3) measured how the time
follows the cutoff: it is the number of pairs computed, and 10 eV would
compute 15 % of them — the times at each cutoff are § 3.1b's.


---

## 6. Numerical choices, and their checks

Every choice is stated beside the values it gave; the checks below cost
nothing beyond reading what the runs wrote.

| choice | what is taken | check |
|---|---|---|
| $\delta$ (`FC.Displacement`) | the run's own, 0.0212 Å by default | where the person runs a displacement sweep ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.9), each stage's result keeps its own charges: its infrared, opened stage by stage, is compared by the person — the sweep's summary compares the frequencies and the force constants only |
| the charges' grain | Hirshfeld or Voronoi charges are integrated on SIESTA's real-space mesh, so an atom moved by $\delta$ against the mesh changes its charge a little even with no physics behind it | the same sweep, where it is run |
| `MeshCutoff` | the vibration's own: its force constants and its charges are both taken on the mesh | a coarse mesh tells two equivalent atoms apart, so their modes mix and a symmetry-forbidden mode borrows strength: in CO₂'s infrared, 0.5 % of the band on the test suite's CO₂ (150 Ry), and far less on two 500 Ry runs (§ 7) |
| $\delta Q$ for Raman | the person's rule (§ 3.2): the force-constant displacement, or a fraction of each mode's zero-point amplitude, the default at a half; stated with the strengths, each mode's push beside it | the verdict's stated gap (§ 3.2b): a forbidden mode's leftover grows as $1/\delta Q^2$, so a step that brought it near the bands shows as a narrow gap or none two decades wide; an allowed mode's strength is the same at two steps but for the curve's $\delta Q^2$ term — the person's check, the run made again under the other rule |
| which modes are infrared- and Raman-active | the one rule both channels and both engines take ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6), at the share the person asks — a ten-thousandth of the strongest real mode's strength by default, the stored classes always at it — on the infrared strengths along $\hat e$ and the Raman strengths at the laser of the modes the run computed; no real mode's strength, no verdict | the cut, and the widest gap beside it, stated with every view (§ 2.3, § 3.2b); the same strengths judged at another share, asked after the run |
| `Optical.Mesh`, `Optical.Broaden`, `Optical.NumberOfBands`, `Optical.Energy.Maximum` | the person's, stated with every value; a broadening above zero | the mesh: the mode ratios hold when it is refined [Gillet2013]; the broadening: 0.1–0.2 eV in published work, at least the spacing between transitions [Gillet2013]; the bands: the f-sum near 1 for a molecule; the cutoff: the derivatives measured on small cells move 0.34 % or less from 3 to 10 Ry (CO₂'s row is its inactive stretch, § 3.1b; its active one's Raman change at 633 nm 0.35 % from 20.4 eV to 3 Ry), and its check is read from a finished run's spectra (§ 3.1d) |
| the laser's wavelength | the person's, entered after the run | none needed: a parameter of the integral, not of the runs |
| the charge sum | — | at every step the charge column over all atoms sums to zero (measured, § 7) |
| symmetry | — | a mode the structure's symmetry forbids reads zero, the dipole taken about a centre on the symmetry element (as § 2.4's mode 6 does) |

---

## 7. What is measured, and what is not

**The toy junction** — a chain of 22 hydrogen atoms, its middle two free, a
vibration run by molbuilder and not carried — **the charges at every
force-constant step**, its input asking for both partitions: 13 steps, 13 Hirshfeld and 13
Voronoi blocks, every atom in each, each summing to zero within
1.2 × 10⁻⁵ e. A free atom moved off the chain's axis (along x or y) leaves
the charges unchanged both ways; moved along it (along z), it changes them
with opposite signs — as the
chain's symmetry asks. Molbuilder's reader reads the output without a
warning, and the modes are the earlier run's to the last digit. **From the same
run, the infrared strengths of § 2.4**: the symmetry-forbidden mode reads
zero under both partitions, the allowed one does not — 0.1 and 47.2 km/mol
for the free pair, `infrared_view`'s numbers.

**The test suite's CO₂** (carbon held, 150 Ry;
[`engines/vibration.md`](?doc=engines/vibration.md) § 0 names it). On the
relaxed molecule and on the unrelaxed one alike, under both partitions:

- a field along z sees neither bend, and a field along x neither stretch;
- each stretch's dipole change along z opposes the oxygens' net motion —
  their charge is negative under both partitions;
- no bend moves charge into or out of the free oxygens (below
  $10^{-4}\,e$/(amu½·Å)), while the symmetric stretch moves it between
  them and the held carbon: −0.0218 (Hirshfeld) and +0.0334 (Voronoi)
  $e$/(amu½·Å) at 1312 cm⁻¹ on the relaxed molecule — the two
  partitions disagreeing even in sign.

**The symmetric stretch, forbidden in the
infrared, reads 0.5 % of the antisymmetric one** on the relaxed molecule
(1.13 against 215.3 km/mol, Hirshfeld), not zero: the computed modes themselves are not
quite the symmetric pair — the oxygens' z components (−0.164, 0.189) give an
in-phase mixing whose square, 0.0050, is the measured ratio. With the carbon
held the two stretches lie close (1250 and 1312 cm⁻¹), so the slightest
difference between the two oxygens mixes them. **The mesh is what made the
difference**: relaxing to 0.001 eV/Å instead of 0.01 changes nothing (the
relaxation had reached 0.0009 eV/Å either way), while raising `MeshCutoff`
from 150 to 500 Ry gives the symmetric pair. On a 500 Ry CO₂ relaxed more
tightly (to 0.001 eV/Å; made by hand, not carried) the oxygens' z
components are 0.17675 and 0.17682,
and the symmetric stretch reads $6.5\times10^{-8}$ of the other under
Hirshfeld (216.5 km/mol against $1.4\times10^{-5}$) and $1.2\times10^{-5}$
under Voronoi. The carried CO₂, also at 500 Ry (§ 3.2b; its numbers
printed in § 2.3), is nearly the pair and no closer (its oxygens' z
components 0.17644 and 0.17712, § 3.2b): its symmetric stretch reads $3.9\times10^{-6}$ of the
other under Hirshfeld and $2.8\times10^{-5}$ under Voronoi. What sets the
two 500 Ry runs apart is not established. The same
cutoff moves the bend from 281 to 325 cm⁻¹ and the stretches by 6 cm⁻¹. A
leftover of this kind is the calculation's mesh, read beside the values,
never corrected (§ 6, the charges' grain).

**CO₂'s Raman at 633 nm** is the infrared's mirror — the centre of
symmetry's mutual exclusion — up to the same mesh mixing: on the test
suite's CO₂ the antisymmetric stretch keeps 0.5 % of the symmetric one's
strength, on the carried one $3.7\times10^{-6}$ — both measured in § 3.2b,
beside a 500 Ry CO₂ pushed by the other Raman step.

**The route of § 3, end to end on H₂** (a 10 Å box, SIESTA 5.4.2, run by
hand outside molbuilder's job system: the route's first test). The
relaxation, the force-constant run and three optical single points — the
equilibrium and $\pm\delta Q$ along the one mode, 4271 cm⁻¹ — ran in 46 s
on two ranks, each call starting from the density before it: frame 0, read
at the force-constant run's own reference density, converged in one SCF
iteration, a displaced frame in four. $\alpha_{zz}(0)$ = 1.32 Å³ and
1.36 Å³ at 633 nm (the molecule's measured 1.0 Å³ along the bond: the
independent-state picture of § 3.3, no local field);
$\partial\alpha_{zz}/\partial Q$ = 4.84 Å²/amu½ static and 5.08 at
633 nm, so $R(\hat z)$ = 23.4 and 25.8 Å⁴/amu — non-zero for the one mode
of H₂, Raman-active and infrared-silent. The broadening composes exactly
after the run (§ 3.2a, step 2; H₂'s gap is far above zero): the 0.001 Ry
spectrum convolved to 0.01 and 0.1 Ry gives the direct runs' $\alpha$ to
four decimals, and the width moves $\alpha$ by 0.6 % between 0.0136 and
1.36 eV.

**A metal's own atoms moving** (the hydrogen chain of § 2.4, its two free
atoms links of the chain, SIESTA SZ, 150 Ry, the SCF at Γ, run by
molbuilder and read through `molbuilder.postprocess.raman_view`):

| | optical k-point grid Γ | 1×1×8 |
|---|---|---|
| frame 0: largest $\varepsilon_2$ · f-sum · $\alpha$ static | $4.5\times10^{-9}$ · 0.0 · $2\times10^{-9}$ Å³ | $9.5\times10^{-10}$ · 0.0 · $4\times10^{-9}$ Å³ |
| the 2548 cm⁻¹ stretch: $\alpha(+\delta Q)$ / $\alpha(-\delta Q)$, static | 0.366 / 0.363 Å³ | 75,600 / 75,900 Å³ |
| the same at 633 nm | 0.535 / 0.531 Å³ | −214 / −214 Å³ |
| static $\alpha$, the width 0.027 → 0.1 eV | +0.04 % | +48 % |
| $\alpha$ at 633 nm, the same | +0.2 % | +3 % |

One orbital per atom makes one band: the straight chain has no interband
pair, and its plasma frequency counted no state within the broadening of the
Fermi level (0.0). A displacement either way opens a gap at the Fermi level
(§ 3.1) — the denser k-point grid samples it, from 0.003 eV — so $\alpha$ jumps from
nothing to the same value at both sides, and the four bends are imaginary
(−666, −481 cm⁻¹): the straight chain is unstable sideways. What it shows is
the route's limit, not a junction's number: a free atom that is part of the
metal, and the static value beside a metal (§ 3.1).

**Not compared**: SIESTA's infrared (§ 2) and Raman (§ 3) against PySCF's
on one molecule whose answer is known independently. Two facts such a
comparison rests on are this chapter's: a molecule with nothing held is free, and
`infrared_view` gives its orientation average directly, the number PySCF's
`ir_intensity_km_mol` is (§ 2.3); and $R_\nu(\hat e)$ is one component from
independent states, where PySCF's Raman activity is the orientation-averaged
$45a'^2+7\gamma'^2$ from coupled-perturbed theory (§ 3.2) — related, not the
same number.

---

## 8. What the method assumes

1. **Point charges** (infrared): the free atoms' dipole is their partial
   charges at their positions; each atom's own dipole is not in it, and two
   partitions give two answers.
2. **Independent states** (Raman): SIESTA's optical calculation, without
   local-field effects (§ 3.3; claim 1, § 8a).
3. **The metal** (Raman): no free-electron (Drude) term is added, so the
   static value beside a metal is not defined and the laser's is the
   steadier, not shown to be a property of the cell; the contact gold's response is kept in the whole cell's number; the far gold cancels between the frames
   only where it is computed alike at both; a free atom that is part of the
   metal can make $\alpha$ jump with the displacement (§ 3.1; claims 4
   and 5, § 8a).
4. **The polarizability at the laser's frequency** (Raman), from
   independent states — pre-resonance included, the laser's own; the static
   value beside it, the textbook activity, away from every resonance
   (claims 12 and 14, § 8a).
5. **Harmonic modes**, and derivatives taken in their linear range (claim 16,
   § 8a).
6. **Light in vacuum**: the field at the molecule is the incident light's,
   along ê; a metal's enhancement or screening of it is not in the number
   (§ 0; claim 15, § 8a).

---

## 8a. The Raman claims, and where each stands

*(The person, 2026-12-18: "put this discussion into a Raman-specific
document so we can keep track of it. we need context and make sure that the
notes says that these need further investigation. some of these statements
are reasonable but some may not be right or overstated.")*

The chapters make claims about how far the Raman numbers can be trusted —
this one, [`engines/vibration.md`](?doc=engines/vibration.md) (PySCF's
Raman, § 4.6), [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) and [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) (SIESTA's) and
[`science/normal-modes.md`](?doc=science/normal-modes.md). Each is listed here as
the chapter made it, numbered claim 1 to claim 17 (cited so from another
document too: *claim 17 of § 8a*), with what it rests on: **the code** —
what molbuilder or the engine does by construction; **argued** — reasoned
in a chapter, not measured; **paper** — a cited publication, not measured
here; **estimated** — scaled from a measurement; **assumption** — a premise
of the method; **not shown** — asserted, and no run shows it yet;
**refuted** — a run showed it wrong. This section sets no rule — the chapter
that makes a claim does, and where the two disagree, the disagreement is a
finding. Each row's evidence was read again against the code, the tests and
this chapter's measurements on 2026-12-24.

**Where they stand** *(the person, 2026-12-26)*:

- **Limits of the method, stated and closed** — claims 1, 7, 9, 12, 13, 14,
  15, 16 and 17: each is what the method or the engine does, or (9) an
  estimate said as one; claim 17 was refuted by a run for CO₂ with the light
  across its axis, and the chapter that made it says so now.
- **Said as far as they are shown** — claims 2, 3, 4, 5 and 10: the chapters
  that made them now say what is shown and what is not, in their own words.
- **Untested, stated as a limit** — claim 6: no run is made for it. Every
  mode's strength is shown with its settings beside it, and nothing is
  decided from it but by the person (the person: *"the number is still a
  number and it is displayed"*). The one measured sensitivity — the width
  moving a strength 2.3-fold — is on one mode, at 243 cm⁻¹ (§ 3.2a), what
  it moves not shown; no other mode is checked.
- **Untested until the plan's items are taken up** — claim 8, by the
  junction's check of the cutoffs (reading a run already made), and claim
  11, by how the pushes converge; claim 10's comparison is the two engines
  on one molecule ([`plans/plan.md`](?doc=plans/plan.md), *Only the
  person's Sol runs can show* and *New science, and the runs that would
  validate it*).

**Two engines, two numbers.** Several claims are about one engine, and the
two compute different things, side by side in § 3's table (*Static, or at
the laser — in plain words*).

So the two numbers are **not the same quantity**: one an average over every
orientation, the other one direction's share, and from two levels of theory
(claim 10).

| claim | the claim | where it is made | basis | what it rests on, and why it may be wrong or overstated |
|---|---|---|---|---|
| 1 | SIESTA's $\alpha$ comes from independent electrons: each answers the light alone, with no correction for the field the other electrons' response sets up (*no local field*) | § 3.3 | the code | a fact of SIESTA's optical calculation (its manual's "simplest approach", `Src/optical.F`); what it costs is claims 2 and 3 |
| 2 | for aromatic molecules this gives $\alpha$ about **twice** the coupled answer, an error **much the same for every mode** | § 3.3 | paper [Apra2020] | shown for aromatic molecules alone, not for a molecule between gold; "the same for every mode" is not measured here |
| 3 | so **ratios between modes are more trustworthy than absolute values** | § 3.3 | argued, from claim 2 | holds only if claim 2's error is the same for every mode — untested, and less likely where modes touch the gold differently |
| 4 | beside a metal the zero-colour value means nothing (no term for the metal's free electrons is added), so **the value at the laser is the one to read** | § 3.1, § 3.2a, § 8 | argued | the laser's value beside a metal is not shown meaningful either: on the hydrogen chain $\alpha$ at 633 nm went from 0.535 Å³ to −214 Å³ with the optical k-point grid alone (§ 7); on the gold–BDT–gold junction $\alpha$ at 633 nm is **negative**, about −6,700 Å³ (§ 3.1b). What is shown is that it is the steadier of the two: on the junction's mode 26 two runs at different cutoffs and widths agree at 633 nm within 6.5 % (0.6 % read at one width), where the static strength moves 3.7-fold (§ 3.2a) |
| 5 | the number is the whole cell's: the contact gold's response is in it; the far gold's cancels between the two pushes, where it is computed alike | § 3.4 | argued | how much of a mode's strength is the molecule's and how much the gold's is not known on any junction |
| 6 | each mode's value is a **small difference of two large numbers**: the k-points, the broadening and the number of bands decide whether it stands above the noise | § 3.3 | argued | on the junction's mode 26 the broadening moved the strength at 633 nm 2.3-fold — 3,942 Å⁴/amu read at 0.027 eV, 1,717 at 0.1 eV — and the cutoff under 1 % (§ 3.2a); no optical k-point grid or band count has been varied on a junction's mode, and no mode's strength is shown to stand above what these settings move |
| 7 | **the cutoff changes only the Raman numbers**, never the frequencies, the modes or the infrared | § 3.1a; [`engines/vibration.md`](?doc=engines/vibration.md) § 3.1 (its tiers); [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3 | the code | the *Optical spectrum cutoff* reaches the optical calls' decks alone (its catalogue row's `stages = ["optical"]`), so the force-constant call — the frequencies, the modes and the infrared — never reads it, and a *Refine Raman* stage takes that call over whole. Whether it reaches the optical calls' own SCF would move only their $\alpha$: claim 8's question, not this one |
| 8 | a **coarse cutoff ranks the modes** as a finer one would — what Raman in steps rests on | [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3 | not shown | measured on $\alpha$ at rest (cut at 5 eV, 15.6 % off at 633 nm and 7.3 % at 785 nm, § 3.1c) and on single modes' change — the junction's mode 26, its spectra cut at 5 eV, 1,703 against 1,717 Å⁴/amu (§ 3.2a); CO₂'s symmetric stretch 18 % off cut at 10.2 eV and 0.35 % at 20.4 eV (§ 3.1a) — but no run compares the order of several modes between a coarse cutoff and a fine one. Each mode's move at three lower cuts is read from its own spectra (§ 3.1d, *Where the estimate says something*) |
| 9 | a SIESTA optical call takes about 5 min at 3 eV, 18 min at 5 eV, 1.2 h at 10 eV and 3.4 h at 20 eV on the junction, 16 ranks (the 2026-12-05 run, § 0.3) | § 3.1b; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3 | **estimated** | only the call at 40.8 eV was timed, 8.1 h; the rest are scaled from the share of its pairs each cutoff keeps |
| 10 | SIESTA's one-direction strength and PySCF's orientation-averaged activity are "related, not the same number" | § 3.2, § 7 | argued | the orientation average of one direction's component is written out — $(45a'^2+4\gamma'^2)/45$ against Placzek's $45a'^2+7\gamma'^2$ (§ 3.2) — but the engines differ besides in their theory (independent states against coupled-perturbed) and in colour (the laser against static); whether the two can be compared like for like is open, and no molecule has been run on both (§ 7, *Not compared*) |
| 11 | the default push, half a mode's zero-point amplitude, is small enough for the change to be linear and large enough to stand above the noise | § 3.2b; [`science/normal-modes.md`](?doc=science/normal-modes.md) § 4b.6 | argued | measured on one molecule: CO₂'s symmetric stretch (500 Ry) reads 45.385 and 45.323 Å⁴/amu at pushes of 0.0212 and 0.0101 Å — 0.14 % apart, the curve's term — and its mixed stretch the same share of it at both (§ 3.2b; `tests/test_siesta_raman_step_e2e.py` holds both on every run). Not measured on a soft mode, which the zero-point rule pushes furthest, nor on a junction's mode; the leftover a forbidden mode carries — where each SCF stopped — is not estimated beside a metal |
| 12 | PySCF's Raman is **static**: no laser colour, no pre-resonance | [`engines/vibration.md`](?doc=engines/vibration.md) § 4.6 | the code | the deck asks PySCF's static coupled-perturbed polarizability (`mf.Polarizability().polarizability()`); whether a colour-dependent $\alpha$ would be worth its cost is not studied |
| 13 | with a solvent model (PCM), PySCF's Raman leaves the solvent's response out; a warning names it | [`engines/vibration.md`](?doc=engines/vibration.md) § 4.6 | the code | the settings' warning and the Methods text both name it (`molbuilder.pyscf.scf_setup.solvent_left_out`); its size is not measured |
| 14 | these are **strengths, not measured intensities**: no laser $(\tilde\nu_L-\tilde\nu)^4$ factor, no temperature factor | § 3.1, § 3.2a; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2 | the code | neither factor is applied, on either engine; a measured spectrum differs by them |
| 15 | light in vacuum: the field at the molecule is the incoming light's; no enhancement or screening by the metal | § 8, item 6 | assumption | on a gold junction a measured Raman spectrum is shaped by the gold's enhancement (as in surface-enhanced Raman, SERS), which this number leaves out — it is not what an experiment on a junction measures |
| 16 | the vibrations are harmonic, and the changes are taken where they are linear | § 8, item 5 | assumption | soft modes — twists, the molecule rocking against the gold — are where this is weakest |
| 17 | a molecule's stage takes a tier above its gap — CO₂'s, 8.4 eV, the medium tier or the tight | [`engines/vibration.md`](?doc=engines/vibration.md) § 3.1 (its tiers) | **refuted for CO₂ with the light across its axis** — the Sol run of 2026-12-18 (`molbuilder-proof/spectrum/CO2`, SIESTA 5.4.2, SZ, medium tier, *Light along* (0, 0, 1), the molecule along x) | above the gap is not enough: the window must hold a transition the light's direction drives. CO₂'s 8.4–10 eV pairs are π→π\* (πg→πu\*, Σu⁺: polarized along the axis); light across the axis needs a σ level (πg→σu\*, Πu), above 10 eV. Every call's ε₂ peaked near 3×10⁻¹⁰ and its f-sum was 0, so $\alpha$ and every $d\alpha/dQ$ were about zero — the pushes themselves ran, each call at its own geometry and energy. The chapter says so now: a CO₂ stage takes the tight tier, or light along its axis. Whether the tight tier serves is shown by the same run's *Refine Raman* stage at 20 eV ([`plans/plan.md`](?doc=plans/plan.md), *Only the person's Sol runs can show*) |

---

## 9. Words used here

Words shared across the documents are in the README's *Words this repository
uses in a specific way* and the science glossary,
[`science/overview.md`](?doc=science/overview.md) § 8; this list keeps the
chapter's own.

| word | what it means here |
|---|---|
| **mode** | one pattern in which the free atoms move together, with one frequency ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.3) |
| **antisymmetric, symmetric stretch** | the carried CO₂'s modes 3 and 4: in the antisymmetric stretch one C–O bond shortens as the other lengthens; in the symmetric stretch both bonds lengthen together ([`engines/vibration.md`](?doc=engines/vibration.md) § 1.5) |
| **force-constant run** | SIESTA nudging each free atom both ways along x, y and z and recording the forces — the vibration's own SIESTA run |
| **partial charge** | the charge a partition gives one atom: its valence charge less the electrons assigned to it (§ 1a) |
| **dipole change** | how the molecule's charge distribution shifts as it moves along a mode — what infrared sees (§ 2) |
| **polarizability** | how easily light's field shifts the electrons — what Raman sees through its change (§ 3) |
| **activity** (PySCF) | the Raman number averaged over every orientation of the molecule, Placzek's $45a'^2+7\gamma'^2$, Å⁴/amu (§ 3.2) |
| **strength** (SIESTA) | the Raman number for light along one fixed direction, at one laser, $R_\nu(\hat e)$, Å⁴/amu (§ 3.2) |
| **intensity** | what a spectrometer counts: the strength times the laser and temperature factors molbuilder does not apply (§ 3.2a; claim 14, § 8a) |
| **dielectric function** $\varepsilon$ | the material's response to light; its imaginary part $\varepsilon_2$ is the absorption, its real part $\varepsilon_1$ at zero frequency gives the static polarizability |
| **the optical calculation** | SIESTA's `OpticalCalculation`: $\varepsilon_2$ from the couplings between its occupied and empty states (§ 3.1) |
| **static** | at zero frequency — away from the molecule's electronic resonances |
| **oscillator strength** | how strongly light couples one filled state to one empty one, times their gap — what that pair adds to the absorption (§ 3.1a) |
| **the optical spectrum cutoff** | `Optical.Energy.Maximum`: the largest gap a pair of states may have to be computed — not *the cut* below (§ 3.1a) |
| **broadening** (*Optical resolution*) | the width each absorption line is spread over, in eV (`Optical.Broaden`); asked after the run, never narrower than the run's own (§ 3.2a, step 2) |
| **frame set** | a few geometries of the molecule, each its own frame with its weight — one mode's own frames, or snapshots of every mode — written by the motion toolkit ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)) |
| **single point** | one SIESTA solution at one fixed geometry, nothing moved |
| **zero-point amplitude** | how far a mode's coordinate spreads in its lowest state, $Q_{\mathrm{zp}} = \sqrt{\hbar/2\omega}$; times $\max_k\lvert\mathbf L_k\rvert$, how far the atom that moves most moves (§ 4) |
| **the Raman step** | how far each Raman frame is pushed along its mode, $\delta Q$: the force-constant run's own step for every mode, or a fraction of each mode's zero-point amplitude (§ 3.2) |
| **channel** | one kind of strength — the infrared, or the Raman — judged on its own, with its own unit, its own strongest mode and its own cut |
| **verdict** | a mode's answer in one channel: active, inactive, or none where no real mode's strength was computed to judge by (`ir_active`, `raman_active`; [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6) |
| **active** (infrared-active, Raman-active) | a mode whose strength lies above the cut, in a channel that holds a band — the verdict of the one rule both channels and both engines take ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6; why, § 3.2b) |
| **real mode** | a mode whose frequency is real — not imaginary, its wavenumber not negative; only a real mode's strength is ever the reference a share is taken of |
| **the share** | the fraction of the strongest real mode's strength the cut is drawn at — the person's, asked when the results are read; a ten-thousandth by default, and the stored classes always at it |
| **the cut** | the line a channel's verdicts are given by: the share times the strongest real mode's strength, in the channel's unit, stated with every view |
| **band** | a channel holds one when its strongest real mode's strength lies above the channel's band floor (`present_floor`, [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6); with none, every mode with a strength is inactive |
| **the widest gap** | the largest step between neighbouring strengths on a log scale, its width in decades and the two strengths it lies between — stated beside the cut, never deciding |
| **leftover** | what a computed strength holds that is not the physics: an SCF stopped at its tolerance, rounding, the mesh — a symmetry-forbidden mode's whole strength (§ 3.2b) |
| **view** | a number computed from the result when asked and never stored in it — the infrared and Raman strengths, their marks and the cut ([`engines/vibration.md`](?doc=engines/vibration.md) § 12) |
| **the optical phase** | the SIESTA vibration run's phase after its force constants: one single point with the optical calculation per frame — the equilibrium and $\pm\delta Q$ along every mode, those of the modes off left out — each a SIESTA call in its own folder of the run ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)) |
| ***Refine Raman* stage**, **merged** | a later stage that takes the first stage's force constants over and recomputes chosen modes' Raman at its own cutoff; the calculation's table read across the stages — *merged* — takes each mode's strength from the stage with the finest cutoff that computed it ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3) |
| **claim** (1–17) | a statement the chapters make about the Raman numbers, listed in § 8a with what it rests on and where it stands — not a rule |

---

## References

Each paper checked against Crossref (the first seven on 2026-10-24,
[PerdewLevy1983] and [ShamSchluter1983] on 2026-12-25, the others on 2026-10-27); the full entries are in `docs/science/references.bib`, and each
key here says what it supports.

- [Soler2002] — the SIESTA method.
- [Garcia2020] — SIESTA's recent developments and applications.
- [Hirshfeld1977] — bonded-atom (Hirshfeld) partial charges.
- [FonsecaGuerra2004] — Voronoi deformation density charges, assessed against Mulliken, Bader, Hirshfeld and Weinhold.
- [KingSmith1993] — the Berry-phase polarization of an insulator.
- [Porezag1996] — infrared intensities and Raman activities in density-functional theory.
- [Gillet2013] — the Raman tensor at a laser: the complex susceptibility's change, its squared modulus; the broadening at least the spacing between transitions; a Raman derivative's slow k-point convergence.
- [Zayak2011] — chemical Raman enhancement on a periodic Au(111) slab; the far gold infinitely heavy.
- [Prandini2019] — a metal's dielectric function, its intraband term and k-point grids.
- [Jensen2005a] — the polarizability with a finite lifetime.
- [Jensen2005b] — Raman from derivatives of the frequency-dependent polarizability.
- [Saikin2009] — benzenethiol on silver clusters; the damping's role.
- [Zhao2006] — pyridine–Ag₂₀; chemical, charge-transfer and field enhancement.
- [Aikens2006] — pyridine with Au₂₀.
- [Galperin2008] — a junction's optical response projected on the molecule.
- [Oren2012] — Raman of a junction by charge transfer.
- [Ward2007] — measured Raman in electromigrated gaps.
- [Taghizadeh2020] — Raman from the frequency-dependent dielectric function's finite differences.
- [Apra2020] — uncoupled against coupled polarizabilities.
- [Halls1999] — Raman intensities by method.
- [Heeger1988] — a half-filled chain's dimerization.
- [Frederiksen2007] — a junction's vibrations in a dynamic region, the rest fixed.
- [SiestaOptical2021] — the SIESTA developers' school tutorial (2021) on optical properties: what a DZP basis and a fuller one describe.
- [Greenler1966] — the infrared of adsorbed molecules on metal surfaces by reflection.
- [Hoffmann1983] — infrared reflection–absorption spectroscopy of adsorbed molecules.
- [Zaitsev2018] — the vibrations of PTCDA on Ag(111).
- [Zhou2021] — the infrared activities of species adsorbed on metal surfaces.
- [Bengtsson1999] — the dipole correction for surface supercells.
- [Resta1994] — the macroscopic polarization of crystalline dielectrics by the geometric phase.
- [RestaVanderbilt2007] — the modern theory of polarization.
- [Shockley1938] — currents induced in conductors by a moving charge.
- [Ramo1939] — currents induced by electron motion.
- [Ward2008] — conduction and Raman measured together in molecular junctions.
- [TroisiRatner2006] — propensity rules for inelastic electron tunnelling spectra.
- [Paulsson2008] — inelastic propensity rules for nanoscale junctions, unified.
- [HaidukeBruns2005] — a dipole derivative decomposed into charge, charge-flux and dipole-flux terms.
- [Vester2024] — the partial Hessian approximation assessed in vibrational analysis.
- [PerdewLevy1983] — the exact Kohn–Sham gap below the fundamental one, by the derivative discontinuity.
- [ShamSchluter1983] — the fundamental gap in density-functional theory, the Kohn–Sham gap below it.
- SIESTA 5.4.2 manual, `OpticalCalculation`, `Optical.*`, `Charge.Hirshfeld`,
  `BornCharge` and `PolarizationGrids`; its source `Src/optical.F`,
  `Src/partial_charges.F90`, `Src/grdsam.F`, `Src/siesta_analysis.F90`,
  `Src/siesta.F`; `Util/Optical/README`.
