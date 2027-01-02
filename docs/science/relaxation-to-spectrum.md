# From a relaxed structure to its spectrum — held atoms, one geometry, and the settings between

**Role:** science reference
**Domain:** science
**Companions:** [`science/normal-modes.md`](?doc=science/normal-modes.md) (the partial
Hessian, the count of modes, the constrained minimum);
[`engines/vibration.md`](?doc=engines/vibration.md) (§ 2.2 *Structure is
already relaxed* and the relaxation record, § 2.3a the two held labels, § 5
the SIESTA route); [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
(the optical calls and their cost);
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) and
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) (the
frames); [`engines/transport.md`](?doc=engines/transport.md) (§ 2a.9, § 3.1:
the frame set, and the settings a transport calculation takes from it).

A junction is relaxed once, under settings dense enough for transport. Its
geometry then travels, unmoved, into a vibration that holds most of its atoms
to save computation and may run under cheaper settings, and from the
vibration into the frames a transport calculation averages over. This
chapter follows that one geometry along the road: what holding atoms saves,
what *relaxed* still means once the settings change, what the force such a
geometry shows does and does not do to the modes, which k-point settings
belong to the model, and what to choose when the geometry is a fixed
starting point that must not be relaxed again *(the person, 2026-12-21: "we
cannot afford to relax a structure of a fixed snapshot because that's our
starting point")*.

> **In short.**
> - **The road.** One relaxation under settings A, holding the electrodes;
>   its geometry carried unchanged into a vibration that holds more atoms,
>   under settings B; the modes made into frames around that same geometry;
>   the frames computed by transport under A again (§ 1). B is the only
>   place the settings may differ.
> - **What holding saves.** The number of SCFs, $1 + 6\,N_{\mathrm{free}}$,
>   never the size of one: every held atom stays in every SCF. On the
>   measured gold–BDT–gold junction, 121 SCFs where nothing held would take
>   1,873 (§ 2).
> - **Relaxed, with atoms held.** The free atoms' forces vanish; the held
>   atoms carry the constraint. Holding *more* for the spectrum keeps the
>   relaxation's verdict; freeing an atom it held breaks it (§ 3).
> - **A force belongs to the geometry and the settings.** The same
>   coordinates, at rest under A (0.0047 eV/Å), showed 0.38 eV/Å under B
>   on the measured junction, at the gold–sulfur contacts (§ 4).
> - **What that force does.** Nothing to the force constants: they are B's
>   curvature at the carried geometry (the relaxed coordinates, passed on
>   unmoved), not at B's own rest. How much each
>   mode's frequency changes over the step to that rest, estimated along its
>   stiff part: every mode above 150 cm⁻¹ but one by −3.9 % to +1.6 %, one
>   contact mode by −11 %: overall, the lower a mode's wavenumber, the
>   larger its relative error (§ 5). That is one part of B's error against
>   A; the other — B's curvature against A's, each at its own rest — is not
>   measured (§ 5.4).
> - **k-points.** The SCF grid and its offset are part of the model; the
>   optical grid is not (§ 6).
> - **A fixed snapshot.** It cannot be relaxed under B: it is where the
>   transport, under A, is at rest. Give the vibration A's model, which
>   removes the force at its cost, or keep B, whose error against A is
>   estimated only in part: § 5 estimates the part from being off B's own
>   rest — the contact mode 11 % lower there — not B's own difference from
>   A, which may add to it or cancel it (§ 7).
>   Downstream, a frequency error reaches the frames as their spread and the
>   transport as its average: off by 11 %, a contact mode's frames are about
>   a tenth wider or narrower at 300 K, a few percent on the average
>   transmission in a model of one contact bond (§ 8).
> - **What is measured, estimated, derived, not known** — § 9; what would
>   settle the rest, and why none of it is run — § 10.

---

## 0. The question

The person has a junction — gold, a molecule, gold — relaxed by an
optimization under settings A, holding the electrode blocks. On the measured
junction, A was a 5×5×1 k-point grid, a 400 Ry real-space grid cutoff and an
orbital confinement (`PAO.EnergyShift`) of 0.005 Ry. For the spectrum two
savings are wanted: hold more atoms — everything but the molecule and a few
surface gold atoms — and, often, run cheaper settings B. And the geometry
must not move: it is frame 0 of the frame set the transport averages over,
and the transport computes under A.

Five questions follow:

| | the question | § |
|---|---|---|
| 1 | what does holding atoms save, and what does it cost the answer? | 2 |
| 2 | is the carried geometry still at rest for the vibration? | 3, 4 |
| 3 | what does a force left by other settings do to the modes? | 5 |
| 4 | which k-point settings are part of the model, and how are they set? | 6, 7 |
| 5 | what reaches the frames and the transport? | 8 |

A molecule in a box — H₂O, CO₂ — meets none of this at the k-points: nothing
repeats, one k-point is exact, and A's grid and B's are the same 1×1×1. The
question is a periodic cell's: a slab, a junction, a wire.

---

## 1. The road, one picture

```mermaid
flowchart TB
    subgraph SA["settings A — the relaxation's model"]
        direction TB
        B0["<b>the junction, built once</b><br/>electrode blocks: <code>frozen_atoms</code><br/>gold beyond the contact atoms: <code>frozen_for_spectrum</code><br/>(engines/vibration.md § 2.3a)"]
        R0["<b>the optimization</b>, SIESTA, under A<br/>holds <code>frozen_atoms</code> alone; every free atom<br/>moved until its force is below the tolerance"]
        P0["<b>the structure pair</b>, saved from Results<br/>the geometry · both labels ·<br/><code>info.relaxation</code> (run, tolerance, largest force,<br/>atoms held, fingerprint) · <code>info.calculation</code> = A"]
        B0 --> R0 --> P0
    end
    subgraph SB["settings B — the vibration's model (B = A where the person matches it, § 7)"]
        direction TB
        C1["<b>the checks before the run</b><br/><i>Structure is already relaxed</i> ticked:<br/>the record against B, each setting that differs named"]
        F1["<b>the force-constant call</b><br/>step 0 at the carried geometry: the leftover force (§ 4)<br/>then ±δ on each free coordinate:<br/>1 + 6 N_free SCFs, each of the whole cell (§ 2)"]
        M1["<b>the modes</b> — the free–free block of B's Hessian,<br/>3 N_free − n_rigid of them: patterns L and frequencies ω"]
        O1["<b>the optical calls</b> (Raman asked)<br/>1 + 2N single points, the whole cell's electrons,<br/>summed over the optical k-point grid (§ 6.3)"]
        C1 --> F1 --> M1 --> O1
    end
    subgraph SC["back to settings A — the transport's model"]
        direction TB
        FR["<b>the frame set</b><br/>frame 0 = the carried geometry, unmoved<br/>frame f = R₀ + Σ Q L; frame 0's <code>info.calculation</code> = A"]
        T1["<b>the transport</b> cites the frame set<br/>its model answered from frame 0's record: A<br/>T(E) at every frame, averaged by weight"]
        FR --> T1
    end
    P0 -->|"the geometry, unmoved;<br/>held: both labels"| C1
    M1 -->|"the patterns and frequencies"| FR
    P0 -.->|"A, by the record frame 0 keeps"| FR
```

**What travels along each arrow, and whose rule it is:**

| from → to | what travels | the rule |
|---|---|---|
| optimization → structure pair | the geometry; both held labels on their atoms; `info.relaxation` — the run, its tolerance, the largest force over its free atoms, the atoms it held, the geometry's fingerprint; `info.calculation` — the level of theory its deck stated | [`model/parse.md`](?doc=model/parse.md) § 5b.1; [`engines/vibration.md`](?doc=engines/vibration.md) § 2.2 |
| structure pair → vibration | the geometry unmoved, read in the engine's frame; the held set, the union of the two labels; the record compared with B before the run | [`engines/vibration.md`](?doc=engines/vibration.md) § 2.2, § 2.3a |
| vibration → frame set | each mode's pattern and frequency; frame 0, the carried geometry, its `info.calculation` the relaxation's — with the box ticked, the record the structure states | [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1 (`v.relaxation_calculation`), § 5 |
| frame set → transport | every frame's geometry and weight; the model — basis, energy shift, functional, mesh, k-point grid and offset, temperature, spin — answered from frame 0's `info.calculation` | [`engines/template.md`](?doc=engines/template.md) (`citation`); [`engines/transport.md`](?doc=engines/transport.md) § 3.1 |

**The shape of the road.** Settings A and the carried geometry are a pair at
both ends: the relaxation made them so, and the transport reads them
together. The vibration in the middle is the one place where the settings
may differ from A, and everything below is about what that difference does.

---

## 2. What holding atoms saves — and what it costs the answer

### 2.1 The saving, counted

Holding atoms takes the vibration over the **free–free block** $H_{AA}$ of the
whole system's Hessian ($A$ there the free atoms — a subscript, not settings
A) — every held atom present in the energy, its nucleus
fixed — the partial Hessian of Head, Li & Jensen and Besley [Head1997,
LiJensen2002, Besley2008] ([`science/normal-modes.md`](?doc=science/normal-modes.md)
§ 4b.1, § 4b.4). On SIESTA the block is taken by finite differences: one
unmoved step, then a nudge of $\pm\delta$ along each free coordinate,

$$
N_{\mathrm{SCF}} = 1 + 6\,N_{\mathrm{free}} ,
$$

each a whole-cell SCF ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 5.4). The rule is that chapter's § 5.7: holding atoms buys exactly the
proportion of evaluations it removes, and nothing on the size of each.

On the measured gold–BDT–gold junction — 312 atoms; free, the 12 of BDT and
the four gold atoms at each contact; 292 held; 5,824 orbitals in every SCF
([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.4):

| | free atoms | SCFs, $1 + 6N_{\mathrm{free}}$ | modes, at most $3N_{\mathrm{free}}$ |
|---|---|---|---|
| as run | 20 | 121 | 60 |
| nothing held | 312 | 1,873 | 936 |

The run took its 121 steps in 3.3 h on 64 ranks
([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 5.1). Nothing held would be 15.5 times as many steps of the same size — a
count, not a timing.

**What holding does not shrink.** Every SCF is the whole cell's: the held
gold's electrons are in the density, the bonding and the screening of every
step ([`science/normal-modes.md`](?doc=science/normal-modes.md) § 4b.4). The optical
calls Raman asks for are $1 + 2N$ for $N$ modes
([`engines/vibration.md`](?doc=engines/vibration.md) § 3.1, *Compute Raman
intensities*), so holding caps how many there are; each one still solves
every electron of the cell
([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.4).

### 2.2 What holding costs the answer

Each effect is owned elsewhere; here they are side by side, because each one
meets the leftover force of § 4 on the same few modes.

1. **The clamped neighbours stiffen the contact modes.** A held atom feels
   the motion it is not allowed to answer, $F_F = -H_{FA}\,u_A$
   ([`science/normal-modes.md`](?doc=science/normal-modes.md) § 4b.4); the free
   atoms beside it move against a wall that a real electrode would not be
   ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
   § 5.7.8).
2. **The soft modes are the held model's.** The molecule's rocking and
   sliding against the electrodes are set by where the held region ends
   ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
   § 2c.5).
3. **The check is to grow the free region** — the molecule; then one gold
   layer more; then two — and compare the modes
   ([`science/normal-modes.md`](?doc=science/normal-modes.md) § 4b.6, step F). Each
   model is a structure with another held set, sent along the same road;
   matching a mode across the runs is the person's
   ([`science/normal-modes.md`](?doc=science/normal-modes.md) § 4b.9).

**Both effects land where § 4's force does: at the contacts.** A contact
mode's frequency carries the held model's error and the settings' error at
once, and nothing here separates the two.

---

## 3. What *at rest* means when atoms are held

### 3.1 The constrained minimum

A relaxation that holds atoms ends at a **constrained minimum**: the free
atoms feel no force, the held atoms generally do — they carry the constraint
([`science/normal-modes.md`](?doc=science/normal-modes.md) § 4, § 4b.4, rule R5,
stationarity asked of the free atoms only):

$$
\nabla_{\!A} E = 0 , \qquad \nabla_{\!F} E \neq 0 \text{ allowed} ,
$$

$A$ the free atoms, $F$ the held — subscripts, not settings A or a force. So *relaxed* is a statement about the free
atoms, judged on them alone, and the largest force a record keeps is the
largest over its run's free atoms. At such a point the whole-body motions
that survive the hold are exact zero modes; off it they take on a frequency
among the real vibrations ([`science/normal-modes.md`](?doc=science/normal-modes.md)
§ 4, measured on BDT in § 4.1). A junction whose deep gold is held keeps no
whole-body motion at all (§ 3.1a there), so for it the risk off the minimum
is not a spurious turn but where the curvature is taken (§ 5).

### 3.2 Holding more for the spectrum keeps the verdict

The junction's atoms fall into three groups, each labelled once, when the
structure is built ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 2.3a, *the common road*):

| the atoms | their label | the relaxation | the vibration | the transport |
|---|---|---|---|---|
| the electrode blocks | `frozen_atoms` | held | held | the leads' bulk; no frame moves them |
| the gold beyond the contact atoms | `frozen_for_spectrum` | free, and balanced | held | in the device, unmoved in every frame |
| the molecule and the few surface gold atoms at each contact | — | free | free: the modes | moved by the frames |

Let $A_r$ be the relaxation's free atoms and
$A_v \subseteq A_r$ the vibration's — the free atoms $A$ of § 3.1, each
run's own. Under the same settings,

$$
\max_{i \in A_v,\,\alpha} \lvert F_{i\alpha} \rvert
\;\le\; \max_{i \in A_r,\,\alpha} \lvert F_{i\alpha} \rvert
\;\le\; f_{\mathrm{tol}} ,
$$

$F_{i\alpha}$ a Cartesian component of atom $i$'s force — the measure the
record keeps and SIESTA's tolerance tests
([`model/parse.md`](?doc=model/parse.md) § 5b.1) — so the record's largest
force bounds the vibration's, and the verdict
carries over ([`engines/vibration.md`](?doc=engines/vibration.md) § 2.3a, the
information line). The gold held only for the spectrum was free and balanced
in the relaxation: holding it changes which atoms the Hessian moves, not
whether the geometry is at rest.

### 3.3 Freeing an atom the relaxation held breaks it

An atom the relaxation held carried an unbalanced force by construction;
freed in the vibration, the geometry is not at rest for it, and the checks
warn by name ([`engines/vibration.md`](?doc=engines/vibration.md) § 2.3a,
the warning line).

**Both statements hold under the same settings.** Under other settings a
balanced atom is no longer balanced — § 4.

---

## 4. A force belongs to the geometry and the settings

The force on an atom is the slope of an energy, and the energy is the
settings' as much as the geometry's:

$$
\mathbf F_I^{\,s}(\mathbf R) = -\,\frac{\partial E_s(\mathbf R)}{\partial \mathbf R_I}
\qquad [\text{eV/Å}] ,
$$

$s$ the settings a record compares: the k-point grid as the deck writes it,
the real-space grid cutoff, the basis and the reach of its orbitals
(`PAO.EnergyShift`), the functional, the electronic temperature, the charge
and spin ([`engines/vibration.md`](?doc=engines/vibration.md) § 2.2;
[`model/parse.md`](?doc=model/parse.md) § 5b). The relaxation finds
$\mathbf R_A^\ast$, where $\mathbf F^{A}$ is below its tolerance on the free
atoms. The vibration computes $\mathbf F^{B}(\mathbf R_A^\ast)$ at its
unmoved first step, and where B differs from A that force is not zero:
$\mathbf R_A^\ast$ is A's rest, not B's.

![One geometry under two settings: the carried geometry at A's rest shows a force under B, B's slope there; B's own rest lies elsewhere](img/relaxation-to-spectrum/two-surfaces.svg)

*Computed by* — two Morse curves, `scripts/science_figures.py`
(`fig_rs_two_surfaces`): a schematic with illustrative parameters, not the
junction's.

### 4.1 Measured on a gold–BDT–gold junction

A person's SIESTA vibration: its 20 free atoms the molecule and the eight
gold atoms at its two contacts, the deeper gold held.

| | the relaxation (A) | the vibration (B) |
|---|---|---|
| k-point grid | 5×5×1 | 1×1×1 |
| real-space grid cutoff (`MeshCutoff`) | 400 Ry | 300 Ry |
| orbital confinement (`PAO.EnergyShift`) | 0.005 Ry | 0.01 Ry |
| largest force on the free atoms, the same coordinates | 0.0047 eV/Å | **0.38 eV/Å** |

**Where it sits: at the contacts.** 0.31–0.38 eV/Å on the gold atoms bonded
to sulfur and 0.26 eV/Å on each sulfur, all along z; at most 0.13 eV/Å on a
carbon and 0.15 eV/Å on a hydrogen. The two models disagree at the
gold–sulfur bond, not inside the ring.

**What the measurement cannot separate.** Three settings changed at once.
The k-point grid samples the metal's states, the real-space grid and the
orbitals' reach shape the density at the bond; the share each has in the
0.38 eV/Å is not measured (§ 7.4, § 10).

molbuilder names each setting that differs before the run, says what that
does with § 5.2's numbers, and reports the force against the
tolerance after it ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 2.2, § 2.2a, § 5.5).

---

## 5. What the leftover force does

### 5.1 Nothing to the force constants

Expand the force about the carried geometry $\mathbf R$ along one free
coordinate $j$, with $H$ the Hessian, $T$ the third and $U$ the fourth
derivatives of the energy (each symmetric in its indices):

$$
F_i(\mathbf R \pm \delta\,\mathbf e_j)
= F_i(\mathbf R) \mp H_{ij}\,\delta - \tfrac12\,T_{ijj}\,\delta^2
  \mp \tfrac16\,U_{ijjj}\,\delta^3 + \dots
$$

The central difference — the two sides of each nudge SIESTA writes,
averaged by the run's result writer
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8; [`engines/vibration.md`](?doc=engines/vibration.md) § 5.5;
`parse/engines/siesta_fc.py`) — is

$$
-\,\frac{F_i(\mathbf R + \delta\,\mathbf e_j) - F_i(\mathbf R - \delta\,\mathbf e_j)}{2\delta}
= H_{ij} + \tfrac16\,U_{ijjj}\,\delta^2 + \dots
$$

The force present at $\mathbf R$, $F_i(\mathbf R)$, cancels exactly between
the two sides, and SIESTA also subtracts the unmoved step's forces from every
nudge's (`Src/ofc.f90`). **The force constants are the curvature of $E_B$ at
the geometry as given; the leftover force is not in them.**

### 5.2 What it does: the curvature is taken away from B's rest

A curvature changes as the atoms move. B's own rest lies a step
$\Delta\mathbf x$ away, and to first order

$$
\Delta\mathbf x \approx H^{-1}\,\mathbf F^{B}(\mathbf R_A^\ast) ,
\qquad
H_{ij}(\mathbf R_B^\ast) \approx H_{ij}(\mathbf R_A^\ast) + \sum_k T_{ijk}\,\Delta x_k .
$$

The run's own files size both. Its force constants and its leftover force
give $\Delta\mathbf x$. The two one-sided constants of each nudge differ by
how the curvature changes along the nudged coordinate:

$$
k^{\pm}_{ij} = \mp\,\frac{F_i(\mathbf R \pm \delta\,\mathbf e_j) - F_i(\mathbf R)}{\delta}
= H_{ij} \pm \tfrac12\,T_{ijj}\,\delta + O(\delta^2) ,
\qquad
k^{+}_{ij} - k^{-}_{ij} = T_{ijj}\,\delta + O(\delta^3) .
$$

By $T$'s symmetry that gives every term with a repeated index, and none with
three different ones.

On the measured junction:

- **The step to rest.** The ring's C–C bonds change by at most 0.001 Å, C–H
  by 0.003–0.004 Å, C–S by 0.010–0.012 Å, Au–S by −0.02 to +0.09 Å; along
  the softest motions the whole molecule tilts and slides by up to 0.2 Å
  without changing a bond. The Au–S change and the tilt come mostly through
  the soft modes — the stiff part of the step moves no atom more than
  0.019 Å, so at least 0.05 Å of the Au–S change is the soft part's — where
  $H^{-1}$ divides by the smallest curvatures: they are a straight-line
  extrapolation along the least sure part of the surface, an order of
  magnitude.
- **The frequencies over that step**, taken along its stiff part alone —
  its projection on the modes above 150 cm⁻¹: every mode above 150 cm⁻¹ but
  one moves by **−3.9 % to +1.6 %**. The ring stretches at 1300–1530 cm⁻¹
  move by under 1 %; the C–H stretches by +1.3 to +1.6 % (+40 to
  +48 cm⁻¹). The one exception is a **contact mode at 327 cm⁻¹, by
  −11 %**.
- **Below 150 cm⁻¹** — the gold, and the molecule's tilts — the 30 modes
  move by 0.6 cm⁻¹ in the median, but for the two softest, at 35 and
  52 cm⁻¹, the estimated change exceeds the curvature itself: they are
  fragile, and these numbers say nothing more about them.
- **Overall**, the lower a mode's wavenumber, the larger its relative error:
  a curvature error weighs on a frequency as $1/\omega^2$, and a leftover
  force is one a stiff mode's restoring force dwarfs and a soft mode's does
  not ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
  § 2c.5). In cm⁻¹ the order differs: the C–H stretches, +40 to
  +48 cm⁻¹, move more than the contact mode, 36 cm⁻¹.
- **What this is.** An estimate, not a run: first order in the step, the
  step's stiff part alone, the terms with three different indices missing.
  And it compares two points under B — the carried geometry and B's own
  rest — never B against A (§ 5.4).

### 5.3 Which modes light sees

Which modes are infrared- and Raman-active is set mostly by the shape of the
molecule and of each mode. The molecule's is the geometry given — its BDT
nearly centrosymmetric: inverted through its centre, no atom misses by more
than 0.07 Å — and the modes' shapes change over § 5.2's step too, overall
the more the lower their wavenumber. The heights
are another matter: the infrared (from the charges) and the Raman (from the
optical calls) are computed under B, and how much they would move under A has
not been measured.

### 5.4 B's error against A — the part estimated, the part not measured

Everything in § 5.2 compares points under B. At the carried geometry, B's
curvature differs from A's by two parts:

$$
H_B(\mathbf R_A^\ast) - H_A(\mathbf R_A^\ast)
= \big[H_B(\mathbf R_A^\ast) - H_B(\mathbf R_B^\ast)\big]
+ \big[H_B(\mathbf R_B^\ast) - H_A(\mathbf R_A^\ast)\big]
\qquad [\text{eV/Å}^2] .
$$

- **The first** is the carried geometry off B's own rest: what § 5.2
  estimates, along the step's stiff part alone. It has a sign — at B's rest
  the contact mode would be 11 % lower, so the run's 327 cm⁻¹ lies above
  it.
- **The second** is B against A, each at its own rest — 1×1×1 / 300 Ry /
  0.01 Ry against 5×5×1 / 400 Ry / 0.005 Ry: the difference any spectrum
  under B carries, relaxed under B or not. Neither its size nor its sign is
  known. The leftover force shows where the two models disagree: at the
  gold–sulfur contacts, not inside the ring.

The whole is measured by A's force constants at the carried geometry
(§ 10); the second part then follows, as well as § 5.2 estimates the first.
Until then two simple cases are equally consistent with everything
measured. If the second part vanished — B's surface A's, moved, its minimum
shifted, its shape the same — the first would be the whole error, and the
run's 327 cm⁻¹ about 12 % above A's by § 5.2's estimate (327 against 291).
If B differed from A by a slope alone, its curvature the same everywhere,
the second part would be the first's negative and the run's force constants
A's own. The leftover force does not tell these apart, and a second part of
the first's sign would add to it, so § 5.2's 11 % bounds B's error neither
from below nor from above. (The schematic of § 4 draws the two curves
differing in shape too.)

---

## 6. The k-point settings — which belong to the model

### 6.1 What a grid samples, and what it costs

In a cell that repeats, an electron's wave comes back from one copy of the
cell to the next with a phase, $e^{i\mathbf k\cdot\mathbf a}$; each $\mathbf k$
is a k-point, and the energy and the density are averages over all of them.
SIESTA samples a regular Monkhorst–Pack grid — $n_1 \times n_2 \times n_3$
points, centred on Γ ($\mathbf k = 0$) or moved by an offset — and averages
(the SIESTA 5.4.2 manual, § 6.5). Two facts of SIESTA's own set the cost:

- **It folds $\mathbf k$ with $-\mathbf k$ and nothing else** — time
  reversal, no spatial symmetry — so a grid computes at least half its
  points (the table below;
  `Src/find_kgrid.F`, reached from `Src/kpoint_scf.F90`; the rule for any
  grid, and SIESTA's own reference output that confirms it, is
  [`engines/transport.md`](?doc=engines/transport.md) § 0.3, *What it
  costs* — the SCF of every SIESTA calculation lays its grid out alike).
- **Γ alone is a real calculation; any other grid is complex.** A run whose
  one k-point is Γ uses the Γ-point diagonaliser (`Src/diagg.F`), real
  matrices; any other grid diagonalises a complex Hermitian matrix at each
  k-point (`Src/diagk.F`) — roughly four times the arithmetic for a matrix
  of the same size, a complex product being four real ones (the switch:
  `gamma_scf`, `Src/kpoint_scf.F90`).

The grids a junction meets, as SIESTA computes them:

| grid | offset | points | computed |
|---|---|---|---|
| 1×1×1 | 0 | 1 | 1 — Γ, real |
| 3×3×1 | 0 | 9 | 5 |
| 4×4×1 | 0 | 16 | 11 |
| 4×4×1 | ½, ½, 0 | 16 | 8 |
| 5×5×1 | 0 | 25 | 13 |
| 5×5×1 | ½, ½, 0 | 25 | 15 |
| 6×6×1 | 0 | 36 | 22 |

*Computed by* — `molbuilder.transport.gf_files.k_points_time_reversed`, the
count of `find_kgrid.F`'s rule.

**The work per SCF iteration.** The diagonalisation and the density matrix
are per k-point; the real-space grid's work is not. It grows with the grid's
points — as $E_{\mathrm{cut}}^{3/2}$, about 1.5 times from 300 to 400 Ry
(each axis's count rounded to what the FFT takes) — and with the orbitals
reaching each point, which a smaller energy shift raises by lengthening
every orbital. From 1×1×1 at 300 Ry to 5×5×1 at 400 Ry: 13 complex
diagonalisations where there was one real one (15 at offset ½), about 1.5
times the grid points, and longer orbitals. How these combine on a given
cell is the run's own timer's to say
([`science/normal-modes.md`](?doc=science/normal-modes.md) R8: a cost claim is read
from the code; a timing checks it).

### 6.2 The three k-point settings a SIESTA vibration carries

| the setting (form label) | what it decides | what reads it | unset or default |
|---|---|---|---|
| **k-point grid** (`kgrid`) | the model's sampling: the density, the energy, the forces | every SCF of the stage: the `relax` call when it runs, every nudge of the force-constant call, the SCF of each optical call | 1×1×1 |
| **k-point grid offset** (`kgrid_displacement`) | where that grid sits: 0 keeps Γ in it, ½ moves every point half a spacing | the same SCFs — the same model | 0, 0, 0 |
| **Optical k-point grid** (`optical_mesh`, advanced, with *Compute Raman intensities*) | not an SCF grid: where the optical transitions are summed once each optical call's SCF has converged | the optical sum alone | the k-point grid's counts, Γ-centred ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 9) |

**The offset** is chosen as the catalogue's help on *k-point grid offset*
says, the reasons for a junction in
[`engines/transport.md`](?doc=engines/transport.md) § 0.3a. Either value is
part of the model: a vibration given A's model takes A's offset with A's
grid.

**One stage, one model.** Every phase of a stage computes with the same SCF
grid and offset; of the k-point settings, a *Refine Raman* stage may change
the optical grid alone ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)
§ 1; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 3).

**What the record compares.** The k-point grid *as this calculation's deck
will write it*, beside the other settings of the model
([`engines/vibration.md`](?doc=engines/vibration.md) § 2.2): the SCF's grid,
never the optical one.

### 6.3 The optical grid is not the model

- **It changes no force and no mode.** SIESTA sums the transitions on the
  optical grid after the SCF has converged: the density, the forces, the
  force constants and the modes are the SCF grid's
  ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 9).
  Nothing about the relaxation asks for any value of it.
- **It costs each optical call alone.** The call diagonalises the
  Hamiltonian at every point of its own grid and couples each occupied state
  with each empty one up to the cutoff; on the junction, about two hours a
  call on its Raman run, whose cutoff and ranks are not recorded
  ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
  § 5.1, § 0.3); at the default 20 eV, the 2026-12-05 run's point takes
  about 3.4 h on 16 ranks (§ 3.1b there). Its grid is laid out by `Src/kgrid.F`, the same half-space without
  the trim (`Src/optical.F`): 15 points for 5×5×1, where Γ is one.
- **Beside a metal it can matter a great deal — shown at the route's
  limit.** On a hydrogen chain whose two free atoms are links of the metal
  itself, the polarizability changed by orders of magnitude, and at 633 nm
  in sign, between an optical grid of Γ and 1×1×8 with the SCF unchanged
  ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
  § 7): the route's limit, not a junction's number. A Raman derivative
  converges far more slowly with the grid than the dielectric function
  itself [Gillet2013], a metal's optics needs dense grids [Prandini2019],
  and no published test of a molecule-on-metal derivative was found (§ 3.1
  there).
- **How it is set.** Unset first — the SCF grid's counts, the nearest to the
  SCF it reads (§ 6.2). Then refined, and kept where the ratios
  between modes hold [Gillet2013]
  ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
  § 3.4, § 6); a *Refine Raman* stage refines chosen modes without new force
  constants ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3).

### 6.4 The transport's own grids

The transport never reads the vibration's grids. Its own — the shared
in-plane grid and offset, answered from frame 0's record, A's; each lead's
count along z; the transmission's finer grid — are
[`engines/transport.md`](?doc=engines/transport.md) § 0.2 and § 3.1.

---

## 7. A fixed snapshot — the choices

**The constraint.** The carried geometry is frame 0, and the transport
computes it under A, where it is at rest (§ 1). Relaxing it under B moves it
to $\mathbf R_B^\ast$ — on the measured junction, by § 5.2's harmonic
estimate, mostly along the soft modes, the Au–S bonds by up to 0.09 Å — and
moves the transport's model with it: frame 0's record becomes the
vibration's own `relax` call's, so a transport citing the frames computes
under B (§ 8.1). The frames would then be motions about B's rest under B's
model, not about the junction relaxed under A, and the transmission is most
sensitive exactly at the contact. So the box is ticked — *Structure is already relaxed* — and the
geometry is carried as it is ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 2.2a). What remains to choose is B.

```mermaid
flowchart TD
    Q0{"does the geometry feed a frame set<br/>or any calculation under A?"}
    Q0 -->|"no — the spectrum stands alone"| RB["relax under the vibration's own settings:<br/>the box unticked, the run's relax call first<br/>(the textbook route, the default)"]
    Q0 -->|"yes — frame 0 must stay"| TICK["the box ticked: the geometry carried as it is"]
    TICK --> Q1{"can the cluster afford<br/>A's model for 1 + 6 N_free SCFs?<br/>(a benchmark of the stage says)"}
    Q1 -->|"yes"| OA["<b>A · the relaxation's model</b> (§ 7.1)<br/>no level-of-theory warning;<br/>the leftover force = the relaxation's own"]
    Q1 -->|"no"| Q2{"has a cheaper model been measured<br/>to leave a small force? (§ 7.4)"}
    Q2 -->|"yes"| OM["that model;<br/>its error against A still not measured"]
    Q2 -->|"no"| OB["<b>B · the cheaper model</b> (§ 7.2)<br/>§ 5 estimates one part of its error;<br/>B against A not measured (§ 5.4);<br/>or measure candidate models first (§ 10)"]
```

### 7.1 A — the relaxation's model

Give the vibration every setting the record compares as A had it: the basis
and its energy shift, the functional, the real-space grid cutoff, the
electronic temperature, the SCF's k-point grid and its offset, the charge and
spin. With the box ticked, the checks then name no level-of-theory difference
— the warning's absence is the proof that the two agree
([`engines/vibration.md`](?doc=engines/vibration.md) § 2.2).

**What it buys.** The carried geometry is at rest under the vibration's
settings too; the leftover force falls to the relaxation's own — 0.0047 eV/Å
on the measured junction, below the kind's 0.01 eV/Å — and the force
constants are the curvature at the very minimum the transport uses. The
modes, the frames and the transport are then on one energy surface.

**What it costs.** Every one of the $1 + 6N_{\mathrm{free}}$ SCFs at A's
model: on the measured junction, 121 SCFs at 13 complex k-points (15 at
offset ½), about 1.5 times the grid points and longer orbitals, where the
run took 3.3 h at Γ (§ 2.1, § 6.1). With Raman asked, every optical call's
SCF runs at A's model too, and an unset optical grid follows A's counts:
15 points for each call's optical sum where Γ was one (§ 6.3). The factors
are counts; the time is measured, not predicted: a
benchmark of the stage as described measures it on the machine before the
run is paid for ([`web/task-setup.md`](?doc=web/task-setup.md) § 11).

### 7.2 B — the cheaper model, its error estimated in part

Keep B and know which part of its error is estimated. Before the run, the checks name each
setting that differs and what that does, with § 5.2's numbers; after it,
the result states the largest force on the free atoms against the
calculation's tolerance ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 2.2, § 5.5). Of B's error against A, § 5.2 estimates the part from being
off B's own rest, along the step's stiff part; B's own difference from A is
not measured (§ 5.4). On a junction like the measured one, read:

- the frequencies above 150 cm⁻¹ moving by −3.9 % to +1.6 % from the run's
  to B's own rest, but one contact mode, by −11 % (the run's above it,
  § 5.4); B's own difference from A besides, of unknown size and sign — it
  may add to that or cancel it;
- the mode shapes, and which modes light sees, as computed, the shapes
  changing over § 5.2's step overall the more the lower their wavenumber
  (§ 5.3); against A's, like the frequencies, not measured;
- the soft modes as the held model's in any case
  ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
  § 2c.5).

These numbers are one junction's. Another junction under another B shows its
own leftover force, and the result states it.

### 7.3 Why not relax under B

Because the relaxed geometry would no longer be the transport's (the
constraint above). For a spectrum that feeds nothing under A, relaxing under
the vibration's own settings is right, and it is the default: the box
unticked, the run's `relax` call first
([`engines/vibration.md`](?doc=engines/vibration.md) § 2.2).

### 7.4 A middle road — not measured

A middle road matches some of A's settings and keeps the others cheap. The
measured case changed three at once (§ 4.1), and the settings' effects on
the force need not add, so which mix leaves a small force is not known. It
is one SCF away for each candidate: the force at the carried geometry under
that model itself. In molbuilder, that is an optimization of the carried
pair under the candidate model, read at its step 0 — the carried geometry —
and stopped after one move (*Max geometry-optimisation steps*, 1: SIESTA
runs steps 0 and 1, two SCFs, `Src/siesta_init.F`). It holds `frozen_atoms`
alone, so its largest force is over the relaxation's free atoms, which
bounds the vibration's (§ 3.2). Its cost is that model's: the k-points the
dearest per SCF, the grid cutoff about 1.5 times the grid points (§ 6.1).

A small force under a candidate puts the carried geometry near that model's
rest; it does not make the model's curvature A's. That is measured only by
the force constants under both (§ 10).

---

## 8. Downstream — the frames and the transport

### 8.1 The centre and the model: A, whichever B

Frame 0 is the carried geometry, and its record is the relaxation's
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1,
`v.relaxation_calculation`). The transport cites the frame set and takes its
model from that record (§ 1, § 6.4). So the transport computes every frame
under A, about a centre at rest under A — under option A and under option B
alike. Only relaxing under B (§ 7.3) changes this: it moves the centre and,
by frame 0's record, the transport's model to B's.

### 8.2 What B reaches: the frames' directions and spreads, and the average

A frame is $\mathbf R_f = \mathbf R_0 + \sum_k Q_{k,f}\,\mathbf L_k$
([`science/normal-modes.md`](?doc=science/normal-modes.md) § 4b.6, step G): the
patterns $\mathbf L_k$ set its directions, and each mode's coordinate
$Q_k$ is drawn from that mode's state, in units of its zero-point amplitude
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b.1).
For a mode in equilibrium at temperature $T$ the spread is

$$
Q_{\mathrm{zp}} = \sqrt{\frac{\hbar}{2\omega}} ,
\qquad
\sigma = Q_{\mathrm{zp}}\,\sqrt{\coth\frac{\hbar\omega}{2k_BT}}
\qquad [\mathrm{amu}^{1/2}\,\text{Å}]
$$

([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2).
How a frequency error carries into it: with $x = \hbar\omega/2k_BT$,

$$
\ln\sigma = \tfrac12\ln\frac{\hbar}{2\omega} + \tfrac12\ln\coth x ,
\qquad
\frac{d\ln\coth x}{dx} = -\frac{2}{\sinh 2x} ,
$$

$$
-\,\frac{d\ln\sigma}{d\ln\omega} = \frac12\left(1 + \frac{2x}{\sinh 2x}\right) ,
$$

which runs from ½ where the zero point rules ($\hbar\omega \gg k_BT$,
$\sigma \propto \omega^{-1/2}$) to 1 where the temperature does
($\sigma \propto \omega^{-1}$). At 300 K, $k_BT$ is 208.5 cm⁻¹.

![How a frequency error moves a mode's thermal spread at 300 K, against the mode's frequency, the contact mode marked](img/relaxation-to-spectrum/spread-sensitivity.svg)

B's error against A is not measured (§ 5.4), so what the frames carry is a
sensitivity: how much a frequency change of the size § 5.2 estimates moves
each mode's spread. A frequency too high gives frames too narrow, and the
reverse:

| mode | a change of § 5.2's size | $-d\ln\sigma/d\ln\omega$ at 300 K | $Q_{\mathrm{zp}}$ | $\sigma$ at 300 K |
|---|---|---|---|---|
| the contact mode, 327 cm⁻¹ | −11 % / +11 % | 0.842 | ×1.060 / ×0.949 | ×1.105 / ×0.917 |
| a mode above 150 cm⁻¹ | −3.9 % | 0.96 at 150 cm⁻¹, falling to 0.50 | ×1.020 | ×1.039 to ×1.020 |
| a ring stretch, 1530 cm⁻¹ | −1 % / +1 % | 0.505 | ×1.005 / ×0.995 | ×1.005 / ×0.995 |
| a C–H stretch, about 3050 cm⁻¹ | +1.3 to +1.6 % | 0.500 | ×0.994 to ×0.992 | ×0.994 to ×0.992 |
| the softest two, 35 and 52 cm⁻¹ | not estimated (§ 5.2) | 0.998, 0.995 | — | — |

*Computed by* — `oscillator.zero_point_amplitude_amu12_ang(ν̃)` and
`oscillator.thermal_spread_amu12_ang(Q_zp, ν̃, 300.0)` at each frequency and
at the frequency moved by the change; the closed form above checked against
them in `scripts/science_figures.py` (`fig_rs_spread_sensitivity`).

```python
>>> from molbuilder import oscillator
>>> def spread(nu):
...     return oscillator.thermal_spread_amu12_ang(
...         oscillator.zero_point_amplitude_amu12_ang(nu), nu, 300.0)
>>> round(spread(327.0 * 0.89) / spread(327.0), 4)
1.1048
```

**What it means.** At the size § 5.2 estimates, the ring and C–H stretches'
frames move by under a part in a hundred, the other modes above 150 cm⁻¹ by
up to 4 %, and the contact mode's by about a tenth. Against B's own rest
the run's frames are narrower where a mode's frequency falls there (the
contact mode) and wider where it rises (the C–H stretches); against A's
curvature, either way — B's own difference from A is not measured (§ 5.4).
Each mode's direction is the run's, changing over § 5.2's step overall the
more the lower its wavenumber (§ 5.3); against A's, not measured (§ 5.4).
The soft modes pass a frequency error whole into their spread, and their
frequency is the held model's in either case: which to include is the
person's
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2c.5).

**On to the transport's average.** How a spread reaches the average
transmission depends on how steeply $T$ changes along the mode. In the model
of one contact bond of
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 4.3,
$T(Q) = T_0\,e^{-aQ}$ ($a$ in $\mathrm{amu}^{-1/2}\,\text{Å}^{-1}$), the average over the mode's
state is $\langle T\rangle/T_0 = e^{a^2\sigma^2/2}$. At that section's
$a\sigma = 0.6$, a spread ×1.105 or ×0.917 moves $\langle T\rangle$ by
+4.1 % or −2.8 %; at $a\sigma = 0.3$, by +1.0 % or −0.7 %. A junction's own
$a$ is not known here: the transport's $T$ at each frame shows it.

*Computed by* — $e^{(a\sigma r)^2/2} / e^{(a\sigma)^2/2}$, with $r$ the
spread's ratio from the table above.

---

## 9. What is measured, estimated, derived — and what is not known

| the claim | its standing | where |
|---|---|---|
| the leftover force at the carried geometry: 0.0047 eV/Å under A, 0.38 eV/Å under B | **measured**, a person's two runs | § 4.1 |
| where it sits: the gold–sulfur contacts, along z | **measured** | § 4.1 |
| the force constants carry none of it | **derived**: the central difference, and SIESTA's own subtraction | § 5.1 |
| the step to rest under B | **estimated**: one Newton step from the run's own force constants and force; the Au–S change and the tilt mostly along the soft modes, a harmonic extrapolation there | § 5.2 |
| the frequencies over that step: −3.9 % to +1.6 % above 150 cm⁻¹ but one, −11 % on that contact mode; overall, relatively the larger the lower a mode's wavenumber | **estimated**: first order in the step, its stiff part alone, the terms with three different indices missing; two points under B, never B against A | § 5.2 |
| the two softest modes | **nothing said** | § 5.2 |
| the mode shapes over that step: overall the more changed the lower a mode's wavenumber | **qualitative**, not computed | § 5.3 |
| the infrared and Raman heights under A | **not measured** | § 5.3 |
| B's curvature against A's, each at its own rest — the part of B's error § 5.2 does not estimate | **not measured** | § 5.4 |
| which cheaper model leaves a small force | **not measured** | § 7.4 |
| what holding saves: $1 + 6N_{\mathrm{free}}$ SCFs, nothing on each | **read from the code** ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.7) | § 2.1 |
| the k-points computed per grid; Γ real, the rest complex | **read from the code** (`find_kgrid.F`, `kgrid.F`, `kpoint_scf.F90`, `diagg.F`, `diagk.F`), the count checked on SIESTA's own reference output ([`engines/transport.md`](?doc=engines/transport.md) § 0.3) | § 6.1, § 6.3 |
| the time of a vibration at A's model | **not measured** — a benchmark measures it | § 7.1 |
| how a frequency change moves the frames' spread | **derived**, the closed form checked against molbuilder's oscillator | § 8.2 |
| how a spread change moves the average transmission | **derived** in one contact bond's model ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 4.3); a junction's own steepness not known | § 8.2 |
| the optical grid's convergence at a junction | **not measured**; slow in published work | § 6.3 |

---

## 10. What would settle the rest

| the run | what it answers |
|---|---|
| the force at the carried geometry under each candidate cheaper model — B with A's k-points, B with A's grid cutoff, B with A's energy shift: short optimizations of § 7.4 | which model leaves a small force at the carried geometry |
| the force constants at the carried geometry under A and under B | B's error against A whole, and with § 5.2 how much of it is being off B's own rest (§ 5.4) |
| one mode's Raman at two optical k-point grids at a junction | whether the ratios between modes hold at the coarser grid (§ 6.3) |
| the free region grown by one gold layer, then two | how much the clamped neighbours stiffen the contact modes (§ 2.2), apart from the settings' error |

None of them is planned *(the person, 2026-12-26: "don't need any run. we
know the limit.")*. What is known is § 5.2's and § 8.2's estimate of the
part that comes from the carried geometry lying off B's rest: the molecule's
modes and their frames within a few percent, the contact mode's frequency
and spread within about a tenth. B's own difference from A is not measured
(§ 5.4). The low modes that move mostly gold the person does not use, since
no setting here makes them accurate.

---

## 11. Words used here

Words shared across the documents are in the README's *Words this repository
uses in a specific way* and the science glossary,
[`science/overview.md`](?doc=science/overview.md) § 8; this list keeps the
chapter's own.

- **settings, the model** — what an SCF computes with, beside the geometry:
  the k-point grid and its offset, the real-space grid cutoff, the basis and
  its orbitals' reach, the functional, the electronic temperature, the charge
  and spin. **A** is the relaxation's, **B** the vibration's.
- **the carried geometry** — the relaxed coordinates, passed on unmoved: the
  vibration's reference and the frame set's frame 0.
- **at rest** — every free atom's force below the tolerance, under the
  settings named.
- **the leftover force** — the force the carried geometry shows under B, read
  at the force-constant run's unmoved first step.
- **free, held** — the atoms the Hessian moves; the atoms whose nuclei stay,
  still in every SCF.
- **k-point grid, offset, optical k-point grid** — § 6.2.
- **spread** — the root-mean-square of a mode's coordinate over its state,
  $\sigma$.

## References

Cited by key; entries live in `references.bib`.

- [Head1997], [LiJensen2002], [Besley2008] — the partial Hessian
  ([`science/normal-modes.md`](?doc=science/normal-modes.md) § 11).
- [Gillet2013] — a Raman derivative's slow convergence with the k-point grid;
  the ratios between modes as the check.
- [Prandini2019] — a metal's optics needs dense grids.
- SIESTA 5.4.2 manual, § 6.5 (k-point sampling) and § 6.20 (optical
  properties); its source `Src/find_kgrid.F`, `Src/kgrid.F`,
  `Src/optical.F`, `Src/kpoint_scf.F90`, `Src/diagg.F`, `Src/diagk.F`,
  `Src/ofc.f90`, `Src/siesta_init.F`.
