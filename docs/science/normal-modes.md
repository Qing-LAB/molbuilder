# Normal modes — what a vibrational calculation counts, and what it must remove

**Role:** contract
**Domain:** science
**Companions:** [`engines/vibration.md`](?doc=engines/vibration.md) — **the
calculation's master contract**: how each engine obtains the block this
document reasons about, the script and the deck, the result file and the
invariants the code is checked against;
[`vibrational-averaging.md`](?doc=science/vibrational-averaging.md) (a mode's
motion, the frames along it and the averages over them);
[`vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
(SIESTA's infrared and Raman); [`overview.md`](?doc=science/overview.md) (the
science domain's promise), [`validation.md`](?doc=science/validation.md) (the
checks that carry these rules to the person before a run),
[`web/spectra.md`](?doc=web/spectra.md) § 8 (what holding an atom means on the
Spectrum tab).

> **In short.**
> - **The question.** A vibrational calculation over $N_{\mathrm{free}}$ free
>   atoms hands back $3N_{\mathrm{free}}$ numbers. With atoms held still, the
>   textbook "$3N - 6$ are vibrations" stops applying: which of the numbers are
>   vibrations, and how are the others removed?
> - **The one rule.** $n_{\mathrm{vib}} = 3N_{\mathrm{free}} - n_{\mathrm{rigid}}$,
>   where $n_{\mathrm{rigid}}$ — the whole-body slides and turns that move no
>   held atom but do move a free one — is a **rank computed from the geometry**
>   (§ 3.1), never a table of cases. Those motions are projected out of the
>   mass-weighted Hessian **before** it is diagonalised (§ 5), so every
>   reported mode is a vibration. These are the rules R3 and R4 of the eight,
>   R1–R8, listed in § 6; a section before § 6 cites a rule by its number
>   with its words beside it.
> - **Also here.** The masses the frequencies are weighed with, and another
>   isotope from the same force constants (§ 3.2, § 3.2a); why a turn costs
>   exactly nothing only where the free atoms feel no force, and what a force
>   left by other settings does (§ 4, § 4.2); what a band's infrared and Raman
>   strength is (§ 4a); both engines' workflows, step by step, beside the
>   standard partial-Hessian workflow for a molecule on a metal (§ 4b).
> - **The numbers.** Worked on the two runs molbuilder carries — a PySCF
>   methanol (6 free atoms, 12 modes) and a SIESTA CO₂ with its carbon held
>   (4 modes), described in
>   [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6.1 —
>   and on the BDT and H₂ runs measured for this chapter; every `>>>` example
>   runs on the carried runs as printed.
> - **Where next.** How each engine computes the block, and the result file:
>   [`engines/vibration.md`](?doc=engines/vibration.md). Reading a result in
>   Python: [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md).
>   Frames along a mode and averages over its motion:
>   [`vibrational-averaging.md`](?doc=science/vibrational-averaging.md).

This document owns **one fact**: *how many of the numbers a vibrational
calculation produces are vibrations, and how the rest are identified and
removed.* Every place in the codebase that counts modes, warns about modes, or
decides what goes into a spectrum or a thermochemistry sum reads its rule from
here. It has one home, so no other place re-derives it (§ 6, R1: one
derivation).

> **Vocabulary.** *Hessian* — the table of second derivatives of the energy with
> respect to moving each atom in each direction; its eigenvalues give the
> squared vibrational frequencies. *Stationary point* — a geometry where the
> forces on the atoms vanish, which is the only place a harmonic frequency means
> anything. *Mass-weighted* — each entry of the Hessian divided by the square
> roots of the two atoms' masses, which is what turns curvature into frequency.
> Wider terms (*SCF*, *DFT*, *CPHF*) are in the
> [`overview.md` glossary](?doc=science/overview.md).

---

## 1. The problem, in one molecule

Take 1,4-benzenedithiol (BDT): a benzene ring with an `–SH` group at each end,
14 atoms. Hold the two sulfur atoms still and ask for the vibrational spectrum —
the ordinary way to study a molecule bonded to a surface, where the anchor atoms
belong to the metal and are not free to move.

The calculation returns **36 numbers**. Thirty-five of them are vibrations.
The thirty-sixth is this:

> the whole ring turning, as one rigid body, about the line through the two
> sulfur atoms.

Nothing stretches, nothing bends, no bond changes length. The sulfurs sit *on*
that line, so holding them still does not prevent the turn. It costs no energy,
it is not a vibration, and it must not appear in a spectrum or in a
thermochemistry sum.

Measured (RHF/STO-3G, at the relaxed geometry): that mode comes out at
**−0.93 cm⁻¹** — a negative wavenumber is how a result writes an imaginary
frequency, a curvature a hair below zero (§ 4.1) — and accounts for
**100.0 %** of the turning motion, while the other 35 modes account for 0.0 %
between them. It is one clean, spurious entry.

**The rule this document states** is what decides that the number is one — not
zero, not six.

---

## 2. Background — why a free molecule has 3N − 6 vibrations

An $N$-atom molecule has **$3N$** coordinates: an x, y and z for every atom.

Not all of them are vibrations, because some ways of moving the atoms do not
change the energy at all. Slide the whole molecule a centimetre to the left and
nothing about it is different — the energy is identical. Turn the whole molecule
around and, again, nothing is different. There are six such motions:

| motion | how many | why the energy does not change |
|---|---|---|
| translation | 3 (x, y, z) | empty space looks the same everywhere |
| rotation | 3 (about x, y, z) | empty space looks the same in every direction |

Each of these is a direction in which the energy has **zero curvature**, so the
mass-weighted Hessian has six zero eigenvalues. What is left is the vibrations:

$$
n_{\mathrm{vib}} = 3N - 6
$$

**The linear exception.** A straight molecule — CO₂, HCN, any diatomic — has
only two rotations that do anything. Spinning it about its own long axis moves
no atom at all, so that "motion" is not a motion; the direction is the zero
vector rather than a zero-curvature direction. Such a molecule has

$$
n_{\mathrm{vib}} = 3N - 5
$$

This is the standard treatment [Wilson1955]; the separation of vibration from
rotation is due to Eckart [Eckart1935].

**How it is done in practice.** You do not count — you *remove*. Write the six
motions out as explicit vectors at the current geometry, project them out of the
Hessian, and diagonalise what remains. PySCF's own `harmonic_analysis` does
this for a free molecule — these lines are PySCF's
(`pyscf/hessian/thermo.py`), not molbuilder's:

```python
TR = _get_TR(mass, atom_coords)            # the six motions, from coordinates
q, r  = numpy.linalg.qr(TRspace.T)
P     = numpy.eye(natm*3) - q.dot(q.T)     # project them out ...
h     = reduce(numpy.dot, (bvec.T, h, bvec))
force_const_au, mode = numpy.linalg.eigh(h)   # ... THEN diagonalise
```

The six vectors are built from **coordinates alone** — no chemistry, no bond
list, nothing a user supplies. PySCF chooses between 5 and 6 from the
molecule's moments of inertia.

molbuilder removes before it diagonalises too, in its one harmonic path for a
free run and a held one alike (`spectra/normal_modes.py`,
`vibrational_modes`), but it does **not** take PySCF's count: which motions to
remove — six, five, or any other number when atoms are held — is the rank of
§ 3.1, decided by a length (10⁻³ Å, § 3.1a), with no flag for "straight" and no
moments of inertia. The free molecule's 6 or 5 is that rank with nothing held.

---

## 3. The rule when some atoms are held still

Freezing atoms changes the question, and the usual answer $3N - 6$ stops
applying. Call the held atoms **$F$** and the free atoms **$A$**. The calculation
now builds the Hessian block for the free atoms only and diagonalises that — a
**partial Hessian**, introduced by Head for adsorbates on surfaces [Head1997]
and named by Li & Jensen [LiJensen2002].

**Which method this is, among several.** Freezing part of a system is a family,
not one technique, and the members differ in what they do with the held part
[Tao2021]:

| method | what the held part is |
|---|---|
| **partial Hessian (PHVA)** — *what molbuilder does* | infinitely heavy: it does not move at all [Head1997, LiJensen2002, Besley2008] |
| mobile block Hessian (MBH) | a **rigid block of finite mass**, free to translate and rotate as a unit [Ghysels2007] |
| vibrational subsystem analysis (VSA) | its mass effect is averaged in adiabatically |
| generalised subsystem vibrational analysis (GSVA) | the subsystem's intrinsic modes, environment folded in [Tao2021] |

Naming this matters because the count in this section is **PHVA's count**. MBH
lets the held block move, so its bookkeeping is different, and a rule copied
between the two would be wrong in one of them.

**And the block that is sliced is the block of the full energy.** Besley &
Bryan put it exactly: the derivatives *"are computed for the adsorbate-molecule
system, and hence the interaction with the surface is included explicitly"*
[Besley2008]. The free atoms feel the held ones; what is dropped is only how
held-atom *motion* would couple back, and they do not move. So $H_{AA}$ below is
the free–free block of the true Hessian, not of some isolated fragment.

**The honest cost of the approximation**, stated once so no one has to discover
it: every method in the table above shares *"the unphysical partitioning of the
full Hessian matrix, which causes information loss about the interaction between
the subsystem and its environment"* [Tao2021]. Freezing buys a smaller problem
and pays for it in accuracy. This document governs the **counting**, which must
be right whatever one thinks of the approximation.

There are $3N_A$ numbers.

How many are not vibrations? The reasoning is three lines.

**Step 1 — which whole-body motions are still available?** Only those that leave
every held atom exactly where it is. Sliding the molecule sideways moves the
held sulfurs, so it is not available. Turning it about the line through both
sulfurs does not move them, so it is.

**Step 2 — such a motion is still a zero of the partial Hessian.** Write the
motion as a displacement $u$ over all $3N$ coordinates. Because it leaves the
held atoms alone, $u_F = 0$, and the energy change reduces cleanly:

$$
u^{\mathsf T} H u = u_A^{\mathsf T} H_{AA}\,u_A +
\underbrace{2\,u_A^{\mathsf T} H_{AF}\,u_F + u_F^{\mathsf T} H_{FF}\,u_F}_{\text{both zero, because } u_F = 0}
= u_A^{\mathsf T} H_{AA}\,u_A
$$

The left side is zero because the whole-body motion costs no energy. So the
right side is zero too: $u_A$ is a zero mode of exactly the block the
calculation diagonalises.

**Step 3 — count them.** The answer depends only on *where the held atoms are*,
not on how many there are:

| held atoms | whole-body motions that leave them all in place | zero modes |
|---|---|---|
| none | all six (five if the molecule is straight) | 6 (or 5) |
| one | every rotation about that atom | **3** |
| two, distinct | rotation about the line through them | **1** |
| three or more, **all on one line** | rotation about that line | **1** |
| three or more, not all on one line | none | **0** |

> **Every "1" in that table is really "1, unless the surviving turn moves no
> free atom."** Hold both oxygens of CO₂: the table says one leftover, but the
> only free atom — the carbon — sits *on* the O···O line, so the turn moves
> nothing and the answer is **0**. Hold both carbons of acetylene and the same
> happens to all four atoms. Neither case is exotic, and a reader applying the
> table by hand gets both wrong. **The rank of § 3.1 gets them right without
> being told about them**, which is the whole argument for computing rather
> than tabulating.

So the vibration count is

$$
n_{\mathrm{vib}} = 3\,N_A - n_{\mathrm{rigid}}(F)
$$

and the free-molecule formula is the same statement with no atoms held: $F$ is
empty, $n_{\mathrm{rigid}} = 6$ (or 5), and $3N - 6$ falls out. **One rule, both cases** —
which is the point, because two rules are two things that can drift apart.

### 3.1 The count, written so it cannot be got wrong

The table above is a consequence, not the rule. Writing the table into code
means writing five branches, and five branches are five chances to be wrong
(§ 8 says what a wrong count costs). The rule is a rank, and it has no
branches:

> Let **$G$** be the matrix whose columns are the whole-body motions **this
> system's energy is invariant under** (§ 3.1a decides which): three
> translations — the same unit vector repeated on every atom — and the
> rotations the lattice permits: three with no lattice, one for a wire, none for
> a slab or a crystal, where the rotation column $a$, on atom $i$, is
>
> $$ g_{\mathrm{rot}}[a]\big\rvert_i = \hat e_a \times (R_i - R_c) $$
>
> Let **$G_F$** be the rows belonging to held atoms and **$G_A$** the rows belonging
> to free atoms. Then
>
> $$ n_{\mathrm{rigid}}(F) = \operatorname{rank}\bigl(G_A\cdot\operatorname{null}(G_F)\bigr) $$

In words: first keep only the combinations of $G$'s motions — six for a
molecule in empty space — that do not move any held atom (that is
$\operatorname{null}(G_F)$); then ask how many of those actually move a free
atom (that is the rank).

The rule, step by step — the same steps for a free molecule, a held one, a wire
and a slab:

```mermaid
flowchart TD
  G["the geometry: every atom's position,<br/>which atoms are held, which axes repeat"] --> W["G: the whole-body motions the energy ignores —<br/>3 slides, and the turns the lattice allows<br/>(3 for a molecule, 1 for a wire, none for a slab)"]
  W --> N["null(G_F): the combinations of them<br/>that move no held atom"]
  N --> R["n_rigid = the rank of G_A · null(G_F):<br/>how many of those move a free atom"]
  T["a motion smaller than 0.001 Å<br/>per unit counts as no motion"] -.-> N
  T -.-> R
  R --> P["project those n_rigid motions out of the<br/>mass-weighted Hessian, then diagonalise"]
  P --> M["3 N_free − n_rigid modes,<br/>every one a vibration"]
```

Check it against every row of § 3's table:

| case | $\operatorname{rank}(G_F)$ | $\dim\operatorname{null}(G_F)$ = 6 − rank | $n_{\mathrm{rigid}} = \operatorname{rank}(G_A\cdot\operatorname{null})$ |
|---|---|---|---|
| none held, ordinary molecule | 0 | 6 | **6** |
| none held, straight molecule | 0 | 6 | **5** — the axial rotation column is identically zero |
| none held, a lone atom | 0 | 6 | **3** — all three rotation columns vanish, so $3\cdot1 - 3 = 0$ vibrations |
| one held | 3 | 3 | **3** — or 2, if every atom lies on one line through it |
| two held, every free atom **on** their axis | 5 | 1 | **0** — the surviving turn moves nothing (CO₂ with both O held; acetylene with both C held) |
| two held | 5 | 1 | **1** |
| ≥3 collinear | 5 | 1 | **1** |
| ≥3 non-collinear | 6 | 0 | **0** |

Why $\operatorname{rank}(G_F) = 5$ for two held atoms: their three translation rows give 3, and
subtracting one atom's rotation rows from the other's leaves a $(R_1 - R_2)\times$
block, which has rank 2 — never 3, because a cross-product with a fixed vector
annihilates that vector. Adding a third held atom off the line contributes the
missing direction and takes the rank to 6.

The straight-molecule case, the lone-atom case and the collinear-anchor case all
fall out of the same rank. Nothing is special-cased, so nothing can be
special-cased *wrongly*.

**The origin $R_c$ does not matter.** A rotation about a different origin differs
from one about $R_c$ by a translation, and the translations are already columns
of $G$. The span is the same, so the rank is the same. The code uses the
geometric centre of all the atoms, held ones included (`normal_modes.rigid_motions`); PySCF uses
the centre of mass; the two give the same span, so the choice is not one.

**What the rank must NOT remove — and why a blanket projection is wrong.**
There is a published warning against exactly the naive version of this fix, and
it is worth stating because the rank rule is what keeps us on the right side of
it. Vester & Olsen [Vester2024] studied partial Hessians for a molecule
surrounded by *frozen solvent* and found modes that resemble the molecule
translating and rotating as a whole — they call them **pseudotranslational and
pseudorotational**. Their conclusion is blunt: projecting out translation and
rotation, as one does for an isolated molecule, is *"invalid within the PHVA
approximation"*, because it *"can adversely affect other normal modes."*

**They are right, and the rank rule already agrees with them.** Their frozen
solvent is many atoms, not on one line, so $\operatorname{rank}(G_F) = 6$, $\operatorname{null}(G_F)$ is empty
and $n_{\mathrm{rigid}} = 0$ — **nothing is projected**. The rank draws exactly the physical
distinction:

| the motion | does it move a held atom? | energy along it | what it is | what to do |
|---|---|---|---|---|
| ring turning about the S···S line, both S held | **no** | exactly unchanged | not a vibration | **project it out** |
| molecule sliding against a held slab or solvent shell | **yes** | changes, if only weakly | a real, hindered vibration | **keep it** |

The second row is a genuine mode — the frustrated translation of an adsorbate is
measurable — and a rule that removed it would be deleting physics. Only a motion
that leaves *every* held atom exactly in place has exactly zero energy along it,
and only those does $n_{\mathrm{rigid}}$ count.

Two further cautions from the same study, both aimed at § 5's instinct to look
at the answer: their pseudo-modes are *"low-frequency but not necessarily the
lowest ones"*, and *"more than six modes may have pseudotranslational and/or
pseudorotational character."* A soft mode is not evidence of a spurious one.

Note also that their reason for removal is different from ours, and both can
apply at once. We remove a motion because it is **not a vibration at all** — an
exact symmetry of the energy. They remove theirs because the approximation
**describes them badly**: the frozen environment cannot respond, so a collective
motion against it is not to be trusted. The first is a correctness rule and
belongs in the calculation; the second is a judgement about accuracy and belongs
to the person reading the spectrum.

> **What is cited here, and what is not.** The published work sets up every
> piece of this: the method [Head1997, LiJensen2002], the block that is sliced
> [Besley2008], the fact that only three zeros survive off a stationary point
> [Ghysels2008], and the warning against blanket projection [Vester2024]. The
> **rank rule of § 3.1 is our own derivation**, and it is written down here
> because the literature does not address the corner molbuilder runs into.
> Published PHVA freezes a *surface* or a *solvent* — many atoms, not on one
> line — where $n_{\mathrm{rigid}} = 0$ and the question never arises. Freezing one or two
> atoms of a molecule, which the Spectrum tab lets anyone do in two clicks, is
> the case nobody wrote down. The rule is derived in § 3, checked against every
> case in § 3.1, and measured in § 9; it is not attributed to anyone else.

**Computed by** — `spectra.normal_modes.mode_count(positions, held,
axis_kind)`, the one home of the rank (R1): it returns the free atoms, the
motions removed and the modes a run reports. On the two carried runs (what each
is: [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6.1),
copied into a scratch folder first, as every example of this chapter reads
them:

```python
>>> import math, shutil, tempfile
>>> from pathlib import Path
>>> import numpy as np
>>> from molbuilder import data_dir
>>> from molbuilder.postprocess import vibration, parse
>>> tree = Path(tempfile.mkdtemp())        # a scratch folder, never your projects
>>> carried = data_dir() / "examples" / "vibration-frames-run"
>>> for name in ("methanol", "CO2"):
...     _ = shutil.copytree(carried / name, tree / "P" / "spectrum" / name)
...
>>> methanol = vibration(tree / "P/spectrum/methanol/01_freq/run-0")
>>> co2 = vibration(tree / "P/spectrum/CO2/01_freq/run-0")
>>> from molbuilder.spectra.normal_modes import mode_count
>>> methanol.element_symbols, methanol.free_atom_idxs
(('C', 'O', 'H', 'H', 'H', 'H'), (0, 1, 2, 3, 4, 5))
>>> mode_count(methanol.positions_ang, [], methanol.engine_axis_kinds)   # (free, removed, modes)
(6, 6, 12)
>>> co2.element_symbols, co2.free_atom_idxs     # the carbon, atom index 2, held
(('O', 'O', 'C'), (0, 1))
>>> mode_count(co2.positions_ang, [], co2.engine_axis_kinds)       # nothing held
(3, 5, 4)
>>> mode_count(co2.positions_ang, [2], co2.engine_axis_kinds)      # the carbon held, as run
(2, 2, 4)
>>> mode_count(co2.positions_ang, [0, 1], co2.engine_axis_kinds)   # both oxygens held
(1, 0, 3)
>>> len(methanol.modes), len(co2.modes)
(12, 4)
>>> thermo = parse(tree / "P/spectrum/CO2/01_freq/run-0/CO2.spectra.json").payload["thermo"]
>>> thermo["n_modes"], thermo["n_rigid_removed"]
(4, 2)
```

Methanol is the free molecule's $3\cdot 6 - 6 = 12$. CO₂ shows three rows of the
table in one molecule: free and straight, $9 - 5 = 4$ (the turn about its own
axis moves nothing); its carbon held, as the carried run was, $6 - 2 = 4$ — the
two turns about the held carbon survive, and the slides do not; both oxygens
held, $3 - 0 = 3$ — the table's trap, the one surviving turn moving only the
carbon, which sits on the axis. The result states what it removed
(`thermo["n_rigid_removed"]`, and the motions themselves in
`removed_motions`), so a reader checks the count against the run's own list
(§ 6, R6: a count stated in prose cites the run's own list).

### 3.1a Which motions the energy is invariant under — periodic vs isolated

The six of § 2 are six only for a system floating in empty space. A **periodic**
calculation — a slab repeating sideways forever, which is how a metal surface is
modelled — has fewer:

- **Translation still costs nothing.** Move every atom by the same vector and the
  crystal is the same crystal, shifted. *(These are the three acoustic modes.)*
- **Rotation costs something.** The repeating box does not turn with the atoms.
  Rotate the contents and they no longer meet their neighbours in the next box
  the same way — a different structure, a different energy. There is no
  rotational invariance to exploit, and **no rotational null vectors to remove**.

**The rule has no cases** — a rule with cases gets a wire wrong: a rotation generator is an antisymmetric matrix
$A$, and the rotation is a symmetry of the energy only if it maps every lattice
vector onto itself — $A\cdot a = 0$ for every lattice vector $a$ of a `periodic`
axis. The space of such $A$ has dimension **3, 1, 0, 0** for **0, 1, 2, 3**
periodic axes: no lattice leaves all three turns; a wire keeps the turn about its
own axis; a slab or a crystal keeps none. Translations are always three. So $G$
has six columns for an isolated system, four for a wire, three for a slab or a
crystal — and the table of § 3 gains these rows:

| the system | held atoms | $n_{\mathrm{rigid}}$ |
|---|---|---|
| periodic along one axis (a wire) | none | **4** |
| periodic along one axis (a wire) | all on one line along the wire's axis | **1**: the turn about that line, when a free atom is off it (0 when none is) |
| periodic along one axis (a wire) | any other | **0** |
| periodic along two or three axes | none | **3** |
| periodic along two or three axes | any at all | **0**: translation would move a held atom |

Which axes are `periodic` is the per-axis kind the calculation is computed on —
the structure's own `axis_kind` on an engine that computes in its box, and none
on one that builds the molecule in free space (`cell.engine_axis_kinds`,
[`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 2.1);
never the boolean `pbc()`, which cannot say *which* axis repeats. An axis that
continues (`transport`) binds a turn exactly as a repeating one does.

**What "moves nothing" means, since a rank needs a tolerance.** A surviving
motion is dropped when its root-sum-square displacement of the atoms in
question, per unit motion, is below **10⁻³ Å**: a molecule bent by numerical
noise is straight, and a molecule bent by a tenth of an Ångström is not. A
tolerance of a millionth would hand a real bend to the projection on a
geometry converged to ordinary criteria; PySCF's own linearity test sits at a
moment of inertia of 5·10⁻⁶ amu·Å², the same order of off-axis distance for a
light atom. The one home is `spectra/normal_modes.py`, and the four-molecule
gate against PySCF on free molecules ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 4.5) is what pins it.

**The junction case falls out as zero.** A slab with its lower layers held is the
second row: nothing survives, nothing is removed, and the spurious-mode problem
this document exists for does not arise there. It is a **molecular** problem.
That is not a reason to skip the rule for periodic systems — it is the rule
telling you, from the geometry, that there is nothing to do.

**Where the answer comes from:** what the calculation is computed in — a
molecule computed in a periodic box and a molecule computed in free space are
different models of the same molecule, and the box is the thing that decides.
On an engine that computes in the structure's box (SIESTA) that is the
structure's own per-axis periodicity, which molbuilder already records; an
engine that builds the molecule in free space (PySCF's `gto.M`) uses no box at
all, so its answer is a free molecule's whatever the structure states. One
function answers both, `cell.engine_axis_kinds`
([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md)
§ 2.1), and the deck, its Methods paragraph and the settings check all ask it.

> **Do not "restore" the rotations for a molecule in a large periodic box.**
> They are near-symmetries there, broken by the box, so the corresponding
> directions are *not* exact null vectors. Removing them would delete
> directions that carry real, if small, energy — the very error § 3.1's
> caution warns about, arriving from the opposite side.

### 3.2 The masses the two paths weigh with

A count is not the only thing the two paths can disagree about. Both mass-weight
the Hessian, and **both must use the same masses and the same normalisation**, or
the held-atom run reports different physics from the free one for no physical
reason. Two conventions exist in the wild for each, and picking differently on
the two paths is silent:

| | the two choices | what must be used, and why |
|---|---|---|
| **which masses** | whole mass *numbers* (H = 1, S = 32) or real isotope-averaged masses (H = 1.008, S = 32.06) | **isotope-averaged.** PySCF's `harmonic_analysis` and `thermo.thermo` both use them, and `thermo` takes no mass argument — so it is the only convention that agrees with itself. Note `atom_mass_list()` *defaults to the whole numbers*: the convention has to be asked for. |
| **how modes are normalised** | $\sum_k m_k\lvert L_k\rvert^2 = 1$ with masses in electron masses, or in amu | **amu.** The infrared prefactor (its derivation: [`vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) § 2.3) is derived for amu; feed it a mode normalised in electron masses and every intensity is wrong by the ratio of the two mass units, **1823×**. |

Measured, BDT at one geometry, free versus both sulfurs held (§ 9): the ring C–H
stretches agree to **0.001 cm⁻¹** and their infrared intensities to **0.2 %**.
Mixing the mass tables would move those frequencies **14.9 cm⁻¹** apart; mixing
the normalisations would put the held run's intensities low by the table's
factor. Both
defects are invisible in a free-atom run, because a free-atom run only ever
takes one of the two paths.

The frequency conversion follows from the choice and is therefore derived, never
typed a second time: a Hessian in Hartree/Bohr² weighted by amu has eigenvalues
in Hartree/(Bohr²·amu), so

$$
\begin{aligned}
\text{wavenumber (cm}^{-1}\text{)} &= \sqrt{\text{eigenvalue}}\times\texttt{HARTREE\_CM1}\big/\sqrt{\texttt{AMU\_ELECTRON\_MASS}}\\
&= \sqrt{\text{eigenvalue}}\times 5140.487\ldots
\end{aligned}
$$

whereas the electron-mass convention would use `HARTREE_CM1` alone. Both are
correct; mixing them is not. The constant lives in `constants.py`, derived from
the two it is made of.

### 3.2a Another isotope — the masses change, the force constants do not

> **In short.** Putting another isotope of an element on an atom — deuterium
> for hydrogen — changes how heavy that atom is and nothing else: the
> electrons, the bonds, the energy and its second derivatives stay as they
> were. So one vibration's force constants serve every isotopologue of the
> molecule, and its modes at other masses are one more diagonalisation —
> the same one, with the new masses. Heavier atoms vibrate more slowly: a
> bond between two atoms vibrates at a frequency that goes as
> $1/\sqrt{\mu}$, $\mu$ the pair's reduced mass.

**Why the force constants stay.** In the Born–Oppenheimer approximation —
the one every calculation here makes — the electrons are solved for nuclei
held at fixed positions, and the energy $E(R)$ they give depends on where
the nuclei are and on their charges, not on how heavy they are. The Hessian
$H_{I\alpha,J\beta} = \partial^2 E/\partial R_{I\alpha}\,\partial R_{J\beta}$
(Eh/bohr²) is a property of $E(R)$, so it is the same for every isotopologue
at the same geometry, and the geometry — the minimum of $E(R)$ — is the same
too. The masses enter only where § 4b.1 weights the block:

$$
D'_{AA} = M'^{-1/2}_A\,H_{AA}\,M'^{-1/2}_A ,
\qquad
D'_{AA}\,e'_\nu = \omega'^2_\nu\,e'_\nu ,
\qquad
\mathbf L'_\nu = M'^{-1/2}_A\,e'_\nu ,
$$

$M'_A$ the free atoms' new masses (amu, each three times on the diagonal),
$\omega'_\nu$ the new frequencies and $\mathbf L'_\nu$ the new patterns,
normalised $\sum_A m'_A\lvert\mathbf L'_{\nu,A}\rvert^2 = 1$. (Beyond
Born–Oppenheimer the nuclei's own motion adds small, mass-dependent
corrections to $E(R)$; a harmonic calculation at either mass leaves them
out alike.)

**The force constants that stay are the block's** — $H$, the bond's own
stiffness. A mode's force constant as Gaussian prints it beside each
frequency is something else: $k_\nu = \mu_\nu\omega_\nu^2$, with the mode's
reduced mass $\mu_\nu = 1/\sum_A\lvert\mathbf L_{\nu,A}\rvert^2$ (amu, the
pattern normalised as above;
[`engines/vibration.md`](?doc=engines/vibration.md) § 6.11, part 3 (*The
per-mode record*)). It is the
mode's, and follows the masses as its reduced mass and frequency do: on the
H₂ of the worked example below ($k$ = 41.713 eV/Å² = 6.6832 mdyn/Å, the
block) it is $2k$ = 13.366 mdyn/Å for H₂ and D₂ alike and 12.033 for HD,
while the block is one. Each mode of a result states both
(`m.reduced_mass_amu`, `m.force_constant_mdyn_per_ang`); on the carried
methanol's O–H stretch, continuing the example of § 3.1:

```python
>>> m = methanol.mode(12)                       # the O-H stretch
>>> round(m.frequency_cm1, 2), [round(s, 3) for s in m.motion_share.tolist()]
(3823.96, [0.0, 0.059, 0.0, 0.0, 0.0, 0.941])
>>> L = m.eigenvector_canonical_over_atoms_per_amu12   # in amu⁻½, one row per atom
>>> round(1 / float((L ** 2).sum()), 4), round(m.reduced_mass_amu, 4)
(1.0668, 1.0668)
>>> from scipy import constants as K
>>> k = (2 * math.pi * K.c * 100 * m.frequency_cm1) ** 2 * m.reduced_mass_amu * K.atomic_mass
>>> round(k / 100, 4), round(m.force_constant_mdyn_per_ang, 4)   # N/m to mdyn/Å
(9.1906, 9.1906)
```

Its reduced mass, 1.067 amu, is near the hydrogen's own: the stretch is 0.941
the hydroxyl H's motion (`motion_share`) and 0.059 the oxygen's.

**Three consequences, each a rule the code keeps:**

1. **The whole-body motions removed are the same; what is left of them is
   not.** The motions of § 3.1 are built from the geometry alone — where the
   atoms sit and which are held — so an isotopologue removes exactly the
   motions the run removed. The vibrations are what is orthogonal to them
   **in the new masses' metric**: $\sum_A m'_A\,\mathbf g_A\cdot\mathbf L'_{\nu,A} = 0$
   for each such motion $\mathbf g$ — for a free molecule, the new centre of
   mass held still and the new molecule not turning (Eckart's conditions
   [Eckart1935] at the new masses). **Why the force constants are kept,
   not rebuilt from the modes:** the run's modes and frequencies give back
   $M L\Lambda L^{\mathsf T} M$ — the block with its coupling to the removed
   motions taken out in the run's own masses' metric. That is the block
   itself only where the coupling is zero, an exact Hessian at a minimum; a
   real engine's block keeps some. Measured on the carried runs, both at a
   minimum: CH₃OD's torsion comes out 0.036 cm⁻¹ apart rebuilt from the
   modes or from the stored block (268.585 against 268.549), and the carried
   CO₂'s bends with one ¹⁸O by 0.003 cm⁻¹; off a minimum, far more. The
   stored force constants give the isotopologue exactly as the run's own
   path would. They are stored
   with the result (`hessian_eh_per_bohr2`) and checked against its modes
   when it is read
   ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6); a result
   that does not store them is refused at other masses, in words that say
   so (which results store them:
   [`engines/vibration.md`](?doc=engines/vibration.md) § 6.1).
2. **A held atom's mass enters nothing.** The partial Hessian holds the held
   atoms still, as if infinitely heavy (§ 3's table), so their masses are in
   neither the block nor the motions: deuterating a held atom changes no
   mode — the modes come back as they were, the probe's record with them.
3. **Every free atom's mass times one factor $s$ divides every frequency by
   $\sqrt s$.** $M' = sM$ gives $D' = D/s$ over the same complement:
   $\omega' = \omega/\sqrt s$, each pattern divided by $\sqrt s$. The closed
   form a real engine's block is held to: CO₂ with its carbon held and both
   oxygens ¹⁸O (17.99915961286 amu against the standard 15.999) divides
   every frequency by the same $\sqrt{17.99916/15.999}$ (the example
   below).

**Worked example — H₂, HD and D₂ from one force constant.** The H₂ of § 4b.2,
measured by SIESTA: one bond of force constant $k$ = 41.713 eV/Å², both
atoms free, so one stretch at

$$
\tilde\nu = \frac{1}{2\pi c}\sqrt{\frac{k}{\mu}} ,
\qquad
\mu = \frac{m_a m_b}{m_a + m_b} ,
$$

$\tilde\nu$ in cm⁻¹, $c$ the speed of light in cm/s. The masses: the
standard atomic weight the result states for hydrogen, 1.008 amu, and the
deuterium atom, 2.01410177812 amu (NIST, *Atomic Weights and Isotopic
Compositions*, read 2026-11-28). Each number below computed from these
before it was written:

| molecule | $\mu$ (amu) | $\tilde\nu$ (cm⁻¹) | $\tilde\nu/\tilde\nu_{\mathrm{H_2}} = \sqrt{\mu_{\mathrm{H_2}}/\mu}$ | $Q_{\mathrm{zp}}$ (amu½·Å) | each atom's share of the motion |
|---|---|---|---|---|---|
| H₂ | 0.504000 | 4744.06 | 1 | 0.05961 | 0.5, 0.5 |
| HD | 0.671789 | 4109.13 | 0.866161 | 0.06405 | H 0.6665, D 0.3335 — the light atom moves more: $m_{\mathrm D}/(m_{\mathrm H}+m_{\mathrm D})$ |
| D₂ | 1.007051 | 3356.14 | 0.707440 | 0.07087 | 0.5, 0.5 |

With one atom held (§ 4b.2's second row, $\tilde\nu = \frac{1}{2\pi c}\sqrt{k/m}$
of the free atom alone): the free atom an H, 3354.56 cm⁻¹; a D, 2373.15 cm⁻¹,
$\sqrt{m_{\mathrm H}/m_{\mathrm D}}$ = 0.707440 of it; the **held** atom made a
D, 3354.56 cm⁻¹ still (consequence 2).

**What the masses alone do not carry: the strengths, the thermochemistry
and the probe.**

- *The strengths.* An infrared or Raman strength is a derivative along the
  mode (§ 4a.1). The isotopologue's modes are new directions, so its
  strengths would need the derivative along each atom's own coordinates,
  projected on them anew. A result keeps no such derivative per atom on
  either engine: PySCF's are projected on its own modes, and SIESTA's
  charges and optical calls are taken along its own modes. So molbuilder
  gives no strength at other masses; the strengths are the result's, at its
  own masses.
- *The thermochemistry.* It is the result's, at its own masses; the
  isotopologue's zero-point energy and free energy are not computed.
- *The probe.* Its nodes were placed along the run's own modes, so a mode at
  other masses has none — unless no free atom's mass changed (consequence 2).

**Each mode moves as far as the atom made heavier takes part in it.** The
figure puts the closed form beside the carried runs.

- **Left**: a bond's frequency against its pair's reduced mass — the worked
  example's H₂, HD and D₂, methanol's O–H stretch made O–D, and CO₂ with
  both oxygens ¹⁸O — all on the one curve $(\mu'/\mu)^{-1/2}$.
- **Right**: every mode of the carried methanol with its hydroxyl H made a
  D, matched to its partner by the overlap of the two patterns, against
  that H's share of the mode's motion ($m_A\lvert\mathbf L_A\rvert^2$,
  [`engines/vibration.md`](?doc=engines/vibration.md) § 6.11, part 3 (*The
  per-mode record*)). A mode it takes no part in stays where it was (the
  C–H stretches, within 0.4 cm⁻¹); the O–H stretch (0.941 of its motion on
  that H) falls by nearly the two-body ratio; the modes in between — the
  torsion and the C–O–H bends — fall part of the way, as far as that H
  takes part, mixing anew with their neighbours at the new masses. The
  dashed line is the estimate from each mode's own pattern at the new
  masses, $\tilde\nu'/\tilde\nu \approx 1/\sqrt{1 + p\,(m_{\mathrm D}/m_{\mathrm H} - 1)}$,
  $p$ the share.

![A frequency against the reduced mass, and every methanol mode made CH₃OD](img/normal-modes/frequency-against-reduced-mass.svg)

**Computed by** — `postprocess.vibration(path).with_masses({atom index:
mass})`: the masses of the atoms named — indices from 0 in the user's order,
masses in amu, the person's numbers (molbuilder keeps no table of isotopes),
every other atom keeping its own — and the vibration at those masses, every
mode diagonalised again from the stored force constants through the one
harmonic path, with every mechanical quantity of the record. What it holds
and says of its masses, and what it refuses, is its manual's
([`engines/vibration.md`](?doc=engines/vibration.md) § 6.11, part 6
(*Reading it, and computing with it*)); here, the science's checks.
Continuing the example of § 3.1:

```python
>>> D = 2.01410177812                           # the deuterium atom, amu
>>> ch3od = methanol.with_masses({5: D})        # the hydroxyl H, atom index 5
>>> round(methanol.mode(12).frequency_cm1, 2), round(ch3od.mode(9).frequency_cm1, 2)
(3823.96, 2784.12)
>>> mO, mH = methanol.masses_amu[1], methanol.masses_amu[5]
>>> mu = lambda a, b: a * b / (a + b)
>>> round(methanol.mode(12).frequency_cm1 * math.sqrt(mu(mO, mH) / mu(mO, D)), 2)
2784.09
>>> [round(f.frequency_cm1, 2) for f in methanol.modes[8:11]], [round(f.frequency_cm1, 2) for f in ch3od.modes[9:12]]
([2961.79, 3012.41, 3105.52], [2961.87, 3012.39, 3105.84])
>>> ch3od.mode(1).probe is None, methanol.mode(1).probe is None
(True, False)
>>> O18, C13 = 17.99915961286, 13.00335483507
>>> heavy = co2.with_masses({0: O18, 1: O18})
>>> [round(a.frequency_cm1 / b.frequency_cm1, 7) for a, b in zip(heavy.modes, co2.modes)]
[0.9428016, 0.9428016, 0.9428016, 0.9428016]
>>> round(math.sqrt(co2.masses_amu[0] / O18), 7)
0.9428016
>>> c13 = co2.with_masses({2: C13})            # the held carbon
>>> [a.frequency_cm1 == b.frequency_cm1 for a, b in zip(c13.modes, co2.modes)]
[True, True, True, True]
```

The O–D stretch is mode 9 of CH₃OD — modes are numbered by frequency, so a
pattern's number changes with the masses. It lands 0.03 cm⁻¹ from the
two-body estimate $\sqrt{\mu_{\mathrm{OH}}/\mu_{\mathrm{OD}}}$, because 0.059
of the O–H stretch's motion is the oxygen's and the rest of the molecule
barely moves. CO₂ with its carbon held is consequence 3 exactly: every mode
is the oxygens' alone, so both oxygens ¹⁸O divide every frequency by
$\sqrt{17.99916/15.999}$; a ¹³C on the held carbon is consequence 2, every
frequency the same number.

### 3.2b Modes of one frequency — what a structure's symmetry fixes, and what it leaves free

**Why modes share a frequency.** An operation of the structure — a
rotation or reflection $R$ that puts each atom on an atom of its kind (its
element, its isotope and, in a calculation, the basis it is given), the map
$\pi$ — leaves the energy unchanged, so in the mass metric it
commutes with the mass-weighted Hessian $D$. Its matrix on the modes,
$D_{kl}(R) = \sum_A m_A\,\mathbf L_{k,\pi(A)}\cdot R\,\mathbf L_{l,A}$, can
mix only modes of one frequency, and the operations together act on each
frequency's modes as one irreducible representation of the structure's
group: one mode for a symmetry no operation turns into another, two for a
threefold axis's pairs or a linear molecule's bends, three for a
tetrahedron's triples [Wilson1955]. Within such a **degenerate set** every
orthonormal turn is as much its modes as any other: the eigensolver returns
one at random, and two calculations need not return the same.

**What a turn changes, and what it does not.** A mode's own direction, the
direction of its dipole change $\partial\mu/\partial Q$ and its
polarizability change $\partial\alpha/\partial Q$ are the turn's: under
$\mathbf L'_j = \sum_i R_{ji}\mathbf L_i$ each is the same combination of
the members'. Any strength that is a square of them summed over the set is
not — $\sum_j\lvert\sum_i R_{ji}\mathbf v_i\rvert^2 = \sum_i\lvert\mathbf
v_i\rvert^2$ for any orthogonal $R$ — so the set's infrared and Raman
totals, along any one light or averaged over all, are the set's own. Where
the symmetry is exact and its representation stays irreducible over the
real numbers, Schur's lemma makes each member's orientation-averaged
strength the same too (NH₃'s bend pair on PySCF, measured for the rule of
[`engines/vibration.md`](?doc=engines/vibration.md) § 4.5, equal to four
figures in both channels; its stretch pair's infrared, a residue of 1.5·10⁻⁵ of the strongest (0.0017 km/mol), 0.6 % apart); a polarized one, a single light along a fixed direction, is the
turn's.

**Finding the sets from the structure.** The frequencies a calculation
gives a set are equal only to its noise, and a real-space mesh, whose cube
keeps a threefold axis only roughly, splits a pair by more than separates
two of a molecule's single modes. So a set is
read from the operations, never from the frequencies: two modes are one set
where some operation mixes them. Modes of different symmetry are mixed by
none, $D_{kl} = 0$ but for the noise. Within a set of $d$ modes, Schur's
orthogonality puts the average of $\langle\mathbf w, D(g)\mathbf
v\rangle^2$ over the group at $1/d$ for any two unit vectors of the set —
for an absolutely irreducible set from $\tfrac1{\lvert G\rvert}\sum_g
D_{ij}(g)D_{kl}(g) = \delta_{ik}\delta_{jl}/d$, and for the pairs of
C₃, C₄, S₄, C₆ and their kin, irreducible over the real numbers but not
over the complex ones, from the same with a further antisymmetric term,
which that average cancels — so some operation mixes any part of the set
with the rest by at least $1/\sqrt d$: 0.71 for a pair, 0.58 for a
triple, 0.45 for five, the largest set a point group has; a repeating
structure's translations can make larger sets, for which the bound alone
does not reach the rule's threshold past 25 members. A linear molecule's
group is infinite, and of it the rule tries the quarter turns about the
axis, the mirrors through and across it and the inversion; the quarter
turn alone carries one bend wholly onto the other. The rule's numbers and
the runs they were measured on are
[`engines/vibration.md`](?doc=engines/vibration.md) § 4.5.

**Two calculations of one structure** — another isotope, another method —
are compared mode by mode only after their modes are matched by overlap in
each one's own masses' metric, each turned by its overlap's sign, and a set
as a whole by the orthogonal turn nearest its overlap block (the orthogonal
Procrustes problem: $M = U\Sigma V^{\mathsf T}$, $T = VU^{\mathsf T}$). An
isotope may break the symmetry that made a set — methane's triples, one
hydrogen made deuterium, become a pair and a single mode — and the match
then states how much of each new mode lies within the old set
([`engines/vibration.md`](?doc=engines/vibration.md) § 6.11, part 6).

### 3.3 What other codes do, and why the testing weight sits on the rank rule

Four places were checked for an implementation to borrow, so that this
would be a borrowing where one was available:

- **PySCF has nothing.** Not one of the eight entry points in
  `pyscf.hessian.thermo` takes a frozen list, an atom list or a mask;
  `harmonic_analysis(mol, hess, …)` reads the whole molecule and the whole
  curvature table. Four phrasings searched on its issue tracker, nothing; no
  such module in `pyscf-forge` or `pyscf/properties`; the installed tree
  grepped for `partial_hessian|phva|frozen_atoms`, nothing. *(And the obvious
  trick fails instructively: give the held atoms a huge mass and call
  `harmonic_analysis` anyway. It computes the centre of mass from those
  masses, so the centre lands on the held atoms, and it then removes six
  motions built around that centre. Six is wrong — for BDT with both sulfurs
  held the answer is one, for a held slab zero — the published error
  [Vester2024] warns against, arrived at by a shortcut.)*
- **ASE projects nothing.** The most widely used
  implementation of held-atom vibrational analysis [ASE2017],
  `Vibrations(atoms, indices=[…])`, displaces only the chosen atoms and then
  `omega2, modes = np.linalg.eigh(self.im[:, None] * H * self.im)`:
  mass-weight, diagonalise, **no projection**, $3n$ modes for $n$ displaced
  atoms — the leftover turns of § 1 reported as modes. The leftover-motion
  problem is a community-wide wart, not a molbuilder peculiarity.
- **Others have hit the wart and bolted projection on.** A pull request
  against an ASE-based toolchain, *"Project translations/rotations out of
  Hessians for all calculators"*, gives the reason this document measured:
  the rigid-body modes otherwise stay in the frequency list *"contaminated by
  residual gradients, grid noise or finite-difference error"*, and with
  projection they *"vanish to machine precision"* — but it projects all six,
  which is right for a free molecule and wrong when atoms are held.
- **The literature says it from the physics side.** Ghysels *et al.*,
  comparing partial-Hessian techniques: *"Although the PES is still invariant
  under the six global translations and rotations, the zero eigenvalues
  corresponding to global rotations may be lacking."* [Ghysels2010]

| | what it does when atoms are held |
|---|---|
| ASE [ASE2017] | projects nothing — the leftover stays in the list |
| the ASE-based pull request | projects all six — right for a free molecule, **wrong** when atoms are held |
| Vester & Olsen [Vester2024] | identifies and removes after the fact, by character |
| **the rank rule of § 3.1** | computes the right number from the geometry: 6, 5, 4, 3, 1 or 0 |

**What this settles — why molbuilder writes the rule itself.** The risk of
writing the rule ourselves is **not** "replacing
a well-tested routine with ours", because there is no upstream held-atom
implementation whose correctness would be second-guessed — there is none to
replace. The real risk is the opposite one: the rank rule is ahead of every
published implementation, so nobody else's testing covers it. That is why the
whole testing weight sits on it (§ 7): it must reproduce the textbook answer
everywhere a textbook has one — the gate against PySCF on free molecules —
before it is trusted on the one case only it handles.

---

## 4. When the zero is exactly zero — and when it is not

The six motions of § 2 are not equally safe.

**Translations are exact everywhere.** Slide the molecule and the energy is
identical, whatever geometry you started from.

> This asymmetry is not a subtlety of our own: Ghysels *et al.* state the same
> thing about a partially optimised geometry in one line — *"The Cartesian
> Hessian has only 3 zero-eigenvalues instead of 6, implying that the rotational
> invariance is not manifest anymore. Spurious imaginary frequencies appear."*
> [Ghysels2008] Three survive, three do not, and which three is decided by the
> gradient.

**Rotations need a stationary point.** Turning is a curved path in Cartesian
space, so the second derivative along it picks up a first-derivative term:

$$
\frac{d^2E}{d\theta^2} = u^{\mathsf T} H u + \nabla E\cdot x''
$$

The left side is zero (turning costs nothing). So $u^{\mathsf T}Hu = 0$ — the rotation is a
true zero mode — **only when $\nabla E\cdot x'' = 0$**, which is guaranteed at a
stationary point and not otherwise.

**The held-atom case is better than it looks.** At a *constrained* minimum the
free atoms have no force on them, while the held atoms generally do — they are
carrying the constraint. Both terms of $\nabla E\cdot x''$ still vanish:

* on the free atoms, $\nabla E = 0$ by definition of the constrained minimum;
* on the held atoms, $x'' = 0$, because they lie on the rotation axis and a
  point on the axis does not move at all.

So **at a constrained minimum the surviving motion is an exact zero mode**, even
though the full gradient is not zero. This is worth stating plainly because the
obvious worry — "the forces are not zero, so the argument fails" — is answered
by *which* forces are not zero and *which* atoms move.

### 4.1 What this looks like in numbers

BDT with both sulfurs held, the same two sulfurs and the same 36 modes, run at
two geometries. The table shows how much of the turning motion each mode
contains (the decomposition is exact: the squares sum to 1.000000):

| | where the turning motion went |
|---|---|
| **at the minimum** (forces on free atoms zero) | **100.0 %** in one mode at **−0.93 cm⁻¹**; every other mode ≤ 0.0004 |
| **off the minimum** ($\lVert\nabla E\rVert_\infty = 1.9\times10^{-2}$ Eh/Bohr) | **96.5 %** in a mode at **96.78 cm⁻¹**; 2.5 % at 284.58; 0.7 % at 157.54 |

The second row is the one to remember. Off a stationary point the turning
motion **acquires a frequency of 97 cm⁻¹ and sits in the middle of the real
vibrations**, where nothing about its frequency marks it out.

**A negative number is an imaginary frequency.** The diagonalisation gives
each mode an eigenvalue $\lambda = \omega^2$; a curvature below zero has no
real $\omega$, and every route writes the frequency in one sign,
$\operatorname{sign}(\lambda)\sqrt{\lvert\lambda\rvert}$ — so the −0.93 cm⁻¹
above is a curvature a hair below zero, and a zero frequency (no curvature)
is not imaginary. One rule says which modes are imaginary, `vibration.is_imaginary`:
each mode's `has_imag`, written by both engines' routes, is its answer, and
a thermochemistry sum leaves those modes out and counts them
(`thermo["n_imag_excluded"]`). Continuing the example of § 3.1:

```python
>>> from molbuilder.vibration import is_imaginary, projected_on_mode
>>> is_imaginary(-0.93), is_imaginary(0.0), is_imaginary(338.09)
(True, False, False)
```

(`projected_on_mode` is § 4a.1's.)

### 4.2 A structure relaxed under other settings — the force it shows, and what that force does

**Why a relaxed structure shows a force here.** A force belongs to the
geometry *and* to the settings that compute it: the k-points, the mesh
cutoff, the reach of the basis orbitals (`PAO.EnergyShift`), the functional.
A relaxation leaves the atoms at rest under its own settings. The vibration
computes the forces again under its own — at the force-constant run's first,
unmoved step — and where the two sets of settings differ, the same
coordinates are no longer at rest. Measured on a gold–BDT–gold junction (a
person's SIESTA vibration: its 20 free atoms the molecule and the eight gold
atoms at its two contacts, the deeper gold held):

| | the relaxation | the vibration |
|---|---|---|
| k-points | 5×5×1 | 1×1×1 |
| `MeshCutoff` | 400 Ry | 300 Ry |
| `PAO.EnergyShift` | 0.005 Ry | 0.01 Ry |
| largest force on the free atoms, the same coordinates | 0.0047 eV/Å | 0.38 eV/Å |

The force sits at the contacts: 0.31–0.38 eV/Å on the gold atoms bonded to
sulfur and 0.26 eV/Å on each sulfur, all along z; at most 0.13 eV/Å on a
carbon and 0.15 eV/Å on a hydrogen. molbuilder names the settings that differ
before the run and reports the force against the tolerance after it — those
rules are [`engines/vibration.md`](?doc=engines/vibration.md) § 2.2's. With the
deep gold held, no whole-body motion survives (§ 3.1a), so the force cannot
make the spurious turn of § 4.1; what it does is below.

**What the force does to the force constants: nothing.** SIESTA keeps the
forces of the unmoved first step and subtracts them from the forces of every
nudge (`Src/ofc.f90`), and molbuilder averages the two sides of each nudge
(a central difference, `parse/engines/siesta_fc.py`). The force constants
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
  +0.09 Å; along the softest motions the whole molecule tilts and slides by
  up to 0.2 Å without changing a bond.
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
  fragile, and these numbers say nothing more about them.
- *What this is.* An estimate, not a run: the run's file holds the
  curvature's change along each nudged coordinate, not the cross terms among
  three different ones.

**Which modes are infrared- and Raman-active.** Which modes light sees is
set mostly by the shape of the molecule and of each mode, and neither
changes. The geometry is the one given — the BDT in it nearly
centrosymmetric: inverted through its centre, no atom misses by more than
0.07 Å — and the mode shapes above hold. The heights are a separate matter:
the infrared (from the charges) and the Raman (from the optical calls) are
computed under the vibration's settings, and how much they move under the
relaxation's has not been measured.

**What is not measured — the settings' own effect.** Everything above
compares points under the vibration's settings. How far the curvature under
1×1×1 / 300 Ry / 0.01 Ry differs from the curvature under 5×5×1 / 400 Ry /
0.005 Ry at the same geometry is measured only by taking the force constants
under both. The leftover force shows where the two disagree: at the
gold–sulfur contacts, not inside the ring.

**For a frame set feeding transport**
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5,
[`engines/transport.md`](?doc=engines/transport.md) § 2a.9): frame 0 is the
geometry as given, and the transport computes under its own settings. Where
those are the relaxation's — 5×5×1 / 400 Ry / 0.005 Ry here — frame 0 is at
rest for the transport, and relaxing first under the vibration's settings
would move it off that point. Whether to relax first is the person's choice
([`engines/vibration.md`](?doc=engines/vibration.md) § 2.2).

---

## 4a. Intensities — how the strength of a band is obtained

A mode list is half a spectrum. The other half is **how strongly each mode
absorbs or scatters light**, and that is a different calculation with its own
rules. It belongs in this document because it consumes the mode vectors § 3
produces, and gets the wrong answer if their normalisation is wrong.

### 4a.1 What an intensity actually is

An infrared band is strong when the vibration **moves charge** — when the
molecule's dipole moment changes as the atoms move along that mode. So the
quantity wanted is the dipole's rate of change along the mode, $d\mu/dQ$,
and the intensity is a constant times its square. The formula — the
constant for a molecule tumbling freely, its form for a molecule held in
one orientation in light along one direction, their units, and the
derivation of both — is
[`vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 2.3's.

**A derivative along a mode is a projection.** Every route measures how a
quantity $X$ — a charge, the dipole, the polarizability — changes as each
free atom moves along x, y and z, and gets its change along the mode by one
sum over the atoms,
$dX/dQ = \sum_k (\partial X/\partial \mathbf R_k)\cdot\mathbf L_k$, with the
mode's pattern in the normalisation of § 3.2 (`vibration.projected_on_mode`,
the one projection both engines' strengths use).

Raman is the same idea one level out: a band scatters when the mode changes
how *polarisable* the molecule is. The polarizability $\alpha$ is a 3 × 3
tensor (Å³): the dipole the electrons take on in a unit field, per
direction. Its change along the mode, $\alpha' = d\alpha/dQ$, enters through
two numbers that do not depend on how the molecule is turned:

$$
a' = \tfrac13\bigl(\alpha'_{xx} + \alpha'_{yy} + \alpha'_{zz}\bigr) ,
\qquad
\gamma'^2 = \tfrac12\Bigl[(\alpha'_{xx}-\alpha'_{yy})^2 + (\alpha'_{yy}-\alpha'_{zz})^2 + (\alpha'_{zz}-\alpha'_{xx})^2\Bigr] + 3\bigl(\alpha'^2_{xy} + \alpha'^2_{yz} + \alpha'^2_{xz}\bigr)
$$

— $a'$ the change of the mean polarizability, $\gamma'$ the change of its
anisotropy, how unequal its three directions are. Placzek's activity for
plane-polarised light, averaged over the molecule's orientations, is

$$
S = 45\,a'^2 + 7\,\gamma'^2 \quad \text{Å}^4/\text{amu}
$$

[Wilson1955]. It is an activity, not a cross-section: the laser's frequency
and the scattered light's $\tilde\nu^4$ are not in it. On PySCF, $\alpha$ is
the coupled-perturbed (analytic) polarizability at each geometry, and the
run also states $\alpha$ itself at its own geometry
(`equilibrium.polarizability_ang3`), which an outside check of the
activities differentiates. On SIESTA, Raman is a different quantity — the
polarizability along one direction, from the optical calls at a laser
([`vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3).

**Computed by** — PySCF's result stores each mode's infrared strength, its
dipole change and its activity, with the route each came by
([`engines/vibration.md`](?doc=engines/vibration.md) § 4.6); the strength's
formula is `spectra.activity.ir_strength_km_mol`. On the carried methanol,
continuing the example of § 3.1:

```python
>>> result = parse(tree / "P/spectrum/methanol/01_freq/run-0/methanol.spectra.json").payload
>>> result["ir_route"], result["raman_route"], result["raman_fd_step_ang"]
('finite-difference', 'finite-difference', 0.005)
>>> from molbuilder.spectra.activity import ir_strength_km_mol
>>> co = result["modes"][2]                      # mode 3, the C-O stretch
>>> dmu = np.array(co["dipole_derivative_d_per_ang_amu12"])   # Debye per amu½·Å
>>> round(ir_strength_km_mol(dmu), 3), round(co["ir_intensity_km_mol"], 3)   # the formula on the stored change; the stored strength
(38.979, 38.979)
>>> round(ir_strength_km_mol(2 * dmu) / ir_strength_km_mol(dmu), 9)            # twice the change, four times the strength
4.0
>>> alpha = np.array(result["equilibrium"]["polarizability_ang3"])   # Å³, at the run's geometry
>>> alpha.round(4) + 0.0                          # + 0.0: a zero by symmetry printed unsigned
array([[ 2.4351, -0.158 ,  0.    ],
       [-0.158 ,  2.5733,  0.    ],
       [ 0.    ,  0.    ,  2.1731]])
>>> a_mean = np.trace(alpha) / 3
>>> gamma2 = 0.5 * ((alpha[0, 0] - alpha[1, 1]) ** 2 + (alpha[1, 1] - alpha[2, 2]) ** 2 + (alpha[2, 2] - alpha[0, 0]) ** 2) + 3 * (alpha[0, 1] ** 2 + alpha[1, 2] ** 2 + alpha[0, 2] ** 2)
>>> round(float(a_mean), 4), round(float(gamma2), 4)
(2.3938, 0.1988)
>>> [round(md["raman_activity_a4_amu"], 2) for md in result["modes"]]
[3.68, 1.08, 6.04, 6.18, 2.3, 22.17, 12.12, 16.09, 152.02, 85.48, 82.82, 78.38]
>>> C, O = 0, 1                                  # the C-O bond
>>> r = methanol.positions_ang[O] - methanol.positions_ang[C]
>>> grad = np.zeros((6, 3)); grad[C], grad[O] = -r / np.linalg.norm(r), r / np.linalg.norm(r)
>>> L3 = methanol.mode(3).eigenvector_canonical_over_atoms_per_amu12
>>> round(float(projected_on_mode(grad, L3)), 4), round(float(methanol.mode(3).bond_change_per_q_per_amu12[0]), 4)
(0.3352, 0.3352)
```

With Raman asked, PySCF's infrared rides the Raman sweep: the dipole at the
same displaced geometries, central differences at 0.005 Å, so its route reads
`finite-difference` (§ 4a.2). The C–O stretch's stored strength is the
formula on its stored dipole change. The molecule's mean polarizability,
2.39 Å³, is the mean of $a'$ taken on $\alpha$ itself, and $\gamma^2$ beside
it its anisotropy — the mean low against the measured 3.29 Å³ (CRC Handbook)
because def2-SVP has no diffuse functions; the activities
are each $45a'^2 + 7\gamma'^2$ of $\alpha$'s change. The last line is the
projection on a quantity whose change is known on paper: the C–O length's
gradient (−û on the carbon, +û on the oxygen) projected on mode 3 is that
bond's change per unit $Q$, the number the bond check reads
([`vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b.6),
its sign the mode's, which one rule fixes
([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5).

> **This is where § 3.2's normalisation becomes load-bearing.** The
> infrared constant is derived for modes normalised with masses in **amu**;
> a mode normalised otherwise puts every intensity out by § 3.2's factor.
> The mode count and the intensity scale are not separate concerns; they
> are the same convention, read twice.

### 4a.2 How the derivatives are obtained, and the rule that follows

Which route produces $d\mu/dR$ (the Hessian's own response, contracted with
dipole integrals; a dipole at each nudged geometry; or the Raman sweep's
points read for free), what each was measured to cost, the two corrections
the analytic route needs so that asking for intensities never moves a
frequency, and the fact that the route is chosen at **run time** because the
analytic module is a property of the environment the deck lands in — all of
that is the implementation contract's,
[`engines/vibration.md`](?doc=engines/vibration.md) § 4.6. The rule this
document keeps is the one that follows from the measurements: **analytic
only when infrared is the only strength asked for and no atom is held**, and
the Methods paragraph stays route-neutral until the results say which route
ran.

### 4a.5 Where infrared is not well defined

**Charged molecules.** An ion's dipole depends on the origin: moving it by
$\mathbf O$ changes the dipole by $-q\,\mathbf O$. molbuilder's dipole is PySCF's,
about the fixed point (0, 0, 0), and a fixed origin drops out of the
derivative, so $d\mu/dQ$ is the same from any fixed point. It differs from an
origin that moves with the molecule only by $q\,d\mathbf R_{\mathrm{cm}}/dQ$.
With no atom held every vibration leaves the centre of mass in place (the
modes are orthogonal to the three translations), so that term is zero and an
ion's infrared is as well defined as a neutral molecule's. With atoms held a
mode can move the centre of mass, and an ion's intensity then carries
$q\,d\mathbf R_{\mathrm{cm}}/dQ$: the net charge's own motion, counted because the
origin is fixed in space. It is computed, and said so.

**Systems with held atoms.** The intensity formula is unchanged: it consumes
the free-atom mode vectors and the derivatives $\partial\mu/\partial R_k$ over the free atoms,
and each of those derivatives carries the *whole* system's electronic response
to that atom moving — the held atoms' electrons included, since every atom is
in every SCF. What is absent is the held nuclei's own motion, which the model
sets to zero on purpose. So the caveat is the model's, not the formula's: for a
molecule anchored at one or two atoms the constrained model is a small change;
for a molecule on a metal represented by a finite cluster, the cluster screens
differently from the metal and the field at the molecule is not the incident
one (§ 4b.7). The number is computed; how much it means is the reader's
judgement, and § 4b.7 says what to weigh.

### 4a.5b The SIESTA route

Described with the PySCF route, side by side, in § 4b.4 and step by step in
§ 4b.6: force constants by central differences of SIESTA's forces over the
free atoms only, turned into modes by the job itself right after the
force-constant run, through the same harmonic path
([`engines/vibration.md`](?doc=engines/vibration.md) § 5.5). Its infrared
comes from the run's own charges, the free atoms'; its Raman from SIESTA's
optical calculation at displaced geometries, at a laser the person names
(§ 4a.6).

### 4a.6 SIESTA: the infrared from the run's charges, Raman from its optical calls

The SIESTA result stores **frequencies, mode shapes and the force
constants**, and **every atom's Hirshfeld and Voronoi charge at every
force-constant step** — and no strength. The strengths are computed when the
result is read, each a *view*: computed on request, at the person's choices,
never written into the result.

- **The infrared** of the free atoms: their dipole by their charges, its
  change along each mode, for light in vacuum along a direction the person
  picks ([`vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
  § 2). The free atoms are the system the vibration was described for; a
  periodic cell's own dipole is not defined (§ 4b.7). Born effective charges
  from the Berry-phase polarisation are the route for an insulating crystal,
  and SIESTA computes them for an insulator only; a junction is metallic.
- **The Raman** is the run's optical phase: SIESTA's optical calculation at
  $\pm\delta Q$ along each mode *Raman for* picks — every mode, or those in a
  frequency range — kept in the run's `.optical.nc` beside the result, and
  the strength — the squared change of the polarizability along the light —
  derived at a laser the person names after the run
  ([`vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
  § 3; problem 5 of § 4b.7 below).

*Compute Raman* and *Raman for* are one setting each on both engines
([`engines/vibration.md`](?doc=engines/vibration.md) § 3.1). Which modes each
channel marks active, on both engines, is one rule at a share the person sets
([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6).

**And for the junction work the more useful quantity is a different one again.**
What modulates a current is not how a mode couples to light but how it couples
to the *electrons* — $\partial H/\partial Q$ rather than $\partial\mu/\partial Q$. That is the electron–vibration
coupling, and it is the thing SIESTA's force-constant machinery can hand over
directly [Frederiksen2007, Galperin2007].

### 4a.7 How the strengths are checked

- **Band by band**: water's bands in the literature's windows with the right
  ordering; CO₂ keeping mutual exclusion — no mode both infrared- and
  Raman-active through its centre of inversion.
- **PySCF's Raman activities against an outside check**: the polarizability
  PySCF states at two geometries pushed $\pm\delta Q$ along each of water's
  stretches, Placzek's $45a'^2 + 7\gamma'^2$ on their central difference,
  agrees with the activity the run stored within 3 % (an end-to-end test,
  [`engines/vibration.md`](?doc=engines/vibration.md) § 10) — so a factor wrong on
  every mode (the projection doubled, a unit factor dropped), which no ratio
  between modes can show, cannot pass.
- **Not done**: a mode-by-mode comparison with another program's output.

The numbers are
[`engines/vibration.md`](?doc=engines/vibration.md) § 9's, the tests its
§ 10's.

---

## 4b. The two engines against the standard partial-Hessian workflow, and what the tool does — a systematic account

§ 3 says *what* is computed: the free–free block of the true Hessian, then the
surviving whole-body motions removed, then the mass-weighted eigenproblem.
This section sets that beside the **standard partial-Hessian workflow** for
a molecule on gold — PySCF for the isolated molecule or a metal cluster,
SIESTA for the surface or the junction — and its steps, A to G on each
engine. It shows the two engines meeting at one function, works the
smallest example with real numbers, organises the study as a **chain of
three outputs**, makes the treatment of **fixed atoms** explicit for each
engine, and walks both workflows step by step, saying at every step what
molbuilder does, where it differs, and what it does not compute. This section keeps the *why*; *how* each engine obtains the
block — the script, the deck, the cost read from the code — is
[`engines/vibration.md`](?doc=engines/vibration.md) §§ 4–5, and each step
below points there rather than repeating it.

*(Every code claim below is read from the code text:
`spectra/normal_modes.py`, `spectra/results.py` (`result_modes`),
`parse/engines/siesta_fc.py`, `spectra/vibrational_analysis.py`,
`spectra/siesta_vibration.py`, `pyscf/vibration_emitters.py`.)*

### 4b.1 The theory, in five lines

Near a geometry $R_0$, write the atoms' displacement as one long vector $u$
(three numbers per atom). The energy is a quadratic bowl,

$$
E(u) \approx E_0 + \tfrac12\,u^{\mathsf T} H\,u ,
\qquad
H_{I\alpha,J\beta} = \frac{\partial^2 E}{\partial R_{I\alpha}\,\partial R_{J\beta}}
$$

and the force is minus its gradient — the many-coordinate form of Hooke's law:

$$
F = -\nabla E = -H\,u
$$

($F_x = -H_{xx}\,x - H_{xy}\,y - \dots$: moving one atom pushes on the others;
that coupling IS the off-diagonal Hessian)

Split the coordinates into free $A$ and held $F$, and impose $u_F = 0$:

$$
\begin{pmatrix} F_A \\ F_F \end{pmatrix}
= -\begin{pmatrix} H_{AA} & H_{AF} \\ H_{FA} & H_{FF} \end{pmatrix}
\begin{pmatrix} u_A \\ 0 \end{pmatrix}
\quad\Longrightarrow\quad
F_A = -H_{AA}\,u_A , \qquad F_F = -H_{FA}\,u_A \neq 0
$$

The second line is the one to keep in mind: **a held atom's displacement is
zero, its interaction is not.** It feels the free atoms move; the constraint
only forbids it from answering. So $H_{AA}$ is a slice through the full energy
surface with every atom present — never the Hessian of a molecule with the held
atoms deleted [Besley2008].

Mass-weight the block and solve the eigenproblem:

$$
D_{AA} = M_A^{-1/2} H_{AA} M_A^{-1/2} ,
\qquad
D_{AA}\,e_\nu = \omega_\nu^2\,e_\nu
$$

What this contract adds to that textbook picture, and why (§ 3, § 4):

1. **Not every eigenvector of $D_{AA}$ is a vibration.** A turn of the free atoms
   about one held atom, or about the line through two, costs no energy and is a
   zero of $H_{AA}$ — it comes out of the eigenproblem looking like a mode, and
   off a stationary point it acquires a frequency (§ 4.1: 97 cm⁻¹, in the
   middle of the spectrum). The rank rule of § 3.1 finds these motions from
   the geometry, and they are projected out **before** `eigh` (R3). With three
   held atoms not on one line there are none, and nothing is removed.
2. **Stationarity is asked of the free atoms only** (R5): $\nabla_A E = 0$. The
   held atoms carry the constraint force $-H_{FA}\,u_A$; that force is expected
   and says nothing about whether $H_{AA}$ is meaningful.
3. **Masses and normalisation are one convention on both routes** (§ 3.2):
   isotope-averaged masses, $\sum m_k\lvert L_k\rvert^2 = 1$ in amu.

Both engines hand the same function the same three things — the block, the
masses, the geometry with its held set — and get the same answer back:

```mermaid
flowchart LR
  subgraph P["PySCF — analytic second derivatives, an isolated molecule"]
    direction TB
    P1["every atom in the molecule,<br/>held ones too"] --> P2["relax the free atoms, the held ones frozen<br/>(geomeTRIC), unless stated relaxed"]
    P2 --> P3["one SCF at the geometry,<br/>the force on the free atoms checked"]
    P3 --> P4["H_AA: the analytic Hessian<br/>over the free atoms"]
  end
  subgraph S["SIESTA — central differences of forces, in its box"]
    direction TB
    S1["a copy sorted held atoms first,<br/>its order recorded"] --> S2["the relax call,<br/>unless stated relaxed"]
    S2 --> S3["the force-constant call: ±δ on each<br/>free coordinate, the forces on every atom"]
    S3 --> S4["H_AA by central differences,<br/>symmetrised"]
  end
  P4 --> M["the one harmonic path: mass-weight H_AA,<br/>remove the surviving whole-body motions<br/>(the rank of § 3.1), diagonalise"]
  S4 --> M
  M --> PR["PySCF's &lt;label&gt;.spectra.json and .spectra.nc:<br/>the modes, H_AA, what was removed, the thermochemistry,<br/>the infrared and Raman strengths, the polarizability,<br/>the probe at each mode's nodes where asked"]
  M --> U["SIESTA's rows put back in the user order<br/>through the sorted copy's order record"]
  U --> SR["SIESTA's &lt;label&gt;.spectra.json and .spectra.nc:<br/>the modes, H_AA, what was removed, the thermochemistry,<br/>every atom's charges at every step, no strength —<br/>and, where Raman was asked, the optical calls' .optical.nc"]
  SR -.-> V["views, computed when the result is read:<br/>the infrared from the charges,<br/>the Raman at a laser from the optical calls"]
```

### 4b.2 A two-atom example with real numbers

The textbook case: two equal atoms on a spring, Hessian

$$
H = \begin{pmatrix} k & -k \\ -k & k \end{pmatrix}
$$

with eigenvalues $0$ and $2k$, and eigenvectors

- $(1, 1)$ — both atoms move together: a translation;
- $(1, -1)$ — against each other: the stretch.

Here is the same molecule out of a measured run (H₂ at 0.741 Å, SIESTA
GGA/DZP), with $k = 41.713\ \mathrm{eV}/\text{Å}^2$ read from its `.FC` file and
$m = 1.008\ \mathrm{amu}$:

| | what is diagonalised | motions removed | modes | $\omega$ |
|---|---|---|---|---|
| **both atoms free** | the 6×6 block; along the bond, the 2×2 above | 5 (three slides, two turns; the axial turn moves nothing) | 1 | $\sqrt{2k/m}$ = **4744 cm⁻¹** |
| **one atom held** | the 3×3 block of the free atom: `[k]` along the bond | 2 (the two turns about the held atom: the free atom moving sideways costs nothing) | $3\cdot1 - 2 = 1$ | $\sqrt{k/m}$ = **3355 cm⁻¹** |

The held case is the $(1, -1)$ stretch with one end nailed down:
the mode is now $(1)$ on the free atom alone, and the frequency is lower by
exactly $\sqrt{2}$, because the partner no longer recoils — the reduced mass is $m$
instead of `m/2`. This is the "constrained Hessian is not the full spectrum"
point made quantitative: holding an atom is a choice about the physics, and
the two numbers above are both right for the question each asks. The two
sideways motions of the free atom are the surviving whole-body motions of
§ 3.1 ($n_{\mathrm{rigid}} = 2$ for one held atom on a line of two), and
without their projection (§ 6, R3) they would be reported as two modes near
zero. A run of it through molbuilder reports exactly one mode, two motions
removed, and the free atom by its input number
([`engines/vibration.md`](?doc=engines/vibration.md) § 5.5).

### 4b.3 Three outputs, one chain — and which engine serves which link

The workflow's organising idea, which this document adopts: a vibration
study of a molecule at a metal produces three things, in order, and each one
is the input of the next.

```mermaid
flowchart LR
  A["normal modes<br/>ω_ν, e_ν<br/>where a band is"] --> B["optical activity<br/>∂μ/∂Q_ν, ∂α/∂Q_ν<br/>how strongly light drives it"]
  B --> C["electronic and transport modulation<br/>∂ε/∂Q_ν, ∂T(E)/∂Q_ν, Δρ_ν(r)<br/>what the vibration does to the electrons,<br/>and to a current"]
```

The mode a detector wants is one that sits at both ends of the chain — driven
by the field **and** felt by the electrons:

$$
\lvert\partial\mu/\partial Q_\nu\rvert\ \text{large}
\quad\text{and}\quad
\lvert\partial\varepsilon_{\mathrm{frontier}}/\partial Q_\nu\rvert\ \bigl(\text{or } \lvert\partial T/\partial Q_\nu\rvert\bigr)\ \text{large}
$$

*(For a DC readout the first derivative averages away and the second is
the one that survives —
[`vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5.7.4.)*

The two engines serve different links, and the workflow's division of
labour is set out here with a third column — what molbuilder does.

| question | PySCF | SIESTA / TranSIESTA | in molbuilder |
|---|---|---|---|
| the natural model | a molecule, or a finite metal–molecule cluster | a periodic surface or junction | the person picks the engine on the Spectrum tab; a structure that repeats along an axis switches it to SIESTA, saying why, unless the person already chose (`vibration.md` § 2.1) |
| fixed atoms | selected nuclear coordinates left out of the active set | frozen substrate layers | one fact on the structure, its two held labels — `frozen_atoms` and `frozen_for_spectrum` — read by both engines (§ 4b.4) |
| fixed atoms electronically present | yes | yes | yes on both: every atom is in `gto.M` and in the SIESTA cell |
| the Hessian | analytic, for supported methods | finite displacement of the forces | `hess_elec` + `hess_nuc` over the free atoms plus the dispersion block; `MD.TypeOfRun FC` over the free range |
| the partial Hessian | the `atmlst` framework | displace the active atoms only | both ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.4, § 5.3) |
| δ convergence | none for the Hessian | required | SIESTA: a ladder of stages, each its own `fc_displacement`, compared by `jobset summarize task` (§ 4b.6 C). PySCF: its strengths' finite differences have steps of their own (§ 4b.5) |
| active-region convergence | useful | strongly recommended | two structures, two runs; the result records the free set; no matching tool (§ 4b.9) |
| normal modes | yes | yes | one function for both, with the rank rule in front of the eigenproblem (§ 4b.1) |
| infrared and Raman | molecular response calculations | hard at a metal surface | PySCF: stored with the result, with the polarizability at the run's geometry (§ 4a); SIESTA: views computed when the result is read — the infrared of the free atoms from the run's charges, Raman from its optical calls at a laser (§ 4a.6, § 4b.7) |
| frontier-orbital modulation | natural | use projected densities of states and resonances instead | the PySCF probe, at the nodes of each mode's thermal state — three by default, five or seven on request (§ 4b.5 F–G); none on SIESTA |
| surface modes | a finite-cluster approximation | natural | — |
| transport $T(E, Q)$ | not its strength | TranSIESTA / TBtrans | a mode's frame set, and transport at every frame ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4–§ 5; [`engines/transport.md`](?doc=engines/transport.md) § 2a.9) |
| the same model as the transport | no | yes | the reason the SIESTA route exists at all |

**Why the overlap is useful rather than redundant.** For a molecular-like
mode the two engines answer different questions about the *same* vibration:
PySCF says whether it is optically active in the free molecule and how it
moves the molecular frontier orbitals; SIESTA says what adsorption did to its
frequency and pattern and how strongly it modulates the junction's
transmission. Matching the two by their displacement patterns is a
calculation of its own (§ 4b.9).

### 4b.4 Fixed atoms — one idea, two implementations

The workflow's central principle, which both routes here obey: **a fixed atom
is not an atom removed from the electronic calculation.** It stays in the
Hamiltonian, the density, the bonding, the screening and the energy surface;
the only thing imposed is that its nucleus does not move.

| | | |
|---|---|---|
| the electronic problem | $E(R_A, R_F)$ | every atom present, always |
| the constraint | $\Delta R_F = 0$ | nuclear degrees of freedom only |
| the constrained minimum | $\nabla_A E = 0$ | $\nabla_F E \neq 0$ is allowed and expected (R5) |
| the vibrational problem | $M_A^{-1/2} H_{AA} M_A^{-1/2}\, e = \omega^2 e$ | § 4b.1 |
| the count | $3\,N_A - n_{\mathrm{rigid}}(F)$ | § 6's R2; the workflow's bound is $3\,N_A$ |

Three consequences, which this tool keeps:

1. **$H_{AA}$ keeps every active–active cross term.** Moving one free atom
   pushes on every other free atom, and those off-diagonal entries are what
   make the modes collective. "Deleting the frozen rows" deletes *degrees of
   freedom*, never couplings among the ones that remain.
2. **A held atom feels the motion it is not allowed to answer.** When a free
   sulfur moves, the force on a held gold neighbour changes:
   $F_F = -H_{FA}\,u_A \neq 0$. That entry exists in the full Hessian; it is simply
   not part of the eigenproblem. Which is also why a constrained minimum
   leaves residual forces on the held atoms, and why the stationarity check
   reads the free atoms only (R5).
3. **The count is a rank, not a table.** The workflow's "63 active
   coordinates, at most 63 eigenvectors" is the bound; how many of the 63
   are vibrations depends on *where* the held atoms are (§ 3.1), and the
   tool computes that from the geometry and removes the rest before
   diagonalising (R3). For a slab, or three anchors not on one line, nothing
   survives and the two statements agree exactly.

How each engine implements the idea, in this tool:

| step | PySCF route | SIESTA route |
|---|---|---|
| where the held set comes from | the two held labels in the structure's own sidecar, `frozen_atoms` and `frozen_for_spectrum`, set in the viewer — never a form field (`vibration.md` § 2.3) | the same fact, the same file |
| the constrained relaxation | Phase 0: geomeTRIC with a `$freeze` file naming the held atoms; the largest force **over the free atoms** judged (R5); `already_relaxed` skips the optimiser and still checks | unticked: the run's `relax` phase, holding the same set, then its `fc` phase at the geometry it left (`vibration.md` § 5.2a, § 5.11); ticked: the force constants at the geometry as given, the first step's forces read back and judged |
| the partial Hessian | `hess_elec(atmlst = A) + hess_nuc(atmlst = A) + D3[A, A]` on a plain mean field: the block computed, never sliced from a full one (`vibration.md` § 4.4) | a copy sorted held atoms first, so the free atoms are one contiguous `FC.First..FC.Last` range; six whole-system SCFs per free atom; the order undone at read-back (`vibration.md` § 5.2–5.5) |
| the cross terms | every free–free pair, in the block | every free–free pair: a displaced coordinate's column holds the force on *every* atom, and the free rows are kept |
| what a held atom still does | enters every SCF, every derivative integral and the dispersion sum; feels $-H_{FA}\,u_A$ and cannot answer | enters every SCF; its force rows are written to the `.FC` file and never read |
| what this tool adds on both | the rank rule (§ 3.1) removes the whole-body motions the held geometry leaves free, before the eigenproblem (R3), and the result says how many and which (R7) | |

### 4b.5 The PySCF workflow, step by step

The workflow's steps A–G for an isolated molecule or a finite cluster, each
followed by what the tool does — the deck [`engines/vibration.md`](?doc=engines/vibration.md)
§ 4 generates — and where it differs.

```mermaid
flowchart LR
  A["A · relax the free atoms,<br/>the held ones frozen (geomeTRIC)"] --> B["B · the analytic H_AA<br/>over the free atoms"]
  B --> C["C · mass-weight, remove the<br/>surviving motions, diagonalise"]
  C --> D["D/E · ∂μ/∂Q and ∂α/∂Q: central differences<br/>over the free atoms, projected on every mode<br/>(the infrared analytic when it alone is asked<br/>and nothing is held)"]
  C --> F["F · displace along a mode to the<br/>3, 5 or 7 nodes of its thermal state:<br/>R₀ + Q_j L"]
  F --> G["G · an SCF at each node: the orbital<br/>window's energies, their average<br/>over the state, its shift"]
  D --> R["&lt;label&gt;.spectra.json and .spectra.nc:<br/>the strengths, the polarizability at R₀,<br/>the probe's record"]
  G --> R
```

**A — the equilibrium structure.** *Workflow:* a DFT optimisation with the
chosen functional, basis and ECP; the free coordinates stationary,
$\lvert F_i\rvert \approx 0$; the held atoms electronically present and left
out of the active set. *Tool:* Phase 0, geomeTRIC under the `geom_*`
criteria, the held atoms in a `$freeze` file; the force the deck records
afterwards is geomeTRIC's final one over the free atoms. Under
`already_relaxed` the optimiser is skipped and the deck checks the gradient
instead: it warns when the largest force component over the free atoms is
above `geom_gmax` (`vibration.md` § 4.3). The statement is answered with a
number rather than believed, by the same rule the SIESTA finish applies to
`relax_force_tol`. geomeTRIC's own `gmax` is a per-atom length, and an
atom's force can be up to $\sqrt3$ times its largest component, so the
deck's component test is the looser reading of the same number. That is
chosen knowingly: the component is what SIESTA's own convergence test reads,
so one rule serves both routes.

**B — the Hessian, analytically.** *Workflow:* the orbital response
$\partial C/\partial R_i$ from coupled-perturbed equations gives $\partial^2 E/\partial R_i\,\partial R_j$ for the
active set with no finite step, so there is no $\delta$ to converge; PySCF's
`atmlst` framework restricts the evaluation to the selected atoms rather than
computing everything and deleting. *Tool:* exactly that, as § 4b.4 says, with
two corrections found by measurement — the density-fitted Hessian class
refuses an atom list, so the reduced route rebuilds a plain mean field, and
`kernel(atmlst=)` adds a full-size dispersion term, so the three pieces are
summed by hand — and the block agrees with compute-everything-and-slice to
$1\cdot10^{-8}\ \mathrm{Hartree/Bohr^2}$ (Hartree–Fock) and $7.5\cdot10^{-6}$ (DFT, grid 4). **One
precision on "no $\delta$ to converge":** it is true of the Hessian. The tool's
Raman activities and its infrared with atoms held are finite differences
with steps of their own (D, E below), and those steps are as much a
convergence question on PySCF as `FC.Displacement` is on SIESTA; its
electronic-structure probe computes at the nodes of a stated state, whose
count is the question there (F).

**C — mass-weight and diagonalise.** *Workflow:*
$D = M^{-1/2} H_{AA} M^{-1/2}$, $D\,e_\nu = \omega_\nu^2\,e_\nu$. *Tool:* one function for
both engines (`spectra/normal_modes.py::vibrational_modes`): the free block,
$H_{ij}/\sqrt{m_i m_j}$ with isotope-averaged masses in amu, the surviving
whole-body motions projected out in the mass-weighted metric (R3), then
`eigh`; the modes come out with $\sum m_k\lvert L_k\rvert^2 = 1$ (§ 3.2), the convention the
intensity constant is derived for.

**D — infrared.** *Workflow:* $\partial\mu/\partial Q_\nu$, and $I \propto \lvert\partial\mu/\partial Q_\nu\rvert^2$ — the
Hessian says where the resonance is, the dipole derivative how strongly the
field drives it. *Tool:* the strength of § 4a.1, a constant times $\lvert d\mu/dQ\rvert^2$. The
derivative comes from PySCF's analytic infrared module only when infrared is
the sole strength asked for and nothing is held, because that module takes
no atom list; otherwise from central differences of the dipole over the free
atoms' Cartesian coordinates, projected onto every mode at once (`vibration.md`
§ 4.6). Which route ran is in the file (`ir_route`).

**E — Raman.** *Workflow:* $\partial\alpha/\partial Q_\nu$, a separate response property from
the Hessian. *Tool:* the coupled-perturbed polarizability at $\pm 0.005\ \text{Å}$
along each free Cartesian coordinate (`raman_fd_step_ang`, recorded),
projected onto the modes and combined by Placzek's $45\,a'^2 + 7\,\gamma'^2$
(§ 4a.1) into Å⁴/amu; one more polarizability at the run's own geometry is
stated beside them (`equilibrium.polarizability_ang3`). The step is fixed and
not convergence-tested by molbuilder — the δ question of § 4b.6 C, on this
engine; the activities' scale is held to an outside check (§ 4a.7).

**F — structures displaced along a mode.** *Workflow:*
$R(Q_\nu) = R_0 + Q_\nu\,e_\nu$ "with the appropriate mass-weighting conversion", at
several points such as $-Q,\ -Q/2,\ 0,\ +Q/2,\ +Q$, the held coordinates unchanged
($R_F(Q) = R_F(0)$). *Tool:* the nodes of the mode's thermal state at the
probe's temperature — three by default, five or seven on request (where
each lies, and its weight, below) — each geometry $R_0 + Q_j\,L$ with the pattern in the
normalisation of § 3.2 ($\sum_k m_k\lvert\mathbf L_k\rvert^2 = 1$), $Q$ in
amu½·Å. So each mode is pushed by its own spread, the physical
amplitude of the state, and the points are the ones an average over that
state needs. The held atoms do not move: their rows of the pattern are zero,
which is the workflow's $R_F(Q) = R_F(0)$. The science of each piece has
its home in [`vibrational-averaging.md`](?doc=science/vibrational-averaging.md):
the zero-point amplitude $Q_{\mathrm{zp}} = \sqrt{\hbar/2\omega}$ and the
thermal spread $\sigma(T)$ (§ 2, § 2b.1), the nodes and their weights
(§ 5.1), and the probe's numbers — the slope, the coupling per zero-point
amplitude $g_\nu$, the Huang–Rhys factor (§ 5.6); the probe's record and
views are [`engines/vibration.md`](?doc=engines/vibration.md) § 6.11, part 4
(*The probe*).

*(The check on H₂ — its zero-point amplitude and the bond's r.m.s., the
textbook zero-point amplitude — is
[`vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.2's.)*

**G — the electronic modulation.** *Workflow:* an SCF at every displaced
geometry, $E_{\mathrm{HOMO}}(Q_\nu)$, $E_{\mathrm{LUMO}}(Q_\nu)$, and the slopes
$\partial E_{\mathrm{HOMO}}/\partial Q_\nu$, $\partial E_{\mathrm{LUMO}}/\partial Q_\nu$, plotted; the interesting mode is the one
with both a large dipole derivative and a large frontier slope. *Tool:* the
orbital window `[HOMO − es_n_homo_below, LUMO + es_n_lumo_above]` and the SCF
energy at each node; the viewer draws the level stacks at the nodes along $Q$,
joined orbital by orbital, the levels' average over the state and its shift,
the slope, $g_\nu$, the Huang–Rhys factor and the mode's harmonicity — the
energy the nodes cost against the harmonic $\tfrac12\omega^2\langle Q^2\rangle$,
1 for a harmonic mode. Three nodes give the slope, the curvature and the
average at once
([`vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5.2,
§ 5.6); five or seven show whether the response is linear over the state.
And a caution the workflow makes for SIESTA that applies to any *cluster*
on PySCF: once metal atoms are in the molecule, the cluster's HOMO and LUMO
are metal states, and the window the probe records is theirs; a
molecule-projected quantity would be the PySCF analogue of the projected
density of states, and molbuilder does not compute one (§ 4b.9).

### 4b.6 The SIESTA workflow, step by step

The workflow's steps for the real surface or junction —
`Au(111)–molecule`, eventually `Au–molecule–Au` — followed by what the tool
does ([`engines/vibration.md`](?doc=engines/vibration.md) § 5).

```mermaid
flowchart LR
  A["A · relax with ΔR_F = 0:<br/>the run's relax call,<br/>unless stated relaxed"] --> B["B · the force-constant call:<br/>±δ on each free coordinate"]
  B --> C["C · converge δ: ΔF ≫ σ_F,<br/>H(δ) ≈ H(δ/2), H_ij ≈ H_ji,<br/>ω(δ) ≈ ω(δ/2)"]
  C --> D["D/E · H_AA, mass-weight, remove<br/>the surviving motions, diagonalise"]
  D --> R["&lt;label&gt;.spectra.json and .spectra.nc:<br/>the modes, H_AA, every atom's<br/>charges at every step, no strength"]
  D --> O["the optical calls at R₀ ± δQ L,<br/>for the modes Raman is asked for:<br/>&lt;label&gt;.optical.nc"]
  R -.-> V["views when read: the infrared<br/>from the charges, the Raman<br/>at a laser from the optical calls"]
  O -.-> V
  D --> F["F · enlarge the active region<br/>A: molecule, B: +1 layer, C: +2"]
  D --> G["G · displace along a mode: a frame set,<br/>T(E,Q) and the device's PDOS<br/>at each frame by transport"]
```

**A — construct and relax.** *Workflow:* partition the atoms into frozen
substrate, active substrate and molecule; every atom in the same periodic DFT
calculation; relax with $\Delta R_F = 0$, the deep layers at bulk positions; after
it, $F_A \approx 0$ while $F_F$ need not vanish. *Tool:* the relaxation is the
person's explicit choice (`vibration.md` § 2.2): with the box unticked the
run's `relax` phase comes first — an ordinary SIESTA relaxation holding the
set, then the force constants at the geometry it left, in the cell it ran
in, one run (`vibration.md` § 5.11) — and with it ticked the force constants
alone measure at the geometry as given. **What the tool measures:** the finish
reads the forces SIESTA evaluated at its first, unmoved step into the result and
judges the largest component on the free atoms against the description's
own `relax_force_tol` — 0.01 eV/Å at the kind's recommendation — (R5 on both
routes; `vibration.md` § 5.5); a structure exported from a finished
relaxation carries that run's record, and the gate reads it against the
calculation about to run (`vibration.md` § 2.2, the record table). What
it is worth, on the H₂ fixture at the experimental 0.741 Å: unrelaxed, its
frequency comes out about a tenth too high; relaxed to 0.02 eV/Å or to
0.001 eV/Å, the two differ by two wavenumbers (the measurements:
[`engines/vibration.md`](?doc=engines/vibration.md) § 9).

**B — the force constants.** *Workflow:*
$H_{ij} \approx -\bigl(F_i(R_j + \delta) - F_i(R_j - \delta)\bigr) / 2\delta$; one $\pm\delta$ pair per active
coordinate gives a whole Hessian column; only the active coordinates are
displaced, so 300 atoms with 30 active cost 90 displaced coordinates rather
than 900, while every SCF stays a 300-atom SCF. *Tool:* exactly that —
`MD.TypeOfRun FC`, `FC.First..FC.Last` over the free range of the sorted
copy, `FC.Displacement` (its default and range: [`engines/vibration.md`](?doc=engines/vibration.md) § 3.1), the `.FC`
file in eV/Å² read by the job's finish, the two sides of each nudge averaged
(a central difference) and the free block symmetrised
(`parse/engines/siesta_fc.py::hessian_from_fc`).

**C — converge δ.** *Workflow:* test `0.005, 0.01, 0.02 Å`; require the
force change to stand well above the numerical force noise, $\lvert\Delta F\rvert \gg \sigma_F$;
look for a plateau, $H(\delta) \approx H(\delta/2)$; check the symmetry $H_{ij} \approx H_{ji}$ as an
internal diagnostic; and, the strongest test, $\omega_\nu(\delta) \approx \omega_\nu(\delta/2)$ for the
modes that matter. Too small drowns in noise, too large picks up
anharmonicity. *Tool:* `fc_displacement` carries the range, and the help
text ties the noise floor to `DM.Tolerance`. It is a stage item, so a
ladder of two stages at $\delta$ and $\delta/2$ can be described: the later
stage takes the first stage's relaxation over, so both measure at one
geometry (two stages at different geometries the summary refuses), and each
stage's job derives its own modes. `jobset summarize task` then compares
them into `<label>.fc-sweep.json` — each mode's frequency per stage,
matched by shape, and the force constants themselves from the raw `.FC`
(`vibration.md` § 5.9). The symmetry diagnostic is recorded —
`engine_metadata.fc_asymmetry_max_ev_ang2`, $\max\lvert H_{ij} - H_{ji}\rvert$ over the free
block before the finish symmetrises it — and on a block whose off-diagonals
vanish by symmetry it says nothing (10⁻¹² eV/Å² on H₂ along its axis); an atom
at a low-symmetry site shows it from one free atom on. The ladder itself was measured on
the tightly relaxed H₂ (three stages of one description, $\delta$ = 0.02, 0.04 and
0.08 Bohr):

| $\delta$ (Å) | $\omega$ (cm⁻¹) | $\max\,\mathrm{abs}(k^+ - k^-)$, the two one-sided constants (eV/Å²) |
|---|---|---|
| 0.0106 | 3012.1 | 2.4 |
| 0.0212 (the default) | 3022.3 | 4.7 |
| 0.0423 | 3044.7 | 9.0 |

The one-sided constants drift apart linearly in $\delta$ — the bond's cubic term,
which the central difference cancels (every odd order; its leading error is
$O(\delta^2)$). The frequency drift is **not** that $O(\delta^2)$ signature: 10 cm⁻¹ per
doubling then 22, an exponent near one, where a Morse estimate of the bond's
quartic term gives a few wavenumbers with the wrong power of $\delta$. Most of the
drift is numerical, and the real-space grid (0.09 Å spacing against 0.01–0.04 Å
nudges) is the usual suspect, not isolated here — which is the sharper lesson:
a δ-only ladder cannot separate the harmonic region's edge from the grid, so
the plateau $\omega(\delta) \approx \omega(\delta/2)$ is not reached at the default and the ladder alone
cannot say why. A ladder that changes the mesh beside $\delta$ can: the
sweep's summary compares whatever the stages vary (`vibration.md` § 5.9).

**D — the active Hessian.** *Workflow:* $H_{AA}$ with all its cross terms;
the frozen atoms still shape it through the potential. *Tool:* § 4b.4 — the
held rows of the table stay zero and are never read; the free block is what
the one path slices.

**E — the normal modes.** *Workflow:* mass-weight and diagonalise;
$e_\nu = (\Delta R_{\text{molecule}}, \Delta R_{\text{active-Au}})$, the frozen displacement zero by
definition; modes such as the Au–S stretch and mixed molecule–surface modes
that an isolated-molecule calculation cannot produce. *Tool:* the same
function as PySCF's (§ 4b.5 C), the rank rule in front of it, and every row
put back in the input's numbering through the order record its deck states.

**F — enlarge the active region systematically.** *Workflow:* Model A
(molecule active), B (plus the first gold layer), C (plus two); compare
$\omega_\nu$ and $e_\nu$; when $\omega_\nu^B \approx \omega_\nu^C$ the vibration is converged with
respect to the mechanically active depth — a stronger justification than
declaring three layers fixed, and most important for the interface modes.
*Tool:* each model is a structure with a different held set — set in the
viewer, sent through the same road — and each result records the free set,
`hessian_scope` and the removed motions, so two runs are comparable by their
files. Matching a mode across runs by the overlap of its displacement
pattern in the shared subspace is not computed by molbuilder (§ 4b.9).

**G — the electronic response to a mode.** *Workflow:*
$R_A(Q_\nu) = R_A^0 + Q_\nu\,e_\nu$ with $R_F$ held, at $-2Q_0 \ldots +2Q_0$; then, because
a metal-connected molecule has no clean HOMO and LUMO, the projected density
of states $\mathrm{PDOS}(E, Q)$, the molecular resonance energies $\varepsilon_r(Q)$ and widths
$\Gamma(Q)$, the charge redistribution $\Delta\rho(r, Q)$, and with TranSIESTA the
transmission $T(E, Q)$; then $\partial\varepsilon_r/\partial Q$ and $\partial T(E)/\partial Q$, which is the detector
question directly. *Tool:* $T(E, Q)$ and the device's PDOS — a transport
calculation over the frame set computes both at each frame;
$\varepsilon_r(Q)$, $\Gamma(Q)$ and $\Delta\rho(r, Q)$ are not computed.
The displaced frames are written by the motion toolkit
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)) as one
multi-frame pair, frame 0 the relaxed structure. Each frame states what it
is, raw values beside derived ones: the one mode the set samples, the
frame's plain displacement and its mass-weighted position along the mode,
and its weight, the set's summing to 1 (the rows:
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5.1;
the container: `model/structure.md` § 2.2f). The displacement has one rule,
$R_0 + Q\,L$ (`vibration.displaced`), which the frame sets and the PySCF
probe share — the animation's drawn frames stay its own. The amplitude has
one right answer rather than being a knob: the nodes of the thermal
distribution, paired with the pattern in the normalisation of § 3.2
([`vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5.1,
§ 5.7.5; [`engines/vibration.md`](?doc=engines/vibration.md) § 6.11, part 4
(*The probe*)).
Each of PDOS, $\Delta\rho$ and $T(E, Q)$ would be a run of its own kind on
the frame set; transport, with the device's PDOS, is the one molbuilder has.

**H — spectroscopy on this route.** § 4b.7.

### 4b.7 Optical response at a metal — two different problems, and what is signal

The workflow separates two things that are easy to run together, and the
tool's position on SIESTA (§ 4a.6) rests on both.

**1. The definition problem, from periodicity.** For a finite system the
dipole

$$
\mu = \sum_A Z_A R_A - \int r\,n(r)\,dr
$$

is well defined: choose an origin, integrate over the whole object. For an
infinite periodic metal the integral over the crystal is not an ordinary
dipole, and moving the chosen unit cell changes the apparent value without
changing the crystal. The quantity that *is* defined for a periodic system is
the polarisation as a Berry phase, and its derivative with respect to an
ion's displacement — the Born effective charge — which is the infrared route
§ 4a.6 records for SIESTA and this tool does not build.

**2. The numerical problem, large minus large.** Write the density at
displacement $Q$ as a huge, uninteresting background plus a small response:

$$
\rho(r, Q) = \rho_0(r) + \Delta\rho_{\mathrm{vib}}(r, Q) ,
\qquad
\frac{\partial\rho}{\partial Q} \approx \frac{\rho(+\delta Q) - \rho(-\delta Q)}{2\,\delta Q}
$$

The metal's density is enormous and the change a 0.01 Å displacement makes
is tiny, so the derivative is a difference of two large calculated numbers
and is noisy when the SCF error is comparable to the change. This is the same
structure as the force-constant difference $\bigl(F(+\delta) - F(-\delta)\bigr) / 2\delta$ of
§ 4b.6 B, and the cure is the same: a step above the noise floor and
tolerances tightened until the difference is stable.

**3. The metal's response is signal, not background.** This corrects an
intuition worth writing down: one cannot
discard the metal electrons because they overwhelm the molecular signal. When
a sulfur moves against gold, `Au–S → Au⋯S`, the conduction electrons
rearrange, and that rearrangement *is* part of the vibration-induced dipole:

$$
\Delta\rho_{\mathrm{vib}} = \Delta\rho_{\mathrm{molecule}} + \Delta\rho_{\mathrm{interface}} + \Delta\rho_{\text{metal screening}}
$$

and the last two are the interfacial charge-transfer and screening physics
the study is about.

**4. The intermediate quantity.** Before any oscillator strength, the
vibration-induced density difference for a selected mode,

$$
\Delta\rho_\nu(r) = \rho(r, +Q_\nu) - \rho(r, -Q_\nu)
$$

says whether the mode mainly polarises the molecule, transfers charge across
the Au–S bond, or drives a broad screening response in the metal — and it is
two SCFs on the displaced pair of § 4b.6 G, SIESTA writing the density grid at
each. molbuilder does not compute it (§ 4b.9).

**5. What the tool offers on SIESTA, and what it does not** (§ 4a.6):
problems 1 and 2 above are why the infrared is the dipole of the free
atoms by their charges, not of the cell. The rearrangement of point 3 enters
it twice: in the free atoms' own charges, partitioned from the whole density
at every step, and in the charge the mode moves into or out of them,
reported beside the strength; the held atoms are not in the dipole — the
free atoms are the system the vibration was described for
([`vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 0, § 2.5). Two
more problems: the
local optical field at the molecule is not the incident field — the infrared
is for light in vacuum, the field at the molecule taken as the incident one,
an assumption the method states — and Raman brings in the metal's
frequency-dependent dielectric response: SIESTA's optical calls compute it
([`vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.1, § 3.4), and how the metal's part behaves is measured with them.

**6. What this means for a held atom on PySCF.**
With atoms held, the infrared derivative is $\sum_k (\partial\mu/\partial R_k)\cdot L_k$ over the
free atoms, and $\partial\mu/\partial R_k$ for a free atom carries the *whole* system's
electronic response to that atom moving — the held atoms' electrons
included, since they are in every SCF. What is absent is only the held
nuclei's own motion, which the model sets to zero on purpose. So the band
strength does not lose "the charge flow through the anchor"; what it loses is
what the model is: a finite cluster screens differently from the metal, and
the field at the molecule is not the incident one (problems 1, 3 and 5).

### 4b.8 The standard workflow, point by point — the same, differs, not computed

The cross-check, row by row (the implementation sections cited are
[`engines/vibration.md`](?doc=engines/vibration.md)'s).

| the standard workflow | this contract and molbuilder |
|---|---|
| keep every metal atom in the quantum calculation; take the Hessian only with respect to the coordinates allowed to move ($H_{AA}$); "deleting the frozen rows" means deleting *degrees of freedom*, not atoms | **the same**, on both engines (`vibration.md` § 4.4, § 5.5); on PySCF the response equations are never solved for the held rows, while the nuclear and dispersion terms are computed in full and sliced (`vibration.md` § 4.4) |
| `hess.kernel(atmlst = active_atoms)` | **differs, by measurement**: `kernel(atmlst=)` adds a full-size dispersion term and the density-fitted Hessian class refuses the list, so the deck sums `hess_elec + hess_nuc + D3[A,A]` on a plain mean field (`vibration.md` § 4.4) |
| mass-weight $H_{AA}$ and diagonalise; the eigenvectors are the modes; at most $3\,N_A$ of them | **goes further**: the surviving whole-body motions are removed first (R3, § 3.1), so the count is $3\,N_A - n_{\mathrm{rigid}}(F)$. With a slab held the two agree; with one or two held atoms they do not — water with its oxygen held gives six numbers, three of them turns (§ 7's table) |
| the condition is $\nabla_A E = 0$; the frozen atoms may carry force | **the same** (R5) |
| the constrained Hessian makes the substrate infinitely rigid; converge the answer by enlarging the active region (Models A, B, C) and watching the molecular and interface modes | **the same judgement, and it is the person's**: the result records the free set and `hessian_scope`, so two runs that differ only in the held set are comparable by their own files; the matching of a mode across two runs is **not computed** (§ 4b.9) |
| frozen is not cheap electronically — "a 200-Au cluster remains a 200-Au electronic-structure problem" | **the same, sharpened from the code** (`vibration.md` § 4.4, § 5.7): on PySCF the exchange-correlation derivative matrices do not shrink with the free atoms, and at hundreds of atoms they are the bottleneck; on SIESTA fewer force evaluations, each still whole-system |
| PySCF is a finite-system code; a metal surface is a periodic solid | **the same, and it is why there are two routes**: the isolated molecule goes to PySCF, the slab or junction to SIESTA, and both hand the same block to the same harmonic path |
| a fixed atom's displacement is zero, its interaction is not: $F_F = -H_{FA}\,u_A \neq 0$ | **the same**, and it is the sentence a reader of a held-atom result should carry: the held atoms shape every number in $H_{AA}$ |
| three outputs in a chain — modes, optical activity, electronic and transport modulation | **the same organisation** (§ 4b.3): the first two links on both engines; the third in part — the PySCF probe, and transport along a mode's frames |
| on PySCF there is no finite step to converge | **for the Hessian, the same**; the Raman activities, and the infrared with atoms held, are finite differences with steps of their own, not tested for convergence by the tool (§ 4b.5 B, E) |
| infrared and Raman for the constrained system depend on the property implementation; for a finite cluster, displace along $\pm Q_\nu$ and differentiate | **the same derivative, organised per coordinate** (§ 4a; `vibration.md` § 4.6): with atoms held, central differences of the dipole and of the polarizability over the free atoms' Cartesian coordinates, projected onto every mode at once |
| $R(Q_\nu) = R_0 + Q_\nu\,e_\nu$ with the mass-weighting conversion, at five points, the held coordinates unchanged | **the same, at the state's nodes**: $R_0 + Q_j L$ at the Gauss–Hermite nodes of the mode's thermal state, three, five or seven; the held atoms unchanged (§ 4b.5 F) |
| a metal-connected molecule has no clean HOMO and LUMO; use the projected density of states and resonances | **the same**; the probe is PySCF's and records the cluster's own window — no molecule-projected quantity is computed, and none of this exists on SIESTA (§ 4b.6 G, § 4b.9) |
| on SIESTA, relax with $\Delta R_F = 0$ first; $F_A \approx 0$, $F_F$ need not vanish | **the same, as the `relax` phase of one run** when the box is unticked (§ 4b.6 A), and the tool **verifies** it: the reference-step forces are read back and judged, and the assertion `already_relaxed` is asked on this engine too (§ 4b.6 A) |
| one $\pm\delta$ pair per column; only the active coordinates displaced; 90 columns rather than 900 for 30 of 300 atoms | **the same** (`FC.First..FC.Last` on the sorted copy): six whole-system SCFs per free atom, stated by the pre-run check (`vibration.md` § 5.8) |
| converge $\delta$: $\Delta F \gg \sigma_F$, $H(\delta) \approx H(\delta/2)$, $H_{ij} \approx H_{ji}$, $\omega(\delta) \approx \omega(\delta/2)$ | **the same, but for $\Delta F \gg \sigma_F$**, which is not estimated: a ladder of stages at one geometry, compared by `summarize task` — $\omega$ per mode and $H(\delta)$ — and the asymmetry recorded per stage (§ 4b.6 C; `engines/vibration.md` § 5.9) |
| mode-displaced structures on SIESTA for $\mathrm{PDOS}(E, Q)$, $\varepsilon_r(Q)$, $\Gamma(Q)$, $\Delta\rho(r, Q)$, $T(E, Q)$ | **for transport, on both engines**: a mode's frames, or snapshots of many modes, written by the motion toolkit ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)); a transport calculation over them computes $T(E, Q)$ and the device's PDOS at each frame. $\varepsilon_r(Q)$, $\Gamma(Q)$ and $\Delta\rho(r, Q)$ are not computed (§ 4b.6 G, § 4b.9) |
| the molecular dipole is undefined for the periodic metal; the metal electrons are signal; $\Delta\rho_\nu(r)$ as the intermediate quantity | **the same reasoning** (§ 4b.7); the infrared from the free atoms' charges, not the Born-charge route; the density-difference maps not computed (§ 4b.9) |
| match PySCF and SIESTA modes by their displacement patterns, then read how adsorption moved them | **not computed**; it is the same overlap calculation as the Model A/B/C comparison (§ 4b.9) |

What the workflow does not need and this contract had to add: the count of
motions that survive a hold, computed rather than tabulated (§ 3.1, because
the Spectrum tab lets anyone hold one atom of a molecule, the case the surface
literature never meets); the reorder machinery SIESTA's contiguous range
forces, and the record that undoes it (`vibration.md` § 5.2); and the
result's honesty about absent numbers (`web/spectra.md` § 9b.3), so a SIESTA
file cannot be read as a PySCF file with zero intensities.

### 4b.9 What this comparison leaves outside molbuilder

What the workflow asks for and molbuilder does not compute, each a limit a
reader of a result should know:

| what is not computed | what it would answer | where it comes in |
|---|---|---|
| **a warning on the force constants' asymmetry** — `engine_metadata.fc_asymmetry_max_ev_ang2` is recorded, never judged | whether a block's two halves disagree beyond noise; on an axial block the off-diagonals vanish by symmetry, so the number then says nothing | § 4b.6 C |
| **matching a mode across different free sets**: the mass-weighted overlap of the patterns in the shared free subspace, between Model A/B/C runs — an enlarged active region — or a free molecule's modes onto a junction's. Across two runs of the same free atoms — another method, another engine, another step — it is built: `Vibration.aligned_to` (`engines/vibration.md` § 6.11, part 6) | the active-region convergence test | § 4b.6 F, § 4b.3 |
| **the density-difference map** $\Delta\rho_\nu(r)$: SIESTA's density grid at $\pm Q_\nu$, differenced | whether a mode polarises the molecule, moves charge across the Au–S bond, or drives the metal's screening — the workflow's intermediate quantity, two SCFs per mode on the displaced pair | § 4b.7 |
| **a molecule-projected frontier quantity** for a cluster on PySCF | the probe's levels are the cluster's window, metal states among them (the nodes, three, five or seven, and $g_\nu$ are computed, § 4b.5 F–G) | § 4b.5 G |
| **the Born-charge infrared** on SIESTA, from the Berry-phase polarisation | the infrared of an insulating crystal; SIESTA computes it for an insulator only, and a junction is metallic | § 4a.6 |

How the electrons' response ranks the modes for a transport calculation — the
science that ties these together — is
[`vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5.7.

---

## 5. Why the spurious mode cannot be recognised from the answer

It is natural to ask whether the calculation's own output gives the mode away —
it would avoid building the six vectors at all. Three candidate tests, and what
each actually does:

**"It has a frequency near zero."** Fails, in both directions. Measured at
96.78 cm⁻¹ above; meanwhile genuine soft modes — torsions, floppy rings — live
at a few cm⁻¹ and would be thrown away.

**"It will stand out by symmetry, or by being orthogonal to the rest."** Carries
no information. The Hessian is symmetric by construction, so *every* mode is
orthogonal to every other; that is as true of a C–H stretch as of the rotation.
Point-group labels would not separate them either — a rotation and a real
vibration can share an irreducible representation — and they are not in the
results: the displaced points leave the point group, and no irrep label is
written.

**"It changes no bond length."** This one is real, and it is worth seeing why it
does not help. The set of displacements that leave every interatomic distance
unchanged to first order **is** the set of whole-body motions — that is what
rigidity means. So this is the same test as § 3.1, expressed as $N^2$ pair
constraints instead of six vectors. Measured, as the largest first-order change
in any interatomic distance per unit displacement:

| | spurious mode | nearest real mode | largest over all 36 |
|---|---|---|---|
| at the minimum | 3.4 × 10⁻⁶ | 6.2 × 10⁻⁵ | 2.98 |
| off the minimum | 2.9 × 10⁻¹ | **3.6 × 10⁻¹** | 2.87 |

At the minimum there is a factor-of-18 gap and a threshold would work. Off the
minimum the gap is **1.2×** — unusable. It degrades in the same circumstance the
frequency test does, and for the same reason: both ask the *answer* to be clean,
and the answer is only clean when the geometry is.

**So: remove the motion before diagonalising, do not detect it afterwards.**
Three reasons, each independent:

1. **It works off a stationary point.** Projection does not care what the
   gradient is.
2. **Deleting a mode afterwards leaves the contamination behind.** Off the
   minimum the turning motion is 96.5 % in one mode and **3.5 % spread across
   four others**. Removing the offender leaves that 3.5 % in the modes you keep.
   Projecting first gives 35 clean vibrations.
3. **It is what the free calculation does.** With nothing held the same
   function removes the six (or five) motions before diagonalising — there is
   no second path (R3). Freezing an atom does not change the *kind* of
   calculation being done.

**Is it legitimate to project off a stationary point, where the direction is not
an exact zero?** Yes, and for a stated reason: the whole-body motions are known
not to be vibrations from the exact symmetry of the energy. Any curvature along
them is an artefact of the geometry or of arithmetic, never physics. PySCF makes
the same judgement for translations and rotations on every free run.

---

## 6. The rules

These are the testable statements. Code that disagrees with one of them is
wrong; prose that restates one of them must cite this section rather than
re-derive it.

**R1 — One derivation.** $n_{\mathrm{rigid}}(F)$ is computed in exactly one place, by the
rank of § 3.1. No call site re-derives it, tabulates it, or branches on
`len(F)`.

**R2 — One formula for the mode count.** $n_{\mathrm{vib}} = 3\,N_{\mathrm{free}} - n_{\mathrm{rigid}}(F)$, for
every system. The free-molecule $3N - 6$ / $3N - 5$ is this formula with $F$
empty, not a separate case.

**R3 — Project, then diagonalise, at the Γ point.** Both paths remove the
surviving whole-body motions from the Hessian *before* diagonalising. The
frozen path and the free path differ in which motions survive, never in whether
the removal happens. **At $q = \Gamma$ only**: $n_{\mathrm{rigid}}$ is a
property of one geometry, and a phonon dispersion $D(q \neq 0)$ carries real
curvature along its acoustic branches that this rule must not remove — the
SIESTA path is Γ-only by design, and a dispersion is a different feature.

**R4 — What is reported is what is left.** Every mode in the results is a
vibration. A spectrum, a mode animation and a thermochemistry sum all read the
same list, and none of them needs a filter to protect itself from a non-mode.

**R5 — Stationarity is judged in the subspace that is diagonalised.** The check
that the input geometry is a stationary point looks at the forces on the **free**
atoms. Held atoms carry constraint forces by definition, and those forces say
nothing about whether the partial Hessian is meaningful.

**R6 — A prediction that cannot match the run is not written.** Prose stating a
mode count either cites the run's own list or uses R2, which agrees with it by
construction. Two derivations of one number is the defect, not the remedy.

**R7 — The user is told what survived, and what it is.** When $n_{\mathrm{rigid}}(F) > 0$
the surface says how many spurious motions there are and what they are (a
rotation about which line), before the run is paid for — not a guess at the
number, and not silence.

**R8 — A cost claim is read from the code, and what the code cannot skip is
stated beside it.** No surface tells a person that holding atoms saves compute
unless the code it describes skips that compute.
[`engines/vibration.md`](?doc=engines/vibration.md) § 4.4 and § 5.7 say, from
the code text, which pieces of each route run over the free atoms and which
run over every atom — and the piece that does not shrink (PySCF's
exchange-correlation derivative matrices) is stated as plainly as the pieces
that do. The partial Hessian is built over the free atoms only, as Q-Chem's is
[QChemPHVA]. A timing is a check on this statement, never its source.

---

## 7. What the run must show — the acceptance test

The rules are checked through the results, not by looking for a function call.
For a structure with held atoms:

1. Build the whole-body motions that leave the held atoms in place (§ 3.1).
2. Mass-weight them, and decompose each over the reported modes. **In the
   correct metric** — the modes are orthonormal with the masses in, not in plain
   Euclidean length; § 4.1's decomposition sums to 1.000000 only when that is
   respected.
3. **Every reported mode has zero component along every such motion.**
4. `len(modes) == 3·N_free − n_rigid(F)`.

**The systems that exercise every branch**, all computed and agreeing:

| system | held | $n_{\mathrm{rigid}}$ | what it pins |
|---|---|---|---|
| water | — | 6 | the ordinary case |
| CO₂ | — | 5 | straight, with no linearity flag anywhere |
| a lone atom | — | 3 | an atom does not vibrate |
| water | O | **3** | half of six reported numbers are not vibrations |
| water | O + one H | **1** | two held atoms leave one turn that moves the free hydrogen — so R2 gives $3 - 1 = 2$ modes |
| CO₂ | both O | **0** | ⚠ the table of § 3 says 1 |
| acetylene | both C | **0** | ⚠ the same trap, all four atoms on the axis |
| NH₃ | three H | 0 | three anchors not in a row pin everything |
| periodic slab or crystal | — / any | 3 / 0 | § 3.1a |
| periodic wire (one axis) | — | **4** | § 3.1a — the turn about the wire's own axis survives |
| two waters 20 Å apart | one of them | **0** | **the over-removal guard** — nothing is projected, and the free molecule keeps its six soft modes. A rule that removed them here would be committing the published error § 3.1 warns against |

Point 3 is the assertion worth having: it states the physical property rather
than the shape of the implementation, and it fails loudly on the defect this
document exists to close. **Checked** by molbuilder's tests: every row
above with no engine, and, through a whole run, the four-molecule match with
PySCF and the held-oxygen water (the tests:
[`engines/vibration.md`](?doc=engines/vibration.md) § 10).

---

## 8. Why this document exists

Three derivations of one count can disagree with each other and with the run;
one derivation cannot (R1). § 1's spurious mode came out at −0.93 cm⁻¹, an
imaginary frequency that a thermochemistry sum leaves out (§ 4.1). But the
same turn at the same size with the other sign, as noise can give it, is a
real mode of 0.93 cm⁻¹: it adds **$6.4\,k_B \approx 12.7$ cal mol⁻¹ K⁻¹**
of entropy — about 3.8 kcal/mol in $-TS$ at 298 K — from a motion that is
not a vibration (R4). A stationarity
check that reads the held atoms reports every converged constrained minimum as
not stationary (R5). A cost claim not read from the code is a promise the code
does not keep (R8). A fact about the physical world belongs in one place, as
`constants.py` already records.

---

## 9. Worked example — BDT, free and held, end to end

One geometry (RHF/STO-3G minimum, $E = -1014.2531093438\ \mathrm{Ha}$ in both runs), one
structure, the only difference being whether the two sulfurs are held.

**Mode budget.**

| | $3N - 6$ / $3\,N_{\mathrm{free}} - n_{\mathrm{rigid}}$ | produced | of which vibrations |
|---|---|---|---|
| free | $3\cdot14 - 6 = 36$ | 36 | 36 |
| S held | $3\cdot12 - 1 = 35$ | 36 | 35 + one rotation |

**The C–H stretches are untouched**, as they must be — sulfur is two bonds away
and barely moves in a ring C–H stretch:

| free (cm⁻¹) | S held (cm⁻¹) | difference |
|---|---|---|
| 3703.7286 | 3703.7296 | +0.0009 |
| 3711.6442 | 3711.6449 | +0.0007 |
| 3725.2537 | 3725.2532 | −0.0005 |
| 3728.4226 | 3728.4220 | −0.0006 |

This is also the check that both paths use **the same mass table** and the same
normalisation (§ 3.2): had the held path used whole mass numbers (H = 1 instead
of 1.008), these would sit **+14.9 cm⁻¹** higher; had it normalised in electron
masses, the intensities beside them would be low by § 3.2's factor.

**The S–H stretches move, by exactly the amount they should.** Holding sulfur
changes the pair's reduced mass from

$$
\begin{aligned}
\text{free:}\quad \mu &= m_S\,m_H/(m_S + m_H) = 0.977273\ \mathrm{amu}\\
\text{held:}\quad \mu &= m_H = 1.008000\ \mathrm{amu}
\end{aligned}
$$

so the frequency must fall by $\sqrt{\mu_{\mathrm{free}}/\mu_{\mathrm{held}}}$:

| free (cm⁻¹) | S held (cm⁻¹) | measured ratio |
|---|---|---|
| 3285.2349 | 3234.8834 | 0.984673 |
| 3285.3623 | 3234.9786 | 0.984664 |

Predicted **0.984641**; measured differs by **3 × 10⁻⁵**. The two-body limit is
crude and the agreement is not — which is the point: the held atom really is
being treated as infinitely heavy, exactly as a partial Hessian assumes.

**And the 36th number is the rotation**: −0.93 cm⁻¹, 100.0 % of the turning
motion about the S···S line, changing no interatomic distance to 3 × 10⁻⁶.
Under R3 it is removed before diagonalisation and the run reports 35.

---

## 10. Glossary

| term | plain meaning |
|---|---|
| **normal mode** | one pattern of atoms moving together, with a single frequency; a vibrational spectrum is a list of these |
| **Hessian** | the table of second derivatives of the energy — how stiff the molecule is against every way of moving each atom |
| **partial Hessian** | the same table, restricted to the atoms that are free to move, used when some atoms are held still |
| **mass-weighting** | dividing the Hessian by the square roots of the atoms' masses; turns stiffness into frequency |
| **stationary point** | a geometry where no atom feels a force — the only place a harmonic frequency is defined |
| **constrained minimum** | a stationary point of the *free* atoms only; the held atoms still feel force, and that is expected |
| **whole-body motion** | sliding or turning the entire molecule without changing its shape; costs no energy, so it is not a vibration. Group theory calls the set of these that leave the held atoms in place the *stabiliser*; the name is not needed to use the rule |
| **rank** | how many genuinely independent directions a set of vectors spans — the arithmetic that replaces counting cases in § 3.1 |
| **imaginary frequency** | a mode along which the energy curves down, not up — a negative eigenvalue; written as a negative wavenumber, left out of a thermochemistry sum (§ 4.1) |
| **a mode's pattern** $\mathbf L$ | how far each atom moves per unit of the mode's coordinate $Q$, normalised so that $\sum_k m_k\lvert\mathbf L_k\rvert^2 = 1$ with the masses in amu (§ 3.2) |
| **a mode's reduced mass and force constant** | Gaussian's per-mode numbers, $\mu_\nu = 1/\sum_k\lvert\mathbf L_k\rvert^2$ and $k_\nu = \mu_\nu\omega_\nu^2$; they follow the masses, while the Hessian does not (§ 3.2a) |
| **isotopologue** | the same molecule with another isotope on some atom — the same force constants, other masses (§ 3.2a) |
| **polarizability** $\alpha$ | the dipole the electrons take on in a unit electric field, a 3 × 3 tensor in Å³; its change along a mode is what Raman sees (§ 4a.1) |
| **Placzek activity** | $45a'^2 + 7\gamma'^2$, a mode's Raman activity in Å⁴/amu from the change of the mean polarizability and of its anisotropy (§ 4a.1) |
| **view** | a number computed from a result when it is read, at the reader's choices, and never written into it — SIESTA's infrared and Raman (§ 4a.6) |

---

## 11. References

Cited by key; entries live in
`references.bib`.

Each entry's check is recorded beside it in `references.bib`: eleven were
checked on 2026-09-21, against Crossref, the publisher's record or the text read
directly; Wilson1955 (a book), Galperin2007 and Frederiksen2007 carry the
2026-05-11 mark. Access status and the one full
text we may redistribute are in [`refs/README.md`](?doc=science/refs/README.md).

* **[Wilson1955]** Wilson, Decius & Cross, *Molecular Vibrations* (McGraw-Hill,
  1955) — the standard treatment of normal-mode analysis and the $3N-6$ / $3N-5$
  count, the source for the stationary-point condition in § 4, and the
  reference the PySCF script cites for the orientation-averaged Raman
  activity $45a'^2 + 7\gamma'^2$ of § 4a.1.
* **[Eckart1935]** Eckart, *Phys. Rev.* **47**(7), 552–558 (1935) — the
  separation of vibration from overall translation and rotation (the Eckart
  conditions). Cited for the separation itself, and for nothing more: the
  stationary-point argument of § 4 is the standard Hessian one and belongs to
  Wilson1955.
* **[Head1997]** Head, *Int. J. Quantum Chem.* **65**(5), 827–838 (1997) — the
  **origin** of the partial-Hessian approach, for adsorbates on surfaces.
* **[LiJensen2002]** Li & Jensen, *Theor. Chem. Acc.* **107**(4), 211–219
  (2002) — names and analyses *partial Hessian vibrational analysis*; it does
  not originate it.
* **[Ghysels2007]** Ghysels *et al.*, *J. Chem. Phys.* **126**(22), 224102
  (2007) — the mobile block Hessian, an extension of Head's method to partially
  optimised systems; its stated aim is to avoid artificial imaginary
  frequencies while keeping track of global translation and rotation, which is
  the concern § 3 governs.
* **[Besley2008]** Besley & Bryan, *J. Phys. Chem. C* **112**(11), 4308–4314
  (2008) — PHVA in practice on Si(100), and the clearest statement of *which*
  Hessian is sliced: the interaction with the held atoms is included explicitly.
* **[Ghysels2008]** Ghysels *et al.*, conference abstract, SimBioMa 2008 — cited
  for one corroborating sentence only: at a partially optimised geometry the
  Cartesian Hessian has three zero eigenvalues, not six.
* **[Vester2024]** Vester & Olsen, *J. Chem. Theory Comput.* **20**(21),
  9533–9546 (2024), CC-BY — the **counter-case** of § 3.1: for a molecule in
  frozen solvent, projecting out translation and rotation is invalid and damages
  other modes. Cited wherever the removal is justified, so that the limit of the
  removal is cited with it.
* **[Tao2021]** Tao, Zou, Nanayakkara, Freindorf & Kraka, *Theor. Chem. Acc.*
  **140**(3), 31 (2021) — places PHVA among MBH, VSA and GSVA, and states the
  limitation they share.
* **[QChemPHVA]** *Q-Chem 6.3 User's Manual* § 10.7.4 — a shipping partial
  Hessian that computes only the block, and states the cost it saves — the
  kind of claim R8 asks to be read from the code (§ 6).
* **[ASE2017]** Larsen *et al.*, *J. Phys.: Condens. Matter* **29**, 273002
  (2017) — the Atomic Simulation Environment, whose `Vibrations(indices=…)`
  is the community's held-atom analysis: mass-weight and diagonalise, no
  projection (§ 3.3).
* **[Ghysels2010]** Ghysels *et al.*, comparing partial-Hessian techniques —
  cited for one sentence in § 3.3: at a partially held geometry the zero
  eigenvalues of the global rotations may be lacking.
* **[Galperin2007]** Galperin, Ratner & Nitzan, *J. Phys.: Condens. Matter*
  **19**(10), 103201 (2007) — vibrational effects in molecular transport
  junctions; cited for the third link of § 4b.3's chain, the modulation of a
  junction's electrons by a mode.
* **[Frederiksen2007]** Frederiksen, Paulsson, Brandbyge & Jauho, *Phys. Rev. B*
  **75**(20), 205413 (2007) — electron–vibration couplings from first
  principles for inelastic transport; the coupling per zero-point amplitude of
  § 4b.5 F is the quantity they compute.
