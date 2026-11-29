# Normal modes — what a vibrational calculation counts, and what it must remove

**Role:** contract
**Domain:** science
**Companions:** [`engines/vibration.md`](?doc=engines/vibration.md) — **the
calculation's master contract**: how each engine obtains the block this
document reasons about, the script and the deck, the result file, the
invariants the code is checked against, and what is built and owed;
[`overview.md`](?doc=science/overview.md) (the science domain's promise),
[`validation.md`](?doc=science/validation.md) (the runtime advisory machinery
that carries these rules to the user), [`web/spectra.md`](?doc=web/spectra.md)
§ 8 (what freezing an atom means to the Spectrum tab).

This document owns **one fact**: *how many of the numbers a vibrational
calculation produces are vibrations, and how the rest are identified and
removed.* Every place in the codebase that counts modes, warns about modes, or
decides what goes into a spectrum or a thermochemistry sum reads its rule from
here. It has one home, so no other place re-derives it (R1).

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
**−0.93 cm⁻¹** and accounts for **100.0 %** of the turning motion, while the
other 35 modes account for 0.0 % between them. It is one clean, spurious entry.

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
Hessian, and diagonalise what remains. PySCF's `harmonic_analysis` does exactly
this (below); molbuilder does the same in its one harmonic path,
`spectra/normal_modes.py::vibrational_modes`, for a free run and a held one
alike:

```python
TR = _get_TR(mass, atom_coords)            # the six motions, from coordinates
q, r  = numpy.linalg.qr(TRspace.T)
P     = numpy.eye(natm*3) - q.dot(q.T)     # project them out ...
h     = reduce(numpy.dot, (bvec.T, h, bvec))
force_const_au, mode = numpy.linalg.eigh(h)   # ... THEN diagonalise
```

Two things to notice, because both matter later. The six vectors are built from
**coordinates alone** — no chemistry, no bond list, nothing a user supplies. And
the choice between 5 and 6 is made **numerically**, from the molecule's moments
of inertia, not from a flag.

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
means writing five branches, and five branches are five chances to be wrong —
which is how the codebase came to hold three different wrong answers (§ 8). The
rule is a rank, and it has no branches:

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
all, so its answer is a free molecule's whatever the structure states. One door
answers both, `cell.engine_axis_kinds`
([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md)
§ 2.1), and the deck, its Methods paragraph and the settings check all ask it.

> **Do not "restore" the rotations for a molecule in a large periodic box.**
> They are near-symmetries there, broken by the box, so the corresponding
> directions are *not* exact null vectors. Removing them would delete
> directions that carry real, if small, energy — the very error § 3.1's
> caution warns about, arriving from the opposite side.

In words: first keep only the combinations of the six that do not move any held
atom (that is $\operatorname{null}(G_F)$); then ask how many of those actually move a free atom
(that is the rank).

Check it against every row of the table:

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

### 3.2 The masses the two paths weigh with

A count is not the only thing the two paths can disagree about. Both mass-weight
the Hessian, and **both must use the same masses and the same normalisation**, or
the held-atom run reports different physics from the free one for no physical
reason. Two conventions exist in the wild for each, and picking differently on
the two paths is silent:

| | the two choices | what must be used, and why |
|---|---|---|
| **which masses** | whole mass *numbers* (H = 1, S = 32) or real isotope-averaged masses (H = 1.008, S = 32.06) | **isotope-averaged.** PySCF's `harmonic_analysis` and `thermo.thermo` both use them, and `thermo` takes no mass argument — so it is the only convention that agrees with itself. Note `atom_mass_list()` *defaults to the whole numbers*: the convention has to be asked for. |
| **how modes are normalised** | $\sum_k m_k\lvert L_k\rvert^2 = 1$ with masses in electron masses, or in amu | **amu.** The Gaussian/ORCA infrared prefactor `42.2561` is derived for amu; feed it a mode normalised in electron masses and every intensity is wrong by the ratio, **1823×**. |

Measured, BDT at one geometry, free versus both sulfurs held (§ 9): the ring C–H
stretches agree to **0.001 cm⁻¹** and their infrared intensities to **0.2 %**.
Mixing the mass tables would move those frequencies **14.9 cm⁻¹** apart; mixing
the normalisations would put the held run's intensities **1823×** low. Both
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
frequency, $k_\nu = \mu_\nu\omega_\nu^2$ with $\mu_\nu$ the mode's reduced mass
([`engines/vibration.md`](?doc=engines/vibration.md) § 6.11 § 3), is the
mode's, and follows the masses as its reduced mass and frequency do: on the
road's H₂ it is 11.2837 mdyn/Å for H₂ and D₂ alike and 10.1579 for HD,
while the block is one.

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
   real engine's block keeps some — on the road's SIESTA CO₂, ¹⁸O on the
   first-listed oxygen moves the bend of ¹⁶O¹²C¹⁸O by 0.312 cm⁻¹ between the
   two, on the other by 0.006 (the relaxed geometry and the coarse block are
   not symmetric between the oxygens; measured in the round-1 science
   reading, 2026-11-28), and off a minimum far more. The stored
   force constants give the isotopologue exactly as the run's own path
   would.
2. **A held atom's mass enters nothing.** The partial Hessian holds the held
   atoms still, as if infinitely heavy (§ 3's table), so their masses are in
   neither the block nor the motions: deuterating a held atom changes no
   mode.
3. **Every free atom's mass times one factor $s$ divides every frequency by
   $\sqrt s$.** $M' = sM$ gives $D' = D/s$ over the same complement:
   $\omega' = \omega/\sqrt s$, each pattern divided by $\sqrt s$. The closed
   form a real engine's block is held to: CO₂ with its carbon held and both
   oxygens ¹⁸O (17.99915961286 amu against the standard 15.999),
   $\sqrt{15.999/17.99916} = 0.942802$ on every mode.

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

**What the masses alone do not carry: the strengths.** An infrared or Raman
strength is a derivative along the mode (§ 4a.1). The isotopologue's modes
are new directions, so its strengths would need the derivative along each
atom's own coordinates, projected on them anew. molbuilder gives none at
other masses *(the user, 2026-11-28: "none of it would be accurate
anyway")*: the strengths are the result's, at its own masses
([`engines/vibration.md`](?doc=engines/vibration.md) § 6.11 § 9 item 3).

**Computed by**:
`postprocess.vibration(path).with_masses({atom index: mass})` takes the
masses of the atoms named — indices from 0 in the user's order, masses in
amu, every other atom keeping its own — and returns the vibration at those
masses: every mode diagonalised again from the force constants the result
stores, through the one harmonic path, with every mechanical quantity of
the record — no strength, and, where a free atom's mass changes, no
probe. Its manual, pseudocode and run example:
[`engines/vibration.md`](?doc=engines/vibration.md) § 6.11 § 6.

### 3.3 What every other code does — checked 2026-09-21, and why the testing weight sits on the rank rule

Before the rule was built, four places were checked for an implementation to
borrow, so that this would be a borrowing where one was available:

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
- **ASE does what the old two-branch code did.** The most widely used
  implementation of held-atom vibrational analysis [ASE2017],
  `Vibrations(atoms, indices=[…])`, displaces only the chosen atoms and then
  `omega2, modes = np.linalg.eigh(self.im[:, None] * H * self.im)`:
  mass-weight, diagonalise, **no projection**, $3n$ modes for $n$ displaced
  atoms — line for line the frozen branch this document retired. The
  leftover-motion problem is a community-wide wart, not a molbuilder
  peculiarity.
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

**What this settled** *(the reason Option A was chosen, recorded 2026-09-21 and
worth keeping)*: the risk of writing the rule ourselves is **not** "replacing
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

---

## 4a. Intensities — how the strength of a band is obtained

A mode list is half a spectrum. The other half is **how strongly each mode
absorbs or scatters light**, and that is a different calculation with its own
rules. It belongs in this document because it consumes the mode vectors § 3
produces, and gets the wrong answer if their normalisation is wrong.

### 4a.1 What an intensity actually is

An infrared band is strong when the vibration **moves charge** — when the
molecule's dipole moment changes as the atoms move along that mode. So the
quantity wanted is the dipole's rate of change along the mode, and the
intensity in the standard unit is

$$
I = 42.2561 \times \Bigl\lvert \frac{d\mu}{dQ} \Bigr\rvert^2 \ \mathrm{km/mol}
$$

with $\mu$ in Debye and $Q$ in Å·√amu.

Raman is the same idea one level out: a band scatters when the mode changes how
*polarisable* the molecule is, so the quantity is $d\alpha/dQ$, combined by Placzek's
formula into an activity in Å⁴/amu.

> **This is where § 3.2's normalisation becomes load-bearing.** That `42.2561`
> is derived for modes normalised with masses in **amu**. Hand it a mode
> normalised in electron masses and every intensity is wrong by the ratio —
> **1823×** — which is exactly the defect measured on 2026-09-21. The mode
> count and the intensity scale are not separate concerns; they are the same
> convention, read twice.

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
§ 4b.6:
force constants by central differences of SIESTA's forces over the free atoms
only, derived by the job itself right after the run (`vibration.md` § 5.5) through the same harmonic path.
Its infrared comes from the run's own charges, the free atoms';
its Raman from SIESTA's optical calculation at displaced geometries, at a
laser the person names (§ 4a.6).

### 4a.6 SIESTA: the infrared from the run's charges, Raman from its optical calls

The SIESTA path (§ 3.1a, and the design document) computes **frequencies and
mode shapes**, and records **every atom's Hirshfeld and Voronoi charge at every
force-constant step** — from which the infrared of the free atoms is
derived after the run: their dipole by their charges, its change along each
mode, for light in vacuum along a direction the person
picks ([`vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 2; `vibration.md` § 5.10 ②). Born effective charges from the Berry-phase
polarisation are the route for an insulating crystal, and SIESTA computes them
for an insulator only; a junction is metallic. **Raman is the run's optical
phase**: SIESTA's optical calculation at $\pm\delta Q$ along each mode
*Raman for* picks — every mode, or those in a frequency range — and the
strength — the squared change of the polarizability
along the light — derived at a laser the person names after the run
([`vibration.md`](?doc=engines/vibration.md) § 5.11 § 10, its science
[`vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3; problem 5 of § 4b.7 below). *Compute Raman* and *Raman for* are one
setting each on both engines ([`vibration.md`](?doc=engines/vibration.md)
§ 3.1).

**And for the junction work the more useful quantity is a different one again.**
What modulates a current is not how a mode couples to light but how it couples
to the *electrons* — $\partial H/\partial Q$ rather than $\partial\mu/\partial Q$. That is the electron–vibration
coupling, and it is the thing SIESTA's force-constant machinery can hand over
directly [Frederiksen2007, Galperin2007].

### 4a.7 Validation status

Band-level validated (water in the literature windows with the right
ordering; CO₂ reproducing mutual exclusion), and not cross-checked mode by
mode against an external code — the numbers and the caveat are
[`engines/vibration.md`](?doc=engines/vibration.md) § 9.

---

## 4b. The two engines, the discussion this started from, and what the tool does — a systematic account

§ 3 says *what* is computed: the free–free block of the true Hessian, then the
surviving whole-body motions removed, then the mass-weighted eigenproblem.
This section restates that in the terms of the discussion the work started
from, shows the two engines meeting at one function, works the smallest
example with real numbers, and then — from the discussion's later turns,
which organised the whole study as a **chain of three outputs** and made the
treatment of **fixed atoms** explicit for each engine — walks both workflows
step by step, saying at every step what this tool does, where it differs, and
what it does not do yet. *How* each engine obtains the block — the script, the
deck, the pseudocode, the cost read from the code — is
[`engines/vibration.md`](?doc=engines/vibration.md) §§ 4–5; every gap named
here is a row of its § 10 and of the plan.

*(Every code claim below is read from the code text:
`spectra/normal_modes.py`, `parse/engines/siesta_fc.py`,
`spectra/vibrational_analysis.py`, `spectra/siesta_vibration.py`,
`pyscf/vibration_emitters.py`.)*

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
  subgraph P["PySCF — analytic second derivatives, isolated molecule"]
    direction TB
    P1["gto.M: every atom present,<br/>held ones too"] --> P2["one whole-system SCF"]
    P2 --> P3["relax the FREE atoms (geomeTRIC, $freeze)<br/>check max|F| over the free atoms"]
    P3 --> P4["hess_elec(atmlst=A) + hess_nuc(atmlst=A)<br/>+ D3 block [A,A]  →  H_AA"]
  end
  subgraph S["SIESTA — central differences of forces, periodic or not"]
    direction TB
    S1["prep: sort a COPY held-first,<br/>its order record on it"] --> S2["deck: Geometry.Constraints ·<br/>MD.TypeOfRun FC · FC.First..FC.Last = the free range ·<br/>the order record stated"]
    S2 --> S3["run: SCF at R₀, then ±δ on each free coordinate<br/>→ forces on every atom → &lt;label&gt;.FC"]
    S3 --> S4["the finish: read .FC, central difference,<br/>symmetrise → H_AA · invert the deck's order record"]
  end
  P4 --> M["spectra/normal_modes.vibrational_modes<br/>mass-weight H_AA · remove the surviving whole-body<br/>motions (the rank of § 3.1) · diagonalise"]
  S4 --> M
  M --> R["&lt;label&gt;.spectra.json (its data file .spectra.nc beside it):<br/>modes · what was removed · thermochemistry ·<br/>infrared and Raman — SIESTA's from the run's<br/>charges and optical calls"]
```

### 4b.2 A two-atom example with real numbers

The discussion this started from worked the textbook case: two equal atoms on a
spring, Hessian

$$
H = \begin{pmatrix} k & -k \\ -k & k \end{pmatrix}
$$

with eigenvalues $0$ and $2k$, and eigenvectors

- $(1, 1)$ — both atoms move together: a translation;
- $(1, -1)$ — against each other: the stretch.

Here is the same molecule out of a measured run (2026-09-23, H₂ at 0.741 Å,
SIESTA GGA/DZP), with $k = 41.713\ \mathrm{eV}/\text{Å}^2$ read from its `.FC` file and
$m = 1.008\ \mathrm{amu}$:

| | what is diagonalised | motions removed | modes | $\omega$ |
|---|---|---|---|---|
| **both atoms free** | the 6×6 block; along the bond, the 2×2 above | 5 (three slides, two turns; the axial turn moves nothing) | 1 | $\sqrt{2k/m}$ = **4744 cm⁻¹** |
| **one atom held** | the 3×3 block of the free atom: `[k]` along the bond | 2 (the two turns about the held atom: the free atom moving sideways costs nothing) | $3\cdot1 - 2 = 1$ | $\sqrt{k/m}$ = **3355 cm⁻¹** |

The held case is the discussion's $(1, -1)$ stretch with one end nailed down:
the mode is now $(1)$ on the free atom alone, and the frequency is lower by
exactly $\sqrt{2}$, because the partner no longer recoils — the reduced mass is $m$
instead of `m/2`. This is the "constrained Hessian is not the full spectrum"
point made quantitative: holding an atom is a choice about the physics, and
the two numbers above are both right for the question each asks. The two
sideways motions of the free atom are the surviving whole-body motions of
§ 3.1 ($n_{\mathrm{rigid}} = 2$ for one held atom on a line of two), and without R3 they
would be reported as two modes near zero. The run through jobset
(`tests/test_siesta_vibration_e2e.py`; `vibration.md` § 5.5) reports exactly
one mode, two motions removed, and the free atom by its input number.

### 4b.3 Three outputs, one chain — and which engine serves which link

The discussion's organising idea, which this document adopts: a vibration
study of a molecule at a metal produces three things, in order, and each one
is the input of the next.

```text
    normal modes        ──►   optical activity        ──►   electronic / transport modulation
    ω_ν, e_ν                  ∂μ/∂Q_ν, ∂α/∂Q_ν              ∂ε/∂Q_ν,  ∂T(E)/∂Q_ν,  Δρ_ν(r)
    (where a band is)         (how strongly light          (what the vibration does to the
                               drives it)                    electrons, and to a current)
```

The mode a detector wants is one that sits at both ends of the chain — driven
by the field **and** felt by the electrons:

$$
\lvert\partial\mu/\partial Q_\nu\rvert\ \text{large}
\quad\text{and}\quad
\lvert\partial\varepsilon_{\mathrm{frontier}}/\partial Q_\nu\rvert\ \bigl(\text{or } \lvert\partial T/\partial Q_\nu\rvert\bigr)\ \text{large}
$$

*(For a DC readout the first derivative averages away and the second is
the one that survives — § 4c.4.)*

The two engines serve different links, and the discussion's division of
labour is reproduced here with a third column — what this tool does today.

| question | PySCF | SIESTA / TranSIESTA | in this tool, 2026-10-09 |
|---|---|---|---|
| the natural model | a molecule, or a finite metal–molecule cluster | a periodic surface or junction | the person picks the engine on the Spectrum tab; a structure that repeats along an axis switches it to SIESTA, saying why, unless the person already chose (`vibration.md` § 2.1) |
| fixed atoms | selected nuclear coordinates left out of the active set | frozen substrate layers | one fact, `frozen_atoms` on the structure, read by both engines (§ 4b.4) |
| fixed atoms electronically present | yes | yes | yes on both: every atom is in `gto.M` and in the SIESTA cell |
| the Hessian | analytic, for supported methods | finite displacement of the forces | `hess_elec` + `hess_nuc` over the free atoms plus the dispersion block; `MD.TypeOfRun FC` over the free range |
| the partial Hessian | the `atmlst` framework | displace the active atoms only | both built (`vibration.md` § 4.4, § 5.3) |
| δ convergence | none for the Hessian | required | `fc_displacement` is a stage item, so a ladder of δ runs is describable, and `jobset summarize task` compares the stages into `<label>.fc-sweep.json` (§ 4b.6 C; `spectra/displacement_sweep.py`). PySCF's strengths are finite differences with steps of their own; its probe computes at the nodes of a stated state (§ 4b.5) |
| active-region convergence | useful | strongly recommended | two structures, two runs; the artifact records the free set; no matching tool (§ 4b.9) |
| normal modes | yes | yes | one function for both, with the rank rule in front of the eigenproblem (§ 4b.1) |
| infrared and Raman | molecular response calculations | hard at a metal surface | PySCF: built (§ 4a); SIESTA: the infrared of the free atoms from the run's charges, Raman from its optical calls at a laser (§ 4a.6, § 4b.7) |
| frontier-orbital modulation | natural | use projected densities of states and resonances instead | the PySCF probe is built, at the nodes of each mode's thermal state — three by default (§ 4b.5 F–G); nothing on SIESTA |
| surface modes | a finite-cluster approximation | natural | — |
| transport $T(E, Q)$ | not its strength | TranSIESTA / TBtrans | built: a mode's frame set, and transport at every frame (`vibration.md` § 5.10 ③; `transport.md` § 2a.9) |
| the same model as the transport | no | yes | the reason the SIESTA route exists at all |

**Why the overlap is useful rather than redundant.** For a molecular-like
mode the two engines answer different questions about the *same* vibration:
PySCF says whether it is optically active in the free molecule and how it
moves the molecular frontier orbitals; SIESTA says what adsorption did to its
frequency and pattern and how strongly it modulates the junction's
transmission. Matching the two by their displacement patterns is a
calculation of its own (§ 4b.9).

### 4b.4 Fixed atoms — one idea, two implementations

The discussion's central sentence, which both routes here obey: **a fixed atom
is not an atom removed from the electronic calculation.** It stays in the
Hamiltonian, the density, the bonding, the screening and the energy surface;
the only thing imposed is that its nucleus does not move.

| | | |
|---|---|---|
| the electronic problem | $E(R_A, R_F)$ | every atom present, always |
| the constraint | $\Delta R_F = 0$ | nuclear degrees of freedom only |
| the constrained minimum | $\nabla_A E = 0$ | $\nabla_F E \neq 0$ is allowed and expected (R5) |
| the vibrational problem | $M_A^{-1/2} H_{AA} M_A^{-1/2}\, e = \omega^2 e$ | § 4b.1 |
| the count | $3\,N_A - n_{\mathrm{rigid}}(F)$ | R2; the discussion's "at most $3\,N_A$" |

Three consequences the discussion draws, and this tool keeps:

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
3. **The count is a rank, not a table.** The discussion's "63 active
   coordinates, at most 63 eigenvectors" is the bound; how many of the 63
   are vibrations depends on *where* the held atoms are (§ 3.1), and the
   tool computes that from the geometry and removes the rest before
   diagonalising (R3). For a slab, or three anchors not on one line, nothing
   survives and the two statements agree exactly.

How each engine implements the idea, in this tool:

| step | PySCF route | SIESTA route |
|---|---|---|
| where the held set comes from | `frozen_atoms` in the structure's own sidecar, set in the viewer — never a form field (`vibration.md` § 2.3) | the same fact, the same file |
| the constrained relaxation | Phase 0: geomeTRIC with a `$freeze` file naming the held atoms; the gate judges the largest force **over the free atoms** (R5); `already_relaxed` skips the optimiser and still checks | the run relaxes first when the box is unticked — its `relax` phase, an ordinary SIESTA relaxation holding the same set (`Geometry.Constraints`), then the `fc` phase at the geometry it left, in one run (`vibration.md` § 5.11) (`vibration.md` § 5.2a); ticked, the force constants are taken at the geometry as given and the reference-step forces are read back and judged |
| the partial Hessian | `hess_elec(atmlst = A) + hess_nuc(atmlst = A) + D3[A, A]` on a plain mean field — the block is computed, never sliced from a full one; what shrinks and what does not is read from PySCF's source (`vibration.md` § 4.4) | a sorted copy, held atoms first, so the free atoms are one contiguous `FC.First..FC.Last` range; the held atoms in `Geometry.Constraints`; six whole-system SCFs per free atom; the order record stated by the deck and undone at read-back (`vibration.md` § 5.2–5.5) |
| the cross terms | every free–free pair, in the block | every free–free pair: a displaced coordinate's column holds the force on *every* atom, and the free rows are kept |
| what a held atom still does | enters every SCF, every derivative integral and the dispersion sum; feels $-H_{FA}\,u_A$ and cannot answer | enters every SCF; its force rows are written to the `.FC` file and never read |
| what this tool adds on both | the rank rule (§ 3.1) removes the whole-body motions the held geometry leaves free, before the eigenproblem (R3), and the artifact says how many and which (R7) | |

### 4b.5 The PySCF workflow, step by step

The discussion's steps A–G for an isolated molecule or a finite cluster, each
followed by what the tool does — the deck [`engines/vibration.md`](?doc=engines/vibration.md)
§ 4 generates — and where it differs.

```mermaid
flowchart LR
  A["A · relax the free atoms<br/>geomeTRIC, $freeze"] --> B["B · analytic H_AA<br/>atmlst, CPHF/CPKS"]
  B --> C["C · mass-weight · remove<br/>surviving motions · diagonalise"]
  C --> D["D/E · ∂μ/∂Q, ∂α/∂Q<br/>analytic or central differences<br/>over the free atoms"]
  C --> F["F · displace along a mode<br/>to the nodes of its thermal state<br/>R₀ + Q_j·L"]
  F --> G["G · SCF at each node:<br/>orbital window, the average<br/>over the state and its shift"]
  D --> R["&lt;label&gt;.spectra.json"]
  G --> R
```

**A — the equilibrium structure.** *Discussion:* a DFT optimisation with the
chosen functional, basis and ECP; the free coordinates stationary,
$\lvert F_i\rvert \approx 0$; the held atoms electronically present and left out of the
active set. *Tool:* Phase 0, geomeTRIC under the `geom_*` criteria, the held
atoms in a `$freeze` file, and the force the deck records afterwards is
geomeTRIC's final one over the free atoms. Under `already_relaxed` the
optimiser is skipped and the deck checks the gradient instead, warning above
`geom_gmax` itself on the largest force component over the free atoms
(`vibration.md` § 4.3) — the statement answered with a number rather than
believed, by the same rule the SIESTA finish applies to `relax_force_tol`
(one rule for both routes). geomeTRIC's own `gmax` is a per-atom norm, so the deck's
component test is the looser reading of the same number (a component never
exceeds the vector it belongs to, by up to $\sqrt{3}$) — chosen knowingly for
V1.30, because the component is what SIESTA's own convergence test reads and
one rule on both routes was the ruling.

**B — the Hessian, analytically.** *Discussion:* the orbital response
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

**C — mass-weight and diagonalise.** *Discussion:*
$D = M^{-1/2} H_{AA} M^{-1/2}$, $D\,e_\nu = \omega_\nu^2\,e_\nu$. *Tool:* one function for
both engines (`spectra/normal_modes.py::vibrational_modes`): the free block,
$H_{ij}/\sqrt{m_i m_j}$ with isotope-averaged masses in amu, the surviving
whole-body motions projected out in the mass-weighted metric (R3), then
`eigh`; the modes come out with $\sum m_k\lvert L_k\rvert^2 = 1$ (§ 3.2), the convention the
intensity constant is derived for.

**D — infrared.** *Discussion:* $\partial\mu/\partial Q_\nu$, and $I \propto \lvert\partial\mu/\partial Q_\nu\rvert^2$ — the
Hessian says where the resonance is, the dipole derivative how strongly the
field drives it. *Tool:* $I = 42.2561\,\lvert d\mu/dQ\rvert^2\ \mathrm{km/mol}$ (§ 4a.1). The
derivative comes from PySCF's analytic infrared module only when infrared is
the sole strength asked for and nothing is held, because that module takes
no atom list; otherwise from central differences of the dipole over the free
atoms' Cartesian coordinates, projected onto every mode at once (`vibration.md`
§ 4.6). Which route ran is in the file (`ir_route`).

**E — Raman.** *Discussion:* $\partial\alpha/\partial Q_\nu$, a separate response property from
the Hessian. *Tool:* the CPHF polarizability at $\pm 0.005\ \text{Å}$ along each free
Cartesian coordinate (`raman_fd_step_ang`, recorded), projected onto the
modes and combined by Placzek's $45\,a^2 + 7\,\gamma^2$ into Å⁴/amu. The step is fixed
and not convergence-tested by the tool — the δ question of § 4b.6 C, on this
engine.

**F — structures displaced along a mode.** *Discussion:*
$R(Q_\nu) = R_0 + Q_\nu\,e_\nu$ "with the appropriate mass-weighting conversion", at
several points such as $-Q,\ -Q/2,\ 0,\ +Q/2,\ +Q$, the held coordinates unchanged
($R_F(Q) = R_F(0)$). *Tool:* the nodes of the mode's thermal state at the
probe's temperature — the Gauss–Hermite rule of
[`vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5.1,
three by default ($0$, $\pm\sqrt3\,\sigma(T)$), five or seven on request — each
geometry $R_0 + Q_j\,L_c$ with the canonical eigenvector, $Q$ in amu$^{1/2}$·Å
(`engines/vibration.md` § 4.8, § 6.11 § 4). So each mode is pushed by its own
spread, the physical amplitude of the state, and the points are the ones an
average over that state needs. The held atoms do not move: their rows of the
eigenvector are zero, which is the discussion's $R_F(Q) = R_F(0)$.

| | | |
|---|---|---|
| canonical | $L_c:\ \sum_k m_k \lvert L_{c,k}\rvert^2 = 1$ | amu$^{-1/2}$; $u_k = Q\cdot L_{c,k}$ with $Q$ in amu$^{1/2}$·Å |
| the zero-point amplitude of the mode | $Q_{\mathrm{zp}} = \sqrt{\hbar/2\omega} = 4.106 / \sqrt{\tilde\nu / \mathrm{cm^{-1}}}$ | amu$^{1/2}$·Å |
| its thermal spread | $\sigma(T) = Q_{\mathrm{zp}}\sqrt{\coth(\hbar\omega/2k_BT)}$ | amu$^{1/2}$·Å |
| the three nodes, their weights | $0,\ \pm\sqrt3\,\sigma$; $\tfrac23,\ \tfrac16,\ \tfrac16$ | |
| the slope from the nodes | $\partial\varepsilon/\partial Q_\nu = \sum_j w_j\varepsilon_jQ_j/\sum_j w_jQ_j^2$, for three $(\varepsilon_+-\varepsilon_-)/2Q_+$ | Eh/(amu$^{1/2}$·Å) |
| the coupling per zero-point displacement | $g_\nu = (\partial\varepsilon/\partial Q_\nu)\cdot Q_{\mathrm{zp}}$ | the IETS number, in meV |

*(Check: H₂ at 4400 cm⁻¹ gives $Q_{\mathrm{zp}} = 0.062\ \mathrm{amu}^{1/2}\,\text{Å}$, a bond-length
r.m.s. of $Q_{\mathrm{zp}}/\sqrt{\mu} = 0.087\ \text{Å}$ with $\mu = 0.504\ \mathrm{amu}$ — the textbook zero-point
amplitude.)* The file states the node energies and each level's average over
the state and its shift; the slope, $g_\nu$ and the Huang–Rhys factor are
derived from them when the result is read (`postprocess.vibration`'s
`m.probe`, which the Results tab shows).

**G — the electronic modulation.** *Discussion:* an SCF at every displaced
geometry, $E_{\mathrm{HOMO}}(Q_\nu)$, $E_{\mathrm{LUMO}}(Q_\nu)$, and the slopes
$\partial E_{\mathrm{HOMO}}/\partial Q_\nu$, $\partial E_{\mathrm{LUMO}}/\partial Q_\nu$, plotted; the interesting mode is the one
with both a large dipole derivative and a large frontier slope. *Tool:* the
orbital window `[HOMO − es_n_homo_below, LUMO + es_n_lumo_above]` and the SCF
energy at each node; the viewer draws the level stacks at the nodes along $Q$,
joined orbital by orbital, the levels' average over the state and its shift,
the slope, $g_\nu$, the Huang–Rhys factor and the mode's harmonicity — the
energy the nodes cost against the harmonic $\tfrac12\omega^2\langle Q^2\rangle$,
1 for a harmonic mode. Three nodes give the slope, the curvature and the
average at once (§ 4c.5); five or seven show whether the response is linear
over the state. And a caution the discussion
makes for SIESTA that applies to any *cluster* on PySCF: once metal atoms
are in the molecule, the cluster's HOMO and LUMO are metal states, and the
window the probe records is theirs; a molecule-projected quantity is the
PySCF analogue of the projected density of states, and it is owed
(§ 4b.9).

### 4b.6 The SIESTA workflow, step by step

The discussion's steps for the real surface or junction —
`Au(111)–molecule`, eventually `Au–molecule–Au` — followed by what the tool
does ([`engines/vibration.md`](?doc=engines/vibration.md) § 5).

```mermaid
flowchart LR
  A["A · relax with ΔR_F = 0<br/>(the vibration run's relax phase)"] --> B["B · force constants<br/>±δ on each free coordinate<br/>MD.TypeOfRun FC"]
  B --> C["C · converge δ:<br/>ΔF ≫ σ_F · H(δ) ≈ H(δ/2)<br/>H_ij ≈ H_ji · ω(δ) ≈ ω(δ/2)"]
  C --> D["D/E · H_AA · mass-weight ·<br/>remove surviving motions · diagonalise"]
  D --> F["F · enlarge the active region<br/>A: molecule · B: +1 layer · C: +2"]
  D --> G["G · displace along a mode:<br/>PDOS(E,Q) · ε_r(Q) · Γ(Q) · Δρ_ν(r) · T(E,Q)"]
  D --> R["&lt;label&gt;.spectra.json<br/>(frequencies, patterns, the infrared<br/>from the charges, Raman when asked)"]
```

**A — construct and relax.** *Discussion:* partition the atoms into frozen
substrate, active substrate and molecule; every atom in the same periodic DFT
calculation; relax with $\Delta R_F = 0$, the deep layers at bulk positions; after
it, $F_A \approx 0$ while $F_F$ need not vanish. *Tool:* the relaxation is the
person's explicit choice (`vibration.md` § 2.2): with the box unticked the
run's `relax` phase comes first — an ordinary SIESTA relaxation holding the
set, then the force constants at the geometry it left, in the cell it ran
in, one run (`vibration.md` § 5.11) — and with it ticked the force constants
alone measure at the geometry as given. **What the tool measures:** the finish
reads the forces SIESTA evaluated at its FC step 0 into the artifact and
judges the largest component on the free atoms against the description's
own `relax_force_tol` — 0.01 eV/Å at the kind's recommendation — (R5 on both
routes; `vibration.md` § 5.5); a structure exported from a finished
relaxation carries that run's record, and the gate reads it against the
calculation about to run (`vibration.md` § 2.2, the record table). The H₂ fixture at the experimental 0.741 Å, unrelaxed, carries
**1.27 eV/Å** on its reference step and reports **3358 cm⁻¹**; relaxed through an
optimization calculation to 0.02 eV/Å and exported from the Results tab as a
pair it reports **3024.4**, and relaxed to 0.001 eV/Å, **3022.3** at the same
step. A tenth of the frequency from the missing relaxation, two wavenumbers
from the tolerance (the table is `vibration.md` § 9).

**B — the force constants.** *Discussion:*
$H_{ij} \approx -\bigl(F_i(R_j + \delta) - F_i(R_j - \delta)\bigr) / 2\delta$; one $\pm\delta$ pair per active
coordinate gives a whole Hessian column; only the active coordinates are
displaced, so 300 atoms with 30 active cost 90 displaced coordinates rather
than 900, while every SCF stays a 300-atom SCF. *Tool:* exactly that —
`MD.TypeOfRun FC`, `FC.First..FC.Last` over the free range of the sorted
copy, `FC.Displacement` (its default and range: [`engines/vibration.md`](?doc=engines/vibration.md) § 3.1), the `.FC`
file in eV/Å² read by the job's finish, the two sides of each nudge averaged
(a central difference) and the free block symmetrised
(`parse/engines/siesta_fc.py::hessian_from_fc`).

**C — converge δ.** *Discussion:* test `0.005, 0.01, 0.02 Å`; require the
force change to stand well above the numerical force noise, $\lvert\Delta F\rvert \gg \sigma_F$;
look for a plateau, $H(\delta) \approx H(\delta/2)$; check the symmetry $H_{ij} \approx H_{ji}$ as an
internal diagnostic; and, the strongest test, $\omega_\nu(\delta) \approx \omega_\nu(\delta/2)$ for the
modes that matter. Too small drowns in noise, too large picks up
anharmonicity. *Tool:* `fc_displacement` carries the range and the help text
ties the noise floor to `DM.Tolerance`; it is a stage item, so a ladder of
two stages at $\delta$ and $\delta/2$ is describable, a later stage taking
the first stage's relaxation over so both measure at one geometry (two
stages at different geometries the summary refuses), each stage's job
derives its own modes, and
`jobset summarize task` compares them into `<label>.fc-sweep.json` — each
mode's frequency per stage, matched by shape, and the force constants
themselves from the raw `.FC` (`vibration.md` § 5.9). The symmetry diagnostic is recorded —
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
cannot say why. V1.23's design pairs a mesh rung with the δ rung, and the
sweep's summary compares whatever the stages vary (`vibration.md` § 5.9).

**D — the active Hessian.** *Discussion:* $H_{AA}$ with all its cross terms;
the frozen atoms still shape it through the potential. *Tool:* § 4b.4 — the
held rows of the table stay zero and are never read; the free block is what
the one path slices.

**E — the normal modes.** *Discussion:* mass-weight and diagonalise;
$e_\nu = (\Delta R_{\text{molecule}}, \Delta R_{\text{active-Au}})$, the frozen displacement zero by
definition; modes such as the Au–S stretch and mixed molecule–surface modes
that an isolated-molecule calculation cannot produce. *Tool:* the same
function as PySCF's (§ 4b.5 C), the rank rule in front of it, and every row
put back in the input's numbering through the order record its deck states.

**F — enlarge the active region systematically.** *Discussion:* Model A
(molecule active), B (plus the first gold layer), C (plus two); compare
$\omega_\nu$ and $e_\nu$; when $\omega_\nu^B \approx \omega_\nu^C$ the vibration is converged with
respect to the mechanically active depth — a stronger justification than
declaring three layers fixed, and most important for the interface modes.
*Tool:* each model is a structure with a different held set — set in the
viewer, sent through the same road — and each artifact records the free set,
`hessian_scope` and the removed motions, so two runs are comparable by their
files. Matching a mode across runs by the overlap of its displacement
pattern in the shared subspace is not built (§ 4b.9).

**G — the electronic response to a mode.** *Discussion:*
$R_A(Q_\nu) = R_A^0 + Q_\nu\,e_\nu$ with $R_F$ held, at $-2Q_0 \ldots +2Q_0$; then, because
a metal-connected molecule has no clean HOMO and LUMO, the projected density
of states $\mathrm{PDOS}(E, Q)$, the molecular resonance energies $\varepsilon_r(Q)$ and widths
$\Gamma(Q)$, the charge redistribution $\Delta\rho(r, Q)$, and with TranSIESTA the
transmission $T(E, Q)$; then $\partial\varepsilon_r/\partial Q$ and $\partial T(E)/\partial Q$, which is the detector
question directly. *Tool:* built for $T(E, Q)$ and the device's PDOS — a
transport calculation citing the frame set computes both at each frame;
$\varepsilon_r(Q)$, $\Gamma(Q)$ and $\Delta\rho(r, Q)$ are not. The displaced frames are written by
the motion toolkit (V1.25; [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)), as one multi-frame pair:
frame 0 the relaxed structure, the displaced frames through the structure's
own doors — `with_frames` for the coordinates, `set_customized(…, frame=i)`
for the rows, the `mass_amu` channel for each atom's mass — stating what every
frame is, raw values beside derived ones: the one mode the set samples, each
frame's plain displacement and its mass-weighted position along the mode, every
weight stated and the set's summing to 1 (the rows: the toolkit's
vocabulary, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
§ 5.1; the container: `model/structure.md` § 2.2f). The
displacement has one rule, $R_0 + Q\,L$ (`vibration.displaced`), which the
frame sets and the PySCF probe share — the animation's drawn frames stay its
own — and the amplitude has one right answer rather than being a knob: the
nodes of the thermal distribution, paired with the canonical eigenvector
(`vibration.md` § 5.6, "level one"; § 6.11 § 4; § 4c.5). Each of PDOS, $\Delta\rho$ and $T(E, Q)$ is a run of its own
kind on the frame set.

**H — spectroscopy on this route.** § 4b.7.

### 4b.7 Optical response at a metal — two different problems, and what is signal

The discussion separates two things that are easy to run together, and the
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

**3. The metal's response is signal, not background.** This is the
discussion's correction of an intuition worth writing down: one cannot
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
each. Not built (§ 4b.9).

**5. What the tool offers on SIESTA, and what it does not** (§ 4a.6):
problems 1 and 2 above are why the infrared is the dipole of the free
atoms by their charges, not of the cell. The rearrangement of point 3 enters
it twice: in the free atoms' own charges, partitioned from the whole density
at every step, and in the charge the mode moves into or out of them,
reported beside the strength; the held atoms are not in the dipole — the
free atoms are the system the vibration was described for
([`vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 0, § 2.5). Two
more the discussion adds: the
local optical field at the molecule is not the incident field — the infrared
is for light in vacuum, the field at the molecule taken as the incident one,
an assumption the method states — and Raman brings in the metal's
frequency-dependent dielectric response: its route is built
([`vibration.md`](?doc=engines/vibration.md) § 5.11), and how the
metal's part behaves is measured with it.

**6. What this means for a held atom on PySCF.**
With atoms held, the infrared derivative is $\sum_k (\partial\mu/\partial R_k)\cdot L_k$ over the
free atoms, and $\partial\mu/\partial R_k$ for a free atom carries the *whole* system's
electronic response to that atom moving — the held atoms' electrons
included, since they are in every SCF. What is absent is only the held
nuclei's own motion, which the model sets to zero on purpose. So the band
strength does not lose "the charge flow through the anchor"; what it loses is
what the model is: a finite cluster screens differently from the metal, and
the field at the molecule is not the incident one (problems 1, 3 and 5).

### 4b.8 The discussion, point by point — the same, differs, not built

The cross-check, row by row, across all of the discussion's turns (the
implementation sections cited are [`engines/vibration.md`](?doc=engines/vibration.md)'s).

| the discussion said | this contract and this tool |
|---|---|
| keep every metal atom in the quantum calculation; take the Hessian only with respect to the coordinates allowed to move ($H_{AA}$); "deleting the frozen rows" means deleting *degrees of freedom*, not atoms | **the same**, and it is the built behaviour on both engines (`vibration.md` § 4.4, § 5.5); on PySCF the response equations are never solved for the held rows, while the nuclear and dispersion terms are computed in full and sliced (`vibration.md` § 4.4) |
| `hess.kernel(atmlst = active_atoms)` | **differs, by measurement**: `kernel(atmlst=)` adds a full-size dispersion term and the density-fitted Hessian class refuses the list, so the deck sums `hess_elec + hess_nuc + D3[A,A]` on a plain mean field (`vibration.md` § 4.4) |
| mass-weight $H_{AA}$ and diagonalise; the eigenvectors are the modes; at most $3\,N_A$ of them | **goes further**: the surviving whole-body motions are removed first (R3, § 3.1), and the count is $3\,N_A - n_{\mathrm{rigid}}(F)$. For a slab or three anchors off a line nothing survives and the two agree; for one or two held atoms the difference is measured — water with its oxygen held reported six numbers, three of them turns, and the two loudest infrared bands were among them (§ 8; `vibration.md` § 11) |
| the condition is $\nabla_A E = 0$; the frozen atoms may carry force | **the same** (R5) |
| the constrained Hessian makes the substrate infinitely rigid; converge the answer by enlarging the active region (Models A, B, C) and watching the molecular and interface modes | **the same judgement, and it is the person's**: the artifact records the free set and `hessian_scope`, so two runs that differ only in the held set are comparable by their own files; the matching of a mode across two runs is **not built** (§ 4b.9) |
| frozen is not cheap electronically — "a 200-Au cluster remains a 200-Au electronic-structure problem" | **the same, and sharpened from the code** (`vibration.md` § 4.4, § 5.7): on PySCF the response equations and the derivative integrals shrink with the free atoms, the exchange-correlation derivative matrices do not, and at hundreds of atoms those matrices are the wall; on SIESTA the count of force evaluations shrinks and each stays whole-system |
| PySCF is a finite-system code; a metal surface is a periodic solid | **the same, and it is why there are two routes**: the isolated molecule goes to PySCF, the slab or junction to SIESTA, and both hand the same block to the same harmonic path |
| a fixed atom's displacement is zero, its interaction is not: $F_F = -H_{FA}\,u_A \neq 0$ | **the same**, and it is the sentence a reader of a held-atom result should carry: the held atoms shape every number in $H_{AA}$ |
| three outputs in a chain — modes, optical activity, electronic and transport modulation | **the same organisation** (§ 4b.3): the tool covers the first link on both engines, the second on both — on SIESTA the infrared from its charges and the Raman from its optical calls — and the third in part — the PySCF probe and transport along a mode's frames |
| on PySCF there is no finite step to converge | **for the Hessian, the same**; the tool's Raman activities and its infrared with atoms held are finite differences with steps of their own (§ 4b.5 B, E), untested for convergence by the tool; its probe computes at the nodes of a stated state, three, five or seven (§ 4b.5 F) |
| infrared and Raman for the constrained system "depends on the property implementation" (first turn); for a finite cluster, obtainable by displacing along $\pm Q_\nu$ and differentiating (later turn) | **settled** (§ 4a; `vibration.md` § 4.6): with atoms held the analytic dipole route takes no atom list, so infrared goes by central differences of the dipole and Raman by central differences of the polarizability — over the free atoms' Cartesian coordinates, projected onto every mode at once, rather than one displaced pair per selected mode: the same derivative, organised per coordinate |
| $R(Q_\nu) = R_0 + Q_\nu\,e_\nu$ with the mass-weighting conversion, at five points, the held coordinates unchanged | **the same, at the state's nodes**: $R_0 + Q_j L$ along the canonical eigenvector at the Gauss–Hermite nodes of the mode's thermal state — three by default, five or seven on request; the held atoms unchanged; $\partial\varepsilon/\partial Q_\nu$ and the coupling per zero-point amplitude derived when the result is read (§ 4b.5 F) |
| a metal-connected molecule has no clean HOMO and LUMO; use the projected density of states and resonances | **the same**; the probe is PySCF's and records the cluster's own window — a molecule-projected quantity is owed, and nothing of this exists on SIESTA (§ 4b.6 G) |
| on SIESTA, relax with $\Delta R_F = 0$ first; $F_A \approx 0$, $F_F$ need not vanish | **the same, as the `relax` phase of one run** when the box is unticked (§ 4b.6 A), and the tool **verifies** it: the reference-step forces are read back and judged, and the assertion `already_relaxed` is asked on this engine too (§ 4b.6 A) |
| one $\pm\delta$ pair per column; only the active coordinates displaced; 90 columns rather than 900 for 30 of 300 atoms | **the same** (`FC.First..FC.Last` on the sorted copy): six whole-system SCFs per free atom, stated by the pre-run check (`vibration.md` § 5.8) |
| converge $\delta$: $\Delta F \gg \sigma_F$, $H(\delta) \approx H(\delta/2)$, $H_{ij} \approx H_{ji}$, $\omega(\delta) \approx \omega(\delta/2)$ | **built, but for $\Delta F \gg \sigma_F$**: the range and the noise-floor note are on the item; the ladder is describable, a later stage taking the first stage's relaxation over — two stages at different geometries refused — and `summarize task` compares the stages — $\omega$ per mode matched by shape and $H(\delta)$ from the raw `.FC` — into `<label>.fc-sweep.json` (`engines/vibration.md` § 5.9); the asymmetry is recorded per stage. The force change against the SCF's own noise is not estimated |
| mode-displaced structures on SIESTA for $\mathrm{PDOS}(E, Q)$, $\varepsilon_r(Q)$, $\Gamma(Q)$, $\Delta\rho(r, Q)$, $T(E, Q)$ | **built for transport, on both engines**: one mode as one multi-frame pair — frame 0 the Hessian's geometry, then the nodes of the state's own Gauss rule along the mode, in the state the person states (thermal at a temperature or of a mean number of quanta, $n$ quanta), the held atoms unmoved — and snapshots of many modes (the motion toolkit's writer, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md); `vibration_frames.frameset_from_mode`, `molbuilder frameset from-mode`, the Spectrum tab's *Write frame set…*); a transport calculation citing it computes $T(E, Q)$ and the device's PDOS at each frame; $\varepsilon_r(Q)$, $\Gamma(Q)$ and $\Delta\rho(r, Q)$ are not built (V1.26) |
| the molecular dipole is undefined for the periodic metal; the metal electrons are signal; $\Delta\rho_\nu(r)$ as the intermediate quantity | **the same reasoning** (§ 4b.7); the Born-charge route recorded, the density-difference maps owed |
| match PySCF and SIESTA modes by their displacement patterns, then read how adsorption moved them | **not built**; it is the same overlap calculation as the Model A/B/C comparison (§ 4b.9) |

What the discussion did not need and this contract had to add: the count of
motions that survive a hold, computed rather than tabulated (§ 3.1, because
the Spectrum tab lets anyone hold one atom of a molecule, the case the surface
literature never meets); the reorder machinery SIESTA's contiguous range
forces, and the record that undoes it (`vibration.md` § 5.2); and the
artifact's honesty about absent numbers (`web/spectra.md` § 9b.3), so a SIESTA
file cannot be read as a PySCF file with zero intensities.

### 4b.9 What this cross-check leaves owed

Each row is registered under **V1** in [`plans/plan.md`](?doc=plans/plan.md)
and in [`engines/vibration.md`](?doc=engines/vibration.md) § 10, and needs a
decision.

| | what | why it is owed | rule or section |
|---|---|---|---|
| V1.22 | **a warning threshold** for the asymmetry `engine_metadata.fc_asymmetry_max_ev_ang2` records | on an axial block the off-diagonals vanish by symmetry (§ 4b.6 C) | § 4b.6 C |
| V1.24 | **mode matching across runs**: the overlap of eigenvectors in the shared free subspace, mass-weighted, between Model A/B/C runs or between a PySCF and a SIESTA run of the same molecule | the active-region convergence test and the cross-engine comparison are both this one calculation | § 4b.6 F, § 4b.3 |
| V1.26 | **$\Delta\rho_\nu(r)$ maps**: SIESTA's density grid at $\pm Q_\nu$, differenced | the discussion's intermediate quantity; two SCFs per mode on the displaced pair | § 4b.7 |
| V1.27 | **the PySCF probe**: a molecule-projected frontier quantity for a cluster (the nodes, five on request, and $g_\nu$ are built, § 4b.5 F–G) | § 4b.5 G | § 4b.5 |

Born-effective-charge infrared on SIESTA stays where it was recorded
(`vibration.md` § 5.6, V1.15): a feature of its own.

§ 4c folds V1.24–V1.27 into one design for ranking modes by what they do to
the current — [`engines/vibration.md`](?doc=engines/vibration.md) § 5.10.

---

## 4c. Which mode moves the current — from the electrons' response to the conductance

*Written from the discussion of 2026-09-28 — "we fix most of the metal atoms,
and leave the molecule and the anchoring Au for vibrational mode calculation
with siesta, but need a way to find the best vibration mode for next step of
transport calculation" — and checked against it point by point. The design it
motivates is [`engines/vibration.md`](?doc=engines/vibration.md) § 5.10, whose
decisions are the user's. § 4b.3's chain is the frame; this section makes its
third link specific enough to rank modes by. The two textbook results it leans
on that § 11 does not list are Gauss–Hermite quadrature [AbramowitzStegun1964]
and the Breit–Wigner line shape, whose entry in `references.bib` is owed.*

### 4c.1 The question, and why the HOMO–LUMO gap does not answer it at a metal

A junction — gold, a molecule, gold — with the deep gold held and the molecule
and its anchoring gold free gives 30–50 modes (§ 4b.6). The next step computes
transport along a few of them, one TranSIESTA device calculation per displaced
geometry, so the few have to be chosen. The natural first guess is the mode
that moves the molecule's HOMO and LUMO the most — what the PySCF probe
measures on a free molecule (§ 4b.5 G).

At the metal that guess loses its object. The molecule's orbitals mix with the
gold's continuum of states: each becomes a **resonance**, a peak of finite
width $\Gamma$ at an energy $\varepsilon_r$, and the junction as a whole has no gap, only a
Fermi level $E_F$ (§ 4b.3's table: "use projected densities of states and
resonances instead"). What the current sees is not the orbitals but the
transmission near $E_F$:

$$
G = G_0\,T(E_F) , \qquad G_0 = 2e^2/h \qquad \text{(zero bias)}
$$

$$
I(V) = \frac{2e}{h}\int T(E)\,\bigl[f_L(E) - f_R(E)\bigr]\,dE \qquad \text{(a bias window)}
$$

So the question becomes **which mode changes $T(E)$ near $E_F$ the most**.
A mode that moves a state 3 eV below $E_F$ by 1 eV/Å can matter less than one
that moves a resonance 0.1 eV from $E_F$ by 0.2 eV/Å: the first is a strong
electron–vibration coupling in a state no current passes through.

### 4c.2 What stands in for HOMO and LUMO at the metal

SIESTA gives two well-defined objects in their place. Both are taken over
**the free atoms** — the part the person already chose to let vibrate: the
molecule and whatever gold was left free with it, the *extended molecule* —
and broken down by element within it (S, C, H, Au). The held atoms are the
anchor. Nothing new is labelled: the structure already carries which atoms
are held *(user, 2026-09-28: "the anchor is the fixed atoms. we don't specify
the anchor, the atoms is labeled already with fixing or unfixed")*.

| object | what it is | what it gives | its limit |
|---|---|---|---|
| the **projected density of states of the free atoms** $\mathrm{PDOS}_{\mathrm{free}}(E)$, and per element | the density of states summed over the free atoms' orbitals — all of them, or one element's | its peaks — the resonances, their positions $\varepsilon_r - E_F$ and widths — and its value at $E_F$ | in a periodic calculation a peak's width also carries the broadening the output asks for and the k-sampling; the true width $\Gamma$ belongs to the open system, TBtrans's device DOS (`engines/transport.md` § 2a.13, `TBT.DOS.*`) |
| the **free atoms' own states in the junction** — the projected self-consistent Hamiltonian of the extended molecule (MPSH) | the converged junction Hamiltonian restricted to the free atoms' orbitals and diagonalised, $H_{ff}\,c = \varepsilon\,S_{ff}\,c$, at Γ in a cell wide enough that the free atoms do not touch their images; each state's weight per element says whether it is the molecule's or the gold's | discrete levels with energies against $E_F$: the highest below it is the junction's *HOMO-like* level, the lowest above it the *LUMO-like* one — frontier orbitals that carry the metal's potential and the charge it transferred | no widths: the coupling that broadens them is what the restriction cut off |

The MPSH is the answer to *is there a HOMO and a LUMO on SIESTA*: yes, of the
extended molecule in the junction — the states whose weight sits on the
molecule's elements are its frontier orbitals — and a level-shift rate
$\partial\varepsilon/\partial Q$ is measured on them.
The PDOS says where they sit as resonances and — from the open system — how
broad each is.

### 4c.3 Two ways a vibration changes the transmission

Near one resonance the transmission has the Breit–Wigner shape,

$$
T(E) \approx \frac{\Gamma_L\Gamma_R}{(E - \varepsilon_r)^2 + (\Gamma/2)^2} ,
\qquad \Gamma = \Gamma_L + \Gamma_R
$$

and a mode can act on either factor.

- **The level, $\varepsilon_r(Q)$** — the molecule's internal modes, and modes that move
  charge onto it or change its potential. Off resonance ($\Delta = E_F - \varepsilon_r$,
  $\lvert\Delta\rvert \gg \Gamma$) $T \approx \Gamma_L\Gamma_R/\Delta^2$, $\lvert\partial T/\partial\varepsilon_r\rvert \approx 2T/\lvert\Delta\rvert$ and
  $\partial^2 T/\partial\varepsilon_r^2 \approx 6T/\Delta^2$: the sensitivity grows as the resonance nears $E_F$,
  which is § 4c.1's example in numbers.
- **The coupling, $\Gamma_L(Q)$ and $\Gamma_R(Q)$** — the contact modes, where the
  molecule meets the gold: Au–S stretches and bends, the molecule's tilt. A tunnelling coupling falls exponentially with
  the bond, $\Gamma \propto e^{-2\kappa d}$, so off resonance $T \propto e^{-2\kappa(d_L + d_R)}$, and its
  curvature is large and always positive: a contact mode can change the current
  strongly while the molecule's levels barely move.

The coupling case shows why a mode's **character** is a filter and not a
ranking. In a symmetric junction the *antisymmetric* contact stretch lengthens
one Au–S bond as it shortens the other; $d_L + d_R$ stays constant, and off
resonance the transmission does not change at all — though both bonds stretch
as far as in the symmetric stretch, which changes it most.

**The sign of the curvature carries meaning too.** In a resonance's tail
($\lvert\Delta\rvert > \Gamma/(2\sqrt{3})$) $\partial^2 T/\partial\varepsilon_r^2 > 0$, and a vibrating level raises the averaged
transmission; on the peak it is negative ($-8T/\Gamma^2$ at $\Delta = 0$), and vibration
lowers it.

### 4c.4 Why the second derivative — the averages a measurement sees

Expand the transmission along one mode's normal coordinate $Q$ (amu^½·Å,
§ 4b.5 F):

$$
T(Q) = T_0 + T'Q + \tfrac12\,T''Q^2 + \dots
$$

A measurement averages over the motion, and in both cases that matter the
first-order term averages away:

- *thermal*: $Q$ is Gaussian, $\langle Q\rangle = 0$,
  $\sigma^2 = \langle Q^2\rangle = (\hbar/2\omega)\coth(\hbar\omega/2k_BT)$ ([`vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2):

  $$
  \langle T\rangle = T_0 + \tfrac12\,T''\sigma^2 + O(\sigma^4)
  $$

- *excited*: the mode raised by light — $n$ quanta exactly, a photon
  absorbed by a cold mode its first — its density even, $\langle Q\rangle =
  0$, $\langle Q^2\rangle = (2n+1)\,\hbar/2\omega$ ([`vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b.3):

  $$
  \langle T\rangle = T_0 + \tfrac12\,T''(2n+1)\,\frac{\hbar}{2\omega} + \dots
  $$

So a **DC** measurement — the averaged conductance, or its change when light
excites a mode — sees only $T''$. The first derivative is an AC signal at the
vibration's frequency; it is also the linear coupling the inelastic-tunnelling
literature quotes, $g_\nu = (\partial\varepsilon/\partial Q_\nu)\cdot Q_{\mathrm{zp}}$ [Frederiksen2007] (§ 4b.5 F). For a
DC readout § 4b.3's detector criterion therefore reads: $\lvert\partial\mu/\partial Q_\nu\rvert$ large (the
light excites the mode) **and** $\lvert\partial^2 T/\partial Q_\nu^2\rvert$ large (the excited motion changes
the DC current).

Each mode is scored on its own: one frame set, one transport calculation a
mode (user, 2026-10-09: *"each vibration mode will have a separate prep and
run as different task"*). How several modes act together — whether their
changes add, compound or cancel — is no score's: the modes' joint motion is
computed by snapshots of every mode at once, the property taken at the
geometry they make, no cross-derivative needed
(`vibrational-averaging.md` § 2c, § 6; `engines/vibration-frames.md` § 3);
weighing one mode's score against another's is the person's.

The discussion's two scores, kept side by side and never merged:

| score | what it measures | unit |
|---|---|---|
| **electronic** — $\lvert\partial(\varepsilon - E_F)/\partial Q_\nu\rvert\cdot\sigma_\nu$ | how far the mode moves the frontier level at its thermal amplitude | meV |
| **transport** — $\tfrac12\,T''_\nu\,\sigma_\nu^2/T_0 = \langle\Delta G\rangle_\nu/G$ | the change of the conductance the mode's thermal motion causes | % |

They need not rank the modes alike, and when they disagree that is a result:
it separates a mode that modulates the molecule's orbitals from one that
modulates the interface [Galperin2007].

For a mode that stretches one contact bond with the exponential coupling of
§ 4c.3 the average is exact, not an expansion: with the bond's thermal spread
$\langle\Delta d^2\rangle = \sigma^2\,(\partial d/\partial Q)^2$, $\langle T\rangle/T_0 = \exp\bigl(2\kappa^2\langle\Delta d^2\rangle\bigr)$ — the log-normal average,
larger than $T_0$ whatever the sign of the stretch.

### 4c.5 Three frames give the curvature and the average at once — the Gauss–Hermite nodes

*The derivation in full — the thermal distribution, why a lopsided response is
what moves the average, the rule's error and its check, a mode's own set
and snapshots of every mode — is [`vibrational-averaging.md`](?doc=science/vibrational-averaging.md).*

The frames along a mode belong where they answer § 4c.4's question. For a
Gaussian distribution the $m$-point **Gauss–Hermite** rule places the frames at
$Q_j = \sqrt{2}\,\sigma\,x_j$, with weights $w_j$, and averages exactly any $T(Q)$ that is a
polynomial of degree up to $2m - 1$:

| m | the frames, in units of $\sigma$ | the weights |
|---|---|---|
| 3 | $0$, $\pm\sqrt{3} = \pm1.7321$ | $2/3$, $1/6$, $1/6$ |
| 5 | $0$, $\pm1.3556$, $\pm2.8570$ | $0.53333$, $0.22208$, $0.01126$ |
| 7 | $0$, $\pm1.1544$, $\pm2.3668$, $\pm3.7504$ | $0.45714$, $0.24012$, $0.03076$, $0.00055$ |

With three frames $\langle T\rangle \approx \tfrac23\,T_0 + \tfrac16\,(T_+ + T_-)$, which is exactly
$T_0 + \tfrac12\,T''\sigma^2$ with $T''$ the three-point difference at the step $h = \sqrt{3}\,\sigma$.
**The same three frames give the curvature and the average over the spread σ**:
the step is $h=\sqrt3\,\sigma$, and σ is set by the temperature the person
states — the junction's, or a pumped mode's effective one ([`vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5) — so the step is where the molecule actually is. Five frames check the
three, and seven the five. When two averages agree the expansion holds across
the spread; when they do not, $T(Q)$ is not a polynomial there — a resonance
crossing $E_F$ — and the average of more frames is the better answer, with
that said.

This replaces a fixed small step for the purpose — the PySCF probe's push
of 0.02 Å before 2.89.0, which the probe's nodes now replace (§ 4b.5 F). A
step chosen small measures a derivative at a point, as the force constants'
$\delta$ does, and a curvature from so small a step drowns in the SCF's
noise — the large-minus-large problem of § 4b.7 point 2, in $T$ and
$\varepsilon$ instead of the density. At the temperature the person states
the nodes are as large as the motion at that temperature makes them.

Two cautions, each **stated per frame rather than enforced**. *Soft modes:*
$\sigma$ grows as $1/\sqrt{\omega}$ and the thermal factor $\sqrt{\coth}$ adds more (× 2.9 at 50 cm⁻¹ and 298 K,
`web/spectra.md` § 4.1), so the outer frames of a torsion can stretch bonds far
past the harmonic region, where neither the mode nor the average means what it
says; each frame states its largest atomic displacement against that atom's
nearest-neighbour distance, the yardstick of `web/spectra.md` § 4.2, and
when a set is made what its straight line does to each bond is said — each
bond's straight-line stretch beyond its first-order change, against that
bond's own zero-point width
([`vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.6), in the writer's notes and the command line's and the page's
lines; the set's rows carry no bond row.
*Temperature* enters only through $\sigma$, and a zero-temperature set is the
zero-point amplitude $Q_{\mathrm{zp}}$ every mode in the result already carries
(`vibration.md` § 6.3).

### 4c.6 A screen for every mode at the cost of one transmission — the rigid-shift estimate

TranSIESTA per displaced frame is the expensive step, and the screen should
say which modes deserve it. If a mode moves the molecule-derived states
together — a rigid shift $\delta(\varepsilon - E_F) = g_\varepsilon Q$, the usual case for a mode that
changes the molecule's charge or its potential — then
$T(E; Q) \approx T_0(E - g_\varepsilon Q)$, and

$$
T''_\nu \approx g_{\varepsilon,\nu}^2\,\frac{\partial^2 T_0}{\partial E^2}\bigg\rvert_{E_F}
$$

One transmission curve at the base geometry (the transport calculation's
frame index 0, `f000`) and each mode's level-shift rate estimate every mode's curvature. The
rate comes from the electronic frames — or, if the force-constant run can write
$\partial H/\partial R$ (`vibration.md` § 5.6, level two), from first-order perturbation theory
for every mode with no extra SCF. What the estimate cannot see is exactly what
§ 4c.3 names second: a change of the coupling. So the contact modes go to
explicit frames whatever the estimate says, and every mode with both an
estimate and explicit frames reports the two side by side — the screen checked
where the check is cheapest.

The estimate also prices the DFT caveat. Semi-local DFT places the molecule's
levels too close to $E_F$ (`engines/transport.md` § 2: for Au–BDT the computed
conductance is one to two orders of magnitude above experiment), and
$\partial^2 T_0/\partial E^2$ near $E_F$ depends on exactly that distance. Evaluated at $E_F$
shifted by a stated correction, it says how far the ranking depends on the
level alignment — a sentence the ranking should carry.

### 4c.7 What is computed, cheapest first

| what | from | cost |
|---|---|---|
| **the mode's character** — each element's share of the mode's motion among the free atoms, $\sum_{k\in X} m_k\lvert L_k\rvert^2$ (the viewer's composition, `web/spectra.md` § 4.2); how much of the free atoms' motion is whole-body — the free part sliding or rocking as a unit against the held anchor, the molecule's tilt among it; how far each bond from a free atom to a held one, and each bond between elements inside the free part (Au–S), stretches at $\sigma$ | the result file alone: it already carries the free and held atoms, the elements and the geometry | nothing — derived when the result is read |
| **the charge each mode moves between the anchor and the free part**, $\partial q_{\mathrm{free}}/\partial Q_\nu$ (and per element), for every mode | the force-constant run's own displaced SCFs, if SIESTA prints the populations at each step: per free coordinate $\bigl(q(R_k + \delta) - q(R_k - \delta)\bigr) / 2\delta$, projected onto every mode — the organisation the PySCF infrared route uses for $\partial\mu/\partial R$ (§ 4b.5 D). A molecular dipole is undefined in a periodic metal (§ 4b.7); the charge on a set of atoms, by a stated partition, is not | the force-constant run's own charges, recorded at every step (§ 4a.6) — built |
| **$E_F$, $\mathrm{PDOS}_{\mathrm{free}}(E)$ and per element, the free atoms' own levels and the charges at each frame** | one periodic SCF per frame, in the force-constant run's own cell and at its settings, so the modes and the screen share one model | two SCFs per mode at three nodes, four at five, plus one base: screening **every** mode at three nodes costs $2\,(3\,n_{\mathrm{free}} - n_{\mathrm{rigid}}) + 1$ SCFs, the order of the force-constant run's own $1 + 6\,n_{\mathrm{free}}$ |
| **$T(E)$ and the open system's DOS on the free atoms** — the true widths, and whether a mode moved the level or the coupling (a Breit–Wigner fit per frame, where one resonance fits) | the transport ladder on the frame set: the device and the transmission per frame, the leads and the seed once (`engines/transport.md` § 2a.9) | one TranSIESTA device SCF per frame, for the modes the screen chose |

The discussion's staged workflow — the isolated molecule, the junction's PDOS,
TranSIESTA, the average — is this table with the isolated molecule in front:
the PySCF probe (§ 4b.5 G) on the free molecule, mapped onto the junction's
modes by the overlap of their shapes over the molecule's atoms (§ 4b.9, V1.24).

### 4c.8 What the static-frame picture assumes

What frames of a vibration assume, and what a calculation over any frames
assumes, are [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 7's, each stated by its owner beside the numbers it limits — the frame
set in its `assumptions` row, transport beside its average — never
dropped. What this chapter's route adds:

1. **The partial Hessian's clamped gold** stiffens the lowest contact
   modes; the active-region check of § 4b.6 F bounds that.
2. **The projection is the free atoms** — the extended molecule the person
   let vibrate; how much of a state or a motion is the molecule's own is its
   weight on the molecule's elements, read, never assumed.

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
the removal happens. **At $q = \Gamma$ only** *(ruled 2026-09-23)*: $n_{\mathrm{rigid}}$ is a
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
| water | O + one H | **1** | two held atoms leave one turn that moves the free hydrogen — R2 gives 2 |
| CO₂ | both O | **0** | ⚠ the table of § 3 says 1 |
| acetylene | both C | **0** | ⚠ the same trap, all four atoms on the axis |
| NH₃ | three H | 0 | three anchors not in a row pin everything |
| periodic slab or crystal | — / any | 3 / 0 | § 3.1a |
| periodic wire (one axis) | — | **4** | § 3.1a — the turn about the wire's own axis survives |
| two waters 20 Å apart | one of them | **0** | **the over-removal guard** — nothing is projected, and the free molecule keeps its six soft modes. A rule that removed them here would be committing the published error § 3.1 warns against |

Point 3 is the assertion worth having: it states the physical property rather
than the shape of the implementation, and it fails loudly on the defect this
document exists to close. **Pinned**: tier 1 in `tests/spectra/test_normal_modes.py`
(every row above, no engine); the four-molecule equivalence with PySCF and the
held-oxygen water run through the whole described road in
`tests/test_vibration_e2e.py`.

---

## 8. Why this document exists

Three derivations of one count disagree with each other and with the run; one
derivation cannot (R1). A spurious mode at +0.93 cm⁻¹ would add
**$6.4\,k_B \approx 12.7$ cal mol⁻¹ K⁻¹** of entropy — about 3.8 kcal/mol in
$-TS$ at 298 K — from a motion that is not a vibration (R4). A stationarity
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
masses, the intensities beside them would be **1823×** low.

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
  count, and the source for the stationary-point condition in § 4.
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
  Hessian that computes only the block, and reports the cost saving molbuilder
  promised before it took it (§ 8, R8).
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
