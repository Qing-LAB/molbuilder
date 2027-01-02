# Transport (conductance) — the TranSIESTA / NEGF workflow

**Role:** contract
**Domain:** engines
**Companions:** [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) (a run of points: its words, data, operations and doors); [`engines/siesta.md`](?doc=engines/siesta.md) (the base `.fdf`
emitter transport extends); [`model/structure-annotations.md`](?doc=model/structure-annotations.md)
(the region-label *vocabulary* the derivation reads);
[`science/pseudopotentials.md`](?doc=science/pseudopotentials.md) (the Au pseudo
the leads need); [`engines/overview.md`](?doc=engines/overview.md) (the shared
engine contract); [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
(the motion toolkit — what makes a vibration's frame sets, which a
calculation here cites).

**Sub-documents** — each a subject of its own; this chapter keeps the rules
and points at each where its subject comes up:

- [`engines/transport-physics.md`](?doc=engines/transport-physics.md) — the physics in one page, and a junction
  worked by hand, matrix by matrix — a guide, and the example notebook's
  contract (this chapter's § 1.3 and § 2 point to it);
- [`engines/transport-results.md`](?doc=engines/transport-results.md) — what the results are: the record, the
  report, a point's digest, the frame dimension, the data file and its export,
  the device's charges (this chapter's § 2a.12);
- [`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) — a calculation that reuses a finished one
  (this chapter's § 2a.16);
- [`engines/transport-tab.md`](?doc=engines/transport-tab.md) — the Transport tab, the parameter surface (this
  chapter's § 3.8);
- [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md) — reading the results in
  Python (a guide).

> Transport is a **different KIND of job** — one answer assembled from pieces
> ([`execution/architecture.md`](?doc=execution/architecture.md) § 0) — given
> its own representation rather than bent into a ladder.

This is how molbuilder computes **electron transport** (conductance) through a
molecular junction — e.g. a single benzene-1,4-dithiol molecule bridging two gold
electrodes (Au–BDT–Au). It uses **TranSIESTA**, SIESTA's transport engine, which
solves the open-boundary problem with the **NEGF** method (non-equilibrium Green's
function).

**How to read this family.** *New to NEGF:* § 0 — what the calculation is and
why it takes five stages; if you read one section, read that one. *To run
one:* § 0, then § 1.1 (the procedure end to end), and § 3 (the command line)
or [`engines/transport-tab.md`](?doc=engines/transport-tab.md) (the page); its
results are [`engines/transport-results.md`](?doc=engines/transport-results.md),
and in Python [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md).
*To understand the physics:* [`engines/transport-physics.md`](?doc=engines/transport-physics.md).
*To change it:* § 2a (which stage owns which setting), § 4 (the region
labels), § 5 (the invariants), § 6 (the decks and the data flow).

> **The design is § 2a, *The parameter map*** *(agreed 2026-09-16)*: what each stage decides,
> what it binds downstream, how strongly each consistency rule can be
> guaranteed, the directory structure, and the full parameter map. Read it
> before changing a parameter's home or adding one.

**Vocabulary.** The words this chapter uses in its own sense. Words used across
the project are in [`README.md`](?doc=README.md), *Words this repository uses
in a specific way*; science terms (DFT, SCF, k-point, pseudopotential) in
[`science/overview.md`](?doc=science/overview.md) § 8.

| word | what it means here |
|---|---|
| **scattering region** | the molecule and its contact atoms, between the two leads |
| **electrode** / **lead** | semi-infinite bulk metal on either side of the scattering region |
| **NEGF** | non-equilibrium Green's functions: the method that solves the open junction, with the leads coupled into the device |
| **self-energy** Σ | how NEGF couples a lead into the device: energy-dependent, built from the *pristine bulk* lead |
| $g_L$ | the surface Green's function of a lead: how an electron at the lead's surface spreads into the half-infinite metal behind it (always written with its subscript) |
| **$T(E, V)$** | the transmission — the probability an electron of energy $E$ crosses, when the junction is held at bias $V$. A calculation computes a **slice at one $V$**, so a single-bias run yields $T(E)$ and a bias sweep yields the family (§ 2a.10) |
| **$E_F$** | the **Fermi level** — the energy that separates filled from empty states, and the reference energy for conductance |
| **chemical potential $\mu$** | the energy a lead's electron reservoir is filled up to; a bias offsets $\mu_L$ against $\mu_R$ |
| **$G_0 = 2e^2/h$** | the conductance quantum; the zero-bias conductance is $G = G_0 \cdot T(E_F)$ |
| **`.TSHS`** | the file a lead run writes: its Hamiltonian H and overlap S |
| **TBtrans** | the post-processor that turns the device solution into $T(E)$ |
| **citation** | molbuilder's word for *the finished calculation a new one starts from* — here, the completed relaxation that produced the optimised junction; what can be cited, and what each brings, is § 3.1 |

---

## 0. Orientation — what this calculation is, before any keyword

*(For a reader who has not done NEGF before. If you only read one section, read this one.)*

### 0.1 Why one run cannot do it

You want one number: how much current crosses the molecule. An ordinary DFT
run cannot give it, because an ordinary run needs a **closed** box — a finite
list of atoms with nothing outside. A junction is **open**: electrons arrive
from one gold wire and leave through the other, indefinitely.

```mermaid
flowchart LR
    subgraph L["LEFT ELECTRODE — semi-infinite bulk Au"]
        direction LR
        LI["… ● ● ● ●"]
    end
    subgraph D["BRIDGE — the molecule + its contact atoms"]
        DI["S—C₆H₄—S"]
    end
    subgraph R["RIGHT ELECTRODE — semi-infinite bulk Au"]
        direction LR
        RI["● ● ● ● …"]
    end
    L -->|"Σ_L : and so on, forever"| D
    D -->|"Σ_R : and so on, forever"| R
```

The trick is not to simulate infinite wire. You compute a small piece of
**pure bulk gold** once, and from it build a mathematical object — the
**self-energy** Σ — which says *"past this edge, more of the same, forever."*
The junction is then solved as a finite problem with two Σ attached.

That is why the workflow is five stages and not one.

```mermaid
flowchart TD
    S1["1 · seed<br/>a first density to start from"]
    S2["2 · electrode_L<br/>bulk Au, PERIODIC along the wire<br/>writes .TSHS"]
    S3["3 · electrode_R<br/>the same, other side<br/>writes .TSHS"]
    S4["4 · device<br/>the junction + both Σ<br/>NEGF, self-consistent"]
    S5["5 · transmission<br/>TBtrans reads the converged result<br/>→ T(E), I–V"]
    S1 -->|".DM — a start"| S4
    S2 -. "Σ_L" .-> S4
    S3 -. "Σ_R" .-> S4
    S4 --> S5
```

**You never build a lead by hand.** You label atoms `L-electrode` /
`R-electrode` on the Molbuilder tab; stages 2 and 3 are *derived* from those
labels (§ 4). This is the design decision the rest of the feature rests on.
Each lead's files carry its own name, `<label>_L-electrode` /
`<label>_R-electrode` — deck, output and the engine's files alike — the name
the device deck reads its `.TSHS` by
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.1 rule 2).

### 0.2 The k-point grids — what each stage samples, and why

*(The user, 2026-10-13: "a thorough investigation ... with literature/manual/document review"; "the transport document (.md) and the side panel ... thoroughly updated to include the kgrid discussion and citation to paper and source code". Every line number below is SIESTA 5.4.2's — `Src/` for TranSIESTA, `Util/TS/TBtrans/` for tbtrans — read on this machine on 2026-10-13; every paper is in `science/references.bib`, checked against Crossref.)*

**What a k-point is.** A crystal repeats one cell over and over, and the waves
of its electrons repeat with it: from one copy of the cell to the next, a wave
comes back the same apart from a phase shift. Each possible shift belongs to
one wavevector k, and a **k-point** is one such k. The k-points that give
different shifts fill the Brillouin zone, whose length along a direction is
inversely proportional to the cell's length along it ($2\pi/a$ for a cell of
length $a$): a short cell has a long zone, and a long cell a short one. A
calculation cannot treat every k, so it samples a regular **k-point grid** — a
count along each direction (Monkhorst–Pack), a 4 × 4 × 1 k-point grid for
example, placed by a **grid offset** (§ 0.3a) — and averages over it. More
points are more accurate, and slower. Along a direction in which the cell does
not repeat there is nothing to sample, and one point is exact. *(This document
says "k-point grid", never "mesh": in SIESTA the mesh is the real-space grid
set by `MeshCutoff`.)*

**The three directions.** **x and y** span the plane of the electrodes: the
electrodes are infinite metal surfaces, so the junction's cell repeats
sideways in that plane, one molecule in each copy, and every stage samples it
with a few k-points — *in the electrode plane (x, y)*. **z** is the transport
direction, the one the current flows along — *along z*. The device does not
repeat along z: it is the one piece between two semi-infinite leads. A lead on
its own is bulk metal, and along z it is a crystal like any other. Every
surface names a grid's direction this way — *in the electrode plane (x, y)* or
*along z* — and never says *across*, which in transport reads as "from one
lead to the other".

**The three k-point settings**, each set in one place:

1. **the shared k-point grid** (`kgrid`, on the shared panel) — in the
   electrode plane; one value, used by the seed, both leads and the device;
2. **the leads' k-points along z** (`electrode_kz`, on each lead's tab) — a
   count, not a grid: how many k-points each lead's run takes along z;
3. **the transmission k-point grid** (`tbt_k_grid`, on the transmission's
   tab) — in the electrode plane, used by tbtrans for T(E) alone.

Along z, every stage but the leads takes one k-point, which is fixed rather
than set (I8).

**What each stage samples:**

| stage | program | in the electrode plane (x, y) | along z | what those k-points decide | what the engine does with them |
|---|---|---|---|---|---|
| **seed** | SIESTA | the shared k-point grid, `kgrid` | **1** | a starting density for the device — never part of its answer | a plain periodic run: it samples the grid as written |
| **each lead** | SIESTA, `TS.HS.Save` | the shared k-point grid — it **must** be the device's | **`electrode_kz`**, 100 (warned below 50 and above 200; refused only at 0, which samples nothing) | the lead's density, Hamiltonian, overlap and Fermi level, saved in its `.TSHS` | TranSIESTA compares the lead's grid and offset with the device's and stops on a mismatch (`ts_electrode.F90:1188–1235`); it warns only when a lead has fewer than 20 k-points along z (`:1193–1199`) |
| **device** | TranSIESTA | the shared k-point grid | **1**, offset 0 | the junction's density and Hamiltonian, at each bias | sets z to one k-point with offset 0 whatever the deck says, without a message (`ts_kpoint_scf.F90:87–92`) |
| **transmission** | tbtrans | the transmission k-point grid, **`tbt_k_grid`** — its own; left blank, three times the shared grid | **1** | T(E) | rebuilds each lead's self-energy at its own k-points (`tbt_init.F90:208–210`), does not compare its grid with the shared one (`m_tbt_options.F90:694–695`), sets z to one k-point (`m_tbt_kpoint.F90:411–422`) |

**What each stage hands the next, and where each grid enters:**

```mermaid
flowchart TD
    KG["the shared k-point grid, kgrid<br/>in the electrode plane (x, y)<br/>one value, on the shared panel"]
    KZ["the leads' k-points along z, electrode_kz<br/>100, warned outside 50–200"]
    TK["the transmission k-point grid, tbt_k_grid<br/>in the electrode plane (x, y)<br/>left blank: three times kgrid"]
    SEED["1 · seed — SIESTA, periodic<br/>samples kgrid × 1"]
    LEAD["2, 3 · each lead — SIESTA, bulk metal<br/>samples kgrid × electrode_kz"]
    LH["the lead's .TSHS<br/>H(R), S(R) and its Fermi level E_F"]
    SE["Σ_L, Σ_R at each energy E<br/>and each k-point in the electrode plane<br/>the endless lead summed exactly (Lopez Sancho)<br/>from H − (E_F − μ)·S: the lead's own E_F placed at its μ"]
    DEV["4 · device — TranSIESTA, NEGF<br/>samples kgrid × 1, z forced to 1<br/>G = [E·S − H − Σ_L − Σ_R]⁻¹"]
    DH["the device's .TS.HSX<br/>its converged H(R), S(R), per bias"]
    TB["5 · transmission — tbtrans<br/>samples tbt_k_grid × 1, z forced to 1<br/>Σ rebuilt at its own k-points"]
    T["T(E) = Σ over k of w_k · Tr[Γ_L G Γ_R G†]"]
    KG --> SEED
    KG --> LEAD
    KG --> DEV
    KZ --> LEAD
    KG -. "three times, when left blank" .-> TK
    TK --> TB
    SEED -->|".DM — only a starting point"| DEV
    LEAD --> LH
    LH -->|"its grid checked equal to the device's"| SE
    SE --> DEV
    DEV --> DH
    DH --> TB
    LH -->|"again, at tbtrans's own k-points"| TB
    TB --> T
```

#### Why the seed, both leads and the device share one k-point grid in the electrode plane

The device treats each lead's Hamiltonian as the bulk metal of its own
electrode region. The **self-energy** — a correction that stands in for the
endless lead beyond the cell (§ 0.1) — says *"more of this lead, forever"*,
and it attaches the right metal only if the lead's run and the device's
electrode block describe the same metal. They come from two separate SCF runs,
and a run's density — and so its Hamiltonian — depends on which k-points it
sampled in the electrode plane. Sampled on the same grid, the lead's bulk
continues the device's electrode block seamlessly. Sampled on different
grids, the self-energy attaches a slightly different metal; the result is a
spurious step in the potential at the boundary, and no error message.
TranSIESTA does not leave this to chance: it reads each lead's grid and offset
from its `.TSHS` and compares them with the device's — the counts in the
electrode plane must be equal (times any Bloch expansion, which repeats a
smaller lead cell to fill the electrode block), and the offsets equal **on all
three axes, z included** — and it stops with *"found incompatible k-grids"*
(`ts_electrode.F90:1188–1235`; the `TS.Elec.<>.check-kgrid` option, on by
default). The manual: TranSIESTA "requires that the device and electrode k
samplings are commensurate", and "the scattering region forces the
electrodes to use equivalent k points" [`SiestaManual542`]; the developer:
"Yes, they should be the same" [`Papior2019`]. molbuilder never
Bloch-expands a lead — each lead is the device's electrode block atom for atom
(I10) — so *commensurate* means *equal*, and one value, `kgrid`, holds it for
all four runs by construction (I7).

#### Why each lead takes many k-points along z — what they decide, and what they do not

A lead's run is an ordinary periodic SCF of bulk metal, and along z it is a
crystal like any other. The device, by contrast, never samples z: it attaches
each lead through a self-energy, built at each energy and at each k-point in
the electrode plane (written $k_\parallel$ below) from two real-space blocks of the
lead — $H_{00}$, one lead cell, and $H_{01}$, its coupling to the next cell along z
(`ts_electrode.F90:1859–1903`) —

$$
\Sigma_L(E, k_\parallel) = (z \cdot S_{10} - H_{10}) \cdot g_L(E, k_\parallel) \cdot (z \cdot S_{01} - H_{01}), \qquad z = E + i\eta
$$

with the surface Green's function $g_L$ of the endless lead — how an electron at
the lead's surface spreads into the half-infinite metal behind it — summed
**exactly** by the Lopez Sancho iteration [`LopezSancho1985`] (TranSIESTA
prints its name as it starts, `m_ts_electrode.F90:945`), and the z component
of k set to zero (`ts_electrode.F90:1496–1507`; [`Brandbyge2002`]). **No
k-point along z enters Σ.** What does enter is the lead's Hamiltonian, and its
Fermi level: before the iteration TranSIESTA shifts each lead's blocks by that
lead's own Fermi level $E_F$ less the lead's chemical potential $\mu$
($H_{00} - (E_F - \mu) \cdot S_{00}$, `m_ts_electrode.F90:1462, 1503`), so the lead's $E_F$
sits at its $\mu = \pm V/2$ — at 0 V, $\mu = 0$ and the shift is $E_F$ itself.
Both come from the lead's own SCF, a bulk-metal calculation whose density,
bands and Fermi level converge only with many k-points along z. The reason is
the cell's length: a thin lead cell (three Au(111) layers are ≈ 7 Å) has a
long Brillouin zone along z, and a few points sample it coarsely — the
metal's bands are then seen at too few places, and the Fermi level that comes
out is off. So `electrode_kz` does not smooth the self-energy; **it decides
the Hamiltonian and the energy reference the self-energy is made of.** With
too few points, every Σ — and so every T(E) — is built on a slightly wrong
lead, shifted in energy, and nothing reports an error. (How smooth Σ is as a
function of energy is set by the broadening, `ts_elecs_eta_ev`, and by the
grid in the electrode plane — not by this count.)

The manual: "If in doubt, use 100 k-points along the semi-infinite direction"
(Electrodes), and "at least >50 should easily be reachable" (Convergence)
[`SiestaManual542`]; the developer: "much simpler to just use a very high
number (like 100)" [`Papior2019`]. TranSIESTA's own warning comes only below 20
(`ts_electrode.F90:1193–1199`). molbuilder starts at **100**, warns below
**50** — the manual's floor — and above **200**, and refuses only 0, which
samples nothing (`electrode_kz`'s `range`, `[50, 200]`, and `above`). The cost is small: only the two lead runs grow with this count, and
a lead is a small cell. **To check it**, run the leads again at a higher count
and compare each lead's Fermi level with the one before: settled, it stays
put. Nothing in molbuilder compares two counts for you. The Results tab shows
both leads' Fermi levels, each as its run computed it, and judges neither.

#### Why one k-point along z on the device — and on the seed

On the device, z is the open direction: the leads' self-energies stand in for
everything beyond the cell, so nothing periodic is left to sample along z,
and one k-point there is exact. TranSIESTA sets one point with zero offset
there whatever the deck says, without a message (`ts_kpoint_scf.F90:87–92` —
for two leads along one cell vector and the ramp Poisson solution, which is
molbuilder's shape); the manual asks the same of any TranSIESTA grid: "Always
take care to use only 1 k point along non-periodic lattice vectors"
[`SiestaManual542`]. molbuilder writes the 1 in the deck itself rather than
relying on the engine to force it, so the deck says what runs (I8).

The seed is a different kind of run: a plain periodic SIESTA calculation of
the whole junction, so along z it does repeat and could be sampled. It takes
one point for two reasons. Its cell is long along z — the molecule and several
gold layers on each side — and a long cell has a short Brillouin zone along
z, so few points are needed there. And its density is only the device's
starting point: the device's NEGF cycle converges to its own answer from it,
so a rougher start costs iterations, not accuracy. The developer: "Sometimes it
can work better to have k-points along the semi-infinite direction for the
device. Other times not so much. In any case 1 along the semi-infinite
direction in the device is fine" [`Papior2019`].

#### Why the transmission has its own, finer k-point grid in the electrode plane

T(E) is the average, over the k-points $k_\parallel$ in the electrode plane, of the
transmission at each one,

$$
T(E) = \sum_{k_\parallel} w_{k_\parallel} \cdot \mathrm{Tr}\left[ \Gamma_L(E,k_\parallel)\, G(E,k_\parallel)\, \Gamma_R(E,k_\parallel)\, G^\dagger(E,k_\parallel) \right]
$$

and it varies far more sharply from one k-point to the next than the density
does. The density adds up every filled state, which smooths it; T(E) at one
energy picks out the states at that energy alone, and the leads' band edges
(van Hove singularities, where the number of states per energy changes
abruptly) put sharp features into it. A coarse grid shows those features as
strong, unphysical peaks [`Thygesen2005`]. The manual: "Importantly(!) the
k-point sampling need typically be much higher in a tbtrans calculation to
achieve a converged transmission function" [`SiestaManual542`].

A different grid is allowed because tbtrans does not reuse the device's
self-energies: it rebuilds each lead's self-energy at its own k-points from
the lead's `.TSHS` (`tbt_init.F90:208–210`, the same Σ builder), and
evaluates the device's stored real-space H and S at those k-points too. It
checks no relation between its grid and the shared one — its lead check is
called without a k-point grid (`m_tbt_options.F90:694–695`), although the
tbtrans manual says it checks one. It sets one k-point along z
(`m_tbt_kpoint.F90:416`, *"We MUST kill all k-points in this direction"*). So
the transmission k-point grid is an item of its own, `tbt_k_grid`, and raising
it re-runs the transmission alone — no SCF stage runs again.

The deck writer follows two engine facts about how tbtrans reads its grid.
First, tbtrans reads `TBT.k` (a list `[N1 N2 1]` or a block) before
`TBT.kgrid.MonkhorstPack` and before the deck's `kgrid_Monkhorst_Pack`, and
never reads `TS.kgrid.*` (`m_tbt_kpoint.F90:776–812`) — so `TBT.k` is always
written, and it is the grid tbtrans uses. Second, a block row is read only
when it carries the offset column: a row of three counts is skipped without a
message, and T(E) is then computed at Γ alone — the single point $k = 0$
(`m_tbt_kpoint.F90:340–342`) — so the offset column is always written
(`kmesh.write`). *(The manual's Convergence item prints "$N_k^{\mathrm{TS}} \ge N_k^{\mathrm{tbtrans}}$"
right after "much denser"; the inequality contradicts the sentence it ends and
is read as a typo.)*

**A finer transmission k-point grid cannot rescue a shared k-point grid that is
too coarse.** The shared grid decides the device's Hamiltonian; if that
Hamiltonian is wrong, evaluating it at more k-points does not make it right.
Settle the shared grid first.

### 0.3 Setting them up — the order, and how each is checked

The manual's procedure: converge the leads first; use their parameters for the
device and converge those too — "an iterative process since the scattering
region forces the electrodes to use equivalent k points" — and then converge
tbtrans's k-points [`SiestaManual542`]. In molbuilder's terms, one value at a
time:

1. **The shared k-point grid** (`kgrid`, on the shared panel) starts as the
   cited relaxation's (§ 3.1). It is converged for the leads and the device
   together, because they must use the same one: raise each count in the
   electrode plane about 1.5×, run the leads and the device again, and it is
   settled when the leads' Fermi level and the device's T(E_F) stay put.
   Changing it re-runs every SCF stage, since all four use it.
2. **The leads' k-points along z** (`electrode_kz`): keep 100. Raising it must
   not move a lead's Fermi level; if it does, the lead was not converged.
3. **The transmission k-point grid** (`tbt_k_grid`): run the transmission at
   its starting grid — left blank, three times the shared grid — then again
   with each count about 1.5× larger (12 → 18), and lay the two T(E) curves
   over each other. It is settled when T(E_F) moves by less than about 1 % and
   no peak moves; a peak that moves or vanishes when the grid changes comes
   from the sampling, not from the junction. That is the developer's method —
   compare the k-averaged T(E) of several grids — and once settled, one grid
   serves every voltage, so the points of a bias sweep are compared on the
   same sampling [`Papior2019`]. Raising it re-runs the transmission alone.
   Once set, it is the person's and stays as set; it is warned if it falls
   below the shared grid (§ 0.3b).

**What it costs.** Each stage's run time grows with the number of k-points it
computes. Time reversal makes k and −k equivalent (on by default in both
programs; `TBT.Symmetry.TimeReversal`), and both lay the grid out with one
routine (`find_kgrid.F`): one half of it is kept — a half-space through Γ,
both its boundary planes — and a point is then dropped where its negative is
already kept (`trim_kpoint_list`), the two compared component by component
modulo 1. Every run's output says both numbers: *Kpoints in: … Kpoints
trimmed: …*. What differs is the units the routine is handed:

- **SIESTA and TranSIESTA** — the seed, the leads, the device — hand it the
  cell itself, so the points it compares are in inverse bohr, where modulo 1
  is the exact negative: points that are each other's negatives only across
  the zone's edge both stay. A Γ-centred $N \times N$ grid is
  $N^2/2 + N/2 + 1$ points for an even $N$ and $(N^2 + 1)/2$ for an odd one
  — 4 × 4 is 11, 5 × 5 is 13, 20 × 20 is 211; with the offset ½, $N^2/2$ and
  $N(N + 1)/2$ — 4 × 4 is 8, 5 × 5 is 15. SIESTA's own reference output for graphene at 20 × 20, Γ-centred, reads
  *Kpoints in: 220 . Kpoints trimmed: 211*
  (`Tests/17.Wannier90/Reference/graphene_w90.out`), as the rule gives; the
  count is `transport.gf_files.k_points_time_reversed`, which sizes the
  leads' Green's-function files (§ 2a.11).
- **tbtrans** hands it the grid in reciprocal-lattice units (a cell of
  $2\pi$ times the identity, `m_tbt_kpoint.F90`), where modulo 1 also pairs
  the points across the zone's edge: an even $N \times N$ grid is
  $(N^2 + 4)/2$ points Γ-centred — 12 × 12 is 74, 18 × 18 is 164, 30 × 30 is
  452 — and $N^2/2$ with the offset ½; an odd one is $(N^2 + 1)/2$ at either
  offset.

A lead's 100 k-points along z cost the lead runs alone; the device's cost is its
k-points in the electrode plane times its contour's energy points, every SCF
cycle and every bias; tbtrans's is its k-points in the electrode plane times
the energy window's points, once.

### 0.3a The grid offset — where the k-points sit *(user, 2026-09-29)*

`kgrid_displacement` shifts the k-point grid away from Γ (the point $k = 0$),
one value per axis, in units of one grid spacing: `0` is Γ-centred — Γ is one
of the points — and `0.5` is the classic Monkhorst–Pack shift, every point
moved half a spacing. In a transport calculation it acts in the electrode
plane only, and its value is one fact shared by every stage.

**Along z it does nothing.** On the device and the transmission the leads'
self-energies take the place of a sum over k-points along z, so both engines
use a single k-point there with zero offset, whatever the deck says —
TranSIESTA in `ts_kpoint_scf.F90` (`process_k_cell_displ`), tbtrans in
`m_tbt_kpoint.F90` (the transport direction's `displ` set to 0).

**In the electrode plane, the offset chooses where every stage's k-points sit
— and so where T(E) is sampled.** T(E) is the average of the transmission at
each k-point in the electrode plane (§ 0.2), and the offset only moves those
points. At `0` the grid contains Γ. At `0.5` every point moves half a spacing:
on an **even** count that avoids both Γ and the edge of the Brillouin zone —
the Monkhorst–Pack grid — and on an **odd** count it trades Γ for the zone's
edge. The even-or-odd rule is about the **number of k-points** along the axis,
never the number of atoms in the cell.

**Where the atom count does enter: a supercell folds k-points onto Γ.** A
supercell in the electrode plane made of $n \times n$ primitive cells folds k-points
of the primitive cell's Brillouin zone onto its own Γ — a 3 × 3 Au(111) cell
folds the primitive cell's K point there — so
the states at Γ include these folded copies, which are degenerate. That is not
a numerical hazard for NEGF: the Green's function at Γ is as well-defined as
anywhere, the broadening takes care of degeneracies, and the device region is
not filled level by level. It matters for a material with a special point
there — graphene's Dirac point lands on Γ in a $3n \times 3n$ cell, so whether a
coarse grid contains Γ changes T near E_F a great deal. Converge the grid in
the electrode plane until T(E) and the conductance G stop changing; for gold
it is benign.

**On a hexagonal cell, keep it Γ-centred.** An offset of `0.5` does not respect
a hexagonal lattice's six-fold symmetry, so the k-points fall unevenly. SIESTA
folds only k with −k (`find_kgrid.F`; no spatial symmetry is used), so nothing
is computed wrong — the sampling is less balanced and converges more slowly.
The usual choice for a hexagonal cell, an Au(111) junction among them, is `0`.

**One offset for every stage — and the engine checks it.** TranSIESTA compares
each lead's grid and offset, read from its `.TSHS`, with the device's — the
offset on all three axes, z included, which is why a lead's offset along z is
0 as the device's is — and stops on *"found incompatible k-grids"*
(`ts_electrode.F90:1188–1235`, the `TS.Elec.<>.check-kgrid` option, on by
default); the manual asks for the same parameters in the electrode and the
device calculations, except the lead's own count along its semi-infinite
direction [`SiestaManual542`]. tbtrans takes `TBT.k` as a list —
`TBT.k [3 3 1]`, counts only, no offset — or as a block, which carries one
(`m_tbt_kpoint.F90`, `read_kgrid`).

**What molbuilder does** *(user, 2026-09-29)*. The offset is a `citation` item: `molbuilder describe`
carries the cited run's offset into the template beside its grid — from the
cited deck's own block, or the recorded contract's `kgrid_displacement` — and
every stage writes it through the one writer
([`engines/siesta.md`](?doc=engines/siesta.md) § 6.1), with the offset along z `0` as
both engines use it, and with the transmission's `TBT.k` always in its block
form, which carries it (§ 6.1b).

### 0.3b How dense each grid starts, and the warnings — chosen with the literature *(user, 2026-10-09; 2026-10-13)*

*(User, 2026-10-09: "You should give me your recommendation of these
questions based on scientific justification ... do a literature background
search"; then "I agree with your choice of these parameters". Then, 2026-10-13,
read against the SIESTA 5.4.2 manual and source — the lead's floor at the
manual's, the transmission's start by its rule, the warning on a transmission
grid coarser than the shared one — the user: "yes to A, B and C".)*

| the setting | starts at | why | the literature and the engine |
|---|---|---|---|
| **the leads' k-points along z** — `electrode_kz`, on each lead's tab | **100**; warned below **50** and above **200**, the catalogue's recommended range; 0 refused, which samples nothing | It decides the lead's Hamiltonian and Fermi level, which every self-energy is built from and aligned to (§ 0.2). What matters is the number of k-points times the lead cell's length along z: a three-layer Au(111) lead (≈ 7 Å) with 100 points is sampled as finely as one point on a cell ≈ 700 Å long, far beyond what bulk gold needs. That makes 100 a safe default, and only the lead runs pay for it | "If in doubt, use 100 k-points along the semi-infinite direction"; "at least >50 should easily be reachable" [`SiestaManual542`]; "much simpler to just use a very high number (like 100)" [`Papior2019`]; TranSIESTA's own warning is below 20 (`ts_electrode.F90:1193–1199`) |
| **the shared k-point grid in the electrode plane** — `kgrid`, on the shared panel | the cited run's (§ 3.1) | One grid for the seed, both leads and the device: the device uses each lead as the bulk metal of its own electrode region, so both must be sampled on the same k-points (§ 0.2) | the leads' and the device's grids "should be the same" [`Papior2019`]; TranSIESTA stops if they differ (`ts_electrode.F90:1235`); a 4 × 4 grid converged the benchmark junctions' conductance to a few per cent [`Strange2008`] |
| **the transmission k-point grid in the electrode plane** — `tbt_k_grid`, on the transmission's tab | **left blank: three times the shared grid's count along each direction it samples with more than one point** (4 4 1 → 12 12 1) ¹ | T(E) has sharp structure from the leads' bands that the density does not have, so it needs more k-points — and a finer grid for it re-runs no SCF stage. **Three is molbuilder's starting point, not a converged answer** ² | "the k-point sampling need typically be much higher in a tbtrans calculation" [`SiestaManual542`]; more sources ³ |

¹ Worked out when the deck is written (`kmesh.transmission_start`, asked by
`kmesh.mesh_for`), so it follows the shared grid; a count of one stays one;
z is 1.

² No source gives a factor. Three times a typical shared grid (3 × 3 to
5 × 5) lands at or above the grids published gold–benzenedithiol junctions
converged at, for about a quarter to a thirtieth of the cost of the
30 × 30–50 × 50 sometimes quoted (by § 0.3's count of the k-points computed:
9 × 9 to 15 × 15 is 41 to 113, against 452 to 1252). The person converges it
(§ 0.3).

³ Sparse sampling in the electrode plane gives strong, unphysical features in
T(E), from the leads' van Hove singularities [`Thygesen2005`];
benzenedithiol between Au(111) leads of a 3 × 3 cross-section: Γ alone
"fluctuates very much compared to the converged result", 8 irreducible
k-points used [`Thygesen2005b`]; 4 × 4 converged to a few per cent
[`Strange2008`]; graphene, whose density of states vanishes at E_F, needs far
more — the worst case [`Falkenberg2015`]; converge by comparing the
k-averaged T(E) of several grids, and use one transmission grid for every
bias [`Papior2019`].

**Four warnings, never refusals.** The first three are the one k-point
check's (`kmesh.check`), said by prep's settings gate on every stage's deck,
and also when the Transport tab describes the calculation, on each stage's
grid as the description resolves it (`transport/deck.ladder_mesh_findings`):
a finding on the shared grid is shown once, beside the shared panel's
control, and a finding on the transmission grid on the transmission's tab.
The fourth is `electrode_kz`'s recommended range in the catalogue,
`[50, 200]`, warned as every item's range is: by the settings gate on each
lead's deck (`validation/metadata.py`) and by the description's own check on
a lead's value (`validation/task.py`, `_values_in_range`), both through
`metadata.outside_range`.

| warning | why | the literature |
|---|---|---|
| **one k-point along a direction the electrodes repeat in** — the shared grid, or a transmission grid the person set, at 1 along x or y while the structure repeats there ⁴ | A single k-point in the electrode plane treats every sideways copy of the cell as in phase, so the metal's bands are seen at one place only. The warning's words name the remedy: the benchmark used 4 × 4 for a cell about 9 Å wide | with Γ alone, "a (unphysical) peak at the Fermi level" (an H₂ junction), and the conductance of benzenedithiol between gold raised from 0.24 to 0.37 G₀ [`Strange2008`]; more sources ⁵ |
| **a transmission grid the person set coarser than the shared grid** along x or y | T(E) needs at least the k-points the density was converged on, and usually many more; most likely the shared grid was raised and the transmission's was left behind. A transmission grid left blank is three times the shared grid and is never coarser | tbtrans's sampling "should generally be much denser" [`SiestaManual542`] |
| **a transmission grid the person set above the Γ point while the shared grid is Γ alone** | A device run at Γ alone saves a Hamiltonian that works only at $k = 0$: tbtrans then stops as it starts, or on some grids runs on with an invalid T(E) — the cases and the two ways on are below. Warned, never refused | the engine's own check, on the grid's first point; tbtrans's message names SIESTA's `ForceAuxCell`, which molbuilder does not write |
| **the leads' k-points along z outside 50–200** | outside the item's recommended range. Below 50 is under the manual's floor — a floor, not a proof of convergence: only raising the count and seeing the lead's Fermi level stay put shows it has settled. Above 200 the two lead runs cost more | "at least >50 should easily be reachable" [`SiestaManual542`] |

⁴ Never said for a direction that does not repeat (a chain or a wire in a box,
where one point is exact); one point is a legitimate quick first test.

⁵ The Γ-only error dominates the error from the cell's periodic images in a
3 × 3 supercell [`Thygesen2005`]; with TranSIESTA on an Au(111) junction the
conductance was "more sensitive to the reciprocal-space sampling grid than the
quality of the basis set", moving by up to a factor of five over the
parameters tried [`Hoft2007`].

**One more finding on these grids is said as information, not as a warning.**
On the seed, the leads and the device, a count above 1 along an axis of the
electrode plane where the junction does not repeat, while it repeats along the
other (a stripe): TranSIESTA stops the device on it (*found incompatible
k-grids*) after the seed and both leads have run. It is said at the seed's
prep, and the deck is written as set
([`engines/siesta.md`](?doc=engines/siesta.md) § 6.1; `kmesh.check`).

**The Γ-device warning, by example.** Two settings meet here: `kgrid`, the
shared k-point grid of the seed, the leads and the device (the shared panel),
and `tbt_k_grid`, the transmission's (its tab; left blank, three times
`kgrid` along each direction `kgrid` samples with more than one point, a 1
staying 1). With `kgrid = 1 1 1` the device is computed at one k-point only,
and SIESTA saves its Hamiltonian in a compact form that is exact there and
works nowhere else; a `tbt_k_grid` above 1 asks tbtrans for T(E) at several
k-points, which that form cannot give. What tbtrans does then is decided by
its grid's first k-point alone: its test reads that one point
(`m_tbt_kpoint.F90`, `setup_kpoint_grid`) and stops the run only when it is
not $k = 0$, with *"Transiesta calculation was a Gamma calculation while you
request transmission k-points"* (`tbt_init.F90:166–171`; measured on the
road's junction, 2026-10-16). The grid starts at $k = 0$ whenever a count in
the electrode plane is 1 or 2 — 2 × 2, 1 × N, N × 1, 2 × N, N × 2 — because
the lowest index along an axis is $-\lfloor (n-1)/2 \rfloor$ and time reversal
starts one axis at 0 (`find_kgrid.F`, with no offset; with
`kgrid_displacement` 0.5 no point is $k = 0$); tbtrans stops only when both
counts are 3 or more. So tbtrans either stops as it starts, before it
computes anything, and only the transmission's launch fails — or, on a grid
whose first point is $k = 0$, runs on, giving every k-point the $k = 0$
Hamiltonian, and writes a T(E) that is invalid:

| `kgrid` | `tbt_k_grid` | what happens |
|---|---|---|
| `4 4 1` | blank | runs; tbtrans uses `12 12 1` |
| `4 4 1` | `12 12 1` | runs |
| `1 1 1` | blank, or `1 1 1` | runs, at one k-point (the one-point warning) |
| `1 4 1` | `4 4 1` | runs: the device samples more than one k-point, so its Hamiltonian is saved whole |
| **`1 1 1`** | **above 1, both counts in the electrode plane 3 or more, e.g. `4 4 1`** | **prep warns; tbtrans stops as it starts** |
| **`1 1 1`** | **above 1, a count of 1 or 2 along x or y: `2 2 1`, `1 4 1`, `4 2 1`** | **prep warns; tbtrans runs on with the $k = 0$ Hamiltonian at every k-point, and its T(E) is invalid** |

So it is said only of a transmission grid set by hand above 1 on a
calculation whose shared grid is `1 1 1` — a quick test on a small junction,
or a grid copied from a larger calculation; a blank `tbt_k_grid` never meets
it. It is warned, never refused — what to do is the person's *(user,
2026-10-17; 2026-10-20: "warn, worded truly")* — and the warning's words say
both outcomes and name both ways on. **The two ways on, the person's:** raise
`kgrid` in the electrode plane (x, y) — sampling the shared grid there and
running the seed, both leads and the device again, then the transmission — or
leave `tbt_k_grid` blank or `1 1 1`, the transmission at one k-point. *(tbtrans's own
message points at SIESTA's `ForceAuxCell`, which keeps the whole form even
at one k-point; molbuilder does not offer it — a device converged at one
k-point is a weak start for a transmission sampled on many, § 0.2, and
neither way needs it.)*

**Where each lives:** `electrode_kz`'s value and range in the catalogue; the
three-times rule in `kmesh.transmission_start`, applied by `kmesh.mesh_for`
to a blank `tbt_k_grid` and named in the deck's provenance block by the
item's own words for its blank (its catalogue `null_label`,
`resolve._blank_words`); the first three warnings in `kmesh.check`,
the fourth `electrode_kz`'s range, warned by `metadata.outside_range`. The references
are `science/references.bib`'s, each checked against its publisher's record
(Crossref) on 2026-10-09 or 2026-10-13; the method itself is
[`Papior2017`]'s, after [`Brandbyge2002`].

### 0.4 What must agree across stages, and where each is enforced

Every one of these, if wrong, gives a **plausible-looking wrong answer**
rather than a crash — which is why each is held in code, by construction or
by a check on every prep, and not left to advice. Five things must agree
across stages: the k-point grids — one k-point along z on the device (I8),
many along z on each lead (I9), the same grid and offset in the electrode
plane on lead and device (I7) — the electronic method, one value of XC,
pseudopotentials, mesh cutoff, energy shift and basis for every stage
(I1–I5), and a neutral junction (I16). § 5 lists each, why it matters, and what holds it.

### 0.5 Worked example — the Au–BDT–Au junction

A gold–benzene-1,4-dithiol–gold junction, cited from a finished relaxation
of molbuilder's own. The table gives two: the junction as designed
(2026-09), and the smaller Au–BDT–Au this chapter measures, run in the folder
`AuBDTAu`. The chapter's measured numbers on gold are that junction's (§ 1.2's
cost table first). A cell left empty is one the chapter does not state for
that junction.

| | as designed (2026-09) | measured (`AuBDTAu`) |
|---|---|---|
| structure | 444 atoms — 432 Au, one benzene-1,4-dithiol bridge | 312 atoms — 75 Au in each electrode block, 150 Au in the bridge, and the 12-atom BDT |
| labels | `L-electrode` (low z) · `bridge` · `R-electrode` (high z) | |
| contract, from the citation | DZP · GGA-PBE · 300 Ry mesh | |
| device k-points | `2 2 1` — 2×2 in the electrode plane, **one along z** | `5 5 1` (§ 1.2) |
| electrode k | `2 2 100` — the same 2×2, **dense along z** (`electrode_kz`'s default) | `5 5 100` (§ 1.2) |
| transmission k-points | | `15 15 1`, 113 k-points (§ 1.2) |
| bias | `0.0` → equilibrium, so the non-equilibrium contour settings are inert | 0 V (§ 1.2) |
| what prep writes | `01_seed` … `05_transmission`, **a deck each plus its `.validation.txt`** — each checked, rendered, read back and reported the same way as every other calculation (§ 2a.14 names the code) | the same |
| the deliverable | `<label>.transport.json` — T(E) per bias, G(E_F), the I–V table — and `<label>.transport.nc`, the same results as data on their grid, raw beside derived ([`engines/transport-results.md`](?doc=engines/transport-results.md) § 6) | the same |

## 1. The mental model — one citation → five derived stages

Conductance is **not one run**. It is several coupled SIESTA runs that must
agree numerically — a relaxed junction, a bulk-electrode run per lead that
emits a `.TSHS`, the NEGF device SCF, and the TBtrans transmission.
Correctness hinges on those runs sharing **one numerical contract** (XC,
basis, mesh, pseudopotentials) **and a geometric clone** of the electrode.

That agreement is not checked after the fact — it is
**impossible to break by construction**: transport is a calculation kind
assembled from five stages ([`execution/architecture.md`](?doc=execution/architecture.md)
§ 0; § 3.3 below). You relax the junction as an
ordinary task (outer metal layers labelled `L-electrode`/`R-electrode` and
held), then the transport calculation **cites that finished run** — or
the structure pair saved from it (§ 3.1) — and derives everything else — the
sorted copy, both electrode cells (extracted from the labeled blocks), and the
five stage decks, all rendered from the one template the citation defaulted
(§ 2a.7). A stage prepared again after that template changed takes the runs
upstream as they ran, and the difference is said before its launch (§ 6.1).

```mermaid
flowchart TD
    RX["junction relaxation<br/>(ordinary task; labelled + held electrodes)"]
    RX -->|"--slot junction=&lt;calc&gt;/&lt;NN&gt;_&lt;stage&gt;/run-N"| CT["the transport calculation<br/>seed · electrode_L · electrode_R · device · transmission"]
    CT -->|"prep the groups, launch group by group"| RUN["seed .DM and electrode .TSHS →<br/>NEGF device (a sweep when several voltages) → tbtrans"]
    RUN -->|"summarize task"| RES["&lt;label&gt;.transport.json:<br/>T(E) per bias · G(E_F) · I(V)"]
```

**The consistency contract is the whole game**, and the derivation is what
enforces it: electrode and device render from ONE template, defaulted from
the citation, so a mismatch is unrepresentable (§ 5 records what that
guarantees, and what holds each rule).

### 1.1 The procedure, end to end — from the relaxation to the current *(user, 2026-10-05)*

*The whole calculation in order, on one page: what each step computes, the
science that makes it necessary, the equation it solves, and what it hands to
the next. Each step names the sections that own its rules; this page restates
them, and where it could disagree with one, that section is the rule.*

```mermaid
flowchart TD
    subgraph S0["0 · relaxation — an ordinary optimization task"]
        RX["the junction cell, periodic in all three directions<br/>L-electrode │ bridge │ R-electrode<br/>electrode layers labelled and held; the bridge relaxes<br/>until every force on a free atom is below tolerance"]
    end
    subgraph SP["the first prep — the citation, composed"]
        CI["the finished relaxation, cited: its geometry, and its<br/>basis, functional, mesh cutoff, shared k-point grid and<br/>temperature as the values every stage shares"]
        SO["atoms sorted, each lead one contiguous range;<br/>each lead's bulk cell cut from its labeled block"]
        CI --> SO
    end
    subgraph S1["1 · seed — SIESTA, periodic"]
        SD["the whole junction as a periodic crystal<br/>shared k, one k along the wire<br/>→ the periodic density ρ₀ (.DM)"]
    end
    subgraph S23["2 · 3 · leads — SIESTA, periodic bulk"]
        EL["electrode_L, electrode_R<br/>shared k, dense k along the wire<br/>→ each lead's H and S (.TSHS)"]
    end
    subgraph S4["4 · device — TranSIESTA: one run, a point per bias"]
        V0["0 V: the open-boundary cycle,<br/>started from ρ₀"]
        V1["+0.2 V: started from<br/>the 0 V density (.TSDE)"]
        V2["+0.4 V: started from<br/>the 0.2 V density"]
        V0 --> V1 --> V2
    end
    subgraph S5["5 · transmission — TBtrans: one run, a point per bias"]
        T0["0 V: T(E, 0)"]
        T1["+0.2 V: T(E, 0.2 V), I(0.2 V)"]
        T2["+0.4 V: T(E, 0.4 V), I(0.4 V)"]
    end
    RX --> CI
    SO --> SD
    SO --> EL
    SD -->|"ρ₀"| V0
    EL -->|"Σ_L(E), Σ_R(E), built from H and S, at every point"| V0
    V0 -->|"H(0 V) (.TS.HSX)"| T0
    V1 -->|"H(0.2 V)"| T1
    V2 -->|"H(0.4 V)"| T2
    EL -->|"Σ_L, Σ_R again, on TBtrans's own grids"| T0
    T0 --> REC["the record: T(E, V) · G = G₀·T(E_F) · the I–V,<br/>each with its treatment and its provenance"]
    T1 --> REC
    T2 --> REC
```

#### Step 0 — relax the junction *(an ordinary optimization task; § 3.1, § 2a.9, § 7.1)*

The junction is built and relaxed as any structure is. Its cell holds the two
electrode blocks — several layers of the metal, stacked as in the bulk crystal
(§ 7.1) — and the bridge between them: the molecule and its contact atoms. The
cell is periodic in all three directions: across the wire because the junction
repeats sideways, along it because the two electrode blocks continue into each
other through the cell's boundary, one bulk layer spacing apart (I12). The
electrode layers are labelled `L-electrode` and `R-electrode` and held; the
bridge relaxes, SIESTA moving the free atoms down the total energy until every
force

$$
F_i = -\frac{\partial E_{\mathrm{total}}}{\partial R_i}
$$

is below the tolerance. The electrode layers are held because they stand for
bulk metal: the lead calculations replace everything beyond them by the bulk
crystal, so they must be exactly that crystal (§ 2a.9, *the electrodes do not
move*).

**What transport asks of the held set** *(user, 2026-10-14)*: **every atom
carrying an electrode label is held** — the citation door reads the
structure's `frozen_atoms` label and warns of an electrode atom that is not
in it, naming it (`wizard._lead_findings`), the run going as set *(the user,
2026-11-18: "None of these things should stop any calculation…")* — and
nothing more.
Holding more atoms is never refused: a junction that comes out of a
vibration, where everything but the molecule in the gap and a few surface
atoms was held for the spectrum ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 2.3a), carries that larger set, and its frames move only atoms the modes
move, so its electrode atoms stand still by construction. **The labels and
the record are two stores**: `frozen_atoms` sits in the structure's `regions`
with every other label — the electrode partition among them — and is what a
calculation holds; what the junction's relaxation held is its
`info.relaxation` record's `held_atom_keys`, history the person's labels do
not change ([`model/parse.md`](?doc=model/parse.md) § 5b.1). A transport
calculation runs no relaxation, so it holds nothing itself: the held set
matters to it only as the promise that the leads are the bulk they stand for
— which is a fact about the relaxation. So the check reads the label, and
then the relaxation: **an electrode atom its relaxation record did not hold
is warned of**, naming it, whatever the label says now — the record's
`held_atom_keys`, read from the junction as cited when the record is about
those coordinates (`parse.contract.held_atoms_of`; *the user, 2026-10-17*);
and a cited run's electrodes are also measured unmoved against where its
relaxation started (`prior_positions`, 10⁻³ Å). What these checks say is kept
in the composition's record (`warnings`) and said by every prep and the
Transport card alike (`compose.junction_said`).

What this run decides for every stage after it: the geometry, and — as defaults
the person may change, one value for all five stages — the basis, the
functional, the mesh cutoff, the shared k-point grid and the electronic
temperature (§ 2a.7, § 3.1). One value for all five is what makes the leads and
the device two pieces of one calculation rather than two calculations that
look alike (§ 0.4, § 5).

#### The first prep — the citation, composed *(§ 3.1, § 4, § 6.2)*

The transport calculation cites the finished relaxation, and its first prep
composes it: the atoms sorted so each lead is one contiguous range — how
TranSIESTA identifies an electrode (§ 2a.14) — and each lead's bulk cell cut
from its labeled block, its cross-section the junction's (I6) and its period
along the wire the span of its layers plus one layer spacing — the crystal's own
repeat only when the layer count is a whole stacking period, which the lead's
seam verdict says (§ 7.1). Nothing about a lead is typed
by a person: it is derived from the labels (§ 4). The composition is written as
a record beside `task.json`, and **every later prep reads that record** while
it is for the cited junction — when a prep composes again, and when it
refuses, is *The composition record* at the end of this section.

**A calculation that reuses a finished one**
takes, at its first prep, the junction that one ran — or the frame set cited in
its place — instead of composing its citation again, and writes it here by the
same writer; until then the one read answers that junction to every reader
([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 3, *Describing it*).

#### Step 1 — the seed: the periodic density *(SIESTA; § 6.1, § 2a.15)*

An ordinary Kohn–Sham self-consistent cycle on the whole junction, treated as
a periodic crystal — the shared k-point grid in the electrode plane (x, y), one k-point along z:

$$
H[\rho]\, \psi_{nk} = \varepsilon_{nk}\, S\, \psi_{nk} \qquad \rho = \sum_k w_k \sum_n f(\varepsilon_{nk} - E_F)\, \lvert\psi_{nk}\rangle\langle\psi_{nk}\rvert
$$

solved until ρ stops changing; it writes the density matrix, `.DM`. That
density is not part of the answer: it is where the device's 0 V cycle starts —
the manual's own procedure, which starts the open-boundary cycle *"from a fully
periodic calculation"* and calls the 0 V point *"the only calculation where you
start from SIESTA"*. A good start is worth a run of its own, because the
open-boundary cycle is the expensive one.

#### Steps 2 and 3 — the leads: each one's H, S and self-energy *(SIESTA; § 0.2, § 5)*

Each lead's cell is bulk metal, periodic in all three directions. Here the
transport direction really is periodic — the lead is infinite along it — so
the lead takes many k-points along z (`electrode_kz`, 100 by default, I9), and
in the electrode plane (x, y) it uses the device's grid, the shared k-point
grid (I7); § 0.2 says why each. The cycle is an ordinary one; what the device
needs from it is not its density but its Hamiltonian H and overlap S, written
in real space (`.TSHS`, `TS.HS.Save`, I13). From them TranSIESTA builds each
lead's **self-energy** — a correction that stands in for the endless lead
beyond the cell: what the semi-infinite rest of the lead does to the electrode
block it is attached to (the manual: *"the electrode self-energy is calculated
from the bulk electrode calculation"*). It is built at each energy E and at
each k-point in the electrode plane, written $k_\parallel$:

$$
\Sigma_L(E, k_\parallel) = (z \cdot S_{10} - H_{10}) \cdot g_L(E, k_\parallel) \cdot (z \cdot S_{01} - H_{01}), \qquad z = E + i\eta
$$

where $H_{01}$ and $S_{01}$ couple one lead cell to the next along z, and $g_L$ is the
surface Green's function of the semi-infinite lead. Its anti-Hermitian part is
the lead's **broadening** — how fast an electron in the junction leaks into it:

$$
\Gamma_L(E) = i \left[ \Sigma_L(E) - \Sigma_L(E)^\dagger \right]
$$

Σ is one matrix for each energy and each k-point in the electrode plane,
built from the lead's real-space H and S at whatever k-point is asked for,
with the endless lead along z summed exactly (the Lopez Sancho iteration,
§ 0.2; no k-point along z is involved) and the blocks shifted by the lead's own Fermi level less its
chemical potential, so its Fermi level sits at μ (§ 0.2). So
the lead's k-points along z matter through its own SCF — they decide the
Hamiltonian and Fermi level that Σ is made of — which is why there must be
many of them; and its grid in the electrode plane must be the device's because
the lead is the bulk of the device's electrode region, which TranSIESTA
checks. The lead must be at least a principal layer thick — Σ assumes a lead cell couples only to its
neighbours (I11), which TranSIESTA checks as the device starts, stopping with
*Electrode connectivity is not perfect*, said in the result with what it means
(§ 6.3) — and its cell is the device's electrode block atom for atom,
so Σ attaches where it belongs (I10).

#### Step 4 — the device: the open-boundary cycle, at each bias *(TranSIESTA; § 4, § 6.1c, § 2a.11; [`engines/transport-physics.md`](?doc=engines/transport-physics.md) § 1)*

The device is the whole junction again, but open along the wire: the two leads
enter only through their self-energies, so there is one k-point along it (I8),
and its electrons are found from the Green's function instead of from
eigenstates — the manual's NEGF equation:

$$
G(z) = \left[ z \cdot S - H[\rho] - \Sigma_L(z) - \Sigma_R(z) \right]^{-1}
$$

**The bias** is the difference of the leads' chemical potentials: the left lead
is filled to $\mu_L = E_F + eV/2$, the right to $\mu_R = E_F - eV/2$ (§ 4, *bias
direction*; `TS.Voltage` is *"the actual potential drop between the
electrodes"*). The electrostatic potential carries the same drop: TranSIESTA
superimposes a linear ramp across the cell on the solution of the Poisson
equation (`TS.Poisson`, *ramp*, the default for two aligned leads), so the
Hartree potential in H[ρ] holds each lead at its own level.

**The density, from the Green's function.** With the leads filled to different
levels the density has two parts [`Brandbyge2002`, `Papior2017`], at each
k-point of the electrode plane, summed over the grid:

$$
\rho = \underbrace{-\frac{1}{\pi}\, \mathrm{Im} \int G(E)\, f(E - \mu_R)\, dE}_{\text{as if in equilibrium with R}} \;+\; \underbrace{\frac{1}{2\pi} \int G(E)\, \Gamma_L(E)\, G^\dagger(E) \left[ f(E - \mu_L) - f(E - \mu_R) \right] dE}_{\text{what the left lead adds, in the bias window only}}
$$

The first part is an equilibrium integral, and the Green's function is smooth
away from the real axis, so it is not taken along the axis. TranSIESTA's
general method takes it on a contour in the complex plane, its lower bound
*"well below the lowest eigenvalue"* (the manual); the decks molbuilder writes
take its continued-fraction branch instead — the Fermi function expanded in
Ozaki's poles [`Ozaki2010`] above the real axis, at $\mu + i\,x_p\,kT$, and one point far up it
(the expansion's zeroth moment, $10^{10}$ eV), `m_ts_contour_eq.f90` — with no
contour and no lower bound; the pole energy and the count it gives are § 6.1c's. The second part is non-zero only
in the bias window, where $f_L \neq f_R$, and must be taken on the real axis, close
to the poles of G, with a fine grid and a small broadening η. TranSIESTA
computes ρ both ways round — referenced to R as written, and to L — and weighs
the two element by element, leaning on the one whose bias-window part is
smaller, since that part carries the larger error (`TS.Weight.Method`;
[`Brandbyge2002`]). At 0 V the window is empty and only the contour part
remains.

**The cycle**, at one point:

```mermaid
flowchart LR
    R0["ρ — its start: the seed's,<br/>or a converged point's"] --> H["H[ρ]: Hartree + XC,<br/>the bias as a ramp"]
    H --> G["G(z) = [z·S − H − Σ_L − Σ_R]⁻¹"]
    G --> RHO["ρ out: the contour part<br/>+ the bias-window part"]
    RHO --> MIX["mixed with the<br/>earlier iterations"]
    MIX --> C{"dDmax, dHmax under<br/>tolerance, dQ held?"}
    C -->|"no"| H
    C -->|"yes"| OUT["done: .TS.HSX and .TSDE,<br/>and the run's record says so"]
```

H is rebuilt from the new ρ, mixed with the earlier
iterations, and the cycle repeats until the density and the Hamiltonian stop
changing (`dDmax`, `dHmax` under their tolerances) and the charge in the cell is
held: the manual asks that `dQ`, the charge not accounted for, stay a very small
fraction of the total — under 0.1 % at 0 V — or the electrode layers are too
few to screen the junction ([`model/parse.md`](?doc=model/parse.md) § 5d.6
watches all three). A converged point leaves:

- `.TS.HSX` — its converged H(V) and S, which the transmission reads;
- `.TSDE` — its converged density and energy-density matrices, which the next
  bias point starts from.

Its total energy is not part of the answer: *"energies from TranSIESTA are not
to be trusted"*, the manual warns, the open boundaries complicating the energy,
so energies are not compared across biases or calculations. The deliverable is
T, G and I.

**The sweep** (§ 2a.11) is one run, its points walked in order from 0 V. The
0 V point starts from the seed's ρ₀; each later point from the converged
density of the closest bias before it (§ 2a.9, *Both axes*) — the manual's advice: *"copy the TSDE
from the closest, previously, calculated bias for restart and much faster
convergence"*. Small steps keep each start close to its answer and, on a
junction with more than one self-consistent solution, keep the sweep on the
one continuous with equilibrium. A point is done or not done; launched again,
the sweep's next run takes the done points over and runs the rest, or with
`--cold` runs every point (§ 2a.11).

#### Step 5 — the transmission and the current *(tbtrans; § 0.2, § 2a.10, § 6.1b; [`engines/transport-results.md`](?doc=engines/transport-results.md) § 3)*

tbtrans runs no self-consistent cycle. At each bias point it reads that point's
converged H(V) and S and both leads' H and S, and rebuilds Σ_L and Σ_R at its
own energies (the window, `TBT.Contour.window`) and at the k-points of its own
grid in the electrode plane (`TBT.k`, the transmission k-point grid, finer
than the shared one — § 0.2). At each of those k-points $k_\parallel$ it evaluates the
transmission, and averages them with weights $w_{k_\parallel}$:

$$
T(E, V) = \sum_{k_\parallel} w_{k_\parallel}\, \mathrm{Tr}\left[ \Gamma_L(E, k_\parallel)\, G(E, k_\parallel)\, \Gamma_R(E, k_\parallel)\, G^\dagger(E, k_\parallel) \right] \qquad \text{(the weights } w_{k_\parallel} \text{ sum to 1)}
$$

— the probability that an electron of energy E arriving from one lead crosses
into the other, summed over the channels. From it, the current at that bias
(Landauer–Büttiker):

$$
\begin{aligned}
I(V) &= \frac{2e}{h} \int T(E, V) \left[ f(E - \mu_L) - f(E - \mu_R) \right] dE && \text{spin-degenerate: both channels} \\
I(V) &= \frac{e}{h} \sum_\sigma \int T_\sigma(E, V) \left[ f(E - \mu_L) - f(E - \mu_R) \right] dE && \text{spin-polarized: each channel its own}
\end{aligned}
$$

Only energies in the bias window — between $\mu_R$ and $\mu_L$, widened by a few $k_BT$ —
contribute, so the transmission window must cover it for the current to be
whole. tbtrans prints one spin channel's current; the record's is the
junction's total ([`engines/transport-results.md`](?doc=engines/transport-results.md) § 10). At zero bias the window closes, and the observable
is the **conductance**:

$$
G = G_0 \cdot T(E_F), \qquad G_0 = 2e^2/h \approx 77.5\ \mu\mathrm{S} \qquad \text{per channel when polarized: } (e^2/h) \cdot (T_\uparrow + T_\downarrow)
$$

**The two treatments** (§ 2a.10). With **`low_bias_approximation: true`** the
device and the transmission run once, at 0 V, and the record computes the I–V
from that one slice — the **low-bias approximation**: the transmission's
dependence on bias neglected, T(E, V) taken as T(E, 0) as the window opens:

$$
I(V) \approx \frac{2e}{h} \int T(E, 0) \left[ f(E - \mu_L) - f(E - \mu_R) \right] dE
$$

sound while $eV/2$ is small against the distance from $E_F$ to the nearest
resonance. With **`low_bias_approximation: false`**, every voltage gets its own
device SCF and its own T(E, V), and each I(V) is tbtrans's integral over its own
window, with no approximation beyond the method; the transmission takes the
device's sweep run whole, each point its own point's H (§ 2a.11).

#### The record — what is read back *(`summarize task`; [`engines/transport-results.md`](?doc=engines/transport-results.md) § 3)*

`summarize task` writes `<label>.transport.json` — T(E) and the conductance
per point, the I–V with its treatment named, the DOS, the provenance of every
run, and the caveat every DFT–NEGF conductance carries (by how much:
[`engines/transport-physics.md`](?doc=engines/transport-physics.md) § 1) — and
beside it `<label>.transport.nc`, the same results as data on their grid. The
Results tab composes the same record on read. What each holds:
[`engines/transport-results.md`](?doc=engines/transport-results.md) § 3 (the
record) and § 6 (the data file).

#### The composition record — when a prep composes again, and when it refuses

Every later prep reads the record the first prep wrote while it is for the
cited junction (*The first prep*, above). **No usable record** is one of
these, each said in its words (`compose.load_compose_record`): none yet
(before the first prep); one composed for another citation or with the leads
named the other way round (`swap_electrodes`); one that does not say what it
cites, or misses a file; or one whose composed junction does not read.

- **While no stage is launched**, a prep with no usable record composes the
  junction afresh from its citation and writes the record again
  (`gather.composed_for_prep`): nothing ran on the old one.
- **With a group launched, the recorded junction is never replaced** *(the
  user, 2026-10-15: "i don't want to invalidate the previous calculation
  already launched"; one rule for every junction, decided the same day)*: its
  runs ran on it. A prep that finds no usable record while a stage is
  launched is refused and writes nothing, in the junction's words
  (`compose.recorded_junction`), naming why and the state saved before the
  launched group's first launch — the way back its refusal names
  (`gather.no_usable_record`;
  [`execution/job-system.md`](?doc=execution/job-system.md), *Every refusal,
  and its way on*, R-P21: a junction record not usable while a stage is
  launched). The launched group's runs are taken by the next only when they
  ran the same engine input (§ 6.1's gates).

The gather reads the same record, by the same one read
(`transport.rung.junction_record`), writing nothing; the Results tab's report
and card say the junction does not read, in those words (`junction_unread`,
[`engines/transport-results.md`](?doc=engines/transport-results.md) § 11).

**A record of another version.** The record and its junction are read by key
at any version; a file a later molbuilder wrote, or a file of another schema,
is read where it is shown and refused by every prep, each refusal said at the
command line's and the web server's edge, a verb and a route that never ask
for it included — the rule every persisted file follows
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b;
`persist.ActingRefused`, `persist.FileRefused`). What is transport's own:

- a junction's pair of an older version reads
  ([`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 2);
- a composition record before @2 — a calculation composed before 2.10.0, its
  junction in TranSIESTA's order stated only in a file nothing reads — has its
  citation left out, said, and every prep refuses it with its way on:
  *describe a new transport calculation of the same junction and run it*;
- over a record or a junction a later molbuilder wrote, nothing composes
  again, launched or not — this molbuilder cannot act on keys it does not know;
- a file of another schema put where the record goes — a task description —
  is refused wherever it is read, in the words *… it says 'molbuilder/task@2',
  a file of another schema -- this molbuilder reads
  molbuilder/slot-provenance@2.*

### 1.2 What each result depends on — what a change re-runs, and what it reuses *(user, 2026-10-22)*

*(The user, 2026-10-22, reviewing the Au–BDT–Au transmissions: "sometimes we
need to look at the result and decide to expand, for example, the energy
range … from −2 to 2 electron volts … to between −3 and +3 … add a few more
bias sweeps … I believe then a lot of the intermediate result is shared";
"what are the intermediate result that will be used, reused, and how new
results when certain parameter changes … Which part are changed? Which part
are invariable?" Every engine fact below is SIESTA 5.4.2's source — `Src/`
for TranSIESTA, `Util/TS/TBtrans/` for tbtrans — read 2026-10-22, or the
manual [`SiestaManual542`]; the method is [`Brandbyge2002`] and
[`Papior2017`].)*

**The answer, in one paragraph.** The expensive results — the leads'
Hamiltonians and each bias point's converged device — depend on the
electronic method, the geometry, the k-points of the SCF runs and the bias;
they do **not** depend on the energies the transmission is sampled at. So
widening the energy window, refining it, or changing anything else of the
transmission's own re-runs **the transmission alone**, on the same device
Hamiltonians. A **new bias point** under the self-consistent treatment needs
**one new device SCF** — started from the closest converged point's density,
the leads' Hamiltonians reused — and one transmission point; every point
already converged stands. Under the **low-bias approximation** a new bias
point needs **no run at all** while the energy window reaches it: its current
is the zero-bias T(E) integrated over its bias window. Only a change to a
value every stage shares (the basis, the functional, the mesh, the electronic
temperature, the shared k-point grid) re-runs everything.

#### The quantities, and what each one depends on

| quantity | what it is | made by — kept in | depends on | does **not** depend on |
|---|---|---|---|---|
| **a lead's H and S, and its E_F** | the bulk metal's Hamiltonian and overlap in real space (one cell and its coupling to the next along z), and its Fermi level | each lead's SIESTA run — `<label>_L-electrode.TSHS`, `…_R-electrode.TSHS` | the lead's atoms; every shared value (basis, energy shift, functional, mesh, electronic temperature, spin); the shared k-point grid; `electrode_kz` (§ 0.2) | **the bias**: TranSIESTA shifts the lead's blocks to its chemical potential when it uses them, $H - (E_F - \mu) \cdot S$ (`m_ts_electrode.F90:1461–1462`), so one pair of lead runs serves every voltage; the energies; anything of the transmission |
| **the seed's density ρ₀** | a periodic density of the whole junction | the seed — `<label>.DM` | the junction and the shared values | — it is only where the 0 V device point starts; another start converges to the same device (§ 2a.6) |
| **a lead's self-energy $\Sigma(E, k_\parallel)$** and its broadening $\Gamma = i(\Sigma - \Sigma^\dagger)$ | what the endless lead does to the device, at one energy and one k-point in the electrode plane (§ 1.1, steps 2–3) | rebuilt by each program that needs it: TranSIESTA keeps the device's in its run's `tsgf/` (`<label>.v0.2.TSGFL`, § 2a.11); tbtrans keeps its own in memory | the lead's H, S and E_F; the lead's chemical potential **$\mu = \pm V/2$** — so the bias; the energies asked for; the k-points; the broadening η | — a device's `tsgf/` file holds **one bias, one contour, one k-point grid** (`m_ts_gf.F90` `check_Green`: μ at `:982`, every energy at `:1033–1070`) and is never reused at another voltage or by another calculation. The check does **not** compare the lead's Hamiltonian, so a stale file would be read without a word — which is why molbuilder never carries one (§ 2a.11) |
| **a device point's density ρ(V) and energy-density matrix** | the junction's converged electrons with both leads attached, at one bias | the device's NEGF cycle at that point — `.TSDE` | everything above, and the bias, the contour (§ 6.1c), the device's broadenings, the Poisson boundary | the energies the transmission samples; the transmission k-point grid |
| **a device point's H(V)** | the converged Hamiltonian at that bias, in real space | the same point — `.TS.HSX` | as its density | as its density |
| **T(E, V)** | the transmission at energy E — the probability an electron crosses | tbtrans, at one bias point — `.TBT.nc`, `.TBT.AVTRANS_L-R` | that point's H(V); both leads' H, S, E_F at $\mu = \pm V/2$; the transmission k-point grid (`tbt_k_grid`); the broadenings (`tbt_elecs_eta_ev`, `tbt_contours_eta_ev`) | **any other energy**: tbtrans builds H(k) and S(k) once per k-point, then each energy from its own self-energies alone (`m_tbt_trik.F90`, the energy loop inside the k-point loop) — so T at an energy is the same whatever window it is sampled in; **the electronic temperature**, which enters only the current's Fermi functions (`m_tbt_save.F90:2015–2035`) |
| the device DOS, the leads' spectral DOS, the eigenchannels | what tbtrans was asked for beside T (§ 6.1c) | the same `.TBT.nc` | as T(E, V) | as T(E, V) |
| **I(V)** | the current at one bias: T integrated over the bias window with both leads' Fermi functions (§ 1.1, step 5) | tbtrans's own integral at a self-consistent point — the record's by tbtrans's rule over the joined grid at a point that shares energies ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8); the record's from T(E, 0) under the low-bias approximation (§ 2a.10) | T(E, V) inside the bias window and its Fermi tails, $\pm(\lvert V\rvert/2 + 5\,kT)$; the electronic temperature | energies beyond those tails: they add little — at low bias about 1.3 % of the current, $2f(5kT)$ (§ 2a.10) |
| **$G = G_0 \cdot T(E_F)$** | the zero-bias conductance, its zero-temperature limit | the record, from T at $E - E_F = 0$ | T(E, 0) | — |

#### What a change re-runs

Read each row left to right: what stands, and what runs again.

| the change | the leads | the seed | the device | the transmission | the current |
|---|---|---|---|---|---|
| **the energy window widened** — −2…2 → −3…3 eV | stand | stand | **stand**: no NEGF cycle | **runs again** on the same device Hamiltonians. Every energy is independent, so T at the old energies comes out the same — and a new calculation reusing the finished one shares the energies it computed exactly ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8) | the same at every listed voltage whose window $\pm(\lvert V\rvert/2 + 5\,kT)$ the old window already reached; a voltage it did not reach gets its current |
| the energy points refined, the transmission k-point grid, a broadening, the eigenchannels or DOS asked for | stand | stand | stand | **runs again** | follows the new T |
| **a bias point added — low-bias approximation** | stand | stand | stand: one run, at 0 V | **stands** while the window reaches $\pm(\lvert V\rvert/2 + 5\,kT)$ of the new voltage; else its window is widened and it runs again | **computed** for the new voltage from the one T(E, 0) (`record.low_bias_iv`) — no engine runs |
| **a bias point added — self-consistent** | stand: bias-independent | stands | the converged points **stand**; the new point runs **one NEGF cycle**, started from the closest converged point's `.TSDE` — the manual's *"copy the TSDE from the closest, previously, calculated bias"*, which the sweep already does (§ 2a.11) — and computes its own leads' Green's functions, which belong to its bias | the existing points stand; the new point runs | each existing point's current stands; the new point has its own |
| the device's own convergence settings (mixing, tolerances, its iteration budget) | stand | stand | **runs again**, every point | runs again on the new device | follows |
| `electrode_kz` | **run again** | stands — its density does not depend on the count — but runs again with the leads, its group being prepared, or copied, whole (*Within one calculation, and across two*, below) | runs again — the leads' Fermi level moved | runs again | follows |
| a value every stage shares — basis, energy shift, functional, mesh cutoff, electronic temperature, spin, the shared k-point grid | **run again** | runs again | runs again | runs again | follows |

Two of those rows deserve their reason. **The electronic temperature** is a
shared value because the leads' and the device's densities are made with it,
even though T(E) itself does not depend on it: changing it changes every
density, so everything runs again. **A new bias point's leads' Green's
functions** are its own: the file holds the self-energies at that bias's
chemical potentials and on its contour — the equilibrium poles moved with
$\mu = \pm V/2$, and a line through the bias window that grows with $\lvert V\rvert$ (§ 2a.11) —
so a file is never shared between voltages, while the leads' Hamiltonians,
from which every one of them is built, are.

#### What each change costs — measured on the Au–BDT–Au junction

`AuBDTAu/transport/lowbias_local`, every stage run on one workstation
(qlabsrv) at 16 ranks × 1 thread, October 2026 — each run's engine wall time
and seconds per SCF iteration as its record states them ([`model/parse.md`](?doc=model/parse.md)
§ 5c.1):

| stage | what it computes | engine wall time |
|---|---|---|
| seed | the periodic junction's SCF, the 5 × 5 shared k-point grid | 38,388 s ≈ 10.7 h — 833 s an iteration |
| electrode_L · electrode_R | each lead's bulk SCF, 5 × 5 × 100 k-points (`electrode_kz`, § 0.2) | 55,068 s and 55,589 s ≈ 15.3 h each — about 3,900 s an iteration |
| device, 0 V | 4 periodic iterations, then 32 NEGF iterations, its contour's 123 energies × 13 k-points each (§ 2a.11) | 47,549 s ≈ 13.2 h — 1,214 s an NEGF iteration |
| transmission, 0 V | −2…2 eV at 401 points × the 15 × 15 grid (113 k-points), once, no iteration | 527,441 s ≈ 6.1 days — 1,315 s ≈ 22 min an energy |

So on this junction **the transmission is the long step** — eleven times the
device's SCF at its one bias point — and each lead takes longer than the
device. What a change costs follows from the table: a window changed — wider,
or finer — is the transmission again at every point, about 22 minutes an
energy here; an extra self-consistent bias point is one device SCF — more
energies on its contour than at 0 V, started from the closest converged point
— and one transmission point; `electrode_kz` is the leads and everything
after them, about eight days here at one bias point; a value every stage
shares is every stage, about eight and a half. One junction and one
machine: on a cluster at more ranks the times differ, and so may the ratios.

#### Within one calculation, and across two

Within a calculation, these are the rules of § 2a.11: a stage never launched
is changed and prepared again; a launched stage's decks are the calculation
its runs ran — a point added or taken away, or a transmission window changed,
is refused, its way back the state saved before its group's first launch. A
finished calculation is the record of what it computed, and stays so.
**Asking a finished calculation a wider question** — the same junction, the
same leads and device, a wider window or more voltages — is a new
calculation in a folder of its own, and what it may take from the finished
one is what the tables above say stands, a group at a time — copied in by
the rule of [`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 1, which copies a group only when every member of it
stands: the seed, in the leads' group, runs again with them when
`electrode_kz` changes.

### 1.3 A junction by hand — every matrix, every file

A junction small enough to write every matrix out — a model computed step by
step, the same steps run by SIESTA on a hydrogen chain, and the example
notebook that computes them — is
[`engines/transport-physics.md`](?doc=engines/transport-physics.md) § 2, a guide; the example notebook's contract is
[`engines/transport-physics.md`](?doc=engines/transport-physics.md) § 2.11.

---

## 2. The physics in one page

The open-boundary problem, the self-energies and the transmission they give,
the three consequences that drive every parameter choice, and the DFT–NEGF
caveat every record carries ([`engines/transport-results.md`](?doc=engines/transport-results.md) § 3) are explained in
[`engines/transport-physics.md`](?doc=engines/transport-physics.md) § 1.

---

## 2a. The parameter map

> This section is the parameter model the code follows: transport has a
> template, every stage renders through the framework's seam, and the classes
> are declarations the catalogue carries. It is written beside the physics
> because it is derived from it — not from what the code happens to do. Net
> charge and gating are not offered (§ 2a.7).

### 2a.1 Why the map is derived rather than assembled

[`engines/transport-physics.md`](?doc=engines/transport-physics.md) § 1 says what the calculation is; this chapter's § 1 says it is five stages. What has never
been written down is **which stage owns which decision** — and the cost of that
omission is not abstract. A parameter surface assembled from whatever happened
to be configurable produces a form organised by subject matter, where a control
tells you *what it is* but not *which run it changes*, and where nothing says
whether a value you set in one place silently governs three other runs.

So the map is derived from the dependency graph, top down:

> **A parameter is decided at the earliest stage whose physics determines it,
> and is binding on every stage downstream of it.**

That is not a convention chosen for tidiness. It is forced: if stage N's result
is consumed by stage M, then anything that shaped N's result must be honoured by
M, or M is built on something it did not agree to.

### 2a.2 The three questions every parameter answers

The classes in § 2a.3 are shorthands for recurring combinations of these three.
The questions are the model; the classes are the vocabulary.

1. **Who decides it?** The *person* (a scientific or economic judgement), the
   *stage's role* (not a choice at all — changing it stops the stage being that
   stage), or the *machine* (the scheduler's answer).
2. **Where is it decided, and what does it bind?** Its deciding stage, and the
   set of stages downstream that must obey it.
3. **How strongly can consistency be guaranteed?** — § 2a.4.

### 2a.3 The classes

*(There is no class B; the letters stay as they are because code and tests
cite them.)*

**Class A — Shared.** *Decided once for the calculation, binds every stage —
and, later, every frame.* Two families sit here, and they are shared for the
same reason:

* **the electronic method** — basis, energy shift, exchange-correlation, mesh
  cutoff, electronic temperature, spin treatment, the pseudopotentials, and the
  species ordering. The lead self-energy must attach to a device Hamiltonian
  built the same way;
* **the k-point grid in the electrode plane (x, y).** The leads and the device
  share one cell in that plane by construction — the lead *is* the junction's
  lead region extended periodically — and the device uses each lead's
  Hamiltonian as the bulk of its own electrode region, which is the same metal
  only when both were computed on the same k-points; TranSIESTA checks it and
  stops otherwise (§ 0.2).

The person owns every value here. What they cannot do is give one stage a
different answer from another.

**Class C — Stage-local.** *Decided at one stage.* How that particular run is
driven — its SCF schedule, its convergence criteria, its own integration
contours, its outputs. Two stages may legitimately differ, because a bulk lead's
SCF and an open-boundary NEGF SCF do not converge alike.

*Class C parameters bind nothing.* **The bias point**, which binds a
transmission to its own point's converged Hamiltonian and no other's, is
Class D (§ 2a.10): the description's list fixes it, and each
stage writes the point it runs. Binding scope is a property of a parameter, not
of its class.

**Class D — Role-fixed.** *Nobody decides.* The facts that constitute the
stage: which solver it runs, that a lead samples its transport axis and a device
does not, that a lead writes the Hamiltonian the device will read, the bias
point each stage runs — one point of the description's list (§ 2a.10). These are
the identity of the stage, not settings on it, and exposing them as controls
would offer a choice that only has one correct answer. *(So are, on every SIESTA
run of every kind, the per-step forces and coordinates molbuilder reads back —
fixed by what reads them rather than by the stage's part, [`engines/template.md`](?doc=engines/template.md) § 6.4.)*

**Class E — Machine.** *Per stage.* Cores, memory, time limit, queue. These
*should* differ across stages — the leads are small cells, the device runs the
NEGF cycle, and the transmission's cost grows with its k-points and energies —
on Au–BDT–Au it is the long step (§ 1.2) — and none of them changes the
answer.

**And a category that is not parameters at all: the results that propagate.**
The lead's Fermi level and Hamiltonian, the seed's density, the device's
converged Hamiltonian. They are drawn in § 6.1 and gated in § 2a.11, because a
reader asking *"what does the next stage need from this one"* is asking about
these, not about settings.

### 2a.4 Three tiers of guarantee, because "best effort" should be specific

Not every consistency rule can be enforced, and the map should say which
treatment each one gets rather than implying a uniform safety net.

| tier | what it means | the user sees |
|---|---|---|
| **1 — structural** | the inconsistent state cannot be expressed: there is one value and it propagates by construction | nothing; there is nothing to warn about |
| **2 — checkable** | an inconsistency is detectable before anything runs | a finding naming what disagrees and what to do — refused where two stated values conflict, otherwise a warning, the run going as set *(the user, 2026-11-18)* |
| **3 — advisory** | the right value is not knowable in advance; it needs a convergence study | a note stating what goes wrong if it is too low, and how you would check |

**Tier 3 is where the scientifically consequential decisions live**, and that is
the honest and uncomfortable part: level alignment, contact coupling and Fermi
level resolution are all tier 3. The software cannot verify them. That is
precisely why they must be prominent in the interface rather than tucked behind
an "advanced" fold — a note there must say what is at stake and must not imply
anything has been checked.

### 2a.5 The map in one picture

Where each class enters the ladder. **Class A enters everywhere** — that is what
"shared" means, and why changing one value rebuilds all five stages. **Class C
enters one stage** and stops there. **Class D is not entered at all**: it is
what the stage *is*.

```mermaid
flowchart TB
    A["<b>Class A — decided once, binds every stage</b><br/>basis · energy shift · XC · mesh cutoff<br/>electronic temperature · spin · species order · pseudopotentials<br/><b>the shared k-point grid</b> (leads and device share one cell in the electrode plane)"]

    A ==> SEED
    A ==> EL
    A ==> DEV
    A ==> TBT

    SEED["<b>01 seed</b><br/><i>C:</i> SCF schedule<br/><i>D:</i> closed periodic solver"]
    EL["<b>02 / 03 electrodes</b><br/><i>C:</i> SCF schedule · <b>lead transport-axis k</b><br/><i>D:</i> bulk solver · writes its Hamiltonian"]
    DEV["<b>04 device</b><br/><i>C:</i> SCF schedule · NEGF contour<br/><i>D:</i> NEGF solver · transport-axis k = 1 · <b>its bias point</b>"]
    TBT["<b>05 transmission</b><br/><i>C:</i> energy window · points · broadening · outputs<br/><i>D:</i> the transmission binary · <b>its bias point</b>"]

    DEV -.->|"the bias point, the one value<br/>that binds downstream (Class D):<br/>each transmission point reads<br/>ITS OWN point's Hamiltonian"| TBT
```

**Class E is deliberately absent from the picture.** Cores, memory and the time limit
attach to every stage and change no answer, so drawing them would add lines that
carry no physics.

**What flows *between* the stages is results, not parameters** — the leads'
Hamiltonians, the seed's density, the device's converged Hamiltonian. That is a
different diagram, and it is § 6.1. Keeping the two apart is the point: a reader
asking *"what do I set, and where"* and a reader asking *"what does this stage
need from the last one"* are asking different questions.

### 2a.6 What follows — blast radius, the interface, and the rulings

**The blast radius of a change** is what a person needs to know before touching
anything, and the interface should say it at the point of edit. It follows from
one rule rather than from a table to memorise:

> **Changing any parameter of a stage invalidates that stage's result — and
> therefore everything that consumes it.**

The class rule, below; each change, and what it costs on Au–BDT–Au, is § 1.2.

| changing a… | invalidates |
|---|---|
| **Class A** value | **every stage.** It is shared, so the leads and the device must be rebuilt together or the self-energy attaches to a Hamiltonian built differently |
| **Class C** value on a stage whose result feeds another | that stage **and its consumers**. Changing a lead's transport-axis k moves the lead's Fermi level, so the device and the transmission must follow — even though the parameter itself binds nothing downstream |
| **Class C** value on the **transmission** | **the transmission alone.** It is terminal — nothing consumes its output — which is why tuning an energy window never re-runs an NEGF cycle — though on a large junction the transmission itself takes days (§ 1.2) |
| **Class D** | not a change; it is the stage's identity |
| **Class E** value | re-runs, same answer. Old and new results stay comparable |

**Two distinctions this rule needs; the second is § 2a.9's *Two kinds of sharing*.**

*Parametric binding is not the same as result propagation.* The bias point is
the one parameter that must be **obeyed** downstream — a transmission point must
read its own point's Hamiltonian, and the stage fixes both to that point (Class
D). The lead's transport-axis k binds
nothing in that sense; it simply changes a **result** the device consumes. Both
force a re-run; only one is a rule about values.

*Exact consumers must re-run; an approximate one re-runs by the gather's
rule.* The device reads the leads' Hamiltonians as **truth**, so a changed lead
invalidates it. It reads the seed's density only as a **starting guess**: a
device started from another density — a changed seed, or one converged on a
different k-point grid in the electrode plane — converges to the same answer
from a slightly different place, since a density matrix is expressed over
orbital pairs in real space, not over k-points. The gather asks one rule of
every run it takes from, the seed's included: that run ran the same engine
input as the deck prep wrote for its stage (§ 6.1). So changing the shared
k-point grid changes the seed too — with both leads, in group 1 — then the
device and the transmission (§ 0.3): each is said *changed since prepared*
until its group is prepared again.

That asymmetry is also the argument for the transmission being its own stage:
its parameters bind nothing, so it is run again against an unchanged device
with no NEGF cycle, and tuning an energy window should never re-run one — on a
large junction the transmission is itself the long step (§ 1.2).

**The interface follows the map, not the subject matter.** One panel for Class
A, edited once, carrying the all-stages warning. One panel per stage for its own
Class C and Class E, with a read-only echo of what it inherits and a plain
statement of the Class D facts its role fixes. **One editing surface, many
read-only echoes**: a Class A value does not appear as an editable control
inside a stage, because editing it there would imply the device could differ
from the leads, which is the one thing that must be impossible.

### 2a.7 The rulings

*The rulings, as the code holds them: the cited run defaults the shared
values (`citation_defaults.py`); each SCF stage starts from the one value the
cited run converged with (its row below, § 3.1); the transmission window, the
two lead stages, the bias treatment and the default grouping are as stated.*

| | |
|---|---|
| **The relaxation DEFAULTS the Class A values; it does not seal them** | A transport calculation arrives pre-filled with the basis, functional and mesh cutoff of the relaxation it starts from, and the person **may change them** — a change applying to every stage at once. The worked case: relax with DZP because it is cheap and adequate for geometry, then move to TZP for transport because the longer orbital tails carry the metal–molecule coupling |
| **The T(E) window belongs to the transmission** | Exposed and tunable **there only**. Consequence: the device deck has no reason to carry the `TBT.*` settings at all, so the two decks legitimately differ and each carries what its own binary reads. What keeps them consistent was never byte-identity; it is the shared Class A values |
| **Class C starts from the citation, stage by stage** *(the user, 2026-10-09)* | Each SCF stage — the seed, both leads, the device — carries its own mixer and convergence criteria, never one shared set, since a bulk lead's SCF and an open-boundary NEGF cycle do not converge alike; each starts from the one value the cited run converged with (`citation_defaults`, § 3.1) and is changed on its own tab (§ 2a.13). The leads' dense k-points along z are the catalogue's default, 100 (§ 0.2), not something a person should have to discover |
| **Always two lead stages** | Even when the leads are provably identical. Two runs keep the record auditable — at a lead run's cost, about 15 h each on the Au–BDT–Au junction (§ 1.2) |
| **Default grouping** | The job request's groups, 1 1 1 2 3: the preparatory block — seed and both leads — group 1, one submission, since none builds on another; the device group 2; the transmission group 3, each scan one job walking its points ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.3; [`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.6). `jobset prep task` prepares every group at once (`--group 1 --group 2 --group 3` without a terminal); `jobset launch task` sends group 1, and group 2 once the seed and leads have finished — its first launch gathering their files — then group 3 ([`execution/job-system.md`](?doc=execution/job-system.md), *The task*). The device and the transmission never share a job: the transmission builds on the device, which you look at first |
| **A device point is (frame, voltage)** | either axis may be one; frames independent, voltages chained within a frame — § 2a.9, *Both axes* (the user, 2026-10-09). A frame set is cited (§ 3.1), its points run (§ 2a.11), its record carries each frame's point and the frames' average ([`engines/transport-results.md`](?doc=engines/transport-results.md) § 5), and its Results are shown ([`web/results.md`](?doc=web/results.md) § 2.5) |
| **The bias treatment is an exposed choice** | `low_bias_approximation`, true or false, named in the interface with its advisory attached, and the deliverable labelled by how it was computed — § 2a.10 |
| **The stages launched for you** | The stages, their decks, the parameter map and the directory structure are the same whether a person launches each group or one job runs the groups in sequence, each when the one before has finished (`--one-job`; [`execution/job-system.md`](?doc=execution/job-system.md) § 6.0, *A sequence of groups*) |
| **Net charge and gating are not offered** | A transport junction is neutral (the kind table's `[transport.charge]`): in NEGF the leads' chemical potentials set its electron count. A gated or electrochemical junction is separate work |

> The electrode and the device cannot disagree because every stage reads one
> shared value. The cited run supplies that value's start, and the person may
> change it, everywhere at once.


---

### 2a.8 A worked setup — Au–BDT–Au

The map as a person would meet it. A benzene-1,4-dithiol molecule bridging two
gold electrodes, starting from a finished relaxation that ran at DZP. An
illustrative setup, not a measured one: its numbers are a person's choices on
an Au–BDT–Au junction (the measured junction is § 0.5's `AuBDTAu`, its costs
§ 1.2).

> **On real decks:** editing the shared panel's `basis_size` and `mesh_cutoff`, and
> the template's `max_scf_iter` — Class C, not on the shared panel: each SCF
> stage runs the template's value unless its own tab sets one (§ 2a.13) — and
> preparing the stages again — never launched, each group is
> prepared again whole ([`execution/job-system.md`](?doc=execution/job-system.md)
> § 5.0, prep's checkpoint 2a) — gives
> every stage the new values:
>
> | stage | `PAO.BasisSize` | `MeshCutoff` | `MaxSCFIterations` |
> |---|---|---|---|
> | `01_seed` | TZP | 300.0 | 200 |
> | `02_electrode_L` | TZP | 300.0 | 200 |
> | `04_device` | TZP | 300.0 | 200 |
>
> One template, three stages — which is the first ruling of § 2a.7 working, and the
> DZP→TZP case is exactly the one it exists for.

**The shared panel — set once, governs all five stages.**

| | value | why this one |
|---|---|---|
| basis | **TZP** *(relaxation ran DZP)* | the relaxation only had to get the geometry right; transport needs the longer tails that carry the contact coupling. Permitted by the first ruling in § 2a.7 — this is exactly the case it exists for |
| energy shift | 0.01 Ry | the baseline (§ 7) and the catalogue's default; a larger shift would truncate those same tails |
| XC | GGA / PBE | and the caveat is real: GGA underestimates the gap, so the conductance will come out high — by how much: [`engines/transport-physics.md`](?doc=engines/transport-physics.md) § 1 |
| mesh cutoff | 300 Ry | the catalogue's default, not a converged value: an Au junction wants **400 Ry**, converged 300 → 500 (§ 7; [`engines/tuning.md`](?doc=engines/tuning.md) § 2.6); egg-box error grows below ~250 |
| electronic temperature | 300 K | metallic leads; also the leads' distribution function |
| shared k-point grid (x, y) | 4 × 4 | the junction supercell's k-point grid in the electrode plane — **the leads and the device both use it** |

**The stage panels — each stage's own.**

| stage | what you set | why it differs |
|---|---|---|
| **seed** | mixing 0.05, budget 200 | a closed periodic warm-up; it only has to produce a serviceable density, so it can mix boldly and stop early |
| **electrodes** | mixing 0.02, budget 300, **k-points along z = 100** (`electrode_kz`, the catalogue's default; recommended 50–200, warned outside) | a metallic bulk lead mixes cautiously — and 100 k-points along z decide the lead's Hamiltonian and Fermi level, the reference energy everything downstream is measured against (§ 0.2) |
| **device** | mixing 0.02, budget 400 | an NEGF cycle on an open boundary is the hardest to converge here. The bias is not set on this panel: it is Class D, each point's voltage the description's list, written by the stage (§ 2a.10) — at the one point 0 V it gives the zero-bias transmission and conductance |
| **transmission** | window −3…+3 eV, 601 points, broadening 1 meV, 4 eigenchannels | wide enough to contain the resonances that matter, fine enough that none falls between points |

**And then what a change costs — the whole reason for the classification:**

| you change | what re-runs |
|---|---|
| basis TZP → DZP | **all five stages.** It is Class A; the leads and the device must be rebuilt together or the self-energy attaches to a Hamiltonian built differently |
| lead k-points along z 100 → 150 | **the seed and the two lead stages** — group 1, one job, run again whole — then the device and the transmission that consume the leads, because the lead's Fermi level moved |
| device mixing 0.02 → 0.01 | **the device and the transmission it feeds.** The leads and the seed still stand; their results did not change |
| transmission window ±3 → ±5 eV | **the transmission only** — seconds on a test junction, about 22 minutes an energy on Au–BDT–Au (§ 1.2). The NEGF cycle is untouched — which is the entire argument for the transmission being its own stage |
| cores 64 → 128 | re-runs, same answer. The old and new results remain comparable |

---

### 2a.9 The structure input, and the frame axis — making room, not building

*A frame set is cited (§ 3.1); the frame is a level inside a run (§ 2a.11);
its record carries each frame's point and the frames' average, the data file
beside it ([`engines/transport-results.md`](?doc=engines/transport-results.md) § 5); the frames' rows are carried as written and their
weights read ([`model/structure.md`](?doc=model/structure.md) § 2.2f); the Results family shows it
([`web/results.md`](?doc=web/results.md) § 2.5); a `Structure` holds its frames and each frame's
`customized` rows ([`model/structure.md`](?doc=model/structure.md) § 2.2d–2.2e). A frame set is one
multi-frame structure pair (below).*

**Transport's input is a structure, and the contract should say so plainly.**
That structure is a relaxed junction, or a **set of static frames** — all
derived from one optimised junction, each with some
subset of atoms displaced by a rule (a normal-mode displacement, most
obviously). Each frame is an ordinary static calculation in its own right;
nothing is dynamic, and no frame depends on another.

That is the standard route to phonon-modulated transport: displace along the
modes, compute T(E) per frame, and recover the thermal average of the
conductance, or the electron–phonon couplings from finite differences of the
Hamiltonian.

#### The electrodes do not move, and that is structural

The lead atoms are held bulk by construction (§ 4). A displacement rule acts
on the bridge — never on the leads — so **every frame has the same electrode
region**, and the two lead calculations are the same calculation for all of
them. Sharing them is therefore not an optimisation bolted on later; it is a
statement about what an electrode stage *depends on*.

#### The structure states its own cell, and transport derives none *(user, 2026-09-23)*

> **A structure may carry vacuum around an electrode — for an optimisation, for
> anything the structure model allows — and transport refuses a structure that
> states no cell.** There is no requirement that an electrode be periodic in
> the plane; there is a requirement that a transport calculation be given the
> box it runs in.

The two halves are one rule seen from two sides. The structure model owns
periodicity ([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md)): an isolated axis, a vacuum
gap, a lead relaxed in a padded box are all legitimate structures, and
nothing here narrows what a person may build or relax. But the calculation
process cannot use one: the lead's transverse vectors must tile the device's
(I6), the transport period is the bulk repeat and is not recoverable from
atom extents (§ 7), and the leads must continue into their periodic image
(I12). So a transport calculation **derives no cell** — not a bounding box, not
a padded one, not a lateral pair from the atoms — and a structure that states
none is refused at the citation door (§ 6.2 hop 3; I14, § 5), as an `error` that names what is missing and where to commit it (the
Modify card's Cell tab). On a committed cell, a lead that does not continue across an
axis declared periodic — vacuum where the crystal should continue — is
warned of, naming the axis and where to set it (the Modify card's Cell tab), and the run goes as set (I12); an axis declared
isolated, as a wire or chain lead's is, is left alone.

#### The axis rule, which the bias sweep already follows

> **A stage carries a sub-level for each axis it varies over, and none for an
> axis it does not.**

Stated this way — rather than as an arrangement peculiar to bias — the frame
axis needs no new machinery, and the sharing becomes **visible in the layout
itself**: the electrode stages simply have no frame level, and the directory
tree says so without anyone having to know it.

#### Two kinds of sharing, and they need different gates

| | what is shared | valid when | gate |
|---|---|---|---|
| **Exact** — the electrodes | the lead Hamiltonian, used as **truth** (it becomes the self-energy) | the frame's electrode region is geometrically **identical** to the one the lead was derived from | **a displacement rule must never move an electrode atom** — checkable (tier 2); every electrode atom is in the structure's held label, which may hold more (§ 1.1, Step 0, *what transport asks of the held set*) |
| **Exact** — the leads' surface Green's functions, at a voltage | each lead's self-energy on the device's contour, used as **truth**, written once per voltage by the first point that runs there and read by every other frame's point at that voltage (§ 2a.11, *What a run's points share*) | the same lead, cell, k-points, voltage and contour — which is every frame of a run at one voltage, since a displacement rule moves no electrode atom and the run's settings bind every frame (Class A) | **TranSIESTA's own check** (`m_ts_gf.F90` `check_Green`): a file that differs in any of them is refused, naming the difference; a frame's file is never a different frame's by name, because the name carries the voltage and the run holds one geometry per frame |
| **Approximate** — the seed | a converged density, used only as a **starting guess** | any nearby geometry: same species, same ordering, slightly moved. The SCF converges away from it, so being imperfect costs iterations, not correctness | the orbital set must match; the geometry need only be close |

The distinction matters because the two gates differ in **kind**, not in
strictness. Getting the first wrong is a wrong answer; getting the second wrong
is a slow one.

So the shape is: **electrodes once, seed once, device and transmission per
frame.**

#### Class A widens

Class A's binding scope becomes *identical across every stage **of every
frame***. Frames whose transmissions were computed with different basis sets or
functionals are not comparable to each other — and comparing them is the entire
reason for computing a frame set.

#### Both axes — a device point is (frame, voltage) *(user, 2026-10-09)*

*(Argued in [`archive/2026-10-10-q17.md`](?doc=archive/2026-10-10-q17.md) § 5z.8 A–E.)*

> *"This is the framework design period. I would rather to have this already
> built in and then later on we can tune it."*

The frame is the structure's — the citation's frames, never typed — and the
voltage is the calculation's — `task.json`'s list (§ 2a.10). A device point is
one of each, and either axis may be one. *(Every frame runs at every voltage:
the walk runs a voltage at every frame, then the next voltage — § 2a.11,
*What a run's points share*.)*

- **Within a frame**, the voltages chain as a sweep does (§ 2a.11): the 0 V
  point from the seed's density, each further voltage from the converged
  point of the voltage closest to it among those before it **in the same
  frame** — the one point it waits on; a voltage starts from a near one
  because the potential drop reshapes the levels a little at a time.
- **Across frames**, nothing chains: each frame is a geometry in its own right,
  so its 0 V point starts from the seed's density, never from another frame.
- **A voltage that does not finish ends the chain that starts from it**: the
  points of its frame that start from it, and theirs, are not run, and the
  walk goes on with every other point.
- **Under the low-bias approximation** each frame runs once, at 0 V, and its
  I–V is computed from its own T(E, 0) at the listed voltages.

The physics makes the last the cheap choice for a frame set: a thermal average
of frozen frames is an elastic transmission, read at or near zero bias — what
that average is and why only a lopsided response moves it,
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 3 and § 4; what a frozen frame assumes, § 7 there — and from a single
converged device at one bias **tbtrans sweeps energy**, so each
frame yields a full T(E) curve. Inelastic tunnelling (IETS) is not among what a
frame set gives: its signal is a step in dI/dV at eV = ħω (0.124 meV per
cm⁻¹, so 80–4000 cm⁻¹ is 10–500 meV), where the electron
gives the vibration one quantum, and it needs the electron–vibration coupling
itself ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.6, level two;
[`Frederiksen2007`]).

**The one confusion this must not create.** Sweeping **energy** in the T(E)
window and sweeping **bias** are different calculations, and the contract should
refuse to let them be reported as the same thing:

- **Energy sweep** — one converged device, tbtrans evaluates T(E) across the
  window. Cheap, and it is what each frame gives under the low-bias
  approximation.
- **Bias sweep** — the device NEGF SCF is **run at each voltage**, each point starting from the closest voltage before it that ran (§ 2a.10, § 2a.11),
  because the potential drop reshapes the molecular levels. T is then a function
  of both, T(E, V).

A low-bias I–V *can* be obtained from a single zero-bias curve by integrating it
against the leads' Fermi functions — that is the **low-bias approximation**,
T(E, V) taken as T(E, 0); it is legitimate and standard, and it is **not** a
finite-bias NEGF result. Where a deliverable is computed that way it must say so, or a
reader will take an approximation for the real thing.

#### What makes a set citable — ONE PAIR, many frames *(user, 2026-09-24)*

> **A frame set is a multi-frame XYZ document with its one sidecar.**
> Frame 0 is the base — the optimised junction, which is what every reader
> takes when it asks for a structure — and frames 1…N are the
> displacements. The labels, the held set, the species, the cell and the
> recorded contract are the structure's and apply to every frame; a frame is
> its coordinates and its own `customized` rows, nothing else.

Nothing new is invented for it. A `Structure` holds its frames
([`model/structure.md`](?doc=model/structure.md) § 2.2e):
`StructureCodec.load(path, frames=True)` gives the set, `load(path)` its frame
0, `frame_at(i)` one frame with the set's one origin; a frame set is made
through the structure's own doors, by the motion toolkit
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)) or a person's script. So every door that reads one structure reads a multi-frame pair as its
base, and a frame-aware door sees the set. That is what makes the axis
addable without rework. Citing a pair is § 3.1's second citation kind
(`compose.classify_citation`).

| the condition, per frame, naming the frame | why | where it is checked |
|---|---|---|
| the same atom count, in the user order, as frame 0 — whoever writes the frames never sees the sorted copy: prep sorts the whole set once, every frame with it, under one order record for the whole set, which every frame's deck states ([`model/atom-index.md`](?doc=model/atom-index.md) § 4.2, I5) | the sidecar's per-atom facts are indices; the seed's density and the leads' Hamiltonians are indexed the same way | the structure's reader ([`model/structure.md`](?doc=model/structure.md) § 2.3) — a document breaking it is no frame set |
| the same species, in the same order | the seed's density and the leads' Hamiltonians are indexed by orbital; the orbital set is what makes the seed's density usable as a start (the approximate gate above) | the same |
| **the same cell as frame 0** | the leads must tile one cell for every frame (I6, § 2a.9 above) | the same — the cell is shared, a frame cannot state another |
| the same labels — regions, held set, identity columns | the partition is what the whole ladder is built on (§ 4); a frame is frame 0 with atoms moved, never relabelled | not checked: a frame carries no labels of its own and inherits frame 0's, which makes it structural |
| **no electrode atom moved**, within the tolerance the citation door's held-atom check uses (`wizard.FROZEN_TOL_ANG`, 10⁻³ Å) | the exact-sharing gate: the lead Hamiltonian is truth | said when the junction is composed, naming each frame and its atoms (`compose.frames_moving_the_leads`) — transport's own check, since which atoms are the leads is transport's to know; the frame-set maker checks only its held atoms ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5) — a warning, never a stop *(the user, 2026-11-18)* |
| one reference structure, an optimised junction, as frame 0 | a set is a displacement *of* something, and the result has to say of what | the pair is the set's citation, its `info.calculation` the optimisation frame 0 came from (§ 3.1) |

**The frame token is the frame's index, in three digits**: `f000` is frame 0
— the set's reference, the undisplaced geometry every displaced curve is
compared against, and it runs too — and `f001`… follow in file order: *frame
2 of 3* in a message is the folder `f001`
([`model/atom-index.md`](?doc=model/atom-index.md) § 1, *Frames*: the code's index in a
folder name, a number wherever a person reads; `paths.frame_token`).

**What each frame is, stated in the pair by its maker.** A frame set is a
multi-frame structure pair ([`model/structure.md`](?doc=model/structure.md)
§ 2.2f): the frames, each frame's `weight`, and whatever rows its maker
wrote — a vibration's sets, the motion toolkit's
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5); a person's
script, its own. What transport does with it:

- **It reads each frame's `weight`, and computes with it alone**
  *(the user, 2026-10-18: those rows have "nothing to do with fucking get
  calculation done")* — `⅔, ⅙, ⅙` for a mode's three frames, $1/N$ for
  snapshots — in the frames' average
  ([`engines/transport-results.md`](?doc=engines/transport-results.md) § 5).
  **Every frame's weight is required, their sum 1** (the rule's home,
  [`model/structure.md`](?doc=model/structure.md) § 2.2f): a frame set that
  breaks it is refused at the citation (§ 3.1), naming the frames and the way
  on — how much each frame counts is its maker's to state, never transport's
  to assume.
- **Of `info`, it reads what every structure citation reads** — frame 0's
  `info.calculation` (required, § 3.1) and a relaxation record of its geometry
  (`info.relaxation`) — and none of the maker's own keys (`info.state`,
  `info.sampling`) or its channels.
- **Every other row, and the set's `info` keys and channels, are carried
  whole** into the record and the data file and never read; the record's
  `frame_set` cites the pair by its path and sha256. What is carried, and how
  the pages show it, is [`model/structure.md`](?doc=model/structure.md)
  § 2.2f (the page's card: [`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 2).
- **It never asks what made the frames, what their rows mean, or how many
  there are** — that is the maker's: a mode's own set, snapshots of the whole
  molecule and a set a person's script wrote run alike, what the displacement
  means is the person's, and how one set's result is weighed against
  another's is the person's too *(user, 2026-10-09: "it is cleaner and more
  focused to let user to post-process the results from different vibrational
  mode and decide how they can be weighed")*.
- **Frame 0 is the set's reference**, the geometry each frame's change is
  measured from ([`engines/transport-results.md`](?doc=engines/transport-results.md)
  § 5; the container's rule, [`model/structure.md`](?doc=model/structure.md) § 2.2f).

#### The displacement rule may be the person's own script — and the promise it makes *(user, 2026-09-23)*

The rule that derives the frames is not molbuilder's to own. molbuilder's
own maker is the motion toolkit
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)), which
reads a vibration run's modes and writes a mode's own set, snapshots of
every mode, or frames the person built (`vibration_frames.write_frame_set`;
the command line's and the page's set, a mode's own thermal set, through it). But the person may also supply **a
script of their own** that takes the optimised junction and writes the frames;
then the script is the rule, it is recorded beside the frames exactly as the
toolkit's would be, and the person takes over the responsibility the
toolkit's writer would have carried.

**What either one writes is the multi-frame pair above** — the optimised
junction as frame 0, the displaced geometries after it, one sidecar shared — through the
structure's own doors (`with_frames`, `set_customized`) and the codec's writer
([`model/structure.md`](?doc=model/structure.md) § 2.2e): a file another tool writes carries no sidecar,
and its comment line is never metadata (§ 2.3 there). So the
frame set is the **interface between the vibration work and transport**: the
motion toolkit writes it from a vibration's modes, a person's script writes
the same file from anything, and transport reads one shape and knows nothing
about modes.

**What that responsibility is, stated as a contract, because every part of
it is checkable.** Every frame the rule produces, whoever wrote it, keeps the
conditions of *What makes a set citable* above — each promise, why, and where
it is checked, is that table's row. What is trusted rather than checked is only what cannot be: that the
displacement means something physically. Everything a wrong script could do
to the ladder's bookkeeping is refused at the citation door, frame by frame,
naming the frame and the promise it broke; an electrode atom a frame moves is
said as a warning when the junction is composed, the frame computed as set.

**The seed needs no promise.** Sharing it is valid for any nearby geometry
(the approximate row of *Two kinds of sharing* above), and a displacement large enough to make a poor
starting guess costs the device iterations, not correctness. So the seed is
shared across the frames by default; the one guarantee the person actually
gives is the electrode one, and that one is checked.

**One job, one more axis.** `task.json` already names the axis a calculation
sweeps (its `bias` block). A calculation over a frame set is that with a second
axis: the device and the transmission carry the frame level, the seed and the
leads do not, and § 2a.11's tree says so without a new mechanism. **The axis is
declared by the citation itself**: a pair holding one frame is a single
geometry, a pair holding more is a frame set, and every frame runs; the
frame count is the citation's, never typed. A device point is a frame and a
voltage (the axes above), so a stage's points carry a level for each axis that
varies — `f000/`, `v0.2/`, or `f000/v0.2/` (§ 2a.11).

#### What this changes about the deliverable

The result of a calculation over a frame set is not one transmission curve but a **family** of
them, each beside what its frame is, and the frames' average at their stated
weights. [`engines/transport-results.md`](?doc=engines/transport-results.md) § 5 states that frame dimension of what the Results surface reads
and of the data file *(the record; the data file, `transport/datafile.py`; the
Results family; the frames' average, `frame_average.py`)*. What else is
derived across the family — a slope, a variance, a snapshot set's error, a
comparison with another set — is the analysis's, made on the data file, where
every frame's values sit beside its rows.

*(The definition 2026-10-10, the boundary 2026-11-23: whatever made the
frames writes its own rows — [`model/structure.md`](?doc=model/structure.md)
§ 2.2f — so everything about the motion travels in the pair's own rows, and
transport knows nothing about modes: it reads each frame's weight and carries
the rest.)*


### 2a.10 The bias treatment — an explicit choice, and what the result may be called

*Ruled 2026-09-16: the treatment is exposed as a named choice with its advisory
attached, and the deliverable is labelled by how it was computed.*

**Transmission is a function of two variables, and the notation should say so.**
In general it is **T(E, V)**: an electron's transmission probability at energy
*E* when the junction is held at bias *V*. A calculation does not compute the
whole surface — it computes a **slice at one V**, and the choice being exposed
here is how many slices you pay for.

#### The two treatments — one switch, `low_bias_approximation`

| | what runs | what you get |
|---|---|---|
| **`low_bias_approximation: true`** | the device SCF converges **once, at 0 V**, and the transmission runs **once**, on it | **T(E, 0)** — one slice, a full energy curve; the I–V computed from it by the record for every listed voltage, **$I(V) = (2e/h) \int T(E,0)\, [f(E - \mu_L) - f(E - \mu_R)]\, dE$**, $\mu_{L,R} = E_F \pm eV/2$ with $V$ signed (`record.low_bias_iv`) — the **low-bias approximation**: the transmission's dependence on bias neglected. Nothing in it is linear in V — the integral takes in whatever T(E, 0) holds as the window opens, so a level inside the widest window bends the I–V *(the user, 2026-10-25: "low bias assumption talks about T(E) dependence on bias, nothing about linearity. this is not an ohmic device by default")*. A negative voltage carries a negative current, as TBtrans's own does, and $I(-V) = -I(V)$: the one slice serves both signs |
| **`low_bias_approximation: false`** | **every voltage gets its own device SCF** and its own transmission — a sweep (§ 2a.11) | **T(E, V)** — one slice per point; each point's current TBtrans's own integral over its window — a point that shares energies the record's, by TBtrans's rule over its joined grid ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8) — with no approximation beyond the method itself; $I(-V)$ is its own point's, and differs from $-I(V)$ where $T(E, -V)$ differs from $T(E, V)$ inside the bias window — an asymmetric junction's rectification |

The mechanism is the same in both cases; the difference is how many device SCFs
are paid for, and therefore **what the result is entitled to be called**.

#### The advice attached to the choice (tier 3 — advisory)

**There is no universal threshold voltage, and the interface must not invent
one.** The criterion is a property of the junction:

> Compare **$eV/2$** — the half-width of the bias window — with **the energy gap
> from $E_F$ to the nearest transmission resonance.**

While the window is small compared with that gap, T(E, V) barely depends on V
and one slice serves. Once the window edge approaches a resonance, that
resonance both *enters* the window and *moves* under the field, and integrating
a zero-bias curve cannot reproduce either effect.

Rules of thumb, for junctions whose nearest resonance sits ~0.5–1.5 eV from
E_F — offered as orientation, never as a guarantee:

| bias | practice |
|---|---|
| **< 0.1 V** | one slice serves; this is the conductance regime, where the observable is essentially $G = G_0 \cdot T(E_F)$ |
| **0.1 – 0.5 V** | usually sound qualitatively, with quantitative error growing; worth checking rather than assuming |
| **> 0.5 – 1 V** | re-converge at each voltage — the window is now comparable to the level offset, resonances enter it, the molecule charges and levels pin |

Two situations bring finite-bias effects on **earlier** than that table suggests:
an **asymmetric junction**, where unequal coupling to the two leads produces an
asymmetric potential drop; and a **weakly coupled** molecule, which charges
readily, so level pinning appears at low bias.

**The dependable answer is empirical, and cheap.** Converge the device at $V = 0$
and at the largest $V$ of interest, and compare the two curves *inside the bias
window*. If they differ appreciably, the sweep is needed. Two device runs to
decide whether a whole ladder is necessary is a good trade, and it is what the
interface should recommend rather than quoting a threshold as though it were
settled.

*The low-bias approximation is the cheap choice for a frame set, and no frame
set computes the inelastic steps (§ 2a.9, *Both axes*).*

#### The labelling rule

> **A transmission result records how it was computed: whether the low-bias
> approximation was made, said as yes or no.**

Not a formality. An I–V under the low-bias approximation and a self-consistent
one are different claims about the same junction, they can differ substantially above a few tenths
of a volt, and on a plot they are indistinguishable. A curve that does not carry
its own provenance will eventually be read as the stronger claim.

So: the record names the treatment, the bias point or points, and the flag
itself — `low_bias_approximation`, `true` only when one 0 V slice served every
listed voltage, `false` otherwise, a single voltage included: its device and its
transmission ran at that voltage. The Results report and `summarize` say it
beside the curve and beside the I–V table — *low-bias approximation: yes, the 0 V transmission integrated
over each voltage's window* / *low-bias approximation: no, each voltage its own
device SCF* — and the data file carries it as an attribute. The conductance
column keeps its name at every voltage; what a row at a nonzero voltage means is
the person's to read, the flag beside it *(the user, 2026-10-25)*.

#### The choice, as stated and as run *(user, 2026-10-08: "low-bias should be low-bias-approximation, and when this is set to false, all bias will need a scf calculation")*

**A list of several voltages states the switch** in `task.json` —
`"bias": {"voltages_v": [0.0, 0.2, 0.4], "low_bias_approximation": true |
false}` (`molbuilder describe --bias … --low-bias-approximation / --no-low-bias-approximation`;
the transport tab asks, with nothing chosen, once its list holds a second
voltage) — and is refused without it: never inferred from the count. A list of
one voltage is the single bias, and states none — written so, `[0.0]`, by both roads (`molbuilder describe` with no `--bias`, the Transport tab's box); an empty list is written by neither and no reader fills one in (2026-10-18). The tab's list is typed, or
filled by its **start / stop / step** builder — 0 V first, then the walk — and
stays editable; one list either way. The device's and the transmission's tabs
show the list in their locked bias box with what it makes under the treatment
held, kept current as either changes: one voltage, *one run*; several,
*one run, at 0 V* under the low-bias approximation, else *one run, a point per
voltage* (the table below; § 2a.11). Beside the junction slot,
`"swap_electrodes": true` states the electrode rename this calculation makes
in its own copy of the cited junction (§ 4); false writes no key.

| `low_bias_approximation` | the device | the transmission | the I–V | what the record calls it |
|---|---|---|---|---|
| **`true`** | one run, at 0 V — `04_device/run-0/` | one run, at 0 V — `05_transmission/run-0/` | computed by the record from T(E, 0) for each listed voltage (above) | the low-bias approximation, said beside the curve |
| **`false`** | a sweep: one run, a point per voltage — `04_device/run-0/v0.2/` (§ 2a.11) | a sweep: a point per voltage, each reading its own device point's H | each point's TBtrans current | self-consistent at every voltage |

The record names the treatment the runs were prepared with
(`record.treatment_run`): the switch as it stood at their prep — a switch
changed since is said by `status`, *changed since prepared*, never read in
its place. Its voltages are a sweep's points as prep wrote them; a
transmission run once, at 0 V or at its single bias, takes the
description's voltage list, the I–V being the record's own sum at each. It
computes the low-bias I–V itself: a sum over
the transmission TBtrans wrote, with the leads' Fermi functions — no TBtrans
run at a voltage the device did not converge at. **Every current the record
computes is by TBtrans's own rule**, one function (`record.landauer_current`)
for the low-bias I–V and for a point that shares energies ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8): each
energy's transmission, times the spacing of the grid its deck states (the
mid-rule's weight, `energies.spacing`), times the two leads' Fermi functions'
difference, G₀ times the sum. A description that states the older
`bias.treatment` word (before 2026-10-08) is read as the switch — yes for
`"low-bias"`, no for any other word — and said
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b).

#### Where bias sits in the map

| parameter | class | decided at | binds | tier |
|---|---|---|---|---|
| **`low_bias_approximation`** | — (no class: the calculation's treatment; it chooses which stages sweep) | calculation | whether the device and the transmission sweep the bias, and what the result may be called | 3 |
| **the bias point(s)** | D | the description's list | without the approximation, the device and the transmission — each point's pair is written at that point, and each transmission point reads *its own* point's converged Hamiltonian, never another's; with it, the voltages the record's I–V is computed at | 3 |

The treatment is not really a third mechanism: **single bias is the degenerate
case of the bias axis — one point, at zero, where every list starts.** It earns a
name of its own because what changes is not the machinery but the standing of
the result. **The list is the bias's only home** *(ruled 2026-09-29)* — its points distinct (two runs of one voltage would share one
folder, so a repeat is refused) and each warned when outside the bias item's
range, like any value ([`engines/template.md`](?doc=engines/template.md) § 5.3, 2026-09-30): each stage writes the point it runs — the device converges at it and
the transmission reads that same point — and `bias_voltage_v` is that point,
fixed by the stage (`role`), never a value the template or a stage override
states. No template value or stage override states the bias, so the list has
no second home.

**The transmission window reaches the bias window** *(2026-10-08)* — I17
of § 5, whose rule this is. A
current is TBtrans's integral of T(E) over the energies the transmission deck
has it sample — `transmission_n_points` points on `transmission_emin_ev …
emax_ev` by the mid-rule (`method mid-rule`, `m_integrate.f90`), the first
and the last half a spacing inside each edge — weighted by both leads' Fermi
functions at $\mu = \pm V/2$, and TBtrans says nothing when those energies cut that
integral short. So the energies it samples must reach **$\pm(\lvert V\rvert/2 + 5\,kT)$** at
the deck's electronic temperature. One rule, `energies.window_short_of`, on the
energies TBtrans samples: the transmission deck's settings gate and the
description's preflight — the kind's own description checks
(`validation.transport.check_description`, beside the bias list's check against
its setting, which the preflight asks through the kind table's
`description_checks`, [`execution/architecture.md`](?doc=execution/architecture.md) § 3.3)
— ask it with `energies.sampled_window` — the mid-rule's
first and last energy, worked out from the window and its point count — and
the record with the energies the run wrote. The gate warns of a point whose
own voltage they do not reach; the preflight warns of a bias list whose
largest voltage the resolved transmission stage's do not reach (under the
low-bias approximation every listed voltage is integrated over the one 0 V
slice) — warnings, the run going as set *(the user, 2026-11-18)*; the record
leaves a voltage it cannot integrate blank, naming the
reach ([`engines/transport-results.md`](?doc=engines/transport-results.md) § 3). All three say it in the rule's one sentence — at the voltage,
the energies the current needs (half the bias plus 5 kT on each side) against
the energies computed. The fix is always the same: widen the window.

### 2a.11 The directory structure — one place per run, and the axes visible in it

*The structure a person opens after a calculation finishes. If the folder does
not explain itself, nothing downstream can.*

#### The rule it is built from

> **One directory per run.** A stage owns a directory; each run of it owns a
> subdirectory; and a stage carries a **sub-level for every axis it varies
> over, and none for an axis it does not.** **A bias sweep is one run** — its
> points are the run's sub-levels, and what they share is the run's, once
> *(user, 2026-10-05)*.

Two properties follow without anything further being said. **Nothing can
overlap** — two runs never share a namespace, and two points of one run never
share a folder, so no output file of one can be mistaken for, or overwritten
by, another's. And **what is shared is visible**: a stage that does not vary
over an axis simply has no level for it, and what a sweep's points share sits
in the run above them, so the tree itself shows which results are computed once
and reused.

#### The bias sweep — one run, its points inside

> *"all the bias points are supposedly one single run. it's just different
> parameters in one sweep"* (user, 2026-10-05) · *"every point, if it is not
> finished, it has to be redone using the same condition as every other point.
> So it's either done or not done. That's it"* (user, 2026-10-08)

**When there is a sweep.** Only with `low_bias_approximation: false` and more
than one voltage (§ 2a.10): then the **device** and the **transmission** each
run at every voltage — the stages the bias item's catalogue row names
(`stages`). Every other stage, and every stage of a single-bias or low-bias
calculation, is a single run with no bias level. One door answers which
voltages the description gives a stage — what a prep writes:
`transport.stages.sweep_points(task, stage)`; once prepared, a stage runs at
the points prep wrote (`jobset.points.rung_points_of`, *One door for each
place*).

**A swept stage's run holds its points.** The run is the stage's ordinary
`run-<n>/` — one launch of the stage, as every run ([`execution/job-system.md`](?doc=execution/job-system.md) § *Words*)
— and inside it one folder per voltage:

```
04_device/
├── v0/ v0.2/ v0.4/         each point's prepared deck and run script — what
│                           every run of the stage copies, as a single stage's
│                           folder holds its one deck
└── run-0/                  one run: the whole sweep
    ├── .gathered-from      what its points took from the stages upstream, in
    │                       common: the record alone -- every point holds its
    │                       own copies, taken from the run upstream
    ├── tsgf/               the leads' surface Green's functions -- the one
    │                       pair of the voltage being worked on, written by
    │                       the round's first point, read by the rest, emptied
    │                       as each round begins and when the walk ends
    │                       (*What a run's points share*, below)
    ├── run.json            the run's one launch record
    ├── v0/                 a point: its deck, its run script, its own copies
    │                       of the inputs, its outputs (.TS.HSX, .TSDE, the
    │                       .out, its ending)
    ├── v0.2/
    └── v0.4/
05_transmission/
├── v0/ v0.2/ v0.4/         the prepared decks
└── run-0/                  one run: each point holds its device point's .TS.HSX
    ├── .gathered-from      and its own copies of the leads' .TSHS
    └── v0/ v0.2/ v0.4/
```

A point folder holds everything its engine reads, as every run folder does
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.0) — its own copies of the run's inputs, each taken
from the run upstream its record names — and, for a transmission point of a
calculation that reuses a finished one, the energies it shares with the
finished point, in its `shared/` ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8) — but for the
leads' surface Green's functions, which the engine reads from the run's `tsgf/` above the point and
which are the run's on purpose (*What a run's points share*, below). The stage folder
holds no deck at the stage level: every deck is a point's.

**A point is done or not done** — read from the point's own files by one door
(`continuation.point_done`, the done door asked with the stage's declaration,
[`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 4.2),
never from a second record. A transport point is **done** when its run
finished, its SCF converged by the engine's own output (the device's), and it
holds:

- what the stages downstream take from it (the DAG, `stage_inputs`): the
  device's `.TS.HSX`; the transmission's `.TBT.nc` — or, on a polarized
  junction, its `.TBT_UP.nc` and `.TBT_DN.nc` both, the two files TBtrans
  writes in its place — and, for a transmission point that shares energies
  with a finished calculation, its `shared/` holding its `.copied-from`
  ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8);
- what a later point of its run starts from (`hands_on`, the `along` row of
  `warm-files.toml`'s `[transport]`): the device's `.TSDE`.

Its record is what its run script already writes as it ends — the conclusion
marker and the outputs; a point has no record of its own beyond that. The
words a point and its run are said in — *queued*, *running*, *finished*,
*failed*, *not run* (a point the ended walk never ran, never *failed*) and
*not done* — and why a point is not run are every run of points'
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.3,
§ 4.4, § 4.5), read by one rule (`continuation.points_state`, *One door for
each place* below; [`execution/job-system.md`](?doc=execution/job-system.md),
*What marks each state*) that every reader asks: `status`, the gather,
`jobset scratch`, the run door (the Results tab's ladder and a point's own
folder), the record's points and the data file's `device_state`.

**The walk.** `launch task` sends one job walking the run's points not done —
**voltage by voltage, every frame's point at a voltage before the next
voltage** (*What a run's points share*, below: the leads' files are the
round's). A device point is a frame and a voltage (§ 2a.9, *Both axes*); what
the walk does with each:

| the point | what the walk does |
|---|---|
| done in the stage's newest run, on a warm launch | takes it over whole, never runs it again (*Launched again*, below) |
| not done — on the first walk, or on any launch again | runs it from the same start as on the first walk: **every point not done is redone from the same start** |
| the 0 V device point | starts it from the seed's density — its own copy, taken from the seed's run |
| a later device point | starts it from the density (`.TSDE`) of the voltage closest to it among the points before it in its frame's list that ran — taken over, or walked earlier in this walk; the later of two equally close — the manual's *"copy the TSDE from the closest, previously, calculated bias"* |
| a device point whose start did not finish | does not run it: a device point waits on the point it starts from and on nothing else, so a voltage that does not finish ends the chain that starts from it — the points whose start is it, and theirs — and the walk goes on with every other point |
| a transmission point | runs it whatever another point came to — the transmission's points are independent — and says which did not finish |

**The start of every point is decided when the launch is planned and written
beside it**, so the record says what each point started from: a point that
starts from another point names it in its `.continued-from`; the 0 V point
starts from what its run gathered, which its own `.gathered-from` names
(`status <stage>`: *from what it gathered*) — the file catalogue's two words
for the two starts
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 5).

**The walk's files** are the stage's, in its `launch/` folder:
the header prep wrote for a queue, `<label>_<NN>_<stage>-sweep.sbatch` (the
device's `AuBDT_04_device-sweep.sbatch`) — one allocation for every point,
their time limits summed (`group.envelope`), sent as it is at every launch of the
stage, warm or cold, the time limit alone restated by `--time` — the walk script the
launch writes, `…-sweep.run.sh`, and its log, `…-sweep.log`
(`submit._points_walk`, the one walk of every run of points,
[`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 3,
*Plan the walk*). Run here, each point is told its card's time limit
(`MB_WALL_S`, [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 3.6) — inside a sequence's queue job, the
job's time limit from the job's start ([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0).

**The run reports as one run** *(the user, 2026-10-29)*: one `start`, a
milestone each time a voltage's round has ended at every frame, done or not —
**the round** — a failed point said at once, once per reason, and one
`finish`. How every run of points does it — its index, what the job saw and
never a second record of a point's state; each point's two report steps,
which never fail their point; each point's monitor a member of its run; a
walk stopped, killed, or one of whose points ended before its first report
step sending no `finish` — is
[`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.3,
§ 4.6 and [`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.4,
§ 2.8, § 2.9. What is transport's own:

- **The stage's record in the kind table**, `[transport.on.siesta.points]`:
  its declaration (`transport/points.py`), its unit *point*, finished when
  every point *ran*, converged or not, its points' time limits *each* the
  card's (the job's their sum), its words, and no steps of its own between
  its points.
- **What the stage puts in the run's index**,
  `<label>_<NN>_<stage>.points.json` at the run's root, by its declaration:
  each point's words, the stage its one phase and its voltage its round
  (`Point.round`, *0.2 V*), its facts — frame, the frame's words, the voltage
  — and the energy grid its deck describes; the point it needs (a device
  point's, the point it starts from, where this walk runs it); what makes it
  done (the stage's products, and a sharing point's `shared/`,
  `transport.stages.must_hold`); and the run's facts — what its points
  compute, the leads' pair and names, the spin, and the frames' weights
  where the cited set states them.
- **Its words**, in `transport/run_words.py` (`count_words`,
  `round_outcome`, the kind table's `count` and `outcome`), which travels
  with the monitor: the count, *k of N points done, m failed, j not run
  (F frames × V voltages)*, and a round's outcome, each frame's NEGF
  iterations or its G/G₀ at E_F and the frames' average.

**Launched again — the run/stage contract's rule 3, read at the point**
([`execution/job-system.md`](?doc=execution/job-system.md), *What molbuilder does for you*, 3): every launch is a new run,
`run-<n+1>/`. **Warm**, it continues from the stage's own latest run: each point
**done** there is taken over — the done point's folder whole (its inputs, the
engine's results the readers and the next stages use, the run's own account:
output, conclusion, logs) copied into the new run's point folder, **but not
an engine's scratch** (the one answer, `warmfiles.is_scratch`: TranSIESTA's
`.TSGFL` / `.TSGFR`, the leads' surface Green's functions — the round's pair
in the run's `tsgf/`, computed once per voltage by every run and emptied by
the walk, *What a run's points share* below), the run's index naming the point that
**computed** it (`taken_from`, one hop: a point taken over from a point itself taken over
names the run that ran it) — the one record — so a point taken over keeps the inputs it was
computed from, and their `.gathered-from`, whatever the new run gathered —
and the walk runs the points not done. **Cold** (`--cold`), nothing is taken over and every point
runs. Launch shows which points it takes over and which it runs, and asks once.
A warm launch with every point done is **refused**, naming the `--cold` line —
no run is opened with nothing to run in it
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 3,
operation 17). Every run is kept, and an I–V is
always one run whole — a transmission point that shares energies with a
finished calculation it reuses holds them in its own `shared/`, inside that
run ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8).

**The transmission takes one device run whole**: its first launch gathers each point's
`.TS.HSX` from the device's **newest** run, every point of it done — the rule
every hand-over follows ([`execution/job-system.md`](?doc=execution/job-system.md), *The task*, *What a stage takes, and
when*) — or is refused by that run's state, read by the one rule `status`
reads it by (`continuation.points_state`, *One door for each place* below),
with the way on: queued or running, the refusal counts its points done and
says to let it finish; never launched, it names the launch line; ended with
points not done — a walk that stopped among them included — it names those
points and says to launch it again, the next run taking the done points over
(`gather.transport_inputs`); never 0 V from one run and 0.4 V from another.

**What it costs to be wrong about a point.** A point that does not converge
within its iteration limit does not converge on the next walk either: the same
start, the same deck. To change it — the mixing, the iteration limit, a smaller
bias step — change the description and prepare it again, if it was never
launched; what a launched stage computes is not prepared again — the ways to
compute it as described are [`execution/job-system.md`](?doc=execution/job-system.md)'s *How the checkpoint supports
you*.

A **single-bias** calculation, and a **low-bias** one, have no `v*` level at
all — the degenerate case of the axis rule, not a special case of the layout.
Launched again, such a device is one stage like any
([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4): warm from its own
last run's `.TSDE`, or `--cold` from the seed's `.DM` — the per-point rule
above (taken over whole, never run again) is a run of points'.

**One door for each place.** Every reader asks these — prep, the gather, the
reuse decision, the walk, the done door, `status`, Task setup's count, the
record and the Results ladder:

| what is asked | the one door | what it answers |
|---|---|---|
| a swept stage's runs | `paths.attempts_in`, as every stage's | its `run-<n>/` folders |
| a prepared stage's points | its row's `point_folders` (`Job.point_folders`, [`execution/job-system.md`](?doc=execution/job-system.md) § 3) | the points prep wrote, in the listing order — frames outer, each frame's voltages as its prep listed them — whatever the description's bias list holds since¹ |
| a stage not prepared yet | the kind's declaration, `transport.points` (`PointsOf.rung_points`, `PointsOf.described`) | the description's points |
| a swept run's points | `transport.stages.points_in` | of the stage's points, the ones that run holds |
| the prepared point decks | `transport.stages.point_folders` | each one's folder below the stage |
| the folder a run holds at a point | `transport.stages.run_folder_at` | a point matched by its frame and its voltage among its stage's prepared points; for a stage run once, the run itself at its one point, frame 0 at 0 V² |
| a swept stage's row in `status` | `continuation.points_state`, the rule the gather asks too | the run's state, by every run of points' rule ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 4.4)³, and beside it the count with its axes⁴ |
| `status <stage>`'s listing | the same rows | what the run gathered and the run it continued from (its `run.json`'s `continued_from`, [`execution/job-system.md`](?doc=execution/job-system.md) § 5.4), then each point: its own word and why ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.3), where it came from — *taken over from* the point that computed it (its run index's `taken_from`), else what it started from — and what it alone took (a transmission point's device point). Every transport stage's `status <stage>` shows its gather the same way |

1. The description's points are compared with the prepared ones, and a
   difference is said: *changed since prepared: points: …*.
2. To a point of a stage downstream, a run upstream answers at any point only
   where what it hands on holds no bias: the seed and the leads, never a
   device that ran once, whose Hamiltonian is one voltage's. A transmission
   prepared as a sweep after its device ran once has no device point at
   another voltage, and its launch says so.
3. What is transport's in it: *running* between two points, or a step after an engine at work, while a job
   launched from this machine that holds the run is going (`joblist.is_going`,
   the answer `molbuilder jobs` gives) — never the job a reader runs inside, a
   sequence's, which reads its own runs of points by their points
   ([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0); a point
   taken over is the earlier run's, or the finished calculation's a reuse took
   it from ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md)
   § 1), so a run copied in whole walks none and reads *queued* only while its
   job is not over; a job cancelled in the queue, or a process that died
   before its first point, is a run that ended — *its job ended before any
   point started*, asked once of that job or else of the run door
   ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2);
   *finished* when every point's run finished, converged or not, the
   converged column saying the rest (*SCF NO* when a point did not converge).
   A walk that stopped among its points — some run, the rest not run — is a
   run that ended, failed, never one still queued; where no job holding the
   run is on file, or this machine cannot tell, the points' verdict is said.
4. The count, as a vibration's calls are counted
   ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.9) —
   `transport.run_words.count_words`, the kind table's `count`, the job's own
   count too:
   - *3 of 5 points done (1 frame × 5 voltages)*;
   - *3 of 5 points done, 1 failed, 1 not run (1 frame × 5 voltages)*;
   - *4 of 5 points done, 1 not done (1 frame × 5 voltages)* — a point that
     ran and did not converge, the converged column saying why;
   - a launch again's *5 of 5 points done, 3 taken over (1 frame × 5 voltages)*;
   - and *(between two points)* while the walk is between them, *(its step
     after the engine at work)* once every point has ended.

#### The frame axis (§ 2a.9) — a level for each axis that varies

A point is `transport.stages.Point` — a frame and a voltage, each `None`
when its axis does not vary — and one door answers a stage's points,
`described_points` (the frames the citation's, one answer, `rung.frames_had`:
the composed record's count, or before the first prep has written one, the
junction that prep will take — an extension's, or what the citation holds;
the voltages the description's) — what prep writes, recorded on the stage's
row (`Job.point_folders`), which every reader after it asks through the
kind's declaration (`transport.points`): the gather, the walk, `status`, the
record and the data file — with `point_folders` and `points_in` placing
them, and none asks which axis it is (the doors: *One door for each place*,
above). The record of a frame set — each frame's point and the frames' average
at each voltage — is [`engines/transport-results.md`](?doc=engines/transport-results.md) § 5's.

A device point is a frame and a voltage (§ 2a.9, *Both axes*), so a swept
stage's run carries a level for each axis that varies and none for one that
does not:

| frames | voltages (self-consistent) | a swept stage's run holds |
|---|---|---|
| 1 | 1, or the low-bias approximation | no level: `run-0/` itself |
| 1 | several | `run-0/v0/ v0.2/ …` |
| several | 1, or the low-bias approximation | `run-0/f000/ f001/ …` |
| several | several | `run-0/f000/v0/ f000/v0.2/ … f001/v0/ …` |

```
├── 01_seed/         run-0/      ← NO frame level: frame 0's density warms every frame
├── 02_electrode_L/  run-0/      ← NO level: the leads do not move
├── 03_electrode_R/  run-0/
├── 04_device/                   ← varies over frames and voltages
│   ├── f000/v0/ f000/v0.2/ f001/v0/ …   each point's prepared deck
│   └── run-0/                   one run: every point
│       ├── .gathered-from                          ← what its points took in common: the record alone
│       ├── tsgf/                                   ← the round's one pair, every frame's at that voltage
│       └── f000/v0/ f000/v0.2/ f001/v0/ …
└── 05_transmission/
    ├── f000/v0/ f000/v0.2/ f001/v0/ …
    └── run-0/   .gathered-from   f000/v0/ …   ← each holds its device point's .TS.HSX
```

The absence of a level *is* the statement that the result is shared. Nobody has
to be told; the tree says it. `f000` is frame 0, the set's reference (§ 2a.9,
*the frame token*).

**Where a frame differs from a voltage, and why.** Voltages chain within a
frame; frames are **independent**, each frame's first point starting from the
seed's density (§ 2a.9, *Both axes*). The seed is frame 0's geometry (the
approximate gate, § 2a.9: a nearby geometry's density is a start, not a
result). `status` counts *k of N points done (F frames × V voltages)* — *, m
failed* and *, j not run* beside it where points failed or are not run. Warm
and cold are as in *Launched again* above — a point not done starts as on the
first walk: rule 3 at the point, unchanged. Run here, any of these is left running in the background
unless waited on ([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0).

#### What a run's points share — the leads' surface Green's functions *(user, 2026-10-19)*

> *"we shall reuse the tsgf files wherever possible for a clustered
> calculation of transport when electrodes are shared, the only thing that is
> changed is the bridging components … otherwise we are wasting a lot of space
> and time on things that are the same"* · *"having 100 points in bias means
> 40GB file would grow into 4TB, that's too much"* · *"a special dir that
> basically stores this particular file in one place … such that this is
> easily managed, checked and it becomes easy to make sure only one file
> exist when working on a single bias point … the next bias point will remove
> other data, and save a new one there"*

**What the file is.** Before its first SCF iteration TranSIESTA computes, for
each lead, the lead's **surface Green's function** — a matrix over the lead's
orbitals — once for every energy point of its contour and every k-point in
the electrode plane, writes them to a file it reads back at every iteration
(`TS.Elecs.Out-of-core`, true by default), and names the file in the lead's
`%block TS.Elec.<lead>`. The file depends on the **lead** (its atoms, orbitals
and cell), the device's **cell and k-points**, the **spin**, the lead's
**chemical potential** — the voltage — and the **contour** (§ 2a.9, *Two kinds
of sharing*). Nothing of the bridge is in it: every frame of a run at one
voltage needs the same two files, and two voltages never share one.

**What it costs.** The size is the count of those matrices times the size of
one, as the engine itself estimates it (`m_ts_electrode.F90`
`print_Elec_Green`; its "GB" is 1024-based, `byte_count.F90`, as molbuilder's
is — GB throughout here):

$$
\text{size} \approx 16\ \text{bytes} \times (\text{lead orbitals})^2 \times \text{spins} \times \text{k-points} \times (\text{energy points} + 2)
$$

The Au–BDT–Au junction, from its own lead and device outputs:

| factor | value | where it comes from |
|---|---|---|
| lead orbitals | 1425 | the orbitals of the lead's `used-atoms`, which is the whole lead run (75 Au atoms, 19 orbitals each with this basis): the lead run's `initatomlists:` line |
| one matrix | $16 \times 1425^2\ \text{bytes} = 31.0\ \mathrm{MB}$ | complex numbers |
| spins | 1 | a restricted junction; a polarized one doubles the file |
| k-points | 13 | the 5×5×1 grid in the electrode plane, Γ-centred, counted as § 0.3, *What it costs*, says: 25 → 13 |
| energy points at 0 V | 123 | the equilibrium contour: a 10 eV pole energy at 300 K gives $\mathrm{int}(10 / (\pi\, kT)) = 123$ poles |
| per lead | $31.0\ \mathrm{MB} \times 13 \times 125 = 49.2\ \mathrm{GB}$ | what SIESTA printed: *Estimated file size: 49.170 GB* |

At a finite bias the contour holds a second set of poles (one per reservoir)
and a **line through the bias window**, from $-\lvert V\rvert/2 - \textit{cutoff} \cdot kT$ to
$\lvert V\rvert/2 + \textit{cutoff} \cdot kT$ at a spacing. On the test tree's small junction at 0.2 V
that is 123 + 123 + 46 energy points: 294 against 125 with the formula's
+2, 2.35 times the equilibrium file.

**Where it lives — one folder, one pair.** A device run keeps the files in
**`tsgf/`, a folder of its own inside the run**: `run-<n>/tsgf/`
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) *Directories*). The
folder's name is the vocabulary's — `warm-files.toml` `[transport]
scratch_dir`, the fourth fact a swept section states
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 4.2a), read from the
calculation's own copy of it — and every writer and reader of it takes it from
there, the device's deck among them; a copy that states none has no folder,
and the deck names the files beside the run's. The files are named on the
engine's own name with the voltage in it, `<label>.<voltage>.TSGF<lead>`
(`transiesta.lead_gf_file`: `AuBDT.v0.2.TSGFL`), and live nowhere else: a
point's folder never holds one.

Whoever opens a device run opens its `tsgf/` with it, through the one opener
(`materialize`, [`execution/project-layout.md`](?doc=execution/project-layout.md)
§ 1.6.2): prep for `run-0`, the launch for every run after. The folder is
Python's, as every folder of the tree is
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 7, invariant 6a),
and it is stamped with its `calcdir.json`, role **`scratch`**
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.4a, invariant 6b): the run
door reads the role, and the Results tab says *the engine's scratch of
the run above*, and the Results tab opens no file in it. **The checkpoint
saves the marker and never the files** — what a save and a restore do with an
engine's scratch is [`execution/checkpointing.md`](?doc=execution/checkpointing.md)
S1's and I2a's. Between them the files stay where they lie until the walk
empties the folder (below), `jobset scratch --empty` removes them
([`execution/job-system.md`](?doc=execution/job-system.md) § 5.3), or a launch empties a run never launched before it
fills it (`materialize.empty_run`). TranSIESTA opens the path as the deck
gives it and makes no folder (`m_ts_gf.F90`).

The device deck names each lead's file from the point's folder — `GF
../../tsgf/AuBDT.v0.2.TSGFL` from `f001/v0.2/`, `GF ./tsgf/…` from a run with
no level, which is the run itself (`stages.Point.to_run`) — and asks the
engine to reuse it: `GF.ReUse true`, the block's line, which outranks
`TS.Elecs.GF.ReUse` (`m_ts_options.F90`, `ts_electrode.F90`).

**A round is every frame's point at one voltage.** A run of points is walked
**round by round — voltage by voltage, every frame's point at a voltage
before the next voltage**: the bias loop outside, the frame loop inside.

```
round v0:    tsgf/ emptied, then
             f000/v0    writes tsgf/<label>.v0.TSGFL and .TSGFR
             f001/v0    finds them, checks them, reads them ("Using GF-file")
             f002/v0    the same
round v0.2:  tsgf/ emptied, then
             f000/v0.2  writes the v0.2 pair; its SCF starts from f000/v0's .TSDE
             f001/v0.2  reads it; starts from f001/v0's .TSDE
             …
walk's end:  tsgf/ emptied
```

- **One pair in `tsgf/`, the round's.** The walk script empties the folder as
  each round begins and once more when the walk ends. The emptying is a
  step of the walk script of its own (`submit._walk_script`): it stands
  before the first point of the round that this walk runs — a round whose
  every point was taken over has none — and after the last step of the
  walk, and it runs after a failed member too; a walk that is stopped —
  Ctrl-C, a lost terminal, a cancel, its time limit — starts no further step
  (its trap), so it empties nothing more. It removes the files the one
  answer names an engine's scratch, in that folder and nothing else — its
  globs rendered from the vocabularies molbuilder ships
  (`warmfiles.scratch_families`, through `submit._empty_scratch_fn`):
  `*.TSGFL *.TSGFR` — and only a walk that empties a folder carries the
  step. It writes one
  line to the walk's log, its time first (`date '+%Y-%m-%dT%H:%M:%S'`):
  what it removed, the size in `du`'s words — `[walk] <time> tsgf/
  emptied -- AuBDT.v0.TSGFL AuBDT.v0.TSGFR (99G)` — or `[walk] <time> tsgf/ empty`
  when it found none, or `[walk] <time> tsgf/ not there -- nothing
  emptied` when the run has no such folder. At every moment the folder holds
  the pair of the voltage being worked on, or nothing. A hundred voltages —
  49.2 GB a lead at 0 V (SIESTA's own estimate) and about 115.6 GB at 0.2 V
  (the size formula above, 292 energies) on the Au–BDT–Au junction of the
  table above — keep one pair on disk at a time, never the hundred, and a walk
  that reaches its end leaves nothing behind.
- **The pair's writer is the round's first point this walk runs** — when
  `f000/v0.2` was taken over from an earlier run, `f001/v0.2` writes.
- **The points are listed in the listing order.** The one door that answers a stage's
  points (`jobset.points.rung_points_of`: a prepared stage's as its prep wrote them,
  frames outer, each frame's voltages one chain) and everything that lists
  them — `status`'s rows, the record's
  `by_point`, the Results ladder — keep that order; the walk alone runs them
  round by round.
- **What a point starts from is the walk's rule** (§ 2a.9, *Both axes*):
  each later voltage starts from the same frame's previous voltage, which
  ran one round earlier. A frame whose point fails is skipped at every later
  round — its chain ends there — and the walk goes on with the other frames.
  A round's pair is emptied whether its last point succeeded or not.
- **Frames only** (one voltage, or the low-bias approximation) is one round
  at 0 V, the pair named `<label>.v0.TSGF<lead>` (`Point.bias_v`), emptied at
  the walk's end: such a device keeps nothing. **A device that runs once** —
  one frame, one voltage, no walk — keeps its one pair in its run's `tsgf/`;
  nothing comes after it to empty the folder, and `jobset scratch --empty`
  removes it once you no longer want it ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.3).
- **A walk that did not reach its end** — stopped by you, a kill, a time limit, a
  node lost — leaves the round's pair, or one file of it when the stop fell
  between the two writes, in that run's `tsgf/`. The run is yours to recover
  ([`execution/job-system.md`](?doc=execution/job-system.md), *What molbuilder does for you*): `status` names it on the device's
  row (each run's line under its name where the stage has several runs),
  `jobset scratch --empty` removes it once that
  run is no longer going (each run going keeps its own, [`execution/job-system.md`](?doc=execution/job-system.md)
  § 5.3), and a launch again opens the next run with an empty folder.
- **A walk that ends before its time limit** — its time check before a point
  finding the time the job has left cannot hold it, at the pace of the
  points this run computed — starts no further point and goes to its end:
  the pair emptied as at any end, the points not started *not run*, the run's
  `finish` said
  ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 4.8).
- **Launched again**, warm or cold, a run computes the pair of each voltage
  it walks once more; a point taken over never needed the file again. The
  files are an engine's scratch, which `warm-files.toml` `[transport]
  scratch` names and **one answer** says to every reader —
  `warmfiles.is_scratch`, over `warmfiles.scratch_families()`: the families
  every engine's vocabulary molbuilder ships names `scratch`, read once a
  process. No engine is asked, since no engine writes another's files, and
  a calculation's own `warm-files.toml` decides none of it. The checkpoint
  ([`execution/checkpointing.md`](?doc=execution/checkpointing.md) S1), `jobset scratch`, the take-over and the status
  line below ask it, and the walk's emptying is rendered from its families.
  The files are never
  gathered — no stage takes them (`stage_inputs`) — never carried, never
  taken over (a point taken over is copied without them), and never saved by
  a checkpoint.
- **The engine checks what it finds.** A later point at the voltage checks
  the file against its own deck before reading it (`check_Green`: spin, cell,
  atoms, coordinates, orbitals, Bloch expansion, the chemical potential, the
  k-points and their weights, every contour energy), says *Using GF-file* and
  reads it — or, failing the check, says so and stops the point with
  TranSIESTA's words (*Error in GFfile … Please move or delete*). The check
  reads the header: a point killed while writing the file leaves one the next
  frame's point accepts and then fails reading (*ERROR in reading GF file*),
  as does every later frame at that voltage in that run; the next round
  empties it, and a launch again computes it afresh. The walk runs points one
  after another, so no two write one file at once.
- **The transmission writes none**: tbtrans builds each lead's self-energy in
  core (`TBT.Elecs.Out-of-core`, false by default, `m_tbt_options.F90`), and
  its deck's electrode blocks say so in place of a `GF` line. The gather's
  agreement check reads the deck prep wrote for the upstream **at the point**
  it compares (`gather.prepared_deck`), so a device deck's `GF` path — the
  point's own words — agrees with the one that ran.

**Checked by the status verb, and said before the launch.** The device
stage's row — `jobset status` (after the row's detail, ` · ` between them,
and as its own `scratch` row in `status device`), the Task setup tab's stage
row, the Results ladder — carries one line about the files, read by one door
(`transport/gf_files.py`, `status_line`) from the files on disk and never
from a re-resolved description. The stage's row reads the newest run's
`tsgf/`, and where the stage has older runs says each run's after it, newest
first. The lines, as the door prints them:

| the device | the line |
|---|---|
| prepared, its leads not yet run | `tsgf/: one pair at a time; the size is known once the leads have run` |
| prepared, its leads run | `tsgf/: one pair at a time, about 49.2 GB a lead at 0 V and 115.6 GB a lead at 0.2 V (1425 orbitals × 13 k-points × 123 and 292 energies, with the lead's H and S)`¹ |
| launched, a run going or done | `tsgf/: the electrodes' Green's functions at 0.2 V, 2 files, 231.3 GB`, and the other lines of note 2 |

1. **Where the numbers come from.** The orbital count is read from each
   lead's newest run's output (the reading pass's `n_orbitals`). The rest is
   read from the device's prepared deck — any frame's at each voltage, the
   decks being the same across frames: the k-point grid, counted as TranSIESTA
   counts it (§ 0.3, *What it costs*), the pole energy and the temperature,
   the cutoff and the spacing, the spin. The other lines of a prepared device:
   - a frames-only or low-bias device has the 0 V number alone;
   - two leads that differ are said each: `L 49.2 GB, R 31.0 GB a lead at 0 V`
     and `(L 1425, R 1100 orbitals × …)`;
   - a lead's output that does not give its orbital count: `tsgf/: one pair
     at a time; the size cannot be said -- L: <its output's name> states no
     orbital count` (or `does not read: <why>`);
   - with the file switched off: `tsgf/: none -- the self-energies are kept
     in memory`.
2. **The other lines of a launched device.** A file counts when the one
   answer names it an engine's scratch (`warmfiles.is_scratch`: `*.TSGFL`,
   `*.TSGFR`).
   - One file: `tsgf/: one file, AuBDT.v0.2.TSGFL, 115.6 GB -- the round's
     pair being written` while the run is queued or running; `tsgf/: one
     file, AuBDT.v0.2.TSGFL, 115.6 GB -- a walk that did not reach its end;
     yours to remove` once it has ended — the newest run's by its state as
     `status` reads it (`gf_files.status_line`'s `going`), an older run's,
     which has ended, always the second.
   - More than one pair: `tsgf/: 4 files, 478.3 GB -- AuBDT.v0.2.TSGFL,
     AuBDT.v0.2.TSGFR, AuBDT.v0.4.TSGFL, AuBDT.v0.4.TSGFR; the walk leaves one
     pair at most, so these are an edit's`.
   - `tsgf/: empty` · `tsgf/: none -- the self-energies are kept in memory` ·
     `tsgf/: not there`.
   - A stage with several runs says each run's, newest first, each after its
     run's name: `run-1: tsgf/: the electrodes' Green's functions at 0.2 V, 2
     files, 231.3 GB; run-0: tsgf/: empty`.

**The levers** — two on the device's tab, one on the device's run card
(Task setup, [`web/task-setup.md`](?doc=web/task-setup.md) § 6.2b: a run setting, the catalogue's
`execution` category, which no stage's tab offers) and the k-point grid on the shared
panel (§ 2a.13); every one written explicitly, never left to the engine:

| lever | item | what it moves | a 49.2 GB lead, as an example |
|---|---|---|---|
| the k-points in the electrode plane | `kgrid` (the shared panel: one grid for every SCF stage) | the k-point count, linearly; it also converges the density and the transmission | 3×3×1 → 5 k-points: 18.9 GB |
| the equilibrium contour's poles | `negf_eq_pole_ev` | the pole count, $\mathrm{int}(E / (\pi\, kT))$: 10 eV at 300 K is 123 poles; fewer poles integrate the equilibrium density less finely; TranSIESTA refuses fewer than 20 | 5 eV → 61 poles: 24.8 GB |
| the bias window's spacing | `negf_neq_spacing_ev` — the `delta` of `%block TS.Contour.nEq.line`, 0.01 eV, TranSIESTA's own default | the line's point count, $(\lvert V\rvert + 2 \cdot \textit{cutoff} \cdot kT) / \textit{delta}$, rounded; coarser integrates the non-equilibrium density less finely | at 0.2 V, 0.02 eV → 23 line points in place of 46: 106.6 GB in place of 115.6 |
| no file at all | `ts_elecs_out_of_core` (the device's run card) — `TS.Elecs.Out-of-core`, true by default | false keeps the self-energies in memory and recomputes them at every SCF iteration: the disk to nothing, the time per iteration up by the recursion's cost; `tsgf/` stays empty | — |

The spacing's block is written at every device point, with the window the
cutoff gives: `from − cutoff kT − |V|/2 to |V|/2 + cutoff kT`, rendered from
`negf_neq_fermi_cutoff_kt` and never typed a second time. TranSIESTA reads it
only under bias. Its range is 0.001–0.1 eV, written as set when it gives the
window a point or more -- one point is a calculation like any other -- and
refused only when it gives none, naming the largest spacing that gives one
*(the user, 2026-11-15: "Only give error when you have no points")*; the
block is unread at 0 V, where there is no check.

#### Runs, and what is never overwritten

**A run is never rewritten** ([`execution/project-layout.md`](?doc=execution/project-layout.md)
§ 1.5): launching a stage again opens its next `run-<n>` — a sweep's done
points taken over, *Launched again* above.

The consequence for the workflow: **a parameter of a stage never launched is
changed and its group prepared again**; what a launched stage computes is not prepared again
— the ways to compute it as described are
[`execution/job-system.md`](?doc=execution/job-system.md)'s *How the
checkpoint supports you* — and the previous result stays in the folder's
history, a state to restore and compare
([`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 7.1).

#### How results move between stages

> **By copy, at the stage's first launch, with provenance recorded — never by
> reading another run's directory at run time.**

Before a stage runs, what it consumes is copied into its run's directory — the
rows of `stage_inputs`, as real files, never links (`materialize.hand_over`):
the device takes the seed's `<label>.DM` and each lead's
`<label>_L-electrode.TSHS` / `<label>_R-electrode.TSHS`; the transmission
takes the device's `<label>.TS.HSX` and the same two `.TSHS`. A run that has
points records once, in the run's own folder, what every point takes from one
run — the record alone (`submit._gather_sweep`) — and each point holds its own
copies of everything it takes — each transmission point its own device point's
`.TS.HSX` (the bias sweep above). The leads' surface Green's functions are
never among them: no stage takes them, and the transmission computes its own
in memory (*What a run's points share*). Three conditions gate every copy —
the upstream stage must have been prepared, its **newest** run must have
**finished** and run the same engine input as the deck prep wrote for that
stage (§ 6.1), and that run must actually hold the file — and each refusal
names what to do first. A record of what was taken from where lands beside
the copies (`.gathered-from`), so a transmission can always say which lead
runs and which device run it rests on. A stage launched again takes the
inputs its newest launched run was given, copied again from the runs its
record names (`submit._carry_the_gather`); `--gather` takes them anew from
the newest runs upstream, under the same gates ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4).

Copying rather than referencing is what lets a run directory hold everything it
needs: it survives being moved to a cluster, archived, or handed to someone
else.

### 2a.12 What the Results surface reads

What a transport calculation's results are and how each is read — a device
run's row while it runs, the record and the report composed from it, a
point's digest, the frame dimension, the data file `<label>.transport.nc`
and its export, the device's charges and `TS.dQ`, the current's direction —
is [`engines/transport-results.md`](?doc=engines/transport-results.md).

### 2a.13 The full map

Every parameter a transport deck can carry, classified by § 2a.3 and tiered by
§ 2a.4. Grouped by class, because the class is what a reader needs first: it
says where the value is edited, what it binds, and what changing it costs.

#### Class A — Shared · decided once · binds every stage (and every frame)

Edited in one panel. Changing any of these rebuilds every stage that reads it — all five, but `electrodes_bulk`, which the device and the transmission read alone.

| parameter | keyword | the decision it is | tier |
|---|---|---|---|
| `xc_functional` · `xc_authors` | `XC.functional` · `XC.authors` | **Level alignment** — where the molecular resonances sit relative to E_F. The dominant factor in junction conductance; plain GGA's underestimated gaps give overestimated conductance, often by one to two orders of magnitude ([`engines/transport-physics.md`](?doc=engines/transport-physics.md) § 1) | 3 |
| `basis_size` | `PAO.BasisSize` | Accuracy against cost, and **the coupling**: orbital tails carry the tunnelling across the contact | 3 |
| `pao_energy_shift` | `PAO.EnergyShift` | Orbital confinement radius. Aggressive confinement truncates exactly the tails that conduct — transport is more sensitive to this than a total-energy run | 3 |
| `mesh_cutoff` | `MeshCutoff` | Real-space grid: accuracy against cost, with egg-box error if too coarse | 3 |
| `electronic_temperature` | `ElectronicTemperature` | Fermi broadening — sets the leads' distribution functions; affects metallic SCF convergence and T(E) near E_F | 3 |
| `spin_treatment` · `unpaired_electrons` | `Spin` | Whether the physics is spin-resolved at all — restricted or unrestricted, TranSIESTA's two; a count left blank floats, since TranSIESTA holds no fixed total spin, and a stated one is written as stated, its stop said beforehand (§ 3.1's spin note) | 3 |
| *the pseudopotentials* · `psml_lib` | — | Must be the same set everywhere, and must match the functional: SIESTA runs the deck's functional and only prints an `xc_check` WARNING when the pseudo was generated with another. One set per calculation (`psml_lib`, `shared`), every stage built on it — for transport the set travels with a cited run, and comes from the person's directory for a cited pair (§ 3.1, [`engines/template.md`](?doc=engines/template.md) § 5) | 2 |
| `species_order` | — | **Structural, and easy to overlook.** It fixes the orbital ordering inside `.DM` and `.TSHS`. Two stages that order species differently write files the next stage cannot read correctly. Held by one rule, `chemistry.species_order` (I15, § 5) | 2 |
| `kgrid` *(its counts in the electrode plane)* | `%block kgrid_Monkhorst_Pack` | **The shared k-point grid** in the electrode plane (x, y). The leads and the device share one cell in that plane, and the device uses each lead as the bulk of its own electrode region — so both must be sampled on the same k-points, and TranSIESTA stops if they are not (§ 0.2). *(Advisory as to whether the density is converged; checkable that they agree)* | 2 + 3 |
| `kgrid_displacement` | same block | **The grid offset** — the same argument: an offset that differs is a different set of k-points, and TranSIESTA itself refuses a lead whose offset differs from the device's, on all three axes (`ts_electrode.F90:1209`). It acts in the electrode plane only — along z every stage's offset is 0 (§ 0.3a); Γ-centred on a hexagonal cell. **Cited, and written on every stage** (§ 0.3a; [`engines/siesta.md`](?doc=engines/siesta.md) § 6.1) | 2 |
| `electrodes_bulk` | `TS.Elecs.Bulk` | Whether the lead region inside the device takes the lead's own bulk Hamiltonian. True is right whenever the region really is bulk — which is what the region labels assert. **Shared by the device and the transmission**: TranSIESTA reads it for the device and `tbtrans` takes it as the default of its own setting, so the transmission must read the same value (§ 6.1b). **One value for those two stages only** (`shared` with `stages = ["device", "transmission"]`, 2026-10-11): the seed's and the leads' decks never write it, and the shared panel says which stages it is for ([`engines/template.md`](?doc=engines/template.md) § 5) | 3 |
| *the lead layer count inside the device* | — | Not a transport parameter at all: **geometry**, settled when the junction was built and relaxed. Screening must be complete before the lead boundary, or the self-energy attaches to a region that is not bulk-like. Transport **inherits and verifies** it | 2 |

#### Class C — Stage-local · binds nothing

**Every SCF stage carries its own** (seed, both leads, device — four independent
answers), **each starting from the cited run's mixer and criteria**
(§ 3.1). A bulk lead and an open-boundary NEGF cycle do not converge alike, so
one set for all of them is a compromise none of them asked for. **Declared, not
assumed**: each of these items carries `stages = "scf"` in the catalogue —
every stage whose role computes an SCF (the kind table's `computes`): the
seed, both leads and the device in transport; the relaxation, the force
constants and the optical stage in vibration — never the transmission, which
computes none (§ 6.1b). So the transmission's tab
does not offer them, its deck does not write them, and a per-stage override
naming one there is refused where it is written ([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 10).

| parameter | keyword | the decision it is | tier |
|---|---|---|---|
| `mixing_weight` | `SCF.Mixer.Weight` | How aggressively this run mixes | 3 |
| `pulay_history` | `SCF.Mixer.History` | How many previous steps it mixes from | 3 |
| `dm_tolerance` | `DM.Tolerance` | What counts as converged here | 3 |
| `h_tolerance` | `SCF.H.Tolerance` | The Hamiltonian's criterion, beside the density's | 3 |
| `dm_energy_tolerance` | `DM.EnergyTolerance` | The free-energy criterion's value | 3 |
| `scf_energy_converge` | `SCF.FreeE.Converge` | The switch that arms it — the value alone does nothing | 3 |
| `scf_must_converge` | `SCF.MustConverge` | Whether failing to converge stops the run or lets it continue | 3 |
| `max_scf_iter` | `MaxSCFIterations` | A **budget, not a target**: it says when to stop trying. Reading it as a convergence setting is a common and costly misreading | 3 |

**The electrodes own:**

| parameter | keyword | the decision it is | tier |
|---|---|---|---|
| `electrode_kz` | `%block kgrid_Monkhorst_Pack` | **The leads' k-points along z, which decide the lead's Hamiltonian and Fermi level.** A lead is genuinely periodic along z; the device builds its self-energy from the lead's H and S, shifted by the lead's own E_F less its chemical potential (`m_ts_electrode.F90:1462`), so too few k-points put every transmission feature at the wrong energy (§ 0.2). 100 by default; recommended 50–200, warned outside, 0 refused (it samples nothing) [`SiestaManual542`]. **Per lead**, not shared: an asymmetric junction has different materials on the two sides | 3 |

**The device owns:**

| parameter | keyword | the decision it is | tier |
|---|---|---|---|
| `negf_eq_pole_ev` | `TS.Contours.Eq.Pole` | Where the equilibrium contour's poles sit on the imaginary axis | 3 |
| *the equilibrium contour* | `TS.Contours.Eq.Pole`; no `contour.eq` in `%block TS.ChemPot.<name>` | **Stated by its pole energy, never left to the engine**: the device's `TS.ChemPot` blocks write no `contour.eq`, so TranSIESTA counts the poles from `TS.Contours.Eq.Pole`, the row above¹ | 2 |
| `ts_elecs_eta_ev` | `TS.Elecs.Eta` | The leads' self-energy broadening in the device's NEGF loop. 1 meV, TranSIESTA's own default, written | 3 |
| `negf_neq_spacing_ev` | `delta` in `%block TS.Contour.nEq.line` | **The bias window's energy spacing**, 0.01 eV — TranSIESTA's own default, written at every device point with the window the cutoff gives (§ 2a.11, *What a run's points share*: a lever on the leads' files); the block is unread at zero bias | 3 |
| `ts_scf_dq_converge` · `ts_scf_dq_tolerance` | `TS.SCF.dQ.Converge` · `TS.SCF.dQ.Tolerance` | **The device's charge check.** On (TranSIESTA's default), the NEGF cycle counts as converged only when the device's electrons are off by less than the tolerance — blank is not set, TranSIESTA's thousandth of the electrons on the atoms that are not buffer atoms (`m_ts_options.F90`, `scfconvergence_test.F`). Off lets a run whose density has stopped changing finish with its charge off; SIESTA writes the Hamiltonian the transmission reads only on convergence (`final_H_f_stress.F`). With `ts_dq` `fermi`, TranSIESTA holds the cycle unconverged while `dQ` exceeds 0.01 electrons, whatever these say (`siesta_forces.F90:446–452`) | 3 |
| `ts_dq` | `TS.dQ` | **What corrects the device's charge** — `none` (TranSIESTA's default, `ts_dq.F90:75–76`), `fermi` (the device's E_F moved inside each NEGF cycle until the charge is within 0.01 electrons, the cycle held unconverged until it is) or `buffer` (the excess placed on the `buffer` atoms; TranSIESTA stops without any). Written as chosen at every voltage the device runs. What each does, and what was measured: [`engines/transport-results.md`](?doc=engines/transport-results.md) § 9, *The device's charge, its reference energy, and `TS.dQ`* | 3 |
| `negf_neq_eta_ev` | `TS.Contours.nEq.Eta` | The non-equilibrium contour's broadening of the device. **Inert at zero bias** — there is no non-equilibrium window to integrate. **Blank is not set** — the line is not written and TranSIESTA takes a tenth of the smallest lead broadening; **0 is written as 0** — no broadening on the device, a value of its own (below) | 3 |
| `negf_neq_fermi_cutoff_kt` | `TS.Contours.nEq.Fermi.Cutoff` | How far past each lead's Fermi level the bias window reaches, in kT. 5, TranSIESTA's own default, written. Below 2.5, where TranSIESTA stops the run (`m_ts_contour_neq.f90:141-144`), it is written as stated, the settings gate saying so beforehand, as information (`transiesta.MIN_NEQ_FERMI_CUTOFF_KT`; the user, 2026-11-02) | 3 |

1. **The equilibrium contour, in full** (§ 6.1c). With no `contour.eq`,
   TranSIESTA takes its continued-fraction branch. Unwritten, the pole energy
   is TranSIESTA's own $\pi \cdot 60 \cdot kT \cdot 0.7$ — about 42 poles
   (`m_ts_chem_pot.F90:313–319`), under the 50 the manual asks for; on a real
   device that lost 29 electrons on the first NEGF step, before any mixing,
   where 123 poles conserved the charge. An energy that gives fewer than 20
   poles at the run's temperature is written as stated, the settings gate
   saying so beforehand, as information — TranSIESTA stops on it. The pole
   count is no setting: on this deck shape TranSIESTA derives it from the
   energy and overwrites the count keyword, so the deck states the count
   beside the energy.

**The transmission owns** — the panel tuned by running again: none of it
binds anything, so it runs again against an unchanged device with no NEGF
cycle — seconds on a test junction, days on Au–BDT–Au (§ 1.2).

| parameter | keyword | the decision it is | tier |
|---|---|---|---|
| `transmission_emin_ev` · `transmission_emax_ev` | `%block TBT.Contour.window` | The energy window T(E) is evaluated on. A feature outside it does not exist in the output | 3 |
| `transmission_n_points` | same block | Resolution. A resonance narrower than the spacing is invisible | 3 |
| `tbt_k_grid` | `TBT.k` | **The transmission k-point grid** in the electrode plane (x, y), for T(E). A grid converged for a total energy is routinely far too coarse for a transmission. **Left blank, the rule answers it**: three times the shared k-point grid, worked out when the deck is written, so it follows the shared grid; set, it is the person's, and it is warned if it is coarser than the shared grid (§ 0.2, § 0.3b) | 3 |
| `tbt_elecs_eta_ev` | `TBT.Elecs.Eta` | Lead self-energy broadening: too large smears real resonances flat, too small turns them into noise | 3 |
| `tbt_contours_eta_ev` | `TBT.Contours.Eta` | The device Green function's broadening. **Blank is not set** — not written, and tbtrans takes a tenth of the smallest lead broadening; **0 is written as 0** — none (below) | 3 |
| `tbt_t_eig` | `TBT.T.Eig` | Eigenchannel decomposition — what turns one number into a picture of which orbital pathway carries the current | 3 |
| `tbt_t_bulk` · `tbt_t_all` | `TBT.T.Bulk` · `TBT.T.All` | The pristine-lead baseline; every electrode pair rather than the first | 3 |
| `tbt_verbosity` | `TBT.Verbosity` | How much tbtrans writes to its log — the log only, never the transmission. 5 is tbtrans's own default | 3 |
| `tbt_progress` | `TBT.Progress` | How often tbtrans states its progress and its estimate of the time left — every so many per cent of each spin pass's k-point × energy loop; the log only, never the transmission. 5 is tbtrans's own default, written explicitly (`m_tbt_options.F90`); a long transmission is followed more closely at 1, and 0 states it at every step of the energy loop, one energy point per MPI rank (`m_tbt_trik.F90` 884) | 3 |
| `tbt_dos_gf` · `tbt_dos_a` · `tbt_dos_elecs` | `TBT.DOS.*` | Where on the molecule a transmitting state sits; which lead it is fed from; the bulk leads' own DOS | 3 |

**Per-stage output preferences** — no effect on the answer, so each stage
answers for itself:

| parameter | keyword | note |
|---|---|---|
| `write_coor_xmol` | `WriteCoorXmol` | Single points, so one record each. *(`write_forces` and `write_coor_step` are fixed by the stage — Class D)* |
| `write_hs` | `SaveHS` | Writes `.HSX`, a post-processing file. **Not** what the ladder consumes — the device reads the leads' `.TSHS`, written by a different keyword |
| `write_molwatch_log` · `verbose_comments` | — | Monitoring, deck commentary |

#### Class D — Role-fixed · nobody decides

Exposing these as controls would offer a choice with one correct answer.

| parameter | keyword | what the role fixes | tier |
|---|---|---|---|
| `solution_method` | `SolutionMethod` | The stage's identity: a closed periodic warm-up, a bulk lead, an NEGF device. It declares the SCF stages too (`stages`, Class C's list): on transport the role answers it; on the vibration ladder, where it is a choice, the declaration is what keeps it off a stage that runs no SCF | 1 |
| *the k-points along z* | `%block kgrid_Monkhorst_Pack` · `TBT.k` | One k-point, offset 0, on the seed, the device and the transmission — the device and the transmission are open along z and both engines force one point there, and the seed's density is only their starting point (§ 0.2). It is the third component of `kgrid`, `tbt_k_grid` and `kgrid_displacement`, which no stage reads as a choice: drawn locked on the form, and another value refused on every door (`kmesh.fixed`, [`engines/siesta.md`](?doc=engines/siesta.md) § 6.1) | 2 |
| *the leads write their Hamiltonian* | `TS.HS.Save` | A lead that omits it concludes having produced nothing the device can attach to | 1 |
| *each lead's label* | `SystemLabel` | Derived by `prep` from the calculation's label (`task.label`, § 3.4.1) — the template's `system_label` reaches no transport deck: the stem the device's `TS.Elec` reference is built from | 1 |
| `bias_voltage_v` | `TS.Voltage` | The bias point this stage's deck is for: the description's axis (`task.bias`) names it, and each point's device and transmission decks carry its own (§ 2a.10) | 1 |
| `write_forces` · `write_coor_step` | `WriteForces` · `WriteCoorStep` | Every step's forces and coordinates in the output, which molbuilder reads back — fixed on every SIESTA run that runs an SCF, not only here: the seed, the leads and the device; the transmission writes neither (§ 6.1b; [`engines/template.md`](?doc=engines/template.md) § 6.4). **The device's forces are not computed**: its continued-fraction equilibrium contour switches TranSIESTA's forces off whatever the deck asks, and it says so — *ALL FORCES AFTER TRANSIESTA HAS RUN ARE WRONG* — setting the energy-density matrix the stress is built from to zero too; so no surface shows a device's force or stress, each saying why instead ([`model/parse.md`](?doc=model/parse.md) § 5d.5, § 5d.6; the user, 2026-10-17) | 1 |
| `tbt_solution_method` | `TBT.SolutionMethod` | `BTD`, on the transmission: the only method tbtrans has — any other word stops it (`m_tbt_options.F90:490`). Written, so the deck says what runs | 1 |
| `ts_hartree_fix` | `TS.Hartree.Fix` | `C`, on the device: the plane where the Hartree potential is held, which follows from the transport axis — always the cell's third, along z. TranSIESTA's own default is that axis's letter; any other spelling, `-C` included, is a different request it warns about (`m_ts_hartree.F90:50-72`). Written, so the deck says what runs | 1 |
| `tbt_spin` | `TBT.Spin` | `0`, on the transmission: every spin channel computed — both of a polarized device, the one of any other — since a transmission point is done, and read by the record, with both (§ 6.1). `1` or `2` would compute one channel alone *(the user, 2026-10-25)* | 1 |

*(No atom is wrapped: every stage's atoms are placed by the engine offset
([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md)
§ 6.0), a rigid translation that cannot reorder a lead's range.)*

**Blank and 0 are two answers** *(user 2026-10-11)*. On the two
device broadenings — `negf_neq_eta_ev`, `tbt_contours_eta_ev` — the engine's
own rule, when no line is written, is *a tenth of the smallest lead
broadening* (`m_ts_contour_neq.f90`, `m_tbt_contour.F90`), and an explicit 0
is a different calculation: no broadening on the device, which TranSIESTA and
tbtrans both take. So **blank means not set** — the item has no value, the
deck writes no line, and its not-set comment says which rule applies
(`script_emit.not_set_line`) — and **a number, 0 included, is written as that
number**. A template written before 2.1.0, which meant *not set* by a 0
here, is read so: its 0 read as not set
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b, its row;
[`process/changelog.md`](?doc=process/changelog.md) 2.1.0).

#### Class E — Machine · per stage · changes no answer

The leads are small cells, the device runs the NEGF cycle, and the
transmission's cost grows with its k-points and energies — on Au–BDT–Au it is
the long step (§ 1.2) — so these *should* differ across stages, and none of
them changes the answer.

| parameter | note |
|---|---|
| `mpi_np` · `omp_threads` · `max_memory_mb` · `gpu_count` | the allocation |
| `block_size` · `parallel_over_k` · `diag_algorithm` · `use_gpu` | how the diagonaliser is decomposed across ranks |
| `ts_solution_method` | `TS.SolutionMethod`, the device's: how TranSIESTA inverts the device matrix — speed and memory, never the answer. `BTD` (TranSIESTA's default, which its manual recommends) or `full`; `MUMPS` exists only in a build with that library, which the packaged SIESTA is not, so it is not offered. Set on the device's run card, and written, so the deck says which ran (`m_ts_options.F90:180`) |
| `ts_elecs_out_of_core` | `TS.Elecs.Out-of-core`, the device's: whether the leads' surface Green's functions are kept as files (true, TranSIESTA's own default) or recomputed in memory at every SCF iteration (false: no `tsgf/` file, more time per iteration) — § 2a.11, *What a run's points share* |

#### Deferred

| parameter | why |
|---|---|
| `net_charge` | Held over with gating (§ 2a.7). In NEGF the charge is set by the leads' chemical potentials, so for a neutral junction it is moot; a gated or electrochemical junction is a separate design. **Declared and enforced** — the catalogue row carries `calculations = ["optimization", "vibration"]`, so no transport template offers it; the transport kind fixes its charge at 0 (the kind table's `charge`), so a transport config that states another is said to have no effect (`metadata.check_inactive`), every stage written at 0, and describe and every prep warn of a cited run recorded at another, the junction computed at 0 on that geometry (`citation_defaults.charge_finding`). A charge that no stage wrote would run a charged junction neutral without a word — TranSIESTA does not complain, and the transmission curve is simply for a different molecule |

### 2a.14 The map in the code

#### The declarations

| | in the code |
|---|---|
| **Class A · Shared** | the **template**, `<label>.template.toml`, written by `molbuilder describe` with its values **defaulted from the cited relaxation** and editable thereafter |
| **Class C · Stage-local** | `Stage.overrides`, with **`stages`** on the catalogue row — a list of stages, or the set `"scf"`, every stage that runs an SCF — saying which stages may own each item |
| **Class D · Role-fixed** | **`role = [...]`** on the row — the stage itself answers it, as `allocation` rows are answered by the machine and `citation` rows by a cited run (§ 3.4.1). A `role` item is not a form field, not a stage-table column, carries no value in a template of that kind, and no stage override, pin or sweep may set it. **Its answer is put into the stage's config by `resolve`** — the catalogue's `value`, or the stage's own in `role_values` (the device's `transiesta`), or the bias point it renders — so the section writes it like any other item, and no block types the line |
| **Class E · Machine** | `allocation` items |
| the results that propagate | the DAG in `stage_inputs`, taken at each stage's first launch by `transport_inputs` |

#### Every stage renders through the framework

```mermaid
flowchart LR
    T["<b>the template</b><br/>Class A, defaulted from<br/>the cited relaxation"]
    O["<b>this stage's overrides</b><br/>Class C"]
    T --> R["<b>resolve</b><br/>→ ParameterSet<br/><i>with provenance</i>"]
    O --> R
    R --> S["<b>spec_for</b><br/>(struct, cfg, names=,<br/>calculation='transport')"]
    ST["<b>the structure this<br/>stage describes</b>"] --> S
    S --> D["<b>DeckSpec</b><br/>layout as a table"]
    D --> P["<b>prepare_deck</b><br/>validate · render · write<br/>· read back · check gate"]
    P --> F["the .fdf<br/>+ .validation.txt"]
```

**And the structures are two, out of one file** — which is why one seam
renders every stage:

| stage | the structure it describes | where it comes from |
|---|---|---|
| seed · device · transmission | the **junction** | the cited relaxation, sorted |
| electrode_L · electrode_R | the **lead** | *the same file*, `extract_electrode_model(dev, "L-electrode")` — a subset selected by region label, then `as_structure()` |

Every SCF stage's deck carries `MaxSCFIterations` and `DM.Tolerance` from the
description, with provenance; the transmission's deck carries no SCF setting
(§ 6.1b).

#### The lead's k-point grid, which makes the physics visible

A lead's deck writes its k-point grid as three rows — one per axis, the count
on the diagonal and the offset last:

```
    4    0    0      0.0     ← in the electrode plane (x, y): the SHARED
    0    4    0      0.0        k-point grid, the device's too, because the
                                lead is the bulk of the device's electrode
                                region (TranSIESTA checks it)
    0    0  100      0.0     ← along z: MANY k-points, because a lead is a
                                periodic bulk crystal, and its Hamiltonian
                                and Fermi level are what every self-energy
                                is built from and aligned to (§ 0.2)
```

The device writes `1` in that third row. That is not a disagreement — it is
**the definition of an open boundary**: along z the device does not repeat,
the leads' self-energies stand in for everything beyond it, and that is the
reason the leads are computed in runs of their own at all.

#### The NEGF electrode blocks — one emitter

The NEGF electrode blocks are written by one emitter
(`transiesta.emit_electrode_declarations`), measured against the 5.4.2
binary: TranSIESTA identifies each electrode by a **contiguous atom range**,
and an off-by-one computes transmission through a region that is not the
molecule *and converges while doing it*.


---


### 2a.15 What `restart` means for a ladder *(the device's answer: the user, 2026-10-05)*

`restart` is a property of an **iterative** calculation: *when this run starts,
does it pick up where a previous one left off, or begin from the atomic
densities?* On the optimization ladder it governs a relaxation that may take
days.

A transport ladder is **four single points and one post-processing step**, so
the question does not mean the same thing on every stage, and on one of them it
means nothing at all.

| stage | does it iterate? | the state a restart would pick up | is "continue vs clean" worth asking? |
|---|---|---|---|
| `seed` | an ordinary SCF | its own last `<label>.DM` | barely — its whole output *is* a `.DM`; one not converged continues from its own (§ 2a.11) |
| `electrode_L` / `electrode_R` | an ordinary SCF on a bulk lead | none — a lead declares no restart file | **no** — launched again, a lead runs from its deck alone; a bulk lead is cheap to run again |
| `device` | **the NEGF SCF — the expensive one** | its own previous `<label>.TSDE`, **and** the seed's `.DM` as a starting density | **answered by the sweep** (§ 2a.11): a point starts from the seed's `.DM` (0 V) or the `.TSDE` of the closest point before it that ran, and one not done runs again from that start in the next run |
| `transmission` | **no SCF at all** — `tbtrans` reads a converged Hamiltonian and integrates | nothing | **no. There is no state to continue** |

**So the question is answered per point** *(user, 2026-10-05; the run rule
2026-10-08, § 2a.11)*: a point starts from a hand-over — the seed's density at
0 V, the closest point's before it that ran after it. A point not done when its run
ends is run again in the NEXT run's fresh point folder, from its hand-over
start — never continued from its own density, since a run is one start and to
continue is to launch again
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.1). Once
done it is taken over whole into every later run and never run again, because
a converged point is a fixed point and running it again only repeats it. (A
device with no point level has no points to take over: launched again, it is
a stage like any, § 2a.11 above — the row above says so.) Launched again,
the seed continues from its own last `.DM`, a lead runs from its deck alone,
and the transmission has no iteration to resume. Which files carry, and
when: `siesta/warm-files.toml` `[transport]`
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 4.2a).

**The two hand-overs, and how SIESTA reads each.**

* The seed's `.DM` reaches the device's first point through `DM.UseSaveDM`,
  which the device deck writes. That is a *hand-over between stages*, not a
  restart — the arrow runs seed → device and never back.
* A later point starts from the `.TSDE` of the closest point before it that ran, copied
  in as its own `<label>.TSDE`, and **TranSIESTA reads it under
  `DM.UseSaveDM`**, the same keyword as the `.DM` and true by default (5.4.2's
  `m_new_dm.F90` tries the `.TSDE` only when it is set): finding a `.TSDE` in the
  directory, TranSIESTA takes it as the starting density, and *"this is then
  considered a continuation run"*, skipping the periodic start (the manual's
  TranSIESTA *Description*). The binary's own words, measured
  2026-09-16: *"Attempting to read DM, EDM from TSDE file"*, and
  *"Forcefully requested initialization of the DM, however the DM/TSDE file
  does not exist!"* A point's own `.TSDE` is the engine's state at that point,
  and it is never taken over for a point not done (§ 2a.11) — the next run's point starts
  from its hand-over, and the walk copies a hand-over only into a point it
  has not begun, so a point's own density is never overwritten by another's.

**Is `DM.UseSaveDM` honoured in a TranSIESTA run?** Measured against SIESTA
5.4.2's own binary: yes. The one path that overrides it is a geometry
relaxation — *"DM re-use not allowed. Resetting DM at every geometry step /
DM.UseSaveDM overridden!!"* — and a transport stage is never that: none of the
five decks carries an `MD` block, by design (the kind excludes the relaxation
driver, § 3.4.4).

**Why the missing keyword is not the hazard it looks like.** The electrode
stages write no restart keyword at all, and SIESTA reads `<label>.DM` whenever
the file is there whatever the deck omits (`DM.UseSaveDM` is true by default,
the manual's *SCF loop*) — so in principle a lead could warm-start from stale
state without being asked. In practice every run folder is opened **empty**:
its first run is given the stage's own files and, at its first launch, its
kind's gather, and nothing else (a stage takes no `--from`,
[`execution/job-system.md`](?doc=execution/job-system.md) § 5.4); a run launched again,
warm, is given copies of what its own newest run left of the restart files
the stage declares — the seed's `.XV` and `.DM`, the device's `.XV`, `.DM`
and `.TSDE`; the leads declare none — the state to continue from, not a stale one (§ 2a.11). Nothing stale
is there to pick up, and a run script started in a run that already holds a
start refuses, naming `jobset launch`
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.1).

**Does the lead need `TS.DE.Save`? No — the manual says when a lead's density
is read** (TranSIESTA's electrode options, `TS.Elec.<>.DM-init` and
`TS.Elecs.DM.Init`). The device reads a lead's density only when told to
overwrite its electrode regions' starting density with the bulk one: the
option's default, `diagon`, never does; `bulk` does, and *"requires the DM
file for the electrode to be present"*; and *"only force-bulk will have effect
if $V \neq 0$"*. No stage's deck writes either option, so
every stage takes the default, `diagon`, and no lead's density is read: the
lead's `.TSHS` (`TS.HS.Save`, I13) is the whole of what the device needs from
it. A person who sets `bulk` (read at 0 V) or `force-bulk` (read at any bias)
needs the lead run to save its density, `TS.DE.Save` — the case worth knowing,
which a run of the default deck could never have revealed.

*(The decks write neither value, so the answer holds whatever a finite bias
does to the option. `TS.Elec.<>.Bulk` is another option — whether the device
holds the electrode region's Hamiltonian bulk, true by default (the manual) —
and does not decide whether a lead's density is read.)*

### 2a.16 A calculation that reuses a finished one

A wider question asked of a finished calculation is a new calculation, in a
folder of its own, that copies in what the finished one computed and takes
its points over: [`engines/transport-reuse.md`](?doc=engines/transport-reuse.md).

## 3. How to run it (the CLI)

The road is the transport calculation, through the ordinary `jobset` verbs:

```bash
# 0. relax the junction as an ordinary task (electrode layers labeled
#    L-electrode / R-electrode and held), and let it finish.

# 1. describe the transport calculation: one slot, the finished run
molbuilder describe --calculation transport --engine siesta \
    --bundle BDT-Au/transport/BDTTrans \
    --slot junction=BDT-Au/optimization/JunctionRelax/01_coarse/run-2 \
    --bias 0.0,0.2 --no-low-bias-approximation

# 2. prep the task -- every group at once: the seed and both leads (group 1),
#    the device (2), the transmission (3) -- then launch group by group:
#    group 1 as one job; the device once the seed and leads have finished,
#    its first launch gathering what it consumes from their newest runs;
#    then the transmission, from the device's.
molbuilder jobset prep task   --bundle BDT-Au/transport/BDTTrans
molbuilder jobset launch task --bundle BDT-Au/transport/BDTTrans --mode submit
#    ... and again for the device (a bias sweep launches as ONE walk
#    walking the points), and again for the transmission
#
#    OR THE WHOLE LADDER AS ONE JOB, each group launched when the one before
#    has finished (job-system.md § 6.0, *A sequence of groups*): one
#    allocation, the largest any group asks for, the time limits summed -- a
#    transmission with GPU use off runs on its cores inside a GPU allocation.
molbuilder jobset prep task   --bundle BDT-Au/transport/BDTTrans \
    --group 1 --group 2 --group 3 --one-job
molbuilder jobset launch task --bundle BDT-Au/transport/BDTTrans \
    --group 1 --group 2 --group 3 --mode submit

# 3. read the deliverable back
molbuilder jobset summarize task        # -> <label>.transport.json + <label>.transport.nc + the I-V table
```

| Command | Does | Code |
|---|---|---|
| `molbuilder describe --calculation transport` | describe the transport calculation: the junction citation, the bias list, the five fixed stages | `transport/describe.py` — the kind's `describe` part, which the command line asks and the Transport tab's Describe takes too |
| `molbuilder describe --calculation transport --reuses <finished> [--slot junction=<set>] [--window LO,HI [--finer N]]` | describe a calculation that reuses a finished one, starting as its description and its composed junction, whole — `--bias` and `--low-bias-approximation` set what they set; `--slot junction=` cites a frame set whose frame 0 is the finished junction in its place ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 5, *A frame set of the same junction*); `--window` fits the transmission window to the finished grid, written as the transmission's own values ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8) | `transport/describe.py`, `transport/reuse.py`, `transport/window.py` |
| `jobset prep task [--group N ...]` | show the groups, offer every group that needs a prep and is preparable — a changed one among them ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.0, checkpoint 2a); compose (sort · gates · extract) on first contact — the frame count taken from that composition, for every stage planned in the same prep — then render each picked group's decks; no gather | `jobset/prep.py::prep_task`, `prep_calculation`, the stage `transport_rung_of` |
| `jobset launch task [--group N] [--stage <stage>]` | send the next group whose upstream has finished — gathering each stage's inputs at its first launch (`--gather` takes them anew on a launch again); a group as one job; a bias sweep's device or transmission goes as one job walking its points; several `--group` as one job launching each in turn, each stage gathering from the runs the groups before it just finished ([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0, *A sequence of groups*) | `jobset/_cli.py::_launch_unit`, `jobset/submit.py::_plan_member` (the run of points planned), `jobset/submit.py::_points_walk` (its walk) |
| `jobset summarize task` | parse TBtrans output → `<label>.transport.json` (the report) and `<label>.transport.nc` (the data file, [`engines/transport-results.md`](?doc=engines/transport-results.md) § 6), print the I–V table | `transport/record.py`, `transport/datafile.py` |
| `jobset scratch [--empty] [-y]` | list the leads' surface Green's function files (`*.TSGFL`, `*.TSGFR`) the calculation's runs hold — a device that ran once, a walk that stopped before its end — each with its stage, size and path; a run still going keeps its own — held by a job launched from this machine that is going or whose state this machine cannot tell, or read queued or running by the run door — each kept file said with why; `--empty` removes the rest after one question, `remove them? [y/N]` ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.3) | `jobset/_cli.py::scratch_cmd`, `jobset/runstatus.py::scratch_answer`, `jobset/materialize.py::scratch_in` |

**Gotchas:** the citation names a run's folder or a pair's `.xyz`
explicitly (§ 3.1 below) — nothing is ever picked for you; a citation
re-pointed after a stage is prepared leaves the junction's record composed for
the old one, so a gather refuses until a prep composes it afresh (§ 1.1, *The composition record*),
and a stage prepared from the old record is refused at its launch — the way
on is to prepare every group again while none is launched, or, once one is,
its way back ([`execution/job-system.md`](?doc=execution/job-system.md)'s *How the
checkpoint supports you*); `--bias` must start at `0.0`
(a list starts from equilibrium).

### 3.1 What you can cite, and what it brings

#### What you can cite

A bare structure is not citable: it brings no pseudopotentials and no record
of how it was relaxed. A relaxation SIESTA was given by hand brings no record
of how it ended.

A transport calculation starts by pointing at one of two things: **an
optimization's run of molbuilder's own that has finished** — a folder — or **a
structure pair that records the optimization its geometry came from** — its
`.xyz` — one frame, or a frame set (§ 2a.9) whose every frame states its
weight, their sum 1 ([`model/structure.md`](?doc=model/structure.md) § 2.2f).

**Settings** here means what every stage of the calculation must agree on: the
basis, the exchange–correlation functional and its authors, the mesh cutoff, the
orbital energy shift, the shared k-point grid, the electronic temperature and the
spin. § 2a.3 calls them shared, and § 5 is why they cannot differ between the
leads and the device.

| what you point at | it holds | you get | the settings come from |
|---|---|---|---|
| **a finished optimization's run** — its folder, `<calc>/<NN>_<stage>/run-<n>` | the run the folder is (`runs.run_of`), read as the Results tab reads a run: its result (`runs.openable`) parsed by the registry — every geometry step with its cell — its labels, held atoms and box (`runs.declared`), its record (`run_info`: `info.calculation`, `info.relaxation`), all through `runs.view_of`; its launch record and the run script's conclusion (`runrecord.ending`); its pseudopotentials | geometry · labels · **settings** · how it ended and what it converged | the deck that actually ran, its record through `parse.contract.contract_of` |
| **a structure pair** — `<name>.xyz` and its `<name>.molstruct.json` | the frames; the labels; `info.calculation`, the record of the optimization frame 0 came from — its engine, its deck and the deck's `contract` (basis, functional, mesh cutoff, k-point grid, temperature, spin, charge, and how its SCF converged), written by `contract_of` when the pair was saved (the Results tab, `molbuilder xv2xyz --from-run`) | geometry (every frame) · labels · **settings** | the pair's `info.calculation.contract`; the pseudopotentials from the directory you give that holds them all |

**What is refused, and the way on** — each by name, at describe where it
can be seen then, else at prep (how each is read: *How the citation is read*,
below):

| what you cite | how it is refused | the way on |
|---|---|---|
| a folder of a calculation of another kind — a vibration's stage, run or call (its `relax` call among them), or a transport stage's — however it stands | as *not an optimization's run*, its calculation's kind named (*How the citation is read*) | cite an optimization's run, or a pair saved from one |
| a finished optimization whose output reports a self-consistent field alone — it relaxed no geometry | as a run that *relaxed no geometry* | cite an optimization's run that relaxed the junction |
| a folder no calculation claims, or one where nothing was launched | as holding no run of ours | relax the junction through `molbuilder describe` → `prep task` → `launch task`, then cite that run; its name and where it sits in the tree never matter |
| a run that ended with an error (exit code ≠ 0) *(the user, 2026-10-25)*, or whose job ended without concluding — killed outright, cancelled, its process gone *(the user, 2026-11-11: "refuse at describe too")* | at describe, before anything is written, and at prep | launch the relaxation again and cite the run that finishes, or cite another optimization's run |
| a run cited while still going that then fails | at prep, the same way | a new folder citing the run that finishes |
| a run still going | not refused at describe — describing ahead of a finishing relaxation is legal — but composing from it is: you may plan against a run in flight, but you may not build a deck from a geometry that is still moving | prep once it has finished |
| a run whose deck was written before the order was recorded | by name ([`model/atom-index.md`](?doc=model/atom-index.md) § 4.2, I9) | — |
| a pair with no `info.calculation` | by name: a bare structure brings nothing to default the settings from | a pair saved from a run (the Results tab, `molbuilder xv2xyz --from-run`) |
| a frame set whose weights break the rule | naming the frames that state none, a weight that is not a number, or the sum | `frameset.with_weights` or `frameset.equal_weights` ([`model/structure.md`](?doc=model/structure.md) § 2.2f) |
| a cited pair edited all the same | by name at the next prep (*The pair's condition*, below) | a new or changed frame set is a new file, cited by a new transport calculation |
| a structure that states no cell | as an `error` that names what is missing (I14, § 2a.9) | commit it on the Modify card's Cell tab |
| a folder to describe into that is the cited run's, or below it | before anything is written, naming that calculation (*A calculation's folder is its own*, below) | describe into a folder of its own |

**A frame set runs its seed and both leads on frame 0** (§ 2a.9: electrodes
once, seed once); its device and transmission run per frame, a point each
frame and voltage (§ 2a.11).

**A calculation's folder is its own.** A calculation does not live inside its
own input, nor inside any other calculation's folder
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 7, invariant 2a):
describing into the cited run's folder, or a folder below it — inside the
calculation that ran it — is refused before anything is written, naming that
calculation (`describe.refuse_described`, which every door that describes
asks) — every later prep would otherwise write into the finished run it cites.
A pair is a file, so no folder is inside it.

**The pair's condition** *(user, 2026-10-09, of the pair: "… should use the same
convention as in structure optimization: the user should provide the directory
that holds all pseudopotentials"; "the record of transport shows where the
files are copied from")*. The pair carries `info.calculation` (a pair with
none is refused, the table above). The pseudopotentials come from the directory the person gives —
`molbuilder describe --psml-lib DIR`, written as the template's `psml_lib`, the
person's (on the Transport tab, the shared panel's field, shown exactly when
the citation is a pair, [`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 2) — required as it is for a structure
optimization, copied into the calculation by prep, and the transport
calculation's record shows where they were copied from: its template's
`psml_lib` row, and the seed deck's note naming that directory; `--psml-lib` is refused for a cited run, whose
pseudopotentials come with it, and required for a pair — one rule, asked by
the kind's one describe (`citation_defaults.check_pseudopotentials`, from
`transport.describe`, which `molbuilder describe` and the Transport tab's
Describe both take). **Once a calculation
cites a pair, leave the pair alone** *(the user, 2026-10-10: "effort should
be tell user what not to do")*: a new or changed frame set is a new file,
cited by a new transport calculation (`molbuilder describe`). The pair's two files
are pinned by their sha256 in `slot-provenance.json`, as a cited run's files
are, and a pair edited all the same is refused by name at the next prep,
saying so — the one comparison of a pair with its record,
`workingcopy_structure.pair_files_changed` (a file changed since, gone, or
never pinned), which the pages' frame-set card asks too, to say it ([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 2).
A frame set's
per-frame conditions (§ 2a.9, *What makes a set citable*) are checked at this door, frame by frame, naming
the frame, before anything runs; its weights held to the weights' rule
(the table above), every other row carried as written, nothing checked of it
([`model/structure.md`](?doc=model/structure.md) § 2.2f) —
the electrode atoms' stillness is
this door's own check (`compose.frames_moving_the_leads`, § 2a.9), said,
never a stop. The pair's axis kinds are its own across the transport axis, and z
is transport (§ 5 I8). The principal-layer condition is TranSIESTA's own
check, for a cited run and a cited pair alike (§ 6.3).

**And how its SCF converged** *(the user, 2026-10-09: "go with way 1")*:
the cited deck's mixer and criteria — `SCF.Mixer.Weight`,
`SCF.Mixer.History`, `DM.Tolerance`, `SCF.H.Tolerance`, `DM.EnergyTolerance`,
`SCF.FreeE.Converge` — start every SCF stage (the seed, both leads, the
device), each marked *from the junction you cited*. Unlike the settings above they
are not shared: each SCF stage carries its own and may change it on its tab
(§ 2a.13) — the device's, which converges unlike the periodic runs, most
often. The iteration cap and must-converge are how much compute, not how it
converged, and are not taken. Read through the one fdf reader
(`parse.fdf.parse_fdf_params`) into the recorded contract (`contract_of`,
its `SCF_RECORD_KEYS`), so a pair saved from a run carries them too.

> **The spin comes with the citation too**: the cited run's `spin_treatment`
> and `unpaired_electrons` are the defaults, so a polarized relaxation is never
> cited into a non-polarized transport calculation without a word — read from
> its deck, in any word SIESTA accepts — a cited
> run carrying a net charge is said by name, the junction computed neutral
> (§ 2a.7), and a spin left blank
> is decided ONCE, on the whole junction, and handed to every stage, whose deck
> says where it came from
> ([`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md)
> § 2a, ES1, ES7). A spin-polarized junction's transmission is read in both
> TBtrans channels, each kept in the data file, and its conductance is read on
> their average, (T↑ + T↓)/2 (`transport/conductance.py`, `per_spin_channel`;
> [`engines/transport-results.md`](?doc=engines/transport-results.md)).
>
> **Two spin channels at most, and the count floats** *(2026-09-30)*: TranSIESTA
> runs `restricted` and `unrestricted` only — it stops at the device's start
> on more than two spin components (`m_transiesta.F90`) — and never a fixed
> total spin: the device
> dies on `Spin.Fix` (*"Fixing spin is not possible in TranSiesta"*,
> `m_ts_options.F90`), and a lead's fixed spin aligns its Fermi levels to
> spin-up. A transport calculation offers every treatment SIESTA runs all the
> same (`offered`, [`engines/template.md`](?doc=engines/template.md) § 6.3a): under
> `non-collinear` or `spin-orbit` the seed and both leads run, and
> TranSIESTA's stop is said beforehand on every stage, as information, the deck
> written as set (`transiesta.STOPS_ON_SPIN`); under `unrestricted` a
> blank count floats by that rule, a cited run's fixed count is not defaulted
> into the template (it is left blank, and floats), and a stated count is
> written as stated, TranSIESTA's stop said beforehand as information, never
> refused ([`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md)
> ES6; the user, 2026-11-02).

**What is said about how it ended.** The citation carries the run's conclusion
line and what its output says it converged — *geometry yes* / *geometry NO*,
the status verb's own reading (`RunStatus.converged_words`) — into the
provenance (`slot-provenance.json`: `evidence`, `relaxation`) and onto the
Transport tab's meta line — a run still going said in the run door's words
(`runs.state_of`) — so a geometry that did not converge is cited knowingly: the geometry handed over is then the last step SIESTA wrote, not a
converged minimum. The record serves the verdict as data beside the words
(`provenance.slot.relaxation.converged_ok`), the kept words read back by their
writer (`_run_ending.verdict_read`), and the report decides on it, never on
the words.

> **The settings are DEFAULTED, never sealed** (§ 2a.7). The cited run's values
> land in this calculation's own template and you may change any of them
> afterwards — a change applying to all five stages at once, because there is
> one template. Relaxing with a cheap basis and then transporting with an
> accurate one is ordinary practice and is what that ruling exists for.

#### How the citation is read

`task.json`'s `slots.junction` names the citation by its tree-relative path; the
citation door classifies it by what the path is (`compose.classify_citation`,
its `CITATION_CONDITION`).

**A run's condition is that it is a run of ours, read through the run door**
*(2026-10-09)*. The folder is a run's own, `<calc>/<NN>_<stage>/run-<n>`,
and the run door reads it (`runs.run_of`,
[`execution/architecture.md`](?doc=execution/architecture.md) § 3.2). What it left is read through
the run door as the Results tab reads a run (`runs.view_of`): the last
geometry step of its result, in its cell, with its deck's labels and its
record; the first step is where the relaxation started, for the lead gate's
*held means unmoved*. No file of the run is opened by its name.
Launched by `jobset launch`, so its launch record and the run script's
conclusion say how it ended (`runrecord.ending`); a folder with neither holds
no run of ours (refused, the table above). Every deck molbuilder writes from
a labelled structure carries the labels' block.

**A cited folder is read in one order: what it is, then how it stands, then
what it left** ([`execution/running-a-job.md`](?doc=execution/running-a-job.md)
§ 4.2, *What a run's result is fit for*). **What it is** is the kind of the
calculation that claims it, read from its description (`task.json`, through
`runs.place_of`) for any folder a calculation claims, a run or not, never
from its output: a transport calculation cites the kind its row of the kind
table names (`cited_kind`, an optimization — the kind its cited deck's order
is judged by too, `atom_index`); a folder of any other kind is refused as
the table above says *(the person, 2026-12-30, asked whether a vibration's
`relax` call stays citable: "Refuse it")*. **How it stands** is its state
(*Classifying is not composing*, below), asked of the run door
(`runs.state_of`) — a run of one, once its kind has passed. **What it left**
is read last: a finished run's verdict, *geometry yes* or *geometry NO*,
carried knowingly (*What is said about how it ended*), or a run that
*relaxed no geometry* (the table above); `compose._classify_run` asks no
verdict before the kind and the state.

**A cited run in an engine's order** *([`model/atom-index.md`](?doc=model/atom-index.md) § 4)*.
**A cited run's geometry crosses back first** —
its relaxed structure and its starting geometry (the leads' *unmoved* gate
compares the two), restored to the user order through the run's own
order record by the run door's one read of a run's geometry,
`runs.steps_of`, which `_run_geometry` asks — and the composer sorts it for
TranSIESTA from there ([`model/atom-index.md`](?doc=model/atom-index.md) § 4.2,
I3, I4); a run whose deck was written before the order
was recorded is refused by name ([`model/atom-index.md`](?doc=model/atom-index.md) § 4.2, I9). The starting geometry stays in the
user order: the leads' *unmoved* check compares each atom of the sorted junction
with itself there, and its warning names atoms, through the junction's own
answer, `Structure.map_to_user_index` — no map by hand, and no translation into
the engine's order but the sort's ([`model/atom-index.md`](?doc=model/atom-index.md) § 4.2, I3). The composer sorts by the key the
transport calculation's decks are written by, the one table
(the pair's `atom_order`, `kind_table.atom_order`). A cited pair is in the user order, as
every pair molbuilder writes for a person is ([`model/atom-index.md`](?doc=model/atom-index.md) § 4.2, I1).

**One reader takes both kinds' settings** (`citation_defaults.citation_answers`):
a cited run's deck through `contract_of` when the transport is described, a
pair's record as `contract_of` wrote it when the pair was saved — one mapping
onto the catalogue's names ([`model/parse.md`](?doc=model/parse.md) § 5b), so the two kinds cannot
default a template differently.

**Classifying is not composing.** A relaxation still running has a launch
record and no conclusion; classification RECORDS that, and composing from it
refuses (the table above). A run whose job ended with an error or without
concluding — its completeness *partial, final* (`failed`) — left no relaxed
junction, and a folder citing it could never be prepared — nor pointed at
another run, one calculation being one structure. One rule,
`compose.refuse_failed_citation`, which describe asks and prep asks before it
composes, refuses it in its words (the table above); the Transport tab shows
them ([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 2).

---

### 3.2 Where transport sits in the seven floors

[`execution/architecture.md`](?doc=execution/architecture.md) § 2 is the
project's own top-down: seven floors, and one rule — **a floor may call down
and return up; it may never reach across.** Floor 2 is the *description*
(`task.py`, and the template beside it). Floor 3 is *plan & render* — *"asked-for
+ machine → a list of jobs, **and the text of every file**"* — and its files are
named: `resolve` · `siesta/input` · `pyscf/input` · `runwrap`.

Transport sits on the floors like every kind: its ladder (`transport/stages`)
and decks (`transport/deck`) on floor 3; its gather, stage builder, reuse,
describe and points on floor 4; its sum on floor 6
([`execution/architecture.md`](?doc=execution/architecture.md) § 2.1).

Every stage's deck is rendered on floor 3 from a `ParameterSet` through
`spec_for` → `DeckSpec` → `prepare_deck`, with its validation report and check
gate: a deck written from literal strings outside floor 3 would fix its keyword
set in code, so no template value, form or `task.json` could reach it. The
template holds what the person asked for. A transport stage is prepared by
prep's one table of steps. A stage's memory and threads are `allocation` items,
never template values.

---

### 3.3 Transport is a calculation kind

Transport's rows are in the one catalogue, tagged
`calculations = ["transport"]`
([`engines/template.md`](?doc=engines/template.md) § 6.3); what a transport template
holds is § 3.4.

---

### 3.4 The template — its shape, and the reasoning for that shape

A template item answers *what is this parameter*. Transport needs two further
questions answered that no existing kind has had to ask, and the shape follows
from keeping each on the axis that already owns it.

#### 3.4.1 The first axis: WHO ANSWERS the item

Every other kind has essentially one answerer — the person, with the scheduler
answering the handful of allocation rows. Transport has **five**, and sorting
the parameters this way is what makes the rest of the design fall out.

| answerer | what | how the template says it |
|---|---|---|
| **the person** | the transmission window and grid, the TBtrans outputs, broadening, the NEGF contour, the leads | an ordinary item with a `value` |
| **the citation** | basis, energy shift, XC functional + authors, mesh cutoff, the shared k-point grid, electronic temperature — the **electronic contract** | a `citation` item: filled once at `molbuilder describe` from the cited run into this calculation's template, with its source; the person may change it ([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 1) |
| **the description** | job label, the bias list | the label is the description's (`task.label`); every stage's SystemLabel is spelt from it, and the template's `system_label` reaches no transport deck. The bias is `task.json`'s own `bias` list, because it is the sweep axis (§ 2a.11) |
| **the machine** | memory ceiling, thread count, ranks | run settings — no template item; the job request's run cards, answered at `prep` (portability, goal G1 of [`engines/template.md`](?doc=engines/template.md) § 1.2; § 2 there) |
| **the geometry** | which atoms are electrode / bridge / buffer, which are held | **not an item at all** — [`engines/template.md`](?doc=engines/template.md) § 7's structure exclusion; it travels in the `.molstruct.json` sidecar and the deck's ATOM-METADATA block |

One more answer is nobody's choice: a Class D `role` item is answered by the
stage itself — its role in the kind (§ 2a.3, § 2a.14).

A stage's memory cap and thread count are `max_memory_mb` and `omp_threads`:
`allocation` items answered by the job request's run card, never template
values ([`engines/template.md`](?doc=engines/template.md) § 2; portability, goal G1 of § 1.2 there). The citation row
is the one that needs a name, and § 3.4.3 gives it.

#### 3.4.2 The second axis: WHICH STAGE'S DECK carries the item

This is **not** a new key on the item. `DeckSpec.layout` already exists for
exactly this and is declared as *"deck layout is engine knowledge and stays with
the engine — but as a table rather than as control flow"*, with `Section.items`
naming which items go in which part of the deck.

So transport supplies **four layout tables**, selected by the `stage_token` that
`spec_for` already receives:

| stage | deck shape | items in its layout |
|---|---|---|
| `seed` | an ordinary SCF | the electronic contract; no TS/TBT rows |
| `electrode_L`, `electrode_R` | a bulk lead | contract + `electrode_kz` (its k-points along the lead's periodic axis, z) |
| `device` | the NEGF SCF | contract + `TS.*` contour rows + the chemical potentials; the shared k-point grid in the electrode plane and one k-point along z ([`engines/siesta.md`](?doc=engines/siesta.md) § 6.1) |
| `transmission` | **its own text** | the `TS.*` junction description `tbtrans` reads plus the `TBT.*` rows; the binary is `Job.program = tbtrans` (§ 6.1b) |

*(The layouts that render each: § 6.1a.)*

An item absent from a stage's layout is simply not written into that stage's
deck. No control flow, no per-item stage key, and the whole mapping is readable
as a table. *Which is also why a tab can offer what its stage's layout leaves
out, and nothing at run time says so: each value a stage's tab offers is set
alone on that stage, its group prepared again, and the deck prep wrote asked
whether the engine reads another input — a row per value, from the tab's own
schema (`tests/test_transport_on_a_real_junction_e2e.py`).* Verified: nothing downstream of `spec_for` is stage-aware — the
stage token only names the file — so four shapes need no framework change.

#### 3.4.3 The citation is a source, the way the scheduler is a source

[`engines/template.md`](?doc=engines/template.md) § 6.4 already carries the *state* transport's electronic contract needs:

| state | means | who acts |
|---|---|---|
| no `value` | declared, unresolved | a surface asks, or `prep` fills |
| `value` set | chosen | honoured verbatim |
| absent from the file | not a parameter of this calculation | the engine's own default |

A cited deck that omits `MeshCutoff` answers nothing for it: the row is
written valueless with source `default`, shown *not chosen*, and the deck
marks the documented default as nobody's choice ([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 5).

What [`engines/template.md`](?doc=engines/template.md) § 6.4 lacks is the *source marker*. `allocation` is the existing precedent
— *a source outside floor 2 answers this item, and writing a value here is
refused* — and the citation is structurally the same kind of source. **So the
one framework extension this design asks for is a sibling of `allocation` on the
same axis.**

It puts *"who answers this"* on the axis
[`engines/template.md`](?doc=engines/template.md) § 6.4 already owns: both refusal
doors read one declaration, and any later kind whose values arrive from a
cited result inherits it.

#### 3.4.4 What a transport template contains, end to end

```
  the one catalogue                        <label>.template.toml
  ─────────────────                        ─────────────────────
  the SIESTA rows                          the rows that survive the filter,
   − the rows tagged for other kinds        values from the form; the contract
     (relaxation, restart, MD output,       rows carry the cited value,
      vibration, optical)                    valueless only where the citation
   + the transport rows                     answered none
     (calculations = ["transport"])        + transport's own rows, with values
                                           (no run setting: the job request's)
```

The narrowing is the framework's own: `template_with_values(cfg,
engine="siesta", calculation="transport")` runs `select(parsed,
engine="siesta", calculation="transport")`, which keeps an item a transport
calculation carries (`Item.carried_by`: its `calculations` names transport, or
names none). Tagging the rows of the other kinds is what makes the
subtraction happen; every other shared item comes along because it genuinely
applies.

---

### 3.5 How it is implemented — the road, named

One direction, and every step is a function.

```
  catalogue.template.toml            the master — transport's rows live here
        │  select(engine="siesta") + calculations filter
        ▼
  template_with_values(...)          → <label>.template.toml        floor 2
        │                              task.json beside it (slots, bias, stages)
        ▼
  jobset prep task --group <N>       on the machine that will run it
        │
        ├─ composed_for_prep(...)    THE ONE NEW INPUT MODEL: the junction
        │                            record read (junction_record), or, with
        │                            none usable and nothing launched,
        │                            compose_junction: copy the citation, sort,
        │                            gate, derive both electrode cells
        │
        ├─ resolve(template_text, task, allocation=…, stage=…,
        │          run_settings=…)
        │       the template ⊕ the stage's own values ⊕ its run card
        │       → ParameterSet, with provenance; the cited values are
        │       already in the template, written at describe
        │
        ├─ spec_for(struct, config, names=…, calculation="transport")
        │       → DeckSpec(layout=<one of the four tables>)
        │
        ├─ prepare_deck(spec, struct, cfg, path)
        │       validate → render → write → READ BACK AND CHECK
        │       → the deck, its .validation.txt, the USER-CUSTOM zone
        │
        └─ the job's facts: the transmission's Job.program = tbtrans,
                the device's scratch_dir = tsgf; run-0 opened

  jobset launch task [--group N | --stage <stage>]
        ├─ a stage's first launch (or --gather): gather.gather_sources —
        │       the three gates, then the inputs copied into the run
        └─ sends what prep wrote — its header to the scheduler, or its
                run script here; a run of points goes as one walk, its
                walk script written by the launch (submit._points_walk)
```

The only transport-specific code in that chain is the **input model** —
`compose_junction` and the citation fill.

### 3.6 What holds — the checkable outcome, in floor order

Each line is falsifiable, and ordered by § 3.2's floors.

**Floor 3 — render the text of every file.**

1. **Transport renders through `spec_for(struct, config, names=…,
   calculation="transport")` → `DeckSpec(layout=…)` → `prepare_deck`**, the
   path `siesta/input` takes. The NEGF electrode block is
   `transiesta.emit_electrode_declarations`, one `Block`, because an
   off-by-one in a contiguous atom range computes transmission through the
   wrong region *and converges* (§ 2a.14). A device deck has one writer: a
   second writer reading another config stopped SIESTA before its SCF loop.
2. **No keyword's value syntax is written by hand.** A `%block` is written by
   the block emitter, a list by the list emitter, so a form the parser
   rejects is structurally unavailable — and so is the next one nobody has
   found. The `TS.*` and `TBT.*` values are catalogue items with their notes
   (§ 6.1b): written through the section walk, where the check gate sees each
   line — `TS.Voltage`, a `role` item, among them — and the T(E) window's
   three values through the stage's own block, each asked of the framework's
   door and written with its note, the k-point grid block's precedent.
   `TBT.k` is always the block, which carries the offset (`kmesh.write`,
   [`engines/siesta.md`](?doc=engines/siesta.md) § 6.1; why, § 6.1b). `TBT.HS` is a stage line
   derived from the label, with no row.
3. **Every stage deck has a `.validation.txt` and a USER-CUSTOM zone**, and a
   deck that fails its own read-back check refuses instead of running. A
   keyword typed in a stage's USER-CUSTOM zone is the same engine input in the
   run and in the deck the gather compares it with — the deck prep wrote for
   that stage, its point's for a stage with points (`gather.prepared_deck`;
   § 6.1) — and in the deck a prep renders, which keeps the zone
   (`gather.rung_deck_now`, `script_emit.merge_user_custom_from_target`).

**`prep` is the conductor, not a decider.**

4. **Prep has no transport arm.** The compose, the electronic state and the
   points are the transport stage's own steps in prep's one table, and the
   gather the entry's
   ([`execution/script-preparation.md`](?doc=execution/script-preparation.md) § 3.0).
   The compose hands to `resolve`, so a transport run has a `ParameterSet`
   with provenance, and `--pipeline-log` prints the resolve step and every
   value's source.

**Floor 2 — hold what the person asked for.**

5. **The deck carries what the description says**: the engine's full section
   set, and `MaxSCFIterations` / `DM.Tolerance` reach every SCF stage *from the
   template*, with provenance — from the **description**, not from the
   citation, which only supplies the defaults (§ 2a.7, ruling 1).
6. Every stage resolves a `SiestaConfig`; the region-label vocabulary is
   `transport/sort.py`'s.
7. The transport form is generated from the catalogue
   (`catalogue_to_form_schema`).
8. `varies` on a transport description is every item the stages' own values
   name (`jobset.ladder.fresh_varies`), because Class C is per stage by design
   (§ 2a.3); the preflight ([`engines/stages.md`](?doc=engines/stages.md) § 6.6) has
   no transport branch.
9. Every transport parameter is a catalogue row, so
   `tests/test_catalogue_agreement.py` covers them like every other row.
10. `electrode_kz` is reachable from a description — invariant I9.
11. Every parameter with a physical constraint has its guard where it is
    declared, in particular the transport axis of any k-point grid: every
    stage's k-point grid is decided in one place (`kmesh.py`), and the
    transport axis of `kgrid` and `tbt_k_grid` is a component the kind fixes,
    refused on every door ([`engines/siesta.md`](?doc=engines/siesta.md) § 6.1). A
    kind's science is keyed on the kind, never on a config class.

**Floor 2 names no machine.**

12. `max_memory_mb` and `omp_threads` are `allocation` items, answered at
    `prep`, not fields of a description.

### 3.6a The stages on the seam

**The transport arm is a render argument.** `siesta/input.py::spec_for`
dispatches `calculation == "transport"` to the kind's own module
(`transport/deck.py`), which owns its layout — the arrangement PySCF's
`vibration_deck` has, whose own note states the rule: *"the kind is a RENDER
ARGUMENT, like the stage's names: the seam stays ONE per engine."* The
transport arm forwards the structure, its config, the stage token, the
electronic state, the point, the scratch folder and the contours, and refuses
by name the render arguments it does not read — `vibration`, `part`, `trial`.
`spec_for` takes no cell: a transport deck's cell is the composed junction's
own (§ 2a.9).

**Transport decks reuse the engine's sections.** The SCF, convergence,
iteration-limit, spin, parallel and output keywords are in `siesta/layout.py`'s
existing sections — `SCF_SECTION`, `SCF_TAIL_SECTION`, `FREE_ENERGY_SECTION`,
`OUTPUT_SECTION`, `mpi_section`, `spin_section` — and the transport layouts
reuse those objects. That is § 3.3 made structural: transport is
a calculation kind on this engine, so its SCF settings are this engine's, not a
second copy. The same goes for the syntax door (`layout.line`) and the check
gate (`layout.check_rules`). A keyword with a value is a **section item**,
resolved from its catalogue declaration; structural text is a **Block**,
lifted whole.

**The restart group is written in both states.** SIESTA reads
`<SystemLabel>.DM` when the file is there whatever the deck omits
(`siesta/input.py`), so a deck that says nothing warm-starts from whatever the
directory holds. It is written from the same declaration
`warm_declaration` promises to carry.

**The gather compares the engine input, never bytes.** A framework-rendered
deck carries a timestamp and molbuilder's records, so the gather asks whether
the run ran the same engine input (§ 6.1): comments — molbuilder's records and
stamps among them — are not compared, nor the run settings' keywords; the run
record and the report ask the same door (`deck_record.same_calculation`,
[`execution/job-request.md`](?doc=execution/job-request.md) § 6).

**A stage's mixer and SCF criteria** are the cited deck's where it states them
(§ 3.1); otherwise the catalogue's — `SCF.Mixer.Weight 0.02`,
`SCF.Mixer.History 8`, `DM.Tolerance 1.0e-05`, `DM.EnergyTolerance 1.0e-04
eV` — each marked not chosen in the deck.

**The kind's validator** (`validation/transport.py`,
`validate_transport_kind`) reports the pole energy against the temperature,
warns of vacuum where the crystal continues (I12), and checks the transmission
window against the bias; it invents no bias threshold (§ 2a.10).

**The fill from the citation** is `transport/citation_defaults.py`'s alone,
once, into the template ([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 1).

---

### 3.8 The parameter surface

The Transport tab — choosing the citation, the shared panel and the
per-stage form, a value nobody chose, checking the decks, the markers and
the doors that read them, one panel per engine, the k-point grids as a
person meets them — is [`engines/transport-tab.md`](?doc=engines/transport-tab.md).

## 4. Region labels drive everything

The five stages are all derived from **per-atom region labels** on the input
device. What each label means — `L-electrode`, `R-electrode`, `bridge`,
`buffer`, `interface` — is
[`model/structure-annotations.md`](?doc=model/structure-annotations.md) § 5,
the vocabulary's home. What transport does with them:

- **Every atom is exactly one of `L-electrode`, `R-electrode`, `bridge`,
  `buffer`** — an unlabelled atom has no place in TranSIESTA's atom order —
  so a junction labelled with only the two electrodes is refused as it is
  composed, naming the atoms. `bridge` is **not** a TranSIESTA block — no
  `%block` is emitted for it — but it must be assigned, not omitted:
  implicit in the DECK, explicit in the LABELLING.
- **`buffer`** atoms are excluded from the NEGF region (`TS.Atoms.Buffer`).
  Their place: prep's sort lays the junction out as
  `[buffer][lower lead][bridge][upper lead][buffer]` — buffer atoms at both
  outer ends (`transport/sort.py`; the `transport` sort key,
  [`model/atom-index.md`](?doc=model/atom-index.md) § 3).
- **`interface`** places no atom and does not change the partition: it flags
  contact atoms inside `bridge` for projected-DOS analysis.
- **The leads are two exact names**, `L-electrode` and `R-electrode`
  (`transport.sort.ELECTRODE_LABELS`; user, 2026-10-02: *"these are just two
  matching names"*). **A transport run is 2-terminal**: the ladder builds two
  leads (`electrode_L`, `electrode_R`), and the sort places only
  `L-electrode`, `R-electrode`, `bridge` and `buffer` — an atom that carries
  none of the four is refused. Any other label, `tip-electrode` included,
  rides along, the person's (below). TranSIESTA's own electrode names are
  free strings in `%block TS.Elecs`; the emitter writes `L` and `R`.
  *(Only the two names are leads: a third would make the device deck declare
  a lead whose `.TSHS` no stage writes.)*

**The names, and what each is for, are the kind table's** — the leads' on
their roles (`lead`, its sentence `about`), `bridge` and `buffer` in the
kind's `regions` ([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3):
the sort reads them there, and the server hands them, each with its sentence,
beside every structure MolView holds, so the label palette offers them and
keeps no copy. `interface` places no atom, and is the palette's own
spelling ([`web/molview.md`](?doc=web/molview.md)).

**Any other label is the user's.** TranSIESTA reads the canonical 2-terminal
set plus `buffer`; a structure carrying any other region label still runs,
that label rides along untouched, and nothing refuses it, warns about it or
reads a meaning into its name ([`science/validation.md`](?doc=science/validation.md)
§ 5; user, 2026-10-02).

**Emitter behavior** (`transiesta.py::emit_electrode_declarations`,
`_find_electrode_regions`): the two leads are found by name, **the lower
first, as `sort.electrode_orientation` answers** — the one door the sort asks
to put that block's atoms first, so the lead the deck anchors at the start is
the one the atom list begins with — and the modern SIESTA 4.1+/5.x syntax is emitted — one
`%block TS.Elec.<name>` per lead (`L-electrode` → `L`, `R-electrode` →
`R`), a `%block TS.ChemPots` + per-name
`%block TS.ChemPot.<name>`, and `SolutionMethod transiesta`. **`%block TS.Elecs`
lists the leads by label, `L` first**: tbtrans writes the transmission of each
pair of leads in the order this block lists them (`m_tbt_save.F90`), and the
record reads the pair `L-R` (`transiesta.LEAD_PAIR`), so the file it reads is
`…AVTRANS_L-R` on a junction labelled either way round. The list places no
lead: each lead's place is its own block's `elec-pos`, always written — the
manual lists it among the four lines a lead's block must carry — so
TranSIESTA's default placement (the first electrode the first atoms, the last
the last) is never relied on, with buffer atoms or without. **Placement and
bias have different owners**: the LOWER electrode gets `semi-inf-direction -A3` and
`elec-pos begin` at its first atom, the upper one `+A3` and `elec-pos end`
at its last (decided by z — it is where the lead physically continues),
while the `Left`/`Right` chempot binding follows the region's own NAME
(`L-electrode` → `Left` → $\mu = +V/2$). On a junction labeled the reverse of the
usual convention these name different blocks, and the deck says so in a
comment above the chempot blocks. Atoms labelled `buffer` emit
`%block TS.Atoms.Buffer`. The legacy flat
`TS.HSFileLeft/Right` keys still parse but lock a closed 2-terminal topology; the
`TS.Elec` syntax unlocks multi-terminal, Bloch expansion, per-chempot contours.

```fdf
SolutionMethod  transiesta
%block TS.Elecs
  L
  R
%endblock TS.Elecs
%block TS.Elec.L
  HS                 junc_L-electrode.TSHS
  chem-pot           Left
  used-atoms         <N>        # atom count of the L-electrode region
  elec-pos begin     1          # SIESTA's number (from 1) of its first atom
  bloch              1 1 1
  semi-inf-direction -A3
%endblock TS.Elec.L
```

(`used-atoms` is the literal integer count of atoms in that electrode region;
`elec-pos` places those atoms — `begin` and SIESTA's number (from 1) of the
lower lead's first atom, `end` and the upper lead's last counted back from
the end (`-1` the last atom; `engine_atom_index.siesta_numbering_from_end`); `bloch 1 1 1` is the transverse tiling — the lead cell is used
as-is, no Bloch expansion in the shipped 2-terminal scope.)

> **Atom-ordering is load-bearing — and it follows GEOMETRY, not the label.**
> TranSIESTA identifies electrode atoms by their **position** in the coordinates
> block — a lead is `used-atoms` contiguous atoms from its `elec-pos` — *not* by
> region label. The lead extending to `-A3` is the **lower** one, so its range
> must be the lower block's atoms; a range that held the bridge's would aim its
> self-energy into the bridge. An out-of-order structure produces silently
> wrong physics with no run-time error.
>
> **It is held by CONSTRUCTION, and that is the whole answer.**
> `sort.sort_by(…, "transport")` orders the atoms `[lower][bridge][upper]` before any
> deck is rendered, and the extracted lead inherits exactly that order — which
> is what makes the device-block ↔ electrode-calculation correspondence hold.
> `sort._partition_of` refuses an unlabeled or double-labeled atom, and
> the transport sort refuses a missing region or two electrode blocks that
> interleave along z.


> **The label convention is checked and WARNED about, never enforced**
> *(user ruling, 2026-08-29)*. The usual convention is `L-electrode` low z,
> `R-electrode` high z — TranSIESTA's own, as in the author's reference inputs
> ([`ts-tbt-sisl-tutorial/TS_02`](https://github.com/zerothi/ts-tbt-sisl-tutorial/blob/main/TS_02/RUN.fdf):
> `Left` = `electrode-position 1` + `-a1` + `mu V/2`). A junction labeled the other
> way round is **not an error** — it biases the other end, which only its author
> can judge — so the junction says it of itself, in the sort's one sentence
> (`sort.junction_notes`, `sort.inverted_note`), on the Transport card and by
> each prep that writes its stages, once — read off the junction whether
> composed or read back —
> and not while extending, whose rename is the finished calculation's own
> ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 4) *(the user, 2026-11-13: "prep says it, like the card")*;
> and the Transport tab offers a one-click rename.  *(How that was settled: [`archive/2026-09-01-transport-design.md`](?doc=archive/2026-09-01-transport-design.md) § 4.1a.)*
>
> **The rename is the transport calculation's own, and a cited run's geometry
> and labels are never written** *(user, 2026-10-04)*. Accepting it
> states the swap in the calculation's description — `swap_electrodes: true`,
> beside the junction slot (§ 2a.10, *The choice, as stated and as run*) — and compose applies it to the
> calculation's own copy of the junction (`junction.molstruct.json`; recorded
> in `slot-provenance.json`, whose record serves only a description with the
> same choice); the Transport tab describes the citation with the choice, so
> the viewer and the meta line show the junction as it will be composed; the
> cited relaxation's deck and sidecar are read, never changed
> ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.5: a
> run is never modified). Another calculation citing the same run makes its
> own choice.
>
> **The junction is this calculation's structure, and its electrode labels are
> part of it.** The rename relabels that structure; it is no setting beside it.
> So a rename changed in the description is a changed structure, answered by
> the rule every structure has. The junction's record holds the hashes of the
> cited pair it was composed from, labels included, and the rename it applied
> (`slot-provenance.json`). A description naming another rename is served by no
> record, and once a stage has run, the junction it ran on is never replaced
> (`gather.composed_for_prep`; § 1.1, *The composition record*). Nothing else is
> needed for it: no identity of its own, no sentence of its own.

> **The junction enters the calculation in the frame it was cited in** *(the
> user, 2026-12-10: "when it conflicts/impacts calculation in any steps this
> should be provided as a warning at that step instead of being changed without
> any user interference")*. A cited run's coordinates are the engine's own
> frame, and a cited pair states its origin, the person's or an engine's; every
> stated origin is kept
> ([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md)
> § 6.0, *Every stated origin is kept*), so compose takes the junction as
> cited and every stage is placed where its citation put the atoms — no rigid
> shift. A pair stating no origin is centred by the one rule. The cited run's
> geometry and labels are never written.
>
> **An atom outside the cell along z is said at every prep, and every stage
> written as set.** TranSIESTA stops if a lead atom is outside the cell. It
> also stops if a device atom is outside, but only when a voltage is applied.
> Buffer atoms can be anywhere. molbuilder says this before the run and
> writes the input as you set it ([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 6.0,
> checks 1 and 2) *(the user, 2026-11-02; 2026-12-04: "make sure that the
> current validation, check-in, etc., they're all advisory")*.

> **Bias direction.** The bias $V$ is the leads' difference in electron energy,
> $eV = \mu_L - \mu_R$; the emitter binds `L-electrode` → `chem-pot Left` →
> $\mu = +V/2$ **by name** (`m_ts_chem_pot.F90:177`), and the deck states which
> physical lead that turned out to be. **Positive** bias raises $\mu_L$ above
> $\mu_R$: the left electrode is at the **lower electric potential** — the
> negative terminal, the electron source. Electrons flow from high to low
> chemical potential (L→R for positive V), so conventional current flows R→L.
> Put the `L-electrode` label on whichever lead is the negative terminal in your
> forward-bias measurement. `TS.Voltage` is one value per deck — the
> point's bias, a `role` item the stage fixes (§ 6.1b); a bias sweep is a deck
> per point, and its points are one run (§ 2a.11).

---

## 5. The consistency contract — the invariant set

One numerical contract + one geometry must appear **intact across all five stages**.
Break any row and the transmission is *silently* wrong — so every row names
**what holds it today**, and that is the last column. The manual is blunt that
TranSIESTA expects a *metallic* electrode and that fixing the boundary is
"an intricate and important" matter [`SiestaManual542`].

Three kinds of holder appear there. **construction** means the stage cannot be
built any other way: one template resolves every stage, and the lead's atoms ARE
the device's, extracted by region label. **A live gate** means a check runs on
every prep — `validate_transport_kind` (keyed on the calculation KIND, so it
fires whether or not anyone remembers to ask), `compose`, or an item's own
declaration that every door reads (a limit, a component the kind fixes —
[`engines/template.md`](?doc=engines/template.md) § 5.3). Nothing here is held by a command a person must
run.

| # | Invariant | Across | Why (physics) | **Held by** |
|---|---|---|---|---|
| I1 | XC functional + authors | relax = electrode = device | one Hamiltonian footing; mixing shifts E_F | **construction** — one template, every stage |
| I2 | Pseudopotentials (per species) | all three | different core = different atom | **construction** — the lead's atoms ARE the device's (`extract_electrode_model`) |
| I3 | MeshCutoff | electrode = device | real-space grids must align for the NEGF coupling | **construction** — one template |
| I4 | PAO.EnergyShift | all three | sets orbital range = basis radius | **construction** — one template |
| I5 | Basis tier, per species | electrode Au = device Au | a basis step = spurious back-scattering (§ 7) | **construction** — one template |
| I6 | Lateral cell (a, b) | electrode = device | the lead tiles the device cross-section | **construction** — the extraction takes the device's `lat_a`/`lat_b` verbatim |
| I7 | The k-point grid in the electrode plane (its x and y counts, kx and ky) and its offset | electrode **identical to** device | the lead is the bulk of the device's electrode region, so both SCF runs must sample the electrode plane on the same k-points (§ 0.2); TranSIESTA stops on *"found incompatible k-grids"* (`ts_electrode.F90:1235`) | **construction** — one shared `kgrid` and `kgrid_displacement`, which every stage's k-point grid reads (`kmesh.mesh_for`) |
| I8 | One k-point along z (kz = 1) | seed, device, transmission | the device and the transmission are open along z — the leads' self-energies stand in for everything beyond the cell — and both engines force one k-point there; the seed's density is only their starting point (§ 0.2) | **fixed** — the stage's k-point grid writes 1 (`kmesh.mesh_for`), the form draws the component locked, and `kmesh.fixed` through `template.why_not` refuses another value on every door |
| I9 | The leads' k-points along z: many (converged) | electrode | a lead is a *periodic bulk* run along z, and a thin lead cell has a long Brillouin zone (BZ) along z, which few k-points sample coarsely; the lead's H and E_F are what every self-energy is built from (§ 0.2) | **`electrode_kz`'s own limit and range** — default 100, a catalogue row each lead's k-point grid reads for its count along z: the value reaches the deck (the lead's grid writes `0 0 100` as its row along z) and is editable in the template; refused only at 0, which samples nothing (`above`), warned below 50 (`range`, the manual's floor) and above 200, on every door |
| I10 | Electrode geometry = the device's electrode layers | electrode ⇆ device | Σ must map atom-for-atom onto the device | **construction** — the extraction clones them |
| I11 | Electrode thickness ≥ principal layer | electrode | Σ assumes only nearest layers couple (§ 7) | **TranSIESTA's own check**, as the device starts (`ts_electrode.F90` `check_connectivity`): it stops with *Electrode connectivity is not perfect*, which the result says with what it means (§ 6.3); molbuilder does not judge it *(user, 2026-10-20: "don't do the job of the engine")* |
| I12 | no vacuum where the crystal continues — the room at the transport boundary is one layer spacing of the lead; a transverse axis declared periodic is reached across by the lead | every stage | a gap along transport = a severed lead, not a junction; vacuum on a periodic axis contradicts the declaration | **`validate_transport_kind`**, a **warning**, never a stop, measured from the lead (§ 6.1c) — the room along transport by `sidecar.check_junction_boundary` (`cell.transport_room`), a transverse axis by `cell.transverse_reach`; its findings say `cell.transport_vacuum` / `cell.transverse_vacuum` |
| I13 | Electrode writes its HS | electrode | the device run needs `electrode.TSHS` to exist | **construction** — `TS.HS.Save` is a `role` item on the electrode stage |
| I14 | The structure states its cell | citation | transport derives no box — the lateral pair is I6's, the period is the bulk repeat (§ 7), and a box from atom extents is neither (§ 2a.9) | `compose.py::_unusable_cell` — **refuses** at the citation door, which every stage's junction is composed through (ruled 2026-09-23) |
| I15 | One species order | every stage | the order fixes each species' index in `ChemicalSpeciesLabel`, and that index the orbital ordering inside `.DM` and `.TSHS` (§ 2a.13) | **one rule** — `chemistry.species_order`, which every emitter asks; `species_order` is a `shared` item (`catalogue.template.toml`, `shared = ["optimization", "vibration", "transport"]`), so one value binds every stage; an override that omits a species the structure holds is refused (`transiesta._emit_geometry`). One rule, not one index: a lead ({Au}) and the device ({C, H, S, Au}) number their species differently, each by the same rule |
| I16 | The junction is neutral | every stage | the boundaries are open, so the electron count is the electrodes' to set, and a lead must stay neutral or the Fermi level every stage is measured against moves | **every stage written at charge 0**; a charge stated in the template is **warned** as having no effect — the electronic state's family (`validation/chemistry.py`, ES7) in the "has no effect here" words of every setting that enters nothing (`metadata.check_inactive`) *(the user, 2026-12-04: "they're all advisory")*; a cited run that carried a charge is warned of at `molbuilder describe` and at every prep, the junction computed neutral (`citation_defaults.charge_finding`, kept with the composed junction, `compose.junction_said`), both in the kind table's own reason (`[transport.charge]`, its `why`); held on every prep (§ 2a.7's deferral, declared on the row and enforced at the gate) |
| I17 | the transmission window reaches the bias window — the energies TBtrans samples on `transmission_emin_ev … emax_ev` reach $\pm(\lvert V\rvert/2 + 5\,kT)$, both leads' Fermi tails at $\mu = \pm V/2$ | the transmission; the description | TBtrans integrates the current over the energies it samples and says nothing when they cut it short | **one rule, `energies.window_short_of`** — warned at the transmission deck's gate and at the description's preflight (the warning names `config.transmission_emax_ev`); the record leaves a voltage it cannot integrate blank (§ 2a.10) |

**Most rows need no gate: they hold by construction.** Nine hold by construction — every stage
resolves from ONE template, so I1/I3/I4/I5 cannot differ among stages prepared
from it as it stands: the cited relaxation answers their values as defaults,
and a change applies to every stage at once (§ 2a.7) (a stage prepared again after it changed takes the runs
upstream as they ran, the difference said before its launch, § 6.1); the lead's atoms ARE
the device's, extracted by `compose`, so I2/I10 hold; and the lead takes the
device's lateral vectors verbatim (I6). I7 is one shared `kgrid` every stage's
k-point grid reads. I13 is a `role` item on the electrode stage. I8 is the k-point grid's fixed
component, refused on every door ([`engines/siesta.md`](?doc=engines/siesta.md) § 6.1),
and I11 is TranSIESTA's own check, its stop said with what it means (§ 6.3).

I9 is `electrode_kz`'s own limit and range, which every door reads; I12 is
`validate_transport_kind`'s — the one validator keyed on the calculation
KIND, so it fires on every prep rather than on a command somebody remembers to
run.

No command compares two finished decks: both are derived from one citation and
resolved from one template, so there is no second deck to disagree with.

**Each gate traces to a physical requirement and a reference** (so the design is
auditable, not asserted): the open boundary (I8) and the basis continuity
(I5) to [`Brandbyge2002`]; the bulk lead's sampling (I9), the lateral cell and the
shared k-point grid in the electrode plane (I6/I7),
and the principal layer (I11, TranSIESTA's own check) to [`Papior2017`]; the
one template (I1/I3/I4) to [`Soler2002`];
the Au electrodes' `MeshCutoff` to [`Stokbro2003`]; and the pseudopotentials
(I2) to [`vanSetten2018`].

---

## 6. The pieces & data flow

**This table names each module and the ROLE it holds — not its function
list.** That is deliberate ([`archive/2026-12-24-transport-template-debate.md`](?doc=archive/2026-12-24-transport-template-debate.md) § 3): a role outlives a refactor, and a function
list must be hand-swept on every deletion.

| Layer | Module | Role |
|---|---|---|
| Composition | `transport/compose.py` | citation — a run read through the run door (`runs.openable`, `runs.steps_of`), or a pair's frames — → categorical sort → electrode extraction, which IS the lead check (held, unmoved, evenly spaced — `wizard.extract_electrode_model`, each said as a warning and kept in the record's `warnings`); the travelling record (`junction.xyz` + sidecars, and a cited run's `junction.cited.fdf`) |
| Electrode extraction | `transport/wizard.py` (`ElectrodeModel`, `extract_electrode_model`) | **derives** a bulk lead from the labeled device — it ASKS `transiesta._find_electrode_regions` for the partition and `cell.detect_layers` / `cell.bulk_z_period` for the z-period (§ 7.1) rather than re-deriving either. `as_structure()` hands `prep` a `Structure`, so the lead renders through the same seam as every other stage |
| Stages | `transport/stages.py` | the five-stage ladder, its DAG (`stage_inputs` — which stage consumes which concluded stage before it, § 1), the per-stage bags (`stages_for_transport`), the bias points and the containers each stage runs in; it renders no deck (`transport/deck.py` answers the shapes) |
| Deck | `transport/deck.py` | the NEGF arm of `spec_for` — **the one writer of all five stage texts**, reached as `siesta.input.spec_for(struct, config, calculation="transport")` → `DeckSpec` → `prepare_deck`. It reuses `transiesta._emit_geometry` and `emit_electrode_declarations` as its emission library |
| Kind gate | `validation/transport.py` (`validate_transport_kind`, the kind table's `validator`) | the invariants that must fire on **every** transport prep, keyed on `task.calculation`: I12 (no vacuum where the crystal continues, measured from the lead — § 6.1c); on every stage, TranSIESTA's stop on more than two spin components; on the device, which reads them, the pole energy's 20-pole floor, the temperature's 10 K floor and the bias window's 2.5 kT reach (§ 6.1c) — each of TranSIESTA's stops said as information; on the transmission, its window against the bias window (§ 2a.10). § 5 names which holder holds which; the k-point sampling (I7–I9) is the k-point grid's (`kmesh.py`), [`engines/siesta.md`](?doc=engines/siesta.md) § 6.1 |
| k-point grid | `kmesh.py` | every stage's sampling — the shared pair in the electrode plane, the open axis's one point, a lead's `electrode_kz`, the transmission's `tbt_k_grid`, the offset on every stage — decided once and read by the writer, the settings gate and the record ([`engines/siesta.md`](?doc=engines/siesta.md) § 6.1) |
| Record | `transport/record.py` | TBtrans output → `<label>.transport.json` (`summarize task`); a point whose transmission has not run yet reads as **pending**, one its ended walk never started as **not run** — never as a failure |
| The frames' post-process | `molbuilder/frame_average.py` | outside transport's execution: the frames' average at their stated weights, its summary lines, the data file's frame part, what a page is answered of the frames — every row carried as written, none said in words of its own ([`engines/transport-results.md`](?doc=engines/transport-results.md) § 5, [`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 2) — and a data file's frames averaged at weights a caller gives (`averaged_at`); called by the record, the data file, the describe door and `postprocess.reaveraged`. What a set's rows mean is its maker's, stated in each row's `note` ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5.1 for a vibration's); no transport page says it ([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 2) |
| Data file | `transport/datafile.py` | the record's composition as `<label>.transport.nc` — every point's raw outputs beside what is derived from them, on one grid, each variable defined ([`engines/transport-results.md`](?doc=engines/transport-results.md) § 6) — and its reader |
| The frames' rows | `molbuilder/frameset.py` | the rows as written and each frame's weight, by the weights' rule ([`model/structure.md`](?doc=model/structure.md) § 2.2f: `weights_of`, `sum_broken`), and the weights assigned (`with_weights`, `equal_weights`, handed on by `postprocess`), read by the frames' post-process, the record (`transport.record`), the run's points (`transport.points`), the citation (`transport.compose`), the motion toolkit's writer and reader (`vibration_frames`) and `postprocess.frame_rows` |

Reading an fdf is `parse.fdf.parse_fdf_params`'s; no command compares two
decks.

**Data flow** — the single numerical contract (§ 5) is baked *identically* into
every stage's deck; only the geometry and the open-vs-bulk boundary (`kz`,
`SolutionMethod`) differ:

```mermaid
flowchart LR
    CITE["the CITED junction<br/>(a run, read by the run door;<br/>a pair: frames + sidecar)"]
    CITE --> SEED["01_seed<br/>(diagon SCF, kz=1 -> .DM)"]
    CITE --> EL["02_electrode_L / 03_electrode_R<br/>(derived bulk cells, dense kz,<br/>diagon single-point, TS.HS.Save)"]
    SEED -->|"&lt;label&gt;.DM"| DEVICE["04_device<br/>(SolutionMethod transiesta,<br/>TS.Elec -> &lt;label&gt;_L-electrode.TSHS,<br/>&lt;label&gt;_R-electrode.TSHS;<br/>the leads' Green's functions in its run's tsgf/)"]
    EL -->|"&lt;label&gt;_L-electrode.TSHS · &lt;label&gt;_R-electrode.TSHS"| DEVICE
    DEVICE -->|".TSDE: a converged point starts the next"| DEVICE
    DEVICE -->|"&lt;label&gt;.TS.HSX, each point its own"| TBT["05_transmission<br/>(tbtrans; the deck says<br/>TBT.HS &lt;label&gt;.TS.HSX)"]
    EL -->|"the same two .TSHS"| TBT
    TBT --> RESULT["&lt;label&gt;.transport.json + .transport.nc<br/>(summarize task; T(E) per point, G(E_F), I-V)"]
```

> **A bias sweep is one submission, and the two walks over its points fail
> in opposite directions** (`jobset/submit.py::_points_walk`, the run of points
> `submit._plan_member` planned; the walk of a sweep that is one run, § 2a.11).
> Both are walk scripts — each `cd`s into the point's own folder and runs
> that point's own `.run.sh`. What differs is whether the points
> depend on each other:
>
> - the **device** walk hands the previous point's `.TSDE` (the NEGF
>   density) forward, so $V_{i+1}$ converges from $V_i$ instead of from
>   scratch — and therefore **ends the chain that starts from a failed
>   point**: a point that would start from it would converge from a state
>   the failure poisoned; every other point walks on, and every frame starts
>   from the seed;
> - the **transmission** walk hands nothing forward — each point re-reads
>   the device's saved H — so a bad point says nothing about the next: the
>   walk **continues**, and the exit code reports any failure.
>
> The rule follows the data, not the verb.
> Reading is asynchronous either way: `summarize task` is a READER, so a
> point whose transmission has not run yet reads as **pending**, never as
> a failure of the set (`transport/record.py`).

(`diagon single-point` = the electrodes have **no** MD block — single bulk
SCFs on cells DERIVED from the junction's labeled blocks.  The device H
lands in `<label>.TS.HSX` — SIESTA 5.x; tbtrans must be told with an
explicit `TBT.HS` line — while the electrode runs
still write `.TSHS` via `TS.HS.Save`.  `summarize task` writes the record —
[`engines/transport-results.md`](?doc=engines/transport-results.md) § 3.)

---

### 6.1 Five stages, four deck texts, two binaries — and what integrates them

The diagram above follows the *files*.  This one follows the *scripts*,
because "one calculation" here is **separate executions of an engine binary —
one per stage, and one per bias point on a stage that sweeps it — each `cd`-ed
into its own directory, each reading its own `.fdf`** — and that is the fact
every other question about transport hangs off.

Two things are easy to get wrong and both are visible here:

* **Five stages do not mean five deck texts.**  There are **four** — the
  device and the transmission are separate texts, because two programs read
  them: `tbtrans` reads the `TS.*` electrode and chemical-potential
  declarations and takes several `TS.*` values as its defaults (§ 6.1b).
  What keeps the two runs from drifting apart about what the junction IS is
  the **shared Class A values** (§ 2a.3).
* **Nothing is "integrated" at the end.**  Integration happens *between*
  stages, as files, at launch — a stage's first launch copies a finished
  upstream stage's output into its run directory before that stage
  ever runs.  There is no post-processing step that merges five results;
  the merge is that stage N+1's SCF starts from stage N's matrices.

```mermaid
flowchart TB
    subgraph TXT["the four deck TEXTS (floor 3's output)"]
      direction LR
      T1["seed text<br/><i>deck.py::_seed_layout</i><br/>SolutionMethod diagon"]
      T2["electrode text (x2, one per side)<br/><i>deck.py::_electrode_layout</i><br/>diagon · dense kz · TS.HS.Save"]
      T3["device text<br/><i>deck.py::_device_layout</i><br/>SolutionMethod transiesta · the TS.* settings"]
      T4["transmission text<br/><i>deck.py::_transmission_layout</i><br/>the TS.* junction tbtrans reads · the TBT.* settings"]
    end

    T1 --> S1
    T2 --> S2
    T2 --> S3
    T3 --> S4
    T4 -->|"tbtrans binary"| S5

    subgraph RUN["five executions, five directories"]
      direction TB
      S1["<b>01_seed</b>/run-N<br/>siesta &lt;label&gt;_01_seed.fdf<br/>writes &lt;label&gt;.DM"]
      S2["<b>02_electrode_L</b>/run-N<br/>siesta &lt;stem_L&gt;_02_electrode_L.fdf<br/>writes &lt;stem_L&gt;.TSHS<br/>(stem_L = &lt;label&gt;_L-electrode)"]
      S3["<b>03_electrode_R</b>/run-N<br/>siesta &lt;stem_R&gt;_03_electrode_R.fdf<br/>writes &lt;stem_R&gt;.TSHS<br/>(stem_R = &lt;label&gt;_R-electrode)"]
      S4["<b>04_device</b>/run-N — a folder per point (frame, voltage)<br/>siesta &lt;label&gt;_04_device.fdf<br/>NEGF SCF -> &lt;label&gt;.TS.HSX + .TSDE<br/>the leads' Green's functions in run-N/tsgf/"]
      S5["<b>05_transmission</b>/run-N — a folder per point (frame, voltage)<br/><b>tbtrans</b> &lt;label&gt;_05_transmission.fdf<br/>-> &lt;label&gt;.TBT.nc"]
    end

    S1 ==>|"&lt;label&gt;.DM"| S4
    S2 ==>|"&lt;stem_L&gt;.TSHS"| S4
    S3 ==>|"&lt;stem_R&gt;.TSHS"| S4
    S2 ==>|"&lt;stem_L&gt;.TSHS"| S5
    S3 ==>|"&lt;stem_R&gt;.TSHS"| S5
    S4 ==>|"&lt;label&gt;.TS.HSX"| S5
    S5 --> REC["&lt;label&gt;.transport.json<br/><i>summarize task</i>"]
```

**The bold arrows are the integration, and they are not free.**  Each one is
a row in `stages.py::stage_inputs` — the DAG as data, not as control flow —
and a stage's first launch walks it, with what every stage continues from
([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0), in
`transport/gather.py::transport_inputs`, which takes an upstream file only if
**three gates** all pass — then copies it into the run it sends:

| gate | what it refuses |
|---|---|
| the upstream stage is prepared | citing a stage that was never set up |
| its **newest** run FINISHED, **and it ran the same engine input as the deck prep wrote for that stage**¹ | integrating a result produced by a run of another deck than its prep wrote — the silent-wrong-answer case. A mismatch is a mistake, refused by name |
| that run actually holds the named file | a run that concluded without writing what it promised |

1. **The deck compared is the one prep wrote** — its stage folder's, or its
   point's prepared folder's for a stage with points (`gather.prepared_deck`),
   never one rendered again from the description: a prepared calculation is
   read from what prep wrote
   ([`execution/job-system.md`](?doc=execution/job-system.md) § 3). An
   upstream changed since its prep — a template value edited after it ran —
   is taken as it ran, its change said beside the launch, *`device`, whose
   run `transmission` takes: changed since prepared: mesh_cutoff: 140 → 160*
   *(the user, 2026-12-07: "inconsistency in template can be reported, but
   there is no reason for a fully prepped run to be broken")*. For a swept
   transmission, the run taken is the device's sweep run whose points are all
   done — the points it was prepared at (`Job.point_folders`) — each point
   its own, its state read by the one rule `status` reads it by
   (`continuation.points_state`, § 2a.11).

The newest run is the one asked: one that fails a gate is refused by
name, never passed over for an older one ([`execution/job-system.md`](?doc=execution/job-system.md), *What a stage takes, and when*) —
and the copy records its provenance in `.gathered-from`.  One gather reads
the junction record once (`transport.rung.junction_record`, the one read
prep asks too) and reads each upstream stage's prepared deck once for each
point it is compared at — once for a stage that runs once, whichever point
asks (`gather.ReadOnce`, read as prepared); a record or a composition that
does not read is the gather's refusal, said in its reader's words
(`transport.rung.compose_refusals`). A calculation that reuses a finished one
compares that one's runs, at its prep, with the decks this prep renders
(`gather.rung_deck_now`), and at its first launch, with the decks prep wrote
([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 1).  The engine-input
gate checks that each run taken ran the deck prep wrote for its stage. That
the device's H and the electrodes' H were built on the same basis, XC, mesh
and electronic temperature holds for stages prepared from the template as it
stands (§ 5); a stage prepared again after the template changed takes the runs
upstream as they ran, each upstream changed since its own prep said before
the launch — *electrode_L, whose run device takes: changed since prepared:
mesh_cutoff: 140 → 160* (the user's choice, 2026-12-07) — and preparing those
upstream stages again, then launching them, is the way to compute the change ([`execution/job-system.md`](?doc=execution/job-system.md),
*Changed since prepared*).

**The same engine input** *(decided with the user 2026-10-15: "if
all that is changed is the comments …")*. The gather takes a run's file when
the run computed what the deck prep wrote for this stage computes — the
question is what the engine reads, never what molbuilder wrote around it.
Both decks are read as SIESTA reads them, by the one fdf reader
(`parse.fdf.read_fdf`, `parse.fdf.parse_fdf_params`), and compared through the
one door of *the same calculation* (`deck_record.same_calculation`,
[`execution/job-request.md`](?doc=execution/job-request.md) § 6), by the SIESTA engine's own reading
(`siesta.engine_input`):

- **comments are not input** — molbuilder's blocks among them, which record
  what molbuilder knows (the labels, the order record, the provenance, the
  stamps) and never what the engine computes;
- **a keyword is named as fdf names it** — case, `.`, `-` and `_` aside
  (`parse.fdf.fdf_key`) — and **a value compared as a value**: a number as a
  number (`1.0e-03` is `0.001`), a logical as fdf reads it (`T` is `true`,
  `parse.fdf.fdf_true`), a unit as written, a block row by row;
- **every number exactly, but the geometry's**: the atoms' places and the
  lattice vectors, read in Å as SIESTA places them — the coordinates' format,
  `LatticeConstant` and the units folded in by the reader (`coords_ang`,
  `cell_ang`) — each atom and each vector within 10⁻⁶ Å of the other deck's,
  and each atom the same species: the one rule two geometries are compared by
  (`structure.SAME_PLACE_ANG`, `structure.farthest_apart`; the composed
  junction's check in § 1.1 asks it too), far below any physics and above the
  rounding of the junction's text — six decimals of an Å, at most
  $\sqrt{3} \cdot 5 \cdot 10^{-7} \approx 8.7 \cdot 10^{-7}\ \text{Å}$ per atom (7.5·10⁻⁷ Å measured on a real junction,
  2026-10-15);
- **a keyword one deck states and the other leaves out** is the same input only
  when the stated value is the engine's own default, which the catalogue states
  on the item (`engine_default`, [`engines/template.md`](?doc=engines/template.md)
  § 5) — a deck that writes SIESTA's default `SCF.H.Tolerance 1.0e-03 eV`
  computes what one that leaves it to SIESTA does; an item whose engine value
  follows something else — another keyword, the build, the run — states what
  it follows, and such a keyword stated by one deck alone is a difference;
- **a run setting is not the calculation**: the keywords the catalogue's run
  settings write — `Diag.Algorithm`, `BlockSize`, `Diag.ParallelOverK`,
  `Diag.ELPA.GPU`, `TS.SolutionMethod`, `TS.Elecs.Out-of-core` (their `anchor`
  or `expands`) — say how fast and where a run computes, never what: a run
  made at other ranks, another solver or on a GPU computed what this stage's
  deck computes ([`execution/job-request.md`](?doc=execution/job-request.md)
  § 2, § 6, the one door every reader of *the same calculation* asks);
- **the engine's scratch is not input**: where TranSIESTA keeps an electrode's
  surface Green's function file and whether it reads an existing one back —
  the electrode block's `GF`, `GF-file`, `GF.ReUse` and `out-of-core` rows
  (`ts_electrode.F90`:606-644), the keywords `TS.Elecs.GF.ReUse` and
  `TS.Elecs.Out-of-core` (`m_ts_options.F90`:472, 476). A file read back is
  checked against the electrode it is for — cell, k-points, weights, energy
  points, atoms — and the run stopped on a mismatch (`m_ts_gf.F90`:139-162,
  `check_Green`), never against the electrode's Hamiltonian; so where it lies
  changes no number, and a file read back is the same input only as one its
  run wrote — a molbuilder run writes its own, fresh for each run and each
  voltage (§ 2a.11);
- **what the engine reads only under bias counts only under bias**: the
  non-equilibrium contours — every `TS.Contours.nEq…` keyword and block, every
  `TS.Contour.nEq.…` block — are read when |`TS.Voltage`| exceeds 10⁻⁵ eV and
  never otherwise (`m_ts_options.F90`:267, `m_ts_contour.f90`:74-76);
- **a block the engine builds itself** is what a deck that leaves it out gives
  it: under bias, with no `TS.Contours.nEq` block, TranSIESTA builds one line
  from `- c kT - |V|/2` to `|V|/2 + c kT` at `delta 0.01 eV`, `method
  mid-rule`, `c` the deck's `TS.Contours.nEq.Fermi.Cutoff` or its default 5
  (`m_ts_contour_neq.f90`:150-187) — the block molbuilder writes at its
  defaults.

Each of these is a fact of SIESTA's source, held with its line in the SIESTA
engine's own door (`siesta.engine_input`). Anything else that differs is
another calculation, refused by name, naming every difference — the keyword,
the block row or the atom, as the run had it and as prep wrote it — never
which molbuilder wrote the deck. So a calculation carries across an upgrade of
molbuilder that changed only how molbuilder writes its decks. **What is compared is the run's deck against the
deck prep wrote for its stage — nothing else**: prep alone checks that a stage's
prepared files are still what it writes, comparing every file, its stamps
masked (`prep.prepared_differs`), because preparing a stage again costs
nothing (`prep task --group N`); a launch sends what prep wrote and compares
none of it ([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0).

**Why each stage needs a different text, in one line each** — it is the
reason a *single* set of parameter values cannot describe the ladder:

| | `SolutionMethod` | k along transport | writes | why it differs |
|---|---|---|---|---|
| seed | `diagon` | 1 | `.DM` | an ordinary closed periodic SCF, only to give the NEGF cycle a starting density |
| electrode | `diagon` | **dense** (`electrode_kz`) | `.TSHS` | a genuinely periodic *bulk* run — its Fermi level must be well converged, so this axis must be sampled |
| device | `transiesta` | 1 | `.TS.HSX`, `.TSDE` | an **open** boundary: there is no periodicity along transport to sample |
| transmission | none written — `tbtrans` runs no SCF | `TBT.k` | `.TBT.nc` | reads the device's saved H; samples its own k-point grid in the electrode plane (x, y) for T(E) |

Two rows of that table are the same keyword — `SolutionMethod` — carrying
**two different values within one calculation**.  That is not expressible as
"one config filled from one template row", and it is why the unit of
resolution is the **stage**, not the task.

#### 6.1a Why there is no per-stage parameter here

*Recorded because it looks like an obvious gap and is not one — the shape of
the table above invites exactly this mistake.*

That table invites reading `SolutionMethod` as a per-stage parameter — a
transport twin of the SIESTA stage presets (`SIESTA_STAGE_PRESETS`,
[`engines/stages.md`](?doc=engines/stages.md) § 1.1) — stated once per stage
and sealed against the person.

**These values are not parameters anyone answers.  They are the identity of
the stages.**  The dispatch is *total and exclusive* over the five stages —
`deck.shape_of` answers each stage's shape from its role (`stages.SEED_RUNG`,
`LEAD_RUNGS`, `DEVICE_RUNG`, `window.window_rung`), and every stage renders
through `transport/deck.py`:

| stage | shape | the layout that renders it | and therefore |
|---|---|---|---|
| seed | `seed` | `deck.py::_seed_layout` | `SolutionMethod diagon` is what makes it *the seed deck* |
| electrode_L / electrode_R | `electrode` | `deck.py::_electrode_layout` | `diagon` + `TS.HS.Save true` is what makes it *an electrode deck* |
| device | `device` | `deck.py::_device_layout` | `SolutionMethod transiesta` is what makes it *an NEGF deck* |
| transmission | `transmission` | `deck.py::_transmission_layout` | `TBT.HS` naming the device's Hamiltonian, and no `SolutionMethod`, is what makes it *a tbtrans deck* (§ 6.1b) |

> The identity is enforced by the `role` marker rather than by which function
> runs: `solution_method` carries `role = ["transport"]` and
> `role_values = { device = "transiesta" }`, so no transport template answers it,
> `resolve` puts each stage's answer into that stage's config, and the SCF section
> writes it. Measured — seed and lead render `diagon`, device renders
> `transiesta`.

There is no valid device deck that says `diagon` — that would be an ordinary
closed-boundary single-point which converges and means nothing ([`engines/transport-physics.md`](?doc=engines/transport-physics.md) § 1).  So the
stage → value mapping is **declared once, on the item** (`role_values`), and
laid on each stage's config by `resolve`, the one door every prep goes through;
no template, stage override, pin or sweep may set it
([`engines/template.md`](?doc=engines/template.md) § 6.4).  Wrong when a deck is
rendered without `resolve`: a bare config holds the class default, `diagon`,
so such a caller lays the stage's answers through `template.role_answers`
first, as the live-path test does.

> A fact about the STAGE is not a default a caller may forget: it is
> `role = ["transport"]` with the device's own answer declared on the item, and
> `resolve` hands every stage its answer.

**The tests that hold it.**
`test_template_role_and_stages.py` holds the declarations — a role item
carries no value and is never offered, and each transport item is routed to
the stage that owns it.
`tests/data/the_transport_deck.toml`'s row *the device deck states its label, the NEGF
solver and how the Green's function is inverted* reads the device deck prep
writes.

**The general rule this is an instance of.**  Before offering a keyword as a
parameter, ask who can answer it.  If only the stage can — the value is what
makes the deck the deck it is — it is not the person's to answer: it is `role`,
its answer declared on the item, and no door but the stage's sets it.  A
parameter the person answers is for a question the *person* can answer
differently without the deck stopping being the deck it is.  Under that test `SolutionMethod`, `TS.HS.Save` and `TBT.HS` fail and the genuinely
per-stage-looking fourth — the k-axis — fails differently: the device is
sampled 1 along transport and the lead densely (`electrode_kz`), but those are
two different **cells**, so it is the k-point grid's composition of one
person-answered grid in the electrode plane (`kmesh.mesh_for`,
[`engines/siesta.md`](?doc=engines/siesta.md) § 6.1), not one parameter with two values.

Person-answered SCF settings — `MaxSCFIterations` and `DM.Tolerance` among
them — are transport-wide and reach every SCF stage's deck through the one
template (`stages = "scf"`); no per-stage mechanism is needed for them.

---

### 6.1b The two programs, and what each one reads

**Two programs run a transport calculation, and they read the same kind of
file.** The keyword prefix says which program a line is for:

| prefix | the program | the stage | what it does |
|---|---|---|---|
| `TS.*` | **TranSIESTA** — `siesta` itself, switched into NEGF mode by `SolutionMethod transiesta` | the **device** | solves the junction self-consistently with the two leads attached as semi-infinite reservoirs, at one bias; writes the converged Hamiltonian, `<label>.TS.HSX` |
| `TBT.*` | **TBtrans** — the separate `tbtrans` program | the **transmission** | no self-consistency: reads the device's converged Hamiltonian and the leads' `.TSHS`, and computes T(E) on an energy grid — plus, when asked, densities of states and eigenchannels. No SCF, so it is run again against an unchanged device with no NEGF cycle |

The electrode stages also carry one `TS.*` keyword, `TS.HS.Save`, which makes a
lead's ordinary SIESTA run write the `.TSHS` the device attaches.

#### What each program reads — the evidence, and where it came from

Read in the engine's own source at the tag this project installs — SIESTA
5.4.2, `Util/TS/TBtrans/` and the `libfdf` it pins (commit `206a3d6c`) — and
cross-checked against the installed binaries (2026-09-29):

| what | the engine's own rule | where |
|---|---|---|
| **`siesta` reads no `TBT.*` keyword** | the `siesta` binary holds no `TBT.` label, and the last device run's report of its settings lists none | the 5.4.2 binary; a gold–BDT device run, 2026-09-26 |
| **`tbtrans` reads the `TS.*` junction description** | the electrodes are `TBT.Elecs` / `TBT.Elec.<name>`, and when none is given, `TS.Elecs` / `TS.Elec.<name>`; the same for the chemical potentials (`TBT.ChemPots` → `TS.ChemPots`) and the buffer atoms | `m_tbt_options.F90` 116–118, 156–195, 261–337 |
| **and several `TS.*` values as the defaults of its own — and a plain SIESTA one** | `TBT.Voltage` defaults to `TS.Voltage`; `TBT.Elecs.Bulk` to `TS.Elecs.Bulk` (itself true by default); `TBT.Elecs.Eta` to `TS.Elecs.Eta` (itself 1 meV); the temperature is SIESTA's own `ElectronicTemperature`, then `TS.ElectronicTemperature`, then `TBT.ElectronicTemperature` | `m_tbt_hs.F90` 109–110; `m_tbt_options.F90` 151–153, 285–289 |
| **`TBT.k` is a list or a block — nothing else** | `TBT.k [2 2 1]` or `%block TBT.k` is read; any other form falls through to `%block TBT.kgrid.MonkhorstPack`, then to the SCF's own `kgrid.MonkhorstPack` — which is `kgrid_Monkhorst_Pack`, since fdf drops `_ . -` and case when it compares labels. **A list is only a list in brackets** | `m_tbt_kpoint.F90` 800–810 (`setup_kpoint_grid`), 103–127; `libfdf` `parse.F90` 1726 (*"if the token starts with [ and ends with ], it will be a list"*), `utils.F90` 113–162 (`labeleq`) |
| **the device Hamiltonian is found by name** | `TBT.HS` when given; otherwise the first of `<label>.TS.HSX`, `.TSHS`, `.HSX` that exists | `m_tbt_hs.F90` 210–220 |
| **a lead's surface Green's function is a file the block names, reused when it exists and matches** | `GF <file>` and `GF.ReUse <bool>` inside `%block TS.Elec.<name>`, read after the global `TS.Elecs.GF.ReUse` (default true) and so outranking it; the default name is `<SystemLabel>.TSGF<name>`; an existing file is checked field by field (`check_Green`) and read, or the point dies naming the difference; tbtrans reads the same block but writes no file unless `TBT.Elecs.Out-of-core` is set (false by default) | `ts_electrode.F90` 328, 373–377, 606–613; `m_ts_options.F90` 472–491; `m_ts_gf.F90` 96–171 (`do_Green`), 803–1060 (`check_Green`); `m_tbt_options.F90` 303–308 |
| **`TBT.Verbosity` defaults to 5** | `init_verbosity('TBT.Verbosity', 5)` | `tbt_reinit_m.F90` 206 |
| **`TBT.Progress` defaults to 5 per cent** | `fdf_get('TBT.Progress', 5.)`, below 0 taken as 0, divided by 100; a progress line — `tbt: Calculated N %, ETA in S s` — each time that share more of a spin pass's k-point × energy loop is done — the loop runs once per spin channel (`m_tbtrans.F90` 243–334) — after `tbt: Initial ETA in S s` once the pass's first is | `m_tbt_options.F90` 486–487; `m_tbt_trik.F90` 883–900, 1554 |

The transmission deck names the device Hamiltonian, `TBT.HS <label>.TS.HSX`.
Left unnamed, `tbtrans` takes the first of `.TS.HSX`, `.TSHS`, `.HSX` that
exists (`m_tbt_hs.F90`), so naming it says which one this transmission is of.

#### What the device deck states

The device deck states the leads, the reservoirs and the bias, the bulk
treatment, the pole energy, the leads' broadening (1 meV), the solver (BTD),
the Hartree boundary (C) and the temperature, each a catalogue row with its
note. An item not set is not written, and its line says which TranSIESTA rule
applies.

#### The rulings that follow *(user, 2026-09-29)*

* **Each deck carries what its own program reads** — § 2a.7's second ruling,
  now measured. The **device** deck carries no `TBT.*` line: `siesta` ignores
  them, and a reader of the deck would take them for settings of the run. The
  **transmission** deck carries its `TBT.*` settings AND the `TS.*`
  declarations `tbtrans` reads — the electrodes, the chemical potentials, the
  voltage, the leads' bulk treatment. Of the SIESTA settings the stages share
  it keeps **what it reads** — read in its source: `SystemLabel`, `SystemName`, `ElectronicTemperature` (its Fermi
  functions start from it, `m_tbt_options.F90`), `Spin`, the basis and
  functional lines that name the Hamiltonian it was built with. **It runs no
  SCF**, so the SCF settings — the solver (`SolutionMethod`; its own is
  `TBT.SolutionMethod`), the mixer, the tolerances, the iteration budget —
  the MPI diagonaliser lines (`Diag.ParallelOverK`, `BlockSize`, the ELPA
  pair; `bands.F`, which nothing under `Util/TS/TBtrans` references) and
  the output group (`WriteForces` … `SaveHS`) are not written: `tbtrans`
  compiles none of the files that read them (`read_options.F90`,
  `write_subs.F`, `outcoor.f`) and its own options read none
  (`m_tbt_options.F90`). The catalogue says the same with `stages`: the SCF
  items declare the four SCF stages and vibration's three SCF roles — the set
  `stages = "scf"` names once (the roles that compute an SCF, `kind_table.role_set`, [`engines/template.md`](?doc=engines/template.md) § 6.4) — so the
  transmission's tab never offers them and `prep` refuses one there by name
  (§ 2a.13 Class C, [`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 10) — and so do the diagonaliser items
  (`block_size`, `parallel_over_k`, `diag_algorithm`, `use_gpu`), the output
  switches a person sets (`write_coor_xmol`, `write_hs`), `gpu_count` (the
  count of GPUs only `use_gpu` asks for, [`execution/gpu.md`](?doc=execution/gpu.md) G5, so the
  transmission's run card states none), and the two the stage fixes,
  `write_forces` and `write_coor_step`, which `tbtrans` does not write. So the
  transmission's tab neither offers nor echoes them, and the seed, the leads
  and the device keep their one answer (`template.fixed_answers`,
  [`engines/template.md`](?doc=engines/template.md) § 6.4).
* **The leads' bulk treatment is ONE value for the device and the
  transmission** — `electrodes_bulk`, a shared value. TranSIESTA reads it for
  the device's self-consistent run, and `tbtrans` takes `TS.Elecs.Bulk` as the
  default of its own `TBT.Elecs.Bulk` (`m_tbt_options.F90` 285–286); were it
  the device's alone, a change there would leave the transmission deck on the
  template's value, and `tbtrans` would treat the leads differently from the
  device it reads. *(The name is molbuilder's, so it is written out — the
  user: "electrodes_bulk would be my recommendation"; `TS.Elecs.Bulk` is
  TranSIESTA's own word.)*
* **Every `TS.*` and `TBT.*` value that is a setting reaches the deck
  through the catalogue** (§ 3.6 item 2), with its note above it saying what
  it decides and which program reads it; each section's heading says whose
  run it belongs to, since the deck is that stage's. Most are written by the
  section walk, where the check gate sees each line — `TS.Voltage` (a `role`
  item, the stage's bias point) among them — and the T(E)
  window's three values are written by the stage's own block, each asked of
  the framework's door and written with its note. `TBT.HS` is a stage line derived from the label, not
  a setting, and has no row. An item left blank -- not set -- writes no
  value, and says so where its line would be, in its own `not_set`
  ([`engines/template.md`](?doc=engines/template.md) § 6.6 obligation 4); a 0 is written as 0 (§ 2a.13). The electrode
  declarations stay a block: they are derived from the region labels, and no
  parameter models them.
* **`TBT.k` is written as the block, `%block TBT.k`, its offset column
  always written** (`kmesh.write`,
  [`engines/siesta.md`](?doc=engines/siesta.md) § 6.1): the list form carries
  no offset, and `tbtrans` reads only a list in brackets or a block. The two
  ways to get it wrong fail differently: a triple not in brackets is no list
  and falls through to `TBT.kgrid.MonkhorstPack`, then to the SCF's grid (the
  evidence row above); a block row without its offset column is skipped, and
  T(E) is computed at Γ alone (§ 0.2, `m_tbt_kpoint.F90:340-342`). Left
  blank, `tbt_k_grid` is three times the shared grid
  (`kmesh.transmission_start`, § 0.3b).
* **`TBT.Verbosity` gets its catalogue row** (§ 2a.13, the transmission's
  Class C table), at `tbtrans`'s own default, 5 (`tbt_reinit_m.F90` 206).

### 6.1c Before any device runs — the contour stated, vacuum by axis, TBtrans's outputs on *(user, 2026-09-29)*

#### The equilibrium contour: an energy, always written, with the count it gives

**What the number is.** TranSIESTA builds the device's density from its
Green function, integrated over energy. The equilibrium part of that
integral is not taken along the real axis, where the Green function is
sharp: on the continued-fraction branch our deck shape takes, TranSIESTA
expands the Fermi function in **Ozaki's poles** [`Ozaki2010`], at $\mu + i\,x_p\,kT$ above
the real axis, plus one point far up it, and sums the Green function there.
`TS.Contours.Eq.Pole` is an **energy**, not a count, and it sets only the
number of poles — the continued fraction places them. TranSIESTA turns it into
a count by its own rule, on that branch
(SIESTA 5.4.2 `Src/m_ts_chem_pot.F90`: the branch at `:299`, the rule at
`:319`):

$$
N = \mathrm{int}\left( \frac{E_{\mathrm{pole}}}{\pi \cdot k_B \cdot T} \right) \qquad \text{and the run stops when } N < 20 \quad \text{(:324)}
$$

So the count depends on the electronic temperature — the same energy gives
fewer poles hotter — and the deck says the count beside the energy, at the
run's own temperature: `TS.Contours.Eq.Pole    10.0000 eV   # 123 poles at
300 K`. (`TS.Contours.Eq.Pole.N` is also read, `:113`, but this branch
overwrites it from the energy, so it cannot act here.)

**Measured, at 300 K** ($\pi k_B T = 81.2\ \mathrm{meV}$):

| the deck states | poles | what happened |
|---|---|---|
| 1.5 eV | 18 | TranSIESTA refused it, after the queue wait |
| nothing (TranSIESTA's own choice, $E = 0.7 \cdot 60 \cdot \pi k_B T$, `:316`) | 42 | a gold–BDT device lost the charge: 584 electrons off after 1000 iterations |
| 4 eV | 49 | — (the manual asks for at least 50) |
| 10 eV | 123 | the same device, the decks differing in this one line, held the charge to 0.024 by step 4 |

**The ruling.** `negf_eq_pole_ev` defaults to **10 eV** and is **always
written**, the count beside it; a stated energy that gives fewer than 20
poles at the run's temperature is said before the queue wait, as
information, with the least energy that gives twenty — never refused: the
stop is TranSIESTA's *(the user, 2026-11-02: "it is not your business to
refuse")*. 0 does not mean *let TranSIESTA choose*: TranSIESTA's own choice
is the 42 poles that lost the charge, and 0 is not an energy TranSIESTA takes — the
branch reads the energy only when it is positive (`:318`), so the count stays
at `TS.Contours.Eq.Pole.N`'s default of 8 and the run stops at the floor.
**The temperature has a floor of its own**: TranSIESTA stops below 10 K before
it counts a pole — *"TranSiesta electronic temperature \*must\* be larger than
10 kT"* (`m_ts_options.F90`:258–262, and per chemical potential :284–288) — so
that is said too. The range the form offers is 1–40 eV: 10 eV gives fewer
than 20 poles above 1847 K, and the electronic temperature runs to 5000 K,
where 27.1 eV is needed. It is
the device's alone (`stages = ["device"]`): `tbtrans` integrates no density —
and the two floors are said of the device's deck alone (`template.reads`),
so a template value the device's own tab sets right says nothing of another
stage.

**One home for the rule.** `transiesta.pole_count` is TranSIESTA's rule
written once — with its inverse, `pole_energy_for`, the least energy that
gives a count (to a hundredth of an eV, rounded up, since the count
truncates), and the two floors,
`MIN_EQ_POLES` and `MIN_TS_TEMPERATURE_K`; the settings gate asks them for
its information, and the deck's context asks for the count the line states.
When TranSIESTA stops, the run's ending keeps TranSIESTA's own words, shown
by `status`, the Results tab and the record.

#### Vacuum, by axis — measured from the lead

A transport structure may state vacuum anywhere ([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md)
owns periodicity), but a transport calculation is warned of vacuum where its
declaration says the crystal continues:

| axis | declared | the settings gate | why |
|---|---|---|---|
| transport (`c`) | any | **warns of** a room at the boundary above 1.5 of the lead's interlayer spacings (vacuum), or below 1/1.5 of one (a collision: the two leads' end layers meet through the image), naming the cell length that closes it to one spacing — the run goes as set *(the user, 2026-11-18)* — and a collision is warned of at a labelled junction's relaxation too, before the relaxation is paid for (`validation/__init__.py`, the kind table's `relaxes`) | the leads continue through the boundary into the periodic image, so the room there is exactly one layer spacing of the lead (2.40 Å on the Au–BDT–Au junction, a PBE lattice), not zero — centred, each face holds `d/2`, the placement TranSIESTA's recipe gives; more is a gap, and a gap makes the lead a surface (I12) |
| transverse (`a`, `b`) | `periodic` | **warns of** a lead that does not reach across the boundary: its closest approach there above 1.5 of its own nearest-neighbour distance — **each lead on its own**, and named | periodic says the crystal continues across the boundary, and vacuum contradicts the declaration |
| transverse | `isolated` | **allows** it | a wire or chain lead is vacuum-surrounded across the transport axis — the standard TranSIESTA setup — and the vacuum is the one the structure states |

The transport room is the reverse of what `cell.vacuum_thin` tells an
isolated molecule, which is why it is keyed on the kind: the two never both
fire (a junction's relaxation leaves the vacuum half unsaid,
`check_junction_boundary(…, vacuum=False)`).

**How each is measured.** *The lead* is the electrode-labelled atoms — the
whole structure on an electrode stage, which has no labels. *The room* along
transport is vertical, as `cell.classify_seam` measures a seam's: the lowest
atom's image one cell up, less the highest atom. *The spacing* is the median
step between the lead's atomic layers (`cell.detect_layers`). *The reach*
across a transverse boundary is the shortest distance from a lead atom to the
image of a lead atom one lattice vector along that axis; *the bond* is the
lead's shortest interatomic distance inside the cell. **Both use the seam
rule's factor, `cell.SEAM_VACUUM_FACTOR` = 1.5**, for the seam rule's reason: a
boundary is a seam only when the faces across it are close enough to be
bonded, and 1.5 sits above any real relaxation and far below the room even a
thin vacuum layer opens. A lead too small to measure — one layer, one atom —
is said, never passed in silence. **Across a transverse boundary each lead is
measured on its own** — pooled, a lead that tiles would hide one that does not
on the junction's stages, while the electrode stage that sees the second alone
warns of it in the same calculation, and two one-atom leads would measure the
distance between the leads as a bond. Along transport the room is the cell's,
and the spacing is the median of both leads' layer steps, each lead's layers
found on its own so the jump across the molecule is never a step.

**What the transverse check does not catch — by design.** It checks the
structure against its own declaration: vacuum where the axis is declared
periodic. Whether the lead's cell tiles the crystal is the person's to judge,
not molbuilder's (the user, 2026-10-11: *"our check should
really be the most obvious, and consistency check. we are creating tools, not
to invent or limit scientific exploration"*). So a cell one atom column too
long passes on a multi-layer fcc(111) lead, which is still bonded across the
boundary through its next layer (the reach 4.08 Å against a 2.88 Å bond,
1.41); a single-layer one is caught as vacuum (1.73). A correctly tiled
fcc(111), (100) or (110) lead measures 1.000.

**The declaration reaches the junction.** `compose` takes the transverse
kinds the citation recorded — a cited run's deck in its ENGINE-OFFSET block,
which carries the structure's `axis_kind`, a cited pair in its own sidecar —
and states transport along z (`compose.junction_axis_kind`), so a wire's
vacuum is its own declaration, not a contradiction. The lead cut from the
junction keeps the pair (`ElectrodeModel.transverse_kind`). A deck that
records no kinds is read periodic across; a record that states anything but
`periodic` or `isolated` across is refused. **Correcting a cited run's kinds means a new relaxation** (a
pair states its own, set where it is made): the kinds come from the cited
run's deck, a launched run is never rewritten,
and a calculation composed before keeps the kinds it was composed with
(`load_compose_record` reloads the junction it wrote) — so the structure is
declared isolated on the Modify card's Cell tab, relaxed, and that relaxation cited — or
the run is saved as a pair (the Results tab's Export), its cell declared on
the Modify card's Cell tab and the pair cited: the edit marks the pair's record outdated
and keeps it ([`model/structure.md`](?doc=model/structure.md) § 2.2a), and the citation reads its
settings (§ 3.1). No transport-side declaration overrides what was cited
*(the user, 2026-10-11)*.

One fixed distance cannot judge the boundary: it would warn a lead spaced
wider than it (graphite-like, 3.35 Å) at its perfect seam and pass a missing
layer on Au(110) (1.44 Å); so the room is measured against the lead's own
spacing.

#### TBtrans's outputs, on

For a two-electrode junction `tbtrans` writes T(E) and nothing else unless
asked: `TBT.T.Eig`, `TBT.DOS.Gf`, `TBT.DOS.A`, `TBT.DOS.Elecs` and `TBT.T.Bulk`
all default off when there are two electrodes (`m_tbt_options.F90` 535–565).
The catalogue defaults them **on**: the
device DOS (`TBT.DOS.Gf`), the spectral DOS from the electrodes (`TBT.DOS.A`
— `tbtrans` computes it for every electrode but the last unless
`TBT.DOS.A.All` is set, `m_tbt_trik.F90`, so with two leads the left one's), the
leads' bulk DOS and bulk transmission (`TBT.DOS.Elecs`, and `TBT.T.Bulk`,
which writes the bulk transmission and implies the bulk DOS, 547–553), and
**four eigenchannels** (`TBT.T.Eig 4`, the shipped value in § 2a's transmission
panel). `TBT.T.All` stays at `tbtrans`'s own default. **The cost is stated,
not hidden**: the eigenchannels and the two device DOS switch off the path
`tbtrans` takes when only T(E) is asked (`only_T_Gf`, 525–565), so the
transmission stage computes more per energy point — accepted, so that the
record holds the DOS, the leads' DOS and the eigenchannels the report draws.

---

### 6.2 What happens to the STRUCTURE — citation to deck, hop by hop

*§ 6's diagram follows the files and § 6.1 follows the scripts; this section
follows the structure.*

**The one sentence.** A transport calculation never builds a structure — it
takes one that already exists, states the three facts SIESTA could not record,
reorders it, and hands two views of it to the renderer.

```mermaid
flowchart TB
    XV["<b>1 · the citation</b><br/>a run — its result's geometry steps, each with its cell;<br/>its deck's labels and box; its record<br/>a pair — its frames, cell, labels and record"]
    LOAD["<b>2 · labeled_citation_structure</b><br/>a run: its last step, by runs.steps_of<br/>a pair: its own frames, cell and labels<br/>axis_kind: z STATED, x/y as the citation recorded"]
    GATE["<b>3 · _unusable_cell</b><br/>refuses: no cell · not 3 finite vectors · no volume"]
    OVER["<b>4 · the start</b><br/>a run's first step, for the lead gate"]
    SORT["<b>5 · sort_by, the transport key</b><br/>atoms reordered [buf][lower][bridge][upper][buf]<br/>the copy carries its order record"]
    REC["<b>6 · write_compose_record</b><br/>junction.xyz + .molstruct.json (every frame,<br/>the order record) + a run's cited.fdf + provenance"]
    EX["<b>7 · extract_electrode_model → as_structure</b><br/>a SUBSET: the lead<br/>device's lat_a/lat_b verbatim + derived z-period"]
    EM["<b>8 · _emit_geometry</b><br/>cell verbatim · atoms placed by cell.to_engine<br/>species re-derived"]

    XV --> LOAD --> GATE --> OVER --> SORT --> REC
    REC -->|"the JUNCTION<br/>seed · device · transmission"| EM
    REC --> EX -->|"the LEAD<br/>electrode_L · electrode_R"| EM
```

*(Step 5's record is the junction's own order record, carried in its sidecar and stated by every deck, no file of its own; a cited run's geometry is restored before step 5 — [`model/atom-index.md`](?doc=model/atom-index.md) § 4.)*

**Hops 1–6 happen once**, at the first prep, and the two leads are extracted
and checked there (hop 7's checks, the unmoved one among them — warnings, kept
in the record's `warnings`); hop 6 writes
the record. Every later prep re-enters at hop 6, extracts the leads again
from the record and says what it kept (`compose.junction_said`). Hop 7's lead structure (`as_structure`) is built for the two
electrode stages, and **hop 8 runs per stage**.

#### What each hop does to the BOX

| hop | the cell | why |
|---|---|---|
| 1 | a cited run's: SIESTA wrote it with every geometry step of its output; a cited pair's: its sidecar states it | a fixed-cell relaxation ends in the box it started in |
| 2 | a cited run's: its last step's, read by the run door (`runs.steps_of`), **never from the atoms**; a cited pair's: the one its sidecar states | § 7: the box is not recoverable from atom extents |
| 3 | **refused** if absent, non-finite or flat — flat by the cell's own verdict (`cell.ResolvedCell.has_volume`), in words naming the cited pair or run | the citation is the one place user input enters, so it is the one place that checks — and transport derives no cell of its own, by ruling (§ 2a.9; I14) |
| 4–5 | untouched (hop 4 reads a cited run's first step's coordinates, not its box); the sort carries it through `take()` | a reorder states the per-atom fields and nothing else, so the box rides along untouched |
| 6 | written to the sidecar, read back verbatim | |
| 7 | **lateral taken verbatim, transport DERIVED** | the two halves differ on purpose — see below |
| 8 | emitted verbatim | |

#### Hop 7 is the one that confuses people

The lead's box is built from two different kinds of number, and calling both of
them "derived" is what has gone wrong twice:

| | where it comes from | may it be computed? |
|---|---|---|
| **lateral `a`, `b`** | the device's own lattice vectors, **copied** | **no.** This is invariant I6. A computed transverse box severs the crystal — a rectangle cannot tile a 60° hexagonal Au(111) lattice, so the lead would be a different metal from the device it came out of |
| **transport `c`** | $z_{\mathrm{span}} + d_{\mathrm{interlayer}}$, **computed** (`cell.bulk_z_period`) | **yes, and it must be.** A finite slab does not state its own bulk repeat. § 7.1: this is the one number the person is asked to verify, and the lead's card reports whether the resulting seam `CONTINUES`, is `ECLIPSED` or is a `TWIN` |

So *"derived"* is not the thing to be suspicious of. **"Fabricated from atom
extents"** is.

#### A worked example

An illustrative Au(111) junction — six lead layers a side, a molecule between:

```
the junction, from the citation
    cell   a = (17.30, 0.00, 0)      <- 60 degrees, hexagonal
           b = ( 8.65, 14.98, 0)
           c = ( 0,     0,    46.2)  <- the device length
    axis_kind  periodic, periodic, transport

the lead, extracted from the L-electrode region
    cell   a = (17.30, 0.00, 0)      <- COPIED, character and all
           b = ( 8.65, 14.98, 0)     <- COPIED
           c = ( 0,     0,    14.4)  <- COMPUTED: 12.0 span + 2.40 spacing
    axis_kind  periodic, periodic, periodic   <- bulk along transport; the
                                                 transverse pair is the device's own
```

The lead's `b` keeps its `14.98` y-component. That single number is what I6
buys: drop it and you have a rectangle, and the gold no longer joins up
sideways.

#### What each hop does to the rest of the METADATA

| | carried | notes |
|---|---|---|
| regions, annotations, `info`, identity | hops 2→6 | `replace()` names the per-atom fields and carries everything else, so the label store, the recorded contract and the identity columns all survive the sort; a cited pair states its identity, and a cited run has none to survive |
| regions, annotations, `info`, identity | **hop 7 — NOT carried** | `as_structure()` states elements, positions, title, cell and `axis_kind`, and nothing else. A lead therefore renders with no region partition (correct — it has no partition to state), and also with no recorded contract and no identity columns |
| `axis_kind` | **z stated at hop 2; x and y as the citation recorded them** | along z it is a fact of *being a transport calculation*: I8 settles it, z is open. Across z it is the person's declaration: a cited run's deck recorded it — its ENGINE-OFFSET block carries the structure's kinds — and a cited pair's sidecar states it: a slab junction is periodic across, a wire or chain junction isolated (§ 6.1c). A deck from before that record states none, and its junction is read periodic across. SIESTA's own output carries no kinds; it has no such concept |
| `engine_offset` | **a cited run's: the engine's `0` stated at hop 2 (the run's view, `Structure.in_engine_box`), kept; a cited pair's: the one its sidecar states, kept, or none, so the rule centres it** | a run's output is SIESTA's own frame, the cell at the origin, and the Results tab's view of the run draws it there; every stated origin is kept in a new calculation ([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 6.0, *Every stated origin is kept*), and an atom it leaves outside along z is said at every prep (below). An authoring sidecar's offset belonged to *different* coordinates and is never carried |

#### Where the box and the atoms come from

`_emit_geometry` writes the frame `transiesta.engine_frame_for` returns — ONE
box decision and ONE placement. The **cell** is the structure's own, read raw
(the frame the deck passes, else `engine_frame_for`'s), because on this path it is always stated: hop 3
refuses a citation without one, and hop 7 always states one. There is nothing
for `resolve_cell()` to derive, and if it ever did derive one the answer would
be a padded box, which is the thing § 7 forbids. The **atoms** are placed by
`cell.to_engine` ([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 6.0): the junction enters the
calculation as cited (§ 4) — a cited run's engine origin and a cited pair's
stated origin kept, a pair stating none centred by the rule; a lead taken out
at hop 7 states none, so the rule centres it in its own cell.

---

### 6.3 When an engine stops — what its message may mean *(user, 2026-10-20: "don't do the job of the engine"; "just leave hint and information … to note user what error message could mean"; "this could be in result?")*

An engine's own checks are the engine's: prep does not repeat them. When a
run stops, the result says why in the engine's words — a SIESTA or TBtrans
`die` prints its reason, then *Stopping Program from Node*, and the reading
pass keeps the reason ([`model/parse.md`](?doc=model/parse.md) § 2b) — and,
where molbuilder knows the message, what it may mean: `status` and the Results
tab say it of a run's first failed point, whose folder they open
([`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) § 7), and the
transport record of every failed point, from one table
(`siesta_grammar.STOP_MEANINGS`):

| the engine says | what it may mean |
|---|---|
| *Electrode connectivity is not perfect* — TranSIESTA, as the device starts (`ts_electrode.F90` `check_connectivity`) | a lead's Hamiltonian reaches past its neighbouring cell: the lead block is thinner than the reach of its orbitals and projectors (I11), and TranSIESTA builds a lead's self-energy from neighbouring cells only. The lines above it in the output name the atoms that reach across. Label more electrode layers on the junction (a whole stacking period more), relax it again and cite that run (§ 7.1) |
| *Transiesta calculation was a Gamma calculation while you request transmission k-points* — TBtrans, as it starts (`tbt_init.F90`) | the device ran at the Γ point alone, so its Hamiltonian was saved for that one k-point: leave `tbt_k_grid` blank or 1 1 1, or raise `kgrid` in the electrode plane and run the seed, the leads and the device again (§ 0.3b) |

## 7. The scientific baseline

A defensible starting point (**all values to be convergence-tested**):

| Quantity | Baseline | Note |
|---|---|---|
| XC | GGA-PBE | identical across every stage (I1) |
| Pseudos | PseudoDojo PBE (Au/C/S/H), validated | `molbuilder pseudo check` gate ([`vanSetten2018`]) |
| Basis | **DZP everywhere** | DZP = double-ζ + polarization (SIESTA PAO tier); drop to the smaller SZP for bulk-Au only after a $T(E)$ check |
| `MeshCutoff` | 400 Ry (converge 300→500) | Au is **semicore** (5s5p5d valence — a shallow d shell) → needs a fine grid. The catalogue's default is **300** (`mesh_cutoff`, `template.default_of`), and a transport stage takes the cited relaxation's own value (`transport/citation_defaults.py`); 400 is set in the calculation's template, where it applies to every stage (§ 2a.7); how to converge it: [`engines/tuning.md`](?doc=engines/tuning.md) § 2.6 |
| `PAO.EnergyShift` | 0.01 Ry | sets orbital range → electrode thickness |
| Shared k-point grid (x, y) | converge 2×2 → 4×4 → 6×6 | identical in device and electrode (I7); how to converge a k-point grid: [`engines/tuning.md`](?doc=engines/tuning.md) § 2.7 |
| Device `kz` | **1** | open boundary (I8) |
| Electrode `kz` | converge (default **100**; warned below 50 and above 200, refused at 0) | dense bulk z-sampling (I9, § 0.2) |
| Electrode thickness | **~6 Au(111) layers** | enough layers that the boundary potential is flat (verify, below); ~6 a side is a marginal start. TranSIESTA's principal-layer check is a separate test (§ 6.3): 3 layers passed it on AuBDTAu |
| z-vacuum | **0** | slab-junction model; nonzero ⇒ cluster model |

> **Which of these are knobs today: all but three.** Device `kz` is fixed (I8);
> the electrode thickness and the z-vacuum are the structure's (§ 2a.9, § 2a.13). Every
> other value in the table above
> is a catalogue row in the calculation's own template, defaulted from the cited
> run at `molbuilder describe` (§ 2a.7) and editable there — including the basis, the
> EnergyShift and the XC pair, which the four layouts render through
> `BASIS_SECTION` and `XC_SECTION` like any other section item. Measured on a
> rendered device deck: `PAO.BasisSize DZP`, `PAO.EnergyShift 0.01 Ry`,
> `XC.functional GGA`, `XC.authors PBE`, each with its own provenance note.

Three corrections that catch real mistakes:

- **Electrode thickness.** TranSIESTA's **principal layer** — the slab thickness
  beyond which a lead layer couples only to its immediate neighbour — is
  checked by TranSIESTA itself, and is the measure: on AuBDTAu the geometric
  repeat, 3 Au(111) layers ($c$ = 7.193 Å), passed it (*"L principal cell is
  perfect!"*) even with the diffuse `PAO.EnergyShift 0.005 Ry`, whose Au 6s
  radius is 6.64 Bohr (3.5 Å) against the 2.40 Å interlayer spacing of this
  junction's PBE lattice ($c$/3; 2.35 Å on the experimental lattice,
  [`science/junction-cell.md`](?doc=science/junction-cell.md) § 2)
  [`Papior2017`, `Soler2002`]. Read that line in
  the device's output rather than assume it. Separately, the
  electrostatic potential must reach its **bulk value at the lead boundary** (else Σ
  is applied where the molecule still perturbs the metal): TranSIESTA prints the
  boundary potential — **verify it is flat**, and add Au layers if not. Six
  layers/side is *marginal*.
- **A basis step scatters.** For *transport* the observable *is* the transmission,
  so an SZP→DZP discontinuity inside the metal acts as a spurious scatterer — a
  basis-set change looks like a real potential step to the electron [`Brandbyge2002`].
  Default to DZP everywhere (I5).
- **The cell is hexagonal, and you may relax at a coarser k-point grid than transport.**
  Au(111) tiles the transverse plane (lateral vectors ≈ 17.3 Å at 60°) — the box is
  **not** recoverable from atom extents (padding fabricates an orthorhombic box that
  severs the periodic gold), so the real lattice is carried through rather than
  recomputed — the run's output states it and the extraction copies it (§ 6.2).
  Forces are
  k-robust while the sharp $T(E_F)$ Fermi-surface integral is not, so it is sound to
  **relax at a coarser k-point grid in the electrode plane (e.g. 2×2×1) and run transport denser (e.g.
  4×4×1)** [`Soler2002`, `Papior2017`]. The transport calculation defaults the shared k-point grid
  from the cited relaxation's own grid (§ 2a.7) and the device's transport axis
  is 1 by rule ([`engines/siesta.md`](?doc=engines/siesta.md) § 6.1) — so relax at the
  coarser k-point grid, cite that run, and raise the transport's `kgrid` in its
  template: the change applies to every SCF stage at once. The transmission's
  `TBT.k` is its own item, `tbt_k_grid`, which left blank is three times the
  shared grid (`kmesh.transmission_start`, § 0.3b) and is set on the
  transmission's tab. Γ-only (1×1×1) is wrong for periodic
  metallic leads: even with the lead atoms held it gives a poorly defined $E_F$.

### 7.1 The metal crystal — stacking, layer counts, and the two boundaries

Everything above sizes the electrode *electronically* (orbital range, principal
layer). This sizes it **crystallographically**, which is a separate constraint
and the one that decides whether a lead is bulk metal or a defect. The full
derivation, with the measurements behind it, is
[`science/junction-cell.md`](?doc=science/junction-cell.md); this is what a
transport run needs from it.

**Every metal molbuilder builds electrodes from is fcc** — Au, Ag, Cu, Ni, Pt,
Pd (`data/fcc_lattice.json`). So the stacking is set by which face the molecule
sees:

| surface | stacking | period |
|---|---|---|
| (111) | ABCABC | **3 layers** |
| (100) | ABAB | **2 layers** |
| (110) | ABAB | **2 layers** |

The interlayer spacing $d$ of each face, and its value for Au on the
experimental and the PBE lattice, is
[`science/junction-cell.md`](?doc=science/junction-cell.md) § 2.

**The lead uses the same $a$ the device was built with** — for a PBE run
`a_pbe`, not the room-temperature experimental value. Which constants
`fcc_lattice.json` carries (and the third the Molbuilder tab can measure off
your own relaxed bulk run), and why a 1–2 % lead/device mismatch breaks I10:
[`science/junction-cell.md`](?doc=science/junction-cell.md) § 2.2; measuring
your own, § 2c there.

**There are two z-boundaries in a transport calculation, and they are judged
differently.**

*The bulk electrode cell (I9 — a genuinely periodic run).* Its z-period must be
a real lattice repeat, so the wizard derives $z_{\mathrm{period}} = z_{\mathrm{span}} + d$
(`cell.bulk_z_period`) rather than the atoms' extent, and warns that the layer
count must be a whole stacking period. **This is the boundary that matters**,
because Σ is built from how this cell tiles. On (111), an electrode region whose
layer count is not a multiple of 3 tiles into a **twin** (4 or 7 layers give
something worse — an eclipsed, head-on contact), so Σ then describes a faulted
crystal rather than bulk gold. Six layers in the electrode region satisfies it;
four does not. **This is measured and reported, never enforced** (the rule the
electrode orientation follows): one rule classifies the lead's periodic seam
and words it (`wizard.seam_finding`) — *continues* as information; *eclipsed*,
*twin*, or undetermined (a block of fewer than three layers, on any plane: the
lead path does not know the plane) as a warning, naming
the layer count as the cause — said on the Transport card and by the lead stage's
settings gate at every prep, printed and written into the lead deck's
`.validation.txt`. A faulted seam composes — you may mean it — but it is
a faulted bulk Hamiltonian, because this lead is what becomes the self-energy.

*The device cell boundary (I8 — open).* The device runs at `kz = 1`; beyond the
outermost lead layers sit the semi-infinite leads, entering only as Σ. What lies
across the device cell's periodic boundary is **replaced**, so its registry is
not part of the transport physics. What I12 does require is that the padding
there be one interlayer spacing and not vacuum — z-vacuum $\approx 0$ at the leads,
because a real gap severs the lead instead of continuing it.

**A caution about mirrored junctions.** A `-z` slab placed as a **mirror** of
the `+z` one makes both electrodes present the same face to the molecule — the
point of a symmetric junction — but also gives the two outermost layers the
same in-plane registry, so they meet head-on across the device boundary; why, and why no layer count or
other point-group operation changes it, is
[`science/junction-cell.md`](?doc=science/junction-cell.md) § 3.2. Under I8
this costs the transport calculation nothing. It does contaminate the
boundary-layer density in any **periodic** run of that same cell — a plain
single-point, or a relaxation if those layers are not held.

---

## 8. The transport calculation, its web tab, and what follows

The five stages are prepared, launched and concluded like any other stage —
through the same verbs and run scripts as everything else. The electrode
`.TSHS` and seed `.DM` hand-offs are the first launch's gather (three
refusals per input, § 6.1). A bias sweep's points ride one submission, the
one walk script, because the `.TSDE` hand-forward is an efficiency inside one
launch, not a scheduling judgement between results a person should read.

- **The calculation.** A transport calculation (`--calculation transport`)
  runs citation → sort → gates → five derived stages → the bias sweep (one
  walk, chained by `.TSDE`) → `summarize task` → `<label>.transport.json`,
  its stages derived from the region labels (§ 4).
- **The web tab.** The Transport tab describes a transport calculation
  ([`engines/transport-tab.md`](?doc=engines/transport-tab.md); the page as
  built: [`web/tabs.md`](?doc=web/tabs.md) § 4; its routes:
  [`web/web-api.md`](?doc=web/web-api.md) § 4).
- **Follow-up** ([`plans/plan.md`](?doc=plans/plan.md), *After the finish
  line*: transport's convergence sweep): a **convergence sweep** mode
  (auto-vary the shared k-point grid / `MeshCutoff` / electrode thickness and
  report where $T(E_F)$ stops moving); and a **PySCF-NEGF** backend — which
  arrives as **a `spec_for` arm and a set of catalogue rows**, its OWN config
  dataclass and the panel that renders it
  ([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 9), all in
  one commit. Until then its sub-tab is drawn and disabled, and no config
  carries its fields. How an engine joins is
  [`engines/overview.md`](?doc=engines/overview.md) § 5.

---

## 9. References

Every work this family cites is in `science/references.bib`, by key, with
its full reference and DOI; what each is cited for here, and the preprint
where there is one:

| key | the work | cited for |
|---|---|---|
| `Brandbyge2002` | TranSIESTA's NEGF method, *Phys. Rev. B* **65**, 165401 (2002); arXiv:[cond-mat/0110650](https://arxiv.org/abs/cond-mat/0110650) | its § II defines the left / right / scattering partition, its § III.B the equilibrium contour (§ 1.1); the basis-continuity and open-boundary invariants (§ 5, § 7) |
| `Papior2017` | modern TranSIESTA, *Comput. Phys. Commun.* **212**, 8 (2017); arXiv:[1607.04464](https://arxiv.org/abs/1607.04464) | the electrode and principal-layer requirements, multi-electrode chemical potentials (§ 1.1, § 5, § 7) |
| `Soler2002` | the SIESTA method, *J. Phys.: Condens. Matter* **14**, 2745 (2002); arXiv:[cond-mat/0111138](https://arxiv.org/abs/cond-mat/0111138) | the PAO basis, `PAO.EnergyShift` and its link to orbital range, `MeshCutoff`, the one template (§ 5, § 7) |
| `vanSetten2018` | PseudoDojo, *Comput. Phys. Commun.* **226**, 39 (2018); arXiv:[1710.10138](https://arxiv.org/abs/1710.10138) | the validated Au/C/S/H pseudopotentials (§ 5, § 7) |
| `Stokbro2003` | *Comp. Mat. Sci.* **27**, 151 (2003) | the Au–BDT–Au geometry and the Au electrodes' `MeshCutoff` (≥ 250–300 Ry) (§ 5) |
| `Xiao2004` | *Nano Lett.* **4**, 267 (2004) | Au–BDT ≈ 0.011 G₀, the benchmark DFT-NEGF overestimates ([`engines/transport-physics.md`](?doc=engines/transport-physics.md) § 1) |
| `Ozaki2010` | *Phys. Rev. B* **81**, 035116 (2010) | the pole expansion of the Fermi function on the equilibrium contour (§ 1.1, § 6.1c) |
| `LopezSancho1985` | the surface Green's function iteration | how each lead's self-energy is computed (§ 0.2) |
| `SiestaManual542` | the SIESTA 5.4.2 manual, TranSIESTA and TBtrans | the engines' own rules quoted throughout |
| `Papior2019`, `Thygesen2005`, `Thygesen2005b`, `Strange2008`, `Falkenberg2015`, `Hoft2007` | k-point sampling in transport | the k-point grids and their warnings (§ 0.2, § 0.3b) |
| `Frederiksen2007` | inelastic transport from first principles | what a frame set does not compute: the inelastic steps (§ 2a.9) |
