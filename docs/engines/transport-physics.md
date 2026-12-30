# Transport physics — the open junction, and one worked by hand

**Role:** guide and contract — a guide to the physics (§ 1, § 2.1–2.10), binding
nothing; the contract of the example notebook (§ 2.11)
**Domain:** engines → transport
**Companions:** [`engines/transport.md`](?doc=engines/transport.md) (the contract: the stages, the parameters,
the invariants — every rule this guide restates is its own, and where a
sentence here could disagree with it, the contract is the rule);
[`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md) (reading a finished calculation's results in Python);
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5
(where the example notebook is saved); `science/references.bib` (every work
cited, by key).

Part of the transport family; start at [`engines/transport.md`](?doc=engines/transport.md) § 0.

The physics of an electron-transport calculation in one page (§ 1), and one
junction small enough to write every matrix out, step by step, with the
same steps run by SIESTA on a hydrogen chain and the example notebook that
computes them (§ 2). A guide: it explains, and binds nothing — but for
§ 2.11, the contract of the example notebook `transport-junction-by-hand.ipynb`:
what it holds, what each of its checks asserts, and what *Run All* does
anywhere.

---

## 1. The physics in one page

A junction is an **open-boundary** problem: a finite scattering region C between
two semi-infinite leads L, R extending to $\pm\infty$ along the transport axis (z). The
leads enter C only through **self-energies** $\Sigma_{L,R}(E)$, built from the *pristine
bulk* lead H/S — the device Green's function is
$G(E) = [E \cdot S_C - H_C - \Sigma_L - \Sigma_R]^{-1}$ and the transmission is
$T(E) = \mathrm{Tr}[\Gamma_L G \Gamma_R G^\dagger]$, where $\Gamma_{L,R} = i(\Sigma - \Sigma^\dagger)$ are the leads' **broadening
matrices** (how strongly each lead couples to the device). That gives
$G = G_0 \cdot T(E_F)$ [`Brandbyge2002`, `Papior2017`]. Each step's equation,
in the order the stages run them, with the manual's words:
[`engines/transport.md`](?doc=engines/transport.md) § 1.1.

```mermaid
flowchart LR
    LL["L lead → −∞<br/>pristine bulk Au<br/>(source of Σ_L, μ_L)"] -->|"−A3"| LE["L-electrode<br/>bulk slab"]
    LE --- BR["bridge<br/>molecule + contacts"]
    BR --- RE["R-electrode<br/>bulk slab"]
    RE -->|"+A3"| RR["R lead → +∞<br/>pristine bulk Au<br/>(source of Σ_R, μ_R)"]
```

The three boxed regions in the middle — `L-electrode | bridge | R-electrode` (the
[`engines/transport.md`](?doc=engines/transport.md) § 4 partition) — are *one* SIESTA cell. The semi-infinite leads on either side are
**not** atoms in that cell; they enter only as the self-energies Σ, computed from a
*separate* bulk-lead run, and each carries a chemical potential μ. `±A3` marks the
direction the lead extends (the third lattice vector).

Three consequences drive **every** parameter choice:

1. **Σ comes from a separate, pristine bulk-lead run** — *not* from held atoms
   in the device (holding atoms still is only a geometry constraint). Hence the
   leads are runs of their own, apart from the device — in molbuilder, five
   stages ([`engines/transport.md`](?doc=engines/transport.md) § 0.1).
2. **The transport direction is open** → the device's k-point grid has **one k-point along z**. Any
   `kz > 1` re-imposes Bloch periodicity along the wire and destroys the transport
   physics.
3. **Geometry fixes the physical model; the k-point grid only sets integration
   accuracy.** Adding lateral vacuum makes a *cluster* (a different Hamiltonian); a
   denser k-point grid of the *same* geometry just integrates it better.

> **Honest caveat (report it, don't hide it).** Plain LDA/GGA-DFT+NEGF
> **systematically overestimates** single-molecule conductance by ~1–2 orders of
> magnitude — the DFT **HOMO–LUMO gap** (the spacing between the molecule's highest
> filled and lowest empty orbital) comes out too small, so level alignment to $E_F$
> is off. For Au–BDT, experiment is ≈ **0.011 G₀** [`Xiao2004`] while GGA-NEGF
> gives ~0.1–0.4 G₀ (0.24 G₀ in a benchmark with converged k-points, 0.37 G₀
> with Γ alone [`Strange2008`]). The contract here gives a *numerically correct*
> GGA-NEGF result; closing the gap to experiment needs beyond-DFT corrections
> (**scissors / DFT+Σ** — rigidly shifting the DFT levels, or adding a self-energy
> correction — or hybrid functionals). molbuilder's job is to surface this caveat
> honestly rather than imply DFT-NEGF == experiment; every transport record
> carries it ([`engines/transport-results.md`](?doc=engines/transport-results.md) § 3).

---

## 2. A junction by hand — every matrix, every file *(user, 2026-10-22)*

*(The user, 2026-10-22: "a small size sample where you can actually lay out
step by step how the matrix goes from one to another … which matrix saved in
what file … I would like to see an actual concrete matrix or data, and then
see the workflow … then I can correlate that to the theory.")*

**What this is, and what it is not.** A junction small enough to write every
matrix out, computed by the example notebook at the end of this section
(*The notebook*) — the
**same steps and the same equations** the five stages run ([`engines/transport.md`](?doc=engines/transport.md) § 1.1), on a
**model Hamiltonian**. It is **not SIESTA**: it runs no SIESTA and reads no
SIESTA file. Where the two differ:

| | this example | SIESTA, TranSIESTA, tbtrans |
|---|---|---|
| the Hamiltonian | a tight-binding model: one orbital per site, its numbers chosen | Kohn–Sham DFT: kinetic energy, pseudopotentials, Hartree and exchange–correlation, on a real-space grid (`MeshCutoff`), in atomic orbitals (`PAO.BasisSize`) |
| how H follows the density | one term, U: a molecule site's level rises 1 eV per electron it gains — standing in for Hartree and exchange–correlation | H[ρ] rebuilt from ρ on the grid, every iteration |
| the overlap S | 1 (orthogonal orbitals) | atomic orbitals overlap: S is a matrix, and stands beside E in every inverse, $z \cdot S - H$ — nothing else changes |
| the 0 V density | the two-lead form, on the real axis, 24,000 energies: the equilibrium density less what the device's $\eta_{\mathrm{device}}$ absorbs, a level below the lead's band left empty | the equilibrium density itself, by Ozaki's continued-fraction expansion of the Fermi function [`Ozaki2010`] — 123 poles above the real axis at 300 K and one point far up it ([`engines/transport.md`](?doc=engines/transport.md) § 6.1c) |
| the mixing | linear, half old and half new | Pulay (`SCF.Mixer.*`) |
| the lead's coupling | to the next cell along z only (one site a cell) | the same rule — a principal layer ([`engines/transport.md`](?doc=engines/transport.md) § 5, I11) — on blocks hundreds of orbitals wide |

What carries over unchanged is **what each step computes, from what, and
which file hands it on** — the thing this section is for.

### 2.1 The model

```
 … lead ─ lead ─ [ site 0 ]─[ site 1 ]═[ site 2 ]─[ site 3 ] ─ lead ─ lead …
   endless L      L-electrode   the molecule      R-electrode    endless R
                   block                            block
```

| | value | the transport word |
|---|---|---|
| the lead (gold) | on-site 0 eV, hopping −2 eV between neighbours | its band runs from −4 to +4 eV |
| the molecule | two sites, bare level +1.0 eV each, −1.5 eV between them | two orbitals: bonding near −0.5 eV, antibonding near +2.5 eV |
| molecule ↔ electrode block | −1.0 eV | the contact |
| U | 1.0 eV per electron, on the molecule's sites | how its levels follow its charge |
| temperature, broadening | 300 K ($kT = 0.0259\ \mathrm{eV}$); $\eta_{\mathrm{lead}} = \eta_{\mathrm{device}} = 1\ \mathrm{meV}$ by default, each set on its own | `ElectronicTemperature`; the leads' `TS.Elecs.Eta` / `TBT.Elecs.Eta`, the device's `TS.Contours.nEq.Eta` / `TBT.Contours.Eta`, a tenth of the leads' unless set ([`engines/transport.md`](?doc=engines/transport.md) § 2a.13) |

### 2.2 Steps 2–3 · a lead's run → its `.TSHS`

The lead is a periodic crystal along z: one site a cell, so its Hamiltonian
is two numbers — the cell's own, **H₀₀**, and its coupling to the next cell,
**H₀₁** — with the overlap beside each. Its band is $E(k) = 0 + 2 \cdot (-2) \cdot \cos k$, filled with one
electron a site, both spins: its Fermi level is the band's middle,
**$E_F = 0.0\ \mathrm{eV}$**. A lead's run finds it by sampling its `electrode_kz` k-points along
z ([`engines/transport.md`](?doc=engines/transport.md) § 0.2); this chain's is exact by symmetry, so the model states it.

```
the lead's .TSHS holds:   H00 = [ 0.0 ]   H01 = [ -2.0 ]   S00 = [ 1.0 ]   S01 = [ 0.0 ]   E_F = 0.0 eV
```

That is all a lead hands on. Its density stays in its own run; no self-energy
is in the file.

### 2.3 The self-energy, built from the `.TSHS` — Lopez Sancho

The device needs, at every energy E, what the endless lead behind its
electrode block does to it. The surface Green's function g_s of the
half-infinite lead is summed by Lopez Sancho's doubling [`LopezSancho1985`]
— each iteration folds twice as many cells in, until the coupling still to
fold is zero (`m_ts_electrode.F90`). At $E = 0$:

| iteration | 1 | 2 | 4 | 8 | 12 | 14 | 15 | 16 | 17 |
|---|---|---|---|---|---|---|---|---|---|
| coupling still to fold (eV) | 4.0 × 10³ | 2.0 × 10³ | 5.0 × 10² | 3.1 × 10¹ | 1.65 | 6.7 × 10⁻² | 1.1 × 10⁻³ | 3.1 × 10⁻⁷ | 2.4 × 10⁻¹⁴ — done |

$g_s(0) = \boldsymbol{-0.500\,i}\ \mathrm{eV}^{-1}$ — the chain's closed form, $g_s(z) = \bigl(z - \sqrt{z^2 - 4t^2}\bigr)/(2t^2)$, which at $z = 0$ is $-i/\lvert t\rvert$; at the notebook's $z = i\eta_{\mathrm{lead}}$, $\eta_{\mathrm{lead}}$ = 1 meV, it is $-0.499875\,i$, matched to $10^{-10}$.
The self-energy on the electrode block is $\Sigma(E) = H_{10} \cdot g_s(E) \cdot H_{01}$, and its
broadening $\Gamma = i(\Sigma - \Sigma^\dagger)$:

| E (eV) | −3.0 | −0.5 | 0.0 | +1.0 | +2.5 |
|---|---|---|---|---|---|
| Σ (eV) | −1.499 − 1.322 i | −0.250 − 1.984 i | 0.000 − 2.000 i | +0.500 − 1.936 i | +1.250 − 1.561 i |
| Γ (eV) | 2.645 | 3.968 | 3.999 | 3.872 | 3.122 |

**Under a bias** the lead's $E_F$ is placed at its chemical potential
$\mu = \pm V/2$ before the doubling ($H_{00} - (E_F - \mu) \cdot S_{00}$,
`m_ts_electrode.F90:1461–1462`): the same `.TSHS` gives the self-energy at
every voltage, shifted — $\Sigma(E; \mu) = \Sigma(E - \mu; 0)$. TranSIESTA computes Σ at
every energy of its contour, once a bias, and keeps them in
**`tsgf/<label>.v0.TSGFL`** and **`.TSGFR`** ([`engines/transport.md`](?doc=engines/transport.md) § 2a.11), read back at every
iteration — here, the 24,000 energies of the integral, computed once and
reused by every iteration below.

### 2.4 Step 1 · the seed → `.DM`

The seed treats the whole four-site cell as a periodic crystal along z
(site 3 couples to site 0 of the next cell) — an ordinary SCF, sampled at 200
k-points and filled to E_F. Its density matrix, ρ₀ — row and column the
sites 0 to 3, the diagonal each site's electrons (both spins), off the
diagonal the bond orders:

```
the seed's .DM:   [[ 1.0341  0.3374  0.0843 -0.0437]
                   [ 0.3374  0.9146  0.852   0.0843]
                   [ 0.0843  0.852   0.9146  0.3374]
                   [-0.0437  0.0843  0.3374  1.0341]]
```

It is only where the device starts: 0.9146 electrons on each molecule site.

### 2.5 Step 4 · the device at 0 V → `.TSDE` and `.TS.HSX`

The device is the same four sites, now **open**: the two leads attach to
sites 0 and 3 through their self-energies. One iteration of the
self-consistent cycle is four lines:

1. **$H[\rho]$** from the density: each molecule site's level is $1.0 + U \cdot (n - 1)$;
   the electrode blocks keep the lead's own (`TS.Elecs.Bulk true`).
2. **$G(E)$** $= \left[(E + i\eta) \cdot S - H - \Sigma_L(E) - \Sigma_R(E)\right]^{-1}$ at every energy — $\Sigma_L$
   added at the corner (0, 0), $\Sigma_R$ at (3, 3).
3. **$\rho$** $= (2 / 2\pi) \int \left[G\, \Gamma_L\, G^\dagger f(E - \mu_L) + G\, \Gamma_R\, G^\dagger f(E - \mu_R)\right] dE$ — the
   electrons each lead fills in, up to its own $\mu$; the 2 is the two spins.
4. **mix** the new density with the old, and stop when it no longer changes.

From the seed's 0.9146:

| iteration | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| molecule site, in | 0.9146 | 0.8753 | 0.8615 | 0.8566 | 0.8549 | 0.8542 | 0.8540 | 0.8539 |
| molecule site, out | 0.8360 | 0.8478 | 0.8517 | 0.8531 | 0.8536 | 0.8538 | 0.8538 | 0.8538 — converged |

The two matrices a converged point leaves:

```
H(0 V) -> .TS.HSX:  [[ 0.     -1.      0.      0.    ]      rho(0 V) -> .TSDE:  [[ 0.9951  0.4176  0.1347 -0.0887]
                     [-1.      0.8538 -1.5     0.    ]                          [ 0.4176  0.8538  0.7746  0.1347]
                     [ 0.     -1.5     0.8538 -1.    ]                          [ 0.1347  0.7746  0.8538  0.4176]
                     [ 0.      0.     -1.      0.    ]]                         [-0.0887  0.1347  0.4176  0.9951]]
```

The molecule gave up 0.29 electrons to the leads, so its levels sank by
$U \times 0.146 = 0.146\ \mathrm{eV}$ each: the bonding orbital from −0.50 to −0.65 eV, the
antibonding from +2.50 to +2.35 eV (the eigenvalues of H's molecule block).
That shift is what self-consistency is for.

### 2.6 Step 4 · a bias point, 0.4 V → its own `.TSDE` and `.TS.HSX`

At 0.4 V the left lead is filled to $\mu_L = +0.2\ \mathrm{eV}$ and the right to
$\mu_R = -0.2\ \mathrm{eV}$, and the electrons' potential energy falls across the device as a ramp,
+0.2 eV on site 0 to −0.2 eV on site 3. The leads' self-energies are computed again
at the shifted μ — the 0.4 V pair, `tsgf/<label>.v0.4.TSGFL` — and the cycle
starts **from the 0 V density**, the manual's *"copy the TSDE from the
closest, previously, calculated bias"*:

| iteration | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| site 1 · site 2, in | 0.8538 · 0.8538 | 0.8257 · 0.8733 | 0.8186 · 0.8780 | 0.8168 · 0.8790 | 0.8163 · 0.8793 | 0.8162 · 0.8793 |
| site 1 · site 2, out | 0.7976 · 0.8928 | 0.8115 · 0.8826 | 0.8150 · 0.8801 | 0.8158 · 0.8795 | 0.8161 · 0.8794 | 0.8161 · 0.8793 — converged |

**6 iterations; started from the seed instead, 8.** Here the saving is two
iterations; on the 312-atom junction [`engines/transport.md`](?doc=engines/transport.md) § 1.2's table was measured on, each
iteration is that table's expensive unit, and the start near the answer is also what keeps a bias sweep
on the solution continuous with equilibrium ([`engines/transport.md`](?doc=engines/transport.md) § 1.1). The point's two files:

```
H(0.4 V) -> v0.4/.TS.HSX:  [[ 0.2    -1.      0.      0.    ]   rho(0.4 V) -> v0.4/.TSDE:  [[ 0.9756  0.3978  0.1129 -0.0842]
                            [-1.      0.8828 -1.5     0.    ]                                [ 0.3978  0.8161  0.7673  0.1539]
                            [ 0.     -1.5     0.8127 -1.    ]                                [ 0.1129  0.7673  0.8793  0.4361]
                            [ 0.      0.     -1.     -0.2   ]]                               [-0.0842  0.1539  0.4361  1.0173]]
```

The field pushed electrons towards the side of lower electron energy — the
higher electric potential: site 1 now holds
0.816, site 2 0.879.

### 2.7 Step 5 · the transmission → `.TBT.nc`

tbtrans runs no cycle. It reads a point's H (`.TS.HSX`) and both leads'
`.TSHS`, builds the self-energies again at its own energies, and at each
energy computes **$T(E) = \mathrm{Tr}[\Gamma_L G \Gamma_R G^\dagger]$** — here one number, since each $\Gamma$
sits on one site: $\Gamma_L \Gamma_R \lvert G_{03}\rvert^2$.

| E (eV) | −3.0 | −2.0 | −1.0 | −0.5 | 0.0 | +0.5 | +1.0 | +2.0 | +2.5 | +3.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| T(E, 0 V) | 0.0098 | 0.0703 | 0.6869 | 0.9470 | **0.5804** | 0.3970 | 0.3411 | 0.5139 | 0.9256 | 0.4949 |
| T(E, 0.4 V) | 0.0097 | 0.0708 | 0.6956 | 0.9422 | 0.5755 | 0.3949 | 0.3403 | 0.5162 | 0.9284 | 0.4774 |

Two resonances: **−0.643 eV** ($T = 0.995$, the bonding orbital) and
**+2.635 eV** ($T = 0.993$, the antibonding one, above its isolated level
because the leads push it) — found on a 0.1 meV grid; the 0.01 eV mid-rule
grid below samples them at −0.645 and +2.635. **A window of −2…2 eV never sees the second**; widened to −3…3 eV
it does — the case [`engines/transport.md`](?doc=engines/transport.md) § 1.2 starts from. On the mid-rule grids at 0.01 eV
(`m_integrate.f90`) the −2…2 window is 400 energies and −3…3 is 600, the 400
among them; computed in both runs, those 400 agree to 2 × 10⁻¹³ — the same
device H, the same leads, the same energy: **the same number, computed
again**.

### 2.8 The conductance and the current — the record

- **$G = G_0 \cdot T(E_F) = 0.5804\, G_0 = 45.0\ \mu\mathrm{S}$** ($G_0 = 2e^2/h = 77.48\ \mu\mathrm{S}$).
- **I(0.4 V)**, the Landauer integral of T over the bias window with both
  leads' Fermi functions ([`engines/transport.md`](?doc=engines/transport.md) § 1.1, step 5):
  - **low-bias approximation** — T(E, 0) integrated, the record's own sum
    (`record.low_bias_iv`): **1.822 × 10⁻⁵ A**;
  - **self-consistent** — T(E, 0.4 V), tbtrans's own sum at that point:
    **1.807 × 10⁻⁵ A**.

  0.8 % apart at 0.4 V, because the nearest resonance is 0.64 eV from E_F
  and the window's half-width only 0.2 eV — the comparison [`engines/transport.md`](?doc=engines/transport.md) § 2a.10 asks a
  person to make before trusting the approximation.

### 2.9 Every file, what it holds here, and who reads it

| file | made by | holds — here | read by |
|---|---|---|---|
| `<label>_L-electrode.TSHS`, `…_R-electrode.TSHS` | each lead's run | $H_{00} = [0]$, $H_{01} = [-2]$, $S_{00} = [1]$, $S_{01} = [0]$, $E_F = 0$ | the device, at every bias; the transmission, at every point |
| `<label>.DM` | the seed | ρ₀ above | the device's 0 V point, once, as its start |
| `tsgf/<label>.v0.TSGFL`, `.TSGFR` | the device's 0 V point, before its first iteration | Σ_L, Σ_R at every energy of the 0 V contour | that point's every iteration — and nothing else |
| `tsgf/<label>.v0.4.TSGFL`, `.TSGFR` | the 0.4 V point | $\Sigma$ at $\mu = \pm 0.2\ \mathrm{eV}$, on the 0.4 V contour | that point's every iteration |
| `v0/<label>.TSDE` (0 V) | the device's 0 V point | ρ(0 V) above | the 0.4 V point, as its start |
| `v0/<label>.TS.HSX` (0 V) | the same | H(0 V) above | the transmission's 0 V point |
| `v0.4/<label>.TSDE`, `.TS.HSX` | the 0.4 V point | ρ(0.4 V), H(0.4 V) above | a later voltage's start; the transmission's 0.4 V point |
| `<label>.TBT.nc`, `.TBT.AVTRANS_L-R` | the transmission, per point | T(E) above, and the DOS and eigenchannels asked for | the record |
| `<label>.transport.json`, `.transport.nc` | `summarize task` | $G = 0.5804\, G_0$; $I(V)$ | you |

Read against [`engines/transport.md`](?doc=engines/transport.md) § 1.2's table: widening the window re-runs only the last two
rows' maker; a new voltage starts from the closest `.TSDE`, computes its own
`tsgf/` pair and its own transmission; and nothing above the leads' `.TSHS`
changes unless a value every stage shares does.

### 2.10 The same steps, run by SIESTA — a hydrogen chain *(run 2026-10-22)*

The model above is a picture; this is the program. The smallest junction the
real-engine test runs (`tests/test_transport_on_a_real_junction_e2e.py`): a
chain of 22 hydrogen atoms 1 Å apart — 9 the left electrode block, 4 the
bridge, 9 the right — in a minimal basis, **one s orbital per atom**, so
every matrix is one row per atom. A perfect chain is one open channel, so
the answer is known before it runs: **$T = 1$, $G = G_0$**. It was run here
through the ordinary road, on this machine, at one rank — an optimization
relaxing the middle two atoms, then the transport calculation citing it at
0 V and 0.2 V, self-consistent — and lives in the projects tree at
`claude-transport-by-hand/`: `opt/J` the relaxation, `transport/T` the
transport calculation (17 MB in all), open on the Results tab. Every number
below is read from its files — the engine's matrices with `sisl`, the results
from the data file — as the notebook's last cells do.

```
molbuilder describe --structure claude-transport-by-hand/structure/<the chain>.xyz --engine siesta \
                    --calculation optimization --name J --bundle claude-transport-by-hand/opt/J \
                    --psml-lib pseudopotential
# its template set on Task setup, as a person sets it: basis SZ, mesh cutoff 150 Ry
molbuilder jobset prep task --group 1 --bundle claude-transport-by-hand/opt/J --target this --np 1 --cpus-per-task 1
molbuilder jobset launch task --stage coarse --bundle claude-transport-by-hand/opt/J      # 6 s, geometry converged
molbuilder describe --calculation transport --engine siesta \
                    --slot junction=claude-transport-by-hand/opt/J/01_coarse/run-0 \
                    --bias 0,0.2 --no-low-bias-approximation --bundle claude-transport-by-hand/transport/T
molbuilder jobset prep task --group 1 --bundle claude-transport-by-hand/transport/T --target this --np 1 --cpus-per-task 1
molbuilder jobset launch task --group 1 --bundle claude-transport-by-hand/transport/T         # seed, both leads: one job
molbuilder jobset prep task --group 2 --bundle claude-transport-by-hand/transport/T --target this --np 1 --cpus-per-task 1
molbuilder jobset launch task --stage device --bundle claude-transport-by-hand/transport/T    # the 0 V and 0.2 V points: one walk
molbuilder jobset prep task --group 3 --bundle claude-transport-by-hand/transport/T --target this --np 1 --cpus-per-task 1
molbuilder jobset launch task --stage transmission --bundle claude-transport-by-hand/transport/T
molbuilder jobset summarize task --bundle claude-transport-by-hand/transport/T                # -> T.transport.json, T.transport.nc
```

**Steps 2–3 · each lead → `02_electrode_L/run-0/T_L-electrode.TSHS`** (3 SCF
iterations). A lead cell is the 9-atom block, so H₀₀ and H₀₁ are 9 × 9 — and
the overlap is a real matrix, not the model's 1: SIESTA's orbitals are
atomic, and a hydrogen's reaches past four neighbours. The first rows:

| | to the atom 1 Å away | 2 Å | 3 Å | 4 Å | 5 Å |
|---|---|---|---|---|---|
| H₀₀, on the diagonal −4.999 eV | −5.726 | −2.595 | −0.722 | −0.096 | −0.003 |
| S₀₀, on the diagonal 1 | 0.623 | 0.203 | 0.033 | 0.002 | 0 |

H₀₁ couples the cell's last five atoms to the next cell's first five, the
same numbers down a corner of the matrix (its row of the cell's last atom,
engine index 8 — SIESTA's 9 — is −5.726, −2.595,
−0.722, −0.096, −0.003); S₀₁ likewise. **$E_F = -6.017\ \mathrm{eV}$**, in the lead's
periodic frame. *(In the model: $H_{00} = 0$, $H_{01} = -2$, $S = 1$ — one number each.)*

**Step 1 · the seed → `01_seed/run-0/T.DM`** (5 SCF iterations): a 22 × 22
density matrix, 0.684 on every diagonal element.

**Step 4 · the 0 V point → `04_device/run-0/v0/`.** What it took, its
`.gathered-from`: `T.DM <- 01_seed/run-0`, `T_L-electrode.TSHS <-
02_electrode_L/run-0`, `T_R-electrode.TSHS <- 03_electrode_R/run-0`. Before
its first iteration TranSIESTA built each lead's surface Green's function at
the 123 energies of the 0 V contour, its 123 poles, *"Estimated
file size: 160.523 kB"* a lead — $16\ \mathrm{B} \times 9^2\ \text{orbital pairs} \times (123 + 2)$, the energies and the lead's H and S, plus a small header, [`engines/transport.md`](?doc=engines/transport.md) § 2a.11's
formula — and then cycled: **1 periodic iteration, then 8 NEGF iterations**.
What it left, `T.TS.HSX` and `T.TSDE`, 22 × 22 each; the bridge's rows
(engine indices 9–12, SIESTA's atoms 10–13), columns of engine indices
7–14:

```
H(0 V), eV                                                  the density matrix D(0 V)
 -2.591 -5.717 -4.985 -5.715 -2.591 -0.721 -0.095 -0.003     -0.224  0.334  0.690  0.335 -0.222 -0.258  0.090  0.186
 -0.721 -2.592 -5.715 -4.979 -5.713 -2.591 -0.721 -0.096     -0.257 -0.223  0.335  0.689  0.334 -0.222 -0.257  0.090
 -0.096 -0.721 -2.591 -5.713 -4.979 -5.715 -2.592 -0.721      0.090 -0.257 -0.222  0.334  0.689  0.335 -0.223 -0.257
 -0.003 -0.095 -0.721 -2.591 -5.715 -4.985 -5.717 -2.591      0.186  0.090 -0.258 -0.222  0.335  0.690  0.334 -0.224
```

Electrons on each atom — Mulliken's, $\sum_j D_{ij} S_{ji}$: 1.000 in the electrode
blocks, 0.996 to 0.999 on the bridge; 21.987 in all, the 0.013 short of 22
being the device's `dQ` ([`engines/transport.md`](?doc=engines/transport.md) § 1.1).

**Step 4 · the 0.2 V point → `04_device/run-0/v0.2/`.** Its
`.continued-from`: **`04_device/run-0/v0`** — it started from the 0 V
point's `.TSDE`, so it skipped the periodic start and went straight to the
NEGF cycle: **8 iterations**. Its own Green's functions were computed at its
contour's 292 energies — two sets of 123 poles, one per lead's $\mu = \pm 0.1\ \mathrm{eV}$,
and a line of 46 points through the bias window, −0.229 to +0.229 eV —
*"Estimated file size: 377.055 kB"* a lead. The bias in its Hamiltonian:
$H(0.2\ \mathrm{V}) - H(0\ \mathrm{V})$ on the diagonal is +0.07 to +0.09 eV on the left block,
−0.06 to −0.09 eV on the right, and falls through zero across the bridge
(+0.038, +0.008, −0.009, −0.039 eV) — the potential drop, solved
self-consistently rather than imposed. The walk emptied `tsgf/` as it ended,
as [`engines/transport.md`](?doc=engines/transport.md) § 2a.11 says.

**Step 5 · the transmission → `05_transmission/run-0/v0/T.TBT.nc`**, and
`v0.2/`: what it took, its `.gathered-from`: `T.TS.HSX <- 04_device/run-0/v0` (and `v0.2`'s from
`v0.2`) and the two leads' `.TSHS`. 401 energies from −1.995 to +1.995 eV —
the window that run used, −2…2 eV, 401 points, mid-rule — at one k-point (an
isolated chain has nothing to sample in the electrode plane): **T(E)
between 0.99990 and 0.99991 at every energy at 0 V**, and between 0.99986
and 0.99991 at 0.2 V.

**The record → `T.transport.json`, `T.transport.nc`**: $G = 0.9999\, G_0$ at both
voltages; **$I(0.2\ \mathrm{V}) = 1.549 \times 10^{-5}\ \mathrm{A}$**, which is $G_0 \times 0.2\ \mathrm{V}$ — one perfect
channel — twice the 7.747 × 10⁻⁶ A TBtrans printed, its one spin channel's
([`engines/transport-results.md`](?doc=engines/transport-results.md) § 10).

**Model and program, side by side:**

| step | the model | SIESTA on the hydrogen chain |
|---|---|---|
| a lead's `.TSHS` | $H_{00} = [0]$, $H_{01} = [-2]$, $S = 1$ | 9 × 9 blocks, nearest neighbour −5.73 eV, overlap 0.62; $E_F = -6.017\ \mathrm{eV}$ |
| the self-energy | Lopez Sancho, 17 iterations at $E = 0$ | the same doubling, at each of 123 (0 V) or 292 (0.2 V) contour energies, kept in `tsgf/` |
| the seed's `.DM` | 4 × 4 | 22 × 22, 5 iterations |
| the 0 V point | 8 iterations from the seed | 1 periodic + 8 NEGF iterations from the seed |
| the bias point | 6 from the 0 V density, 8 from the seed | 8, from the 0 V `.TSDE` (`.continued-from: v0`), no periodic start |
| T(E) | two resonances, −0.643 and +2.635 eV | one flat channel, $T = 0.9999$ |
| G, I(V) | 0.58 G₀; 1.82 × 10⁻⁵ A at 0.4 V | 0.9999 G₀; 1.549 × 10⁻⁵ A at 0.2 V |

### 2.11 The notebook

The same steps, with the theory each stands on, are the notebook
**`transport-junction-by-hand.ipynb`**, one of molbuilder's examples, saved
with its outputs — its plots among them — in the projects tree's
`notebooks/examples/` for the JupyterLab tab
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5)
*(the user, 2026-12-07: "theory enriched in the notebook"; its text the
user's revision, 2026-12-11)*. **Part I** reads as one section: the open
system folded onto its device by self-energies; the lead's band and its
surface Green's function in closed form; the charge on the open device and
the spectral identity it meets, the lead's broadening and the device's each
its own ($\eta_{\mathrm{lead}}$, $\eta_{\mathrm{device}}$); Caroli's
transmission, one channel, a perfect chain and a Breit–Wigner resonance; the
Landauer current, its sign, its linear response and the bias window.
**Part II** runs the model in five experiments — the leads, the charge at
0 V, the bias, the transmission, the current — **each checked by an
`assert` against its closed form**, the expectation computed in the cell
from the model's own numbers and the SI's exact constants, so *Run All* is a
check as well as a demonstration; the low-bias approximation ([`engines/transport.md`](?doc=engines/transport.md) § 1.1 step 5,
[`engines/transport.md`](?doc=engines/transport.md) § 2a.10), which has no closed form, measured. Change any number of its setup
cell and run it again: its table *When the benchmarks apply* says under
which conditions each benchmark holds, and a change that breaks each.
**Part III reads a transport calculation you name** *(the user, 2026-11-27:
"Read your own run")*: `B` set to its folder, named by its place in the tree
(`postprocess.structure_dir("<project>", "transport", "<calculation>")`, the
same in Jupyter and marimo), its runs listed by
`postprocess.list_runs` — every point in a folder of its own, one per voltage,
per frame, or per frame and voltage; a stage with one point runs in the run's
folder itself ([`engines/transport.md`](?doc=engines/transport.md) § 2a.10,
[`engines/transport.md`](?doc=engines/transport.md) § 2a.11), never a point's `shared/` ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8); the engine's matrices read
with `sisl` (in `molbuilder-jupyternb`), as the SIESTA column above was read
from the hydrogen chain — a lead's blocks, each device point's Hamiltonian
rows (`ROWS`, `COLUMNS`, set beside `B`: the hydrogen chain's bridge until
changed) and its Mulliken populations, and the bias in the Hamiltonian
between two voltages of one frame; the runs' provenance notes; and the
results from the data file through `postprocess.read_transport_data`
([`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md)
§ 3) — each point's transmission, conductance and current, the I–V and the
bias treatment. Until `B` names one its cells say so and are skipped, so
*Run All* finishes anywhere.
