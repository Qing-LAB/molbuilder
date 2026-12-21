# Raman in molbuilder — what is built, what is open, and what is still to be checked

**Role:** record · **Domain:** engines · **Date:** 2026-12-20
**Companions:** [`engines/vibration.md`](?doc=engines/vibration.md) — § 4.6, how PySCF
computes it; § 5.11, how SIESTA does (part 10, the Raman shown at a laser); § 5.12, Raman
in steps; [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
— § 3, the science of SIESTA's way; § 7, what has been measured; § 8, what the method
assumes; [`web/spectra.md`](?doc=web/spectra.md) § 3.3, the page;
[`plans/plan.md`](?doc=plans/plan.md) — every open item, said there once.

**Why this page exists.** *(The person, 2026-12-18, after a status report: "put this
discussion into a Raman-specific document so we can keep track of it. we need context
and make sure that the notes says that these need further investigation. some of these
statements are reasonable but some may not be right or overstated.")* The Raman work is
spread over two engines, a dozen releases and two long chapters, and it was hard to see
what is finished, what is not, and how far the numbers can be trusted. This page
gathers it in one place, in plain words.

**How to read it.** It describes the chapters and the code as they stand on 2026-12-20;
it sets no rule of its own — the chapters do, and where this page and a chapter disagree,
the disagreement is a finding. **§ 4 lists what the chapters claim about the numbers.
Some claims are facts of the code, some are arguments, some come from papers, some are
estimates. None is settled: each needs further investigation, and some may turn out
wrong or overstated.** Each says what it rests on.

---

## 1. Raman in a few words

**What is measured.** Light scattered by a molecule comes back mostly at the colour it
came in, and a little shifted — by exactly the frequency of one of the molecule's
vibrations. That shifted light is the Raman spectrum: one line per vibration. A
vibration gives a strong line when moving the atoms along it changes how easily the
light can push the molecule's electrons around — its **polarizability**, α. A vibration
that leaves α unchanged is *Raman-silent*, whatever else it does.

**What molbuilder computes.** For each vibration (each *mode*), how much α changes as the
atoms move along it: the change of α per unit of motion, written ∂α/∂Q. The Raman
number of the mode is built from that change, squared. It needs α at the atoms'
resting positions and at positions pushed slightly each way along the mode — the
difference of the two, divided by the push, is the change (a *finite difference*).

**An example — carbon dioxide.** CO₂ (O=C=O) has two stretches. In the *symmetric* one
both oxygens move out together: the molecule swells and shrinks, its electron cloud
with it, so α changes — the stretch is Raman-active — while the molecule's dipole stays
zero, so it is invisible in the infrared. In the *antisymmetric* one, one oxygen moves in
as the other moves out: α barely changes, but the dipole does — infrared-active,
Raman-silent. This is the textbook *mutual exclusion* of a molecule with a centre of
symmetry, and molbuilder's SIESTA Raman reproduces it on CO₂: at 633 nm the
antisymmetric stretch keeps 0.5 % of the symmetric one's strength on the test suite's
CO₂, and 3.7 × 10⁻⁶ on the CO₂ molbuilder ships — what is left is the calculation's
grid, not physics (`science/vibrational-optical-response.md` § 7).

### 1a. Two engines, two ways, two different numbers

| | PySCF (a molecule on its own) | SIESTA (a junction, a crystal, or a molecule in a box) |
|---|---|---|
| α at one geometry | computed analytically — no push — from the molecule's response to a steady field — **no laser colour** (*static*) | from SIESTA's **optical calculation**: the molecule's absorption at every photon energy up to a *cutoff*, turned into α at the laser's colour by a standard relation between absorption and response (*Kramers–Kronig*) — and at zero colour too |
| the change along a mode | each free atom pushed ±0.005 Å along each axis | two extra SIESTA calculations per mode that runs, the atoms pushed + and − along that mode; how far is a setting (§ 2) |
| what it stores | each mode's Raman **activity** (Å⁴/amu) — an **average over every way the molecule could be turned** — and the full change of α | the absorption of every calculation, in `<label>.optical.nc`; the number itself is computed when asked |
| what a person reads | the activity, in the result | each mode's Raman **strength** for light along **one direction**, fixed before the run, at the laser and smoothing the person types — a new laser is a new number in a second, no new calculation |
| which modes | all of them | every mode's calculations planned; the modes on run — those *Raman for* picks, unless the stage's weights file turns a mode on or off, before the run or while it goes (`engines/vibration.md` § 5.12, part 0) |

So the two engines' numbers are **not the same quantity**: one is an average over every
orientation, the other one direction's share, and they come from two different levels of
theory (§ 4, R10).

---

## 2. What is built

| release | what it added, in plain words |
|---|---|
| 2.92.0 | how far SIESTA pushes the atoms is a choice — the force-constant push, or a fraction of each mode's own natural spread; each mode's verdict, *Raman-active* or not, by one rule, and the rule's threshold stated |
| 2.93.0 | that threshold — the share of the strongest mode below which a mode reads inactive — is the person's to set |
| 2.95.0 | PySCF keeps each mode's full change of α, not only its averaged activity |
| 2.100.0 | SIESTA's Raman calculations run in the order the person sets, by giving modes weights in a small file, changeable while the job runs |
| 2.101.0 | a SIESTA vibration set up by its optical cutoff, in eV, through three tiers: coarse 5, medium 10, tight 20 eV |
| 2.109.2 | the push's default: half of each mode's natural spread (its zero-point amplitude) |
| 2.110.0 | **Raman in steps** (§ 3): a later stage recomputes chosen modes at a finer cutoff, and the page reads all stages as one table |
| — | the Raman shown at any laser and smoothing after the run, on the page and in a script, with its Export (`engines/vibration.md` § 5.11, part 10) |
| 2.111.4 | the Raman area audited for leftovers (§ 5): a refinement finished by hand states its own stage; the page names each stage's smoothing where the stages differ |
| 2.115.0 | **refining selected modes, live**: every mode's calls planned, the stage's weights choosing which run and when, read before every call; the calls of modes off *left out*; `jobset status` and a script say what is to come (`engines/vibration.md` § 5.12, part 0) |
| 2.115.1 | the same on the Results tab: each stage's weights in the modes table, typed and written, each mode's state and place under its weight; the first stage's result followed while a refinement runs (`web/spectra.md` § 3.4) |

---

## 3. Raman in steps (2.110.0) — finished, and how its result is read

### 3a. Why it exists — the cost

A SIESTA Raman calculation's cost is set by its optical cutoff: the higher the cutoff, the
more pairs of electron states it sums. On a 312-atom gold–BDT–gold junction
(`science/vibrational-optical-response.md` § 3.1a):

| cutoff | one calculation, 16 ranks | the run's 25 modes (51 calculations) |
|---|---|---|
| 5 eV (coarse) | about 18 min | about 15 h |
| 10 eV (medium) | about 1.2 h | about 2.5 days |
| 20 eV (tight) | about 3.4 h | about 7 days |
| 40.8 eV (3 Ry, what that run used) | **8.1 h, measured** | about 17 days |

Only the 8.1 h was measured; the others are scaled from it by the share of pairs each
cutoff keeps (§ 4, R9). The cutoff changes the Raman numbers only — never the
frequencies, the modes or the infrared — so a run can screen every mode cheaply and
spend the hours on the few that matter, as an optimization goes from coarse to tight.

### 3b. How a person uses it — an example

1. **Stage 1, `freq`, coarse.** The vibration as always — relaxation, force constants,
   modes, infrared — and Raman for every mode at the coarse tier, 5 eV: about 15 h on the
   junction above instead of 17 days.
2. **Read the coarse table.** Say modes 12 and 7 stand out, and mode 3 reads near zero.
3. **Stage 2, `refine`, finer.** On Task setup, add a stage and tick *Refine Raman*, its
   cutoff 20 eV. It **takes stage 1's relaxation and force constants over** — the modes are
   not computed again — and runs only its own Raman calculations. Set its *Raman for* to
   the frequency range that holds modes 7 and 12 — modes 8 to 11 lie between them, in
   frequency order — and in its weights file, `raman-order` in its folder, write `12 2`,
   `7 1` and a 0 beside each of 8 to 11: mode 12 runs first, then mode 7 — 2 modes × 2
   pushes + 1 at rest = 5 calculations, about 17 h — every other mode *left out*
   (`engines/vibration.md` § 5.12, part 0). A weight can change while it runs, and a mode
   turned on later runs at a launch again.
4. **Read the calculation as one table.** Mode 12's strength now comes from `refine` at
   20 eV, its 5 eV value from `freq` kept beside it (on hover); mode 3's still from `freq`.
   Stop the job whenever the modes that matter are done: every finished calculation is
   kept, and a launch again continues.

What a refinement may change: the cutoff, the optical k-points, the smoothing (*Optical
resolution*), the bands, *Raman for* and the push. Not the level of theory (basis,
functional, grid, temperature, the SCF's k-points), nor the light's direction — a
refinement refines the same quantity (`engines/vibration.md` § 5.12, item 3).

### 3c. Finished?

**The implementation is finished and tested**: 11 tests in `tests/test_refine_raman.py`,
and 8 end-to-end in `tests/test_refine_raman_e2e.py`, on a real CO₂ with a refinement
stage — the force constants taken over, the table read across the stages, the page
served the table, the refinement finished by hand, each stage's smoothing named, what
a refinement not launched will run, and each stage's weights set on the Results tab. **What is
not done is its validation**: whether a coarse stage ranks the modes as a fine one would
(§ 4, R8) has not been shown on any run — the junction's cutoff check, a run (§ 7).

### 3d. One dataset, or one per stage?

Each stage's run keeps its own result and its own data file; **no run's file is merged**. The
merge is composed on demand, by one function on the server (`spectra.raman_stages`): each
mode's strength **from the stage with the finest cutoff that computed it** (the later
stage where two share a cutoff), that stage and its cutoff named, every other stage's
value kept beside it. Where each reader meets it:

| reader | what it gets |
|---|---|
| **the Spectra page** (Results tab), opened on stage 1's run or a refinement that took its force constants | **one table, merged.** The chart, the cells, the marks, the run summary and the table's CSV all read the merged column; two extra columns appear — *Raman from* (the stage and its cutoff; the other stages on hover) and *Cut lower* — and a note under the table names each stage. Opened on any other run, the page shows that run alone (`web/spectra.md` § 3.3) |
| **a chart's own *Export*** | the numbers that chart draws — the merged strengths |
| **the table's *CSV*** | the merged rows, with `raman_from_stage`, `raman_from_cutoff_ev`, `raman_from_broaden_ev` (each row's smoothing) and `raman_cut_move` |
| **the calculation's *Export* bar** (netCDF files) | **one stage's run**, not the merged table — the bar's sentence says so and names where the merged table is |
| **a script** | **one call**, `postprocess.raman_stages(folder, laser_nm=…)` — any folder or file of the calculation — the same table the page shows |
| **the table as a file** | `<label>.raman-stages.json` in the calculation's folder: the merged table as it stood when written — by `jobset summarize task --laser-nm <wavelength>`, the Results tab's *Write the table*, or `postprocess.write_raman_stages(folder, laser_nm=…)`, one writer for the three; written again to bring it up to date, nothing rewriting it on its own ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.12, part 0.1, item 7) |

Where the stages were smoothed or pushed differently, no place names one stage's for all:
the summary says *each stage broadened to its own width*, the CSV's column name drops the
width and each row carries its own, and the chart's Export records each stage's by name
(`web/spectra.md` § 3.3, *The step and the width*).

A script, on the example of § 3b:

```python
from molbuilder.postprocess import raman_stages

table = raman_stages("Junction/vibration/AuBDTAu", laser_nm=633)
for stage in table.stages:          # each stage's run, its cutoff and smoothing
    print(stage.stage, stage.run, stage.cutoff_ev, stage.merged)
for mode in table.modes:            # each mode, merged
    print(mode.index_1based, mode.strength_laser_a4_amu,   # the strength, Å⁴/amu
          mode.stage, mode.cutoff_ev,                      # where it is from
          [(o["stage"], o["strength_laser_a4_amu"]) for o in mode.others])
data = table.to_wire()              # the whole table as plain data (dicts and lists)
```

One run alone is `postprocess.raman_view(run_folder, laser_nm=…)`. The folder above is
illustrative: no run molbuilder ships has a refinement stage (§ 6).

---

## 4. Claims to investigate

Each claim as the chapters make it (or as the 2026-12-18 status report put it). Its
**basis**: *the code* — what molbuilder does by construction; *argued* — reasoned in a
chapter, not measured; *paper* — a cited publication, not measured here; *estimated* —
scaled from a measurement; *assumption* — a premise of the method. **Every one needs
further investigation.**

| # | the claim | where | basis | why it may be wrong or overstated |
|---|---|---|---|---|
| R1 | SIESTA's α comes from independent electrons: each electron answers the light alone, with no correction for the field the other electrons' response sets up (*no local field*) | VOR § 3.3 | the code | a fact of SIESTA's optical calculation; what it costs is R2 and R3 |
| R2 | for aromatic molecules this gives α about **twice** the full answer, an error **much the same for every mode** | VOR § 3.3 | paper [Apra2020] | shown for aromatic molecules alone, not for a molecule between gold; "the same for every mode" is not measured here |
| R3 | so **ratios between modes are more trustworthy than absolute values** | VOR § 3.3 | argued, from R2 | holds only if R2's error is the same for every mode — untested, and less likely where modes touch the gold differently |
| R4 | next to a metal the zero-colour value means nothing (no term for the metal's free electrons is added), so **the value at the laser is the one to read** | VOR § 3.1, § 8 | argued | the laser value next to a metal is not shown meaningful either: on a hydrogen chain α at 633 nm went from 0.535 Å³ to −214 Å³ with the k-point grid alone; on the gold–BDT–gold junction α at 633 nm is **negative**, about −6,700 Å³ (VOR § 3.1a) |
| R5 | the number is the whole cell's: the contact gold's response is in it; the far gold's cancels between the two pushes, where it is computed alike | VOR § 3.4 | argued | how much of a mode's strength is the molecule's and how much the gold's is not known on any junction |
| R6 | each mode's value is a **small difference of two large numbers**: the k-points, the smoothing and the number of bands decide whether it stands above the noise | VOR § 3.3 | argued | not measured on any junction: no mode's strength has been shown to stand above the change these settings make |
| R7 | **the cutoff changes only the Raman numbers**, never the frequencies, the modes or the infrared | VOR § 3.1a; vibration § 5.12 | the code | reasonable — the cutoff belongs to the optical calculation, after the SCF — but it is not checked that those calculations' own SCF is unaffected |
| R8 | a **coarse cutoff ranks the modes** as a finer one would — what Raman in steps rests on | vibration § 5.12 | not shown | the cutoff's effect is measured on α at rest only (5 eV: 15.6 % off at 633 nm, 7.3 % at 785 nm), never on a mode's *change* of α, which is what Raman needs |
| R9 | a SIESTA Raman calculation takes about 5 min at 3 eV, 18 min at 5 eV, 1.2 h at 10 eV, 3.4 h at 20 eV on the junction, 16 ranks | VOR § 3.1a; vibration § 5.12 | **estimated** | only the 40.8 eV calculation was timed, 8.1 h; the rest are scaled from its pair count. The 2026-12-18 status report called them measured — overstated |
| R10 | SIESTA's one-direction strength and PySCF's orientation-averaged activity are "related, not the same number" | VOR § 7 | argued | the relation is not written out; whether the two can ever be compared like for like is open |
| R11 | the default push, half a mode's zero-point amplitude, is small enough for the change to be linear and large enough to stand above the noise | 2.109.2; NM § 4b.6 | argued | measured on no mode, and the noise in the forces it must stand above is not estimated |
| R12 | PySCF's Raman is **static**: no laser colour, no pre-resonance | vibration § 4.6 | the code | a fact of the way chosen; whether a colour-dependent α would be worth its cost is not studied |
| R13 | with a solvent model (PCM), PySCF's Raman leaves the solvent's response out; a warning names it | vibration § 4.6 | the code | a fact; its size is not measured |
| R14 | these are **strengths, not measured intensities**: no laser (ν̃_L−ν̃)⁴ factor, no temperature factor | vibration § 5.11, part 10 | the code | a fact; a measured spectrum differs by these factors |
| R15 | light in vacuum: the field at the molecule is the incoming light's; no enhancement or screening by the metal | VOR § 8 | assumption | on a gold junction a measured Raman spectrum is shaped by the gold's enhancement (as in surface-enhanced Raman, SERS), which this number leaves out — it is not what an experiment on a junction measures |
| R17 | a molecule's stage takes a tier above its gap — CO₂'s, 8.4 eV, the medium tier or the tight | vibration § 5.11 (its tiers) | **refuted for CO₂ with the light across its axis** — the Sol run of 2026-12-18 (`molbuilder-proof/spectrum/CO2`, SIESTA 5.4.2, SZ, medium tier, *Light along* (0, 0, 1), the molecule along x) | above the gap is not enough: the window must hold a transition the light's direction drives. CO₂'s 8.4–10 eV pairs are π→π\* (πg→πu\*, Σu⁺: polarized along the axis); light across the axis needs a σ level (πg→σu\*, Πu), above 10 eV. Every call's ε₂ peaked near 3×10⁻¹⁰ and its f-sum was 0, so α and every dα/dQ were about zero — the pushes themselves ran, each call at its own geometry and energy. The tight tier's refinement of the same run (*Refine Raman*, 20 eV) is the next check |
| R16 | the vibrations are harmonic, and the changes are taken where they are linear | VOR § 8 | assumption | soft modes — twists, the molecule rocking against the gold — are where this is weakest |

---

## 5. The 2026-12-18 audit — what it found

Asked by the person ("did you discipline the work on 2.110.0 … any historical
residue/obsolete cleanup checked?"), two readers audited the Raman code for copies,
leftovers and code that serves older files; 2.111.4 fixed what they found
(`archive/audits/2026-12-18-r5-raman-audit-review.md`). In short:

- **Two places read a refinement as the first stage.** The finish run by hand in a
  refinement's folder named the first stage and its Raman picks; and five places on the
  page named the opened run's smoothing for every stage. Both fixed, each with a test.
- **One fact twice**: the spin channels' two tables (`runfiles`, `siesta_grammar`) — the
  "channel pairs in two tables" 2.110.0's review dropped — now one, derived.
- **Leftovers removed**: two keys every deck wrote and nothing read; parameters no caller
  passed; guards for values always sent; a check made twice on the server; four column
  names the script always overwrote; comments naming a "mirror plot" and a plan item
  that no longer exist; a sentence of § 5.11 listing the steps in the wrong order.
- **Nothing serves older files** beyond the declared rule for a key a later release added.

---

## 6. Open implementation work

These change what molbuilder computes or how; each is an item of
[`plans/plan.md`](?doc=plans/plan.md), said there.

- **I1-012, the full polarizability table** — Raman along any light direction chosen after
  the run, at six optical calculations a geometry instead of one. *The person's choice.*
- **I1-037, skipping the modes symmetry forbids** — no point group is found today; the
  design says it saves nothing on a junction. *The person's choice: keep as later science,
  or drop.*
- **I1-029, the measured intensity's factors** — the (ν̃_L−ν̃)⁴ and temperature factors on
  request, on both engines (R14).
- **I2-145, PySCF's pushed geometries started from the resting one's electrons** — faster;
  no answer changes.
- **A shipped example with a refinement stage** — none yet reads a calculation with a
  *Refine Raman* stage (§ 3d).
- **Raman's claims to investigate** — § 4, R1–R17.

## 7. Not tracked here — runs that would check what is built

Runs on finished work — comparing the two engines on one molecule, comparing against other
codes, measuring how the pushes converge, the junction's cutoff check — test what is
built; they are not part of the Raman implementation. They are the plan's, under *Only
the person's Sol runs can show* and *New science, and the runs that would validate it*;
several of § 4's claims (R2, R3, R6, R8, R11) would be settled by them.

---

## 8. Words used here

| word | meaning |
|---|---|
| **mode** | one vibration of the molecule: the pattern in which its atoms move together, at one frequency |
| **polarizability**, α | how easily light's electric field distorts the electron cloud; a 3 × 3 table (a *tensor*) because a push along one axis can move charge along another |
| **activity** (PySCF) | the Raman number averaged over every orientation of the molecule, Å⁴/amu |
| **strength** (SIESTA) | the Raman number for light along one fixed direction, at one laser, Å⁴/amu |
| **intensity** | what a spectrometer counts: the strength times the laser and temperature factors molbuilder does not apply (R14) |
| **optical calculation** | SIESTA's computation of how the structure absorbs light at each photon energy |
| **cutoff** | the highest photon energy the optical calculation sums up to; higher is more complete and slower |
| **smoothing** (*Optical resolution*, *broadening*) | the width each absorption line is spread over, in eV; never narrower than the run's own |
| **stage** | one step of a calculation's list of steps, each with its own settings; *Refine Raman* is a later stage that recomputes chosen modes' Raman |
| **merged** | read across the stages: each mode's number from the stage with the finest cutoff that computed it |
| **push** (*Raman step*) | how far the atoms are moved along a mode, each way, to see how α changes |
