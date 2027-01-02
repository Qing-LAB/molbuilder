# Vibration on SIESTA — the Raman: the step, the strength at a laser, and Raman in steps

**Role:** contract
**Domain:** engines
**Sub-document of:** [`engines/vibration.md`](?doc=engines/vibration.md) — its master, the
vibration calculation on both engines (a PySCF vibration's Raman is its
§ 4.6).
**Companions:** [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) (the run whose optical calls this Raman is computed
from); [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
(the method: the optical calls, the step's two rules, the strength at a
laser, the verdict, the cutoff's cost, and the Raman claims and where
each stands, its § 8a); [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)
§ 1.2 (*The kind's pick*, the framework the weights extend);
[`web/spectra.md`](?doc=web/spectra.md) § 3.3, § 3.4 (the Raman and the
weights on the Results tab); [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
(reading the Raman in Python); [`model/datafiles.md`](?doc=model/datafiles.md)
§ 9.3, § 9.4 (the optical calls' file and the view's file).
**Open items:** [`plans/plan.md`](?doc=plans/plan.md).

This document owns a SIESTA vibration's Raman: how far each optical call
pushes along its mode, and by which of two rules (§ 1); the Raman strength
at a laser the person names, computed when asked from the spectra the run
stored, its verdict and its export (§ 2); and Raman in steps, § 3 to § 5 —
a weight per mode choosing which optical calls run and in what order while
the run goes (§ 3), a later *Refine Raman* stage that takes the first
stage's force constants over and computes the Raman at its own optical
settings, and the Raman across the stages (§ 4), and how each piece is
built (§ 5). Its tests are § 6. The run's calls themselves are
[`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)'s; the method's science is
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)'s.

**Who reads what.** A person running a SIESTA vibration reads § 1 (the
Raman step setting), § 2 (the Raman at a laser), § 3.1 and § 4 (Raman in
steps). A developer reads § 3.2, § 5 and § 6. The Python, worked, is
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) § 3.

**Section numbers.** A bare § number is this document's own; another
document's section is named with it. A word the master's glossary defines
([`engines/vibration.md`](?doc=engines/vibration.md) § 12) keeps its meaning here.

---

## 1. The Raman step — how far each optical call pushes along its mode

**What it is.** A SIESTA mode's Raman strength is a central difference: the
polarizability $\alpha$ at the two geometries $R_0 \pm \delta Q\,L$ along
the mode ($L$ the mode's vector, [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3), $[\alpha(+\delta Q) -
\alpha(-\delta Q)]/2\delta Q$ (§ 2). The **push** $\delta Q$, in
amu½·Å, is chosen before the run, by one of two rules — why there are two
is *Why two rules*, below.

| rule (`raman_step`) | on the form | $\delta Q$ for each mode |
|---|---|---|
| `force_constant_step` | *The force-constant displacement* | $\delta Q = \delta/\max_A\lvert L_A\rvert$: the mode's most-moving atom pushed by $\delta$, the force-constant run's own step (`fc_displacement`, 0.04 Bohr = 0.02117 Å by default), read from the `.FC` file's header |
| `zero_point_fraction`, the default | *A fraction of each mode's zero-point amplitude* | $\delta Q = f\,Q_{\mathrm{zp}}$, with $Q_{\mathrm{zp}} = \sqrt{\hbar/2\omega}$ at the mode's own frequency and $f$ the item `raman_step_zero_point_fraction` (*Zero-point fraction*): ½ by default, above 0, warned outside 0.1–1 on every surface. **An imaginary mode** has no zero-point amplitude: it takes the force-constant displacement, and the words name it |

**Why two rules.** The central difference carries two errors that pull
opposite ways:

- its own curve error grows as $\delta Q^2$;
- a symmetry-forbidden mode's numerical **leftover** — the small strength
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
2. **Written** by prep into the `fc` deck's `vibration` block ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 4), as
   `raman.step_rule` and `raman.zero_point_fraction` (`null` under the
   force-constant rule).
3. **Applied** by the `fc` call's record step, which plans each optical call
   at $R_0 \pm \delta Q\,L$ (`vibration.raman_step_q`), reading the block
   as the same prep wrote it beside the step's bundle ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.3).
4. **Stated** wherever a reader looks, in one wording
   (`vibration.raman_step_words`): prep's count line (below), the result's
   `optical.step` ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.2), the optical data file's `/settings` ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8), the
   Raman view's `step` and `step_words` and its file (§ 2), and the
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
the carried runs ([`engines/vibration.md`](?doc=engines/vibration.md) § 0): methanol's modes, as if pushed by the carried CO₂'s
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
>>> r = raman_view("CO2/01_freq/run-0", excitation_nm=633)   # the carried CO₂'s own step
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
  later stage, which takes the relaxation over from the first ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.9), says
  so in the one composer's words (`runrecord.took_over_said`): *would take
  over relax from `freq` (with --cold, up to 100 geometry steps)*.
- **fc**: $1 + 6 \times$ (free atoms) SCFs.
- **optical**: $1 + 2 \times$ (modes) calls planned, each pushed by the
  Raman step in its one wording — every mode the run will report, 3 × (free
  atoms) less the whole-body motions the held atoms leave, by the rank rule
  prep's check states ([`science/normal-modes.md`](?doc=science/normal-modes.md)
  § 3.1): 4 here — and which are on: under *Raman for* `all` every mode,
  under `range` the modes within it, the rest off, unless the stage's
  `raman-order` says otherwise (§ 3); the calls of a mode off end
  *left out*.
- **each `.EPSIMG`'s size**, from its photon energies
  (`Optical.Energy.Maximum` over a step of `Optical.Broaden / 10`): one spin
  channel's, and what a second adds.

The time limit stays the person's: prep does not judge it.

**A description an older molbuilder wrote** is read by key
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b): its
optical cutoff and broadening written in Ry, each item saying so, are read
in eV; a SIESTA Raman selector (`es_mode_selection`) is read as the modes it
chose — `skip` none, `all` every mode, a window its range — and refused by
name, at acting, only where it holds an explicit list of modes; a vibration
described as two stages, `relax` then `freq`, is refused with its way on
Task setup: its overrides set on the one stage that relaxes now.

## 2. Raman, presented — at the laser and the broadening a person asks

**What it is.** After a SIESTA vibration whose optical phase ran, each
computed mode's Raman strength at a laser the person names, computed when
asked from the ε₂ the run stored (`<label>.optical.nc`): no new calculation,
and a new laser is a new number in a second. It is a **view** ([`engines/vibration.md`](?doc=engines/vibration.md) § 12): nothing
it computes is written into the calculation — the result keeps a SIESTA
mode's `raman_activity_a4_amu` null ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8) — and it is served beside the
result, or written into a file of its own only by an export (below).

- **There is no default laser**: the strength depends on it, so a number at
  a laser nobody chose would be one molbuilder invented.
- **The broadening** — the width each line of the spectrum is smoothed to —
  **starts at the run's own** (`Optical.Broaden`) and is never narrower
  (step 2 below).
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
excitation_nm, broaden_ev, relative_threshold, cut_ev=None, states,
run_state)`,
built as
`infrared_view` is ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ②), over the data file read through its one
reader (`spectra.optical_data.read_optical_data`); `cut_ev` the energy the
run's spectra are cut at, `None` the whole spectrum (§ 5, *the lower
cuts*); `states` each call's state, by mode and side, as its run's
calls say it (`siesta.vibration_phases.side_states(rows)`, the rows of the
run's one reading; `{}` for a run of one) — every door hands its run's;
`run_state` the run's
state as its door answers it (`None`, none handed), by which a refusal says
*yet* (`spectra.results.phases_of`,
[`engines/vibration.md`](?doc=engines/vibration.md) § 4.9). `raman_view_of(path,
*, excitation_nm, broaden_ev,
relative_threshold, cut_ev=None, states, run_state)` reads the result at `path`
and the data file it cites beside it, and names both by their sha256: the
one function the load, the export and `postprocess` ask. **The physics, each
formula, is
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.2a**; here, the numerical choices and the refusals. The laser and the
width are each a positive number (`read_ask`). Refused, saying so: a
result whose Raman is no optical route, there being no spectrum to take a
laser to, with what it offers instead (`require_optical_route`) — *Compute
Raman* off, a PySCF result's stored activities, its calls not cited, no mode
on, a *Raman for* that kept none — or, its Raman phase underway or still to
come, *the run has not computed its Raman yet*, and otherwise case 4's
words, *the run recorded no Raman -- its log says why*
([`web/spectra.md`](?doc=web/spectra.md) § 2); a laser whose photon energy
lies outside the stored spectrum (naming its ends); a data file no optical
call has left a spectrum in, its photon energies none — *no optical call
has finished yet* while its Raman phase is underway or still to come, and
otherwise its optical call at the equilibrium in its state, as the cuts say
it (§ 5, *the lower cuts*: *its optical call at the equilibrium is
failed*); a cut above the run's own cutoff, nothing lying there to cut (the
refusal's `key` `cut_ev`). *Yet* is said by the one door of
[`engines/vibration.md`](?doc=engines/vibration.md) § 4.9, from the result
and `run_state`. Per frame:

1. **The spectrum**, the spin channels summed, on the run's photon-energy
   grid. The sum is the whole spectrum: SIESTA weighs each transition by
   $2/n_{\mathrm{spin}}$ (SIESTA 5.4.2 `Src/optical.F`), so an unpolarized
   run's one channel counts both electrons of each orbital and each channel
   of a polarized run counts its own one.
2. **Broadened to the width asked**, by a Gaussian of
   $\sqrt{\sigma^2-\sigma_{\mathrm{run}}^2}$, since two Gaussians make one.
   $\sigma$ is SIESTA's own convention for `Optical.Broaden`: the $s$ of
   $e^{-(E/s)^2}$, whose full width at half height is
   $2\sqrt{\ln 2}\,s \approx 1.665\,s$ (SIESTA 5.4.2 `Src/optical.F`:
   each transition is spread as
   $e^{-((\Delta\varepsilon-\omega)/s)^2}/(\sqrt\pi\,s)$, $s$ =
   `Optical.Broaden`). $\sigma_{\mathrm{run}}$ is the
   optical deck's, read from the optical keywords the data file's
   `/settings` keeps (a deck stating none is refused). The run's own width
   is the narrowest there is: a smaller one is refused, saying the run's.
   This is exact for a transition a few widths above zero (checked on H₂,
   [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)
   § 11) and not for one near zero, a metal's near-Fermi pairs — why,
   [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
   § 3.2a, step 2.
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
ended* (no result yet, its run still going — a view reads a result in its
run alone, so never for want of a run,
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1),
*failed*, *not run*, *not done* or *left out* — the state of that side's
call as the run's calls, read through `continuation.read_run`, answer it now
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 4.4,
§ 4.5: the calls the ended walk never began *not run*), as the modes table's
weight column reads its calls too; a mode's word follows one order,
`vibration_phases.MODE_STATE_ORDER` (§ 3.2, note 3).

**A held spin count.** SIESTA's optical calculation decides which orbitals
are filled against one Fermi level for both spin channels (`Src/optical.F`,
the `efermi` it is given). A held count — *Unpaired electrons (2S)* a number
under *unrestricted*, `Spin.Fix` written
([`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md)
§ 2a) — has SIESTA find a Fermi level for each channel and leave that one
unset (`Src/diagg.F`: the fixed-spin branch sets the two, `efs`, and not
`ef`). The level the optical calculation then reads is one the SCF did not
find for both channels: SIESTA's starting value, 0 eV
(`Src/m_energies.F90`), or — where the call writes its H and S, *Write H+S
matrices* ticked, off for a vibration unless the person ticks it
(`[item.write_hs]`'s `recommended`) — the up channel's own
(`Src/final_H_f_stress.F`: under `Spin.Fix` it sets `Ef = Efs(1)`); the
run's `<label>.EIG` heads its eigenvalues with it. Every orbital below that
level is counted filled and every one above it empty — smeared over the
electronic temperature, a few hundredths of an eV at 300 K — in both
channels, whatever the SCF filled, so a channel is right only where that
level falls in its gap — the up channel always, where the level is its own.
On the held O₂ triplet as a vibration starts, *Write H+S matrices* off (the
test suite's run), the down channel's empty π\*, within a fifth of an eV of
0, is counted filled, wholly or in part; ticked, the up channel's level
(−0.3 to −1.2 eV, the output's `Fermi_up`) falls in the down channel's gap
too, so both are right — where SIESTA's search for the up level happened to
stop (`Src/fermid.F`, `fermispin`), not by a rule. The force-constant call
is not touched: the frequencies, the modes and the infrared stand. A
floating count (`free`) fills both channels against the one level the
optical calculation reads; where it lands on the count meant, the whole
result stands. Prep says so before the run
([`engines/vibration.md`](?doc=engines/vibration.md) § 5.8); the person
decides *(the person, 2026-12-26)*.

**Each mode's verdict.** The strengths at the laser of the modes computed
whose two sides are done are one channel, judged by the rule PySCF's stored
activities are judged by, which [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6 owns: a mode is Raman-active when its
strength is above the **cut**, a share of the strongest real mode's strength
— a ten-thousandth, unless the person asks another (`relative_threshold`, read
by `activity.read_share`). The rule is asked of its one function,
`activity.channel_cut`, once, and the view states what it did:

- each mode's `raman_active` — true or false; `null` for a mode with a side
  not done (it has no strength to judge), and for every mode when no real
  mode's strength is computed;
- each mode's `relative` — its strength over the strongest;
- **`cut`** — `relative_threshold`, the share asked; `strongest_a4_amu`, the strongest
  real mode's strength; `cut_a4_amu`, that share of it (the band floor where
  the channel holds no band, `null` with no real strength);
  `widest_gap_decades` and the two strengths it lies between,
  `above_gap_a4_amu` and `below_gap_a4_amu` (`null` with fewer than two
  strengths above zero, no band, or no real strength); `words`, the
  sentence the page shows as written;
- **`band`** — `holds_a_band`, and `found`, the rule's word for what the
  strengths hold ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6); `null` while no strength is computed. The chart's
  Raman lane draws by it.

**A channel holds no band** when its strongest real strength is at or below
the **band floor**, $10^{-3}$ Å⁴/amu for Raman ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6): there is nothing to
take a share of, and every mode with a strength is inactive. That number was
set for PySCF's Raman activity, $45a'^2+7\gamma'^2$, which runs 45 to 79
times the strength $R$ averaged over the molecule's orientations (45 where
the anisotropy's change is zero, 45·7/4 ≈ 79 where the mean's is; both
formulas:
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.2). It is used for $R$ unchanged, since it decides only whether the
channel holds anything at all.

**The static strength takes no verdict**: beside a metal it is not defined
([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.1). The verdict is the view's, served beside the result
and never written into it: a SIESTA mode's stored class stays `partial`
([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6), as with its infrared view ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ②).

**The step it was computed with.** The view states the result's Raman step
— `step`, its rule and $f$ under the zero-point fraction; `step_words`, in
its one wording (§ 1), naming the imaginary modes a zero-point rule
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
run's own — *read CO2/01_freq/run-0, the stage's newest run* ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6) — `()` for a run's own folder or a result file, and never on the
wire: the page always names a run's own file.

Every number states its width, and each strength at the laser its laser:
near a resonance, and for a metal's near-Fermi transitions, the width
changes $\alpha$ — the static one too, since the static integral reads the
smoothed spectrum ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 4.10).

**The Methods paragraph.** The result's own, written by the run, says the
route — its optical calls, the strengths computed when asked at a laser — or
that none were requested (`methods.siesta_raman_sentence`); or, a result
written before its planning has run — a *Refine Raman* run as its launch
writes it — that Raman was asked and its optical calls are not planned
yet, never that none ran
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8, *The Raman phase*). A view shown
adds its sentence at load (`methods.raman_view_sentence`): the route, the
light's direction, the step, the laser, the width, and *independent states,
no local field*
([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.3); its citation joins the result's `bibliography_keys`. Both sentences
name the step in its one wording (§ 1), and the view's ends with each
mode's verdict taken against the strongest real mode's strength, in the
cut's words — the Raman across the stages' where the page serves it, the
cut the marks shown follow (§ 4, item 5) — or, with no real strength to
judge by, that no verdict is taken.

**On the carried CO₂** ([`engines/vibration.md`](?doc=engines/vibration.md) § 0) at 633 nm, along z. The held carbon is the
molecule's centre of inversion, so only a mode symmetric under it can be
Raman-active: mode 4, the symmetric stretch ([`engines/vibration.md`](?doc=engines/vibration.md) § 1.5). Mode 3, the
antisymmetric stretch, and the two bends, modes 1 and 2, are forbidden:
what they read is leftover. The antisymmetric stretch keeps 3.7·10⁻⁶ of the
symmetric one's strength: the 500 Ry mesh mixes the two stretches a little
— measured as the square of the stretches' mixing, $\eta^2$, the same under
both Raman steps:
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.2b. The view on this run, worked in Python — each mode's strength at
the laser and static, its verdict, the cut's words, the band, the files it
was computed from, and the same run at a millionth of the strongest — is
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
§ 3, *SIESTA's Raman, at a laser*.

**Where it is asked** — one derivation, four ways:

| from | asks | answers |
|---|---|---|
| the load, `POST /api/spectra/load` | `raman: {excitation_nm, broaden_ev?}` beside `infrared`, read by `spectra.raman.read_ask`; `relative_threshold` beside them, read by `activity.read_share` ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6) | `results.raman`, the view, its verdicts at the share asked. A view the result cannot give — no optical route, no optical call finished yet, a deck stating no width, a width below the run's, a laser outside the stored spectrum, a data file with no cell — is served as `results.raman_said`, the refusal in its words, and the rest of the result loads as usual |
| the export (below) | the laser, the width and the share, by the names of the export's asks | the view composed now, as `<label>.raman.nc` |
| a script, `molbuilder.postprocess` | `raman_view(path, *, excitation_nm, broaden_ev=None, relative_threshold=None, cut_ev=None)`, `path` a folder of the calculation — its run's, or another read as the run it names, as `vibration(path)` reads it ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6) — or `<label>.spectra.json` or `<label>.spectra.nc`; `read_optical_data(path)`; `read_raman_data(path)` | the same view, a `RamanView` (its fields above), which run was read said first in its `said` and in what that run then refuses; the optical calls' data file as data, with its atom index map; an exported view as data. Beside it, the same module asks the other views the page shows, read alike: `infrared_view(path, *, direction=None, partition=None, relative_threshold=None)` ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ②) and `activity_classes(modes, *, relative_threshold=None)`, the stored classes at another share ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6) |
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
  2026-12-01: "The run the path names")*, by the one rule every vibration
  door reads a folder by
  ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1,
  `vibration_frames.result_file_of`); a file named, the export asks it of
  the folder the file lies in
  ([`model/datafiles.md`](?doc=model/datafiles.md) § 5a, `asked_at`). The
  Results tab exports the run it shows; a script, the run its path names —
  a displacement sweep's stage's folder too, its newest run; the command,
  whose `--bundle` is the calculation's folder, its first stage's newest
  run. **Which run it read is said** *(the user, 2026-12-02: "it has to be
  explicit")*, first among what the export says, wherever the path named is
  not the run's own folder or its result — a script's `said`, the command's
  first `note:` line, the page's line — in the rule's words (§ 1 there).
  **A calculation with *Refine Raman* stages** exports one stage's run as
  any run, no file of the Raman across them, and says where that table is —
  *this exports one stage's run; the calculation's Raman across its stages
  -- freq's, refined by refine -- is postprocess.raman_stages over the
  calculation, or CO2.raman-stages.json where it is written* (§ 4, item 5,
  and § 3.1, item 7). A run read that holds no result is refused, naming it
  and its state in the rule's words — never another run's result exported
  in its place. On the carried CO₂, whose stage ran
  once, its run and its stage's folder name the same run: each export's
  Raman view cites that run's result by its sha256, and the stage's says
  which run it read:

```python
>>> import hashlib, tempfile
>>> from pathlib import Path
>>> from molbuilder.postprocess import export, read_raman_data
>>> out = Path(tempfile.mkdtemp())                         # a folder outside the calculation
>>> by_run = export("CO2/01_freq/run-0", out / "run", excitation_nm=633)  # a path inside a run: that run
>>> by_stage = export("CO2/01_freq", out / "stage", excitation_nm=633)    # the stage's folder: its newest run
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
    verdicts by today's rule, [`engines/vibration.md`](?doc=engines/vibration.md) § 6.1) is the reader's of the copy, as of the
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
the view keys its modes, `index_1based`. A view file written below its
version floor, version 5 — the first to state its verdict, its modes'
verdicts and its Raman step — is refused by its reader with the way on:
export the view again; one since is read key by key, its version said — a
version 5 view, which states no share, cut at the default, the only share
there was; a file of another schema is named so
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b).

## 3. Raman in steps — a later stage refines picked modes, and the order the points run in

**Why.** A SIESTA Raman point costs its optical calculation, and that cost is
the number of pairs of states it sums, set by the *Optical spectrum cutoff*
([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.1a). On a 312-atom gold–BDT–gold junction a point at 3 Ry took 8.1 h on
16 ranks — 25 modes, 51 points, about 17 days — where 5 eV would take about
18 min a point and 20 eV about 3.4 h (estimated from the measured 8.1 h, § 3.1b there). **The cutoff touches only the
polarizability and the Raman strengths**, never the frequencies, the modes or
the infrared (§ 3.1a there). So a run can screen every mode cheaply and spend
the hours on the few that matter, as an optimization goes coarse to tight.

> **The reading side — the gap, the lower cuts, the Raman across the stages,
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

**Refining selected modes, live — the design.**

> This section is the single source of truth for refining selected modes; the
> items below point to it. The table's three writers and the summary's
> options are judged per calculation, the laser asked for in words *(the
> person, 2026-12-20: "Ask in words")*. Every mode's calls are planned at the
> force constants, the weights choosing which run, and a call's folder holds
> only what is its own, the programs the run's one copy *(the person,
> 2026-12-19: "consolidate, and check again for logic, practical and
> framework level design")*.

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

### 3.1 For the person — what you do, and what you see

1. **Describe the first stage and its refinements together** on Task setup —
   each refinement a stage with *Refine Raman* on and its own optical cutoff —
   and prepare them together. Launch the first stage; launch a refinement when
   you choose: alone, or behind the first stage in one *sequence of groups*
   ([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0). A
   refinement takes the first stage's force constants over, and its
   relaxation, so its modes are the calculation's: mode 3 is one mode in
   every stage's table (§ 4, items 2, 3).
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
   start over with `--cold` ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6). After you raise a weight on a
   finished run, `jobset status` and the Results tab name *launch it again* as
   the next step. No queue allocation is held waiting. **It ends, too, before
   a call its job's time left cannot hold** at the pace of the optical calls
   it computed: the calls not run say so, the run is *failed*, and a launch
   again goes on from the calls done
   ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 4.8).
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
   - the run's messages — each call's status line and every event the run
     sends ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.8) —
     say the next call, its mode's weight and how many modes on are left,
     read from the file each time one is said
     *(the person, 2026-12-30: "yes, make the message read the file each
     time")*: a weight changed while the run goes shows in the next message,
     and the pick reads the same file when it names the next call;
   - `jobset status <stage>` lists every mode;
   - the Results tab's Run panel keeps its one line — the next mode, its
     weight, and how many on are left — read from the file as it is now;
   - the Results tab's modes table: a weight column for each stage whose
     modes are the shown result's — its own stage, and where it is a stage
     the Raman across the stages reads, every stage it merges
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
   file there. The table's CSV and its filter carry each weight, state and
   place ([`web/spectra.md`](?doc=web/spectra.md) § 3.4).
7. **The Raman across the stages, as a file** — `<label>.raman-stages.json`
   in the calculation's folder: the table the Results tab composes across a
   calculation's stages (its *merged* column, § 4, item 5) as it stands when
   written, the runs staying the data. Three ways write it, all through one writer, so
   the same table gives the same file *(the person, 2026-12-20: "add the
   button on the Results tab too, and the api for user script")*. A
   calculation with no *Refine Raman* stage has no table: the command line
   and a script refuse it in one sentence (`why_no_refinement`'s); the
   Results tab shows the button only beside the merged table, its route
   refusing a result the table does not merge:
   - **the command line**: `jobset summarize task --excitation-nm <wavelength>`
     writes it at that laser, each stage at its run's own width, and prints
     it, as it writes and prints `<label>.fc-sweep.json`. Without
     `--excitation-nm` it writes no table and prints the line that asks for one —
     a calculation with refinements and no displacement sweep then writing
     nothing, which is no refusal. A calculation with a displacement sweep
     and refinements gets both files, each composed before either is
     written, so a refusal of either leaves both as the last summarize wrote
     them. Each option is refused where the calculation has nothing it
     applies to: `--excitation-nm` with no refinement, `--tolerance-cm1` with no
     displacement sweep. `status`'s next step prints a line you can run —
     `jobset summarize task` and the calculation — and asks for the laser in
     words: *then the same with `--excitation-nm` and your laser's wavelength in
     nm, for the Raman across the stages* *(the person, 2026-12-20: "Ask in
     words": a value only the person knows, asked for in words as
     [`execution/job-system.md`](?doc=execution/job-system.md) § 5.3 asks a
     machine's name)*;
   - **the Results tab**: *Write the table*, beside the merged table wherever
     it is shown, writes it as shown, at the bar's laser, width and share,
     with no confirm — what the button does and says,
     [`web/spectra.md`](?doc=web/spectra.md) § 3.3, *Write the table*;
   - **a script**: `postprocess.write_raman_stages(calculation, excitation_nm=…)`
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
   molbuilder. It is written whole, with no lock (§ 3.2, *the table as a
   file*). One file a calculation: a write at another laser replaces it; the
   file states its laser.

**Every mode's two calls are planned** at the force constants, whatever *Raman for* picks — a run's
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

### 3.2 For developers — the design, level by level

**The framework — a run of points**: *The kind's pick*,
[`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2 — the
one home of its rules, which this section does not restate.

**The framework — what `summarize task` adds up**: the kind table's `sum`
part (`jobset.summarize.TaskSum`), extended, never a second one beside it,
its options declared each with the rule that says when it applies
(`summarize.SumOption`,
[`execution/architecture.md`](?doc=execution/architecture.md) § 3.3; the
verb, its flags, its refusals and the next step's line,
[`execution/job-system.md`](?doc=execution/job-system.md) § 5.3). The
vibration's own options are `--excitation-nm` and `--tolerance-cm1` (the row
*the summary*, below); a transport calculation's summary reads none.

**The kind — a SIESTA vibration** — each piece on the door that owns it:

| piece | owner, extended | what it does |
|---|---|---|
| the weights | `spectra.selection.read_order` (a mode ≥ 1, a weight a finite number ≥ 0); `siesta.vibration_phases.stage_weights` (the file, read each time) | the line grammar of § 4, item 4 — a line read wrong skipped and said, never a stop |
| a mode's weight | `spectra.selection.mode_weight`, one rule beside `select_modes` | § 3.1, item 2 — what the pick, the queue and the page ask |
| planning | the `fc` call's record step, `spectra/siesta_vibration._plan_optical`, the layout `siesta.vibration_phases.optical_calls`; a planner carried plans again (the plan script) | the equilibrium and both calls of every mode; the result and the optical data file written by the run's result writer, no frame computed yet, the Raman phase by its rule ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8); each call's folder what is its own (`runfiles.beside_the_deck(…, planned=True)`; [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2, *What a planned point's folder holds*) |
| the pick | `spectra.selection.optical_queue`; `siesta.vibration_phases.queue_of`; `spectra.siesta_vibration.pick_call` | the next call by § 3.1, item 3, stamped `picked` (note 1) |
| left out | the kind's reason, in `siesta.vibration_phases`, carried by `pick_ended` to the shared close | *its mode is off*. A call's state, never *not ended* ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2, rule 9), read through `continuation.read_run` wherever a side is said (§ 2; [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8) |
| the queue — what is coming | one composer in `siesta.vibration_phases`, the kind table's `queue` part; `continuation.stage_rows` | each call's turn, its mode's weight and where it comes from, composed as [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2, rule 4 says (note 2) |
| the count | `vibration_phases.count_words(rows, facts)` | [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 7, its words — its turns composed as [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2, rule 4 says |
| a mode's state and place | `siesta.vibration_phases.mode_queue(calls)` | each mode's weight, state and place, from its two calls' rows (note 3) |
| the weights served | `spectra.raman_stages.weights_of` | each stage's `raman-order`, newest run, and each mode's weight, state and place — the load door's `results.raman_weights` (note 4) |
| the weights written | `siesta.vibration_phases.write_stage_weights(stage_dir, weights)`; `POST /api/spectra/weights` | the stage's `raman-order` written whole, checked before anything is written (note 5) |
| the page | `web/static/lib/spectra/core.js` (the modes table) | a weight column per stage shown, each mode's state and place, edited and written (note 6) |
| a launch again | the kind table's `queue` part, as the next walk will see the run ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2, rule 10) — asked by `submit._points_walk` (the dry pick, its refusal `submit._none_left` in the kind's words) and, through the rows' turns, `runstatus._steps` | [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6, words the refusal and the run's end alone; the next step's row is [`execution/job-system.md`](?doc=execution/job-system.md)'s, *The next step* |
| the record of what ran | `facts.selection`: *Raman for* as asked, and the modes planned — every mode | *selection* keeps this one sense; the live file is *the weights* |
| prep's count | `vibration_phases.run_size_words` | 1 + 2N calls planned, N every mode the run reports; *Raman for*'s modes on unless a line says otherwise |
| a run whose optical calls all ended left out | the run's result writer, by its Raman rule ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8): `raman_route` none, `phase_raman` complete — the result holding the Raman whole, with none in it — what `raman.none_computed` and the view's refusal read, never a Raman not held yet (`empty`, [`engines/vibration.md`](?doc=engines/vibration.md) § 4.9); `raman._way_on_without_a_spectrum`, `methods.siesta_raman_sentence` | *no mode was on, so no optical calculation ran — raise a weight in the stage's `raman-order` and launch it again*. A run with some modes computed keeps the route `optical`. A run planned before 2.115.0 that planned no call says its range kept no mode |
| the modes computed — the words | `vibration.modes_the_step_could_not_take`, `raman.step_words_of` (the load's `raman_step_words`, the view's `step_words`, the merged table's `alike`), the run's result writer's sentence in the Methods paragraph, `methods.RAMAN_ROUTE_WORDS["optical"]` | every word about the modes pushed names the modes **computed**, never those planned: a mode left out — an imaginary one at 0 among them — is never said pushed or stepped; and the modes computed are counted from each side's state as § 2 reads it (`results.modes_computed`) — a mode none of whose sides is *left out*, *failed* or *not run*: computed, or computing while its run goes; the route's words and the Methods paragraph's sentence alike, *along each mode computed*, and that sentence names the modes left out; the sentence a result's file keeps names a mode only once both its sides have run (`modes_computed`'s `kept`), so a run stopped at its time limit never says a mode pushed that it did not reach |
| the summary | `spectra.vibration_sum.SUM`, the vibration's one `TaskSum` | the displacement sweep and the Raman across the stages, composed and written (note 7) |
| the table as a file | `spectra.raman_stages.write_raman_stages(calc, table)` | `<label>.raman-stages.json`, written whole with no lock, read by `postprocess.parse` (note 8) |
| the page's *Write the table* | `POST /api/spectra/raman-stages`; `raman_stages_of` | the table at the bar's laser, width and share, written as the file (note 9) |

**Notes to the table** — each row's owner and what it does, whole:

1. **the pick.** *Owner:* `spectra.selection.optical_queue` (the order); `siesta.vibration_phases.queue_of` (the composer), which travels; `spectra.siesta_vibration.pick_call`, the bundle's `pick` verb, run by the pick script's step (the kind table's `steps`, the moment `pick`); what is to come `runpoints.rows_and_queue`, its stamps `runpoints.pick`, its file `runpoints.write_next_point`. *What it does:* among the calls not ended in this run and not picked in it, the next by § 3.1, item 3 — +δQ before −δQ; none — nothing: the first turn of what is to come ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2, rules 3, 4). Stamps the call `picked` and writes `facts.next` — the call it names, its mode and its mode's weight then; an empty pick writes `pick_ended: empty` with the kind's reason, *its mode is off*
2. **the queue — what is coming.** *Owner:* one composer in `siesta.vibration_phases`, the kind table's `queue` part ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.1; § 1.2, rule 4), given the run's rows and the stage's file — it travels and asks nothing of this machine; its callers hand it what they read. *What it does:* each call's turn, and beside it its mode's weight and where that comes from, and the weight *Raman for* gives it (`selection.mode_weight(mode, freq, {}, asked)`, *raman_for* — what a blank cell shows) — where and for which run, as [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2, rule 4 says. For a stage not run yet: its *Raman for* from its prepared force-constant deck (the `vibration` block the declaration's `run_facts` reads), its modes from the first stage's newest run whose force constants are in hand, by the one predicate over its rows ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8) — every mode of that run's result, which launch writes as it fills a run that took them over; where it holds none, an older job's run, none, said in its `no_result` sentence (*The definite rule*: `consolidate` it, [`execution/job-system.md`](?doc=execution/job-system.md) § 5.3). **Where its caller holds that stage's entry of the load's `stage_results` answer** ([`web/spectra.md`](?doc=web/spectra.md) § 7), `to_come` takes it from there — its reading's rows for the predicate, its result's modes — and reads nothing, but only where the entry's run is the run this rule names, the first stage's newest run whose force constants are in hand by the one predicate, as `stage_rows` uses a `reading=` only for the run it names; otherwise, and where nothing is handed (`jobset status`, `postprocess.raman_queue`), it reads. Asked by `jobset status <stage>`, the load door (`raman_stages.weights_of`) and `postprocess.raman_queue`; a stage's calls read by one door, `continuation.stage_rows(calc, stage, run=None, reading=None, source=None)` (`source`, the source stage's `stage_results` entry) → `(run, reading, to_come)`: the stage's newest launched run (`materialize.newest_launched`; `None` for none), its reading (`reading`, the reading of `run` a caller read already, used only where `run` is that newest run), and — no run launched, or its run took its planner over and lists no point it planned yet (`runpoints.taken_over_unplanned`) — the declaration's `to_come`, else `[]` (a refinement launched cold computes its own force constants, its calls coming with them; a run that does not read lists none); which `runstatus` (its `to_come`, its points kept its own), `postprocess.raman_queue` and `weights_of` ask; a kind that is no run of points has none
3. **a mode's state and place.** *Owner:* `siesta.vibration_phases.mode_queue(calls)`, beside the composer. *What it does:* from its two calls' rows as the queue gives them: its weight and where it comes from; its **state** — *done* where both calls are, else the first of *left out* (a mode with a side left out reads *left out* everywhere), *failed*, *not run*, *not done*, *running* a call of it holds — the one order, `vibration_phases.MODE_STATE_ORDER`, which the Raman view's side not done asks too (`raman.raman_view_of`) — else *queued*; its **place** — the modes ranked by the first of their calls with a turn, *next* then 2, 3, …; else *off* for a mode not done at weight 0; else none — a mode with no call to come at a weight above 0: done, its last call running, or failed while its run goes
4. **the weights served.** *Owner:* `spectra.raman_stages.weights_of(calc, path, run_of_points=None, results=None)` (`results`, the load's `stage_results` answer), on floor 6 ([`execution/architecture.md`](?doc=execution/architecture.md) § 2) beside `raman_stages_of`, `calc` the calculation its caller opened (a record read through its owner's door, which takes the folder — [`execution/architecture.md`](?doc=execution/architecture.md) A16) — the stages: the shown result's own, and, where the shown run is one the merged table reads — its stage's newest run, as `continuation.stage_result` takes it, of a stage merged — every stage it merges, by the one merge rule `raman_stages.merges_of(calc)` — merged only where the force constants are one call: each stage judged by its newest run, a stage with a result by its result's run; one launched with no result by the `fc` its newest launched run took over (`runpoints.taken_from`, read from the index), one not launched — none yet, or only the run prep opened — as merged (its launch takes over the first stage's, `to_come`); whether it merges with the first stage's shown run or stands apart and why; asked by `raman_stages` too; a displacement sweep's later stage alone, on its own result; each stage's calls by `continuation.stage_rows`; each mode by `mode_queue`; the stages' results handed in from the load, read once (`displacement_sweep.stage_results`, [`web/spectra.md`](?doc=web/spectra.md) § 7), each stage's `RunResult` with its reading; the shown run's reading handed in (`run_of_points`, a `runstatus.RunReading`) only where the shown run is its stage's newest launched run, the load taking it from the run door (`runstatus.run_reading(path)`, which `run_answer(path, reading=)` composes its answer from, and the calculation it opened), never read twice. The load door's `results.raman_weights`, with or without a laser; none for a result in no calculation, or whose stage plans no optical call; one that cannot be composed said (`raman_weights_said`, on the bar's line), the result still loading. *What it does:* for each stage, its `raman-order` below the calculation (`file`), its newest run, whether that run is live, and each mode's weight, where from, its *Raman for* weight, state and place, each column on any of the stage's results speaking of its newest run *(the person, 2026-12-20)*; a stage with nothing — a refinement not prepared yet among them — `modes: []` and its words why ([`web/web-api.md`](?doc=web/web-api.md), the load's row)
5. **the weights written.** *Owner:* `siesta.vibration_phases.write_stage_weights(stage_dir, weights)`, the one writer beside the one reader (`stage_weights`), through `persist.write_bytes` — imported as the module's other imports are where it travels (its `TRAVELS_WITH`); asked by `POST /api/spectra/weights` (its row in the path fence's table), which refuses a stage the shown result shows no column for — one that lists no mode yet among them — and a mode outside that column's modes, by `weights_of`'s answer. *What it does:* the stage's `raman-order` whole: a line per mode with a weight, by mode number, a mode with none no line; the writer refuses what the file's grammar refuses, each mode read by the one whole-number door (`units.whole_number`), each weight by the one number door (`units.finite_number`), and the text composed read back by the file's one reader (`selection.read_order`) — a mode not a whole number from 1, a weight not a finite number from 0 — before anything is written; the route answers the file written, whose folder the page announces ([`web/projects.md`](?doc=web/projects.md) § 2), and the column read back
6. **the page.** *Owner:* `web/static/lib/spectra/core.js` (the modes table), drawn from the load's `results.raman_weights`; the app's one confirm (`warningModal.confirm`); the follow (`watchTick`), its change check reading the weights too. *What it does:* [`web/spectra.md`](?doc=web/spectra.md) § 3.4 — a weight column for each stage the shown result shows, each mode's state and place under its weight; a click in a cell edits it, the redraw keeping its focus; numbers typed held in the viewer's per-file view and drawn over the follow's redraws until *Write weights* or *Discard*, the write's answer over a follow's that left before it; the follow going on while any column's stage's newest run is live; sort by a stage's weight; the CSV and filter reading the cells as shown
7. **the summary.** *Owner:* `spectra.vibration_sum.SUM`, the vibration's one `TaskSum`: its `run` composes the displacement sweep where the calculation has one (`displacement_sweep.why_no_sweep` none) and the merged table where it has a *Refine Raman* stage (`raman_stages.why_no_refinement` none, beside `refining` — the twin of `why_no_sweep`) and a laser is given (`raman_stages.raman_stages`; its `ValueError` and `OSError`, the ones the load door catches, said as a `SumError`), then writes each, the table through the one writer; `why_none` — neither, its sentence the two rules' sentences; its options `tolerance_cm1` (rule: `why_no_sweep`) and `excitation_nm` (rule: `why_no_refinement`; the next step asks for it in words); its ledger event `vibration-summary`, naming each file written (none, where nothing was) and the laser. *What it does:* § 3.1, item 7 — each option refused in its rule's words; without `--excitation-nm` the table not written and the line that asks for it printed, nothing written being no refusal; with both, each composed before either is written, a refusal leaving both as they were; a calculation with neither refused in one sentence naming both
8. **the table as a file.** *Owner:* `spectra.raman_stages.write_raman_stages(calc, table)`, beside the composer (`raman_stages`), the one writer of the table its caller composed — the summary's `run` and `postprocess.write_raman_stages` with `raman_stages`, `POST /api/spectra/raman-stages` with `raman_stages_of`; each caller refusing a calculation with no refinement by `why_no_refinement` (the route: `raman_stages_of` none); through `persist.write_json` — **no lock**: the file is written whole, a unique temporary file renamed over it, so a reader sees the file before or after, never half of one; two writes at once leave one of them whole, the one renamed last, which may have been composed first; and nothing is lost that the runs do not hold, the file being composed from them alone; its name `runfiles.ROLE_RAMAN_STAGES` composed by `runfiles.compose`; its record composed by one function, `raman_stages.raman_stages_record(calc, table)`, which the writer writes and the summary prints; its printed form `raman_stages.raman_stages_text(record)`, beside it as `sweep_table_text` is beside the sweep's. *What it does:* `<label>.raman-stages.json` at the calculation's root, `molbuilder/raman-stages@1`: `schema`, `label`, `generated_at` (`runrecord.stamp`), the writer under `written_by` (`persist.written_by()`, as the transport record states it), and the composer's answer as it is served (`RamanStages.to_wire()` — the laser, each stage's run, its state where not *complete*, width and why it stands apart, each mode's row, the cut and its share, the band, the stages pending and failed) — nothing derived that the page is not served; its reader `parse/sidecars/raman_stages.py` (`RamanStagesRecordFileParser`, its `FAMILY` with `written_by_key=persist.WRITTEN_BY`, read by key — the sweep's reader's twin in how it claims and reads the file), so `postprocess.parse(path)` reads it; its catalogue row kind *record*, level *calculation*, its writer the command, the Results tab and a script, *only* a *Refine Raman* stage — so no folder opens at it; printed in the words it is served with (`cutoff_words`, `strength_laser_a4_amu_words`, `broaden_words`, `cut.words`, the pending's and failed's `words`): each stage (its run and, where not *complete*, its state, *; its run: …* (`job.its_run_words`), merged or apart and why, its cutoff), then the table's cut, then each mode (its wavenumber to 0.1 cm⁻¹ as `sweep_table_text` prints one, the merged strength in its words — the mode's state where it has none — and the stage it is from, `raman.ACTIVE_WORD` where the cut marks it), then the stages pending or failed
9. **the page's *Write the table*.** *Owner:* `POST /api/spectra/raman-stages` (`web/blueprints/spectra.py`, its row in the path fence's table): the result's path and the bar's applied laser, width and share, as the load takes them — the calculation opened once (A16, above) and handed to `raman_stages_of(calc, result_path, …)`, which takes the calculation its caller opened as `weights_of` does (the load door handing it the one it opened), the table it composes written by `write_raman_stages`, composed once; a result whose run the table does not merge refused (*read alone -- no table across the stages to write*); `web/static/lib/spectra/core.js` draws the button with the merged table's note ([`web/spectra.md`](?doc=web/spectra.md) § 3.3), its server door announcing the folder ([`web/projects.md`](?doc=web/projects.md) § 2). *What it does:* the table at the bar's laser, width and share, from the runs as they stand at the click, as the file; the route answers `{ok, written}`, `written` the file's absolute path, as the weights route's is — the page announces its folder and a line beside the button names it until the table is drawn again; a refusal on the bar's line

**The API — what a person and a script reach:**

| surface | what it is |
|---|---|
| the file, on the machine the job runs on | `<NN>_<stage>/raman-order`, the weights of § 3.1, item 2; its catalogue row (`runfiles.RAMAN_ORDER_FILE`): written by the person — or by the Results tab once confirmed |
| the pick script | `<label>_<NN>_<stage>.pick.sh`, prep's, beside the plan and finish scripts; its catalogue row |
| Python | `postprocess.read_raman_order(stage)`, `raman_queue(stage)`, `next_optical_call(run)`, `raman_stages(calculation, excitation_nm=…)`, `raman_view(…)`, `write_raman_stages(calculation, excitation_nm=…, broaden_ev=None, relative_threshold=None)` — what each takes, answers and refuses: [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) § 1; the file read back by `postprocess.parse(path).payload` (§ 3.1, item 7) |
| command line | `jobset status <stage>`: each call's weight, state and place; `jobset status`'s next step, *launch it again* on a finished run whose weights put a mode on; `jobset summarize task --excitation-nm <wavelength>` (§ 3.1, item 7), each option refused where the calculation has nothing it applies to, and the next step asking for the laser in words where it has a refinement |
| server | `POST /api/spectra/load`, the merged table (`raman_stages`) at a laser — and each stage's weights, states and places with the modes (`raman_weights`, `raman_stages.weights_of`), whenever a stage of the calculation runs optical calls, no laser needed; `POST /api/spectra/weights`, one door writing a stage's weights through the one writer (`vibration_phases.write_stage_weights`), as `POST /api/results/notify` writes the switch through `runrecord`; `POST /api/spectra/raman-stages`, the merged table at the bar's laser, width and share, from the runs as they stand at the click, written through the one writer (`raman_stages.write_raman_stages`) |
| pages | Task setup: the *Refine Raman* column, *Continue from*. The Results tab: the merged table (*Raman from*, *Cut lower*), the Run panel's line from the count; the modes table: a weight column for each stage whose modes are the shown result's (§ 3.1, item 5; [`web/spectra.md`](?doc=web/spectra.md) § 3.4), set there — numbers typed kept through the follow's redraws until written or discarded — and written once confirmed; sortable by wavenumber or by weight, a blank at its *Raman for* weight; the CSV and the filter carrying weights, states and places; *Write the table* on the merged table (§ 3.1, item 7) |
| the summary file | `<label>.raman-stages.json`, `molbuilder/raman-stages@1`: a record (its catalogue row, kind *record*, its reader in `parse/sidecars/`), never a result role — no folder opens at it; written by the command, the Results tab and a script through one writer, whole, no lock (§ 3.1, item 7); its laser `excitation_nm` and its cut's `relative_threshold`, their former names read as them ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b); its row in [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1's Results table |

## 4. Raman in steps — the Refine Raman stage, the weights file's grammar and the table, stage by stage

1. **The first stage, coarse**: the vibration as today — relaxation, force
   constants, modes, infrared — with Raman for every mode *Raman for* picks,
   at a coarse tier that still counts the structure's pairs (the tiers, [`engines/vibration.md`](?doc=engines/vibration.md) § 3.1;
   why a junction's pairs are counted there, the science chapter's § 3.1a).
2. **A later stage, finer — *Refine Raman***: on Task setup, add a stage after
   it and turn on its *Refine Raman* (`raman_refine`). It **takes over the
   first stage's force constants, and its relaxation where it ran one** — its
   `fc` call, and its `relax` call unless the structure was stated relaxed
   ([`engines/vibration.md`](?doc=engines/vibration.md) § 2.2), copied whole, each recording where it was taken from — and so its
   modes, computed once; it never takes the first stage's optical calls. The
   run it takes them from is the first stage's newest run, which must have
   finished: the one rule of every continuing stage
   ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4), shown
   and chosen on the stage's tab as *Continue from*
   ([`web/task-setup.md`](?doc=web/task-setup.md)), as a displacement sweep's
   later stage takes the relaxation ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.9): `--from` names another of the
   first stage's runs to take them from, and `--cold` takes nothing, the
   stage then computing its own. Its own force-constant deck
   carries its own *Raman for* and *Raman step*, so its `fc` call's record
   step — in its own job, on the taken-over force constants — plans its
   optical points: the equilibrium and $\pm\delta Q$ for every mode, at its
   own optical settings, **its own weights choosing which run and when**
   (item 4; § 3). **Each *Refine Raman* stage is a job of its own**, so each
   is launched, read and stopped alone. The person stops
   the job once the modes they care about are done: every finished point is
   kept, the table shows it (item 5), and a launch again takes the finished
   points over ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6). A further stage refines at the next tier.
   If its planning fails, the run ends failed, saying why; launch it again
   and it plans again, taking the force constants over from that run (how,
   § 5, *planning its optical calls*).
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
   own — one stage, one model ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 1). The relaxation and the force
   constants come with their calls, the first stage's; the pseudopotentials,
   the charge and the spin are the calculation's, one for every stage. **Nor
   the light's direction** (*Light along*, `optical_direction`): a refinement
   refines the same quantity. Prep says, as a note, a level-of-theory setting
   or a light direction that differs from the first stage's; it stops
   nothing. On the first stage itself the switch has nothing to take over,
   and prep says so.
4. **Which calls run, and in what order — a weight per mode, set while the
   run goes** — any stage with optical calls (the design, § 3.1, items
   2–5). A file the person writes in the stage's folder, on
   the machine the job runs on, `raman-order`: one mode and its weight a
   line:

   ```text
   # mode  weight — 0 off, 1 on, above 1 on and ahead
   12  5
   7   3
   3   0
   ```

   **Every mode's calls are planned; the weights choose which run** — what a
   weight means, the order the pick takes and when the calls end are § 3.1, items 2–4. `#` begins a
   comment, and a blank line or a comment alone is passed over; a line is a
   mode — a whole number from 1 — and a weight — a finite number from 0; a
   mode listed twice takes its last line; any other line (mode 0, the
   equilibrium, and a negative weight among them) is skipped, and the walk's
   log says which.
5. **The table — the calculation read as one vibration.** A *Refine Raman*
   stage is no displacement sweep's stage ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.9): the calculation's modes,
   frequencies and infrared are its first stage's, and the Results tab's
   spectra viewer ([`web/spectra.md`](?doc=web/spectra.md) § 3.3, *A
   calculation read across its stages*), opened on the
   first stage's shown run or a refinement's whose force constants are that
   run's, shows each mode's Raman strength **from the stage with the
   finest cutoff that computed it** — the later stage where two share a
   cutoff — that stage and its cutoff named, every other stage's value kept
   beside it, and each stage's run named with the run it took its force
   constants from — and its run's state where not *complete*. The table
   is composed from the load's one reading of the shown run — its reading,
   result and view handed in — and one read of each other stage's newest
   run, which the calls' weights share; no stage's run is read twice in one
   answer ([`web/spectra.md`](?doc=web/spectra.md) § 7, *What a load
   does read, it reads once*). The infrared and Raman cells are shaded by strength
   against the strongest of their column — one hue each, light to dark — the
   verdict's words kept. Beside the Raman column: the cutoff and the laser, a
   molecule's HOMO–LUMO gap (item 6), and for each mode **how far its strength moves
   when its spectra are cut lower** — an estimate of what the cutoff still
   leaves out, read from the run's own spectra at three cuts, shown where
   they say something and else said why, by the science chapter's rule
   (§ 3.1d there). Information, never a refusal.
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

   *Why it matters to the Raman.* SIESTA's polarizability is a sum over
   pairs of a filled and an empty state, each weighing about one over its
   energy squared
   ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
   § 3.1a): **on a molecule no pair lies below the HOMO–LUMO gap**, and the
   pairs just above it are what α is mostly made of. So the table's cuts
   lower (item 5, at 0.45, 0.50 and 0.55 of the cutoff) are shown only
   where all three lie above the gap and above twice the laser's photon
   energy, and else it says which of the two the lowest cut is not above —
   the rule and why, § 3.1d there, *Where the estimate says something*.

   *Which gap, and which not.* It is the Kohn–Sham gap, because SIESTA's
   sum runs over Kohn–Sham states, so this is where its pairs begin. It is
   **not the optical gap** — the energy at which light along the run's
   direction first absorbs, which can lie higher because some pairs do
   not couple to that light (the carried CO₂ first absorbs along $z$ at
   8.4 eV, § 3.1a there) — and not the fundamental gap of ionization and
   affinity, which Kohn–Sham states are known to underestimate
   [PerdewLevy1983, ShamSchluter1983]. **A
   junction has no gap**: its gold's states run through the Fermi level,
   so the number there is just the spacing of the levels at the Fermi
   level, and the rule reads the laser alone (a molecule is a structure
   whose three axes the engine computes as isolated,
   `cell.computes_a_molecule`).

   *Where it is read.* The run's result writer reads each optical call's
   `.EIG` beside its Fermi level and keeps the gap in the optical data
   file ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8), per frame and spin channel (`homo_lumo_gap_ev`,
   [`model/datafiles.md`](?doc=model/datafiles.md) § 9.3); the cuts'
   rule reads the equilibrium frame's, its smallest channel's
   (`spectra.raman.cut_estimate`), for the table on the Results tab and in
   `postprocess.raman_stages`. A script reads it with
   `postprocess.read_optical_data` (each frame's `homo_lumo_gap_ev`), or
   any call's `.EIG` through `postprocess.parse`. A data file written
   before 2.110.0 holds none; there the cuts on a molecule say so.

**What it does not do**: merge the runs' files. Each stage's run keeps its own
result, its own `<label>.optical.nc`; the table is a view of them, and
`<label>.raman-stages.json` that view as it stood when written (§ 3.1,
item 7), never read back by a run or the page.

**A worked example, with what it costs — the 312-atom gold–BDT–gold
junction** (its cost of a point at each cutoff, [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) § 3.1b, and
of each tier's run, § 3.1c; the numbers below are those tables', the mode numbers made up for the
example):

1. **Stage 1, `freq`, at the coarse tier** — an *Optical spectrum cutoff*
   of 5 eV, Raman for every mode: its 25 modes are 51 optical calls of
   about 18 min each, about 15 h, where the run's own 40.8 eV (3 Ry) took
   8.1 h a call, about 17 days.
2. **You read its table.** Say modes 12 and 7 stand out, and mode 3 reads
   near zero.
3. **Stage 2, `refine`, *Refine Raman* on at 20 eV** — its own *Raman for*
   the frequency range that holds modes 7 and 12 (modes 8 to 11 lie
   between them, in frequency order), and its `raman-order`:

   ```text
   12  2
   7   1
   8   0
   9   0
   10  0
   11  0
   ```

   It takes `freq`'s force constants and relaxation over, computing
   neither again. Mode 12 runs first, then mode 7: 2 modes × 2 pushes + 1
   at the equilibrium = 5 optical calls at about 3.4 h each, about 17 h.
   Every other mode is left out.
4. **The table** then shows mode 12's strength from `refine` at 20 eV, its
   5 eV value from `freq` beside it (on the Results tab, on hover); mode 3,
   which `refine` did not compute, still from `freq`.
5. **Stop the job once the modes that matter are done**: every finished
   call is kept, and a launch again takes them over (item 2).

**A script reads the same table** with `postprocess.raman_stages`, worked
in [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
§ 3, *Raman across stages*.

## 5. Raman in steps for developers — how it is built, owner by owner

| piece | owner | what it is |
|---|---|---|
| *Refine Raman* | `data/catalogue.template.toml` | `raman_refine`: a stage item, bool, off; `group = "staging"` (Task setup's stage table, as `restart`), `engines = ["siesta"]`, `calculations = ["vibration"]`, `active_when = {compute_raman = [true]}`; counted among [`engines/stages.md`](?doc=engines/stages.md)'s staging items |
| which phases a later stage takes over | `siesta/vibration_phases`: `PHASES`, `PhaseRule.carried`, `PhaseRule.carried_when`, `carried_phases` | **the table's data, as which it runs is** (`PhaseRule.switch`, read by `phases_on`): `PhaseRule.carried` says a phase may be carried and `PhaseRule.carried_when` the switch that carries it — `relax` by every later stage; `fc` by a stage whose `raman_refine` is on — read off a resolved config by one function, `carried_phases(cfg)`, beside `phases_on`, the kind table's `carried` part. The kind table's `continues` rule is asked with each stage's phases and the phases it takes over: the first stage named for a stage that takes `fc` over whether or not that stage relaxed |
| what a stage takes over, recorded on its job | prep; `Job.carried` (`jobset.model.JOB_KEYS`), `continues_from` | prep resolves both once and records them on the stage's job, `Job.carried` beside `Job.phases` and `Job.continues_from` (one record per fact) — `job-set.json`'s `jobs[].carried`; a plan written before 2.110.0 holds none, read by key — one run in phases as the relaxation alone, what every later stage took then, said; any other as none, unsaid ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b, a plan row). Prep prepares its `relax` and `fc` decks as any stage's, its `fc` deck's `vibration` block its own *Raman for*, *Raman step*, stage and temperature |
| what it takes over | the declaration's `carried` (`jobset/points.PointsOf`), asked by `points.carried_of` — through it `continuation.carried_points`, `ready.first_launch_takes` and `submit._points_walk` — and the one copier, `jobset/materialize.take_over` | `carried(calc, stage, point)`: whether *this* stage takes the point over — the vibration's answer its job's `Job.carried` holding the point's phase, transport's none. The first stage's `fc` call, and its `relax` call where it ran one, from the run the one rule names ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4), copied whole by `take_over`, `taken_from` in the index — never its optical calls. Every caller asks `carried_of` alike |
| planning its optical calls | the shared walk, `jobset/submit._points_walk`; the plan script; `spectra/siesta_vibration.record_call` | the stage's calls planned by the `fc` call's record step, run alone in the taken-over folder (note 1) |
| prep's count of the run's size | `siesta/vibration_phases.run_size_words` | the calls a *Refine Raman* stage takes over said as taken over, from the stage it continues from, and counted as a launch `--cold` would run them; its optical calls counted |
| the model's and the light's notes | the vibration kind's description checks (the kind table's `description_checks`, `validation/spectra.check_vibration_description`, run by `validation.task.preflight`), through `parse.contract.contract_fields_of` and the k-point settings, compared as a record's are (`validation.sidecar.same_setting`) | a note naming each level-of-theory and k-point setting, and the light's direction, a *Refine Raman* stage states otherwise than the first stage (§ 4, item 3); on the first stage with the switch on, that it takes nothing over. Notes, never refusals |
| its job | the default grouping's one rule, `jobset/group.why_not_join` (asked through `may_join` by `default_groups`; [`execution/job-request.md`](?doc=execution/job-request.md) § 3.3), and the kind table's `own_job` part, `vibration_phases.own_job_words`, asked of the stage's resolved config | a *Refine Raman* stage joins no group above it, its reason the sentence the stage table shows -- a first stage and two refinements 1, 2, 3; two displacement-sweep stages still 1, 2, 2 |
| no sweep stage | `spectra/displacement_sweep.sweep_stages`, the one place, asked of the calculation (`sweep_stages(calc)`, `why_no_sweep(calc)`, and so the summary's `why_none`, `jobset.summarize.TaskSum`) | the stages that compute their own force constants: the first, and every later stage that takes none over -- a prepared stage as its prep recorded on its job (`Job.carried`), one not prepared by its resolved config, through the kind table's `carried` part (`kind_table.part_of`; none on an engine that names none); `why_no_sweep` and `vibration(calc)` -- the first stage's result -- read it |
| the weights, the pick, what is to come, the count | § 3.2's kind table, each piece on its owner, and the framework's *The kind's pick* ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2) — the one home of each | the stage's `raman-order` (`RAMAN_ORDER_FILE`, read by `spectra.selection.read_order`), the run's `optical/next-point` (`NEXT_POINT_FILE`), written by the pick alone |
| each stage's newest result | `spectra/displacement_sweep.stage_results(calc, names)`, the one loop `collect_sweep` and the table read a calculation's stages by — on the Spectra page asked once per load, handed the shown run's reading for its own stage where the shown run is its stage's newest (its keyword `shown`, a `displacement_sweep.Shown`: the shown run's reading, its result's path, its result and its view), each entry keeping its stage's `RunResult` with its reading, a pending or failed stage's included; that answer handed to `raman_stages` and `weights_of` ([`web/spectra.md`](?doc=web/spectra.md) § 7) | each stage's newest run, its state first, then its result — its run's state where not *complete* ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2, *What a run's result is fit for*) — or the words for why none: through the one answer to *this stage's result*, `continuation.stage_result` — for a load, `stage_shown` — ([`execution/architecture.md`](?doc=execution/architecture.md) § 3.2), then `ready.readiness`, the pair's `no_result` part, the result's reader; the sweep reads its stages by it |
| the Raman across the stages | `spectra/raman_stages.raman_stages` | each mode's strength from the finest cutoff, merged where the force constants are one call, judged once (note 2) |
| the lower cuts | `spectra/raman.raman_view(…, cut_ev=None)`; `raman.cut_estimate` | the view of the run's spectra cut at `cut_ev`, and the three cuts (note 3) |
| the run's cutoff | `parse/fdf.parse_fdf_params` (`FdfParams.optical_energy_max_ry`, beside `optical_broaden_ry`); `spectra/raman.run_cutoff_ev`, beside `run_broaden_ev` — one reading of the data file's `/settings` for both | the cutoff the run computed to, from the optical deck the data file keeps (`Optical.Energy.Maximum`), as its width is read — never the description's value since |
| a molecule's gap | `parse/engines/siesta_eig_reader`; the run's result writer ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8); `spectra/optical_data` | the Kohn–Sham HOMO–LUMO gap per spin channel, kept per frame (`homo_lumo_gap_ev`) (note 4) |
| what a script reads | `molbuilder.postprocess` — thin doors over the ones above, as `raman_view` is over `raman_view_of` ([`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md), its table of calls) | `raman_stages`, `raman_view(path, …, cut_ev=)` (a run's Raman with its spectra cut lower), `read_optical_data` (each frame's gap beside its Fermi level), `read_raman_order`, `raman_queue`, `next_optical_call` — what each takes, answers and refuses: [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) § 1 |
| the page and the export | the Spectra page's load door; `raman_stages_of`, `refining`; `spectra/export` | the table served beside a run it merges; each stage's run exported as any run (note 5) |
| the shading, the columns | `web/static/lib/spectra/core.js`; `templates/_spectra_inspector.html`; `lib/tokens.css` | *Raman from* and *Cut lower*, the note under the table, each cell shaded by its share (note 6) |

**Notes to the table** — each row's owner and what it does, whole:

1. **planning its optical calls.** *Owner:* the shared walk ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 3), `jobset/submit._points_walk`; the plan script, `runwrap.render_step_alone` (one renderer with the finish script's) and the monitor's `point planned`; the kind's after-step, `spectra/siesta_vibration.record_call`, its force constants read once (`_force_constants`). *What it does:* **when, the shared walk's own rule** ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2; this document's § 4, item 2), no part declared, decided once at launch (`_plans_again`; `continuation.carried_points` takes the declared points alone), its launch again saying *the force constants taken over, planning this stage's calls again*. The walk runs, before its container's loop step, which needs it, that call's step after the engine alone -- no engine, no SCF -- in the taken-over folder, from the script prep writes beside every call's run script as it writes the finish script (`<base>.plan.sh`, travelling as it does; what it is, its catalogue row's words, which its own header and the Results tab give, `runfiles.row_of`), copied in with this prep's bundles: the monitor's `point planned` runs the kind's `record` on the call as computed, told a clean exit, its failure the call's `step_error`, and ends the run where it failed or planned none — a launch again then takes the force constants over from that run, which planned nothing, and plans again, as it does for a run whose job was stopped before its planning ran; the first pick after it, its `optical/next-point` written, is the walk begun, so a requeued job never plans twice (`started`). **The planning's input is the stage's own `vibration` block** -- *Raman for*, *Raman step*, the stage, the temperature -- handed to the run by launch in its index's facts (`facts.vibration`, the declaration's `run_facts`, read off the stage's prepared force-constant deck by the block's one reader), which the record step reads in place of the taken-over deck's block wherever it reads the force constants -- planning, and every write of the run's result writer; the force constants, the geometry and the atoms are the call's as computed, its deck kept as it ran. What it applied is recorded in `facts.selection`, as every run's. No planning at launch: the record step is planning's one home
2. **the Raman across the stages.** *Owner:* `spectra/raman_stages.raman_stages(calc, *, excitation_nm, broaden_ev=None, relative_threshold=None, results=None, shown=None)` (from the load, `results` the stages' results read once, `stage_results`'s answer, and `shown` the shown run's result and view), on floor 6 ([`execution/architecture.md`](?doc=execution/architecture.md) § 2), beside `spectra/displacement_sweep` — a composition of the doors in this table, no reader of its own. *What it does:* each stage's result by `stage_results` — from the load, that answer handed in, read once and shared with the weights (§ 3.2's note 4), each entry its stage's `RunResult` with its reading, a pending or failed stage's too; the shown run's result and view handed in only where the shown run is its stage's newest, as its reading is, and never read again ([`web/spectra.md`](?doc=web/spectra.md) § 7); each stage's Raman by the one-result view (`raman.raman_view_of`, its laser, width and share the table's) and its cutoff (below), from its optical data file's bytes read once; a *Refine Raman* stage's run paired with the run its `fc` call was taken from, its index's `taken_from` (`runpoints.taken_from`). **Merged only where the force constants are one call**: per mode the finest cutoff's strength — the later stage where two share one — its stage, run and cutoff named, the others kept beside, a mode with one side done in the view's own words; a stage whose `fc` is not the first stage's shown run's (launched `--cold`, or taken from an older run) is listed by its own run, not merged, and said so. **The merged column judged once**, by the judgement a view judges its own by (`raman.judged_raman`): each mode's share of the column's strongest real mode and its verdict, the table's `cut` and `band`. Then each stage's three cuts (below), shown or said why by [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) § 3.1d's rule, a merged stage's moves given for the modes the merged column marks active. A stage whose newest run is not *complete* carries that run's state and detail (`StageRaman`), said in the table's note and its file; a stage with no result yet, or one that failed, served with the sweep's words (`displacement_sweep.row_words`). Its answer a frozen record with `to_wire()`, as every view's; asked by the export's words and `postprocess`, and for a result on disk by `raman_stages_of(calc, result_path, …)` -- the table where that result's run is one it merges, else none -- the Results tab's load door's and its *Write the table*'s; written as a file by `write_raman_stages` (§ 3.2, *the table as a file*)
3. **the lower cuts.** *Owner:* `spectra/raman.raman_view(…, cut_ev=None)`, through `raman_view_of` and `postprocess.raman_view`. *What it does:* the same view of the run's own spectra **cut at `cut_ev`**: each frame's ε₂ on the stored grid up to it, then the one Kramers–Kronig integral (`eps1_minus_one`) and the one strength — the science chapter's *spectrum cut at each energy* (§ 3.1a there), in the code once; refused by name above the run's own cutoff, where there is nothing to cut. The three cuts are this view at 0.45, 0.50 and 0.55 of the run's cutoff, the largest move taken, shown only where all three lie above the molecule's gap and twice the laser's photon energy, else said why — the rule's one home a function beside the view (`raman.cut_estimate`), asked by the table
4. **a molecule's gap.** *Owner:* **a reader of the parse framework** ([`model/parse.md`](?doc=model/parse.md) § 4a: one reader per file): `parse/engines/siesta_eig_reader` — numpy and the standard library, travelling in `mb_vibration.pyz` as `siesta_epsimg_reader` does — its `FileParser` registered (`parse.registry`), and `runfiles.ENGINE_FILES`' `.EIG` row naming it as its `door`; the run's result writer ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8); `spectra/optical_data`, a variable of its frames — a key added, so no version moves ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b). *What it does:* SIESTA's `<label>.EIG` read once: the Fermi level and every eigenvalue by k-point and spin; the Kohn–Sham HOMO–LUMO gap per spin channel (a molecule's, at Γ) — what the gap is, and which gap: § 4, item 6. The run's result writer reads it beside the Fermi level for each optical call done, and the data file keeps it per frame and spin (`homo_lumo_gap_ev`, beside `fermi_level_ev`, the same shape); `read_optical_data` gives it. A data file written before 2.110.0 holds none: read by key, the variable said missing (`spectra.optical_data.FAMILY`'s `added`, [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b), its gaps *not recorded*, and the cuts' rule then says why. sisl reads `.EIG` too, but a job's bundle carries numpy alone
5. **the page and the export.** *Owner:* the Spectra page's load door (`web/blueprints/spectra.py`, where it composes `payload["raman"]`), `spectra/raman_stages.raman_stages_of` and `refining`; `spectra/export`. *What it does:* the load door, opened on a run the table merges -- the first stage's shown run, or a refinement's whose force constants are that run's -- where that run's own view is answered, serves the table beside it at the laser asked (`payload["raman_stages"]`; one that cannot be composed, `raman_stages_said`), each mode's marks, the lane's band and the Methods paragraph's cut the table's -- the column shown chosen once, the Methods paragraph's sentence told it (`methods.with_raman_view(…, judged=)`), naming each merged stage's step and width where they differ (a refinement may set its own, § 4, item 3); the export writes each stage's run as it writes any run -- **no new file family** -- and says the table is `postprocess.raman_stages` over the calculation, or `<label>.raman-stages.json` where it is written (§ 3.1, item 7)
6. **the shading, the columns.** *Owner:* `web/static/lib/spectra/core.js` (`_ramanColumn`, the column shown chosen once -- the table where it is served, else the run's view -- read by `_ramanModeOf`, the one accessor, the ‡ note, the run summary and the lane; `_ramanStageOf`; `_shade`; the run summary's Raman line and the ‡ note stating the table's cut where it is served), `templates/_spectra_inspector.html`, `lib/inspectors/spectra.css`; the two channels' hues, `lib/tokens.css` (`--channel-raman`, `--channel-ir`; the chart holds the same two in its own stylesheet). *What it does:* two columns where the table is served, *Raman from* (the stage and its cutoff, the others on hover) and *Cut lower* (the move, or why the cuts say nothing, on hover); a note under the table, the stages in words -- each stage's run, cutoff, step and width, the ‡ note naming the step and the width once where the stages share each, else pointing there ([`web/spectra.md`](?doc=web/spectra.md) § 3.3's table); every view's Raman and infrared cells shaded by each mode's served share of the strongest of its column, one hue each, never past 40 %; the CSV carries the stage, its cutoff and the move. The page draws the server's words and numbers; it computes nothing ([`web/spectra.md`](?doc=web/spectra.md) § 3.3)

## 6. Tests — each with the silent failure it catches

Each test below says what it runs and its kind — **e2e**, a real SIESTA run
made through `jobset init → prep → launch`, or **API**, molbuilder's own
calls with no engine — and the failure it catches, which would otherwise
pass unseen. The runs they make: the test suite's CO₂ at 150 Ry ([`engines/vibration.md`](?doc=engines/vibration.md) § 0;
`tests/test_siesta_vibration_e2e.py` — the carbon held, *Raman for* the
modes above 1000 cm⁻¹, the two stretches, so five optical calls); the
carried CO₂'s 500 Ry calculation, made again by
`tests/test_siesta_raman_step_e2e.py`; and the test suite's H₂, in
`tests/test_siesta_vibration_e2e.py` too.

### 6.1 The Raman step, the strength at a laser, and its verdict

1. **`raman_view`'s Kramers–Kronig transform** on a Lorentz oscillator's
   $\varepsilon_2$, against the closed-form $\varepsilon_1$; Gaussian lines
   spread at $\sigma_{\mathrm{run}}$ and then to $\sigma_{\mathrm{view}}$,
   against the same lines spread at $\sigma_{\mathrm{view}}$ at once, and
   beside a narrow line (API; `tests/spectra/test_raman.py`).
   Catches the principal value, the units or the composed broadening wrong.
2. **The test suite's CO₂ exported at a laser**, NetCDF and CSV, its files
   read back through `postprocess.read_optical_data` and `read_raman_data`
   and through `xarray` (e2e;
   `tests/test_siesta_vibration_e2e.py::test_the_raman_at_a_laser_holds_co2s_symmetry_and_exports_whole`).
   The view read back must equal the load's for the same laser and width,
   `derived_from` must name the two files by their sha256, nothing is
   written into the calculation, and the antisymmetric stretch must read
   $R(\hat z)$ ≈ 0. Catches
   an export that writes another number than the page shows, a data file a
   notebook cannot open, and a view cut off from its source.
3. **The test suite's CO₂ at 150 Ry, viewed at 633 nm** (e2e;
    `tests/test_siesta_vibration_e2e.py::test_the_page_asks_the_raman_at_a_laser_and_exports_it`).
    At this mesh its two stretches mix, so both read Raman-active — the
    antisymmetric stretch 0.231 against the symmetric one's 44.8 Å⁴/amu.
    It checks, in order:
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
    - at a hundredth of the strongest (`relative_threshold`): the antisymmetric
      stretch — 5.1·10⁻³ of the symmetric one — inactive, the cut's words
      naming 0.01, the script's view at that share the load's, and the
      export at that share (`--relative-threshold`) read back with it; a share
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
4. **`tests/test_siesta_raman_step_e2e.py`** — the carried CO₂'s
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
      (*gap*, between the antisymmetric stretch's leftover and the bends'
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
      unrounded, with `raman_active_along_z_633nm_…eV_relative_threshold_0.0001` and
      `raman_largest_move_ang` the load's.

    Catches: a verdict taken at the widest gap's middle, which reads the
    antisymmetric stretch Raman-active on this run; the frames pushed by one
    step and the derivative divided by another (the band off by the steps'
    ratio squared, that chapter's § 3.2b); a verdict moving with the step;
    an inactive mode's number rounded away to 0.00, or a verdict the CSV
    leaves out.
5. **The test suite's H₂ under half its zero-point amplitude** — its one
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
6. **`describe → prep` of the test suite's CO₂ with the Raman step set** on
    Task setup's card — *Compute Raman* on, the force-constant
    displacement, then a quarter of each mode's zero-point amplitude (API;
    rows beside `tests/test_siesta_vibration_deck.py`'s). The `fc` deck's
    `vibration` block, read by its reader
    (`deck_record.extract_vibration_record`), states the rule and the
    fraction as set, the fraction `null` under the first; prep's count line
    names the step its modes' calls are pushed by; with *Compute Raman* off,
    `raman` is `null`, and the two items set are each said to have no
    effect here ([`engines/vibration.md`](?doc=engines/vibration.md) § 3.1). Catches a step set on the page that never reaches
    the job, which then plans by the default; and one set with Raman off,
    silently ignored.
7. **`vibration.raman_step_q` and `raman_step_words`** on H₂'s stretch,
    real and imaginary, under each rule (`tests/test_vibration_mechanics.py`;
    API): $\delta Q$ the rule's closed form from CODATA, the rule each mode
    took, the words naming the imaginary mode, and both refusing a rule or a
    fraction alike; and `modes_the_step_could_not_take`, from a result's
    optical citation: the imaginary modes computed under the zero-point rule,
    none under the force-constant step. Catches an imaginary mode pushed by
    a width it does not have while the words say it took the force-constant
    displacement; and a Methods paragraph or view saying every mode computed
    was pushed by half its zero-point amplitude.
8. **The catalogue's `raman_step` choices and default** against
    `vibration.RAMAN_STEPS` (`tests/test_catalogue_agreement.py`; API).
    Catches a rule renamed on
    one side — the form offering a name the record step refuses after the
    force constants.
9. **`activity.channel_cut` on each of its outcomes** — a gap; none two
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
    - at another share: that CO₂'s antisymmetric stretch (3.6·10⁻⁶ of the
      symmetric one in the test's own copy of the 500 Ry strengths, measured
      2026-11-29) inactive at a ten-thousandth and active at a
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
10. **The view's asks and its width** (`tests/spectra/test_raman.py`; API):
    `read_ask` reads a laser or a width given as numpy's numbers as
    Python's, and refuses a truth value or a text naming the ask; a width a
    hair below the run's is refused naming the width as asked and the run's
    as shown, two different numbers
    (`test_raman.py::test_an_asked_laser_or_width_is_read_as_every_door_reads_a_number`,
    `::test_a_width_below_the_runs_is_refused_naming_both_apart`). Catches a
    script's `np.int64(532)` refused as no positive number, and a refusal
    printing two equal widths.
11. **A Raman view asked of a result with no spectrum to take a laser to**
    — a PySCF result's stored activities, on the carried methanol — says
    what the result offers
    (`tests/spectra/test_raman.py::test_a_result_with_no_spectrum_to_take_a_laser_to_says_what_it_offers`;
    API). Catches a refusal that leaves the person without the result's own
    Raman.
12. **A Raman view of a run with *Compute Raman* off** — the test suite's
    CO₂ run with it left off, its default — names the setting that turns it
    on
    (`tests/test_siesta_vibration_e2e.py::test_a_raman_view_of_a_run_with_compute_raman_off_names_the_setting`,
    the ticked run; e2e). Catches a refusal that does not say which setting
    gives the Raman.
13. **A run stopped in its optical calls, viewed at 633 nm** — the test
    suite's CO₂ launched again cold and stopped once an optical call was
    done: while it ran, a script's view says each side with no result *not
    ended*; stopped, the load's view says each mode the first of its two
    calls' words as `jobset status` says them, the run summary's Raman
    line ends *failed* and the run's detail, and the phase indicator's Raman
    dot says *empty*, never underway (`engines/vibration.md` § 4.9); the
    older finished run says
    its own calls, its Raman line no run state (§ 2;
    `tests/test_siesta_vibration_e2e.py::test_a_stopped_run_says_its_calls_and_its_raman_line_as_its_run_answers`;
    e2e). Catches a side or a Raman line said from what the result's files
    held when the job last wrote them — *not ended* or *running* for a run
    that has ended.

**No test holds a forbidden mode's leftover to $1/\delta Q^2$ on a real
run.** That law is the central difference's, for a leftover of one fixed
size (§ 1; [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.2b). A real run's leftover is not of one size: CO₂'s comes from the
mesh mixing its two stretches, a share of the allowed stretch that is the
same at any step (measured on the test suite's CO₂ at 150 Ry and on the
carried 500 Ry calculation, that chapter's § 3.2b and § 7); a bend's, whose
two pushed geometries are mirror images of each other, is only the rounding
of those two calls. Such a test would
check which leftover the run has, not what molbuilder computes. What the step
must hold — that it is taken as stated — the tests above hold; that an
allowed strength and the verdict do not move with it was measured on the
carried CO₂'s calculation under both rules (that chapter's § 3.2b).

### 6.2 Raman in steps — the weights, the pick, the *Refine Raman* stage and the table

- **The weights, the pick and the calls left out** (§ 3.1, items 2–5).
  The kind's pick (`tests/test_raman_order.py`): the weights file read, a mode from 1 and a
  weight from 0, a comment and a blank line nothing, a line for mode 0, a
  negative weight, one not a number or short of its weight said and skipped;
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
  count's next; the pace and what is left counting the call the pick named,
  until it ends, and those with a turn; `point pick`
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
  last); the Methods paragraph naming the modes left out, and a run with none
  on and why (`tests/spectra/test_methods.py`); a mode with one side left
  out not computed (`tests/test_vibration_mechanics.py`). On the real CO₂
  (`tests/test_siesta_vibration_e2e.py`): every mode's calls planned, the
  bends left out by *Raman for*, the run finished and its count saying so, a
  launch again refused in the kind's words, the Methods paragraph, the page's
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
  (`tests/test_spectra_no_spectrum_sentence_e2e.py`).

- **Each mode's state and place, and the weights set on the Results tab**
  (§ 3.1, items 5–6): a mode's state and place from its two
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

- **The table as a file** (§ 3.1, item 7): a script's write read
  back through `postprocess.parse` and written again at another laser, the
  same file now that table
  (`tests/test_refine_raman.py::test_a_script_writes_the_table_and_reads_it_back`);
  on the real CO₂, *Write the table* by
  clicks at the laser, width and share applied, the file the load's table at
  the same ask (`tests/test_refine_raman_e2e.py::test_write_the_table_writes_the_table_as_shown`),
  and `status`'s next step naming `summarize task` in a line that runs as
  printed, the laser asked for after its `#`, that line writing no table and
  with `--excitation-nm` the file
  (`…::test_summarize_writes_the_table_at_the_laser_the_next_step_asks_for`);
  a one-stage vibration's `summarize` refused naming both ways
  (`tests/test_siesta_vibration_e2e.py`).

- **A *Refine Raman* stage, the gap, the lower cuts and the Raman across
  the stages** (§ 4): on a real CO₂ vibration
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
  the Methods paragraph stating its cut; the refinement's result, as its
  job wrote it, stating the refinement's stage (`config.stage` *refine*)
  and its own selection, never the first stage's
  (`tests/test_refine_raman_e2e.py::test_a_refinement_takes_the_force_constants_over_and_runs_its_own_optical_calls`),
  and as launch writes it before its job starts, on a copy of the
  refinement launched where its job starts no call: held at its run's
  root, stage *refine*, its frequencies whole, its Raman *empty*, its
  Methods saying Raman was asked and its calls are not planned yet, never
  that none ran
  (`…::test_a_launched_refinement_holds_its_result_before_its_job_starts`)
  — its own `vibration` block read wherever the force constants are, the
  guard the removed by-hand step held. On the road
  (`tests/test_refine_raman.py`): prep recording the phases taken over and
  saying them, the force constants' SCFs counted as `--cold` would run them,
  the plan script beside the call; a launch again of a refinement's run that
  took the force constants over and planned nothing planning again, never the
  run's end alone; a stage with Raman off taking the relaxation alone; two
  refinements grouped 1, 2, 3 where two sweep stages share one job, and a
  sweep's stage after a refinement not joining it; the description's notes
  on another model, other k-points or another light, none for a refinement
  changing only its cutoff, and the switch on a first stage said; no sweep
  stage; the carried CO₂ with a refinement not prepared, the load door
  serving the table with that stage in the sweep's words and the Methods
  paragraph stating its cut (with one stage shown, the table's cut and the
  run's are one, so the end-to-end pins it), a script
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
  of no run in phases as none, unsaid, and an optical data file
  written before the gap, said missing, each frame's gap not recorded
  (`tests/test_reading_by_key.py`); each frame's gap against sisl's reading
  of the call's own `.EIG` (`tests/test_siesta_vibration_e2e.py`'s optical
  record), and read back as written, a frame with none `None`
  (`tests/spectra/test_raman.py::test_each_frames_homo_lumo_gap_is_read_back_as_written`);
  the Methods paragraph naming each stage's step and width where they differ
  (`tests/spectra/test_methods.py`).

- **Untested, said**: a refinement launched `--from` another run or `--cold`; one stopped
  part-way, its finished points in the table; a refinement queued read
  *queued*; a requeued job not planning twice; a first stage stated relaxed
  under a refinement; a junction's gap (no optical run on one in the suite);
  an `.EIG` of two spin channels or several k-points (reading engine output
  is the end-to-end's, and the suite runs none); the two columns, the notes
  and the run summary's cut drawn in a browser (the page's load checked, the
  door's answer tested); a stage listed apart in the table.

---

## 7. References

Cited by key; entries and their verification records are in
`science/references.bib`. Used here: [Gillet2013] (the Raman tensor at a
laser, complex, § 2).
