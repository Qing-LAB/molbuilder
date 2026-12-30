# The vibration record — every per-mode quantity in the file, from one module

**Role:** contract
**Domain:** engines
**Sub-document of:** [`engines/vibration.md`](?doc=engines/vibration.md) — its master, the
vibration calculation and its result file (§ 6), whose per-mode numbers
this document's module computes.
**Companions:** [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b (the theory of a mode's motion and its states);
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) (the
motion toolkit built on this record — frames from the modes — and the
generic tools, its § 9.1); [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
(the guide: computing with a result in Python, worked);
[`model/datafiles.md`](?doc=model/datafiles.md) § 9.2 (the data file's
variables); [`science/normal-modes.md`](?doc=science/normal-modes.md) § 3
(the masses, and the modes at other masses).
**Open items:** [`plans/plan.md`](?doc=plans/plan.md).

Every number a harmonic mode carries — stored in the result, or computed
when a person asks — comes from one module, `vibration`, and a script
reaches it all through one call, `postprocess.vibration` (§ 6 below).
Each is defined with its theory, and validated against it in tests
(§ 7). The theory is
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b; the rules set for the record are § 9 below.

**Where to start.** A developer reads § 2, § 3, § 4 and § 9; a person
computing with a result, § 6 (then § 3 for what each number means).

**Section numbers.** The sections are numbered 1 to 9, and the references
cited are § 10. A bare § number is this document's own; another document's
section is named with it — [`engines/vibration.md`](?doc=engines/vibration.md) § 4.5 is the one harmonic path, its § 6
the result file. A word the master's glossary defines ([`engines/vibration.md`](?doc=engines/vibration.md) § 12) keeps its
meaning here; the project's words are the README's word index
([`README.md`](?doc=README.md)) and [`science/overview.md`](?doc=science/overview.md) § 8.

## 1. What the file holds, and what is a view

The result states, per mode, what the engine gave and what [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6 derives
from it: the frequency, both eigenvector forms, the strengths, the dipole
change and, on PySCF, the polarizability change, the activity classes, the zero-point amplitude $Q_{\mathrm{zp}}$ and
displacement, each free atom's share of the motion, the largest
zero-point move, the reduced mass and force constant, and each mode's spread
and mean quanta at the modes' own temperatures (§ 3) — and, on PySCF, the
probe's node record (§ 4): the orbital and SCF energies at the nodes of each
probed mode's thermal state, the nodes and weights, the levels' average over
the state and its shift. It states the force constants the modes
were diagonalised from (`hessian_eh_per_bohr2`, [`engines/vibration.md`](?doc=engines/vibration.md) § 6.2), so the modes are
checked against them on read ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6), and the modes at other masses — an
isotope — are a view (§ 6). Beside the modes it states their
degenerate sets (`degenerate_sets`, [`engines/vibration.md`](?doc=engines/vibration.md) § 4.5), a table of their own, checked
on read against the structure and the modes; a set turned
(`with_set_turned`) and two calculations' modes aligned (`aligned_to`) are
views (§ 6).

Each per-mode quantity — its unit, its definition, where it is derived and
whether the file stores it — is § 3's table.

## 2. One module, `vibration`, built on the oscillator's mechanics

`molbuilder/vibration.py` owns **every per-mode quantity of a harmonic
mode**. One oscillator's mechanics — the zero-point amplitude, the mean
quanta and the spreads — are defined once in `molbuilder/oscillator.py`
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1),
which `vibration` builds on. `vibration` is the one module the result's
writers, the reader's check ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.7), the load, the motion toolkit, the
probe and `postprocess` ask for the rest:

- the zero-point displacement, each atom's share of the motion and its sums
  by any grouping (`motion_shares_of`, `shares_by`), the reduced mass and
  force constant, and a mode's row of spreads and quanta and its keys
  (`thermal_row`, `THERMAL_ROW_KEYS`);
- the one view a person computes with, `Vibration` and its `Mode`s
  (§ 6);
- the mode's geometry — `mode_over_atoms`, `largest_move` and the atom it
  is (`most_moving_atom`), the outermost move of a set of coordinates
  (`outermost_move_ang`) and the probe's sentence of it
  (`outer_nodes_words`), `q_for_largest_move`, `atom_moves`, `displaced`
  over one mode, `Vibration.displaced({...})` over several at once, and
  `coordinate_of`;
- a state of the generic tools assigned to a mode (`Mode.assign_state`): its draws on
  the mode's own random stream, its frames as geometries, and the weights
  of frames placed elsewhere (`weights_of_frames`);
- the molecule's motion and its snapshots (`Motion`, `Snapshots`), with a
  motion's mode selection and its table of every mode's state, its
  estimates and their parts (`ModeSelection`, `ModeTable`, `Estimate`,
  `Parts`; [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 3, § 7);
- the probe's derivations (§ 4 below);
- the modes of one frequency: each mode's partners
  (`Mode.degenerate_partners`), a set turned (`with_set_turned`), two
  calculations' modes aligned (`aligned_to`, `AlignedMode`) and each set's
  total of a strength (`degenerate_set_totals`) (§ 6);
- the Raman step — its two rules (`RAMAN_STEPS`), its shape checked
  (`raman_step_fraction`), each mode's $\delta Q$ by the rule
  (`raman_step_q`), the modes computed the rule could not take
  (`modes_the_step_could_not_take`) and the step in words
  (`raman_step_words`): [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1, and its place in the run,
  [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3;
- the words a node, a probe of an imaginary mode and a list of modes are
  said in (`node_words`, `imaginary_probe_words`, `modes_words`);
- what a straight line does to each bond — its first-order change, its
  straight-line stretch and the bond's zero-point width (`bond_stretches_of`,
  `bond_rates`, `BondStretches`; [`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ①) — over the bonds its caller
  hands it. **Which atoms are bonded is `chemistry`'s rule**
  (`chemistry.bonds_of`), found on the host where the result is read and
  given to the `Vibration` as `bonds`, so no table of radii travels beside
  a job.

The activity classes stay `spectra.activity`'s — a spectroscopic decision,
not a mechanical quantity. `vibration` travels in both bundles with numpy;
the masses it weighs by are the record's — or those `with_masses` gives
(§ 6), its modes then diagonalised again through the one harmonic path,
`spectra.normal_modes`, which travels beside it. Each quantity's name is
§ 5's; its definition, where it is derived and what it depends on, § 3's
(its key and unit in the file, [`engines/vibration.md`](?doc=engines/vibration.md) § 6.3). The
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
  record and checked on read ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6);
- **the imaginary flag** (`vibration.is_imaginary`): a mode is imaginary
  where its wavenumber is negative, $\tilde\nu < 0$ — the sign every route
  carries a frequency in, $\omega = \operatorname{sign}(\lambda)\sqrt{\lvert\lambda\rvert}$
  of the mass-weighted Hessian's eigenvalue — so a zero frequency is not
  imaginary; such a mode, like an imaginary one, has no positive frequency,
  so no zero-point amplitude and no harmonic state, refused in one wording
  for both, the mode named at its frequency — *mode 1, at -120 cm⁻¹, has
  no positive frequency (imaginary, or zero)* (§ 6). The modes' one
  assembly both routes call (`results.result_modes`, [`engines/vibration.md`](?doc=engines/vibration.md) § 4.5) asks it for
  each mode's `has_imag`; the
  result's derived values (`spectra/derived.py`, [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6) for every value
  they derive from a mode's frequency — `has_imag` checked on read, the
  real modes a strength's verdict is taken against, the zero-point values
  and the `modes_thermal` rows; the data file's reader
  (`spectra/datafile.py`) for an imaginary mode's thermal row, `null`;
  `Vibration.with_masses` for each mode at other masses (§ 6); and a
  probe's views for a mode set at another frequency (§ 4);
- **the projection of a derivative onto a mode**
  (`vibration.projected_on_mode`),
  $\partial X/\partial Q = \sum_k (\partial X/\partial R_k)\cdot L_k$:
  $\partial X/\partial R_k$ the quantity's derivative with respect to free
  atom $k$'s $x$, $y$, $z$ — a number, a vector or a tensor per coordinate —
  and $L_k$ that atom's row of the mode's canonical pattern, per amu½, so
  the change is per amu½·Å. The PySCF script asks it for the infrared
  ($d\mu/dQ$) and the Raman ($d\alpha/dQ$, [`engines/vibration.md`](?doc=engines/vibration.md) § 4.6), and the free atoms'
  infrared view for its $\partial\mu/\partial Q$ and $\partial q/\partial Q$
  from SIESTA's charges ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ②). **SIESTA's Raman is not this
  projection**: its $\partial\alpha/\partial Q$ is a central difference of
  the polarizability along the mode itself,
  $[\alpha(+\delta Q) - \alpha(-\delta Q)]/2\delta Q$, from the optical
  calls at $\pm\delta Q$ ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2).

Both rules on the carried methanol ([`engines/vibration.md`](?doc=engines/vibration.md) § 0): the sign rule at a negative, a
zero and a positive wavenumber; and the projection of a quantity known on
paper — the C–O bond's length, whose derivative is the unit vector along the
bond on C and its opposite on O — onto the C–O stretch, which gives the
bond's change per unit $Q$, $s$, the bond check states ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ①) — its
sign the mode's, which [`engines/vibration.md`](?doc=engines/vibration.md) § 4.5's rule fixes:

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
  record of § 3, their mechanics the module's ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6) — and the probe's
  rule, its record's derived values and its views (§ 4);
- a frame set's re-average asks the module's `weights_of_frames` through
  the motion toolkit's `weights_for_set`
  ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 7);
- the motion toolkit and the load door ask the outermost move at a
  state's rule, `ModeDistribution.outermost_move`; it, the probe's views
  and the PySCF script ask its one formula, `outermost_move_ang`
  ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4);
- **every other caller**: the displacement sweep
  (`spectra/displacement_sweep.py`: `DegenerateSet.of_rows`); the views
  (`spectra/infrared.py`, `spectra/raman.py`: the sets and their totals;
  the free atoms' infrared); the result's keys (`spectra/result_keys.py`:
  the probe's derived keys) and its data file (`spectra/datafile.py`: a
  thermal row's keys, the imaginary flag); the modes' one assembly both
  routes call (`spectra/results.py`, `result_modes`: the imaginary flag)
  and the reader of a result's optical citation (`spectra/results.py`);
  the PySCF script (its probe's node and imaginary-mode lines among them);
  the node counts the `frameset from-mode` command offers (`cli.py`:
  `OFFERED_NODES`, `DEFAULT_NODES`); the frame-set maker; the SIESTA Raman
  phases and the Raman step's readers — prep's count line
  (`siesta/vibration_phases.py`), the Raman view (`spectra/raman.py`), the
  Methods paragraph (`spectra/methods.py`, which names modes by
  `modes_words`, as prep's probe list does, `validation/spectra.py`); and
  the load door, `SpectraResults.vibration` and `postprocess.vibration`.

What a state means for a mode before its set is written — a frame set's
numbers, not a mode's mechanics — is the motion toolkit's
(`vibration_frames.readout`,
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6).

## 3. The per-mode record

| quantity | unit | definition | where it is derived | depends on | stored |
|---|---|---|---|---|---|
| **the force constants**, `hessian_eh_per_bohr2` (§ 9, item 3) | Eh/bohr² | [`engines/vibration.md`](?doc=engines/vibration.md) § 6.2: the free–free block of the Hessian each route handed the one harmonic path ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5) | each engine's route ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.4, § 5.5) | — | **yes**, (free atom, axis, free atom, axis) |
| frequency, `has_imag`, both eigenvectors, strengths, $d\mu/dQ$, and on PySCF $d\alpha/dQ$ | as [`engines/vibration.md`](?doc=engines/vibration.md) § 6.3 | the engine's, [`engines/vibration.md`](?doc=engines/vibration.md) § 6.4; the frequency and canonical eigenvector the force constants' at the result's masses | the one harmonic path ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5); `has_imag` by `vibration.is_imaginary` (§ 2) | the masses | yes; the modes checked against the force constants on read ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6) |
| activity classes | — | [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6 | `spectra.activity` (§ 2) | — | yes |
| **the degenerate sets**, `degenerate_sets` — the modes of one frequency, each set's mean frequency and spread | 1, cm⁻¹ | [`engines/vibration.md`](?doc=engines/vibration.md) § 4.5: the structure's operations and the modes they mix | `normal_modes.degenerate_sets`, through `spectra.derived` | the structure, its labels and masses | **yes**, a table of their own beside the modes, checked on read ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6) |
| **the zero-point amplitude** $Q_{\mathrm{zp}}$, `zero_point_amplitude_amu12_ang`, and **displacement** $u_{\mathrm{zp}}$, `zero_point_displacement_ang` | amu½·Å, Å | $Q_{\mathrm{zp}} = \sqrt{\hbar/2\omega}$ — $\sqrt{\texttt{ZERO\_POINT\_Q2\_AMU\_ANG2\_CM1}/\tilde\nu}$, the constant 16.858 amu·Å²·cm⁻¹ derived in `constants.py` from the two constants the wavenumber conversion uses plus the Bohr radius ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b.1); $u_{\mathrm{zp}} = Q_{\mathrm{zp}}\,L_{\mathrm{canonical}}$, the displacement of every free atom at one zero-point amplitude ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b.2) — a transport calculation moves the structure along a frame set's frames instead ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5); the thermal spread is this times $\sqrt{\coth(\hbar\omega/2k_BT)}$ ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5; drawn, [`web/spectra.md`](?doc=web/spectra.md) § 4.1). `null` for an imaginary mode, which has no amplitude | `oscillator.zero_point_amplitude_amu12_ang`, `vibration.zero_point_displacement_ang`, written by both engines through one function | — | yes, derived and checked on read |
| **each free atom's share of the motion**, `motion_share`, per atom, and its sums by element, label or region | 1 | $m_A\lvert L_A\rvert^2/\sum_B m_B\lvert L_B\rvert^2$, the canonical form's sum being 1, one per free atom in the free list's order; per atom, so the shares by element, by species label and by region are its sums, on request (§ 6), each atom's element its species label's name (`Structure.chemical_symbols`), which prep has made an element | `vibration.motion_shares_of`, written by both engines; the element shares summed at load | — | **yes** per atom, (mode, free_atom), derived and checked on read |
| **largest zero-point move**, `largest_zero_point_move_ang` | Å | $\max_A\lvert u_{\mathrm{zp},A}\rvert$, at $Q_{\mathrm{zp}}$: the length of the atom's move that is longest; for an imaginary mode `null` in the JSON (whose writer refuses a number that is not finite) and NaN in the data file, as $Q_{\mathrm{zp}}$ is | `vibration.largest_zero_point_move_ang`, written by both engines; the page's *Write frame set…* dialog reads it | — | **yes**, derived and checked |
| **reduced mass** `reduced_mass_amu` and **force constant** `force_constant_mdyn_per_ang` | amu, mdyn/Å | $\mu = 1/\sum_A\lvert L_A\rvert^2$ over the canonical form and $k = \mu\lvert\omega\rvert^2$, by Gaussian's convention [Ochterski1999] — what Gaussian prints beside every frequency, so a person compares with it directly: $5.8918\times10^{-7}$ mdyn/Å per amu·cm⁻². For H₂'s stretch $\mu$ is 1.008 amu, the atom's own mass, by this convention, and $k$ twice the bond's spring constant. An imaginary mode's $k$ is positive, $\mu\lvert\omega\rvert^2$, as Gaussian prints it (a transition state's Gaussian 16 log among GoodVibes' examples: +0.3210 mdyn/Å at −426.41 cm⁻¹, $\mu$ 2.9965 amu), `has_imag` saying the mode is imaginary; both `null` for a mode with no motion (every row zero), which has neither | `vibration.reduced_mass_amu`, `vibration.force_constant_mdyn_per_ang`, written by both engines through one function | — | **yes**, derived and checked |
| **spread** `thermal_spread_amu12_ang` and **mean quanta** `mean_quanta` | amu½·Å, 1 | $\sigma(T) = Q_{\mathrm{zp}}\sqrt{\coth(\hbar\omega/2k_BT)}$ and $n(T)$ ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2, § 2a); an imaginary mode's `null` in the JSON and NaN in the data file — a state it does not have | `vibration.thermal_row`, written by both engines; `vibration`, at load, for the temperature the tab asks | **the modes' temperatures** — the list [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6 states (0 K and the low ones, then the thermochemistry's grid, and the record's temperature); a file keeps its own list | **yes**, (mode, temperature), at the modes' own temperatures; at another, no — a view |
| the distribution of a mode's coordinate in any state — a chain of steps or a distribution assigned to the mode — its moments and frames | — | [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b | `vibration.Mode.assign_state` on the generic tools ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2), asked through `postprocess.vibration` (§ 6) | the person's choice | **no** — a view asked with its inputs, derived by the same module |
| each atom's move for a mode coordinate the person gives | Å | [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b | `vibration.Mode.displacement`, and the coordinate back (`coordinate`), through `postprocess.vibration` (§ 6) | the person's choice | **no** — a view |
| a frame set's outermost move for a rule, in any state; the probe's at its nodes | Å | $\lvert q_{\mathrm{out}}\rvert\max_A\lvert L_A\rvert$ (§ 2; [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4) | `vibration.outermost_move_ang` (its one formula; `ModeDistribution.outermost_move` at a state's own rule, `Probe.largest_move_ang` at the nodes), asked by the motion toolkit (`vibration_frames.outermost_move_of`), the load door's readout for a state (`vibration_frames.readout`) and the PySCF script as it probes | the state, or the probe's nodes | in the frame set's own record only — the motion toolkit's view ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4) |
| the free atoms' infrared at a direction; the Raman at a laser | — | [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2 | `spectra.infrared`, `spectra.raman` | the person's choice | **no** — views asked with their inputs |
| every row above at other masses — the modes, $Q_{\mathrm{zp}}$, $u_{\mathrm{zp}}$, the shares, the largest move, the reduced mass and force constant, the spreads and quanta | as above | the one harmonic path on the force constants at the masses given, each row then by its own definition (§ 6) | `Vibration.with_masses`, the one harmonic path ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5) on the result's force constants | the masses a person gives | **no** — a view, `v.with_masses`; the force constants it is diagonalised from are stored; the probe's record stays the run's modes' (§ 6) |
| the probe's node energies, nodes, weights, average and shift, each orbital's match (§ 4) | — | § 4 | `vibration.probe_rule`, `vibration.probe_average`, written by the PySCF deck through `spectra.derived` | the probe's state | **yes**, PySCF, the probed modes, checked on read; the average and shift blank beside `degenerate` or `reordered` |
| the probe's marks — `degenerate`, `reordered`, `noise` — a decision, its rule part of the file's definition | — | § 4, *The marks* | `vibration.probe_marks`, written by the PySCF deck through `spectra.derived` | the probe's record | **yes**, checked on read |
| the probe's slope $\partial\varepsilon/\partial Q$, the coupling $g_\nu$, the Huang–Rhys factor $S$, the even part's share, the harmonicity, the noise ratio, the gap and its shift, the largest move at the outer nodes, each bond's straight-line stretch at the outer nodes; the average and shift as a level's, blank beside a mark that says they are not | — | § 4, *The numbers* | `vibration.Probe` (`m.probe`, § 6), served by the load door (`modes[].probe`) but each bond's straight-line stretch — the load serves no bond's numbers, the bond check's line in the probe's `said` | the probe's record | **no** — views |
| the bonds a mode can move (the vibration's bond rule, `chemistry.bonds_of`), each bond's change per unit $Q$ ($s$) and its zero-point width; at a frame or a node, each bond's change split into its first-order part and its straight-line stretch, and the sentence where a straight-line stretch exceeds its bond's width | Å, Å per amu½·Å | [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4.1 ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ①) | `vibration` — `Vibration.bonds`, `bond_zero_point_widths_ang`, `bond_stretches_of` (the one per-bond rule) and `bond_rates` (its first-order part), `BondStretches`; asked by a mode's own set, a snapshot set, the probe, the motion toolkit's readout and writer ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4.1) — a script's numbers; the load serves the lines, never the numbers (the user, 2026-12-02) | the structure's bonds | **no** — views |

A derived value is written beside what it comes from and checked on read,
as [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6 rules.

## 4. The probe, at the nodes of each mode's thermal state

**One rule places the nodes — the rule a mode's own frame set is written
by**: the probe computes at the Gauss–Hermite nodes of the mode's thermal
state at the temperature the person states, `probe_temperature_K` — three
by default, five or seven on request, `probe_nodes` (the counts a mode's
frame set offers too, one list: `vibration.OFFERED_NODES`) — the same nodes
a mode's own thermal frame set is written at ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ③), never a fixed
window of push lengths. The rule is
`vibration.probe_rule(frequency_cm1, state, nodes)`:
the state (`oscillator_state.thermal(temperature_k=T)`) placed on the
oscillator of the mode's frequency, its distribution of $Q$ in amu½·Å,
its Gauss rule made exactly symmetric and put in the set's order —
$(0, +q_1, -q_1, +q_2, -q_2, \dots)$, node 0 the equilibrium — as a mode's
own frame set's (`ModeDistribution.frames`). A message counts the nodes
from 1, so the equilibrium is *node 1 of 3*. Each node's geometry is the one
displacement rule's, $R_0 + Q\,L$ (`vibration.displaced`, a held atom's row
zero). Each mode is pushed by its own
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
0.0575 Å*. Where a soft mode's nodes leave a straight line is said (why:
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.6, *The straight line at the nodes*). **Each bond's change at the nodes is stated** by
the bond check of [`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ① (`p.bond_stretches`; the check is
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
recorded as failed and said**, and the other nodes and modes go on ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.8):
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
| the mode's harmonicity | $\bigl(\sum_j w_j E_j - E_0\bigr)/(\tfrac12\omega^2\sigma^2)$, $\sigma^2 = \sum_j w_jQ_j^2$ — 1 for a harmonic mode where the probe's SCF is the Hessian's own model, which it is not on the reduced route (its Hessian taken without density fitting, [`engines/vibration.md`](?doc=engines/vibration.md) § 4.4) | 1 |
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
of the file's definition**, as the activity class's is ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6). The noise
ratio, the share and the harmonicity are information, never a refusal or a
fixed range.

**What the record holds** (§ 9, item 5): what the weights alone give — the
state, the nodes and their weights, the energies at the nodes, each
orbital's match, $\langle\varepsilon\rangle$ and its shift, the marks and the
two tolerances. The nodes and the weights (from the frequency, the state
and the node count), the average, the shift and the marks are derived —
written beside what they come from by the one derivation
(`spectra.derived`, which asks `vibration`) and checked on read ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6). The
slope, $g_\nu$, $S$, the even part's share, the harmonicity, the noise ratio,
the gap and its shift and the largest move are derived *across* the nodes,
so they are views (`m.probe`, § 6), computed on request with the marks
above: a number derived across the nodes, stored beside the measured ones,
would read as one of them and mislead
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 8). The page shows them as the load derives them.

**A probed mode at another frequency keeps the run's nodes.** A mode set
at a measured frequency (`m.with_frequency(f)`) or a scaled one
(`v.with_frequency_scale(f)`) has its probe still, and the views take the
result's own frequency — the one the nodes were placed by: its magnitude
for $Q_{\mathrm{zp}}$, $\hbar\omega$ and the coupling, its sign for the
imaginary flag (`vibration.is_imaginary`, § 2) — so a mode the run
found imaginary stays without a coupling at any frequency it is set to.

**Another temperature, after the run** (§ 9, item 6):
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

**On the carried methanol** ([`engines/vibration.md`](?doc=engines/vibration.md) § 0), every mode probed at 300 K with three
nodes: the C–O stretch's nodes and weights; its HOMO's average, shift and
slope, the coupling and the Huang–Rhys factor (the slope's and the
coupling's sign the mode's, which [`engines/vibration.md`](?doc=engines/vibration.md) § 4.5's rule fixes); a harmonicity near 1 and two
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
>>> at_600_k = p.at(temperature_k=600.0)     # the same node energies, weighted for 600 K
>>> [round(float(w), 4) for w in at_600_k.weights], at_600_k.said[0]
([0.6201, 0.1899, 0.1899], "10.5 % of the state's motion lies beyond the outermost nodes (q from -0.2147 to +0.2147 amu½·Å), averaged by values the nodes never computed")
>>> t = v.mode(1).probe                      # the soft torsion turning the hydroxyl H
>>> round(t.harmonicity, 2), t.said[1]
(4.79, "the straight-line move of mode 1 stretches O–H (atom indices 1 (O), 5 (H)) by 0.0929 Å beyond its first-order change at node 2 of 3, 1.36 times that bond's zero-point width (0.0682 Å): more than that width, so the nodes leave the harmonic picture there, in 2 of 3 nodes")
```

## 5. The data files and the reader

The JSON's keys are [`engines/vibration.md`](?doc=engines/vibration.md) § 6.2 and § 6.3's. The data file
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
(§ 4): in the JSON `electronic_structure.{state, q_amu12_ang, weights,
mo_energies_eh, scf_energies_eh, orbital_match, homo_index_in_window,
average_eh, shift_eh, marks, scf_conv_tol, scf_conv_tol_grad}` — `state` the
state's record (`ModeDistribution.to_record`'s shape: the chain, its
temperature and where it came from), the nodes and weights in the set's
order, the energies and matches by node, then orbital, node 0 the
equilibrium's, a failed node's rows `null`; the average, the shift and the
marks one per orbital of the window, a mark `null` where none holds — and in
`/modes/electronic_structure` a `node` axis beside `probed_mode` and
`window`, the state as JSON text per probed mode. The reader refuses a stored
derived value that disagrees with its derivation ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.7). **The writer refuses a mode,
probe or `modes_thermal` key it has no variable for** ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.10, part 5).

## 6. Reading it, and computing with it — `postprocess.vibration`

**This section owns the record-level API** — what `v = vibration(path)`
and each of its modes answer. What the motion toolkit adds on top — a
mode's state and its frames (`m.assign_state`), the molecule's motion and its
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
record's (§ 9, item 6).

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
    assign_state(chain_or_distribution) ModeDistribution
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
    view the state of every mode, mode_table
    assign_state(modes, state) Motion
    sample(n, seed) Snapshots
  }
  class Snapshots {
    view q_amu12_ang, positions_ang, weights
    more_snapshots(n) Snapshots
    standard_error(values)
    parts(values)
  }
  Vibration "1" *-- "many" Mode
  Mode --> Probe : probe, PySCF
  Mode --> ModeDistribution : assign_state
  Mode --> BondStretches : bond_stretches
  Probe --> BondStretches : at its nodes
  Vibration --> Motion : motion
  Motion --> Snapshots : sample
```

*stored* — the result states it (and the reader has checked it against its
derivation, [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6); *view* — computed when asked, never written; *read* —
filled by the read itself. The arrows are the calls that give one object
from another.

**What `v` answers** — a `vibration.Vibration`:

| attribute or call | what | from |
|---|---|---|
| `v.modes`, `v.mode(n)` | each mode, a `Mode` (below). `v.modes` is a Python list, counted from 0 — `v.modes[6]` is mode 7; every call takes a mode by its number, counted from 1 (`v.mode(7)`); atoms are counted from 0 everywhere | the result's modes ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.3) |
| `v.free_atom_idxs`, `v.masses_amu`, `v.element_symbols`, `v.positions_ang`, `v.species_labels`, `v.regions`, `v.mode_temperatures_k` | what every mode shares: the free atoms; every atom's mass, element (its species label's name, `Structure.chemical_symbols`) and position at the geometry the modes were taken at; the labels and regions as written; the temperatures the file states its spreads at. A mode reaches each through its vibration (`m.masses_amu`, …) | the result's `equilibrium.masses_amu` — or the masses `with_masses` gave — its structure, its `modes_thermal` |
| `v.structure` | the geometry the modes were taken at, in the user order, its labels, held atoms and box | the result's `structure` ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.10, part 1) |
| `v.record_temperature_k` | the record's temperature, which every call given none takes, saying so ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2's table) | `thermo.temperature_K` |
| `v.hessian_eh_per_bohr2`, `v.engine_axis_kinds`, `v.engine_cell_ang` | the force constants the result stores, `(n_free, 3, n_free, 3)` in Eh/bohr² — `None` only for a vibration built by hand without them — the axes its engine computed on (a cluster's for PySCF) and the box where one of them repeats: what `with_masses` diagonalises with | the result's `hessian_eh_per_bohr2` ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.2); the reader's one answer of the axes and the box, `spectra.results.computed_on` |
| `v.result_masses_amu`, `v.masses_given_amu`, `v.mass_source` | the masses the result states; the atoms whose mass is not the result's, each with its mass in amu (`{}` at the result's own); the masses in words, a frame set's `mass_source` row | the result; `with_masses` |
| `v.bonds`, `v.bond_images_ang`, `v.bond_zero_point_widths_ang` | the bonds a mode can move, `(a, b)` atom indices from 0, $a < b$, by the vibration's bond rule ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ①); the translation of $b$'s image each reaches, zero inside the cell; each bond's zero-point width. `None` on a `Vibration` built by hand without them, every bond call then refused by name | the result's reader, on the host |
| what the mode selection's activity step reads | the result's infrared and Raman strengths, asked at the step with its settings — which, for each engine and channel, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 3.1 (`select`) states — handed to the `Vibration` by the result's reader, which a folder's read and a result file's both pass, as `v.bonds` is; none on a vibration at other masses, turned or aligned, the step then refused by name | the result's reader, on the host (`SpectraResults.vibration`) |
| `v.read_path`, `v.result_sha256`, `v.run`, `v.relaxation_calculation`, `v.relaxation_said`, `v.said` | where the vibration was read from: the path as given, the result JSON's sha256, the run's folder and frame 0's relaxation record, and which run a folder named was read as, said — each field's meaning is [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1's, *What `v` knows*. A view of the same read — `with_frequency_scale`, `with_masses` — keeps them all, `said` too: it is the same path read | the read, and the motion toolkit's run door where a folder was read |
| `v.mode(n)` | mode `n`, by its number, `index_1based` — an integer, Python's or numpy's: `v.mode(3.0)`, a truth value or a text is refused by name, never read as mode 3 ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1, *Four facts*) | — |
| `v.displaced({n: q, …})` | every atom at $\mathbf R^0 + \sum_k Q_k\mathbf L_k$, the one displacement rule (§ 2); each $Q$ a number, a truth value, a text or NaN refused by name | — |
| `v.with_frequency_scale(f)` | every mode at $f$ × its frequency, its pattern kept, its unscaled frequency kept beside it (`m.result_frequency_cm1`), the factor stated (`v.frequency_scale`); scales compound; $f$ a positive number — a truth value or a text refused by name | [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b.1 |
| `v.with_masses({atom: mass})` | the modes at other masses — the manual below | the stored force constants |
| `v.degenerate_sets` | the modes of one frequency, each set a `DegenerateSet` — its modes' numbers (`modes`), its mean frequency (`frequency_cm1`) and its spread (`spread_cm1`), and its modes' places in `v.modes` (`positions`, mode $k$ at $k-1$); `()` where the structure has no set ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5). The vibration keeps the sets as diagonalised (`diagonalised_sets`, what `SpectraResults.vibration` builds it with) and, where a turn or an alignment made its modes, the modes as diagonalised with each mode's coefficients on them (`combination`), and numbers the sets as its own modes | the result's `degenerate_sets` ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.2); at other masses, the rule run again on the new modes |
| `v.with_set_turned(modes, rotation)` | the vibration with a set's modes turned among themselves — the manual below | the stored modes |
| `v.aligned_to(reference)`, `v.alignment` | this vibration's modes put in another's order and turned onto its modes, and per mode where it came from and its overlaps (`AlignedMode`) — the manual below | the two vibrations' modes |
| `v.mode_coefficients` | each mode's coefficients on the modes as diagonalised — a row per mode, a column per mode as diagonalised; the identity where nothing was turned or aligned (the manual of `with_set_turned` below) | the turns and the alignment made |
| `v.motion(…)`, `v.mode_selection()` | the molecule's motion and its snapshots | [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 3 |

**What a mode answers** — a `vibration.Mode`:

| attribute or call | what |
|---|---|
| `m.index_1based`, `m.frequency_cm1`, `m.has_imag` | its number, its frequency (scaled, where its vibration is), whether it is imaginary (§ 2) |
| `m.eigenvector_canonical_per_amu12`, `m.eigenvector_canonical_over_atoms_per_amu12` | its canonical pattern, a row per free atom ($\sum_A m_A\lvert\mathbf L_A\rvert^2 = 1$); the same over every atom, held rows zero |
| `m.zero_point_amplitude_amu12_ang`, `m.zero_point_displacement_ang`, `m.largest_zero_point_move_ang` | $Q_{\mathrm{zp}} = \sqrt{\hbar/2\omega}$; each free atom's move at $Q_{\mathrm{zp}}$; the longest of those moves — `None` for an imaginary mode |
| `m.motion_share`, `m.motion_shares(by="element" \| "label" \| "region")` | each free atom's share of the motion; their sums by element, by species label or by region label as written (largest first, a group holding no free atom left out; regions may overlap, so their sums may add to more than 1; `{}` for a mode with no motion, and by region for a structure with no region labels) |
| `m.reduced_mass_amu`, `m.force_constant_mdyn_per_ang` | Gaussian's reduced mass and force constant (§ 3); `None` for a mode with no motion |
| `m.thermal` | `{temperature_k, thermal_spread_amu12_ang, mean_quanta}` over the temperatures the file states |
| `m.displacement(q)`, `m.displacement(zero_point_amplitudes=x)`, `m.displaced(…)`, `m.coordinate(moves)` | each atom's move, $\mathbf u_A = Q\,\mathbf L_A$, at the coordinate $q$ (amu½·Å) or at $x$ times $Q_{\mathrm{zp}}$, either a number (a truth value, a text or NaN refused by name); the geometry there; and the coordinate a set of moves gives back, $Q = \sum_A m_A\mathbf L_A\cdot\mathbf u_A$ |
| `m.bond_change_per_q_per_amu12`, `m.bond_stretches(q)` | each bond's change per unit $Q$, $s$; each bond at the coordinate `q` (one number or a list, a frame each), split into its first-order part and its straight-line stretch, and said ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4.1) |
| `m.probe` | a probed mode's probe, a `vibration.Probe` — the record's values by their names and the views across its nodes (§ 4); `None` for a mode the run did not probe |
| `m.degenerate_partners` | the other modes of its degenerate set, by their numbers; `()` for a mode of no set |
| `m.oscillator`, `m.with_frequency(cm1)`, `m.assign_state(chain_or_distribution)` | its oscillator; the mode at another frequency, $Q_{\mathrm{zp}}$ and every spread with it, its probe at the run's own (§ 4); a state assigned to the mode ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2). A mode of no positive frequency — imaginary, or at 0 cm⁻¹ — has no oscillator, no state and no zero-point amplitude, refused as *mode 1, at -120 cm⁻¹, has no positive frequency (imaginary, or zero): it has no harmonic state* |

A mode's `motion_share` and `zero_point_displacement_ang` are over its free
atoms, as the record's ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.3); its moves are every atom's.

**On the carried methanol** ([`engines/vibration.md`](?doc=engines/vibration.md) § 0) — the record's values of the C–O stretch;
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
>>> s = m.assign_state(states.thermal(temperature_k=300.0))   # the mode's state: a distribution of Q
>>> round(s.spread_amu12_ang, 4), s.words
(0.124, 'thermal at 300 K (0.00495 mean quanta)')
>>> f = s.frames(nodes=3)                         # the state's own frames, for averaging over it
>>> [round(float(q), 4) for q in f.q_amu12_ang[:, 0]], [round(float(w), 4) for w in f.weights], f.positions_ang.shape
([0.0, 0.2147, -0.2147], [0.6667, 0.1667, 0.1667], (3, 6, 3))
>>> round(s.outermost_move(3), 4)                 # how far its outer frames move the atom that moves most, Å
0.0575
>>> cold = m.assign_state(states.thermal(temperature_k=77.0)).weights_at(f.q_amu12_ang[:, 0])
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
>>> motion = v.motion(states.thermal(temperature_k=300.0), modes=v.mode_selection().select_wavenumber(500.0))
>>> snaps = motion.sample(64, seed=1, antithetic=True)
>>> snaps.q_amu12_ang.shape, float(snaps.weights[0]), float(snaps.weights[1])   # frame 0 the geometry, weight 0
((65, 11), 0.0, 0.015625)
```

### `v.with_masses(masses)` — the modes at other masses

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
[NISTAtomicWeights], and
the standard atomic weight the result states for hydrogen 1.008.

**Its equation** — the one harmonic path's ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5) at the new masses $m'$:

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
the same motions as the run's, built from the geometry alone ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5),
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
                  # every other atom held (engines/vibration.md § 4.5); cell: v.engine_cell_ang (the reader's box, None
                  # where no axis repeats)
        ν = normal_modes.frequencies_cm1(λ)                                   # engines/vibration.md § 4.5's conversion
        modes = mode k + 1: its pattern L_k, its frequency ν_k, imaginary where ν_k < 0
                (vibration.is_imaginary), no probe
        sets  = normal_modes.degenerate_sets(L, m', v.positions_ang, held, v.engine_axis_kinds, cell,
                                             species=v.species_labels)      # engines/vibration.md § 4.5: an isotope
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
  on them ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5) — an isotope breaks the symmetry it breaks: methane with
  one deuterium keeps a pair where it had a triple.

Each mode's frequency, pattern, $Q_{\mathrm{zp}}$, $u_{\mathrm{zp}}$,
shares of the motion, largest zero-point move, reduced mass and force
constant, spreads and quanta at the modes' temperatures, and each bond's
change and width are the new modes', by the definitions of § 3.
Gaussian's per-mode force constant $\mu\omega^2$ (§ 3) follows the
masses as its reduced mass and frequency do (methanol's O–H stretch,
9.1906 mdyn/Å at 1.0668 amu; CH₃OD's O–D stretch, 10.2034 mdyn/Å at
2.2342 amu), while the block, the molecule's own force constants, is the
same for both. Every call of `m` and `v` above works on it, `motion`,
`assign_state` and the frame-set writer among them.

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
  is [`engines/vibration.md`](?doc=engines/vibration.md) § 4.5's rule, from its own components, so the isotopologue may state a
  motion the other way: the carried methanol's C–O stretch, with ¹³C, at
  overlap −0.98 with the result's; a signed number is compared across
  masses as [`engines/vibration.md`](?doc=engines/vibration.md) § 4.5 says (*What it fixes, and what it does not*). Within a
  degenerate set the turn among the set is the eigensolver's, as for any
  diagonalisation.

**No strength and no
thermochemistry at other masses**
(§ 9, item 3): the infrared and Raman strengths and the thermochemistry are
the result's, at its own masses. A `Vibration` holds no thermochemistry;
as read, it knows its result's strengths, which the mode selection's
activity step keeps modes by
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 3.1);
one at other masses, or with its modes turned or aligned, holds none, and
that step is refused on it. The views `infrared_view` and `raman_view` take
the result as it was run.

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

**Example** — the carried runs ([`engines/vibration.md`](?doc=engines/vibration.md) § 0) and their isotopologues: CH₃OD, the
hydroxyl hydrogen made deuterium — its O–D stretch now mode 9, at
0.7281 of the O–H stretch's frequency, against the two-body estimate
$\sqrt{\mu_{\mathrm{OH}}/\mu_{\mathrm{OD}}} = 0.7281$, and no probe on
any mode; the CO₂ with both oxygens ¹⁸O, every mode at exactly
$\sqrt{15.999/17.99916}$ of its own, since only the oxygens move; the held
carbon made ¹³C, which moves no mode; and a mass that is not a number
refused (the deuterium atom's mass, 2.01410177812 amu, and ¹⁸O's,
17.99915961286 amu [NISTAtomicWeights]):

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

### `v.with_set_turned(modes, rotation)` — a degenerate set turned

**What it is.** Within a degenerate set ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5; why modes share a frequency and any turn of a set is as good, [`science/normal-modes.md`](?doc=science/normal-modes.md) § 3.2b) every turn of the set is
as much its modes as the one the eigensolver returned. A person who needs
a particular one — the member that carries a field's whole response, a
photon on one combination, the members a symmetry adapts — turns the set:
the vibration with the set's modes replaced by the combinations given. A
view, as `with_masses` is: nothing is written, and every call of `m` and
`v` works on it — `motion`, `assign_state`, a photon on one member, the frames and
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
its pattern and frequency the new mode's (§ 3).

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
they split far beyond the noise ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5's 3 % spring), an average of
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
PySCF with Raman, [`engines/vibration.md`](?doc=engines/vibration.md) § 6.3), or SIESTA's per-mode changes along its light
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
assigned to the very combination it moved. It does not carry the probe of a
turned mode: its nodes were placed along the run's own mode (`m.probe` is
`None`), the set's untouched modes keeping theirs.

**Example** — the carried CO₂'s bend pair turned toward a light along x,
from the free atoms' infrared along x ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ②), each bend's dipole change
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

### `v.aligned_to(reference)` — two calculations' modes, one by one

**What it is.** Two calculations of one structure — another isotope,
another method, another displacement step — number their modes by
frequency, state each by [`engines/vibration.md`](?doc=engines/vibration.md) § 4.5's sign rule from its own components, and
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
from it reads back assigned to the aligned mode, as a turned set's does. The
displacement sweep's matching ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.9) is step 1 and its overlaps step 3's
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

**Example** — the ¹³C methanol of § 6's `with_masses` (row A9 of
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6.1's table) aligned
to the result: its C–O stretch, mode 3, comes from its own mode 3 turned over, and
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

## 7. How it is validated

Every test's expected numbers come from the science, never from molbuilder's
own constants. Where a test checks two of molbuilder's answers against each
other, it holds them to the relation the science or this contract states
between them — Mehler's sum and the hot limit
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.3), or the record's temperature (§ 9, item 6). The expected numbers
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
    frames or nodes at one position in their own words
    (`test_frames_at_one_position_are_refused_in_their_own_words`,
    [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1)
    — and numpy's numbers taken at every door
    (`test_a_value_a_vibrations_calls_cannot_take_is_refused_by_name`,
    `test_a_number_numpy_holds_is_taken_at_every_door`); `v.said` — which
    run a folder was read as — kept by the views of that read
    (`test_what_reading_a_vibration_said_is_kept_by_its_views`);
  - the bond check ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ①) on a hydroxyl hydrogen free on a held oxygen,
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

**The force constants and the modes at other masses** (§ 9, item 3) — each
expectation from the science and the masses NIST lists [NISTAtomicWeights], never from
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
  $\sqrt{m/m'}$ (§ 6's example) — the masses set by the user's index on
  the user's atoms, on a real engine's block; a tilted H₂ in a
  cell repeating along z, nothing held: its result reads with the cell's
  axes and box (the three slides and the turn about z removed), and both
  atoms deuterium scale both modes by one root;
- `tests/test_vibration_frames.py`
  ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5):
  - a mode's own set written from `v.with_masses(...)` states the atoms and
    masses in `mass_source` and its mass channel; read back with the run's
    vibration, it is assigned to the mode at the set's masses, its frequency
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
    read back assigned to the motion it moved, its sets numbered as the
    written vibration's modes; a set of the modes as diagonalised read
    with a turned vibration assigned to the mode it moved.

**The modes of one frequency** ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5; § 6 here) — on the suite's pyramid of
springs and the carried runs, each seen failing on the code before the
change, or on a mutant of it. The rule's own tests — the sets the
structure's symmetry makes, a structure in a cell, the reader's refusals and
the atom map, the sweep's matching, the data file's set table, the outside
check of the polarizability change and the displacement sweep on a real
CO₂ — are [`engines/vibration.md`](?doc=engines/vibration.md) § 10's. The tests of this document's calls on a set
(`tests/spectra/test_normal_modes.py`, no engine):

- **a set turned**, by coefficients or a rotation: orthonormal, in the
  set's span, at the set's frequency, its spread the calculation's, the rest
  untouched, a turn and a scale in either order, other masses starting
  afresh, an alignment dropped, and two turns the one turn by their product
  — coefficients, patterns and frequencies
  (`::test_a_set_turned_is_the_same_set_at_its_frequency`); each turn that
  is none refused by name, a row each
  (`::test_a_turn_that_is_no_turn_of_a_set_is_refused`);
- **two calculations aligned**: a turned and flipped copy aligned back
  whole, and the deuterated pyramid aligned to it by sign alone, each of its
  pairs met within its span
  (`::test_two_calculations_are_aligned_mode_for_mode`); an alignment to no
  like vibration refused, and each other refusal a row
  (`::test_an_alignment_to_no_like_vibration_is_refused`);
- **a set's total** of a squared strength its members' sum, the same in
  every turn where each member's is the turn's
  (`::test_a_sets_total_is_the_same_in_every_turn`), and the totals' wrong
  arguments each refused by name
  (`::test_totals_given_wrongly_are_refused_by_name`);
- **a mode's unscaled frequency**: a mode set apart in a turned vibration's
  motion at a scale, its unscaled frequency said as the result's or as its
  combination's, by its own coefficients
  (`::test_a_modes_unscaled_frequency_is_said_as_whose_it_is`).

## 8. Where each part is documented

| part | its home | pointed to from |
|---|---|---|
| the theory of a mode's motion, its states and their frames | [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b, § 5 | this document |
| the result file — each key, its unit and its check | [`engines/vibration.md`](?doc=engines/vibration.md) § 6.2–§ 6.6; the data file's variables, [`model/datafiles.md`](?doc=model/datafiles.md) § 9.2 | [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1 |
| each per-mode quantity — its definition, where it is derived, whether it is stored | § 3 here | [`engines/vibration.md`](?doc=engines/vibration.md) § 6.3 |
| the probe — the phase, its settings and its Methods sentence | [`engines/vibration.md`](?doc=engines/vibration.md) § 4.8, § 3.1 and § 4.10; its record and views, § 4 here; what its numbers mean, [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5.6 | [`web/spectra.md`](?doc=web/spectra.md) § 3.1 |
| the force constants and the modes at other masses | [`engines/vibration.md`](?doc=engines/vibration.md) § 4.5, § 5.5, § 6.1–§ 6.6; § 6 here; the science, [`science/normal-modes.md`](?doc=science/normal-modes.md) § 3.2a | [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1, § 5 |
| the vibration a script computes with — `v`, its modes, the probe, the bonds, `with_masses` | § 6 here | [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1; the guide, [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) |
| a mode's states, its frames, the motion, its snapshots, frame sets | [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2–§ 7 | [`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ③ |
| the bond check | [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4.1; its derivation, [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b.6 | [`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ①; § 4 here |
| the activity rule and the share | [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6 | [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) § 3.2b; [`web/spectra.md`](?doc=web/spectra.md) § 2.1, § 3; the mode selection's `select`, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 3.1 |
| the Raman step | [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1; what each rule pushes, [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) § 3.2b | [`engines/vibration.md`](?doc=engines/vibration.md) § 3.1, § 5.3; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2 |
| the Raman at a laser, and the export | [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2; the files, [`model/datafiles.md`](?doc=model/datafiles.md) § 9.3–§ 9.5 | [`web/spectra.md`](?doc=web/spectra.md) § 3.3 |
| the page | [`web/spectra.md`](?doc=web/spectra.md) | — |

## 9. The rules for the record

Six rules, cited by number from the code and the tests:

1. **An older probe's item is no item** — how a template written before
   2.89.0 that states `displacement_amplitude_ang` is read is [`engines/vibration.md`](?doc=engines/vibration.md) § 4.8's
   (*The probe's retired items*).
2. **A frame set states each frame's weight, and its maker's rows say what
   motion the weights stand for** ([`model/structure.md`](?doc=model/structure.md)
   § 2.2f) — the transport calculation is the same whatever the motion. A
   mode's own set may be of any state, each written by that state's own
   rule (`frameset from-mode` and *Write frame set…*), and snapshots move
   every mode at once ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
   § 3, § 4, § 6); the probe takes the same nodes (§ 4).
3. **Isotopes: the force constants are stored, the modes at other masses
   are a view.** The result stores the force constants over the free atoms,
   on both engines, and `with_masses` recomputes the modes, $Q_{\mathrm{zp}}$
   and every per-mode quantity at the masses given (§ 6). **No strength and no thermochemistry at other
   masses** — none of them would be right without computing them again: an
   infrared or Raman strength and the thermochemistry are the result's, at
   its own masses. The block is $(3N_{\mathrm{free}})^2$ numbers: 81 for a free
   water, 3.3 KB of the JSON; 90,000 for 100 free atoms, 3.5 MB, beside the
   10.7 MB the modes' own arrays take there.
4. **SIESTA's Raman step is a choice, stated wherever it is read, and
   SIESTA's Raman takes PySCF's verdict rule.** The two rules of the step,
   and why there are two, are [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1 (*Why two rules*); why a
   mode's verdict is a share of the strongest and not a fixed strength,
   [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
   § 3.2b; the verdict's rule and its default share, [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6 (*Why a
   ten-thousandth*).
5. **The probe's record holds what the weights alone give** — the energies
   at the nodes, the nodes, the weights, $\langle\varepsilon\rangle$ and its
   shift — and the slope, $g_\nu$, $S$, the even part's share and the
   harmonicity are views, computed on request with a degenerate or crossing
   level said; the page shows them as the load computes them (§ 4).
6. **Every temperature is explicit** — a setting, changed after the run
   where it can be, and where a call is given none, the stored temperature
   is used and said: the probe's temperature is an item of its
   own ([`engines/vibration.md`](?doc=engines/vibration.md) § 3.1); every temperature the API takes is used where given, and
   where not given the record's temperature is, said so — which call takes
   it is [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
   § 2's table; the probe's node energies are weighted again for another
   temperature within the nodes' reach, the API saying so beyond it (§ 4).

---

## 10. References

Cited by key; entries and their verification records are in
`science/references.bib`. Used here: [Ochterski1999] (the reduced mass and
force constant by Gaussian's convention, § 3) and [NISTAtomicWeights]
(NIST's *Atomic Weights and Isotopic Compositions*, read 2026-11-28: the
isotope masses of § 6's `with_masses` and of § 7's tests).
