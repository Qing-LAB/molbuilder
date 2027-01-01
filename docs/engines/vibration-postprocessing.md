# Post-processing a vibration

**Role:** guide
**Domain:** engines
**Companions:** [`engines/vibration.md`](?doc=engines/vibration.md) — the
calculation these results come from, and the rules of its result file (§ 6);
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) — the rules
of the motion toolkit, frames from the modes, and its generic tools' rules
(§ 9.1), whose use is § 10 here;
[`model/datafiles.md`](?doc=model/datafiles.md) § 9 — every name in the data
files these calls read; [`web/spectra.md`](?doc=web/spectra.md) — the same
results on the Results tab; [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
— why each recipe is right;
[`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md)
and [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md)
— the same for an optimization and a transport calculation;
[`engines/reading-results.md`](?doc=engines/reading-results.md) — every call
of the one import, every kind's.

> **In short**
>
> - **What a finished vibration leaves.** Its result sits in the folder of
>   the run that made it, `01_freq/run-<n>/` (§ 1): `<label>.spectra.json`,
>   and the same result as a NetCDF data file, `<label>.spectra.nc`. A
>   SIESTA run that computed Raman also leaves `<label>.optical.nc`, its
>   optical calls.
> - **One import reads all of it**, `molbuilder.postprocess`, every row in
>   your atoms' order (§ 1, § 8).
> - **Four kinds of answer:**
>   1. the modes to compute with — `vibration(path)`: each mode's
>      frequency, shape, mechanics and states, the modes at other masses,
>      PySCF's orbitals along a mode (§ 2a, § 4);
>   2. the infrared and the Raman as the Results tab shows them, each mode
>      marked active or inactive at a share of the strongest — by default
>      a ten-thousandth — `infrared_view`, `raman_view`,
>      `activity_classes` (§ 3);
>   3. frames from the modes for another calculation — `m.assign_state(...)`,
>      `v.motion(...)`, `write_frame_set` (§ 2b) — and the bond check,
>      which says where a frame's straight-line move stretches a bond
>      beyond the harmonic picture (§ 2c);
>   4. the files as data, and the export — `read_spectra_data`,
>      `read_optical_data`, `read_steps`, `export` (§ 2, § 5–§ 7, § 9).
> - **Beneath them, the generic tools** — one oscillator, a mode's state
>   built in steps, one coordinate's distribution, random streams and their
>   statistics (`Oscillator`, `states`, `dist`, `oscillator`, `sampling`),
>   each call worked with an example (§ 10).
> - **The examples run** on copies of the two vibrations molbuilder ships
>   with its package, made in a scratch folder by § 1's first lines, and
>   print what they printed there. Two read your own projects tree instead,
>   and say so: § 7's steps, and § 9's terminal lines and the steps file
>   they write; § 10's read no run. The example
>   notebook works through this guide's calls on the same two runs
>   ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
>   § 6.1 lists which, and what each checks).

**Words used here.** A word the whole repository uses — *run*, *stage*,
*held atoms* — is in the README's word index
([`README.md`](?doc=README.md)); a science term, in
[`science/overview.md`](?doc=science/overview.md) § 8. This list holds only
the words this guide leans on:

- A *mode* is one pattern of motion of the molecule, numbered from 1 by
  frequency. Its coordinate $Q$ is mass-weighted, in amu½·Å: moving along
  a mode by $Q$ moves atom $A$ by $Q\,\mathbf L_A$, where $\mathbf L_A$ is
  that atom's row of the mode's eigenvector, in amu⁻½. The mode's
  *zero-point amplitude* $Q_{\mathrm{zp}}=\sqrt{\hbar/2\omega}$ is the
  spread of its coordinate at absolute zero.
- A *held* atom is one the structure holds fixed; the *free* atoms are the
  rest, and the modes are their motion alone.
- A mode's *state* says how it moves — thermal at a temperature, $n$
  quanta, one photon added to a warm mode; a *chain* is a state written
  before it is placed on a mode, a start and the events after it
  ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2).
- A *frame* is one fixed geometry; a *frame set* is a few of them, each
  with its weight, written as one *pair* of files — an `.xyz` and its
  `.molstruct.json` — that another calculation computes frame by frame.
  Frame 0 is the relaxed geometry. Arrays count frames from 0 and printed
  sentences from 1
  ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5,
  *Two ways of counting*).
- A *channel* is the infrared or the Raman; a mode's *strength* in it is
  its infrared strength (km/mol; the stored key says *intensity*,
  `ir_intensity_km_mol`) or its Raman activity or strength (Å⁴/amu). Each
  mode carries a *mark* per channel, *active* or *inactive*, taken at a
  *share* of the strongest real mode's strength (§ 3).
- The *probe* is PySCF's orbital energies computed again at a few
  geometries along a mode, its *nodes* (§ 4).
- SIESTA's *optical calls* compute the absorption spectrum — ε₂, the
  imaginary part of the dielectric function — at the relaxed geometry and
  at $\pm\delta Q$ along each mode, where the *push* $\delta Q$ is how far
  each call moves along its mode; its Raman is worked out from them (§ 3,
  § 6).
- A *view* is a number computed when you ask for it, from what the result
  stores, and never stored in the result
  ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 1) — the infrared
  and Raman of § 3 are views, so they take your choices (a laser, a
  direction, a share). An export can keep one in a file of its own,
  outside the calculation (§ 9).
- The *projects tree* is the folder molbuilder keeps your work in: a
  project, its topics (`structure`, `spectrum`, …), each topic's
  calculations.

Every other word: [`engines/vibration.md`](?doc=engines/vibration.md) § 12
and [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 0.

**The two vibrations the examples use** are the two molbuilder carries in
its package: **the carried methanol** (PySCF, six atoms, all free) and
**the carried CO₂** (SIESTA, its carbon held). What each holds, and how each
was made, is
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6.1;
which of the CO₂'s four modes is which — two bends, the antisymmetric and
the symmetric stretch —
[`engines/vibration.md`](?doc=engines/vibration.md) § 1.5.

**What you hand in, and what you get back:**

```mermaid
flowchart LR
  P["a run folder, or its .spectra.json or .spectra.nc"]
  P --> V["vibration(path)"]
  V --> M["v.mode(n): one mode"]
  V --> WM["v.with_masses: other masses"]
  WM --> V
  M --> B["m.assign_state(state)"]
  B --> F["frames(nodes=3)"]
  B --> D["draw(N, seed=...)"]
  V --> MO["v.motion(state)"]
  MO --> S["sample(N, seed=...): snapshots"]
  F --> BC["bond_stretches: the bond check"]
  S --> BC
  F --> W["write_frame_set(path, frames)"]
  S --> W
  M --> PR["m.probe: orbitals along the mode, PySCF"]
  PR --> AT["probe.at(temperature_k=...)"]
  P --> IR["infrared_view: marks at a share"]
  P --> RV["raman_view: SIESTA, at a laser"]
  J["the result's rows of modes"] --> AC["activity_classes(modes, relative_threshold=...)"]
  C["the calculation's folder, or a file in it"] --> EX["export(calculation, to, ...)"]
  EX --> RD["read_spectra_data, read_optical_data, read_raman_data, read_steps_data"]
```

**From a mode to a transport calculation:**

```mermaid
flowchart TD
  V["vibration(run folder)"] --> Q{"one mode, or the whole molecule?"}
  Q -->|"one mode"| M["v.mode(n).assign_state(state).frames(nodes=3)"]
  Q -->|"every mode"| S["v.motion(state).sample(64, seed=..., antithetic=True)"]
  M --> W["write_frame_set: an .xyz and its .molstruct.json, every weight stated"]
  S --> W
  W --> T["a transport calculation that cites the set: takes it as its structure"]
  T --> A["its average and its error, read from its data file"]
  T --> R["reaveraged: the same frames for another state, no new run"]
  W -.->|"read back, before any run"| WS["weights_for_set: the set's weights for another state"]
```

## 1. One import

The first lines point molbuilder's projects tree at a scratch folder and
copy the two carried runs into it as project `P`'s calculations, so nothing
here touches your own projects:

```python
>>> import os, shutil, tempfile
>>> from pathlib import Path
>>> from molbuilder import data_dir
>>> from molbuilder.postprocess import (
...     vibration, states, outermost_move, write_frame_set, read_frame_set,
...     topic_dir, structure_dir, read_spectra_data, read_optical_data,
...     read_raman_data, infrared_view, raman_view, activity_classes,
...     raman_step_q, raman_step_words, RAMAN_STEPS, read_steps,
...     read_steps_data, atom_index_map, export)
>>> import numpy as np
>>> import xarray as xr
>>> np.set_printoptions(precision=4, suppress=True)
>>> os.environ["MOLBUILDER_PROJECTS"] = str(Path(tempfile.mkdtemp()) / "projects")   # a scratch projects tree
>>> carried = data_dir() / "examples" / "vibration-frames-run"
>>> for name in ("methanol", "CO2"):
...     _ = shutil.copytree(carried / name, structure_dir("P", "spectrum", name))
>>> methanol = structure_dir("P", "spectrum", "methanol") / "01_freq" / "run-0"
>>> co2 = structure_dir("P", "spectrum", "CO2") / "01_freq" / "run-0"
>>> sorted(p.name for p in methanol.iterdir())
['calcdir.json', 'methanol.spectra.json', 'methanol.spectra.nc', 'methanol_01_freq.concluded', 'run.json']
>>> sorted(p.name for p in co2.iterdir())
['CO2.optical.nc', 'CO2.spectra.json', 'CO2.spectra.nc', 'CO2_01_freq.points.json', 'calcdir.json', 'fc', 'optical', 'relax', 'run.json']
```

The examples below run in this one session, in order. A run of your own is
read the same way, without the scratch line: its folder is
`structure_dir("<project>", "spectrum", "<calculation>") / "01_freq" / "run-<n>"`,
the run that holds the result — `run-0` after the first launch, and each
launch again a new run, `run-1`, `run-2`, …
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6,
*Launched again*).

| call | what you hand it | what it answers |
|---|---|---|
| `vibration(path)` | the run's folder — or a folder inside it (a call's), its stage's or its calculation's, read as the run it names, said in `v.said` and first in what reading that run refuses — or its `.spectra.json` or `.spectra.nc` in its run; a copy in no run refused, read as a record by `read_spectra_data` or `parse` ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1) | the modes to compute with (§ 2a): each mode's frequency, shape and mechanics, its states and frames, the modes at other masses, PySCF's probe |
| `read_spectra_data(path)` | `<label>.spectra.nc` | the whole result as data, with its atom index map (§ 2) |
| `infrared_view(path, direction=, partition=, relative_threshold=)` | the run's folder (another folder of the calculation read as the run it names, said first in its `said` and in what it refuses) or either result file in its run | the infrared the Results tab draws, each mode marked at the share asked (§ 3) |
| `raman_view(path, excitation_nm=, broaden_ev=, relative_threshold=, cut_ev=)` | the same, of a SIESTA run with optical calls | the Raman at a laser, each mode marked at the share asked; with `cut_ev`, the run's spectra cut there — what a lower cutoff would have given, read from the run itself (§ 3; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3) |
| `raman_stages(calculation, excitation_nm=, broaden_ev=, relative_threshold=)` | a SIESTA vibration's calculation folder, or any folder or file inside it — the calculation it lies in (`calculation.at`, as `export`) | the Raman across its stages, as the Results tab shows it: each mode's strength from the merged stage — the first, or a *Refine Raman* stage taking its force constants — with the finest cutoff that computed it, the others beside, the column's shares and marks judged once; each stage's run, cutoff, a molecule's HOMO–LUMO gap and its three cuts lower; `.to_wire()` as data ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 5) |
| `write_raman_stages(calculation, excitation_nm=, broaden_ev=, relative_threshold=)` | the same | the same table written as `<label>.raman-stages.json` in the calculation's folder, from the runs as they are now, and the file's path — the file `jobset summarize task --excitation-nm` and the Results tab's *Write the table* write; written again to bring it up to date, read back by `parse(path).payload`; a calculation with no *Refine Raman* stage refused in one sentence (`ValueError`, in `why_no_refinement`'s words; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3.1, item 7) |
| `read_raman_order(stage)`, `raman_queue(stage)`, `next_optical_call(run)` | a stage's folder — the stage a folder or file lies in (`calcdirs.where`), the calculation's own folder refused; a run's folder — or any folder or file inside it; a path not there refused | the weights its `raman-order` gives, as the walk reads them (`siesta.vibration_phases.stage_weights`), and the lines read wrong; what is to come — the one answer to *what runs next*, composed from the file as it is now: each optical call of the stage's newest run, or of a *Refine Raman* stage not launched yet or launched taking the force constants over and not planned yet, its state, its place in what is coming (`turn`: 0 is next), its mode's weight and where that comes from; the call its pick named last, from the run's index (`facts.next`) — while the run goes, the call running — its mode and weight ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3) |
| `activity_classes(modes, relative_threshold=)` | a result's rows of modes (its JSON's `modes`) | each mode's infrared and Raman marks and its class at another share (§ 3) |
| `degenerate_set_totals(values, sets)` | `{mode number: a number}` and a vibration's `degenerate_sets` | each degenerate set's total of that number, the same in every turn of the set (§ 3) |
| `RAMAN_STEPS`, `raman_step_q(...)`, `raman_step_words(...)` | a rule and a mode | SIESTA's Raman step: its two rules, a mode's push by a rule, the step in words (§ 3) |
| `m.assign_state(state)`, `v.motion(state)`, `outermost_move(path, mode=, chain_or_distribution=, nodes=None)` | a mode and a state — `outermost_move`'s path the run's own folder or a result file in it, since a number cannot say which run it read | frames, draws and snapshots; how far a set moves its most-moving atom (§ 2b) |
| `write_frame_set(path, frames)`, `read_frame_set(path)`, `weights_for_set(rows, state)` | a set and a file name | a frame set written and read back; its weights for another state (§ 2b) |
| `read_optical_data(path)` | `<label>.optical.nc` | the optical calls, each frame's ε₂ and its Kohn–Sham HOMO–LUMO gap beside its Fermi level (§ 6) |
| `read_steps(path)` | a run's folder (`relax`, `fc`, or a PySCF run) | its steps, in your atoms' order — a force-constant call continued over runs, the whole call (§ 7) |
| `atom_index_map(path)` | any file of a run | which index its atoms are listed by, and both indices of each (§ 8) |
| `export(calculation, to, *, fmt="netcdf", **asks)` | the calculation, a folder outside it, and the export's asks — each as [`model/datafiles.md`](?doc=model/datafiles.md) § 5a says | the files the Results tab's Export writes (§ 9) |
| `read_raman_data(path)`, `read_steps_data(path)` | an exported `.raman.nc`, `.steps.nc` | the exported Raman view, the runs' steps (§ 9) |
| `Oscillator`, `states`, `dist`, `oscillator`, `sampling` | — | the generic tools: one oscillator, a mode's state built in steps, one coordinate's distribution, random streams and their statistics — each call worked in § 10, its rule [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1 |

**Every row of the result is in your atoms' order**, listed by your index
(the one the structure gave each atom), each atom's engine index beside it
(§ 8).

## 2. The modes, atom by atom

```python
>>> data = read_spectra_data(methanol / "methanol.spectra.nc")
>>> data["atom_index_map"].listed_by
'user_index'
>>> data["structure"]["elements"]
['C', 'O', 'H', 'H', 'H', 'H']
>>> free = data["free_atom_idxs"]
>>> free
[0, 1, 2, 3, 4, 5]
>>> masses = data["equilibrium"]["masses_amu"]
>>> mode = data["modes"][2]
>>> mode["index_1based"], round(mode["frequency_cm1"], 2), mode["has_imag"]
(3, 1107.89, False)
>>> round(mode["ir_intensity_km_mol"], 2), round(mode["raman_activity_a4_amu"], 2)
(38.98, 6.04)
```

`free` lists the atoms the vibration moved, by your index; a held atom is
not among them. **A mode's rows are the free atoms, in `free`'s order**: row
`k` is atom `free[k]`, and a held atom has no row.

```python
>>> vector = np.asarray(mode["eigenvector_canonical"])
>>> vector.shape
(6, 3)
>>> of_atom = dict(zip(free, vector))
>>> of_atom[1]
array([-0.007, -0.15 ,  0.   ])
```

The eigenvector's overall sign is fixed by one rule
([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5), so a run made
again states every mode the same way. Within a degenerate set — modes of
one frequency by the structure's symmetry, which the result marks
(`v.degenerate_sets`) — the turn among the set stays the eigensolver's, and
a script turns the set as it needs (`v.with_set_turned`;
[`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6). Each mode is
normalised with each atom's mass: the sum over atoms of
$m_A\lvert\mathbf L_A\rvert^2$ is 1, $m$ in amu. So two modes are orthogonal
once each atom's mass weighs its row — a check that every row stands on its
atom:

```python
>>> E = np.array([np.asarray(k["eigenvector_canonical"]).ravel() for k in data["modes"]])
>>> w = np.repeat(np.asarray(masses)[free], 3)
>>> np.allclose((E * w) @ E.T, np.eye(len(E)), atol=1e-6)
True
```

`mode["eigenvector_display"]` is the same vector rescaled so its largest
component is 1: what a viewer draws, its size meaning nothing. Strengths and
amplitudes pair with the normalised one
([`engines/vibration.md`](?doc=engines/vibration.md) § 6).

The same, as labelled arrays — the file states every variable's unit and
meaning:

```python
>>> ds = xr.load_dataset(methanol / "methanol.spectra.nc", group="modes")
>>> ds.eigenvector_canonical_per_amu12.sel(mode=3, free_atom=1).values
array([-0.007, -0.15 ,  0.   ])
>>> ds.frequency_cm1.attrs["units"], ds.frequency_cm1.attrs["long_name"]
('cm-1', 'the frequency')
```

## 2a. Each mode's mechanics — `vibration`

`vibration(path)` reads the run's folder — with it the run, the result's
sha256 and the settings the geometry was relaxed with — or the result file
itself, either one. Another folder of the calculation is read as the run
it names — a folder inside a run that run, the stage's folder its newest
run, the calculation's its first stage's newest — and `v.said` says which
run was read, *read CO2/01_freq/run-0, the stage's newest run*; the
run's own folder says nothing
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1,
*Which paths it reads*). It answers the modes to compute with, every atom in your
order. What each field is and how it is computed is
[`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6
(*Reading it, and computing with it*); the theory is
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b. Mode 3 of the methanol is its C–O stretch:

```python
>>> v = vibration(methanol)
>>> len(v.modes), v.element_symbols, v.record_temperature_k
(12, ('C', 'O', 'H', 'H', 'H', 'H'), 300.0)
>>> m = v.mode(3)
>>> round(m.frequency_cm1, 2), round(m.zero_point_amplitude_amu12_ang, 4)
(1107.89, 0.1234)
>>> {k: round(x, 3) for k, x in m.motion_shares(by="element").items()}
{'C': 0.423, 'O': 0.361, 'H': 0.216}
>>> round(m.reduced_mass_amu, 4), round(m.force_constant_mdyn_per_ang, 4)
(3.6705, 2.6544)
>>> m.motion_share
array([0.423 , 0.3606, 0.008 , 0.0722, 0.0722, 0.0641])
>>> i = m.thermal["temperature_k"].index(300.0)
>>> round(m.thermal["thermal_spread_amu12_ang"][i], 4), round(m.thermal["mean_quanta"][i], 5)
(0.124, 0.00495)
```

- `m.motion_share` is each free atom's share of the motion,
  $p_A=m_A\lvert\mathbf L_A\rvert^2$, summing to 1; `motion_shares(by=...)`
  sums it by `"element"`, `"label"` or `"region"`.
- `m.reduced_mass_amu` and `m.force_constant_mdyn_per_ang` are the reduced
  mass and force constant as the Gaussian program prints them,
  $\mu=1/\sum_A\lvert\mathbf L_A\rvert^2$ and $k=4\pi^2c^2\tilde\nu^2\mu$,
  as the record states them.
- `m.thermal` is the mode's spread and mean number of quanta at each
  temperature the file states.

An atom's move for a coordinate, and the coordinate back:

```python
>>> u = m.displacement(zero_point_amplitudes=1.0)
>>> u.shape
(6, 3)
>>> round(m.coordinate(u), 4)
0.1234
>>> m.displaced(0.05).shape
(6, 3)
>>> round(m.with_frequency(0.96 * m.frequency_cm1).zero_point_amplitude_amu12_ang, 4)
0.1259
```

`u` is each atom's move in Å at $Q=Q_{\mathrm{zp}}$; `m.coordinate(u)`
projects a set of moves back onto the mode,
$Q=\sum_A m_A\,\mathbf L_A\cdot\mathbf u_A$. `m.displaced(q)` is every atom's
position at $R+Q\,\mathbf L$; `m.with_frequency(...)` is the same pattern at
another frequency (here scaled by 0.96).

**Where the molecule sits along the mode is a state** — a chain of steps
(`states.thermal(...)`, `states.level(n)`, `states.thermal(...).quantum_level_up()`,
…) or a distribution of your own, assigned to the mode. The assignment and its
table of chains are [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
§ 2, the tools' rules § 9.1 there, worked in § 10 here:

```python
>>> s = m.assign_state(states.thermal(temperature_k=0.0))
>>> round(s.spread_amu12_ang, 4), s.mean_quanta, s.words
(0.1234, 0.0, 'thermal at 0 K (0 mean quanta)')
>>> s.atom_rms_ang
array([0.0231, 0.0185, 0.011 , 0.033 , 0.033 , 0.0311])
>>> round(s.distribution.pdf(0.0), 4), round(s.distribution.cdf(0.05), 4), round(s.distribution.moment(4), 6)
(3.2342, 0.6574, 0.000695)
>>> f = m.assign_state(states.level(1)).frames(nodes=3)
>>> f.q_amu12_ang[:, 0], f.weights
(array([ 0.    ,  0.2758, -0.2758]), array([0.4, 0.3, 0.3]))
>>> f.positions_ang.shape
(3, 6, 3)
>>> s.draw(3, seed=7)
array([-0.2057,  0.0079,  0.1844])
>>> t = m.assign_state(states.thermal())
>>> t.temperature_k, t.temperature_from
(300.0, "the record's")
>>> t.words
"thermal at 300 K (0.00495 mean quanta), the record's temperature"
```

- At 0 K the spread is $Q_{\mathrm{zp}}$ itself; `s.atom_rms_ang` is each
  atom's r.m.s. move, Å.
- `s.distribution` is the coordinate's distribution: its density, its
  cumulative distribution, its moments ($\langle Q^4\rangle$ here).
- `frames(nodes=3)` places three frames along the mode with weights that
  average any response over the state exactly up to degree 5 in $Q$; one
  quantum on the mode (`states.level(1)`) gives weights 0.4, 0.3, 0.3.
- `s.draw(N, seed=...)` draws coordinates from the state, the mode's own
  random stream.
- A state asked with no temperature (`states.thermal()`) takes the record's
  and says so — one table,
  [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2.
- An imaginary mode — a negative frequency: the geometry is not at a
  minimum along it — has no state, holding no harmonic motion;
  `m.displacement` and `m.displaced` still give its atoms' moves for a
  coordinate you give.

**Other masses — an isotope.** The result stores the force constants its
modes were found from (`v.hessian_eh_per_bohr2`), so the modes at other
masses are one more diagonalisation, the masses being the numbers you give
([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6, its
`with_masses` manual). Atom 5 is the hydroxyl hydrogen; made a deuterium,
its stretch falls below the C–H stretches, so the modes renumber — and a
mode may be stated the other way (with ¹³C the C–O stretch), so a signed
number is compared as
[`engines/vibration.md`](?doc=engines/vibration.md) § 4.5 says:

```python
>>> D = 2.01410177812
>>> hd = v.with_masses({5: D})
>>> [round(k.frequency_cm1, 2) for k in v.modes][-4:]
[2961.79, 3012.41, 3105.52, 3823.96]
>>> [round(k.frequency_cm1, 2) for k in hd.modes][-4:]
[2784.12, 2961.87, 3012.39, 3105.84]
>>> hd.mass_source
'standard atomic weights but atom index 5 (H) 2.01410177812 amu'
>>> hd.masses_given_amu
{5: 2.01410177812}
>>> v.mode(12).probe is None, hd.mode(12).probe is None
(False, True)
```

Every call above works on `hd`, and a frame set made from it states its
masses and reads back at them
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5, its
O–D example). It carries no infrared or Raman strength,
no thermochemistry and, where a free atom's mass changed, no probe — those
belong to the result, at its own masses. What `with_masses` refuses is
[`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6.

## 2b. Frames from the modes — the motion toolkit

A calculation over frames — a transport calculation, or any other — reads
a *frame set*: frames along the modes, each written with its weight, which
the calculation averages by those weights alone. The toolkit's rules are
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md), its tools'
rules § 9.1 there (worked in § 10 here), the theory
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2c and § 5. Paths come from the projects tree's own functions
(`topic_dir`, `structure_dir`), which check each name, so they hold wherever
the script or notebook runs; `P` is the project — here the scratch one of
§ 1.

**The whole molecule**: every mode thermal at 300 K, mode 3 (the C–O
stretch) holding exactly one quantum, 64 snapshots in mirrored pairs
(`antithetic=True`: each draw and its mirror image):

```python
>>> thermal_at_300_k = states.thermal(temperature_k=300.0)
>>> motion = v.motion(thermal_at_300_k).assign_state(3, states.level(1))
>>> snaps = motion.sample(64, seed=20261123, antithetic=True)
>>> snaps.mode_index_1based
array([ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12])
>>> snaps.atom_moves_ang.shape
(65, 6, 3)
>>> for line in snaps.said: print(line)
the largest single-atom move is 0.5295 Å, frame 14 of 65, mode 1 moving it most; each mode's spread (amu½·Å): mode 1 0.273, mode 2 0.126, mode 3 0.214, mode 4 0.12, mode 5 0.111, mode 6 0.107, mode 7 0.107, mode 8 0.106, mode 9 0.0754, mode 10 0.0748, mode 11 0.0737, mode 12 0.0664
the straight-line move of the snapshots' modes stretches O–H (atom indices 1 (O), 5 (H)) by 0.1715 Å beyond its first-order change at frame 14 of 65, 2.51 times that bond's zero-point width (0.0682 Å): more than that width, so the frames leave the harmonic picture there, in 12 of 64 snapshots
>>> int(np.argmax(snaps.max_atom_displacement_ang)), round(float(snaps.max_atom_displacement_ang[13]), 4)
(13, 0.5295)
```

- Frame 0 is the relaxed geometry; frames 1–64 are the snapshots, so the
  set holds 65.
- The arrays count frames from 0 and the sentences from 1: the line's
  *frame 14 of 65* is item 13 of each array, as the last line shows
  ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5,
  *Two ways of counting*).
- The seed and the pairing are yours, and stated in the set.
- The second line is the bond check (§ 2c): mode 1, the soft torsion,
  carries the hydroxyl hydrogen so far along a straight line that the O–H
  bond stretches by more than its zero-point width.

The set is written as one pair of files — an `.xyz` and its
`.molstruct.json` — which a transport calculation *cites*: takes as its
structure, reading each frame's weight:

```python
>>> out = topic_dir("P", "structure")
>>> written = write_frame_set(out / "methanol-300K-m3-1q.xyz", snaps)
>>> written.n_frames
65
>>> print(written.said[0])
methanol's run does not record the settings it relaxed the structure with (a PySCF run's input records none), so a frame set made from it carries none, and a transport calculation, which takes its settings from that relaxation, cannot cite the set
>>> baseline = v.motion(thermal_at_300_k).sample(64, seed=20261123, antithetic=True)
>>> written2 = write_frame_set(out / "methanol-300K.xyz", baseline)
```

- A pair is never written over: a calculation citing it is pinned to it, so
  a name already there is refused.
- The sentence says that a PySCF run records no settings it relaxed the
  structure with, so the set carries none, and a transport calculation —
  which takes its own settings from that relaxation — cannot cite this set
  until its relaxation is recorded (a SIESTA run's set carries them;
  [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1,
  *What a set says of its provenance*).
- `baseline` is the same temperature and seed with no mode set apart; the
  two sets differ by mode 3's draw alone, so they are compared at one
  temperature ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
  § 5.5).

**The modes that move, chosen in steps** — every real mode but the
torsion:

```python
>>> chosen = v.mode_selection().drop([1])
>>> chosen
ModeSelection(modes 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 and 12: every real mode; mode 1 dropped)
```

`v.motion(thermal_at_300_k, modes=chosen)` then moves those modes alone; the
selection's other steps, each named in
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 3.1,
choose the same way.

**One mode on its own**: three frames of mode 3 at 300 K, written and read
back, then re-weighted for 600 K with no new frame:

```python
>>> f3 = v.mode(3).assign_state(thermal_at_300_k).frames(nodes=3)
>>> f3.q_amu12_ang[:, 0], f3.weights
(array([ 0.    ,  0.2147, -0.2147]), array([0.6667, 0.1667, 0.1667]))
>>> written3 = write_frame_set(out / "methanol-m3-300K.xyz", f3)
>>> back = read_frame_set(out / "methanol-m3-300K.xyz")
>>> back
Frames(q_amu12_ang=array([[ 0.    ],
       [ 0.2147],
       [-0.2147]]), weights=array([0.6667, 0.1667, 0.1667]), exact_to_degree=5)
>>> [row["name"] for row in back.rows.structure][:6]
['vibration_run', 'vibration_result_sha256', 'mass_source', 'assumptions', 'sampling_rule', 'sampling_nodes']
>>> from molbuilder.postprocess import weights_for_set
>>> hot = weights_for_set(back.rows, states.thermal(temperature_k=600.0))
>>> [round(float(x), 4) for x in hot.weights]
[0.6201, 0.1899, 0.1899]
>>> print(hot.said[0])
10.5 % of the state's motion lies beyond the outermost frames (q from -0.2147 to +0.2147 amu½·Å), averaged by values the frames never computed
```

- The frames sit at $0$ and $\pm\sqrt3\,\sigma$, weights ⅔, ⅙, ⅙ — the
  thermal state's own Gauss rule: the three points and weights that
  reproduce the state's averages of $Q^k$ up to $k = 5$
  ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4).
- The set's rows state where it came from (the run and the result's
  sha256), the masses and the rule it was sampled by.
- At 600 K the same three frames take other weights; 10.5 % of the hotter
  state lies beyond the outer frames, and that is said. After a transport
  calculation over the set, `reaveraged(data_file, state)` gives its
  average for such a state from its data file
  ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 7;
  [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md)
  § 3.2, which also reads a snapshot set's average and its error).

**How far a set moves its most-moving atom** — `outermost_move`, asked of
any state before a set is written, of the run's own folder or a result
file: its answer is a bare number, which cannot say which run it read, so
another folder of the calculation — its stage's, its own, a call's — is
refused by name, naming the run's folder to give
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1):

```python
>>> round(outermost_move(methanol, mode=3, chain_or_distribution=thermal_at_300_k), 4)
0.0575
>>> round(outermost_move(methanol, mode=3, chain_or_distribution=thermal_at_300_k.quantum_level_up(), nodes=5), 4)
0.1087
>>> round(outermost_move(methanol, mode=1, chain_or_distribution=states.thermal()), 4)
0.4044
>>> L = v.mode(1).eigenvector_canonical_over_atoms_per_amu12
>>> sigma = v.mode(1).assign_state(thermal_at_300_k).spread_amu12_ang
>>> round(float(3 ** 0.5 * sigma * np.linalg.norm(L, axis=1).max()), 4)
0.4044
```

The answer, in Å, is the largest displacement of any atom in the outermost
frame, by the one formula of
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4,
$\lvert q_{\mathrm{out}}\rvert\max_A\lvert\mathbf L_A\rvert$ — for three
frames of a thermal state $q_{\mathrm{out}} = \sqrt3\,\sigma$, which the
last line computes by hand.

A model of your own — a two-mode grid to see a cross term, frames from any
rule — is built from the geometry (`v.displaced({...})`) and the writer's
second form, which takes positions and weights of your own, worked in
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 3.4.
**How many frames** a small effect needs is
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.5: the error falls as $1/\sqrt N$, and one mode's own effect is
cheapest from that mode's own two sets.

The example notebook, `vibration-frames.ipynb` — molbuilder's own, in the
projects tree's `notebooks/examples/`, *How does a vibration change a
molecular property?* — works through this guide's calls on the same two
runs, each with its equation, its design and a check against the science:
Part A which vibrations to sample, Part B how well frames reproduce a known
average, two supplements of the runs' further results, and a software
appendix of the reader's own checks. Which calls each section runs, and
what each checks, are
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6.1.

## 2c. The bond check — where a straight line leaves the harmonic picture

A mode moves every atom along a straight line. A real torsion turns its
atoms on an arc, which keeps each bond's length; the straight line leaves
the arc, so the farther a frame lies along it, the more it stretches a bond
the real motion would leave as it is. The bond check measures that, bond by
bond, at every frame of a set — never refusing it, saying it where it
matters:

- each bond's change has a *first-order part* — what the mode's own
  stretching of the bond gives, growing as $Q$ — and a *straight-line
  stretch*, the rest, which is never below zero and grows as $Q^2$;
- a bond's *zero-point width* is how much that bond's length spreads at
  absolute zero, from every mode together;
- where a frame's straight-line stretch exceeds the bond's zero-point
  width, a sentence says so, and in how many of the set's frames: the
  frames leave the harmonic picture there.

Which atoms are bonded, the rule and every number are
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4.1; why,
with the arc against the line, is
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.6.

```python
>>> v.bonds
((0, 1), (0, 2), (0, 3), (0, 4), (1, 5))
>>> np.asarray(v.bond_zero_point_widths_ang)
array([0.0466, 0.0765, 0.0779, 0.0779, 0.0682])
>>> f1 = v.mode(1).assign_state(thermal_at_300_k).frames(nodes=3)
>>> b1 = f1.bond_stretches
>>> b1.first_order_ang.round(4) + 0.0     # + 0.0: a zero by symmetry printed unsigned
array([[ 0.    ,  0.    ,  0.    ,  0.    ,  0.    ],
       [ 0.    ,  0.    , -0.0019,  0.0019,  0.    ],
       [ 0.    ,  0.    ,  0.0019, -0.0019,  0.    ]])
>>> b1.straight_line_stretch_ang
array([[0.    , 0.    , 0.    , 0.    , 0.    ],
       [0.0003, 0.0079, 0.006 , 0.006 , 0.0929],
       [0.0003, 0.0079, 0.006 , 0.006 , 0.0929]])
>>> b1.beyond
True
>>> for line in b1.said: print(line)
the straight-line move of mode 1 stretches O–H (atom indices 1 (O), 5 (H)) by 0.0929 Å beyond its first-order change at frame 2 of 3, 1.36 times that bond's zero-point width (0.0682 Å): more than that width, so the frames leave the harmonic picture there, in 2 of 3 frames
>>> b3 = f3.bond_stretches
>>> b3.first_order_ang
array([[ 0.    ,  0.    ,  0.    ,  0.    ,  0.    ],
       [ 0.072 , -0.001 , -0.0025, -0.0025,  0.0018],
       [-0.072 ,  0.001 ,  0.0025,  0.0025, -0.0018]])
>>> b3.said
()
```

- The bonds are C–O, the three C–H and O–H, by your atom indices.
- Mode 1 turns the hydroxyl hydrogen about the C–O bond: none of the O–H
  bond's change is first order, all of it the straight line's, and at the
  outer frames it passes the bond's width — said.
- Mode 3, the C–O stretch, changes C–O all at first order: nothing is
  said.
- What these numbers mean for the torsion and the stretch is
  [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
  § 2b.6.

**A snapshot set's line names its farthest snapshot.** Each snapshot is
checked, and the sentence names the one stretching a bond the most against
its width. Drawing more snapshots reaches further into the tails, so that
largest one grows with the number drawn — or holds, a larger set of one
seed beginning with the smaller's snapshots — while the typical snapshot
stays well inside:

```python
>>> bs = baseline.bond_stretches
>>> over = bs.straight_line_stretch_ang / np.asarray(bs.zero_point_width_ang)
>>> round(float(np.median(over.max(axis=1)[1:])), 2), round(float(over.max()), 2)
(0.41, 2.47)
```

Of the 64 snapshots of `baseline` — every mode thermal at 300 K, the
torsion among them, in mirrored pairs, seed 20261123 — 12 stretch some bond
beyond its width, the count the sentence gives; the median snapshot's largest stretch is 0.41 of a width;
the farthest, an O–H, is 2.47 widths, and that is the one the sentence
names. The rule is
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 3.3;
how the line grows with the number of snapshots, with the torsion and
without it, is
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.6.

The same check runs on the probe's nodes (§ 4), in the note the
`frameset from-mode` command prints when it writes a set
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6),
and on the Results tab's *Write frame set…*
([`web/spectra.md`](?doc=web/spectra.md) § 4.3).

## 3. The infrared and the Raman

The strengths are views: each call composes them when asked, from what the
result stores, and marks each mode *active* or *inactive* in each channel by
one rule for both channels and both engines — active when its strength is
above a share of the strongest real mode's strength, in a channel that holds
a band. The rule, what *band*, *no band* and the band floor mean, and its
flowchart are [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6.
**The share is yours** — `relative_threshold`, by default a ten-thousandth
(`1e-4`), any number between 0 and 1 — and every answer states it.

Each view answers its marks with `cut`, the line they were taken at — the
share, the strength it comes to, and the same in words — and `band`:
whether the channel holds a band, and `found`, the rule's word for what it
found among the strengths
([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6 names each
word and what it means). A *gap* is
the widest step between neighbouring strengths on a log scale, counted in
*decades*, powers of ten; it is reported beside the cut and never decides
a mark.

**A degenerate set's total.** Where modes share one frequency by the
structure's symmetry ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 4.5), each member's strength is the turn its eigensolver chose — the
carried CO₂'s two bends along x, one strong and one weak, are the run's turn
— and the set's total is not. Each view states it,
`degenerate_set_totals`: per set, its modes and their strengths summed,
along the view's direction or averaged; a set the view does not state every
member of is left out. A combination of the members carries the same
combination of their dipole changes ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6, `v.with_set_turned`). Any per-mode
number a script holds — PySCF's stored Raman activities, say, which no view
re-reads — is totalled over the sets by `degenerate_set_totals`:

```python
>>> from molbuilder.postprocess import degenerate_set_totals
>>> w = vibration(co2)
>>> ir_x = infrared_view(co2, direction="x")
>>> totals = degenerate_set_totals({r.index_1based: r.intensity_km_mol for r in ir_x.modes}, w.degenerate_sets)
>>> [(modes, round(total, 3)) for modes, total in totals]
[((1, 2), 4.538)]
```

**Which asks a view uses.** A free molecule's infrared — nothing held, as
the methanol — is the average over the molecule's orientations, so a
`direction` given is checked and not used; a PySCF result's infrared is
its stored dipole change, which has no partition, so `partition` is not
used either. `raman_view` takes no direction: its light is along the run's
own, the one its optical calls were computed for (`raman.direction`, z on
the CO₂ below).

**PySCF's infrared** is the whole system's, from the change of the dipole the
result stores. With Raman on, as here, that change comes from the Raman's
finite-difference sweep (`ir_route` `finite-difference`,
[`engines/vibration.md`](?doc=engines/vibration.md) § 4.6):

```python
>>> ir = infrared_view(methanol)
>>> ir.source, ir.partition, ir.atoms_label
('dipole', '', 'the whole system')
>>> [(k.index_1based, round(k.intensity_km_mol, 2), k.ir_active) for k in ir.modes[:4]]
[(1, 123.89, True), (2, 89.51, True), (3, 38.98, True), (4, 0.8, True)]
>>> ir.cut["relative_threshold"]
0.0001
>>> ir.cut["words"]
'IR-active above 0.0124 km/mol, a ten-thousandth of the strongest; no gap of 2 decades separates the strengths (the widest, 0.5 decades, between 26.4 and 7.55 km/mol)'
>>> ir.band
{'holds_a_band': True, 'found': 'no gap'}
>>> strict = infrared_view(methanol, relative_threshold=1e-2)
>>> [k.index_1based for k in strict.modes if not k.ir_active]
[4]
>>> strict.cut["words"]
'IR-active above 1.24 km/mol, a hundredth of the strongest; no gap of 2 decades separates the strengths (the widest, 0.5 decades, between 26.4 and 7.55 km/mol)'
>>> turned = infrared_view(methanol, direction="x", partition="voronoi")
>>> [round(k.intensity_km_mol, 2) for k in turned.modes[:4]], turned.partition
([123.89, 89.51, 38.98, 0.8], '')
```

- No gap of two decades separates the methanol's infrared strengths:
  `found` is `no gap`.
- At a hundredth, mode 4 reads inactive.
- The free methanol answers the same numbers along x, its partition
  unused.

**SIESTA's infrared** is the free atoms', from their charges as the
force-constant run moved them — `source` `charges`, `partition`
`hirshfeld` (the default) or `voronoi` — along the light's direction. With
the carbon held the molecule cannot tumble, so the direction matters. On
the carried CO₂:

```python
>>> z = infrared_view(co2, direction="z")
>>> z.source, z.partition, z.atoms_label
('charges', 'hirshfeld', 'the free atoms')
>>> [(k.index_1based, round(k.intensity_km_mol, 2), k.ir_active) for k in z.modes]
[(1, 0.0, False), (2, 0.0, False), (3, 216.46, True), (4, 0.0, False)]
>>> z.cut["words"]
'IR-active above 0.0216 km/mol, a ten-thousandth of the strongest; the widest gap among the strengths, 11.2 decades, lies between 0.000843 and 4.87e-15 km/mol'
>>> x = infrared_view(co2, direction="x", partition="voronoi")
>>> [(k.index_1based, round(k.intensity_km_mol, 3), k.ir_active) for k in x.modes]
[(1, 0.602, True), (2, 5.321, True), (3, 0.0, False), (4, 0.0, False)]
```

Along the molecule's axis (z) only the antisymmetric stretch (mode 3) is
active; across it (x) the bends are. The two partitions give different
numbers for the same mode — 216 km/mol by Hirshfeld, 434 by Voronoi along
z: a partition is a choice, not a measurement.

**SIESTA's Raman, at a laser** — composed from the optical calls the run
made at $\pm\delta Q$ along each mode, at the laser's photon energy
([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2,
*Raman, presented*). On the carried CO₂:

```python
>>> raman = raman_view(co2, excitation_nm=633)
>>> round(raman.photon_energy_ev, 5), round(raman.broaden_ev, 4), raman.direction_name
(1.95868, 0.027, 'z')
>>> raman.step
{'rule': 'zero_point_fraction', 'zero_point_fraction': 0.5}
>>> raman.step_words
"half of each mode's zero-point amplitude"
>>> raman.cut["words"]
'Raman-active above 0.00453 Å⁴/amu, a ten-thousandth of the strongest; the widest gap among the strengths, 11.4 decades, lies between 0.000168 and 6.63e-16 Å⁴/amu'
>>> raman.band
{'holds_a_band': True, 'found': 'gap'}
>>> for k in raman.modes:                         # Å⁴/amu at the laser, and static
...     print(k.index_1based, round(k.frequency_cm1, 2), f"{k.strength_laser_a4_amu:.3g}",
...           f"{k.strength_static_a4_amu:.3g}", k.raman_active, k.state)
1 324.7 7.08e-18 5.03e-18 False finished
2 324.7 6.63e-16 5.37e-16 False finished
3 1244.62 0.000168 0.000136 False finished
4 1305.31 45.3 36.6 True finished
>>> [n["name"] for n in raman.derived_from]
['CO2.spectra.json', 'CO2.optical.nc']
>>> [round(k.dq_amu12_ang, 4) for k in raman.modes], round(raman.modes[0].largest_move_ang, 5)
([0.1139, 0.1139, 0.0582, 0.0568], 0.02014)
>>> loose = raman_view(co2, excitation_nm=633, relative_threshold=1e-6)
>>> [k.raman_active for k in loose.modes], loose.cut["words"]
([False, False, True, True], 'Raman-active above 4.53e-05 Å⁴/amu, 1e-06 of the strongest; the widest gap among the strengths, 11.4 decades, lies between 0.000168 and 6.63e-16 Å⁴/amu')
>>> try:
...     raman_view(methanol, excitation_nm=633)
... except Exception as exc:
...     print(exc)
methanol.spectra.json: this PySCF result's Raman is not SIESTA's optical route ('finite-difference'): there is no spectrum to take a laser to; its Raman activities, computed at no laser, are stored with its modes (each mode's raman_activity_a4_amu, engines/vibration-postprocessing.md § 2)
```

- 633 nm is 1.95868 eV; the light is along z, the run's own; the
  broadening is the run's own unless you give `broaden_ev` (never below
  it).
- Each mode's static strength is below its strength at the laser; every
  mode's two calls `finished`; the view names the two files it was
  computed from.
- Only the symmetric stretch (mode 4) is Raman-active: the centre of
  inversion leaves the antisymmetric stretch (mode 3) a leftover, under the
  cut (why, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md)
  § 2, *On the carried CO₂*).
- At a share of a millionth, that leftover reads active: the share is yours
  to judge.
- A PySCF result stores its Raman activity, computed at no laser, so it has
  no Raman view; its stored numbers are in § 2.

**PySCF's stored marks at another share.** A PySCF result stores each
mode's marks at the default share (`ir_active`, `raman_active`,
`activity_class`). `activity_classes` gives them at another, from the
result's rows of modes as its JSON holds them
([`engines/vibration.md`](?doc=engines/vibration.md) § 6.8):

```python
>>> import json
>>> modes = json.load(open(methanol / "methanol.spectra.json"))["modes"]
>>> marks = activity_classes(modes, relative_threshold=1e-2)
>>> [n for n, k in enumerate(marks, 1) if not k["ir_active"]], [n for n, k in enumerate(marks, 1) if not k["raman_active"]]
([4], [2])
>>> [k["activity_class"] for k in marks][:4]
['both', 'ir-only', 'both', 'raman-only']
```

At a hundredth, mode 4's infrared and mode 2's Raman read inactive, so
mode 2 is infrared-only and mode 4 Raman-only.

A PySCF result with atoms held is the exception: its infrared depends on
the light's direction, so its infrared mark is its infrared view's, taken
along the direction you ask. On the Results tab the box *Active above … of
the strongest* asks the same, each number reading *inactive* where its
mark is false ([`web/spectra.md`](?doc=web/spectra.md) § 2.1, § 3).

**SIESTA's Raman step** — the push $\delta Q$, how far each optical call
moves along its mode. It follows one of two rules, which the run's
description chooses: `force_constant_step` and `zero_point_fraction` (the
default, at a half). What each pushes, and why there are two, are
[`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1 (*The
Raman step*, and its *Why two rules*); the measurements behind it,
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.2b. On the carried CO₂'s modes, the second rule is what the run took:

```python
>>> RAMAN_STEPS
('force_constant_step', 'zero_point_fraction')
>>> raman_step_words("force_constant_step", delta_ang=raman.delta_ang)
"the force-constant displacement, 0.02117 Å for each mode's most-moving atom"
>>> raman_step_words("zero_point_fraction", zero_point_fraction=0.5)
"half of each mode's zero-point amplitude"
>>> c = vibration(co2)
>>> [round(raman_step_q("force_constant_step", k.eigenvector_canonical_over_atoms_per_amu12, delta_ang=raman.delta_ang, frequency_cm1=k.frequency_cm1, has_imag=k.has_imag)[0], 4) for k in c.modes]
[0.1197, 0.1197, 0.1195, 0.1195]
>>> [round(raman_step_q("zero_point_fraction", k.eigenvector_canonical_over_atoms_per_amu12, delta_ang=raman.delta_ang, frequency_cm1=k.frequency_cm1, has_imag=k.has_imag, zero_point_fraction=0.5)[0], 4) for k in c.modes]
[0.1139, 0.1139, 0.0582, 0.0568]
>>> try:
...     raman_step_words("half", delta_ang=raman.delta_ang)
... except ValueError as exc:
...     print(exc)
the Raman step is one of force_constant_step, zero_point_fraction, not 'half'
```

`raman_step_q` returns the push and the rule it took; the second list,
the run's rule's, equals the view's `dq_amu12_ang` above. A rule that is neither of the two
is refused by name, by `raman_step_q` and `raman_step_words` alike — the
last lines.

**Raman across stages** — a SIESTA vibration with *Refine Raman* stages,
read as one: `raman_stages` answers what the Results tab shows, each mode's
strength from the stage with the finest cutoff that computed it, the others
beside ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md)
§ 4, item 5). The folder below is illustrative: no run molbuilder ships has
a *Refine Raman* stage, so these lines print nothing here; one run alone is
`raman_view`, above.

```python
from molbuilder.postprocess import raman_stages

table = raman_stages("Junction/vibration/AuBDTAu", excitation_nm=633)
for stage in table.stages:          # each stage's run, its cutoff, whether it merges
    print(stage.stage, stage.run, stage.cutoff_ev, stage.merged)
for mode in table.modes:            # each mode, merged
    print(mode.index_1based, mode.strength_laser_a4_amu,   # the strength, Å⁴/amu
          mode.stage, mode.cutoff_ev,                      # where it is from
          [(o["stage"], o["strength_laser_a4_amu"]) for o in mode.others])
data = table.to_wire()              # the whole table as plain data (dicts and lists)
```

`write_raman_stages` writes the same table as `<label>.raman-stages.json`,
read back by `parse(path).payload`; the weights that choose which optical
calls run, and what is coming, are `read_raman_order` and `raman_queue`
(§ 1).

## 4. The thermochemistry and the orbitals

```python
>>> thermo = data["thermo"]
>>> round(thermo["zpe_eh"], 6), round(thermo["g_eh"], 6), thermo["temperature_K"], thermo["regime"]
(0.051021, -115.606895, 300.0, 'rrho')
>>> thermo["grid"]["temperatures_K"][:3], [round(g, 6) for g in thermo["grid"]["g_eh"][:3]]
([50.0, 100.0, 150.0], [-115.586646, -115.590169, -115.594038])
>>> round(data["equilibrium"]["scf_energy_eh"], 6)
-115.635024
>>> np.asarray(data["equilibrium"]["polarizability_ang3"]).round(4) + 0.0   # + 0.0: a zero by symmetry printed unsigned
array([[ 2.4351, -0.158 ,  0.    ],
       [-0.158 ,  2.5733,  0.    ],
       [ 0.    ,  0.    ,  2.1731]])
>>> round(0.5 * sum(k.frequency_cm1 for k in v.modes) / 219474.6313632, 6)
0.051021
```

- Every energy is in hartree, as the file's units say; `regime` `rrho` is
  the rigid-rotor, harmonic-oscillator model
  ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.7).
- The zero-point energy is $\tfrac12\sum_k hc\tilde\nu_k$: the last line
  sums the twelve frequencies and converts cm⁻¹ to hartree (CODATA's
  219474.6313632 cm⁻¹ per hartree).
- `data["equilibrium"]` holds `scf_energy_eh`, `mo_energies_eh` and
  `homo_idx` where the engine reported them — PySCF's — and, where its
  Raman ran, `polarizability_ang3`: the molecule's static polarizability
  tensor at its geometry, Å³ ([`engines/vibration.md`](?doc=engines/vibration.md)
  § 4.6). On SIESTA they are `None`, and the relaxation's energy is
  `read_steps`' (§ 7).

**The orbitals along a mode — PySCF's probe.** Where the run asked it, the
probe computed the molecular orbitals' energies at a few points along each
mode — the *nodes*: the Gauss rule's frames of the mode's thermal state at
the probe's temperature — for a *window* of orbitals around the HOMO, and
`m.probe` holds them (`None` for a mode it did not run on):

- the levels at each probe node, their weighted average over the state and its
  shift from the equilibrium — the record's;
- the views worked out from them: each level's slope along $Q$, its
  coupling $g$, its Huang–Rhys factor, the even part's share — the part of
  its change over the push that is the same on both sides against the part
  that reverses, above 1 where the first is larger — and its noise ratio
  — its two sides' difference against the SCF's own noise;
- the mode's *harmonicity*: the energy the nodes average above the minimum,
  over the harmonic energy at the same spread — 1 for a harmonic mode;
- each orbital's *mark* where a number is not that one level's alone —
  `degenerate`, `reordered` or `noise` — which leaves some of its numbers
  blank (`None`) in the views, its energies at the nodes kept in the
  record.

What each number and each mark means, and when to trust it, is
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.6; the rules that give them — which number each mark blanks among
them — are [`engines/vibration-record.md`](?doc=engines/vibration-record.md)
§ 4. On the methanol's C–O stretch, at 300 K and three nodes:

```python
>>> p = v.mode(3).probe
>>> p.temperature_k, [round(q, 4) for q in p.q_amu12_ang], [round(float(x), 4) for x in p.weights]
(300.0, [0.0, 0.2147, -0.2147], [0.6667, 0.1667, 0.1667])
>>> h = p.homo_index_in_window
>>> h, len(p.marks)
(5, 12)
>>> meV = 27211.386
>>> round(p.shift_eh[h] * meV, 3), round(p.coupling_eh[h] * meV, 2), round(p.harmonicity, 3)
(8.674, -45.7, 1.012)
>>> p.marks
[None, None, None, None, None, None, None, None, 'reordered', 'reordered', None, None]
>>> cold = p.at(temperature_k=77.0)
>>> [round(float(x), 4) for x in cold.weights]
[0.6699, 0.165, 0.165]
>>> print(cold.said[0])
8.18 % of the state's motion lies beyond the outermost nodes (q from -0.2147 to +0.2147 amu½·Å), averaged by values the nodes never computed
>>> torsion = v.mode(1).probe
>>> round(torsion.harmonicity, 2)
4.79
>>> for line in torsion.said: print(line)
the outer nodes move an atom by at most 0.4044 Å
the straight-line move of mode 1 stretches O–H (atom indices 1 (O), 5 (H)) by 0.0929 Å beyond its first-order change at node 2 of 3, 1.36 times that bond's zero-point width (0.0682 Å): more than that width, so the nodes leave the harmonic picture there, in 2 of 3 nodes
```

- The window holds twelve orbitals, the HOMO at index 5. Over the 300 K
  state the HOMO shifts by 8.674 meV, its coupling to the mode is
  −45.7 meV — its sign the mode's, which one rule fixes
  ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5) —
  and the C–O stretch is near-harmonic (1.012).
- LUMO+2 and LUMO+3 are marked `reordered`: they cross another level
  between the nodes, so their slope, shift and average are `None` in the
  views and kept in the record (`p.record["shift_eh"]`).
- `p.at(temperature_k=77.0)` re-weights the same nodes for 77 K and says
  how much of that state lies beyond them.
- The torsion's harmonicity is 4.79: at its outer nodes the energy rises
  almost five times the harmonic one — the nodes where the bond check
  finds its straight line stretching O–H (§ 2c).

## 5. The charges, on your atoms

A SIESTA force-constant run prints each atom's charge at every displacement
where its infrared was asked. The data file then holds this group; a PySCF
result, and a SIESTA one with its infrared off, hold none. On the carried
CO₂:

```python
>>> pc = xr.load_dataset(co2 / "CO2.spectra.nc", group="partial_charges")
>>> pc.attrs["atoms_listed_by"]
'user_index'
>>> [round(float(pc.hirshfeld_charge_e.sel(fc_step=0, atom=a)), 4) for a in range(3)]
[-0.1113, -0.1114, 0.2227]
>>> int(pc.displaced_atom.sel(fc_step=1)), str(pc.displaced_axis.sel(fc_step=1).values)
(0, 'x')
```

At the reference geometry (step 0) each oxygen holds −0.111 e and the carbon
+0.223 e, by your atom indices; step 1 moves atom 0 along x.

## 6. The optical calls

The carried CO₂'s optical calls, each one's ε₂ — its absorption spectrum —
and the geometry it computed at:

```python
>>> optical = read_optical_data(co2 / "CO2.optical.nc")
>>> optical["photon_energy_ev"][:3], optical["spin"]
([0.0, 0.0027, 0.0054], ['unpolarized'])
>>> len(optical["frames"])
9
>>> call = optical["frames"][1]
>>> {k: call[k] for k in ("mode", "side", "dq_amu12_ang")}
{'mode': 1, 'side': 1, 'dq_amu12_ang': 0.11392666300979454}
>>> reference = np.asarray(optical["frames"][0]["position_ang"])
>>> moved = np.asarray(call["position_ang"]) - reference
>>> moved
array([[0.0064, 0.0191, 0.    ],
       [0.0064, 0.0191, 0.    ],
       [0.    , 0.    , 0.    ]])
>>> [round(g, 2) for g in optical["frames"][0]["homo_lumo_gap_ev"]]
[8.37]
```

Nine calls: the reference, then each of the four modes at $+\delta Q$ and
$-\delta Q$. Each frame states its Fermi level and its Kohn–Sham HOMO–LUMO
gap per spin channel, `call["homo_lumo_gap_ev"]` (`None` where it was not
recorded) — where the optical sum's pairs of states begin
([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 6): the
carried CO₂'s reference 8.37 eV, its one channel. Each frame's geometry is every atom in your order; a call's
move from the reference is its side times $\delta Q$ times the mode's
eigenvector — here both oxygens move by mode 1's bend, the held carbon not
at all. Each frame's ε₂ is `call["eps2"]` on the `photon_energy_ev` grid.

## 7. The relaxation and the force constants

A SIESTA vibration runs each phase as a SIESTA call of its own — `relax`,
`fc`, and the optical calls, each in its own folder of the one run — on a
copy sorted held atoms first, so **their files are in the engine's order**.
`read_steps` hands back your order.

The carried runs hold no steps to read — why,
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6.1
says — and `read_steps` says so:

```python
>>> try:
...     read_steps(co2 / "fc")
... except Exception as exc:
...     print("refused:", exc)
refused: .../CO2/01_freq/run-0/fc holds none of its run's output files -- a run's steps are read from its own output
```

***On a run of your own*** — a full run keeps its steps. The lines below
ran on the full runs the carried CO₂ and methanol were taken from, in a
project `mine`; each line's comment is what it printed:

```python
own = structure_dir("mine", "spectrum", "CO2") / "01_freq" / "run-0"
relax = read_steps(own / "relax")
relax.atom_index_map.listed_by, relax.elements, relax.held_atoms
# ('user_index', ('O', 'O', 'C'), (2,))
relax.positions_ang[-1]
# array([[5.    , 5.    , 6.1646],
#        [5.    , 5.    , 3.7953],
#        [5.    , 5.    , 4.98  ]])
relax.relaxation["converged"]
# True
fc = read_steps(own / "fc")
fc.positions_ang.shape
# (13, 3, 3)
steps = read_steps(structure_dir("mine", "spectrum", "methanol") / "01_freq" / "run-0")
steps.positions_ang.shape, round(steps.final_energy_ev, 4)
# ((5, 6, 3), -3146.5893)
```

- The relaxation's last geometry is your atom order — the oxygens first,
  the held carbon (your atom 2) last — though SIESTA ran it carbon first.
- The force constants' run has 13 steps: the reference and each free
  atom's six moves (±x, ±y, ±z).
- A force-constant call that stopped at its time limit and was continued by
  a later run is read whole from that later run, as the Results tab shows
  it *(the person, 2026-12-22)*: the reference, then each atom's six moves
  from the run that did that atom. Its `said` says which runs the steps came
  from, in the status line's words; everything else — `output_file`,
  `run_state` — is the opened run's own, and the run's output file read
  directly gives the same answer as its folder. In the junction example of
  [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6, these
  lines would print:

  ```python
  freq = structure_dir("mine", "spectrum", "JUNC") / "01_freq"
  whole = read_steps(freq / "run-1" / "fc")
  whole.positions_ang.shape[0]
  # 73
  "steps 0–48 from 01_freq/run-0/fc; the rest this run's" in whole.said
  # True
  read_steps(freq / "run-0" / "fc").positions_ang.shape[0]
  # 52 -- run-0's own finished steps; the movement it stopped inside is no step
  ```

  The steps file `jobset export` writes keeps each run's own steps (§ 9).
- A PySCF vibration is one run; its folder gives the relaxation's steps from
  the log beside it.

What a step is, the force figures, the energy and where the coordinates
stand are
[`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md)
§ 3.

## 8. Atom indices

Every atom index here counts from **0**; a mode's number from 1, as the
file's `mode` axis says. `atom_index_map(path)` answers any file of a run:

```python
>>> amap = atom_index_map(co2 / "CO2.spectra.nc")
>>> amap.listed_by, amap.user, amap.engine
('user_index', (0, 1, 2), (1, 2, 0))
```

The CO₂'s rows are listed by your index; your atom 2, the held carbon, was
SIESTA's atom 0. [`model/atom-index.md`](?doc=model/atom-index.md) § 5 states
the rule.

A SIESTA vibration's `relax` and `fc` runs list the atoms held first. A file
SIESTA wrote there, such as its `.XV`, is in that engine order; the lines
that put its rows in your order are in
[`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md)
§ 4. On the command line, `molbuilder atom-index <file or run folder>`
prints the table, and `--to-engine` / `--to-user` translate indices
([`model/atom-index.md`](?doc=model/atom-index.md) § 5.4).

## 9. The export — the Results tab's files, written by a script

`export(calculation, to, *, fmt="netcdf", **asks)` writes what the Results
tab's Export and the `jobset export` command write, into a folder outside
the calculation, and nothing into the calculation. The export itself — its
one door, the asks each kind takes, what it answers, what it refuses — is
[`model/datafiles.md`](?doc=model/datafiles.md) § 5a; a vibration's files
and its own refusals are
[`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2
(*Raman, presented*). Every name in the files is
[`model/datafiles.md`](?doc=model/datafiles.md) § 9.2–§ 9.5.

On the carried CO₂ — `calculation` any file or folder of it, here its
result file — with the Raman view at 633 nm:

```python
>>> to = Path(tempfile.mkdtemp())                 # a folder outside the calculation
>>> w = export(co2 / "CO2.spectra.json", to, excitation_nm=633, relative_threshold=1e-4)
>>> w.path.name, [p.name for p in w.files], w.size
('CO2.vibration-netcdf', ['CO2.spectra.nc', 'CO2.optical.nc', 'CO2.raman.nc'], 786432)
>>> for line in w.said: print(line)
no CO2.steps.nc: it is made from the runs' own output files, and none of CO2's runs has one with a step in it
>>> r = read_raman_data(w.path / "CO2.raman.nc")
>>> r["excitation_nm"], r["cut"]["relative_threshold"], r["step"]["rule"]
(633.0, 0.0001, 'zero_point_fraction')
>>> [(k["index_1based"], k["raman_active"], k["state"]) for k in r["modes"]]
[(1, False, 'finished'), (2, False, 'finished'), (3, False, 'finished'), (4, True, 'finished')]
>>> try:
...     export(co2, to, dos_per_orbital=True)
... except ValueError as exc:
...     print(exc)
dos_per_orbital is asked by the export of a transport calculation; CO2 is a vibration
```

- `w.path` is the folder the files lie in, `w.files` each file written,
  `w.size` their bytes.
- `w.said` holds one sentence for each thing the export holds without —
  here the steps file, which the carried copy cannot give
  ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6.1
  says why). A full run's export holds its steps too (below).
- `read_raman_data` reads the Raman view back; `read_steps_data` reads a
  `.steps.nc`, its atoms by your index.
- An ask the calculation's kind does not take is refused by its name, as
  you wrote it, and nothing is written.

***From a terminal, on your own projects tree*** — the same export,
spelled as molbuilder prints it.
`--bundle` is the calculation's path from the top of your projects tree,
`--to` a folder (here one beside you); after its opening lines — its
version, and where its configuration and projects are — the command prints
what it wrote, and one `note:` line for each sentence of `said` — the
first which run it read, since `--bundle` names the calculation, read as
its stage's newest run
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1,
*Which paths it reads*). First on a copy of the carried CO₂ placed in a
project `P`, then on the full CO₂ run of a project `mine`, whose steps the
export writes too:

```console
$ molbuilder jobset export --bundle P/spectrum/CO2 --format netcdf --to exports --excitation-nm 633 --relative-threshold 1e-4
wrote …/exports/CO2.vibration-netcdf (1.2 MB, 3 files)
note: read CO2/01_freq/run-0, the newest run of CO2's first stage
note: no CO2.steps.nc: it is made from the runs' own output files, and none of CO2's runs has one with a step in it
$ molbuilder jobset export --bundle mine/spectrum/CO2 --format netcdf --to exports-mine --excitation-nm 633
wrote …/exports-mine/CO2.vibration-netcdf (1.4 MB, 4 files)
note: read CO2/01_freq/run-0, the newest run of CO2's first stage
```

The steps file the second line wrote, read back by `read_steps_data` —
***on a run of your own***, each line's comment what it printed:

```python
steps = read_steps_data(Path("exports-mine") / "CO2.vibration-netcdf" / "CO2.steps.nc")
steps["atom_index_map"].listed_by
# 'user_index'
runs = steps["groups"]["runs"]["variables"]
list(runs["run"]["data"][:3]), len(runs["run"]["data"])
# (['01_freq/run-0/relax', '01_freq/run-0/fc', '01_freq/run-0/optical/f000'], 11)
on = steps["groups"]["steps"]["variables"]["run_of_step"]["data"]
int((on == "01_freq/run-0/fc").sum())
# 13
```

Eleven runs — the relaxation, the force constants and the nine optical
calls — each with its steps; the force constants' 13 are § 7's. How every
group of the file is read is
[`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md)
§ 6; every name in it,
[`model/datafiles.md`](?doc=model/datafiles.md) § 9.5.

## 10. The generic tools — one oscillator, a state, a distribution, random streams

Beneath the vibration's own calls lie five generic ones — `Oscillator`,
`states`, `dist`, `oscillator`, `sampling`: the quantum mechanics of one
oscillator, a mode's state built in steps, the statistics of one
coordinate, and random sampling. They know nothing of molecules; § 2a's
`m.assign_state(...)` puts them on a mode, and a case no keyword names — one
quantum on a warm mode, a quantum added then one removed — is a
combination of them. Their rules are
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1:
each call's equation, what it does step by step and what it refuses, and the
four facts every call keeps — a state lives in $x = Q/Q_{\mathrm{zp}}$, a
quantum state is its list over the levels, a count is an integer, a number
is one finite real. The theory is
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2e. One import reaches all five:

```python
from molbuilder.postprocess import Oscillator, states, dist, oscillator, sampling
```

**The road from a state to frames and snapshots:**

```mermaid
flowchart LR
    CH["a chain of steps<br/>states.thermal(...).quantum_level_up()"]
    subgraph BIND["m.assign_state(chain): these steps on mode m"]
        OSC["Oscillator(ν̃)<br/>the mode's: m.oscillator"]
        ON[".on(oscillator)"]
        ST["a state<br/>its list p₀, p₁, p₂, …"]
        OF["dist.of_state(state)<br/>P(x), in x = Q/Q_zp"]
        SC[".scaled(Q_zp)<br/>the distribution of Q, amu½·Å"]
    end
    CH --> ON
    OSC --> ON --> ST --> OF --> SC
    SC --> GR["gauss_rule(m)<br/>m frames and their weights"]
    SC --> DR["draw(z)<br/>one coordinate per normal number"]
    SC --> WA["weights_at(points)<br/>frames placed for another state"]
    NS["sampling.normal_stream<br/>(seed, mode, 0)"] --> DR
```

A distribution alone, of no mode, answers the same three in $x$; assigning
it to a mode puts them in amu½·Å
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2).

**A first example, end to end** — one quantum added to a 200 cm⁻¹ mode at
300 K (an absorbed photon on a warm mode). Every output in this section is
what running it printed, in this guide's one session (§ 1), numpy at
four decimals; these examples read no run.

```python
>>> import numpy as np
>>> np.set_printoptions(precision=4, suppress=True)
>>> from molbuilder.postprocess import Oscillator, states, dist, oscillator, sampling
>>> osc = Oscillator(200.0)
>>> chain = states.thermal(temperature_k=300.0).quantum_level_up()
>>> state = chain.on(osc)
>>> state.words
'thermal at 300 K (0.621 mean quanta); one quantum level up'
>>> round(state.mean_quanta, 4)
2.2426
>>> state.populations[:6]
array([0.    , 0.3804, 0.2916, 0.1676, 0.0856, 0.041 ])
>>> d = dist.of_state(state)
>>> type(d).__name__
'QuantumAdded'
>>> x, w = d.gauss_rule(3)
>>> x, w
(array([-3.2718,  0.    ,  3.2718]), array([0.2562, 0.4876, 0.2562]))
>>> x * osc.zero_point_amplitude_amu12_ang
array([-0.9499,  0.    ,  0.9499])
>>> z = sampling.normal_stream((7, 1, 0), 4)
>>> z
array([ 0.3474, -2.3379, -0.3389, -0.6831])
>>> d.draw(z)
array([ 1.3019, -4.5589, -1.2805, -2.0086])
```

Read it in order: the chain is written without a frequency; placed on the
oscillator it becomes a state with a list (no level 0 — a quantum was
added); its distribution gives three frames and their weights; the frames
times $Q_{\mathrm{zp}}$ are coordinates in amu½·Å; four normal numbers of
seed 7's stream for mode 1 give four drawn coordinates.

Below, module by module, each call at work; what it is, its equation, what
it does step by step and what it refuses are
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1,
under the same name.

### 10.1 `oscillator` — one harmonic oscillator of a frequency

Each call's rule:
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1,
module 1.

**`Oscillator(frequency_cm1)`** — one mode of a wavenumber: its zero-point
amplitude, its quantum, the Bose–Einstein mean and its inverse, the
classical spread; a negative frequency refused.

```python
>>> osc = Oscillator(200.0)
>>> round(osc.zero_point_amplitude_amu12_ang, 4)
0.2903
>>> round(osc.quantum_ev, 5)
0.0248
>>> round(osc.bose_einstein_mean_quanta(300.0), 4)
0.6213
>>> round(osc.bose_einstein_temperature(1.0), 1)
415.1
>>> round(osc.classical_spread(300.0), 4)
1.444
>>> Oscillator(-50.0)
Traceback (most recent call last):
  ...
ValueError: an oscillator needs a positive frequency, in cm⁻¹; got -50.0
```

**The mechanics on a wavenumber** — the same formulas as the `oscillator`
module's functions, in amu½·Å: an array of frequencies gives an array, and
an imaginary mode has no zero-point amplitude.

```python
>>> oscillator.bose_einstein_mean_quanta(np.array([50.0, 200.0, 1600.0]), 300.0)
array([3.6902, 0.6213, 0.0005])
>>> qzp = oscillator.zero_point_amplitude_amu12_ang(200.0)
>>> round(oscillator.thermal_spread_amu12_ang(qzp, 200.0, 300.0), 4)
0.4348
>>> round(oscillator.classical_spread_amu12_ang(200.0, 300.0), 4)
0.4192
>>> print(oscillator.zero_point_amplitude_amu12_ang(200.0, has_imag=True))
None
```

**`level_wavefunction(n, x)`, `level_density(n, x)`** — level 1's density at
three points, and level 5's integrating to 1.

```python
>>> oscillator.level_density(1, np.array([0.0, 1.0, 2.0]))
array([0.   , 0.242, 0.216])
>>> xs = np.linspace(-12.0, 12.0, 4801)
>>> round(float((oscillator.level_density(5, xs) * (xs[1] - xs[0])).sum()), 10)
1.0
```

**`level_moment(n, k)`** — level 1's averages of $x^k$, and level 10's
fourth against its closed form.

```python
>>> [round(oscillator.level_moment(1, k), 9) for k in (1, 2, 4, 6)]
[0.0, 3.0, 15.0, 105.0]
>>> round(oscillator.level_moment(10, 4), 9), 3 * (2 * 10**2 + 2 * 10 + 1)
(663.0, 663)
```

**`lowering_matrix(lo, hi)`, `raising_matrix(lo, hi)`,
`position_matrix(lo, hi)`** — the position on the first four levels, and
the raising matrix the lowering one's transpose.

```python
>>> oscillator.position_matrix(0, 4)
array([[0.    , 1.    , 0.    , 0.    ],
       [1.    , 0.    , 1.4142, 0.    ],
       [0.    , 1.4142, 0.    , 1.7321],
       [0.    , 0.    , 1.7321, 0.    ]])
>>> np.allclose(oscillator.raising_matrix(0, 4), oscillator.lowering_matrix(0, 4).T)
True
```

### 10.2 `oscillator_state` (`states`) — a mode's state, built in steps

Each call's rule:
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1,
module 2.

**`.reduced()`** — two chains that make one state compare equal; a quantum
taken from the ground state refused.

```python
>>> states.ground().quantum_level_up().quantum_level_up().reduced() == states.level(2)
True
>>> states.level(1).quantum_level_down().reduced() == states.ground()
True
>>> states.ground().quantum_level_down()
Traceback (most recent call last):
  ...
ValueError: a quantum cannot be removed from a state that holds none -- the ground state, or a thermal state at exactly 0 K or of no mean quanta
```

**`.on(oscillator, temperature_k=None, precision=1e-16)`** — a chain placed
on the 200 cm⁻¹ oscillator: its list, how many levels each cut keeps, its
mean and its words; an open start's temperature given where it is placed,
and one that conflicts with the start's own refused.

```python
>>> state_at_300_k = states.thermal(temperature_k=300.0).on(osc)
>>> state_at_300_k.populations[:4]
array([0.6168, 0.2364, 0.0906, 0.0347])
>>> state_at_300_k.populations.size, state_at_300_k.populations_for(0).size
(57, 39)
>>> round(state_at_300_k.mean_quanta, 4)
0.6213
>>> s = states.thermal(mean_quanta=1.0).quantum_level_up().quantum_level_down().on(osc)
>>> s.words
'thermal, 1 mean quantum; one quantum level up; one quantum level down'
>>> round(s.mean_quanta, 4)
3.3333
>>> states.thermal().on(osc, temperature_k=77.0).words
'thermal at 77 K (0.0244 mean quanta)'
>>> states.thermal(temperature_k=300.0).on(osc, temperature_k=77.0)
Traceback (most recent call last):
  ...
ValueError: the chain's thermal start names its own temperature, 300 K; 77 K given here conflicts with it -- give one
```

**`Step`, `Chain`** — a chain's steps, and a chain built by hand with a
misspelled step refused by name.

```python
>>> states.thermal(temperature_k=300.0).quantum_level_up().steps
(Step(name='thermal', values=(('temperature_k', 300.0),)), Step(name='quantum_level_up', values=()))
>>> states.Chain((states.Step("thermal", (("mean_quanta", 1.0),)), states.Step("quantum_level_upp")))
Traceback (most recent call last):
  ...
ValueError: after its start a chain holds quantum_level_up and quantum_level_down, each of no value; got Step(name='quantum_level_upp', values=())
```

**`chain.with_temperature(temperature_k)`, `words_with_source(source)`** —
an open start filled while the chain stays unplaced, and the words that say
where a temperature came from; a start that names its own refused.

```python
>>> states.thermal().with_temperature(77.0).words
'thermal at 77 K'
>>> states.thermal().quantum_level_up().on(osc, temperature_k=300.0).words_with_source("the record's")
"thermal at 300 K (0.621 mean quanta), the record's temperature; one quantum level up"
>>> states.classical_thermal().with_temperature(300.0).words_with_source("the motion's")
"the classical bell curve at 300 K, the motion's temperature, no zero-point motion"
>>> states.thermal(temperature_k=300.0).with_temperature(77.0)
Traceback (most recent call last):
  ...
ValueError: thermal names its own temperature or mean; a temperature fills only an open one
```

**`chain.words`, `chain.to_record()`, `Chain.from_record(record)`** — a
chain in words, as a frame set records it, and made again from that record;
a record that starts with an event refused.

```python
>>> c = states.thermal().quantum_level_up()
>>> c.words
'thermal, its temperature open; one quantum level up'
>>> c.on(osc, temperature_k=300.0).words
'thermal at 300 K (0.621 mean quanta); one quantum level up'
>>> c.to_record()
[{'step': 'thermal', 'values': {}}, {'step': 'quantum_level_up', 'values': {}}]
>>> states.Chain.from_record(c.to_record()) == c
True
>>> states.Chain.from_record([{"step": "quantum_level_up", "values": {}}])
Traceback (most recent call last):
  ...
ValueError: a chain starts with ground, level, thermal or classical_thermal; its first step is 'quantum_level_up'
```

### 10.3 `distribution` (`dist`) — one coordinate's distribution

Each call's rule:
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1,
module 3.

**`Scaled(base, scale)`, `d.scaled(scale)`** — the ground state's bell curve
put in amu½·Å by the mode's zero-point amplitude; two scales multiplied; a
scale of 0 refused.

```python
>>> q = dist.Gaussian(1.0).scaled(osc.zero_point_amplitude_amu12_ang)
>>> round(q.moment(2), 6), round(osc.zero_point_amplitude_amu12_ang ** 2, 6)
(0.084288, 0.084288)
>>> q.gauss_rule(3)[0]
array([-0.5029,  0.    ,  0.5029])
>>> dist.Gaussian(1.0).scaled(2.0).scaled(3.0).scale
6.0
>>> dist.Gaussian(1.0).scaled(0.0)
Traceback (most recent call last):
  ...
ValueError: a scale is a positive number; got 0.0
```

**`from_record(record)`** — a distribution made again from its record; a
record missing its number refused.

```python
>>> rec = dist.QuantumAdded(0.62).to_record()
>>> rec
{'family': 'QuantumAdded', 'nbar': 0.62}
>>> dist.from_record(rec).moment(4) == dist.QuantumAdded(0.62).moment(4)
True
>>> dist.from_record({"family": "Level"})
Traceback (most recent call last):
  ...
ValueError: a Level record states its n; got {'family': 'Level'}
```

**`of_state(state)`, and a list of your own** — the family each chain gives;
a Poisson list of your own as a `LevelList`, which need not be normalised;
the closed form and the list agreeing on one state.

```python
>>> for c in (states.thermal(temperature_k=300.0), states.thermal(temperature_k=300.0).quantum_level_up(),
...           states.level(2), states.classical_thermal(temperature_k=300.0),
...           states.thermal(temperature_k=300.0).quantum_level_down().quantum_level_down()):
...     print(type(dist.of_state(c.on(osc))).__name__)
Gaussian
QuantumAdded
Level
Gaussian
LevelList
>>> from math import exp, factorial
>>> poisson = dist.LevelList([exp(-3.0) * 3.0**n / factorial(n) for n in range(60)])
>>> round(poisson.moment(2), 9)
7.0
>>> dist.LevelList([2.0, 2.0]).populations
array([0.5, 0.5])
>>> a = dist.of_state(states.thermal(temperature_k=300.0).quantum_level_up().on(osc))
>>> b = dist.LevelList(states.thermal(temperature_k=300.0).quantum_level_up().on(osc).populations)
>>> round(a.moment(4), 10), round(b.moment(4), 10)
(58.7174854798, 58.7174854798)
```

**`gauss_rule(nodes)`** — one quantum's three frames and their weights,
reproducing its averages of $x^2$ and $x^4$.

```python
>>> lvl = dist.Level(1)
>>> x3, w3 = lvl.gauss_rule(3)
>>> x3, w3
(array([-2.2361,  0.    ,  2.2361]), array([0.3, 0.4, 0.3]))
>>> [round(float((w3 * x3**k).sum()), 9) for k in (2, 4)], [round(lvl.moment(k), 9) for k in (2, 4)]
([3.0, 15.0], [3.0, 15.0])
```

**`quantile(p)`, `draw(z)`** — the bell curve's draws, $\sigma z$; one
quantum's draws, a mirrored pair exact and each draw's chance equal to its
normal number's; its middle.

```python
>>> g = dist.Gaussian(1.5)
>>> g.draw(np.array([-1.0, 0.0, 1.0]))
array([-1.5,  0. ,  1.5])
>>> from statistics import NormalDist
>>> one = dist.Level(1)
>>> z = np.array([-0.05, 0.05, 1.2])
>>> xs = one.draw(z)
>>> xs
array([-0.5473,  0.5473,  2.0754])
>>> np.round(one.cdf(xs), 8), np.round([NormalDist().cdf(v) for v in z], 8)
(array([0.4801, 0.5199, 0.8849]), array([0.4801, 0.5199, 0.8849]))
>>> float(one.quantile(0.5))
0.0
```

**`points_weights`, through `weights_at`** — the five frames of 300 K
re-weighted for 77 K: their weights, the degree they are exact to, the share
beyond the outermost, the weights below zero; the 300 K frames read back as
their own rule; a written set's coordinates in amu½·Å put in $x$ first.

```python
>>> distribution_at_300_k = dist.of_state(states.thermal(temperature_k=300.0).on(osc))
>>> distribution_at_77_k = dist.of_state(states.thermal(temperature_k=77.0).on(osc))
>>> frames, own_w = distribution_at_300_k.gauss_rule(5)
>>> pw = distribution_at_77_k.weights_at(frames)
>>> pw.weights
array([-0.002,  0.136,  0.732,  0.136, -0.002])
>>> pw.exact_to_degree, pw.own, round(pw.beyond, 8), pw.below_zero
(5, False, 2.946e-05, (0, 4))
>>> distribution_at_300_k.weights_at(frames, written=own_w).own
True
>>> q_written = frames * osc.zero_point_amplitude_amu12_ang
>>> np.allclose(distribution_at_77_k.weights_at(q_written / osc.zero_point_amplitude_amu12_ang).weights, pw.weights)
True
```

### 10.4 `sampling` — random streams, and the statistics of results

Each call's rule:
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1,
module 4.

**`normal_stream(key, size, start=0)`** — mode 1's numbers of seed 7, the
same stream continued from 3, mode 2's, and a key's trailing zero left out.

```python
>>> sampling.normal_stream((7, 1, 0), 5)
array([ 0.3474, -2.3379, -0.3389, -0.6831,  0.6629])
>>> sampling.normal_stream((7, 1, 0), 2, start=3)
array([-0.6831,  0.6629])
>>> sampling.normal_stream((7, 2, 0), 2)
array([ 0.1751, -0.5107])
>>> np.array_equal(sampling.normal_stream((7, 1), 5), sampling.normal_stream((7, 1, 0), 5))
True
```

**`pair_means(values, weights)`, `even_odd_parts(values, weights)`,
`mean_with_error(units, weights)`** — six values in three mirrored pairs:
the pairs' means, the mean and its error, the even and odd parts; an odd
count, and weights that do not sum to 1, refused.

```python
>>> v = np.array([1.30, 0.90, 1.12, 1.04, 0.98, 1.10])
>>> w = np.full(6, 1 / 6)                           # each snapshot's weight, as the set stores it
>>> sampling.pair_means(v, w).means
array([1.1 , 1.08, 1.04])
>>> mean, err = sampling.mean_with_error(*sampling.pair_means(v, w))
>>> round(float(mean), 6), round(float(err), 6)
(1.073333, 0.017638)
>>> even, odd = sampling.even_odd_parts(v, w)
>>> round(float(even), 6), round(float(odd), 6)
(0.030551, 0.131149)
>>> sampling.pair_means(v[:5], w[:5])
Traceback (most recent call last):
  ...
ValueError: mirrored pairs come two by two -- each snapshot followed by its mirror, frame 0 left out; got 5 values
>>> sampling.mean_with_error(v, np.full(6, 0.2))
Traceback (most recent call last):
  ...
ValueError: the weights sum to 1.2000000000000002, not 1 within 1e-06 -- each value's share of the mean, summing to 1
```
