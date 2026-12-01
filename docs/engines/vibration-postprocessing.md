# Post-processing a vibration

**Role:** guide
**Domain:** engines
**Companions:** [`engines/vibration.md`](?doc=engines/vibration.md) — the
calculation these results come from, and its result file's contract (§ 6);
[`model/datafiles.md`](?doc=model/datafiles.md) — the data files these calls
read; [`web/results.md`](?doc=web/results.md) § 1.1 — the Export that hands
them over; [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
— the motion toolkit, frames from the modes (§ 2b);
[`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md)
and [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md)
— the same for an optimization and a transport calculation.

What a finished vibration holds, which call answers what, and worked examples in
Python: the modes atom by atom, the infrared and the Raman, the thermochemistry,
the charges and the optical calls. Every example below, save § 2a's (whose
tests § 2a names) and § 2b's (whose tests the toolkit's § 8 names), ran on a real calculation before it
was written here: on
SIESTA, a molecule of 4 free atoms held between 48 gold atoms, whose engine
order differs from its user order; on PySCF, an H2, for what § 2, § 3, § 4 and
§ 7 say of that engine, and the methanol molbuilder carries (its example
notebook's run) for § 3's verdicts at another share.

## 1. One import

```python
from molbuilder.postprocess import (read_spectra_data, read_optical_data,
                                    infrared_view, raman_view, outermost_move,
                                    read_steps, atom_index_map, vibration)
import xarray as xr
```

| name | answers |
|---|---|
| `read_spectra_data(path)` | `<label>.spectra.nc`: the whole result as data, and its atom index map |
| `vibration(path)` | the vibration run's folder, or its result file (`.spectra.json` or `.spectra.nc`): the result's modes to compute with: the values the record stores of each — the zero-point amplitude and displacement, the largest zero-point move, each free atom's share of the motion and its sums by element, label or region, Gaussian's reduced mass and force constant, the spread and mean quanta at the file's temperatures — each atom's move for a coordinate and back, a mode's states and their frames, the mode at another frequency, and the modes at other masses — an isotope, `v.with_masses({...})`, diagonalised again from the force constants the result stores (§ 2a); and a PySCF mode's probe, `m.probe` (§ 4) |
| `infrared_view(path, direction=, partition=, activity_share=)` | the vibration run's folder, or its result file (`.spectra.json` or `.spectra.nc`), as `vibration(path)` takes them: the infrared the spectrum viewer draws, each mode's mark at the share of the strongest asked, the default unless one is (§ 3) |
| `raman_view(path, laser_nm=, broaden_ev=, activity_share=)` | the vibration run's folder, or its result file (`.spectra.json` or `.spectra.nc`), as `vibration(path)` takes them: a SIESTA vibration's Raman at a laser, each mode's verdict at the share of the strongest asked, the default unless one is (§ 3) |
| `read_optical_data(path)` | `<label>.optical.nc`: the optical calls, each frame's ε₂ |
| `outermost_move(path, *, mode, chain_or_distribution, nodes=None)` | how far a frame set of that state — a chain or a distribution bound to the mode — moves the atom moving most |
| `read_steps(path)` | the relaxation's or the force constants' steps, in your atoms' order (§ 7) |
| `Oscillator`, `states`, `dist`, `oscillator`, `sampling` | the generic tools — one oscillator of a frequency, a mode's state built in steps, one coordinate's distribution, random streams and the statistics of results: their manual, each call with its equation, pseudocode and an example, is [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1 |

The result sits in the run's folder: `01_freq/run-0/<label>.spectra.nc`, with its
JSON beside it. The Results tab's Export, in its top line
([`web/results.md`](?doc=web/results.md) § 1.1), hands over, as *NetCDF*,
the same files as one zip — `<label>.spectra.nc`, the optical calls'
`<label>.optical.nc` where the run made them, and, with a laser applied in
the Raman view, `<label>.raman.nc`, the view at that laser, read with
`postprocess.read_raman_data` — and `<label>.steps.nc`, its runs' every step
and each step's SCF cycles (its relaxation, its force constants, its optical
calls; `postprocess.read_steps_data`,
[`model/datafiles.md`](?doc=model/datafiles.md) § 9.5) — and, as *CSV*, their
tables. **Every row of the result is in your atoms' order**, listed by user
index, each atom's engine index beside it.

## 2. The modes, atom by atom

```python
data = read_spectra_data("01_freq/run-0/v-molecule.spectra.nc")
data["atom_index_map"].listed_by         # 'user_index'
elements = data["structure"]["elements"] # every atom, your order
free = data["free_atom_idxs"]            # the atoms the vibration moved, your index
masses = data["equilibrium"]["masses_amu"]

mode = data["modes"][0]
mode["index_1based"], mode["frequency_cm1"], mode["has_imag"]
mode["ir_intensity_km_mol"], mode["raman_activity_a4_amu"]
```

**A mode's rows are the free atoms, in `free`'s order**: row `k` is atom `free[k]`,
and a held atom has none.

```python
import numpy as np
vector = np.asarray(mode["eigenvector_canonical"])   # (free atom, xyz), amu^-1/2
of_atom = dict(zip(free, vector))                    # your atom's row, by its index
```

The Cartesian eigenvector is normalised with each atom's mass — the sum over
atoms of m|L|² is 1, m in amu — so two modes are orthogonal with each atom's
mass, which is a check that every row stands on its atom:

```python
E = np.array([np.asarray(m["eigenvector_canonical"]).ravel() for m in data["modes"]])
w = np.repeat(np.asarray(masses)[free], 3)
np.round((E * w) @ E.T, 6)               # the identity
```

`mode["eigenvector_display"]` is the same vector rescaled so its largest component
is 1: what a viewer draws, with no meaning in its size. Intensities and amplitudes
pair with the canonical one ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 6).

The same, as labelled arrays — the file states every variable's unit and meaning:

```python
ds = xr.load_dataset("01_freq/run-0/v-molecule.spectra.nc", group="modes")
ds.eigenvector_canonical_per_amu12.sel(mode=7, free_atom=free[0])   # the result's eigenvector_canonical, by its name in the file
ds.frequency_cm1.attrs["units"], ds.frequency_cm1.attrs["long_name"]
```

## 2a. Each mode's mechanics — `vibration`

`vibration(path)` reads the vibration run's folder — the run, the result's
sha256 and frame 0's relaxation record with it — or the result itself, its
JSON or its `.nc`, one answer, as modes to compute with, every atom in your order, the theory
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.11 § 6). The
end-to-end test (`tests/test_vibration_mechanics_e2e.py`) makes the move, the
projection back, the zero-point state and the shares on a real PySCF H₂; the
rest are `tests/test_vibration_mechanics.py`'s, on the science's own modes:

```python
v = vibration("01_freq/run-0/v-h2.spectra.nc")    # or the .spectra.json
m = v.modes[0]                                    # mode 1
m.frequency_cm1, m.zero_point_amplitude_amu12_ang # Q_zp = sqrt(hbar / 2 omega)
m.motion_shares(by="element")                     # {'H': 1.0}; by="label", by="region"
m.reduced_mass_amu, m.force_constant_mdyn_per_ang # Gaussian's convention, as the record states them
m.motion_share                                    # each free atom's share, the record's
m.thermal                                         # spread and mean quanta at the temperatures the file states

u = m.displacement(zero_point_widths=1.0)         # each atom's move at Q_zp, Å (x, y, z)
m.coordinate(u)                                   # back: sum_A m_A L_A . u_A = Q_zp
m.displaced(0.05)                                 # every atom at R + Q L, Q = 0.05 amu^1/2.Å
m.with_frequency(0.96 * m.frequency_cm1)          # the same pattern at a scaled frequency
```

**Where the molecule sits along the mode** is a state — a chain of steps
(`states.thermal(...)`, `states.level(n)`, `states.thermal(...).add_quantum()`,
…) or a distribution of your own, bound to the mode — the binding and its
table of chains are [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2, the tools' manual § 9.1:

```python
from molbuilder.postprocess import states
s = m.bind(states.thermal(temperature_k=0.0))   # the zero-point motion: spread Q_zp
s.spread_amu12_ang, s.mean_quanta, s.words
s.atom_rms_ang                                  # each atom's r.m.s. move, Å
s.distribution.pdf(0.0), s.distribution.cdf(0.05), s.distribution.moment(4)   # density, distribution, <Q^4>
f = m.bind(states.level(1)).frames(nodes=3)     # three frames, exact to degree 5
f.q_amu12_ang[:, 0], f.weights                  # where along the mode, (0, +q, -q), each one's weight
f.positions_ang                                 # each frame's geometry, every atom at R + Q L
s.draw(1000, seed=7)                            # coordinates drawn from the state, the mode's own stream
```

An open start (`states.thermal()`) takes the record's temperature and says so
(`s.temperature_k`, `s.temperature_from`) — one table,
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2. An
imaginary mode has moves for a coordinate given and no state.

**Another isotope** — the result stores the force constants its modes were
diagonalised from (`v.hessian_eh_per_bohr2`, from 2.91.0), so the modes at
other masses are one more diagonalisation, the masses being the person's
numbers ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.11 § 6, its
manual and example):

```python
D = 2.01410177812                                 # the deuterium atom, amu (NIST)
hd = v.with_masses({1: D})                        # atom index 1 a deuterium, every other atom as it was
hd.mode(1).frequency_cm1, hd.mass_source          # the new frequency; 'standard atomic weights but atom index 1 (H) ...'
hd.masses_given_amu                               # {1: 2.01410177812}: each atom not at the result's mass
```

Every call above works on `hd`; it carries no infrared or Raman strength, no
thermochemistry and, where a free atom's mass changed, no probe — those are
the result's, at its own masses. A result written before 2.91.0 stores no
force constants, and `with_masses` on it, where a free atom's mass changes,
says so, naming the run again; a held atom's mass enters no mode, so a change
of it alone is given there too.

## 2b. Frames from the modes — the motion toolkit

*(The motion and its snapshots built, 2.80.0; reading a run's folder, the
writer and the reader, 2.82.0; the command line and the page, a mode's set
its state asked every time, 2.83.0; the generic tools and the modes chosen in steps, 2.84.0; every
mode's state a chain or a distribution bound to the mode, 2.85.0 — the
tools' manual is [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
§ 9.1; the design and every choice is [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md),
the theory [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2c, § 5.)* Frames for a calculation over them — transport's, any other —
each written as a frame set the calculation reads by its weights alone.
Paths come from the projects tree's doors, which check each name, so they
hold wherever the script or notebook runs; `P` the project:

```python
from molbuilder.postprocess import vibration, states, write_frame_set, structure_dir, topic_dir
v = vibration(structure_dir("P", "spectrum", "V") / "01_freq/run-0")   # the run's folder, or its result file
out = topic_dir("P", "structure")                                     # where a transport citation reads sets

# THE WHOLE MOLECULE: every mode thermal at 300 K, mode 7 holding one quantum exactly
warm = states.thermal(temperature_k=300.0)
motion = v.motion(warm).with_mode(7, states.level(1))
snaps = motion.sample(64, seed=20261123, antithetic=True)   # seed and pairing: yours, stated
snaps.mode_index_1based            # the modes, one column each
snaps.atom_moves_ang.shape         # (65, n_atoms, 3): frame 0 (the relaxed geometry), then the displacement map
snaps.said                         # the largest move over the set, the mode moving it
write_frame_set(out / "v-300K-m7-1q.xyz", snaps)    # frame 0 relaxed at weight 0, then the 64

baseline = v.motion(warm).sample(64, seed=20261123, antithetic=True)
write_frame_set(out / "v-300K.xyz", baseline)       # the same temperature, every mode but 7 drawn alike

# THE MODES THAT MOVE, CHOSEN IN STEPS: every mode from 50 cm-1 up, mode 3 back in
chosen = v.mode_selection().window(50.0, None).add([3])
motion2 = v.motion(warm, modes=chosen)

# ONE MODE ON ITS OWN: three frames of mode 7 at 300 K -- or one photon on it, warm.add_quantum()
f = v.mode(7).bind(warm).frames(nodes=3)
f.q_amu12_ang[:, 0], f.weights     # 0, ±sqrt(3) sigma; 2/3, 1/6, 1/6
write_frame_set(out / "v-m7-300K.xyz", f)
```

A model of your own — a two-mode grid to see a cross term, frames from any
rule — is built from the geometry (`v.displaced({...})`) and the writer's
general form, worked in [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
§ 3.4. **How many frames** a small effect needs, and how much a 64-frame set
can see, is the science's § 5.5: the error falls as $1/\sqrt N$, and a
single mode's own effect is cheapest from that mode's own two sets.

The set with mode 7 set apart is compared with its baseline **at one
temperature**, the same seed — so the two differ by mode 7's draw alone
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.5). After a transport calculation over a snapshot set, its average and that
average's error are read from its data file, the pairs' means giving the
error ([`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md)
§ 3.2). The example notebook, `vibration-frames.ipynb` — molbuilder's own, in
the projects tree's `notebooks/examples/` — runs the pieces of the toolkit
its contract lists on a vibration result and checks each against the science
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6.1).

## 3. The infrared and the Raman

```python
ir = infrared_view("01_freq/run-0", direction="z")      # or either result file
ir.source, ir.partition, ir.atoms_label
ir.modes[0], ir.modes[0].ir_active   # a mode's infrared and its mark
ir.cut["share"], ir.cut["words"]     # the line the marks took, and its share

raman = raman_view("01_freq/run-0", laser_nm=532)   # or either result file
raman.photon_energy_ev, raman.broaden_ev, raman.derived_from
raman.step, raman.step_words          # the Raman step the frames took
raman.cut["cut_a4_amu"], raman.cut["words"]  # the line the verdicts took
raman.band, raman.cut["widest_gap_decades"]  # a band held and the gap's name (None while no
                                             # strength is computed), the widest gap's width
raman.modes[0].raman_active, raman.modes[0].largest_move_ang

strict = raman_view("01_freq/run-0", laser_nm=532, activity_share=1e-2)
strict.cut["share"], strict.cut["words"]   # 0.01, 'Raman-active above … 0.01 of the strongest; …'
```

**The infrared differs by engine.** A SIESTA result's is the free atoms', from their
charges (`source` `charges`, `partition` `hirshfeld` or `voronoi`), and says why
where the run computed none. A PySCF result's is the whole system's, from the dipole
change it stored (`source` `dipole`, no partition). Either states each mode's
mark by the rule PySCF's stored classes take, and the cut it was given by.
`raman_view` is a SIESTA
vibration's, from its optical calls: beside each mode's strength at the laser,
its verdict by the same rule, the cut it was given
by and the widest gap among the strengths — reported beside it, never
deciding — in words, and the step the frames were pushed by
([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ②, § 5.11 § 10,
§ 6.6).

**The share the marks are taken at is yours** — `activity_share`, a
share of the strongest real mode's strength, its rule and its default
[`engines/vibration.md`](?doc=engines/vibration.md) § 6.6:
`infrared_view` and `raman_view` take it, and state it in `cut["share"]` and
the cut's words. A PySCF result stores its classes at the default
(`ir_active`, `raman_active`, `activity_class`); at another share, its rows
as every run holds them — the result's JSON
([`engines/vibration.md`](?doc=engines/vibration.md) § 6.8) — give each
mode's three at once through the door the page's are served by, which reads
the share by its one reader. On the PySCF methanol molbuilder carries:

```python
import json
from molbuilder.postprocess import activity_classes
modes = json.load(open("01_freq/run-0/methanol.spectra.json"))["modes"]
marks = activity_classes(modes, share=1e-2)
[m["ir_active"] for m in marks]       # mode 4's band, 6.4e-3 of the strongest: False
[m["activity_class"] for m in marks]  # 'partial' each: the run computed no Raman
```

A held PySCF result's infrared mark is its infrared view's, along the
light — `infrared_view(path, direction=, activity_share=)` — as the page
shows it. The Results tab's box, *Active above … of the strongest*
([`web/spectra.md`](?doc=web/spectra.md) § 2.1), asks the same of the page,
each IR and Raman number reading *inactive* where its mark is false (§ 3
there).

## 4. The thermochemistry and the orbitals

```python
thermo = data["thermo"]
thermo["zpe_eh"], thermo["g_eh"], thermo["temperature_K"], thermo["regime"]
thermo["grid"]["temperatures_K"][:3], thermo["grid"]["g_eh"][:3]
data["equilibrium"]["scf_energy_eh"]
```

All in hartree, as the file's units say. `data["equilibrium"]` holds
`scf_energy_eh`, `mo_energies_eh` and `homo_idx` where the engine reported them: a
PySCF run's — and, where its Raman ran, `polarizability_ang3`, the molecule's static
polarizability tensor at its geometry, in Å³ ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.6). On SIESTA all three are `None`, and the relaxation's energy is
`read_steps`' (§ 7).

**The orbitals along a mode — PySCF's probe.** A mode the probe ran on has
`m.probe` (`None` otherwise): the levels at the nodes of the mode's thermal
state, their average over it and its shift, and the views across the nodes —
the slope, the coupling $g$, the Huang–Rhys factor, the even part's share, the
noise ratio, the mode's harmonicity — each orbital's mark beside them, and
the node energies re-weighted for another temperature
([`engines/vibration.md`](?doc=engines/vibration.md) § 6.11 § 4, § 6). A
real water vibration, B3LYP/def2-SVP, its bend probed at 300 K:

```python
>>> v = vibration("waterprobe2.spectra.json")
>>> p = v.mode(1).probe
>>> p.temperature_k, [round(q, 4) for q in p.q_amu12_ang]
(300.0, [0.0, 0.1757, -0.1757])
>>> h = p.homo_index_in_window
>>> round(p.shift_eh[h] * 27211.386, 2), round(p.coupling_eh[h] * 27211.386, 1), round(p.harmonicity, 3)
(8.19, 68.7, 0.997)
>>> p.marks[h], p.marks[h + 3]
(None, 'reordered')
>>> c = p.at(temperature_k=77.0)
>>> round(c.shift_eh[h] * 27211.386, 2), c.said[0]
(8.18, "8.31 % of the state's motion lies beyond the outermost frames (q from -0.1757 to +0.1757 amu^1/2·Å), averaged by values the frames never computed")
```

The HOMO's shift over the 300 K state is 8.19 meV and its coupling 68.7 meV;
the bend costs the harmonic energy at its nodes (0.997); LUMO+2 is marked
`reordered` — it crosses another level between the nodes — so its slope,
shift and average are `None` in the views, kept in the record
(`p.record["shift_eh"]`).

## 5. The charges, on your atoms

A SIESTA force-constant run prints each atom's charge at every displacement, where
the deck asked for them, *Compute IR* on. The file then holds this group; a PySCF
result, and a SIESTA one with *Compute IR* off, hold none:

```python
pc = xr.load_dataset("01_freq/run-0/v-molecule.spectra.nc", group="partial_charges")
pc.attrs["atoms_listed_by"]              # 'user_index'
pc.hirshfeld_charge_e.sel(fc_step=0, atom=0)   # your atom 0, at the reference
int(pc.displaced_atom.sel(fc_step=1)), str(pc.displaced_axis.sel(fc_step=1).values)
```

## 6. The optical calls

```python
optical = read_optical_data("01_freq/run-0/v-molecule.optical.nc")
optical["photon_energy_ev"][:3], optical["spin"]
call = optical["frames"][1]
call["mode"], call["side"], call["dq_amu12_ang"], call["fermi_level_ev"]
reference = np.asarray(optical["frames"][0]["position_ang"])   # every atom, your order
moved = np.asarray(call["position_ang"]) - reference           # side × dq × the eigenvector
```

## 7. The relaxation and the force constants

A SIESTA vibration runs each phase as a SIESTA call of its own — a point of the
one run, in its own folder (`relax`, `fc`) — on a copy sorted held atoms first,
so **their files are in the engine's order**. `read_steps` hands back your order:

```python
relax = read_steps("01_freq/run-0/relax")
relax.atom_index_map.listed_by, relax.elements[:4], relax.held_atoms[:4]
relax.positions_ang[-1, 0]                # your atom 0, Å
relax.relaxation["converged"]             # its largest force within its tolerance
fc = read_steps("01_freq/run-0/fc")       # one step per displacement
```

A PySCF vibration is one run, whose folder's result is the spectrum; its folder
gives the relaxation's steps from the log beside it, as naming the log does:

```python
relax = read_steps("01_freq/run-0")       # or "01_freq/run-0/J_01_freq.molwatch.log"
```

What a step is, the force figures, the energy and where the coordinates stand are
[`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md) § 3.

## 8. Atom indices

Every atom index here counts from **0**; a mode's number from 1, as the file's
`mode` axis says. `atom_index_map(path)` answers any file, and
[`model/overview.md`](?doc=model/overview.md) § 2.2b states the rule.
