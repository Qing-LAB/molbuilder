# Frames from the modes — the motion toolkit

**Role:** contract — the API and framework that turn a vibration's modes into
frames: how the molecule moves, its snapshots, a mode's own frames, the frame
set they are written as
**Domain:** vibration → frames
**Companions:** [`engines/vibration.md`](?doc=engines/vibration.md) (the
foundation: the vibration calculation and every mode's data, § 6.3, § 6.11);
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
(the theory: every state, the whole molecule, why each recipe is right, with
worked numbers); [`model/structure.md`](?doc=model/structure.md) § 2.2f (the
multi-frame structure, the container); [`engines/transport.md`](?doc=engines/transport.md)
§ 2a.9, § 2a.12 (a calculation over frames);
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
§ 2a, § 2b (the calls, worked).

*(The user, 2026-11-23: "this is entirely user's research and i created
molbuilder to support this which does not mean molbuilder does a fully
packaged rigid result generator"; "molbuilder should expose the correct api
to choose the mode, and provide a random number/weight calculator/generator";
"transport calculation should not overreach to design what the multiframe
is. we need to cleanly separate the logic and design"; "vibration
calculation is the foundation that exposes the fundamental data of all
modes".)*

What each release built is its row in
[`process/changelog.md`](?doc=process/changelog.md).

---

## 0. Where it sits — three parts, one direction

```mermaid
flowchart LR
    V["the vibration calculation<br/>(engines/vibration.md)<br/>every mode: frequency, pattern L,<br/>masses, Q_zp, the record's values"]
    K["the motion toolkit<br/>(this chapter)<br/>a state for each mode →<br/>snapshots, one mode's frames,<br/>or the person's own frames"]
    S["a multi-frame structure<br/>(model/structure.md § 2.2f)<br/>frames + each frame's weight<br/>+ the maker's rows, as written"]
    T["a calculation over frames<br/>(engines/transport.md § 2a.9)<br/>each frame computed and kept,<br/>Σ weight × result"]
    V --> K --> S --> T
```

| part | owns | does not |
|---|---|---|
| **the vibration calculation** | computing the modes and recording every mode's data in the result ([`engines/vibration.md`](?doc=engines/vibration.md) § 6) | decide how the molecule moves |
| **the motion toolkit** | describing how the molecule moves — a state for each mode — and turning it into frames with weights, by the person's choice of modes, states, recipe and count; writing them as a frame set with rows that say what was done | run a calculation, average one, or choose the model for the person |
| **the frame set** | the frames, each frame's `weight`, and every other row its maker wrote, carried as written ([`model/structure.md`](?doc=model/structure.md) § 2.2f) | mean anything to the calculation but the weights |
| **a calculation over frames** | computing each frame as an ordinary static calculation, keeping every frame's result, and stating $\sum_f w_f\,X_f$ ([`engines/transport.md`](?doc=engines/transport.md) § 2a.9, § 2a.12) | know where the frames came from, or design, interpret or re-weight them |

**The dependency runs one way.** The toolkit reads the vibration's result
and writes a frame set; a calculation reads the frame set. Transport — its
record, its data file, its composition — imports nothing of the toolkit.
**Of a structure it cites, transport reads what it reads of every structure**
— its atoms, labels and box, frame 0's `info.calculation` (the settings it
takes its own from, required) and a relaxation record of its geometry
(`info.relaxation`) ([`engines/transport.md`](?doc=engines/transport.md)
§ 3.1) — and **none of the maker's own rows or `info` keys**: not
`vibration_run`, not `info.state` or `info.sampling`, nothing of § 5.1 but
each frame's `weight`. The one check of the frames that
needs transport's own knowledge — that no electrode atom moves beyond the
leads' tolerance — stays transport's, asked when a calculation cites the set
([`engines/transport.md`](?doc=engines/transport.md) § 2a.9); the toolkit's
writer checks what it owns (§ 5). A set's rows are its own information:
transport's pages show each by its stored name, value and unit and
interpret none ([`engines/transport.md`](?doc=engines/transport.md) § 3.8.1).

**The model is the person's.** Which modes move, in which state, with which
recipe and how many frames, is a research decision; the toolkit gives each
piece correctly and lets them be combined, states every choice in the frames
it writes, and never decides one. Transport is the same calculation whatever
the frames are.

---

## 1. Where each piece lives, and what it reads

| module | layer | holds |
|---|---|---|
| `vibration` | L2, **travels** beside a job in both vibration bundles — numpy, the constants, the generic tools, the frequency-window rule and the one harmonic path it imports two ways (`oscillator`, `oscillator_state`, `sampling`, `distribution`, `spectra.selection` — beside a job, the file `mode_selection.py` — and `spectra.normal_modes`, which `with_masses` asks; its `TRAVELS_WITH`), and on the host alone `chemistry`'s mass words and `structure`'s atom spelling, which `mass_source` asks | the molecule, on the generic tools: `Mode` — its oscillator `m.oscillator` and `m.bind(chain_or_distribution)` → a `ModeDistribution` (§ 2), its draws, frames, weights and moves — `Frames`, `Vibration` — its `displaced({...})`, the one rule $\mathbf R^0 + \sum_k Q_k\mathbf L_k$ ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.11 § 2), its modes at other masses, `with_masses({...})`, and their words, `mass_source` (§ 6.11 § 6 there), and its `motion(chain_or_distribution)` — the molecule's motion and its snapshots (`Motion`, `Snapshots`), the modes that move chosen in steps (`ModeSelection`, `v.mode_selection()`), the analyses of a snapshot set's results (§ 7), the bond check over the bonds its reader hands it (`v.bonds`, `BondStretches`, § 4.1); the oscillator's mechanics asked of `oscillator` |
| `oscillator` | L2, travels with `vibration` — numpy, `math` and the constants, imported two ways | **one harmonic oscillator of a frequency** in its own unit $x = Q/Q_{\mathrm{zp}}$ (§ 9.1 module 1): `Oscillator(frequency_cm1)` — `zero_point_amplitude_amu12_ang`, `quantum_ev` ($\hbar\omega$), `bose_einstein_mean_quanta(T)` and `bose_einstein_temperature(mean_quanta)` (Bose–Einstein), `classical_spread(T)` in $x$ — the levels' wavefunctions, densities and averages (a level's distribution function is `distribution.Level`'s), the ladder and position operators on a window of levels; the mechanics every mode's numbers take, `zero_point_amplitude_amu12_ang`, `bose_einstein_mean_quanta`, `bose_einstein_temperature`, `spread_of_quanta`, `thermal_spread_amu12_ang`, `classical_spread_amu12_ang`, `checked_temperature_k` — each with one home, here: read by `vibration`, the record's writers (`spectra.derived`, `spectra.normal_modes`), the spectrum tab's door (`web.blueprints.spectra`) and `vibration_frames`, and handed on to a person's script by `postprocess` as `oscillator` |
| `oscillator_state` | L2, travels with `vibration` — numpy, `math` and `oscillator`, imported two ways | **chains of steps, and states** (§ 9.1 module 2; [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2e): the starts `ground`, `level`, `thermal`, `classical_thermal`; the events `add_quantum`, `remove_quantum`; `Chain.reduced()`, `Chain.on(oscillator)` → an `OscillatorState` — its list, its mean quanta and words; a chain's record, `to_record()` and `Chain.from_record` |
| `distribution` | L2, travels with `vibration` — numpy, `math` and `oscillator`, imported two ways | **one coordinate's distribution** in the unit it is given (§ 9.1 module 3): `of_state(state)` by the routes of § 9.1, or a person's own (`Gaussian`, `QuantumAdded`, `Level`, `LevelList`), one in another unit (`d.scaled(s)` → `Scaled`); its density, distribution function, averages, quantile, Gauss rule, draws, words, record (`to_record`, `from_record`) and weights for points placed elsewhere (`points_weights` → `PointWeights`, the one weights result) |
| `sampling` | L2, travels with `vibration` — numpy, `math` and `oscillator`'s whole-number rule, imported two ways | **the seed's keyed streams and the statistics of arrays** (§ 9.1 module 4): `normal_stream`, the snapshots' streams' one home (§ 3.3), which `vibration` draws through; a mean and its error (`mean_with_error`), independent or in pairs (`pair_means`), a paired set's even and odd parts (`even_odd_parts`) |
| `vibration_frames` | L2, the **host's** — it imports `vibration`, the generic tools, the structure, `frameset`, the result's reader and the run door, never transport; it imports with `molbuilder-jupyternb`'s packages, numpy beside molbuilder's own modules, so the example notebook runs it there ([`web/jupyter.md`](?doc=web/jupyter.md) § 7) | the rows' vocabulary (`ROWS`, § 5.1), a mode's own set's `assumptions` row (`assumptions_of_a_mode`) and a snapshot set's, the weights of a set's rows for a state (`weights_for_set`, § 7), **a run's folder read as a `Vibration`** (`vibration_of_run`, below), the one frame-set writer and its reader (`write_frame_set` → `Written`, `read_frame_set` → `Frames`, `Snapshots` or `FrameSet`, each with the set's rows as written, `rows`, § 5), a mode's outermost move for any state by its number (`outermost_move_of`) — asked by the web layer, `postprocess` and the command line; the doors' set — the command line's and the page's: their named choices as a chain (`doors_chain`, the page's ask `read_state_ask` — `STATE_ASK_KEYS`, refusals `StateRefused`), a mode's own set written of it (`frameset_from_mode` → `ModeFrames`, the frame counts offered `vibration.OFFERED_NODES`, which the probe's item offers too) and what it means for a mode before its set is written (`readout`, the load door's `frameset` block), its quanta said beyond `HARMONIC_LIMIT_EV`, § 6 |

**No call of `vibration` reaches `vibration_frames`**: the foundation's
module never depends on the module built on it — a set read back carries its
rows as written on `Frames` and `Snapshots` (`rows`, § 5), which the reader
fills and `vibration` only stores. The writer and the reader are
functions of `vibration_frames`, which `molbuilder.postprocess` hands on — the
one import of a person's script ([`model/parse.md`](?doc=model/parse.md) § 3):
`from molbuilder.postprocess import vibration, write_frame_set,
read_frame_set` — beside `frame_rows`, `weights_for_set`,
`reaveraged` and `outermost_move`, and the generic tools (`Oscillator`,
`states`, `dist`, `oscillator`, `sampling`, § 9). `postprocess.reaveraged` joins two calls — the
toolkit's weights for a set's rows and transport's own averaging door — and
adds no rule of its own (§ 7).

**What `v` knows.** `v = vibration(path)` takes the result file — its JSON
or its `.nc`, one answer — or the vibration run's folder, read
through the run door as `read_steps` takes one
([`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
§ 7). It carries what every frame set needs, each under its own name; the
`Vibration` holds every field below. The result's reader fills the file's
— the modes, the shared fields, `v.structure` (the structure the result
states) and `v.read_path`; the run's — `v.run`, `v.relaxation_calculation` —
are filled where a run's folder is read, by `vibration_of_run` (`None`
else), and `v.result_sha256` at the read door, whichever file:

| attribute | what | from |
|---|---|---|
| `v.modes`, `v.mode(n)` | each mode — its number (`index_1based`), frequency, whether it is imaginary, its canonical eigenvector over the free atoms ($\sum_A m_A\lvert\mathbf L_A\rvert^2 = 1$), the record's stored values and, for a mode the PySCF probe ran on, its probe, `m.probe` ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.11 § 4, § 6) | the result's modes ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.3) |
| `v.free_atom_idxs`, `v.masses_amu`, `v.element_symbols`, `v.positions_ang`, `v.species_labels`, `v.regions`, `v.mode_temperatures_k` | what every mode shares — the free atoms, every atom's mass, element (its species label's name) and position at the geometry the modes were taken at, the labels and regions as written, and the modes' temperatures the file states its spreads at; a mode reaches each through its vibration (`m.masses_amu`, …) | the result's `equilibrium.masses_amu` — or the masses `with_masses` gave — its structure, its `modes_thermal` |
| `v.hessian_eh_per_bohr2`, `v.engine_axis_kinds`, `v.engine_cell_ang` | the force constants the result stores, `(n_free, 3, n_free, 3)` in Eh/bohr² — `None` for a result that stores none, written before 2.91.0 — the axes its engine computed on (a cluster's for PySCF) and the box where one of them repeats (`None` else): what `with_masses` diagonalises with | the result's `hessian_eh_per_bohr2` ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.2); the reader's one answer of the axes and the box, `spectra.results.computed_on` (`cell.engine_axis_kinds`), on the host |
| `v.result_masses_amu`, `v.masses_given_amu`, `v.mass_source` | the masses the result states, its modes' as read — `masses_amu` itself until `with_masses` gives others; the atoms whose mass is not the result's, each with its mass in amu — `{}` at the result's own masses, an atom given its own mass again not listed — and the masses in words, the frame set's `mass_source` row (§ 5.1): `standard atomic weights`, or `standard atomic weights but atom index 3 (H) 2.01410177812 amu` | the result's `equilibrium.masses_amu`; `with_masses` |
| `v.structure` | the geometry the modes were taken at, in the user order, its labels, held atoms and box — frame 0, and every frame's atoms | the result's `structure` ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.10.1) |
| `v.record_temperature_k` | the vibration record's temperature — the one an open thermal or classical start bound to a mode takes, said so (§ 2) | `thermo.temperature_K` |
| `v.read_path` | the path read, as given | the read |
| `v.bonds`, `v.bond_images_ang`, `v.bond_zero_point_widths_ang` | the bonds a mode can move — every bond of the structure with a free atom, `(a, b)` atom indices from 0, $a < b$, by the vibration's bond rule (covalent radii × 1.2, `chemistry.bonds_of`, across the cell's boundary by the nearest image, [`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ①) — the translation of $b$'s image each reaches, and each one's zero-point width (§ 4.1) | the result's reader, on the host (`SpectraResults.vibration`); on a `Vibration` built by hand without them `v.bonds` is `None` and every bond call, the widths among them, refused by name |
| `v.run`, `v.result_sha256` | the run's folder and **the JSON's sha256** — the `.nc` states it as `json_sha256`, so it is the same whichever file was read: the set's provenance rows (§ 5) | the run door; the file |
| `v.relaxation_calculation`, `v.relaxation_said` | frame 0's `info.calculation`, the settings a transport citation takes its own from ([`engines/transport.md`](?doc=engines/transport.md) § 3.1, § 2a.7) — **the record of the relaxation frame 0's geometry came from** *(the user, 2026-10-24, on the recommendation)*: where the vibration's own run relaxed it — its `relax` call ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.11 § 1) — that run's settings, through the run door's view (`runs.view_of`, `parse.contract.contract_of`); where the structure was stated already relaxed, the record that structure states — its `info.calculation`, written when it was saved from its optimization *(measured on AuBDTAu, 2026-10-24: its vibration ran at a 1×1×1 k-grid and 300 Ry, its relaxation at 5×5×1 and 400 Ry; a transport citing a set stamped with the vibration's settings defaulted to the cheaper ones)*; where there is none, `v.relaxation_said` says why, in words a set written of it says | the run door's view |

**A run's folder → its `Vibration`, one door**:
`vibration_frames.vibration_of_run(run_folder)` reads the run's result through
its reader and gives the run, the JSON's sha256, the structure and frame 0's
relaxation record, refusing by name what is no run of ours and a run with no
result (`FrameSetError`, naming the run's folder, the one form it reads) and
what the result's reader refuses — a result of an older schema among it
([`engines/vibration.md`](?doc=engines/vibration.md) § 6.1). `molbuilder frameset from-mode` and
*Write frame set…* ask it, and `read_frame_set` reopens a set's vibration
through it (§ 5). **Either form → its `Vibration`, one door**:
`vibration_frames.vibration_of(path)`, which `postprocess.vibration` hands on,
reads a run's folder through the run door and a result file -- either of its
two -- through the result's reader, the JSON's sha256 with it. **Which form
a path is, one rule**: `vibration_frames.result_file_of(path)` -- a run's
folder its result, a result file itself -- which `vibration_of` asks, and
`postprocess.raman_view` and `postprocess.infrared_view` too, refusing a path
that is neither naming both (`TWO_FORMS`): not there
(`SpectraJsonNotFoundError`, a `FileNotFoundError`), a file of another name
(`SpectraJsonError`), a folder that holds no run's result
(`FrameSetError`). `vibration` never asks the run
door. A vibration not read from its run's folder — its result file, an export, a copy — writes a set with no
`vibration_run` and no `info.calculation`, said with the way on (read the run's folder); a PySCF deck's, which
records no relaxation, and a stated-relaxed structure that states none, write
one with its `vibration_run` and no `info.calculation`, said so. So does a
stated-relaxed structure whose calculation's copy of it, `<label>.source.xyz`,
does not read — its sidecar of a version this molbuilder does not read
([`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 2) —
said in the words *the structure H2 measured was stated already relaxed, and
the copy of it its calculation keeps, X.source.xyz, does not read -- its
sidecar is version N, … -- so the set states no info.calculation and is no
transport citation* (`vibration_frames._relaxation_record`).
Such a set is no transport citation until its relaxation is recorded — said,
never refused.

**Each object knows where it came from**: a `Mode` carries its result
(`m.vibration`, left out of the mode's repr and comparison, so `Vibration` →
`Mode` → `Vibration` never recurses), a `ModeDistribution` its mode, and
`Frames` the mode's state they were made from (`f.mode_distribution`), so the
writer (§ 5), `write_frame_set(path, f)`, reaches the run, the structure and
the state's rows. A distribution alone, of no mode, has its own frames in
$x$ (`gauss_rule`, § 9.1) and no geometries.

**Modes are named by their number**, `index_1based`, the number
the result, the spectrum tab and a frame set's `mode_index_1based` use,
wherever a call takes one: `v.mode(7)`, `with_mode(7, …)`, `modes=[7, 8]`,
`mode_selection().add([7])`, `displaced({7: q})`. `v.modes` stays the list in the
result's order, so `v.modes[6]` is mode 7 — the one place a Python index
appears.

**Every frequency scaled at once**: `v.with_frequency_scale(0.96)` — each
mode at 0.96 × its frequency, its pattern kept, its unscaled frequency —
the result's own, or at the vibration's masses (below) — kept beside it
(`m.result_frequency_cm1`), the factor for the harmonic
picture's overestimate
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.1); the scaled vibration states the factor (`v.frequency_scale`), and
every set made from it (`frequency_scale`, § 5.1); scales compound, and a
total of 1 is the vibration's own modes — the result's as read, or those
`with_masses` diagonalised. One mode's own,
`m.with_frequency(...)`.

**Other masses** — an isotope: `v.with_masses({3: 2.01410177812})`, every
mode diagonalised again from the force constants the result stores, at the
masses given for the atoms named (indices from 0, the user's order) and
each other atom's own — each frequency and pattern the new masses', every
per-mode number with them ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 6.11 § 6, its manual). The vibration states its masses (`v.masses_amu`)
and which are not the result's (`v.masses_given_amu`, `v.mass_source`), and so does every
set made from it (its `mass_amu` channel and `mass_source` row, § 5.1). It
keeps its frequency scale, which multiplies the new harmonic frequencies;
two calls compound; where no free atom's mass changes — only held atoms',
or an atom given the mass it has — its modes are kept as they are, probe
and all: a held atom's mass enters no mode. A result written before the
force constants were stored refuses it by name, naming the run again.

---

## 2. One mode's state — a chain or a distribution, bound to the mode

*(The user, 2026-11-26: "make sure we have one consistent api layer/framework
design to support generic needs, and our special cases are built on the
combination of these tools".)* A mode's state is made with the generic tools
(§ 9): a **chain** — a start and the events after it, in the order they
happen (`states.thermal(temperature_k=300).add_quantum()`) — or a
**distribution** of $x = Q/Q_{\mathrm{zp}}$ of the person's own
(`dist.LevelList(p)`, …). **Binding it to a mode** gives it the mode's
numbers; the molecule adds only what needs atoms or the mode's number:

```python
from molbuilder.postprocess import vibration, states
v = vibration(run_folder)
m = v.mode(7)
d = m.bind(states.thermal(temperature_k=300.0).add_quantum())   # of a 300 K sample, the molecules that absorbed one photon
d.distribution        # its distribution of Q, in amu½·Å: .pdf(q), .cdf(q), .moment(k), .quantile(p), .gauss_rule(n)
d.state               # the chain placed on the mode's oscillator: .populations, .mean_quanta, .words
d.words               # thermal at 300 K (0.621 mean quanta); one quantum added
d.draw(64, seed=1)    # 64 coordinates from the mode's own stream of seed 1
d.frames(5)           # its own five frames, as geometries (§ 4)
d.weights_at(q)       # the weights of frames placed elsewhere (§ 7)
```

**What binding does** (`m.bind(chain_or_distribution)` → a
`ModeDistribution`):

1. a chain is placed on the mode's oscillator, `m.oscillator` —
   `Oscillator(m.frequency_cm1)` — its thermal start's mean quanta from the
   mode's frequency, an open temperature its caller's (the table below), and
   its distribution taken by `dist.of_state`: the closed form where the chain
   is a family, its list otherwise (§ 9.1); a distribution given is taken as
   it is, in $x$, the person's;
2. the distribution is put in the mode's unit, $Q = Q_{\mathrm{zp}}\,x$ —
   `distribution.scaled(Q_zp)`, a generic distribution of $Q$ in amu½·Å, so
   its density, averages, quantile, own frames and re-weighting are the
   generic tools' own;
3. its draws are keyed by the mode's number (§ 3.3).

**Refused by name**: an imaginary mode, which has no oscillator; anything but
a chain or a distribution; what placing a chain refuses (§ 9.1).

| `d.` | answers |
|---|---|
| `mode`, `chain`, `state`, `given`, `distribution` | the mode; the chain as given (`None` for a distribution given); the chain placed on the mode's oscillator, an `OscillatorState` (`None` for a distribution given); the distribution given, in $x$, as given — what its words and record read (`None` for a chain); the distribution of $Q$ in amu½·Å — the one in $x$ (`given`, or `dist.of_state(d.state)`) scaled by $Q_{\mathrm{zp}}$, a `dist.Scaled` whose `base` and `scale` are flattened (§ 9.1): for a distribution given already scaled, its own base and the two scales multiplied |
| `temperature_k`, `temperature_from` | the temperature of the state's start — a thermal or classical one's — and where it came from: `"given"`, `"the record's"`, `"the motion's"` (`vibration.GIVEN`, `THE_RECORDS`, `THE_MOTIONS`); `None` for a start of no temperature (the ground state, a level, a mean) and a distribution given. A set's rows re-weighted at an open start take the set's temperature, said in § 7's own words — no bound state holds it |
| `spread_amu12_ang`, `mean_quanta` | $\sqrt{\langle Q^2\rangle}$; the state's mean number of quanta (`d.state.mean_quanta`), `None` for a classical state or a distribution given |
| `words` | the state in words: the chain's steps, a temperature taken said right after the start's temperature (*thermal at 300 K (0.621 mean quanta), the record's temperature; one quantum added*), or the distribution's own words, said as the person's |
| `atom_rms_ang` | each atom's r.m.s. move, $\sqrt{\langle Q^2\rangle}\,\lvert\mathbf L_A\rvert$ — 0 for a held atom ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b.2) |
| `draw(size, *, seed, start=0)` | coordinates `start` … `start + size − 1` of the mode's own stream of `seed`, `sampling.normal_stream((seed, mode, 0), …)`, each the distribution's `draw` of one standard normal number — so $-z$ gives $-Q$ exactly and a shared seed couples every state alike ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5.5); the motion draws every mode so (§ 3.3) |
| `frames(nodes=3)` | the mode's own frames, as geometries (§ 4) |
| `weights_at(q_amu12_ang, *, written=None)` | the weights of frames at `q_amu12_ang` (§ 7) |
| `outermost_move(nodes=3)` | the largest atom move of the outermost frames (§ 4) |
| `to_record()` | what a set records of it, to bind it again when read back (§ 5) |

**A temperature not given** — an open start, `states.thermal()` or
`states.classical_thermal()`, takes its caller's, said in
`d.temperature_from` and in its words (the user's rule,
[`engines/vibration.md`](?doc=engines/vibration.md) § 6.11 § 9 item 6). This
is the rule's one table; a holder stating none is refused by name (*name a
temperature: the record states none*):

| call | an open start takes |
|---|---|
| `m.bind(...)`, `v.motion(...)`, `postprocess.outermost_move(...)` | **the vibration record's** (`v.record_temperature_k`), `"the record's"`; the motion says it too (§ 3.1) |
| `motion.with_mode(k, ...)` | **the motion's** — its background's start's — `"the motion's"`; for a motion whose background has no temperature (the ground state, a level, a mean, a distribution), the record's |
| `vibration_frames.weights_for_set(rows, ...)`, `postprocess.reaveraged(...)` | **the frame set's own `temperature_k` row**, `"the set's"`, said first (§ 7) |
| `molbuilder frameset from-mode`, *Write frame set…* | asked every time (§ 6) |

A chain naming its own temperature or mean takes no other; one with no
thermal start — the ground state, a level — has no use for one.

**The cases, as chains** — each a combination of the starts and the events
(§ 9.1; the science of each, [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2e), written as `states.` calls without it:

| case | chain | a number to check, on a mode of $\bar n = 1$ where it is warm |
|---|---|---|
| thermal at $T$ | `thermal(temperature_k=T)` | 200 cm⁻¹ at 300 K: mean 0.621 |
| thermal at the caller's temperature | `thermal()` | its `temperature_from` the record's, the motion's or the set's |
| an effective temperature, a mean $\bar n$ | `thermal(mean_quanta=n̄)` | |
| the mode put directly in its level $n$ — no temperature, nothing before it | `level(n)` | mean $n$ |
| one photon on a cold mode | `ground().add_quantum()` — the same state as `level(1)` | mean 1 |
| of a warm sample, the molecules that absorbed one photon | `thermal(temperature_k=T).add_quantum()` | mean 3 |
| of a warm sample, those that absorbed two photons | `thermal(temperature_k=T).add_quantum().add_quantum()` | mean 5 |
| of a warm sample, those that gave one quantum up (an anti-Stokes photon) | `thermal(temperature_k=T).remove_quantum()` | mean 2 |
| those that absorbed a photon, then gave one up | `thermal(temperature_k=T).add_quantum().remove_quantum()` | mean $10/3$ |
| the classical bell curve | `classical_thermal(temperature_k=T)` | no quanta |

**A level, or a quantum added?** `level(n)` puts the mode directly in its
level $n$, with no temperature and nothing before it: *mode $k$ excited by
one quantum* is `level(1)`. An event acts on the state before it and keeps
**only the molecules it happened to**: `thermal(temperature_k=T).add_quantum()`
is, of a sample at $T$, the molecules that took up one quantum at the mode's
frequency — a photon absorbed, a Stokes photon scattered, an electron losing
$\hbar\omega$ — each exactly one level up. It is not every level shifted up
by one, and not the whole sample under light, most of which takes up
nothing. A mode already holding more quanta takes one up more readily —
$n+1$ times as readily from level $n$ as from level 0 (science § 2e.2 says
why) — so the molecules that took one up held more than the sample's average
before it: a thermal mean $\bar n$ becomes $2\bar n + 1$, not $\bar n + 1$.
`remove_quantum()` keeps the molecules that gave one up — an anti-Stokes
photon, an electron gaining $\hbar\omega$ — $n$ times as readily from level
$n$. On a stiff mode, as the modes a frame set is for are, nearly every
molecule starts in level 0 and the two agree within a few percent — the
share of the molecules that absorbed left in level 1 is $1/(1+\bar n)^2$:

| at 300 K | $\bar n$ before | in level 1 after `.add_quantum()` | mean after (`level(1)`: 1) |
|---|---|---|---|
| 500 cm⁻¹ | 0.100 | 82.6% | 1.200 |
| 700 cm⁻¹ | 0.0361 | 93.2% | 1.072 |
| 1000 cm⁻¹ | 0.00833 | 98.4% | 1.017 |
| 1600 cm⁻¹ | 0.000465 | 99.9% | 1.001 |

A set records the start and the step (`info.state`), the start's
temperature (the `temperature_k` row) and its own mean (in the
`assumptions` row), and the mean after the step (`mean_quanta`, § 5.1).

Each step can be swapped: a colder mode is another `temperature_k`, a third
photon one more `.add_quantum()`. A quantum two modes share is no chain of
one mode's steps: a degenerate pair is turned by hand to the light's axes,
one combination excited and the other thermal (§ 3.1; science § 2c.2); two
modes of nearby frequencies need a joint state over both modes' levels
(science § 2e.5). **The command line's choices are three of these** —
thermal at a temperature, thermal of a mean, $n$ quanta — **and the spectrum
tab's dialog's two**, thermal at a temperature and $n$ quanta
([`web/spectra.md`](?doc=web/spectra.md) § 4.3); any other chain is a
script's (§ 6).

---

## 3. The molecule's motion, and its snapshots

### 3.1 A state for every mode

In the harmonic picture the modes move **independently** — the probability of
one set of coordinates $(Q_1, \dots, Q_N)$ is the product of each mode's own
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2c.1). So the molecule's motion is a state for each mode, each drawn on its
own:

```python
from molbuilder.postprocess import vibration, states, structure_dir
v = vibration(structure_dir("P", "spectrum", "V") / "01_freq/run-0")   # the run's folder (§ 1)
warm = states.thermal(temperature_k=300.0)
motion = v.motion(warm)                                    # every real mode thermal at 300 K
motion = motion.with_mode(7, states.level(1))              # mode 7 put directly in its first excited level
motion = motion.with_mode(9, states.thermal().add_quantum())   # mode 9: of its 300 K sample, the molecules that absorbed one photon
motion = v.motion(warm, modes=range(7, 31))                # only modes 7 to 30 move
chosen = v.mode_selection().window(50.0, None).add([3]).drop([12, 13])
motion = v.motion(warm, modes=chosen)                      # the modes chosen in steps
motion.distributions                                       # {mode number: its ModeDistribution}
motion.said                                                # what the motion says (below)
```

| choice | how | said where |
|---|---|---|
| which modes move | `modes=` — mode numbers, or a **mode selection built in steps**; every real mode when unsaid. `v.mode_selection()` starts as every real mode, and each step acts on what the step before left, in the order written: `window(low_cm1, high_cm1)` keeps the modes whose frequency is inside the window, either end `None` for open — the rule molbuilder's per-mode steps choose by (`spectra.selection`; an imaginary mode's frequency negative); `only([...])` keeps, of the modes the steps before left, only those listed; `add([...])` and `drop([...])` put modes in and take them out; `final()` the list, in the result's order. Which modes to trust — a soft mode from a held-atom calculation, say ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2c.5) — is the person's: the selection only carries it out. An imaginary mode among them is left out, said; a selection or `modes=` holding no mode, or only imaginary ones, is refused by name — nothing to move; a number the result holds no mode of, a window backwards, and a selection of another vibration, refused by name | the set's `modes` row; the selection's steps in `info.sampling`'s `mode_selection` and in what the motion says |
| each mode's state | `v.motion(chain_or_distribution)`: the one chain or distribution bound to every mode moving (§ 2) — `states.thermal(...)` quantum, zero-point included, `states.classical_thermal(...)` the classical bell curves; an open start the record's temperature, said. `motion.temperature_k` its start's temperature, `motion.temperature_from` where it came from, `motion.classical` whether the start is classical — a background of no temperature (the ground state, a level, a mean, a distribution) states none | `temperature_k`, `quantum` rows |
| a mode set apart | `with_mode(k, chain_or_distribution)` — bound to mode $k$ (§ 2), an open start the motion's temperature, said — or `with_mode(k, d)` with a `ModeDistribution` of mode $k$ already bound, taken as it is: a mode at a measured frequency reaches the motion so, `m.with_frequency(f).bind(...)`. A `ModeDistribution` of another mode, or of another vibration — two vibrations are one by their content: the modes, the masses, the geometry, the free atoms and the frequency scale, so a second read of the same result is the same vibration — is refused by name. It **replaces** that mode's state: a mode is in **one** state, its own; a mode outside `modes=` is added; every included mode set apart is a motion too | `set_apart_modes` (§ 5.1) |
| degenerate modes | **each mode is drawn on its own. A quantum two modes share is not treated by this path** — a photon raising a combination of a degenerate pair, or of two modes closer than the photon can tell apart: the two coordinates then move together, which a state per mode loses. A degenerate pair is set up by hand with the generic tools — turned to the light's axes, the combination the photon raises drawn excited and the one across it thermal, then turned back ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2c.2) — the frames written as a person's own (§ 3.4); two modes of nearby frequencies need a joint state over both modes' levels, which no tool here builds | — |
| a classical motion with a mode set apart | the mode set apart keeps its own state — `with_mode(k, states.level(1))` stays quantum, `with_mode(k, states.classical_thermal())` classical at the motion's temperature; the others are classical | `quantum` (the background's), each set-apart mode's own in `info.sampling` |

`with_mode` returns a new motion, as `Mode.with_frequency` returns a new
mode. A held atom never moves: the modes are over the free atoms
([`engines/vibration.md`](?doc=engines/vibration.md) § 6.3), and the
electrodes' own vibrations are not among them.

**`motion.said`**, shown in its repr, summary sentences:

- how the modes were chosen, where a selection chose them — its steps in
  order (*every real mode; 50 cm-1 and up; mode 3 added; modes 12 and 13
  dropped*);
- the modes left out as imaginary — those still out of the motion, so a mode
  added later at a measured frequency (`with_mode(k, d)`) is no longer said
  left out;
- the temperature taken from the record;
- a mode set apart again, the later call's state replacing the earlier.

### 3.2 A snapshot, and a geometry from several modes

One snapshot is one possible geometry of the molecule. Each mode's coordinate
is drawn from its own state, and every atom moves by all of them at once:

$$
Q_k \sim P_k(Q) \ \text{for every mode } k, \qquad
\mathbf R_A = \mathbf R_A^0 + \sum_k Q_k\,\mathbf L_{k,A} .
$$

The motion composes each mode's draw from its state's own (`d.draw`, § 2)
with the numbers § 3.3's streams give it
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2c.3, the steps worked through to the average).

**The geometry for coordinates the person gives** is the same
rule, one call of the mechanics module: `v.displaced({7: 0.12, 9: -0.05})` —
every atom at $\mathbf R^0 + \sum_k Q_k\mathbf L_k$, the modes by number, $Q$
in amu^½·Å. It is what every recipe is built on, and what a person's own
model uses (§ 3.4).

### 3.3 Many snapshots — the frames, each weighted equally

```python
from molbuilder.postprocess import write_frame_set, topic_dir
snaps = motion.sample(64, seed=20261123, antithetic=True)
snaps.mode_index_1based          # (n_modes,): the columns' modes, in the result's order
snaps.q_amu12_ang                # (65, n_modes): frame 0 (all zero), then each snapshot's coordinates
snaps.atom_moves_ang             # (65, n_atoms, 3): each atom's move — the displacement map
snaps.positions_ang              # (65, n_atoms, 3): each frame's geometry, frame 0 the relaxed one
snaps.max_atom_displacement_ang  # (65,): each frame's largest single-atom move
snaps.max_atom_mode_index_1based # (65,): the mode moving that atom most (0 for frame 0)
snaps.weights                    # (65,): 0 for frame 0, then 1/64 each
snaps.said                       # summary sentences (below)
written = write_frame_set(topic_dir("P", "structure") / "bdt-300K-64.xyz", snaps)  # § 5
```

`atom_moves_ang[i]` is every mode's `Mode.displacement` at frame $i$'s
coordinate, summed — $\sum_k Q_k\mathbf L_k$ — and `positions_ang[i]` that
added to frame 0.

| choice | rule | why ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)) |
|---|---|---|
| how many, `n` | the person's; with pairs, even — an odd `n` with `antithetic=True` is refused by name, the two settings conflicting; `sample(2, antithetic=True)` is one pair, whose error has nothing to be taken from, said | the average's error falls as $1/\sqrt N$; the spread of the results says how many are needed, and a small effect needs many (§ 5.5) |
| `seed` | **required**, a whole number, 0 or more, written with the frames. **One stream per mode, keyed by the mode's number**, never its place among those included: `numpy.random.default_rng([seed, mode, 0])` its normal numbers; `[seed, 0, j]` is no mode's (no mode is numbered 0), free for a person's own draws. **Each stream is drawn in one block** | a `modes=` subset or a mode set apart leaves every other mode's draws as they were — so a set and its variation in one mode, one seed, differ by that mode's draw alone (§ 5.5); the same seed gives the same frames **on the same numpy** (numpy keeps its bit streams across versions, not every distribution's algorithm), so the set states the generator and numpy's version (`rng`) |
| `antithetic` | **the person's explicit choice, no default**: on, each snapshot is followed by its mirror, every normal number $z \to -z$, so every $Q_k \to -Q_k$ | within each pair the odd part of a response cancels exactly; whether that helps the set depends on which part dominates, which a paired set's own results say (§ 5.5) |
| `start` | snapshots `start` … `start + n − 1` of the seed's sequence, 0 when unsaid — even with pairs | **more frames later**: the streams are drawn in blocks, so `sample(2N)` begins with `sample(N)`'s frames for every kind of mode, pairs included, and `sample(N, seed=s, start=N)` draws the next $N$, written as their own set: two sets, their two calculations' results put end to end and averaged as § 7 says (`sampling.mean_with_error`, from pair means where paired) |

Each snapshot's weight is $1/N$: the probabilities are in how the
snapshots were drawn, not in the weights. The set stores them, and every
analysis of its results reads them there (§ 7), never counting the frames
for itself. **One indexing rule**: a
`Snapshots`, like a `Frames`, stands for the set as written — in memory as
read back, item $i$ is frame $i$, frame 0 the relaxed geometry at weight 0
(§ 5) included. The snapshot drawn $j$-th (from 0) is frame $j + 1$; with
pairs, frames $2j-1$ and $2j$ are a pair ($j = 1 \dots N/2$). Every analysis
of § 7 takes **one value per frame, frame 0 first** — a calculation's data
file's values whole — and leaves out the reference itself, which the object
knows by its weight 0; the person never slices.

**What is said with them, never refused** (`snaps.said`, shown in its repr):
summary sentences — the largest single-atom move over the set, its snapshot
and the mode moving it, beside each mode's spread; a soft mode at a high
temperature can push an atom further than the harmonic picture holds
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 7), which the person reads against a bond length — the arrays above give
every snapshot's — and **the bond check over the set** (§ 4.1,
`snaps.bond_stretches`): at each snapshot each bond's straight-line
stretch, its change less the first-order change every mode it moves gives
it, $\sum_k b_k q_k$, the largest against its bond's zero-point width said
in one line, the sentence where it exceeds the width.

### 3.4 A person's own model

The recipes are two of many. A two-mode grid to see a cross term, one
mode's own frames on top of snapshots of the rest, frames from a model of the
person's own — each is built from the two calls every recipe uses: the
geometry (`v.displaced`, § 3.2) and the writer (§ 5). A
two-mode set by the product of the two modes' own Gauss rules, exact to
degree 5 in each mode, its centre first:

```python
from molbuilder.postprocess import states, write_frame_set, topic_dir
warm = states.thermal(temperature_k=300.0)
f7 = v.mode(7).bind(warm).frames(3)
f9 = v.mode(9).bind(warm).frames(3)
pairs = [(a, b) for a in f7.q_amu12_ang[:, 0] for b in f9.q_amu12_ang[:, 0]]
grid = [v.displaced({7: a, 9: b}) for a, b in pairs]          # (0, 0) first
w = [wa * wb for wa in f7.weights for wb in f9.weights]       # (0, 0) at 4/9
write_frame_set(topic_dir("P", "structure") / "bdt-m7xm9.xyz", grid, w, vibration=v,
                rows=[{"name": "sampling_rule", "value": "gauss-hermite x gauss-hermite",
                       "note": "modes 7 and 9 thermal at 300 K, each its own 3-point rule"},
                      {"name": "assumptions",
                       "value": "Harmonic modes 7 and 9, thermal at 300 K, independent; "
                                "every other mode at the relaxed geometry; exact to "
                                "degree 5 in each mode.  Frames of a vibration: the "
                                "electrons cross fast against it, no inelastic step; "
                                "the state the same at every voltage"}],
                frame_rows=[[{"name": "q7_amu12_ang", "value": a,
                              "note": "position along mode 7"},
                             {"name": "q9_amu12_ang", "value": b,
                              "note": "position along mode 9"}] for a, b in pairs])
```

The writer adds what every set needs (§ 5) whatever made the frames: the
provenance, the masses, frame 0's `info.calculation`, each frame's measured
rows. The weights are the person's — every frame's, summing to 1, here the
product of two rules' — and the writer refuses any other by the weights'
rule ([`model/structure.md`](?doc=model/structure.md) § 2.2f). Its first frame is the relaxed geometry here, so no frame 0 is added.

---

## 4. One mode's frames — a deterministic set

For one mode on its own — how much exciting this mode changes the result — a
few deterministic frames do far better than snapshots: the **Gauss rule of
the state's own distribution**, $m$ frames that reproduce the state's
averages $\langle Q^k\rangle$ for every $k \le 2m-1$
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2a.3, the steps and the three- and five-frame formulas worked; § 2b.4) —
every state's, in the order below; the writer is § 5's:

```python
f = v.mode(7).bind(states.thermal(temperature_k=300.0)).frames(nodes=3)
f.q_amu12_ang, f.weights          # (3, 1): (0, +q1, -q1); (2/3, 1/6, 1/6) for a bell curve
f.positions_ang                   # (3, n_atoms, 3): each frame's geometry, R + Q L
f.max_atom_displacement_ang, f.said, f.exact_to_degree
written = write_frame_set(topic_dir("P", "structure") / "bdt-m7-300K.xyz", f)  # § 5
```

| state | the rule — the distribution's own `gauss_rule` (§ 9.1), in amu½·Å |
|---|---|
| a bell curve — thermal, classical | Gauss–Hermite: three frames at $0, \pm\sqrt3\,\sigma$, weights $\tfrac23, \tfrac16, \tfrac16$ |
| any other — $n$ quanta, one photon on a warm mode, a list | the Gauss rule of its own density — a weight the frame's share of the average, not the chance of finding the molecule there (science § 2b.4, § 2e.3) |

**One mode a set** (D6, [`engines/vibration.md`](?doc=engines/vibration.md)
§ 5.10's decisions): another mode is another set, cited by its own
calculation, and how the modes' results are weighed against each other is the
person's; many modes at once are snapshots (§ 3), or a model of the person's
own (§ 3.4). **A thermal set is stated by its temperature or its mean**
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5, with the user's ruling of 2026-10-28) — the junction's temperature, or
for a mode pumped at random moments its effective one,
`oscillator.bose_einstein_temperature(frequency_cm1, mean_quanta)` (or the
mode's own, `m.oscillator.bose_einstein_temperature(mean_quanta)`, § 9.1)
turning a measured number of quanta into it; a set made of the mean,
`states.thermal(mean_quanta=n)`, states the mean and no `temperature_k`
row (§ 5.1). **What the frames move is said**: each frame's largest single-atom
move, and the outermost frames' on the set's rows — the check a person reads
against a bond length. `d.outermost_move(nodes=3)` is its one rule,
$\lvert q_{\mathrm{out}}\rvert\max_A\lvert\mathbf L_A\rvert$, the outermost
node of the mode's state's own rule; `postprocess.outermost_move(path, *,
mode, chain_or_distribution, nodes=None)` gives it before a set is written,
a mode by its number, asking the toolkit's
`vibration_frames.outermost_move_of(v, mode, chain_or_distribution, *,
nodes=None)` (an imaginary mode's `None`; a refusal `FrameSetError`); the
set's `max_displacement_ang` row is the same number. **And what they do to
each bond** — each bond's straight-line stretch against its own zero-point
width, said in one line with the numbers, the sentence where it exceeds
the width (§ 4.1).

**The order and the symmetry**: the node at $Q = 0$ first,
then each pair nearest first, its positive side first — $(0, +q_1, -q_1,
+q_2, -q_2, \dots)$ — one order for every set. Every distribution here is
symmetric, $P(-Q) = P(Q)$ (§ 9.1), so each rule is made exactly symmetric: an odd rule's
middle node is 0 exactly and each pair $\pm q$ exactly, whatever the
eigensolver returns — $q = (x_+ - x_-)/2$ from the pair's two nodes, the
pair's two weights averaged — and frame 0 of an odd set is the relaxed
geometry bit for bit. An even rule's `Frames` stands for its set as written
(§ 3.3's rule): the relaxed geometry as frame 0 at weight 0, then the rule's
nodes (§ 5).

**The excitation's own effect** is a difference of two states at one
temperature ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 6, with the numbers): best from two sets, each by its own rule — the
thermal state's and the photon's, `thermal(temperature_k=T)` and
`thermal(temperature_k=T).add_quantum()`; one set's
results re-weighted to the other state (`weights_at`, § 7) are exact to degree
$m - 1$ at least — $m$ for an odd number of symmetric frames and a
symmetric state (§ 7) — against $2m - 1$ for each state's own rule, so that
route needs five frames at least.

### 4.1 What a straight line does to each bond — the bond check *(the user, 2026-11-27: "Numbers + a sentence, next release"; the bonds 2026-11-28: "Covalent radii × 1.2"; built 2.90.0)*

**What it is.** A normal mode is the straight-line, first-order form of
motions in curved coordinates — bonds, angles, torsions (Wilson, Decius
and Cross; science § 2b.6's [Wilson1955]). A
frame puts every atom at $\mathbf R^0 + Q\,\mathbf L$, a straight line: an
atom pushed across a bond lengthens it, where the real motion — a turn —
keeps it. The check says, at each frame, **the straight-line stretch** of
each bond — how far the straight line stretches it beyond the mode's own
first-order motion of it, the user's words *"how far the straight-line push
stretches each bond"*, defined once in science § 2b.6 — against that
bond's own zero-point width. It reads the model against the molecule,
which the checks of the toolkit against the harmonic formulas never did:
the plan for 2.88.0's example notebook put one photon on methanol's torsion,
and every check held while its frames stretched O–H from 0.97 Å to 1.11 Å at
three frames, the hydroxyl H moved 0.52 Å (1.26 Å and 0.76 Å at five, 1.41 Å
and 0.96 Å at seven; [`archive/audits/2026-11-18-f12-review/fix31-review.md`](?doc=archive/audits/2026-11-18-f12-review/fix31-review.md)).
Said, never refused; the user's stance on soft modes — *"we never, almost
never, work with soft modes, that would be inaccurate, error prone, and
just arbitrary"* — is the person's to apply, this check what shows where.
The theory, derived: [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.6.

**The equations.** For a bond $a$–$b$ — $b$'s image $\mathbf R_b + \mathbf t_{ab}$
the bond reaches, $\mathbf t_{ab}$ zero inside the cell — of length
$r = \lvert\mathbf R_a - \mathbf R_b - \mathbf t_{ab}\rvert$,
$\hat e_{ab} = (\mathbf R_a - \mathbf R_b - \mathbf t_{ab})/r$, and modes
$k$ at coordinates $q_k$ — one mode for a mode's own set and the probe, every
mode moved for a snapshot:

$$
\Delta r = \Big\lvert\,\mathbf R_a - \mathbf R_b - \mathbf t_{ab} + \sum_k q_k(\mathbf L_{k,a} - \mathbf L_{k,b})\Big\rvert - r,
\qquad
b_k = (\mathbf L_{k,a} - \mathbf L_{k,b})\cdot\hat e_{ab},
$$

$$
\underbrace{\textstyle\sum_k b_k\,q_k}_{\text{first-order part}}
\qquad
\underbrace{\Delta r - \textstyle\sum_k b_k\,q_k}_{\text{the straight-line stretch}\ \ge\ 0}
\;\approx\; \frac{d^2}{2r}\ \ (\text{a move } d \text{ across the bond}),
\qquad
w_{ab} = \sqrt{\textstyle\sum_{k\ \mathrm{real}} b_k^2\,Q_{\mathrm{zp},k}^2},
$$

$w_{ab}$ the bond's own zero-point width, over every real mode of the
result, temperature-independent. The straight-line stretch is never below
zero, exactly (science § 2b.6), so it is always said as a stretch. **The
sentence**: where a straight-line stretch exceeds its bond's width
($1\times$), one sentence — the bond, the stretch, the width, the frame —
that the frames leave the harmonic picture there.

**The bonds** are the vibration's bond rule, `chemistry.bonds_of` — two
atoms bonded when closer than $(r_a + r_b)\times 1.2$, ASE's covalent radii
(Cordero et al. 2008; its measured cases, [`model/chemistry.md`](?doc=model/chemistry.md)
§ 4) — every bond with a free atom
([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ①); why the
page's sentence under the viewer keeps its nearest-neighbour yardstick is
[`web/spectra.md`](?doc=web/spectra.md) § 4.2's. **Across the cell's
boundary by the nearest image**, along each axis the calculation repeats
(which axes those are: [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md)
§ 2; the engine's, `cell.engine_axis_kinds` — none on PySCF, a molecule in
free space): a pair's separation is its nearest image's (`cell.nearest_image`,
the one image rule), and that image's vector is the bond's — its direction
and the length its change is measured from ($\mathbf t_{ab}$ above, whole
lattice steps, `v.bond_images_ang`). **One bond per pair**, the nearest
image's: a pair bonded through two exactly opposite images, as in a 2×2
layer, loses nothing — the two vectors are $\pm\mathbf s$, so their
first-order parts are opposite, their widths equal and their straight-line
stretches agree to second order; a pair bonded through images at another
angle keeps the nearest one alone. A bond to an atom's own image never changes, its two
ends moving alike, and is not listed. The rule is found on the host where
the result is read and handed to the `Vibration` (`v.bonds`); `vibration`,
which travels beside a job, holds no table.

**What it does** (`vibration.bond_stretches_of`, the one per-bond rule —
`vibration.bond_rates` its first-order part — and
`Vibration._bond_stretches`, which every holder of frames asks):

```text
bonds      ← v.bonds (pairs a < b, every one with a free atom), t_ab ← v.bond_images_ang
L          ← the modes' patterns over every atom (modes x atoms x 3), held atoms' rows zero
q          ← the frames' coordinates (frames x modes)
for each bond a-b:  s ← R_a - R_b - t_ab;  r ← |s|;  e ← s / r
    b_k ← (L_k,a - L_k,b) . e                       for each mode k        (bond_rates)
    change ← |s + sum_k q_k (L_k,a - L_k,b)| - r      at each frame
    first  ← sum_k q_k b_k;   stretch ← change - first      (never below 0)
    width  ← sqrt(sum over every real mode k of the result: (b_k Q_zp,k)^2)
the largest ← the frame and bond whose stretch / width is largest (a bond of no width and a stretch, first)
the line   ← "the straight-line move of <whose> stretches <bond> by <stretch> beyond its first-order
              change at <frame or node>, <stretch / width> times that bond's zero-point width (<width>)"
said       ← (the line + ": more than that width, so the <frames or nodes> leave the harmonic picture there")
              where stretch > width at the largest; () else
```

**Where it is asked** — one rule, every place a mode's frames or the
probe's nodes are made or shown:

| holder | the check | where it is said |
|---|---|---|
| a mode's own set, `f = d.frames(n)` | `f.bond_stretches`, its frames | `f.said`: the line (the sentence where it exceeds) |
| a snapshot set, `snaps` | `snaps.bond_stretches`, every snapshot, the first-order part over every mode it moves | `snaps.said`: the line for the largest over the set |
| the probe, `m.probe` | `p.bond_stretches`, its nodes; `p.outer_straight_line_stretch_ang`, each bond's at the outermost pair | `p.said`, shown on the probe's panel ([`web/spectra.md`](?doc=web/spectra.md) § 3.1) |
| any coordinates, `m.bond_stretches(q)` | `q` one number or a list, a frame each | its `said` |
| the writer, `write_frame_set(path, frames)` | a recipe's frames' check | `Written.said`: the sentence where it exceeds; a person's own frames, no mode coordinate to split by, carry none |
| the readout, `readout(m, chain)` | the outermost frames of each offered rule | `straight_line_stretch`, the line for each frame count (§ 6) |
| `molbuilder frameset from-mode`, *Write frame set…* | the set written | the line printed, and the sentence as a note where it exceeds (§ 6) |
| the load door | each mode's `bond_stretches` and `results.bonds` ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ①) | — numbers |

The check is said when a set is made — by these holders, the writer's notes,
the command line's and the page's lines — and stored nowhere: a set's rows
carry no bond row.

**`BondStretches`** — what each holder answers:

| `bs.` | answers |
|---|---|
| `atoms`, `elements`, `image_ang` | each bond's `(a, b)`, its two elements, and the translation of $b$'s image it reaches, whole lattice steps (zero inside the cell; its words say *across the cell's boundary* otherwise) |
| `length_ang`, `zero_point_width_ang` | each bond's length at the relaxed geometry and its zero-point width, Å |
| `change_ang`, `first_order_ang`, `straight_line_stretch_ang` | (frames, bonds): each bond's change at each frame, its first-order part, its straight-line stretch, Å |
| `largest` | `(frame, bond)` of the largest straight-line stretch against its width; `None` with no bond |
| `beyond` | whether that stretch exceeds its bond's width |
| `words`, `said`, `line` | the line with the numbers; the sentence, `()` where nothing exceeds; the sentence where it exceeds, else the words |

**Refused by name**: a bond call on a `Vibration` that states no bonds —
built by hand without them; the result's reader always states them —
`v.bond_zero_point_widths_ang` and `m.bond_stretches` among them; the
holders' `bond_stretches` is then `None`, their `said` without the line. An
imaginary mode's coordinates are taken as given by `m.bond_stretches`: it
has a pattern, and no zero-point width of its own to add to any bond's.

**An example**, on the carried methanol run (§ 6.1) at 300 K, its torsion
(mode 1, 338.1 cm⁻¹) and its C–O stretch (mode 3, 1107.9 cm⁻¹), three
frames each. Printed by molbuilder 2.90.0, numpy at four decimals
(`np.set_printoptions(precision=4, suppress=True)`); C is atom 0, O atom 1,
the hydroxyl H atom 5:

```python
>>> from molbuilder.postprocess import vibration, states
>>> v = vibration(run_folder)                    # the carried run, copied into a tree
>>> v.bonds                                      # C-O, three C-H, O-H
((0, 1), (0, 2), (0, 3), (0, 4), (1, 5))
>>> v.bond_zero_point_widths_ang
array([0.0466, 0.0765, 0.0779, 0.0779, 0.0682])
>>> f = v.mode(1).bind(states.thermal(temperature_k=300.0)).frames(3)
>>> bs = f.bond_stretches
>>> bs.straight_line_stretch_ang[1], bs.first_order_ang[1]       # frame 2 of 3, q = +0.4725
(array([0.0003, 0.0079, 0.006 , 0.006 , 0.0929]), array([-0.    , -0.    , -0.0019,  0.0019, -0.    ]))
>>> bs.said[0]
"the straight-line move of mode 1 stretches O–H (atom indices 1 (O), 5 (H)) by 0.0929 Å beyond its first-order change at frame 2 of 3, 1.36 times that bond's zero-point width (0.0682 Å): more than that width, so the frames leave the harmonic picture there"
>>> v.mode(3).bond_change_per_q_per_amu12        # the C-O stretch: C-O's change per unit Q
array([-0.3352,  0.0044,  0.0118,  0.0118, -0.0084])
>>> v.mode(3).bond_stretches([0.2147, -0.2147]).first_order_ang
array([[-0.072 ,  0.001 ,  0.0025,  0.0025, -0.0018],
       [ 0.072 , -0.001 , -0.0025, -0.0025,  0.0018]])
>>> v.mode(3).bind(states.thermal(temperature_k=300.0)).frames(3).bond_stretches.said
()
```

The torsion's frames lengthen O–H by 0.0929 Å, none of it first order —
1.36 times the bond's width, said; the stretch changes C–O by ∓0.072 Å, all
of it first order, its largest straight-line stretch a C–H's 0.0015 Å, 0.02
widths, unsaid but stated in its line.

---

## 5. The frame set it writes

**One writer**, a function of `vibration_frames` handed on by
`postprocess`, in two forms:

- `write_frame_set(path, frames)` for the recipes — `frames` a `Frames` or a
  `Snapshots`, which bring their vibration, their state and their rows;
- `write_frame_set(path, positions_ang, weights, *, vibration, rows=(),
  frame_rows=(), frame0_rows=None)` for a person's own frames — `rows` a
  list of `{name, value, unit, note}`, the structure model's row,
  `frame_rows` one such list per frame given
  ([`model/structure.md`](?doc=model/structure.md) § 2.2d–2.2f:
  `set_customized`, `with_frames`), and `frame0_rows` the person's rows for
  a frame 0 the writer prepends; each row's unit in one place
  ([`model/structure.md`](?doc=model/structure.md) § 2.2d: blank where its
  name carries it, any spelling for a number whose name carries none — `"1"`
  for a count — none for a text). A person's
  frame row — in `frame_rows` or `frame0_rows` — named like one of the
  writer's own — `weight`,
  `displacement_ang`, `max_atom_displacement_ang` — or a person's structure
  row named like its provenance rows — `vibration_run`,
  `vibration_result_sha256`, `mass_source`, `frequency_scale` — is refused
  by name. So, by name (`FrameSetError`), are a pair already at the path
  (asked before anything is read), a recipe's frames whose mode's state
  records nothing to bind again — a distribution of a person's own class,
  which can be drawn from and placed but not read back (§ 9.1's
  `to_record`) — a mode's set read back with no state for its mode: without its
  vibration (given it, its state is bound again) or written before 2.85.0,
  which records none (written again as a person's frames) — and a snapshot
  set read back without its vibration (given it, it is written again), a
  person's set read back (a `FrameSet`: written again as a person's frames,
  its positions and weights, leaving out the writer's own rows), a
  person's frames given without their vibration or their weights, or with
  weights or frame rows not one per frame, weights that are not every one a
  finite number or do not sum to 1 within the container's tolerance (the
  weights' rule, [`model/structure.md`](?doc=model/structure.md) § 2.2f,
  asked of the rows `frameset.read` reads), a row that is no mapping
  `{name, value, unit?, note?}` (in `rows`, `frame_rows` or `frame0_rows`),
  a set of one frame (a frame set holds two frames or more,
  [`model/structure.md`](?doc=model/structure.md) § 2.2f: one frame is the
  relaxed geometry alone, the structure itself), and a recipe's frames given
  the weights, vibration or rows it brings. A vibration read from its result
  file rather than its run's folder writes a set with no `vibration_run`,
  said with the way on — read the run's folder, `vibration(run_folder)`.

Both go through the structure's one writer. `path` is a path as Python takes
one — from the projects tree's doors (`topic_dir`, `structure_dir`), so the
set lands in the structure topic a transport citation reads and a mistyped
topic is refused by name; the command line and the page read theirs from the
projects tree (§ 6). It returns `Written(path, n_frames, said)`: the pair
written, its frame count — a prepended frame 0 among them — and what it said.
A recipe's object already stands for the set as written (§ 3.3), so its
items are the file's frames one for one; a person's frames given without the
relaxed geometry first are the file's frames 1 … after the prepended one.

| it writes | how |
|---|---|
| **frame 0, the set's reference** ([`model/structure.md`](?doc=model/structure.md) § 2.2f) | the relaxed geometry — this rule's one home: a mode's own set with an odd rule has its node there, at the rule's weight; an even rule's set and a snapshot set get it prepended at weight 0; a person's frames keep their first frame as frame 0 where it **is** the relaxed geometry as a pair holds positions — within the structure's one rule of two places (`structure.SAME_PLACE_ANG`, $10^{-6}$ Å: a pair's six decimals, so a set read back and written again is the set it was; the user, 2026-11-24) — the relaxed geometry written there exactly, as `v.displaced({})` or a node at $Q = 0$ gives it (§ 4: every rule's middle node is 0 exactly); a first frame farther off is no frame 0 and gets it prepended at weight 0. Exact in memory; the file holds every position to $10^{-6}$ Å, as every pair does |
| **a prepended frame 0's rows** | for a recipe, every frame row its other frames state, at its value there: `q_amu12_ang` 0 (a mode's own set's; a snapshot set's per-mode coordinates are `info.sampling`'s, frame 0's all zero), `node_sigma` 0, `displacement_ang` 0, `max_atom_displacement_ang` 0, `weight` 0; for a person's frames, the writer's own measured rows computed there, `weight` 0, and the person's `frame0_rows` — a person's frame row absent at frame 0 said |
| **each frame's `weight`**, the one row a calculation reads | as given, every frame's a finite number and their sum 1 within the container's tolerance ([`model/structure.md`](?doc=model/structure.md) § 2.2f) — a recipe's always (a rule's weights sum to 1, a snapshot's are $1/N$, a prepended frame 0's 0), a person's refused by name otherwise |
| **each frame's measured rows**, for every set | `displacement_ang`, `max_atom_displacement_ang` — computed from the coordinates alone |
| the provenance, as rows | `vibration_run`, `vibration_result_sha256` (the JSON's, § 1), `mass_source` (the vibration's, `v.mass_source`), `frequency_scale` where one was applied |
| **the maker's assumptions**, one row | `assumptions`: the harmonic modes, each mode's state, their independence, for snapshots the statistics of a finite set, and what frames of a vibration assume — the electron fast against the vibration, no inelastic step or polaron shift in a frame average, one state at every voltage — science § 7's items 1–4, the sentences it asks to be stated beside the numbers, carried as written by any calculation like every row; a person's set carries the person's own `assumptions` row, or none, said |
| the masses | the pair's `mass_amu` channel, every atom's — the vibration's (`v.masses_amu`): the result's own, or those `with_masses` gave |
| what made the frames, as rows with their meanings | § 5.1's; for a set the person built, the rows and frame rows the person gives |
| **what the state was bound from**, a mode's own set | `info.state`, the mode's state's record (`d.to_record()`): a chain's — `{"chain": [{"step", "values"}, …], "temperature_k", "temperature_from"}`, the chain as given, its steps in order, and the temperature an open start took — or a distribution's, `{"distribution": {"family", …}}`, its family and numbers (§ 9.1); bound again when the set is read back. *Example*, one photon on a 200 cm⁻¹ mode at 300 K: `{"chain": [{"step": "thermal", "values": {"temperature_k": 300.0}}, {"step": "add_quantum", "values": {}}], "temperature_k": 300.0, "temperature_from": "given"}`, beside the rows `temperature_k` 300, `mean_quanta` 2.24, `quantum` 1, `sampling_rule` `gauss`, no `quanta` row, and `assumptions` holding *thermal at 300 K (0.621 mean quanta); one quantum added* — a thermal set at 300 K writes `temperature_k` 300 too, told apart by `info.state`, `sampling_rule` and its words |
| per-frame coordinates along every mode | `info.sampling`, from the snapshot recipe only — everything that made its frames: `modes` (included), `background` (the motion's chain or distribution, its record as above, with `temperature_k`, `temperature_from` and `classical`), `frequency_scale`, `states` (each mode's state's record, with its mode's `frequency_cm1`), `set_apart`, `mode_selection` (the steps that chose the modes, where a selection chose them), `left_out`, `notes`, `antithetic`, and `q_amu12_ang`, each frame's coordinate along each mode, indexed as the set is written (frame 0's all zero); read back by `read_frame_set`, its motion rebuilt whole, each mode's record bound again |
| frame 0's `info.calculation` | `v.relaxation_calculation` (§ 1) |

The pair's `info` and channels travel with it wherever a structure travels —
into a composed junction, and with the junction's structure into a transport
calculation's sidecar and data file (`structure_json`), cited whole as the
structure ([`model/structure.md`](?doc=model/structure.md) § 2.2f).
Transport reads of it what § 0 says, and of the maker's nothing.

**What it checks is what it owns**: the same atoms, order, labels and box in
every frame, and every held atom where frame 0 has it — true by
construction for the recipes, every $\mathbf L$ zero on every held atom; a
person's frames moving a held atom are written and said, never refused.
Which atoms are the leads is transport's to know: a calculation citing the
set says which electrode atoms its frames move beyond the leads' tolerance
([`engines/transport.md`](?doc=engines/transport.md) § 2a.9), running as set
— the writer never says it. **What a recipe's frames do to each bond** is
said where a straight-line stretch exceeds its bond's zero-point width —
the sentence of § 4.1, in `Written.said`, the set written as asked; a
person's own frames carry no mode coordinate to split a bond's change by,
and none is said of them.

**A mode at a scaled frequency** (`m.with_frequency(...)`,
`v.with_frequency_scale(...)`) writes the frequency and $Q_{\mathrm{zp}}$ its
frames were placed for, and its unscaled frequency beside them — the
result's own, or the harmonic one at the vibration's masses
(`result_frequency_cm1`, § 5.1).

One pair, `.xyz` and `.molstruct.json`; **a pair already at the path is
refused**, never written over: a calculation citing it is pinned to it.

**Reading a set back** — `read_frame_set(path, *, vibration=None)` — returns the set **as written, every frame, frame 0 included**: a
`Frames` (a mode's own set; its `mode_distribution` its `info.state` bound
again to its mode at the set's frequency, of its vibration — the one given,
or the run its `vibration_run` names reopened through `vibration_of_run`
(§ 1); `None` where that run does not read, said; where the set records no
`info.state` — a mode's set written before 2.85.0 — its frames, weights,
coordinates and moves whole, said once that it records no state, its run not
reopened and no vibration asked for: no reader of its rows as a state, the
user's choice of 2026-11-26),
a `Snapshots` (a sampled set, from `info.sampling`, each mode's recorded
state bound again — a snapshot set written by 2.82–2.84, its motion recorded
the old way, with no `background`, is refused by name, not read, the user's
choice of 2026-11-26), or a `FrameSet` (a set a person built: its positions,
weights and rows as written). Read back as in
memory, item $i$ is frame $i$ (§ 3.3). **One shape for all three**: `q_amu12_ang` an
array (frames × modes — one column for a mode's own set),
`mode_index_1based` (modes,), `positions_ang` (frames, atoms, 3), `weights`,
`max_atom_displacement_ang`, `max_atom_mode_index_1based` (frames,), `said`,
and `rows` — the set's rows as written, the structure's own reader's
(`frameset.read`, a `frameset.FrameRows`: the structure's rows, each frame's,
the weights), which `weights_for_set` takes (§ 7); `exact_to_degree` on
`Frames`, `seed`, `antithetic` on `Snapshots`. **A set's geometries are
the file's**: a `Snapshots` read back holds them as `written_positions_ang`,
and its `positions_ang` are those, so `write_frame_set(path, back)` writes
them again; where its motion binds, its frames are made again from each
frame's coordinates on its vibration's modes — its moves, its largest moves
and its bond check those — and a disagreement with the file's beyond the
pair's $10^{-6}$ Å is said in one sentence, never put in their place. A
mode's own set read back is the same: its `positions_ang` the file's, and
where its state binds, its frames made again on its mode and a
disagreement said in the same sentence. At other masses, this machine's
eigensolver may turn a degenerate set, or a mode's sign, otherwise than the
writer's did
([`engines/vibration.md`](?doc=engines/vibration.md) § 6.11 § 6). `rows` is `None` on a set made in memory,
written or not; a set read back carries them. A set
is a `Snapshots` only where it holds `info.sampling`, a `Frames` only where
it states the toolkit's own rule (§ 4) — `sampling_rule` `gauss-hermite` or
`gauss` and `sampling_nodes`, its degree $2m - 1$ — its mode's number,
frequency and zero-point amplitude read, and every frame states its
coordinate; any other — a set a person built, in the vocabulary's names or
not — a `FrameSet`, said only where it states a mode's or a snapshot set's
rows not written the toolkit's way. A structure of one frame is no frame set,
refused by name; so is a set whose weights break the rule — a frame stating
none, one not a number, a sum off 1 — naming them and the way on,
`frameset.with_weights` or `frameset.equal_weights`
([`model/structure.md`](?doc=model/structure.md) § 2.2f). A recorded state or motion that does not bind again — a
hand-edited step, say — is said, the set read without it. A vibration given that is no
vibration, or not the set's — its result's sha256 not the set's
`vibration_result_sha256` — is refused by
name, whichever kind the set is, as a motion refuses another vibration's
state (§ 3.1); a vibration given at another frequency scale than the set's
is brought to the set's (its `frequency_scale` row); a run reopened whose
result is not the set's reads the set without it, said with the way on —
give the vibration it was written from. **A set at other masses** — its
`mass_amu` channel not its vibration's masses — is read with its vibration
brought to the set's masses first (`with_masses` on every atom of the
channel, each other one keeping its mass; then its frequency scale, as
above), so its state binds to the modes
at the masses it was written at — within a degenerate set, the mode this
machine's eigensolver gives ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 6.11 § 6), the set's frames staying the file's as written (above). Its
mode's frequency is the mode's own at those masses wherever the set's
agrees with it within the check on read's tolerance — the one rule of two
frequencies, $\lvert\lambda - \lambda'\rvert \le r\Lambda$
([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6): another process's
eigensolver may give the last bits otherwise — never a frequency given
beside it, which a set written again would state as a scale. Where
`with_masses` refuses — a result that stores no force constants, a channel
naming an atom the vibration has not — the set is read without its
vibration, said. A mode's own set read back is bound
to the temperature it was bound at, as recorded, its source as recorded. Read
without its vibration — none given, and the run its `vibration_run` names
not read, or none named — a set still gives its geometries, weights, moves
and analyses, its words saying why it has no vibration (first in `said`). A set that states no
frame set's rows, or a pair that does not read, is refused by name
(`FrameSetError`).

### 5.1 The vocabulary, row by row

The vocabulary is the toolkit's — one table in `vibration_frames` (the names,
kinds, units and meanings) — and a person's script may write the same
names. Every row the toolkit writes carries its meaning as its `note` — the
table's meaning below, in plain text, one meaning a row: where a row reads
differently by the kind of set, its meaning says each kind's reading
(`quantum`, `temperature_k`: a mode's own set's state, a snapshot set's
background) — **the set's own information, its own** —
no other module interprets it, and transport's pages show each row by its
stored name, value and unit alone
([`engines/transport.md`](?doc=engines/transport.md) § 3.8.1, the user,
2026-11-26). A row's unit is said in one place
([`model/structure.md`](?doc=model/structure.md) § 2.2d): a name that carries
its unit (`frequency_cm1`, `temperature_k`, `displacement_ang`,
`zero_point_amplitude_amu12_ang`) leaves `unit` blank, and a number whose name
carries none states `1` in it (—); each row's unit in the table is its
name's (`Row.unit`, `units.unit_of_name`). A set an earlier molbuilder wrote
is read as written — its counts stating no unit, a unit-named row's unit
written again (not kept) — and read the same; the calculation checks nothing
of it. Two rows are sentences — the maker's `assumptions` and a snapshot
set's `set_apart_modes`.

| where | name | kind | meaning | unit |
|---|---|---|---|---|
| the `.xyz` | every frame's coordinates | given | frame 0 the relaxed geometry the modes were taken at, the set's reference; frames 1… displaced along the modes | Å |
| the `mass_amu` channel | each atom's mass | given | the masses the modes' coordinates are weighted by — the vibration result's own, `equilibrium.masses_amu`, which the vibration's deck stated and its analysis weighted the Hessian by, or, for a vibration at other masses (`v.with_masses`), those, its modes diagonalised at them; every atom, a positive finite number | amu |
| the structure's rows | `vibration_run` | given | the vibration run the modes were read from — its folder in the projects tree; absent for a vibration not read from its run's folder, said | — |
| | `vibration_result_sha256` | given | the sha256 of that run's result JSON | — |
| | `mass_source` | given | which masses the `mass_amu` channel holds, by name, and so which $Q$ is measured with; `standard atomic weights`, a molbuilder vibration's: the isotope-averaged standard atomic weights (`chemistry.atomic_mass`) the vibration's deck stated, as its result states them; for a vibration at other masses, each atom whose mass is not the result's and its mass — `standard atomic weights but atom index 3 (H) 2.01410177812 amu` (`v.mass_source`); every $\mathbf L$ is normalised with the masses the channel holds, $\sum_A m_A \lvert\mathbf L_A\rvert^2 = 1$ | — |
| | `frequency_scale` | given | the factor every mode's frequency was scaled by (`v.with_frequency_scale`), each pattern kept; absent when none | — |
| | `assumptions` | given | the maker's assumptions, in words — what the weights' average holds under: harmonic modes, each mode's state, the modes' independence, for snapshots every mode not included at the relaxed geometry (an imaginary one named: no harmonic state) and a finite set's statistical error, and what frames of a vibration assume — the electron fast against the vibration, the state the same at every voltage ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 7, items 1–4); a person's set, the person's own | — |
| | `sampling_rule` | given | the recipe, by name, that placed the frames and gave their weights: `gauss-hermite` — a bell curve's Gauss rule, a thermal or classical state's, or a bell curve the person gave; `gauss` — any other distribution's own Gauss rule ($n$ quanta, a photon on a warm mode, a list), its state in `info.state`; `monte-carlo` — snapshots of every included mode drawn from its state, each frame of weight $1/N$; a set the person built, the person's words | — |
| | `sampling_nodes` | given | a mode's own set: $m$, the rule's number of nodes, one frame at each (for example 3: a thermal set's $q = 0, \pm\sqrt3\,\sigma$, weights $\tfrac23, \tfrac16, \tfrac16$) | — |
| | `samples` | given | a snapshot set: $N$, the snapshots drawn — the frames after frame 0 | — |
| | `seed` | given | a snapshot set: the seed, a whole number 0 or more, each mode's stream is keyed by (with the mode's number) | — |
| | `start` | given | a snapshot set: the first snapshot of the seed's sequence drawn — 0, or where a set continues another (`sample(..., start=)`), its snapshots `start` … `start + samples − 1` | — |
| | `rng` | given | a snapshot set: the generator, `numpy PCG64, SeedSequence([seed, mode, 0])`, and numpy's version — the same seed gives the same frames on the same numpy | — |
| | `antithetic` | given | a snapshot set: 1 when each snapshot is followed by its mirror (frames $2j-1$ and $2j$ a pair), 0 when every snapshot is drawn alone | — |
| | `modes` | given | a snapshot set: the modes included, by number ("every real mode" when all) — how a selection chose them in `info.sampling`'s `mode_selection` | — |
| | `set_apart_modes` | given | a snapshot set: each mode given a state of its own, in words — its state and its frequency where it is not the unscaled one, as `Motion.set_apart_modes` says them, e.g. "mode 7: 1 quantum exactly; mode 7 at 672 cm-1, the result's 700; mode 15: thermal at 77 K (0.0244 mean quanta), the motion's temperature" — at other masses "…, the harmonic one at the vibration's masses 700"; absent when none | — |
| | `quantum` | given | 1 when the set's state is quantum — zero-point motion included — 0 when classical: a mode's own set its chain's (absent for a distribution the person gave, which says neither); a snapshot set its background's, where a mode not set apart keeps it (absent where every mode is set apart), each set-apart mode's own in `info.sampling` | — |
| | `mode_index_1based` | given | a mode's own set: which mode, counted as the vibration result counts it (`index_1based`) | — |
| | `frequency_cm1` | given | a mode's own set: the wavenumber its frames were placed for — the result's own, the harmonic one at the set's masses (`mass_source`), or a scaled one, the unscaled then in `result_frequency_cm1` | cm⁻¹ |
| | `result_frequency_cm1` | given | a mode's own set at a scaled frequency: the mode's harmonic wavenumber before the scale — as the result states it, or at the set's masses where they are not the result's; absent when `frequency_cm1` is unscaled | cm⁻¹ |
| | `zero_point_amplitude_amu12_ang` | given | a mode's own set: the zero-point amplitude $Q_{\mathrm{zp}} = \sqrt{\hbar/2\omega}$ at `frequency_cm1` | amu½·Å |
| | `temperature_k` | given | the temperature of the state's start — a thermal or classical one's, whatever follows it (`info.state`'s steps say what does: a set of one photon on a warm mode states the warm mode's temperature): for a mode pumped at random moments its effective temperature, the one whose thermal state holds the same mean number of quanta ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2a.1; `oscillator.bose_einstein_temperature`); a snapshot set's background's, where a mode not set apart keeps it. Absent for a start of none — the ground state, a level, a thermal state named by its mean — and a distribution given | K |
| | `quanta` | given | a mode's own set of $n$ quanta exactly — a chain whose one form is a level, `level(n)` or the ground state with $n$ quanta added: $n$ | — |
| | `mean_quanta` | derived | a mode's own set: the state's mean number of quanta **after every step** `info.state` records — a thermal start's own mean is said in the `assumptions` row (*thermal at 300 K (0.0361 mean quanta); one quantum added* beside `mean_quanta` 1.072 on a 700 cm⁻¹ mode) — in closed form where its chain is a family, $\sum_n n\,p_n$ of its list otherwise (§ 9.1); absent for a classical state and a distribution given, which count none | — |
| | `spread_amu12_ang` | derived | a mode's own set: the r.m.s. of the state the frames sample, $\sigma = \sqrt{\langle Q^2\rangle}$ — $Q_{\mathrm{zp}}\sqrt{2\bar n+1}$ for a quantum state of mean $\bar n$ ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2a) | amu½·Å |
| | `max_displacement_ang` | measured | a mode's own set: the outermost move — $\max_A\lvert\Delta\mathbf R_A\rvert$ at the outermost frames, $= \lvert q_{\mathrm{out}}\rvert\max_A\lvert\mathbf L_A\rvert$ for any state (`d.outermost_move`) — the check against a bond length | Å |
| each frame's rows | `displacement_ang` | measured | the frame's plain displacement from frame 0, one number per frame, $\sqrt{\sum_A\lvert\Delta\mathbf R_A\rvert^2}$ over every atom — no masses; the atoms' move vectors themselves are the toolkit's `atom_moves_ang` | Å |
| | `max_atom_displacement_ang` | measured | its largest single atom's, $\max_A\lvert\Delta\mathbf R_A\rvert$ | Å |
| | `q_amu12_ang` | derived | a mode's own set: the frame's position along the mode, the mass-weighted normal coordinate — one number for the whole mode, every atom displaced by $q\,\mathbf L_A$: its size $\sqrt{\sum_A m_A\lvert\Delta\mathbf R_A\rvert^2}$, its sign the side of frame 0 it sits on; a node of the rule, or 0 for a prepended frame 0. A snapshot set's per-mode coordinates are its `info.sampling`'s | amu½·Å |
| | `node_sigma` | derived | a mode's own set: the same position in units of the state's spread, $q/\sigma$ | — |
| | `weight` | given | the frame's share of the average: `Σ_f weight_f X_f` is the recipe's estimate of the average of `X` over the motion the set samples — a Gauss rule's weight at its node, $1/N$ for a snapshot, 0 for a prepended frame 0. A share of the average, not the chance of finding the molecule at the frame ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b.4) | — |

*Given* is stated by the vibration result, the person or the recipe; *measured* is
computed from the coordinates alone; *derived* is computed from the others by
the formula shown.

---

## 6. Who calls it

| caller | what it asks |
|---|---|
| a person's script or notebook | any of it, through `molbuilder.postprocess` |
| `molbuilder frameset from-mode RUN --mode M (--temperature T \| --mean-quanta N \| --quanta N) [--nodes 3\|5\|7] --out PAIR.xyz` — `RUN` the vibration run's folder, read by `vibration_of_run` (§ 1), and `PAIR.xyz` the pair, each read from the projects tree as `--bundle` is; it prints the mode's state in the set's words, its mean quanta and $\sigma/Q_{\mathrm{zp}}$, each frame — named from 1 — its $q/\sigma$, largest atom move and weight, the bond check's numbers (§ 4.1: the largest straight-line stretch against its bond's zero-point width, `ModeFrames.straight_line_stretch`), and where the pair is; the sentence a note where the stretch exceeds the width | a mode's own set, its state asked every time — the user's decision ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.11 § 9 item 2) — as a chain: `vibration_frames.doors_chain(temperature_k=, quanta=, mean_quanta=)` makes the one option given its chain — `--temperature T` `states.thermal(temperature_k=T)`, `--mean-quanta N` `states.thermal(mean_quanta=N)`, `--quanta N` `states.level(N)` — none, two, or a value that is none refused by name (`StateRefused`), never the record's temperature assumed; then `vibration_frames.frameset_from_mode(run, *, mode, out, chain, nodes)` binds it to the mode (§ 2), takes its frames and writes them by the one writer — the frame count one of `OFFERED_NODES` (three, five or seven) and the pair's name refused by name before the run is read, a state refused a usage error (exit 2); many quanta — beyond 1 eV in the mode (`HARMONIC_LIMIT_EV`, the user's choice of 2026-11-24) — said in a note, the set written as asked |
| the spectrum viewer's *Write frame set…* on the selected mode: its state, the number of frames, and the readout under them ([`web/spectra.md`](?doc=web/spectra.md) § 4.3, the page's own design) | a mode's own set (§ 4) through the doors' set: the page's choice as a chain (`doors_chain`, the write door; `read_state_ask`, the load door's `frameset_state`), `frameset_from_mode`, its run read by `vibration_of_run`; its readout, the load door's, `readout(m, chain)` — the mode's state's mean quanta, its spread against its zero-point one, the outermost move for each offered frame count, the bond check's line for each (`straight_line_stretch`, § 4.1), its words; many quanta — beyond 1 eV in the mode, ⟨n⟩ h c ν̃ (`HARMONIC_LIMIT_EV`, the user's choice of 2026-11-24) — said in its note and asked to confirm before writing, never refused |
| the PySCF probe, at the frame rule's nodes ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.8, § 6.11 § 4) | a mode's own nodes (§ 4) for its thermal state at the probe's temperature, by `vibration.probe_rule` — the state's Gauss rule a mode's own set is made by — at the counts the doors offer (`vibration.OFFERED_NODES`) |
| the example notebook (§ 6.1) | the pieces § 6.1 lists |

### 6.1 The example notebook

`vibration-frames.ipynb` — **molbuilder's own, shipped with it** in
`molbuilder/data/examples/`, saved with its outputs — runs the pieces of this
chapter listed below on a real vibration, so it is a check as well as a
demonstration *(the user, 2026-11-23: "an example jupyternotebook that can
open a calculation result folder and generate some mixing/plots as the
demonstration/example/tests to validate these calls")*:

- **where a person meets it**: in the projects tree's `notebooks/examples/`,
  where `molbuilder examples` and every installation write molbuilder's
  example notebooks
  ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 2.6)
  and the Jupyter tab opens them. Its kernel is `molbuilder-jupyternb`,
  molbuilder's source on its path as [`web/jupyter.md`](?doc=web/jupyter.md)
  § 7 states — frame sets are made there through the toolkit;
- **its input — a vibration run's folder**: a staggered PySCF methanol —
  twelve modes, among them a stiff, infrared-active C–O stretch and the soft
  methyl torsion — its record's temperature 300 K, made down molbuilder's
  road (`molbuilder describe` → `jobset prep` → `jobset launch`) by
  `tools/make_example_runs.py` in a projects tree and a configuration of its
  own, which copies the three files the toolkit reads — the description
  `task.json`, the run's own record `01_freq/run-0/calcdir.json` and the
  result `01_freq/run-0/methanol.spectra.json`; no data file, which nothing
  here reads — into `molbuilder/data/examples/vibration-frames-run/methanol/`,
  then runs the notebook and saves it with its outputs. The notebook reads
  that folder from molbuilder's package (`molbuilder.data_dir()`) — never
  from the person's tree, where it would show as a calculation — and copies
  it into a temporary projects tree, a new one at each *Run All*. To read a
  vibration of one's own — in a copy saved under another name, since an
  example changed is replaced at the next `molbuilder examples` or
  installation ([`execution/project-layout.md`](?doc=execution/project-layout.md)
  § 2.6) — `carried` names that calculation's folder (the one holding its
  `task.json`) and `run_folder` its vibration run; what is this
  methanol's alone says so where it stands — its mode count, a non-linear
  molecule with nothing held; the torsion warm against the stiff modes; and
  its C–O bond, which the stiff mode is found by and the torsion's turn and
  the map's mirror plane are measured against;
- **its provenance first**: `vibration(run_folder)` and what it read — `v.run`,
  `v.result_sha256`, the JSON's, checked against the bytes of the run's
  result (`postprocess.openable`, the run door's choice), `v.relaxation_calculation`
  — `None` for a PySCF run, whose deck records no settings — and
  `v.relaxation_said`, why: every set written of it says it is no transport
  citation (§ 1);
- **its output**: every frame set into that temporary tree, so *Run All* runs
  twice;
- **its numbers computed, never typed**: each mode's $\sigma_T/Q_{\mathrm{zp}}$
  and thermal quanta at 300 K from the run, against science § 2d.3's
  $\sigma^2 = Q_{\mathrm{zp}}^2(2\bar n + 1)$ from CODATA's constants — the
  torsion, the softest mode, warm where the stiff modes sit at their
  zero-point motion. The torsion appears **only there**, and its harmonic
  width is said to be a model, its numbers computed: at its three frames'
  outer nodes the hydroxyl H turns about the C–O bond by tens of degrees,
  which the mode's straight-line pattern makes an O–H stretch — a hindered
  rotation, outside the harmonic picture (science § 7, item 1);
- **the modes the snapshots move, chosen from the run** *(the user,
  2026-11-27: "Leave it out")*: every snapshot set moves the stiff modes
  alone — the modes a frame set is for, a soft one left out of a motion
  (science § 2e.2, § 2c.5) — by the selection a person makes,
  `v.mode_selection()` in steps and `v.motion(chain, modes=selection)` (§ 3.1),
  here every real mode but the torsion found above,
  `v.mode_selection().drop([k_t])`, never typed; every closed form, the
  covariance and the model response over the modes it moves, and every move
  the notebook prints theirs;
- **the stiff mode, found from the run** *(the user, 2026-11-27: "A stiff
  mode"; science § 2e.2: the modes a frame set is for are stiff against
  $k_BT$)*: the C–O stretch, the mode whose motion changes the C–O bond length
  most per unit $Q$ — $\lvert(\mathbf L_{\mathrm C} - \mathbf L_{\mathrm O})
  \cdot\hat{\mathbf u}_{\mathrm{CO}}\rvert$ from its eigenvector over the atoms
  — never typed; its infrared intensity read from the result
  (`postprocess.infrared_view`); and the harmonic picture read for it — one
  photon puts well under 1 eV into it, science § 7, item 1's mark, which the
  torsion passes too: a mark, not a bound — its photon set's largest move and
  the C–O change it makes printed beside the bond, to be read against it;
- **a model response, said as a model**: $X(Q) = e^{\sum_k a_kQ_k}$ over the
  modes the snapshots move, each $a_k = c_k/\sigma_k$ of a chosen $c_k$ — 0.6
  on the C–O stretch, $\pm 0.15$ on every other. The 0.6 is a model's:
  [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
  § 4.3's example of a strongly lopsided response, $a\sigma = 0.6$ for a
  contact bond, put on the stretch the photon excites so the response is
  curved and lopsided along it — not methanol's tunnelling; read as a decay
  with the C–O length, $2\kappa = a/\lvert dR_{\mathrm{CO}}/dQ\rvert$, which
  the notebook prints, a model's number. It stands for a property
  computed at each frame, its average over every state a closed form (science
  § 2b.5: a thermal mode's $e^{a^2\sigma^2/2}$; its $n$-quanta row summed over
  a list's chances, § 2e.1, $\sum_n p_n\,e^{\lambda^2/2}L_n(-\lambda^2)$,
  $\lambda = aQ_{\mathrm{zp}}$; the molecule's the product of each mode's own);
- **asserts as well as plots**, each against the science, each tolerance from
  the science — science § 2e.6's one epsilon where two numbers are one to
  rounding; CODATA's constants against molbuilder's within $10^{-8}$, which
  states its zero-point constant to eight figures (science § 2b.1); five
  standard errors of a statistic whose error the science gives (for the model
  response $X(Q)\,X(-Q) = 1$, so a paired set's pair-mean variance is
  $\tfrac12(\langle X^2\rangle + 1) - \langle X\rangle^2$, its error known
  before the draw); a draw's distribution function within $10^{-9}$ of its
  normal number's (science § 2d.5); a rule's remainder past the degree it is
  exact to — and each plot named:
  - *each mode's draws against its state's density* — the C–O stretch thermal
    and with two quanta: each draw the point where its distribution function
    reaches its normal number's (science § 2d.5), the mean square and the
    fourth moment science § 2b.3's;
  - *two kinds of quanta side by side* at the same mean — `states.level(1)`,
    `states.thermal(mean_quanta=1)`: two distributions, two Gauss rules
    (science § 2b.4's $0, \pm\sqrt5\,Q_{\mathrm{zp}}$ at 0.4, 0.3, 0.3; the
    bell curve's $0, \pm3\,Q_{\mathrm{zp}}$ at $\tfrac23, \tfrac16, \tfrac16$)
    — and *one photon on the C–O stretch*, `states.thermal(temperature_k=300)
    .add_quantum()`, against both (its mean $2\bar n + 1$, its share in
    level 1 $1/(\bar n + 1)^2$); *a detected anti-Stokes event*,
    `.remove_quantum()`, and *two events in a row*, a photon then an
    anti-Stokes event, each against its list built from science § 2e.2's
    rules;
  - *one snapshot's displacement map*, seen across the C–O bond and along it,
    this methanol's mirror plane edge-on in both, every atom drawn and
    labelled, its title saying how much of the largest move each view shows;
    and the snapshots' displacement of each atom against science § 2b.5's
    covariance;
  - *the average against its closed form as $N$ grows* — a motion with *one
    photon on the C–O stretch* set apart, `with_mode(stretch,
    states.thermal(temperature_k=300).add_quantum())`, every other mode it
    moves thermal: the stretch's column the photon's own draws, never a
    stand-in's,
    the molecule's average the product of each mode's own factor, its error
    from the pair means;
  - *an antithetic pair's cancellation*, and `parts` on an odd and an even
    response, and on $X$ against science § 5.5's even and odd shares;
  - *a set against its variation in one mode*, one seed: the photon on the
    C–O stretch against the thermal set, every other mode's column identical,
    the difference against the closed forms' with its error, smaller than two
    seeds give;
  - *more frames later*: the same seed drawn further (`start=`), each part
    written as a set of its own, the two calculations' results put end to end
    with each set's stored weights — frame 0 left out, each set's weights its
    share of the whole (§ 7's worked lines) — their average and error the one
    set's of both;
  - *a set written and read back*: `read_frame_set` reopening its run in the
    temporary tree, its frames, weights and rows as written
    (`written_positions_ang`, `rows`), the file's own geometries drawn, the
    results paired with its frames by the file, item $i$ frame $i$;
  - *a mode's own set*: the C–O stretch's thermal set and its photon set, each
    by its own rule, against the thermal set re-weighted to the photon
    (`weights_at(q, written=…)`, and `weights_for_set` on the set's rows read
    back): the re-weighting said — the share beyond, exact to degree $m$ at
    least — and averaging the photon worse than the photon's own set; frames
    placed for the state weighted for it, its own rule.

**Its test**, `tests/test_vibration_frames_notebook_e2e.py`, runs **every
notebook molbuilder ships** — this one, and transport's by hand with no run
of the person's named, its last cells skipped
([`engines/transport.md`](?doc=engines/transport.md), *The script, and the
notebook*) — as a person opens it: written into a projects tree of the
test's own by the door installation asks (`projects.write_examples`), each
run from its folder there by `nbclient` on `molbuilder-jupyternb`'s own
Python named by its path (`nbclient` and `nbformat` declared in that env's
recipe, [`ops/installation.md`](?doc=ops/installation.md) § 3), its kernel's
environment `jupyter.notebook_environment`'s on a base cleared of
molbuilder's settings — its saved outputs cleared first, *Run All* twice in
one kernel, every code cell run with no error, every cell that draws (tagged
`plot`) drawing its figure, the notebook's own asserts the checks, and the
tree holding afterwards exactly the examples written, as written. Its saved
outputs are not compared: they hold the last digits of the numpy the tool ran
it on, which an upgrade of that env changes with nothing wrong.

---

## 7. What it does not do — and the analyses of a set's results

It runs no calculation and averages none: the result of a calculation over
the frames, and its average at the frames' weights, are that calculation's
([`engines/transport.md`](?doc=engines/transport.md) § 2a.12). These
analyses of those results are the toolkit's:

**The weights for another motion — a mode's own set.** The same frames'
results averaged for another state — another temperature, $n$ quanta, a
photon on the warm mode: the weights from each frame's coordinate and the
state, bound to the mode
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.4):

```python
w = v.mode(7).bind(states.thermal(temperature_k=600.0)).weights_at(q_amu12_ang)
                   # the one weights result, dist.PointWeights(weights, exact_to_degree,
                   # own, beyond, below_zero, said); written=the frames' own weights,
                   # where they have them
w.weights          # each frame's weight for that state, summing to 1
w.beyond           # the share of the state's motion beyond the outermost frames, both sides
w.exact_to_degree  # the degree the weights reproduce the state's averages to:
                   # m - 1 at least, one more for an odd number of symmetric frames
                   # and a symmetric state, 2m - 1 for the state's own Gauss rule
w.said             # frames placed for another motion: the share beyond, three frames
                   # blind to the shape; any frames: a weight below zero
```

`exact_to_degree` is the degree to which the weights reproduce the state's
averages of $1, Q, Q^2, \dots$, each checked: at least $m - 1$ — the $m$
averages the weights are solved for — one more for an odd number of
symmetric frames and a symmetric state (the odd average $m$ vanishes on
both), and $2m - 1$ where the $m$ frames are the state's own Gauss rule
(§ 4; science § 5.1) — each average checked within the one epsilon science
§ 2e.6 gives and derives.
**Frames placed for the state asked** are not said to
reach short or to be blind (science § 5.4, items 1 and 2): the $m$ frames
its own Gauss rule, or — given the
weights the frames were written with, `weights_at(q, written=…)`, which
`weights_for_set` passes from a set's rows — frames whose weights for this
state are those, an even rule's set with its prepended frame 0 at weight 0
among them: a set re-weighted to its own state is the rule it was written
with. **For frames placed for another motion** — counted on every frame,
so frames whose weights happen to fall on a shorter rule of this state, a
node at weight 0, still are — the share beyond the frames and, for three
frames, which carry only the curvature, that the re-averaged number is
blind to the state's shape
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.4, items 1 and 2; one or two frames are said to be exact only to
their degree) are said with the weights, never refused; a weight below zero is
said for any frames, past rounding (a weight within the one epsilon of zero, science § 2e.6, as
an even rule's prepended frame 0 comes out, is no weight below zero), the
frame named from 1, as every message names one (*frame 1 of 7's weight is
−1.005*; `model/structure.md` § 2.2e). Two frames at one position are
refused by name — no weights separate them.

**The weights of a set's rows for a state** —
`vibration_frames.weights_for_set(rows, chain_or_distribution)`, handed on
by `postprocess` as `postprocess.weights_for_set`: the frame set's rows (a
`frameset.FrameRows`), as `postprocess.frame_rows` reads them from a
calculation's data file ([`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md)
§ 3.2) or a set read back carries them (`read_frame_set(path).rows`, § 5) —
`frame_rows` the function and the writer's `frame_rows=` keyword one name
for one thing, the rows each frame states: the function's answer holds them
in `.frames`, one list of `{name, value, unit, note}` per frame, beside the
structure's own, the shape the keyword takes, as `Structure.with_frames(…,
frame_rows=)` does; the chain or distribution placed on the oscillator of the set's
mode, at its `frequency_cm1` and in its `zero_point_amplitude_amu12_ang` (§ 2's
binding, without the molecule: the rows state the mode), each frame's
coordinate read from the rows, frame 0's included; the weights by the
distribution's own `weights_at`, given the set's written weights, said as
`d.weights_at` says them. **Said first**, where the set decides it: an open
start takes the set's own `temperature_k` row, named — *the set's
temperature, 300 K (its temperature_k row), taken for thermal at 300 K (0.621
mean quanta)*; each row the weights read is taken in the unit its name
carries ([`model/structure.md`](?doc=model/structure.md) § 2.2d: a row is
made so), a set written before 2.81.1 whose row states another read the
same, unsaid. **Refused by name**:
what is no frame set's rows (a path, say — naming what it was given by its
type, and `postprocess.frame_rows` and `frameset.read`); no rows — one
structure; rows whose weights break the rule
([`model/structure.md`](?doc=model/structure.md) § 2.2f), naming them; a snapshot set, its frames
having no single mode's coordinate and its weights equal; a set stating no
mode's frequency and zero-point amplitude, or a frame stating no
coordinate; an open start, of a set that states no temperature, naming
the temperature to give. What a set is — a snapshot
set, a mode's own — is one rule (`_kind_of`), asked here. **`postprocess.reaveraged(path,
chain_or_distribution)` joins two calls and adds nothing**: those weights,
and
transport's own door that averages a data file's frames at weights given,
`frame_average.averaged_at(data_file, weights)`
([`engines/transport.md`](?doc=engines/transport.md) § 2a.12), each voltage
by its own rule — answered with averaged_at's keys, `weights` the `PointWeights`,
`said` the weights' words then the average's, and `assumptions` transport's
own, then the set's `assumptions` row, named for the motion it was made
for, not the one asked — *the set's own, for the state it was written for:
…* (science § 7, never dropped); nothing for a set that states none.

**A snapshot set is not re-weighted** for another motion: the weights for
another distribution of independent draws are likelihood ratios, and the
frames needed grow by their mean square, with every mode whose state
changes ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.5, the derivation). Another motion is another set.

**The error of a snapshot set's average**, by the rule of
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.5, from values one per frame, frame 0 first — a calculation's data
file's values whole (§ 3.3's rule) — any trailing axes, a T(E) per frame
giving its error per energy:

- `snaps.standard_error(values)` → `Estimate(value, error, n)`: the average
  at the weights the set stores (`snaps.weights`: written, or as drawn),
  its error and the snapshots counted — for independent frames from the
  frames, for pairs from the pair means, each pair its two frames' weight;
  frame 0, at weight 0, adds nothing. A value missing (NaN, a frame whose
  calculation did not finish) drops that frame — with pairs, its pair — the
  rest's weights scaled back to sum 1, and says both (`Estimate.said`);
  none left, or one, is said, its error NaN;
- `snaps.parts(values)` → `Parts(even, odd, said)`: a paired set's even and
  odd shares of the spread, from the pair means and the pair
  half-differences — whether pairs helped; a pair with a value missing
  dropped and said; a set drawn without pairs refused by name;
- the arithmetic itself is `sampling`'s (§ 9.1 module 4) —
  `mean_with_error`, `pair_means`, `even_odd_parts` — which a person's own
  arrays take directly with **their weights, one per value, summing to 1**
  — a data file's `weight` beside `frame`, the set's own, never counted out
  by the function: **one value per snapshot, in the order the snapshots
  were drawn, frame 0 left out** (its weight 0, so the rest still sum to
  1), any trailing axes kept (a value per energy). With mirrored pairs each snapshot is followed by its mirror,
  so values 1 and 2 are the first pair, 3 and 4 the second; `pair_means`
  and `even_odd_parts` **group them two by two themselves** — the pair
  means $(v_1 + v_2)/2, (v_3 + v_4)/2, \dots$, the half-differences
  $(v_1 - v_2)/2, (v_3 - v_4)/2, \dots$ — an odd count refused by name (a
  set's frame 0 left in, most often). Two sets of one motion — the seed
  drawn further, `start=` — put end to end keep their pairs, each set
  holding an even count, each set's weights scaled by its share of the
  whole, the person's to state (science § 5.5):

  ```python
  import numpy as np
  from molbuilder.postprocess import sampling
  g1 = s1.conductance_g0.sel(bias_v=0.0).values   # set 1: frame 0, then its 64 snapshots
  g2 = s2.conductance_g0.sel(bias_v=0.0).values   # set 2, the seed drawn further: frame 0, then 64
  w1, w2 = s1.weight.values, s2.weight.values     # each set's stored weights: 0, then 1/64 each
  both = np.concatenate([g1[1:], g2[1:]])          # frame 0 of each left out: 128 values, 64 pairs
  w = np.concatenate([w1[1:], w2[1:]]) / 2        # each set half the whole: 1/128 each
  pairs = sampling.pair_means(both, w)            # (both[0]+both[1])/2, …: 64 means, each pair's weight
  value, error = sampling.mean_with_error(*pairs) # the average and its error, from the pairs
  even, odd = sampling.even_odd_parts(both, w)    # the pair means' spread, the half-differences' spread
  ```

- `read_frame_set(path)` (§ 5) gives the `Snapshots` of a set
  written before, so a calculation's results pair with it by the file.

---

## 8. How it is validated

The science's expectations — every closed form a test takes, the
displacement covariance and each state's average of $e^{aQ}$ among them —
are
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.5's, never molbuilder's own output. The tests that hold the toolkit to
them: `tests/test_oscillator_states.py` (the generic tools of § 9.1 — each
chain's list, the events' means, the cut, the routes against each other and
against the science's closed forms, the draws, the refusals and the words,
the search from deliberately wrong starts, the precision, the statistics of
snapshots, a distribution in another unit, the records of a distribution and
of a chain), `tests/test_vibration_mechanics.py` (§ 2's binding — an open
start's temperature and its words, a distribution given, the refusals; the
bound distribution the generic one in $Q$, its moments against the closed
forms, its frames and its draws on the mode's own stream; `weights_at`,
the motion — its background bound to every
mode, a mode set apart and the temperature it takes — and its snapshots, the
modes chosen in steps, a held atom still in every snapshot, beside the modes'
own rows), `tests/test_vibration_frames.py` (the vocabulary's unit rule, a set that
records no state, `weights_for_set` — a set's
own state its own rule, an even rule's set at its own state saying nothing
of another (`test_an_even_rules_set_at_its_own_state_says_nothing_of_another`),
the state named, the set's temperature taken and said; a row's unit in one
place,
`tests/test_row_units.py`; the writer and the reader — each recipe's kind of
set — a mode's own set in each state, a scaled one, snapshots with modes set
apart, classical, scaled, of some modes, of modes chosen in steps — written with
its rows and read back as written, its rows on it and a mode's own set's
weights from them its state's own (`weights_for_set`), a snapshot set's motion whole (its words,
the modes set apart, the steps that chose its modes, drawn again the same), a mode set's derived rows against § 2b.3's closed
forms, a person's frames and a person's set in the vocabulary's names, the
refusals and what is said, the outermost move the written row's and its
door by a mode's number; what a set records of the state it was bound from
and its reading back — a mode's set of one photon on a warm mode, a person's
list, a snapshot set with a photon mode set apart drawn again bit for bit, a
set that records no state read without it, a person's own distribution
class refused; the doors' choice as one chain, and their readout for each
choice against the closed forms), `tests/spectra/test_what_a_temperature_means.py`
(the readout at a temperature, the science's § 5 table), `tests/spectra/test_blueprint.py`
(the doors' refusals before a run is read), `tests/test_vibration_mechanics_e2e.py`
(a real run's folder read as its vibration, the read door's sha256 from either
file, a set's provenance and relaxation record, the set reopening its run; the
command line in each state and its refusals),
`tests/test_spectrum_results_e2e.py` (the load door's readout for each state
against the script's door; *Write frame set…* in the browser), and the example
notebook's run (§ 6.1):

| what | the test |
|---|---|
| each state's drawing | its sample moments and distribution against the state's closed form — a two-sided Kolmogorov test against `cdf`; one normal number per draw for every state, from the mode's own stream; one photon on a warm mode among them |
| the motion's draws | § 2b.5's covariance of the snapshots' coordinates and atom moves; a held atom still in every snapshot, bit for bit, and written so (`test_snapshots_keep_a_held_atom_still`) |
| antithetic pairs | each pair's coordinates sum to zero; a response odd in $Q$ averages to zero exactly; the pair-mean error against the true error of an even and an odd response; `parts` splitting them |
| the seed | the same seed, the same frames; `sample(2N)` beginning with `sample(N)`; `start=`; a mode set apart leaves every other mode's column unchanged |
| the modes chosen | a selection's steps in order — a window, only, add, drop — each acting on what the step before left, `only` keeping of those only the modes listed; the same steps in another order the same list where they commute; an empty selection, a mode the result has none of, a window backwards, and another vibration's selection refused by name (`test_the_modes_that_move_are_chosen_in_steps`, `test_a_mode_selection_that_moves_nothing_is_refused_by_name`) |
| re-weighting | frames for one bell curve re-weighted to a wider one (science § 5.4): its averages reproduced to the degree $m$ for an odd number of symmetric frames, the share beyond its closed form $\operatorname{erfc}(q_{\max}/\sigma\sqrt2)$, each weight below zero said with its frame named from 1; a state's own frames weighted for it its own rule — the rule's weights, exact to degree $2m - 1$, nothing said of an odd rule's, no zero weight said below zero (`test_a_states_own_frames_weighted_for_it_are_its_own_rule`); an even rule's set, its written weights given, saying nothing of another motion |
| a mode's own frames | each rule exact to its stated degree; the bell curve's three at $0, \pm\sqrt3\sigma$; the order; each rule symmetric bit for bit — an odd rule's middle node exactly 0 and its middle frame bit for bit $\mathbf R^0$, $q_- = -q_+$ for every pair, on the thermal, $n$-quanta and one-photon rules; an even rule's set with the relaxed geometry as frame 0; `outermost_move` for each state |
| the bond check (§ 4.1) | on a hydroxyl hydrogen free on a held oxygen, its three modes known on paper (`tests/support/model_vibration.py`'s `model_hydroxyl`): the stretch's change all first order, its straight-line stretch 0; the turn's first-order part 0, its straight-line stretch $\sqrt{r^2 + d^2} - r$; the bond's width $Q_{\mathrm{zp}}/\sqrt{m_{\mathrm H}}$ from CODATA, the same at 0, 300 and 3000 K; the held oxygen's bond kept and the two held atoms' left out; the sentence at 300 K, none at 0 K; a snapshot's straight-line stretch, its change less every mode's first-order part; the probe's outer nodes; across a cell's boundary by the nearest image along a periodic or transport axis, none along an isolated one (`model_hydroxyl_across`, `test_a_bond_across_the_cells_boundary_is_found_by_its_nearest_image`), and a molecule inside a periodic cell reaching no image; the model molecule's line naming the bond furthest past its own width, not the one stretched most in Å (`model_vibration`); the writer's note and the readout's line (`tests/test_vibration_mechanics.py`, `tests/test_vibration_frames.py`); the bond rule's measured cases (`tests/test_chemistry.py`); and the carried methanol run (§ 6.1) through every door — `postprocess.vibration`, `frameset from-mode`, the load door at the record's temperature and at one asked — the torsion's O–H stretch against its width said, the C–O stretch silent (`tests/test_the_bond_check.py`) |
| the binding | an open start the record's, the motion's or the set's temperature, said; a chain's own temperature `"given"`; a distribution given the person's; a record stating none, an imaginary mode and anything but a chain or a distribution refused by name; the bound distribution's moments $Q_{\mathrm{zp}}^k\langle x^k\rangle$ against the closed forms |
| the records | a set written and read back bound again — its state, words, mean, spread and own frames; the § 5 example's `info.state` exactly; a distribution's and a chain's record made again; a set that records none read without its state, said once |
| the indexing | every analysis on one value per frame, frame 0 first, the same in memory and read back; `standard_error` and `parts` leaving frame 0 out |
| the weights | every analysis at the weights the set stores — a snapshot set read back weighing each frame as its file does, its average and error the statistics' own at them; the statistics' mean and error at weights of their own, a value at weight 0 adding nothing, the weights refused by name where they are not one finite number per value, 0 or more, summing to 1; the writer refusing a person's weights off 1, the reader a set whose weights break the rule, re-weighting refusing rows whose own weights break it |
| the frame set | written and read back through the structure's door: frames, weights, every row with its meaning, a prepended frame 0's rows at 0, a set read back carrying its rows as written (`rows`); a person's frames whose first is the relaxed geometry written without a second copy |
| the example notebook | `tests/test_vibration_frames_notebook_e2e.py`: every notebook molbuilder ships, written into a tree of the test's own as installation writes it and run there twice in one kernel on `molbuilder-jupyternb`'s own Python — its asserts against the science on a real PySCF run (§ 6.1) holding, every code cell run with no error, every figure drawn, the tree holding exactly the examples written |

---

## 9. The generic tools

*(The user, 2026-11-25: "i'd like the api to be more close to generic
question/math/quantum related calculation, but the solution to the question
we are interested in presented in a template/example jupyter notebook such
that user can easily tune/re-design it for other general problems"; and at
the switch-over, 2026-11-26: "make sure we have one consistent api
layer/framework design to support generic needs, and our special cases are
built on the combination of these tools".)* Four modules hold the toolkit's
mathematics — the quantum mechanics of one oscillator, a mode's state built
in steps, the statistics of one coordinate, random sampling — and know
nothing of molecules; § 2's binding puts them on a mode, and every case is a
combination of them (§ 2's table of chains; the example notebook, § 6.1). The
theory, with figures and worked numbers, is
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2e.

```mermaid
flowchart TB
    subgraph G["generic — numpy, math and the constants; nothing molecular"]
        O["1 · oscillator<br/>one oscillator of a frequency:<br/>its levels, ħω, Q_zp, Bose–Einstein"]
        S["2 · oscillator_state<br/>chains of steps, and states:<br/>a start · the events · its list"]
        D["3 · distribution<br/>one coordinate's distribution:<br/>density · F · averages · frames · draws"]
        R["4 · sampling<br/>keyed random streams;<br/>a mean and its error"]
        O --> S --> D
        O --> R
    end
    V["5 · vibration<br/>the molecule's modes; a chain or distribution<br/>bound to a mode; the motion and its snapshots"]
    F["6 · vibration_frames<br/>frame sets: write, read, rows, words;<br/>the page's and the command line's choices as chains"]
    P["molbuilder.postprocess<br/>the one import of a person's script"]
    G --> V --> F
    R --> V
    F --> P
    V --> P
```

Modules 1–5 **travel** with a job in the vibration bundles (§ 1) — numpy,
`math` and the constants, and for `vibration` the frequency-window rule
(`spectra.selection`) — and module 6 is the host's. **Each module imports
only the ones above it** in the drawing: 1–4 compute nothing of molecules
or frame sets — their notes name the molecule's use where that is why a rule
stands, the rule itself a generic one — `vibration` builds on them,
`vibration_frames` on it. A person
reaches every tool through `molbuilder.postprocess`
([`model/parse.md`](?doc=model/parse.md) § 3), which hands on `Oscillator`,
the state module as `states`, the distribution module as `dist`, the
`oscillator` and `sampling` modules under their names, and the vibration's
reading and writing functions.

### 9.1 The generic tools — a manual

Four modules hold the toolkit's mathematics, and nothing in them knows of
molecules or frame sets: **`oscillator`**, one harmonic oscillator of a
frequency; **`oscillator_state`**, a mode's state built in steps;
**`distribution`**, one coordinate's distribution; **`sampling`**, random
streams and the statistics of results. A person's script reaches them all
through one import:

```python
from molbuilder.postprocess import Oscillator, states, dist, oscillator, sampling
```

**Three facts shape every call.**

- **The unit.** A state lives in the oscillator's own unit,
  $x = Q/Q_{\mathrm{zp}}$ — the coordinate $Q$ (amu½·Å) over the mode's
  zero-point amplitude. A **spread** is the root-mean-square
  $\sqrt{\langle x^2\rangle}$; the ground state's is 1 in $x$. A number in
  $x$ times $Q_{\mathrm{zp}}$ is a coordinate in amu½·Å, and a coordinate in
  amu½·Å over $Q_{\mathrm{zp}}$ is one in $x$.
- **A quantum state is its list.** A snapshot is one geometry: each mode's
  coordinate is one random draw from its state's density $P(x)$, at a
  moment of its own motion that is random too. Averaged over that moment,
  every quantum state is a list $p_n$ — the chance of finding $n$ quanta in
  the mode — and its density is $P(x) = \sum_n p_n\,\psi_n(x)^2$,
  symmetric, $P(-x) = P(x)$ ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
  § 2e.1). The classical bell curve, kept for comparison, counts no quanta:
  it is a distribution of the coordinate alone (science § 2e.5).
- **A count is an integer.** A level, an average's order, a number of
  frames, a size, a start and a stream key's entries are Python or numpy
  integers, 0 or more (`nodes` 1 or more); `2.0` is refused by name, as a
  truth value is.

**The road from a state to frames and snapshots:**

```mermaid
flowchart LR
    NU["a frequency<br/>ν̃ in cm⁻¹"] --> OSC["Oscillator(ν̃)"]
    CH["a chain of steps<br/>states.thermal(...).add_quantum()"] --> ON[".on(oscillator)"]
    OSC --> ON --> ST["a state<br/>its list p₀, p₁, p₂, …"]
    ST --> OF["dist.of_state(state)"] --> D["its distribution P(x)"]
    D --> GR["gauss_rule(m)<br/>m frames and their weights"]
    NS["sampling.normal_stream<br/>(seed, mode, 0)"] --> DR["draw(z)<br/>one coordinate per normal number"]
    D --> DR
    D --> WA["weights_at(points)<br/>frames placed for another state"]
    GR --> QZ["× Q_zp<br/>amu½·Å"]
    DR --> QZ
```

**A first example, end to end** — one quantum added to a 200 cm⁻¹ mode at
300 K (an absorbed photon on a warm mode). Every output in this section was
printed by molbuilder 2.86.0; numpy prints its arrays to four decimals here.

```python
>>> import numpy as np
>>> np.set_printoptions(precision=4, suppress=True)
>>> from molbuilder.postprocess import Oscillator, states, dist, oscillator, sampling
>>> osc = Oscillator(200.0)
>>> chain = states.thermal(temperature_k=300.0).add_quantum()
>>> state = chain.on(osc)
>>> state.words
'thermal at 300 K (0.621 mean quanta); one quantum added'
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
seed 7's stream for mode 1 give four drawn coordinates. Each call is
explained below — **what it is**, its **equation**, **what it does** step
by step, what it **refuses** by name, and an **example**.

---

#### 1 · `oscillator` — one harmonic oscillator of a frequency

**Assumed throughout:** the harmonic picture — a parabolic potential and
equally spaced levels $\hbar\omega$ apart. It holds while a mode carries
well under about 1 eV (80 quanta at 100 cm⁻¹, 8 at 1000 cm⁻¹); beyond,
the bond is breaking (science § 7, item 1).

##### `Oscillator(frequency_cm1)`

**What it is:** one harmonic mode of wavenumber $\tilde\nu$ (cm⁻¹), the
oscillator a chain is placed on.

| asked of it | equation | unit |
|---|---|---|
| `.frequency_cm1` | $\tilde\nu$, as given | cm⁻¹ |
| `.zero_point_amplitude_amu12_ang` | $Q_{\mathrm{zp}} = \sqrt{\hbar/2\omega}$, $\omega = 2\pi c\tilde\nu$ — the unit of $x$ | amu½·Å |
| `.quantum_ev` | $\hbar\omega = hc\tilde\nu$ | eV |
| `.bose_einstein_mean_quanta(temperature_k)` | $\bar n = 1/(e^{\hbar\omega/k_BT} - 1)$, 0 at 0 K — the mean quanta in equilibrium at $T$ | quanta |
| `.bose_einstein_temperature(mean_quanta)` | $T = \hbar\omega \big/ \big(k_B\ln(1 + 1/\bar n)\big)$, 0 K at 0 — the temperature whose thermal state holds $\bar n$: a mode pumped at random moments, its effective temperature | K |
| `.classical_spread(temperature_k)` | $\sqrt{2k_BT/\hbar\omega}$ — the classical bell curve's width, no zero-point motion ($k_BT/\omega^2$ its variance in $Q$) | $x$ |

**Refuses:** a frequency that is not one positive number — an imaginary
mode has no oscillator; a truth value, a text or an array is no frequency;
a temperature that is not a number of kelvin, 0 or more; a mean below 0.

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
ValueError: an oscillator needs a positive frequency, in cm-1; got -50.0
```

##### The mechanics on a wavenumber

The same formulas as module functions, in amu½·Å — `oscillator.<name>` in a
person's script (`from molbuilder.postprocess import oscillator`):

| call | what it is | equation | refuses |
|---|---|---|---|
| `zero_point_amplitude_amu12_ang(frequency_cm1, has_imag=False)` | a mode's zero-point amplitude | $\sqrt{\hbar/2\omega}$; `None` for an imaginary mode (`has_imag`) or a frequency not above 0, which has no harmonic width | — |
| `bose_einstein_mean_quanta(frequency_cm1, temperature_k)` | the mean quanta in equilibrium | $\bar n = e^{-y}/(1 - e^{-y})$, $y = \hbar\omega/k_BT$ — no overflow for a stiff mode in the cold, no digits lost for a soft one in the heat; an array of frequencies gives an array | a temperature that is not a number of kelvin, 0 or more; a frequency not above 0 |
| `bose_einstein_temperature(frequency_cm1, mean_quanta)` | the temperature of a mean | $T = hc\tilde\nu \big/ \big(k_B\ln(1 + 1/\bar n)\big)$ | a frequency not above 0; a mean below 0 |
| `spread_of_quanta(zero_point_amplitude, quanta)` | the spread a mean number of quanta gives, in every state | $Q_{\mathrm{zp}}\sqrt{2\bar n + 1}$, in the unit of the amplitude given | a mean below 0 |
| `thermal_spread_amu12_ang(zero_point_amplitude, frequency_cm1, temperature_k)` | the thermal bell curve's spread | $Q_{\mathrm{zp}}\sqrt{2\bar n(T) + 1} = Q_{\mathrm{zp}}\sqrt{\coth(\hbar\omega/2k_BT)}$ | as `bose_einstein_mean_quanta` |
| `classical_spread_amu12_ang(frequency_cm1, temperature_k)` | the classical bell curve's spread | $\sqrt{k_BT}/\omega = Q_{\mathrm{zp}}\sqrt{2k_BT/\hbar\omega}$, 0 at 0 K | as `bose_einstein_mean_quanta` |
| `checked_temperature_k(raw)` | the temperature check every call here uses | the number, in kelvin | anything but a number of kelvin, 0 or more |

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

##### `level_wavefunction(n, x)`, `level_density(n, x)`

**What they are:** level $n$'s wavefunction and its density — where the
coordinate is when the mode holds exactly $n$ quanta.

$$
\psi_n(x) = \frac{He_n(x)\,e^{-x^2/4}}{(2\pi)^{1/4}\sqrt{n!}},
\qquad \int\psi_n(x)^2\,dx = 1,
\qquad \text{density } \psi_n(x)^2 ,
$$

$He_n$ the probabilists' Hermite polynomials ($He_0 = 1$, $He_1 = x$,
$He_2 = x^2 - 1$). **What it does** — the stable three-term recurrence in
$\xi = x/\sqrt2$, never a factorial or a power that overflows:

```text
h_0 = π^(-1/4);   h_1 = √2 ξ h_0
h_(k+1) = √(2/(k+1)) ξ h_k − √(k/(k+1)) h_(k−1)
    whenever |h| passes 1e100: divide h_k and h_(k−1) by 1e100, add 100 ln 10 to a kept log-scale
ψ_n(x) = h_n · exp(log-scale − ξ²/2) / 2^(1/4)
```

**Refuses:** $n$ not a whole number, 0 or more.

```python
>>> oscillator.level_density(1, np.array([0.0, 1.0, 2.0]))
array([0.   , 0.242, 0.216])
>>> xs = np.linspace(-12.0, 12.0, 4801)
>>> round(float((oscillator.level_density(5, xs) * (xs[1] - xs[0])).sum()), 10)
1.0
```

##### `level_moment(n, k)`

**What it is:** an average of level $n$, $\langle n\rvert x^k\lvert n\rangle$,
exactly (to rounding) — 0 for an odd $k$, and for even $k$

$$
\langle x^2\rangle_n = 2n+1, \qquad \langle x^4\rangle_n = 3(2n^2+2n+1), \quad\dots
$$

**What it does:** $x = \hat b + \hat b^\dagger$ applied $k/2$ times to the
level, on the window of levels it reaches, then the squared length:

```text
v = |n⟩ on the levels max(0, n − k/2) … n + k/2
repeat k/2 times:  v ← x v          (x moves each level one up and one down: ⟨j|x|j+1⟩ = √(j+1))
⟨n|x^k|n⟩ = v · v
```

**Refuses:** $n$ or $k$ not a whole number, 0 or more.

```python
>>> [round(oscillator.level_moment(1, k), 9) for k in (1, 2, 4, 6)]
[0.0, 3.0, 15.0, 105.0]
>>> round(oscillator.level_moment(10, 4), 9), 3 * (2 * 10**2 + 2 * 10 + 1)
(663.0, 663)
```

##### `lowering_matrix(lo, hi)`, `raising_matrix(lo, hi)`, `position_matrix(lo, hi)`

**What they are:** the ladder operators and the position on the levels
`lo` … `hi − 1`, as matrices:

$$
\hat b\lvert n\rangle = \sqrt n\,\lvert n-1\rangle,\qquad
\hat b^\dagger\lvert n\rangle = \sqrt{n+1}\,\lvert n+1\rangle,\qquad
\hat x = \hat b + \hat b^\dagger .
$$

Exact on every vector they move without leaving the window. **Refuses:**
a window not upward (`hi ≤ lo`), or an end that is no whole number.

```python
>>> oscillator.position_matrix(0, 4)
array([[0.    , 1.    , 0.    , 0.    ],
       [1.    , 0.    , 1.4142, 0.    ],
       [0.    , 1.4142, 0.    , 1.7321],
       [0.    , 0.    , 1.7321, 0.    ]])
>>> np.allclose(oscillator.raising_matrix(0, 4), oscillator.lowering_matrix(0, 4).T)
True
```

---

#### 2 · `oscillator_state` (`states`) — a mode's state, built in steps

**What it is:** a **chain** is a start and the events after it, in the
order they happen, written without a frequency — it has no numbers until
`.on(oscillator)` places it, and then it is a **state** with a list. Each
method returns a new chain; nothing is changed in place.

```mermaid
flowchart LR
    S["a start<br/>ground() · level(n)<br/>thermal(...) · classical_thermal(...)"] --> E1[".add_quantum()"]
    E1 --> E2[".remove_quantum()"]
    E2 --> E3["… in the order they happen"]
    E3 --> ON[".on(Oscillator(ν̃))"]
    ON --> ST["OscillatorState<br/>.populations · .mean_quanta · .words"]
```

##### The starts

| call | what it is | assumes | its list | refuses |
|---|---|---|---|---|
| `ground()` | the ground state, the zero-point motion alone | — | $p_0 = 1$ | — |
| `level(n)` | the mode put directly in its level $n$ — $n$ quanta exactly, no temperature and nothing before it | the mode holds exactly $n$: on a stiff mode, $n$ quanta absorbed from its ground state (§ 2) | $p_n = 1$ | $n$ not a whole number 0 or more |
| `thermal(temperature_k=T)` | the mode in equilibrium at $T$ | equilibrium with the surroundings | $p_n = \bar n^{\,n}/(\bar n+1)^{n+1}$, $\bar n$ Bose–Einstein's at $T$ on the oscillator | both a temperature and a mean; a temperature that is not a number of kelvin, 0 or more; a mean below 0 |
| `thermal(mean_quanta=n̄)` | many quanta added at random moments and relaxed, named by its mean — an effective temperature | that steady random excitation | the same list, of that $\bar n$ | as above |
| `thermal()` | a thermal state whose temperature is given where the chain is placed (`.on(..., temperature_k=)`) | as above | as above | as above |
| `classical_thermal(temperature_k=T)`, `classical_thermal()` | the classical bell curve, for comparison — at 0 K a point at rest; `classical_thermal()` its temperature given where the chain is placed | no zero-point motion | none — a classical state counts no quanta | a temperature that is not a number of kelvin, 0 or more |

##### The events: `.add_quantum()`, `.remove_quantum()`

**What they are:** one quantum gained or lost, **detected** — an absorbed
photon, a Stokes photon scattered or a tunnelling electron losing
$\hbar\omega$ (added); an anti-Stokes photon or an electron gaining
$\hbar\omega$ (removed) — and **the molecules it happened to**: of the
state before, only those that gained (lost) the quantum, each exactly one
level up (down); not every level shifted, and not the whole sample, most of
which gains nothing (§ 2's *A level, or a quantum added?*). **Assumed:** the
event is quicker than the mode relaxes (its energy lifetime), so it acts on
the state as it stands.

$$
\text{added: } \hat\rho \to \frac{\hat b^\dagger\hat\rho\,\hat b}{\mathrm{Tr}},\quad
p'_n = \frac{n\,p_{n-1}}{\langle n\rangle + 1};
\qquad
\text{removed: } \hat\rho \to \frac{\hat b\,\hat\rho\,\hat b^\dagger}{\mathrm{Tr}},\quad
p'_n = \frac{(n+1)\,p_{n+1}}{\langle n\rangle}.
$$

A detected event picks each level by the chance it happens there —
$n+1$ for a quantum added, $n$ for one removed — so the mean moves by
$1 + \mathrm{Var}(n)/(\langle n\rangle+1)$ when a quantum is added and by
$-1 + \mathrm{Var}(n)/\langle n\rangle$ when one is removed: a thermal
state of $\bar n$ goes to $2\bar n + 1$ and to $2\bar n$ — a detected
removal raises its mean, the event being likelier where more quanta are.

**Refuses:** either event on a classical start (it counts no quanta); a
quantum removed from a state that holds none — the ground state, a thermal
start typed at exactly 0 K or of no mean quanta. A removal such a start
cannot make after other events
(`thermal(temperature_k=0).add_quantum().remove_quantum().remove_quantum()`)
is refused where its list is first asked.

##### `.reduced()`

**What it is:** the chain in its one form, so two chains that make one
state compare equal: the ground state or a level with quanta added or
removed straight after it is that level; `level(0)` is the ground state; a
thermal start keeps its temperature, 0 K too. **Refuses:** the ground state
with a quantum removed.

```python
>>> states.ground().add_quantum().add_quantum().reduced() == states.level(2)
True
>>> states.level(1).remove_quantum().reduced() == states.ground()
True
>>> states.ground().remove_quantum()
Traceback (most recent call last):
  ...
ValueError: a quantum cannot be removed from a state that holds none -- the ground state, or a thermal state at exactly 0 K or of no mean quanta
```

##### `.on(oscillator, temperature_k=None, precision=1e-16)` → an `OscillatorState`

**What it is:** the chain on a mode of that frequency. **What it does:**

```text
refuse an oscillator that is no Oscillator, a precision not between 0 and 1
start ← the chain's first step
if temperature_k is given and the start (thermal or classical) names its own temperature:
    refuse unless they are equal
if temperature_k is given and the start names its own mean:
    refuse — a mean and a temperature would name the start twice
if the start (thermal or classical) names neither: start.temperature ← temperature_k   (refused if none is given)
any other start (the ground state, a level): temperature_k is not used
if the start is thermal: start ← thermal of mean n̄(T) on this oscillator, or of the mean it names; the state keeps T
chain ← its reduced form
refuse a quantum removed straight after a start that, as typed, holds none (a thermal one judged at its T, never at its mean)
→ the state; its list is built the first time it is asked (below)
```

**Refuses:** the steps above name each.

**How the list is built and cut** (`.populations_for(order)`, science
§ 2e.2, § 2e.4). A thermal start and every event after it come from one
formula, $p_n \propto c(n)\,t^n$ with $t = \bar n/(\bar n+1)$, so nothing
is divided by the mean (a 3000 cm⁻¹ mode at 4 K, $t = e^{-1079}$, gives its
limit, the ground state's list):

```text
if the start is a level n:          p = (0, …, 0, 1)                       p_n = 1
elif it holds no quanta (the ground state, a thermal start typed at 0 K or of no mean quanta):
    p = (1)
    for each event, in order:
        added:   q_n = n p_(n−1)          removed:   q_n = (n+1) p_(n+1)
        refuse if q is all 0;  p = q / Σq
else (thermal, mean n̄, t = n̄/(n̄+1)):
    c(n) = 1 for n ≥ 0
    for each event, in order:
        added:   c(n) ← n c(n−1)          removed:   c(n) ← (n+1) c(n+1)
    p_n ∝ c(n) tⁿ, built out (doubling the levels) until the levels beyond hold
        less than 1e-4 × precision of ⟨x^order⟩
cut:  T_n = p_n (2n+1)^(order/2);   keep levels 0 … N−1, N the first with Σ_(n≥N) T_n < precision · Σ T_n
renormalise; read-only
```

$k$ removals from a thermal state alone are $\binom{n+k}{k}(1-t)^{k+1}t^n$.
The default order is 12, $\langle x^{12}\rangle$, the highest even average
seven frames reproduce; science § 2e.6 says why each number.

| asked of an `OscillatorState` | answers |
|---|---|
| `.populations` | the list, cut for $\langle x^{12}\rangle$ — a removal its start cannot make after the events before it refused by name here, and wherever the list is asked (`.mean_quanta`, `dist.of_state`) |
| `.populations_for(order)` | the list cut for $\langle x^{\mathrm{order}}\rangle$ — a classical state refused, counting no quanta |
| `.mean_quanta` | $\bar n$ — in closed form where known: a level $n$; the ground state 0; a thermal state $\bar n$; with one quantum added $2\bar n + 1$, removed $2\bar n$ — else $\sum_n n\,p_n$; `None` for a classical state |
| `.temperature_k` | the temperature its thermal start was placed at, or its classical start's; `None` for any other start |
| `.words` | each step in words |
| `.chain`, `.oscillator`, `.precision`, `.steps`, `.is_classical` | its reduced chain, a thermal start holding its mean alone; the oscillator; the share of the averages its list may leave out; the chain's steps; whether it starts classical |

```python
>>> warm = states.thermal(temperature_k=300.0).on(osc)
>>> warm.populations[:4]
array([0.6168, 0.2364, 0.0906, 0.0347])
>>> warm.populations.size, warm.populations_for(0).size
(57, 39)
>>> round(warm.mean_quanta, 4)
0.6213
>>> s = states.thermal(mean_quanta=1.0).add_quantum().remove_quantum().on(osc)
>>> s.words
'thermal, 1 mean quantum; one quantum added; one quantum removed'
>>> round(s.mean_quanta, 4)
3.3333
>>> states.thermal().on(osc, temperature_k=77.0).words
'thermal at 77 K (0.0244 mean quanta)'
>>> states.thermal(temperature_k=300.0).on(osc, temperature_k=77.0)
Traceback (most recent call last):
  ...
ValueError: the chain's thermal start names its own temperature, 300 K; 77 K given here conflicts with it -- give one
```

##### `Step`, `Chain`

A `Chain(steps)` holds a tuple of `Step`s, the start first — `Step(name,
values)` one start or event by its name (`ground`, `level`, `thermal`,
`classical_thermal`, `add_quantum`, `remove_quantum`) and its values as
`(key, value)` pairs sorted by key, so two steps that are one compare equal
(`step.get(key)`, `step.with_values(...)`); `chain.start` its start,
`chain.is_classical` whether it starts classical, `chain.temperature_open`
whether its thermal start names neither a temperature nor a mean. **A chain
built by hand is checked as the starts and the events check them**: a first
step that is no start, a key it does not take or a value it refuses, a
thermal start naming both a temperature and a mean, a later step that is no event or holds a value, a quantum added or removed on
a classical start — each refused by name, so a misspelled step is never
computed as another.

```python
>>> states.thermal(temperature_k=300.0).add_quantum().steps
(Step(name='thermal', values=(('temperature_k', 300.0),)), Step(name='add_quantum', values=()))
>>> states.Chain((states.Step("thermal", (("mean_quanta", 1.0),)), states.Step("add_quantm")))
Traceback (most recent call last):
  ...
ValueError: after its start a chain holds add_quantum and remove_quantum, each of no value; got Step(name='add_quantm', values=())
```

##### `chain.with_temperature(temperature_k)`, `words_with_source(source)`

**What they are:** an open start's temperature filled — the filling `.on`
makes before it places the chain, here for a chain that stays unplaced (a
motion's background) — and a chain's or a placed state's words with where
that temperature came from said right after it (`source`, the holder's
name: *thermal at 300 K (0.621 mean quanta), the record's temperature*;
`None` says none), the one wording of a temperature taken (§ 2).
**Refuses:** a temperature for a start that names its own temperature or
mean, and one that takes none (the ground state, a level).

```python
>>> states.thermal().with_temperature(77.0).words
'thermal at 77 K'
>>> states.thermal().add_quantum().on(osc, temperature_k=300.0).words_with_source("the record's")
"thermal at 300 K (0.621 mean quanta), the record's temperature; one quantum added"
>>> states.classical_thermal().with_temperature(300.0).words_with_source("the motion's")
"the classical bell curve at 300 K, the motion's temperature, no zero-point motion"
>>> states.thermal(temperature_k=300.0).with_temperature(77.0)
Traceback (most recent call last):
  ...
ValueError: thermal names its own temperature or mean; a temperature fills only an open one
```

##### `chain.words`, `chain.to_record()`, `Chain.from_record(record)`

**What they are:** a chain in words — each step saying what it states, a
start left open saying so; placed on an oscillator, its state's words add
the thermal start's mean quanta — and the chain as a frame set records it
(§ 5): its steps in order, each `{"step": name, "values": {...}}`, the chain
as given. `Chain.from_record` makes the chain again **by the starts and the
events themselves**, so a record is checked as they check. **Refuses:** what
is no list of steps, a first step that is no start, a later one that is no
event or holds a value, a start's values that are no mapping or hold a key
it does not take, and what a start refuses.

```python
>>> c = states.thermal().add_quantum()
>>> c.words
'thermal, its temperature open; one quantum added'
>>> c.on(osc, temperature_k=300.0).words
'thermal at 300 K (0.621 mean quanta); one quantum added'
>>> c.to_record()
[{'step': 'thermal', 'values': {}}, {'step': 'add_quantum', 'values': {}}]
>>> states.Chain.from_record(c.to_record()) == c
True
>>> states.Chain.from_record([{"step": "add_quantum", "values": {}}])
Traceback (most recent call last):
  ...
ValueError: a chain starts with ground, level, thermal or classical_thermal; its first step is 'add_quantum'
```

---

#### 3 · `distribution` (`dist`) — one coordinate's distribution

**What it is:** the statistics of one coordinate, in the unit it is given —
a state's in $x$. Every distribution is a `Distribution`, the base each
family fills in — its own `pdf`, `cdf`, `moment` and `gauss_rule`, a
family's own `quantile` and `draw` where it has one — and every one here is
symmetric about 0. A mode's state is one of them, put in the mode's unit
(§ 2's binding, `scaled`). **Every distribution answers:**

| call | equation | what it does | refuses |
|---|---|---|---|
| `pdf(x)`, `cdf(x)` | $P(x)$; $F(x) = \int_{-\infty}^x P$ | the family's closed form, or its table (below) — arrays in, arrays out | — |
| `moment(k)` | $\langle x^k\rangle = \int x^k P(x)\,dx$, 0 for odd $k$ | exactly, in closed form or level by level | $k$ not a whole number 0 or more |
| `quantile(p)` | the $x$ with $F(x) = p$ | the bell curve's closed, $\sigma\Phi^{-1}(p)$; every other's by a bracketed Newton search (below) | — |
| `gauss_rule(nodes)` | $m$ = `nodes` points $x_i$ and weights $w_i$ with $\sum_i w_i x_i^k = \langle x^k\rangle$ for every $k \le 2m-1$ | the distribution's own Gauss rule (below) | `nodes` not a whole number 1 or more |
| `draw(z)` | the $x$ with $F(x) = \Phi(z)$, $\Phi$ the standard normal's distribution | one coordinate per standard normal number (below) | — |
| `weights_at(points, written=None)` | the weights with which `points` reproduce the averages | `points` in the distribution's own unit — a state's $x$, so a written set's coordinates in amu½·Å over $Q_{\mathrm{zp}}$; `points_weights` (below) with this distribution's `moment` and `cdf` | as `points_weights` |
| `scaled(s)` | the distribution of $y = s\,x$ | a `Scaled` (below) | as `Scaled` |
| `words` | the distribution in words | a family says what it is (*a bell curve of spread 1.3*, *1 quantum exactly*, *a list over 3 levels, 1 mean quantum*); a `Scaled`, its base's and its scale (*a bell curve of spread 1, scaled by 1.3*); a person's own class, its class's name | — |
| `to_record()` | what a frame set records of it, to make it again (§ 5) | its family and its numbers — `{"family": "Gaussian", "sigma": …}`, `QuantumAdded`'s `nbar`, `Level`'s `n`, `LevelList`'s `populations`, `Scaled`'s `scale` and `base` | a distribution of a person's own class: it can be drawn from and placed, not read back |

**The families** — each a closed form, and the list for everything else:

| family | what it is | $P(x)$ and $F(x)$ | its Gauss rule | refuses |
|---|---|---|---|---|
| `Gaussian(sigma)` | a bell curve — a thermal state ($\sigma = \sqrt{2\bar n+1}$) or a classical one | $P = e^{-x^2/2\sigma^2}/\sqrt{2\pi}\,\sigma$, $F = \Phi(x/\sigma)$; $\sigma = 0$ a point at 0 | Gauss–Hermite scaled by $\sigma$; `quantile` $\sigma\Phi^{-1}(p)$, `draw` $\sigma z$ | a spread below 0, or a truth value |
| `QuantumAdded(nbar)` | one quantum added to a thermal state of $\bar n$ | with $s = 2\bar n + 1$, $y = x/\sqrt s$: $P = \big(\tfrac{\bar n}{s} + \tfrac{\bar n+1}{s}\,y^2\big)\,\phi(y)/\sqrt s$, $F = \Phi(y) - \tfrac{\bar n+1}{s}\,y\,\phi(y)$; $\langle x^k\rangle = s^{k/2}(k-1)!!\,\big(\tfrac{\bar n}{s} + \tfrac{\bar n+1}{s}(k+1)\big)$ | the bell curve's and the one-quantum shape's $(m{+}1)$-point rules pooled, then that measure's $m$-point rule | $\bar n$ below 0 |
| `Level(n)` | $n$ quanta exactly | $P = \psi_n(x)^2$; $F$ from the level's table | Lanczos on $\hat x$ from $\lvert n\rangle$ | $n$ not a whole number 0 or more |
| `LevelList(populations)` | a list over the levels — any quantum state, or a person's own model | $P = \sum_n p_n\,\psi_n(x)^2$, every level from one sweep of the recurrence; $F$ from one table of the whole list; $\langle x^k\rangle = \sum_n p_n\langle x^k\rangle_n$ | each level's $(m{+}1)$-point rule pooled with its $p_n$, then that measure's $m$-point rule | a chance below $-10^{-12}$ of the largest (a speck within it taken as 0); none above 0 |

$\phi(y) = e^{-y^2/2}/\sqrt{2\pi}$. Each family keeps what it was made of:
`Gaussian.sigma`; `QuantumAdded.nbar`, with `.var` $= s$ and the two
shares, `.w_bell` $= \bar n/s$ and `.w_quantum` $= (\bar n+1)/s$;
`Level.n`; `LevelList.populations`, the list given divided by its sum — so
a person's own model need not be normalised. A level's or a list's table is built
the first time $F$, a draw or a quantile asks it: the density on
$\pm(\sqrt{2n_{\max}+1} + 9)$ in $\xi = x/\sqrt2$, cut in $2(n_{\max}+20)$
panels, each by 40-point Gauss–Legendre, the running integral kept at every
panel's edge (science § 2d.5, § 2e.6).

##### `Scaled(base, scale)`, `d.scaled(s)` — a distribution in another unit

**What it is:** the distribution of $y = s\,x$, $x$ drawn from `base` — a
mode's state in amu½·Å is its distribution of $x = Q/Q_{\mathrm{zp}}$ scaled
by $Q_{\mathrm{zp}}$ (§ 2):

$$
P_y(y) = \frac{P_x(y/s)}{s},\qquad F_y(y) = F_x(y/s),\qquad
\langle y^k\rangle = s^k\langle x^k\rangle ,
$$

its quantile, Gauss rule and draws the base's times $s$, its weights for
points placed elsewhere the base's way, in $y$. A `Scaled` of a `Scaled` is
one, the scales multiplied; `.base` and `.scale` say what it is. **Refuses:**
a base that is no distribution, a scale that is no positive number.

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

##### `from_record(record)`

**What it is:** a distribution made again from its record (`to_record`,
§ 5), its family made with its numbers, so it is checked as the family
checks them. **Refuses:** what is no record of a family, or a family's
record missing a number.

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

##### `of_state(state)`

**What it is:** a state's distribution, by the route its reduced chain
takes — the closed form where the chain is a family, the list otherwise
(each the other's check, science § 2e.3). **Refuses:** a chain alone, its
numbers not yet known — place it first.

```mermaid
flowchart LR
    C["a state's reduced chain"] --> H{"which?"}
    H -->|"ground, or thermal"| B["the bell curve<br/>(Gaussian)"]
    H -->|"thermal → one quantum added"| Q["bell curve × quadratic<br/>(QuantumAdded)"]
    H -->|"n quanta"| N["its level<br/>(Level)"]
    H -->|"classical thermal"| K["the classical bell curve<br/>(Gaussian; at 0 K a point)"]
    H -->|"any other quantum chain"| L["its list<br/>(LevelList)"]
```

```python
>>> for c in (states.thermal(temperature_k=300.0), states.thermal(temperature_k=300.0).add_quantum(),
...           states.level(2), states.classical_thermal(temperature_k=300.0),
...           states.thermal(temperature_k=300.0).remove_quantum().remove_quantum()):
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
>>> a = dist.of_state(states.thermal(temperature_k=300.0).add_quantum().on(osc))
>>> b = dist.LevelList(states.thermal(temperature_k=300.0).add_quantum().on(osc).populations)
>>> round(a.moment(4), 10), round(b.moment(4), 10)
(58.7174854798, 58.7174854798)
```

##### `gauss_rule(nodes)` — a distribution's own frames

A **frame** is one geometry of a set, with its weight; a distribution's own
$m$ frames are the points and weights of its Gauss rule — the fewest points
that reproduce its averages $\langle x^k\rangle$ up to $k = 2m-1$.

**What it does** — the $m$-point Gauss rule of a measure from its
three-term recurrence, Golub and Welsch's step [GolubWelsch1969]:

```text
Lanczos on the measure (its points x and probabilities, or x̂ on the levels from |n⟩):
    q₀ = the start;  for j = 0 … m−1:
        α_j = q_j · (x q_j);   w = x q_j − α_j q_j − β_(j−1) q_(j−1)   (fully reorthogonalised for a discrete measure)
        β_j = |w|;   q_(j+1) = w / β_j
J = the tridiagonal matrix with α on its diagonal, β beside it
the rule's points = J's eigenvalues; its weights = the squares of each eigenvector's first component
```

A list's rule pools every level's own $(m{+}1)$-point rule, weighted by its
$p_n$: that discrete measure has the list's averages to degree $2m+1$, so
its $m$-point rule is the list's own, exact to degree $2m-1$ (science
§ 2e.3).

```python
>>> lvl = dist.Level(1)
>>> x3, w3 = lvl.gauss_rule(3)
>>> x3, w3
(array([-2.2361,  0.    ,  2.2361]), array([0.3, 0.4, 0.3]))
>>> [round(float((w3 * x3**k).sum()), 9) for k in (2, 4)], [round(lvl.moment(k), 9) for k in (2, 4)]
([3.0, 15.0], [3.0, 15.0])
```

##### `quantile(p)` and `draw(z)` — one coordinate from one normal number

**What they do:** a draw turns one standard normal number $z$ into one
coordinate, the point where the distribution's chance reaches $z$'s. The
lower tail is taken always and the sign restored, so $-z$ gives exactly
$-x$ (a mirrored pair is exact) and the far tails keep their digits:

$$
x = -\operatorname{sign}(z)\;F^{-1}\!\Big(\tfrac12\operatorname{erfc}\big(\lvert z\rvert/\sqrt2\big)\Big)
\qquad(\text{the bell curve: } x = \sigma z).
$$

```mermaid
flowchart LR
    Z["z, a standard<br/>normal number"] --> T["p = ½ erfc(|z|/√2)<br/>its lower-tail chance"]
    T --> F["x₋ = F⁻¹(p) ≤ 0<br/>the quantile"]
    F --> X["x = −sign(z) · x₋"]
```

The quantile, for every family but the bell curve, is one bracketed Newton
search (science § 2d.5, § 2e.6):

```text
bracket [lo, hi] holding the answer (a table's panel; else ±12 spreads), start x inside it
repeat at most 200 times:
    miss = F(x) − p;   if miss = 0: x is the answer, kept
    narrow the bracket by the miss's sign
    newton = x − miss / P(x)
    x ← newton if it is inside the bracket and at most half the last step, else the bracket's middle
    stop once the step is within four units of the last digit of max(1, |x|)
```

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

##### `points_weights(points, moment, cdf, scale, written=None)` → `PointWeights`

**What it is:** the weights with which frames placed **elsewhere** — for
another state, or by hand — reproduce this distribution's averages
(science § 5.4). **What it does:**

```text
m points x_i in the distribution's unit (refused: none, or two at one position)
moment(k) and cdf(x): the distribution's functions;  scale: a length near its spread
    (weights_at passes √⟨x²⟩) — the points are divided by it inside the solve only, so the
    system stays well scaled; the weights do not depend on it
solve  Σ_i w_i x_i^k = ⟨x^k⟩   for k = 0 … m−1            (the Vandermonde system)
exact_to_degree = the highest d, m−1 … 2m−1, for which every k ≤ d is reproduced
                  within ε = 1e-12 of max(Σ_i |w_i x_i^k|, |⟨x^k⟩|, 1)
own         = (d = 2m−1) or the weights equal `written` within ε  — the points are the distribution's own rule
beyond      = F(min x) + 1 − F(max x)   — the share of the distribution outside the outermost points
below_zero  = the i with w_i < −ε
said        = ()  — the words whoever reads the points by says of them: a frame set's,
              vibration.weights_of_frames (§ 7) — the one weights result
```

Frames re-weighted are exact to degree $m-1$ at least ($m$ for an odd number of
symmetric frames, `exact_to_degree` the degree reached), against $2m-1$ for a state's own frames — so a change of
state read from one set needs five frames at least (science § 6).

```python
>>> hot = dist.of_state(states.thermal(temperature_k=300.0).on(osc))
>>> cold = dist.of_state(states.thermal(temperature_k=77.0).on(osc))
>>> frames, own_w = hot.gauss_rule(5)
>>> pw = cold.weights_at(frames)
>>> pw.weights
array([-0.002,  0.136,  0.732,  0.136, -0.002])
>>> pw.exact_to_degree, pw.own, round(pw.beyond, 8), pw.below_zero
(5, False, 2.946e-05, (0, 4))
>>> hot.weights_at(frames, written=own_w).own
True
>>> q_written = frames * osc.zero_point_amplitude_amu12_ang
>>> np.allclose(cold.weights_at(q_written / osc.zero_point_amplitude_amu12_ang).weights, pw.weights)
True
```

---

#### 4 · `sampling` — random streams, and the statistics of results

`vibration` asks it for every mode's stream and the arithmetic of
`Snapshots.standard_error` and `parts`. **The statistics take the weights
given, one per value, summing to 1** — a set's stored weights, never counted
out by the function (the user, 2026-11-26; science § 5.5).

##### `normal_stream(key, size, start=0)`

**What it is:** standard normal numbers `start` … `start + size − 1` of the
stream `key` — a mode's key is `(seed, mode, 0)`, `mode` its number from 1
(§ 3.3; science § 2d.6). Keys that differ only by trailing zeros are one
key — numpy pads a seed with zeros — so `(7, 1)` draws mode 1's numbers;
a person's own streams beside a set's take `(seed, 0, j)` — no mode is
numbered 0.
**What it does:**

```text
generator = numpy.random.default_rng(list(key))      # PCG64, seeded through SeedSequence: another key, an independent stream
return generator.standard_normal(start + size)[start:]   # drawn in one block from the first
```

So a larger set begins with a smaller one's numbers, and a set continued
from `start` is the same numbers a longer set would have drawn. **Refuses:**
a key that is not a sequence of integers 0 or more; a size or start that
is not an integer 0 or more.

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

##### `mean_with_error(units, weights)`

**What it is:** the mean over independent units at their weights and its
statistical error, over the first axis, any trailing axes kept (a value per
energy, say):

$$
\bar v = \sum_i w_i v_i,\qquad
\sigma_{\bar v}^2 = \Big(\sum_i w_i^2\Big)\,
\frac{\sum_i w_i\,(v_i - \bar v)^2}{1 - \sum_i w_i^2}
\;=\; \frac{s^2}{N}\ \text{at } w_i = \tfrac1N,\quad
s^2 = \frac{1}{N-1}\sum_i (v_i - \bar v)^2
$$

(science § 5.5 derives it). The mean is NaN with no unit, the error with
fewer than two of weight above 0. **Refuses:** weights not one finite
number per unit, one below 0, or a sum off 1 by more than the container's
tolerance (`frameset.WEIGHT_SUM_TOLERANCE`).

##### `pair_means(values, weights)`, `even_odd_parts(values, weights)`

**What they are:** for a set of mirrored pairs — one value per snapshot,
each snapshot followed by its mirror, frame 0 (the relaxed geometry a
written set starts with, at weight 0) left out, the weights one per value —
the pairs' means and weights, the independent units of a paired set,
`PairMeans(means, weights)`: each pair's weight its two values',
$W_j = w_{2j-1} + w_{2j}$, its mean $(w_{2j-1}v_{2j-1} + w_{2j}v_{2j})/W_j$
— at equal weights $\big((v_1+v_2)/2,\ (v_3+v_4)/2,\ \dots\big)$, a pair of
weight 0 adding nothing, its mean its two values' plain one; and the
set's scatter split in two: the spread at the pairs' weights,
$s_W^2 = \sum_j W_j(y_j - \bar y)^2/(1 - \sum_j W_j^2)$ — the sample
standard deviation $s$ at equal weights — of the pair means — the
response's even part — and of the half-differences
$(v_1-v_2)/2,\ (v_3-v_4)/2,\ \dots$ — its odd part, which the pairs cancel —
each NaN with fewer than two pairs (science § 5.5). These are the scatter
of the units, not the mean's error: that is
`mean_with_error(*pair_means(values, weights))`.
**Refuses:** an odd count of values (most often frame 0 left in), and the
weights as `mean_with_error` refuses them.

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
