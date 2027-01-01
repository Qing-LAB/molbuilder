# Reading your results

**Role:** guide
**Domain:** engines
**Companions:** [`model/parse.md`](?doc=model/parse.md) § 3, *One layer a
notebook imports* — where the layer sits; `help(molbuilder.postprocess)` — every
call below, and the part of molbuilder that answers it; the worked examples,
kind by kind —
[`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md),
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md),
[`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md);
[`model/datafiles.md`](?doc=model/datafiles.md) § 9 — every variable a data
file holds.

Everything a script or a notebook reads of a calculation's results comes
through one import, `molbuilder.postprocess`. This page lists it, kind by kind:
what a calculation leaves, the call that reads it, and where that call is
shown at length. In Python, `help(molbuilder.postprocess)` lists the same
calls, and `help()` on each call gives its arguments.

## 1. One import

A notebook on the JupyterLab tab imports the molbuilder its server runs
([`web/jupyter.md`](?doc=web/jupyter.md) § 7); a script on the machine
imports it from its checkout:

```python
from molbuilder.postprocess import read_steps, vibration, read_transport_data
```

In a notebook, keep one handle on a file at a time: read with
`xr.load_dataset`, or close an `xr.open_dataset` before the same file is
read again
([`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md)
§ 7; the rule,
[`model/datafiles.md`](?doc=model/datafiles.md) § 4).

Each call says whose atom order it answers in: **your order** — the index your
structure gave each atom (the user index, `user_index`) — or **the file's
own**, with the map that turns it into yours (`atom_index_map`, § 7).

**A file an older molbuilder wrote is read by key, and what is said of it is
a warning under the cell** — `molbuilder.persist.ReadNote`, one line each,
naming the file: its version, a key absent, a key whose meaning changed and
how it was read, a key not read with what it held
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b). Every
call that opens a file says them: a vibration and its views, `parse`, a
structure, a map, the runs of a calculation, its export.

## 2. Finding a calculation

| call | answers | shown in |
|---|---|---|
| `projects_root()` | the projects tree molbuilder keeps your work in | [`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md) § 2 |
| `list_projects()` · `list_topics(project)` · `list_structures(project, topic)` | the names in it | the same |
| `project_dir` · `topic_dir` · `structure_dir(project, topic, name)` | the folder, each name checked | the same |
| `list_runs(calculation)` | its runs, stage by stage | the same |
| `openable(folder)` | the file a viewer opens in a run's folder | [`model/parse.md`](?doc=model/parse.md) § 5 |

## 3. A structure, and any file a run wrote

| you have | call | answers | shown in |
|---|---|---|---|
| a structure pair — an `.xyz` and its `.molstruct.json`: a calculation's `junction.xyz`, a frame set | `read_structure(path)` | `(structure, atoms, said)`, in your order | [`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md) § 4; [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md) § 1; [`model/atom-index.md`](?doc=model/atom-index.md) § 4 |
| an engine's output, a log, a geometry — `.out`, `.molwatch.log`, `.XV`, `.TBT.nc`, … | `parse(path)` | the file as it stands, in the file's own order | [`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md) § 5; [`model/parse.md`](?doc=model/parse.md) § 3 |
| SIESTA's `.XV` | `read_xv(path)` · `read_xv_cell(path)` | its structure and its cell, in the engine's order | [`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md) § 4; [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md) § 4 |

## 4. An optimization

| you have | call | answers | shown in |
|---|---|---|---|
| a run's folder, its `.out` or `.molwatch.log` | `read_steps(path)` | the steps it finished — positions, forces, energies, the SCF — in your order | [`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md) § 3 |
| `<label>.optimization.nc`, an export | `read_steps_data(path)` | every run's steps on one grid, each step's SCF cycles beside them, with its atom index map | [`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md) § 6; [`model/datafiles.md`](?doc=model/datafiles.md) § 9.5 |

## 5. A vibration

Its result is in the folder of the run that made it, `01_freq/run-<n>/`.

| you have | call | answers | shown in |
|---|---|---|---|
| the run's folder — or a folder inside it (a call's), its stage's or its calculation's, read as the run it names — or its `<label>.spectra.json` or `<label>.spectra.nc` in its run; a copy in no run refused, read as a record by `read_spectra_data` or `parse` ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1) | `vibration(path)` | the modes to compute with: each mode's frequency, shape and mechanics, its states and frames | [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) § 2a |
| the same | `infrared_view(path, …)` | the infrared the Results tab draws, each mode marked | [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) § 3 |
| the same, of a SIESTA run with optical calls | `raman_view(path, excitation_nm=…)` | the Raman at a laser, each mode marked; with `cut_ev=…`, its spectra cut lower | [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) § 3 |
| a SIESTA vibration with *Refine Raman* stages — its folder, or any folder or file inside it | `raman_stages(calculation, excitation_nm=…)` · `write_raman_stages(calculation, excitation_nm=…)` | the Raman across its stages, each mode from the finest cutoff that computed it; the same written as `<label>.raman-stages.json`, its path answered | [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) § 3, *Raman across stages* |
| `<label>.raman-stages.json`, in the calculation's folder (`jobset summarize task --excitation-nm`, the Results tab's *Write the table*, `write_raman_stages`) | `parse(path).payload` | the Raman across the stages as it stood when written — its laser, each stage's run and width, and its state where not *complete*, each mode's row | [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3.1, item 7 |
| a stage's folder; a run's folder — or any folder or file inside it | `read_raman_order(stage)` · `raman_queue(stage)` · `next_optical_call(run)` | the weights its `raman-order` gives; what is to come — each optical call's state, its place in what is coming (`turn`: 0 is next) and its mode's weight; the call its pick named last | [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) § 1; what a weight and a place mean, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3.1, items 2–5 |
| `<label>.spectra.nc` | `read_spectra_data(path)` | the whole result as data, with its atom index map | [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) § 2; [`model/datafiles.md`](?doc=model/datafiles.md) § 9.2 |
| `<label>.optical.nc` | `read_optical_data(path)` | the optical calls, each frame's ε₂, with its atom index map | [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) § 6; [`model/datafiles.md`](?doc=model/datafiles.md) § 9.3 |
| a SIESTA run's `relax` or `fc` folder, a PySCF run | `read_steps(path)` | its steps, in your order — a force-constant call continued over runs, the whole call | [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) § 7 |
| a result's rows of modes | `activity_classes(modes, …)` · `degenerate_set_totals(values, sets)` | each mode's marks at another share; each degenerate set's total | [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) § 3 |
| a rule and a mode | `RAMAN_STEPS` · `raman_step_q(…)` · `raman_step_words(…)` | SIESTA's Raman step: its rules, a mode's push, the step in words | [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) § 3 |
| a mode's rows | `is_imaginary(frequency_cm1)` · `largest_move(mode_rows)` · `projected_on_mode(derivative, mode_rows)` | whether a mode is imaginary; how far its most-moving atom moves per unit Q; a quantity's change along the mode from its change with each atom's coordinates | [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 2 |
| an exported `<label>.raman.nc`, `<label>.steps.nc` | `read_raman_data(path)` · `read_steps_data(path)` | the exported Raman view; the runs' steps, with their atom index map | [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) § 9; [`model/datafiles.md`](?doc=model/datafiles.md) § 9.4, § 9.5 |
| a mode and a state | `write_frame_set` · `read_frame_set` · `weights_for_set` · `outermost_move` | a frame set for another calculation, read back, its weights for another state, how far it moves its most-moving atom | [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) § 2b; [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) |
| — | `Oscillator` · `states` · `dist` · `oscillator` · `sampling` | one oscillator, a mode's state built in steps, one coordinate's distribution, random streams and their statistics | [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) § 10; its rules [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1 |

**The example notebook**: `vibration-frames.ipynb`, in the projects tree's
`notebooks/examples/`, works these calls on the two vibrations molbuilder
carries ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
§ 6.1).

## 6. A transport calculation

| you have | call | answers | shown in |
|---|---|---|---|
| `<label>.transport.nc`, in the calculation's folder (`jobset summarize task`) | `read_transport_data(path)` | every result — T(E), the conductance, the I–V, the DOS, the eigenchannels, each run's state — with its atom index map | [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md) § 3; [`model/datafiles.md`](?doc=model/datafiles.md) § 9.1 |
| the data file and a point | `pdos(data_file, point, atoms=…, labels=…, regions=…, orbitals=…)` | the PDOS of a selection, from the data file and the point's digests beside it, summed as the report sums | [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md) § 5.1; [`engines/transport-results.md`](?doc=engines/transport-results.md) § 6 |
| a point's `<label>.TBT.nc` | `parse(path)`; sisl | the DOS per orbital, kept beside it in `<label>.TBT.digest.nc`; TBtrans's own data | [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md) § 5, § 6; [`model/datafiles.md`](?doc=model/datafiles.md) § 9.6 |
| a frame set's data file | `frame_rows` · `averaged_at` · `reaveraged` · `with_weights` · `equal_weights` · `weights_for_set` | each frame's rows; the frames averaged at weights you give, or for another state | [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md) § 3.2 |
| `<label>.transport-csv/`, an export | pandas | the same results as long tables, `README.txt` naming every column | [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md) § 3.4 |

**The example notebook**: `transport-junction-by-hand.ipynb`, in
`notebooks/examples/`, computes the theory by hand on a model chain, then reads
a transport calculation of yours: the engine's matrices with sisl, the results
through `read_transport_data` ([`engines/transport-physics.md`](?doc=engines/transport-physics.md)
§ 2.11, *The notebook*).

## 7. Any calculation

| you have | call | answers | shown in |
|---|---|---|---|
| a calculation's folder | `export(calculation, to, fmt=…)` | the files the Results tab's Export writes, into a folder outside the calculation | [`model/datafiles.md`](?doc=model/datafiles.md) § 5a; [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) § 9; [`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md) § 6 |
| `<label>.<chart>.nc`, a chart's own Export | `read_chart_data(path)` | what the chart drew, as drawn | [`model/datafiles.md`](?doc=model/datafiles.md) § 9.7 |
| any file of a run | `atom_index_map(path)`, an `AtomIndexMap` | which index the file lists its atoms by, and both indices of each | [`model/atom-index.md`](?doc=model/atom-index.md) § 5.4; [`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md) § 7; [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) § 8; [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md) § 4 |

## 8. When a read is refused

Each refusal names the file and says why, in one sentence.

| refusal | from | when |
|---|---|---|
| `RunStepsError` | `read_steps` | a path that is not there, a file that holds no steps, a run that finished none |
| `AtomIndexUnknown` | `atom_index_map` | nothing states which index the file's atoms are listed by — the sentence says where it is stated |
| `molbuilder.persist.FileRefused` | every data file's reader | a file it does not read: another schema, what is no data file, or one written before its version floor, with where that file is written again ([`model/datafiles.md`](?doc=model/datafiles.md) § 3a); a file of another version since is read, its version a `persist.ReadNote` warning |
| `molbuilder.parse.errors`: `ParseError`, `FileUnreadable`, `UnknownFormatError`, `AmbiguousFormatError` | `parse` | a file its parser refuses; a file no parser, or more than one, claims ([`model/parse.md`](?doc=model/parse.md) § 3, *Errors*) |
