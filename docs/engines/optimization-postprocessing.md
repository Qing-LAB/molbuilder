# Post-processing an optimization

**Role:** guide
**Domain:** engines
**Companions:** [`model/datafiles.md`](?doc=model/datafiles.md) — the data
files these calls read, and every variable they hold (§ 9.5);
[`model/parse.md`](?doc=model/parse.md) — the parsers behind them, and how a
run's end is read (§ 2b); [`web/jupyter.md`](?doc=web/jupyter.md) § 7 — the
notebook that imports this molbuilder;
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
and [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md)
— the same for a vibration and a transport calculation;
[`engines/reading-results.md`](?doc=engines/reading-results.md) — every call
of the one import, every kind's.

What a finished — or a running — optimization holds, which call answers what,
and worked examples in Python: the energy and the forces step by step, the final
geometry, the SCF, the settings the run read, and how to find a calculation.
Every example below ran on a real calculation before it was written here, on
both engines where it says so.

## 1. One import

A notebook on the JupyterLab tab imports the molbuilder its server runs
([`web/jupyter.md`](?doc=web/jupyter.md) § 7); a script on the machine does the
same from its checkout.

```python
from molbuilder.postprocess import (parse, read_steps, read_structure, read_xv,
                                    read_steps_data, list_runs,
                                    atom_index_map, list_projects, list_topics,
                                    list_structures, structure_dir)
```

| name | answers |
|---|---|
| `read_steps(path)` | the steps a run finished, **in your atoms' order**, from a run's folder or its `.out` or `.molwatch.log`: the call to start from (§ 3) |
| `read_structure(path)` | a structure pair, in your atoms' order: `(structure, atoms, said)` |
| `parse(path)` | one file as it stands, **in the file's own order**, `result.atom_index_map` saying whose (§ 5) |
| `read_xv(path)` | SIESTA's own `.XV`, **in the engine's order** (§ 4) |
| `atom_index_map(path)` | which index a file's atoms are listed by, and both indices of each (§ 5) |
| `read_steps_data(path)` | the file `jobset export` writes, every run's steps on one grid and each step's SCF cycles, in groups (§ 6) |
| `list_projects()`, `list_topics(p)`, `list_structures(p, t)`, `structure_dir(p, t, s)`, `list_runs(calc)` | where a calculation and its runs are (§ 2) |

## 2. Finding the calculation

```python
list_projects()                          # your projects, by name
list_topics("BDT")                       # 'structure', 'optimization', ...
list_structures("BDT", "optimization")   # its calculations
calc = structure_dir("BDT", "optimization", "relaxed")   # the folder, names checked
list_runs(calc)                          # its runs, stage by stage
```

A calculation holds a folder per stage (`01_coarse`, `02_medium`, …) and, in
each, a folder per run (`run-0`, `run-1`, …), one per launch (a run is one
start of its run script:
[`execution/project-layout.md`](?doc=execution/project-layout.md) § 1). The
newest run of the last stage is where the calculation's stages finished;
`molbuilder jobset status --bundle <calculation>` says how each stands.
`list_runs` lists them in the stages' order, not always the order they ran in,
since a stage can be launched again after a later one.

## 3. The steps, in your atoms' order

```python
steps = read_steps("01_coarse/run-0")     # a run's folder, or its output in it
steps.atom_index_map.listed_by            # 'user_index'
steps.elements[0]                         # your atom 0's chemical symbol
steps.energy_ev                           # by step, eV; NaN where a step states none
steps.final_energy_ev                     # the last energy of a finished step, eV
steps.positions_ang[-1, 0]                # your atom 0 at the last step, Å
steps.forces_ev_per_ang[0, 0]             # the force on it at the first step, eV/Å
steps.held_atoms                          # the atoms the run says it held, by your index
steps.charges_e                           # each partition it printed: (step, atom), e
                                          # SIESTA prints them where its deck asks: a vibration's
                                          # with Compute IR on (engines/vibration.md § 5.3),
                                          # an optimization's never, so {} here
steps.stress_voigt_kbar                   # (step, component), kbar, SIESTA's order
steps.scf_rows[0]                         # the first step's SCF rows, each its engine's columns
steps.scf_criteria                        # what its SCFs had to reach
steps.said                                # what it says beside the numbers
```

**A step is what the engine finished.** The input geometry a progress log opens
with is none, and neither is a step still being computed or one the run stopped
inside, whose energy is no result: `said` says so, and `parse` shows it as it stands
(§ 5). A run that has finished none is refused by name. **A SIESTA relaxation's last
row is the final geometry it wrote, which states no energy of its own**:
`energy_ev[-1]` is NaN there (the file's `total_energy_ev`), and `final_energy_ev`
(the file's `final_total_energy_ev`) answers the step before it. A
PySCF run's last step states its energy.

**Is its force within its tolerance?** The run's own record, on both engines:

```python
steps.relaxation["converged"]             # the figure below, within the tolerance
steps.relaxation["force_tolerance_ev_ang"]
steps.relaxation["max_force_free_ev_ang"] # what that tolerance tests: the atoms it moved
steps.relaxation["max_force_ev_ang"]      # with the held atoms in
steps.max_force_free_ev_per_ang           # the same figure, step by step, eV/Å
steps.max_force_ev_per_ang                # with the held atoms in, step by step
```

A held atom feels a force the run never relaxes, so the figure with the held atoms
in can stay large on a run that converged. Both figures follow one rule on both
engines, the largest Cartesian component on any atom: what SIESTA's `Max` line prints
and its tolerance tests. geomeTRIC tests each atom's force length, up to √3 larger,
beside its other criteria, so on PySCF the figure is this measure and not the test
the run made. `relaxation` is `None` for a run that relaxed nothing. **`converged` is
that figure within the tolerance and nothing more**, at the last step stating a
force, and a run still going moves on, so read it with `run_state`.

**Which energy.** On SIESTA a step's energy is its `E_KS`, and on a transport device
point the last row of its TranSIESTA loop, which is not the `E_KS` the output prints
after it. On PySCF it is the SCF's total energy, in eV here. SIESTA's output prints
`E_KS` to 0.0001 eV, and its `.MD.nc` history holds the steps between in full, so on
SIESTA `final_energy_ev` is good to 0.0001 eV: two stages can read the same.

**Where the coordinates stand.** They are the ones the engine ran. Prep moves the
structure it was handed as one, to place it in the box, and writes the moved
coordinates into the deck, so the deck and the run's own files already hold the
move.

```python
steps.applied_offset_ang                  # what prep moved the structure it was handed by
steps.positions_ang[0] - steps.applied_offset_ang   # that structure, where a first stage starts
```

A later stage and a SIESTA vibration's force constants start from where the step
before them ended, so there the first row less the offset is that place, in your
structure's frame.

**How it ended.** `steps.scf_converged` is whether its last SCF converged, as the
run says it. `steps.run_state` is how its run stands — the run door's answer,
asked before its steps are read, in the words `molbuilder jobset status` says it
(`finished`, `failed`, `running`, …,
[`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2): a run
killed at its time limit reads `failed`. `steps.file_ending` is what the output
file itself says of its end — `ended`, `stopped`, `out_of_memory`, `running` or
`unknown` ([`model/parse.md`](?doc=model/parse.md) § 2b) — one piece of the
evidence the run's state weighs, never the run's state: the file alone cannot
tell a slow run from one that died with no word. A file no run of ours holds
has no run to ask: `read_steps` refuses it, saying why no run holds it, and
`parse` reads it as it stands, its `run_state` the file's own ending
([`model/parse.md`](?doc=model/parse.md) § 2b).

## 4. The final geometry

```python
final = steps.last                        # a Structure: your order, labels, box
final.positions, final.elements, final.cell
final.labels(), final.held_atoms(for_spectrum=False)   # its labels; the atoms held
start = steps.first                       # where it started, the same way
```

To keep it, `molbuilder xv2xyz --from-run run-0/job.XV final.xyz` writes the pair in
your order. **PySCF** writes the pair itself; read it in your order:

```python
final, atoms, said = read_structure("01_coarse/run-0/J_optimized.xyz")
atoms.listed_by                           # 'user_index'
```

**SIESTA's `.XV` read alone** is the engine's: `read_xv` says so, since the file
says nothing of it. An optimization keeps your order, so here the two agree; a
transport calculation's or a SIESTA vibration's run does not, and row 0 is not
your atom 0: the three lines that put its rows in your order are in
[`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md) § 4.

## 5. One file as it stands

`parse` reads one file and hands it back in **its own order**; `atom_index_map` on
the answer says whose that is.

```python
r = parse("01_coarse/run-0/J_01_coarse.out")
r.atom_index_map.listed_by                # 'engine_index'
r.atom_index_map.table()[:2]              # each atom's user index and engine index
r.run_state, r.scf_converged, r.cause
r.frames[0].scf_history[-1]               # the first step's last SCF row
r.runtime_info["scf_criteria"]            # what the SCF had to reach
r.frames[-1].in_progress                  # the step still being computed, as it stands
```

Each `Structure` on the answer knows the order of the run or pair that holds the
file, so its own index answers are about your atoms:

```python
xv = parse("01_coarse/run-0/J.XV")
xv.structure.map_to_user_index([0])       # your index of this file's row 0
xv.structure.restored()                   # its atoms restored to your order
```

| file | reads as |
|---|---|
| `<label>_<stage>.out` (SIESTA), `.molwatch.log` | a trajectory: `frames`, `run_state` — the file's own ending ([`model/parse.md`](?doc=model/parse.md) § 2b), § 3's `steps.file_ending`, never the run's state — `scf_converged`, `runtime_info`. A PySCF run writes its steps into its `.molwatch.log`; a SIESTA run's holds only the input geometry prep put there |
| `<label>.XV`, a PySCF run's `_optimized.xyz` and `_initial.xyz`, a `.pdb` | a structure: `structure`, `cell` |
| any other `.xyz`: a pair's, geomeTRIC's `_geom_optim.xyz` | a trajectory: `frames`. `read_structure` reads a pair whole |
| `fdf.*.log` | what SIESTA read: `params`, `blocks` |
| `.scf-timing.log`, `.monitor.log`, `.util.csv` | what the run script measured: `metrics` |

**SIESTA's and PySCF's other files** — `.EIG`, `.ORB_INDX`, `.DM`, PySCF's `.chk` —
are the libraries': `sisl` reads SIESTA's, in the notebook's env and here alike, and
`pyscf` its own, in `molbuilder-pySCF` only, since the notebook's env does not hold
it. Their atoms are the engine's, and `atom_index_map(<the file>)` answers them as
any other.

## 6. The whole calculation, as one file

`jobset export` lays every run's steps on one grid, each step's SCF cycles beside
them, for a notebook, a spreadsheet or another machine, and writes outside the
calculation — in groups: `/runs` each run's record, `/steps` every step,
`/steps/scf` each step's SCF rows. A run that gives no step stands on the `run`
axis at its fill, `said` saying why, so a stage that died is never read as one that
was not asked.

```
molbuilder jobset export --bundle <calculation> --format netcdf --to <folder>   # <label>.optimization.nc
molbuilder jobset export --bundle <calculation> --format csv --to <folder>      # <label>.optimization-csv/
```

The Results tab's Export, in its top line, hands over the same files —
*NetCDF* the data file, *CSV* its tables as one zip
([`web/results.md`](?doc=web/results.md) § 1.1). A script writes the same with
`postprocess.export(calculation, folder, fmt="netcdf")` (or `"csv"`); what an
export refuses and says, on every road:
[`model/datafiles.md`](?doc=model/datafiles.md) § 5a.

```python
data = read_steps_data("exported/J.optimization.nc")
data["atom_index_map"].listed_by          # 'user_index'
steps = data["groups"]["steps"]["variables"]
steps["total_energy_ev"]["data"]          # by step, run by run
steps["run_of_step"]["data"]              # the run each step is of
steps["position_ang"]["attrs"]["units"]   # 'angstrom': every variable says what it is
scf = data["groups"]["steps/scf"]["variables"]
scf["scf_energy_ev"]["data"][0, :int(scf["scf_cycles"]["data"][0])]   # step 0's SCF energies
runs = data["groups"]["runs"]["variables"]
runs["scf_criteria"]["data"][0]           # what run 0's SCF had to reach
```

The same as labelled arrays, read whole with `xr.load_dataset`. An `xr.open_dataset`
keeps its handle on the file, and a second read of that file in one process can
crash it, so close one first
([`model/datafiles.md`](?doc=model/datafiles.md) § 4):

```python
import xarray as xr
steps = xr.load_dataset("exported/J.optimization.nc", group="steps")
steps.position_ang.sel(atom=0, xyz="z")   # your atom 0's z, by step
steps.total_energy_ev.where(steps.run_of_step == "01_coarse/run-0", drop=True)
runs = xr.load_dataset("exported/J.optimization.nc", group="runs")
runs.force_within_tolerance.sel(run="01_coarse/run-0") == 1
```

**A flag has three states**, yes, no and not stated. `read_steps_data` gives
them as the file stores them, `1`, `0` and `-1`
([`model/datafiles.md`](?doc=model/datafiles.md) § 3a); xarray as `1.0`, `0.0` and
NaN; a table as `1`, `0` and an empty cell. **Test `== 1`**, which means yes on
every road: `bool(-1)` and `bool(NaN)` are true, so `bool(...)` or `.all()` reads a
stage that died as passed.

Every variable and attribute it holds — its axes, kind, units and what it is: [`model/datafiles.md`](?doc=model/datafiles.md) § 9.5.

The framework it follows, and what every data file promises:
[`model/datafiles.md`](?doc=model/datafiles.md).

## 7. Atom indices

Every atom index here counts from **0**; MolView numbers an atom its index + 1 on
screen. A SIESTA `.fdf` and geomeTRIC's constraints count from 1, as their engines
do. The rule and every file's statement:
[`model/atom-index.md`](?doc=model/atom-index.md) § 1–§ 5.
