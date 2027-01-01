# Data files — one framework for every file molbuilder keeps its results in

**Role:** contract
**Domain:** model
**Module:** `molbuilder/ncdata.py` (the variable record, the one writer, the
one door, the tables) · `molbuilder/persist.py` (the atomic write) ·
`molbuilder/atom_permutation.py` (the atom index map) ·
`molbuilder/postprocess.py` (the one import).
**Companions:** [`model/atom-index.md`](?doc=model/atom-index.md) § 5 (which
index a file's atoms are listed by) · **every name a data file holds — each
file, group, variable and attribute, where it is and what it is — is in this
chapter's catalogue, § 9** *(the user, 2026-11-16: "a unified place to find
where it is and what it is")*; each file's own chapter explains its science
and links to its entry: [`engines/transport-results.md`](?doc=engines/transport-results.md)
§ 6 (the transport data file), [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)
§ 8 (the optical calls), [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2 (the Raman view), [`engines/vibration.md`](?doc=engines/vibration.md) § 6.10 (the vibration data
file), [`model/parse.md`](?doc=model/parse.md) § 5e (the digest,
`<label>.TBT.digest.nc` — the reading of a TBtrans data file, kept beside it) · the worked examples a person
starts from, [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md),
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md),
[`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md).

*(The user's decision, 2026-10-23: one framework-level agreement for every
data file and how molbuilder reaches it, rather than a solution per file —
this chapter, with the transport calculation as the case it serves, § 7.)*

## 0. What it serves

A calculation's results are read long after it ran, by readers molbuilder
does not control: its own pages and commands, a person's notebook (xarray,
netCDF4, sisl, pandas), a script on another machine a year later. A **data
file** is a NetCDF-4 file molbuilder writes so that every one of those
readers gets the same answer from the file alone. The framework promises
seven things, each kept by one piece of code:

| promise | kept by |
|---|---|
| **every value says what it is** — its units, its meaning, how it was obtained, the file it came from — readable with no molbuilder installed | the variable record, `ncdata.Var` (§ 2) |
| **every file and every group says what it is** — what it holds, which schema, which molbuilder wrote it, how its data were made — and each unit it uses, in words | the root's statement and each group's title, required by the one writer (§ 2b), one spelling for each unit (§ 2c) |
| **every file says which atoms its rows are** — listed by user index or engine index, each atom's index in both lists, counting from 0 | the atom index map, given to the writer as the atom axis itself (§ 3; [`model/atom-index.md`](?doc=model/atom-index.md) § 5) |
| **one shape for each kind** — one structure at one voltage is a 1 × 1 grid, never a different layout; a value not computed is the stated fill, never left out | each file's variable table and the one writer (§ 3) |
| **a file is written whole or not at all, and read as one version** | the one writer's atomic write; a long reading's version check at every step (§ 3, § 4) |
| **reading never crashes the process or blocks a page** — the NetCDF libraries are not thread-safe, and crash a process that holds two handles on one file | the one door, `ncdata.reading` (§ 4) |
| **the same content as tables**, for a spreadsheet, from the same bytes | `ncdata.as_tables` (§ 5) |

A data file is composed from the calculation's one composition — the
transport record, the vibration result — never read back from another file
by a second reader: it is that composition on its grid, for analysis.

## 1. The files

| file | what it is | written by | schema | its chapter · its names |
|---|---|---|---|---|
| `<label>.transport.nc` | every result of a transport calculation, in groups: the junction, each stage, each point and its device run, and the summary across the points | `jobset summarize task`; an export composes the same file | `molbuilder/transport-data@15` | [`engines/transport-results.md`](?doc=engines/transport-results.md) · § 9.1 |
| `<label>.spectra.nc` | a vibration result, beside its JSON — the same payload, tied by the JSON's sha256 | the result's one writer, at every write on both engines | `molbuilder/spectra-data@15` — every version from its version floor ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b), molbuilder 2.72.3, read by key, § 9.0.8 | [`engines/vibration.md`](?doc=engines/vibration.md) § 6.10, *The data file* · § 9.2 |
| `<label>.TBT.digest.nc` (`.TBT_UP` / `.TBT_DN`) | a TBtrans data file's DOS per orbital, k-averaged once and kept | the reading of the `.TBT.nc` beside it | `molbuilder/tbt-digest@5` | [`model/parse.md`](?doc=model/parse.md) § 5e · § 9.6 |
| `<label>.optical.nc` | a SIESTA vibration's optical calls — each frame's ε₂ on the photon energies, its mode, side and geometry, the settings the calls read — the Raman step among them: every call computed so far | the run's own steps around its SIESTA calls (§ 9.0.7) | `molbuilder/optical-data@6` — every version from its version floor, molbuilder 2.72.3, read by key, § 9.0.8 | [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8 · § 9.3 |
| `<label>.optimization.nc` · `<label>.steps.nc` | a calculation's runs and their steps (§ 9.5): every step its runs finished on one grid — each atom's position and force, its charges where the run printed them, the energy, the stress, the largest force — each step's SCF cycles, and each run's own record: whether it converged, how it ended; an optimization's data file, and a vibration's runs beside its own data files | an export alone (`stepsdata`, through `optimization.export` and `spectra.export`), never into the calculation | `molbuilder/run-steps@2` | [`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md) § 6, [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) § 7, § 9 · § 9.5 |
| `<label>.<chart>.nc` | what one chart on the Results page draws, as drawn: each curve of each tag, the thresholds, what the person had chosen | an export alone (`chartdata`, `POST /api/export/chart`), never into the calculation | `molbuilder/chart-data@1` | [`web/results.md`](?doc=web/results.md) § 1.2 · § 9.7 |
| `<label>.raman.nc` | a SIESTA vibration's Raman view at the laser, width and share a person named — per mode computed `∂α/∂Q` and the strength, at the laser and static, its push and its verdict, the cut, the share it is of and the Raman step, and the equilibrium `α`; what it was derived from by name and sha256 — the result, `<label>.spectra.json`, and the optical calls' data file | an export alone (`spectra.export`), never into the calculation | `molbuilder/raman-view@6` | [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2 · § 9.4 |

**An engine's NetCDF files molbuilder reads** come through the same door
(§ 4): TBtrans's `<label>.TBT.nc` (through sisl, `sile=True`) and SIESTA's
`<label>.MD.nc` history ([`model/parse.md`](?doc=model/parse.md) § 5a). **Not data files**: the
JSON records a calculation keeps (written whole by `persist.write_bytes`, the
atom index map under `atom_index_map` where they hold atoms — [`model/atom-index.md`](?doc=model/atom-index.md)
§ 5), the text logs, the decks.

## 2. A variable states itself — `ncdata.Var`

Each file's writer holds a table of `Var` rows — the file's whole
content, named once, read by the writer and the reader alike; the catalogue
(§ 9) lists every row with what it means:

| field | what it says |
|---|---|
| name, dimensions | the variable, over its axes — every axis a row of § 2a and a coordinate of its own name, so a reader selects by value (`transmission.sel(bias_v=0.2)`) |
| `kind` | `given` (an input as stated), `raw` (as the engine printed it), `derived` (molbuilder's computation), `state` (what happened: a run's state, why a value is missing), `coordinate` |
| `units` · `long_name` · `definition` | one spelling a unit (`angstrom`, `A`, `eV`); what it is; how it is obtained — the formula for a derived one. **A value cited from another record keeps what it means**: a frame set's rows ([`model/structure.md`](?doc=model/structure.md) § 2.2f) are carried whole in the file's `structure_json`, each with its meaning as written (`note`), so a number carried into a file still says what it is and how it was obtained; no variable holds a maker's row — the one row a calculation reads, each frame's `weight`, is the file's own label with the calculation's own definition |
| `source` | for a raw one, the file it was read from |
| `auxiliary` | a label beside an axis (CF auxiliary coordinate, named in each variable's `coordinates`): an atom's element, a frame's folder — **of the kind its value is** (`given`, `raw`), never `coordinate`, which is an axis's own |
| `atom_index` | its values are atom indices, counting by the file's atom index map (`free_atom`, a digest's `device_orbital_atom`) |

**Every variable says what it is**: its long name and its definition,
never empty; a number its unit in one spelling of § 2c — `1` where it has
none; a text no unit. **A quantity is a variable**, over its axes or over
none (a variable of no dimension: a step, a window's ends, a temperature):
never an attribute, which holds text — a sentence, a name, a record as JSON
— a count or a flag. The one writer refuses a variable that does not say
what it is, and a real number kept as an attribute (§ 3); a whole number it
cannot tell from a count, so a quantity kept as one is the writer's own
error to avoid.

**Encoding, so a round trip is exact**: a number's fill is NaN, a text's the
empty string, an integer's its stated fill (`empty`); a boolean an `int8`
with `flag_values 0 1` (`flag`); an empty list a dimension of length 0; a
nested record JSON text (`json_attr`), read back as the record by `unjson_attr`.
A result with parts is written in groups (the vibration result's `/structure`,
`/equilibrium`, `/modes`; the transport data file's `/structure`,
`/stages/<stage>`, `/points/<point>` and `/summary`, every group read alone
— its axes its own coordinates — and a value two groups hold written once
from one record entry, [`engines/transport-results.md`](?doc=engines/transport-results.md) § 6).

**Which attributes are records is each file's stated list** — the transport
data file's `transport.datafile.RECORD_ATTRS` — its frames' part's
`frame_average.RECORD_ATTRS` (`frame_warnings`, `average_assumptions`) among
them — a chart file's
`chartdata.RECORD_ATTRS`, the vibration result's
`spectra.datafile.RECORD_ATTRS` (its block tables' `json` entries, the
thermochemistry grid's `curves` and the charges' `partitions`), the optical
calls' `spectra.optical_data.RECORD_ATTRS` and the Raman view's
`spectra.raman.RECORD_ATTRS`, `structure_json` the framework's — each
marked **record** in § 9, written by that list (`ncdata.json_attrs`) and
read back by it — each name's JSON text decoded (`ncdata.unjson_attr`;
`ncdata.unjson_attrs` over a whole set of attributes): by `ncdata.read_file`
where a file is read back as variables, by its own reader where that
rebuilds a record (§ 3a).
A name on the list is a record the file promises,
and its reader hands it over as data; any other attribute is text, as written,
and promises nothing *(the user, 2026-11-04)*.

## 2a. The axes — one name for one concept, in every file

*(The user, 2026-10-24: "i need a document/contract with existing known axis
and what to do in the future when more axis that is not in the document
appears. name consistency should be explicit and documented.")*

**Every axis of every data file is a row of the table below** — its name,
what its points are, the values its coordinate holds, its units and the
files that use it. The table is the one source: `ncdata.AXES` holds the same
rows, and the one writer (§ 3) refuses a dimension that is not one of them,
naming this section — in every file, every group, the root's included.

**The rules:**

1. **One concept, one name; one name, one concept** — in every file. The
   energy relative to the device's Fermi level is `energy_ev` in the transport
   data file and in the digest alike; `xyz` is a Cartesian component wherever
   it appears, and never a cell vector's. **In a file of groups, no
   variable takes the name of an axis an enclosing group defines**: a tree
   reader (xarray's DataTree) hands the inherited axis in its place, the
   value lost without an error — the one writer refuses it
   (`ncdata.write_group`), and the transport data file's stage and device
   energies are `total_energy_ev` for it — the concept's one name. **A
   variable never runs over one axis twice**: xarray warns that it does not
   support it, and a selection takes both at once (`.sel(free_atom=3)` gives
   a matrix's diagonal entry, not atom 3's row; xarray 2026.7.0). A matrix's
   columns, where they are of the rows' concept, are an axis of their own,
   named by what they are of before the concept's name: the force
   constants' `force_free_atom` and `force_xyz` (§ 9.2).
2. **How a name is made**: lowercase, words joined by `_`; an axis and a
   variable named for one point (singular), an attribute that lists
   several plural (`spins`, `partitions`); a word whole (`index`, never
   `idx`) but for an abbreviation its field writes itself, used one way in
   every file and said in its variable's words:

   | abbreviation | means |
   |---|---|
   | `scf` | self-consistent field |
   | `dos` | density of states |
   | `iv` | current–voltage |
   | `ir` | infrared |
   | `mo` | molecular orbital |
   | `homo` | highest occupied molecular orbital |
   | `zpe` | zero-point energy |
   | `vib` | vibration |
   | `fc` | force constant |
   | `es` | electronic structure |
   | `eq` · `neq` | equilibrium · non-equilibrium |
   | `negf` | non-equilibrium Green's function |
   | `tbt` | TBtrans |
   | `vha` | SIESTA's Hartree potential, Vha |
   | `kt` | k_B T |
   | `ddmax` · `dhmax` | SIESTA's own: the largest change of the density matrix, of the Hamiltonian, in an SCF cycle |
   | `gnorm` · `ddm` | PySCF's own: the orbital gradient's norm, the density matrix's change |
   | `abs` | an absolute value, as a log axis draws it |
   | `imag` | imaginary |
   | `fd` | finite difference |
   | `iscf` | an SCF cycle's own number |
   | `cpu` · `gpu` | central · graphics processing unit |
   | `max` | maximum |
   | `mtime` | a file's modification time |
   | `n_` | the number of |

   A count says what it counts
   (`scf_cycles`, `n_modes`, `removed_motions_count`). An axis or a variable of a physical
   quantity ends with its unit, spelled as § 2c's "in a name" column says
   (`energy_ev`, `bias_v`, `temperature_k`, `dos_total_per_ev`); the axis of
   counted things names the thing (`atom`, `mode`, `frame`); a subset of a
   counted thing is `<subset>_<thing>` (`free_atom`, `device_atom`,
   `device_orbital`), its coordinate the thing's own index. **One concept
   keeps one name in every file**: the converged total energy is
   `total_energy_<unit>` — E_KS of its last SCF cycle, converged where its
   `scf_converged` says so (an SCF row's own, `scf_energy_ev`); the Fermi
   level `fermi_level_ev`; a run's SCF count `scf_cycles`; a stage
   `stage`; the one spin channel of a calculation that is not
   spin-polarized `unpolarized`. A name a group's prefix scopes keeps it
   where values of several owners sit together (the transport summary's
   `device_…` and `point_state`, the steps file's `run_state`). **A
   record a file keeps whole as JSON text** (`current_means`,
   `fermi_frames`) keeps the keys its own contract gives it; every other
   name — variables, attributes, axes — is the file's and follows this
   rule, a value whose record key differs stating that key
   (`ncdata.Var.key`; § 9 gives it). The one writer refuses a number whose
   name does not end with its unit (`units.UNIT_IN_NAME`, read by `units.unit_of_name`).
3. **Every axis has a coordinate of its own name**, so a reader selects by
   value (`ds.sel(bias_v=0.2)`, `ds.sel(mode=7)`): a quantity's values; a
   counted thing's index, its base said in the coordinate's `definition`;
   labels as text (`x`, `y`, `z`). A second label of the same points (an
   atom's element, a frame's folder) is an auxiliary coordinate beside it.
   An atom index counts by the file's atom index map (§ 3; `atom_index`).
4. **A new axis**: in the same change that first writes it, its row is added
   here and to `ncdata.AXES` — its name made by rule 2 and checked against
   every row for a concept already named. Until then the writer refuses it.
5. **A row is never renamed in place.** A renamed axis is the same axis: its
   former name is read as its own, listed in
   [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b (*read under a
   former name*), and the file's version does not move — a version moves only
   when a name stays and its meaning changes (§ 6.1b there). A digest of
   another version is out of date and made again from its source
   ([`model/parse.md`](?doc=model/parse.md) § 5e).

| axis | its points | its coordinate's values | units (— labels) | files |
|---|---|---|---|---|
| `atom` | the atoms | each atom's index by the file's atom index map — the user index in the transport, vibration, optical and steps files, the engine index in the digest (`atoms_listed_by`), from 0 | 1 | transport, vibration (`/structure`), optical, steps, digest |
| `free_atom` | the atoms a vibration moves | their atom indices, from 0 | 1 | vibration |
| `force_free_atom` | the atoms a vibration moves, as the atoms a force acts on — the force constants' columns, whose rows are `free_atom` | their atom indices, from 0 | 1 | vibration |
| `force_xyz` | a Cartesian component of that force — the force constants' columns, whose rows are `xyz` | `x`, `y`, `z` | — | vibration |
| `field_xyz` | a Cartesian component of the field a polarizability answers — its columns, whose rows are `xyz` | `x`, `y`, `z` | — | vibration |
| `device_atom` | the atoms of TranSIESTA's device region | their atom indices, from 0 | 1 | digest |
| `atom_bound` | each atom's first orbital, and one past the last | from 0 to the atom count | 1 | digest |
| `device_orbital` | the device region's orbitals, one DOS column each | each orbital's index in the geometry, from 0; its atom beside it (`device_orbital_atom`) | 1 | digest |
| `orbital` | the junction's basis orbitals, every atom's, in the device run's order | each orbital's index in the geometry, from 0 — the digest's `device_orbital` names a subset of them; its atom, quantum numbers and type beside it (`orbital_atom` …) | 1 | transport (`/structure`) |
| `xyz` | a Cartesian component | `x`, `y`, `z` | — | transport, vibration, optical, steps, digest |
| `cell_vector` | the cell's three vectors | `a`, `b`, `c` | — | transport, vibration, optical (`/structure`), steps, digest |
| `reciprocal_vector` | the reciprocal cell's three vectors — a k-point's reduced components | `b1`, `b2`, `b3` | — | digest |
| `kpoint` | the k-points a reading averaged over | from 0 | 1 | digest |
| `frame` | a frame set's frames — a transport calculation's structures, a vibration's optical calls (the reference geometry, then each mode's two sides) | from 0, as MolView's API counts | 1 | transport, optical |
| `bias_v` | the voltages computed | each voltage | V | transport |
| `iv_bias_v` | the I–V's voltages | each voltage | V | transport |
| `energy_ev` | energy relative to the device's Fermi level, the zero TBtrans measures from — the leads' common Fermi level at 0 V; under a bias V the left lead's chemical potential sits at +V/2 on it and the right's at −V/2 | each energy, ascending | eV | transport, digest |
| `spin` | spin channels | `up` and `down`, or `unpolarized` — the one channel of a calculation that is not spin-polarized | — | transport, optical |
| `lead` | the two leads | their names as TBtrans names them | — | transport, digest |
| `region` | molbuilder's regions of the junction | `L-electrode`, `bridge`, `R-electrode` | — | transport |
| `eigenchannel` | transmission eigenchannels | from 0, as TBtrans orders them | 1 | transport, digest |
| `scf_cycle` | an SCF's rows | from 0, in the order the engine printed the rows; past the SCF's own count (`scf_cycles`) the fill | 1 | transport, steps |
| `charge_part` | TranSIESTA's charge columns | `D`, `E1`, `C1`, … as its `ts-q:` header names them | — | transport |
| `mode` | vibrational modes | 1-based, ascending frequency | 1 | vibration, Raman view |
| `removed` | the rigid motions removed | from 0 | 1 | vibration |
| `mo` | molecular orbitals | from 0, ascending energy | 1 | vibration |
| `probed_mode` | the modes the electronic-structure probe ran on | each mode's 1-based index | 1 | vibration |
| `window` | an orbital's place in the probe's window | from 0, ascending energy | 1 | vibration |
| `degenerate_set` | a vibration's sets of modes of one frequency | the set's index, from 0, in the order of its first mode | 1 | vibration (`/modes/degenerate_sets`) |
| `set_member` | a mode's place in its degenerate set | from 0, in the order of the set's modes' numbers | 1 | vibration (`/modes/degenerate_sets`) |
| `node` | the nodes of a probed mode's state the probe computed at | from 0 in the set's order, 0 the equilibrium, then $+q_1, -q_1, +q_2, \dots$ ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4) | 1 | vibration |
| `temperature_k` | the temperatures a quantity is stated at — the thermochemistry's grid, and the modes' own (`/modes/thermal`, which temperatures: [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 3) | each temperature | K | vibration |
| `fc_step` | a SIESTA force-constant run's steps | from 0, step 0 the reference geometry, then each displacement in SIESTA's order | 1 | vibration (`/partial_charges`) |
| `photon_energy_ev` | the light's energy, ħω — a concept apart from `energy_ev`, which is an electron's energy relative to the device's Fermi level at 0 V | each photon energy as SIESTA wrote it, ascending | eV | optical |
| `run` | a calculation's runs, stage by stage and each stage's starts in turn | each run's folder below the calculation (`01_coarse/run-0`) | — | steps |
| `step` | those runs' steps, run by run | from 0; the run each is of beside it (`run_of_step`) | 1 | steps |
| `voigt` | a stress tensor's six components | `xx`, `yy`, `zz`, `yz`, `xz`, `xy`, SIESTA's order | — | steps |
| `curve` | a chart's curves of one tag | from 0, in the order the chart drew them; each one's legend name beside it (`curve_name`) | 1 | chart |
| `curve_point` | a curve's points | from 0, in the order the chart drew them; a curve of fewer points padded with the fill | 1 | chart |

**Files written before these names** — before molbuilder 2.72.3, the version
floor (the runs' steps, 2.74.0; [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b) — are not read, each refused with its way on
(§ 9.0.8); a name renamed since is read under its former name, as rule 5
says; a digest of another version is out of date, read again from its
`.TBT.nc`.

## 2b. The file and each group say what they are

*(Proposed 2026-10-27 — "one rule in the shared writer: every file and group
says what it is, plus the versions and the units of numbers stored as
attributes; then each file's own gaps get filled" — and the user's yes: "go
ahead with the NetCDF self-description".)*

Every file states, on its root, its `title`, `schema`, `molbuilder_version`,
`source`, `Conventions` and `unit_meanings`, and every group its `title` —
what each says: § 9.0.1.

The root's are written by the file's own statement (`ncdata.state`), a
group's title with its variables (`write_group(…, title=)`), and
`unit_meanings` by the writer from the units the variables state; the one
writer refuses a file whose root or any group lacks one (`ncdata.as_bytes`).
**The writer states no time of its own**: a file composed again from the
same records holds the same groups, variables, values and attributes — an
export is the data file `summarize` writes (§ 1) — and when its data were
made is its sources' own record (each run's launch and end, `run.json`); a
time a record holds — the vibration result's `timestamp` — is that record's,
carried as it is. **Its bytes are not the same**: the HDF5 library under
NetCDF-4 stamps the file's root header with the time it was built (four
times and their checksum), so two compositions a second apart differ in
those bytes alone; a file is compared by what it holds, never by its
sha256.

## 2c. Units — one spelling each; what a number is

**Every unit a data file states a number in is a row of the table below**,
spelled one way in every file, and the one writer refuses a number in another
spelling. **A name carries its unit as the "in a name" column spells it** —
`force_ev_per_ang`, `dos_total_per_ev`, `raman_activity_ang4_per_amu` — and a
number with no unit (`1`) carries none *(the user, 2026-11-16: "fix all, style
too")*. A new unit is a row here and there, in the change that first writes
it.

**The table is molbuilder's one list of units, in `units.py`** — one row per
unit (`units._TABLE`), its columns `units.UNITS` (each spelling and what it
means), `units.UNIT_IN_NAME` (each as a name spells it) and
`units.UNIT_ON_A_PAGE` (each as a page shows it, the last column) — which
travels with the constants alone, so the structure reads it too, and
`ncdata`'s checks read it. **The unit a name carries** is read from its
ending after an underscore by one function, `units.unit_of_name`: the
longest ending, so `force_ev_per_ang` is eV/angstrom; a name ending in a
unit's inverse (`x_per_ang`) carries none of the table's; the one-letter
endings `_a`, `_k`, `_s`, `_v`, `_e` are read too; and a bare name — a
lattice constant `a` — is a name, never a unit. A data file's variable
states the unit its name carries (`ncdata.check_said` asks it); a
structure's row whose name carries a unit leaves its own `unit` blank, and
any other number states its unit there in any spelling, shown as written
([`model/structure.md`](?doc=model/structure.md) § 2.2d) — a unit typed in its
page look (`Å`) read as its spelling (`units.unit_spelled`).

| spelling | means | in a name | on a page |
|---|---|---|---|
| `1` | no unit — a count, an index, a fraction or a flag | — | — |
| `%` | per cent | `percent` | % |
| `s` | second | `s` | s |
| `K` | kelvin | `k` | K |
| `V` | volt | `v` | V |
| `A` | ampere — never ångström | `a` | A |
| `e` | the elementary charge, 1.602176634×10⁻¹⁹ C | `e` | e |
| `eV` | electronvolt, 1.602176634×10⁻¹⁹ J | `ev` | eV |
| `eV/angstrom` | electronvolt per ångström | `ev_per_ang` | eV/Å |
| `eV/angstrom^2` | electronvolt per square ångström — a force constant as SIESTA's `.FC` states it; a displacement sweep's table ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.9) | `ev_per_ang2` | eV/Å² |
| `kbar` | kilobar, 10⁸ Pa | `kbar` | kbar |
| `1/eV` | per electronvolt | `per_ev` | 1/eV |
| `Eh` | hartree, the atomic unit of energy, 27.211386 eV | `eh` | Eₕ |
| `Eh^2` | hartree squared | `eh2` | Eₕ² |
| `Eh/K` | hartree per kelvin | `eh_per_k` | Eₕ/K |
| `Eh/bohr` | hartree per bohr, the atomic unit of force (1 bohr = 0.529177 Å) | `eh_per_bohr` | Eₕ/bohr |
| `Eh/bohr^2` | hartree per bohr squared, the atomic unit of a force constant (97.1736 eV/Å²) — a vibration's force constants (§ 9.2) | `eh_per_bohr2` | Eₕ/bohr² |
| `atm` | standard atmosphere, 101325 Pa | `atm` | atm |
| `G0` | the conductance quantum, 2e²/h = 7.748092×10⁻⁵ S | `g0` | G₀ |
| `nm` | nanometre | `nm` | nm |
| `cm-1` | wavenumber, per centimetre | `cm1` | cm⁻¹ |
| `km/mol` | kilometre per mole | `km_per_mol` | km/mol |
| `kcal/mol` | kilocalorie per mole, 4.184 kJ/mol — a chart's thermochemistry (§ 9.7) | `kcal_per_mol` | kcal/mol |
| `GB` | gigabyte, 2^30 bytes — molbuilder's sizes are 1024-based, as Slurm's G is; a benchmark trial's memory peaks (§ 9.7) | `gb` | GB |
| `angstrom` | ångström, 10⁻¹⁰ m | `ang` | Å |
| `angstrom^3` | cubic ångström | `ang3` | Å³ |
| `amu` | the unified atomic mass unit (dalton), 1.66053907e-27 kg | `amu` | amu |
| `amu^1/2 angstrom` | square-root amu times ångström | `amu12_ang` | amu½·Å |
| `amu^-1/2` | per square-root amu | `per_amu12` | amu⁻½ |
| `angstrom^2/amu^1/2` | square ångström per square-root amu | `ang2_per_amu12` | Å²/amu½ |
| `D/(angstrom amu^1/2)` | debye (3.33564×10⁻³⁰ C m) per ångström per square-root amu | `d_per_ang_amu12` | D/(Å·amu½) |
| `angstrom^4/amu` | ångström to the fourth per amu | `ang4_per_amu` | Å⁴/amu |
| `mdyn/angstrom` | millidyne per ångström, 100 N/m — a mode's force constant, as Gaussian prints it (`/modes`) | `mdyn_per_ang` | mdyn/Å |

**CF-1.8 and its units**: CF reads a unit through UDUNITS, which has no
name for the hartree, the conductance quantum or a square-root mass; those
are spelled as the table says, and every file states each spelling it uses
in words (`unit_meanings`, § 2b), so a reader without molbuilder reads what
a number is in.

**What a number is, and a count.** The units module (`units`,
[`architecture.md`](?doc=architecture.md) § 3, *infrastructure*) holds the
project's one rule of each, which every door reads:

- **A count is an integer.** A level, an average's order, a number of frames, a
  size, a start and a stream key's entries are Python or numpy integers, 0 or
  more (`nodes` 1 or more); `2.0` is refused by name, as a truth value is — and
  so is a mode's number, 1 or more (`v.mode(2.0)`,
  [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6). One
  door answers what a count is, `units.whole_number(raw, what, least)`.
- **A number is one finite real number**: a Python or numpy integer or real — a
  0-d array of one too, or for a list of them, a list, a tuple or an array of
  integers or reals — never a truth value, a text, NaN or an infinity, each
  refused by name, never turned into a number (`True` is no 1, `"300"` no 300).
  One door answers what a number is, `units.finite_number(raw)` — the float, or
  `None` for anything else — and each call refuses a `None` in its own words,
  naming its argument and keeping its own range. Text that spells a finite
  number — what a request or a command line carries — is read by
  `units.finite_number_in_text(text)`. (The vibration toolkit's list of what it
  reads this way — a temperature, a mean, a frequency, a spread, a scale, a
  mass, a weight, a chance on a level, a coordinate where points are placed —
  stays in [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md)
  § 9.1, *Four facts*.)
- **A refusal quotes what it was given one way**, `units.given_words(raw)`:
  Python's spelling, a numpy number as the plain number it holds and a numpy
  array as its list, inside a plain list, tuple or dict too — *got 2.0*, never
  *got np.float64(2.0)*; a text in its quotes. A 0-d array says it is an array,
  *array(2)*, and an array of Python objects its *dtype=object* — the arrays a
  count or a number may be refused for being; an array past 1000 items is cut
  on every axis longer than six to its first and last three, as numpy prints
  one, and an empty one is *[]*; a value that breaks when read is said as
  Python writes it.
- `units` is written without numpy, which it never imports: it travels in the
  monitor's bundle, which carries none
  ([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3, *What
  ships beside a job*).

## 3. Writing — one writer

`ncdata.write_group(group, dims, variables, values, title=)` writes a group's
title, dimensions and variables from the table, each with its attributes and its
`coordinates`. **Every axis it creates or its variables use is a row of
§ 2a** (`ncdata.AXES`), with a coordinate of its own name in the row's units
— else it refuses, naming § 2a (`ncdata.check_axes`); a group states its own
axes, never one its parent created. **Every variable says what it is**
(`ncdata.check_said`, § 2): a long name, a definition, a number's unit
from § 2c, a raw one its source. **Every number is stored compressed** (zlib,
level 4), which any NetCDF reader undoes by itself; a text is not. **The file states itself** (`ncdata.state`, § 2b) before it is
closed; `ncdata.as_bytes` refuses a root or a group that does not, and an
attribute holding a real number. **The atom axis is given as its atom index map, never a
count** (`dims={"atom": atoms, …}`, an `AtomIndexMap`): the writer states
`atoms_listed_by`, `atom_index_base` and, where a column is missing,
`atom_index_why` as the group's attributes, and `user_atom_index` /
`engine_atom_index` as variables on the axis — each where it is known — and
refuses a bare number, or a map over another count. **A record's values
reach the grid by one copy** (`ncdata.copy_stated`): each variable a record
fills is given, at its cell, the value the record states at the variable's
record key (`ncdata.Var.key`, a dotted key a path through the record's
nested blocks) — a flag `1` or `0` from its yes or no — and a value the
record does not state keeps the variable's fill, as does each gap inside a
value it states, a `null` at any depth (a failed node's row of orbital
energies, an orbital whose partner lies outside the window). Which variables
a record fills is its file's own table: the transport file's points, stages
and spin channels and the frames' average; the vibration result's blocks,
modes, thermal rows, probe, grid and charges; the optical calls' settings
and frames; the Raman view's numbers and modes. A value a writer reshapes —
the optical calls' ε₂, a record's by spin then photon energy, the file's by
photon energy then spin — and an axis's own values are its writer's, but
where a record states the axis itself: the vibration result's two
temperature axes, `/modes/thermal`'s `temperature_k` and `/thermo/grid`'s
(from `temperatures_K`), are copied from their record keys with the values
over them.
**The file is built in
memory** (`in_memory`, `as_bytes`) and handed whole to the package's one
atomic writer (`persist.write_bytes`): a reader sees the old file or the new
one, never half of either. Every NetCDF call — a write included — holds the
process's one lock (§ 4).

## 3a. One framework for what every file shares

*(The user, 2026-11-16: "make sure the code discipline of unified api and
framework level implementation is honored with no duplicated/redundant code
or design"; a review across the kinds found each of these written two to
seven ways.)*

**A structure, one layout in every file.** The geometry a file is about is
laid out by one door, `ncdata.structure_vars` with its values
`structure_values` and its attribute `structure_attrs`. It is written whole
for a file of one geometry by `write_structure_group`, its title saying which
geometry it is (the vibration result, the optical calls), and read back by
`read_structure_group`. The group `/structure` holds (every variable and what
it is: § 9.0.5):

- the atom axis, listed by the file's atom index map; `xyz`, `cell_vector`;
- each atom's `element` (a label beside the atom axis), `mass_amu` (a value;
  the fill where the structure states none) and `held` (whether the atom was
  held — a vibration's file both held labels, any other file its structure's
  `frozen_atoms` — a flag);
- `position_ang` — over `atom`, `xyz` for one geometry, over `frame`, `atom`,
  `xyz` in a file whose kind runs over frames (the transport data file, one
  frame for one structure);
- `cell_ang` over `cell_vector`, `xyz`; `axis_kind` over **`cell_vector`** —
  each lattice vector's periodicity, never a Cartesian component's (§ 2a
  rule 1);
- the attribute `structure_json`, `Structure.to_dict(view=False)` whole, **its
  labels among it — never a second encoding of them by hand**, read back as
  its dict by the framework.

A kind adds its own variables to the same group in the same write (the
transport file: each atom's region, the basis orbitals, each frame's
`weight` — a frame set's other rows are `structure_json`'s, § 9.1); a reader
asks the structure's labels of `Structure.from_dict(structure_json)`. A
calculation's runs and their steps (§ 9.5) are not laid out so: their
geometry is a trajectory, each step's positions and each run's held atoms
and cell, stated beside its steps ([`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md)
§ 6).

**An SCF history, one layout in every file.** A run's SCF rows — a
transport stage's and device point's (§ 9.1), each step's of a
calculation's runs (§ 9.5) — are written by one door,
`ncdata.scf_history_vars` with its values `scf_history_values`: the count
`scf_cycles` (`−1` where none ran, `0` being a count) and a variable per
column the engine declares, over `scf_cycle` and the points the history is
of. **An engine's columns are declared once**, each with the name every file
gives it, its kind, units and words (the engine table's `scf_columns`:
SIESTA's `parse.engines.siesta_grammar.SCF_COLUMNS`, PySCF's
`parse.engines.molwatch_grammar.SCF_COLUMNS`) — one concept, one name, on
both engines (`scf_iscf`, `scf_energy_ev`, `scf_delta_e_ev`); a record that
keeps a run's rows keeps the declaration's keys (the transport record). Every
name and what it is: § 9.0.6.

**A record held as text says so.** A variable whose text is a record — a
JSON list or object (a run's phases, a point's digests) — is
declared so (`Var(…, json=True)`, written with the attribute `content`
`json`): its writer hands the records to the one writer, which writes each
as its text (`ncdata.write_group`, a record not stated the fill, the empty
text), and the one reader of variables (`ncdata.read_variables`) hands it
back as the record, the fill as `None`; no caller encodes or decodes one by
hand. The tables (§ 5) keep the text as the file holds it.

**An axis more than one file runs over has its coordinate from its row.**
Its row of `ncdata.AXES` carries its coordinate's meaning, once — the atoms
by the file's map; `xyz`, `cell_vector`, `reciprocal_vector` with their fixed
labels; `frame`, `energy_ev`, `spin`, `lead`, `eigenchannel`, `mode`,
`scf_cycle` — and
`ncdata.coordinate(axis, more=, source=)` makes the coordinate variable, a
file adding only where its points come from and, for a raw one, its source;
`ncdata.axis_values` gives a fixed axis's values. An axis one kind alone
runs over (a vibration's `fc_step`; the steps file's `run`, `step`,
`voigt` — its labels the order SIESTA prints the stress in,
`siesta_grammar.VOIGT`) has its coordinate declared once, in that kind's
writer.

**The engine, said once.** `ncdata.state(…, engine=, engine_version=,
computed_in=)` writes `source` in one sentence — *computed by SIESTA 5.4.2
in …*, *its version not stated by its output* where none is — and the
attribute `engine_version`, the version read by the one reader of an engine
output's build header (`siesta_reader.engine_version`); a file derived from
others states `derived_from=` — and, a view derived from files an engine
computed (the Raman view), both, in one sentence. One name,
`engine_version`, wherever a file states an engine's version; a file
that states
only what it was derived from (the steps file, a TBtrans digest)
states none.

**A file read back by one door.** Every data file is opened by the one
opener, `ncdata.opened`, which refuses what is no data file (a folder, a file
that does not open as NetCDF) in the reader's own kind. The atom index map's
reader and a TBtrans digest ask it alone; every other reader goes through one
of the two doors that read the file by its family:

- `ncdata.checked` — its outline: groups, attributes and the variables'
  names, the values the reader's to read — so a row there reads an attribute
  or a group — and the values of each variable its family retires alone, so
  its note says the value it held
  ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b,
  *The words*): the optical calls' `/frames/state`;
- `ncdata.read_file` — read whole (§ 4), so a row there reads a variable's
  values: the Raman view's, whose share a view before version 6 states none
  of.

**Its version is answered by `persist.check_schema`**, the one check of the
schema convention for every record and every data file:

- a file of another schema is refused by name;
- one written before its version floor (§ 9.0.8) is refused with its way on;
- **a file of any version since is read by key** — its root attributes, its
  groups' attributes and its variables' names, and where it is read whole
  their values (`ncdata.read_file(…, family=)`), a retired variable's on
  either door, asked of `persist.by_key`:
  a variable absent is said missing; one whose meaning changed since the
  file's version is taken by its row of
  [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b (converted, worked out again from the file, or left out
  and said, with the command that writes it again: the transport file's
  `summarize task`, an export, or the vibration run again); and the version,
  when not the current, is one note.

Each reader's refusal is its own type with one mark, `persist.FileRefused`,
which the command line and the web server say at their edge
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1). A TBtrans digest is not refused: one of another
version is out of date and read again ([`model/parse.md`](?doc=model/parse.md) § 5e).
A file's groups are walked by one walk, `ncdata.groups`, a group after its
parent — the tables (§ 5), the atom index door, the file's own statement.

**A file read back as variables alone** — the transport data file, the steps
file — is `ncdata.read_file(path, family=)`: `{attrs, groups: {path: {attrs,
variables}}}`, the root under `""`, its records decoded and its flags as the
file stores them — `1` yes, `0` no, `-1` not stated (xarray masks the last
as NaN, a table leaves its cell empty): **test `== 1`**, which means yes on
every road.

**A file whose reader rebuilds a record** — the vibration result's payload,
the optical calls' frames, the Raman view's modes — does that from the same
doors and its writer's own tables read the other way: each value at its
variable's record key — the vibration result's by `ncdata.put_at_key`, a
dotted key making the blocks it passes through — and each record by the
file's list, `json_attrs` read back (`ncdata.unjson_attrs` where the reader
takes a group's attributes whole, as the vibration result's does;
`ncdata.unjson_attr` name by name where it picks them, as the optical calls'
and the Raman view's do).

A file's version moves only when a variable keeps its name and changes what
it means ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b, *the
versions are frozen*); a variable added or removed never moves it, and every
version of a file is read by its reader (above).

## 4. Reading — one door, one access, one handle

**One door for every NetCDF file molbuilder opens** (`ncdata.reading`):
`with reading(path) as ds:` holds the process's one lock (`ncdata.NC_LOCK`),
opens the file read-only — a `netCDF4.Dataset`, or with `sile=True` a sisl
sile for an engine's own file sisl reads, a TBtrans `.TBT.nc` — and closes it
before the lock is released. Two measured failures make the rule:

| measured | so |
|---|---|
| 2026-10-22: two request threads inside netCDF-C at once — two readings and two pages asking states, in one process — segfaulted in 2 of 3 runs; the library is not thread-safe | **one access at a time in the process**: every open, read and write holds the one lock |
| 2026-10-23, netCDF-C 4.10.1 and HDF5 2.2.0, every env here: two handles on one file in one process share one open file (one descriptor); after the second reads a text variable and closes, the next open of that file segfaults — while the handle still held reads on, and numbers alone never do; two separate processes, each with its own handle, never | **no handle outlives its access**: molbuilder's process never holds two handles on one file, so it never reaches that sequence |

**A long reading is a series of accesses**, so the page's other requests run
between its steps and never meet a held handle; each step checks the file is
the version the reading began with (its size and time), and refuses one that
changed rather than mix two. **A file opened again inside its own access is
refused by name** (`ncdata.OpenedTwice`) — the one mistake the door can see —
and no reader's own "this file does not read" swallows it. **Nothing is read
whole into memory** but an export's bytes — what it composed, laid out as
tables, and the data files it copies, each read once and opened from those
same bytes (`ncdata.reading(path, data=)`), so what it copies is what was
read. **The door is the only opener** of a NetCDF file
in molbuilder's code — each data file's reader (`transport.datafile.
read_data_file`, `spectra.datafile.read_spectra_data`,
`spectra.optical_data.read_optical_data`, `spectra.raman.read_raman_data`,
`stepsdata.read_data_file`, the digest's), the
TBtrans parser, the `.MD.nc` reader, the atom index map's reader — kept so by
review; sisl reads an engine's other files (`.TS.HSX`, `.ORB_INDX`), which
are not NetCDF, through its own doors. **Every reader gives the map back with
the data**: `read_variables(group)` — every variable of the group, each
by its name — and
`read_atom_index_map(group)` — the
map's one reader, `AtomIndexMap.from_dict`, checked as it is read.

**Outside molbuilder's process** — a notebook, a person's script —
molbuilder's readers go through the same door; a handle the person opens is
theirs, and [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md)
§ 7 says the libraries' limit: read
with `xr.load_dataset` (whole, no handle kept), or close an
`xr.open_dataset` before the same file is read again.

## 5. As tables — `ncdata.as_tables`

Any data file molbuilder writes, laid out for a spreadsheet from its bytes —
never a second reader of the calculation (`ncdata.as_tables`):

- **one long table per set of axes** in each group, under its path, every
  variable over the same axes in it, named by them (the transport file's
  `summary/frame_bias_v_energy_ev.csv`, `summary/frame_bias_v.csv`,
  `stages/seed/scf_cycle.csv`); the variables of no dimension in its
  `scalars.csv`, one row; a group's tables keeping its enclosing groups'
  axes;
- **one row per point of those axes**, each axis a column of its
  coordinate's values under its own name (a dimension with no coordinate,
  its index), each variable a column named with its units
  (`dos_total_per_ev [1/eV]`, `current_a [A]`), a value not stated an empty
  cell;
- **an axis's labels in the table of that one axis** (`frame_token`, a
  frame's rows, an atom's `element`) — the atom axis's own (`atom.csv`; the
  transport file's `structure/atom.csv`) carrying both index columns;
- **a `README.txt`** in the variables' own words — the file's attributes,
  then table by table each column's long name, units, kind, definition and
  source, the atom axis's `atoms_listed_by` and `atom_index_base`, and that
  the fill is an empty cell.

## 5a. An export — one door per kind, one route, one command

*(The user's rule, 2026-11-16: one export route for every kind, built once
at the framework's level — no second copy of its code or its design.)*

**An export** is a calculation's results as they stand, as NetCDF — its data
files — or as CSV — their tables (§ 5) — composed on request in one shape
(`ncdata.Exported`, `ncdata.exported`, named by `ncdata.export_name`) and
written outside the calculation, never into it. **A kind that exports names
its module in the kind table** (`export`, `kind_table.export_of`), and the
module provides two doors:

- `export(calc, fmt, *, folder=None, spell=str, **asks)`, the composition —
  `folder` the folder it was asked at (a file named, the folder it lies
  in), which a vibration's export reads as the run it lies in
  ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2)
  and the other kinds' do not need; `spell` how each ask is named in what
  it says (its refusals and its notes), as the door's caller wrote it;
  each declared ask a keyword by its name;
- `name_of(calc, fmt, *, folder=None, **asks)`, its name at that folder,
  known before anything is composed.

`kind_table.export_of` refuses, naming the kind, an export that takes no
`folder` or no `spell` (`kind_table.EXPORT_KEYWORDS`), a `name_of` that
takes no `folder`, or either not taking every ask its kind declares.

**One composition, every way to an export**
([`execution/architecture.md`](?doc=execution/architecture.md) A12):
`calculation_export.asked_export(calc, *, fmt, given, asked_at, spell)` —
the kind's export (`export_of`), the form, the asks read (below; the
calculation named by its folder's name), the export's name at the folder
`asked_at` names, and its call (`composed()`). The command and a script
take it through the one door that writes (*Written into a folder*, below);
the page's route takes it alone and composes nothing of its own, its own
keys `path` and `format` (`kind_table.EXPORT_ROUTE_KEYS`) and every other
key an ask's name.

**What a kind's export asks beyond the form is declared data, in the kind
table** — a row each, `[<kind>.export_asks.<name>]` with its `type`
(`number`, `flag`) and its `words` (`kind_table.ExportAsk`): the transport
calculation's `dos_per_orbital`, the vibration's `excitation_nm`,
`broaden_ev` and `relative_threshold`. The table refuses, as it loads, a row
named as a surface's own or the export door's own — `path`, `format`, `to`,
`bundle`, `calculation`, `fmt`, `folder`, `spell`
(`kind_table.EXPORT_ASK_RESERVED`). **The command line, the page's route
and a script read those rows**: `jobset export` offers an option for each,
its name the row's with dashes (`--excitation-nm`), its help the row's words;
the one route, `GET /api/export?path=&format=&<asks>`, and a script take
each row's name. Every door reads a value through one door
(`kind_table.export_asks_of`):

- **a name no row has is refused first**, whatever its value, in the one
  wording of an unknown name — each name as it was given, the close one
  named: *unknown key 'excitaton_nm' (did you mean 'excitation_nm'?) --
  known keys: excitation_nm, broaden_ev, relative_threshold,
  dos_per_orbital* (on the route a 400);
- then, together, the asks the calculation's kind does not take, naming
  the kinds that take them; and a kind with no export;
- **a number** given as text — what the route's request and the command
  line carry — is read as a finite number; given as a value, a script's
  keyword, it is handed on as it is to the kind's own reader, which reads it
  by the one reading of a number (`units.finite_number`: numpy's
  numbers among them, a truth value refused by name, never read as 1) —
  its meaning the kind's to judge (a laser's wavelength positive,
  `spectra.raman.read_ask`; a share between 0 and 1,
  `spectra.activity.read_share`); **a flag** is set by `1`, not by `0`; an
  ask with no value is left out.

**Every other refusal, and every note, names an ask as its caller wrote
it**: `--excitation-nm`, `--relative-threshold` on the command line;
`excitation_nm`, `relative_threshold` in a script; on the route, as the page names it — by its
box's or its button's words (below), as the spectrum's load route names
its own asks ([`web/spectra.md`](?doc=web/spectra.md) § 2.1). A refusal
of what a vibration's run holds, once a path was read as that run, says
first which run it read, as the export's notes do (below; the user,
2026-12-02). **What an export holds
without is said**, a tuple of sentences, `()` when there is nothing to say
(`ncdata.Exported.said`) — and, first, which run it read where the path
named reads as a run it does not name (a vibration's, *read
CO2/01_freq/run-0, the stage's newest run*; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md)
§ 2): the route's one attachment
(`_shared.sent_export`) says them as every answer's notes are said
(`persist.said`), carried in its `X-Molbuilder-Said`, a JSON list of
sentences ([`web/web-api.md`](?doc=web/web-api.md) § 1).

**Written into a folder — one door for the command and a script**
*(the user, 2026-11-30: "Add the script export")*. The `jobset export --to
<folder>` command — its `--bundle` the calculation's folder, as every
`jobset` verb takes it
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5b) —
and a person's script write an export by one door,
`calculation_export.export_into(calc, to, *, fmt, given, asked_at,
spell)`. A script asks it as

```python
postprocess.export(calculation, to, *, fmt="netcdf", **asks)
```

(§ 6):

- `calculation` — the calculation's folder, or any file or folder inside
  it (a run's result file, say), read as the calculation it lies in
  (`calculation.at`) and handed on as `asked_at` (a file, the folder it lies
  in) — what a vibration's export reads. A vibration's export is one run's result, **the run the
  path names** *(the user, 2026-12-01)* — which run, a run that holds no
  result, a displacement sweep, and an example on the carried CO₂:
  [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2; a
  transport calculation's or an optimization's export is the whole
  calculation wherever it is asked. A path that is not there is refused
  (`FileNotFoundError`);
- `to` — a folder outside the calculation; one that is the calculation's
  or lies inside it is refused;
- `fmt` — `netcdf`, the data files, or `csv`, their tables;
- `asks` — each by its row's name in the kind table above (`excitation_nm`,
  `broaden_ev`, `relative_threshold` for a vibration, `dos_per_orbital` for a
  transport calculation), an ask left out or `None` left to the export's
  own default; an ask no row names, or one the calculation's kind does not
  take, is refused by name, as above.

The door asks the one composition (above) at the path named, each ask
spelled as its caller wrote it. The export's name is known before anything
is composed, and a file or folder already under it is refused, nothing
written; then the kind's `export` composes it and each file is written
(`persist.write_bytes`) — a write that stops partway refused, naming what
is there. It answers what it wrote, a
`WrittenExport`:

- `path` — the one data file, or the folder its files lie in;
- `files` — each file written; `size` — their bytes;
- `said` — what the export holds without, a tuple of sentences, one for
  each thing left out — which run it read first, where a vibration's path
  named no run — `()` when nothing is; the command prints
  `wrote <path> (<size>)`, then one `note:` line for each.

Nothing is written into the calculation, and its ledger has no line of
it. A worked example on the carried SIESTA CO₂ is
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
§ 9. What each kind's export holds and names its files: a vibration's,
[`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2; a
transport calculation's, [`engines/transport-results.md`](?doc=engines/transport-results.md)
§ 7; an optimization's,
[`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md) § 6.

**The page's one Export bar** *(the user, 2026-11-16: "Every kind")* is
drawn from the same rows. **A calculation's offer** — `GET
/api/export/offer?path=` — is what its kind's export takes: the forms, each
with the words its button says (`ncdata.EXPORT_FORMATS`); its asks' rows —
**a flag** with the one form it goes with (`form`; asked with another,
refused by `export_asks_of`, on the command line alike) and its button's
words (`button`), **a number** the value the page shows and its box's label
(`box`, `…` where the box sits among the words — the page draws the label
from it, and the route's sentences name the ask by it: *the Laser wavelength
(nm) box*); and the document
that says how to read the export in Python (`export_doc`, which a kind that
exports names). A path in no calculation, or in one whose kind exports
nothing, has none — an answer, not a refusal. What the bar draws from it is
its builder's ([`web/projects.md`](?doc=web/projects.md) § 5); where it is
drawn, the Results tab's top line ([`web/results.md`](?doc=web/results.md)
§ 1.1).

## 5b. A chart's drawn data — one table, one route, one writer

*(The user, 2026-11-17: "Own menu, always seen"; "Server, one composition"; "Go ahead"; "need clear api separation instead of code directly inserted everywhere".)* What a chart on the Results page draws,
as it draws it ([`web/results.md`](?doc=web/results.md) § 1.2): composed on
request from what the page sends and written outside the calculation, never
into it, in the one export shape (§ 5a, `ncdata.exported`).

**The chart table** (`data/chart_table.toml`, read by `chartdata`) is the
one declaration of what a chart's curves are. `[charts.<chart>]` — a chart
that exports: its `words`, what it shows, and the `tags` of the curves and
the `marks` of the threshold lines it may draw. `[xs.<x>]` — what curves
run along, the variable `<x>`. `[tags.<tag>]` — a kind of curve, its `y` and
the `[xs]` row it runs along (`x`); or of threshold line, its `mark`. **A
variable is its owner's where a file declares it** — one concept, one name,
one statement (§ 2a rule 1): `{of = "<module:NAME>", name}` a data file's
table of variables, a tuple or a mapping by name (the transport file's
`VARIABLES`, the steps file's `STEP_VARS` and `RUN_VARS`, the vibration
file's `MODE_VARS` and `GRID_VARS`), its kind, units, words and source as they are
there; `{of =
"scf", name}` the calculation's engine's SCF column (the engine table's
`scf_columns`, § 9.0.6); `{of = "axis"}` an axis's own row of
`ncdata.AXES`; and only what no file declares is stated in the table, whole
— the two spins' transmission summed, a residual's absolute value as a log
axis draws it, a residual's tolerance line, a chosen selection's PDOS, the
viewer's step number, what only a chart computes of a vibration and a
benchmark; an own variable in units `""` is a category's labels, written as
text (the thermochemistry's parts, a sweep's settings). A page draws a curve with its tag (`tag`), a
threshold with its tag (`thresholdMark`), and names a chart by its row:
none of them states a name, a unit or a word of the file. The table is
checked whole as it loads (`chartdata.table`): every key known
(`persist.unknown_keys`), every chart's tags and marks rows of their kind,
no two curves of one chart one variable, and every variable one the one
writer takes (`ncdata.check_said`) — an owner's resolved by the kind
table's one door to a part a record names (`kind_table.part`).

**The route**, `POST /api/export/chart?format=netcdf|csv`, takes the JSON
record `{path, chart, chosen, curves: [{tag, name, hidden, x, y}], marks:
[{tag, value}]}`; **the writer**, `chartdata.export`, lays it out (§ 9.7)
through `write_group`; **the reader**, `chartdata.read_data_file` —
`postprocess.read_chart_data` (§ 6) — reads it back, another schema refused
by name. Refused, naming what: a chart not in the table; a tag or a mark
the chart does not draw; a curve whose x and y differ in length, or hold
what is not a finite number — by the one reading of a number
(`units.finite_number`): a NaN, an infinity or a truth value is none,
a gap `null` the fill; two marks of one tag; a chart that drew nothing; a
tag's curves padded past `chartdata.MAX_CELLS` cells — more than any chart
draws, so no request holds the server's memory; a path in no calculation.

## 6. One import — `molbuilder.postprocess`

A person's script reads every data file with the functions molbuilder's own
doors ask, through the one import `molbuilder.postprocess`
([`model/parse.md`](?doc=model/parse.md) § 3, *One layer*). The transport,
vibration, optical-call and steps files' readers hand back the file's atom
index map with their data; the readers of an exported Raman view and of a
chart's drawn data hand back their data alone. Every call is
listed, kind by kind, in [`engines/reading-results.md`](?doc=engines/reading-results.md);
a notebook's kernel imports the molbuilder its server runs
([`web/jupyter.md`](?doc=web/jupyter.md) § 7).

## 7. The transport calculation — what the framework serves, file by file

A finished transport calculation of the 22-atom hydrogen junction this
contract's tests build — its atoms sorted into TranSIESTA's blocks, engine
atom 0 user atom 13 — holds these files. Each is one of the framework's
cases, and the chain between them is the framework's point: a person asks
about **their** atoms, in the user order, and every file answers about the
same atoms.

| file | where | holds | written / read | the framework at work |
|---|---|---|---|---|
| `T.TBT.nc` | each transmission point's folder | TBtrans's own data: everything per k-point, energy and orbital — gigabytes on a large junction | written by TBtrans; read **on a person's word only**, through the door with `sile=True`, **one k-point an access** ([`model/parse.md`](?doc=model/parse.md) § 5e), its version checked each step | the one door (§ 4); its atoms are its run's engine order, answered by the run's deck ([`model/atom-index.md`](?doc=model/atom-index.md) § 5.2, F3) |
| `T.TBT.digest.nc` | beside it | the DOS per orbital, k-averaged once, and the facts the report needs (energies, the device's atoms, each column's atom) | written by that reading through `write_group`, **listed by engine index** with each atom's user index (the point's run's map, handed to the parser by the caller that knows the run); read by the report's DOS by region and a selection's PDOS, its map **checked against the composed junction's record** (F7) | the one writer, the atom axis as its map, `device_orbital_atom` / `device_atom` marked `atom_index` (§ 2, § 3) |
| `T.transport.nc` | the calculation's folder | every result in groups — `/structure` the junction whole (the structure layout every file shares, § 3a, with each atom's region), `/stages/<stage>` each once-run stage, `/points/<point>` each point's transmission and its `device` run, `/summary` what is compared across the points (the I–V, G and T(E) over the voltages) — each run's state and SCF history, the calculation's own records — one shape for one structure at one voltage too | written by `summarize task` from the record's one composition (`record.collect_record`), the atom axis **listed by user index** with each atom's engine index from the junction's order record; read by `read_data_file`, `postprocess.read_transport_data`, and the export | the variable record (§ 2), the one writer (§ 3), the one door (§ 4) |
| `T.transport-csv/` | where an export is asked to write it | the same as long tables, a group's under its path — `structure/atom.csv` with both index columns — and `README.txt` | `ncdata.as_tables` of the data file's bytes, composed by the export on request ([`engines/transport-results.md`](?doc=engines/transport-results.md) § 7) | the tables (§ 5) |
| `T.transport-netcdf/` | where an export is asked to write it, with the DOS per orbital | the data file and, at the paths its points name, each kept digest as it is | copied by the export; read by `postprocess.pdos` from the folder ([`engines/transport-results.md`](?doc=engines/transport-results.md) § 7, *NetCDF with the DOS per orbital*; § 6, *A PDOS of the atoms you choose, from the files*) | the one door's version rule, the reading a data file names (§ 4) |

**The chain, for one selection.** A person selects the bridge's first atom,
**user index 0**, on the report's Device view (it numbers it *#1*). The data
file states it: `/structure`'s `engine_atom_index[0]` is **9** — the device run's order.
The digest is listed by engine index, so its columns on atom 9 are that
atom's orbitals; their DOS summed is the atom's PDOS, the same the report
draws (`record.selection_pdos`, in through `Structure.map_from_user_index`,
back through `map_to_user_index`). A notebook asks sisl the same question of
`T.TBT.nc` with the same **9**, from the data file's own column — and gets
the same curve to the digest's single precision. No step translates by hand:
each crossing is the map's ([`model/atom-index.md`](?doc=model/atom-index.md) § 5), and each file
states the map it is listed by.

**What the framework prevents, in this case**: a page that reads a
gigabyte `.TBT.nc` while another request reads its digest — one access at a
time, no handle held between k-points; a notebook holding the data file
open while molbuilder reads it — the document's `xr.load_dataset`; a
selection of atom 0 answered with engine atom 0, a lead atom — the map in
every file; an export that is half one version and half another — composed
whole, written atomically.

## 8. Adding a data file

A new kind of result is a data file when a reader outside molbuilder needs
its values on a grid. It is added as the files above were: a `Var` table in
its own module, every variable with its units and words, every axis a row of
§ 2a — an axis already named there used by its name, a new one added there
first — every unit a row of § 2c; its root's statement and each group's
title (§ 2b); one writer through
`write_group`, its atom axis — if it holds atoms — given as the map from the
door that knows the atoms' columns ([`model/atom-index.md`](?doc=model/atom-index.md) § 5.2, F2); a
`schema` string, versioned when a variable keeps its name and changes its
meaning; its reader through
`reading`, refusing another schema by name; its row in the run files'
catalogue (`runfiles.WRITTEN`: its role, its writer, its door, `listed_by`)
-- a file written only by an export, outside every calculation
(`<label>.raman.nc`), has none, since no run's folder holds it; **its entry
in § 9, every group, variable and attribute with what it is, in the same
change**; and its chapter, which explains its science and links to that
entry. A name follows § 2a rule 2 and § 2c's spellings from its first
release.

## 9. The catalogue — every name a data file holds, where it is and what it is

**One place to look a name up.** Every file molbuilder writes (§ 1) is listed
here group by group, and every variable and attribute it holds is said once —
where it is and what it is. Each variable's words here are the file's own
(`long_name`, `definition`, written from its writer's `ncdata.Var` table),
said plainer where they can be, never differently: a name changes here and in
its writer's table in one change; its former name is read as its own (§ 2a
rule 5). The
engine chapters keep the science and link here.

### 9.0 How to read it, and what every file shares

**A file** (9.1–9.7) opens with what it is, who writes it, its `schema` and the
chapter that explains its science. **Its groups** follow by path — `/` the
root, `/structure` a group below it, `<point>` a name that varies. **A group's
variables** are a table:

| column | says |
|---|---|
| `name` | the variable as the file names it |
| `over` | the axes it runs over (§ 2a), in order; — for a single value |
| `kind` | its `kind` attribute (9.0.2) |
| `units` | its `units` attribute, spelled as § 2c spells it; — for a text, which has none |
| `what it is` | what the value is and how it was obtained. **Record** — a JSON text the file's reader hands over decoded (`content` `json`). **Flag** — `1` yes, `0` no, `−1` not stated (test `== 1`, § 3a). **Atom indices** — its values count atoms by the file's atom index map (9.0.3). *From …* — the file a raw value was read from (its `source`). **Label** — a value written beside an axis, one for each of its points (an atom's element beside `atom`), which xarray opens as a coordinate of that axis (9.0.2's `coordinates`) |

**The file's name and the JSON key.** A variable's name in the file
sometimes differs from its key in the JSON it is written from — the file
spells the unit into the name (§ 2c), or spells a word in full. The row then
gives the JSON key too: *its JSON key* `scf_energy_eh`. The readers of
`molbuilder.postprocess` hand values back under the JSON keys —
`read_spectra_data` the result's, `read_optical_data` the optical calls',
`read_raman_data` the Raman view's — and xarray and netCDF4 show the file's
names. **Record** is kept for one thing: a JSON text a file holds, which its
reader hands back decoded.

**A group's attributes** follow: `attribute` | `what it says`, **record**
marking a JSON text its reader hands over decoded and *JSON text* one it
hands over as text. What every file, group or variable carries is said once
in 9.0 and only named where it appears.

**Reading a name.** A group is read by its path; the variables are the
file's names. The data file of the carried methanol, a copy in a scratch
folder:

```python
>>> import shutil, tempfile
>>> from pathlib import Path
>>> import xarray as xr
>>> from molbuilder import data_dir
>>> runs = shutil.copytree(data_dir() / "examples" / "vibration-frames-run", Path(tempfile.mkdtemp()) / "runs")
>>> methanol = runs / "methanol" / "01_freq" / "run-0"
>>> modes = xr.load_dataset(methanol / "methanol.spectra.nc", group="modes")
>>> round(modes["frequency_cm1"].sel(mode=12).item(), 2), modes["frequency_cm1"].attrs["units"], modes["frequency_cm1"].attrs["long_name"]
(3823.96, 'cm-1', 'the frequency')
>>> dict(modes.sizes)
{'mode': 12, 'free_atom': 6, 'xyz': 3, 'field_xyz': 3, 'removed': 6, 'force_free_atom': 6, 'force_xyz': 3}
>>> dict(xr.load_dataset(methanol / "methanol.spectra.nc", group="modes/thermal").sizes)
{'mode': 12, 'temperature_k': 36}
>>> dict(xr.load_dataset(methanol / "methanol.spectra.nc", group="equilibrium").sizes)
{'mo': 48, 'xyz': 3, 'field_xyz': 3}
```

The methanol has 6 atoms, 12 modes, 48 molecular orbitals and its modes
stated at 36 temperatures; the carried CO₂'s `CO2.optical.nc` holds 9
optical calls over 7,408 photon energies (9.3).

**Axes and labels.** Every group holds the coordinate of each axis it runs
over, and the labels beside it, so a group read alone is whole (§ 2a rule 3).
A group lists them on one line — *Axes* and *Labels* — and describes them in
the group that is their home; the coordinates more than one file shares are
9.0.4.

#### 9.0.1 The file's own statement — every file's root (§ 2b, § 3a)

| attribute | on | what it says |
|---|---|---|
| `title` | the root, and every group | one sentence: what the file — the calculation and the result — or the group holds |
| `schema` | the root | which file this is, at which version: `molbuilder/<file>@<n>`; a reader refuses another schema by name and reads every version of its own from its version floor, the version a note (§ 9.0.8) |
| `molbuilder_version` | the root | the molbuilder that wrote the file — for a file a job writes (the vibration result, the optical calls), the one that ran the job; the release the version floor and a row whose meaning changed are dated by (§ 9.0.8) |
| `source` | the root | how its data were made, one sentence: *computed by* the engine, in the engine table's words (*SIESTA*, *PySCF*), and its version *in* where it ran; *derived from* the files it was read from; or both, for a view derived from files an engine computed. *Its version not stated by its output* where the engine's output states none |
| `engine_version` | the root, where an engine computed the data; each run's group in the transport file | the engine's version, as its output's build header states it (`5.4.2` for SIESTA, `2.14.0` for PySCF); empty where its output states none. A file that states only what it was derived from (9.5, 9.6, 9.7) has none |
| `Conventions` | the root | `CF-1.8` |
| `unit_meanings` | the root | *JSON text*: each unit spelling the file's variables use, and what it means in words (§ 2c) |
| `label` | the root, every file but the digest | the calculation's label, the `<label>` of its files' names |

#### 9.0.2 What every variable carries (§ 2, § 3a)

| attribute | on | what it says |
|---|---|---|
| `kind` | every variable | how the value was obtained: `given` — an input, as stated (a setting, a structure's value, a value cited from another record); `raw` — as the engine printed or wrote it; `derived` — molbuilder's computation, its formula in `definition`; `state` — what happened: a run's state, why a value is missing; `coordinate` — an axis's own values; a label beside an axis is of the kind its value is (§ 2) |
| `units` | every number | one spelling of § 2c — `1` for a count, an index, a fraction or a flag; a text has none |
| `long_name` | every variable | what it is, in a few words |
| `definition` | every variable | how it is obtained — the formula for a derived one — and what its fill value means there; a value cited from another record keeps that record's meaning (§ 2) |
| `source` | every raw variable, and any other read from a file | the file it was read from — `<label>` standing for the calculation's label, `<lead>`, `<L>-<R>` for a lead's name and the lead pair |
| `flag_values` · `flag_meanings` | every flag | `0 1` and `no yes`: an `int8`, `1` yes, `0` no; its fill, `−1`, is *not stated* |
| `_FillValue` | every number, and an integer that can be not stated | the value a cell holds where nothing is stated: NaN for a number; `−1` for a flag, and for a count or an index that can be not stated. A text has none: not stated is the empty text |
| `atom_index` | a variable whose values are atom indices | `1`: its values count atoms by the file's atom index map (9.0.3), from 0 |
| `content` | a text variable whose every value is a record | `json`: each value a JSON list or object, read back decoded; the empty text where none is stated |
| `coordinates` | a variable over an axis that has labels | the names of those labels — CF auxiliary coordinates — so xarray and netCDF4 open them beside it |

#### 9.0.3 The atom index map — which atoms a group's rows are (§ 3; [`model/atom-index.md`](?doc=model/atom-index.md) § 5)

Every group with an `atom` axis states it — the attributes on the group, the
two indices as labels beside `atom`:

| attribute | what it says |
|---|---|
| `atoms_listed_by` | which index the `atom` axis lists its atoms by: `user_index` — row *i* is the atom of index *i* in the structure the user built or cited; `engine_index` — row *i* is atom *i* of the deck the engine ran; `not_stated` — the order is not known, read as by user index |
| `atom_index_base` | `0`: every atom index in the file counts from 0 |
| `atom_index_why` | where one of the two variables below is not written, why that index is not known — *a structure of its own (the electrode cell)*, *no run of ours holds this file*; absent where both are written |

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `user_atom_index` | atom | given | 1 | **label**: the atom's user index — its index in the structure the user built or cited, from 0; the structure viewer shows it as index + 1 |
| `engine_atom_index` | atom | given | 1 | **label**: the atom's engine index — its index in the order the engine ran, its deck's, from 0 |

Where the engine ran the user order the two are equal, and both are written.
A variable marked **atom indices** counts by this map.

#### 9.0.4 The coordinates more than one file shares (§ 2a, § 3a)

Every dimension is a row of § 2a's axes, with a coordinate of its own name;
the coordinates of `atom`, `xyz`, `force_xyz`, `field_xyz`, `cell_vector`,
`reciprocal_vector`, `frame`, `energy_ev`, `spin`, `lead`, `eigenchannel`,
`mode` and `scf_cycle` are made from their row
(`ncdata.coordinate`), the same words in every file, and § 2a says what each
is. A file adds, in the coordinate's `definition`, where its points come
from — said in its home group. An axis one file alone runs over is described
there.

#### 9.0.5 A structure, one layout — `/structure` (§ 3a)

The geometry a file is about, in the vibration result (9.2), the optical calls
(9.3) and the transport file (9.1). A calculation's runs and their steps
state their geometry as a trajectory instead (9.5), the digest as its data
file states it (9.6).

*Axes* `atom`, `xyz`, `cell_vector` (9.0.4) · *Labels* `element`,
`user_atom_index`, `engine_atom_index` (9.0.3)

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `element` | atom | given | — | **label**: the atom's chemical symbol, in the file's atom order |
| `position_ang` | atom, xyz — in the transport file frame, atom, xyz | given | angstrom | each atom's position, in the file's atom order: the structure's coordinates — in the transport file every frame's |
| `mass_amu` | atom | given | amu | the atom's mass, the one the calculation used, as its result or its structure states it; NaN where neither does, or where the calculation uses none — a transport calculation's, a frame set's masses being its structure's, in `structure_json` |
| `held` | atom | given | 1 | **flag** (`1` or `0`): 1 for an atom held — a vibration's file, both held labels, `frozen_atoms` and `frozen_for_spectrum`; any other file, its structure's `frozen_atoms` ([`model/structure-annotations.md`](?doc=model/structure-annotations.md) § 2) — 0 for a free one |
| `cell_ang` | cell_vector, xyz | given | angstrom | the cell: its three lattice vectors as rows; NaN where the structure has none |
| `axis_kind` | cell_vector | given | — | each lattice vector's periodicity — `periodic`, `isolated` or `transport` — as the structure states it ([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md)) |

| attribute | what it says |
|---|---|
| `title` | which geometry this is (the file's section names it) |
| `atoms_listed_by` · `atom_index_base` · `atom_index_why` | 9.0.3 |
| `structure_json` | **record**: the structure whole, `Structure.to_dict(view=False)` — its elements, positions, cell, its labels (the held atoms among them as the two held labels, `frozen_atoms` and `frozen_for_spectrum`), its identity columns (each atom's name, residue and chain, as a PDB file states them) and `info` — read back by `Structure.from_dict`; a label is read from here, never encoded a second time |


#### 9.0.6 An SCF history, one layout — `scf_cycles` and its engine's columns (§ 3a)

A run's SCF rows wherever a file holds them — a transport stage's and device
point's (9.1), each step's of a calculation's runs (9.5) — over the points
the history is of and, for a row's value, `scf_cycle` (9.0.4); the count
alone where a file keeps no rows (the optical calls', 9.3), one declaration
(`ncdata.scf_cycles_var`). **The columns are the engine's own, declared
once** (the engine table's `scf_columns`), the same name for one concept on
both engines, each stating the key of the reader's row it is written from.
Every column is *from the run's own output*.

| name | engine | over | kind | units | what it is |
|---|---|---|---|---|---|
| `scf_cycles` | both | — | state | 1 | how many SCF rows it holds: each row its output printed that its reader read — a row whose values do not read as numbers (SIESTA prints a value it cannot fit as stars) is not among them; where the rows are held, the rows past it the fill; `−1` where none ran (`0` is a count) |
| `scf_iscf` | both | scf_cycle | raw | 1 | the engine's own cycle number: SIESTA's iscf, from 1 in each phase — a row it printed and its reader could not read leaves its number out; PySCF's, from 1; `−1` fill · *the row's key* `cycle` |
| `scf_energy_ev` | both | scf_cycle | raw | eV | the cycle's energy: SIESTA's E_KS, PySCF's SCF total energy · *the row's key* `energy` |
| `scf_delta_e_ev` | both | scf_cycle | derived | eV | the energy less the row before's — SIESTA's in the same phase, `0` at a phase's first row its reader read; PySCF's at cycle 1 less the initial guess's (its `last_hf_e`), `0` where PySCF stated no energy before it · *the row's key* `delta_E` |
| `scf_ddmax` | SIESTA | scf_cycle | raw | 1 | dDmax — the density matrix's largest change · *the row's key* `dDmax` |
| `scf_dhmax_ev` | SIESTA | scf_cycle | raw | eV | dHmax — the Hamiltonian's largest change · *the row's key* `dHmax` |
| `scf_fermi_level_ev` | SIESTA | scf_cycle | raw | eV | Ef — the one Fermi level every spin channel shares; NaN under a fixed spin (`Spin.Fix`), which prints each channel's own · *the row's key* `ef` |
| `scf_fermi_level_up_ev` · `scf_fermi_level_down_ev` | SIESTA | scf_cycle | raw | eV | Ef_up, Ef_dn — each channel's own Fermi level under a fixed spin; NaN otherwise · *the row's keys* `ef_up`, `ef_dn` |
| `scf_dq_e` | SIESTA | scf_cycle | raw | e | on a TranSIESTA NEGF row — a cycle of its non-equilibrium Green's function loop — its `ts-q:` line's `dQ` — the charge the open boundaries did not conserve, not a change between cycles; NaN on a periodic row · *the row's key* `dq` |
| `scf_vha_ev` | SIESTA | scf_cycle | raw | eV | on a NEGF row, the boundary Hartree potential `ts-Vha`; NaN on a periodic row · *the row's key* `vha_ev` |
| `scf_phase` | SIESTA | scf_cycle | state | — | the row's phase: `periodic` — every row of a run that is not a TranSIESTA device's, and a device's start — or `negf` · *the row's key* `phase` |
| `scf_gnorm_ev` | PySCF | scf_cycle | raw | eV | \|g\|, the orbital gradient's norm, as the run's log states it · *the row's key* `gnorm` |
| `scf_ddm` | PySCF | scf_cycle | raw | 1 | \|ddm\|, the density matrix's change, as the run's log states it — reported, not converged on · *the row's key* `ddm` |

#### 9.0.7 A vibration's files together — who writes, cites and reads each (9.2–9.5)

In the run's folder lie two — the result and its data file (every other file
of a run: [`engines/vibration.md`](?doc=engines/vibration.md) § 6.9) — and a third
on a SIESTA run with optical calls (Raman asked, its range keeping a mode):
the optical calls' file. Two more are written only by an export, never into
the calculation. Each cites the files it rests on by their sha256:

```mermaid
flowchart LR
  subgraph RUN["in the run's folder, such as 01_freq/run-0"]
    J[".spectra.json: the result"]
    N[".spectra.nc: its data file, 9.2"]
    O[".optical.nc: the optical calls, 9.3, SIESTA only"]
  end
  subgraph EXP["only in an export, never in the calculation"]
    R[".raman.nc: the Raman view at a laser, 9.4"]
    S[".steps.nc: the runs' steps, 9.5"]
  end
  PW["PySCF: the job's own script, at every write of the result"] --> J
  PW --> N
  SW["SIESTA: the force constants' record step, then the run's finish"] --> J
  SW --> N
  SW --> O
  SO["SIESTA: each optical call's record step"] --> O
  X["the export: the Results tab, jobset export, postprocess.export"] --> R
  CALLS["each call's own output, in its folder"] -->|"read by the export"| X
  X --> S
  N -.->|"json_sha256"| J
  J -.->|"optical, data_sha256"| O
  R -.->|"derived_from"| J
  R -.->|"derived_from"| O
  J --> LR["the page's load route, POST /api/spectra/load"]
  O --> LR
  J --> V["vibration, infrared_view, raman_view"]
  N --> V
  O --> V
  N --> RS["read_spectra_data"]
  O --> RO["read_optical_data"]
  R --> RR["read_raman_data"]
  S --> RT["read_steps_data"]
  style RUN fill:#eef4fb,stroke:#7a94b8
  style EXP fill:#f6f1e7,stroke:#b8a27a
```

- **The writers.** PySCF's job script writes the result and its data file
  at every write of the result. A SIESTA run writes them from molbuilder's
  own steps around its SIESTA calls: the force constants' record step
  writes the result and its data file, the modes in them, and — where it
  planned optical calls — the optical calls' file, no call computed yet; each
  optical call's record step rewrites the optical calls' file alone; the
  run's finish step writes them all final. Which step writes what, and when, is
  [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3. The
  export writes `.raman.nc` and `.steps.nc` into a folder outside the
  calculation (§ 5a), the steps read from each call's own output.
- **The citations.** `.spectra.nc` states the sha256 of the JSON written
  with it (`json_sha256`); the result's `optical` key names the optical
  calls' file and its sha256; a Raman view names each file it was derived
  from with its sha256 (`derived_from`).
- **The readers.** The page's load route
  ([`web/spectra.md`](?doc=web/spectra.md) § 6) reads the JSON, and the
  optical calls' file for a Raman view at a laser; a script's `vibration`, `infrared_view`
  and `raman_view` read the JSON or its data file, `raman_view` the optical
  calls' file with it; `read_spectra_data`, `read_optical_data`,
  `read_raman_data` and `read_steps_data` hand each file back as data
  (§ 6; [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)).

On the carried SIESTA CO₂ — the scratch copy of 9.0 — each tie checked
against the file's own bytes:

```python
>>> import hashlib
>>> import netCDF4
>>> from molbuilder.postprocess import read_spectra_data, export, read_raman_data
>>> co2 = runs / "CO2" / "01_freq" / "run-0"
>>> def sha256(path): return hashlib.sha256(path.read_bytes()).hexdigest()
>>> nc = netCDF4.Dataset(co2 / "CO2.spectra.nc")
>>> nc.schema, int(nc.spectra_schema_version)    # this file's version, and the JSON result's schema it carries
('molbuilder/spectra-data@15', 19)
>>> nc.json_sha256 == sha256(co2 / "CO2.spectra.json")
True
>>> nc.close()                                    # closed before the file is read again (§ 4)
>>> data = read_spectra_data(co2 / "CO2.spectra.nc")
>>> data["optical"]["data_file"], data["optical"]["data_sha256"] == sha256(co2 / "CO2.optical.nc")
('CO2.optical.nc', True)
>>> netCDF4.Dataset(co2 / "CO2.optical.nc").schema
'molbuilder/optical-data@6'
>>> calculation = co2.parent.parent                   # the calculation's folder, CO2/
>>> w = export(calculation, Path(tempfile.mkdtemp()), excitation_nm=633)
>>> view = read_raman_data(w.path / "CO2.raman.nc")
>>> [(d["name"], d["sha256"] == sha256(co2 / d["name"])) for d in view["derived_from"]]
[('CO2.spectra.json', True), ('CO2.optical.nc', True)]
```

#### 9.0.8 Which versions are read — every file (9.1–9.5, 9.7)

Each file is read in every version from its version floor, key by key, by
the rule every persisted file follows: a variable absent said missing, one
whose meaning changed taken by its row in
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b's table — those rows' one home — and the version one note;
a file written before its version floor is refused, naming the molbuilder or
the version that wrote it, the version floor and the way on. Why each version
floor sits where it does — the renaming by the one rule (§ 2a) on 2.72.3, the
steps file's groups on 2.74.0, the Raman view's verdict on its version 5 — is
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b, *the version floor*. Each file's version floor and way on:

| file | written | its version floor | the way on |
|---|---|---|---|
| `.spectra.nc` | `molbuilder/spectra-data@15` | molbuilder 2.72.3 | run the vibration again |
| `.optical.nc` | `molbuilder/optical-data@6` | molbuilder 2.72.3 | run the vibration again |
| `.transport.nc` | `molbuilder/transport-data@15` | molbuilder 2.72.3 | `jobset summarize task` writes it again |
| `.raman.nc` | `molbuilder/raman-view@6` | version 5 (molbuilder 2.92.0) | export the view again |
| `.steps.nc` · `.optimization.nc` | `molbuilder/run-steps@2` | molbuilder 2.74.0 | its export writes it again |
| `.<chart>.nc` | `molbuilder/chart-data@1` | none: every version read | — |

The steps file's former schema name, `molbuilder/optimization-data`
(`stepsdata.FORMER_SCHEMA_NAMES`), is read as its own; its files, of 2.69.0
to 2.73, lie below that version floor. The JSON result's own schema version
and its version floor, version 9, are [`engines/vibration.md`](?doc=engines/vibration.md)
§ 6.1.

---

### 9.1 `<label>.transport.nc` — a transport calculation's results

Every result of a transport calculation, in groups: the junction, each stage
that runs once, each point and its device run, and a summary across the
points. Written by `jobset summarize task` beside `<label>.transport.json`,
and composed the same way by an export; schema `molbuilder/transport-data@15`
— every version from its version floor, molbuilder 2.72.3, read by key, one before
refused, `summarize task` writing it again (§ 9.0.8). The science — the
ladder, the bias treatment, how each number is computed — is
[`engines/transport-results.md`](?doc=engines/transport-results.md); reading it in a
notebook, [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md).

```text
/                              the calculation's records -- attributes alone
/structure                     the junction: its atoms, cell, basis orbitals, every frame and its weight
/stages/<stage>                seed, electrode_L, electrode_R -- each stage that runs once
/points/<point>                v0, v0.2, v-0.2 ... -- each point the description asks for, done or not
/points/<point>/device         the device run that point's transmission gathered
/summary                       what is compared across the points, over frame x bias_v
a frame set's:
/points/<frame>                f000, f001 ... -- one group per frame, no variable
/points/<frame>/<point>        f000/v0.2 ... -- each point, as above, and its device
```

**One table, cut into groups** — the rule, that a value the summary gathers
and the point's own are one number and that a point not done holds every
variable at its fill, is
[`engines/transport-results.md`](?doc=engines/transport-results.md) § 6
(*The summary and the points are one composition*, *One shape for every
transport calculation*). The summary, where every
point's and every device's values sit together, names a value by its owner
where its group does not — `/summary`'s `point_state` is a point's `state`,
its `device_fermi_level_ev` the device group's `fermi_level_ev`; a stage's
values are its group's, the stage's name the group's; a point not done says
so in `done`, `0`.

**A frame set** — a calculation citing several structures: a mode's own
frames, snapshots of every mode, frames a person built
([`model/structure.md`](?doc=model/structure.md) § 2.2f), whose rows its
*maker* states — molbuilder's motion toolkit
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5) or
a person's own script — adds the level
`/points/<frame>` (title *the points of frame f000*, no variable), `frame`
longer than 1, and *the frames' part*: each frame's `weight` in `/structure`
(its other rows, and the set's, read from `structure_json`, below), the
frames' average in `/summary`, and what is said of them on `/` — every one
of its variables written for one structure too, at its fill.

#### `/` — the calculation's records

No variable.

| attribute | what it says |
|---|---|
| `title` · `schema` · `molbuilder_version` · `source` · `Conventions` · `unit_meanings` · `label` | 9.0.1 — `source` *computed by SIESTA <version> in the calculation's runs — its TranSIESTA and TBtrans*; each run named in `provenance_chain` and in a point's `folder` |
| `engine_version` | 9.0.1: the SIESTA version every run's output states — the versions joined by *and* where runs state more than one |
| `treatment` | how the voltages were computed ([`engines/transport.md`](?doc=engines/transport.md) § 2a.10): `single-bias`, `self-consistent` — the device converged at every voltage — or `low-bias-approximation` |
| `treatment_note` | what that treatment means, one sentence |
| `low_bias_approximation` | `1` or `0`: whether the I–V was computed from the 0 V transmission alone |
| `iv_computed` | how `iv_current_a` was computed: `tbtrans` — each point's own current — or `low-bias-approximation` — the integral over each frame's 0 V transmission; on `/summary` too |
| `iv_notes` | **record**: the I–V's notes, each with the `frame` and the `bias_v` it is about — a voltage whose window the 0 V transmission does not reach; a frame's 0 V point not run (`bias_v` null); empty under `tbtrans`. On `/summary` too |
| `current_means` | **record**: what the current is, in words, for each spin option the points ran with, keyed as the calculation's JSON result keys it (`non-polarized`, `polarized` — the spin option, not a channel's name — and `joined` for a point whose current is integrated over a shared grid) — the total of both spin channels |
| `energies_relative_to_fermi_level` | `1`: T(E)'s energies are relative to the device's Fermi level by TBtrans's own convention — asserted, not measured |
| `caveat` | the DFT-NEGF caveat: a plain GGA functional places the molecule's levels too close to E_F and overestimates a molecular junction's conductance — read T(E) for where the levels are and how they couple |
| `n_frames` | how many frames the cited structure has: 1 for one structure |
| `fermi_frames` | **record**: the Fermi levels, each in its run's own frame — the device's (`device_ef_ev`), the seed's (`seed_ef_ev`), each lead's (`lead_ef_ev`) — the JSON result's own keys; the `ts-Vha` of the device's periodic start (`vha_ev`, printed in `vha_from`) that relates the device's zero to the seed's; the device's E_F in the seed's frame and its difference from the seed's; and the same in words (`note`) ([`engines/transport-results.md`](?doc=engines/transport-results.md) § 3, *The Fermi levels*) |
| `scf_criteria` | **record**: each stage's SCF tolerances by phase — each criterion (`dDmax`, `dHmax`, `EDM`, `Eharris`, `FreeEng`), its tolerance, its unit and whether it is required |
| `provenance_chain` | **record**: each stage's run (`attempt`) and which file it gathered from which run; for the device, each point's run and where it came from, in the one composer's words (`came_from`, `runrecord.point_source`): *taken over from* the point that computed it (`taken_from`), *started from* a point of its own run (`started_from`), or *continued from* its own last run's point (`continued_from`) — a reused point's run *copied in from* (`copied_from`) |
| `citation` | the structure the junction was composed from, as the description cites it: a saved structure's path, or a run's folder |
| `citation_kind` | which `citation` is: `pair` — a saved structure — or `run` |
| `description` | *JSON text*: the calculation's description, its `task.json`, as read when the file was written |
| `template` | the calculation's `<label>.template.toml`, as text |
| `job_request` | *JSON text*: the calculation's `job-request.json` |
| *the frames' part*, where the cited structure states them — every other row is the maker's, carried in `/structure`'s `structure_json` (below): | |
| `frame_warnings` | **record**: how the frames' weights break their rule ([`model/structure.md`](?doc=model/structure.md) § 2.2f) — their sum off 1, frames that state none; empty where they meet it |
| `average_assumptions` | **record**: what a frames' average assumes, where the frames' weights meet their rule — transport's own, said of frames, as [`engines/transport-results.md`](?doc=engines/transport-results.md) § 5 lists them (their one home); the maker's own are its `assumptions` row, in `structure_json` |

#### `/structure` — the junction

The layout of 9.0.5, `position_ang` over `frame`, `atom`, `xyz` — every
frame's coordinates, the composed junction restored to the user order — and
`cell_ang` the composed junction's, the same for every frame. Listed by user
index; `engine_atom_index` is the device run's order, TranSIESTA's, so a point's
`.TBT.nc` is asked about through sisl with it. The junction adds its regions,
its basis and its frames:

*Axes* `atom`, `xyz`, `cell_vector` (9.0.4), `frame`, `orbital` · *Labels*
`element`, `atom_region`, `user_atom_index`, `engine_atom_index` (atom);
`frame_token`, `weight` (frame)

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `frame` | frame | coordinate | 1 | a frame of the set, by its index from 0; molbuilder's pages and messages number it from 1 ([`model/atom-index.md`](?doc=model/atom-index.md) § 1, *Frames*). 1 long for one structure |
| `frame_token` | frame | given | — | **label**: the frame's folder name — `f000` for frame 0 ([`engines/transport.md`](?doc=engines/transport.md) § 2a.11); empty for one structure, which has no frame folder |
| `weight` | frame | given | 1 | **label**: the frame's share of the frames' average, as the frame set's maker states it ([`model/structure.md`](?doc=model/structure.md) § 2.2f) — the one row transport reads, every frame's required and their sum 1 ([`model/structure.md`](?doc=model/structure.md) § 2.2f); NaN where a frame states none — only in a calculation an older molbuilder composed |
| `atom_region` | atom | given | — | **label**: the region molbuilder owns that the atom lies in — `L-electrode`, `bridge`, `R-electrode` — from the composed junction's labels; empty for an atom in none. A point's `dos_region_per_ev` sums by it |
| `orbital` | orbital | coordinate | 1 | an orbital of the junction's basis — every atom's, in the device run's order — by its index in the geometry, from 0; a digest's `device_orbital` (9.6) names a subset of these. 0 long where `orbitals_why` says why |
| `orbital_atom` | orbital | given | 1 | **atom indices**: the atom the orbital sits on, by user index |
| `orbital_n` · `orbital_l` · `orbital_m` · `orbital_zeta` | orbital | raw | 1 | the orbital's principal quantum number, angular momentum, magnetic number and zeta, as the device run's basis states them (n, l, m, z) — *from the device run's `<label>.ORB_INDX`* |
| `orbital_type` | orbital | derived | — | its type from l and m, in the words a selection's orbital menu uses — `s`, `px`, `py`, `pz`, `d…`; empty for an l the menu does not offer |

**The frame set's other rows are not written again** — `structure_json`
carries them, the composed junction whole, each frame's `weight` being the
one row transport reads, the label above
([`engines/transport-results.md`](?doc=engines/transport-results.md) § 6); a
person reads them with `postprocess.frame_rows(data_file)`
([`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md)
§ 3.2).

| attribute | what it says |
|---|---|
| `title` | *the junction of <label> as the calculation composed it, listed by user index …* |
| `atoms_listed_by` · `atom_index_base` | 9.0.3: `user_index`, `0` |
| `structure_json` | 9.0.5 — the junction whole, every label it carries among it: the regions and the person's own |
| `orbitals_why` | why the orbital table is empty — no junction composed yet, no device run holding its `.ORB_INDX` yet, or what did not read; empty where the table is there |

#### `/stages/<stage>` — each stage that runs once

`/stages` holds a group per stage that runs once — `seed`, `electrode_L`,
`electrode_R` — and only its `title`.

*Axes* `scf_cycle`

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `scf_cycle` | scf_cycle | coordinate | 1 | 9.0.4 — every row of the run's last step, a device's periodic start and its NEGF loop alike |
| `state` | — | state | — | the stage's run state, as molbuilder words a run's state (`finished`, `failed`, `not run`, `pending` …) |
| `detail` | — | state | — | molbuilder's sentence for that state |
| `scf_converged` | — | state | 1 | **flag**: whether the stage's SCF converged |
| `total_energy_ev` | — | raw | eV | the stage's total energy: the Kohn–Sham energy E_KS of its run's last SCF cycle — converged where `scf_converged` says so — *from the stage's SIESTA output* · *its JSON key* `energy_ev` |
| `fermi_level_ev` | — | raw | eV | the stage's Fermi level at its last SCF cycle, in its own run's frame — how the frames relate is `fermi_frames` (`/`) — *from the stage's SIESTA output* · *its JSON key* `fermi_ev` |
| `scf_cycles` | — | | | how many SCF rows the run's last step holds — 9.0.6 |
| SIESTA's SCF columns | scf_cycle | | | the run's last step's SCF rows — 9.0.6 |
| `scf_phases` | — | state | — | **record**: the run's phases (`periodic`; a device's `negf` too) — for each, what it had to reach and how it ended: its cycles and whether it converged |
| `copied_from` | — | state | — | the run this stage's newest run is a copy of, in a calculation that reuses a finished one ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 6); empty otherwise |

| attribute | what it says |
|---|---|
| `title` | *the stage seed: its run's state, energy, Fermi level and SCF history* |
| `engine_version` | 9.0.1 — that run's SIESTA |

#### `/points/<point>` — a point: its transmission, its DOS, its current

A group per point the description asks for, named by its voltage — `v0`,
`v0.2`, the 0 V it runs at where no bias is swept — and in a frame set below its
frame, `f003/v0.2`.

*Axes* `energy_ev`, `spin` (home `/summary`), `region`, `lead`,
`eigenchannel`, `atom` · *Labels* `element`, `atom_region`,
`user_atom_index`, `engine_atom_index` (atom)

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `region` | region | coordinate | — | the regions molbuilder owns, as § 2a's `region` row names them |
| `lead` | lead | coordinate | — | a lead, by its name: `L`, `R` (§ 2a) |
| `eigenchannel` | eigenchannel | coordinate | 1 | 9.0.4 — as many as the point's files hold, those TBtrans was asked for (`TBT.T.Eig`); none where no file is read |
| `frame` | — | given | 1 | the point's frame, from 0 — `/summary`'s `frame` at this point (0 for one structure) |
| `bias_v` | — | given | V | the point's voltage — `/summary`'s `bias_v` at this point |
| `done` | — | state | 1 | **flag** (`1` or `0`): 1 when the point has its transmission; 0 otherwise, its transmission's values the fill — a gap, never filled in. Its device group holds its device run's values wherever that ran |
| `state` | — | state | — | the transmission run's state, in the words of a stage's `state` (`/stages/<stage>`) |
| `folder` | — | state | — | the transmission point's folder, relative to the calculation's: where its raw values were read — a point that shares a finished point's energies holds those in its `shared/` folder; for a point not done, where its run is · *its JSON key* `attempt` |
| `why` | — | state | — | for a point not done, why, in its run's words — pending, or failed and what stopped it |
| `progress` | — | state | — | for a point not done, how far its TBtrans loop got — running, or where it stopped — in its run record's sentence ([`model/parse.md`](?doc=model/parse.md) § 5d.1b) · *its JSON key* `progress.said` |
| `transmission_by_spin` | spin, energy_ev | raw | 1 | T(E), k-averaged, each spin channel's — *from `<label>.TBT.AVTRANS_<L>-<R>` (`TBT_UP` / `TBT_DN` polarized)* |
| `transmission` | energy_ev | derived | 1 | the transmission G is computed from: a non-polarized point's one channel, a polarized point's mean of the two, (T_up + T_down) / 2 |
| `conductance_g0` | — | derived | G0 | G / G0 = T at E − E_F = 0, linearly interpolated, G0 = 2e²/h; under a bias, T(0) of that bias's transmission — neither I/V nor dI/dV |
| `current_by_spin_a` | spin | raw | A | the current TBtrans printed, each channel's own — a non-polarized point's one channel, half the junction's total; the fill for a point whose energies two runs computed — *from the transmission point's TBtrans output* |
| `current_a` | — | derived | A | the junction's total current, as `current_from` says: `tbtrans` — twice the printed figure unpolarized, the channels' sum polarized; `joined` — the JSON result's integral over the point's joined grid |
| `current_from` | — | state | — | which current `current_a` is: `tbtrans` or `joined` ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8) |
| `dos_total_per_ev` | energy_ev | raw | 1/eV | the device's Green-function DOS, k-averaged: a non-polarized point's one spin's, a polarized point's up + down — *from `<label>.TBT.AVDOS`* · *its JSON key* `dos.total` |
| `dos_total_by_spin_per_ev` | spin, energy_ev | raw | 1/eV | the same DOS, each spin channel's own — *from `<label>.TBT.AVDOS` (`TBT_UP` / `TBT_DN` polarized)* |
| `dos_region_per_ev` | region, energy_ev | raw | 1/eV | the device's DOS by region: the point's DOS per orbital summed over the orbitals of the region's atoms its DOS covers (`atom_region`, `dos_atom` 1); spin as `dos_total_per_ev`; the fill where the reading is not kept — *from the point's `<label>.TBT.digest.nc` (9.6)* |
| `lead_spectral_dos_per_ev` | lead, energy_ev | raw | 1/eV | each lead's spectral DOS: the device's DOS of the states coming in from that lead, k-averaged by TBtrans. TBtrans writes it for every lead but the last; the last lead's row is the fill (`TBT.DOS.A.All` not set) — *from `<label>.TBT.AVADOS_<lead>`* |
| `lead_bulk_dos_per_ev` | lead, energy_ev | raw | 1/eV | a lead's bulk DOS (`TBT.DOS.Elecs`), k-averaged; spin as `dos_total_per_ev` — *from `<label>.TBT.AVBDOS_<lead>`* |
| `eigenchannel_transmission` | spin, eigenchannel, energy_ev | raw | 1 | each eigenchannel's transmission (`TBT.T.Eig`), k-averaged, each spin channel's own — *from `<label>.TBT.AVTEIG_<L>-<R>`* |
| `dos_atom` | atom | state | 1 | **flag**: 1 for each atom of TBtrans's device region — the only atoms it computes a DOS for — 0 for every other, from the point's digest; `−1` where none is kept |
| `dos_per_orbital_files` | — | state | — | **record**: the point's digests — each one's path from the calculation's folder, its spin channel, and the version of its `.TBT.nc` it states, [size in bytes, modification time in ns] — the reading `dos_region_per_ev` was summed from, which `postprocess.pdos` reads back; empty unless every reading of the point is kept · *its JSON key* `dos.per_orbital` |
| `dos_per_orbital_reading` | — | state | — | the state of the point's DOS-per-orbital reading: `kept`, or each data file's state in words — not read yet, out of date, being read by …, or a reading just tried that failed ([`model/parse.md`](?doc=model/parse.md) § 5e); `dos_region_per_ev` is the fill where it is not kept |
| `dos_why` | — | state | — | for a done point with no DOS, why, in its reader's words; its DOS variables the fill |
| `tbt_kpoints` | — | raw | 1 | how many transverse k-points the transmission used; `−1` where not stated — *from the transmission point's TBtrans output* · *its JSON key* `k_points` |
| `tbt_kpoint_method` | — | raw | — | how those k-points were chosen, as TBtrans states it — *from its output* · *its JSON key* `k_method` |
| `loop_elapsed_s` | — | raw | s | the transmission's loop time: its passes' k-point × energy loops summed, as TBtrans measured them — *from its output* |
| `copied_from` | — | state | — | the run this point is a copy of — a point of a run copied in from the finished calculation this one reuses ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 6); empty otherwise |
| `taken_from` | — | state | — | the point this point was taken over from, the point that computed it — of this calculation, or of the finished one it reuses, from the projects tree — by its run's index ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4); empty for a point its run computed |
| `shared_from` | — | state | — | the finished point whose energies this point shares, by its folder ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8); empty for a point that shares none · *its JSON key* `shared.from` |
| `shared_held` | — | state | 1 | how many energies of its grid that finished point and it hold in common — those its own run did not compute; `−1` where the point shares none · *its JSON key* `shared.held` |
| `shared_computed` | — | state | 1 | how many energies this point's own run computes beside them; `−1` where it shares none · *its JSON key* `shared.computed` |

| attribute | what it says |
|---|---|
| `title` | *the point 0 V: its transmission, its DOS, its current and its state* |
| `atoms_listed_by` · `atom_index_base` | 9.0.3 |
| `engine_version` | 9.0.1 — the transmission run's TBtrans |

#### `/points/<point>/device` — the point's device run

The device run the point's transmission gathered — wherever it ran, the
transmission done or not.

*Axes* `charge_part`, `scf_cycle` (home `/stages/<stage>`)

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `charge_part` | charge_part | coordinate | — | a column of TranSIESTA's `ts-q:` line, as its header names it: `D` the bridge — TranSIESTA's device region; `E1`, `E2` each electrode block; `C1`, `C2` the overlap across each electrode's boundary with the bridge; `B` the buffer atoms, where there are some — the line prints no `O`, the rest, which its `dQ` counts ([`engines/transport-results.md`](?doc=engines/transport-results.md) § 8, *The device's charges*) |
| `state` · `detail` | — | state | — | the device run's state, in the words of a stage's `state` (`/stages/<stage>`), and molbuilder's sentence for it |
| `scf_converged` | — | state | 1 | **flag**: whether the device run's SCF converged |
| `fermi_level_ev` | — | raw | eV | the device's Fermi level at its NEGF phase's last cycle, in TranSIESTA's frame · *its JSON key* `negf.ef` |
| `vha_ev` | — | raw | eV | the boundary Hartree potential `ts-Vha` TranSIESTA printed at its NEGF phase's last cycle — a value, not the shift between the device's zero and the seed's, which is the periodic start's (`fermi_frames`) · *its JSON key* `negf.vha_ev` |
| `total_energy_ev` | — | raw | eV | the NEGF phase's total energy: E_KS of its last SCF cycle, converged where `scf_converged` says so — never compared across points or calculations ([`engines/transport.md`](?doc=engines/transport.md) § 1.1) · *its JSON key* `negf.energy` |
| `negf_cycles` | — | raw | 1 | how many NEGF cycles ran — the NEGF rows of its SCF history, after the periodic start; `−1` fill · *its JSON key* `negf.cycles` |
| `dq_e` | — | raw | e | the last NEGF cycle's `dQ`, as TranSIESTA printed it: the device cell's total population — every region's, and the rest (`O`) its `ts-q:` line prints no column for — less the neutral count; the charge the open boundaries did not conserve · *its JSON key* `negf.dq` |
| `charge_e` | charge_part | raw | e | the last NEGF cycle's Mulliken populations, column by column as TranSIESTA printed them: a net population for a region, an overlap population across a boundary — electrons counted, positive, not a net charge |
| `d_change_from_0v_e` | — | derived | e | D(V) − D(0 V): the bridge's net Mulliken population (`charge_e` at `D`) at this voltage less the same frame's at 0 V — positive where the bridge gained electrons; `0` at 0 V itself; the fill where the frame has no 0 V point finished and converged · *its JSON key* `negf.d_change_from_0v_e` |
| `contour_poles` | — | raw | 1 | the equilibrium contour's pole count, as TranSIESTA echoed it · *its JSON key* `negf.contour.poles` |
| `neq_emin_ev` · `neq_emax_ev` | — | raw | eV | under a bias, the non-equilibrium line's lower and upper ends · *its JSON keys* `negf.contour.neq_line.emin_ev` · `negf.contour.neq_line.emax_ev` |
| `neq_points` | — | raw | 1 | under a bias, the non-equilibrium line's points · *its JSON key* `negf.contour.neq_line.points` |
| `scf_cycles` · SIESTA's SCF columns · `scf_phases` | | | | the run's SCF history and phases, as a stage's — 9.0.6 |
| `scf_charge_e` | scf_cycle, charge_part | raw | e | every NEGF row's Mulliken populations, column by column as TranSIESTA printed them |

Every raw variable here is *from the device point's SIESTA output*.

| attribute | what it says |
|---|---|
| `title` | *the device run of the point 0 V — the one its transmission gathered: its NEGF figures, charges and SCF history* |
| `engine_version` | 9.0.1 — that run's SIESTA |

#### `/summary` — what is compared across the points

*Axes* `frame` (home `/structure`), `bias_v`, `energy_ev`, `spin`,
`iv_bias_v` · *Labels* `frame_token`, `weight` (`/structure`)

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `bias_v` | bias_v | coordinate | V | the voltages the device and the transmission ran at — a sweep's points as prep wrote each stage's, the device's first, in the listing order: [0.0] for a single bias and under the low-bias approximation, whose transmission ran at 0 V alone (`iv_bias_v` holds the list); a description stating none refused |
| `energy_ev` | energy_ev | coordinate | eV | 9.0.4 — the transmission's grid, at the full precision of each point's `.TBT.nc`, ascending; TBtrans's text files, printed to 5 decimals, put on it within half that decimal; a point that shares energies, its joined grid |
| `spin` | spin | coordinate | — | 9.0.4 — the spin channels (§ 2a) |
| `iv_bias_v` | iv_bias_v | coordinate | V | the I–V's voltages, the ones the record took it at (`record.treatment_run`) — a sweep's points as prep wrote them; a single bias, and under the low-bias approximation the description's voltage list, in its order, more than ran |
| *gathered from the points*, at every frame × voltage: | | | | |
| `done` · `point_state` | frame, bias_v | state | 1 · — | a point's `done` and `state` |
| `conductance_g0` | frame, bias_v | derived | G0 | a point's |
| `current_a` · `current_from` | frame, bias_v | derived · state | A · — | a point's |
| `current_by_spin_a` | frame, bias_v, spin | raw | A | a point's |
| `transmission` | frame, bias_v, energy_ev | derived | 1 | a point's — T(E, V) over every frame |
| `device_fermi_level_ev` · `device_vha_ev` · `device_dq_e` | frame, bias_v | raw | eV · eV · e | its device group's `fermi_level_ev`, `vha_ev`, `dq_e` |
| `device_d_change_from_0v_e` | frame, bias_v | derived | e | its device group's `d_change_from_0v_e` |
| `device_scf_converged` | frame, bias_v | state | 1 | **flag**: its device group's `scf_converged` |
| *the I–V*: | | | | |
| `iv_current_a` | frame, iv_bias_v | derived | A | the I–V, as `iv_computed` says: `tbtrans` — each point's own `current_a`; `low-bias-approximation` — I(V) = G0 ∫ T(E, 0) [f(E − V/2) − f(E + V/2)] dE over that frame's 0 V transmission, E in eV, f the Fermi function at `iv_kt_ev`; the fill at a voltage whose window and Fermi tails reach past the transmission's energies (`iv_notes`) |
| `iv_current_by_spin_a` | frame, iv_bias_v, spin | derived | A | each spin's I–V current, a polarized calculation's, as the JSON result states it; the fill for a non-polarized one, whose two spins carry half the total each |
| `iv_kt_ev` | — | given | eV | k_BT of the leads' Fermi functions in the low-bias integral — the electronic temperature the 0 V transmission's deck states; NaN where the I–V is TBtrans's own |
| `iv_window_lowest_ev` · `iv_window_highest_ev` | — | derived | eV | the low-bias integral's range: the 0 V transmission's lowest and highest energy, E − E_F; NaN where the I–V is TBtrans's own |
| *the frames' average* — NaN, or the empty text, where there is none: | | | | |
| `average_transmission` | bias_v, energy_ev | derived | 1 | ⟨T(E)⟩ = Σ_f weight_f T_f(E) over every frame at its stated weight — the rule that gave the weights the maker's own row, in `structure_json` |
| `average_delta_transmission` | bias_v, energy_ev | derived | 1 | ⟨T(E)⟩ − T_0(E): the average's change from frame 0's |
| `average_conductance_g0` | bias_v | derived | G0 | ⟨G⟩/G0 = Σ_f weight_f G_f/G0, at the same weights |
| `average_conductance_change_percent` | bias_v | derived | % | 100 (⟨G⟩ − G_f0)/G_f0, G_f0 frame 0's conductance |
| `average_why` | bias_v | state | — | why there is no average at this voltage: one structure, or frames whose weights break the rule — not every frame stating one as a number, or their sum not 1 within the tolerance ([`model/structure.md`](?doc=model/structure.md) § 2.2f; only a calculation an older molbuilder composed, since a citation refuses such frames) — the same at every voltage — or the frames whose point at this voltage is not done yet |
| `average_conductance_why` | bias_v | state | — | why the averaged conductance or its change is none: the window does not straddle E_F, or frame 0's conductance is zero |
| `weight_sum` | — | derived | 1 | Σ_f weight_f, checked against 1 within `weight_tolerance`; NaN where the frames' weights break the rule (`frame_warnings` says how) |
| `weight_tolerance` | — | given | 1 | how far from 1 the weights' sum may be; NaN where the frames' weights break the rule (`frame_warnings` says how) |

| attribute | what it says |
|---|---|
| `title` | *what is compared across the points …* |
| `iv_computed` · `iv_notes` | as the root's (`/`), kept here so the I–V reads alone |

---

### 9.2 `<label>.spectra.nc` — a vibration result

The vibration result as data — the same payload as `<label>.spectra.json`
beside it, tied to it by that JSON's sha256 (`json_sha256`), written by the
result's one writer (`write_spectra_payload`) with the JSON; schema
`molbuilder/spectra-data@15`. The science is
[`engines/vibration.md`](?doc=engines/vibration.md) § 4 (PySCF) and § 5
(SIESTA); the result's keys, § 6.2–6.6; how it is written beside its JSON,
and why whole, § 6.10.

```text
/                              the result's single values and its JSON texts, as attributes; four numbers
/structure                     the geometry the vibration is about (9.0.5)
/equilibrium                   the equilibrium SCF -- PySCF's; NaN and -1 on SIESTA
/modes                         the normal modes, and the force constants they are diagonalised from
/modes/thermal                 each mode's spread and mean quanta at the modes' temperatures -- always there
/modes/electronic_structure    the probe -- always there, a row per mode PySCF's probe ran on
/modes/degenerate_sets         the modes of one frequency, by the structure's symmetry -- always there, a row per set
/thermo                        the thermochemistry at one temperature
/thermo/grid                   the same over temperature -- no temperature where none is drawn
/partial_charges               the force-constant run's charges -- SIESTA, where its deck asked for them
```

#### `/`

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `ir_fd_step_ang` | — | given | angstrom | the infrared's finite-difference step: each free atom moved by it either way, where the dipole's derivatives were taken by difference ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.6); NaN otherwise |
| `raman_fd_step_ang` | — | given | angstrom | the Raman's finite-difference step — the one step the polarizability's derivatives were taken over, where they were taken by difference (on SIESTA the optical calls' δ under the force-constant displacement); NaN otherwise. NaN on SIESTA under the zero-point fraction: each mode then has its own push δQ, in the `optical` key's `modes` (`dq_amu12_ang`) and in 9.3's `dq_amu12_ang` |
| `relaxation_max_force_eh_per_bohr` | — | raw | Eh/bohr | the largest absolute Cartesian force component on a free atom at the geometry the Hessian is taken at — the force the relaxation is judged by ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.3) — *from the engine's forces at that geometry* · *its JSON key* `max_force_eh_bohr` |
| `relaxation_max_force_all_atoms_eh_per_bohr` | — | raw | Eh/bohr | the same over every atom, held atoms included — *from the engine's forces at that geometry* · *its JSON key* `max_force_all_atoms_eh_bohr` |

Each of these four is always in the file, NaN — its fill value (9.0.2) —
where the result states none: the carried CO₂'s `ir_fd_step_ang`.

| attribute | what it says |
|---|---|
| `title` · `schema` · `molbuilder_version` · `source` · `engine_version` · `Conventions` · `unit_meanings` · `label` | 9.0.1 — `source` *computed by PySCF 2.14.0* or *computed by SIESTA 5.4.2*: the engine the result names, in the engine table's words, as every file writes it |
| `engine` | the engine that computed it: `pyscf` or `siesta` |
| `json_sha256` | the sha256 of the `<label>.spectra.json` written with this file — the pair tied at every rewrite |
| `spectra_schema_version` | the schema version of that JSON result ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.1) — not this file's, which is `schema` |
| `timestamp` | when the result was written, UTC — the result's own time, carried as it is |
| `n_atoms_total` | how many atoms the structure has |
| `methods_text` | the Methods paragraph composed for the result ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.10) |
| `bibliography_keys` | **record**: the citation keys `methods_text` cites |
| `config` | **record**: how it was computed — PySCF's description config; on SIESTA the engine, the kind, the stage and the force-constant deck: its name and sha256, every keyword and block it states but the geometry, and each species' pseudopotential by name and sha256 ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.2) |
| `engine_metadata` | **record**: the engine's own facts — `{}` on PySCF; on SIESTA `fc_file`, `fc_displacement_ang`, `fc_range_engine_1based` (SIESTA's numbering, from 1), `fc_asymmetry_max_ev_ang2`, `reference_force_criterion_ev_ang` ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.2) |
| `runtime_info` | **record**: PySCF's CPU, threads and GPU — never the machine's name ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.2) |
| `optical` | **record**: the optical calls' citation — their data file (9.3) and its sha256, the light's direction, δ, the Raman step `step` `{rule, zero_point_fraction}`, the selection asked and applied, and each mode's frequency and push `dq_amu12_ang` ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.2); null on PySCF and where no optical call was planned |
| `phase_frequencies` · `phase_relaxation` · `phase_raman` · `phase_ir` · `phase_es` | what the result holds of each phase: `not requested`, `empty` — asked, not held whole yet — or `complete` ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.9) |
| `ir_route` | the route the IR strengths came by: `analytic`, `finite-difference`, `charges` (SIESTA: from the stored charges) or `none` |
| `raman_route` | the route the Raman came by: `finite-difference` — PySCF; `optical` — SIESTA: the polarizability's changes come from its optical calls, and the Raman strength is computed when a laser is asked (9.4); or `none` |
| `hessian_scope` | `free` — second derivatives for the free atoms only — or `all` |
| `n_atoms_in_hessian` | how many atoms the Hessian covers; `−1` not stated |
| `hessian_density_fit` | `1`, `0`, `−1`: whether the Hessian itself was density-fitted; `−1` not stated (SIESTA) |
| `selected_mode_index_1based` | **record**: the modes, 1-based, the electronic-structure probe ran on (PySCF) · *its JSON key* `selected_mode_idxs_1based` |
| `removed_motions_count` | how many whole-body motions were removed before diagonalising — `/modes`' `removed` |
| `relaxation_enabled` | `1`, `0`, `−1`: whether a relaxation ran before the frequencies — on SIESTA, the run's `relax` call |
| `relaxation_already_relaxed` | `1`, `0`, `−1`: the person's statement that the geometry was already relaxed |
| `relaxation_n_steps` | how many relaxation steps ran |
| `relaxation_converged` | `1`, `0`, `−1`: whether the judged force (`relaxation_max_force_eh_per_bohr`) is within the criterion |
| `relaxation_warning` | the route's words on the geometry the modes were taken at — the result's `relaxation.warning`, what it holds on each route [`engines/vibration.md`](?doc=engines/vibration.md) § 6.2's: on SIESTA always a sentence, on PySCF a warning or none; empty where the result states none |
| `relaxation_record` | **record**: the relaxing call's record whole — on SIESTA the run's `relax` call's; null where no call relaxed |

On the two carried runs, a number a result states none of beside one it
states — the methanol's largest force over every atom, where its relaxation
ended — and the relaxation's words on each route:

```python
>>> co2_root = xr.load_dataset(runs / "CO2" / "01_freq" / "run-0" / "CO2.spectra.nc")
>>> methanol_root = xr.load_dataset(methanol / "methanol.spectra.nc")
>>> float(co2_root["ir_fd_step_ang"]), round(float(methanol_root["relaxation_max_force_all_atoms_eh_per_bohr"]), 12)
(nan, 1.3467114e-05)
>>> print(co2_root.attrs["relaxation_warning"])    # SIESTA: how the geometry was reached, then the force read back
the force-constant run relaxes nothing: its reference geometry is taken as the stationary point.  The forces at the reference geometry were read back: the largest on the free atoms is 0.0031 eV/Å, within this calculation's relaxation tolerance (relax_force_tol) of 0.01 eV/Å
>>> methanol_root.attrs["relaxation_warning"]      # PySCF, its relaxation within its criteria: none
''
```

#### `/structure` — the geometry the vibration is about

The layout of 9.0.5: the equilibrium structure, the geometry the Hessian is
taken at, in the user order; `mass_amu` the masses the analysis weighted by;
`held` the result's held atoms. Listed by user index, `engine_atom_index` the
stages' deck order — held atoms first on SIESTA, the user order on PySCF.

#### `/equilibrium` — the equilibrium SCF

Always written; NaN and `−1` on SIESTA, a periodic engine with a Fermi level
and no HOMO.

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `mo` | mo | coordinate | 1 | a molecular orbital, by its index from 0, in ascending energy |
| `total_energy_eh` | — | raw | Eh | the SCF energy E_SCF at the equilibrium geometry; NaN where the engine reports none, and the orbital energies with it — *from the equilibrium SCF* · *its JSON key* `scf_energy_eh` |
| `mo_energy_eh` | mo | raw | Eh | every molecular orbital's energy at the equilibrium SCF, ascending — *from the equilibrium SCF* · *its JSON key* `mo_energies_eh` |
| `xyz` · `field_xyz` | xyz · field_xyz | coordinate | — | 9.0.4 — the induced dipole's Cartesian component, and the field's: the polarizability's rows and columns |
| `polarizability_ang3` | xyz, field_xyz | raw | angstrom^3 | the static polarizability α_ij at the run's geometry — the dipole induced along i by a unit static field along j, a polarizability volume — PySCF's coupled-perturbed one, where its Raman ran ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.6); NaN otherwise — *from PySCF's polarizability at the equilibrium* |

| attribute | what it says |
|---|---|
| `title` | *the equilibrium SCF …* |
| `homo_index` | the HOMO's index on `mo`, from 0; `−1` where not stated · *its JSON key* `homo_idx` |

#### `/modes` — the normal modes

*Axes* `mode`, `xyz` and `field_xyz` (9.0.4), `free_atom`, `removed`, `force_free_atom`, `force_xyz`

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `free_atom` | free_atom | coordinate | 1 | **atom indices**: which atom each eigenvector row is — the free atoms' user indices, from 0, counting by `/structure`'s map |
| `force_free_atom` | force_free_atom | coordinate | 1 | **atom indices**: the free atoms again, as the atoms a force acts on — the force constants' columns, in `free_atom`'s order |
| `force_xyz` | force_xyz | coordinate | — | the force's Cartesian component, `x`, `y`, `z` — the force constants' columns |
| `hessian_eh_per_bohr2` | free_atom, xyz, force_free_atom, force_xyz | derived | Eh/bohr^2 | **the force constants** the modes are diagonalised from: $H_{a\alpha,b\beta} = \partial^2E/\partial R_{a\alpha}\partial R_{b\beta}$ over the free atoms, both atom axes in the user order. PySCF: its analytic second derivatives as PySCF returned them, symmetric only to the engine's precision — take $(H + H^{\mathsf T})/2$ before diagonalising, as molbuilder does; SIESTA: central differences of the forces in `<label>.FC`, symmetrised by the finish ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.4, § 4.5, § 5.5). NaN before the modes exist |
| `removed` | removed | coordinate | 1 | a whole-body motion removed before diagonalising, from 0 |
| `frequency_cm1` | mode | derived | cm-1 | the harmonic frequency, as a wavenumber; negative for an imaginary mode |
| `has_imag` | mode | derived | 1 | **flag**: 1 for an imaginary frequency — the frequency's sign, negative, by the one rule ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.3) |
| `eigenvector_canonical_per_amu12` | mode, free_atom, xyz | derived | amu^-1/2 | the Cartesian eigenvector L, normalised so that Σ_atoms m\|L\|² = 1, m in amu — the form band strengths and amplitudes pair with ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.3) · *its JSON key* `eigenvector_canonical` |
| `eigenvector_display` | mode, free_atom, xyz | derived | 1 | the same, scaled so its largest absolute Cartesian component is 1 — for drawing only |
| `zero_point_amplitude_amu12_ang` | mode | derived | amu^1/2 angstrom | the zero-point amplitude Q_zp = √(ħ/2ω) in mass-weighted coordinates ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6); NaN for an imaginary mode, which has none |
| `zero_point_displacement_ang` | mode, free_atom, xyz | derived | angstrom | each free atom's displacement at the zero-point amplitude, Q_zp L_canonical; NaN for an imaginary mode |
| `ir_intensity_km_per_mol` | mode | derived | km/mol | the IR strength: the orientation average of \|dμ/dQ\|² ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.6); NaN where not computed — every SIESTA mode; 0 is a measured absence · *its JSON key* `ir_intensity_km_mol` |
| `raman_activity_ang4_per_amu` | mode | derived | angstrom^4/amu | Placzek's orientation-averaged Raman activity 45a′² + 7γ′² — a′ the mean and γ′ the anisotropy of the polarizability's change along the mode ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.6); NaN where not computed — every SIESTA mode, whose Raman is a view (9.4) · *its JSON key* `raman_activity_a4_amu` |
| `polarizability_derivative_ang2_per_amu12` | mode, xyz, field_xyz | derived | angstrom^2/amu^1/2 | the polarizability change along the mode, dα/dQ: the engine's dα/dR projected on the canonical eigenvector — the tensor the Raman activity is Placzek's invariant of, and every polarized Raman number is computed from ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.6, § 6.3); NaN where none was kept — every SIESTA mode, and PySCF's with no Raman |
| `dipole_derivative_d_per_ang_amu12` | mode, xyz | derived | D/(angstrom amu^1/2) | the dipole change along the mode, dμ/dQ: the engine's dμ/dR projected on the canonical eigenvector — the vector the IR strength is the orientation average of; NaN where none was kept (SIESTA) |
| `ir_active` · `raman_active` | mode | derived | 1 | **flag**: the activity class's verdict for IR, for Raman, at the default share ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6); `−1` where the channel was not computed |
| `activity_class` | mode | derived | — | the mode's class, judged over the whole run ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6): `both`, `ir-only`, `raman-only`, `silent`, or `partial` — a channel not computed |
| `motion_share` | mode, free_atom | derived | 1 | each free atom's share of the mode's motion, $m_A\lvert L_A\rvert^2$ over its sum across the free atoms — the kinetic energy's share, summing to 1 ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 3) |
| `largest_zero_point_move_ang` | mode | derived | angstrom | the largest single atom's move at the zero-point amplitude; NaN for an imaginary mode |
| `reduced_mass_amu` | mode | derived | amu | the reduced mass by Gaussian's convention, 1 / Σ_atoms \|L\|² of the canonical eigenvector; NaN for a mode with no motion |
| `force_constant_mdyn_per_ang` | mode | derived | mdyn/angstrom | the force constant by Gaussian's convention, the reduced mass times ω² — positive for an imaginary mode, as Gaussian prints it; NaN for a mode with no motion |
| `removed_motion` | removed, free_atom, xyz | derived | 1 | a removed whole-body motion: an orthonormal Cartesian pattern over the free atoms · *its JSON key* `removed_motions.patterns` |

| attribute | what it says |
|---|---|
| `title` | *the normal modes …, and the force constants they are diagonalised from* |

#### `/modes/thermal` — each mode's spread and mean quanta

*Axes* `mode` (its parent's, repeated: a group states its own axes, § 3),
`temperature_k`. Always written: before the modes exist no mode is on it,
and it reads back as the result's `modes_thermal` `null`; an imaginary
mode's row reads back `null` by the sign of the mode's frequency, the one
rule (`vibration.is_imaginary`). Which
temperatures the modes are stated at is
[`engines/vibration.md`](?doc=engines/vibration.md) § 6.6's list.

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `mode` | mode | coordinate | 1 | the mode's 1-based index (9.0.4), its parent's repeated |
| `temperature_k` | temperature_k | coordinate | K | each of the modes' temperatures, as the result states them ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6) |
| `thermal_spread_amu12_ang` | mode, temperature_k | derived | amu^1/2 angstrom | the mode's spread at the temperature, $Q_{\mathrm{zp}}\sqrt{2\bar n+1}$, $\bar n$ its mean quanta there; NaN for an imaginary mode |
| `mean_quanta` | mode, temperature_k | derived | 1 | the mode's mean quanta at the temperature, Bose and Einstein's; NaN for an imaginary mode |

| attribute | what it says |
|---|---|
| `title` | *each mode's spread and mean quanta …* |

#### `/modes/electronic_structure` — the electronic-structure probe ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.8, [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4)

The probe: PySCF's SCF run again at a few geometries along a mode — its
*nodes*, the Gauss rule's frames of the mode's thermal state at the probe's
temperature — keeping every orbital energy of a window around the HOMO.
What each number means is
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.6. Always written; a row per mode PySCF's probe ran on, none
otherwise.

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `probed_mode` | probed_mode | coordinate | 1 | a probed mode, by its 1-based index in the result |
| `window` | window | coordinate | 1 | an orbital's place in the probe's window, from 0, ascending energy |
| `node` | node | coordinate | 1 | a node of the mode's state, from 0 in the set's order, 0 the equilibrium |
| `homo_index_in_window` | probed_mode | given | 1 | the HOMO's index among the window's orbitals, from 0 |
| `state` | probed_mode | given | — | **record**: the state the nodes are of — the chain, its temperature and where it came from, as a frame set records a state ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5) |
| `q_amu12_ang` | probed_mode, node | derived | amu^1/2 angstrom | each node's coordinate along the mode, the state's Gauss rule in a frame set's order: 0 first, then each pair, positive side first |
| `weights` | probed_mode, node | derived | 1 | each node's weight in the state's average, summing to 1 |
| `total_energy_eh` | probed_mode, node | raw | Eh | the SCF's total energy at the node; NaN at a node whose SCF failed (did not converge, or stopped) · *its JSON key* `scf_energies_eh` |
| `mo_energy_eh` | probed_mode, node, window | raw | Eh | the window's orbital energies at the node, ascending, around that geometry's own HOMO; NaN at a failed node · *its JSON key* `mo_energies_eh` |
| `orbital_match` | probed_mode, node, window | derived | 1 | the window orbital's equilibrium partner — the equilibrium orbital it overlaps most, its place in the window; −1 outside the window or at a failed node |
| `average_eh` | probed_mode, window | derived | Eh | each orbital's average over the state, $\sum_j w_j\varepsilon_j$; NaN where a node failed |
| `shift_eh` | probed_mode, window | derived | Eh | that average less its equilibrium energy; NaN where a node failed |
| `marks` | probed_mode, window | derived | — | each orbital's mark, `degenerate`, `reordered` or `noise`, empty for none ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4) |
| `scf_conv_tol_eh` · `scf_conv_tol_grad_eh` | probed_mode | given | Eh | the SCF's energy and orbital-gradient tolerances, read off the solver — the gradient's $\sqrt{\texttt{conv\_tol}}$ where none was set · *its JSON keys* `scf_conv_tol` · `scf_conv_tol_grad` |

Every raw variable here is *from the probe's SCFs*.

#### `/modes/degenerate_sets` — the modes of one frequency ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5)

Always written; no row where the structure has no set. The sets are read
from the structure's symmetry, never from how close the frequencies came
out — the rule and why are the engine's chapter's — and checked on read
against the structure and the modes.

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `degenerate_set` | degenerate_set | coordinate | 1 | a set, from 0, in the order of its first mode |
| `set_member` | set_member | coordinate | 1 | a mode's place in its set, from 0 |
| `member_mode` | degenerate_set, set_member | derived | 1 | each member's 1-based mode number, ascending; `−1` past the set's own size · *its JSON key* `degenerate_sets[].modes` |
| `frequency_cm1` | degenerate_set | derived | cm-1 | the set's frequency: its members' mean · *its JSON key* `degenerate_sets[].frequency_cm1` |
| `spread_cm1` | degenerate_set | derived | cm-1 | its members' highest frequency less their lowest · *its JSON key* `degenerate_sets[].spread_cm1` |

| attribute | what it says |
|---|---|
| `title` | *the modes of one frequency, by the structure's symmetry …* |

On the two carried runs — the methanol, a mirror plane alone, none; the
CO₂, its carbon held on the axis, its bend pair. xarray reads an integer
variable with a fill as floats, its padding NaN; `read_spectra_data` gives
the members back as the whole numbers the result states:

```python
>>> [xr.load_dataset(r / "01_freq" / "run-0" / f"{r.name}.spectra.nc", group="modes/degenerate_sets").member_mode.values.tolist()
...  for r in (methanol.parent.parent, runs / "CO2")]
[[], [[1.0, 2.0]]]
>>> [g["modes"] for g in read_spectra_data(runs / "CO2" / "01_freq" / "run-0" / "CO2.spectra.nc")["degenerate_sets"]]
[[1, 2]]
```

#### `/thermo` — the thermochemistry at one temperature ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.7)

Its values where the result states the block.

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `temperature_k` | — | given | K | the temperature the values here are at · *its JSON key* `temperature_K` |
| `pressure_atm` | — | given | atm | the pressure of the gas-phase translational term; NaN where the regime has none |
| `zpe_eh` | — | derived | Eh | the harmonic zero-point energy |
| `h_eh` | — | derived | Eh | the enthalpy as the regime sums it: `rrho` H at the temperature; `vibrational-only` the vibrational sums above the electronic energy, no kT — not an enthalpy |
| `s_eh_per_k` | — | derived | Eh/K | the entropy, as the regime defines it · *its JSON key* `s_eh_k` |
| `g_eh` | — | derived | Eh | the free energy, G = H − TS |

| attribute | what it says |
|---|---|
| `title` | *the harmonic thermochemistry at one temperature …* |
| `regime` | `rrho` — the free molecule's rigid-rotor harmonic-oscillator thermochemistry as an ideal gas — or `vibrational-only` — the vibrational sums alone (SIESTA's) |
| `note` | the regime in words |
| `n_modes` | how many modes the result reports |
| `n_imag_excluded` | how many imaginary modes the sums leave out — they have no partition function |
| `n_rigid_removed` | how many whole-body motions were removed before diagonalising |

#### `/thermo/grid` — the thermochemistry over temperature

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `temperature_k` | temperature_k | coordinate | K | each temperature the curves are drawn at; none where the result draws no curves · *its JSON key* `temperatures_K` |
| `zpe_eh` · `h_eh` · `s_eh_per_k` · `g_eh` | temperature_k | derived | Eh · Eh · Eh/K · Eh | as `/thermo`'s, at each temperature |
| `u_vib_eh` | temperature_k | derived | Eh | the vibrational thermal energy U_vib at each temperature, the zero-point energy excluded |

| attribute | what it says |
|---|---|
| `title` | *the thermochemistry drawn over temperature …* |
| `curves` | **record**: which of the curves the result holds; absent where it draws none |

#### `/partial_charges` — the force-constant run's charges (SIESTA)

Written where the result states them: a SIESTA run whose deck asked for the
charges (*Compute IR*); absent on PySCF.

*Axes* `fc_step`, `atom` (9.0.4) · *Labels* `user_atom_index`,
`engine_atom_index` (atom)

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `fc_step` | fc_step | coordinate | 1 | a step of the force-constant run, from 0: 0 the reference geometry, then each displacement in SIESTA's order ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.4) |
| `fc_displacement_ang` | — | given | angstrom | the force-constant run's displacement: each step but 0 moves its atom by it, either way, along its axis · *its JSON key* `displacement_ang` |
| `displaced_atom` | fc_step | given | 1 | **atom indices**: the atom the step displaces, by user index; `−1` at step 0 · *its JSON key* each step's `atom` |
| `displaced_axis` | fc_step | given | — | `x`, `y` or `z`, the axis it is displaced along; empty at step 0 · *its JSON key* each step's `axis` |
| `displaced_side` | fc_step | given | 1 | −1 or +1, the way the step moves it along the axis; 0 at step 0 · *its JSON key* each step's `side` |
| `hirshfeld_charge_e` · `voronoi_charge_e` | fc_step, atom | raw | e | each atom's Hirshfeld, Voronoi charge at each step: its valence charge less the electrons the partition gives it — positive where electrons left it — *from the run's output, its Hirshfeld / Voronoi Atomic Populations blocks*; one variable per partition `partitions` names · *its JSON key* `charges_e.hirshfeld` · `charges_e.voronoi` |

| attribute | what it says |
|---|---|
| `title` | *the force-constant run's atomic charges at each of its steps …* |
| `atoms_listed_by` · `atom_index_base` | 9.0.3 |
| `partitions` | **record**: the partitions it holds — `hirshfeld`, `voronoi` |

---

### 9.3 `<label>.optical.nc` — a SIESTA vibration's optical calls

*Optical* is SIESTA's word: an optical call is one SIESTA run with
`OpticalCalculation` on, at the reference geometry or one side of a mode
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)). What a
SIESTA vibration has computed so far: every optical call's ε₂ —
the imaginary part of the dielectric function, the absorption spectrum — on
the photon energies, its mode, side and geometry, the run the call ran in
and its SCF facts, and the settings the calls read. Who writes it, and when, is 9.0.7; it is
cited by the result's `optical` key (9.2). **The push** δQ is how far each
optical call moves along its mode, in amu½·Å (`dq_amu12_ang` below).
Schema `molbuilder/optical-data@6`, every version from its version floor read by key (9.0.8). The
science: [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8,
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) § 3.

#### `/`

No variable.

| attribute | what it says |
|---|---|
| `title` · `schema` · `molbuilder_version` · `source` · `engine_version` · `Conventions` · `unit_meanings` · `label` | 9.0.1 — `title` the calculation in words: ε₂ for a field along the direction `/settings` states, first-order perturbation over the self-consistent states with no local field, at the reference geometry and ±δQ along every mode planned, those of the modes off left out; `source` *computed by SIESTA <version> in <run>* |
| `run` | the run whose calls the file records, its folder below the calculation (`01_freq/run-0`) |

#### `/settings` — what the calls were asked

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `delta_ang` | — | given | angstrom | δ, the force-constant run's step, from its `.FC` header: the move it gave each free atom; where a frame's δQ is taken by it, `dq_amu12_ang`'s row says (below) |
| `zero_point_fraction` | — | given | 1 | f under the Raman step `zero_point_fraction`: each mode's frames pushed by δQ = f Q_zp, Q_zp its zero-point amplitude; NaN under `force_constant_step` · *its JSON key* `step.zero_point_fraction` |

| attribute | what it says |
|---|---|
| `title` | *what the optical calls were asked …* |
| `step_rule` | the Raman step's rule as the run applied it — `force_constant_step` or `zero_point_fraction`, the catalogue's *Raman step* |
| `keywords` | **record**: every optical keyword (`OpticalCalculation`, `Optical.*`) as the deck wrote it |
| `direction` | **record**: the light's polarization direction, three Cartesian components (`Optical.Vector`) |
| `selection` | **record**: the modes asked (`asked`: `all`, or a frequency `range` and its bounds — the modes on with no weight given) and planned (`applied`: every mode's 1-based index; the stage's weights chose which ran, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3) |
| `deck_name` · `deck_text` · `deck_sha256` | the optical deck's name, its whole text and its sha256 |

#### `/structure` — the geometry the calls displace

The layout of 9.0.5: the force-constant run's reference geometry, in the user
order, with the result's masses.

#### `/frames` — one row per optical call

*Axes* `frame`, `atom`, `xyz` (9.0.4), `photon_energy_ev`, `spin` · *Labels*
`call` (frame); `user_atom_index`, `engine_atom_index` (atom)

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `frame` | frame | coordinate | 1 | 9.0.4 — an optical call: frame 0 the reference geometry, then each mode's +δQ and −δQ sides, in the order the calls were planned |
| `photon_energy_ev` | photon_energy_ev | coordinate | eV | the light's energy ħω of each row, as SIESTA wrote it, `Optical.Broaden` / 10 apart — *from `<label>.EPSIMG`* |
| `spin` | spin | coordinate | — | 9.0.4 — the channels the optical deck's spin computes, in the SIESTA family's names (`unpolarized` for the one channel) |
| `call` | frame | given | — | **label**: the call's folder below the run: `optical/f000`, `optical/f001` … |
| `mode` | frame | given | 1 | the mode the frame is displaced along, by its 1-based index in the result; `−1` at frame 0 |
| `frequency_cm1` | frame | given | cm-1 | that mode's harmonic frequency; NaN at frame 0 |
| `side` | frame | given | 1 | +1 or −1, the side of the displacement along the mode; 0 at frame 0 |
| `dq_amu12_ang` | frame | given | amu^1/2 angstrom | δQ, the push along the mode, by `/settings`' Raman step: δQ = δ / max_A \|L_A\| under `force_constant_step`, max_A \|L_A\| the mode's largest atom row — the most-moving atom moves by δ — and f Q_zp under `zero_point_fraction`, δ / max_A \|L_A\| for an imaginary mode, which has no Q_zp; NaN at frame 0 |
| `position_ang` | frame, atom, xyz | raw | angstrom | the geometry the call computed at, in the user order; NaN for a call that wrote none — *from the call's output, `<label>_<stage>.out`* |
| `computed_in` | frame | state | — | the run the call ended in, its folder below the calculation — this run's, or the one a warm launch took it over from; empty for a call not ended |
| `scf_cycles` | frame | state | 1 | how many SCF rows the call's SCF holds — 9.0.6; `−1` where it wrote none · *its JSON key* `scf_iterations` |
| `total_energy_ev` | frame | raw | eV | the Kohn–Sham energy E_KS of the call's SCF — *from its output* |
| `fermi_level_ev` | frame, spin | raw | eV | each channel's Fermi level at the call's last SCF cycle: its own (Ef_up, Ef_dn) under `Spin.Fix`, else the one Ef every channel shares — *from its output* |
| `homo_lumo_gap_ev` | frame, spin | derived | eV | each channel's Kohn–Sham HOMO–LUMO gap: its lowest eigenvalue above its `fermi_level_ev`, over the call's k-points, less the highest below — where the optical sum's pairs of states begin ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 6); on a metal the level spacing at the Fermi level; NaN where the call left no eigenvalues — *from `<label>.EIG`* ([`model/parse.md`](?doc=model/parse.md) § 5g). A key added in molbuilder 2.110.0: a file written before holds none, each frame's gap read as not recorded |
| `engine_elapsed_s` | frame | raw | s | SIESTA's wall time, launch to exit, as the call's session log measured it — *from its benchmark line* |
| `f_sum` | frame, spin | raw | 1 | SIESTA's f-sum (Thomas–Reiche–Kuhn) check: V ∫ ω ε₂(ω) dω / (2π² N_e) over the range — near 1 when the interband transitions are in the range; the Drude term is left out of ε₂ — *from `<label>.EPSIMG`, its header* |
| `drude_wp2_eh2` | frame, spin | raw | Eh^2 | the Drude plasma frequency squared — the intraband term SIESTA computes beside ε₂ and leaves out of it — *from `<label>.EPSIMG`, its header* · *its JSON key* `drude_wp2_ha2` |
| `eps2` | frame, photon_energy_ev, spin | raw | 1 | ε₂, the imaginary part of the dielectric function, for a field along `/settings`' `direction`, each transition spread as a Gaussian of `Optical.Broaden`; the width a person reads is applied when it is presented (9.4) — *from `<label>.EPSIMG`* |

| attribute | what it says |
|---|---|
| `title` | *one row per optical call …* |
| `atoms_listed_by` · `atom_index_base` | 9.0.3 |

---

### 9.4 `<label>.raman.nc` — a SIESTA vibration's Raman view

The Raman strengths of a SIESTA vibration's modes computed at a laser, width and
share a person named — per mode the polarizability's change ∂α/∂Q and the
strength R = \|∂α/∂Q\|², at the laser and static, and frame 0's α — derived
from the optical calls' ε₂ (9.3), independent states, no local field; a
strength, not an intensity (no laser-frequency or temperature factor). The
`title` says the derivation step by step. **A view** is a number worked out
from the stored files when asked, never stored in the result
([`engines/vibration.md`](?doc=engines/vibration.md) § 12): this file is
the one place a Raman view is kept, written only by an export with a laser
asked (§ 5a), never into the calculation — the width the run's own and the
share the default where not asked. Schema `molbuilder/raman-view@6`; which
versions are read, 9.0.8. The science:
[`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2,
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) § 3.2a.

#### `/`

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `excitation_nm` | — | given | nm | the laser's wavelength, as asked — its former name read as it ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b) |
| `photon_energy_ev` | — | derived | eV | the laser's photon energy, hc / λ — where the polarizability is read |
| `broaden_ev` | — | given | eV | the width the spectrum was broadened to: s of SIESTA's Gaussian exp(−(E/s)²), full width at half height 2√(ln 2) s; the run's own when not asked, never below it |
| `run_broaden_ev` | — | given | eV | the run's own width, the optical deck's `Optical.Broaden` — the spectrum as SIESTA computed it |
| `delta_ang` | — | given | angstrom | δ, as the optical calls' (9.3 `/settings`) |
| `cell_volume_ang3` | — | derived | angstrom^3 | V, the reference structure's cell volume, in α = V/4π (ε − 1) · *its JSON key* `cell_volume_a3` |
| `band_floor_ang4_per_amu` | — | given | angstrom^4/amu | the Raman channel's band floor: the strength at or below which the channel holds *no band* ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6) — where even the strongest real mode's strength is at or below it there is nothing to take a share of: `relative` is NaN and every mode with a strength inactive · *its JSON key* `band_floor_a4_amu` |
| `zero_point_fraction` | — | given | 1 | f under the Raman step `zero_point_fraction`, as the optical calls' (9.3 `/settings`); NaN under `force_constant_step` · *its JSON key* `step.zero_point_fraction` |

| attribute | what it says |
|---|---|
| `title` · `schema` · `molbuilder_version` · `source` · `engine_version` · `Conventions` · `unit_meanings` · `label` | 9.0.1 — `source` *derived from `<label>.spectra.json`, `<label>.optical.nc`; computed by SIESTA <version> in <run>* |
| `run` | the run whose optical calls the view was derived from |
| `direction` | **record**: the light's direction, three Cartesian components |
| `spins` | **record**: the spin channels summed |
| `derived_from` | **record**: each file it was derived from, by name and sha256 |
| `step_rule` · `step_words` | the Raman step the calls were pushed by — `force_constant_step` or `zero_point_fraction` — and in words, *the force-constant displacement, 0.02117 Å for each mode's most-moving atom* or *half of each mode's zero-point amplitude*; an imaginary mode has no zero-point amplitude, so under the second rule it takes the force-constant displacement, and the words say so |

#### `/equilibrium` — frame 0's polarizability

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `alpha_static_ang3` | — | derived | angstrom^3 | frame 0's polarizability, static: V/4π (ε₁ − 1) at zero frequency for light along `direction`, ε₁ by Kramers–Kronig over the stored spectrum, cut at its highest energy · *its JSON key* `alpha_static_a3` |
| `alpha_laser_real_ang3` | — | derived | angstrom^3 | its real part at the laser: V/4π (ε₁ − 1) at the laser's frequency · *its JSON key* `alpha_laser_real_a3` |
| `alpha_laser_imag_ang3` | — | derived | angstrom^3 | its imaginary part at the laser: V/4π ε₂ — zero off any electronic transition · *its JSON key* `alpha_laser_imag_a3` |

#### `/verdict` — the cut each mode's verdict was given by

The activity rule's ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 6.6) — a mode active when its strength is above a share of the strongest
real mode's, in a channel that holds a band — on the strengths at the laser
of the modes whose two sides are done, and the widest gap among them,
stated beside it.

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `relative_threshold` | — | given | 1 | the share of the strongest the cut is, as asked (its default and what it may be, [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6) — its former name read as it ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b) · *its JSON key* `cut.relative_threshold` |
| `cut_ang4_per_amu` | — | derived | angstrom^4/amu | the cut: a mode whose strength at the laser lies above it is Raman-active — `relative_threshold` times the strongest; where the channel holds no band, the band floor · *its JSON key* `cut.cut_a4_amu` |
| `strongest_ang4_per_amu` | — | derived | angstrom^4/amu | the strongest strength at the laser among the modes whose frequency is real — the one the cut is a share of · *its JSON key* `cut.strongest_a4_amu` |
| `widest_gap_decades` | — | derived | 1 | the widest gap between neighbouring strengths on a log scale, in decades — stated beside the verdict, never deciding it; NaN with fewer than two strengths above zero, no band, or no real mode's strength · *its JSON key* `cut.widest_gap_decades` |
| `above_gap_ang4_per_amu` · `below_gap_ang4_per_amu` | — | derived | angstrom^4/amu | the two strengths that gap lies between; NaN alike · *its JSON keys* `cut.above_gap_a4_amu`, `cut.below_gap_a4_amu` |

| attribute | what it says |
|---|---|
| `title` | the group in a sentence: the cut each mode's verdict was given by, the words that say it, and whether the strengths hold a band |
| `words` | the cut and the widest gap in the sentence the page shows, as the page's load route serves it · *its JSON key* `cut.words` |
| `holds_a_band` · `found` | the view's `band`: whether the strengths hold a band, `1` or `0`, and the rule's word for what it found, one of those [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6 names; under `no real strength` the cut and the strongest NaN, every verdict `−1`; neither stated while no strength is computed (`band` `null`) |

#### `/modes` — each mode's

*Axes* `mode` (9.0.4 — the result's numbering)

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `frequency_cm1` | mode | given | cm-1 | the mode's harmonic frequency |
| `dq_amu12_ang` | mode | given | amu^1/2 angstrom | δQ, the push along the mode (9.3) |
| `dalpha_dq_static_ang2_per_amu12` | mode | derived | angstrom^2/amu^1/2 | ∂α/∂Q, static: [α(+δQ) − α(−δQ)] / 2δQ at zero frequency · *its JSON key* `dalpha_dq_static_a2_per_amu12` |
| `dalpha_dq_laser_real_ang2_per_amu12` | mode | derived | angstrom^2/amu^1/2 | its real part at the laser: [α₁(+δQ) − α₁(−δQ)] / 2δQ, α₁ = V/4π (ε₁ − 1) · *its JSON key* `dalpha_dq_laser_real_a2_per_amu12` |
| `dalpha_dq_laser_imag_ang2_per_amu12` | mode | derived | angstrom^2/amu^1/2 | the polarizability's change along the mode at the laser, its imaginary part: [α₂(+δQ) − α₂(−δQ)] / 2δQ, α₂ = V/4π ε₂ — zero off any electronic transition · *its JSON key* `dalpha_dq_laser_imag_a2_per_amu12` |
| `strength_static_ang4_per_amu` | mode | derived | angstrom^4/amu | R = (∂α/∂Q)² at zero frequency, light along `direction` · *its JSON key* `strength_static_a4_amu` |
| `strength_laser_ang4_per_amu` | mode | derived | angstrom^4/amu | R = \|∂α/∂Q\|² = real² + imaginary² at the laser · *its JSON key* `strength_laser_a4_amu` |
| `relative` | mode | derived | 1 | the strength at the laser over the strongest such strength among the modes whose frequency is real (not imaginary); NaN for every mode when that strongest is at or below `band_floor_ang4_per_amu`, or with no real mode's strength |
| `largest_move_ang` | mode | derived | angstrom | how far the mode's two frames push its most-moving atom, δQ max_A \|L_A\| — δ for every mode under `force_constant_step` |
| `raman_active` | mode | derived | 1 | **flag**: the verdict on the strength at the laser, against the cut in `/verdict`; `−1` for a mode with a side not done, and for every mode with no real mode's strength to judge by |
| `state` | mode | state | — | `finished`, or — a side not done — that side's call's state as the run's calls, read through `continuation.read_run`, answered it when the file was written — a view of a result in its run alone ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2; [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2, *An export, and a summary's record, are for post-processing*): `not ended` (no result yet, its run still going), `failed`, `not run`, `not done` or `left out`; its numbers then the fill |
| `why` | mode | state | — | the side not done and its state (*the +δQ side failed*); empty when finished |

---

### 9.5 `<label>.optimization.nc` · `<label>.steps.nc` — a calculation's runs and their steps

**Every step a calculation's runs finished, on one grid, each step's SCF
cycles, and each run's own facts — whether it converged, how it stood and
what its file says of its end — one
layout and one reader (`postprocess.read_steps_data`)** for every kind
whose runs take steps: an
optimization's data file, `<label>.optimization.nc`, and a vibration's,
`<label>.steps.nc` — its relaxation's, its force constants' and its optical
calls' runs — beside its own data files in its export. Schema
`molbuilder/run-steps@2`; which versions are read, 9.0.8. Written only by an
export (§ 5a: the `jobset export` command, the Results tab's Export, a
script's `postprocess.export`), never into the calculation. Its runs are
every run of the calculation's stages, a SIESTA vibration's every call; a
run that gives no step stands on the
`run` axis at its fill, its `said` saying why, so a run that died is never read
as one that was not asked; the export names each such run in a note beside the
file. A call its kind's pick left out says so in its `said`, in the run door's
words (*left out -- its mode is off*; [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)
§ 1.2, *The kind's pick*, rule 9), and no note names it: a mode off is the
person's choice, never a run that gives nothing. No `/structure`: the geometry is a trajectory, each
step's positions and each run's held atoms and cell (§ 3a). The file holds no
times. Its charges are what the runs printed — NaN where they printed none.
The science and examples:
[`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md)
§ 3, § 6; [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
§ 7, § 9.

#### `/` — the file's own statement

| attribute | what it says |
|---|---|
| `title` · `schema` · `molbuilder_version` · `source` · `Conventions` · `unit_meanings` · `label` | 9.0.1 — no `engine_version`; `source` *derived from <engine>'s output of each run, named by its output_file*, the engine in the engine table's words (*SIESTA's*, *PySCF's*) |
| `engine` | the engine the runs ran: `siesta` or `pyscf` — whose SCF columns `/steps/scf` holds |

#### `/runs` — each run's own facts

*Axes* `run`, `atom`, `xyz`, `cell_vector` (9.0.4) · *Labels* `stage_of_run`
(run); `user_atom_index`, `engine_atom_index` (atom) · `atoms_listed_by`
`user_index`, `atom_index_base` `0` (9.0.3)

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `run` | run | coordinate | — | a run, by its folder below the calculation (`01_coarse/run-0`, a run of points' point `01_freq/run-0/relax`): stage by stage and each stage's starts in turn — the order of the calculation's stages, not always the order they ran in; a run that gave no step is listed too |
| `stage_of_run` | run | given | — | **label**: the stage the run is of, by its name |
| `continued_from` | run | given | — | the run it continued from, as `run` names it, as the run itself states — a run's launch record, a point's its own last run's point (a relaunch that continues); empty for one that continued from no run |
| `started_from` | run | given | — | the point it started from, as `run` names it — a point of the same run, by the point's own record ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4, *started from*); empty for a run, and for a point that started from what prep wrote |
| `taken_from` | run | given | — | the point it was taken over from, as `run` names it — one of a finished calculation from the projects tree — by its run's index (`runpoints.taken_from`, [`execution/job-system.md`](?doc=execution/job-system.md) § 5.4); empty for a point its run walked, and for a run |
| `output_file` | run | state | — | the file its steps were read from — the run's own output |
| `final_total_energy_ev` | run | derived | eV | the last energy of a step it finished, as `/steps` `total_energy_ev` states it; NaN where none states one |
| `force_tolerance_ev_per_ang` | run | raw | eV/angstrom | the force tolerance the run's relaxation was to reach, as the run states it; NaN for a run that relaxed nothing |
| `force_within_tolerance` | run | derived | 1 | **flag**: whether the run's largest force component on the atoms it moved, at the last step stating one, is within its tolerance — SIESTA's own test. geomeTRIC (PySCF's relaxer) judges each atom's force length beside other criteria, so its own verdict can differ; a run still going may move on (`run_state` says which). Not stated for a run that relaxed nothing |
| `scf_converged` | run | state | 1 | **flag**: whether its last SCF converged, as the run says it; `−1` where it cannot say |
| `scf_criteria` | run | raw | — | **record**: what each of the run's SCFs had to reach, as the run states it — `{phase: {residual: {tolerance, unit, required}}}` ([`web/trajectory.md`](?doc=web/trajectory.md) § 3); empty where it states none |
| `run_state` | run | state | — | how the run stood when the file was written, the run door's answer then, in its words ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2, *An export, and a summary's record, are for post-processing*), a point's as its run's rows answer it — never its output file's own ending. A file with no `file_ending` is an older one, its `run_state` the file's own ending ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b) |
| `file_ending` | run | state | — | what the run's output file itself says of its end ([`model/parse.md`](?doc=model/parse.md) § 2b's `run_state`) — one piece of evidence for the run's state, never read as it |
| `said` | run | state | — | what the run says beside its numbers: why it holds no step here; a step still being computed or stopped inside, which is not among the steps; forces it does not compute |
| `held` | run, atom | raw | 1 | **flag**: whether the run's output says it holds the atom fixed |
| `applied_offset_ang` | run, xyz | given | angstrom | the shift molbuilder applied to the structure when it prepared the run: the structure plus this offset is where the first stage starts, and the deck already holds it; a later stage starts where the one before ended; NaN where the deck records none |
| `cell_ang` | run, cell_vector, xyz | given | angstrom | the cell the run ended in, a row per lattice vector: the output's own, else the box its deck placed the atoms in, which on an isolated axis is no lattice; NaN for none |
| `axis_kind` | run, cell_vector | given | — | each lattice vector's periodicity — `periodic`, `isolated` or `transport` — as the run's structure states it |

#### `/steps` — every step, run after run

*Axes* `step`, `atom`, `xyz`, `voigt` · *Labels* `element`,
`user_atom_index`, `engine_atom_index` (atom); `run_of_step` (step) ·
`atoms_listed_by` `user_index`, `atom_index_base` `0`

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `step` | step | coordinate | 1 | a step, from 0, run after run: each geometry step a run finished, and the final geometry a SIESTA relaxation ends on |
| `voigt` | voigt | coordinate | — | a stress component: `xx`, `yy`, `zz`, `yz`, `xz`, `xy`, SIESTA's order |
| `element` | atom | given | — | **label**: the atom's chemical symbol, in the user order |
| `run_of_step` | step | given | — | **label**: the run the step is of, as `/runs` `run` names it |
| `position_ang` | step, atom, xyz | raw | angstrom | each atom's position, the coordinates the engine ran, in the user order — they hold the move `/runs` `applied_offset_ang` states |
| `force_ev_per_ang` | step, atom, xyz | raw | eV/angstrom | the force on each atom, in the user order; NaN where the step states none |
| `total_energy_ev` | step | raw | eV | the step's total energy: SIESTA's E_KS — its output prints it to 0.0001 eV, its `.MD.nc` history holds the steps between in full — or PySCF's SCF total energy; NaN where the step states none, as a SIESTA relaxation's last row, the final geometry it wrote |
| `max_force_ev_per_ang` | step | derived | eV/angstrom | the largest absolute Cartesian force component on any atom; NaN where the step states no force |
| `max_force_free_ev_per_ang` | step | derived | eV/angstrom | the same over the atoms the run moved — what a relaxation's tolerance tests; NaN where the step states no force or the run holds every atom |
| `hirshfeld_charge_e` · `voronoi_charge_e` | step, atom | raw | e | each atom's Hirshfeld, Voronoi charge: its valence charge less the electrons the partition gives it — positive where electrons left it — in the user order; NaN where the run printed none |
| `stress_kbar` | step, voigt | raw | kbar | the step's stress tensor, as the run printed it; NaN where it printed none |

#### `/steps/scf` — each step's SCF

*Axes* `step`, `scf_cycle` (9.0.4) · *Labels* `run_of_step` (step) — so the
group read alone is whole.

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `step` · `run_of_step` | step | coordinate · given | 1 · — | the step, and the run it is of — as `/steps` states them |
| `scf_cycle` | scf_cycle | coordinate | 1 | 9.0.4 — the step's own rows |
| `scf_cycles` | step | | | how many SCF rows each step holds — 9.0.6; `−1` for a step that ran none, a SIESTA relaxation's final geometry |
| the engine's SCF columns | step, scf_cycle | | | each step's SCF rows — 9.0.6 |

---

### 9.6 `<label>.TBT.digest.nc` — the digest of a TBtrans data file

A transmission point's TBtrans data file `<label>.TBT.nc`, read once and kept
beside it: the device's DOS per orbital averaged over the k-points, what the
data file states of its geometry and its electrodes, and TBtrans's own
k-averaged quantities from its text files — one spin channel's, the data
file's. Written by the SIESTA family's parser of that file (`tbtrans-nc`) when
its DOS per orbital is read — on a person's word, or by `summarize task`; a
polarized point's two are `.TBT_UP.digest.nc` and `.TBT_DN.digest.nc`. Schema
`molbuilder/tbt-digest@5`; one of another version, or of another version of
its data file, is out of date and read again. **Listed by engine index** —
TBtrans's geometry, TranSIESTA's order. The science:
[`model/parse.md`](?doc=model/parse.md) § 5e; what the transport file takes
from it, 9.1's `dos_region_per_ev` and `dos_per_orbital_files`.

#### `/`

*Axes* `energy_ev`, `device_orbital`, `atom`, `atom_bound`, `xyz`,
`cell_vector`, `reciprocal_vector` (9.0.4), `kpoint`, `lead`, `device_atom`,
`eigenchannel` · *Labels* `device_orbital_atom` (device_orbital); `element`,
`user_atom_index`, `engine_atom_index` (atom)

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `energy_ev` | energy_ev | coordinate | eV | 9.0.4 — TBtrans's energies at the data file's full precision, ascending — *from `<label>.TBT.nc`* |
| `device_orbital` | device_orbital | coordinate | 1 | an orbital of TBtrans's device region, by its index in the geometry, from 0 — one DOS column each, in sisl's sorted order |
| `device_orbital_atom` | device_orbital | raw | 1 | **label**, **atom indices**: the atom each device orbital sits on, by engine index |
| `atom_bound` | atom_bound | coordinate | 1 | the axis `first_orbital` runs over: one entry per atom and one past the last — atom *i*'s orbitals are `first_orbital[i]` up to `first_orbital[i+1]` − 1 |
| `first_orbital` | atom_bound | raw | 1 | the geometry's first orbital of each atom, from 0, and one past the last orbital — *from `<label>.TBT.nc`* |
| `device_atom` | device_atom | coordinate | 1 | **atom indices**: the atoms of TBtrans's device region, by engine index — *from `<label>.TBT.nc`* |
| `kpoint` | kpoint | coordinate | 1 | a k-point the reading averaged over, from 0, in the data file's order |
| `kpoint_reduced` | kpoint, reciprocal_vector | raw | 1 | each k-point, as fractions of the reciprocal vectors b1, b2, b3 — *from `<label>.TBT.nc`* |
| `kpoint_weight` | kpoint | raw | 1 | each k-point's weight, the data file's own; they sum to 1 — *from `<label>.TBT.nc`* |
| `lead` | lead | coordinate | — | 9.0.4 — as the deck's `TS.Elecs` block names them — *from `<label>.TBT.nc`* |
| `lead_mu_ev` | lead | raw | eV | each lead's chemical potential, on `energy_ev`'s scale — *from `<label>.TBT.nc`* |
| `lead_kt_ev` | lead | raw | eV | each lead's electronic temperature, k_BT of its Fermi distribution — *from `<label>.TBT.nc`* |
| `device_eta_ev` | — | raw | eV | η, the imaginary part added to the energy in the device's Green's function — *from `<label>.TBT.nc`* |
| `position_ang` | atom, xyz | raw | angstrom | each atom's position — *from `<label>.TBT.nc`* |
| `cell_ang` | cell_vector, xyz | raw | angstrom | the cell's three lattice vectors, one a row — *from `<label>.TBT.nc`* |
| `element` | atom | raw | — | **label**: each atom's element — which the data file does not state — read from the Hamiltonian TBtrans read, where it is there and is this geometry; absent otherwise (a point that shares a finished point's energies holds that point's in its `shared/` folder, which has no Hamiltonian) — *from `<label>.TS.HSX`* |
| `orbital_dos_per_ev` | energy_ev, device_orbital | derived | 1/eV | the device's DOS per device orbital, averaged over the k-points: each k-point's DOS times its weight `kpoint_weight`, summed in double precision, kept in TBtrans's single; absent where the data file holds no DOS — *from `<label>.TBT.nc`* |
| *TBtrans's own k-averages, each where its text file is there*: | | | | |
| `transmission` | energy_ev | raw | 1 | the k-averaged transmission, as TBtrans printed it — *from `<label>.TBT.AVTRANS_L-R`* |
| `dos_total_per_ev` | energy_ev | raw | 1/eV | the device's k-averaged DOS — *from `<label>.TBT.AVDOS`* |
| `eigenchannel` | eigenchannel | coordinate | 1 | 9.0.4 |
| `eigenchannel_transmission` | eigenchannel, energy_ev | raw | 1 | each eigenchannel's k-averaged transmission — *from `<label>.TBT.AVTEIG_L-R`* |
| `lead_spectral_dos_per_ev` | lead, energy_ev | raw | 1/eV | each lead's spectral DOS: the device's DOS of the states coming in from that lead, k-averaged by TBtrans. TBtrans writes it for every lead but the last; the last lead's row is the fill (`TBT.DOS.A.All` not set) — *from `<label>.TBT.AVADOS_<lead>`* |
| `lead_bulk_dos_per_ev` | lead, energy_ev | raw | 1/eV | each lead's k-averaged bulk DOS — *from `<label>.TBT.AVBDOS_<lead>`* |

Each value is the data file's channel's (`channel`), with no spin factor
(`spin`); the text files' names carry the channel's tag (`TBT`, `TBT_UP`,
`TBT_DN`).

| attribute | what it says |
|---|---|
| `title` · `schema` · `molbuilder_version` · `source` · `Conventions` · `unit_meanings` | 9.0.1 — no `engine_version`, no `label`; `source` *derived from* each file its variables were read from |
| `atoms_listed_by` · `atom_index_base` · `atom_index_why` | 9.0.3: `engine_index`, `0`; a data file no run of ours holds has no user index, and `atom_index_why` says so |
| `data_file` | the TBtrans data file read (`<label>.TBT.nc`) |
| `data_file_size` · `data_file_mtime_ns` | the version of the data file this is a reading of: its size in bytes and its modification time in ns, as text |
| `data_file_<attribute>` — `data_file_source` · `data_file_date` · `data_file_gamma` | each attribute the data file states of itself, copied with the prefix: TBtrans writes `source` (the program, `TBtrans`), `date` (the day it wrote the file) and `Gamma` (`true` / `false`, TBtrans's own); molbuilder reads none of them |
| `channel` | the data file's spin channel: `unpolarized`, or `up` / `down` for a polarized point's `TBT_UP` / `TBT_DN` |
| `spin` | in words: TBtrans's T and DOS carry no spin factor — a non-polarized run's are each spin's, up = down; a polarized run's are this file's channel alone |
| `energies_held` | in words: the energies this data file holds are its run's own; a point that shares energies with a finished one holds the others in its `shared/` folder, beside their own digest |
| `orbital_types` | in words: the data file does not state each orbital's type — the device run's `<label>.ORB_INDX` names its l and m, in the same order |

### 9.7 `<label>.<chart>.nc` — what one chart draws

What one chart on the Results page drew, as it drew it (§ 5b;
[`web/results.md`](?doc=web/results.md) § 1.2). Schema
`molbuilder/chart-data@1`. Written only by an export, never into the
calculation. Its words are the chart table's (`data/chart_table.toml`): a
tag's `y` and `x` are the variables below, a mark's a variable on the root.

#### `/` — the file's own statement

| attribute | what it says |
|---|---|
| `title` · `schema` · `molbuilder_version` · `source` · `Conventions` · `unit_meanings` | 9.0.1 — `source` says the chart it was drawn on and the file it was drawn from |
| `label` | the calculation's label |
| `chart` | the chart's name in the chart table |
| `shown` | the file or folder the chart was drawn from, below the calculation |
| `chosen` | **record**: what the person had chosen that the chart is of — the transport charts' `frame`, `voltage_v`, `frames`, a convergence chart's `stage`; the trajectory's SCF charts' `step_index`; the spectrum's `fwhm_cm1`, `display_floor_percent` and the views the page shows (`infrared`: `direction`, in the words the view names it by — `direction_words`, *z* or *(0.707, 0.707, 0)*, `""` for a free molecule — and `partition`; `raman`: `excitation_nm` — `laser_nm` in a chart written before the release that renames it, a record kept as written — `broaden_ev` and its `direction` in those words; [`web/spectra.md`](?doc=web/spectra.md) § 3.2); the levels' `mode`; the thermochemistry's `regime` and its parts' `temperature_k`; the bench's `setting` and `grouped_by` |

| name | over | kind | units | what it is |
|---|---|---|---|---|
| each mark's `name` | — | its `kind` | its `units` | a threshold line the chart drew: its value — `force_tolerance_ev_per_ang`, an SCF residual's tolerance (below) |

#### `/<y>` — every curve of one tag, the group named by the tag's `y`

*Axes* `curve`, `curve_point` · *Labels* `curve_name` (curve)

| name | over | kind | units | what it is |
|---|---|---|---|---|
| `curve` | curve | coordinate | 1 | a curve, from 0, in the order the chart drew it |
| `curve_point` | curve_point | coordinate | 1 | a curve's point, from 0 |
| `curve_name` | curve | given | — | **label**: the curve's legend name, as the chart showed it |
| `curve_hidden` | curve | state | 1 | **flag**: whether the legend hid the curve |
| the tag's `x` | curve, curve_point | given | its units | the values the curve runs along; the fill past its last point |
| the tag's `y` | curve, curve_point | its kind | its units | the curve's values, as drawn; the fill past its last point |

#### The charts and their tags

Each chart's `tags` and `marks`, as the table lists them; a curve's
variable, where a file declares it, is that file's — its words in its own
entry.

| chart | what it shows | its tags · marks |
|---|---|---|
| `total-energy` | the energy at each geometry step of the run shown | `total_energy` |
| `max-force` | the largest force at each geometry step, and the run's tolerance | `max_force`, `max_force_free` · `force_tolerance` |
| `scf-energy` | an SCF's energy at each cycle — a step's, a stage's, or each run of a frame set | `scf_energy` |
| `scf-residuals` | an SCF's residuals at each cycle, and their tolerances | `dDmax`, `dHmax`, `dq`, `delta_E`, `gnorm` — each a curve and a mark |
| `transmission` | the transmission T(E) of the points drawn | `transmission`, `transmission_by_spin`, `transmission_total`, `average_transmission`, `eigenchannel_transmission` |
| `dos` | the density of states of the points drawn | `dos_total`, `dos_total_by_spin`, `dos_region`, `lead_spectral_dos`, `lead_bulk_dos`, `pdos` |
| `iv` | the current against the bias | `current`, `iv_current`, `iv_current_by_spin` |
| `spectrum` | a vibration's Raman and IR spectrum — each lane's bands and its broadened curve | `raman_strength`, `raman_curve`, `ir_intensity`, `ir_curve` |
| `levels` | a mode's frontier orbitals at the nodes of its state the probe computed at | `mo_energy` |
| `thermo` | the thermochemistry over temperature | `thermo_g`, `thermo_h`, `thermo_ts` |
| `thermo-parts` | the thermochemistry's parts at one temperature | `thermo_part` |
| `bench` | a benchmark sweep's trials: the time per SCF iteration, the memory peaks, how busy the CPU and the GPU were | `s_per_iter`, `mem_peak_gb`, `gpu_vram_peak_gb`, `cpu_mean_pct`, `gpu_sm_mean_pct` |
| `run-load` | a run's load over its time: how busy its CPU and each GPU were, its memory and each GPU's, and the time each SCF iteration took | `load_cpu`, `load_gpu_compute`, `load_gpu_bandwidth`, `load_memory`, `load_gpu_memory`, `load_scf_iteration` · `load_memory_limit`, `load_node_memory` |

| tag | `y` — the group's name | whose | `x` |
|---|---|---|---|
| `total_energy` | `total_energy_ev` | the steps file's (9.5, `/steps`) | `step_index` (1): the geometry step's number in the run's output, as the chart counts it |
| `max_force` · `max_force_free` | `stated_max_force_ev_per_ang` · `stated_max_force_free_ev_per_ang` | the chart's: raw, eV/angstrom — the largest force over every atom, over the atoms the run moved, **as the engine states it**: SIESTA's `Max` line, its largest Cartesian component (`Max … constrained`); a PySCF run's largest per-atom magnitude — the run's reader's figure, so not the steps file's `max_force_ev_per_ang`, the component recomputed from the forces — *from the run's own output* | `step_index` |
| `scf_energy` · `dDmax` · `dHmax` · `gnorm` | `scf_energy_ev` · `scf_ddmax` · `scf_dhmax_ev` · `scf_gnorm_ev` | the calculation's engine's SCF columns (9.0.6) | `scf_iscf`, the engine's column (9.0.6) |
| `dq` | `scf_dq_abs_e` | the chart's: derived, e — \|dQ\| of a TranSIESTA NEGF row, as the log axis draws it | `scf_iscf` |
| `delta_E` | `scf_delta_e_abs_ev` | the chart's: derived, eV — \|dE\|, as the log axis draws it | `scf_iscf` |
| `transmission` · `transmission_by_spin` · `average_transmission` · `eigenchannel_transmission` | the same names | the transport file's (9.1) | `energy_ev`, its axis's row (§ 2a) |
| `transmission_total` | `transmission_total` | the chart's: derived, 1 — T↑ + T↓, a polarized point's two channels summed | `energy_ev` |
| `dos_total` · `dos_total_by_spin` · `dos_region` · `lead_spectral_dos` · `lead_bulk_dos` | `dos_total_per_ev` · `dos_total_by_spin_per_ev` · `dos_region_per_ev` · `lead_spectral_dos_per_ev` · `lead_bulk_dos_per_ev` | the transport file's (9.1) | `energy_ev` |
| `pdos` | `pdos_per_ev` | the chart's: derived, 1/eV — the DOS projected on the orbitals the person chose (`postprocess.pdos`), a curve each selection; a polarized point's two channels summed | `energy_ev` |
| `current` | `current_a` | the transport file's (9.1) | `bias_v`, the transport file's |
| `iv_current` · `iv_current_by_spin` | `iv_current_a` · `iv_current_by_spin_a` — computed from T(E, 0) under the low-bias approximation; each spin's, TBtrans's printed figure or the JSON result's own integral as `iv_current_by_spin_a` says, on either treatment | the transport file's (9.1) | `iv_bias_v`, the transport file's |
| `raman_strength` · `ir_intensity` | `raman_strength_ang4_per_amu` · `ir_intensity_relative_percent` | the chart's: derived — a mode's band as drawn in its *lane* (the chart's stacked panel for that channel): SIESTA's Raman strength at the laser named (in the root's `chosen`) or PySCF's activity, Å⁴/amu; the IR intensity — the infrared view's or the result's own km/mol — as a percentage of the lane's strongest real band; a gap where no band is drawn — under the display floor (the chart's *Hide bands below* share), in a channel that holds no band ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6), or with no value | `frequency_cm1`, the vibration file's (9.2) |
| `raman_curve` · `ir_curve` | `raman_curve_ang4_per_amu` · `ir_curve_relative_percent` | the chart's: derived — the lane's broadened curve, a Lorentzian of each real band drawn (its height the band's, its full width at half maximum the broadening chosen), summed; an imaginary mode's band is drawn (in red, at its negative frequency) but left out of the summed curve | `curve_frequency_cm1` (cm-1): a point of the curve |
| `mo_energy` | `mo_energy_ev` | the chart's: derived, eV — the probe's orbital energies at the nodes of the mode's state, a curve each orbital of the window, named by its place beside the HOMO and LUMO | `mode_coordinate_amu12_ang` (amu^1/2 angstrom): the nodes, ascending |
| `thermo_g` · `thermo_h` · `thermo_ts` | `free_energy_above_electronic_kcal_per_mol` · `enthalpy_above_electronic_kcal_per_mol` · `temperature_times_entropy_kcal_per_mol` | the chart's: derived, kcal/mol — G − E_elec (F_vib), H − E_elec (ZPE + U_vib) and T·S (T·S_vib) from the vibration file's grid | `temperature_k`, the vibration file's (9.2) |
| `thermo_part` | `part_kcal_per_mol` | the chart's: derived, kcal/mol — each part at the grid temperature nearest the headline one: ZPE, U_vib, trans + rot + pV (what is left of H − E_elec), −T·S, G − E_elec (F_vib) | `thermo_part` (labels): the parts' names |
| `s_per_iter` · `cpu_mean_pct` · `gpu_sm_mean_pct` | `scf_iteration_time_s` · `cpu_busy_percent` · `gpu_busy_percent` | the chart's: derived — each trial's mean seconds per SCF iteration, and its mean CPU and GPU use in %, molbuilder's from the run's SCF timing and its utilisation log | `bench_setting` (labels): the trial's value of the setting the sweep varies |
| `load_cpu` · `load_gpu_compute` · `load_gpu_bandwidth` · `load_memory` · `load_gpu_memory` | `cpu_percent` · `gpu_compute_percent` · `gpu_memory_bandwidth_percent` · `memory_gb` · `gpu_memory_gb` | the chart's: raw — the run's utilisation samples (`util.csv`), each held until the next; a GPU's curve one per GPU | `monitored_elapsed_s` (s): seconds since the run's monitor wrote its first sample, drawn in hours |
| `load_scf_iteration` | `scf_iteration_s` | the chart's: derived — each SCF iteration's seconds at the moment it ended, by the rule its mean is taken by | `monitored_elapsed_s` |
| `mem_peak_gb` · `gpu_vram_peak_gb` | `memory_peak_gb` · `gpu_memory_peak_gb` | the chart's: raw, GB — each trial's memory and GPU memory peaks, *from its utilisation log* | `bench_setting` |

| mark | name | whose |
|---|---|---|
| `force_tolerance` | `force_tolerance_ev_per_ang` | the steps file's (9.5, `/runs`) |
| `load_memory_limit` · `load_node_memory` | `memory_limit_gb` · `node_memory_gb` | the chart's: raw — the job's memory limit, as the monitor states it; the node's memory, for a run here, whose monitor states no limit |
| `dDmax` · `dHmax` · `dq` · `delta_E` · `gnorm` | `scf_ddmax_tolerance` (1) · `scf_dhmax_tolerance_ev` · `scf_dq_tolerance_e` · `scf_delta_e_tolerance_ev` · `scf_gnorm_tolerance_ev` | the chart's: raw — the tolerance the SCF on screen had to reach, *from the run's stated SCF criteria* |

A curve's legend name says which point, spin, region, lead or channel it
is. **A variable from a file keeps that file's statement whole** — its words
and its source; a word that names another of that file's variables
(`current_from`, `iv_computed`) is read in that file (9.1).

