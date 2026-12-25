# The data model — overview

**Role:** overview
**Domain:** model
**Companions:** [`architecture.md`](?doc=architecture.md) § 3 (where the model
sits in the L1/L2/L3 layering);
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1 (the
persisted-artifacts registry), § 6.2 (the config↔scheduler parameter
vocabulary), § 6.3 (identifiers and paths).

The **model** is molbuilder's data layer: the pure data objects (L1), how they
persist, and how files are read back into them (the parse stack and the
sidecars are L2, [`architecture.md`](?doc=architecture.md) § 3). Everything else (engines, execution, the
web front end) builds on these. Start here, then open the doc for the piece
you're working on.

---

## 1. The map — start here

```mermaid
flowchart TD
    O["model/overview.md<br/>(you are here)"]
    subgraph STRUCT["The Structure aspect"]
        S["structure.md — the object, codec, file doors"]
        P["structure-periodicity.md"]
        A["structure-annotations.md"]
        M["structure-molstruct.md"]
        S --- P
        S --- A
        S --- M
    end
    C["chemistry.md"]
    PA["parse.md"]
    DF["datafiles.md"]
    AI["atom-index.md"]
    O --> STRUCT
    O --> C
    O --> PA
    O --> DF
    O --> AI
```

| Doc | What it covers | Open it when you… |
|---|---|---|
| [`model/structure.md`](?doc=model/structure.md) | The `Structure` object — the one object every part of molbuilder passes a structure in; its serialization codec (`to_dict`/`from_dict`/`to_wire`), geometry I/O, the paired-file door, and the JS load/save doors. **The master of the Structure aspect.** | touch the core object, save/load, or the wire shape |
| [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) | Per-axis box behaviour: `cell`, `engine_offset`, `axis_kind`, derived `pbc`, `vacuum`; `resolve_cell` and the one placement rule every engine is handed through (`cell.to_engine`, § 6.0). | work on cells, vacuum, transport axes, or the FDF cell |
| [`model/structure-annotations.md`](?doc=model/structure-annotations.md) | The per-atom channel model (`tag`/`flag`/`value`), the ONE label store with reserved labels in it, persistence, engine translation, and the region-label vocabulary. | add per-atom metadata, regions, or a selection filter |
| [`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) | The `.molstruct.json` save file: envelope, schema versioning, the codec, and the `.xyz`↔sidecar pairing rule. | change what a saved structure carries, or the sidecar format |
| [`model/chemistry.md`](?doc=model/chemistry.md) | Chemistry helpers on a `Structure`: the phosphate charge rule (the electronic state's charge step), protonation, `add_hydrogens`, clash relief, dipole (the charge and spin a calculation carries → [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2a). | resolve charge, add hydrogens, or clean up geometry |
| [`model/parse.md`](?doc=model/parse.md) | The unified read stack: one ABC (`FileParser`), the `ParseResult` hierarchy, the registry, and how to add a parser. | read a file/dir/text body into typed data, or add a parser |
| [`model/datafiles.md`](?doc=model/datafiles.md) | The data-file framework: every NetCDF file molbuilder keeps its results in — the variable record (`ncdata.Var`), the one writer, the one reading door (`ncdata.reading`), the tables (`ncdata.as_tables`), the export, the one import (`molbuilder.postprocess`), and the catalogue of every name a data file holds (§ 9). | write or read a results data file (`.nc`), add a data file, or look up what a group or variable in one is |
| [`model/atom-index.md`](?doc=model/atom-index.md) | The atom-index convention: an index from 0 in code, files and messages, a number from 1 on the UI's display, an engine's own numbering; the sorted copy an engine runs and its order record; the invariants I1–I9 and the one API across the orders; the atom index map every file holding atoms states (F1–F7). | count, order or translate an atom index, write a file that holds atoms, or read one in the right order |

---

## 2. The atom-index convention

The one rule that cuts across all of these, and into the engines and the web
UI — how atoms and frames are counted and ordered in code, files, messages,
display and engines — is its own contract:
[`model/atom-index.md`](?doc=model/atom-index.md).

---

## 3. The rest of the shared vocabulary lives in `execution/`

The project's words are indexed in [`README.md`](?doc=README.md), *Words this
repository uses in a specific way*, each with the one section that defines it;
the science terms are [`science/overview.md`](?doc=science/overview.md) § 8.

The model owns the atom-index convention ([`model/atom-index.md`](?doc=model/atom-index.md)) and the structure-metadata
serialization contract ([`model/structure.md`](?doc=model/structure.md) § 2.2). The **other** cross-system
vocabulary — the config↔scheduler parameter names (`mpi_np`/`cpus_per_task`/
`time`/`mem`/…), run identifiers and paths (`SystemLabel`, restart files,
stage and run directories (`run-<n>/`, `attempt` in the code), SLURM job names), and the full
persisted-artifacts registry
(`job-set.json`, `task.json`, `job-request.json`, `<label>.template.toml`, `environment.json`,
`run.json`, checkpoint files, …) — is
an **execution** concern and lives in
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6. This
overview points there rather than duplicating it.
