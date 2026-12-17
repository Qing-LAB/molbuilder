# `molbuilder/data/` — fundamental physical / chemical data

This directory holds **fundamental data** that the molbuilder code reads at
import time but is otherwise treated as immutable input.  Keeping it here
rather than in the source modules has two purposes:

1. **Auditable provenance.**  Every value is cited in this README; reviewers
   can check the entry against the cited source without reading code.
2. **One place.**  Each file is read here and nowhere else
   (`molbuilder.data_dir`; `execution/architecture.md` A10, A11).  A value of
   your own is not an edit of a shared table: a lattice constant measured in
   your own setup is read from your run (`POST
   /api/modify/lattice-from-run`), and a report card layout's copy lives in
   the config dir (`report-cards.json` below).

Each file in this directory is paired with a section below that lists every
value, its source, and any caveats.  When you add or change a value, update
this README in the same commit.

---

## `catalogue.template.toml` — the parameter catalogue

**The master list of every parameter both engines declare**, in the template
format ([`engines/template.md`](../../docs/engines/template.md)). 137 items:
91 apply to SIESTA, 63 to PySCF, 17 to both.

**It sits here because it is data, and because it is not one engine's.** The
per-engine `warm-files.toml` files live inside `siesta/` and `pyscf/`; this one
spans both, so it belongs in the shared directory beside the other tables a
reviewer can check without reading code.

**Why it exists.** The direction of flow is **template → per-engine config →
that engine's input file** ([`template.md`](../../docs/engines/template.md)
§ 2.1). A parameter is *defined* here; a config class only *carries* it on the
way out, so two engines' items share one file and enriching the catalogue
needs no Python.

**Values here are DEFAULTS.** A calculation carries its own template with its
own values; this is what one starts from.

**Editing it.** It is TOML precisely so a person can. `read_template` refuses a
file that breaks § 3's required keys and names what is missing, so a bad edit
fails loudly at the next `prep` rather than silently producing a different
calculation.

---

## Files

| File | Schema | Read by | Status |
|---|---|---|---|
| `fcc_lattice.json` | v3 | `molbuilder.modify.load_fcc_lattice_full` — `fcc_elements`, the metals the slab builder makes, is its keys (and `_load_fcc_lattice`, the default reference — `LATTICE_REFERENCES`'s first — `add_slab`'s constant when none is stated) | live |
| `contact_distance.json` | — | `molbuilder.modify.contact_distances` — served beside every structure (`web/blueprints/_shared.structure_answer`), the reference a two-atom measurement on the MolView panel is read against (`web/molview.md` § 11.6) | live |
| `catalogue.template.toml` | `molbuilder/template@3` | `molbuilder.template.read_catalogue`, through `catalogue()` | the parameter catalogue |
| `jupyter.toml` | `molbuilder/jupyter@1` | `molbuilder.jupyter.load_rules` | the framed notebook's settings |
| `report-cards.json` | `molbuilder/report-cards@1` | `molbuilder.report_cards.load` — and the monitor beside a job, from its bundle | the chat card's layout per receiver. Its override is `<config dir>/report-cards.json`: the config dir travels with the monitor (`run-reports.md` § 4.1c) |
| `chart_table.toml` | — (a rule table) | `molbuilder.chartdata.table` | what each chart on the Results page draws, as a data file holds it (`model/datafiles.md` § 5b, § 9.7) |
| `kind_table.toml` | — (a rule table) | `molbuilder.kind_table` | the calculation kinds: each one's stages, parts and words (`execution/architecture.md` § 3.3) |
| `engine_table.toml` | — (a rule table) | `molbuilder.engine_table` | the engines: what each computes in, its words, its config class (§ 3.3) |
| `gpu_double_precision.toml` | — (a measured table) | `molbuilder.envs.builds.double_precision_share`, asked by `preflight` | each compute capability's double- against single-precision throughput, for the GPU SIESTA build's note (`ops/installation.md` § 6) |
| `item_history.toml` | — (a rule table) | `molbuilder.template.item_history` | every template item a release renamed or retired (`execution/job-contracts.md` § 6.1b) |
| `jupyter_server_config.py` | — (executed Python) | **nothing imports it** — `molbuilder.jupyter.prepare_lab_home` COPIES it into the Lab home at every notebook start | the framed Lab's server settings, copied |

> **Not all of these are "fundamental physical data", and that is deliberate.**
> This directory is also where molbuilder keeps the authored RULE TABLES it ships
> (`catalogue.template.toml`, `jupyter.toml`, `chart_table.toml`, `kind_table.toml`,
> `engine_table.toml`, `item_history.toml`) and one file of real Python that
> is copied rather than imported — `jupyter_server_config.py` subclasses a
> jupyter-server class the host env does not have, so it must never be
> importable, and a directory with no `__init__.py` is what guarantees that.
> All are carried into a wheel by `pyproject.toml`'s `data/*.toml` and
> `data/*.py`.

---

## `fcc_lattice.json`

Lattice constants of the FCC metals supported by the Modify-tab
slab builder (`molbuilder.modify.add_slab`).  The list is
**closed** at six entries — only the canonical metal-electrode materials
used in single-molecule junction / NEGF transport DFT work.  Adding a
new entry here is intentionally a deliberate act, not a casual
convenience.

| Symbol | Element  | `a_experimental` / Å (298 K) | `a_pbe` / Å | Crystal system |
|--------|----------|------------------------------|-------------|----------------|
| Au | Gold      | 4.0782 | 4.157 | FCC |
| Ag | Silver    | 4.0853 | 4.149 | FCC |
| Cu | Copper    | 3.6149 | 3.631 | FCC |
| Ni | Nickel    | 3.5240 | 3.518 | FCC |
| Pt | Platinum  | 3.9242 | 3.970 | FCC |
| Pd | Palladium | 3.8907 | 3.942 | FCC |

The experimental column is Wyckoff's; the PBE column is Zhang et al.'s
(2018). Both are entries of `docs/science/references.bib` (`Wyckoff1963`,
`Zhang2018`).

### The experimental column

> **R. W. G. Wyckoff**, *Crystal Structures*, 2nd edition,
> volume 1 (Interscience, New York, 1963), p. 10 — "The structures of the
> elements: Cubic close-packing, A1 type."

Wyckoff is the textbook source for room-temperature (~298 K, atmospheric
pressure) experimental lattice constants of the elemental metals;
research-code lattice tables (ASE, GULP, VASP examples, …) generally
trace back to it.

Cross-checked against:

* **CRC Handbook of Chemistry and Physics**, 95th edition (CRC Press,
  Boca Raton, 2014), Table "Properties of the Elements" → "Lattice
  parameters of the elements."  Agreement is to within the last cited
  decimal in every case.
* **ASE's `ase.data.reference_states`** — same source (Wyckoff), but
  rounded to 3 decimal places.  Our values keep the 4th decimal where
  Wyckoff's table provides it.

### The PBE column

> **G.-X. Zhang, A. M. Reilly, A. Tkatchenko and M. Scheffler**,
> *Performance of various density-functional approximations for cohesive
> properties of 64 bulk solids*, New J. Phys. **20**, 063020 (2018),
> doi:10.1088/1367-2630/aac7f0 — supplementary Table II, the PBE column
> without the zero-point correction.

All-electron (FHI-aims, tight settings, tier-2 basis sets), scalar-relativistic
(scaled ZORA), from a third-order Birch–Murnaghan fit; nickel is computed
**ferromagnetic**, its ground state, so the value is a spin-polarized
calculation's. The paper is open access, so every number can be checked against
it.

Cross-checked against **Csonka et al.** [`Csonka2009`], Phys. Rev. B **79**, 155107 (2009),
Table II (all-electron, BAND), for the three metals it computes: Cu 3.628,
Pd 3.942, Ag 4.147 — within 0.004 Å, the spread between two all-electron codes
for the same functional.

### When to state your own

These are literature values — a room-temperature measurement and a PBE
calculation at zero temperature.  State your own value for the slab you build
(`lattice_constant=` to `add_slab`, or the Modify tab's value), never an edit of
this shared file, when:

* You want a strained-lattice slab (epitaxial growth on a different
  substrate).
* You want a non-room-temperature value (low-T transport experiments).
* You want the *DFT-equilibrium* lattice constant for your specific
  XC functional and setup.  The PBE column is one code's answer, and it
  differs from the measured one by up to 2 % here (gold +1.9 %, nickel
  −0.2 %); your basis and pseudopotentials move it again.  If you optimise
  the slab cell self-consistently in your production run, use that value.  **Do not put it here** — that is the
  mistake v3 undid: it is a fact about one run, and this file is shared
  by every project.  The Modify tab reads it from the run's own result.

The temperature the published experimental values were measured at lives
in `_sources.experimental.temperature_K`; the PBE column is a
zero-temperature calculation and carries no temperature of its own.

### Schema (v3)

```json
{
    "_format":  "molbuilder.data.fcc_lattice v3",
    "_units":   { "a": "angstrom" },
    "_sources": { "experimental": {...}, "pbe": {...} },
    "metals":   {
        "<symbol>": {
            "a_experimental": <float>,
            "a_pbe":          <float>,
            "system": "fcc", "name": "<full name>"
        }
    }
}
```

**Two references per metal, and they are both from the literature** —
that is what a shared table is for. `a_experimental` is Wyckoff's
room-temperature measurement; `a_pbe` is the all-electron PBE value.
Which one to use is a question about your calculation, not about this
file: match the one your run was built with.

Adding a new entry: add the two values, `system` and `name`, append a
citation line in the table above, and add a paragraph explaining why the
entry was added.

#### What v3 removed, and where it went (2026-08-30)

v2 carried a third column, `a_pbe_siesta_psml` — "the lattice constant
**your** SIESTA and **your** pseudopotential produce". It was `null` for
all six metals, and **nothing in molbuilder could ever write it**: its
only home was this packaged file and a person's copy of it, so
the "Your bulk run" control that read it greyed itself out — correctly —
from the day it shipped.

The shape was wrong, not just the value. A lattice constant measured in
your own setup belongs to **one optimisation run**, not to a table every
project on the machine shares. So it is read from that run's result
instead: point the Modify tab at a relaxed bulk `.xyz` or `.XV` and it
measures the nearest-neighbour distance and reports
`a = √2 · d`, along with what looks wrong (`POST
/api/modify/lattice-from-run`).

**The loader reads v3 alone**, the shape this file has: a table that is
not v3, or does not read, is refused with its path.

---

## `chart_table.toml` — what each chart draws, as a data file holds it

**An authored rule table, like `catalogue.template.toml`: no measured value
in it.** Each chart that exports (`[charts.<chart>]`: its words, the curves
and thresholds it may draw), what curves run along (`[xs.<x>]`), and each
kind of curve or threshold line a page tags (`[tags.<tag>]`) — a variable a
data file declares, named there, or, where none does, the variable stated
whole. The page puts a tag on what it draws and names nothing else;
`chartdata` reads the table once, checks every name and unit against the
data-file rules as it loads, and lays a chart's drawn data out by it
(`model/datafiles.md` § 5b, § 9.7). A new chart or curve is a row here and
its row in § 9.7, in the same change.

---

## `gpu_double_precision.toml` — double against single precision, per GPU

**What it holds.** For each NVIDIA compute capability, the results per clock
cycle per multiprocessor of 32-bit (`fp32`) and 64-bit (`fp64`)
floating-point add, multiply and multiply-add. Their ratio is how fast the
card works in double precision against single precision.

**Why molbuilder reads it.** SIESTA's GPU solver works in double precision,
so on a card slow in double precision (`envs.builds.SLOW_DOUBLE_PRECISION`), a
run is unlikely to beat the CPU build. The GPU SIESTA install says
so before it builds (`envs.builds.preflight`, `ops/installation.md` § 6), and
builds all the same. A capability not listed is said nothing of.

| capability | `fp32` | `fp64` | ratio | cards (examples) |
|---|---|---|---|---|
| 7.5 | 64 | 2 | 1/32 | T4, RTX 20xx |
| 8.0 | 64 | 32 | 1/2 | A100, A30 |
| 8.6 | 128 | 2 | 1/64 | RTX 30xx, A40 |
| 8.9 | 128 | 2 | 1/64 | RTX 40xx, L40 |
| 9.0 | 128 | 64 | 1/2 | H100, H200, GH200 |
| 10.0 | 128 | 64 | 1/2 | B200 |
| 10.3 | 128 | 2 | 1/64 | B300 |
| 12.0 | 128 | 2 | 1/64 | RTX 50xx |

**Sources.** NVIDIA, *CUDA C++ Best Practices Guide* 13.5, § 12.1.1,
Table 5, "Throughput of Native Arithmetic Instructions (Number of Results per
Clock Cycle per Multiprocessor)" — the columns 7.5, 8.0, 8.6/8.9, 9.0, 10.0
and 10.3; its 12.0/12.1 cell for 64-bit is blank, and 12.0's 2 is from the
*CUDA C++ Programming Guide* 12.9.1, § 8.4.1, the same table. 12.1 is not
listed for that reason. Read 2026-12-17.

---

## Adding new data files

1. Drop the file in this directory with a clear, lower-case-snake name.
2. Document its schema and every value in this README.
3. Cite the source for every numeric value you add.
4. Update the `## Files` table at the top.
5. Wire it into the relevant Python module via a `_load_*()` helper that
   reads it at `molbuilder.data_dir()`, and nowhere else.
