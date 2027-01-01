# Stages — a named parameter set over one system, and the file that describes it

**Role:** contract
**Domain:** engines
**Companions:** [`engines/tuning.md`](?doc=engines/tuning.md) — what *values* a
stage should carry and why (this doc says what a stage *is*, never what to put in
one); [`engines/siesta.md`](?doc=engines/siesta.md) +
[`engines/pyscf.md`](?doc=engines/pyscf.md) — the emitters that render an
effective config; [`execution/run-identity.md`](?doc=execution/run-identity.md) —
the id every stage in a folder shares, and the engine parameters that decide
whether a stage continues; [`execution/job-contracts.md`](?doc=execution/job-contracts.md)
— the run directory the decks land in and the persisted-artifact registry;
[`engines/template.md`](?doc=engines/template.md) — the file the effective config
is resolved *from*, and the format every engine's parameters share;
[`archive/2026-08-19-staged-runs-implementation-plan.md`](?doc=archive/2026-08-19-staged-runs-implementation-plan.md)
— the plan this contract was built from, kept as a record; the open work is in
the one plan, [`plans/plan.md`](?doc=plans/plan.md).

The `R1`–`R3` of § 4 and `R4`–`R5` of § 7.3 are this chapter's own rules,
not README's R1–R7.

**This contract owns:** what a stage is, which fields are a stage's and which are
the shared schema's, how an effective config is formed, where a field
lands, the shape of `task.json`, and the hand-over file `task.1st.json` that
precedes it (§ 6.5a).

**Who it is for.** Developers, and anyone writing `task.json` by hand. A
person describing stages on the page starts at
[`web/task-setup.md`](?doc=web/task-setup.md). Here § 1–§ 3 say what a stage
is and which settings it may change, § 4 how a stage's settings resolve, § 5
where each setting lands, § 6 the file on disk, and § 7 what prep writes for
each stage.

---

## 1. A stage is ours, not the engine's

**No engine has a concept of a stage.** SIESTA reads a `.fdf`; PySCF runs a
`.py`. Neither knows the file it was handed is the second of three, or that
anything preceded it. The word exists only inside molbuilder:

> **A stage is a named set of setting values — the ones this step of the
> calculation changes — laid over the template, which holds everything the
> steps share.**

The template is *what the system is*. A stage is *how we are approaching it
this time*.

**Scope: one deck per stage, for every engine.** A three-stage calculation is
three decks and three jobs, whichever engine renders them. A calculation's
stages, in order, are its **ladder**
([`execution/job-system.md`](?doc=execution/job-system.md) § 1): one
calculation in stages, each a job you start once you have looked at the one
it builds on.

> **A ladder is separate decks and separate jobs for every engine** *(user,
> 2026-08-18)*; § 1.1a says why.

**A stage resolves completely at prep.** What comes out is an ordinary,
complete engine input that does not need molbuilder to be interpreted and does
not refer to a stage it follows.

Precisely: the stage name survives in the **filename**, `<label>_<NN>_<name>.fdf`, as a
label — and nothing has to interpret it to run the file. The deck's *content*
carries no stage marker at all. Anything that would require a downstream reader
to understand the word "stage" in order to act correctly is outside this
contract.

### 1.1 No engine config carries a stage list

*(user, 2026-08-07)*

**An engine config is one parameter set.** `SiestaConfig` describes a single
calculation — a mesh cutoff, a basis, one relaxation tolerance. It has no
`stages` field, and the emitter that reads it never learns the word.

The rule is **no authored stage list**: a structure `prep` derives from the
resolved description and hands to the emitter one step later is not a
declaration — it cannot disagree with the description. The test is below.

**The stage list lives in `task.json`, and nowhere else** (§ 6). It is not a
field of an engine's config, because a stage is not a property of a calculation
— it is a record of the user's intention to tune some parameters across a
sequence of them.

`Task.stages` (`molbuilder/task.py`) is the model, and it is engine-agnostic;
each engine's shipped ladder is built from its tier presets by
`jobset/ladder.py::engine_ladder`. A config holding a list of stages could not
be the single parameter set § 4 resolves to, so neither engine's config holds
one.

**The rule is about where a ladder is DECLARED**, and neither engine's config
declares one. `task.json` is the only thing anyone authors, for either
engine; `prep` resolves it into one config per stage, and a stage's config
carries THAT stage's values as ordinary flat fields — the same shape SIESTA's
per-stage settings always had.

The practical test, and the one to keep: **can a person put a value there that
the description does not say?** For a config holding a list of stages the answer
is yes, which is what makes it a second declaration. For a config holding one
value per setting it is no, because a stage's config is overwritten from the
resolved description on every render.

**The tier values are a table, not a field.** Each engine ships one —
`SIESTA_STAGE_PRESETS` and `PYSCF_STAGE_PRESETS`, both keyed by the same three
tiers and named by each engine record's `presets` — and
`jobset/ladder.py::engine_ladder` turns it into the shipped ladder; a kind
that grades other settings ships its own in its pair's record
(`SIESTA_VIBRATION_PRESETS`, the optical cutoff,
[`engines/tuning.md`](?doc=engines/tuning.md) § 4). A table of defaults is not a declaration: nothing reads it at
render time, and a description that names no tier gets no value from it.

### 1.1a Every engine: one deck and one job per stage

*(user, 2026-08-17 and 2026-08-18)*

On every engine the ladder is declared in `task.json` and runs one deck per
stage, the stages' jobs by their `group`: stages that build on each other are
separate groups, each its own job unless sent as a sequence in one
([`execution/job-request.md`](?doc=execution/job-request.md) § 3.3), and a
person looks between them. A declaration in an engine config would make a
PySCF and a SIESTA description mean different things.

**Why: a ladder exists so that somebody looks between the stages.** That is the
whole reason stages do not chain — *"a run that continues on its own can spend a
week refining a geometry you would have rejected in a minute"*
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6). Looking between
stages requires a stage to have *ended*, and a single process running every stage
ends once, at the end. Everything the workflow offers between stages — open the
next run, say which run it continues from, read what happened, redo one stage
with different numbers — is per-job machinery, and an engine whose whole ladder is
one job can reach none of it.

**It works because PySCF already has the state a stage hands to the next one.** The
two things a relaxation must carry are the geometry and the converged density, and
PySCF writes both: `<JOB>_optimized.xyz` and `<JOB>.chk`, already declared in its
warm-file vocabulary ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 4.2a)
and already read by the generated script, which prefers the optimized geometry over
the literal one and loads the checkpoint as its initial guess when it is there.
That is the same pair SIESTA carries as `.XV` and `.DM`. Nothing new has to be
invented for a stage to be able to end.

**What it costs, plainly.** Each stage starts Python again, rebuilds the molecule
and reads the checkpoint back from disk instead of keeping it in memory. That is
wrong when the stages are many and each is seconds long, where the restart would
dominate what it is measuring. It is right when a stage is a real piece of work —
which is when a ladder is worth having at all, and the case this framework is
built for.

**Five things make it work; each names the file that holds it, so the claim is
checkable.**

1. **The stage token reaches the deck's name, the engine's log and the trajectory
   log** — the same three names it suffixes for SIESTA — so two stages cannot write
   to one file. It is a render *argument*, never a config field, so the emitter
   never learns the word *stage* (`pyscf/input.py`, `spec_for(..., names=)`, the stage's names).
2. **The `JOB` literal stays unsuffixed**, exactly as `SystemLabel` does and for
   the same reason: the engine finds the previous stage's files by that name, so a
   name that changed per stage would hide them
   ([`execution/run-identity.md`](?doc=execution/run-identity.md) § 2.0a).
3. **`restart` is both engines'.** One field
   ([`execution/run-identity.md`](?doc=execution/run-identity.md) § 4 rule 3) serves both:
   `continue` by default, so a stage reads what the stage before it left, and
   `clean` when somebody says so. It expands into three declared keywords for
   SIESTA and into generated control flow for PySCF, and no shipped ladder sets
   it — a stage's position says nothing about whether there is anything to
   continue from.
4. **PySCF's warm-file declaration carries the geometry.** `<JOB>_optimized.xyz`
   joins `.chk` as `carry = "when-continuing"` (`pyscf/warm-files.toml`). The
   geometry is what a stage hands the next one and the density is the other
   half — the same pair SIESTA carries as `.XV` and `.DM`. **geomeTRIC's
   trajectory is not warm state, and is not carried** *(2026-10-01)*: geomeTRIC rewrites it from the first
   step of every run (geomeTRIC 1.1.1 `optimize.py`, `progress.write(xyzout)`
   at each step; `Molecule.write(append=False)`), so a copied one is overwritten
   before anything reads it — and each stage's carries the stage's token, which by [`execution/job-contracts.md`](?doc=execution/job-contracts.md)
   § 2.2a's rule never crosses stages. **Nor is its scratch folder**, `<prefix>.tmp`: geomeTRIC
   makes it and PySCF's engine never writes into it — it computes in memory
   and has no `read_result` — and nothing reads it back, because the decks
   ask for no Hessian (geomeTRIC 1.1.1 `engine.py` `calc`, `normal_modes.py`
   `calc_cartesian_hessian`). Neither has a row in the rules file; the
   trajectory's role is declared where it is written
   (`runfiles.ROLE_GEOM_TRAJ`), which is how its readers find it.
5. **`PySCFConfig` has no `stages` field, and its script has no loop over
   stages**: a list of stages that nothing reads would be a rival declaration.

#### What a PySCF stage varies

A `Stage` (`task.py`) carries `name` and `overrides`, and § 2 says
`overrides` may name **any field of the shared schema** except the few bound to
the whole calculation or fixed by the stage (below). So a PySCF stage is
declared exactly as a SIESTA one is:

```
Stage(name="coarse",
      overrides={"scf_conv_tol": 1e-7, "geom_gmax": 2e-3,
                 "geom_max_steps": 50})
```

*(No `restart`: the shipped ladders set none. Every stage takes the default,
`continue`, and a stage that should start over says so in its overrides,
`"overrides": {"restart": "clean"}` (§ 2) —
[`execution/run-identity.md`](?doc=execution/run-identity.md) § 4 rule 3.)*

**What that required was vocabulary, not a new shape** — a setting is only a
legal override if it is an item of the shared schema, so PySCF's convergence
settings are catalogue items:

| catalogue item | its `engine_key` |
|---|---|
| **`scf_conv_tol`** | `mf.conv_tol` |
| `geom_gmax` | `geomeTRIC convergence_gmax` |
| `geom_grms` | `geomeTRIC convergence_grms` |
| `geom_dmax` | `geomeTRIC convergence_dmax` |
| `geom_drms` | `geomeTRIC convergence_drms` |
| `geom_etol` | `geomeTRIC convergence_energy` |
| `geom_max_steps` | `geomeTRIC maxsteps` |
| `on_nonconvergence` | *(none — `kind = "produce"`)*, because it **is** generated control flow rather than a keyword |
| `geom_continue_retries` | *(none — same reason)*, and meaningless without the one above it |

All carry `engines = ["pyscf"]` and `group = "stage"`, and their per-tier values
are [`engines/tuning.md`](?doc=engines/tuning.md) § 2.4 and § 2.5's — stated there,
written down once in `PYSCF_STAGE_PRESETS` (`config/pyscf.py`), each value
inside its catalogue item's range.

**`scf_conv_tol` is one item**: the engine config declares no SCF tolerance
beside the catalogue's, because two declarations of `mf.conv_tol` would agree
only by coincidence.

**None of them is a `--flag`.** They are set per stage, in `task.json`, and no
config field becomes a command-line option.

#### Why `group = "stage"` is the right home

The `stage` card is already live in the catalogue and already per-engine.
SIESTA declares 37 items in `group = "stage"` and PySCF 13 (the vibration
kind's six electronic-structure-probe selectors are not among them — nothing
steps them per stage; [`engines/vibration.md`](?doc=engines/vibration.md)
§ 3.1) — the card a form draws them in and the column picker lists them under
(§ 1.3) — and the same UI, the same `varies` machinery and the same resolver
serve both engines.

**No new mechanism is introduced by this decision.** The catalogue is the
master, `overrides` names schema fields, the calculation's tiers give the
columns a fresh table starts with (§ 1.3), `prep` resolves — every part is the
one already in use for SIESTA.

#### What stays PySCF's own

The engine differs in **which parameters a stage varies** and in **how it
answers a question the shared schema asks** — never in the shape of the ladder,
the number of decks, or the number of jobs. Two such answers today:

- **`restart` is control flow rather than keywords.** SIESTA expands the field
  into three declared keys; PySCF's script reads `<JOB>.chk` and
  `<JOB>_optimized.xyz`, or does not. One field, two answers, and the mechanism
  is the engine's business ([`execution/run-identity.md`](?doc=execution/run-identity.md) § 4
  rule 2).
- **`on_nonconvergence` is real control flow**, which is why § 3 keeps it out of
  the *shared* stage schema and why it is a PySCF-only item: SIESTA has none.

### 1.2 Which parameters may vary is the user's choice, not a class's

**The catalogue and the selection come from different places, and fusing them
is what limited a stage to four values.**

| | Question | Who answers |
|---|---|---|
| the **catalogue** | *What settings exist? What type, unit, range and label does each carry?* | **the catalogue itself** — `molbuilder/data/catalogue.template.toml`, authored as TOML ([`engines/template.md`](?doc=engines/template.md) § 4.3). *(A config class translates the catalogue on the way out and defines nothing — [`engines/template.md`](?doc=engines/template.md) § 2.1.)* |
| the **selection** | *Which of those settings vary per stage?* | **the user**, in the UI, recorded as `varies` in `task.json` (§ 6.2) |

The settings a fresh table starts with — the keys of the calculation's tiers
(§ 1.3) — are a **starting selection** over that catalogue, not a privileged
class of parameter. Any field of the shared schema can be
selected, except the items bound to the whole calculation — the items the catalogue marks `shared` for the kind, the
electronic state first among them (§ 1.3's note;
[`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md)
§ 2a.2, rule ES1) — the items the stage
itself fixes (`role`: SIESTA's per-step forces and coordinates, a transport
stage's solver and bias; [`engines/template.md`](?doc=engines/template.md) § 6.4) — and the run settings, the
catalogue's `execution` items, which each stage's run card states, in the job
request ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.2).

### 1.3 What the table starts with is read off the tiers — `group` is the card

**Every item in the catalogue carries a `group`** — the card a parameter form
draws it in. The vocabulary is closed and lives in `template.GROUPS`
([`engines/template.md`](?doc=engines/template.md) § 5), in render order:

| group | meaning | SIESTA | PySCF |
|---|---|---|---|
| `setup` | what the run is called, and where its pseudopotentials come from — nothing can be built without these | *(2)* `system_label`, `psml_lib` | *(1)* `job_name` |
| `profile` | set once for the calculation | *(20)* `xc_functional`, `solution_method`, `spin_treatment`, `net_charge`, `species_order`, … | *(32)* `method`, `basis`, `functional`, `dispersion`, `solvent`, … |
| **`stage`** | **the settings that typically vary across a sequence** | *(37)* `basis_size`, `pao_energy_shift`, `mesh_cutoff`, `dm_tolerance`, `dm_energy_tolerance`, `scf_energy_converge`, `kgrid`, `kgrid_displacement`, `relax_type`, `relax_force_tol`, `relax_max_displ`, the transport stages' own, the vibration's optical calls' own, … | *(13)* `scf_conv_tol`, `scf_conv_tol_grad`, `grid_level`, … |
| `budget` | what it is allowed to spend | *(3)* `max_scf_iter`, `scf_must_converge`, `relax_steps` | *(1)* `scf_max_cycle` |
| `output` | what the run writes | *(17)* the `write_*` set, `verbose_comments`, the transmission's `tbt_*` outputs and `tbt_progress`, `ts_hs_save` | *(10)* `verbose`, `chkfile`, `log_file`, `save_*`, `write_trajectory`, `verbose_comments`, `write_molwatch_log`, `es_n_*` |
| `staging` | answered by the staging surface, Task setup, not by a parameter form — every run setting on the run card ([`execution/job-request.md`](?doc=execution/job-request.md) § 2), and what a stage builds on in the stage table | *(13)* `mpi_np`, `omp_threads`, `use_gpu`, `gpu_count`, `max_memory_mb`, `wall_slack`, `diag_algorithm`, `block_size`, `parallel_over_k`, `ts_solution_method`, `ts_elecs_out_of_core`, `restart`, `raman_refine` (a vibration's *Refine Raman*, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3) | *(6)* `threads`, `use_gpu`, `gpu_count`, `max_memory_mb`, `wall_slack`, `restart` |

The counts are the whole group — an item the engine shares with the other
counted in both — the names a readable sample where the group is long; `max_memory_mb` is in `staging` for **both** engines, because it is one of
the five items that declare no `engines` list and therefore apply everywhere
(`verbose_comments`, `write_molwatch_log`, `gpu_count`, `max_memory_mb`,
`use_gpu`)
([`engines/template.md`](?doc=engines/template.md) § 4.2).

> **So `varies` starts as what the proposed stages vary and what the
> calculation's tiers change** (`jobset.ladder.fresh_varies`): the keys the proposed
> stages override (`task.varies_for`), then each key of the tiers the
> calculation is offered (`jobset.ladder.tiers_of`,
> [`engines/tuning.md`](?doc=engines/tuning.md) § 4), its cells empty — the template's
> value. A fresh SIESTA vibration starts with its optical cutoff, an
> optimization with the settings its engine's tiers grade (SIESTA's four
> relaxation settings; PySCF's seven, its SCF tolerance and six of its
> relaxation), a transport calculation and a PySCF vibration with none.
> One rule, asked by `molbuilder describe` and by the hand-over's proposal
> (`proposed_varies`), so the same hand-over makes the same description by
> either door; the person adds to it or removes from it. A new engine or kind
> gets its starting columns by declaring its tiers, with no code in the shared
> machinery.

**`group` says which card draws a setting. It does not say whether the setting
may differ between stages, nor which columns the table starts with.** The
first is § 6.2's: any setting the description is allowed to hold may differ
between stages; the second is the tiers', above.

> `restart` is the case that matters most: **it decides whether a ladder is a
> ladder.** It is no physics parameter, so it sits in `staging`, yet it is a
> column of the stage table like any override; its default is `continue`, so a
> ladder that says nothing continues.
>
> ⚠ **The tag is never a restriction.** Any field of the shared schema
> may be promoted, whatever group it carries — § 1.2's rule stands, with its
> exceptions: an item bound to the whole calculation (`shared`), one the stage
> fixes (`role`) and a run setting (the catalogue's `execution` items, each
> stage's run card in the job request, [`execution/job-request.md`](?doc=execution/job-request.md) § 3.2) are not columns
> at all.
>
> **The tag is a UI grouping**: `form-schema.js` orders the cards by it, and
> `_shared.py::card_of_finding` routes a finding to the card of its field
> ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 5.1). **It is never a model constraint.** It keeps
> three honest jobs: ordering the form, grouping Task setup's column picker
> by card ([`web/task-setup.md`](?doc=web/task-setup.md) § 5), and routing findings.
>
> `profile`'s line says what its settings are, never that they are set once —
> a stage may override any setting that is not shared
> ([`web/form-schema.md`](?doc=web/form-schema.md) § 1.3). When a `profile`
> field turns out to vary in practice, the honest answer is to fix the tag;
> `relax_type` was exactly that case and is now `stage` (below).
>
> **Four items are bound, and not by this tag** *(decided 2026-09-25)*:
> the electronic state — `net_charge`, `spin_treatment`, `unpaired_electrons`,
> `method` — belongs to the calculation, and a stage override of it is refused,
> because every stage's `.DM` or `.chk` is a density for one state. The binding
> is declared on the items, the way transport's `shared` marker binds a value to
> every stage, so the `profile` tag stays what this note says it is
> ([`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2a.2,
> ES1).
>
> **The groups may overlap, and that is not a defect** (user, 2026-08-07). They
> serve **user clarity and where a validation finding appears** — not a partition
> of the model. A field can belong to the run's identity *and* be something a user
> steps; `relax_type` is exactly that. Nothing breaks when the sets intersect,
> because nothing downstream reads the tag to decide anything.
>
> **Two decisions, and they are orthogonal:**
>
> | Question | Decided by | When | By whom |
> |---|---|---|---|
> | **where a value lives** — template only, or template + `task.json` | **the column picker** | per calculation | the **user** |
> | **how a field is presented, and where its advice lands** | **the tag** | per engine, once | **us** |
>
> So `profile` does not mean *template-only*, and asking which file it "belongs
> to" is the wrong question. A `profile` field a person picks simply gains a
> stage column, like any other.
>
> **Which is how the tag earns its keep under the rule that a tag must be
> meaningful structurally or functionally: it is functional, and it is not
> structural — and it does not need to be.** Its jobs are real and one of them is
> pinned by a wire-contract test.
>
> Every catalogue item declares a `group` from `template.GROUPS` (guarded by
> `tests/test_catalogue_agreement.py::test_every_catalogue_item_declares_a_panel`),
> and an item is on the form because the catalogue carries it: no presentation
> tag gates whether a parameter is shown.
>
> **And the selection is made from the catalogue** (user, 2026-08-07) —
> **not** a separate list of stage-able settings anywhere. Task setup's picker
> offers every setting the folder's kind may hold as a column, grouped by the
> card a parameter form draws it in, and what is picked **is** `varies`. A
> second list would be a second copy of the field set, drifting from the
> first — the same duplication this whole correction removed. [`web/task-setup.md`](?doc=web/task-setup.md) § 5 and
> [`web/form-schema.md`](?doc=web/form-schema.md) § 1.3 carry the surface detail.
>
> **`relax_type` is a `stage` item** (user, 2026-08-07): a ladder changes the
> optimizer between stages — CG to warm up, Broyden once the geometry is close
> ([`engines/tuning.md`](?doc=engines/tuning.md) § 2.1).

**The stage table's columns are read off the catalogue, never a hard-coded list
of names**: a list cannot follow a catalogue that gains items.

**No engine's parameter form draws stages.** The form answers *what settings
exist and how each is drawn*; the per-stage table belongs to Task setup, fed by
the catalogue and by the selection in `task.json`
([`web/task-setup.md`](?doc=web/task-setup.md) § 5).

### 1.4 One mechanism, engine-specific only where the science is

The same machinery serves every engine, and exactly three things are the
engine's own:

| | Shared, written once | The engine's |
|---|---|---|
| the description | `task.json` + its reader | — |
| the catalogue | **the file itself** — one authored TOML serving every engine, its schema, and the form-schema generator that reads it ([`engines/template.md`](?doc=engines/template.md)) | **which items apply to it** — each item's `engines` list — and, per item, its `anchor` and `engine_key` |
| resolution | template ⊕ `overrides` → one config | — |
| the per-stage table | one tab, driven by `varies` | — |
| the deck | — | **the file the engine reads** (`.fdf` for SIESTA, `.py` for PySCF) |
| correctness | the description's preflight (§ 6.6), structural only | **the science** — is this basis adequate for that cutoff, does this ladder loosen |

**Everything generic happens first; the engine-specific judgement happens last,
on the resolved config.** That is what § 4's R2 already requires — a stage is validated
as a resolved whole, never as a diff — and it is why the split works: by the time
an engine's validator is asked anything, it is looking at an ordinary complete
config of its own type, exactly as it would for a single run.

> **The science validator is the one that already ships, not a new one**
> (2026-08-07). `molbuilder/validation/` takes each engine's validator from its
> engine record (`validator`) and exposes one door,
> `validate(struct, cfg, calculation=…)`. It is both of the things a stage
> needs: **the gate before a script is written** — `script_emit.render_deck`
> calls it for every deck, and `molbuilder validate` calls it — **and the live
> advice in the tab**, through the web blueprints. Per-stage validation is therefore *that same call, once per
> resolved stage*, and nothing engine-specific is added to the staged machinery.
>
> **This also decides an argument elsewhere.** `validate` takes a **config
> object**. Any design in which a stage is resolved by rewriting lines of deck
> text has nothing to hand it, and would lose both § 4's R1/R2 *and* the live advice a
> user gets today — which is why the effective config must be a real config
> (§ 4).

**So the stage setting is a contract between the UI and `prep`, and the engine
sits downstream of both.** The browser asks the user which parameters to vary
and writes the answer down; `prep` reads it and resolves each stage into one
ordinary config; the emitter renders that config and never sees a stage. Because
the mechanism is *catalogue × selection*, it is engine-agnostic without being
written twice: every tab already has a schema, so every tab gets this.

> An engine config has no `List[<dataclass>]` field, so the form generator,
> which reads an engine class, never answers *which settings may vary*;
> `tests/test_siesta_stages.py` asserts the shape, not only the name.

---

## 2. The object

```jsonc
{ "name": "coarse",
  "overrides": { "mesh_cutoff": 150, "relax_force_tol": 0.04 } }
```

**Two fields, and no others.**

| Field | Type | Meaning |
|---|---|---|
| `name` | `[A-Za-z0-9_]+` — letters, digits, underscore, **no hyphen**; **compared case-insensitively everywhere** (two names differing only in case are ONE name, refused as a duplicate) | becomes the deck's suffix, `<label>_<NN>_<name>` ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.3). The hyphen is excluded because it is the separator *around* a name, never inside one: a run is `run-0`, a trial is `bench-G1N4C6`, and a run of points' walk is `<label>_<NN>_<name>-sweep.run.sh`. A name free of hyphens means any of those can be split on one without knowing what it contains. Case folds because the name keys **filenames**, and the filesystems these run on include case-insensitive ones (macOS, some network mounts) — `Tight.fdf` and `tight.fdf` are one file there, so `Tight` and `tight` must be one stage everywhere. **One key, `identity.stage_key`**, compares a name the description holds with one from outside it — the duplicate check, the verbs' resolver (`launch task --stage TIGHT` is `tight`) and the role rule. A verb resolves once, at its entry, and works with the description's own spelling after that |
| `overrides` | map | schema field name → that stage's value |

**The check about the ladder, not a member of it, is the description's own.**
A repeated name — compared case-insensitively — is refused by the
description's reader (`molbuilder/task.py::Task`), so every road to a
description passes it: `molbuilder describe`, the read on the cluster, a
hand-edited file. The refusal names each repeat as written and says why: a
stage's name keys its directory, its deck and its status row, and two stages
sharing one would silently hand one the other's files.

**There is no `enabled`** *(agreed 2026-09-27 — user: "remove on/off
for optimization and vibration", "yes, drop the seed switch too")*. A
stage is in the description or it is not. Removing one that left files leaves
them untouched and keeps its number taken
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 4.2); a transport
ladder keeps every stage, its seed among them — the leads and the device start
from its density (user, 2026-10-12; the kind table's `stages`, [`execution/architecture.md`](?doc=execution/architecture.md) § 3.3). A description written before carries
`"enabled"` on every stage — a key retired, said and not read; a stage it
switched off (`enabled: false`) did not run, and is left out, said
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b). A shipped ladder's
strategy writes the stages it runs; a tier it leaves out is added later from
the tier presets, its values filled in ([`web/task-setup.md`](?doc=web/task-setup.md)
§ 9).

`overrides` may name **any field of the shared schema** and **never** `name`,
nor an item bound to the whole calculation — the items the catalogue marks `shared` for the kind (the
electronic state's four for every kind; the calculation's identity — its
`system_label`, `species_order` and `psml_lib` for every SIESTA kind, its
`job_name` for every PySCF kind ([`engines/template.md`](?doc=engines/template.md) § 5);
transport's electronic description) — nor an item the stage itself fixes (`role`:
SIESTA's per-step forces and coordinates on every kind, a transport stage's
solver and bias). A
description carrying a stage-field name inside `overrides` is refused: two homes
for one fact let a field live in both places and silently disagree. A bound item there is refused by name at resolve, saying
why it is the calculation's (`template.why_shared`; ES1 for the state: every stage's
`.DM` or `.chk` is a density for one electronic state); a fixed one, saying why
it is not a choice (`template.why_role`) — and the same refusal meets a pin or a
sweep axis naming it ([`engines/template.md`](?doc=engines/template.md) § 6.4).

**`overrides` say what this stage computes, and nothing else.** A mesh
cutoff, a force tolerance — and **whether it builds on the stage before it**:
`restart`, `continue` (the template's value) or `clean`, an override like any
other, a column of the stage table once a stage sets it. How a stage *runs* —
its ranks, threads, device, solver, and which job it runs in — is its run card
and its group, in the job request ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.2, § 3.3), which reads
`restart` from here to know what each stage builds on. A run setting may never
appear in `overrides`, and a field that changes the answer never on a run
card; validation refuses either by name.

---

## 3. Which fields are a stage's, and which are the schema's

Two questions, asked in order. It matters that they are two: either alone
mis-sorts a field.

> **1. Does it survive without a scheduler?**
> A setting that means nothing until something else queues the work does not
> describe a calculation. [`execution/job-system.md`](?doc=execution/job-system.md) owns it.
>
> **2. Of what is left: can a single run mean it?**
> If yes, it is an ordinary field of the shared schema, which a stage may
> override like any other — *wherever that field happens to land* (§ 5) —
> unless it is a run setting, which says how the run goes, never what it
> computes, and is stated per stage on the job request's run card instead
> ([`execution/job-request.md`](?doc=execution/job-request.md) § 2).
> **A stage types only what a single run cannot mean.**

Question 2 deliberately does **not** ask where the field ends up. A promoted
field may become a deck line, a run-script setting, or a scheduler request; sorting
fields by destination is what produces stage types that grow without limit.

Sorted by them, only `name` is a stage's; every relaxation setting is a field
of the shared schema; continuing is launching again
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.1); and a
policy whose only effect is an edge between jobs has nothing to mean, because a
ladder emits no edges (§ 1.6 there). So SIESTA has no such item. On PySCF,
`on_nonconvergence` is a catalogue item: one stage's own policy, written as
control flow in its deck ([`engines/pyscf.md`](?doc=engines/pyscf.md) § 3), never an
edge between two jobs.

**One field arrives.** Whether a stage continues from what is already in the
folder or starts clean has to be sayable, and by question 2 it is a shared field:
a single run can mean it too. `restart` (`continue` | `clean`) joins the shared
schema; what prep does with it is
[`execution/run-identity.md`](?doc=execution/run-identity.md) § 4.

**And `group` is not a stage field.** It says which stages one launch runs
— how the calculation runs, not what it computes — so it is the job request's
([`execution/job-request.md`](?doc=execution/job-request.md) § 3.3).

---

## 4. The effective config

> **effective config = the template's values ⊕ that stage's `overrides`**
> — and, laid on last, what the stage itself fixes (`role`,
> [`engines/template.md`](?doc=engines/template.md) § 6.4), which no override may name.

Between the two lie the run settings and, for a benchmark trial, its sweep
point and pins: the whole order `resolve` lays a stage's values in is
[`engines/template.md`](?doc=engines/template.md) § 10a.2, and which value
wins across every source a run has is
[`execution/architecture.md`](?doc=execution/architecture.md) § 5.2.

The template (`<label>.template.toml`) is the science backbone the parameter tab
wrote — **everything a script owns, with values**: what the user set, or the
default where they did not touch it. A stage supplies only the cells it changes.

**Its format is [`engines/template.md`](?doc=engines/template.md)** — a TOML file with
one table per parameter, each carrying the value in force plus everything known
about it. That is what makes this section implementable: `prep` reads the values
with one `tomllib.load`, and **nothing has to parse an `.fdf`** — which nothing
in molbuilder can do. Together they make an ordinary instance of the engine's
config dataclass — a `SiestaConfig`, not a new type — so every default, every
bound and every `engine_key` mapping applies to it unchanged.

> **`task.json` has no `base`**: it carries what changes — `varies` and each
> stage's `overrides` — and what identifies the calculation; what does not
> change is in the template, once.

Two rules govern it, and both exist to stop a stage becoming a special case:

**R1 — one object is validated and rendered.** The config handed to validation is
the same object handed to the emitter. What was checked and what was written
cannot come apart.

**R2 — a stage is validated as a resolved whole, never as a diff.** Two overrides
can each be individually reasonable and jointly wrong: a mesh cutoff that is
fine, a basis that is fine, and a pair that is under-converged together. The
validator is handed a whole config plus the stage's name as a label — never an
overlay. The label travels beside `where`, never inside it
([`science/validation.md`](?doc=science/validation.md) § 4.1).

**§ 4 R3 — the sequence is checked as well as its members.** § 4 R2 makes
every stage
individually sound and says nothing about the order they are in, yet the order is
the whole point of having several. A ladder that *loosens* — stage 2 coarser than
stage 1 — passes R2 twice and is almost certainly a mistake, because the second
stage throws away what the first paid for. So a description is also read across
its stages, and a finding about the sequence carries **no** stage label: it is a
fact about the description, not about a member of it (the rule
[`science/validation.md`](?doc=science/validation.md) § 4.1, R1a, states). What the checks *are* — which
parameters must not go backwards, and by how much — is [`engines/tuning.md`](?doc=engines/tuning.md)'s to
say, not this contract's; **the catalogue carries it**, each item's `tightens`
(`"down"` for a tolerance, `"up"` for a mesh cutoff — [`engines/template.md`](?doc=engines/template.md) § 5), set
where a tier table gives the item's tiers — [`engines/tuning.md`](?doc=engines/tuning.md) § 2, or a kind's own
([`engines/vibration.md`](?doc=engines/vibration.md) § 3.1: the optical cutoff) — and
read on every engine. **Only stages of one role are
compared** (`template.stage_roles`, [`engines/template.md`](?doc=engines/template.md) § 6.4): a ladder tightens one
calculation as it goes, and stages that are different programs on different cells
— transport's five — are not one calculation tuned twice, so a transport stage's own tolerance never reads as
a loosening. An optimization's stages have no roles and are compared
whole.

**An `error` in any stage blocks the whole prep**, not just its own deck.
That is not a policy choice made here — it falls out of § 7.2: the folder appears
whole or not at all, so there is no such thing as writing the stages that passed.

---

## 5. Where a field lands — four destinations

A field is not always a line in the deck, and assuming it is writes decks that
are subtly wrong for the machine they run on. Where a field's value comes from
is another question: a run setting's from the stage's run card, else the
calculation's, else the catalogue's default — the launch shape from a run card
or a prep flag, refused where it is stated nowhere
([`execution/architecture.md`](?doc=execution/architecture.md) § 5.2) — every
other's from the template and a stage's overrides
([`execution/job-request.md`](?doc=execution/job-request.md) § 2).

| Kind | Examples | Lands |
|---|---|---|
| an ordinary deck line | `mesh_cutoff` → `MeshCutoff`; `diag_algorithm` → `Diag.Algorithm` | the stage's deck, and nowhere else |
| **a deck line that is also a resource decision** | `use_gpu` → `Diag.ELPA.GPU` | the deck **and** the run script's environment routing **and** a scheduler's `--gres` |
| a field the deck never carries | `mpi_np`, `omp_threads`, `wall_slack` — on SIESTA; a PySCF script carries its run settings, `THREADS` and `WALL_SLACK` among them ([`engines/pyscf.md`](?doc=engines/pyscf.md) § 3) | the **run script** — written in at prep (`wall_slack`) or resolved at run time (ranks, threads) — and a scheduler's `-n` / `-c` if one is asked |
| **what a stage needs from the runs before it** | a transport stage's `.DM`, `.TSHS`, `.TS.HSX` | **not a field**: the kind's DAG (`transport.stages.inputs_of`), checked and copied by the gather at the stage's first launch (`transport/gather.py`; [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.1, *What a stage needs*) |

> **The second row is about where a value *lands*, not about who *chooses* it**
> (clarified 2026-08-07, because the wording invited the other reading).
> `use_gpu` is an **ordinary explicit option** — the user ticks it, and
> nothing derives it from the machine. What makes it a resource decision is only
> that the choice is *read* downstream as well as written into the deck, which
> is exactly what [`engines/template.md`](?doc=engines/template.md) § 6.1's `read_by`
> records on the item itself. It is the **only** item in the catalogue that
> carries one, and the list is `["wrapper"]` — read by the run script.
>
> `diag_algorithm` decides nothing outside its own deck and declares no
> `read_by`: conda-forge's SIESTA carries ELPA through ELSI and runs it on CPU
> ([`engines/siesta.md`](?doc=engines/siesta.md) § 7.2). `use_gpu` is the item that reaches past the
> deck — the GPU build, the `gres` ask, MPS, the NUMA pin and the rank/thread
> budget turn on it.
>
> **And whether the engine can honour a solver choice is the engine's business**:
> a deck asking for an ELPA solver a build does not have fails when SIESTA runs,
> which is the right place to fail. Prep does not check.
>
> **`block_size`** is written verbatim when set, under every target; unset
> means SIESTA's own automatic and the keyword is not emitted at all
> ([`engines/tuning.md`](?doc=engines/tuning.md) § 2.11 owns the rule; under GPU ELPA
> SIESTA rounds the diagonaliser's block down to a power of two itself).

> **Why the fourth row is not the third one wearing a hat.** The third row's fields
> are **values the run script uses**: a rank count becomes an `mpirun -np`, the
> time-limit slack the engine's own stop. What a stage needs from the runs before it is
> not a value at all and not a field: it is the kind's DAG, and the gather at
> the stage's first launch checks each input (the upstream prepared, its newest
> run finished, the same engine input, the file there) and copies it into the
> run with its record — before anything is sent
> ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.1, *What a stage
> needs*; `transport/gather.py`). The run script checks nothing of the kind.

**The routing is derivable, never a second list.** A field carries an
`engine_key` when it is a line in the deck; the config ↔ exchange translation for
the third row is already fixed by [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.2 and applied by the
deck writer at its boundary. The fourth row needs no translation at all — the
value is read where it is checked. Nobody maintains a mapping table by hand.

**The time limit, memory and partition are deliberately absent from that table.** They
are not fields of the shared stage schema: they are the job's **scheduler
ask** — the job request's `allocation`, the run card's `time` and `domain`, the
benchmark's `bench_allocation`
([`execution/job-request.md`](?doc=execution/job-request.md) § 3.1, § 3.2a,
§ 3.4a), or
`prep`'s flags — and a named `domain` resolves to a partition and QoS on the
target's record. Each is stated or refused; none has a default
([`execution/architecture.md`](?doc=execution/architecture.md) § 5.2).

### 5.1 The middle row, and what it costs

[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.2 lists the eigensolver as a config value that becomes a
`.fdf` keyword, and the GPU request as one carried on the job's resources, never
read back out of the `.fdf` ([`execution/gpu.md`](?doc=execution/gpu.md) G7).
[`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 2.3 says which of the two actually moves the run script:
**only a job that uses a GPU re-routes**, to `molbuilder-siesta-gpu` — the
job's GPU request (`jobset.model.gpu_request`), the same `use_gpu` the deck
writes as `Diag.ELPA.GPU .true.`. CPU-ELPA
does not, because the packaged SIESTA carries ELPA through ELSI and runs it on
CPU. The two environments differ by **provenance** — one installs from packages
anywhere, the other has to be built from source — so this is not a hardware
split, and CPU-ELPA does not go to the source build, which would refuse a
runnable calculation on any machine where compiling is not allowed.

Two consequences:

- **Two stages in one folder may need two different environments.** A coarse
  stage on CPU and a tight stage on ELPA-GPU is an ordinary thing to want,
  and it works: routing is per script, so each deck's own run script activates its
  own environment. Nothing about the folder has to change.
- **A build the target lacks is said, not refused.** If a stage opts into a
  build whose environment the target's record does not list, prep says so in
  its notes — the env and its install command — and prepares the stage as
  asked ([`execution/gpu.md`](?doc=execution/gpu.md) G6); the run script
  enters that environment at its start and stops there without it. The
  reading belongs to writing the run script, after the decks, and § 6.6 does not
  duplicate it in the description's preflight.

### 5.2 A deck line may depend on the launch

**A deck carries values tied to the launch it was rendered for.** SIESTA's
BENCH-MARKS block ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 3.3) records the rank count (`mpi_np`)
and, when the deck carries a `BlockSize`, the window that rank count allows —
**orbitals over ranks**, because the block distributes the Hamiltonian
([`engines/tuning.md`](?doc=engines/tuning.md) § 2.11). The `BlockSize` value itself is
never derived: it is the person's, written verbatim, or absent.

**A deck is rendered with the launch it is prepared for**, by one prep, and
a launch sends what prep wrote: nothing compares the deck's record of its rank
count with a launch ([`execution/job-request.md`](?doc=execution/job-request.md) § 6). A launch at another rank count is a
prep again — for a launched stage too, whose deck keeps its science and takes
the new launch's lines ([`execution/job-request.md`](?doc=execution/job-request.md) § 5). A benchmark uses the same block,
because each of its trials is rendered at its own point.

---

## 6. `task.json` — the description's stages, on disk

```jsonc
{
  "schema": "molbuilder/task@2",

  // The molbuilder that wrote it (job-contracts.md § 6.1b) -- left out by
  // one written before 2.108.0, which its template dates.
  "written_by": "2.108.0",

  "engine": { "name": "siesta" },

  // What kind of calculation this is -- stated by every description,
  // "optimization" included (a description without it -- one written
  // before 2026-10-06 -- is read as an optimization, said).
  "calculation": "optimization",        // or "vibration", "transport"

  // How the calculation's files are kept apart on disk (§ 6.7).
  // Required; "hierarchical" is its one value.
  "shape": "hierarchical",

  // What identifies this calculation, and what the user called it.
  // The rules are execution/run-identity.md.
  //
  // `id` is DERIVED -- run.name + structure.formula, normalised once
  // (run-identity.md § 2.0a) -- and the reader CHECKS it rather than
  // accepting whatever string is here.  There is no `label` key: the
  // SystemLabel is the id's first half, and storing it would be a second
  // place for the same string to be wrong.
  "run": { "name": "BDT/Au relax",                    // typed, kept verbatim
           "id":   "BDT_Au_relax_Au38C6H4S2",         // = run_id(name, formula)
           "created": "2026-08-06T22:14:03-07:00" },  // for tracing, not identity

  // What this is a calculation OF: a reference into the tree, plus a witness of
  // what was there when it was written (§ 6.3).
  "structure": { "source": "projects/BDT-Au/structure/bdt_au.xyz",
                 "formula": "Au38C6H4S2", "atoms": 50,
                 "fingerprint": "…" },

  // WHICH fields the user chose to tune. Intent — it cannot be inferred (§ 6.2).
  // There is no `base` key: everything that does NOT vary is in the template,
  // once (§ 4).
  "varies": ["mesh_cutoff", "relax_force_tol", "relax_type"],

  "stages": [
    { "name": "coarse",
      "overrides": { "mesh_cutoff": 150, "relax_force_tol": 0.04,
                     "relax_type": "CG" } },

    // tight continues from coarse -- its restart is the template's
    // `continue`; a stage that starts from the structure says
    // "restart": "clean" here.
    { "name": "tight",
      "overrides": { "mesh_cutoff": 300, "relax_force_tol": 0.01,
                     "relax_type": "Broyden" } }
  ]

  // HOW AND WHERE IT RUNS -- the queue, the run cards, the groups, a
  // benchmark's plan, the reports -- is job-request.json's, beside this
  // file (§ 6.8).
}
```

**The calculation kinds a description states**: `optimization`;
**`vibration`** — the described vibrational-spectroscopy job, whose template
the catalogue narrows by the `calculations` key ([`engines/template.md`](?doc=engines/template.md) § 6.3) and whose
warm files each engine's `warm-files.toml` declares in its `[vibration]`
section; and **`transport`**, the composite
with its own codec rules (`task.py`): exactly one `junction` slot, cited by its tree-relative path — the folder of a finished optimization's run, or a structure pair's `.xyz` — which satisfies
[`engines/transport.md`](?doc=engines/transport.md) § 3.1, no `structure`; a `bias`
object — `voltages_v`, a list starting at 0.0, and `low_bias_approximation`
(true or false) when it holds several voltages; optionally
`swap_electrodes: true` (the cited junction's electrodes trade names in this
copy) and `reuses` (a finished transport calculation's folder, tree-relative)
— `siesta/warm-files.toml`'s `[transport]` section declares its warm
vocabulary.

### 6.1 Four rules

**The id is derived, and the reader proves it.** `run.id` must be
`run_id(run.name, structure.formula)` — for a kind that cites,
`run_id(run.name, <its citation>)` — and every parse checks it, refusing a
mismatch rather than repairing it (`molbuilder/task.py::Task._check_id`).
There is no `label` key: the label is derived from `run.name` through the same
normaliser (`Task.label`). Why the id is checked, and what a mismatch would
cost, is [`execution/run-identity.md`](?doc=execution/run-identity.md) § 2.0a
and § 3, rule 1.

**It names fields; it never defines them.** Every key in every `overrides` map,
and every name in `varies`, must resolve to a field the shared schema already
declares. A key
the schema does not know is **refused, not ignored** — an ignored key is a
calculation quietly different from the one that was asked for. This is what keeps
the file from becoming a second schema.

**It is parsed *into* the typed config, not around it.** The reader produces a
`Task` whose stages carry their overrides, and `resolve` builds each stage's
config from the template and them; the emitters are unchanged. A reader that rendered
whatever keys the JSON happened to carry would throw away validation, defaulting
and the `engine_key` mapping, and re-implement all three badly.

**It carries the shipped schema convention.** [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1 fixes it:
`molbuilder/<name>@<major>`, checked through the one shared helper
`molbuilder/persist.py` (`check_schema`), which refuses another schema or
none. A description of any version is read key by key (`persist.by_key`,
`task.family`), its version a note, and an acting verb refuses one a later
molbuilder wrote ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b). The artifact registry carries
its row ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1).

### 6.2 `varies` declares the columns; `overrides` fills the cells it chooses to

`varies` is the set of fields the user chose to tune — the **columns** of the
table ([`web/task-setup.md`](?doc=web/task-setup.md) § 5). It is intent, and no artefact downstream
records it: a mesh cutoff that happens to be equal in every stage is
indistinguishable, in the decks, from one that was never promoted.

**A stage's `overrides` is a subset of `varies`, never a superset.**

- **No key outside `varies`.** A field nobody promoted must not carry a per-stage
  value, or a demoted parameter leaves a value hiding in a stage nobody can see.
- **A key may be absent**, and absent means **"this stage uses the template's
  value"** — the shared one, unchanged. That is a real state a user asks for: a
  column exists because *some* stage varies it, and the stages that do not are
  simply at the backbone value.

> Requiring every stage to state every varied key would make `varies`
> derivable from the cells and forbid a cell at the template's value; the
> subset rule keeps `varies` the one place the column set is stated.

**And the fallback is the template, not a second copy in this file.** A stage
that omits a varied key renders with the template's value for it (§ 4).

#### Which settings may become columns

> **Any setting the description is allowed to hold may become a column. The ones
> it is not allowed to hold may not.**

There is no separate list of promotable settings, and there must not be one: § 1.2
already says a stage may name any field of the shared schema but the ones bound to
the whole calculation (the catalogue's `shared` marker, which the columns read
too), the ones the stage fixes (its `role` marker, read the same way), and the
run settings — the catalogue's `execution` items, the machine's answers
(ranks, cores per rank, memory) among them. Those rules together give the
column set with nothing left to decide.

*(A run setting is not column material because it is not a per-stage
**parameter** of the calculation: it is how the stage is run, and it has its
own home — the stage's run card in the job request ([`execution/job-request.md`](?doc=execution/job-request.md)
§ 3.2). A column would be a
second home for one value, and a second home is how a stage's `use_gpu`
reached its deck and not the scheduler's device ask
(2026-09-30). The template refuses a value on one, too
([`engines/template.md`](?doc=engines/template.md) § 7): a run setting is stated on a
run card and nowhere else.)*
It is the same membership `prep` already applies when it accepts or refuses an
override, a pin, or a benchmark axis, so a column the table offers is a column
`prep` will accept, by construction rather than by agreement.

Concretely, for SIESTA that means the physics settings — `restart` among
them, what a stage builds on — and **not** the run settings
(`template.run_settings`): `wall_slack`, `use_gpu`,
`diag_algorithm`, `block_size`, `parallel_over_k`, `ts_solution_method` and
`ts_elecs_out_of_core`, which a person answers on the run card, nor `mpi_np`,
`omp_threads`, `gpu_count` or `max_memory_mb`, which the machine answers. A surface that instead borrows the parameter form's list gets
a different and smaller answer, because that form filters out the whole staging
panel on purpose: it does not ask a person how many ranks the scheduler granted.
Filtering a panel and limiting a table are different jobs (§ 1.3).

> **The two files answer different questions, which is why neither duplicates
> the other** (user, 2026-08-07):
>
> | | |
> |---|---|
> | **the template** | *everything a script owns, with values* — what the user set, or the default where they did not touch it. **Including the parameters that vary**: the template holds their starting value. |
> | **`task.json`** | *which of those the user wants flexible*, so the calculation can be conducted stepwise — plus each stage's value for them. |
>
> So `mesh_cutoff` appears in both, and says something different in each: the
> template says **what it is**, the description says **that it steps, and to
> what**. A stage that overrides it wins; a stage that does not takes the
> template's. That is the whole relationship, and it is why there is no `base`.

### 6.3 `structure` is a reference plus a witness — and the FILE travels

Coordinates are what runs *produce*; a description that embedded them in
`task.json` would be a second copy drifting from the file the moment either
moved. So `source` records the reference, and `formula` and `atoms` travel
beside it as evidence of what was there when the description was written —
which is what the id was built from ([`execution/run-identity.md`](?doc=execution/run-identity.md) § 2) — with
`fingerprint`, the pair's own (`StructureCodec.fingerprint`: its two files'
bytes, their stamps masked), so every atom, coordinate, label, held atom and
the box are pinned. A description opened against a structure that has since
changed can therefore *say so*, rather than silently building a different
calculation under the same id ([`execution/run-identity.md`](?doc=execution/run-identity.md) § 5): **every prep compares
the fingerprint and refuses an edit**, naming it — every stage of a
calculation is of the one structure it was described with, and describing
again is the way to build on an edit *(user, 2026-10-14: a person who edits
a calculation's structure between its stages breaks the agreement)*. A
description written before the fingerprint was recorded states none, and is
checked by `formula` and `atoms` alone. **The copy of its structure a
calculation keeps is read at any version**
([`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 2):
one a later molbuilder wrote is refused at prep, which cannot vouch for
keys it does not know (`jobset.rung.structure_for`;
[`execution/job-system.md`](?doc=execution/job-system.md) R-P16).

**The structure FILE is copied into the calculation at `describe`, exactly
like the pseudopotentials**. What
§ 6.3 forbids is coordinates embedded **in `task.json`**; what it requires
is the data file **beside it**, because the description is the portable
package and a relative `source` recorded from another cwd was unresolvable
the moment the calculation folder moved. `prep` resolves the reference
beside-the-calculation FIRST, then at the recorded path; the file is the
calculation's data, the PATH stays the describing machine's.

### 6.4 What writing it down buys

Two things, and the first is why the file exists at all rather than the
description living only in a browser tab.

- **One deck writer for both surfaces.** The CLI and the browser stop being two paths
  to a staged calculation: each writes a description, and the same reader turns it
  into decks from either. That is what makes "the web is additive on top of the
  CLI" checkable — the two must produce the same bytes for the same description,
  and a single reader is how.
- **Descriptions diff.** Two calculations that differ can be compared as *intent*
  — one file against one file — rather than by reading two directories of decks
  and inferring what was deliberate.

### 6.5 A job always has at least one stage

> **Decided 2026-08-16 (user): *"Consistency and uniformity is better than all
> these implicit rules. A single stage is still a stage. You start with one, and
> that's it."***

**Every description carries `stages`, with at least one entry.** One stage is the
ordinary starting point, not a special shape: it gets a name, it gets the ordinal
token like any other (`01_coarse`), and its artifacts are named the way every
other stage's are. Adding a second stage later is adding a row.

On the command line, `molbuilder describe` writes that one stage — named
`coarse`, carrying no overrides, the calculation that is just the template —
unless `--stage-strategy` picks one of an engine's shipped ladders
(`publishable`, `loose-only`, `vib-quality`;
[`engines/tuning.md`](?doc=engines/tuning.md) § 4). A kind with a ladder of
its own — a transport calculation's five stages, a vibration's one — starts
from it and takes no strategy (`jobset/ladder.py::fresh_stages`). No flag takes
a ladder inline: beyond the shipped ladders, the ladder is `task.json`'s
`stages` list, written by Task setup or by hand.

A stage-less description would write files with no stage token, and a stage
added later would leave that run belonging to no stage — so there is no
stage-less form.

**A description with no `stages` is refused, not repaired.** There is no
migration and no tolerated older form — accepting one would reintroduce the
second path this rule exists to delete, and the refusal names the fix.

`varies` travels with `stages` and is therefore always present too; empty is a
real state — several stages differing in nothing but their name.

Removing the last stage is refused.

**A group is named or picked, never guessed — including when there is only
one.** `prep task --group 1` names it; a bare `prep task` shows the groups
and asks which — what it offers is [`execution/job-system.md`](?doc=execution/job-system.md),
§ 5.0, prep's checkpoint 2a — on one stage exactly as on three, and with nobody
to ask it is refused, naming the line that picks them. `prep bench
coarse`, not `prep bench`; `--from 01_coarse/run-0`, not `--from run-0`.
Taking the lone stage without asking would be a rule that holds only at length
one and silently stops holding when a second stage is added — the implicit kind
this section exists to delete. The cost is one answer, or one `--group`; what it buys is that the command a user
learns on their first calculation is the command that still works on their
tenth.

### 6.5a The hand-over — a partial description, and why it is a different file

*Added 2026-08-16 (user).* A parameter surface can collect the physics but
does not settle the ladder — the stages a description requires (§ 6.5) — so
what it produces is not yet a description. It writes **`task.1st.json`**
(`molbuilder/task-handover@1`) beside the template **and beside the structure
the calculation is of** — the `.xyz` + `.molstruct.json` pair its
`structure.source` names, folder-relative — and Task setup, which asks for the
stages, finishes the job: its Save writes the description whole, its `shape`
the one layout's (§ 6.7).

A hand-over carrying only a formula and an atom count is not one: the receiving
folder has to be readable on its own, and a k-grid without the lattice it
indexes is not a calculation anybody can check
([`web/handover-procedure.md`](?doc=web/handover-procedure.md) § 7 records what that
cost).

**Why not just write `task.json` early and fill it in.** Its *presence* is a
claim, not a convenience: `calcdirs.described` treats a
`task.json` as the marker that a folder **declares itself the root of one
multi-directory unit of work** ([`execution/checkpointing.md`](?doc=execution/checkpointing.md) rule L1: one history per calculation, at the folder `task.json` declares the root of). A premature one makes a
folder claim to be a calculation root before it is one. The same shape as
`run.json`, which "cannot exist before launch — its presence marks the run
launched"
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.3), and which
answers with the same device: a private carrier between two steps of one act.

**Three rules, and each one is doing work:**

| | |
|---|---|
| **its own schema** | `molbuilder/task-handover@1`, never `molbuilder/task@2`. It has no `shape` and no settled `stages`, so it would fail that schema's reader — and a file claiming a schema it does not satisfy is worse than one that says what it is. `check_schema` refuses a wrong artifact **by name**, so nothing can read it as a description by accident ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1) |
| **the extension is last** | `task.1st.json`, not `task.json.1st`. Highlighting is chosen by suffix, so the second spelling renders as plain text in the editor a person is meant to read it in; and nothing that looks for `task.json` matches it |
| **it says what it is** | JSON carries no comments, so the file opens with a `_what` line and an `awaiting` list naming the keys Task setup still asks — `stages`; the `_what` line says the same, from the same list. It is read by a **person**, in an editor, and should not need a document open beside it |

**It resolves in one direction only.** On a successful save the real `task.json`
is written and the hand-over is **deleted**, so the next visit to that folder
finds one description and no ambiguity about which file is current. A folder
holding both is a save that did not finish; the description wins, because it is
the one that passed the description's preflight (§ 6.6).

### 6.6 The description's preflight

In order, and all of it before anything is written:

| Check | On failure |
|---|---|
| the schema string is `molbuilder/task@<major>` | refuse — not a description, or one a later molbuilder wrote (an acting verb's refusal, [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b) |
| the engine is one this backend has a deck writer for | refuse, naming what it has |
| no stage is one the calculation's kind has retired | refuse, saying where it went: its overrides set on the stages that hold it now, on Task setup |
| every named field exists in the shared schema | refuse, naming the field |
| no `overrides` key names a stage field (§ 2) | refuse, naming the field |
| no `overrides` key names an item bound to the whole calculation (`shared` for the kind — the electronic state for every kind, ES1; the calculation's label, species order and pseudopotentials for every SIESTA kind) | refuse at resolve, naming the item and why it is the calculation's |
| no `overrides` key names an item the stage fixes (`role` for the kind — SIESTA's per-step forces and coordinates on every kind; a transport stage's solver and bias) | refuse at resolve, naming the item and why it is not a choice |
| every stage `name` matches `[A-Za-z0-9_]+` | refuse, naming the stage and the rule |
| **stage names are unique**, compared case-insensitively | refuse, naming the repeat |
| no `overrides` key names a run setting — the catalogue's `execution` items, the job request's ([`execution/job-request.md`](?doc=execution/job-request.md) § 2) | refuse, naming the item and its card |
| the job request beside it: every stage with its entry and its group, no stage in a group with one it builds on — the job request's own check ([`execution/job-request.md`](?doc=execution/job-request.md) § 3, § 3.3), asked here with the template read, since the ladder's links need it (`group.check_groups`; [`execution/job-system.md`](?doc=execution/job-system.md) § 5.0, prep's checkpoint 3) | refuse, in its reader's words — a description with no job request beside it names Task setup's Save, which writes it; a job key a description holds (`task@1`'s run cards, allocation, benchmark and notification) is said with its value, not read ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b) |
| every value is one its item's declared type can hold — the catalogue's `type`, asked of the setting door in the value's home (`template.accepts`, [`engines/template.md`](?doc=engines/template.md) § 5.4), never a config class's annotation | refuse, naming the field, the value and what the item declares |
| every value may stand for its item on this kind — not a component the kind fixes, a choice the kind offers (`offered`, [`engines/template.md`](?doc=engines/template.md) § 6.3a — a vibration's relaxation a relaxer), above its hard limit — one door, `template.why_not` ([`engines/template.md`](?doc=engines/template.md) § 5.3) | refuse, naming the stage, the value and the one reason, the first that holds |
| a stage that relaxes takes at least one step | **warn**, naming the stage — the run goes as set |
| every value is inside its item's recommended `range` | **warn**, naming the field and both bounds — a recommendation, the same severity on every surface, and silent for a value refused above, or whose range is already said — an engine's own floor said as information, a stage that relaxes in no step ([`engines/template.md`](?doc=engines/template.md) § 5.3) |
| the job request's run cards' values and a bench's points may stand for their items too — the same door, in their home: the type, the choices, the limits, and `null` only for an item whose unset is an answer ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.2) | refuse, as a stage's value, in the item's words — they become run settings and sweep points, and prep would otherwise refuse them first, on the machine that runs it |
| a transport description's bias list: numbers, starting at 0, no two points in one folder (`bias_token`) | refuse (the codec) — each point is one device run in its own `v<V>/` folder ([`engines/transport.md`](?doc=engines/transport.md) § 2a.10) |
| each bias point inside `bias_voltage_v`'s recommended range | **warn**, as any value |

**Two things are deliberately not checked here.**

- **The engine's version.** Nothing in the shipped system records or gates one.
  The version is known where the binary is — [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.1's run banner
  prints it — and the machine writing a description may not have the engine at
  all. Gating here would break [`execution/job-system.md`](?doc=execution/job-system.md)'s decision 3, *the machine's
  facts come from the machine's record*.
- **Declared requirements** (MPI, a GPU build, a library). Already answered twice,
  at well-defined moments: env routing derives the requirement from the deck
  (§ 5.1), and the doctor verifies prerequisites on the target
  ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 2.2). A third, hand-maintained list would only drift from
  what the deck actually asks for.

**The description's preflight states no schema fingerprint**: each row names the parameter
and the problem, which one fingerprint string could not; `task.json` carries no
`schema_fingerprint`.

**Why two of those rows are about names.** A stage name becomes a filename
(§ 2), so a name outside the set or repeated between stages produces two decks
that collide — the second silently overwriting the first, in a folder whose whole
premise is that every file in it is accounted for. Refusing costs a message;
allowing it costs a calculation nobody knows is missing.

### 6.6a Two stages that resolve to the same thing

*(user, 2026-08-07)*

**Two stages may resolve to identical settings, and that is allowed.**
Refusing would break a workflow people actually want: `tight` followed by
`tight` where the second **continues** is simply *more steps at these settings* —
the honest way to say *keep going* after a stage ran out of its step budget.
Forbid it and someone invents a token difference to get past the check, which is
worse than the thing being prevented.

**Warn on exactly one case: the later stage resolves identically *and* starts
`clean`.** Then it recomputes what the stage before it just produced and throws
that result away — always a mistake, and an expensive one.

> **What separates them is `start from`, not the overrides.** So the comparison
> is over the **resolved pair**: two stages whose effective configs are equal
> *and* whose second resolves to `clean` — its override, or the template's
> value. Comparing the other overrides alone would flag the
> legitimate case and miss nothing, which is how a warning becomes noise people
> learn to click through.
>
> This is a **warning, not a preflight row.** § 6.6's table is refusals, all of
> them before anything is written; this one says *this is probably not what you
> meant* and proceeds if it is.
>
> **`restart` is the discriminator, so it is not part of the equality test.**
> A field cannot both separate
> two stages and be part of the test for whether they are the same. Read the
> other way, the second clause would be redundant — equal configs already agree
> about `restart` — and one real recompute would slip through: an earlier stage
> that **continues** followed by an identical one that **cleans**, which redoes
> the first from scratch. So: equal *in every field but `restart`*, and the
> later one says `clean`.
>
> **Adjacent pairs only** — *"the stage before it"*. Two identical stages with
> a different one between them do not recompute each other's output.
>
> Implemented at `validation/stages.py::check_identical_stages`; the finding
> carries **no stage label**, by § 4 R3's rule — it is a fact about a pair, not
> about a member of it.

---

### 6.7 `shape` — the layout the calculation uses

**`shape` is required, and its one legal value is `"hierarchical"`**: each
stage a directory, each run a directory in it
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1). Every writer of
a description writes it — `molbuilder describe`, Task setup's Save, the
Transport tab's describe door — and nothing asks for it, since there is
nothing to choose. **The description's reader refuses any other value by
name** (`task.of`) — `"flat"` among them — its way out to describe the
calculation again; no description is rewritten.

**Why it is written down.** The description is the one artifact every `prep`,
and every reader of the folder, reads; it states how its files are kept, so a
description written for a layout molbuilder does not lay out is refused by
name rather than read as this one. The layer that names stage directories,
run directories and benchmark containers is the same for every engine and
kind, and names none of them.

### 6.8 What is not here — the job request

**How and where the calculation runs is its job request's**, a file of its own
beside this one, `job-request.json`
([`execution/job-request.md`](?doc=execution/job-request.md)): what it asks
the scheduler for (`allocation`), each run's card (`execution`), which stages
share a job (each stage's `group`), what a benchmark measures (`bench`) and
where it runs (`bench_allocation`), and when the calculation reports
(`notify`). **This file says what is computed, and
nothing else** — the rule both files keep is § 1 of that contract.

---

## 7. What prep must write

> **Scope.** What prep must write *per stage* — decks, run scripts, the
> description — is this section's; that every file of a prep appears or none
> does is [`execution/job-system.md`](?doc=execution/job-system.md) § 5.0's
> (§ 7.2 says it in a paragraph); where the files land — the levels of the
> tree, how each is named, who may write at each one — is
> [`execution/project-layout.md`](?doc=execution/project-layout.md)'s (§ 7.1
> defers); the saved history is
> [`execution/checkpointing.md`](?doc=execution/checkpointing.md)'s (§ 7.4 is
> a pointer). What stays here in § 7.3 is only the part that is about a
> *stage* — that a stage's name is its identity, and what follows from a
> description that grows.

A folder whose decks are correct on their own. Concretely, per rendered stage:

- **the cell, explicit** — the description holds cell *parameters*; prep
  computes the vectors and shifts the atoms into the frame the deck must carry
  ([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 6.2).
- **pseudopotentials resolved** per species, through the path that already
  refuses a file SIESTA cannot open (and warns what a file says of its
  physics), and written into the folder.
  ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.7 says
  the layout does not *require* co-location; putting them there is what makes
  the folder self-contained.)
- **every value the description determined**, written rather than left to an
  engine default. A field the user set must appear in the deck; a field the
  description never touched may rely on the engine's own default, which is what
  engine defaults are for. The failure this rules out is *omit-and-hope* — leaving
  out a value the calculation depends on and discovering later which default
  filled it.
- **the engine's identity group set as one**, never key by key —
  [`execution/run-identity.md`](?doc=execution/run-identity.md) § 4.
- **BENCH-MARKS declaring every line derived from a launch quantity** (§ 5.2).
- **a run script per deck**, built by the shipped builder
  ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.6). A folder of decks with no run scripts is not something
  a user can run.
- **a distinct trajectory-log basename per deck.** Two decks resolving to one
  basename would interleave their frames into a single file, and no reader
  could separate them again; and the name says which stage a log belongs to
  wherever it is read.
  **The rule: a run's log is named for the deck that produced it** —
  `<label>_<NN>_<name>.molwatch.log` beside `<label>_<NN>_<name>.fdf`. One
  naming, derived rather than declared, so there is nothing to keep in step.
  The stage's names (`runfiles.RunNames`) give the log the stage's artifact
  token, the same one the deck carries, and every reader reads it back through
  the one grammar, `runfiles.parse`, with the run's label; the token's ordinal
  keeps a listing in the order the stages ran.

**The test:** the decks are portable — an engine with no molbuilder installed
runs them correctly, a PySCF deck with the bundle of molbuilder's code it imports
beside it (`mb_pyscf.pyz`, [`engines/pyscf.md`](?doc=engines/pyscf.md) § 3),
which is the same on every machine. The run scripts are not, and are not meant
to be: they are written for a target (§ 8).

### 7.1 The layout: portable above, machine-specific below

**What this contract requires of the layout:** what every stage
shares *and any machine can read* is written once and kept apart from what one
stage produced **for one machine**. That separation is what makes the description
portable and the deck disposable.

**How that separation is realised is not this contract's to say** — it is
[`execution/project-layout.md`](?doc=execution/project-layout.md) § 1: each stage gets a
directory, each run a directory in it.

The tree below is drawn here only because § 7.2–7.4 refer to it.
[`execution/project-layout.md`](?doc=execution/project-layout.md) § 1 is the authority, and if the two ever disagree that
one wins.

```
projects/BDT-Au/optimization/bdt-relax/     ← the folder: the user typed this
├── <label>.template.toml               ← the science backbone
├── task.json                          ← what each stage tunes, and the run id
├── job-request.json                   ← how and where it runs: queue, run cards, groups
├── pseudos/  Au.psml  S.psml  …       ← shared, stored ONCE
├── 01_coarse/                         ← written by `prep`, on the target
│   ├── <label>_01_coarse.fdf             ← template ⊕ coarse ⊕ its run card
│   ├── <label>_01_coarse.run.sh          ← its run script, for this machine
│   ├── mb_monitor.pyz                 ← the monitor's one file, beside it
│   ├── Au.psml  …                     ← a real copy of the shared pseudopotential
│   └── run-0/  run-1/                 ← what each run produced
└── 02_tight/
    ├── <label>_02_tight.fdf
    └── run-0/
        ├── <label>.XV                 ← real copies, from the coarse run it continues
        └── <label>.DM                    (SIESTA names these, so they are bare)
```

**`<label>` is the `SystemLabel`, and it is the stem of every file here.** The
**run id** — the label plus the structure's formula — is a field in `task.json`
and never a filename ([`execution/run-identity.md`](?doc=execution/run-identity.md) § 2.0a). A molbuilder-named file adds
`_<stage>`; an engine-named one cannot, because SIESTA looks for
`<SystemLabel>.XV` and nothing else.

**One template, one deck per stage, and the fan-out happens at prep:**

```mermaid
flowchart LR
    T["<b>&lt;label&gt;.template.toml</b><br/>functional · basis · k-point grid<br/>every parameter — the hardware's<br/>named, not answered"]
    J["<b>task.json</b><br/>coarse: mesh 150, tol 0.04<br/>tight:  mesh 300, tol 0.01"]
    M["<b>its run card (else the catalogue's default),<br/>or prep's flags for ranks and GPUs</b><br/>for the machine it runs on"]
    DC["<b>01_coarse/&lt;label&gt;_01_coarse.fdf</b>"]
    DT["<b>02_tight/&lt;label&gt;_02_tight.fdf</b>"]
    T --> DC
    T --> DT
    J -->|"coarse's row"| DC
    J -->|"tight's row"| DT
    M --> DC
    M --> DT
```

Two decks come out, as before — what changed is **who renders them and when**.
The template is written once by the browser; each deck is written by `prep`, in
its own stage directory, for the machine that will run it.

**The deck is rendered where the machine is known, and that is not deferral for
its own sake.** Some of what goes *inside* a `.fdf` is a fact about the hardware:
the BENCH-MARKS window a `BlockSize` may use is drawn from the rank count and
whether there is a GPU (`siesta/input.py` `_block_size_bounds`), and whether
the job uses a GPU picks both the numerics (`Diag.ELPA.GPU`) and the conda
environment the run script activates — the job's GPU request
(`jobset.model.gpu_request`), the same `use_gpu` the deck writes (§ 5). A deck finished on a
laptop is either wrong for the cluster or guessing. So the parent carries a
**template** and `prep` completes it — the same shape `prep bench` already ships,
where the calculation folder is portable until the target formats it
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 2.2).

**The template is not a fill-in-the-blanks file.** It is the effective config
rendered with the machine-dependent keys left out; `prep` renders the stage's
deck from the same renderer with those keys resolved. One renderer, two moments —
not a text-substitution language.

**This is not a new layout.** It is what [`execution/job-system.md`](?doc=execution/job-system.md) § 5.2's `prep` already
builds, and its place in the wider tree is
[`execution/project-layout.md`](?doc=execution/project-layout.md), and this contract reuses that materializer rather than writing a second
one. Two of its properties are the reason:

- **Shared files have one source and are copied into every stage that needs
  them** — the calculation's `pseudos/` is the one copy of a pseudopotential,
  and each stage holds a real copy beside its deck, never a link (user,
  2026-08-24: a run directory holds everything it needs, and a link holds
  nothing; [`execution/project-layout.md`](?doc=execution/project-layout.md) § 1).
- **What a stage continues from is copied, not linked.** Stage 2 writes to
  `<label>.XV` itself; a link would send that write straight through into stage 1's
  directory and destroy the result it started from. A real copy closes it, and
  the stage's **first launch** makes it *then and there* (prep copies nothing
  from another stage's run), because the run it takes has, by default,
  already finished ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4) —
  which is the whole payoff of stages not being chained
  ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6). The read-only
  files — the deck, the run script, the monitor, the pseudopotentials — are real
  copies too: **every file in a stage is a real file, never a link.**

**Why a directory per stage.** `.XV`, `.STRUCT_OUT`, `.EIG` and every other
engine output is keyed by `SystemLabel`, which is *identical* across stages by
design. Stages sharing one folder would keep one set of results — the last.
For a framework whose purpose is managing a calculation across several
parameter sets, losing every intermediate result is a defect.

**Stages are not chained**, and what that means on disk —
no `depends_on`, no queued follow-on, nothing pointing at a file that does not
exist yet, and a **copy** made at the stage's first launch from the run it
builds on — is
[`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6's, which owns the
rule and the reasoning.

> **The rule is about a ladder: no stage of a ladder is scheduled after
> another.** A transport sweep's points run in sequence under one submission
> ([`engines/transport.md`](?doc=engines/transport.md) § 2a.11), a different relationship, and **the
> difference is what the rule is protecting.** A ladder's stages are *attempts at one answer*: whether stage 2
> should start is a judgement about the geometry stage 1 produced, and a chain
> would spend a week refining something you would have rejected. Transport's
> five stages are *one answer assembled from five pieces*: the seed's density
> and the two leads' `.TSHS` are **inputs** to the device, not results anybody
> evaluates, so there is no judgement between them to take away.
>
> **What is true without exception is the narrower sentence:** *no **stage** of a
> ladder is scheduled after another*. Whether a genuinely coupled set should get
> a representation — and stop needing a shell script — is
> [`execution/job-system.md`](?doc=execution/job-system.md) § 2 decision 6's recorded
> limit, not a rule this contract may extend to cover it.

**What this contract owns is only the part that is about a *stage*: which files
it declares.** `.XV` always, `.DM` when the config saves it, and `.CG` **only
when the run it continues from used the same relaxation method** — *"a CG state
is meaningless to a Broyden stage"*. The stage declares that as its `warm` list
with `requires_same: "optimizer"`, and the comparison is made at the launch
that takes the files, against the run it continues from
([`execution/job-system.md`](?doc=execution/job-system.md) § 4.1).

**And `restart` gets sharper.** In one directory, *continue* could only mean
"whatever ran here last" — order-of-execution dependent, and wrong if you re-ran
an earlier stage. With a subdirectory each, **`continue` means: carry from the
previous stage**, which is a fact about the description rather than about
what happened to run. `clean` carries nothing.

### 7.2 The folder appears whole, or not at all

A prep decides every deck, run script and other file with nothing written,
saves the folder's state, then writes — so a refusal writes nothing and names
the stage that stopped it, and a write cut short (a full disk) leaves the stage
not prepared, the saved state the way back. The rule is
[`execution/job-system.md`](?doc=execution/job-system.md) § 5.0 (agreement 3,
prep's checkpoints 5–6); it is why an `error` in any stage blocks the whole
prep (§ 4).

> **A prep that replaces an earlier one saves the folder's state before it
> writes anything.** A stage the description no longer contains keeps its
> files, untouched
> ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 4.2) —
> its deck and run script still there — and nothing is lost, because the
> prior state is saved: restore it, or branch from it.

The answer is not to tiptoe around such orphaned stages: the folder is under a
history ([`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 3),
and every prep that writes saves its state first (§ 9 there) — cheap enough
for every act, since text goes to git and a large file already archived is
hard-linked, not copied (§ 3.1 and § 11 *Disk cost* there). No prep touches a
launched run, its restart files among them: they belong to the calculation,
not to any one stage
([`execution/run-identity.md`](?doc=execution/run-identity.md) § 6).

### 7.3 A description grows, and a stage that has run is a record

A description is not written once and prepared once. The ordinary way a
calculation goes is **incremental**: run a stage, look at what came out, decide
the next one from what you saw, run that. So the stage list **grows over time**,
and a prep usually lands in a folder where earlier stages have already run.

**There is no fixed number of stages.** [`execution/job-system.md`](?doc=execution/job-system.md) § 4.1's three-stage ladder
is a *default set* — a shipped strategy writes the stages it runs, and a tier it
leaves out is added later from the tier presets (§ 2) — a starting proposal, not
a bound. A fourth and fifth stage decided next month are ordinary, and each
continues from the stage before it, because `restart: continue` means *carry
from the previous stage* (§ 7.1). That is the payoff of the identity being
blind to everything a stage tunes ([`execution/run-identity.md`](?doc=execution/run-identity.md) § 4): appending
a stage does not change the id, so the state is still there to continue from.

Two rules make growth safe, and both follow from one observation.

> **A stage has run when a run of it was launched** — its launch record
> (`run.json`) is in one of its run folders, a run copied in whole carrying
> its own, written as the copy's last act (`materialize.ever_launched`,
> [`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.3). That is a fact on
> disk, written once, not a flag anybody maintains —
> never read from the output, which a run still going has not finished writing.
>
> *A run of it* is the load-bearing part: the run sits in the stage's folder
> ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1), its deck beside it, and that is what ties
> what it computed to the deck. Where a stage must have *finished* — a hand-over
> builds on it by default ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4)
> — that is the run's state
> ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2).

**R4 — a stage that has run is a record, and the record is a checkpoint.** The
outputs beside a deck were made by that deck as it was, so replacing it without
keeping the old one leaves a folder whose results came from a file that no longer
exists. That is not a reason to refuse the edit — redoing a stage is ordinary
work. It is a reason for the history to exist, which § 7.2 already requires.

So the history keeps it: the folder's state is saved before the acts that
change it — which acts, and the note each writes, are
[`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 9's. What a
launched stage computes is not prepared again — its way back is
[`execution/job-system.md`](?doc=execution/job-system.md)'s *How the checkpoint supports
you*; how it runs may be ([`execution/job-request.md`](?doc=execution/job-request.md) § 5).

> `Repo.init` accepts a directory whose subdirectories hold working-dir markers
> when the root carries its description (`task.json`), which says they are this
> calculation's stages; a directory that declares nothing is refused
> ([`execution/checkpointing.md`](?doc=execution/checkpointing.md) rule L1: one
> history per calculation, at the folder `task.json` declares the root of).

#### What each saved state is called

Each saved state carries the note of the act that took it — the time, then
what was about to change, `2026-10-03 14:05:12 · before prep task group 1
(coarse), group 2 (medium, tight)` — or yours, required, when you save by hand;
and the calculation's name, in its own `Calculation:` trailer. A tag is yours
alone: nothing tags a state on your behalf. And going back costs no new verb:
restore a state, change what you like and save again — the new state's parent
is the one you restored, so both tries stay listed as alternatives, and that is
the fork, with nothing to declare or name. The rules are
[`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 9 (which
acts save, and the note each writes), rule L3 (every state carries a note, and
names its calculation), rule L4 (a tag is yours) and § 7.1 (going back and
trying something else).

**R5 — a stage's name is its identity, and renaming is rewriting.** The name is
in the deck's filename, in every output beside it, in the notes on the states
that recorded it, and in the has-run test above (a run of it launched, in the
stage's folder). Renaming a stage that has run moves all four at once, so it is an R4
event and takes an R4 saved state.
This is also why the stage's **position in the list** must never appear in a
filename: insert a stage at the front, or reorder two, and every positional
number after it shifts — silently reassigning outputs that already exist to
stages that did not produce them. **Names are stable; positions are not.**

> **A list position and an assigned ordinal are not the same number, and this
> rule only forbids the first.**
>
> | | shifts when the ladder grows? | may it be in a filename? |
> |---|:--:|:--:|
> | **position in the list** — where a row happens to sit today | **yes** | **no** — this rule |
> | **a stage's number (`NN`), kept once its folder exists** ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 4.2) | **no** | **yes** |
>
> § 4.2 is what makes the second row true: *"A stage's number is never changed,
> so a stage can only be added at the end"*, and *"insert something between 1
> and 2 is not an insertion: it is a new stage that runs from where stage 2 left
> off, and numbering it `03` is the truth"* (one door numbers them,
> `naming.stage_home`). A number that cannot shift cannot cause the
> failure this rule exists to prevent. So the artifact token is `<NN>_<name>`
> (`identity.stage_token`), carrying **both** halves: the ordinal so a
> listing of eight decks sorts into the order they ran, the name so every
> artifact of a stage can still be read back to it.

### 7.4 What the layout costs the checkpoint system

| What this layout needed | Where it now lives |
|---|---|
| **the repository at the parent**, not in each subdirectory — a per-stage repository cannot restore a shared file above it, and cannot express *branch the workflow at stage 2*, because no repository contains the workflow | [`execution/checkpointing.md`](?doc=execution/checkpointing.md) rule **L1** (one history per calculation) |
| **archive globs that match at depth** — `*.DM` does not match `<stage>/<label>.DM`, so every big binary would have gone into git as a blob, the exact outcome the archive exists to prevent | [`execution/checkpointing.md`](?doc=execution/checkpointing.md) rule **L2** (the archive matches at depth) |
| **nothing points at a file that does not exist** — this came free from stages not chaining (§ 7.1): whatever a stage continues from was copied in as a real file at that stage's first launch, so a checkpoint always holds real files | [`execution/project-layout.md`](?doc=execution/project-layout.md) § 7, invariant 4a (§ 1.6.5) |

**The general rule this leaves behind**, which is what belongs in *this* contract:
a layout decision is not finished when the folder is right. It has to be carried
to whatever reads the folder — here the checkpoint system, whose glob defaults
were written for files at one level and would silently have lost data in a tree.

---

## 8. What this contract does not own

- **The environment, activation, and how a run script finds its engine** —
  [`execution/running-a-job.md`](?doc=execution/running-a-job.md) §§ 2 and 5.
  Nothing here changes any of it. To restate only what a reader of this document
  needs: molbuilder must be installed on the machine that *preps*; the
  activation form (`conda activate` / `source activate`) and any module preamble
  come from the target machine's record, have **no default**, and writing
  any run script refuses without them; environment *names* are configurable per
  category and must never be hard-coded; `.sbatch` is emitted unless the
  target's record names a scheduler with no queue, or prep is given
  `--no-sbatch`. Everything site-specific is
  written in at prep, and at run time the run script reads only the
  allocation -- what the scheduler granted, in molbuilder's names, said by the
  job's header; for a run here, the time limit its launch tells it (`MB_WALL_S`,
  [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 3.6) -- and the
  hardware.
- **The run id, its normalisation, and the engine's identity group** —
  [`execution/run-identity.md`](?doc=execution/run-identity.md).
- **The run directory, filenames, reserved script blocks, warm-restart files, the
  project tree** — [`execution/job-contracts.md`](?doc=execution/job-contracts.md).
- **What values a stage should carry** —
  [`engines/tuning.md`](?doc=engines/tuning.md).
- **`Job.warm`, `Job.traits`, `Job.resources`, and every scheduler concern** —
  [`execution/job-system.md`](?doc=execution/job-system.md). Prep reads
  this file and turns each stage into a `Job`; **it asks for nothing this
  file does not carry**, because there are no edges left to thread.
- **Carrying a finished run into the next calculation** — **it is CITED, never
  bundled** ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 5).  A
  calculation that builds on a finished result names it explicitly — a
  finished run's folder, or a structure pair that records the run its
  geometry came from ([`engines/transport.md`](?doc=engines/transport.md) § 3.1) — and `prep` composes from it.
  A citation names ONE run, so there is nothing to guess.
- **What a checkpoint history must always hold** —
  [`execution/checkpointing.md`](?doc=execution/checkpointing.md). This contract
  says *when* a checkpoint is taken and *what it is called*; that one says what
  must be true of it afterwards, in a form a test can assert.
- **Phasing and status** — [`plans/plan.md`](?doc=plans/plan.md).
