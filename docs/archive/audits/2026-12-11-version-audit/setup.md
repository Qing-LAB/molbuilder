# Version audit: calculation setup, prep/launch and machine records

Scope: `docs/execution/job-contracts.md` § 6.1's tables *Configuration and machine*, *The calculation's
description* (without the structure pair) and *What prep and launch record*. Sources: each owner module's schema
constant and its `git log -S`, the bump commits' messages and diffs, `docs/process/changelog.md`,
`docs/configuration.md` § 5, `docs/engines/template.md` § 3, `docs/execution/job-request.md` § 8,
`docs/archive/audits/2026-11-18-f12-review/fix59-template3-review.md`, `docs/plans/plan.md`, and
`molbuilder/jobset/migrate.py` as it stands at `ddbd888fb`.

Every schema string ever in `molbuilder/` was listed from the history (`git log -p`). In these tables, these
families had more than one version or a former name: `environment`, `task`, `template`, `slot-provenance`, `job-set`,
`prepared-with`, and the run index (`run-points`, formerly `transport-points` and `vibration-phases`). Every other
family in these tables has had one version (see the end).

"Acting doors" below means prep, launch, `describe --reuses` and migrate. "Reading doors" means the Results tab,
export, `postprocess`, status, Task setup's display and the Transport tab.

---

## 0. What `jobset migrate` translates today (its code)

**Order** (`migrate_state`). `_Records.read` runs first and refuses the whole calculation, writing nothing, when any
of these is a version it does not take:
- `task.json`: it takes `task@1` and `task@2` (`task.MIGRATES`).
- each `job-set.json` (the root's and each benchmark's): it takes `job-set@2` alone. A `job-set@1` gets the way on
  "described before molbuilder 2.101.0".
- the calculation's own `warm-files.toml`: it takes `@1` alone.
- the template: it takes `template@3` alone. It reads the template through `read_template` and never rewrites it
  (`_own_template_translated`).

**The steps.** It decides each step by what a file holds, never by its version, and keeps each rewritten file
beside the new one as `<name>.pre-<rule>`:

| file | what it rewrites | rule it names | cat |
|---|---|---|---|
| `task.json` (`task@1`) | It moves the job request out into a new `job-request.json` (`allocation`, `execution`, `bench`, `notify`, each stage's `execution` and `group`). It rewrites the description at `task@2`. | 2.27.0 | C |
| `task.json` (`task@1`) | It moves a stage card's `restart` and `density_fit` into that stage's `overrides`, and `varies` gains them. It refuses a `bench` that measures either one. | 2.27.0 | C |
| `task.json` | Where `calculation` is absent, it writes `"optimization"`. | W57 (2026-10-06) | A |
| `task.json` | It removes a stage's `enabled: true` and refuses `enabled: false`. | 2026-10-03 | B |
| `task.json` | It folds a SIESTA vibration's `relax` stage into the other stages and carries its overrides. It drops that stage's row in `job-request.json` and numbers the groups again. | 2.42.0 | E |
| `task.json` | It removes `centre_junction`. | 2.6.0 | B |
| `task.json` | For a transport calculation with no `bias.voltages_v`, it writes `[0.0]`. | 2.16.3 | A |
| `task.json` | It replaces `bias.treatment` with `bias.low_bias_approximation` (`"low-bias"` becomes `true`; anything else, or a list with no word, becomes `false`). | 2026-10-08 | C |
| `task.json` (`task@1`) | It fills a notify block's missing keys with what their absence meant, and turns `every_hours: 0` into `null`. | W57 | A/C |
| `task.json` (`task@1`) | It works out each stage's `group`: a prepared stage gets its job's group, and the rule decides the others. | 2.7.0 | E |
| `job-request.json` | It takes the retired run setting `continue_retries` off every run card. | 2.60.0 | B |
| `job-set.json` (`@2` only) | It moves `program` from `resources` onto the job, and rewrites a placement's `from: "description"` as `"allocation"`. | 2.27.0 | C |
| `job-set.json` | It renames a job's `group` (a list of members) to `members`, only where `members` is absent. | 2.7.0 | C |
| `job-set.json` | It removes `asked` and `written_at`. | 2.41.0 / 2.42.0 | B |
| `job-set.json` | It fills an absent `point`, `finish`, `resumes`, `placement`, `members`, `phases` or `scratch_dir` with what the absence meant. | W57, 2026-10-07, 2.42.0, 2.22.0 | A |
| `job-set.json` | It takes `continue_retries` out of each job's `resources` and names each group to prepare again. | 2.60.0 | B |
| `environment.json`, the calculation's copy, any lower major (`record.older_record`) | It turns the `scheduler` word into the block: the kind, plus each command under the name the kind gives it, run from PATH. It renames `script_generation` to `env_init`. | 2.10.1; 2026-10-02 | C |
| a run's files | It renames `<stem>-run0<role>` to `<stem><role>`. It leaves a run as it is for any of five reasons (`job-request.md` § 8). | 2.60.0 | file names |

**It reads these and never rewrites them:** the template, `<label>.source.molstruct.json`, `slot-provenance.json`,
and the composed junction. It refuses each one at a version it does not read. For the composed junction it answers
by the calculation's state instead.

**What it reaches today.** Every calculation described before 2.101.0 holds a `template@2`, which `_Records.read`
refuses before any step. So none of the steps above reaches a calculation an older molbuilder wrote. A calculation
described at 2.101.0 or later is written current. `docs/plans/plan.md` (line 545) says the same: *"`jobset migrate`
reaches nothing it translates: every file it rewrites belongs to a calculation described before 2.101.0, whose
template it refuses first."*

The `task@1` split has a second block of its own: a prepared `task@1` calculation also holds a `job-set@1`, which
`_Records.read` refuses too.

Yet the description's reader (`task.of` → `_written_before`) still tells a person with a `task@1` file, or a
description missing one of the rules' keys, to run `jobset migrate`. The § 6.1 family row and `job-request.md` § 8
still name it as the way on.

**What it never translated, or no longer does:**
- `job-set@1`, `prepared-with@1`, `template@1`/`@2`, `slot-provenance@1`.
- The run index's `transport-points@1` and `vibration-phases@1`. Version 2.55.0 translated both; 2.60.0 removed that
  (`6231d0937`; the user: "ignore the migration").

---

## 1. Configuration and machine

### `molbuilder.json` — no version
It carries no `@N`. A retired key is refused, naming what to write instead (`configuration.md` § 4). No steps.

### `environment.json` — `molbuilder/environment@1` → `@2` → `@3` (`scheduler/record.py`; `molbuilder/environment.py` until it moved)

**Today:** `Environment.from_dict` reads `@3` alone.
- This machine's record, or a named target's, of another major is refused (`MachineRecordUnreadable`). The way on is
  `jobset probe --write` on that machine.
- A calculation's copy of a lower major is rewritten by `jobset migrate` (§ 0), but no such copy is reached today
  (§ 0).
- `configuration.md` § 5 states the family's own rule: *"A major version moves whenever a field changes what it
  means… A field added moves nothing — `manager_run` reads as not measured in a record without it."*

| step | commit, date, release | what changed (keys) | cat | read by a calculation, or by readers only | verdict | keys affected (for "needed") |
|---|---|---|---|---|---|---|
| @1→@2 | `8b19009d9`, 2026-08-17, before numbered releases (version string 1.1.0) | **Added `domains`**: each reachable (`name`, `partition`, `qos`, `max_time`, `node_type`, `max_cores`, `max_mem_gb`, `gpu`) and its extra columns. **`site.qos`** "became a field something actually writes".<br><br>The commit gives this reason in the code: *"`from_dict` tolerates missing keys, so an @1 record would parse — and would read as a cluster with no reachable domains, which is indistinguishable from a real cluster where you hold no QoS."*<br><br>Today `site.qos` is written by nothing (`record.py:835`; `configuration.md` § 5: "`Site.qos` stays `None`, on purpose"). | A | `domains` is read by **prep** (acting): it is the queue menu a placement is checked against (`runtime_config.routing_of`). Readers: `jobset machines`, the This machine tab, a re-probe. `site.qos`: nothing reads it today. | not needed. An `@1` record lacks `domains`; read by key, it is "not probed", not "none". **Fact:** migrate today rewrites an `@1` copy with `domains: []` (the `from_dict` default), which is the reading this bump was made to prevent. | — |
| @2→@3 | `b74276bda`, 2026-10-17, version string 2.10.1 at the commit (migrate's rule `2.10.1`; the next version string, 2.10.2, came the same day) | **`scheduler`**: before, a word (`"slurm"` or `"workstation"`), its commands found on PATH. Now a block, `{kind, submit, query, cancel, cluster}`: the kind (`scheduler/kinds.toml`) and where each command is.<br><br>Migrate's reading: the word becomes the kind, and each command gets the kind's own name, "run from PATH as before".<br><br>Not part of this bump: `script_generation` was renamed `env_init` on 2026-10-02, inside `@2`. | C (the word becomes the kind, same meaning); the command paths are new facts (A) | Acting: **launch** sends with the calculation copy's submit command and asks whether there is a queue; **prep** writes a header in the kind's language. Readers: `molbuilder jobs` and status asking the queue, the This machine tab. | not needed | — |

### `report-cards.json` — one version
`molbuilder/report-cards@1` since `aff58812a` (2.23.0, 2026-10-19). Any other version is refused.

### `data/jupyter.toml` — one version
`molbuilder/jupyter@1` since `f5634ba11` (2026-09-15).

---

## 2. The calculation's description

### `task.json` — `molbuilder/task@1` → `@2` (`task.py`)

**Today:** `task.of` reads `task@2`.
- A `task@1` file is refused naming `jobset migrate`. So is a `task@2` file missing a rule's key (`_written_before`).
- Any other version is refused with "described before 2026-11-04: describe the calculation again"
  (`calcdirs.SETUP_SINCE`).
- Migrate takes `task@1`, but refuses every such calculation first for its `template@2` (§ 0).

| step | commit, date, release | what changed (keys) | cat | read by a calculation, or by readers only | verdict | keys affected (for "needed") |
|---|---|---|---|---|---|---|
| @1→@2 | `2ef5e3311`, 2026-10-21, 2.27.0 | **Moved out** into the new `job-request.json` (`job-request@1`): the top-level `allocation`, `execution` (the calculation's run card), `bench` and `notify`, plus each stage's `execution` (its run card) and `group`.<br><br>**Moved into a stage's `overrides`**: a stage card's `restart` and `density_fit`, with `varies` gaining them.<br><br>The description's other keys did not change (in the `task.py` diff, the top-level key list loses exactly those four). | C | Acting: **prep** reads the run cards, the allocation, the groups and a benchmark's plan; `restart` and `density_fit` reach the deck. **Launch** read the groups, before 2.101.0, and carries `notify` to the run's reports. Readers: Task setup (both records), status (groups), prepared-with's `run_card` note. The Results tab and export read the description's other keys (`label`, `calculation`, `stages`, `bias`, `slots`), which did not change. | not needed | — |

**Changed inside `task@1`/`@2` without a bump.** Migrate translates each of these by content (§ 0):
- `calculation` absent (W57)
- `enabled` (2026-10-03)
- `centre_junction` (2.6.0)
- the voltages (2.16.3)
- `bias.treatment` → `bias.low_bias_approximation` (2026-10-08)
- groups (2.7.0)
- the folded `relax` stage (2.42.0)

**And one change of meaning without a bump, at 2.101.0.** A SIESTA vibration stage's `stages[].overrides` may name
`optical_energy_max` or `optical_broaden`, and that number is in the catalogue's unit of its time: Ry before 2.101.0,
eV since. `task.json` stayed `@2`; only the template's refusal covers it (see `template@3` below).

### `task.1st.json` — one version
`molbuilder/task-handover@1` since `9b3f00400` (2026-08-16).

### `job-request.json` — one version
`molbuilder/job-request@1` since `2ef5e3311` (2.27.0). Changed inside `@1`: `continue_retries` came off run cards
(2.60.0; migrate takes it off).

### `<label>.template.toml` — `molbuilder/template@1` → `@2` → `@3` (`template.py`)

**Today:** `read_template` → `check_schema` reads `@3` alone.
- `@1` and `@2` are refused at every door with *"it belongs to a calculation described before molbuilder 2.101.0:
  describe the calculation again"* (`calcdirs.TEMPLATE_SINCE`). That includes prep, Task setup's folder and Save,
  the reuse door, `summarize` and export (`calculation.open`), and migrate.
- `launch task` and `status` open a prepared calculation "as prepared". They keep the template's refusal as `unread`,
  but they still need `job-set.json` to read, and every pre-2.101.0 job set is `@1`.
- Migrate never rewrites a template.

| step | commit, date, release | what changed (keys) | cat | read by a calculation, or by readers only | verdict | keys affected (for "needed") |
|---|---|---|---|---|---|---|
| @1→@2 | `bba4960cf`, 2026-08-13, before numbered releases (version string 1.1.0) | **Renamed:** the top-level `engine` (a string) became `engines` (a list).<br><br>**Added on each item:** `category` (required), `engines`, `resolver`.<br><br>**Retired:** each item's `section`.<br><br>The commit: *"a @1 file's `engine` string is still read as a single-element list, because that is exactly what it meant"*. But the `@2` reader called `check_schema(@2)` first (`persist.check_schema` compared majors then), so an `@1`-stamped file was refused anyway. The tolerance served only a `@2`-stamped file that spelled `engine`. 2.101.0 removed it. | C (`engine`→`engines`), A (`category`, `engines`, `resolver`), B (`section`) | `engines`: **prep** (acting), which narrows the template to one engine before reading it; also every surface. `category`: surfaces only (the commit: "a category CANNOT change the deck"). | not needed | — |
| @2→@3 | `24db82f63`, 2026-12-09 (changelog: 2026-12-08), 2.101.0 | **Same item names, new unit (Ry → eV)** for SIESTA's `optical_energy_max` (`Optical.Energy.Maximum`) and `optical_broaden` (`Optical.Broaden`). The deck now writes `… eV`.<br><br>**The catalogue moved with them:** defaults 3.0 Ry → 20.0 eV and 0.002 Ry → 0.027 eV, the ranges, `tightens = "up"`, and tier advanced → basic.<br><br>No other key of the file changed. The same release retired the reader's in-`@2` translations (below). Reason: changelog, `fix59-template3-review.md`, `calcdirs.TEMPLATE_SINCE`. | **D** | Acting: **prep** writes the deck's `Optical.Energy.Maximum` and `Optical.Broaden`, and the run's size estimate (`siesta/vibration_phases.py`). Readers: Task setup shows the values; status, the Results ladder and Task setup compare them in the "changed since prepared" note (`prepared-with` `settings`). The results' readers take the width from the run's deck keyword, with its unit (`spectra/raman.py` → `parse_fdf_params(...).optical_broaden_ry`), not from the template. | **needed** | **`item.optical_energy_max.value`** and **`item.optical_broaden.value`** of a template written before 2.101.0. Only a SIESTA vibration's template carries them. Every other key of a `template@2` means what it meant.<br><br>Facts beside them: such a file states each item's unit (`unit = "Ry"`, written by `_item_payload`), and `written_by` (written since 2.1.0). The same two names hold a number in the old unit in `task.json` `stages[].overrides` (`task@2`, not bumped) and in `prepared-with.json` `stages.<s>.settings` (bumped in the same release for other reasons). |

**Changed inside `template@2` without a bump.** These were handled by `written_by`, the reader and migrate until
2.101.0, which removed those rules. Every `@2` file is refused today.
- **2.1.0** (`6c518057c`, 2026-10-11): what a 0 means for `negf_neq_eta_ev` and `tbt_contours_eta_ev`. Before:
  "not set", so the engine's rule applied, "a tenth of the leads' broadening". Since: no broadening on the device.
  It was told apart by `written_by` < 2.1.0. That is a D without a bump.
- **M6** (`c71ba618f`, 2026-09-29):
  - `spin` ("PySCF's 2S") and `spin_total` ("SIESTA's Spin.Total") were replaced by `unpaired_electrons`
    (`MIGRATED_ITEMS`).
  - The code comment removed at 2.101.0 says an older PySCF `method = "RKS"`, read under the DFT/HF vocabulary,
    "is read as Hartree-Fock".
- **Retired items** (`RETIRED_ITEMS`):
  - `es_top_n` and `es_threshold` (2026-09-28)
  - `optimizer` (2026-09-29)
  - `copy_psml` (2.10.0)
  - `md_*` (2.40.2)
  - `continue_retries` (2.60.0)
  - SIESTA's Raman selector (2.45.0; migrate stated Compute Raman and Raman for from it)
  - `displacement_amplitude_ang` (2.89.0; migrate stated the probe's temperature)
- **2.27.0**: a template stopped holding run settings.

### `warm-files.toml` — one version
`molbuilder/warm-files@1` since `94c13f632` (2026-08-12). This covers both the engine package's copy and a
calculation's own.

### `slot-provenance.json` — `molbuilder/slot-provenance@1` → `@2` (`transport/compose.py`)

**Today:** `compose.read_provenance` refuses `@1`, with the family's way on: a new transport calculation of the same
junction. Migrate refuses it by name.

| step | commit, date, release | what changed (keys) | cat | read by a calculation, or by readers only | verdict | keys affected (for "needed") |
|---|---|---|---|---|---|---|
| @1→@2 | `e70508117`, 2026-10-14, 2.10.0 (RMP R5) | **No key of the record changed.** The dict written before and after holds the same keys: `kind`, `swap_electrodes`, `slot`, `citation`, `files` and what it says. Only the `schema` string moved.<br><br>**What moved is beside it:** the composed junction's order record (which of TranSIESTA's atoms is which of the person's). It was `atom-permutation.json` (`atom-permutation@1`, retired in this commit) and is now in the junction's own sidecar. The code comment: *"`@2`: the junction's sidecar carries its order record"*.<br><br>At 2.10.0 an `@1` record was "read as none and prep composes the junction again (I9)". Today it is refused. | F (for this record's keys) | Acting: **prep**, for a transport rung (whether to compose the junction; its `citation`; its `files` hashes), and **`describe --reuses`**. Readers: summarize's transport record, the Transport tab's pick, Task setup. | not needed for its own keys | — The atom-order change belongs to the composed junction pair (`junction.xyz` + `.molstruct.json`). In an `@1` calculation its atoms are in TranSIESTA's order and its order record lies in `atom-permutation.json`: that is the structure pair's part of this audit. |

---

## 3. What prep and launch record

### `job-set.json` — `molbuilder/job-set@1` → `@2` (`jobset/model.py`)

**Today:** `JobSet.from_dict` reads `@2` alone.
- `@1` is refused: *"it belongs to a calculation described before molbuilder 2.101.0: describe the calculation
  again"* (`calcdirs.PLAN_SINCE`). That covers prep, launch, migrate, status (the stage is said *unreadable*), and
  `calculation.open` behind export and `postprocess.list_runs`.
- Every job must hold every one of `JOB_KEYS`.

| step | commit, date, release | what changed (keys) | cat | read by a calculation, or by readers only | verdict | keys affected (for "needed") |
|---|---|---|---|---|---|---|
| @1→@2 | `24db82f63`, 2.101.0 | **Each job gains what its prep resolved:**<br>- `group`: the group's number<br>- `continues_from`: the stage its first launch continues from<br>- `beside_deck`: the files that travel with its deck<br>- `point_folders`: a transport rung's points by folder<br><br>Before, launch and status worked these out again from the description, the job request and the catalogue. The changelog: "where it was to be read whole, its missing records worked out from the catalogue and the rows".<br><br>The reader's "written before" path, which named migrate, was removed. | A | Acting, **launch**: `continues_from` (which stage's run it takes), `beside_deck` (what it copies into a run), `point_folders` (which points it opens and walks), `group` (which job it sends). Acting, **prep**: reads the plan to merge rows.<br><br>Readers: status (`group`, the next step), Task setup's *Continue from* card, the Results ladder, the prepared-with notes, and summarize's transport record (a rung's points, through `point_folders`). | not needed: an older plan lacks these, so it is incomplete, not wrong | — |

**Key name reused.** In `job-set@1` before 2.7.0, a job's `group` was its members' names (a list). It was renamed
`members` at 2.7.0 without a bump. In `@2`, `group` is the group's number (an integer). A plan from before 2.7.0 holds
`group` with the other meaning; the type (list or integer) tells them apart.

**Changed inside `@1` without a bump** (migrate's job-set steps, § 0):
- `program` moved onto the job (2.27.0)
- `asked` and `written_at` retired (2.41.0 / 2.42.0)
- an absent key's meaning (W57, 2.22.0, 2.42.0)
- `continue_retries` came out of `resources` (2.60.0)

### `prepared-with.json` — `molbuilder/prepared-with@1` → `@2` (`jobset/prepared_with.py`)

**Today:** `_stages_in` reads `@2` alone.
- `@1` is refused (`RecordUnreadable`, "described before molbuilder 2.101.0").
- Each stage's entry must hold `settings`, `points`, `run_card` and `flags`.
- `changes()` turns any such refusal into a note, *"not compared with what it was prepared with: …"*, never a
  refusal.
- Prep's `record()`, merging over an `@1` file, raises.

| step | commit, date, release | what changed (keys) | cat | read by a calculation, or by readers only | verdict | keys affected (for "needed") |
|---|---|---|---|---|---|---|
| @1→@2 | `24db82f63`, 2.101.0 | In each stage's entry:<br>- **removed** `point_folders`: the points' folders are now read off the job's row (`Job.point_folders`)<br>- **added** `flags`: the values prep's command line gave (`--np`, …), never compared, only said beside a run-card difference<br>- `settings`, `points` and `run_card` unchanged<br><br>Inside `@1`, an entry missing a recorded key was read as "not recorded". | B + A | **Readers only** for what it compares: status, Task setup, the Results ladder and launch's note ("Launch decides nothing by it"). **Prep** reads it only to carry the other stages' entries into its rewrite. | not needed | — |

**Facts.**
- § 6.1's way-on table disagrees with itself. Its "prep and launch records" row lists `prepared-with.json` among the
  records that have "had one version under its name". Its "calculation setup" row says `@1` is refused.
- A SIESTA vibration stage's `settings` hold `optical_energy_max` and `optical_broaden` in the unit of their time (Ry
  before 2.101.0).

### `<stem>.points.json`, a run's index — `transport-points@1` and `vibration-phases@1` → `molbuilder/run-points@1` (`runpoints.py`)

**Today:** `runpoints.read_index` reads `run-points@1` alone and has no `former` names.
- A 2.53–2.54 transport index (`transport-points@1`) is "a file of another schema" (`persist.ANOTHER_SCHEMA`). It is
  refused as a `LaunchRecordError` and said on the stage's row.
- A 2.42–2.54 SIESTA vibration run kept its index as `<stem>-run0.phases.json` (`vibration-phases@1`). That is another
  file name, which the index reader does not look for.
- 2.55.0's migrate translation of both was removed at 2.60.0.
- § 6.1 names only `transport-points@1` as a former name of this index.

| step | commit, date, release | what changed (keys) | cat | read by a calculation, or by readers only | verdict | keys affected (for "needed") |
|---|---|---|---|---|---|---|
| `transport-points@1` → `run-points@1` | `912452ed4`, 2026-10-30, 2.55.0 (`transport-points@1` since `e239729ac`, 2.53.0) | **Renamed and reshaped.** From 2.55.0's translation (`_index_of_2_54`):<br>- **Moved:** the top-level `computes`, `pair`, `leads`, `spin` and `weights` went under `facts`; each point's `frame`, `frame_words`, `bias_v` and `window` went under that point's `facts`.<br>- **Reshaped:** `needs` went from one name to a list.<br>- **Added:** `stage`, `record`, and each point's `phase`, `round` and `planned_by`.<br>- **Kept as written:** `rel`, `words`, `must_hold`, `verdict_counts`, `taken_from`, and the stamps (`started`, `ended`, `exit`, `verdict`, `not_run`). | C + A | Acting: **launch** again (what is still to run, what a point continues from); a point taken over (`taken_from`, `transport.reuse`); the job's own monitor. Readers: status, the Results tab, summarize's transport record. | not needed | — |
| `vibration-phases@1` → `run-points@1` | `912452ed4`, 2.55.0 (`vibration-phases@1` since `ac78d4b32`, 2.42.0; its file was `<stem>-run0.phases.json`) | **Another file name and schema.** From the same translation:<br>- **Moved:** the top-level `phases` and `selection` went under `facts`; `calls[]` became `points[]`, each call's `phase`, `name`, `mode`, `side`, `frequency_cm1` and `dq_amu12_ang` going under the point's `facts`.<br>- **Reshaped:** `record_error` became `step_error {what, error}`.<br>- **Kept:** `finish` and the stamps.<br>- **Added:** `rel`, `words`, `round`, `needs`, `must_hold`, `verdict_counts` and `planned_by`, computed from the kind's phases table (the code: "the same answers launch writes today"). | C + A | The same doors as the row above, for a SIESTA vibration. Readers also include the Raman view and the optical data, which name points by their words. | not needed | — |

### One version each (prep and launch)
- `calcdir.json`: `molbuilder/calcdir@1` since `76282e717` (2026-09-19).
- `run.json`: `molbuilder/run-launch@1` since `b8998d7a4` (2026-08-10).
- A sequence's launch record: `molbuilder/sequence-launch@1` since `99f91c58d` (2.26.0, 2026-10-21).
- A job's address: `molbuilder/job@1` since `cd62d7340` (2026-10-17).
- `notified.json`: `molbuilder/run-notified@1` since `ac78d4b32` (2.42.0, 2026-10-26).

These carry no schema: the decision ledger, the pipeline log and the checkpoint MANIFEST.

### Not file schemas, and retired families
**Parse-side tags.** `job-set/v1`, `run-points/v1`, `run-notified/v1`, `vibration-phases/v1` and `transport-task/v1`
appear in the history, but they are the parse registry's result tags, not on-disk schemas. `65f83a892`'s note: "the
on-disk schema is `jobset.model.SCHEMA`, and this is the parse-side name".

**Retired families in the history, with no reader today:**
- `run-config@1` (`run-config.toml`, 2026-08-19 to 2026-09-02)
- `checkpoint-config@1` (retired 2026-08-08)
- `bench-manifest@2` (retired 2026-08-12)
- `atom-permutation@1` (retired at 2.10.0)

---

## 4. What the reading doors need of these records today

**Export and the run list.** `postprocess.export` and `list_runs` open the calculation through `calculation.open`
(not "as prepared"). That open asks:
- the description: `task@2`
- the template: `template@3`
- the job request: `job-request@1`
- the plan: `job-set@2`

So a reading door to a calculation's results is refused for a calculation described before 2.101.0, by its template
and its plan alone. Neither of those changed a result's meaning; the template's only change of meaning is the two
optical values.

**`launch task` and `status`** open "as prepared". They keep a template or job request that does not read as
`unread`, but they still need `job-set.json` to read.

**A transport data file copies records whole.** It copies the description, the template's text and the job request
whole (`transport/datafile._records_of`).

**The Results tab** lists the files and opens a calculation whose ladder does not read, saying it *unreadable*
(§ 6.1).

---

## Summary

| family | steps | needed | the needed ones |
|---|---|---|---|
| `environment` | 2 (@1→@2, @2→@3) | 0 | — |
| `task` | 1 (@1→@2) | 0 | — (but a same-name change of unit without a bump: `stages[].overrides.optical_energy_max` / `optical_broaden`, at 2.101.0) |
| `template` | 2 (@1→@2, @2→@3) | 1 | `template@3` (2.101.0): `item.optical_energy_max.value` and `item.optical_broaden.value` went from Ry to eV |
| `slot-provenance` | 1 (@1→@2) | 0 | — (its keys did not change; the atom-order change is the composed junction pair's) |
| `job-set` | 1 (@1→@2) | 0 | — |
| `prepared-with` | 1 (@1→@2) | 0 | — |
| run index (`run-points`) | 2 renames (`transport-points@1`, `vibration-phases@1` → `run-points@1`) | 0 | — |
| `molbuilder.json`, `report-cards`, `jupyter`, `task-handover`, `job-request`, `warm-files`, `calcdir`, `run-launch`, `sequence-launch`, `job`, `run-notified` | one version each (`molbuilder.json` none) | — | — |

**In all: 10 steps, 1 needed.** That one is `template@3`'s two optical values.

**Same-meaning changes made without a bump**, found along the way:
- `template@2`'s 0 for `negf_neq_eta_ev` and `tbt_contours_eta_ev` (2.1.0)
- PySCF's `method` vocabulary at M6
- `task@2`'s two optical overrides (2.101.0)
- the `job-set` key `group`, reused at `@2` (a list before 2.7.0)

**`jobset migrate` today reaches nothing it translates.** Every calculation those steps apply to holds a `template@2`,
which it refuses first. The description's reader and § 6.1 still name it as the way on.
