# Testing — the strategy, the layers, and the browser tests

**Role:** process
**Domain:** process
**Companions:** [`process/conventions.md`](?doc=process/conventions.md) — the guard tests
that enforce the conventions; [`process/package-layout.md`](?doc=process/package-layout.md)
— where `tests/` sits; [`ops/installation.md`](?doc=ops/installation.md) — the
conda envs the backend tests run against.

Most of the suite is fast Python unit/module tests you'll write constantly; a
smaller set drives a real browser. This doc is the map: the pyramid,
where tests go, how the front-end JS is tested without a browser, and the handful
of Playwright patterns that keep the e2e tests from being flaky.

## 0. Three tiers — what a person runs, in development and in the field

molbuilder is checked in three tiers, each answering its own question. On a new
installation run them in this order; in development, run the tests your change
touched (§ 6.1), and a tier whole only when the change reaches that far.

| tier | answers | where | needs | command |
|---|---|---|---|---|
| **1 · basic** | is molbuilder installed whole, and does it do what its contracts say? | anywhere — the development box, a fresh install | the `molbuilder` env; no engine, no browser, no scheduler | `"${CONDA_PREFIX:?}/bin/python" tools/testrun.py run none2e` |
| **2 · field** | does molbuilder work with **this** target — its scheduler, its queues, its environments? | the target machine, or here with its machine record | the target's machine record, made there by `jobset probe --write`; for a field run, its engine environments | `MOLBUILDER_FIELD_RECORD=<record> "${CONDA_PREFIX:?}/bin/python" tools/testrun.py run field`, then a field run (below) |
| **3 · e2e** | does the science come out right, and does the whole workflow — the pages, the road, the engines — hold together? | a machine with the engine environments and a browser | `molbuilder-siesta`, `molbuilder-pySCF`, Playwright's Chromium | `"${CONDA_PREFIX:?}/bin/python" tools/testrun.py run e2e` — on the person's word: it runs real engines |

### Tier 1 — the basic suite: installation and correctness

**What it holds**: what molbuilder PREPARES, driven the way a person drives it
— the road up to the run (`molbuilder describe → prep → launch --dry-run`; the case
tables, § 6) and the one function that writes or reads the script folder: the
deck, the run script, the walk, the plan — and machine records written in
molbuilder's own format to describe a machine — its cores, its queues and their
limits — to the logic that reads them *(user, 2026-10-08: "our api is not siesta
engine. it's prep script for engines including siesta")*.  **No engine runs in
it, fake or real**: the suite's `siesta`, `tbtrans` and `mpirun` are a tripwire
that fails a basic test reaching one — a run script it executed, a launch it
sent, a version it asked (`conftest._TRIPWIRE`) — and **no scheduler either**:
every command the scheduler table names, for every kind (`scheduler/kinds.toml`:
submit, query, cancel, the cluster's), and `srun` and `salloc`, refuses, so no
test submits, queries or cancels a real job on a login node.  **No engine output, saved or
typed**: a test that needs what an engine writes — a `.out`, an `.MD.nc`, a
`.FC`, a spectrum a run derived, what a stage builds on from a run, what a
launch continues from, how a run ended, what a citation composes, what the
monitor or a viewer makes of a run — is a tier-3 test that makes the run
*(user, 2026-10-06: "when a test need siesta's output why is it not part of a
e2e test?"; 2026-10-08: "when something reads the output of \"siesta\" output
that's an end to end by definition")*.
`tests/fixtures/` holds an engine's INPUTS only — the real pseudopotentials a
live run needs and the screening reads (`tests/fixtures/psml/README.md`).
**Two named exceptions** *(the user, 2026-11-28: "Widen the exceptions")*,
§ 6a's: the model molecules whose modes are known on paper, built as the
result's reader builds a vibration (`tests/support/model_vibration.py`), and
the carried runs molbuilder ships with its example notebook — the PySCF
methanol and the SIESTA CO₂, made down the road by `tools/make_example_runs.py`
— read through the doors a person uses (`tests/test_the_bond_check.py`).

**Lean on API and framework tests** *(user, 2026-10-04: "you have to rely on
more api and framework test rather than fucking e2e test. e2e test is only
necessary when i say so")*. A test that needs a run is *"either disassembled
into api tests of individual parser/action functions that works on the script
dir, or merged into real e2e functions"* (2026-10-08): the first is tier 1, the
second tier 3. A browser or a real engine in a test is for when the user asks
for one.

**What it never holds** *(user, 2026-10-04, 2026-10-06: "the whole default test set
should never be based on fabricated text")*:

- **fabricated text** — engine output typed into a file (`.out`, a log), a
  scheduler's answer typed into a parser (`sinfo`, `sacctmgr`, `scontrol`), a
  command's answer swapped in-process. Text a machine or an engine prints is
  read where it was printed: tier 2 and tier 3;
- **a hand-built product** — a job set, a run record or a result made by hand
  where molbuilder makes it, or a state the road never reaches;
- **an expectation copied from the code** — an expected value is the
  contract's; a test that disagrees with the code names the code's defect, and
  is never edited to match what the code just printed.

**When a basic test fails**, ask first whether it stands on fabricated text or a
hand-built state: such a test is retired, never updated. Then whether the rule it
cites holds (§ 3b) — a test is not an authority.

### Tier 2 — the field: molbuilder on the target environment

On each machine molbuilder will run jobs on — a cluster, or a workstation — two
steps:

1. **Its machine record, probed there, and read.** On the target: set its `env_init`
   (`molbuilder envs init-config`), then `molbuilder jobset probe --write` — for a
   cluster prepared for from elsewhere, `--name <name>`, and its machine record copied to
   `~/.config/molbuilder/environments/<name>.json` on the machine you prep from
   ([`execution/preparing-for-another-machine.md`](?doc=execution/preparing-for-another-machine.md)).
   Then the field test reads it, here or there:

   ```bash
   MOLBUILDER_FIELD_RECORD=~/.config/molbuilder/environments/<name>.json \
       "${CONDA_PREFIX:?}/bin/python" tools/testrun.py run field
   ```

   It holds the machine record to its contract
   ([`configuration.md`](?doc=configuration.md) M-2,
   [`execution/scheduler.md`](?doc=execution/scheduler.md) R13/R14): each machine fact a
   number or unknown, each queue named whole, each time limit one the scheduler takes,
   the answers of one question arriving together. It asserts nothing about what
   a site's scheduler prints — the probe read that, on the machine. On a
   cluster, run ON it, it also asks the scheduler about a held H2's line
   (`launch task --mode ask`): asked once with its kind's ask, the answer read
   as a start time, nothing submitted or recorded — the machine record's submit command
   declared as a gate that passes a question to the probed one and refuses
   anything else (`test_ask_the_target.py`); and it asks the scheduler about a
   job it holds, whoever's, and reads its state with the scheduler's reason
   for it, as `molbuilder jobs status` says it, and about an id it has
   forgotten (`test_the_queue_says_why.py`). `tests/field/` is collected only
   when a machine record is named; tier 1 never sees it, and its scheduler's submit
   command — where the machine record says it is, off PATH — writes each call down and
   refuses it: what a scheduler answers is read here, never typed into a basic
   test. So too what the machine's other tools say: `nvidia-smi` reaching the
   load widget, the `[MACHINE]` line and the GPU recipes' CUDA version; the env
   manager's registry, on an empty env made under the test's own home; and, in a
   scheduled job, the monitor against what the job asked for
   (`test_the_monitor_reads_its_job.py`, run with `srun`, as its header says).
2. **A field run.** The smallest real job, on the road, on the target: `molbuilder
   describe` a held H2, `jobset prep task --group 1 --target <name>`, then on the target
   `jobset launch task --group 1` with its mode, `jobset status`, and the Results tab.
   It shows the run script enters the target's environments, the header is one
   its scheduler takes, and the run's records read back -- the job id, the
   queue, time limit and memory it was sent with, `queued as job <id>` while it
   waits: what the basic tier no longer stages with a scheduler's typed answer. A failure here is the
   target's machine record or its environments, said by the refusal: fix it there and
   probe again.

### Tier 3 — e2e: the science and the workflow

The `*_e2e.py` batch: real engines — SIESTA, TranSIESTA, TBtrans, PySCF — on
the smallest system that shows the mechanism (H2; H2O at most; a
hydrogen-chain junction for transport — the user, 2026-10-04: *"run are
supposed to verify mechanism ... a Au-BDT-Au is too much"*), their results
checked against measured or published values (§ 3b, *the one exception:
scientific validation*) or the contract's rules, and the browser walks through
the pages (Playwright, § 5). **One pass makes each run once** *(user,
2026-10-08: "it should be integrated/merged with existing e2e tests so one run
of e2e would produce all information")*: a run several modules read is a
session fixture (`tests/support/real_runs.py`; the road's runs read in
`tests/test_the_road_on_real_runs_e2e.py`, the junction's in
`tests/test_transport_on_a_real_junction_e2e.py`), a run one module reads is
that module's, and every check is an assertion on a run the pass already
makes. It is slow and
spends the machine's cores: run it on the person's word, after tiers 1 and 2
pass.

**Every molbuilder task an e2e test runs goes through the framework** *(the
user, 2026-11-29: "any e2e test should be designed to use existing framework
to run any task, make sure of that")*: described, prepared (`jobset prep`)
and launched (`jobset launch`) as a person does. A run's own steps — a
vibration's plan and record steps, a report step, a plugin — are its job's,
run by its launch, never by hand; a run altered while it goes is altered
while its launch goes (`tests/test_siesta_vibration_e2e.py`'s `stopped` and
`prepared_again_while_it_goes`); no hand script stands in for a step. A step
the contract tells a person to run is the road: the Makov–Payne script prep
writes beside a charged run's deck (`runfiles.MAKOV_PAYNE_SCRIPT`), and a
run's result consolidated (`jobset consolidate`,
[`execution/job-system.md`](?doc=execution/job-system.md) § 5.3). **The
named exceptions** *(the user, 2026-11-29: "Keep them as named
exceptions")*: an engine's own answer used as an independent reference —
PySCF alone, its Hessian and thermochemistry, in `tests/test_vibration_e2e.py`;
probes of the engine binary — `tests/test_siesta_keyword_smoke_e2e.py`,
and `tests/test_transport_keywords_exist_in_the_binary_e2e.py`'s `strings`;
and a probe of what ships beside a job — the monitor's files read under a
job's python with molbuilder absent
(`tests/test_monitor_watches_a_live_run_e2e.py`,
`test_every_file_that_ships_beside_a_job_reads_the_run_without_molbuilder`)
*(the user, 2026-11-29: "Name it an exception")*.

## 1. The pyramid — pick the lowest layer that covers the contract

Tests are marked by **layer** — a test's layer, not the import layers L1–L3
of [`architecture.md`](?doc=architecture.md) § 3 — and the marker is orthogonal
to the directory (a `tests/spectra/` file can hold unit *and* integration
tests). The markers, from
`pyproject.toml`:

| Marker | What it tests |
|---|---|
| `unit` | a pure helper — no I/O, no globals (microsecond cost) |
| `module` | one submodule's public surface, end to end |
| `interface` | the contract between two modules (a registry, a severity map, a shape) |
| `integration` | several subsystems agreeing on one shared fact |
| `smoke` | subprocess-runs an engine on what molbuilder wrote (slow; needs its engine's env, § 3) |
| `e2e` | a `*_e2e.py` file's tests, marked at collection: a real browser or a real engine (slow) |
| `slow` | > 1 s (`make test` skips them) |
| `engine` | starts a real SIESTA / TranSIESTA / PySCF process, itself or through a fixture; such tests run one at a time; set at collection through a fixture declared to make a real run, written by hand only where a test's own body starts the engine (§ 6.1a) |
| `needs` | what a test's own body needs of the machine beyond the host env (an env, the env manager, a GPU), stated with `support.tooling.needs`; skipped where one is unmet (§ 3) |

The rule of thumb: **cover a contract at the lowest layer that can see it.** A
severity-map bug is an `interface` test, not an e2e click-through. e2e is for the
things only a real browser exposes.

Config worth knowing (`pyproject.toml`): `testpaths=["tests"]`,
**`pythonpath=["."]`** (so the in-tree package imports without `pip install -e`),
`addopts="-ra"`.

## 2. Where tests go, and the one structural invariant

`tests/` is **flat at the top** with a few topic subdirs (`tests/parse/`,
`tests/spectra/`, `tests/validation/`, `tests/watch/`, and `tests/field/` — the
field tests, collected only when a probed record is named, § 0); the shared
doors live in `tests/support/` (§ 8), the case tables and small inputs in
`tests/data/`, an engine's real inputs in `tests/fixtures/` (§ 0). Naming is
`test_*.py`.

The one *structural* rule is **layering** — imports only point down — and
**review keeps it, not a test**: the rule, what shows its breach at run time
and the end-to-end workflow that proves it are
[`architecture.md`](?doc=architecture.md) § 3's; the question review asks is
[`process/code-audit.md`](?doc=process/code-audit.md) § 1c (e).

### 2a. A test never touches the real projects tree

**A test that builds a folder under the developer's own `projects/` is
reading and writing their data.** It also lies: it passes because that tree
happens to hold something, and it fails on a machine where it does not.

The rule is one door, the same one production uses. `projects_root()` is the
single definition and the only reader of `$MOLBUILDER_PROJECTS`; it feeds
the files layer's root (`files._root`) → `GET /api/files/roots` →
`setProjectsRoot()` → `projects.getProjectsRoot()`. A test points that door
somewhere temporary and builds inside it:

- **`isolated_projects_root`** (function-scoped) — `$MOLBUILDER_PROJECTS` →
  `tmp_path/projects`. Use this by default.
- **`isolated_projects_root_module`** — the module-scoped sibling, for a
  fixture a whole file shares. It exists because a module-scoped fixture
  cannot ask for `tmp_path`; it uses `MonkeyPatch()` and `tmp_path_factory`
  directly.
- **`app_at`** (`conftest.py`, module-scoped) — the app serving on a live
  server (`support.live_server.serve`) over the module's tree, its base
  URL: what a page test's requests go to (§ 4, `served`). One fixture, never
  a copy per file. The projects root is read at each request, so a test that
  points the door at a tree of its own (`isolated_projects_root`) is
  answered from that tree; a test whose server must begin with it asks
  **`app_per_test`**, the same served for one test on its own tree. A test
  that needs a different app — sign-in on, a rate limit — starts its own
  with `serve(config)` and says why.
- **The road's tree, `support.road.road_tree`** — the tree a test
  describes in (§ 6): the door pointed at `tmp_path`'s tree, the structure
  saved there, its pseudopotentials beside it, and the test working from the
  tree's parent.
- **A real run's tree** (`support.real_runs`, § 6) — the run was made under a
  tree pointed the same way; a test that reads it points the door at it again
  with the same call, `conftest.point_the_one_door_at(run.tree.parent,
  monkeypatch.setenv)`. Both fixtures and `road_tree` are that call too.

Nothing is cached: the files layer asks `projects_root()` at CALL time, so
pointing the door is enough and the live server serves the tmp tree.

**Your shell's `$MOLBUILDER_PROJECTS` never reaches a test**: `conftest.py`
clears it before anything is collected (§ 2b), and a test that sets it sets it through
`monkeypatch`, which puts back what was there *(found 2026-10-18: a test that
set it by hand and deleted it after made two tests of the resolution pass or
fail by the worker count)*.

**Enforced while every test runs, whatever spells the path.** `conftest.py`
installs an audit hook (`sys.addaudithook`) that watches each test — its
fixtures included — for an open, a listing, a mkdir, a rename or a removal
under the real `projects/` tree, by any spelling: a literal, a relative path,
or the code under test falling back to `projects_root()`'s default. The touch
raises `TouchedYourProjectsTree` (a `BaseException`, which `except Exception`
cannot swallow) and fails the test at report time even if something swallowed
it. The shared input library `projects/pseudopotential/` may be read, never
written (§ 2b).

**A fixture of your own that re-isolates `HOME` or `XDG_CONFIG_HOME` moves the
machine scope out from under `conftest`'s.** If the test then preps, call
`conftest.write_machine_record()` at the end of that fixture — prep refuses
without a probed record ([`configuration.md`](?doc=configuration.md) M-2).

### 2b. A test never reaches the person's machine

**What a test may touch is decided once, for the whole run, before anything is
collected — never per test, and never by the helper that writes.** *(A
helper run outside the run's isolation can write a test machine record into
the person's real `~/.config/molbuilder/environment.json`, and every real run
there then fails until it is probed again —
[`archive/audits/2026-11-02-test-audit/README.md`](?doc=archive/audits/2026-11-02-test-audit/README.md).)*

`conftest.py` sets it up while it is imported:

- **Test code loads only under pytest.** `tests/support/` — and so
  `conftest.py`, which imports it — refuses to import unless
  `PYTEST_VERSION` is set; pytest sets it for a run, its workers included, and
  importing pytest does not. To see what a road makes, run its test
  (`tools/testrun.py run <file>`); never call a helper from a script.
- **The process lives in a sandbox of its own.** `HOME`, `XDG_CONFIG_HOME`,
  `XDG_STATE_HOME`, `XDG_CACHE_HOME`, `XDG_DATA_HOME` and `XDG_RUNTIME_DIR` point
  into one temp folder per test process, removed when it ends;
  `MOLBUILDER_CONFIG_DIR`, `$MOLBUILDER_PROJECTS` and the notify variables
  (`MB_NOTIFY_*`) are cleared. Collection, session, module and function
  fixtures, every test and every child process start inside it. The person's
  real home and config folder are recorded first, by the run's first process
  (`MOLBUILDER_SUITE_REAL_HOME`, `MOLBUILDER_SUITE_REAL_CONFIG`), for the
  canaries; Playwright's browsers are read where they are installed.
- **Nothing leaves this machine.** A Python connection to anything but loopback
  raises `ReachedOutOfTheSandbox`, and the HTTP(S) proxy variables name the
  discard port on loopback (`127.0.0.1:9`), so a child process's request —
  conda, pip, git, urllib — is refused at once.
- **One write guard, for the whole run** (an audit hook): a write, delete,
  rename or mode change anywhere but the temp folder, the checkout's caches and
  logs (`.pytest_cache`, `.test-progress`) and `/dev` raises
  `ReachedOutOfTheSandbox` — a `BaseException`, which `except Exception` cannot
  swallow — and fails the phase at report time even if something swallowed it.
  The checkout's own files, `projects/` and its input library included, are
  never written by a test. Python's `__pycache__` folders are let through. A
  child process is not watched by the hook; it starts inside the sandbox's
  variables instead.

A path a test hands the product — an env prefix, a calculation folder — lives
under `tmp_path` or the sandbox home, never at the machine's root, because the
product may create folders under it. `tests/test_the_suite_stays_in_its_sandbox.py`
pins each part. A test that needs a machine's real answers is a **field** test
(`tests/field/`, tier 2), run on purpose against a machine record the person names.

## 3. Design tests *around* the envs, never the reverse

molbuilder dispatches into per-backend conda envs
([`ops/installation.md`](?doc=ops/installation.md)), and the test rule follows from
that: **a test must not require an env to be reshaped to pass.** The whole suite
runs in the host `molbuilder` env; a test that needs what that env does not
hold skips cleanly where it is absent, rather than failing, by the rules
below — and a test that needs the opt-in test tooling (Node, the browser)
skips by one rule (§ 4, *one rule for missing tooling*). **A package the
host env requires never skips** *(the user, 2026-11-14: "flask tests should
not skip")*: `host-env.txt`'s `conda` lines -- Flask, RDKit, Open Babel,
ASE, git and the rest, and what they bring with them (`cryptography`, under
`authlib`) -- are there on every install, so a test whose package is
missing FAILS, the env broken; a skip would read as green. Only an optional
package -- its `pip` lines, the UI's PeptideBuilder and pubchempy -- or a
tool outside the env is skipped for, naming it. A structure builder's
backend follows the same rule, through one function,
`support.tooling.needs_backend`: RDKit's is the host env's own and never
skipped for; X3DNA and AmberTools are tools outside the env.

**What a test needs of the machine beyond the host env** — an env of its
own recipe (an engine's, `molbuilder-siesta`, `molbuilder-siesta-gpu`,
`molbuilder-pySCF`; the notebook's, `molbuilder-jupyternb`; the host env in
the manager's list), the env manager itself, a visible NVIDIA GPU — **is
stated once, where it is used, and an unmet need skips by one rule**,
`support.tooling.unmet`: its reason says no env manager is found, or no GPU
is visible, or names the command that installs the env, as `doctor` names
it (`bash <checkout>/scripts/install-env.sh install <env> --yes`). A fixture that
makes a real run states its run's needs as it is declared
(`support.real_runs.makes_a_real_run(scope, *needs)`, § 6.1a); a test whose
own body uses one states it on itself or its module
(`support.tooling.needs(...)`, a mark). The collection hook reads both and
skips for an unmet one in one place, before any of the test's fixtures is
set up, after the browser's reason (§ 4). The machine is read once per
test process (`support.real_engine`), not through the product's `get_capabilities()`,
which the suite resets before every test and tests replace with snapshots
of their own. No file writes a skip of its own for an env, the manager or a
GPU, and no test probes an installation *(the user, 2026-11-15)*. **An env
that is here but broken fails**: the run made on it fails, in the shell's
or the engine's words, and the test with it — save what the env's recipe
records as optional, which a test may skip for, naming it (`pyscf.prop.
infrared`, which the PySCF recipe falls back without). You design the test to
fit the environment model — you never edit an env to make a test pass (that rule is
load-bearing elsewhere too).

## 3a. A test asserts on the END PRODUCT, never on the source that made it

*(User ruling, 2026-09-03: "tests should be focusing on end product and
behavior. Tests pinning source files are stupid, retarded, and absurd.")*

> **Never assert that a string appears in a file the project ships.**

```python
js = client.get("/static/lib/spectra/core.js").data.decode()
assert 'transition("IDLE")' in js          # ← this is not a test
```

That passes when the call is **deleted and its name left in a comment**, and
fails when the code is correct and someone renames a local. It measures
spelling, and spelling is not behaviour.

**What to assert instead — the end product, which is whichever of these the
code actually makes:**

| the thing under test | the product to assert on | how |
|---|---|---|
| a route | the response — status, body, headers | the Flask test client |
| a deck, a run script, a `.sbatch` header | the file `prep` writes | a row down the road (§ 6): `describe → prep`, then the file read |
| a JS module | what it *does* — call it and check the result or the DOM it changed | `tests/support/node_esm.py` (§ 4) |
| a whole page's flow | what a person sees after acting | a Playwright `*_e2e.py` (§ 5) |

A generated file is checked where `prep` wrote it, because that is the only
place its settings, its names and the check `prep` runs on it all meet; a row
names the structure it needs (`structure`), H2 unless it does. A test calls
the renderer (`spec_for` → `script_emit.render_deck`) directly only for a
refusal the road cannot reach — the deck check handed a deck `prep` never
writes — and its docstring says so.

**Tests focus on outcome. Period** *(the user, 2026-10-15)*. A property of
what ships is asked of what ships — the page as served
(`test_page_ids_unique.py`), a response's headers (`test_security_headers.py`)
— never of the template, sheet, module or document it was made from. A test
that reads such a file for what is in it keeps its place only where its rule's
break is silent and no run can show it: a test silently never run
(`test_no_test_is_shadowed.py`), an assertion that passes against
a 404 (`test_negative_body_assert_lint.py`), runtime text written into the page
as markup (`test_xss_audit.py`), the catalogue's facts disagreeing with the config
classes that carry them through their loaders (`test_catalogue_agreement.py`),
a catalogue item with no panel to sit in
(`test_every_catalogue_item_declares_a_panel`), and the notebook shepherd's
stop grace overrunning the supervisor's
(`test_the_shepherds_grace_stays_under_the_supervisors`). Your `projects/`
tree touched by the suite is watched while every test runs (the guard in
`conftest.py`, § 2a); a vendored file shipped without its licence is asked
of the built wheel (`test_wheel_ships_the_front_end.py`); a composed name
found by hand is review's ([`process/code-audit.md`](?doc=process/code-audit.md) § 1c (f)). No other test reads a
file for what is in it.

**What replaces a retired pin is REVIEW, not silence.** The claims those
tests make are real; what is wrong is asking a grep to check them. The classes
of silent failure they were reaching for — a surface that answers a question a
producer owns, a reference that resolves to nothing, an order nothing enforces,
state carried between subjects, an import that points up a layer, a name spelled
by hand that the framework composes — are
[`process/code-audit.md`](?doc=process/code-audit.md) § 1c.1 (a)–(f), with what
each looks like and why a run cannot show it.

**When you meet an old one, investigate before deleting.** Work out what it
was trying to establish, then either **redesign** it to observe that through
behaviour, or **retire** it because the intent has no observable consequence.
Deleting without reading loses coverage that was real; keeping without reading
keeps a check that cannot fail.

### 3a.1 A test that admits it cannot see the behaviour has already failed

*(User ruling, 2026-09-03: "If a test already acknowledged that only an e2e
test is the only way to verify certain behaviours, then that test should be
retired. And then an e2e test that actually pins those behaviours should be
designed.")*

Some pins say so in their own docstring:

> *"These are static / string-pin checks; the runtime behaviour is exercised
> by Playwright E2E."*
> *"Source-text pins (this page has no node harness — the live browser walk
> covers behavior)."*
> *"…only a browser would show it."*

**Read that as a verdict, not a caveat.** The author already worked out what
would actually verify the thing and then wrote something else. There is
nothing left to investigate: **retire the pin, and write the test it named.**
Which of the two you owe depends on whether the named replacement is real, and
that is a claim to check, never to believe:

| the docstring names… | and it… | then |
|---|---|---|
| another test | **exists and drives the behaviour** | delete the pin — it is a duplicate |
| another test | **does not exist** | the pin was the only coverage there ever was — write the e2e, *then* delete |
| "a browser", no test named | — | write the e2e, then delete |

**Why an admission is worse than an ordinary pin.** A pin that says nothing is
merely weak. A pin that names its own replacement is *load-bearing
misinformation*: the next reader sees coverage, stops looking, and the gap
closes over. `spectra/test_blueprint.py`'s listener pin stayed green through a
**total teardown leak** — it named the array, the array survived, the contract
died — and its docstring said the behaviour was covered.

**Distinguish the honest neighbour.** A docstring that says *"testing this on
a never-launched stage would prove nothing, so the fixture launches one"* is
the opposite thing: mutation reasoning, explaining why the test can fail for
the right reason. That is the best kind of docstring in this repo. The phrase
to react to is *"the real check is elsewhere"*, never *"proves nothing"*.

## 3b. A test earns its place by the failure it would have caught *(user, 2026-09-08)*

**More tests are not better results.** A suite is a cost paid on every run and
every refactor, and a test that cannot fail — or that only restates a signature —
is cost with no signal. The question is never *is this true?* but **what would
have to break for this to go red, and has that ever happened?**

> **The default is REMOVAL.** *(user, 2026-09-08: "there is no real thing or bug
> that was detected by most of the tests that are designed this way. Only good
> tests fall out of this style. You should ask always: why should I keep this
> test — if there is no strong reason, then remove it.")*
>
> The burden of proof is on KEEPING. Not *can I justify cutting this* — **why
> should this exist**, answered with a concrete failure it would catch that
> nothing else catches. No strong answer, no test.

**Judge at the FRAMEWORK level, not the assertion level.** The question is not
whether an assertion is true. It is whether the test protects a property of the
system **that the framework does not already guarantee**. If a correct API, a
type, a frozen dataclass, a validator, or another test already makes the asserted
state impossible to reach, the test is rigidity with no benefit: it costs on every
run and on every refactor and buys nothing.

**And "it pins a contract" is not automatically a strong reason.** A contract test
earns its place when the contract could be violated *silently* — when nothing else
would go red. If breaking it fails ten other tests first, this one is a monument to
the rule, not a guard on it. That distinction is the whole of this section: the
objection is never to contract tests, it is to **mechanical** ones — written
because a rule existed, rather than because the rule can plausibly break unseen.

**Cutting mechanically is the same failure in the other direction.** For every
test removed, be able to say what now goes undetected and why that is acceptable.
If that sentence will not come, the honest answer is *unsure*, not *cut*.

### A test validates what is correct *(user, 2026-11-06)*

> *"isn't it the code's job to understand what is "correct" and only work with
> corrected results and report correctly if the expected input is not
> available?"* And: *"these should be designed to validate what is "correct" and
> detect what could be wrong."*

The ways an input can be wrong have no end, so a list of them is never complete
and records only the ones already met. So:

1. **The code states what correct input is**, and works only with that.
2. **A test feeds correct input and checks the result is right.** Correct input
   is what the real tool or the real commands produce (§ 0): what a tool prints
   is read from that tool where it runs, a field test, never typed.
3. **Anything else is reported, by one rule, with no number invented.** One test
   shows it, with one example, because the code has one rule for it: a reader
   whose tool is missing says so. A test needing many wrong examples means the
   code enumerates wrongness, and that is the code's defect, fixed in the code.

*The failure it would have caught*, above, means our code going wrong, never a
list of what the outside world might send.

### A fake stays only for a named need, and is built through the real entry *(user, 2026-11-14)*

> *"Do we still have code that fakes things when there is no real
> justification/need for such design of tests?"* — *"Even the fake ones, when
> possible should be constructed with api/module entry relevant to the test."*
> — *"Otherwise you are maintaining two sets of facts and tests are not
> actively reviewed so it will desync easily."*

A hand-typed stand-in is a second copy of the facts, in code nobody reviews as
code: it drifts from what it stands for, and a test reading it passes while the
real thing fails (one kept a `classList` door the code had stopped using; one
answered every route with success, where the route refuses).

1. **A test uses the real thing**: the real library loaded (`run_node` with the
   module's own files, § 4), the real route asked (`served`), the real page
   driven (§ 5), the road's own writers for its input (§ 2a, `support.road`).
2. **A fake stays only for a named need**, said in the test: keeping the test
   off the person's machine (§ 2b), a failure that cannot be caused for real
   (a full disk, a builder falling over), a timing (a slow server — the real
   answer held, `__hold`, never an answer invented), or what node cannot run
   (the drawing library, which needs WebGL; a page's layout — jsdom, the
   page's DOM under node, § 4, lays nothing out) — a test that needs the real
   one of those runs in a browser (§ 5).
3. **Even then it is built through the entry the tested code uses**: a server
   answer from the route, or the module that composes it; a result as the
   module's own type (`subprocess.CompletedProcess`, the installer's
   `InstallResult`), never a `MagicMock`; a failure at the door that fails; a
   refusing browser storage by the real `Storage` throwing the browser's own
   error — never a hand-typed literal of its shape. **Measure before calling a
   failure uncausable**: a full storage quota looked like one, and Node
   enforces a real one (§ 4).

Where the suite still breaks this, [`plans/plan.md`](?doc=plans/plan.md)
carries what is left (*Inside — code and tests no one sees change*).

### Every test states its GOAL and its CONTRACT, in its first lines *(user, 2026-09-08)*

> *"The tests should have their goal clearly stated upfront in their starting
> comments, and the related contract specified, so that it is easy to identify
> obsolete design pinners."*

**A test's docstring opens with two things:**

1. **The failure it catches** — the concrete thing that goes wrong if this test
   is deleted and the code drifts. Not what the test *does* (the body says
   that); what it *prevents*.
2. **The contract it serves** — the document and section that owns the rule, or
   the dated defect it commemorates. [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.2a. `2026-08-27, the
   card showed one arbitrary node's cores`.

```python
def test_a_run_script_refuses_a_second_start_in_its_run():
    """A second start in one run folder must refuse, naming `jobset launch`,
    rather than run the engine again over the first start's files.

    `project-layout.md` § 1.6.1: a run is one start; to continue is to
    launch again, which opens the next run.
    """
```

**Why this is a rule and not a style note: it is what makes a test's own
obsolescence visible.** The audit that produced § 3b spent most of its effort
reconstructing, from the body outward, what each test was *for* — and the
verdicts that were hardest to reach were exactly the tests that never said.
**A test that never names what it protects outlives the code it guards: one
grep from being retired, it stays for months.**

A stated contract also fails usefully: when the contract moves, the citation
goes stale and the test announces its own obsolescence instead of quietly
pinning a retired design.

> **No test checks that a cited document still resolves** — *a doc path still
> resolves* is a static-review finding, not a test. A rule review holds moves
> the work to review; it does not delete the work.

**The four questions a header should let a reader answer without reading the
body:** what breaks if this goes; who owns the rule; has it ever actually
happened; and is that rule still live. A test that cannot answer the fourth is
the obsolete design pinner this rule exists to surface.

### The one exception: scientific validation *(user, 2026-09-08)*

> *"The only test I ask you to be careful about is the scientific validation
> ones. These must be correct and rigid — but how they should be designed can be
> discussed."*

**Everything above is suspended for a test that asserts a physical or chemical
fact, or gates a calculation against a science rule.** Rigidity there is the
feature, not the cost: a science test that looks over-strict is doing its job,
and *"another test would fail first"* is not a reason to drop one — physical
correctness is the property with no cheap second opinion.

In scope: numbers with physical meaning (frequencies, infrared and Raman strengths,
thermochemistry, energies, forces, transmission, conductance, charge, dipole);
comparisons against literature values, windows or orderings; the `validation`
package and its gates; unit conversions and constants; and the structural facts
that decide **which atoms are computed** — net charge and protonation, species
order, basis and pseudopotential coverage, cell and periodicity, atom-index
convention, held atoms and region labels. Anything citing `docs/science/`.

**DESIGN is open; correctness is not.** A science test may fairly be criticised
for asserting an implementation detail instead of the physical quantity, for an
arbitrary or undocumented tolerance, for being able to pass for a physically
wrong reason, or for lacking a stated reference. Those are improvements to
propose — never grounds to delete.

### The three kinds that earn a place

| kind | what it pins | why a review cannot replace it |
|---|---|---|
| **a measured regression** | a defect that ACTUALLY happened, with its numbers | a person forgets; the file does not |
| **an artifact lint** | a property of *every* shipped artifact of a class, asked as it ships — each page the server serves, each generated deck, the built wheel | it replaces the manual sweep entirely (§ 3a) |
| **a contract a document states** | a rule someone wrote down and code must obey | the document and the code drift silently |

### What does NOT earn a place

**A scan of molbuilder's own source** *(user, 2026-09-26)*. A test that opens a
`.py` or `.js` file of the package — `ast.parse`, `inspect.getsource`,
`read_text()` — to check a spelling, an import, or that a rule is written in
only one module is not an artifact lint, whatever it quantifies over. The
framework is data-driven: each rule is declared once and imported everywhere,
so a second copy is a **review** finding
([`process/code-audit.md`](?doc=process/code-audit.md) § 1c) — while it
agrees with the first it gives the same answer, and nothing a run observes
can tell them apart. Where the failure such a scan reached for matters, the
test RUNS the code — the route, the CLI, `molbuilder describe → prep → launch` — and
asserts what came out. The exceptions are § 3a's short list, each a rule whose
break is silent and that no run can show — a composed name found by hand
among them — where reading the file is the only instrument there is.

**An API-shape assertion.** *"`find_by_role` returns sorted paths"*, *"`compose`
refuses an unknown field"* — that is the signature restated in a second
language. A correct API plus static review covers it, and the test only fails
when someone deliberately changes the thing it copies.

**A test per call site — and the sharp form of this is not what it first looks
like** *(user, 2026-09-08: "isn't it more important to check the return values
or the outcome of a module/function?")*.

Yes — a return value is exactly what to assert. The mistake is asserting the
return of the **wrong function**. A thin caller of a door returns the door's
answer, so a test of that caller observes the DOOR's outcome through a thin caller:

```
test_the_watch_resolver_finds_a_molwatch_log_first   -> parse.dirs.rundir.openable_in
test_find_template_still_refuses_two_answers         -> template_file.of
test_the_provenance_step_reads_the_wrapper           -> parse.contract._declared_in_provenance
test_read_system_degrades_on_a_missing_bundle        -> summarize._read_system
```

All four are callers of `runfiles.find_by_role`. If the door is right they all
pass; if it is wrong they all fail together — **four tests carrying one bit**.
*(An illustration; none of the four is in the suite — and `openable_in` today
decides more than the door knows, asking the registry whether anything can
open what it finds, so by the rule below it earns tests of its own.)*

> **Test the DOOR's outcome. Test a caller only where the caller DECIDES
> something the door cannot know.**

A caller earns its own test when it adds a rule of its own — and those are worth
a lot, because that is where the real defects were:

- the status door deciding *queued* vs *pending* from which roles are
  present (`parse.dirs.run_status`) — the policy is the caller's, and a finished PySCF stage reported
  **queued** because `.pyscf.log` was not in the set it asked for;
- `runrecord.ending` **degrading rather than raising** on a deck
  name it was handed — a reporter's contract, not the grammar's;
- a held-atom reader reconstructing a name instead of asking by role —
  every staged run silently lost its held atoms.

None of those three is visible from the door. All three are real, measured, and
each is worth more than the twelve pass-through tests put together.

### The rule that follows, and it is the sharp one

> **Unifying an API must REDUCE the test count.**

If N call sites each needed their own test, and they now share one door, those N
tests collapse into one door test plus the guard that keeps callers on the door.
A unification that *adds* tests has usually not unified anything — it has added a
layer and kept the old surface, and the test count is the first place that shows.

*A unification that ships one test per migrated call site, beside the guard
that already made most of them unnecessary, has raised the count while
unifying — the signal this rule names.*

> **A test file is not evidence that a unification landed; a retired call site
> is**: a replacement API with a full test file and no production caller
> answers nothing while the functions it was to replace stay in use.

### How to review a test for retirement

Ask in order, and stop at the first *yes*:

1. **Is it subsumed?** Would another test already fail for this cause?
   **A subsumption verdict needs a MUTANT, not an argument** — break the code and
   watch the *coverer* go red too: `"${CONDA_PREFIX:?}/bin/python" tools/verify_subsumption.py pairs.json`.
   Measured 2026-09-09: this reasoning was **wrong on 9 of 19 candidates**.
   The harness needs an operator that drops a clause from an `or` — the
   commonest shape in a validator (`not isinstance(x, T) or not x`, whose two
   tests reach one clause each).
   Coverage cannot rescue it either, because two tests can cover one line and
   still assert different things about it. A verdict of INCONCLUSIVE means the harness has no
   opinion — never that the cut is safe.
   *(A subsumption that DID hold: a `RETIRED` doc-path pattern — four alternation
   arms, three lookbehinds — enumerated locations all deleted from disk, so the
   neighbouring "every cited path must exist" test flagged every one.)*
2. **Can it fail?** Break the code it names and watch. A test that stays green is
   not a test.
3. **Does it restate a signature?** Then delete it and let review carry it.
4. **Does it name a defect that happened?** Keep it, and keep the numbers in it.

## 4. Testing the front-end JS without a browser

> **Neither test tool is installed by default. Both ARE in the host recipe**,
> marked `opt_in`, and one command adds them:
>
> ```
> bash scripts/install-env.sh install molbuilder --with-dev-tools --yes
> ```
>
> That installs `nodejs`, the JS test packages (`jsdom`,
> from the lockfile `molbuilder/envs/js/package-lock.json`, into
> `$CONDA_PREFIX/share/molbuilder-js`), `playwright`, `pytest-playwright` and
> a headless chromium **into the host env**, with the browser confined to
> `$CONDA_PREFIX/share/ms-playwright` (an `activate.d` hook keeps the path set
> for the pytest process), npm's cache inside the env too, and no step
> requiring root ([`ops/env-framework.md`](?doc=ops/env-framework.md) § 3.2a). Every Node test runs on that
> env's own Node (`support.node_esm.node()`), whatever else is first on `PATH`.
>
> `bash scripts/install-env.sh doctor` shows what you have: the `opt-in:` row
> for `molbuilder` lists the opt-in packages still absent -- not what the two
> install steps put down, the browser and the JS packages.
> Neither is needed to RUN molbuilder, and chromium is a large download
> nobody should pay for by accident — which is why `bootstrap` leaves them
> out (`envs/recipes.py` records the ruling: a browser-tooling-only env
> cannot start the app, so e2e runs in the host env or not at all).
>
> **ONE RULE FOR MISSING TOOLING** *(the user, 2026-11-14: "unify the
> mechanism")*: a test that needs the opt-in tooling skips, naming the command
> that installs it, and the rule lives in one module, `tests/support/
> tooling.py` — what each tool is, how its presence is found, the one reason.
> A Node test meets it in the harness's `node()`, the one way any test reaches
> Node, when the env holds no Node, and in its page, `run_node(..., dom=)`, the
> one way a test makes a page's DOM, when the JS test packages are not installed
> (`tooling.jsdom`); a browser test meets it in `conftest.py`'s
> collection hook when the browser plugin (pytest-playwright) is not loaded:
> every test that asks for one of that plugin's fixtures (`page`, `browser`,
> `launch_browser`, ... -- `tooling.BROWSER_FIXTURES`, checked against the
> plugin where it is installed), directly or through a fixture of its own, is
> marked there, at collection, and so skipped before any of its fixtures --
> real runs among them -- is set up, the rule's reason the one reported; a name a test parametrizes itself is its own value, not
> the plugin's. **No test file carries a skip of its own** for either, and
> none imports Playwright itself: `expect` and a wait's timeout (`PageTimeout`)
> come from `support.tooling`, the one door to the library, which imports
> where the library is absent too -- so a machine without the tooling
> collects every file. What the
> rule does not check: the plugin present and its browser not downloaded --
> Playwright then fails, naming its own install step.
>
> **Know what a missing tool costs you.** Without the env's `node`, **every
> Node test skips** — and pytest counts a skip toward a green run, so the
> suite reports healthy while every one of those modules goes unexercised:
> `"${CONDA_PREFIX:?}/bin/python" tools/testrun.py status` lists what did not run, counted by that
> reason.


Most front-end logic is tested **in Node, no browser** — the `*_js.py` tests,
plus a handful of others. `tests/support/node_esm.py` is **the harness to use**, and
its `run_node(files, snippet)` loads an ordered list of module files via
dynamic `import()` and then runs a JS snippet against them.

**The browser's own storage**: `run_node(..., storage=True)` runs
Node with its Web Storage (`--experimental-webstorage`, a `localStorage` file of
the run's own, gone with it) — the `sessionStorage` and `localStorage` a page
keeps values in (`lib/page-prefs.js`, [`web/runtime.md`](?doc=web/runtime.md) § 3), the real
implementation, read back through its own API (`length`, `key(i)`,
`getItem`); `tab_storage(seed)` plays one browser tab on it — what the tab
already holds when a test plays it reloaded, written in, and `tabStorage()`,
what it holds now. **A full quota is made for real**: Node enforces one (about
5 MB a storage), and `TO_THE_BRIM` fills a storage until it takes not one
character more, so the next write that grows it is refused with Node's own
error. A private window refusing each call, or storage blocked outright, are
not states Node can be brought to: there the real `Storage` — or the window's
door to it — throws the browser's own error (`DOMException`,
`SecurityError`), never an object typed in its shape. A test that reads or
writes a page's storage asks for it with `storage=True` even where Node has it
unasked (Node 26 turns Web Storage on by default; Node 24, the other one found
on this machine, does not), so it runs alike on either.

**A page test's input is what the server answers** *(2.67.9)*. The page's
requests go to the real routes of a live app (`served(base)`, the app started by
`support.live_server.serve`), on a folder the real commands made or on a real
run's folder (§ 6); a reply typed in the test is not an input. The answer is
read whole before the page is handed it, so `await __quiet()` waits on the
page's own work, not on time. Each request is kept, in order, in `__calls`,
each answer in `__answered`. An order a test needs is held, never timed
(§ 5): `__hold(match)` keeps the requests it matches off the wire —
`__quiet()` does not wait for them — and `__release()` issues them to the real
route. One never released, or a `match` that throws, fails the run; a held
request the page aborted fails when released, not at once as in a browser.
The page's own arithmetic on analytic numbers (a unit conversion, a layout
rule) needs no server and is tested as it is.

> **It is the harness to use, not yet the harness every file uses.** The
> `*_js.py` files run on `support.node_esm`, directly or through MolView's
> page (`support.molview_page`) and the workspace's (`support.workspace_page`).
> **6** run on the page's own DOM, jsdom's (`run_node`'s `dom`, below; a page
> as the app serves it, `served_page`); **13** still hand a module a `document`
> of their own, MolView's DOM stand-in among them; **3** drive a browser under
> a fast-tier name (`form_schema_help_refs`; `form_schema_diff` and
> `form_schema_setvalues` on a page the app serves). Moving them is in
> [`plans/plan.md`](?doc=plans/plan.md), *Inside — code and tests no one sees change*. Reach for `run_node` in
> anything new.

**A classic script loads as CommonJS** under `run_node`: a file with no
`import` or `export` is read by node's CommonJS loader, so a second
`import()` of it -- with a query string or without -- is answered from that
loader's cache and does not run it again.  A browser runs a classic script
each time a page includes it, in the page's global scope; a test that needs
a script run again runs the file's own text that way,
`vm.runInThisContext(readFileSync(path))`.

The clever part is that it spans the ESM migration: a classic IIFE file publishes
its `window.molbuilder.*` global as a side effect, and a converted ES module
publishes the *same* global **and** exposes exports — a dynamic `import()` runs
either kind. So a test that reads through the **global** (`window.molbuilder.X`)
passes *before and after* its module converts to ESM — no per-module test churn at
conversion time. (This is why the ESM conversions
[`web/overview.md`](?doc=web/overview.md) § 6 lists drag no test rewrite
behind them.)

**A page's DOM**: `run_node(..., dom=html)` makes `html` a DOM with jsdom
-- the JS test packages the opt-in step installs (`$CONDA_PREFIX/share/
molbuilder-js`, `support.tooling.jsdom`) -- its names put beside Node's
own, so a module runs on the browser's own DOM and a test dispatches the
browser's own events (`test_tab_strip_js.py`); without the packages the
test skips by the one rule for missing tooling.

Reach for a JS unit test for anything you can express as "load these modules, call
this, assert the result." Save the browser for what needs a page's layout or
3Dmol.

## 5. The browser tests (Playwright / e2e)

The `*_e2e.py` tests use **Playwright** against a real headless Chromium, or a
real engine — the name sorts them into the slow batch; a test that drives a
browser skips without the browser plugin by the one rule (§ 4, *one rule for
missing tooling*: it asks for one of the plugin's fixtures), whatever its file
is named; an engine-less road test is tier 1 and named plainly. Each
starts the app on a **live server** through `support.live_server.serve`, which
stands on the test's own projects tree: a module's server is `app_at`, on
`isolated_projects_root_module`, a server started per test `app_per_test`, on
`isolated_projects_root` (§ 2a), a test serving a real run's tree points the
door at it first (§ 2a), and with no tree pointed `serve` refuses. The test
drives the `page` fixture (`page.goto(f"{base}/molbuilder")`, …).
The app a test serves is made in one place, `support.road.served` — the
`web_client` fixture's client, the `app` fixture's app, the live server's
default — its sections from no file (`create_app(config={})`): no sign-in,
and the rate limit's defaults, which let this machine's own address through,
the test client's among them. A test whose app needs a section of its own —
sign-in, admin, the rate limit — builds it with `create_app(config=...)` and
says which.

These are the durable patterns — follow them and the e2e tests stay stable:

- **Drive the page as a person does.** Target the visible label or button, not a
  hidden input by id; reach a folder or a file by the sidebar's rows
  (`tests/support/sidebar.py`); type with the keyboard. A test never writes the
  page's state or dispatches an event a person's click, key or the server would
  make. An event is dispatched only where no action can make it in a headless
  browser — `visibilitychange`, which headless Chromium never changes — and the
  test says so. 3Dmol atoms live inside a canvas with nothing to click: a test
  picks them through the selection the canvas click calls.
- **An order is held, never timed and never answered.** Where a test needs two
  of the page's events in a known order (an answer landing after a person's
  next click), it holds the real request (`page.route(...)`, then
  `route.continue_()` once the click is made): the answer is still the
  server's. A test never answers a request itself (`route.fulfill`) and never
  leaves the order to time (a slowed network, a sleep).
- **Wait on *state*, not time.** Prefer `page.wait_for_function(...)` /
  `expect(locator).to_*` over `sleep`. A time-based wait is either flaky or slow;
  a state-based wait is neither.
- **Assert with `expect(locator).to_*`**, which auto-retries, rather than reading a
  value once and asserting on the snapshot.
- **Set the viewport explicitly when layout matters.** A `force=True` click bypasses
  the actionability checks but the final coordinate still must land on the element's
  box — a zero-size or off-screen element fails "outside of the viewport." If layout
  is under test, pin the viewport.
- **Every failure should point at the root cause.** Wire `page.on("pageerror", …)`
  and `page.on("console", …)` so a JS error or console message surfaces in the test
  output.

## 6. A few named test patterns

- **Artifact lints** — kept only where § 3a names them; the rest are replaced
  by tests of the outcome. A lint asserts a property that must hold
  across *every* file in a class, checked on the artifact rather than on a
  runtime. E.g.
  `test_security_headers.py::test_no_page_served_carries_inline_javascript`
  parses every page the app serves for the inline JavaScript the CSP
  `script-src 'self'` blocks, and
  `test_negative_body_assert_lint.py` AST-lints the *test suite* so a "body lacks X"
  assertion is always paired with a status check, and
  `test_every_document_draws_e2e.py` opens every document the Documents tab
  serves, as a person opens it, and fails on a Mermaid diagram the bundled
  Mermaid could not draw (*Diagram could not be rendered*,
  `lib/markdown-render.js`'s `renderMermaidIn`), a formula KaTeX could not
  draw, drew without its stylesheet or that shows as its source (its
  placeholder's markup in the text), or a figure that did not
  load (`docs/img/`, through `/api/docs/img/`) *(the user, 2026-11-30:
  "Add the diagram test")* — some four minutes for the four hundred
  documents. They catch a class of bug no unit test would. The artifact is what SHIPS or what the code
  GENERATES; a scan of the package's own `.py`/`.js` is not one (§ 3b, *What
  does NOT earn a place*).

  **The boundary — and it is the whole pattern.** A lint quantifies over a class
  and names no line; the moment it names one file and one spelling it is a *source
  pin*, which § 3a forbids. The difference is what the assertion *quantifies
  over*:

  | | an artifact **lint** ✅ | a source **pin** ❌ |
  |---|---|---|
  | scope | **every** file in a class | **one** named file |
  | asserts | a property the shipped artifact must not violate | that one line is spelled a certain way |
  | a rename | is irrelevant to it | breaks it |
  | deleting the code | **fails** it | passes it, if the name survives in a comment |
  | examples | `test_page_ids_unique.py`; every page the app serves parsed for inline JavaScript (`test_security_headers.py`) | `assert "function _themeColors" in core_js` |

  A lint is a *generalised* audit — the same reading done by hand, done over
  the whole class, forever. A pin is a transcript of one line someone happened
  to be looking at, and it rots the moment the line moves:
  `assert "function _themeColors" in core_js` is not a thin lint, it is a
  different thing wearing the name. The lints above pass the test: delete the
  code they guard and they fail; rename a local and they don't care. Ask that
  of anything you add here.

  **A vocabulary survey cannot tell a retired design from an undocumented
  one — and the two want opposite actions.** Before retiring a test for
  naming something undocumented, open the code: an undocumented rule the code
  holds is a documentation gap — write the section — and the test is what
  keeps it honest.
- **A contract's cases are a TABLE, run down the road** *(user, 2026-10-01:
  "why can't test be just data/config file driven query kind of test?";
  "(1) query, allow or deny, (2) correctly produce slurm command/header, (3)
  correctly execute locally if that's the target")*. Where a contract is a
  set of cases — what a person or a probe writes, and what molbuilder must
  answer — the cases are rows of one data file, and ONE runner drives each
  down the road a person runs (`describe → prep → launch --dry-run`), checking
  two layers: **allowed or refused**, with the words; **what is produced** —
  the header, the `sbatch` line, the deck, the run script — and, before
  them, **what the probe records** when a row runs the probe itself: what it
  said and what the machine record holds (`tests/data/machine_record.toml`, whose
  rows end there). What a run does once launched is not a row's: it runs an
  engine (§ 6a; § 0, tier 3). An `sbatch` that refuses, writing down
  every call, stands where a scheduler would (`tests/support/road.py`): the
  basic tests send nothing to one. A rule changes; its rows change — never a function
  per case, and never a test of an internal step a row already reaches. The
  first is the GPU contract's (`tests/data/gpu_contract.toml`,
  `tests/test_gpu_contract.py`; [`execution/gpu.md`](?doc=execution/gpu.md) § 4).
- **A run is made on the road, or not at all** — a test that asserts what a run
  ended as, produced, hands on or shows makes that run with the engine; the
  rule, what is never written, an older release's file, the named exceptions
  and the carried runs are § 6a.
- **API tests check what molbuilder prepares; end-to-end tests make the run** —
  which tier asserts what, and why, is § 0 (tier 1, *Lean on API and framework
  tests*; tier 3).
- **State-composition tests** — the molview class of bug: a value is correct in
  isolation but wrong once composed with a sibling piece of state. These get an
  explicit test that exercises the *combination*, not each part alone.

### 6a. A run is made on the road, or not at all

*(user, 2026-10-03: "why would any fucker copy an .out to some fucking other
directory and call it the result"; "retire all")*

**The rule.** A test that asserts what a run ended as, produced, hands on or
shows makes that run with the engine, through `describe → prep → launch`, in
the test's own session, so what it is read against is what molbuilder writes
today *(user, 2026-10-06: "when a test need siesta's output why is it not part
of a e2e test? ... what's different about the one that remains")*. A run's
files may be replayed — the monitor shown the run's own output as it grew,
under its own names — when the run was made in the same pass.

**Never written** — each of these is a run that never happened, and a test
built on one is not written:

- an output copied into a stage's folder, renamed, cut or edited;
- an output invented as text — handed straight to a parser as much as laid in
  a folder;
- a conclusion marker, launch record, monitor record, restart or product file
  written by hand, or one of ours edited by hand into a shape our writer never
  writes;
- a structure carrying the record of a calculation nothing ran;
- a run saved from another day: a saved run's records drift with every change
  to their writers, and its engine output belongs to the engine's version.

**A test that fakes output is kept only with its reason stated to the user
first** *(user, 2026-10-04: "any fucking faking tests should be retired"; "if
you find any such tests, need to carefuly justify why we need them")*.

**An older release's file is built only to pin how it is read by key**
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b; the
user, 2026-12-11: "all old calculation has nothing wrong and yet i can't open
neither can i parse"), in one of two forms, never a shape no release wrote
(§ 6.1b there, *Declare, never handcraft*):

1. **a file that release's own writer wrote**, run from its code
   (`git archive <commit>`) and never edited after, kept in `tests/data/older/`
   with a row of its README saying which release wrote it and what it is;
2. **else today's file edited to exactly what that release held** — its
   version, the keys it held, its writer stated or not, as the audit of
   2026-12-11 records each (`archive/audits/2026-12-11-version-audit/`).

Its rows are in `tests/test_reading_by_key.py`.
One exception, the user's choice at 2.81.1's commit: `tests/test_row_units.py`
hands today's doors a row an earlier molbuilder wrote — a count stating no
unit, the one row no door makes now — to show the save, the download, the
hand-over and the codec's write carry what they read rather than judge it
([`model/structure.md`](?doc=model/structure.md) § 2.2d); no code exists for
older rows.

**The named exceptions** — what a test may stand on that its own session did
not make, each the user's choice:

| exception | the user's choice | what it is | why |
|---|---|---|---|
| **a typed vibration** | at 2.82.0 (2026-11-24; widened 2026-11-28, *"Widen the exceptions"*) | the motion toolkit's fast rows stand on model molecules built by hand as the result's reader builds a `Vibration`, its bonds by the vibration's bond rule (`tests/support/model_vibration.py`, the models below) | the science's closed forms need modes known on paper; a real computed vibration's road — its run's folder read, a set written and read back — is the end-to-end's (`tests/test_vibration_mechanics_e2e.py`) |
| **the carried runs** | fast tests may read them, 2026-11-28 (*"Widen the exceptions"*) | the example notebook's runs, carried in molbuilder's package — the PySCF methanol and the SIESTA CO₂, made down the road by `tools/make_example_runs.py`, not in the test's session (*The carried runs*, below) | the notebook a person opens reads those folders |

The model molecules of `tests/support/model_vibration.py`:

| model | what it is | what needs it |
|---|---|---|
| `model_vibration` | three modes known on paper, its geometry carrying digits beyond a pair's six decimals as a relaxation's does | the science's closed forms |
| `model_hydroxyl` | a hydroxyl hydrogen free on a held oxygen, its three modes the hydrogen's own moves along and across the bond | the bond check's closed forms |
| `model_hydroxyl_across` | the same bond across a periodic cell's boundary | the bond check's closed forms across a periodic boundary, the bond found through the nearest image (`chemistry.bonds_of`) |
| `model_springs` | a molecule of springs at rest, through the road's own assembly of a result's modes (`results.result_modes`), carrying the force constants a result stores | the modes at other masses: a spring's frequency at any masses is known on paper, and the Teller–Redlich product rule is exact only for a block a slide or a turn leaves unchanged, as a spring's at rest is |

#### The carried runs

The example notebook's runs
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6.1).
`tests/test_vibration_frames_notebook_e2e.py` runs the notebook as molbuilder
ships it, on the runs molbuilder carries in its package — the PySCF methanol and
the SIESTA CO₂, made down the road by `tools/make_example_runs.py`, not in the
test's session — because the notebook a person opens reads those folders, and
the test is the notebook's. A release whose reader stops reading a carried
result fails it until the tool makes the runs again.

**Fast tests may read them too** *(the user, 2026-11-28: "Widen the
exceptions")*, copied into a projects tree of the test's own by one helper,
`tests/support/real_runs.carried(tree, name)`, and read through the doors a
person uses: a script's (`postprocess.vibration` and its views —
`infrared_view`, `raman_view`, `outermost_move` — `postprocess.export`,
`read_steps` and `read_steps_data`, `atom_index_map`, the frame set's writer and
reader, `frameset_from_mode`), the data readers
(`sidecars.spectra.parse_spectra_json` and `read_vibration_result`, a data
file's one opener), the commands (`jobset export`, `frameset from-mode`) and the
routes — the load (`POST /api/spectra/load`), the Results tab's export
(`GET /api/export`), the chart export (`POST /api/export/chart`) and the
frame-set write (`POST /api/spectra/frameset`). No engine runs. Each test, by
what it shows:

| test | the carried run | what it shows |
|---|---|---|
| `tests/test_the_bond_check.py` | methanol | the bond check reads the model against a real molecule, which no model molecule can stand in for — its torsion the 2.88.0 lesson's — and the command and the load route print it |
| `tests/spectra/test_blueprint.py` | methanol and CO₂ | the load route's verdicts and classes at a share in both channels of a real run, a script's infrared view marked at a share, each mode's class from the marks shown, the line under the mode box as served, a light's direction and a partition named one way, a dipole result's infrared by its partition rule, a script's direction by the number rule; an ask refused as its own kind, naming its box by its label; the frame-set write route refusing a mode or a count that is no whole number, and the dialog's refused state naming its box at both routes |
| `tests/test_spectra_transition_js.py` | methanol | what the load route answers a refused ask, handed to the page's own module |
| `tests/test_chart_table.py` | methanol | a chart's export taking finite numbers and gaps alone, at the chart export route |
| `tests/test_a_scripts_export.py` | — | a script's export is the command's, file for file; any folder or file inside a run names its calculation, and a path inside a run exports that run; a run read with no result refused, never another exported, and a refusal after a folder was read as a run naming that run; a sweep's run exported by naming it; what an export holds without said by each door, the Results tab's in the page's words; a carried run saying why it has no steps to read; an export refused by name at either door |
| `tests/spectra/test_script_doors.py` | — | a path in no calculation refused in one door's words, `atom_index_map` on a carried run saying what it cannot map, a result file named relative reading the Raman view named in full, and a result file in no run refused at a run's doors and the Spectra page's load, read as a record by its reader |
| `tests/test_a_file_that_does_not_read.py` | CO₂ | a data file of another schema named as what it is at each reader |
| `tests/spectra/test_methods.py` | CO₂ | a view's Methods sentence naming the light as the page does |
| `tests/spectra/test_raman.py` | methanol | a Raman view asked of a PySCF result saying where its Raman is |
| `tests/spectra/test_what_a_temperature_means.py` | methanol | the science's table of what a temperature means for a mode stands on the mode its example names, the carried methanol's C–O stretch, read through `postprocess.vibration` |
| `tests/test_vibration_frames.py` | methanol; CO₂ | a set written from a PySCF run says why no transport calculation can cite it (the methanol); every folder of a calculation is read as the run it names and said, the outermost move refusing a folder that is not a run's own, a stage whose newest run holds no result refused naming it, a refusal after a folder was read naming that run first, the run door refusing a path it cannot read by name, and the frame-set reader handed the run's folder or its result refusing each as no frame set (the CO₂) |
| `tests/test_the_shipped_examples.py` | CO₂; both | the carried CO₂ is the run the suite's Raman-step test makes again, by its own records, and each carried run's template holds the settings a calculation described today does, each the person left at today's value |

## 6.1 How to actually run the suite — `tools/testrun.py`

Use the project's runner. It exists because a bare `pytest` gives you nothing
until it exits, and piping it to a file or through `tail` is worse than nothing:
the output buffers until the process ends, and a `tail` silently truncates the
failure list, so you draw conclusions from a fraction of the failures.

```bash
"${CONDA_PREFIX:?}/bin/python" tools/testrun.py run tests/test_a.py tests/test_b.py   # a targeted set
"${CONDA_PREFIX:?}/bin/python" tools/testrun.py run none2e   # tier 1: every non-e2e test (§ 0)
MOLBUILDER_FIELD_RECORD=<record> "${CONDA_PREFIX:?}/bin/python" tools/testrun.py run field   # tier 2
"${CONDA_PREFIX:?}/bin/python" tools/testrun.py run e2e      # tier 3: the engine and browser batch
"${CONDA_PREFIX:?}/bin/python" tools/testrun.py run lf       # rerun ONLY the last run's failures
"${CONDA_PREFIX:?}/bin/python" tools/testrun.py status              # live summary of every batch
"${CONDA_PREFIX:?}/bin/python" tools/testrun.py status --fails      # every failed id + its reason
"${CONDA_PREFIX:?}/bin/python" tools/testrun.py failed none2e       # bare node-ids, to feed back to pytest
```

`tools/progress_plugin.py` streams **each test outcome** to
`.test-progress/<batch>.jsonl`, flushed per test, so `status` is accurate *while
the run is in flight* and readable from any other shell or session — the path is
stable and git-ignored, never a job-specific temp file.

**One run per batch.** A second run of a batch already running is refused while
`.test-progress/<batch>.lock` is held (a `flock` the kernel releases when the
first run exits); `--force` runs it beside the first, their progress
interleaved in one file. Different batches run side by side.

The working loop this enables: run the tests the change touched, read
`status --fails`, fix, then `run lf` to verify just those failures instead of
paying for a whole re-run. A whole batch is for a change that moves or removes a
whole surface, not a step before every commit.

> A truncated view hides failures: a `tail` shows a fraction of them, and
> conclusions drawn from it ship regressions. `status --fails` shows every one,
> a line each.

**What `status` says is about what it ran, and it says so.** A `done` from other
code reads `done, ON OTHER CODE`, with when it ran: a digest of every file git would
keep is recorded at the start of a run, so a result from before an edit is not taken
for today's, and a commit, which changes no byte, leaves it standing. A file or two
named after a batch (`run e2e tests/x.py`) is `custom`, `a part, not the suite`. A
skip is not a pass and an expected failure is neither: each is counted apart and
listed with its reason, a file that skips itself whole among them, and an expected
failure that passes fails the run (`xfail_strict`).

Two habits that go with it: never conclude "the suite is green" from a truncated
view, and when an unfamiliar test fails, check it against `HEAD` in a throwaway
`git worktree` before assuming it is someone else's problem — that is how you
tell a regression you just pushed from breakage that was already there, and it
takes a few seconds.

### 6.1a A run is spread over the machine's cores

`run` hands the tests to pytest-xdist: `--workers N` processes, by default a
quarter of the cores and at most 8; `--workers 1` is one process. Two rules
decide what may run beside what, and `tests/conftest.py` applies both as the
tests are collected:

1. **A file whose tests share a fixture runs whole, in order, in one
   worker** — one with a fixture wider than a test (module, class or package
   scoped), and every e2e file. Its shared fixtures are built once and its
   tests meet each other exactly as in one process, so spreading a run changes
   *when* such a file runs, never *how*. pytest itself moves the tests of a
   session-scoped parametrized fixture together across files — every browser
   test, by pytest-playwright's `browser_name` — so the collection hook puts
   each file back together after it, in the order pytest gave its tests: a
   file split builds its shared fixtures twice, real runs among them. **Every other
   test runs on whichever worker is free**: its fixtures are its own, so where
   it runs changes nothing — a contract table's rows, each preparing its own
   calculation, run side by side *(the user, 2026-10-18: a 40-row table took a
   minute on one worker while seven sat idle)*.
2. **A file that runs a real engine runs alone among those that do.** A test
   that starts SIESTA, TranSIESTA or PySCF — itself or through a fixture —
   is an `engine` test (§ 1), and every file holding one shares one worker.
   **The mark is derived from the fixture that makes the run, never written
   beside it**: each fixture that makes a real run — the session's in
   `conftest.py`, or a module's own, made down `support.real_runs`' road
   (`on_the_road`, `road_at`, or a maker that takes them) — is declared with
   `support.real_runs.makes_a_real_run(scope, *needs)`, its run's needs of
   the machine (§ 3) stated with it, and the collection hook marks every
   test that asks for one, directly or through another fixture.
   A hand `@pytest.mark.engine` stays only where a test's own body starts
   the engine: a test that asks for a run with no mark would have the
   worker its file runs on make that run again, beside the engine worker's.
   Two computations never overlap (the same one-at-a-time rule
   as job submission), and an engine's threads never compete with another
   engine's.

`run lf` stays in one process: it re-runs a handful of tests, picked by their
ids as they are collected. It runs only when pytest's last-failed list names a
test file here; a list naming none — empty after a green run, or holding only
xdist's own report of workers that disagreed — is nothing to rerun, where
pytest's `--last-failed` would run every test.

**A test's id and its place in the collection may not depend on the process.**
Every worker collects the whole run, and xdist refuses a run whose workers
disagree on the list, order included — so a clock value, an unsorted set, a
random draw, a pid or a temporary path belongs inside the test, never in its
parameters.

What a spread run keeps from a one-process run:

- **One progress file, one writer.** Only the process `testrun` starts writes
  `.test-progress/<batch>.jsonl`. The workers receive the run's own arguments,
  so they load the plugin too, and it stays silent in them. Every result is
  relayed to the writer, so the file reads exactly as a one-process run's
  does.
- **A crash ends the run.** A worker that dies ends it: the groups the live
  workers hold finish, and no group is handed out again. The test it was
  running is recorded as failed with the crash as the reason, so
  `status --fails` names it, and a test is counted once however many records
  name it — so the tests no worker reached leave `ran` short of `collected`,
  and `status` calls the run PARTIAL. `testrun` passes
  `--max-worker-restart 0` because a replacement worker is wrong when the
  dead one had finished groups: xdist 3.8.0 hands those back as work, the
  replacement is given one with nothing left in it, and the run waits for
  ever (measured 2026-09-30).
- **A file that fails to collect is a failure of its own.** One process stops
  at it; a spread run goes on with the other files. Either way the file is
  recorded, named by `status --fails` with its error, counted in FAIL and
  never in `ran`.
- **Plain test ids.** xdist appends the group to every id
  (`…::test_x@tests/test_y.py`); `tests/conftest.py` takes it off each result
  before anything reads it, so `status --fails`, `failed`, the terminal's
  summary and the last-failed cache carry ids pytest accepts back.
- **The canaries.** The `the_suite_leaves_your_*_alone` fixtures run once per
  worker. Each worker's window covers every test it runs, so together they
  cover the run.

Two batches launched side by side each get their own workers, and each its
own engine worker; `run all` covers both in one run.

**Why a quarter of the cores, at most 8** (the one-process runs of 2026-09-29,
by file): `none2e` took 50 minutes, 49 of them outside the engine tests and
most of that per-test setup, which spreads evenly; its longest file takes 3.4
minutes, so past ~8 workers that file sets the wall time. `e2e` is bound by its
engine tests — 15 of its 23 minutes — which run one at a time at any worker
count. Among its engine modules is `test_siesta_raman_step_e2e.py`: two
SIESTA CO₂ vibrations at a 500 Ry mesh, Raman for all four modes, on eight
ranks each — about seven minutes (7:07, measured 2026-11-29), the user's
choice to keep it in the batch. The other three quarters stay with the dev server and the engine
tests' own threads. Measured on 2026-09-30: `run all` on eight workers ran all
9540 tests in 20 minutes, where the two batches took 73 one after the other.
The 64 engine tests ran one at a time from minute 1.4 to minute 20.0, and the
rest finished inside that window on the other seven.

## 7. What gates a commit

There is **no CI**. What gates a commit is **the tests the change touched**;
the package's pyflakes check is the release's close
([`plans/plan.md`](?doc=plans/plan.md), *How a release closes*;
[`process/conventions.md`](?doc=process/conventions.md) § 1), and the pre-commit hook
(`.pre-commit-config.yaml`, installed by `make precommit`) runs file hygiene,
pyflakes and a `node -c` syntax check only where a person installs it.

The tests the change touched run through `tools/testrun.py` (§ 6.1) before
committing: the unit's own tests and every test file that touches a name the
change moved or added. The set is found by what the change touched, never by
layer, so it holds the touched areas' e2e tests too, run as said below — the 2026-06-14
workspace-dispatcher clobber shipped through three commits because the e2e
test that caught it sat behind `-m "not e2e"`.

The whole suite is not a step before every commit *(user, 2026-09-30)*. It
runs when the touched set cannot bound what could break — a change that moves
or removes a whole surface — and the reason is said before it is launched.

A ready-to-use GitHub Actions workflow sits beside this doc at
`process/github-workflows-test.yml`. It is a **template, not a live workflow** —
copy it to `.github/workflows/test.yml` yourself if you want CI; it is
deliberately not installed there.

**A slow test runs for what the change altered** *(user, 2027-01-01)*: a
browser or engine test by its node id, the change's main job first; a whole
slow file is never run to look for bugs, which are found by reading the code.
A test that starts an engine (SIESTA, TranSIESTA, PySCF) runs on the person's
word, asked with what it is for.

**No release ships with a failing test unexplained** *(user, 2027-01-01)*. A
test that fails is read to its cause and fixed — the code where the code is
wrong, the test where its contract changed — before the release, whether this
change broke it or an earlier one did: "it failed before" is no answer. A
change that adds or edits a test file also runs `tests/test_missing_test_tooling.py`
(under a minute), which collects every test file as a machine without the
opt-in tooling does.

## 8. Test map (the meta-tests)

- `test_monitor_watches_a_live_run_e2e.py` — the monitor's shipped files read a
  run made on the road, with molbuilder absent ([`architecture.md`](?doc=architecture.md) § 3; the layer rule itself is review's).
- `test_pyscf_bundle_runs_alone.py` — every module the PySCF script imports loads
  from `mb_pyscf.pyz` with molbuilder absent, and writes a pair the package's
  codec reads back.
- `test_security_headers.py::test_no_page_served_carries_inline_javascript`,
  `test_negative_body_assert_lint.py`, `test_every_document_draws_e2e.py` —
  the artifact lints (§ 6): no inline script on a page served, no unguarded
  body assertion, and every document the Documents tab serves drawing each
  of its diagrams and figures — opened in a real browser from the server's
  own copy of `docs/` (`support.live_server.serve`).
- `conftest.py`'s projects-tree guard — no test reads or writes the
  developer's real `projects/` tree (§ 2a), by any spelling.
- `test_no_test_is_shadowed.py` — no test is silently replaced by a namesake
  defined later in its module or class, so never run (§ 3a).
- `tests/support/` — the shared doors, each in one place: the table below.
- `test_one_door_reads_a_structure.py` — the author's held atoms, regions
  and cell, saved as the `.xyz` + `.molstruct.json` pair, reach the deck
  through `molbuilder describe → prep`, because the pair is one file: a
  reader that drops the sidecar anywhere on the road shows up as a deck that
  relaxes every atom.
- `conftest.py` — the `web_client` and `app` fixtures (`support.road.served`'s
  app) + the shared fixtures (`isolated_projects_root` and its module-scoped
  sibling, `app_at` and `app_per_test`, `write_machine_record`).

**`tests/support/` — the shared doors, each in one place:**

| module | its doors | what a test uses it for |
|---|---|---|
| `road.py` | `jobset`, `road_tree`, `described`, `RUN_CARD`, `run_road_case`, `saved_by_name`, `served`, `prep_groups` | the road a test drives — the verbs as typed (`jobset`); the tree a test describes in; the one maker of a calculation, and the run card it states unless told another; the contract tables' one runner; structures saved under names, the paths a tab opens them by; the app a test serves; the one prep step, a calculation's groups or stages prepared for this machine or a named one, one at a time or at once — a test whose subject is the prep command itself types it |
| `real_engine.py` | `live_siesta`, `live_pyscf`, `PSML_DIR` | the road with a real engine: the machine read once, an engine env's `bin`, the conda hook; the checked-in pseudopotentials |
| `real_runs.py` | `makes_a_real_run`, `road_at`, `h2_optimization`, `prepped`, `swept`, `periodic_vibration`, `carried` | the real runs a pass makes once, each made by one maker and asked for through its session fixture in `conftest.py`; the declaration every fixture that makes a run carries, with what its run needs of the machine; a run's tree with the engine on the road; the one maker of the road's H2 optimization; a step of a real run prepared and kept under its name; the one maker of a displacement sweep; a SIESTA vibration of a hydrogen wire repeating along z; a carried run copied into a test's tree (§ 6a) |
| `replay.py` | — | a real run's output, shown as it grew |
| `job_python.py` | `lines`, `run`, `lines_without_molbuilder`, `run_without_molbuilder` | a job's python, the one way a test runs what travels beside a job: the standard library, the packages a bundle's row allows and its members — molbuilder's absence enforced by an import hook, never assumed, since the host env finds the checkout from any folder; `run`, given a bundle, builds it beside the job and allows its row; for a test that runs a job's whole work on an env carrying more than the bundle's row, the `…_without_molbuilder` pair, molbuilder alone refused |
| `pyscf_mol.py` | — | the one PySCF molecule a test hands the progress log's writer, PySCF not being in the suite's env |
| `model_vibration.py` | `model_vibration`, `model_hydroxyl`, `model_hydroxyl_across`, `model_springs`, `springs_water`, `M_D` | the model vibrations the mechanics' and the frame sets' fast tests compute with; a molecule of springs carrying its force constants, and its one water; the deuterium atom's mass — § 6a's named exception |
| `junction.py` | `au111_junction` | the junctions the real relaxations start from, and an Au(111) junction built through the slab API |
| `machines.py` | `SLURM`, `WORKSTATION`, `a_gpu_tool`, `no_gpu_tool`, `path_without`, `snapshot`, `ENVS` | a machine record's scheduler of each kind; the GPU tool the load monitor asks, and a machine with none; a PATH without a program's folders; the machine's capability snapshot as `diagnostics.detect` builds one, and its envs. The machine record itself is written by `conftest.write_machine_record` |
| `tooling.py` | `expect`, `PageTimeout`, `unmet`, `needs`, `scratch_env` | what a test needs beyond the host env — the opt-in tooling, an env, the env manager, a GPU — and the one reason it skips with when that is missing (§ 3, § 4); the one maker of a scratch env |
| `suite.py` | `linked` | a small suite run by the suite's own rules, for a test of the harness itself |
| `live_server.py` | `serve`, `free_serve_port` | the app on a live server, on the test's tree; a port for `serve start` whose notebook port is free too |
| `pages.py` | `signed_in`, `spectra_answered`, `spectra_served`, `where_and_name_answered` | the pages the app serves, signed out and in; a person signed in as the login stores them; what the load door answers of a result — whole, its run and where each phase stands beside it — and its results alone; the one save-where question answered |
| `envelope.py` | — | a request body carrying a structure |
| `form_fields.py` | — | a value a person sets on a form, and where its effect is |
| `sidebar.py` | — | a folder or a file reached as a person reaches it, the Results tab bound, a field committed |
| `node_esm.py` | `run_node`, `served`, `lifted`, `served_page`, `STATIC`, `LIB` | the Node harness (§ 4); a page as the app serves it; where the pages' files are |
| `spectra_page.py` | `PARTIAL`, `state_started`, `mode_shown`, `page_says` | the spectrum viewer's page script, read whole — the state it declares, a function of it, a constant of it, the block of its result readers; the panel as the app serves it, and the state it starts with; the box showing its mode; what the page says of a load's answer by its own pieces, on the panel as the app serves it — the phase dots, the sentence under the mode positions, the infrared line, the status line |
| `spectrumchart_standin.js` | — | the plotting library the spectrum chart draws with, stood in for what node cannot run |
| `form_schema_page.py` | — | a form-schema panel on the page the app serves |
| `task_setup_page.py` | `under_node` | the Task setup page's editor and its file; the page as the app serves it, run under node on a folder |
| `results_export.py` | — | the structure on screen saved out of the Results tab |
| `chemistry_card.py` | — | the chemistry card, read as a person reads it |
| `findings.py` | — | a page's findings, drawn row for row |
| `leftovers.py` | — | what opening again leaves on the page |
| `molview_page.py` | `opened`, `loaded`, `settled`, `run`, `given` | MolView's tests under node, ONE page door: the viewer's model and mount through the page's host (`molview_host.mjs`), the app's own routes answering (`support.node_esm.served`), the structures a test opens (`road.saved_by_name`) opened by path as a tab opens a file, the real workspace in one browser tab when a test asks for it, and the view lane's write awaited by the lane's own delay (`settled`); `run` puts a test's script on that page, after the test file's own page script (its helpers, a viewer mounted, the view lane attached by hand), with values worked out in Python as constants (`given`); it stands on a page's workspace in one browser tab (`workspace_page.py`) |
| `workspace_page.py` | — | a page's workspace in one browser tab: what the page keeps, the header's scripts a test names, then the workspace, on Node's own storage |
| `molview_3dmol_standin.js`, `molview_dom_standin.js` | — | the stand-ins MolView's tests add to the page: 3Dmol (WebGL, what node cannot run) and a DOM of MolView's own — open to move onto `run_node`'s page DOM (§ 4; [`plans/plan.md`](?doc=plans/plan.md)) |

A MolView test that asks the server asks the app's own routes, and one that
needs an edit still on its way while it asks another holds it with `__hold`
(§ 4), never a `fetch` of its own.
