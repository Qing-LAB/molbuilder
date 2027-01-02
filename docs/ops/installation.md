# Installation — molbuilder and its science backends

**Role:** guide and contract
**Domain:** ops
**Companions:** [`ops/deployment.md`](?doc=ops/deployment.md) — running the server once
it's installed; [`execution/overview.md`](?doc=execution/overview.md) — the job
system that dispatches into these envs; [`engines/siesta.md`](?doc=engines/siesta.md)
— the SIESTA engine (incl. the GPU *eigensolver setting*, as opposed to the GPU
*build* here).

**M1–M6 (§ 1a) are binding rules — the profile, the `Makefile` and the code
cite them by id; the rest of the chapter is guide.**

molbuilder itself is a light Python app, but the calculations it drives —
SIESTA, PySCF, AmberTools, and friends — have **mutually incompatible dependency
pins** (you cannot solve AmberTools, gpu4pyscf, and a real-MPI SIESTA into one
conda environment). So molbuilder installs each backend into **its own conda
environment**: a job's run script activates its env, and molbuilder installs,
verifies and probes each through the detected manager's own `run`, addressed
at the env's prefix. Installation is
mostly about creating those environments — and one command does it.

## 1. The environment model

There is **one host environment you live in** (`molbuilder`) plus **one
environment per backend family**. molbuilder runs in the host env; each job
runs in its backend env, which its run script activates.

```mermaid
flowchart TD
  HOST["molbuilder (host env)<br/>the web UI + CLI + build-time chemistry<br/>python · ase · rdkit · openbabel · flask · sisl · netCDF4"]
  HOST -->|"installs, probes: the manager's run"| SI["molbuilder-siesta<br/>SIESTA 5.4.2 (MPI, precompiled)<br/>+ numpy · ase · sisl · netCDF4 (what a job's python reads its run and writes its result with)"]
  HOST -->|"installs, probes: the manager's run"| PY["molbuilder-pySCF<br/>PySCF · geomeTRIC · numpy · ase · netCDF4 · (gpu4pyscf)"]
  HOST -->|"installs, probes: the manager's run"| MD["molbuilder-MDtools<br/>AmberTools (tleap, sander, cpptraj, antechamber)"]
  HOST -->|"installs, probes: the manager's run"| GPU["molbuilder-siesta-gpu<br/>SIESTA+TranSiesta+TBtrans, CUDA-ELPA<br/>(built from source, optional)"]
  HOST -.->|"molbuilder jupyter start"| NB["molbuilder-jupyternb<br/>JupyterLab · ipykernel · marimo · code help · numpy/scipy/pandas/matplotlib · ase/sisl/netCDF4 · WebPDF<br/>(optional)"]
```

The dotted edge is the JupyterLab tab, and it is the only one: the notebook env
is **self-contained**. It holds the JupyterLab server, the `ipykernel` a cell
runs on, and the analysis stack — Jupyter is installed, activated and runs
there, and **no other env carries notebook tooling**. It deliberately holds no
science backend: a second copy of ase/rdkit/pyscf would be a second thing to
keep in step, and the day it drifted a notebook would stop reproducing what a
calculation does. It is an env for *reading* what a calculation wrote.

**A job env stays a job env**: no job env is a notebook kernel, because a
kernel needs `ipykernel`, which brings `debugpy`, `ipython`, `pyzmq`,
`tornado` and more into an env whose only job is reproducible calculation. See
[`web/jupyter.md`](?doc=web/jupyter.md) § 7.

Each environment is defined by a **recipe** — a frozen data record in
`molbuilder/envs/recipes.py` listing its channels, conda packages, pip packages,
and (for the GPU env) a from-source build plan. That registry is the single source
of truth; the `molbuilder envs` command reads it.

> **This page is the guide — what to type and what it does for you.** How the
> machinery underneath works (the registry's shape, the install state machine,
> the audit and repair) is
> [`ops/env-framework.md`](?doc=ops/env-framework.md).


## 1a. The package manager — one setting, one door *(2026-08-21)*

**Resolution order, everywhere in the CLI:**

1. **`envs.manager` in `molbuilder.json`** — which manager to use on this
   machine, an absolute path to a conda-compatible CLI (mamba /
   micromamba / conda) — a preference ([`configuration.md`](?doc=configuration.md) § 4).  Set it once
   on machines where the manager
   arrives via `module load` (ASU Sol), because a PATH probe's answer
   there changes with the shell's module state:

   ```json
   "envs": { "manager": "/packages/apps/mamba/2.6.2/bin/mamba" }
   ```

   A named manager that is missing or not executable **refuses with
   the reason** — it never silently falls back to a probe, because a
   wrong setting is a defect to surface.
2. The PATH probe: `mamba` → `micromamba` → `conda`.
3. `$MAMBA_EXE` / `$CONDA_EXE` (validated executable).

**The install script is not the CLI.** `bash scripts/install-env.sh` is run by
a person at a terminal, with the package manager loaded in that shell (on Sol,
`module load mamba` first), and finds it there: on PATH, through `$MAMBA_EXE` /
`$CONDA_EXE`, up from `$CONDA_PREFIX`, or in a common install folder.
`envs.manager` is for what runs with no one there to load it — molbuilder's
own commands and the runs they prepare *(the user, 2026-11-19)*. A command that
finds none says so in one sentence: load it in this shell and run the command
again.

The resolver lives in `molbuilder/diagnostics.py` and NOWHERE else —
a module that probes for a manager by name is a second door, and review
refuses it ([`process/code-audit.md`](?doc=process/code-audit.md) § 1c).  Every consumer reads
`caps.conda_binary`; `doctor` and `repair` print the resolved manager
**and its provenance** at the head of their output, so "which manager did it
use" is never a mystery to reconstruct from a stack trace.

### One door for RUNNING, not only for finding *(2026-09-12)*

*(User: "different machine could have different setups. It might not be conda at
all. It could be mamba... use the detected activation method and the correct way
to execute the script rather than directly hacking to the directory.")*

Detecting the manager was half the rule. **How a command gets INTO an env is the
same question**, and the answer is the same: ask the thing that knows.

> **M1–M6 here are the package-manager rules.** They are not
> [`configuration.md`](?doc=configuration.md) § 5's M-1…M-6 (the machine
> record's rules), nor [`execution/project-layout.md`](?doc=execution/project-layout.md)
> § 2.3.1b's M1–M6 and M2a (capability against allocation). A citation from
> another chapter names this one: "`ops/installation.md` M6".

| | the rule | what the violation looks like |
|---|---|---|
| **M1** | **The manager activates; molbuilder does not.** A step enters an env as `<mgr> run --prefix <the prefix the manager reported> …` (by `-n <env>` only before the prefix is known) — the detected binary's own mechanism, which performs the activation the env's own packages expect, `activate.d` hooks included | exporting `PATH` / `LD_LIBRARY_PATH` / `CONDA_PREFIX` by hand and sourcing `<prefix>/etc/conda/activate.d/*.sh` from a generated shell script |
| **M2** | **A path inside an env is ASKED FOR, never derived.** The prefix comes from the manager — `env list --json`, `info --json` | `<manager root>/envs/<name>`, `~/.conda/envs/<name>`, `Path(binary).parent.parent/etc/profile.d/conda.sh`. The binary's path says where the **manager** is installed; it does not say where that manager keeps envs, and on exactly the machines `envs.manager` exists for, the two differ |
| **M3** | **A remedy names the DETECTED manager** — `caps.conda_binary` | a literal `conda env remove …` printed on a machine that has only micromamba: a remedy the person cannot run |
| **M4** | **A manager's bug is MEASURED, then worked around — inside the one door.** Taken only when that bug's signature actually appears, reported once, and **not** recorded as the step's outcome: a broken manager is a fact about the machine — so **the machine's record remembers it** (`jobset probe` measures it there, `manager_run`, kept as [`configuration.md`](?doc=configuration.md) § 5 M-2 says — the record's one shape) and the door reads the record before it tries, trying nothing the record says is broken; calling every step on such a machine `RECOVERED` would say the PACKAGE came from elsewhere | making the workaround unconditional: every other machine loses the manager's real activation, the bug becomes invisible, and the hand-written copy drifts — twice, here |
| **M5** | **A remedy the program prints may not destroy working state.** A fix command must be runnable *and* must not be ruinous: nothing may propose removing the env the process is running from | `doctor` printing `install molbuilder --clean --yes` for the host env |
| **M6** | **What runs in an env is the env's own — its Python and its programs, named by its path; no other is ever tried.** What that means at each place a program starts: *M6 in full*, below | a bare `python`, `mpirun`, `tleap` or `jupyter` that `PATH` answers when the env lacks one; `#!/usr/bin/env python3` atop a written script — the full list below |

**M4 in practice.** Some mambas' `run` generates a shell stub whose `exec --`
bash rejects (mamba 1.x; the `mamba` module 2.9.0 on ASU Sol, seen 2026-10-18)
— a real failure on real clusters. Why molbuilder measures it rather than
checking versions, how the door works around it, and how the machine's record
keeps the measurement are [`ops/env-framework.md`](?doc=ops/env-framework.md)
§ 5.6. **What the person sees**, the first time on such a machine, on stderr: *`mamba run` does not work on this machine:
it stopped before the command started … Nothing ran. For the rest of this command
each env is entered as `run` would enter it: its prefix, its bin on PATH, its
activate.d hooks. Saved in this machine's record (…), so no later command
measures it again.* It names no version,
because none was measured; the rest of the command's output is the real result.
It happens **once per machine, not once per command** *(the user, 2026-10-18:
"remember the measurement in the machine record so it stops repeating"; "facts
has only one version")*: later commands read this machine's record and say
nothing; on a machine with no record yet the note says so, and
`jobset probe --write` writes one.

**M1 and M4 hold** for all three dispatches —
install steps, build phases and tool routing — through one door,
`builds.dispatch_into_env`. Verified on conda 26.7.1 (`envs doctor`: four envs
verified, no generated shell) and, for the mamba-1.x stub this machine cannot
produce, by a fake manager that emits exactly its signature
(`tests/test_envs_enters_the_env_through_the_manager.py`).

**M3**: the remedy speller lives below the surfaces (`envs/hints.py`), so
`recipes.py` imports it rather than hand-copying a command that could name a
recipe `recipe_by_name` rejects. The `--clean` help names the detected manager,
and `EnvState` / `EnvReport` carry the manager so a report can spell a removal
line.

**M2 holds where the config is written too**: `initconfig.conda_hook` asks
`<mgr> info --json` for `root_prefix`, never the binary's grandparent,
because the line it produces is this machine's
`env_init.preamble`, copied into every record the probe writes, and a wrong one
fails in a job on a cluster, not here. The
manager a cluster module puts on PATH is a shell wrapper whose own location says
nothing about the installation, which is exactly what a derivation cannot see.

**Cluster note (ASU Sol):** the module's `mamba` is a shell wrapper,
and login nodes kill memory-heavy solves — `rc=137` from `repair` means
the login node's cap killed the dependency resolution, and the repair
says so and hands over the `salloc` line.  Run installs and repairs
inside a short interactive allocation.

#### M6 in full

The table states the rule in one line. At each place a program starts, it
means:

- **The door** hands the manager no active env, so the manager's activation
  puts the env's `bin` first on `PATH`.
- **A Python the env carries** is named `<prefix>/bin/python` (or `python3`)
  (`builds.env_python_argv`).
- **A tool molbuilder routes** (`diagnostics.TOOL_TO_CATEGORY`: `tleap`,
  `sander`, `cpptraj`, `parmchk2`, `antechamber`) runs from its env by its
  path, and where the env lacks it nothing runs (`envs.run_tool`).
- **A probe** names the env's binaries by path — `envs validate`'s `python`,
  `ctest`, `make`, `mpiexec` and `mpirun`, its ELPA check entered through the
  door so the validators' own bare `mpiexec` is the env's.
- **A step or self-test written as a shell line** names
  `"${CONDA_PREFIX:?}/bin/python"` and the env's own program likewise (an env
  not entered stops the line, never reaching `/bin/python`).
- **A program of the env's Python** is started as that Python running it (the
  notebook: `python -m jupyterlab`, its kernel the env's own).
- **A job's Python** is `$_mb_py`
  ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 2.2a), its
  program the first on `PATH` in a folder of its env and its MPI
  `$CONDA_PREFIX/bin/mpirun`, else the job stops before its engine starts
  ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 2.3).
- **A file molbuilder writes for a person to run** carries no Python
  interpreter line — the `molbuilder` command is a `/bin/sh` script that names
  the host env's Python by its path (§ 4) — and a molbuilder command it prints
  is that command, as `identity.as_typed` spells it
  ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.3).
- **The machine's own programs** — the shell, the driver's `nvidia-smi` — are
  the machine's.

An env lacking one fails, said, naming the repair.

**What a violation looks like:** `shutil.which("python") or "python"` when the
env has none; `shutil.which("mpirun")` when it has none; `python -c …` or
`tleap` in a self-test, which the host's answers when the env lacks one; a
routed tool run from the host's `PATH` when its env is missing;
`#!/usr/bin/env python3` atop a written script; `jupyter lab`, which PATH's
`jupyter` answers when the env lacks JupyterLab.

**M6 has no exception** *(the user, 2026-11-21: "we should never try to reach
out of designated environment"; "make sure that no bare python or out-of-env
python is ever tried. period."; "apply the same rule to ctest, make, mpirun and
tleap too")*. A program that is not the env's own answers for another env:

- a self-test imports the host's packages and calls the env verified;
- `python -m pip install` installs into whichever interpreter answered — the
  host env, or `~/.local` — and leaves the env as it was;
- a probe measures a library through another install, or runs ELPA's validator
  under an MPI it was not built against;
- a system AmberTools builds different chemistry from the pinned one.

**Nor is a bare word the env's because the env was entered.** The manager's
`run`, called from a shell where an env is active — molbuilder's own may be —
puts the entered env's `bin` on `PATH` where the active env's stood, not
first: whatever stands ahead of it answers, an env holding its own program
included (measured 2026-11-21, conda 26.7.1: a `python` placed ahead on `PATH`
ran for both). Called with no env active, it puts the entered env's `bin`
first (the same measurement). A site's activation can leave its own ahead as
well (ASU Sol, 2026-08-21 and 2026-10-24,
[`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 2.2a). So the
word is never left to `PATH`.

**Where it is enforced:**

- **the door**, for every command it carries — the caller's active env not
  handed to the manager (`CONDA_PREFIX`, `CONDA_SHLVL`, `CONDA_DEFAULT_ENV`,
  `CONDA_PROMPT_MODIFIER`, `CONDA_PREFIX_<n>`), so its own activation, which it
  still performs (M1), is a first one; a bare `python`/`python3`/`python3.N` the
  env's by path, another path to a Python refused, an env without one refused
  before anything starts, naming `doctor`, which names the repair;
- **the tool router** (`envs.run_tool`, `route`) names the tool by its path in
  its env and refuses where the env is missing or lacks it;
- **the job's run script** takes its program from a folder of its env and
  launches it under its env's `mpirun`, stopping otherwise
  ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 2.3,
  `runwrap._program_launcher_block`).

**Where it is checked:** tests that put a decoy `python`, `python3`, `jupyter`,
`ctest`, `make`, `mpirun` and `tleap` first on `PATH` in a shell with an env
active, each failing loudly if reached, and run through them the door, every
self-test, a package step, the notebook's command line and its kernel, the
tool router and every `envs validate` probe; an env without its Python, which
must be refused, said (`tests/test_envs_enters_the_env_through_the_manager.py`);
and a run script started with a site's `siesta` and `mpirun` ahead of its
env's (`tests/test_launch_door_gate.py`).

molbuilder itself runs on the host env's Python, the one the person started;
what it starts of its own (the server's child, the notebook's shepherd, a
re-run of itself) is that one, `sys.executable`.

## 2. Installing — one command

**Prerequisite:** a working **conda or mamba** on the host (molbuilder does *not*
install conda for you). Linux / x86-64 is assumed.

From a clone of the repo:

```bash
bash scripts/install-env.sh bootstrap --yes
```

That script is a small **bootstrap shim** whose only job is the chicken-and-egg
problem — you can't run `molbuilder envs` until the host env exists. It: finds
conda/mamba, creates the **host `molbuilder`** env from its package list,
**`molbuilder/envs/host-env.txt`**, then hands off to `molbuilder envs bootstrap` on that
env's own Python. **`bootstrap`, in order** *(the user, 2026-12-10)*:

1. **asks its questions first** — how this machine enters a conda env, where the
   projects tree lives (§ 2.1) — before anything is installed, so no one waits
   through the installs to answer them; the answers are written at the end,
   so an install that fails loses no env already built. The plan is shown
   first, and *Proceed?* asked (without `--yes`) only when something will be
   installed;
2. **brings every env of the default stack to its recipe**: an env that is
   absent is installed; one that exists is audited (`doctor`'s audit,
   [`ops/env-framework.md`](?doc=ops/env-framework.md) § 6) and given only what the
   audit finds missing — nothing installed or fetched again where nothing is
   missing — then, where its recipe has post-install steps (the notebook
   env's Chromium and WebPDF page, GPU SIESTA's), checked as `doctor` checks
   it, those steps run where the check fails
   ([`ops/env-framework.md`](?doc=ops/env-framework.md) § 4.4); an opt-in env you
   installed (the notebook's, GPU SIESTA) included, never installed again or
   wiped unasked. `--every-step` runs
   every step again on every env of the default stack;
   `--include-source-builds` adds the GPU SIESTA env (§ 6);
3. **points this machine at this checkout** — the host env's path file and the
   `molbuilder` command (§ 4) — saying what each named before and what it names
   now, from which checkout to which, where they differ;
4. **checks that `~/.local/bin` is on `PATH`**, and where it is not says so
   plainly, with the line to add to your shell's start file;
5. **writes the config** (§ 2.1) and **runs `doctor`**;
6. **says what is next, and only what is true** — an install offered for an env
   that is absent, never for one that is there.

Every env keeps a record of the conda packages it was built with
([`ops/env-framework.md`](?doc=ops/env-framework.md) § 6.1), so `doctor` can say
what changed in it since. `bootstrap --clean`, which removes each env of the
default stack (and GPU SIESTA with `--include-source-builds`) and builds it
again, is refused while a molbuilder server runs from the host env — it would
remove the env under it — naming each server and its stop,
`molbuilder serve stop --port` and its port.

**The host env's packages are that one file.** It is a plain list — `python
3.12`, `conda numpy`, `pip PeptideBuilder <why>`, one per line: a `pip` line
with its reason after the name, and comments above the lines that need one — and
both the shim and molbuilder's own
recipe read it, so a bootstrap and `molbuilder envs` always mean the same host
env. To add or drop a host package, change its line; nothing else holds the
list ([`ops/env-framework.md`](?doc=ops/env-framework.md) § 3.4).

`doctor` verifies the installed backends; its checks include `siesta`, the
`pyscf` import probe, and AmberTools `LEaP`. **Every problem it detects
ends with its exact fix command** *(user, 2026-08-20)* — a `next:` line
(`enable:` for gated features, `add:` for opt-in packages) naming the
install script's invocation that repairs it — so the report is the
instruction and this page is background, not a required detour:

| `doctor` found | the line names |
|---|---|
| a backend env missing | `install --yes` |
| the host env missing — the one the script runs its other verbs from | `bootstrap --yes` |
| packages missing | `repair` |
| a backend env whose check fails while its recipe has post-install steps | `install --yes` — it runs those steps again and removes nothing ([`ops/env-framework.md`](?doc=ops/env-framework.md) § 4.4) |
| only version or build pins differ | `repair --include-version-fix` |
| the same, in a source build, whose binaries a repair would not recompile | `install --clean --yes` |
| a gated feature off | `repair --include-optional` |

**How the line is spelled.** On this machine, by the checkout's full path —
`bash <checkout>/scripts/install-env.sh …` — so it runs typed in any folder
*(the user, 2026-11-22: "Launcher by full path"; `envs.hints.LAUNCHER`, every
printed env command's one spelling)*. In a file prepared for another machine,
and in a run script on every machine, in words: "`bash scripts/install-env.sh …`
in molbuilder's checkout" (`envs.hints.LAUNCHER_IN_CHECKOUT`), since nothing
prep writes names the machine it was prepared on and a run script is one file
for every machine
([`execution/preparing-for-another-machine.md`](?doc=execution/preparing-for-another-machine.md)
§ 2; the user, 2026-11-22: "Full path here, words there", "Run script: words
everywhere").

**Non-interactive use** *(2026-09-12)*. `doctor`, `list`, `validate` and `repair`
need **no flag and no terminal** — run them from CI, a batch step or `nohup` as
they are. Only `bootstrap` and `install` confirm the env manager, and both take
`--yes`. (Those four verbs define no `--yes`, and the shim asks none of them for
one — [`ops/env-framework.md`](?doc=ops/env-framework.md) § 8 has the rule.) `bootstrap` without `--yes` asks
what `molbuilder.json` does not already say, and says so up front when there is
no terminal to ask in.

Then you're ready, from any folder, in any shell:

```bash
molbuilder serve start      # the web UI on 127.0.0.1:8000
```

> **`molbuilder` is the command `bootstrap` puts in `~/.local/bin`** (§ 4). It
> runs molbuilder on the host env's own Python, by its path, isolated — never a
> bare `python`, which activation does not put first on `PATH` (M6) — so
> nothing has to be activated first. molbuilder is not pip-installed into the
> host env: `bootstrap` writes the env one path file naming this checkout,
> `molbuilder-source.pth` in its `site-packages`, so the env's own Python finds
> molbuilder, and rewrites it on each run, so a moved checkout follows
> ([`ops/deployment.md`](?doc=ops/deployment.md) § 0; the user, 2026-11-22: "Host
> env points at the repo").

Once the host env exists, **`molbuilder envs` is the same surface** the shim used —
`list`, `install <name>`, `bootstrap`, `doctor`, `validate`, `clean`, `repair`,
`init-config` — and the shim's one subcommand that is no `envs` verb,
`examples`, is `molbuilder examples` (§ 2.1).


**What `bootstrap` leaves you with** — the whole shape (the checkout, the host
env and its path file, the `molbuilder` command, the engine envs, the config
directory, the projects tree) and how a command finds molbuilder is
[`ops/deployment.md`](?doc=ops/deployment.md) § 0. Its questions are asked first;
`init-config` writes the answers after the installs, before the closing
`doctor`, and seeds a config directory you can start from rather than one you
have to discover:

```
<config dir>/                      0700
├── molbuilder.json                0600 -- a TEMPLATE: env_init as you
│                                  answered, every section that can be empty
│                                  present and empty, each with a comment
│                                  saying who fills it (you, or a command)
├── environment.json               this machine, probed -- env_init copied in
├── environments/                  0700 -- records for machines you prep FOR
│   └── README                     that the probe runs on the TARGET and the
│                                  record is copied here -- the mistake this
│                                  directory invites
└── secrets/                       0700 -- EVERY credential molbuilder keeps
    └── README                     0600 -- the mode rule, the two kinds of
                                   credential in here, the function each is
                                   reached through, and mock notify channels
```

`<config dir>` is [`configuration.md`](?doc=configuration.md) § 2.1c's. The
session key, the notify channels file, the run-report signing keys and each
OAuth provider kind's client secret all live in `secrets/`, and
`molbuilder.json` names no secret but the cert files
([`configuration.md`](?doc=configuration.md) § 3.1).

Two things are **asked**, never detected, because install time is the one
moment in the program's life when the answer is both known and being discussed
— conda has just been located and you have just confirmed it — and every later
surface can only report that nobody said:

* **how this machine enters a conda env** — the activation has no default, and
  unset it makes *every* generated run script refuse to render
  ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 5.2). It
  is written into `molbuilder.json` as `env_init`, beside the preamble found
  from the conda installation, and `jobset probe --write` copies both into
  every record it writes ([`configuration.md`](?doc=configuration.md) § 4).
* **where the project tree lives** — its default is inside the checkout, which
  is often not what you want on a cluster (a home with a quota, or scratch).
  Declared, it is written as `paths.projects`.

`--yes` takes both defaults and **prints** them; `--projects PATH` declares the
tree without asking. What `init-config` writes, what it asks, and the few
things it may rewrite in a file you wrote are
[`configuration.md`](?doc=configuration.md) § 3.2.

**Where the tree is, you are always told.** Four things can answer, in the order
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5 gives, so every
`jobset` verb, `serve` and `envs doctor` print the path **and which of them
supplied it**:

```
projects  /scratch/<user>/mb/projects   (molbuilder.json -> paths.projects)
projects  <checkout>/projects   (default -- no paths.projects set)
```

### 2.1 What `bootstrap` seeds — the config directory *(2026-09-08)*

`bootstrap` asks **`molbuilder envs init-config`**'s questions before the
installs and writes its answers after them, before the closing `doctor`. What
it seeds — the config directory and its files, each one's mode, the READMEs,
and the projects tree's own folders — and the rule that it never overwrites a
file you wrote are [`configuration.md`](?doc=configuration.md) § 3.2; the
picture is the tree above.

**The activation is asked, never sniffed** — it is *declared*
([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 5);
nothing detects it. Override it without being asked — it reaches your runs once
this machine's record copies it (`molbuilder jobset probe --write`, which the
step names):

```bash
bash scripts/install-env.sh init-config --activation "source activate" --yes
```

**A file you wrote is never overwritten**, and every step says what it did.
Re-run it any time:

```bash
bash scripts/install-env.sh init-config     # idempotent; asks only what the file does not say
```

**The projects tree's own folders** — its pseudopotential library and
molbuilder's example notebooks (their rule:
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5) — are
the last of `init-config`'s steps. To write the notebooks again without seeding
anything:

```bash
bash scripts/install-env.sh examples      # molbuilder examples, through the shim
```

**What it deliberately does not seed**: `scheduler`, refused in
`molbuilder.json` ([`configuration.md`](?doc=configuration.md) § 4). The queues and node topology are *facts about a machine*, which `jobset
probe` measures into `environment.json`; a job states its own queue, time limit and
memory ([`execution/architecture.md`](?doc=execution/architecture.md) § 5.2).

**Sign-in, TLS, the admin list** are sections of the same `molbuilder.json`.
`molbuilder auth-setup` writes the `auth` block (CAS or Google) and **preserves
every other key**, so running it after `bootstrap` keeps every seeded
section — it refuses only when an `auth` block is already there, and
`--force` replaces its providers list and nothing else — the write is a merge,
so `auth.trust_proxy` survives. For the other providers (GitHub, Microsoft,
ORCID), TLS and the admin list, the keys are documented where the rules live —
there is **no example config file in this repository** to copy from, and that is
deliberate ([`ops/deployment.md`](?doc=ops/deployment.md) § 5: a config file is yours, and a second
hand-maintained template only drifts from the one `init-config` generates).
Reference:
[`ops/access-control.md`](?doc=ops/access-control.md) and
[`ops/deployment.md`](?doc=ops/deployment.md) § 5.

### 2.2 Choosing the Python every env is built on

One value: the `python` line of `molbuilder/envs/host-env.txt` (**3.12** today),
which `--python` or `MOLBUILDER_PYTHON` overrides. It sets the `python=` pin in
**every** recipe — there is no exception:

```bash
bash scripts/install-env.sh bootstrap --python 3.13 --yes
MOLBUILDER_PYTHON=3.13 bash scripts/install-env.sh bootstrap --yes   # equivalent
```

Four things are worth knowing before you move it.

* **It is read when the recipes are imported**, like `MOLBUILDER_GCC` (§ 6.1), so the
  shim consumes `--python` rather than forwarding it. A long-running
  `molbuilder serve` keeps the value it started with until it is restarted.
* **A minor version, not a major.** conda reads a bare `3` as `3.*`, so two
  machines installing weeks apart would resolve different interpreters. The
  flag refuses anything but `3.<minor>`.
* **The floor is real** — it is `pyproject.toml`'s `requires-python`, which the
  script reads (3.12: molbuilder's code uses its syntax). The flag refuses
  below it in the first second rather than after a multi-gigabyte solve. The ceiling is
  not guessed at: whether conda-forge has rdkit, openbabel and sisl for a
  given python is the solver's question and it answers it.
* **Every env carries it, `molbuilder-siesta` included**, and it costs that
  solve nothing: with `python=3.12` it resolves the **identical** siesta build
  (`5.4.2-mpi_openmpi_h9ae7e9f_3`), drops nothing, and adds 9 packages
  (80 → 89). Why every env needs one is the next paragraph.

**It does not appear in a generated job script, and that is why every env
needs one.** Every python a job runs — its deck, its monitor, its plugins — is
the activated env's own, `$CONDA_PREFIX/bin/python3`, and a job whose env
holds none stops before it starts ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 2). The
variable reaches a job by deciding what the env *contains*, never by being
written into a script.

That makes an env declaring no python a job that cannot start: it stops at
its first check, saying the env holds no python of its own. With the pin,
every job runs on the interpreter this variable names, on every machine the
env reaches.

## 3. What lives where — the backends

| Backend | Environment | How it's installed |
|---|---|---|
| **SIESTA (CPU)** | `molbuilder-siesta` | conda `siesta=5.4.2=mpi_openmpi_*` — the MPI build string is load-bearing (a `nompi_*` build silently runs serial) |
| **SIESTA (GPU)** | `molbuilder-siesta-gpu` | **built from source** (§ 6), not a conda package |
| **PySCF, geomeTRIC** | `molbuilder-pySCF` | conda (`pyscf`, `pyscf-dispersion`, `geometric`) + pip `pyscf-properties` **from git**, with the index as a declared fallback, for analytic IR — see § 3.1 |
| **gpu4pyscf / cupy** | `molbuilder-pySCF` | pip `cupy-cuda<N>x[ctk]` + `gpu4pyscf-cuda<N>x` — the `<N>` wheel suffix is **derived from the host's CUDA version** (`cuda13x` by default, `cuda12x` on a CUDA-12 host), not hardcoded — optional, GPU only |
| **AmberTools** (tleap; sander and cpptraj for `minimize`) | `molbuilder-MDtools` | conda `dacase::ambertools-dac=26` |
| **RDKit, OpenBabel, ASE, sisl, netCDF4, biopython** | host `molbuilder` | conda |
| **numpy, ASE, sisl, netCDF4** in the job envs | `molbuilder-siesta`, `molbuilder-siesta-gpu` (numpy, ASE, sisl, netCDF4); `molbuilder-pySCF` (numpy, ASE, netCDF4) | conda — a SIESTA vibration's job derives its modes with numpy after the force-constant run ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.5) and writes its result's data file with netCDF4, as a PySCF vibration's deck does ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.10, part 5), and its run script does not start the engine without them; ASE because a job's own python reads a geometry through molbuilder's one XYZ reader (`Structure.from_xyz`, imported from the job's bundle), whose parse is ASE's ([`engines/pyscf.md`](?doc=engines/pyscf.md) § 3) — in every job env, so which engine a job runs under never changes what it can import (the user, 2026-10-10); sisl is SIESTA's own reader of its outputs (`.HSX` and `.TSHS` binary, `.TBT.nc` NetCDF, `.PDOS` XML), in every SIESTA env so a job can always read what its engine wrote ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 D5). The same packages on both SIESTA recipes, so the GPU switch never changes what a job can import. **An existing env gains what its recipe declares with** `molbuilder envs repair <env>` — the installer's own conda step for each missing package, added packages only (measured 2026-09-28: sisl 0.16.4 with netcdf4, pandas and xarray into both SIESTA envs) |
| **JupyterLab** (behind the JupyterLab tab) | `molbuilder-jupyternb` | conda `jupyterlab`, `ipykernel`, the analysis stack (`numpy`, `scipy`, `pandas`, `matplotlib`) and the file-level science libraries `ase` and `sisl`, `netcdf4` to open the data files molbuilder writes and `xarray` to read them as the post-processing document does, and `nbclient` and `nbformat`, which run a notebook start to end with no browser — molbuilder's example notebook's test and `tools/make_example_runs.py`, which saves it with its outputs ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6.1) — and `nbconvert` and `playwright-python` with Chromium inside the prefix, the WebPDF export, its page molbuilder's so a mermaid diagram prints (`molbuilder/envs/webpdf/`, [`web/jupyter.md`](?doc=web/jupyter.md) § 7) — and `marimo`, which makes the example notebooks' marimo forms (not inside Lab yet, [`web/jupyter.md`](?doc=web/jupyter.md) § 7), and the language server `python-lsp-server-base` with `pyflakes` and Lab's `jupyterlab-lsp`, code help while typing ([`web/jupyter.md`](?doc=web/jupyter.md) § 7) — **the whole notebook environment, entire**. Jupyter is installed, activated and runs here, and **no other env carries notebook tooling**. It holds no calculation engine (no pyscf / siesta / rdkit): a notebook reads the MD and trajectory formats calculations produce, and is not a second place to run one; a frame set is made here only through molbuilder's motion toolkit, never with `ase` ([`web/jupyter.md`](?doc=web/jupyter.md) § 7, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1). A notebook's LaTeX is drawn by the MathJax JupyterLab carries in its own bundle, so the recipe adds no math package. **Opt-in**, like the GPU env: `bootstrap` does not install it |
| **PeptideBuilder, pubchempy** | host | pip |
| **Plotly.js** (every chart in the web UI) | host `molbuilder` | conda `plotly` — the browser bundle is package data of the Python package, and the app serves it at `/vendor/plotly.min.js` |
| **The web UI's other browser libraries** (3D viewer, editor, Markdown, diagrams, math) | none — **the source tree** | **committed** under `molbuilder/web/static/vendor/`, each beside its licence, its release and its citation — that folder's `README.md` is the inventory. They come with the clone and the app serves them; nothing installs them, and a new one is added by that README's procedure, not by a recipe |
| **X3DNA (3DNA)** | host-external | **manual** — restricted licence; you extract it and export `X3DNA` + `PATH` yourself |

The **isolation rule** is the whole point: a backend never contaminates the host
or another backend, so each can pin exactly what it needs.

### 3.1 The one from-git piece — `pyscf-properties` *(2026-09-11)*

Every other package in the registry comes from a channel or an index. This one is
fetched from **GitHub**, with the index as a declared fallback, for one module
PyPI has never carried. The reason is a packaging accident, not a preference:

- `pyscf-properties` has exactly **one** PyPI release — the `0.1.0` sdist of
  **2021-03-15**.
- `pyscf.prop.infrared`, which computes the **analytic** dipole derivative the
  vibration deck uses for IR intensities, was written **2022-02-22** — eleven
  months after that release — and **has never been released**. It exists only on
  master.
- `pyscf.prop.polarizability`, which the Raman path requires, is
  **byte-identical** between the sdist and master. Master is 14 commits ahead in
  total; six are the IR feature and the rest touch `nmr`/`efg`, which molbuilder
  never imports. So this is not a version bump that puts Raman at risk.

**The registry records WHERE each pip package comes from.** `pip_packages` is a
tuple of `PipPackage` records — a bare name normalises into one, and a record is
written out when the package needs a source, a force flag or optionality,
because a bare string conflates three things that only coincide for an indexed
package:

| | | breaks when |
|---|---|---|
| **identity** | what `dist-info` records — the audit's matching key | the spec is a URL |
| **source** | which index or URL supplies it | it isn't PyPI |
| **staleness** | whether a version comparison proves it's current | two trees share a version |

`pyscf-properties` is the first package that splits all three, so it is declared
as what it is:

```python
PipPackage("pyscf-properties",
           source="git+https://github.com/pyscf/properties.git",
           force=True,              # 0.1.0 means two different trees
           fallback_to_index=True,  # an unreachable GitHub must not cost us Raman
           reason="pyscf.prop.infrared was never released …")
```

Each consumer then does its own job from that one declaration: `install` builds the
command line, `doctor`'s audit matches on **`name` alone** (so a URL-sourced package
is never "permanently missing"), and `repair` reinstalls **from the recorded source
with the recorded flags** instead of issuing a plain install that would exit 0 and
change nothing.

**No SHA pin.** `pyscf/prop/infrared` has had four commits ever, the last in
February 2022. The upstream is cold; a pin would buy nothing and would have to be
chased by hand. `pip` records the resolved commit in `direct_url.json` — which is
what the audit reads — so what landed stays auditable without one.

**Three traps this creates, all handled by the record:**

1. **The version string cannot tell you which tree you have.** Master and the sdist
   both declare `0.1.0`. So `force=True`, and the audit compares **provenance**
   (PEP 610 `direct_url.json`) rather than versions. Do not "simplify" either into
   a version comparison — both would pass on an env that lacks the feature.
2. **A plain install is a silent no-op on an existing env.** Because the versions
   match, `pip install 'pyscf-properties @ git+…'` over the PyPI build reports
   *"Requirement already satisfied"* and does nothing. `force=True` renders
   `--force-reinstall --no-deps`, in both install and repair.
3. **An unreachable GitHub must not cost us the env.** `fallback_to_index=True`
   makes the install step carry the indexed build as a declared alternative: the
   runner tries the recorded source, and if that fails accepts the index -- the
   step is then **RECOVERED**, not OK, and the report names the alternative that
   ran. That distinction is the point: it is how you tell a clean install from a
   degraded-source one, and `doctor` then reports the provenance as
   `pip-source-optional`.
   Raman's `polarizability` — byte-identical in the sdist — survives; only the IR
   speed-up degrades.

Optional pip packages install in their **own non-fatal step**; optional *conda*
packages degrade differently, because conda solves everything at once. The
generic rule and its reasons live in
[`ops/env-framework.md`](?doc=ops/env-framework.md) § 4.3, their one home.

**A missing `infrared` is a WARNING, not a failure.** The env is degraded, not
broken: the deck still computes IR by finite-difference dipoles, spending `6N`
extra SCFs to get there. On a 4-atom test that made the **IR step** ≈35× dearer
(+81.5 s vs +2.3 s on top of the same Hessian) — the whole run is not 35× slower,
since the Hessian dominates either way. The physics is the same: the two
dipole-derivative tensors agree to **0.02%**, and the analytic path reproduces
Q-Chem's NH₃ intensities to **0.02 km/mol**.

So `doctor` reports it as a degraded capability with its own fix line, and the env
still audits OK:

```
==  molbuilder-pySCF  ==
    PySCF (CPU + GPU runtime libs); Spectra-tab Raman/IR + geomeTRIC geomopt; gpu4pyscf available when use_gpu=True.
    state:   present
    verify:  OK
    audit:   OK (11/12 ok; 1 optional unavailable -- gated features will be disabled)
        [pip-source-optional] pyscf-properties @ git+https://github.com/pyscf/properties.git  (installed: (default index))
          why: pyscf.prop.infrared -- the analytic dipole derivative -- was written 2022-02-22 …
    enable:  bash /home/you/molbuilder/scripts/install-env.sh repair molbuilder-pySCF --include-optional
```

Two independent surfaces catch it, deliberately: the **audit** compares provenance
on disk, while `verify_argv` imports the module and checks the **callable** — the
capability the deck actually needs, rather than a proxy for it. On a healthy env
the verify line reads:

```
pyscf 2.13.1, geometric 1.1.1, prop: polarizability OK
  IR: analytic dmu/dR available (pyscf.prop.infrared)
```

and on one without the module, the same `prop: polarizability OK` followed by a
warning naming the consequence and the repair command. The probe checks a
**function, never a version** — a version comparison would pass on an env that
lacks the feature.

`polarizability` is gated differently — it is **required**, because Raman
activities have no fallback path at all.

## 4. The `molbuilder` command

**`bootstrap` writes `molbuilder`, a small script, into `~/.local/bin`** — the
folder the XDG Base Directory specification names for a person's own programs
*(the user, 2026-12-10: "install under ~/.local/bin, and make that clear user
need to allow that path")*. It runs `<host env>/bin/python -I -m molbuilder`
with the words you give it: the host env's own Python, its prefix as the
installation found it through the package manager it found, and isolated
(`-I`), so the folder you stand in, `PYTHONPATH` and your user site-packages
never reach it; molbuilder is found through the host env's path file alone.
It hands molbuilder that package manager — conda, mamba or micromamba — where
your shell names none, as the install script does. Nothing has to be
activated. `bootstrap` writes it again on every run. **`~/.local/bin` has to be on your `PATH`**: on Ubuntu the default
`~/.profile` adds it at login once the folder exists; elsewhere, or for a shell
that does not read `~/.profile`, `bootstrap` says so plainly and prints the
line to add, and `doctor` checks it every time. Every molbuilder command
printed for you to type uses it, `molbuilder <verb> …`
([`execution/job-system.md`](?doc=execution/job-system.md) § 5.3) — an env
command (`bootstrap`, `install`, `repair`, as `doctor`'s *next:* lines name
them) stays the install script by its full path (§ 2), which runs where the
host env itself is broken; a job's run script never uses
it — it runs molbuilder on the job's own Python.

After install, `molbuilder <cmd>` gives you the CLI, and `molbuilder --help`
lists every command with what it does — the one list, kept by the CLI itself. The ones a person starts with: `serve` (the web
UI), `describe` and `jobset` (a calculation: describe it, prepare it, launch
it, read it back), `jobs` (the jobs launched from this machine), `envs` (this
doc), `examples` (molbuilder's example notebooks written into the projects
tree, § 2.1) and `pseudo`. Each has its own home — see
[`execution/overview.md`](?doc=execution/overview.md) for the run and job commands.

## 5. A worked example

You have miniforge on a Linux workstation, and you clone the repo:

```bash
git clone <repo> && cd molbuilder
bash scripts/install-env.sh bootstrap --yes
# → creates molbuilder, molbuilder-siesta, molbuilder-pySCF, molbuilder-MDtools
#   then runs `molbuilder envs doctor`
molbuilder envs list      # every default env exists (the doctor at the end of bootstrap verifies them)
molbuilder serve start    # open http://127.0.0.1:8000
```

A SIESTA job's run script enters `molbuilder-siesta`, and a PySCF job's
`molbuilder-pySCF`, with the activation line of the machine it runs on — the
`env_init` that machine's record holds
([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 5.2) — so you never
activate those yourself.

## 6. Appendix — building the GPU SIESTA (optional)

> ### What this env needs, and what it does not *(stated plainly 2026-09-14)*
>
> | | |
> |---|---|
> | **A GPU, to build** | **No.** The build completes on a machine with no NVIDIA hardware at all. |
> | **An NVIDIA driver, to build** | **No.** A missing driver is a warning, never an error. |
> | **CUDA installed on the host** | **No, and it is never read.** The CUDA toolkit is a conda package and lives inside `$CONDA_PREFIX`. |
> | **A minimum CUDA version** | **None is declared.** The toolkit version is the recipe's own pin (`cuda-version=` — `MOLBUILDER_CUDA_VERSION`, else the major the driver reports, else `13.*`; [`ops/env-framework.md`](?doc=ops/env-framework.md) § 3), so there is nothing to check it against. ELPA documents no minimum either — the only CUDA version in its changelog is a workaround *for* versions below 12.1. |
> | **A driver, to RUN on the GPU** | **Yes** — on the machine that runs the job, and only for the GPU path. That is why it is listed as an *optional* system precondition, which `install --dry-run` prints. |
> | **A card this CUDA builds for** | **Yes — checked before ELPA's build.** The env's own compiler lists the architectures it builds for (`nvcc --list-gpu-code`, asked once the env is made; no list of the architectures a CUDA builds for is typed into molbuilder). The target is `MOLBUILDER_CUDA_CC` where it is set, else the card `nvidia-smi` reports, else `sm_80` (*CUDA target architecture*, below); the card is named only where it set the target. A card the list does not hold — a GTX 1080, `sm_61`, under CUDA 13, whose oldest is `sm_75` — stops the install before anything is built, naming the card, its architecture and what this CUDA builds for, and points to the CPU build, `molbuilder-siesta` (`builds.preflight`). No older CUDA is offered. |
> | **A card that would help** | **Said, never required.** SIESTA's GPU solver works in double precision. A card whose double precision runs at 1/32 of its single precision or slower — a T4 or an RTX 20xx at 1/32, an RTX 30xx, 40xx or 50xx at 1/64 — is unlikely to beat the CPU build, and the install says so as a warning before the build, *Proceed despite warnings?* answered yes by default and by `--yes`: a bench of both tells, and the card is yours to use. The cards fast in double precision (A100, A30, H100, B200, at 1/2) are said nothing of, nor is a card the table does not list. The rates: `molbuilder/data/gpu_double_precision.toml`, from NVIDIA's own throughput table. |
> | **gcc pinned to 14.3** | **Yes, and not because of CUDA** — SIESTA 5.4.2's `Src/kpoint_t.F90` miscompiles under gcc 14.4. The pin is keyed by SIESTA tag (§ 6.1). CUDA↔gcc pairing is a *separate* check. |
>
> **ELPA is not a CUDA application.** It is a dense-eigensolver library whose
> CPU kernels are worth having on their own; molbuilder builds it with
> `--enable-nvidia-gpu` so the GPU path *exists*, and a run selects it
> (`Diag.ELPA.GPU`) only where there is a GPU to select. The same binary uses
> ELPA's CPU eigensolver on a laptop. Installing this env on a machine without
> a GPU is a reasonable thing to do.

The `molbuilder-siesta-gpu` env is the only one **compiled from source**, because
a CUDA-accelerated SIESTA (with the ELPA GPU eigensolver, TranSiesta, and TBtrans)
isn't available as a conda package. `bash scripts/install-env.sh install molbuilder-siesta-gpu`
(or `bootstrap --include-source-builds`) automates the whole thing:

- the **toolchain comes from conda** — gcc/gfortran **14.3** (a deliberate
  minor-version pin, § 6.1) with its linker, archiver,
  C-library sysroot and kernel headers — and a ceiling on `libgfortran5`
  that keeps every *prebuilt* Fortran library readable by that compiler
  (§ 6.3) — and one library built from source so it stops depending on
  conda-forge's rebuild schedule at all, § 6.4 — plus cmake, ninja, OpenMPI, OpenBLAS
  (not MKL), ScaLAPACK, libxc, `readline`, and the **CUDA toolkit itself** (you
  do *not* install CUDA on the host). No host compiler should be required:
  conda-forge installs the toolchain under target-prefixed names only
  (`x86_64-conda-linux-gnu-gcc`) and ships no bare `gcc`, so an install step
  creates bare-name links in the env for the third-party Makefiles this build
  compiles. Without them, flook's bundled lua — which hardcodes `CC= gcc` —
  picks up `/usr/bin/gcc` on a machine that has one (mixing a host-compiled
  object into a conda-compiled SIESTA) and fails outright on a machine that
  does not. The shim step's own exit code is the gate on a fresh install; the
  `verify` step additionally **warns** when a bare `gcc` resolves outside the
  env, which is what you see on an env that lacks the links — re-run
  `bash scripts/install-env.sh install molbuilder-siesta-gpu` to pick the links
  up. It warns rather
  than fails because such an env still builds and runs SIESTA; the risk is
  latent, not present. Pointing bare `gcc` at the conda toolchain exposes a
  second half of the same problem: that compiler's header search covers its own
  directories and the sysroot, **not** `$CONDA_PREFIX/include`, and lua's
  Makefile *assigns* `CFLAGS` rather than appending, so conda's
  `-isystem <env>/include` never reaches it. The build step therefore exports
  `C_INCLUDE_PATH` and `LIBRARY_PATH` — read by gcc itself, so no Makefile can
  override them — which is how the bundled lua finds `<readline/readline.h>`
  on a machine with no `libreadline-dev`;
- **ELPA** is built from a version-pinned, SHA256-checked tarball
  (`2024.05.001`) with autotools (`--enable-nvidia-gpu`, `--with-cuda-path=<env>`),
  because conda-forge's ELPA carries no CUDA;
- **netcdf-fortran** is built from a version-pinned, SHA256-checked tarball
  (`4.6.4`, Unidata's release server) with cmake, ~1 min — for a different reason:
  conda-forge *has* the package, but rebuilt it against a gfortran newer than
  this env's, and Fortran `.mod` files are not forward-readable (§ 6.3, § 6.4).
  The **C** half, `libnetcdf`, stays a conda package;
- **SIESTA** (`5.4.2`) is cloned with submodules and built with cmake+Ninja, MPI +
  TranSiesta + ELPA + libxc + NetCDF all on. Its ELSI and the four ESL libraries
  are SIESTA's own submodules — compiled in place, not separate steps. cmake is
  handed the env's own MPI compilers (`-DMPI_*_COMPILER`) rather than finding them
  on `PATH`, so a system MPI first on the `PATH` is not what gets linked.

The build is resumable (a sentinel per finished phase, and a component whose installed binary still answers is skipped whole). **Make sure you
have enough free disk before starting**, and note that molbuilder does not
state a figure for it — the amount is not stable enough to be worth one. The
package set a solve returns depends on when you run it, and the peak is during
the compile (tarballs, a git clone, object files, a parallel `ninja`), well above
anything the finished env keeps. So preflight **measures** instead: it prints the
free space it found and the size of the largest conda env you already have, as a
scale. It reports this as information — nothing to confirm, no refusal — and
you decide.

An **NVIDIA driver is optional** — the binary builds and runs CPU-only without a
GPU; you only need `nvidia-smi` to actually use the GPU at run time.

### 6.1 Toolchain version — why 14.3, and how to change it

> **⚠ This pin belongs to the SIESTA version we build, not to molbuilder.**
> The claim is *"this SIESTA tag's `kpoint_t.F90` miscompiles under gcc 14.4"* —
> not *"molbuilder needs gcc 14.3"*. **When the SIESTA tag moves, re-test 14.4
> (and whatever is current) before assuming the pin still applies**; a later
> SIESTA may restructure that optional dummy procedure or fix it outright, and
> the pin would then be holding the toolchain back for a defect that no longer
> exists. The test is mechanical: build, then check `libsiesta.a` for an
> undefined `process_k_cell_`.
>
> **A second force will move this pin, and it is not SIESTA's.** conda-forge
> is migrating its Fortran stack to gcc 15 (seen 2026-09-16, when conda-forge
> rebuilt `netcdf-fortran` against gfortran 15 — § 6.3, *What it looks like
> when it is wrong*), and a prebuilt library built by a
> newer gfortran than this one cannot be compiled against at all (§ 6.3). The
> ceiling that holds that line is derived from *this* number, so when the
> migration reaches OpenMPI and libxc the env stops solving and the re-test
> above becomes due whether or not the SIESTA tag has moved.

**Verified end to end on a clean machine, 2026-08-14** — every install step
completed with the pin in place. The build plan has fifteen steps: five phases
for each of its three source components; that run predates the third,
netcdf-fortran (§ 6.4).

The compiler is pinned to a **minor** version, `gcc/gxx/gfortran_linux-64=14.3`.
`14` would not be a pin: conda reads it as `14.*`, so two machines installing the
same recipe weeks apart can resolve to different compilers and only one of them
builds.

That is not hypothetical. **gcc 14.4's gfortran miscompiles SIESTA's
`Src/kpoint_t.F90`** and the build dies at the link step:

```
undefined reference to `process_k_cell_'
```

`process_k_cell` is an *optional dummy procedure* argument of `kpoint_read`,
host-associated into an internal subprogram and called under `present()`. 14.4
emits a direct call to a global `process_k_cell_` instead of an indirect call
through the argument. No library exports that symbol, so **no linker flag can
fix it** — the fault is in code generation and the link is only where it shows.
14.3.0 compiles the same file correctly.

Only targets that link `libsiesta.a` fail (`siesta` itself and the
SiestaSubroutine drivers); the `Util/` binaries link fine, because the linker
never extracts the bad archive member. A build that gets to ~4650/4719 and then
fails on `Src/siesta` is this.

> **Do not apply the source patch that circulates for this.** It comments out
> both `if (present(process_k_cell)) call process_k_cell(...)` blocks and calls
> the callback safe to skip. It is not: that callback forces **exactly one
> k-point along the transport direction**, which is physically required in
> TranSiesta/NEGF because that direction is a semi-infinite open boundary, not a
> periodic one. Remove it and a transport run asking for a 4×4×4 grid silently
> uses 4 k-points along transport. Our binary contains that code — measured on
> the 2026-09-19 build, 176 `TS.*` keywords in the installed `siesta` (5.x folds
> transport into the main binary; the `-DSIESTA_WITH_TRANSIESTA=ON` the recipe
> passes is reported *unused* by 5.4.2's cmake and transport is built in anyway).
> So the patch trades a loud build failure for a quiet wrong answer.

**To choose a different compiler** — for the CUDA pairing below, or if 14.3 is
ever unavailable:

```bash
bash scripts/install-env.sh install molbuilder-siesta-gpu --gcc 13 --yes
MOLBUILDER_GCC=13 bash scripts/install-env.sh install molbuilder-siesta-gpu   # equivalent
```

**Which Python every env is built on** — `--python`, `MOLBUILDER_PYTHON` —
is no GPU setting: it is every env's, § 2.2.

**CUDA target architecture.** The GPU kernels are compiled for the compute
capability `nvidia-smi` reports on the machine you install from; with no GPU
there (a login node) the build targets `sm_80` (A100, A30). To compile for
another card set `MOLBUILDER_CUDA_CC=<x.y>` before the install — `9.0` for
H100, `8.9` for L40/Ada. Whether a run uses the GPU is the
person's choice on its run card (`use_gpu`,
[`execution/gpu.md`](?doc=execution/gpu.md)), not the env's premise; this knob
is there if it is needed.

`--gcc` is handled by the shim itself rather than forwarded, because the recipe
reads `MOLBUILDER_GCC` when it is imported — a Python-side option would arrive
too late. It takes a plain version (`14`, `14.3`, `14.3.0`); for a wildcard, set
`MOLBUILDER_GCC='14.*'` directly. On the Python entry point, export the variable
before the command.

CUDA constrains the choice independently — *this is about nvcc accepting a host
compiler, and nothing else*: **CUDA 12.0–12.7 wants gcc ≤ 13**, **CUDA 11.x wants
gcc ≤ 11**, and gcc 14 wants **CUDA ≥ 12.8**. The installer checks this pairing
and fails fast with the value to use. It is checked against the toolkit **in the
env**, which this recipe pins (`cuda-version=` — `MOLBUILDER_CUDA_VERSION`,
else the major the driver reports, else `13.*`; [`ops/env-framework.md`](?doc=ops/env-framework.md) § 3), so
with the shipped defaults on a CUDA-13 host, or one with no driver, the pairing
holds and there is nothing to do. It bites only if
you move one of the two: setting `MOLBUILDER_CUDA_VERSION=12.4` with the default
gcc 14.3 is refused, and the message names `MOLBUILDER_GCC=13` as the fix.

There is **no minimum-CUDA gate**: neither ELPA, which documents no minimum, nor
SIESTA requires one, and the toolkit version is the recipe's own pin.

**A version change only affects a fresh solve.** An env that already exists keeps
the compiler it was built with, so re-running `install` on a machine that already
has the bad toolchain changes nothing. Use `--clean`, which wipes the env
through the detected manager (`<mgr> env remove`) *and* the artifact directory,
then installs fresh:

```bash
bash scripts/install-env.sh install molbuilder-siesta-gpu --clean --yes
```

There is no `envs remove` subcommand — `install --clean` is the one door, so the
wipe and the reinstall cannot get out of step.

**It works for every recipe.** For a conda-only recipe the wipe is just *remove
the env*; only a source build also has an artifact directory to delete, and the
confirmation names whichever applies.

**One environment fix worth knowing:** on NFS-mounted homes, OpenMPI's
shared-memory files can land on the network and slow every `mpirun`. The GPU env's
activate hook sets `OMPI_MCA_orte_tmpdir_base` to a local tmp (only if you haven't
set it yourself), and the deactivate hook unsets only what it set — so a
scheduler-provided value is never trampled.

### 6.2 Sysroot — which glibc the build targets

> **⚠ This is not the compiler version.** It is the floor of C-library symbols
> the built binaries will demand from the **host** at runtime. Get it wrong and
> the toolchain compiles and links without a single complaint, then produces
> executables that will not start.

A conda env is not a container. It supplies the compiler, headers, and libraries
you build against — but the binary it produces is loaded by the *host's* dynamic
loader against the *host's* C library. Conda ships no glibc runtime and does not
point its binaries at the sysroot's loader:

```bash
readelf -p .interp $CONDA_PREFIX/bin/python
#   [     0]  /lib64/ld-linux-x86-64.so.2      ← the host's, not the env's
```

glibc is **backward compatible and not forward compatible**:

| built against | runs on |
|---|---|
| 2.17 | 2.17 and everything above — every host you will meet |
| 2.39 | 2.39 and above only |

So the rule is one-directional: **the sysroot must be at or below the glibc of
every node the result will run on.** The recipe pins `sysroot_linux-64=2.17`,
conda-forge's portability floor and what every prebuilt package already in the
env targets (`objdump -T` on the env's own python tops out at `GLIBC_2.17`).

**Why it is pinned rather than inherited.** `gcc_impl_linux-64` depends on a
bare, unversioned `sysroot_linux-64` — there is no compatibility information
anywhere in the dependency graph, so the solver takes the newest. As of 2026-09
that is 2.39, which does not run on RHEL/Rocky-class hosts. Deleting the line
does not help; solved without it, the toolchain alone still resolves 2.39. Nor
could the solver ever get this right: the correct value depends on the glibc of
machines that are not in the graph and are not necessarily the build host.
Conda's `__glibc` virtual package describes the build host only, and
`sysroot_linux-64` does not constrain against it. Nobody in the chain knows the
answer, which is why it is stated in the recipe.

**What it looks like when it is wrong.** ELPA's configure, five steps into the
build:

```
checking whether the C++ compiler works... yes
checking whether we are cross compiling... configure: error: cannot run C++ compiled programs.
```

Compiled fine. Linked fine. Would not run. `config.log` carries the real reason
(`version 'GLIBC_2.38' not found`); nothing on the console mentions glibc.

**Preflight now catches this before the build starts.** It reads the host's
libc with `os.confstr('CS_GNU_LIBC_VERSION')`, compares it against the env's
installed sysroot, and additionally compiles and runs a trivial program with the
env's own compiler — the check that catches the whole family, including noexec
build directories and architecture mismatches. Both sides are always reported:

```
Host glibc         2.28        (runtime C library; sysroot must not exceed it)
Env sysroot        2.17        (what the toolchain compiles against)
```

**To target a different floor** — only if a dependency demands it *and* you know
every node you will run on is at least that new:

```bash
MOLBUILDER_SYSROOT=2.28 bash scripts/install-env.sh install molbuilder-siesta-gpu --clean --yes
```

Like `--gcc`, this only affects a fresh solve, so pair it with `--clean`. Note
that a **login node is not evidence about a compute node** — probe the partition
you will actually run on before raising this. Preflight will refuse a build whose
sysroot exceeds the glibc of the machine doing the building, but it cannot know
about the nodes your jobs will land on.

`kernel-headers_linux-64` is deliberately **not** pinned: `sysroot_linux-64=2.17`
pins it to 3.10.0 exactly. One decision, one place.

### 6.3 Fortran module ABI — which compiler built the libraries we compile *against*

> **⚠ This is neither of the two above it.** § 6.1 says which compiler we *use*.
> § 6.2 says which glibc our *output* demands of the host. This one says which
> compiler wrote the `.mod` files our source is allowed to `use`. Get it wrong
> and a package that installs cleanly, and whose `.so` links fine, cannot be
> compiled against at all.

A Fortran library ships **two** things: the compiled code, and a `.mod` file —
a binary summary of its interface, written in the **compiler's own private
format**. C has nothing like it; a `.h` is text and every compiler reads it.

That format is **not forward compatible**:

| written by | `.mod` header | readable by |
|---|---|---|
| gcc 11–14 | `GFORTRAN module version '15'` | any gcc that writes `'15'` — **not gcc 15** |
| gcc 15 | `GFORTRAN module version '16'` | any gcc that writes `'16'` — **not gcc 14** |

The check compares that header exactly; it is not a `>=`. That is why the error
says *"a **different** version"* rather than *"a newer version"*, and why
several gcc releases share one module version — measured here,
`/usr/bin/gfortran-11` reads a module written by the env's 14.3 and vice-versa.
The fence is therefore major-granular by nature: `libgfortran5<15` admits any
gcc-14 build, which is the whole set that can read what 14.3 writes.

So the env carries a third directional rule, and it points the opposite way from
the sysroot one:

> **Every prebuilt Fortran library in the env must come from a gfortran no
> newer than the one we compile with.**

The recipe states it as `libgfortran5<15`, **derived** from the § 6.1 pin rather
than written down again — `--gcc 13` moves the fence to `<14` along with the
compiler.

**Why a ceiling on `libgfortran5` and not a pin on the package.** Conda has no
"built by gfortran ≤ N" selector, and the build string (`mpi_openmpi_<hash>_<n>`)
does not carry it either — the hash is a variant digest and the build number
counts rebuilds of every kind. What conda-forge *does* emit on every Fortran
package is a runtime floor naming the compiler that built it
(`libgfortran5 >=14.4.0`, `libgfortran5 >=15.3.0`). Capping `libgfortran5` is
therefore the one place the solver can be asked this question, and it answers it
for **every** such package at once.

**Why the whole env and not just the package that broke.** SIESTA `use`s three
conda-provided Fortran module sets. Counted over its sources:

| module set comes from | SIESTA files that `use` it |
|---|---|
| openmpi (`mpi`, `mpi_f08`) | 39 |
| netcdf-fortran (`netcdf`) | 25 |
| libxc (`xc_f03_lib_m`) | 5 |
| hdf5, pnetcdf, fftw, scalapack | **0** — link-only, immune by construction |

Pinning `netcdf-fortran` would have closed one of three and left the largest
open. (ELPA is built from source by this recipe, so it is never exposed.)

**What it looks like when it is wrong.** On 2026-09-16 conda-forge rebuilt
`netcdf-fortran` — and only that package — against gfortran 15. Two days later a
clean install resolved it, cmake's `FindNetCDF` was satisfied (it checks that
`libnetcdff.so` exists, never which compiler wrote its `.mod`), and the build ran
on for about fifty seconds before:

```
[2571/4719] Building Fortran object Src/easy-ncdf/.../netcdf_ncdf.F90.o
FAILED: ...
Src/easy-ncdf/netcdf_ncdf.F90:78:7:
   78 |   use netcdf
      |       1
Fatal Error: Cannot read module file '<env>/include/netcdf.mod' opened at (1),
because it was created by a different version of GNU Fortran
```

Of the 53 `.mod` files in the env's `include/`, 42 were module version 15 and 11
were 16 — and those 11 are exactly the files `netcdf-fortran`'s conda package
owns. One package out of step with every other.

**How to check an env in two seconds** — the reproducible diagnostic, and the one
worth running before blaming the build:

```bash
E=$CONDA_PREFIX                       # or a full path to the env
# what this env's compiler WRITES.  `module`, not `program` -- a program
# emits no .mod at all, so it tells you nothing.
cd "$(mktemp -d)" && printf 'module m\nend module\n' > m.f90 \
  && "$E/bin/x86_64-conda-linux-gnu-gfortran" -c m.f90 && zcat m.mod | head -1
# what every prebuilt library in the env CARRIES
for f in $E/include/*.mod; do zcat "$f" 2>/dev/null | head -c 40; echo; done \
  | grep -o "version '[0-9]*'" | sort | uniq -c
```

Both must report the same version. On the broken env this printed:

```
GFORTRAN module version '15' created from m.f90    <- what the compiler writes
     42 version '15'
     11 version '16'                                <- the odd group
```

Then find who owns the odd group: `grep -l` one of those `.mod` names in
`$CONDA_PREFIX/conda-meta/*.json`.

To see *which compiler* a candidate package was built with before installing it:

```bash
conda search -c conda-forge --info 'netcdf-fortran=*=mpi_openmpi_*' | grep -E 'netcdf-fortran|libgfortran5'
#   netcdf-fortran 4.6.4 mpi_openmpi_h8f6c4f5_0   - libgfortran5 >=14.4.0   ← gfortran 14, usable
#   netcdf-fortran 4.6.4 mpi_openmpi_hd6f6b24_1   - libgfortran5 >=15.3.0   ← gfortran 15, not usable here
```

**What the fence still covers, now that netcdf-fortran is built from source.**
Two conda packages remain on the wrong side of this risk, and they are the two
SIESTA `use`s most:

| still a conda package | SIESTA files that `use` it |
|---|---|
| openmpi (`mpi`, `mpi_f08`) | 39 — and ELPA links its Fortran interface too (`libmpi_usempif08.so.40`) |
| libxc (`xc_f03_lib_m`) | 5 |

**This fence has a lifetime, and that is the point.** conda-forge is migrating to
gcc 15 (seen 2026-09-16, when it rebuilt `netcdf-fortran` against gfortran 15 —
*What it looks like when it is wrong*, above). When openmpi and libxc follow `netcdf-fortran`, no `libgfortran5<15`
solve exists any more and a **fresh create stops solving** — in seconds, naming
the spec, instead of failing ten minutes into a compile with a message about a
module file.

> **That warning reaches you only on `--clean`.** `install` closes *absence*, and
> `libgfortran5` is never absent — it arrives as a dependency of the compiler. So
> on an existing env whose declared packages are all *present*, the conda step is
> skipped and the ceiling is never applied; `doctor` does not catch it either,
> because its version check runs only for `=` specs and skips `<`. (If some other
> declared package happens to be missing, the step does run and carries the full
> spec list, ceiling included — so this is unreliable rather than never.) Neither
> gap is closed, so `--clean` is the only path that applies this rule
> dependably. That is the signal to re-measure `kpoint_t.F90` against gfortran 15 and
move § 6.1's pin, which is the real fix and needs a measurement nobody has yet.
**Raising this ceiling without moving the compiler underneath it just restores
the failure above** — it is not a knob for getting past a failed solve.

### 6.4 netcdf-fortran — built here, and where each consumer finds it

`netcdf-fortran` is built here for a different reason from ELPA's, and the two
are worth keeping apart: conda-forge's ELPA carries no CUDA, so there is nothing
to install. conda-forge *does* ship netcdf-fortran, and **§ 6.3's ceiling holds
it perfectly well** — measured, `libgfortran5<15` resolves the gfortran-14 build
`4.6.4 mpi_openmpi_h8f6c4f5_0`. Building it removes the dependency on
conda-forge's rebuild schedule for this one package; it is not a rescue from an
unsolvable env.

The split runs along the language boundary:

| | where it comes from | why |
|---|---|---|
| `libnetcdf` — the **C** layer | conda package, `libnetcdf=*=mpi_openmpi_*` | headers are text; no compiler can object to them |
| `netcdf-fortran` — the **Fortran** layer | **built here**, `_NETCDF_FORTRAN` | `.mod` files are compiler-format (§ 6.3) |

**Where it lands.** Nowhere outside the env, and nowhere outside the artifact
directory the source build already owns:

```
$CONDA_PREFIX/opt/siesta-gpu-stack/
├── src/netcdf_fortran/        unpacked tarball
├── build/netcdf_fortran/      cmake build tree
├── elpa/                      ← existing component, unchanged
├── netcdf_fortran/            ← the install
│   ├── include/netcdf.mod         (+10 more .mod, netcdf.inc)
│   ├── lib/libnetcdff.so.7.1.0
│   └── bin/nf-config
└── siesta/bin/{siesta,transiesta,tbtrans}
```

23 files. Measured 2026-09-19 by running this component's own cmake invocation
by hand against the live env: **zero files under `$CONDA_PREFIX` changed**, and
the install wrote only under its own prefix. *Provenance, so you can weigh it:*
that was a hand-run of the same commands into a scratch prefix — the first
`install --clean` after 2026-09-19 is what proves it through the installer.

**How each consumer sees it — four consumers, three different moments:**

| consumer | when | mechanism |
|---|---|---|
| **SIESTA's cmake** | build | `{dep_netcdf_fortran}` is **first** on `CMAKE_PREFIX_PATH`, ahead of `{env_prefix}` |
| **the siesta / transiesta / tbtrans binaries** | run | SIESTA's **own** install rpath — see the note below; the recipe's `CMAKE_INSTALL_RPATH` does not reach this binary |
| **an interactive shell** | run | the activate hook puts `.../netcdf_fortran/lib` on `LD_LIBRARY_PATH`; the deactivate hook drops it |
| **ELPA** | never | **it does not see this, and must not.** ELPA is a dense eigensolver with no NetCDF dependency at all — its `NEEDED` list is BLAS, ScaLAPACK, CUDA and MPI plus the usual libgfortran/libgomp/libc runtime, and no netcdf of any kind |

> **How the SIESTA binary finds its libraries, measured 2026-09-19** — simple
> enough to repeat: build a probe under `conda run` in this env, replicating
> SIESTA's `CMakeLists.txt` 85–102 block, and read its tags.
>
> 1. **SIESTA discards the recipe's rpath.** Under `option(SIESTA_SET_RPATH ON)`
>    it does a plain, non-`CACHE` `set(CMAKE_INSTALL_RPATH …)`, and a normal
>    variable shadows a `-D` cache variable for the whole directory scope. The
>    probe came out `RUNPATH <env>/lib:$ORIGIN/../lib:<install>/lib` — the
>    recipe's value nowhere in it.
> 2. **The env leads regardless.** conda's activation puts
>    `-Wl,-rpath,$CONDA_PREFIX/lib` in `LDFLAGS`
>    (conda's `activate-gcc_linux-64.sh`), and cmake emits link flags ahead of the
>    install rpath. Ordering the components first is not ours to decide there.
> 3. **It is `DT_RUNPATH`, not `DT_RPATH`.** SIESTA appends
>    `-Wl,--enable-new-dtags` after conda's `--disable-new-dtags`, and the last
>    flag wins. `RUNPATH` is searched **after** `LD_LIBRARY_PATH`.
>
> **So the activate hook is the mechanism that decides, not a convenience copy.**
> Its ordering is real and is what the block below verifies. Nothing breaks on a
> clean install — with no conda `netcdf-fortran` there is only one
> `libnetcdff.so.7` to find — but on an env that still carries the package, a
> scheduler-launched `siesta` that sources no hook would resolve it from
> `<env>/lib`. That is one more reason the in-place upgrade path says `--clean`.

The hook's ordering, verified by execution rather than by reading, with a fake
prefix:

```
LD_LIBRARY_PATH after activate:
    /fake/env/opt/siesta-gpu-stack/netcdf_fortran/lib
    /fake/env/opt/siesta-gpu-stack/elpa/lib
    /fake/env/lib
    /pre/existing            <- anything the caller had is kept, and kept last
```

Sourcing it twice adds no duplicates; the deactivate hook restores
`/pre/existing` exactly. The hooks name the stack's folders by the build's own
placeholders — `{prefix}` and `{dep_<component>}`, as a component's fields do —
filled at install under the literal `$CONDA_PREFIX`, so a cloned or moved env
keeps its paths; a placeholder the build lacks (a component renamed since) is
refused at install, naming the ones it has.
**The conda package is not declared, so exactly one `libnetcdff` and one set of
`.mod` files exist in the env.** Be precise about why, because the obvious reason
turns out not to hold:

- *Not* a build-time collision for this component. Measured 2026-09-19 by running
  the recipe's own cmake argv against the live env while the conda package was
  still installed with its version-16 `netcdf4_f03.mod` in `$CONDA_PREFIX/include`:
  **the build succeeded** — gfortran searches the `-J` output directory for
  modules *before* any `-I`, and cmake passes `-Jfortran`, so the modules this
  build just wrote win over the env's. It is that `-J`/`-I` precedence that
  saves it, not an include-directory ordering.
  (An autotools build of the same source *does* die there; this recipe builds it
  with cmake.)
- **The measured reason is the original failure, and it is enough.** SIESTA's
  *own* compile read `$CONDA_PREFIX/include/netcdf.mod` and died — verbatim in
  `logs/siesta.build.log`. SIESTA's compile has no `-J` pointing at a fresh
  netcdf module, so nothing rescues it the way the bullet above rescues this
  component's build.
- **Not a load-time conflict either**: both are `libnetcdff.so.7.1.0`, same
  soname, the same 578 dynamic symbols, so loading the wrong copy is
  **undetectable** rather than harmful — a reason to keep one copy, not a
  demonstrated failure.

One copy removes the question. Nothing in the fast test suite asserts this; the
build's own verify step is what checks the outcome.

**No workaround, and specifically not conda-forge's.** netcdf-fortran's
`CMakeLists.txt` opens its netCDF-C search with

```cmake
IF(NOT netCDF_LIBRARIES AND NOT netCDF_INCLUDE_DIR)
  FIND_PACKAGE(netCDF QUIET)
ELSE()
  SET(netCDF_FOUND TRUE)          # caller supplied them — do not search
```

That guard exists so a packager can hand it the answer. The recipe passes
`-DnetCDF_LIBRARIES` and `-DnetCDF_INCLUDE_DIR`, so `FIND_PACKAGE(netCDF)` never
runs and libnetcdf's own cmake package config is never read — which is the file
conda-forge's recipe deletes out of `$PREFIX/lib/cmake/netCDF/` before building,
calling the result *"general chaos"* (conda-forge, `netcdf-fortran-feedstock`,
[`recipe/build.sh`](https://github.com/conda-forge/netcdf-fortran-feedstock/blob/main/recipe/build.sh):
the comment "…and general chaos in the builds here…" above
`rm -rf ${PREFIX}/lib/cmake/netCDF/*`; seen 2026-12-25). Using the door the source provides means
this build removes nothing from the env.

**The source.** Unidata's release server, version-pinned and SHA256-checked, the
same contract as ELPA's MPCDF tarball:

```
https://downloads.unidata.ucar.edu/netcdf-fortran/4.6.4/netcdf-fortran-4.6.4.tar.gz
sha256  98159c1e0f63b3b59bb5eda12f2d80126f5b1aad93032d1490989a5752e0df99
```

Not GitHub's `/archive/v4.6.4.tar.gz`: that is a VCS-generated archive whose
bytes carry no stability promise, so it cannot hold a pinned checksum. The v4.6.4
GitHub release uploads no assets at all, which makes this server the only
official artifact. Override with `MOLBUILDER_NETCDF_FORTRAN_BASE` for an
institutional mirror, `MOLBUILDER_NETCDF_FORTRAN_TAG` / `_SHA256` to move the
version.

**Cost:** ~54 s measured end to end on 8 cores (2 s download, 9 s configure,
42 s build, 1 s install), 23 files. The installer prints one figure for the
whole spec, not per component, so this is the sum of its five rows. Because it is cheap it sits *after* ELPA
in the component list — `--rebuild=<c>` redoes everything positionally after `c`,
so `--rebuild=elpa` drags half a minute of NetCDF rather than the reverse
dragging a quarter of an hour of ELPA.

**An env that carries the conda `netcdf-fortran` takes `--clean`, and that is
not a nicety.** `install` **never removes a package** — it closes absence only
([`ops/env-framework.md`](?doc=ops/env-framework.md) § 4.4) — so a plain re-install leaves it in
`$CONDA_PREFIX/include` beside the source build, which is the collision this
section opened with.

```bash
bash scripts/install-env.sh install molbuilder-siesta-gpu --clean --yes
```

The plan prints its own time estimate before it starts; the installer sums the
per-phase rows, so trust that banner over any figure written here.

To keep ELPA and rebuild only what changed, drop the package by hand first —
the step `install` will not do for you:

```bash
conda remove -n molbuilder-siesta-gpu netcdf-fortran
bash scripts/install-env.sh install molbuilder-siesta-gpu \
     --rebuild=netcdf_fortran --yes
```

## 7. Appendix — installing X3DNA (3DNA), the helix builder

X3DNA is the only true-helix nucleic-acid backend
([`engines/builders.md`](?doc=engines/builders.md)). It is **licence-gated**
(non-commercial, registration at x3dna.org), so molbuilder never downloads it —
you unpack it, and molbuilder finds it.

**How molbuilder finds it — three steps, in order** (`builders/backends/_threedna.py`):

1. an `x3dna*/` directory at the **repo root** (a version-agnostic glob),
2. the **`$X3DNA`** environment variable, if it points at a complete install,
3. **`fiber` on `PATH`**, deriving the root from its parent directory.

Pick whichever install shape matches how you work — you never need more than one.

**Option A — in-tree** (simplest for a dev checkout). Unpack at the repo root and
step 1 finds it: no shell config, no environment variable.

```bash
cd /path/to/molbuilder            # the repo root, alongside pyproject.toml
tar -xzf x3dna-v2.4-<platform>.tar.gz
ls x3dna-v2.4/bin/fiber           # smoke check
"${CONDA_PREFIX:?}/bin/python" -c "from molbuilder.builders.backends import available_backends; print(available_backends())"
# expect: {'threedna': True, ...}
```

`x3dna*/` and `x3dna-*.tar.gz` are **gitignored** — hygiene, and it makes it
structurally hard to commit a licence-restricted archive into a public repo.

**Option B — system install with `$X3DNA`** (what 3DNA's own docs describe):

```bash
tar -xzf x3dna-v2.4-<platform>.tar.gz -C ~/opt
export X3DNA=$HOME/opt/x3dna-v2.4
export PATH=$X3DNA/bin:$PATH
fiber -seq=ATCG /tmp/probe.pdb && head /tmp/probe.pdb
```

3DNA's helper scripts *require* `$X3DNA`; molbuilder injects it into the
subprocess environment itself when it shells out, so you only need it exported in
your own shell to run 3DNA tools directly.

### Windows — use WSL2

3DNA ships **no native-Windows build**; the Linux tarball runs only under WSL or
Cygwin. WSL2 (Ubuntu) is the recommended path. From a WSL shell — Windows drives
appear under `/mnt/<letter>/`:

```bash
mkdir -p ~/opt
tar -xzf /mnt/c/path/to/molbuilder/x3dna-v2.4-linux-64bit.tar.gz -C ~/opt
echo 'export X3DNA=$HOME/opt/x3dna-v2.4' >> ~/.bashrc
echo 'export PATH=$X3DNA/bin:$PATH'      >> ~/.bashrc
source ~/.bashrc
fiber -seq=ATCGATCG /tmp/probe.pdb && head -5 /tmp/probe.pdb
```

Then **run molbuilder from inside WSL** — only the WSL Python sees `fiber` and
`$X3DNA`. Windows Python is fine for everything that doesn't need 3DNA
(`smiles`, `peptide`, `name`, …); asking it for `--backend threedna` just fails
the availability check with a clear `BackendUnavailable`. Files cross freely
either way (Windows reaches WSL files at `\\wsl$\Ubuntu\home\<user>\…`), so a
`.fdf` generated in WSL is editable from Windows tools.

*Cygwin / MSYS2 also work* — same tarball, the same two exports in the Cygwin
`~/.bashrc`, path translation handled for you. Less common than WSL2 now.

## 8. Notes for locked-down clusters

**conda, mamba and micromamba all work, at both layers** — the Python layer
(`molbuilder envs …`) and the `scripts/install-env.sh` shim that creates the host
env before any Python exists. The shim probes `mamba` → `micromamba` → `conda` at
every tier: `PATH`, a `$CONDA_PREFIX` walk, and the common install roots on disk;
its own header documents the three and its error text names all three.

## 9. Test map

- `test_envs_recipes.py` — the packages every recipe declares (python and git),
  every default env name having a recipe, and psutil in the host env.
- `test_the_machine_is_probed_on_first_use.py` — the project's default CUDA version
  when no driver answers, read off `envs install --dry-run` (what a real driver
  and the variable over it give is `tests/field/test_the_cuda_version.py`); and that
  a command needing neither the machine snapshot nor a recipe runs neither probe
  ([`ops/env-framework.md`](?doc=ops/env-framework.md) § 3).
- `test_envs_siesta_gpu_recipe.py` — the GPU recipe's lines whose loss the build
  does not show, or shows only after a long wait: the toolchain pins and the gcc
  row of the SIESTA tag (§ 6.1), the one OpenMP runtime, the OpenMPI variants,
  ELPA's GPU flags, SIESTA's features and its MPI compilers, the submodule clone,
  the sysroot and readline lines, the argv templates in all five phases, and the
  activate and deactivate hooks sourced in a shell (the NFS shared-memory fix
  among them). **The rpath is asserted nowhere, on purpose**: SIESTA's own cmake
  discards the recipe's install rpath (§ 6.4), so a test of that flag would pass
  over something inert. A test that restates a build option blocks
  a legitimate change to it while proving nothing about whether the build works,
  so what checks the rest is the build itself (§ 6.4): its `verify` phase compiles
  `use netcdf` with the env's own compiler, and `siesta --version` closes the run.
  The Fortran module-ABI fence of § 6.3 has no test.
- `test_envs_clean.py` — `molbuilder envs clean` (build dirs go, load-bearing dirs stay).
- `test_envs_abi.py` — the build-time/run-time ABI contract (§ 6.2): version
  ordering, the host/env scope split, the rule table, and the compile-and-run
  check. Asserts on finding *codes*, never on message prose.
- `test_envs_install.py` — plan GENERATION and the execution shape: which steps
  a recipe produces, in what order, with what argv. No real conda.
- `test_envs_install_plan_executes.py` — every step of every registered plan,
  generated **and** executed against a fake conda. It exists because two bugs
  shipped in one day where each piece was tested and the whole was not.
- `test_envs_builds.py` — the source-build executor around the build itself:
  spec validation, sentinel resume, template substitution, preflight,
  `--rebuild`, the `activate.d` hook. Never runs a real
  35-45 min CUDA build.
- `test_envs_doctor.py` — the verify accept rule, `repair` running the step the
  installer would, and the audit telling which tree of a package is installed.
- `test_envs_doctor_hints.py` — the rule that **every problem the doctor reports
  ends with the exact command that fixes it**, in the one spelling that works
  from a bare shell.
- `test_envs_validate.py` — the verdict `envs validate` reaches (the part a
  person acts on). The probes themselves need a built GPU env and ~30 minutes,
  so they are not exercised here.
- `test_envs.py` — which env runs a tool: the routed env, an explicit env over
  it, never the host's PATH (M6), a refusal naming what was tried, and
  `run_in_env`'s refusal when no manager was found.
- `test_the_shipped_examples.py` — `molbuilder examples` (§ 2.1): every
  notebook molbuilder ships written into the projects tree's
  `notebooks/examples/` as shipped and said — one there replaced, one already
  the shipped one kept — a file molbuilder does not ship left alone, nothing
  else written into the tree, a tree it cannot write refused in words; and,
  in a git checkout, every file the package carries for its examples one no
  ignore rule leaves out of a commit; `test_seeding_a_fresh_machine.py`,
  `init-config` writing them; `test_envs_install.py`, the shim's `examples`
  reaching `molbuilder examples`.
