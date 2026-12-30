# molbuilder

molbuilder is a research tool for preparing and inspecting molecular
calculations. It helps you turn a molecular idea into a saved 3-D structure,
generate input files for scientific software, run calculations on a workstation
or cluster, and inspect the results in one workspace.

![Molbuilder workspace showing the project sidebar, the tab strip, and a molecular junction in the 3-D viewer](docs/img/hero-molbuilder.png)

It is built for students and researchers who want help with the careful,
repetitive parts of computational chemistry without hiding the scientific
choices. You choose the structure, method, and convergence settings; molbuilder
makes those choices visible, checks common problems, and writes files you can
read, keep, and run again.

> **Status:** active research software. Structure building, SIESTA and PySCF
> setup generation, Raman spectra, live trajectory viewing, checkpoints, and
> CLI batch workflows are shipped. See *What is available now* below for the
> current list.

## Why use molbuilder?

| Strength | What it means in practice |
|---|---|
| **Start from many kinds of input** | Build from SMILES, a chemical name, peptide/DNA/RNA sequence, or an XYZ/PDB file. Edit the result and assemble metal-molecule junctions in the 3-D workspace. |
| **Keep setup information together** | A saved structure carries geometry plus metadata such as regions, frozen atoms, and periodic-cell settings. That information follows the structure to the next calculation. |
| **Generate readable calculation setups** | SIESTA and PySCF forms create ordinary `.fdf` files and Python scripts, not hidden formats. Validation reports likely problems before a long run starts. |
| **Bootstrap once; keep each backend contained** | One bootstrap command creates and checks the host workspace plus separately pinned SIESTA, PySCF, and molecular-tools environments. Users do not create or activate backend environments themselves: the UI and generated run wrappers select the required one, keeping incompatible scientific packages apart. |
| **Use the same project locally and on HPC** | A generated run directory carries its inputs and wrapper. Run it directly on a workstation or prepare it for a configured cluster; checkpoints, SLURM support, and CLI JobSets keep the on-disk workflow consistent. A job's wall time reaches its engine, which stops itself before the scheduler's kill with its restart files saved whole; a restart file written as a job ended is named with a warning at the launch that takes it ([running a job](docs/execution/running-a-job.md) § 3.6). |
| **Inspect results in the same workspace** | Results can show a relaxation trajectory while it runs, or a Raman spectrum with interactive vibrational-mode animation. |

## Set up once, run everywhere

From a repository checkout, the normal local workflow needs one command after
installing conda or mamba:

```bash
bash scripts/install-env.sh bootstrap --yes
```

The bootstrap creates the interactive host environment and the separately pinned
SIESTA, PySCF, and molecular-tools environments, then verifies them with a
health check. It is also how you catch up after pulling: re-running it
installs whatever the recipes have gained since your environments were built,
and touches nothing that is already current. `--clean` rebuilds every
environment from scratch when you want the exact solve a new machine gets.

You do not install, configure, or activate those backends one at
a time, and you activate nothing: the `molbuilder` command runs on the host
environment, and molbuilder selects the right backend when it creates or runs
a calculation.

| Environment | Purpose | Created by default |
|---|---|---|
| `molbuilder` | Web workspace, CLI, structure tools, and shared utilities | Yes |
| `molbuilder-siesta` | CPU SIESTA and MPI calculations | Yes |
| `molbuilder-pySCF` | PySCF, geomeTRIC, and spectrum calculations | Yes |
| `molbuilder-MDtools` | AmberTools-based molecular utilities | Yes |
| `molbuilder-siesta-gpu` | GPU SIESTA, TranSIESTA, and TBtrans | Optional source build: add `--include-source-builds` |
| `molbuilder-jupyternb` | JupyterLab for the notebook tab, with its own kernel and analysis stack | Optional: `install-env.sh install molbuilder-jupyternb --yes` |

```mermaid
flowchart LR
    A["conda or mamba"] --> B["bootstrap once"]
    B --> H["host workspace<br/>web app and CLI"]
    B --> S["isolated SIESTA environment"]
    B --> P["isolated PySCF environment"]
    B --> M["isolated molecular-tools environment"]
    H --> R["generated run wrapper"]
    S --> R
    P --> R
    M --> R
    R --> L["run locally"]
    R --> C["prepared HPC target"]
```

The generated run wrapper records the backend choice and owns its activation.
That makes the local and HPC workflows use the same project files and commands;
only the HPC target's scheduler and activation details need site-specific setup.

A structure built by molbuilder is a **starting point**, not proof of an
accurate physical model. Relax geometries, check convergence, and evaluate the
scientific assumptions appropriate to your study.

## The basic workflow

```mermaid
flowchart LR
    A["Start with an idea<br/>SMILES, name, sequence, or file"] --> B["Build and inspect<br/>a 3-D structure"]
    B --> C["Save the structure<br/>and its metadata"]
    C --> D["Generate a calculation<br/>SIESTA, PySCF, spectra, or transport"]
    D --> E["Run locally or on HPC"]
    E --> F["Open Results<br/>trajectory or spectrum"]
```

The saved-file step is deliberate. Molbuilder is the interactive workspace;
the other calculation tabs read a structure from disk. This makes a setup
reproducible: the same saved structure produces the same starting input later,
rather than depending on hidden browser state.

### Example: Raman spectrum of a small molecule

1. On the **Molbuilder** tab, build aspirin by name or open an XYZ file.
2. Inspect the structure and save it to a project folder.
3. On **Structure optimization**, choose PySCF and **Send to Task setup**.
4. On **Task setup**, save the description and press **Prep**; launch it on
   the **Jobs** tab — **Run here** or **Submit**, the plan shown, then
   **Send** — or from a terminal:
   `molbuilder jobset launch task --bundle <project>/<topic>/<calculation>`.
5. On **Spectrum calculation**, load the optimized structure, describe the
   vibration, Send it to Task setup, and prep and launch it the same way.
6. Open the resulting `.spectra.json` in **Results** to inspect peaks, modes,
   and the 3-D vibration animation.

For a molecular-electronics workflow, molbuilder can also label bridge and
electrode regions, derive a TranSIESTA setup, and prepare electrode input
files. The **Transport** tab takes a bias list, not a single point: more than
one value is a bias sweep, in which the device and transmission stages each
run once, with a point per bias.
A finished conductance run is inspected in **Results**, which draws the
transmission curve and carries the run's provenance chain.

## Quick start

The setup section above describes the environments that bootstrap creates.
The optional GPU SIESTA environment is a source build; add
`--include-source-builds` when that backend is required.

```bash
git clone https://github.com/Qing-LAB/molbuilder.git
cd molbuilder

# Create the host environment and supported backend environments.
bash scripts/install-env.sh bootstrap --yes

# Start the local web application.
molbuilder serve start
```

Open <http://127.0.0.1:8000>. The app opens on the **Molbuilder** workspace.
The command is `molbuilder ...` in any folder: `bootstrap` puts it in
`~/.local/bin` — which has to be on your `PATH`; `bootstrap` says so where it
is not — and it runs molbuilder on the host environment's own Python, pointed
at this checkout, nothing activated ([installation guide](docs/ops/installation.md)
§ 4, `docs/ops/deployment.md` § 0). The web application and
generated run scripts select and activate the correct SIESTA or PySCF backend
environment for you. The job files preserve that backend choice when you run
locally or transfer a prepared run directory to a cluster. The [installation guide](docs/ops/installation.md) covers SIESTA,
PySCF, optional GPU SIESTA, and optional structure-building tools.

## The ten tabs

| Tab | Use it for |
|---|---|
| **Molbuilder** | Build, load, inspect, edit, and save a molecular structure. |
| **Structure optimization** | Collect a SIESTA or PySCF relaxation's parameters and Send them to Task setup. |
| **Spectrum calculation** | Describe a vibrational spectrum and Send it to Task setup; view a `.spectra.json`. |
| **Transport calculation** | Cite a finished junction run, set the bias, and write the transport calculation's description. |
| **Task setup** | Edit a calculation's stages and machine settings, save, and prep. |
| **Jobs** | The jobs on the machine the server runs on — stop, read the log of, or cancel one — and the picked calculation launched here or to its queue. |
| **Results** | Open a structure, a trajectory, a spectrum or a transport report. |
| **This machine** | This machine's notification channels and run-report listener. |
| **Documents** | Read the in-app project documentation. |
| **JupyterLab** | An optional notebook, in its own environment. |

The tab line groups them ([tabs chapter](docs/web/tabs.md) § 1 says how). It
shows the page's group and that group's tabs, for example *Science ▶
Molbuilder · … · Transport calculation*, with JupyterLab at its right end; the
group's head opens a menu of the groups, each opening its tabs beside it.

On the JupyterLab tab, *Split view* on the tab line splits the window: a
molbuilder tab on the left, Lab on the right, the boundary between them
dragged; a tab chosen on the line then opens on the left, *Full view* gives
Lab the whole width again, and Lab never reloads
([JupyterLab chapter](docs/web/jupyter.md) § 4.4). Lab's editors describe a
call as you type it. molbuilder's example notebooks, in the projects tree's
`notebooks/examples/`, come in two forms: `<name>.ipynb` for Jupyter,
`<name>.marimo.py` for marimo
([JupyterLab chapter](docs/web/jupyter.md) § 7).

A useful rule of thumb: save a structure in Molbuilder before moving to another
tab. The project sidebar then provides the same file to Structure optimization,
Spectrum, Transport, and Results.

## What is available now

| Capability | Status |
|---|---|
| Build, edit, save, and reopen structures | Shipped |
| Generate SIESTA and PySCF inputs | Shipped |
| Watch optimization trajectories and inspect run output | Shipped |
| Generate and view Raman spectra | Shipped |
| Checkpoint and restore a run directory | Shipped |
| CLI JobSets for staged runs, sweeps, benchmarking, and SLURM submission | Shipped |
| Prepare a calculation's groups from the web UI (Task setup) | Shipped |
| Launch a calculation and manage this machine's jobs from the web UI (Jobs) | Shipped |
| TranSIESTA transport: bias sweeps, the transmission curve and I-V in Results | Shipped |

The [plan](docs/plans/plan.md) is the single source of truth for planned work.

## Run locally or deploy for a lab

```mermaid
flowchart TD
    L["Local workstation<br/>default loopback server"] --> S["molbuilder server"]
    N["Lab network<br/>TLS required for remote bind"] --> S
    P["Shared deployment<br/>reverse proxy + TLS + optional SSO"] --> S
```

- **Local workstation:** `molbuilder serve start` binds to loopback
  by default. This is the simplest and safest starting point.
- **Lab network:** a non-loopback bind requires TLS. TLS encrypts traffic, but
  it does not add user authentication by itself.
- **Shared or internet-facing service:** put molbuilder behind a reverse proxy,
  use TLS, and enable optional single sign-on or equivalent proxy authentication
  before exposing project files beyond a trusted network.

See the [deployment guide](docs/ops/deployment.md) for the required security and
configuration details.

## Learn more

- **New to the project:** [installation](docs/ops/installation.md),
  [tabs and workflows](docs/web/tabs.md), and [engine overview](docs/engines/overview.md)
- **Running calculations:** [single-job execution](docs/execution/running-a-job.md),
  [JobSets and HPC](docs/execution/job-system.md), and
  [job-file contracts](docs/execution/job-contracts.md)
- **Molecular electronics:** [transport workflow](docs/engines/transport.md)
  and [structure annotations](docs/model/structure-annotations.md)
- **Scientific checks:** [science overview](docs/science/overview.md) and
  [validation](docs/science/validation.md)
- **Developing molbuilder:** [design](docs/design.md),
  [architecture](docs/architecture.md), and the in-app [documentation index](docs/README.md).
  The test suite needs tooling the normal install leaves out — node, the JS
  test packages, playwright and a headless browser — which one command adds to
  the host environment:
  ```bash
  bash scripts/install-env.sh install molbuilder --with-dev-tools --yes
  ```
  Everything lands inside that environment, including the browser, and no step
  needs root. See [testing](docs/process/testing.md).
- **Current work:** [the plan](docs/plans/plan.md).

## License

BSD 3-Clause. See [LICENSE](LICENSE).
