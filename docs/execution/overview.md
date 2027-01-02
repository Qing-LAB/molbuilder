# Execution — from a described calculation to its results

**Role:** overview
**Domain:** execution
**Owns:** the routes into the execution chapters — which chapter answers which
question — and nothing else. Every rule is stated in the chapter that owns it.
**Read with:** [`README.md`](?doc=README.md) — the index of the whole tree.

## The short version

- **Everything is a job set.** One calculation, a ladder of stages and a
  benchmark go through the same verbs — `molbuilder describe`, then
  `molbuilder jobset prep`, `launch` and `status` — and there is no separate
  single-job path ([`execution/job-system.md`](?doc=execution/job-system.md) § 1).
- **The browser describes, prepares and observes; the terminal or the Jobs
  tab launches.** Task setup's Prep buttons call the same prep the terminal
  does ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.0); the Jobs
  tab's Send, the same launch, one job a click, the plan shown first
  ([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0).
- **Each chapter owns its facts once.** § 1 follows a calculation through its
  steps and names the chapter that owns each step; § 2 finds a chapter by
  question; § 3 lists every chapter with its role.
- **Three kinds of chapter, and this page.** A *contract* states the rules —
  when it and anything else disagree, the contract wins and the other is a
  bug. A *guide* shows how to do something with what exists, pointing at the
  contracts. A *reference* records facts about one machine or one moment. This
  page is an *overview*: it routes and states nothing. What is still to be
  built lives only in [`plans/plan.md`](?doc=plans/plan.md).

---

## 1. A calculation's steps, and the chapter that owns each

```mermaid
flowchart LR
    D["<b>describe</b><br/>template · task.json ·<br/>job-request.json<br/><i>execution/job-request.md</i>"]
    P["<b>prep</b><br/>decks · run scripts ·<br/>headers · job-set.json<br/><i>execution/job-system.md § 5.0</i><br/><i>execution/script-preparation.md § 3.0</i>"]
    L["<b>launch</b><br/>opens the run, copies in<br/>what it takes, sends<br/><i>execution/job-system.md § 6.0</i>"]
    R["<b>run</b><br/>the run script on the compute node<br/><i>execution/running-a-job.md</i>"]
    S["<b>status · results</b><br/>a run's state, the reports<br/><i>execution/running-a-job.md § 4.2</i><br/><i>execution/run-reports.md</i>"]
    N["<b>the next stage</b><br/>launch again, warm or cold<br/><i>execution/job-system.md § 5.4</i>"]
    D --> P --> L --> R --> S --> N
    N -.-> L
```

| step | what happens | the owner |
|---|---|---|
| describe | the portable description (the template and `task.json`) and its job request (`job-request.json`) — no machine named | [`execution/job-request.md`](?doc=execution/job-request.md), [`engines/stages.md`](?doc=engines/stages.md) |
| prep | checks, then writes every deck, run script and header for the named machine's record; saves the folder's state first | [`execution/job-system.md`](?doc=execution/job-system.md) § 5.0; inside it, [`execution/script-preparation.md`](?doc=execution/script-preparation.md) § 3.0 |
| place | the queue the job names, its fit printed, the header written | [`execution/scheduler.md`](?doc=execution/scheduler.md) R6, § 6a |
| launch | opens the run folder, copies in what the stage takes, sends after one question | [`execution/job-system.md`](?doc=execution/job-system.md) § 6.0; [`execution/submission.md`](?doc=execution/submission.md) S4 |
| run | the run script: environment, counts, the time limit, how the run ends | [`execution/running-a-job.md`](?doc=execution/running-a-job.md) |
| a run of many points | one run walking its points (a bias sweep, a vibration's calls) | [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) |
| watch | the monitor beside the run; its events and reports | [`execution/run-reports.md`](?doc=execution/run-reports.md) |
| status | each stage's and group's state, and the next step | [`execution/job-system.md`](?doc=execution/job-system.md) *The states*, *The next step*; a run's state [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2 |
| continue | what the next stage takes, launching again, `--from`, `--cold` | [`execution/job-system.md`](?doc=execution/job-system.md) § 5.4 |
| keep and go back | saved states, when molbuilder saves, restoring | [`execution/checkpointing.md`](?doc=execution/checkpointing.md) |

The same calculation, walked from start to end with real commands and output, is
[`execution/worked-example.md`](?doc=execution/worked-example.md).

---

## 2. Find the chapter by question

### For the person running calculations

| You want to… | Open |
|---|---|
| see the whole road once, with real commands | [`execution/worked-example.md`](?doc=execution/worked-example.md) |
| know what each verb does, what it refuses and the way on | [`execution/job-system.md`](?doc=execution/job-system.md) — the verb table § 5.3, the refusals |
| say how and where a calculation runs — its run cards, groups, queue, reports | [`execution/job-request.md`](?doc=execution/job-request.md) |
| run stages that build on each other in one job | [`execution/job-system.md`](?doc=execution/job-system.md) § 6.0, *A sequence of groups*; groups [`execution/job-request.md`](?doc=execution/job-request.md) § 3.3 |
| know why a run is *queued*, *running*, *finished* or *failed* | [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2 |
| see, read the files of, stop or forget the jobs launched from this machine | [`execution/job-system.md`](?doc=execution/job-system.md) § 6.0a, `molbuilder jobs`; on a page, the Jobs tab, [`web/tabs.md`](?doc=web/tabs.md) § 4a |
| launch a prepared group, or a failed stage again, from a page | [`web/tabs.md`](?doc=web/tabs.md) § 4a, the Jobs tab; the rules, [`execution/job-system.md`](?doc=execution/job-system.md) § 6.0 |
| understand a bias sweep's or a vibration's points: *done*, *not run*, *still to run* | [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 4 |
| be told when a run ends or fails | [`execution/run-reports.md`](?doc=execution/run-reports.md) |
| save the folder, see its history, go back | [`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 5, § 7; when molbuilder saves by itself, § 9 |
| prepare here for a cluster | [`execution/preparing-for-another-machine.md`](?doc=execution/preparing-for-another-machine.md) |
| measure which resources run fastest | [`execution/generator.md`](?doc=execution/generator.md) § 4.3a; the verbs [`execution/job-system.md`](?doc=execution/job-system.md) § 7 |
| use a GPU | [`execution/gpu.md`](?doc=execution/gpu.md) |
| know what a queue offers and where a job is placed | [`execution/scheduler.md`](?doc=execution/scheduler.md); ASU Sol's own facts [`execution/asu-sol.md`](?doc=execution/asu-sol.md) |
| set molbuilder's own settings, or read a machine record | [`configuration.md`](?doc=configuration.md) § 4, § 5 |
| find where a file is and who wrote it | [`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.1 (the tree), § 2 (the lifecycle), § 5 (every file and its writer) |
| know why a calculation continues from an earlier one, or does not | [`execution/run-identity.md`](?doc=execution/run-identity.md) |

### For the person changing the code

| You want to… | Open |
|---|---|
| know which layer decides what, and which function to call for a fact | [`execution/architecture.md`](?doc=execution/architecture.md) — the floors § 2, the doors § 3.2 |
| know whether a launch value is stated, defaulted or refused | [`execution/architecture.md`](?doc=execution/architecture.md) § 5.2 |
| add an engine, or change what prep writes | [`execution/script-preparation.md`](?doc=execution/script-preparation.md) § 3.0, § 4 |
| name, find or parse a run file | [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.2a, § 6.3 |
| add or change a persisted file and its schema | [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1; the generated file list [`execution/project-layout.md`](?doc=execution/project-layout.md) § 5 |
| change what the run script does on the node | [`execution/running-a-job.md`](?doc=execution/running-a-job.md); its blocks [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.6 |
| do some work after a point, or when a run ends | [`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) § 3, § 4 |
| change a rule of the saved history | [`execution/checkpointing.md`](?doc=execution/checkpointing.md) §§ 11–16 |

---

## 3. Every chapter, its role, what it owns

| chapter | role | owns |
|---|---|---|
| [`execution/job-system.md`](?doc=execution/job-system.md) | contract | the jobset protocol: the words, groups, stage states, prep, the verbs, what a stage takes, launch, sequences, refusals |
| [`execution/job-request.md`](?doc=execution/job-request.md) | contract | `job-request.json`: run settings, the keys, groups and what they share, a launched stage's request, a record of another version |
| [`execution/project-layout.md`](?doc=execution/project-layout.md) | contract | the calculation folder on disk: levels, who creates each folder, record files, the file list, invariants |
| [`execution/job-contracts.md`](?doc=execution/job-contracts.md) | contract | file formats and names: the catalogue, the name grammar, run-script blocks, deck blocks, restart files (`warm-files.toml`), the schema registry |
| [`execution/run-identity.md`](?doc=execution/run-identity.md) | contract | the label, the run id, and the restart group |
| [`execution/running-a-job.md`](?doc=execution/running-a-job.md) | contract | the run script at run time, and a run's states |
| [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) | contract | one run of many points: its words, operations and states |
| [`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) | contract | what runs when something happens to a run: the events, the plugins' table, the run's summary and its lock |
| [`execution/run-reports.md`](?doc=execution/run-reports.md) | contract | the monitor, its events and reports, the channels |
| [`execution/checkpointing.md`](?doc=execution/checkpointing.md) | guide and contract | saved history: the verbs and panel, when molbuilder saves, the rules |
| [`execution/scheduler.md`](?doc=execution/scheduler.md) | contract | the queue model, the fit, placement, the header and the send line |
| [`execution/submission.md`](?doc=execution/submission.md) | contract | the sending rules: nothing goes unseen, one job at a time |
| [`execution/gpu.md`](?doc=execution/gpu.md) | contract | which GPU questions are molbuilder's, every GPU name, rules G1–G11 |
| [`execution/generator.md`](?doc=execution/generator.md) | contract | the benchmark: `ParameterSet`, the grid, pins, shelves, the winner |
| [`execution/architecture.md`](?doc=execution/architecture.md) | contract | the floors, the doors, the value ladder, rules A1–A18 |
| [`execution/script-preparation.md`](?doc=execution/script-preparation.md) | contract | prep's steps, the engine seam, the pipeline log |
| [`configuration.md`](?doc=configuration.md) | contract | configuration files, `molbuilder.json`, the machine record, M-1…M-6 |
| [`execution/preparing-for-another-machine.md`](?doc=execution/preparing-for-another-machine.md) | guide | prep here, for there: `prep --target` |
| [`execution/worked-example.md`](?doc=execution/worked-example.md) | guide | the one two-stage walk-through |
| [`execution/asu-sol.md`](?doc=execution/asu-sol.md) | reference | a dated snapshot of ASU Sol; the probed record is the live source |

Two neighbours outside this folder hold what a calculation *is*:
[`engines/stages.md`](?doc=engines/stages.md) (a stage, and the description)
and [`engines/template.md`](?doc=engines/template.md) (every parameter and its
layer). The Task setup tab that writes a description is
[`web/task-setup.md`](?doc=web/task-setup.md).

---

## 4. How the chapters lean on each other

```mermaid
flowchart TB
    subgraph guides["guides"]
      WE["worked-example"]
      PFM["preparing-for-another-machine"]
    end
    subgraph protocol["the protocol — what the verbs do"]
      JS["job-system"]
      JR["job-request"]
      SUB["submission"]
    end
    subgraph runtime["a run"]
      RAJ["running-a-job"]
      ROP["runs-of-points"]
      RR["run-reports"]
      CP["checkpointing"]
    end
    subgraph machine["the machine"]
      SCH["scheduler"]
      GPU["gpu"]
      CONF["configuration"]
      SOL["asu-sol"]
    end
    subgraph ground["the ground — on disk and in code"]
      PL["project-layout"]
      JC["job-contracts"]
      RI["run-identity"]
      ARCH["execution/architecture"]
      SP["script-preparation"]
      GEN["generator"]
    end
    guides --> protocol
    protocol --> runtime
    protocol --> machine
    runtime --> ground
    machine --> ground
    protocol --> ground
```

**Read the arrows as "is defined in terms of".** A guide uses the protocol;
the protocol says what happens to runs and on which machine; all of them rest on
what is on disk and which code decides it. A chapter that needs a fact from
another links to the owner's section rather than saying it again.
