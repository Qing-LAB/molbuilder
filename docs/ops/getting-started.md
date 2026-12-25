# Getting started — from a fresh clone to a first calculation

**Role:** guide
**Domain:** ops

**Companions — each step below points to the document that owns it; nothing
here repeats its rules:**
[`ops/installation.md`](?doc=ops/installation.md) — the environments;
[`ops/deployment.md`](?doc=ops/deployment.md) — the server, TLS, sign-in;
[`ops/access-control.md`](?doc=ops/access-control.md) — who may do what;
[`configuration.md`](?doc=configuration.md) — every key `molbuilder.json`
takes, and the fact/preference split;
[`execution/preparing-for-another-machine.md`](?doc=execution/preparing-for-another-machine.md)
— machine records and `--target`;
[`execution/run-reports.md`](?doc=execution/run-reports.md) — notifications;
[`execution/worked-example.md`](?doc=execution/worked-example.md) — the whole
road once, with a real molecule.

**Who this page is for.** You have a machine (a workstation, and maybe a
cluster account), a molecule, and none of molbuilder's files yet. This page
says **which files need to exist, where, in what order** — and hands each
step to the document that owns its details.

---

## 0. The one-look map — every file you will set up

`<config dir>` is `~/.config/molbuilder/` unless you moved it
([`configuration.md`](?doc=configuration.md) § 2.1c).

| file | machine | what it is | written by |
|---|---|---|---|
| the clone + conda envs | each machine | the program and its engines | you + `envs bootstrap` (§ 1) |
| `molbuilder.json` | each machine | what **you want** from this machine: run directly or submit, which environments to use, where the projects tree lives | **`envs bootstrap` writes it** (§ 1); you edit it (§ 2) |
| `<config dir>/environment.json` | each machine | what this machine **is** — cores, GPUs, scheduler, queues, and how a shell enters its environments | **`envs bootstrap` writes it** (§ 1); refresh with `jobset probe --write`, no `--name` (§ 3) |
| `<config dir>/environments/<name>.json` | your workstation | another machine's record, so you can describe work *for* it from here | probe there, copy here (§ 4) |
| TLS cert/key + `auth` section | the machine that serves | HTTPS and sign-in — **only** when others reach your server | you (§ 5) |
| `<config dir>/secrets/notify_keys` | the machine that **serves** | the signing keys and the route. **This file is the switch** — the listener exists because it does | `molbuilder notify-token` (§ 6) |
| `<config dir>/secrets/notify` | the machine that **runs jobs** | the named channels the monitor posts to | you, on that machine — its This machine tab, or by hand from what `notify-token` prints (§ 6) |

Everything else — templates, task files, decks, results — is made by the
workflow itself, inside the projects tree — except the pseudopotential files a
SIESTA calculation names, which you put in the tree's `pseudopotential/`
folder ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 2.6).

---

## 1. Install: the clone and the environments

One prerequisite on every machine: **a working conda or mamba**
([`workflow.md`](?doc=workflow.md) § 6.1). Then:

```bash
git clone <the molbuilder repository> && cd molbuilder
bash scripts/install-env.sh bootstrap    # finds conda, creates the host
                                         # env, then runs `envs bootstrap`
```

The bootstrap creates one env per engine (SIESTA, PySCF, …). What each env
holds, GPU builds, and what to do when one refuses:
[`ops/installation.md`](?doc=ops/installation.md). Every
`molbuilder <verb>` below is the command `bootstrap` puts in `~/.local/bin`,
which runs molbuilder on the host env's own Python, in any folder, nothing
activated ([`ops/installation.md`](?doc=ops/installation.md) § 4; its path file
finds the clone, [`ops/deployment.md`](?doc=ops/deployment.md) § 0) — molbuilder
is deliberately not pip-installed.

---

## 2. `molbuilder.json` — what you want from this machine

**§ 1 already wrote this file.** `envs bootstrap` runs `envs init-config` at the
end, which creates it in `<config dir>`
([`configuration.md`](?doc=configuration.md) § 2.1c) — with
every section that can be empty present and empty, each carrying an
`_`-prefixed comment block saying who fills it in: you, or a command.

> **Edit it; do not replace it.** Its comment blocks name what fills each
> section, and what may go in it at all is
> [`configuration.md`](?doc=configuration.md) § 4. The activation `bootstrap`
> asked you for is in this file, as `env_init` — how a shell enters an
> environment on this machine. `jobset probe --write` copies it into this
> machine's record (§ 3), and into a named record written on another machine
> (§ 4).

**The one key you are likely to change** is how work leaves this machine. On a
workstation, jobs run right here:

```jsonc
"launch": { "mode": "direct" }
```

On a cluster login node they go to the scheduler:

```jsonc
"launch": { "mode": "submit" }
```

There is no default queue: each job names its own, with its time limit and memory, in
its description or on the command line
([`execution/architecture.md`](?doc=execution/architecture.md) § 5.2).

Open the file and read the comment blocks; they name the command that fills
each remaining section, so there is nothing to guess at.

Where your calculations live is the other thing `bootstrap` **asked** you, for
the same reason: its default is inside the clone, which is often not where you
want it. To change it later, edit `"paths": {"projects": …}` — every surface
follows it at once ([`workflow.md`](?doc=workflow.md) § 6.2), and each one prints where it resolved
from, so you never have to infer it.

---

## 3. The machine record — what this machine is

**§ 1 already probed this machine too.** Re-run it whenever the machine changes
— a new GPU, a scheduler reconfigured, queues added:

```bash
molbuilder jobset probe --write          # THIS machine -> environment.json
```

> **No `--name` for the machine you are on.** `--name` writes this machine's
> record as `environments/<name>.json` — the name ANOTHER machine preps it by
> (§ 4) — so on this machine it would leave
> `environment.json` untouched and stale while looking like a refresh — and the
> named record it creates then makes a calculation's first `prep` without
> `--target` refuse, because two machines could be meant. `jobset probe` itself refuses
> the one reserved name and says so: *"this machine's own record needs no
> `--name` at all."*

On a cluster login node this reads the scheduler itself — every reachable
queue, each queue's machines, time limits, memory, per-job policy caps. On a
workstation it records cores and GPUs. Facts only; nothing you would
rather choose is decided here
([`execution/preparing-for-another-machine.md`](?doc=execution/preparing-for-another-machine.md)).

---

## 4. The remote pair — describe here, run there

The ordinary workflow is: describe a calculation on your workstation **for**
a cluster you are not on. That takes exactly one file moved by hand:

```
cluster:      jobset probe --write --name sol     → <config dir>/environments/sol.json
workstation:  copy that file to the same path here
```

Now `prep --target sol` (and the Task-setup tab's machine card) can answer
with the cluster's real numbers, and a calculation folder travels there
**unchanged** — the folder never names a machine ([`workflow.md`](?doc=workflow.md) § 3).

> **From here on a first `prep` wants `--target`.** The moment one named record
> exists, a calculation's first bare `prep` refuses rather than guess which
> machine you meant — `--target
> sol` for the cluster, `--target this` for the box you are on (`this` is
> reserved for exactly that). The refusal lists the choices, so it costs one
> re-run and never a wrong answer. § 7's road below shows the commands without
> it; add it once you have copied a record in. The
full story of records, `--target`, and what refuses when a record is stale:
[`execution/preparing-for-another-machine.md`](?doc=execution/preparing-for-another-machine.md).

---

## 5. The server — local first, sign-in only when shared

**Just you, on your own machine:** nothing to configure.

```bash
molbuilder serve start        # background; log under $XDG_STATE_HOME/molbuilder,
                              # pidfile under $XDG_RUNTIME_DIR/molbuilder
molbuilder serve status       # every server you have running, and whether
                              # each answers (--port for one in detail)
```

(`serve foreground` keeps it in your terminal; `restart`/`stop` act on your
own instance only — [`ops/deployment.md`](?doc=ops/deployment.md) § 1.)

**Shared with others:** two more things, both in
[`ops/deployment.md`](?doc=ops/deployment.md) —

1. **TLS** — a cert/key pair, `--cert`/`--key` or the config's `tls`
   section. The server refuses a non-loopback bind without it.
2. **Sign-in** — the `auth` section (§ 3 there): an OAuth provider and its
   `allowed_users` list. **Auth is opt-in**: without that section a
   non-loopback server is a public read-write projects tree, which is the
   one mistake that page exists to prevent. The fastest path is
   `molbuilder auth-setup` — and § 3.1 there walks the Google-console
   half (creating the OAuth client, the redirect URI, rotating the
   secret).

Who may then do what — one person, a lab, admin rights, the reload button —
is [`ops/access-control.md`](?doc=ops/access-control.md).

---

## 6. Notifications — two halves, only one travels

A run can tell you how it is going
([`execution/run-reports.md`](?doc=execution/run-reports.md)). The split to keep
straight:

| half | file | set up |
|---|---|---|
| **when** to speak | the calculation's `job-request.json` (its `notify`) | tick it on the Task-setup card — portable, no secrets |
| **where** to send | `<config dir>/secrets/notify` on the machine that **runs the job** | `molbuilder notify-token <you>` prints the address + key and says exactly where to put them; the This machine tab writes the file on the machine molbuilder runs on |

On a cluster, that file lives in your cluster's config directory: run
molbuilder there and use its This machine tab, or copy the file across;
nothing generates a command for it. Absent means silently off — a run without
the file behaves exactly as it always did.

---

## 7. First calculation — the road

Everything is now in place. The road, each stage owned elsewhere:

```
build the molecule            the Molbuilder tab (or bring an .xyz)
set the physics               the Structure-optimization tab
Send to Task setup            writes the portable folder
shape · stages · bench        the Task-setup tab; saving writes task.json
                              and job-request.json
prep bench <stage>            optional — a run never needs a benchmark;
                              on the target, renders the trials
launch bench <stage>          one job per shelf (trials asking the same
                              ranks, cores and GPUs); on a workstation they
                              run one after another; summarize writes the verdict
prep task · launch task       the production stage, at the run card you wrote
the Results tab               watch it run; read what it made
```

Done once, end to end, with a real molecule and every file shown:
[`execution/worked-example.md`](?doc=execution/worked-example.md). What each command
means and why the order is load-bearing: [`workflow.md`](?doc=workflow.md).
