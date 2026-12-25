"""Seed the per-user config directory, once, at install time.

**The problem this closes is named in the contract itself.**
`execution/running-a-job.md` § 5.2, on the activation:

    has **no default**: a target whose record carries none is refused at
    prep, saying where to declare it.

On a fresh install that would bite a workstation first.

**Install time is when the answer is known and nowhere else is.**  The
installer has just located the env manager and asked the person to confirm it;
that is the one moment in the program's life where "how does this machine enter
a conda env" is both known and being discussed.  Every later surface can only
report that nobody ever said.  The answer goes into ``molbuilder.json``'s
``env_init`` -- where a machine molbuilder is installed on declares how a shell
enters an environment there -- and the probe copies it into this machine's
record, which is what every prep reads (`configuration.md` § 4).

**Asked, not sniffed.**  ``activation`` is DECLARED, never detected
(`configuration.md` § 4): the value arrives as an ARGUMENT, from a person
answering a prompt (or from ``--yes`` taking the recommendation, printed).
A declaration made by the operator at install time is what the rule asks
for; what it forbids is a generator guessing at emit time.

**Keeps what a PERSON wrote.**  Every step reports ``created``,
``kept`` or ``rewritten`` -- `configuration.md` M-6, *"the probe asks before
it overwrites"*, generalised to the whole directory.  What is written into
an existing file, and said as what it was and what it is now, is
`configuration.md` § 3.2's: the two READMEs (below); a question the
person's ``molbuilder.json`` does not answer, which gains the answer given;
and a value the person types on the command line, which replaces its one
key (:func:`seed_machine_config`).
Re-running is a no-op that prints what is already there, which is what makes it
safe to call from ``bootstrap`` unconditionally.

**The two READMEs are the exception** *(user, 2026-09-20: "always overwrite")*.
They are MOLBUILDER'S OWN TEXT, not the operator's, and a README is the file
an operator opens precisely when they do not already know. A wrong map is
worse than no map. They report
``rewritten`` when the text on disk differs and ``kept`` when it does not, so
re-running is still a no-op -- the CONTENT is compared, which is what keeps
that true while making a stale one impossible.

**No new writer.**  The record goes through ``diagnostics.probe_this_machine``
-> ``write_environment``, the probe ``jobset probe --write`` takes, so the two
cannot disagree about what this machine is.  This module contributes the DIRECTORY, the CONFIG and the ANSWER it
asked for; the record it delegates.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from ..identity import JOBSET_PROG, as_typed
from . import hints as _hints
from ..config_dir import (PRIVATE_FILE_MODE, config_dir, ensure_private_dir,
                          secrets_dir)
from ..runfiles import JOB_REQUEST_FILE, MACHINE_RECORD_FILE
from ..scheduler.record import probe_command

__all__ = [
    "Step", "conda_hook", "seed_document", "seeding_blockers",
    "ensure_dirs", "seed_machine_config", "seed_environment_record",
    "init_config", "DeclaredConfig", "declared_config", "unanswered",
    "projects_setting", "ACTIVATION_QUESTION", "PROJECTS_QUESTION",
]


@dataclass(frozen=True)
class Step:
    """One thing the seeding either made or found already there.

    ``action`` is ``"created"``, ``"kept"`` or ``"rewritten"``.  The third
    is for the READMEs molbuilder authors, and for a ``molbuilder.json``
    written into as `configuration.md` § 3.2 allows (see the note at the
    top): the module never deletes.  ``"not written"`` is the projects
    tree's steps -- its pseudopotential library, its example notebooks --
    where the tree could not be written: said, never fatal
    (`execution/job-contracts.md` § 2.5).  ``note`` carries what a person
    needs to act on: which activation form was written, or why a preamble
    was not; what a key was and what it is now.
    """
    path: Path
    action: str
    note: str = ""

    @property
    def created(self) -> bool:
        return self.action == "created"

    @property
    def rewritten(self) -> bool:
        return self.action == "rewritten"


def conda_hook(conda_binary: Optional[str]) -> Optional[str]:
    """The shell line that makes ``conda activate`` work in a NON-interactive
    shell, or ``None`` when this installation has no such hook.

    ``conda activate`` is a shell FUNCTION.  It exists in an interactive shell
    because the profile sourced ``etc/profile.d/conda.sh``; a wrapper script
    runs under ``bash job.sh`` with no profile, where the function is simply
    not defined and the job dies on the activation line.  Sourcing the hook is
    the preamble that fixes it, and the installer is holding the path to the
    binary it needs to derive it.

    Returns ``None`` for micromamba, which ships no ``conda.sh`` at all, and
    whenever the hook file is not actually on disk.  A preamble that names
    a file that does not exist is worse than no preamble: it fails later, on
    the cluster, inside a job.  **Checked, not assumed.**

    **The root comes from the MANAGER, not from its binary's path**
    (`installation.md` M2): a binary's path is ``/usr`` for a distro-packaged
    ``/usr/bin/conda``, and says nothing at all when the thing on PATH is the
    shell wrapper a cluster module provides.  `<mgr> info --json` answers with ``root_prefix`` outright, and the value this function returns is
    WRITTEN INTO THE USER'S ``molbuilder.json`` -- so a guess here does not fail
    here: it fails in a job, on a cluster, weeks later.
    """
    if not conda_binary:
        return None
    root = _manager_root(conda_binary)
    if root is None:
        return None
    hook = root / "etc" / "profile.d" / "conda.sh"
    if not hook.is_file():
        return None
    return f"source {hook}"


def _manager_root(conda_binary: str) -> Optional[Path]:
    """Ask the manager where it is installed.  ``None`` if it will not say.

    No fallback to a path derivation, on purpose: the caller's answer is written
    into a config file, and *"I could not determine this"* is a better thing to
    write than a plausible guess -- `conda_hook` then returns ``None`` and
    `init-config` seeds no preamble, which is a state the seeded file explains.
    """
    from ..diagnostics import manager_info
    root = manager_info(conda_binary).get("root_prefix")
    return Path(root) if root else None


def seed_document(activation: str, preamble: Optional[str] = None,
                  projects: Optional[Path] = None) -> "dict":
    """The contents of a freshly seeded ``molbuilder.json``.

    **Your preferences, and how a shell enters an environment on this
    machine** (`configuration.md` § 4): ``env_init`` holds the answer just
    asked for, and every other section a person may fill is present and
    empty, each with a comment saying what it is for.  Neither a machine's
    measured facts -- its queues, its cores -- nor a job's values, which a job
    states itself.

    The ``_``-prefixed keys are comments.  `configuration.md` § 4 makes them
    legal by name -- *"a key starting with ``_`` is a comment"* -- and they
    are the whole of the guidance this file carries: each one names the
    COMMAND and the DOCUMENT that own its subject rather than restating
    either, so no second copy can drift from its owner.
    """
    import json
    from ..runtime_config import ACTIVATION_FORMS
    doc = {
        "_README": [
            "molbuilder's server-wide configuration for THIS machine:",
            "your PREFERENCES, and how a shell enters an environment here",
            f"(`env_init`).  Seeded by `{_hints.fix_cmd('init-config')}`",
            "(which `bootstrap` runs).",
            "",
            "HOW TO READ THIS FILE.  Every section is OPTIONAL and starts",
            "empty; fill in only what you need.  A key starting with `_` is a",
            "comment and is ignored.  An UNKNOWN key is REFUSED, so a typo is",
            "named rather than silently doing nothing.",
            "",
            "WHAT IS NOT HERE, and where it is:",
            "  a MACHINE's facts -- cores, GPUs, scheduler, the queues you",
            f"      can reach -- are its RECORD, {MACHINE_RECORD_FILE} beside this",
            "      file, written ON that machine by molbuilder's `jobset",
            "      probe --write`, which also copies `env_init` into it;",
            "  a JOB's values -- queue, time limit, memory, ranks, cores per rank,",
            f"      GPUs -- are stated by the job: its {JOB_REQUEST_FILE}, or the",
            "      prep flags.  Prep refuses one stated nowhere.",
            "",
            "Secrets are SEPARATE 0600 files; this file never holds their",
            "bytes.  See secrets/README beside this file.",
            "",
            "Every key this file may hold, and what it is for:",
            "docs/configuration.md section 4.",
        ],
        "_launch": [
            "How `jobset launch` sends a job when no --mode is given:",
            "\"direct\" runs it here with bash, \"submit\" hands it to the",
            "scheduler.  Unset, launch asks for --mode.",
            "-> docs/configuration.md section 4",
        ],
        "launch": {},
        "_env_init": [
            "How a shell on THIS machine enters a conda environment -- asked",
            "at install, which is why it is filled in below.  `activation` is",
            f"{' or '.join(json.dumps(f) for f in ACTIVATION_FORMS)} and has "
            "NO default.",
            "`preamble` is shell run BEFORE it: the `module load` lines on a",
            "cluster, or sourcing conda's hook on a workstation.",
            "molbuilder's `jobset probe --write` copies both into every",
            "record it writes; prep reads them from the target's record.",
            "-> docs/execution/running-a-job.md section 5.2",
        ],
        "env_init": {"activation": activation},
        # THE USER READS THIS BLOCK, so it says what to do and not what we
        # learned.  `configuration.md` 2.1d owns the rule (the `serve`
        # supervisor is L1 and the config reader L2, so a config-derived
        # answer is unreachable); `runtime_config._read_paths` states it at
        # the reader.
        "_paths": [
            "Where molbuilder keeps things that are not its own code.",
            "`projects` is the project tree.  Every surface resolves it",
            "through one door, so setting it here moves the tree for all of",
            "them at once -- sidebar, CLI verbs, workspace store,",
            "pseudopotentials.  Where it resolves from is PRINTED by every",
            "jobset verb, by `envs doctor` and by `serve`, so you never have",
            "to infer it.",
            "`projects` is the ONLY key here; a relative value resolves",
            "against the molbuilder root.  To put logs, pidfiles and",
            "reports somewhere other than ~/.local/state (a small $HOME,",
            "a large scratch), set XDG_STATE_HOME and XDG_RUNTIME_DIR --",
            "they are not keys in this file (configuration.md 2.1d).",
        ],
        "paths": {},
        "_auth": [
            "SIGN-IN -- the one section you should NOT hand-write.",
            "    molbuilder's `auth-setup`   (CAS or Google; its --help for more)",
            "writes this block and preserves everything else in this file.  It",
            "is ABSENT here on purpose: an empty `auth` is refused, because",
            "the block must name at least one provider.  For GitHub /",
            "Microsoft / ORCID see ops/deployment.md and",
            "ops/access-control.md.",
        ],
        "_tls": [
            "HTTPS for the server -- paths to the cert and key, never bytes:",
            "    \"tls\": {\"cert\": \"...fullchain.pem\",",
            "             \"key\":  \"...privkey.pem\"}",
            "secrets/ beside this file is the suggested home for the key.",
            "-> docs/ops/deployment.md section 5",
        ],
        "tls": {},
        "_admin": ["Who may use the operator-only web actions: restarting",
                   "the server, the rate limiter's block list.",
                   "-> docs/ops/access-control.md"],
        "admin": {},
        "_rate_limit": ["Request throttling for the web surface; its keys "
                        "and defaults:",
                        "-> docs/ops/deployment.md section 4"],
        "rate_limit": {},
        "_envs": [
            "Which conda environment each backend runs in, when it is not",
            "the default name, and `manager`: the env-manager binary by",
            "absolute path when the one on PATH is not the one to use.",
            "-> docs/ops/installation.md",
        ],
        "envs": {},
        "_checkpoint": ["Which store each saved file goes to: an engine's",
                        "always-large files and any file over the size limit",
                        "the archive, the rest git.",
                        "-> docs/execution/checkpointing.md"],
        "checkpoint": {},
    }
    if preamble:
        doc["env_init"]["preamble"] = preamble
    if projects is not None:
        doc["paths"] = {"projects": projects_setting(projects)}
    return doc


def seeding_blockers() -> List[str]:
    """Why seeding would fail, answerable BEFORE anything slow runs.

    **Asked first because it is asked last.**  `envs bootstrap` seeds the config
    directory at the END, after up to forty minutes of conda installs, and a
    failure there is deliberately not fatal -- built envs are worth keeping.  The
    cost of that ordering is that a read-only or unreachable config root is
    discovered once the expensive work is already done, and the person is told
    to fix it and run `init-config` themselves.  Every reason in this list is a
    fact about the filesystem that was equally true before the first install, so
    bootstrap now asks at the start and says so while the user can still decide.

    Returns human-readable lines, each naming the path and what to do; empty
    means nothing here will stop the seeding.  **Warnings, not refusals** -- the
    envs are still worth installing, and `config_dir` is movable
    (`MOLBUILDER_CONFIG_DIR`), which is usually the right fix on a cluster where
    $HOME is read-only or over quota.

    This checks only what this module OWNS: whether the directory it writes can
    be written.  Whether the install-time questions (:func:`unanswered`) can
    be ASKED is the CLI's to know -- it owns the prompting -- and it is the
    other half of the same late surprise.
    """
    root = config_dir()
    blockers: List[str] = []
    if root.exists() and not root.is_dir():
        blockers.append(
            f"{root} exists and is NOT a directory, so the config directory "
            f"cannot be created there.  Move that file aside, or point "
            f"MOLBUILDER_CONFIG_DIR somewhere else.")
        return blockers
    if root.is_dir():
        if not os.access(root, os.W_OK):
            blockers.append(
                f"{root} is not writable, so molbuilder.json cannot be "
                f"seeded there.  Fix its permissions, or set "
                f"MOLBUILDER_CONFIG_DIR to a directory you own.")
        return blockers
    # Not there yet: the question is whether we could MAKE it, which is a
    # property of the nearest ancestor that does exist.
    for parent in root.parents:
        if parent.exists():
            if not os.access(parent, os.W_OK):
                blockers.append(
                    f"{root} does not exist and cannot be created: "
                    f"{parent} is not writable.  Set MOLBUILDER_CONFIG_DIR to "
                    f"a directory you own (on HPC, scratch is the usual "
                    f"answer -- it also keeps secrets off an NFS $HOME).")
            break
    return blockers


def _ensure_root() -> bool:
    """Make the config directory if it is not there.  ``True`` if it made it.

    Through `config_dir.ensure_private_dir`, which is the ONE creator for a
    directory in this tree and states the mode once.  It does not
    tighten a directory that is already there, which is this function's own
    rule: seeding seeds, `envs doctor` reports what arrived loose.

    Private, and shared by both doors, because ``seed_machine_config`` is
    reachable on its own -- a public function that works only if you happened
    to call a different one first is a trap.
    """
    root = config_dir()
    if root.is_dir():
        return False
    ensure_private_dir(root)
    return True


def ensure_dirs() -> List[Step]:
    """The config directory and the ``environments/`` beside it.

    ``0700`` on the config directory: it holds the session key, the OAuth
    client secret and the notify keys, and `configuration.md` § 2.1b already
    requires ``0600`` on those files -- a world-readable directory around them
    is the same mistake one level up.  An EXISTING directory's mode is left
    alone; this seeds, it does not police (``envs doctor`` reports what
    arrived loose).

    ``environments/`` is created empty and that is not pointless: it is the
    answer to *"where do I put the record my colleague sent me from the
    cluster"*, and an empty directory answers it where an absent one does not.
    """
    steps: List[Step] = []
    root = config_dir()
    made = _ensure_root()
    steps.append(Step(root, "created", "mode 0700 -- it holds secrets")
                 if made else Step(root, "kept"))

    from ..scheduler import environments_dir
    envs = environments_dir()
    if envs.is_dir():
        steps.append(Step(envs, "kept"))
    else:
        # 0700 like its parent.  It sits inside a directory that holds the
        # session key and the OAuth client secret, and a looser mode on a
        # child of that is the same mistake one level down.
        ensure_private_dir(envs)
        steps.append(Step(envs, "created",
                          "mode 0700; drop a colleague's "
                          "`probe --name <cluster>` record here"))
    steps.extend(_readme(envs, _ENVIRONMENTS_README,
                         "the probe runs ON THE TARGET; this is where its "
                         "record is copied TO"))
    steps.extend(_seed_secrets_dir())
    return steps


#: What ``environments/README`` says.  A FILE, for the same reason the secrets
#: one is: the person who needs it is looking at the directory, and a
#: conda-only install has no checkout to read docs from.
_ENVIRONMENTS_README = 'molbuilder — environments\n=========================\n\nOne file per MACHINE YOU PREPARE FOR BUT ARE NOT ON: `<name>.json`, where the\nname is yours and becomes `--target <name>`.\n\nTHIS MACHINE\'S OWN RECORD IS NOT IN HERE.  It is `../' + MACHINE_RECORD_FILE + '`, one\nlevel up.  The two are different scopes, not copies — `record_scopes()` walks\ncalculation → target → machine and takes the first match.\n\nTHE PROBE RUNS ON THE TARGET, NOT HERE\n    This is the part that catches people.  A record describes cores, GPUs, the\n    scheduler and the queues you can actually reach; none of that is knowable\n    from your laptop, and a probe run here would faithfully measure YOUR box\n    and label it with the cluster\'s name.  So:\n\n    1. ON THE TARGET -- a login node is fine, the scheduler is read from\n       `sinfo` rather than from being on a compute node:\n\n           ' + probe_command('sol') + '\n           # -> wrote ~/.config/molbuilder/environments/sol.json\n\n       `--write` shows what it measured and asks before overwriting an\n       existing record, difference by difference.  Silence keeps the record;\n       `--yes` takes every probed value.  The record carries a copy of that\n       machine\'s `env_init` -- how a shell enters an environment there, from\n       ITS molbuilder.json.\n\n    2. COPY IT HERE:\n\n           scp cluster:~/.config/molbuilder/environments/sol.json \\\n               ~/.config/molbuilder/environments/\n\n    3. CONFIRM IT LANDED AND PARSES:\n\n           ' + JOBSET_PROG + ' machines\n\n       This prints every record, its path and when it was measured.  It is the\n       only step that answers "did the copy work?" -- a record that is present\n       but corrupt is LISTED AND MARKED, never skipped, because a silently\n       dropped record looks exactly like one that was never copied.\n\n    Then `' + JOBSET_PROG + ' prep task --target sol` sizes for Sol from\n    anywhere.\n\nWHAT DOES NOT BELONG HERE\n    A record written from scratch, or edited by hand.  These are records of\n    measurement.  A copied `env_init` that is wrong for its machine is\n    changed in THAT machine\'s molbuilder.json, then probed again there and\n    the record copied here.  A fact the probe cannot see is `--set` on the\n    probe, run on that machine (the record says you asserted it); what you\n    WANT is a preference in `molbuilder.json`.\n\n    An empty directory is the normal state if you only ever run locally.\n\nReference: docs/execution/preparing-for-another-machine.md § 1a (these commands,\nverified end to end), docs/configuration.md § 5 (the record\'s schema and the\nfact-vs-preference rule).\n'


def _readme(directory: Path, text: str, note: str) -> List[Step]:
    """Write ``<directory>/README``, or rewrite it when its text is out of
    date.  One writer for both.

    **Overwritten when it is out of date** *(user, 2026-09-20)*: this is
    molbuilder's own text, and it is what an operator opens when they do NOT
    already know where their credentials are, so a stale one sends them to the
    wrong place with full confidence.  The write is
    conditional on the CONTENT differing, not on a timestamp, so a second run
    is still a no-op and still reports ``kept``.

    **Written 0600 when it lands in `secrets/`**: a plain `write_text` takes
    the umask, inside a directory whose own README says every file molbuilder
    keeps there is 0600, and which the placement audit checks (its row for
    this README).  A seeder that trips its own audit teaches an operator to
    ignore the audit.
    `environments/README`
    keeps the umask: that directory holds machine records, not credentials.
    """
    path = directory / "README"
    try:
        current = path.read_text(encoding="utf-8")
    except OSError:
        current = None
    if current == text:
        return [Step(path, "kept")]
    path.write_text(text, encoding="utf-8")
    if directory == secrets_dir():
        path.chmod(PRIVATE_FILE_MODE)
    if current is None:
        return [Step(path, "created", note)]
    return [Step(path, "rewritten",
                 "it described the old layout -- replaced with the current one")]


#: What ``secrets/README`` says.  It is a FILE rather than a docstring because
#: the person who needs it is looking at the directory, not at the source --
#: and because a conda-only install has no checkout to read docs from.
_SECRETS_README = 'molbuilder — secrets\n====================\n\nThis directory holds EVERY credential molbuilder keeps.\nIt is created mode 0700 (owner only), and every file molbuilder keeps here\nis 0600.  A file you name in molbuilder.json and keep here -- a TLS key -- is\nyours and the system\'s: molbuilder reads it and says nothing of its mode.\nNothing here is ever printed: `config_provenance` logs only the sections\nflagged safe, and any section holding a secret — or a path to one — is\nexcluded by construction.\n\nWHY THE MODES MATTER\n    0700 on this directory, 0600 on each file molbuilder keeps.  `molbuilder.json` is itself\n    checked for 0600 and WARNS (never refuses — refusing would lock you out\n    of your own server).  A world-readable directory around 0600 files is the\n    same mistake one level up, so this one is tight from the start.\n\n        ls -l ~/.config/molbuilder ~/.config/molbuilder/secrets\n        chmod 700 ~/.config/molbuilder/secrets\n        ' + _hints.fix_cmd('doctor') + '     # names each of molbuilder\'s own files\n                                   # that arrived looser, with its chmod\n\nWHAT BELONGS HERE — everything sensitive\n    Two kinds, differing in WHO NAMES them, not in where they sit:\n\n  1. FIXED HOME.  molbuilder resolves these itself and molbuilder.json\n     CANNOT name them — one function each, so a reader and a writer can\n     never mean different files:\n\n      secret_key           the Flask session key.  Created on FIRST SERVER\n                           RUN at 0600.  Do not make it by hand; deleting it\n                           logs everyone out and a new one appears.\n                           (`secret_key_file` in config is REFUSED.)\n      notify               the run-report CHANNELS file — see below.\n      notify_keys          the operator\'s run-report signing keys.\n                           (`notify_keys_file` in config is REFUSED.)\n      <kind>_client_secret an OAuth provider\'s client secret, one per kind:\n                           google_client_secret (written by\n                           `' + as_typed('auth-setup') + '`),\n                           github_client_secret,\n                           microsoft_client_secret, orcid_client_secret.\n                           (`client_secret_file` in config is REFUSED.)\n\n  2. OPERATOR-NAMED.  Referenced by a PATH in molbuilder.json, so the name\n     is yours and this is their suggested home:\n\n      the TLS private key (and cert, if not system-managed)\n          "tls": {"cert": "~/.config/molbuilder/secrets/fullchain.pem",\n                  "key":  "~/.config/molbuilder/secrets/privkey.pem"}\n\nHOW ANYTHING REACHES A FILE IN HERE\n    Through the one function that owns it, never by building the path:\n\n      config_dir.secrets_dir()            this directory\n      config_dir.session_key()            secret_key\n      config_dir.client_secret(kind)      <kind>_client_secret\n      monitor.default_notify_path()       notify\n      monitor.notify_keys_path()          notify_keys\n\n    Review keeps each name in its one home: a module that joined one of\n    these names into a path itself would be a second answer to where the\n    file lives.  `tests/test_config_dir_has_one_home.py` fails if any door\n    stops moving with MOLBUILDER_CONFIG_DIR.  Set that variable and the\n    whole directory relocates — which is how you keep credentials off an\n    NFS-mounted $HOME on a login node.\n\nRUN-REPORT CHANNELS — the `notify` file in this directory\n    Shape: {"channels": {"<name>": {"url": ..., "kind"?: ..., "key"?: ...}}}\n    `kind` is "molbuilder" | "slack" | "discord"; omitted, it is read off the\n    URL\'s host.  Absent file means no notifier and the run proceeds exactly as\n    with the feature off; a malformed file says so in the monitor log and\n    carries on, and one bad channel does not cost the others.\n\n    THE EASY WAY is the web UI\'s This machine tab (run reports), which\n    writes this file at 0600 for you.\n    `' + as_typed('notify-token') + '` is for the OTHER side:\n    it writes notify_keys and PRINTS the JSON to paste on the machine that\n    runs the job.  The shapes below are for reading and for testing.\n\n    EXAMPLES.  The URLs are <ANGLE-BRACKET> placeholders rather than\n    realistic fakes, deliberately: a fake that LOOKS real IS a credential as\n    far as a secret scanner is concerned -- GitHub\'s push protection rejected\n    an earlier draft of THIS FILE for carrying a "Slack Incoming Webhook\n    URL".  Which is the clearest demonstration of the point below: for Slack\n    and Discord the URL *is* the secret.  Substitute the bracketed parts:\n\n      {\n        "channels": {\n          "local": {\n            "kind": "molbuilder",\n            "url":  "http://127.0.0.1:8765/hook",\n            "key":  "mock-local-key-not-a-real-secret"\n          },\n          "team-slack": {\n            "kind": "slack",\n            "url":  "https://hooks.slack.com/services/<TEAM-ID>/<CHANNEL-ID>/<TOKEN>"\n          },\n          "team-discord": {\n            "kind": "discord",\n            "url":  "https://discord.com/api/webhooks/<CHANNEL-ID>/<TOKEN>"\n          }\n        }\n      }\n\n    NOTE THE TWO SHAPES, because they differ in where the credential is:\n      * Slack and Discord put the credential IN THE URL.  A third party hands\n        you nothing but a URL, so the URL *is* the secret — which is why this\n        file is 0600 even when it looks like it holds no key.\n      * a molbuilder listener takes a plain url plus a `key` that SIGNS the\n        body and NEVER TRAVELS.  That is the shape to prefer when you control\n        the receiver: a leaked URL cannot be used to post as you.\n\n    A LOCAL LISTENER is the way to try this without a third party.  Point a\n    "molbuilder" channel at 127.0.0.1 and run anything that answers — the\n    signature is computed over the body with `key`, so a listener that does\n    not check it will still receive the report and show you the shape.\n\nIF YOU BACK THIS UP\n    Back up the whole config directory, not just this folder, and treat the\n    copy with the same care.  `secret_key` is the one file whose loss is\n    harmless (sessions end, a new key appears).  A leaked webhook URL, OAuth\n    client secret or TLS key is not.\n\nReference: docs/configuration.md § 2.1b (the mode rule), § 2.3 (how a secret\nis written -- atomically, so an interrupted write cannot destroy the one it\nreplaces), § 3.1 (the whole directory tree), § 2.1e (the session\nkey\'s one home), docs/execution/run-reports.md § 4.1b (channel kinds),\ndocs/ops/access-control.md (what sign-in exposes).\n'


def _seed_secrets_dir() -> List[Step]:
    """``secrets/`` and the README that says how to treat it.

    **EVERY credential molbuilder keeps is in here** *(user, 2026-09-20)*, in
    two kinds that differ in who NAMES the file, not in where it sits:

    * **fixed home** -- ``secret_key``, ``notify``, ``notify_keys`` and each
      OAuth kind's ``<kind>_client_secret``.  Each resolves through one
      function, and ``molbuilder.json`` cannot name any of them:
      ``secret_key_file``, ``notify_keys_file`` and ``client_secret_file`` are
      REFUSED rather than ignored, which is what stops a reader and a writer
      meaning different files (§ 2.1e, § 3.1).
    * **operator-named** -- the cert files: a TLS key or certificate.  The
      config names these by path, so this is their suggested home.

    ``secrets/`` is not empty on a working installation -- the session key
    appears on first server run.
    """
    steps: List[Step] = []
    _ensure_root()
    d = secrets_dir()
    if d.is_dir():
        steps.append(Step(d, "kept"))
    else:
        ensure_private_dir(d)
        steps.append(Step(d, "created",
                          "mode 0700 -- 0600 on everything you put in it"))
    steps.extend(_readme(d, _SECRETS_README,
                         "the mode rule, the two kinds of credential in here, "
                         "the function each is reached through, and mock "
                         "channel examples"))
    return steps


def seed_machine_config(activation: str, preamble: Optional[str] = None,
                        projects: Optional[Path] = None, *,
                        typed: "frozenset" = frozenset()) -> Step:
    """Write ``molbuilder.json`` if it is absent; otherwise keep it -- the
    person's (`configuration.md` § 3.2) -- with two exceptions, each written
    through the one writer as its one key and said as what it was and what
    it is now:

    * a question the file does not answer -- an ``env_init.activation``, a
      ``paths.projects`` -- gains the answer given;
    * a value ``typed`` names -- ``"activation"``, ``"projects"``, given on
      this command line -- replaces its one key: the person's own word.

    An activation written into a file that states no preamble brings the
    preamble found, or the note that none was (:func:`_preamble_note`); a
    preamble the file states is its own and stays.  A file that does not
    read is refused by its reader, as everywhere (`configuration.md` § 3.2).
    """
    from ..runtime_config import machine_config_path, write_config_scope

    path = machine_config_path()
    declared = declared_config()
    if not declared.exists:
        _ensure_root()
        # THE ONE WRITER of this file (configuration.md § 2.3): its own path
        # from its own resolver, validated with the server's validator
        # before a byte lands, 0600 from the first byte.
        write_config_scope(seed_document(activation, preamble, projects))
        return Step(path, "created", f'env_init.activation = "{activation}"; '
                    + _preamble_note(activation, preamble))
    patch: dict = {}
    said = []
    if ((not declared.activation or "activation" in typed)
            and declared.activation != activation):
        patch["env_init"] = {"activation": activation}
        said.append(f"env_init.activation {_what_it_was(declared.activation)}"
                    f' now "{activation}"')
        if not declared.preamble:
            if preamble:
                patch["env_init"]["preamble"] = preamble
            said.append(_preamble_note(activation, preamble))
    if projects is not None and ("projects" in typed or not declared.projects):
        value = projects_setting(projects)
        if value != declared.projects:
            patch["paths"] = {"projects": value}
            said.append(f"paths.projects {_what_it_was(declared.projects)}"
                        f' now "{value}"')
    if not patch:
        return Step(path, "kept", f"left as it is (env_init.activation = "
                                  f'"{declared.activation}")')
    if "env_init" in patch and not declared.activation:
        patch["_env_init"] = seed_document(activation)["_env_init"]
    write_config_scope(patch)
    return Step(path, "rewritten", "; ".join(said))


def _what_it_was(value: Optional[str]) -> str:
    """What a key held before a write, in the step's words."""
    return f'was "{value}",' if value else "was unset,"


def projects_setting(projects: Path) -> str:
    """``paths.projects`` as written: the installer's answer, refused
    unless it names a folder called ``projects`` (`projects.named_projects`,
    which every reader of the setting asks) -- on a fresh file and an
    existing one alike."""
    from ..projects import named_projects
    return str(named_projects(Path(projects), "the project tree's path"))


@dataclass(frozen=True)
class DeclaredConfig:
    """What this machine's ``molbuilder.json`` already answers of the
    installer's two questions."""
    exists: bool
    activation: Optional[str] = None
    preamble: Optional[str] = None
    projects: Optional[str] = None


def declared_config() -> DeclaredConfig:
    """THE ONE READER of what the file declares, for the questions, the
    writes and the note alike -- through the readers every other surface
    uses (`runtime_config.get_env_init`, `get_paths`), whose refusal of a
    file that does not read stands."""
    from ..runtime_config import get_env_init, get_paths, machine_config_path
    if not machine_config_path().exists():
        return DeclaredConfig(exists=False)
    env_init = get_env_init()
    return DeclaredConfig(exists=True,
                          activation=env_init.get("activation"),
                          preamble=env_init.get("preamble"),
                          projects=get_paths().get("projects"))


#: The installer's two questions, in the words they are listed in.
ACTIVATION_QUESTION = "how this machine enters a conda env"
PROJECTS_QUESTION = "where the projects tree lives"


def unanswered(declared: DeclaredConfig, *, activation: Optional[str] = None,
               projects: Optional[str] = None) -> List[str]:
    """THE QUESTIONS THE SEEDING ASKS (`configuration.md` § 3.2): each that
    nothing typed answers -- ``activation``, ``projects`` -- and the file
    does not; what the CLI asks, and what `bootstrap` says up front it will
    need a terminal for."""
    return [question for question, answered in (
        (ACTIVATION_QUESTION, activation or declared.activation),
        (PROJECTS_QUESTION, projects or declared.projects)) if not answered]


def seed_environment_record() -> Step:
    """This machine's own ``environment.json``, via the probe's own doors --
    carrying the copy of ``env_init`` the probe makes.

    Delegated to ``diagnostics.probe_this_machine`` + ``write_environment``
    -- what ``jobset probe --write`` calls -- so there is one prober and one
    writer, and re-probing later cannot disagree with what was seeded here.  Ordered AFTER the config: the record copies its
    ``env_init``, so a record written first would carry nothing.  An existing
    record is kept -- re-probing is `jobset probe`'s, which asks before it
    overwrites.
    """
    import getpass
    from datetime import datetime, timezone

    from ..runtime_config import get_env_init
    from ..scheduler import (machine_scope_path, read_environment,
                             write_environment)
    from ..diagnostics import probe_this_machine
    from ..scheduler.record import record_written_later, why_unread
    # Its own directory: a public function that worked only after another one
    # had made it is a trap (`_ensure_root`).
    _ensure_root()
    path = machine_scope_path()
    if path.exists():
        before = read_environment(path)
        if before is None:
            # THERE AND NOT READ -- an older molbuilder's among them: said
            # as that, with the probe that writes it again; a later
            # molbuilder's in its words alone, whose way on is that
            # molbuilder (`job-contracts.md` § 6.1).
            if record_written_later(path):
                return Step(path, "kept",
                            f"does not read -- {why_unread(path)}")
            return Step(path, "kept", (
                f"does not read -- {why_unread(path)}; `{probe_command()}` "
                f"writes it again"))
        said = (before.env_init or {}).get("activation")
        now_said = get_env_init().get("activation")
        if said and now_said and said != now_said:
            # THE FILE CHANGED UNDER THE RECORD prep reads: said, with the
            # probe that copies it (`configuration.md` § 4).
            return Step(path, "kept", (
                f'carries activation "{said}"; molbuilder.json now says '
                f'"{now_said}" -- `{probe_command()}` copies it (prep reads '
                f'this record)'))
        return Step(path, "kept", (
            f'activation "{said}"; re-probe with `{probe_command()}` when '
            f'the machine changes' if said else
            f"carries NO activation -- `{probe_command()}` copies env_init "
            f"into it"))
    # THE PROBE `jobset probe --write` TAKES (`diagnostics.probe_this_machine`),
    # stamped now.
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    env, notes, _summary = probe_this_machine(get_env_init(), now_iso=now,
                                              user=getpass.getuser())
    write_environment(env, path)
    sg = getattr(env, "env_init", None) or {}
    note = "probed this machine"
    if env.domains:
        note += f"; {len(env.domains)} queue(s)"
    # WHAT THE QUEUE PROBE COULD NOT MEASURE is said here as `jobset probe`
    # says it -- a measurement that quietly did not happen is the defect
    # those notes exist for.
    for n in notes:
        note += f"; {n.rstrip('.')}"
    if sg.get("activation"):
        note += f'; carries activation "{sg["activation"]}"'
    else:
        note += "; carries NO activation -- prep for this machine will refuse"
    return Step(path, "created", note)


def _preamble_note(activation: str, preamble: Optional[str]) -> str:
    """What the recorded preamble means for the activation beside it -- said
    at install, where it can still be fixed, rather than by a job failing on
    its activation line."""
    if preamble:
        return f"preamble {preamble!r}"
    from ..runtime_config import activation_form
    form = activation_form(activation)
    if form is not None and form.needs_hook:
        # A shell function a non-interactive shell has never defined, so no
        # preamble here means a wrapper that will fail inside the job.
        return (f"no preamble -- `{activation}` needs conda's hook "
                f"sourced in a non-interactive shell, and none was found")
    # A form that needs no hook: the absence is the correct state and must
    # not be reported as a miss.
    return f"no preamble ({activation} needs none)"


def init_config(activation: str,
                preamble: Optional[str] = None,
                probe: bool = True,
                projects: Optional[Path] = None, *,
                typed: "frozenset" = frozenset()) -> List[Step]:
    """Seed the whole directory, then, last, the projects tree's own folders
    in the tree it answers: its pseudopotential library
    (:func:`_library_steps`) and molbuilder's example notebooks
    (:func:`_examples_steps`, the door `molbuilder examples` asks) -- each
    never fatal.  Idempotent; returns what it did.

    ``activation`` and ``preamble`` go into ``molbuilder.json``'s
    ``env_init``, and the record the probe writes carries a copy
    (`configuration.md` § 4).  ``probe=False`` writes no record: `jobset probe
    --write` makes it later, copying the same answer.

    ``projects`` writes ``paths.projects``.  ``None`` leaves the section empty
    and the default applies -- which is the right answer on a workstation and
    the wrong one on a cluster home with a quota, so the CLI ASKS rather than
    assuming either (user, 2026-09-12).  Declared, never detected: the same
    rule ``activation`` follows, for the same reason.
    """
    # THE BLOCKERS FIRST.  `seeding_blockers()` holds the exact sentence for an
    # unwritable config root -- and `bootstrap` prints `init-config` as the
    # remedy -- so this function answers that condition with it, never with a
    # raw `PermissionError` traceback from `mkdir`.
    blockers = seeding_blockers()
    if blockers:
        raise RuntimeError("\n".join(blockers))

    steps = list(ensure_dirs())
    steps.append(seed_machine_config(activation, preamble, projects,
                                     typed=typed))
    if probe:
        steps.append(seed_environment_record())
    steps.extend(_library_steps())
    steps.extend(_examples_steps())
    return steps


def _library_steps() -> List[Step]:
    """THE PROJECTS TREE'S OWN PSEUDOPOTENTIAL LIBRARY, made in the tree the
    config now answers (`projects.make_library`; `job-contracts.md` § 2.5):
    a folder at the tree's root no sidebar makes, so installation does.
    NEVER FATAL, as the examples' step: a tree that cannot be written is this
    step's own line, naming the command that makes it once it can."""
    from ..projects import library_dir, make_library
    try:
        readme, action = make_library()
    except OSError as exc:
        return [Step(library_dir(), "not written",
                     f"the projects tree's pseudopotential library could not "
                     f"be made ({exc.strerror or exc}) -- "
                     f"`{as_typed('envs', 'init-config')}` makes it once it "
                     f"can")]
    return [Step(readme, action,
                 "the projects tree's pseudopotential library -- put one set "
                 "of .psml files here")]


def _examples_steps() -> List[Step]:
    """MOLBUILDER'S EXAMPLE NOTEBOOKS, the seeding's last step, into the
    projects tree the config now answers -- the one door `molbuilder
    examples` asks (`projects.write_examples`;
    `execution/job-contracts.md` § 2.5).
    NEVER FATAL (`configuration.md` § 3.2): a tree that cannot be written is
    this step's own line, naming the command that writes them once it can,
    and everything seeded before it stays."""
    from ..projects import examples_dir, write_examples
    try:
        return [Step(done.path, done.action,
                     f"molbuilder's example notebook, {done.said}")
                for done in write_examples()]
    except OSError as exc:
        return [Step(examples_dir(), "not written",
                     f"molbuilder's example notebooks could not be written "
                     f"into the projects tree ({exc.strerror or exc}) -- "
                     f"`{as_typed('examples')}` writes them once it can")]
