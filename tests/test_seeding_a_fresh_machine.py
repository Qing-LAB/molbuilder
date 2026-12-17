"""A machine that has never run molbuilder can be made to work by one command.

`execution/running-a-job.md` § 5.2 names the failure these tests are about:

    `activation` ... has **no default**: a target whose record carries none
    is refused at prep ... On a fresh install that would bite a workstation
    first.

Nothing created the config directory or this machine's record, so that was
the state every new machine started in.  ``molbuilder envs init-config`` --
run at the end of ``bootstrap`` -- is what ends it: it asks the activation and
writes it into ``molbuilder.json`` as ``env_init`` -- the one fact that file
keeps about this machine (`configuration.md` § 4) -- and seeds this machine's
record through the probe, which copies it there.

**These drive the API and assert the OUTCOME.**  Not one of them reads the
source of anything: the question is always *what does the program do now that
it did not do before*, asked through the same doors the wrapper generator and
the probe use.  A test that grepped ``initconfig.py`` for a string would pass
just as happily against a module that wrote its file to the wrong directory.
"""
from __future__ import annotations

import json
import stat

import pytest

from molbuilder.envs import initconfig
from molbuilder.runtime_config import ACTIVATION_FORMS, CONFIG_FILENAME
from support.road import molbuilder


def _the_gate():
    """What prep asks of this machine's record before it renders a wrapper
    (`jobset.machine.require_activation`) -- the record read the way every
    prep reads it.  Returns the record."""
    from molbuilder.jobset.machine import require_activation
    from molbuilder.scheduler import machine_for
    env = machine_for()
    require_activation(None, env)
    return env


@pytest.fixture
def fresh(tmp_path, monkeypatch, isolated_projects_root):
    """A machine that has never run molbuilder -- returns its config dir.

    Isolated by ``XDG_CONFIG_HOME``, which the suite-wide
    ``each_test_has_folders_of_its_own`` fixture deliberately leaves working
    (it clears the ``MOLBUILDER_CONFIG_DIR`` override rather than pinning it,
    so a test's own arrangement still decides) -- and its projects tree a
    tree of the test's own (``isolated_projects_root``), where the seeding
    writes molbuilder's example notebooks (`ops/installation.md` § 2.1).
    """
    root = tmp_path / "xdg"
    root.mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(root))
    from molbuilder.config_dir import config_dir
    where = config_dir()
    assert not where.exists(), "the fixture must start from nothing"
    return where


# ══ THE SYMPTOM THE CONTRACT NAMES ═════════════════════════════════════════

def test_a_fresh_machine_has_no_record_to_prep_against(fresh):
    """The baseline.  Without this failing first, nothing below means anything:
    a machine that never ran molbuilder has no record, so every prep refuses
    at its first step, naming the probe (`jobset/prep.py::_no_record`)."""
    from molbuilder.scheduler import machine_for
    assert machine_for() is None


@pytest.mark.parametrize("activation", sorted(ACTIVATION_FORMS))
def test_seeding_removes_the_refusal(fresh, activation):
    """The outcome, asked through the gate every prep goes through: the
    record this machine is read by carries the activation asked for -- a
    pass here is a wrapper rendering, not a file merely existing on disk.
    """
    initconfig.init_config(activation, probe=True)
    assert _the_gate().env_init["activation"] == activation


def test_the_seeded_file_is_read_by_the_real_reader(fresh):
    """A seeded file that the validator refuses is worse than no file.

    ``molbuilder.json`` REFUSES unknown top-level keys, and the guidance this
    file carries is written as ``_``-prefixed comment keys.  This is the test
    that those two facts agree -- the read goes through the server's own
    reader -- and that the answers asked at install reach the record whole.
    """
    from molbuilder.runtime_config import read_config
    initconfig.init_config("conda activate", preamble="module load mamba",
                           probe=True)
    read_config()            # refuses -> raises
    assert _the_gate().env_init == {
        "activation": "conda activate", "preamble": "module load mamba"}


def test_seeding_writes_molbuilders_examples_into_the_projects_tree(
        fresh, isolated_projects_root):
    """`ops/installation.md` § 2.1, `execution/project-layout.md` § 2.6 (the
    user, 2026-11-27: "all installation will cleanly put the correct version
    there"): `envs init-config` -- the seeding `bootstrap` runs -- writes
    every example notebook molbuilder ships into the projects tree's
    `notebooks/examples/`, as shipped, and says each, by the one door
    `molbuilder examples` asks.  THE SILENT FAILURE: an installed machine
    whose Jupyter tab opens on no example, or on one an older molbuilder
    wrote."""
    from molbuilder import data_dir
    shipped = sorted((data_dir() / "examples").glob("*.ipynb"))
    assert shipped, "molbuilder ships no example notebook"
    r = molbuilder("envs", "init-config", "--no-probe", "--yes")
    assert r.exit_code == 0, r.output
    examples = isolated_projects_root / "notebooks" / "examples"
    for source in shipped:
        assert (examples / source.name).read_bytes() == source.read_bytes()
        assert str(examples / source.name) in r.output, r.output


def test_seeding_makes_the_trees_pseudopotential_library(
        fresh, isolated_projects_root):
    """`job-contracts.md` § 2.5, `configuration.md` § 3.2 (the user,
    2026-12-16: "install-env bootstrap did not create the pseudopotential
    directory under project, and our principle forbid user to create
    directory at the projects root dir"): `envs init-config` -- the seeding
    `bootstrap` runs -- makes the tree's own library, the folder a SIESTA
    calculation's Pseudopotential directory `pseudopotential` names, with a
    README saying what goes there; seeding again keeps it, and the files a
    person put there.  THE SILENT FAILURE: an installed machine whose every
    SIESTA calculation is told to put its pseudopotentials into a folder
    that is not there, and that no page can make."""
    from molbuilder.pseudos import CONVENTIONAL_LIBRARY, resolve_psml_lib
    r = molbuilder("envs", "init-config", "--no-probe", "--yes")
    assert r.exit_code == 0, r.output
    library = resolve_psml_lib(CONVENTIONAL_LIBRARY)
    assert library.is_dir(), r.output
    assert library.parent == isolated_projects_root.resolve(), library
    readme = library / "README.md"
    assert "`.psml`" in readme.read_text() and str(readme) in r.output, (
        r.output)
    mine = library / "H.psml"
    mine.write_text("<psml/>")
    again = molbuilder("envs", "init-config", "--no-probe", "--yes")
    assert again.exit_code == 0, again.output
    assert mine.read_text() == "<psml/>"
    assert sorted(p.name for p in library.iterdir()) == ["H.psml",
                                                         "README.md"]


def test_a_tree_that_cannot_be_written_is_said_and_the_seeding_finishes(
        fresh, tmp_path, monkeypatch):
    """`execution/project-layout.md` § 2.6, `configuration.md` § 3.2: the
    tree's own folders are the seeding's last steps and never fatal -- a
    declared tree under a folder that cannot be written (0555) leaves
    `molbuilder.json` and this machine's record written, the library's line
    saying it could not be made and naming `envs init-config`, the
    examples' saying the tree could not be written and naming `molbuilder
    examples`, and the command finishing.  THE SILENT FAILURE: an installation stopped -- its record
    never probed -- by a projects tree it could not write into."""
    from molbuilder.projects import PROJECTS_ROOT_ENV
    from molbuilder.runtime_config import machine_config_path
    from molbuilder.scheduler import machine_scope_path
    monkeypatch.delenv(PROJECTS_ROOT_ENV)
    shut = tmp_path / "shut"
    shut.mkdir()
    shut.chmod(0o555)
    try:
        r = molbuilder("envs", "init-config", "--projects",
                       shut / "projects", "--yes")
    finally:
        shut.chmod(0o755)
    assert r.exit_code == 0, (r.output, r.exception)
    assert machine_config_path().is_file() and machine_scope_path().is_file()
    lines = r.output.splitlines()
    said = [i for i, line in enumerate(lines) if "could not be" in line]
    # EACH OF THE TREE'S OWN FOLDERS SAYS SO, naming what makes it later.
    assert any("pseudopotential library" in lines[i]
               and "init-config" in lines[i] for i in said), r.output
    assert any("examples" in lines[i] for i in said), r.output
    # THE LAST STEP: said after this machine's record, which it never stops.
    record = [i for i, line in enumerate(lines)
              if str(machine_scope_path()) in line]
    assert record and record[-1] < said[0], r.output
    assert not (shut / "projects").exists()


# ══ IT NEVER OVERWRITES ════════════════════════════════════════════════════

def test_seeding_twice_changes_nothing(fresh):
    """Idempotent, so ``bootstrap`` may call it unconditionally."""
    initconfig.init_config("conda activate", probe=True)
    before = {p: p.read_bytes() for p in sorted(fresh.rglob("*")) if p.is_file()}
    assert before, "the first run must have written something"

    steps = initconfig.init_config("source activate", probe=True)
    assert [s.action for s in steps] == ["kept"] * len(steps)
    after = {p: p.read_bytes() for p in sorted(fresh.rglob("*")) if p.is_file()}
    assert after == before


def test_a_config_that_does_not_read_is_said_and_left_as_it_is(fresh,
                                                                capsys):
    """`configuration.md` § 3.2: "a file that does not read is said first,
    nothing asked or written to it" -- one written before a section was
    retired, said in its reader's own words, by the command a person runs.
    """
    from molbuilder.cli import main
    fresh.mkdir(parents=True)
    mine = fresh / CONFIG_FILENAME
    mine.write_text('{"execution": {"mode": "direct"}}')
    original = mine.read_bytes()

    with pytest.raises(SystemExit) as stopped:
        main(["envs", "init-config", "--no-probe", "--yes"])

    said = capsys.readouterr().err
    assert stopped.value.code == 2, said
    assert "'execution' is now 'launch'" in said, said
    assert mine.read_bytes() == original

#: (what is in the person's file, what is typed on the command line, what
#: the file then holds): `configuration.md` § 3.2 -- a value typed replaces
#: its one key; a file with no activation gains it, its own preamble kept.
TYPED_ROWS = [
    # It asked and dropped the answer until 2026-10-02 (W54 R17).
    ("no env_init, an activation typed", {},
     ["--activation", "source activate"],
     {"env_init": {"activation": "source activate"}}),
    ("a declared activation, another typed",
     {"env_init": {"activation": "conda activate",
                   "preamble": "module load mamba/2.6.2"}},
     ["--activation", "source activate"],
     {"env_init": {"activation": "source activate",
                   "preamble": "module load mamba/2.6.2"}}),
    ("a declared activation, a projects tree typed",
     {"env_init": {"activation": "source activate"}},
     ["--projects", "/scratch/someone/projects"],
     {"env_init": {"activation": "source activate"},
      "paths": {"projects": "/scratch/someone/projects"}}),
    ("no activation, a hand-written preamble",
     {"env_init": {"preamble": "module load mamba/2.6.2"}},
     ["--activation", "conda activate"],
     {"env_init": {"activation": "conda activate",
                   "preamble": "module load mamba/2.6.2"}}),
]


@pytest.mark.parametrize("what, mine, typed, holds", TYPED_ROWS,
                         ids=[r[0] for r in TYPED_ROWS])
def test_a_value_typed_replaces_its_one_key_and_nothing_else(
        fresh, what, mine, typed, holds):
    """`configuration.md` § 3.2: "a value you type on the command line,
    `--activation` or `--projects`, ... replaces its one key in your file",
    said as what it was and what it is now; "a question your
    `molbuilder.json` does not answer ... gains the answer given"; "a
    preamble your file states stays" -- through ``init-config``, as the
    installation chapter shows it.

    THE SILENT FAILURE: an override typed and reported "left as it is"; a
    `module load` preamble replaced by conda's hook, unsaid."""
    fresh.mkdir(parents=True)
    (fresh / CONFIG_FILENAME).write_text(json.dumps(
        {**mine, "launch": {"mode": "direct"}}))
    result = molbuilder("envs", "init-config", *typed, "--no-probe", "--yes")
    assert result.exit_code == 0, result.output
    doc = json.loads((fresh / CONFIG_FILENAME).read_text())
    for key, value in holds.items():
        assert doc[key] == value, (key, doc)
    assert doc["launch"] == {"mode": "direct"}, doc
    assert " was " in result.output and ", now " in result.output, result.output


#: (the file's env_init, the preamble the installer found -- conda's hook --
#: what the file then holds, what the step says): the seeding as the
#: command hands it the hook it found or none, through its one door.
_HOOK = "source /opt/conda/etc/profile.d/conda.sh"
PREAMBLE_ROWS = [
    ("the hook found, the file stating none",
     {"activation": "source activate"}, _HOOK,
     {"activation": "conda activate", "preamble": _HOOK}, f"preamble {_HOOK!r}"),
    ("no hook found, the file stating none",
     {"activation": "source activate"}, None,
     {"activation": "conda activate"}, "needs conda's hook"),
    ("the hook found, the file stating its own",
     {"preamble": "module load mamba/2.6.2"}, _HOOK,
     {"activation": "conda activate", "preamble": "module load mamba/2.6.2"},
     "env_init.activation was unset"),
]


@pytest.mark.parametrize("what, mine, found, holds, says", PREAMBLE_ROWS,
                         ids=[r[0] for r in PREAMBLE_ROWS])
def test_an_activation_written_says_its_preamble(fresh, what, mine, found,
                                                 holds, says):
    """`configuration.md` § 3.2: "an activation written into a file that
    states no preamble brings the preamble found (conda's hook, for `conda
    activate`), or the note that none was; a preamble your file states
    stays".

    THE SILENT FAILURE: `conda activate` typed over `source activate` in a
    file with no preamble, said only as the change -- and every job then
    dies on its activation line, where a non-interactive shell has no
    `conda activate`; or a `module load` preamble replaced by the hook."""
    fresh.mkdir(parents=True)
    (fresh / CONFIG_FILENAME).write_text(json.dumps({"env_init": mine}))
    step, = [s for s in initconfig.init_config(
        "conda activate", found, probe=False,
        typed=frozenset({"activation"})) if s.path.name == CONFIG_FILENAME]
    env_init = json.loads((fresh / CONFIG_FILENAME).read_text())["env_init"]
    assert env_init == holds, env_init
    assert says in step.note, step.note


def test_a_typed_projects_tree_is_checked_as_on_a_fresh_file(fresh):
    """`projects.named_projects`: the installer's answer is checked "before
    it is written" -- into an existing file as into a fresh one.

    THE SILENT FAILURE: `--projects /scratch/me/calcs` written into an
    existing file, said as done -- and every later command refusing the
    file."""
    from molbuilder.runtime_config import RuntimeConfigError
    fresh.mkdir(parents=True)
    mine = fresh / CONFIG_FILENAME
    mine.write_text(json.dumps({"env_init": {"activation": "source activate"}}))
    before = mine.read_bytes()
    result = molbuilder("envs", "init-config", "--projects", "/scratch/me/calcs",
                        "--no-probe", "--yes")
    assert isinstance(result.exception, RuntimeConfigError), result.output
    assert "a folder called 'calcs'" in str(result.exception)
    assert mine.read_bytes() == before


#: (what the file says, the --projects typed, whether bootstrap warns before
#: its installs that the seeding at the end cannot go through): with no
#: terminal and no --yes.
WARN_ROWS = [
    ("a fresh machine", None, None, "the install-time questions"),
    ("a file that answers both",
     {"env_init": {"activation": "source activate"},
      "paths": {"projects": "/scratch/someone/projects"}}, None, None),
    ("a tree typed that is not named projects",
     {"env_init": {"activation": "source activate"},
      "paths": {"projects": "/scratch/someone/projects"}},
     "/scratch/me/calcs", "a folder called 'calcs'"),
]


@pytest.mark.parametrize("what, mine, projects, says", WARN_ROWS,
                         ids=[r[0] for r in WARN_ROWS])
def test_bootstrap_says_up_front_what_the_seeding_will_need(
        fresh, monkeypatch, capsys, what, mine, projects, says):
    """`configuration.md` § 3.2 (the user, 2026-09-12): the seeding's
    preconditions are said at the start of `bootstrap`, before its
    installs -- the questions it will ask, and a tree typed that it will
    refuse; nothing, where it will ask nothing.

    THE SILENT FAILURE: forty minutes of installs, then the seeding
    refusing; or a warning about questions the file already answers."""
    from molbuilder.envs import _cli
    if mine is not None:
        fresh.mkdir(parents=True)
        (fresh / CONFIG_FILENAME).write_text(json.dumps(mine))
    monkeypatch.setattr(_cli._hints, "stdin_can_answer", lambda: False)
    warned = _cli._warn_about_seeding_now(False, projects)
    said = capsys.readouterr().err
    assert warned is (says is not None), said
    if says:
        assert says in said, said


def test_what_the_file_says_is_not_asked_again(fresh, tmp_path, monkeypatch):
    """`configuration.md` § 3.2: "Nothing a file already declares is asked
    again" -- run with no terminal answer and no --yes, as a re-run is; the
    tree is still said.  The tree the file declares answers where the tree
    is (no `$MOLBUILDER_PROJECTS`), so molbuilder's examples land in it
    (`installation.md` § 2.1).

    THE SILENT FAILURE: a re-run asking what the file states, its answer
    then dropped -- and under a batch step, the question aborting it."""
    from molbuilder.projects import PROJECTS_ROOT_ENV
    monkeypatch.delenv(PROJECTS_ROOT_ENV)
    declared = tmp_path / "scratch" / "projects"
    fresh.mkdir(parents=True)
    (fresh / CONFIG_FILENAME).write_text(json.dumps(
        {"env_init": {"activation": "source activate"},
         "paths": {"projects": str(declared)}}))
    result = molbuilder("envs", "init-config", "--no-probe", input="")
    assert result.exit_code == 0, result.output
    assert f"projects  {declared}" in result.output, result.output


# ══ WHAT IT WRITES, AND WHAT IT REFUSES TO WRITE ═══════════════════════════

def test_no_probe_seeds_the_config_without_a_record(fresh):
    """``--no-probe`` writes the config and no record (`jobset probe --write`
    makes it later)."""
    initconfig.init_config("conda activate", probe=False)
    assert (fresh / CONFIG_FILENAME).is_file()
    from molbuilder.scheduler import machine_scope_path, environments_dir
    assert not machine_scope_path().exists()
    assert environments_dir().is_dir()


def test_the_directory_and_the_config_are_not_world_readable(fresh):
    """It sits beside the session key and the OAuth secret."""
    initconfig.init_config("conda activate", probe=False)
    assert stat.S_IMODE(fresh.stat().st_mode) == 0o700
    assert stat.S_IMODE((fresh / CONFIG_FILENAME).stat().st_mode) == 0o600


def test_an_unwritable_root_is_refused_with_the_sentence_that_names_the_fix(
        tmp_path, monkeypatch):
    """D1 -- the *"a remedy the program prints that it then refuses to run"*
    class, from the inside.

    `bootstrap` prints `init-config` as the remedy, and `seeding_blockers()`
    has held the exact sentence for an unwritable config root since it was
    written -- while `init_config` answered the same condition with a raw
    `PermissionError` traceback out of `mkdir`, which names a system call
    rather than the thing to change.
    """

    parent = tmp_path / "readonly"
    parent.mkdir()
    parent.chmod(0o500)
    monkeypatch.setenv("MOLBUILDER_CONFIG_DIR", str(parent / "cfg"))

    with pytest.raises(RuntimeError) as excinfo:
        initconfig.init_config("conda activate", probe=False)

    message = str(excinfo.value)
    assert "not writable" in message, message
    assert "MOLBUILDER_CONFIG_DIR" in message, (
        "the refusal must name the way out", message)
    assert not (parent / "cfg").exists(), "it wrote despite refusing"
    parent.chmod(0o700)          # so tmp_path can be cleaned up


def test_a_preamble_is_never_written_for_a_hook_that_is_not_there(tmp_path):
    """Checked on disk, not derived and hoped for.

    A preamble naming a file that does not exist fails later, on the cluster,
    inside a job -- which is strictly worse than no preamble at all.
    micromamba ships no ``conda.sh``, so this is a real installation, not a
    hypothetical one.
    """
    assert initconfig.conda_hook(None) is None
    assert initconfig.conda_hook(str(tmp_path / "bin" / "micromamba")) is None

    root = tmp_path / "conda"
    hook = root / "etc" / "profile.d" / "conda.sh"
    hook.parent.mkdir(parents=True)
    hook.touch()
    assert initconfig.conda_hook(
        str(_manager_answering(tmp_path / "conda" / "bin" / "conda", root))
    ) == f"source {hook}"


def test_the_root_is_the_manager_s_ANSWER_not_its_binary_s_grandparent(tmp_path):
    """`installation.md` M2, and ASU Sol is the case.

    The root used to be `Path(conda_binary).resolve().parent.parent`, which
    happens to be right for ``<root>/bin/conda`` and ``<root>/condabin/conda``
    and is wrong for everything else -- a distro ``/usr/bin/conda`` derives
    ``/usr``, and the manager a cluster module puts on PATH is a shell WRAPPER
    whose own location says nothing about where the installation is.  The value
    this computes is written into the user's `molbuilder.json`, so the guess does
    not fail here: it fails in a job, on a cluster, weeks later.

    Here the wrapper and the installation are deliberately in different places,
    which is what a derivation cannot see and an answer can.
    """
    installation = tmp_path / "packages" / "apps" / "mamba" / "2.6.2"
    hook = installation / "etc" / "profile.d" / "conda.sh"
    hook.parent.mkdir(parents=True)
    hook.touch()
    wrapper = _manager_answering(tmp_path / "usr" / "local" / "bin" / "mamba",
                                installation)

    assert initconfig.conda_hook(str(wrapper)) == f"source {hook}", (
        "the hook was looked for beside the wrapper instead of inside the "
        "installation the manager names")


def _manager_answering(path, root_prefix):
    """A manager binary that answers `info --json` with `root_prefix`, which is
    the only thing `conda_hook` asks it."""
    import json
    import stat as _stat
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"root_prefix": str(root_prefix)})
    path.write_text("#!/bin/sh\necho '" + payload + "'\n")
    path.chmod(path.stat().st_mode | _stat.S_IXUSR)
    return path


def test_source_activate_carries_no_conda_hook_preamble(fresh):
    """``source activate`` is a script on PATH; it needs no hook sourced.

    Driven through the CLI's own decision, because that is where the pairing
    lives -- a preamble offered alongside the recommendation must be dropped
    when the person picks the other form.
    """
    result = molbuilder("envs", "init-config", "--activation",
                        "source activate", "--yes")

    assert result.exit_code == 0, result.output
    assert _the_gate().env_init == {"activation": "source activate"}


# ══ THE WARNING THAT COULD NOT FIRE ════════════════════════════════════════

def test_a_machine_declaring_no_activation_is_warned(fresh, monkeypatch):
    """`diagnostics.local_facts` returns the note whenever no activation was
    declared -- and NOT only when there is nothing else either.

    It used to be gated on the env list being empty as well, which is a fact
    it has nothing to do with: every machine that can run a calculation has
    conda envs, so the warning was suppressed on exactly the machines it was
    written for.  Then the probe assigned it to a variable nothing read.
    """
    from molbuilder import diagnostics
    from molbuilder.scheduler import resolve_environment
    from support.machines import snapshot

    monkeypatch.setattr(diagnostics, "get_capabilities",
                        lambda: snapshot("molbuilder", manager="/x/bin/conda",
                                         manager_source="test"))

    env, notes = diagnostics.local_facts(resolve_environment())

    assert env.conda_envs == ["molbuilder"], "the envs still travel"
    assert any("states no `env_init.activation`" in n for n in notes), notes


def test_source_activate_is_not_reported_as_a_missing_hook(fresh):
    """The absence of a preamble is correct for ``source activate``.

    It was reported as *"no conda.sh hook found to source"* -- on machines
    that had one and simply did not need it.  A note that states a false
    reason is worse than no note: it sends someone to look for a file that is
    already there.  Said on the step that declares the activation, this
    machine's molbuilder.json (`configuration.md` § 4).
    """
    step = _the_config_step(initconfig.init_config("source activate"))
    assert '"source activate"' in step.note, step.note
    assert "found" not in step.note and "hook" not in step.note, step.note


def test_conda_activate_without_a_hook_says_what_will_break(fresh):
    """The same absence IS worth flagging for the other form: `conda
    activate` is a shell function a non-interactive shell has never
    defined, so no preamble means a wrapper that fails inside the job."""
    step = _the_config_step(initconfig.init_config("conda activate"))
    assert "needs conda's hook" in step.note, step.note


def _the_config_step(steps):
    """The step that wrote this machine's molbuilder.json -- where the
    activation is declared, so where what is said about it is said."""
    from molbuilder.runtime_config import machine_config_path
    return next(s for s in steps if s.path == machine_config_path())


# ══ THE SEEDED FILE MUST NOT BLOCK THE SIGN-IN WIZARD ══════════════════════
#
# Seeding `molbuilder.json` at install time put a file where `auth-setup` had
# always found none.  Its early guard refused any existing file -- so the one
# change meant to make a fresh machine work would have stopped the sign-in
# wizard on every fresh machine.  These two are the pair: the wizard runs, and
# what it is actually guarding still gets guarded.

def test_the_seeded_template_loads_and_names_every_section(fresh):
    """The template must be a LOADABLE file, not a commented-out example.

    The point of seeding every section as an empty stub is that a person fills
    one in rather than inventing the key name.  That only works if the file
    with all the stubs present actually reads -- and one section cannot be a
    stub: an empty `auth` is REFUSED ("must be a non-empty list of provider
    entries"), which is why it is comment-only.
    """
    from molbuilder.runtime_config import read_config
    initconfig.init_config("conda activate", probe=False)
    cfg = read_config()      # refuses -> raises
    doc = json.loads((fresh / CONFIG_FILENAME).read_text())

    assert "auth" not in doc, (
        "an empty `auth` is refused, so it must be comment-only")
    # Every other live section is present for someone to fill in.
    for section in ("launch", "paths", "tls", "admin", "rate_limit", "envs",
                    "checkpoint"):
        assert section in doc, f"{section} should be a fillable stub"
    # ...and no retired one: each is refused by name (`configuration.md`
    # § 4), and the activation is `env_init`'s.
    for retired in ("execution", "script_generation", "scheduler"):
        assert retired not in doc and retired not in cfg, retired


def test_a_declared_projects_root_is_written_and_reported(fresh, tmp_path,
                                                         monkeypatch):
    """`paths.projects` is written when declared, and the resolver then names
    the config as its source -- which is what every surface prints; no
    `$MOLBUILDER_PROJECTS` answering before it."""
    from molbuilder.projects import PROJECTS_ROOT_ENV, projects_root_with_source
    monkeypatch.delenv(PROJECTS_ROOT_ENV)
    declared = tmp_path / "scratch" / "projects"
    initconfig.init_config("conda activate", probe=False, projects=declared)

    doc = json.loads((fresh / CONFIG_FILENAME).read_text())
    assert doc["paths"]["projects"] == str(declared)
    resolved = projects_root_with_source()
    assert resolved.path == declared
    assert "paths.projects" in resolved.source, (
        f"the source must name the config, not just the path: {resolved}")


def test_no_declared_projects_root_leaves_the_default_and_says_so(
        fresh, monkeypatch):
    """The default is the right answer on a workstation -- but the source must
    say it IS the default, so nobody has to believe it.  The whole seeding,
    its examples written into the test's own tree (`$MOLBUILDER_PROJECTS`,
    `fresh`'s): `paths` left empty; then, that override gone, the resolver
    names the default -- the developer's own tree, which no test writes."""
    from molbuilder.projects import PROJECTS_ROOT_ENV, projects_root_with_source
    initconfig.init_config("conda activate", probe=False)

    doc = json.loads((fresh / CONFIG_FILENAME).read_text())
    assert doc["paths"] == {}, "left empty, not guessed at"
    monkeypatch.delenv(PROJECTS_ROOT_ENV)
    assert "default" in projects_root_with_source().source


def test_the_secrets_readme_mock_channels_are_a_shape_that_parses(fresh):
    """The notify examples must be the real shape, or they teach a wrong one.

    Parsed by `monitor.load_channels` itself -- the same reader the monitor
    uses -- so a drift in the channel format fails here rather than silently
    leaving a README that documents a format nothing accepts.
    """
    import json
    import re
    from molbuilder.monitor import default_notify_path, load_channels

    initconfig.init_config("conda activate", probe=False)
    from molbuilder.config_dir import secrets_dir
    readme = (secrets_dir() / "README").read_text(encoding="utf-8")
    block = re.search(r"(\{\n        \"channels\".*?\n      \})", readme, re.S)
    assert block, "the mock channel block should be in the README"
    doc = json.loads(block.group(1))
    # AT THE FILE'S ONE HOME: `fresh` is the config directory, so the
    # documented example is read exactly where a real one would be.
    default_notify_path().write_text(json.dumps(doc), encoding="utf-8")
    got = load_channels()

    assert set(got) == {"local", "team-slack", "team-discord"}, (
        f"the loader did not accept the documented shape: {sorted(got)}")
    # The two shapes differ in WHERE the credential is, which is the point
    # the README makes -- so the examples must actually differ that way.
    assert got["local"].get("key"), "a molbuilder listener signs with a key"
    assert not got["team-slack"].get("key"), (
        "Slack's credential is in the URL -- a key would misteach that")


def test_the_secrets_directory_is_tight_and_explains_itself(fresh):
    """0700, with a README that does not tell a lie.

    The README names the files that really are here, and names the FUNCTION
    each is reached through, since the whole point is that nobody builds the
    path.
    """
    from molbuilder.config_dir import secrets_dir

    initconfig.init_config("conda activate", probe=False)
    d = secrets_dir()

    assert d.is_dir()
    assert oct(d.stat().st_mode)[-3:] == "700", "it holds every credential"
    readme = (d / "README").read_text(encoding="utf-8")
    assert "0600" in readme, "the mode rule is the point"
    # Match the ROW: `secret_key` is also a substring of `secret_key_file`,
    # which the README carries in an unrelated sentence.
    for here in ("secret_key ", "google_client_secret ", "notify_keys "):
        assert here in readme, (
            f"the README has no row for {here.strip()}, so a reader opening "
            f"this directory is not told the file lives here")
    assert "../secret_key" not in readme, (
        "the `../` form said the file was one level up; it is not, and a "
        "README that still said so would be the lie this test exists to catch")
    for door in ("config_dir.session_key()", "monitor.default_notify_path()",
                 "monitor.notify_keys_path()", "config_dir.secrets_dir()"):
        assert door in readme, (
            f"the README must name {door} -- a reader who cannot see the "
            f"resolver will build the path by hand, which is the defect")


def test_environments_is_not_looser_than_its_parent(fresh):
    """It sits inside a 0700 directory holding secrets; 0775 on a child of
    that is the same mistake one level down (it was the umask default until
    2026-09-12)."""
    initconfig.init_config("conda activate", probe=False)
    assert oct((fresh / "environments").stat().st_mode)[-3:] == "700"


def test_the_sign_in_wizard_runs_on_a_seeded_config(fresh):
    """Seed, then wire up sign-in -- and keep both halves."""
    initconfig.init_config("conda activate", probe=False)

    result = molbuilder("auth-setup", "--provider", "asu", "--asurite", "someone")

    assert result.exit_code == 0, result.output
    doc = json.loads((fresh / CONFIG_FILENAME).read_text())
    assert doc["auth"]["providers"], "the wizard wrote its block"
    # THE RULE, not one key's name: the wizard preserves what the seed
    # wrote -- every key, the `_`-prefixed guidance and the sections alike.
    seeded = set(initconfig.seed_document("conda activate"))
    assert {k for k in seeded if k.startswith("_")}, (
        "the seed writes guidance keys")
    assert seeded <= set(doc), (
        f"the wizard dropped seeded keys: {sorted(seeded - set(doc))}")


def test_an_existing_auth_block_is_still_not_replaced_silently(fresh):
    """What the guard is for.  Replacing sign-in config needs --force."""
    initconfig.init_config("conda activate", probe=False)
    first = molbuilder("auth-setup", "--provider", "asu", "--asurite", "someone")
    assert first.exit_code == 0

    again = molbuilder("auth-setup", "--provider", "asu", "--asurite", "other")

    assert again.exit_code == 2
    assert "auth" in again.output
