"""THE REAL RUNS AN END-TO-END PASS MAKES, EACH ONCE (`process/testing.md`
§ 0, tier 3; plan § 5y).

A test that reads what an engine wrote is an end-to-end test, made with the
engine (user, 2026-10-08: *"when something reads the output of \\"siesta\\"
output that's an end to end by definition"*), and one pass makes each run
once: every module that reads a run asks for it here (*"it should be
integrated/merged with existing e2e tests so one run of e2e would produce all
information"*).

Each run is made down the road -- `molbuilder describe`, `prep`,
`launch` -- with the real SIESTA (`support.real_engine.live_siesta`), writes down what
every command it typed answered, and leaves the process environment as it
found it before any test reads the run: a later test in the same worker
meets the suite's tripwire, never an engine.  A test reads the run's files
and the answers written down; it types no command that needs the engine's
environment.

Each is the session fixture of its name in `tests/conftest.py`:

* :func:`layered` (``real_h2_layered``) -- an H2 optimization on the
  `publishable` ladder: `coarse` launched, a dry run of
  launching it again, launched again warm and then cold, `medium` prepared
  on it and sent by a launch that names no stage, left in the background,
  and the jobs launched from here asked twice once it ended; and the run
  script's own dry runs, on a copy of `coarse`'s prepared folder;
* :func:`one_group` (``real_h2_one_group``) -- the same H2's two stages one
  group: prepared, launched by the group, one job, waited on;
* :func:`stopped` (``real_h2_stopped``) -- the same H2, its SCF unable to
  converge in its cap: `coarse` launched and waited on until SIESTA stopped
  it, then `medium` prepared, its launch planned, and `status` asked;
* :func:`bench` (``real_h2_bench``) -- a two-trial benchmark of the same
  H2's `coarse`: one trial launched by name, then the rest by a launch of
  the benchmark under a per-trial bound;
* :func:`vibration` (``real_co2_vibration``) -- the vibration kind's one
  run in phases of the road's CO2, listed O O C with the carbon held, so its
  decks are in the engine's held-first order (`support.road.CO2`; plan
  T-CO2): its `relax` call, its `fc` call and the two stretches' five
  optical calls (`engines/vibration-siesta-run.md`), waited on;
* :func:`sweep` (``real_h2_sweep``) -- a SIESTA vibration's displacement
  sweep (:func:`swept`) on the road's H2 stated relaxed: two force-constant
  stages, each launched and waited on, the calculation summarized
  (measured 2026-11-07: 33 s);
* :func:`gpu` (``real_h2_gpu``) -- the same H2 asking this machine's GPU,
  one rank: its run script's dry runs, then the run, waited on;
* :func:`pyscf` (``real_h2_pyscf``) -- an H2 optimization on PySCF,
  stretched so it moves: `coarse` launched and waited on -- labelled ``H2``,
  or, for a module whose subject is the label, the one it gives;
  ``real_open_shell_h2_pyscf`` the same run unrestricted, its stability
  check logged before the optimization's own steps, and
  ``real_stopped_h2_pyscf`` stopped after one step, proceeding;
* :func:`water` (``real_water_vibration``), :func:`water_held`
  (``real_water_held``), :func:`water_probed` (``real_water_probed``),
  :func:`water_linear` (``real_water_linear``) -- the vibration kind on PySCF,
  on the road's water: Raman and no infrared; the oxygen held, its infrared by
  finite differences; the probe on the modes a list names; straight and stated
  relaxed, so its bends are imaginary, its hydrogens labelled;
* :func:`held_water_pyscf` (``real_held_water_pyscf``) -- H2O on PySCF, its
  oxygen held: `coarse` launched and waited on, `medium` prepared and left;
* :func:`bridged_chain_relaxed` (``real_bridged_chain``) -- a hydrogen chain
  with a two-element bridge, relaxed one step and saved as a pair, what a
  transport calculation cites;
* :func:`uneven_chain_relaxed` (``real_uneven_chain``) -- the same for a
  hydrogen chain, its leads unequal, a buffer atom past one, on a k-point mesh;
* :func:`charged_formate_relaxed` (``real_charged_formate``) -- a formate ion
  relaxed at its charge, and saved as a pair.

A module's own run is made here too: :func:`h2_vibration`, the vibration
kind on PySCF on a free H2, `test_vibration_mechanics_e2e.py`'s own fixture;
and :func:`periodic_vibration`, a SIESTA vibration of a hydrogen wire
repeating along z (:data:`WIRE_H2`), stated relaxed, its force-constant call
alone -- `test_siesta_vibration_e2e.py`'s ``periodic_h2``.

A run with one thing changed is a copy of it beside it (:func:`copy_of`).
The runs molbuilder carries for its example notebook -- made down the road
once, by `tools/make_example_runs.py`, never in a session -- are copied into
a test's own tree by :func:`carried` (`process/testing.md` § 6, the carried
runs).
A module that types a command on such a copy, or makes a run of its own,
takes the doors these runs are made by: the tree with the engine on the
road (:func:`on_the_road`, or :func:`road_at` for the tree a run was made
in), its structure (`support.road.structure_saved`) and the calculation
(`support.road.described`, the one maker, each run's card stated here; the
road's H2 optimization, :func:`h2_optimization`), each command written
down (:func:`typed`; :func:`taken`, which must succeed), and a run a launch
left in the background, waited for (:func:`left_to_end`) or stopped as its
launch said (:func:`stopped_by_its_line`).  A fixture that runs the engine
so is declared to (:func:`makes_a_real_run`), which puts every test asking
for it among the engine tests (`testing.md` § 6.1a).
"""
from __future__ import annotations

import os
import shutil
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import pytest
from molbuilder.structure import FROZEN_FOR_SPECTRUM_LABEL, FROZEN_LABEL
from support.road import (TYPED, all_written, described, molbuilder,
                          structure_saved, until)


@dataclass
class Said:
    """What one command answered: its exit code and its output."""
    exit_code: int
    output: str


@dataclass
class RealRun:
    """A calculation made on the road with the engine, and what every
    command typed on it answered, in the order typed (``said``, by a name
    the fixture gives each step).  ``files_before`` / ``files_after`` hold
    the calculation's files around the one step that must write nothing,
    ``relaunched`` them once a stage was launched again, warm and cold;
    ``jobs`` what `molbuilder jobs status` answered, by when it was asked
    (`job-system.md` § 6.0a)."""
    tree: Path
    bundle: Path
    said: Dict[str, Said] = field(default_factory=dict)
    jobs: Dict[str, object] = field(default_factory=dict)
    files_before: Dict[str, tuple] = field(default_factory=dict)
    files_after: Dict[str, tuple] = field(default_factory=dict)
    relaunched: Dict[str, tuple] = field(default_factory=dict)
    #: The finished relaxation saved as a structure pair (:func:`_relaxed_pair`).
    pair: "Path | None" = None
    #: Every version of a vibration's result as the run wrote it, oldest
    #: first (:func:`_result_kept_as_it_grows`).
    versions: "list[Path]" = field(default_factory=list)
    #: A displacement sweep's record as `summarize task` wrote it
    #: (:func:`swept`): before its second stage ran (``early``), after it
    #: (``record``), and under a tolerance (``flagged``).
    sweep: Dict[str, dict] = field(default_factory=dict)
    #: The UUID of the GPU a job was given by name (:func:`gpu`).
    gpu_uuid: "str | None" = None
    #: The run a launch left in the background, as the launch returned
    #: (:func:`left_to_end`): its ``pid``, its session (``sid``), and whether
    #: it was still this process's to wait for (``waited_here``) -- a launch
    #: that waited for it would have reaped it.
    left: Dict[str, object] = field(default_factory=dict)

    def attempt(self, stage: str, n: int = 0) -> Path:
        """Run ``n`` of ``stage`` -- its folder, by molbuilder's own
        doors (`jobset.naming.stage_home`, `paths.attempt_dir`): the
        handle every reader of the run takes, asking the run door for the
        rest (`runs.run_of`)."""
        from molbuilder.jobset.naming import stage_home
        from molbuilder.paths import attempt_dir
        from molbuilder.task import of as task_of
        task = task_of(self.bundle)
        return attempt_dir(stage_home(self.bundle, task, stage).dir, n)

    def version_where(self, holds) -> Path:
        """The first version of the run's result, as the run wrote it, whose
        JSON ``holds`` -- a state lasting long enough to be kept
        (:func:`_result_kept_as_it_grows`)."""
        import json
        for path in self.versions:
            if holds(json.loads(path.read_text(encoding="utf-8"))):
                return path
        raise AssertionError(f"none of {len(self.versions)} versions of the "
                             f"result is the state asked")

    def call(self, stage: str, phase: str, n: int = 0) -> Path:
        """The SIESTA call of ``phase`` in run ``n`` of ``stage`` -- a
        run in phases' point, its folder below the run as the kind names it
        (`siesta.vibration_phases.Call.rel`): the relaxation's, the force
        constants'."""
        from molbuilder.siesta.vibration_phases import Call
        return self.attempt(stage, n) / Call(phase, phase).rel


def stage_status(bundle, stage: str):
    """THE STAGE AS `jobset status` READS IT -- the one status door every
    surface asks (`jobset.runstatus.jobset_status`: the status verb, Task
    setup's ladder), asked of the calculation's folder: its newest run
    (``attempt``) and every run (``attempts``), its launch record, what the
    run gathered (``gathered``, ``<file> <- <run>`` each) and what it is a
    copy of (``copied_from``), and each point -- ``frame``, ``bias_v``,
    ``folder`` below the stage, ``state``, ``done``, ``started_from``,
    ``took``, ``copied_from``.  A test reads a run's records here, or, for a
    run older than the newest, through the Results tab's folder door
    (`runs.folder_answer`) -- never from its marker files."""
    import dataclasses
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.continuation import with_starts
    from molbuilder.jobset.runstatus import jobset_status
    calc = open_calculation(bundle)
    said = next(s for s in jobset_status(calc).stages if s.ref.name == stage)
    # EACH POINT'S START, as `status <stage>` says it of the one stage.
    return (dataclasses.replace(said, points=with_starts(
                calc, said.got.run, said.points))
            if said.points and said.launch else said)


def point_row(status, bias_v: float, frame=None) -> dict:
    """``status``'s point at ``bias_v`` on ``frame`` -- the frame matched as
    the status door states it, ``None`` for one structure."""
    return next(p for p in status.points
                if p["bias_v"] == bias_v and p["frame"] == frame)


def makes_a_real_run(scope: str, *needs: str):
    """Declares a fixture that makes a real run -- each of the session's in
    `conftest.py`, and a module's own made down this road -- and what its
    run needs of the machine (`support.tooling.NEEDS`: the envs it runs in,
    the GPU): a test asking for it, directly or through another fixture,
    runs an engine, and is skipped where a need is unmet, before any of its
    fixtures is set up; the collection hook marks it so (`testing.md` § 3,
    § 6.1a rule 2)."""
    from support.tooling import known
    stated = known(needs)

    def declared(fixture_function):
        fixture_function.needs_of_its_run = stated
        return pytest.fixture(scope=scope)(fixture_function)
    return declared


def needs_of_its_run(fixture_function) -> Optional[tuple]:
    """What the run of a fixture declared by :func:`makes_a_real_run` needs
    of the machine, as declared; ``None`` for any other fixture."""
    return getattr(fixture_function, "needs_of_its_run", None)


@contextmanager
def on_the_road(tmp_path_factory, name: str, *, engine: str = "siesta"):
    """A projects tree of its own, the one door pointed at it, and the real
    ``engine`` on the road -- while the runs are made; the process
    environment as it was, after.  From a module's or the session's fixture
    alone (:func:`road_at`)."""
    with road_at(tmp_path_factory.mktemp(name), tmp_path_factory,
                 engine=engine) as tree:
        yield tree


@contextmanager
def road_at(where: Path, tmp_path_factory, *, engine: str = "siesta"):
    """The projects tree under ``where`` -- a new one, or the one a run was
    made in, for a command typed on a copy of it -- the one door pointed at
    it, and the real ``engine`` on the road (`support.real_engine.live_siesta`,
    `support.real_engine.live_pyscf`); the process environment as it was, after.

    CALLED FROM A MODULE'S OR THE SESSION'S FIXTURE, declared to make a real
    run (:func:`makes_a_real_run`), never from a test's body: a run made
    there is no declared fixture's, so its test is not among the engine
    tests and its needs are stated nowhere (`testing.md` § 3, § 6.1a)."""
    from _pytest.monkeypatch import MonkeyPatch

    from support.real_engine import live_pyscf, live_siesta
    from conftest import point_the_one_door_at
    mp = MonkeyPatch()
    try:
        tree = point_the_one_door_at(where, mp.setenv)
        live = live_siesta if engine == "siesta" else live_pyscf
        with live(tree, tmp_path_factory):
            yield tree
    finally:
        mp.undo()


def typed(run: RealRun, step: str, *words, input=None) -> Said:
    """``molbuilder jobset <words> --bundle <the calculation>``, written down
    under ``step``."""
    from support.road import jobset
    r = jobset(*words, "--bundle", run.bundle, input=input)
    said = Said(r.exit_code, r.output)
    run.said[step] = said
    return said


def taken(run: RealRun, step: str, *words) -> Said:
    """:func:`typed`, and it must succeed."""
    said = typed(run, step, *words)
    assert said.exit_code == 0, f"{step}: {said.output}"
    return said


def prepped(run: RealRun, step: str, *groups, stages=(), more=(),
            target: str = "this", at_once: bool = False,
            taken: bool = True) -> Said:
    """The road's prep step (`support.road.prep_groups`) of ``run``'s
    calculation -- each of ``groups`` (``at_once``, in one prep), or the
    groups ``stages`` are in, for this machine or ``target``, the words
    ``more`` after -- written down under ``step`` as :func:`typed` writes a
    command down; ``taken`` (the default), it must succeed."""
    from support.road import prep_groups
    r = prep_groups(run.bundle, *groups, stages=stages, more=more,
                    target=target, at_once=at_once, taken=taken)
    said = Said(r.exit_code, r.output)
    run.said[step] = said
    return said


def notified(run: RealRun, stage: str, n: int = 0) -> list:
    """The events run ``n`` of ``stage`` sent, by its record in the run's
    folder (`runrecord.read_notified`) -- a run of points is one run in its
    folder, one record for its points (`run-reports.md` § 2.4)."""
    from molbuilder.runrecord import read_notified
    return [e["event"] for e in read_notified(run.attempt(stage, n))]


def told(run: RealRun, event: str, stage: str, n: int = 0) -> list:
    """WHAT RUN ``n`` OF ``stage`` SAID AT ``event``, in order: the summary
    lines its ``notify`` verb wrote into the run's own monitor log, the
    record every event leaves whether or not a channel is set up
    (`run-reports.md` § 2.5) -- named as the run's files are
    (`monitor.WatchedRun`)."""
    from molbuilder.jobset.naming import stage_home
    from molbuilder.monitor import WatchedRun
    from molbuilder.parse.instruments.monitor import events_said
    from molbuilder.task import of as task_of
    task = task_of(run.bundle)
    names = stage_home(run.bundle, task, stage).names
    log = WatchedRun(names=names,
                     directory=run.attempt(stage, n)).path(".monitor.log")
    return events_said(log.read_text(encoding="utf-8"), event)


def _launched_here(run: RealRun) -> int:
    """The pid of the run here a launch left in the background -- its
    ledger's ``launched`` line (`job-system.md` § 6.0)."""
    from molbuilder.jobset import ledger
    return next(e["pid"] for e in reversed(ledger.read(run.bundle))
                if e["decision"] == "launched" and e.get("background"))


def stopped_by_its_line(run: RealRun, step: str, launched: Said) -> None:
    """A run here a launch left in the background, stopped as that launch
    said to stop it -- its *to stop it:* line, typed at a terminal and its
    question answered yes, written down under ``step`` -- then waited for
    until no process of its group is left: the run script, the engine and
    the monitor, whose closing record is the stop's last word
    (`job-system.md` § 6.0, § 6.0a)."""
    import shlex
    line = next(ln.split("to stop it:", 1)[1].strip()
                for ln in launched.output.splitlines() if "to stop it:" in ln)
    program = shlex.split(TYPED)
    words = shlex.split(line)
    assert words[:len(program)] == program, line
    said = _at_a_terminal(words[len(program):], "y")
    run.said[step] = said
    assert said.exit_code == 0, f"{step}: {said.output}"
    pid = _launched_here(run)
    left_to_end(run)

    def gone() -> bool:
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return True
        return False
    until(gone, within=120, what=f"{line}: its processes ended")


def left_to_end(run: RealRun) -> None:
    """A run here the launch left in the background, waited for to its end:
    the process its ledger's ``launched`` line names (`job-system.md`
    § 6.0) -- a child of this process, which the launch started.  What it
    was as the launch returned is kept in ``run.left``."""
    pid = _launched_here(run)
    run.left = {"pid": pid, "sid": None, "waited_here": False}
    try:
        run.left["sid"] = os.getsid(pid)
        os.waitpid(pid, 0)
        run.left["waited_here"] = True
    except (ChildProcessError, ProcessLookupError):
        pass        # reaped already -- by the launch, or `subprocess`'s own
                    # cleanup of an ended child: it ended


def _at_a_terminal(words, answer: str) -> Said:
    """``molbuilder <words>`` at a terminal, its question answered
    ``answer`` as a person types it: the real command in a process of its
    own, a pseudo-terminal its input (`job-system.md` § 6.0), started from
    the repository's root as every test that runs the command in its own
    process starts it -- the package is run from its source, never
    installed -- the road's settings reaching it in its environment."""
    import pty
    import sys
    lead, follow = pty.openpty()
    try:
        os.write(lead, f"{answer}\n".encode())
        done = subprocess.run(
            [sys.executable, "-m", "molbuilder.cli", *map(str, words)],
            stdin=follow, capture_output=True, text=True, timeout=3600,
            cwd=Path(__file__).resolve().parents[2])
    finally:
        os.close(follow)
        os.close(lead)
    return Said(done.returncode, done.stdout + done.stderr)


def _answered(run: RealRun, step: str, answer: str, *words) -> Said:
    """``molbuilder jobset <words> --bundle <the calculation>`` at a
    terminal, its question answered ``answer`` (:func:`_at_a_terminal`);
    written down under ``step``; it must succeed."""
    said = _at_a_terminal(["jobset", *words, "--bundle", run.bundle], answer)
    run.said[step] = said
    assert said.exit_code == 0, f"{step}: {said.output}"
    return said


def script_dry_runs(run: RealRun, prepared: Path, scratch: Path,
                    step_suffix: str = "", **given: str) -> None:
    """The run script's own dry run (`running-a-job.md` § 3.4), on a copy of
    a prepared folder so no run another test reads gains a log: as prepared,
    and with ``-np 2`` typed on it, each step's name ended by ``step_suffix``.
    The rank and thread counts the shell may carry are scrubbed, so what
    resolves is the script's own chain; ``given`` is what the job is given
    there -- its GPUs, as a scheduler gives them (``CUDA_VISIBLE_DEVICES``)."""
    from molbuilder.runfiles import ROLE_RUN_SCRIPT, find_by_role
    there = scratch / prepared.name
    shutil.copytree(prepared, there)
    script = find_by_role(there, ROLE_RUN_SCRIPT)[0]
    for step, extra in ((f"script dry run{step_suffix}", ()),
                        (f"script dry run -np 2{step_suffix}", ("-np", "2"))):
        done = subprocess.run(["bash", str(script), "--dry-run", *extra],
                              cwd=there, capture_output=True, text=True,
                              timeout=120, env=_scrubbed(**given))
        run.said[step] = Said(done.returncode, done.stdout + done.stderr)


#: What a person's shell may carry into a run of their own: the counts the
#: run script's chains read, and the GPUs a job is given.
_THE_PERSONS = ("OMP_NUM_THREADS", "MB_NP", "MOLBUILDER_USE_MPS",
                "CUDA_VISIBLE_DEVICES")


def _carried() -> tuple:
    """What a shell may carry into a run: the person's own
    (:data:`_THE_PERSONS`), and what a scheduler tells a job -- in
    molbuilder's names, which the chains read too
    (`scheduler.kinds.JOB_VARIABLES`), and in each kind's own, which a header
    maps (its ``job`` block, `scheduler.md` § 6a) -- so none reaches a dry
    run but what a step sets."""
    from molbuilder.scheduler.kinds import JOB_VARIABLES, kind, names
    return (*_THE_PERSONS, *JOB_VARIABLES,
            *(v for k in names() for v in kind(k).job.values()))


def _scrubbed(**more) -> Dict[str, str]:
    """This process's environment without what :func:`_carried` names and
    without a launch's claim -- a dry run is a person's, and starts nothing,
    so it needs none (`job-contracts.md` § 2.6) -- and ``more``."""
    from molbuilder.scheduler.kinds import LAUNCH_CLAIM_VAR
    gone = (*_carried(), LAUNCH_CLAIM_VAR)
    return {**{k: v for k, v in os.environ.items() if k not in gone},
            **more}


def _header_under_a_slurm_grant(run: RealRun, tree: Path,
                                scratch: Path) -> None:
    """THE HEADER PREP WRITES FOR A SLURM MACHINE, started as SLURM starts
    it -- ``bash <its .sbatch> --dry-run``, 2 ranks granted
    (``SLURM_NTASKS``, the variable `scheduler.md` § 6a names) -- on a copy
    of a sibling H2 prepared for ``sol``: this machine's record as a SLURM
    machine with one queue, entering its environments the same way, so the
    run script activates here.  Said under ``header dry run under a SLURM
    grant of 2 ranks``; the named record is taken away after, so no later
    prep is asked which machine it means."""
    from conftest import write_machine_record
    from molbuilder.scheduler import (Domain, machine_scope_path,
                                      read_environment)
    from support.machines import SLURM
    sol = write_machine_record(
        name="sol", scheduler=SLURM,
        env_init=read_environment(machine_scope_path()).env_init,
        domains=[Domain.from_row({
            "name": "cpu", "partition": "cpu", "qos": "public",
            "max_time": "1-00:00:00", "max_cores": 64,
            "node_types": [{"cores": 64, "nodes": 1}]})])
    try:
        bundle = h2_optimization(
            tree, "P/optimization/H2-on-sol",
            execution={"mpi_np": 1, "omp_threads": 1},
            allocation={"domain": "cpu", "time": "01:00:00", "mem": "1G"})
        on_sol = RealRun(tree=tree, bundle=bundle)
        prepped(on_sol, "prep coarse for sol", 1, target="sol")
    finally:
        sol.unlink()
    from molbuilder.runfiles import ROLE_HEADER, find_by_role
    there = scratch / "on-sol"
    shutil.copytree(on_sol.attempt("coarse"), there)
    header = find_by_role(there, ROLE_HEADER)[0]
    done = subprocess.run(["bash", header.name, "--dry-run"],
                          cwd=there, capture_output=True, text=True,
                          timeout=120, env=_scrubbed(SLURM_NTASKS="2"))
    run.said["header dry run under a SLURM grant of 2 ranks"] = Said(
        done.returncode, done.stdout + done.stderr)


#: WHAT A SMALL RELAXATION FINISHES ON IN SECONDS, measured 2026-11-06: the
#: smallest basis and a coarse mesh, one geometry step, and an electronic
#: temperature a metallic chain's SCF converges at.  Each differs from the
#: catalogue's default, so a value that came from a citation is told apart.
QUICK = dict(mesh_cutoff=80.0, basis_size="SZ", mixing_weight=0.05,
             max_scf_iter=400, relax_steps=1, dm_tolerance=1e-2,
             pao_energy_shift=0.05, electronic_temperature=2000.0)


def _relaxed_pair(tmp_path_factory, name: str, structure, **settings) -> RealRun:
    """``structure`` relaxed with the real SIESTA on :data:`QUICK`, one stage,
    down the road, and the finished relaxation saved as a structure pair
    (``.pair``) by `molbuilder xv2xyz --from-run`, as the Results tab's export
    saves one: what the run declared about its atoms and what it says about
    itself."""
    from conftest import write_pseudos
    from molbuilder.runs import run_of
    from molbuilder.task import of as task_of
    from support.road import road_structure, set_by_the_person
    with on_the_road(tmp_path_factory, name) as tree:
        s = road_structure(structure)
        from support.road import library_of
        write_pseudos(library_of(tree), sorted(set(s.elements)))
        bundle = described(tree, "P/optimization/J",
                           structure=structure_saved(tree, s), name="J",
                           calculation="optimization", stage_strategy="",
                           execution={"mpi_np": 1, "omp_threads": 1})
        set_by_the_person(bundle, {**QUICK, **settings})
        run = RealRun(tree=tree, bundle=bundle)
        stage = task_of(bundle).stages[0].name
        prepped(run, "prep", stages=(stage,))
        taken(run, "launch", "launch", "task", "--stage", stage, "--mode",
              "direct", "--foreground", "--yes")
        run.pair = tree / "P" / "structure" / "relaxed.xyz"
        r = molbuilder("xv2xyz", str(run_of(run.attempt(stage)).on_label(".XV")),
                       str(run.pair), "--from-run")
        assert r.exit_code == 0, r.output
    return run


def bridged_chain_relaxed(tmp_path_factory) -> RealRun:
    """The bridged hydrogen chain, relaxed (:func:`_relaxed_pair`)."""
    from support.junction import bridged_chain
    return _relaxed_pair(tmp_path_factory, "bridged-chain", bridged_chain())


def uneven_chain_relaxed(tmp_path_factory) -> RealRun:
    """The uneven hydrogen chain, relaxed on a 3 x 3 x 2 mesh, the closed cell
    a relaxation is sampling along transport too (:func:`_relaxed_pair`)."""
    from support.junction import uneven_chain
    return _relaxed_pair(tmp_path_factory, "uneven-chain", uneven_chain(),
                         kgrid=(3, 3, 2))


def charged_formate_relaxed(tmp_path_factory) -> RealRun:
    """A formate ion, relaxed at its charge of -1 (:func:`_relaxed_pair`)."""
    return _relaxed_pair(
        tmp_path_factory, "formate",
        {"elements": ["C", "O", "O", "H"],
         "positions": [[5.0, 5.0, 5.0], [6.26, 5.0, 5.0], [4.37, 6.09, 5.0],
                       [4.45, 4.05, 5.0]],
         "cell": [10.0, 10.0, 10.0]},
        net_charge=-1)


def held_water_pyscf(tmp_path_factory) -> RealRun:
    """H2O on PySCF with both bonds stretched and its oxygen held, so the atom
    the run does not move feels a larger force than the two it does, the forces
    summing to nothing: `coarse` launched and waited on, and `medium` prepared
    and left, a run that has written no step."""
    water = {"elements": ["O", "H", "H"],
             "positions": [[5.0, 5.0, 5.0], [5.83, 5.64, 5.0],
                           [4.17, 5.64, 5.0]],
             "regions": {FROZEN_LABEL: [0]},
             "cell": [10.0, 10.0, 10.0]}
    with on_the_road(tmp_path_factory, "held-water", engine="pyscf") as tree:
        bundle = described(tree, "P/optimization/W",
                           structure=structure_saved(tree, water), name="W",
                           calculation="optimization", engine="pyscf",
                           stage_strategy="publishable",
                           execution={"threads": 1})
        run = RealRun(tree=tree, bundle=bundle)
        prepped(run, "prep coarse", 1)
        taken(run, "launch coarse", "launch", "task", "--stage", "coarse",
              "--mode", "direct", "--foreground", "--yes")
        prepped(run, "prep medium", 2)
    return run


def h2_optimization(tree: Path, where: str, **blocks) -> Path:
    """The road's H2 described in ``tree`` at ``where`` as a SIESTA
    optimization on the `publishable` ladder -- `coarse`, then `medium`, each
    its own group, as `describe` writes it (`support.road.described`) -- the
    job request's ``blocks`` as given: THE ONE MAKER of it, for the shared
    runs and for a module's own calculation alike."""
    from support.road import H2
    return described(tree, where, structure=structure_saved(tree, H2),
                     name="H2", calculation="optimization",
                     stage_strategy="publishable", **blocks)


def layered(tmp_path_factory) -> RealRun:
    """Run A of plan § 5y -- see the module's note."""
    with on_the_road(tmp_path_factory, "layered") as tree:
        bundle = h2_optimization(tree, "P/optimization/H2",
                                 execution={"mpi_np": 1, "omp_threads": 1})
        run = RealRun(tree=tree, bundle=bundle)
        prepped(run, "prep coarse", 1)
        script_dry_runs(run, run.attempt("coarse"),
                         tmp_path_factory.mktemp("dry-run"))
        _header_under_a_slurm_grant(run, tree,
                                    tmp_path_factory.mktemp("header-dry-run"))
        taken(run, "launch coarse", "launch", "task", "--stage", "coarse",
              "--mode", "direct", "--foreground", "--yes")
        run.files_before = all_written(bundle)
        taken(run, "dry run of launching coarse again", "launch", "task",
              "--stage", "coarse", "--mode", "direct", "--dry-run", "--yes")
        run.files_after = all_written(bundle)
        taken(run, "launch coarse again", "launch", "task", "--stage",
              "coarse", "--mode", "direct", "--foreground", "--yes")
        # ASKED AT A TERMINAL, AND ANSWERED THE OTHER WAY: the foreground.
        _answered(run, "launch coarse again cold", "f", "launch", "task",
                  "--stage", "coarse", "--mode", "direct", "--cold")
        run.relaunched = all_written(bundle)
        prepped(run, "prep medium", 2)
        # A RUN HERE, LEFT IN THE BACKGROUND -- a launch's default
        # (`job-system.md` § 6.0) -- and waited for.
        taken(run, "launch naming no stage", "launch", "task", "--mode",
              "direct", "--yes")
        left_to_end(run)
        # ...AND THE JOBS LAUNCHED FROM HERE, asked once it ended, and again
        # (`job-system.md` § 6.0a).
        run.jobs["after it ended"] = molbuilder("jobs", "status")
        run.jobs["again"] = molbuilder("jobs", "status")
        taken(run, "status", "status")
    return run


def one_group(tmp_path_factory) -> RealRun:
    """The road's H2 with its two stages one group, as Task setup saves them
    -- `medium` starting clean, a stage building on one in its own job being
    refused -- on :data:`QUICK`, prepared and launched by the group: one job,
    each stage's run-0, waited on."""
    from support.road import (description_with_overrides, read_request,
                              save_both, set_by_the_person)
    with on_the_road(tmp_path_factory, "one-group") as tree:
        bundle = h2_optimization(tree, "P/optimization/H2",
                                 execution={"mpi_np": 1, "omp_threads": 1})
        set_by_the_person(bundle, QUICK)
        request = read_request(bundle)
        request["stages"]["medium"]["group"] = 1
        saved = save_both(bundle, description_with_overrides(
            bundle, {"medium": {"restart": "clean"}}), request)
        assert saved.status_code == 200, saved.get_json()
        run = RealRun(tree=tree, bundle=bundle)
        prepped(run, "prep group 1", 1)
        taken(run, "launch group 1", "launch", "task", "--group", "1",
              "--mode", "direct", "--foreground", "--yes")
    return run


#: AN SCF THAT CANNOT CONVERGE IN ITS CAP: ten cycles of plain linear mixing
#: at 0.001 -- no Pulay history, which otherwise extrapolates past the small
#: weight and converges H2 in nine (measured) -- against a DM tolerance of
#: 1e-8, each inside its item's declared range; `SCF.MustConverge` left at
#: SIESTA's default, abort, so SIESTA stops the run.
CANNOT_CONVERGE = {"max_scf_iter": 10, "mixing_weight": 0.001,
                   "pulay_history": 0, "dm_tolerance": 1e-08}


def stopped(tmp_path_factory) -> RealRun:
    """The road's H2 optimization on the `publishable` ladder, one rank, its
    SCF unable to converge in its cap (:data:`CANNOT_CONVERGE`, set by the
    person in its template): `coarse` prepared and launched, waited on --
    SIESTA stops it, the run is failed, and the launch says so (``launch
    coarse``); then what molbuilder answers of the calculation once its run
    failed: `medium` prepared (``prep medium``), its launch planned
    (``launch medium``), and `status` (``status``)."""
    from support.road import group_words, set_by_the_person
    with on_the_road(tmp_path_factory, "stopped") as tree:
        bundle = h2_optimization(tree, "P/optimization/H2",
                                 execution={"mpi_np": 1, "omp_threads": 1})
        set_by_the_person(bundle, CANNOT_CONVERGE)
        run = RealRun(tree=tree, bundle=bundle)
        prepped(run, "prep coarse", stages=("coarse",))
        # THE RUN FAILS -- that is its point -- and the launch says so.
        typed(run, "launch coarse", "launch", "task", "--stage", "coarse",
              "--mode", "direct", "--foreground", "--yes")
        medium = group_words(bundle, "medium")
        prepped(run, "prep medium", stages=("medium",))
        typed(run, "launch medium", "launch", "task", *medium,
              "--mode", "direct", "--dry-run")
        taken(run, "status", "status")
    return run


def gpu(tmp_path_factory) -> RealRun:
    """A SIESTA relaxation on this machine's GPU (`execution/gpu.md`): the
    road's H2 asking one GPU, one rank -- this machine's record stating one
    GPU and how its shell enters an environment, the run entering the
    source-built `molbuilder-siesta-gpu`.  Its run script's own dry run as
    prepared, and with ``-np 2`` -- each given GPU 0, as a job asking one GPU
    is given one, and given the same GPU by its UUID (``gpu_uuid``), as a
    device may be named -- then the run, waited on."""
    with on_the_road(tmp_path_factory, "gpu") as tree:
        from conftest import write_machine_record
        from molbuilder.scheduler import Topology
        from support.real_engine import conda_hook
        write_machine_record(
            topology=Topology(sockets=2, cores_per_socket=8, gpus_per_node=1),
            env_init={"activation": "conda activate",
                      "preamble": f"source {conda_hook()}"})
        bundle = h2_optimization(tree, "P/optimization/H2gpu", execution={
            "mpi_np": 1, "omp_threads": 1, "use_gpu": True, "gpu_count": 1})
        run = RealRun(tree=tree, bundle=bundle)
        prepped(run, "prep coarse", 1)
        script_dry_runs(run, run.attempt("coarse"),
                         tmp_path_factory.mktemp("gpu-dry-run"),
                         CUDA_VISIBLE_DEVICES="0")
        run.gpu_uuid = subprocess.run(
            ["nvidia-smi", "--id=0", "--query-gpu=uuid",
             "--format=csv,noheader"], capture_output=True, text=True,
            check=True).stdout.strip()
        script_dry_runs(run, run.attempt("coarse"),
                         tmp_path_factory.mktemp("gpu-dry-run-uuid"),
                         step_suffix=" by its UUID",
                         CUDA_VISIBLE_DEVICES=run.gpu_uuid)
        taken(run, "launch coarse", "launch", "task", "--stage", "coarse",
              "--mode", "direct", "--foreground", "--yes")
    return run


def bench(tmp_path_factory) -> RealRun:
    """The benchmark of plan § 5y -- see the module's note."""
    with on_the_road(tmp_path_factory, "bench") as tree:
        bundle = h2_optimization(tree, "P/optimization/H2bench", execution=None,
                                 bench={"mpi_np": [1, 2],
                                        "omp_threads": [1]})
        run = RealRun(tree=tree, bundle=bundle)
        taken(run, "prep bench", "prep", "bench", "coarse",
              "--target", "this")
        taken(run, "launch one trial", "launch", "bench", "coarse",
              "G0N1C1", "--mode", "direct", "--foreground", "--yes")
        taken(run, "launch the benchmark", "launch", "bench", "coarse",
              "--mode", "direct", "--foreground", "--yes", "--trial-timeout", "5")
    return run


#: THE ROAD CO2'S OWN SETTINGS, set by the person: SIESTA's own mixing
#: weight and a 150 Ry mesh -- every CO2 run 2.4 times faster than at the
#: catalogue's (0.02, 300 Ry), its four modes and the bends' degeneracy
#: kept (measured 2026-10-23: one force-constant run 216 s -> 89 s).  The
#: road tests the mechanism; no test holds these frequencies to a
#: literature value.
CO2_SETTINGS = {"mixing_weight": 0.25, "mesh_cutoff": 150.0}

#: THE OPTICAL PHASE ASKED FOR, on the shared run: Compute Raman, for the
#: modes above 1000 cm-1 -- the two stretches, the symmetric one and the
#: antisymmetric one, modes 3 and 4 of four, 1-based
#: (`spectra.selection.select_modes`), so the Raman view can be held to
#: CO2's symmetry; the bends sit near 281 cm-1 at this mesh, so the run's
#: optical calls are five, the equilibrium and each mode's two sides; the
#: optical mesh the one point an isolated molecule's box needs; its Raman step
#: the force-constant displacement, set -- the suite's run of that rule (the
#: default's is the carried CO2, `tests/test_siesta_raman_step_e2e.py`).
CO2_OPTICAL = {"compute_raman": True, "raman_modes": "range",
               "raman_freq_min_cm1": 1000.0, "optical_mesh": [1, 1, 1],
               "raman_step": "force_constant_step"}


#: THE ROAD'S CO2 HELD TWICE (`engines/vibration.md` § 2.3a): its carbon
#: `frozen_atoms`, as the road's, and its second oxygen `frozen_for_spectrum`
#: -- one structure labelled once, one free atom for the spectrum.
CO2_HELD_TWICE = {FROZEN_LABEL: [2], FROZEN_FOR_SPECTRUM_LABEL: [1]}


def co2_vibration(tree: Path, where: str = "P/spectrum/CO2", *,
                  optical: bool = False, info=None, ranks: int = 1,
                  regions=None) -> Path:
    """The road's CO2 (`support.road.CO2`) described as a SIESTA vibration
    in ``tree`` at ``where``: the kind's one stage, `freq`, ``ranks`` ranks
    of one thread (`support.road.described`), its template carrying
    :data:`CO2_SETTINGS` as the person's (`support.road.set_by_the_person`)
    -- and, ``optical``, :data:`CO2_OPTICAL`; ``info``, the notes its
    structure is saved with; ``regions``, its labels where not the road's --
    THE ONE MAKER of it, for the shared run and for a test's own calculation
    alike."""
    from support.road import CO2, set_by_the_person
    labelled = {**CO2, "info": info,
                **({"regions": regions} if regions is not None else {})}
    bundle = described(tree, where,
                       structure=structure_saved(tree, labelled),
                       name="CO2", calculation="vibration",
                       execution={"mpi_np": int(ranks), "omp_threads": 1})
    set_by_the_person(bundle, {**CO2_SETTINGS,
                               **(CO2_OPTICAL if optical else {})})
    return bundle


@contextmanager
def _result_kept_as_it_grows(run: RealRun, tmp_path_factory, stage: str):
    """While the run of ``stage`` is launched, every version of its
    ``<label>.spectra.json`` as the run writes it -- atomically, phase by phase
    (`engines/vibration.md` § 4.9) -- kept whole, under its own name, in a tree
    of its own, ``run.versions``: what a reader meets while the run goes, which
    only a run can show (`process/testing.md` § 6) -- each in no run, so read
    by the record readers alone (`engines/vibration-frames.md` § 1).  A
    version that lasts less
    than the look here may be missed; a test asks for a state that lasts."""
    import threading
    import time

    from molbuilder.runfiles import ROLE_SPECTRA, compose
    from molbuilder.task import of as task_of
    name = compose(task_of(run.bundle).label, ROLE_SPECTRA)
    result = run.attempt(stage) / name
    home = tmp_path_factory.mktemp("as-it-grew") / "projects"
    ended = threading.Event()

    def keep():
        last = None
        while True:
            ending = ended.is_set()
            try:
                now = result.read_bytes()
            except OSError:
                now = last
            if now != last:
                kept = home / f"{len(run.versions):03d}" / name
                kept.parent.mkdir(parents=True)
                kept.write_bytes(now)
                run.versions.append(kept)
                last = now
            if ending:
                return
            time.sleep(0.02)
    keeper = threading.Thread(target=keep, daemon=True)
    keeper.start()
    try:
        yield
    finally:
        ended.set()
        keeper.join()


def vibration(tmp_path_factory, *, order: Optional[str] = None,
              name: str = "vibration") -> RealRun:
    """The vibration kind's one run in phases of the road's CO2
    (`engines/vibration-siesta-run.md`): the one stage `freq`, one rank, one
    thread, its optical phase asked for the two stretches
    (:data:`CO2_OPTICAL`), prepared and launched here, waited on -- its
    `relax` call, its `fc` call and the nine optical calls, the equilibrium
    and every mode's two sides, each a point of the run -- the stretches'
    run, the bends' left out (`engines/vibration-raman.md` § 3).  ``order``, the stage's
    ``raman-order`` as a person writes it before the launch (`engines/vibration-raman.md`
    § 3.1, item 2); ``name``, the road's."""
    with on_the_road(tmp_path_factory, name) as tree:
        run = RealRun(tree=tree, bundle=co2_vibration(tree, optical=True))
        prepped(run, "prep freq", 1)
        if order is not None:
            from molbuilder.jobset.naming import stage_home
            from molbuilder.task import of as task_of
            # THE FILE BY THE NAME THE CHAPTER GIVES IT (`engines/vibration-raman.md` § 3.1, item 2).
            (stage_home(run.bundle, task_of(run.bundle), "freq").dir
             / "raman-order").write_text(order)
        with _result_kept_as_it_grows(run, tmp_path_factory, "freq"):
            taken(run, "launch freq", "launch", "task", "--stage", "freq",
                  "--mode", "direct", "--foreground", "--yes")
    # IT REACHED ITS END, by the one status door: every reader of the run
    # reads a run that finished, every call of it done or left out -- its
    # mode off (`engines/vibration-raman.md` § 3;
    # `runs-of-points.md` § 1.2, *The kind's pick*, rule 7).
    status = stage_status(run.bundle, "freq")
    assert status.state == "finished", (status.state, status.detail)
    assert all(p["done"] or p["state"] == "left out"
               for p in status.points), status.points
    return run


def co2_held_twice(tmp_path_factory) -> RealRun:
    """The road's CO2 as a SIESTA vibration holding both held labels
    (:data:`CO2_HELD_TWICE`): the one stage `freq`, no optical phase, one
    rank, one thread, prepared and launched here, waited on -- its `relax`
    call and its `fc` call over the one free atom."""
    with on_the_road(tmp_path_factory, "held-twice") as tree:
        run = RealRun(tree=tree, bundle=co2_vibration(
            tree, regions=CO2_HELD_TWICE))
        prepped(run, "prep freq", 1)
        taken(run, "launch freq", "launch", "task", "--stage", "freq",
              "--mode", "direct", "--foreground", "--yes")
    status = stage_status(run.bundle, "freq")
    assert status.state == "finished", (status.state, status.detail)
    return run


def swept(run: RealRun, overrides: Optional[dict] = None) -> RealRun:
    """A DISPLACEMENT SWEEP (`engines/vibration.md` § 5.9) on ``run``, a
    SIESTA vibration whose `freq` has run, typed on the road ``run`` was
    made on (:func:`on_the_road`, :func:`road_at`): `freq_half` at 0.02
    Bohr -- and ``overrides``, what else the stage sets of its own -- added
    beside `freq` in a group of its own, through Task setup's Save -- a
    later stage builds on the first, so it never shares that stage's job --
    prepared, the sweep
    summarized (``run.sweep["early"]``), `freq_half` launched -- taking
    `freq`'s relaxation over, where `freq` relaxed -- and summarized
    (``record``), and summarized again under a tolerance (``flagged``):
    `summarize task` writes the record, ``<label>.fc-sweep.json``, at the
    calculation's root.  Each step is written down by its name.

    THE ONE MAKER OF A SWEEP, made on two runs, each for its reader:
    :func:`sweep`, the road's H2 stated relaxed, a sweep's record in
    seconds; and a copy of the shared CO2 vibration
    (`test_siesta_vibration_e2e.py`), whose test reads what only CO2 has --
    four modes, the held-first numbering -- and the relaxation the second
    stage takes over, which a structure stated relaxed never makes."""
    import json
    from molbuilder.runfiles import ROLE_FC_SWEEP, compose
    from molbuilder.task import of as task_of
    from support.road import ladder_edited
    record = run.bundle / compose(task_of(run.bundle).label, ROLE_FC_SWEEP)
    assert ladder_edited({"added": [{"name": "freq_half", "overrides": {
        "fc_displacement": 0.02, **(overrides or {})}}]}, run.bundle)
    prepped(run, "prep freq_half", stages=("freq_half",))
    taken(run, "summarize early", "summarize", "task")
    run.sweep["early"] = json.loads(record.read_text())
    taken(run, "launch freq_half", "launch", "task", "--stage", "freq_half",
          "--mode", "direct", "--foreground", "--yes")
    taken(run, "summarize the sweep", "summarize", "task")
    run.sweep["record"] = json.loads(record.read_text())
    taken(run, "summarize with a tolerance", "summarize", "task",
          "--tolerance-cm1", "1e-6")
    run.sweep["flagged"] = json.loads(record.read_text())
    return run


def sweep(tmp_path_factory) -> RealRun:
    """A SIESTA vibration's displacement sweep (:func:`swept`) on the road's
    H2, its one free atom displaced: stated relaxed, so each stage is its
    force-constant call alone, on :data:`QUICK`'s mesh and basis, one rank,
    one thread; `freq` prepared and launched, waited on, then the sweep."""
    from support.road import H2, set_by_the_person
    with on_the_road(tmp_path_factory, "sweep") as tree:
        bundle = described(tree, "P/spectrum/H2",
                           structure=structure_saved(tree, H2), name="H2",
                           calculation="vibration",
                           execution={"mpi_np": 1, "omp_threads": 1})
        set_by_the_person(bundle, {
            "already_relaxed": True,
            **{k: QUICK[k] for k in ("mesh_cutoff", "basis_size",
                                     "pao_energy_shift", "max_scf_iter")}})
        run = RealRun(tree=tree, bundle=bundle)
        prepped(run, "prep freq", 1)
        taken(run, "launch freq", "launch", "task", "--stage", "freq",
              "--mode", "direct", "--foreground", "--yes")
        swept(run)
    return run


#: A TILTED H2 IN A CELL THAT REPEATS ALONG z ALONE -- a wire: nothing held,
#: so the run removes the three slides and the one turn the lattice permits
#: (about z; `science/normal-modes.md` § 3.1a), and the bond off every axis.
WIRE_H2 = {"elements": ["H", "H"],
           "positions": [[5.0, 5.0, 5.0], [5.5, 5.0, 5.55]],
           "cell": [10.0, 10.0, 10.0],
           "axis_kind": ["isolated", "isolated", "periodic"]}


def periodic_vibration(tmp_path_factory) -> RealRun:
    """A SIESTA vibration of :data:`WIRE_H2` -- periodic along z -- stated
    relaxed, so its run is its force-constant call alone, on :data:`QUICK`'s
    mesh and basis, one rank, one thread; `freq` prepared and launched."""
    from support.road import set_by_the_person
    with on_the_road(tmp_path_factory, "periodic") as tree:
        bundle = described(tree, "P/spectrum/H2p",
                           structure=structure_saved(tree, WIRE_H2),
                           name="H2p", calculation="vibration",
                           execution={"mpi_np": 1, "omp_threads": 1})
        set_by_the_person(bundle, {
            "already_relaxed": True,
            **{k: QUICK[k] for k in ("mesh_cutoff", "basis_size",
                                     "pao_energy_shift", "max_scf_iter")}})
        run = RealRun(tree=tree, bundle=bundle)
        prepped(run, "prep freq", 1)
        taken(run, "launch freq", "launch", "task", "--stage", "freq",
              "--mode", "direct", "--foreground", "--yes")
    return run


#: The copies whose change succeeded, this session (:func:`copy_of`).
_MADE: Dict[Path, RealRun] = {}


def copy_of(run: RealRun, name: str, alter) -> RealRun:
    """THE SHARED RUN WITH ONE THING CHANGED: a copy of the calculation
    beside it, ``<bundle>-<name>``, altered once by ``alter(copy)`` -- made
    once a session, the run's own files left as they are, and the same copy,
    with what was typed on it, every time it is asked for.  A copy counts as
    made once its change succeeded; one a failed change left behind is made
    again."""
    bundle = run.bundle.parent / f"{run.bundle.name}-{name}"
    if bundle not in _MADE:
        copy = RealRun(tree=run.tree, bundle=bundle)
        shutil.rmtree(bundle, ignore_errors=True)
        shutil.copytree(run.bundle, bundle)
        alter(copy)
        _MADE[bundle] = copy
    return _MADE[bundle]


def carried(tree: Path, name: str) -> Path:
    """THE CARRIED RUN ``name`` (``methanol``, ``CO2``: `engines/vibration-frames.md`
    § 6.1) COPIED INTO THE PROJECTS
    TREE ``tree`` as ``P/spectrum/<name>``, as the example notebook copies
    it -- its calculation's folder returned; the package's own copy never
    opened for writing.  THE ONE COPIER every test reading a carried run
    takes."""
    from molbuilder import data_dir
    calc = tree / "P" / "spectrum" / name
    shutil.copytree(data_dir() / "examples" / "vibration-frames-run" / name,
                    calc)
    return calc


def pyscf(tmp_path_factory, label: str = "H2", **settings) -> RealRun:
    """An H2 optimization on PySCF under ``label`` -- its run
    `01_coarse/run-0/` (:meth:`RealRun.attempt`) -- one thread, the bond
    stretched to 0.80 A so the optimization takes steps, ``settings`` the
    person's in its template: `coarse` prepared, launched and waited on.
    THE ONE MAKER of it: each module that reads a finished PySCF run reads
    the shared one, labelled ``H2`` (`process/testing.md` tier 3); a run
    whose subject is a label or a setting is made under its own label."""
    from support.road import H2, set_by_the_person
    stretched = {**H2, "positions": [[5.0, 5.0, 5.0], [5.0, 5.0, 5.80]]}
    with on_the_road(tmp_path_factory, f"pyscf-{label}",
                     engine="pyscf") as tree:
        bundle = described(tree, f"P/optimization/{label}",
                           structure=structure_saved(tree, stretched),
                           name=label, calculation="optimization",
                           engine="pyscf", execution={"threads": 1})
        if settings:
            set_by_the_person(bundle, settings)
        run = RealRun(tree=tree, bundle=bundle)
        prepped(run, "prep coarse", 1)
        taken(run, "launch coarse", "launch", "task", "--stage", "coarse",
              "--mode", "direct", "--foreground", "--yes")
    return run


def water_vibration(tmp_path_factory, name: str, *, structure=None,
                    settings=None, **blocks) -> RealRun:
    """The vibration kind on PySCF: ``structure``, the road's water unless
    given, described in a tree of its own under the label ``W``, one thread,
    ``settings`` the person's in its template and the job request's ``blocks``
    as given, `freq` prepared and launched, waited on, its result kept as it
    grew -- THE ONE MAKER of a shared water vibration.  From a module's or
    the session's fixture alone (:func:`road_at`)."""
    from support.road import WATER, set_by_the_person
    with on_the_road(tmp_path_factory, name, engine="pyscf") as tree:
        saved = structure_saved(tree, WATER if structure is None else structure)
        bundle = described(tree, f"P/spectrum/{name}", structure=saved,
                           name="W", calculation="vibration", engine="pyscf",
                           execution={"threads": 1}, **blocks)
        if settings:
            set_by_the_person(bundle, settings)
        run = RealRun(tree=tree, bundle=bundle)
        prepped(run, "prep freq", 1)
        with _result_kept_as_it_grows(run, tmp_path_factory, "freq"):
            taken(run, "launch freq", "launch", "task", "--stage", "freq",
                  "--mode", "direct", "--foreground", "--yes")
    return run


def water(tmp_path_factory) -> RealRun:
    """Free water, RAMAN ASKED AND INFRARED NOT -- the polarizability sweep is
    the run this is for (both defaults are the other way round,
    `engines/vibration.md` § 3.1) -- and a converged SCF asked to be told, as a
    person asks it in the job request (`notify.on_scf_converged`), so the
    monitor beside the run is told to send them."""
    return water_vibration(
        tmp_path_factory, "water",
        settings={"compute_raman": True, "compute_ir": False},
        notify={"on_scf_converged": True, "every_hours": None,
                "channels": ["*"], "report": ["*"]})


def h2_vibration(tmp_path_factory) -> RealRun:
    """A FREE H2's vibration on PySCF -- the science's worked molecule
    (`science/vibrational-averaging.md` § 2b.5): the road's H2 with nothing
    held, which PySCF computes in free space whatever its box; its one
    stretch the mode whose every mechanical number has a closed form from
    its frequency and its masses, which the run states."""
    from support.road import H2
    return water_vibration(tmp_path_factory, "h2free", structure={
        key: H2[key] for key in ("elements", "positions", "cell")})


def water_held(tmp_path_factory) -> RealRun:
    """Water with its oxygen held, infrared on -- the default -- so its
    infrared is finite-difference dipoles, the held route's, twelve small SCFs
    during which its run runs and its file does not hold its infrared yet
    (`engines/vibration.md` § 4.6, § 4.9)."""
    from support.road import WATER
    return water_vibration(tmp_path_factory, "held", structure={
        **WATER, "regions": {FROZEN_LABEL: [0]}})


def water_probed(tmp_path_factory) -> RealRun:
    """Free water, infrared on, the per-mode probe on the modes the list names
    -- ``1, 3, 9``, of three: 9 names none (`engines/vibration.md` § 4.8) --
    at three nodes of each mode's thermal state at 300 K, the bend and the
    antisymmetric stretch, both stiff against kT (`engines/vibration-record.md` § 4).  Raman's 6N
    SCFs are not its subject, and Raman is off by default."""
    return water_vibration(
        tmp_path_factory, "probed",
        settings={"es_mode_selection": "explicit",
                  "es_explicit_indices": "1, 3, 9",
                  "probe_temperature_K": 300.0, "probe_nodes": 3})


def water_linear(tmp_path_factory) -> RealRun:
    """Water drawn straight and stated relaxed, nothing asked but the modes: a
    saddle by symmetry, its two bends imaginary (`engines/vibration.md` § 6.3),
    which is how a run reaches a negative wavenumber -- its hydrogens each
    with a species label of its own (`model/chemistry.md` § 3), which PySCF
    takes as hydrogen."""
    from support.road import WATER
    return water_vibration(
        tmp_path_factory, "linear",
        structure={**WATER, "elements": ["O", "H1", "H2"],
                   "positions": [[5.0, 5.0, 5.0], [5.96, 5.0, 5.0],
                                 [4.04, 5.0, 5.0]]},
        settings={"already_relaxed": True, "compute_ir": False})
