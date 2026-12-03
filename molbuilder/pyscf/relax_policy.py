"""The relaxation's outcome and its non-convergence policy — one function,
imported by both PySCF decks (`docs/engines/pyscf.md` § 3).

Two PySCF decks relax a geometry — the optimization deck, and the vibration
deck for which relaxation is the measurement's precondition — and both honour
``on_nonconvergence``.  **Both relax through :func:`relax`**, which each
imports from ``mb_pyscf.pyz`` beside it (``runwrap.members``), so one
implementation runs and the tests exercise the one that runs.  This file
travels as itself: the standard library at load, PySCF inside :func:`relax`.

**What it asks, and why it has to ask.**  geomeTRIC raises
``GeomOptNotConvergedError`` when its step cap is reached with its criteria
unmet; PySCF's driver catches it, and ``geometric_solver.kernel`` returns the
flag with the geometry.  ``geometric_solver.optimize`` returns ``kernel(...)[1]``
— the geometry alone — so a deck that calls ``optimize`` cannot know.

**Why a module of its own.**  Code both decks run, living beside them rather
than inside either.  Value-free: everything it needs arrives as an argument,
so it never learns which deck called it.
"""
from __future__ import annotations

from typing import Tuple


def policy_of(cfg) -> Tuple[str, int]:
    """``(on_nonconvergence, geom_continue_retries)`` read ONCE, the same way
    for both decks, as the template states them -- the catalogue gives both
    their values (``halt``, 1).  A blank is refused: neither item is
    ``optional``, so unset is not a state either has (`engines/template.md`
    § 5, ``optional``)."""
    policy = getattr(cfg, "on_nonconvergence", None)
    retries = getattr(cfg, "geom_continue_retries", None)
    if policy in (None, "") or retries is None:
        raise ValueError(
            "on_nonconvergence and geom_continue_retries are stated in the "
            "template -- this relaxation's leaves "
            + ("on_nonconvergence" if policy in (None, "")
               else "geom_continue_retries") + " blank.")
    return str(policy).strip().lower(), int(retries)


def wall_deadline(environ=None):
    """The epoch second this deck must be done by, or ``None``: the run
    script's three variables -- ``MB_WALL_S`` (the seconds the job was sent
    with), ``MB_JOB_STARTED`` (the job's start, an epoch second) and
    ``MB_WALL_SLACK_S`` (the run card's slack) -- read once at start
    (`engines/pyscf.md` § 3.9, `running-a-job.md` § 3.6).  Any absent or
    unreadable, no deadline: the deck runs until it is done."""
    import os
    try:                                    # inside molbuilder
        from ..runtime_info import JOB_STARTED_VAR, WALL_SLACK_VAR, WALL_VAR
    except ImportError:                     # beside a job, in mb_pyscf.pyz
        from runtime_info import JOB_STARTED_VAR, WALL_SLACK_VAR, WALL_VAR
    env = os.environ if environ is None else environ
    try:
        wall = float(env[WALL_VAR])
        started = float(env[JOB_STARTED_VAR])
        slack = float(env[WALL_SLACK_VAR])
    except (KeyError, ValueError, TypeError):
        return None
    return started + wall - slack


def past_wall(deadline) -> bool:
    """Whether ``deadline`` (:func:`wall_deadline`) has passed -- asked
    before each piece of work a deck must not start past it: a relaxation's
    next step, the optimization's last SCF, a vibration's next displaced SCF
    and its spectrum (`engines/pyscf.md` § 3.9)."""
    import time
    return deadline is not None and time.time() > deadline


def stop_if_past_wall(deadline) -> None:
    """THE WALL BEFORE A SPECTRUM (`engines/pyscf.md` § 3.9): past
    ``deadline`` the vibration deck starts no more work -- a spectrum half
    computed is no result -- and the run ends with this reason, failed; a
    launch runs it again."""
    if past_wall(deadline):
        raise RuntimeError(
            "stopped before the time limit (the job's time limit less its slack) before "
            "the spectrum was written: launch this stage again")


class WallReached(Exception):
    """The deadline passed between two steps (`wall_deadline`)."""


def criteria_unmet_words(steps: int) -> str:
    """GEOMETRIC'S CRITERIA UNMET IN ``steps`` STEPS -- the one sentence
    each message of it opens with: the stop, a batch's warning and
    ``proceed``'s (:func:`relax`), and the vibration result's own record of
    it (`pyscf.vibration_deck`, which imports it from ``mb_pyscf.pyz``); one
    step said as one."""
    return (f"the relaxation did not meet geomeTRIC's criteria in {steps} "
            f"step{'' if steps == 1 else 's'}")


def relax(mf, policy, retries, *, keep=None, resumable=False,
          deadline=None, **geometric_kw):
    """Relax ``mf``'s molecule with geomeTRIC and apply this rung's
    ``on_nonconvergence`` to what geomeTRIC reports — ``(mol, converged)``,
    ``converged`` geomeTRIC's own verdict on all of its criteria.

    ``policy``  ``halt`` · ``continue`` · ``proceed`` (`engines/pyscf.md` § 3):
                ``halt`` stops the run, an error -- so no later rung builds
                on it: a hand-over takes only a run the status door calls
                finished (`job-system.md` § 5.4); ``continue`` re-enters
                from the geometry reached, up
                to ``retries`` more batches, then stops as ``halt`` does;
                ``proceed`` returns the geometry reached with ``False``.
    ``retries`` further batches of the step budget, under ``continue`` only.
    ``keep``    writes the geometry each step reached -- the molecule
                geomeTRIC's callback is handed after every step's energy
                and gradient (PySCF's ``geometric_solver``: ``callback(
                locals())``, its ``mol`` at the step's coordinates) -- so a
                run stopped at its step limit or its wall leaves where it
                got to, as SIESTA's ``.XV`` does (user, 2026-10-06).
    ``resumable`` whether launching the stage again reads that geometry
                back (its ``restart`` is ``continue``): what the stop's
                message tells the person to do.
    ``deadline`` the epoch second to be done by (:func:`wall_deadline`),
                or ``None``: the first step past it stops geomeTRIC, and
                the geometry reached comes back with ``False`` -- kept by
                ``keep`` as every step's is, so the next launch continues
                from it (`engines/pyscf.md` § 3.9).
    ``geometric_kw`` what geomeTRIC is handed — ``maxsteps`` (required: the
                step budget the messages name), the five ``convergence_*``
                criteria, ``constraints``, ``prefix``, ``callback`` — the same
                at every batch.

    **The stop is a ``RuntimeError``**, as PySCF's own failures are, not a
    ``SystemExit``: Python hands a ``SystemExit`` to no ``excepthook``, so the
    deck's live log would have closed as a clean end (the K6 review, R1).

    Every step's SCF must converge under every policy
    (``assert_convergence=True``): a gradient from an unconverged SCF is not a
    force, so PySCF's own error for one is let through, never retried.  A
    re-entry starts geomeTRIC's step history afresh from the geometry reached
    and evaluates that geometry again, so the live log, fed by ``callback``,
    shows it twice and counts it; the trajectory under ``prefix`` holds the
    last batch's steps.
    """
    from pyscf.geomopt.geometric_solver import kernel
    last = {}
    if keep is not None or deadline is not None:
        given = geometric_kw.get("callback")

        def _each_step(envs):
            if given is not None:
                given(envs)
            reached = envs.get("mol") if isinstance(envs, dict) else None
            if reached is not None:
                last["mol"] = reached
                if keep is not None:
                    keep(reached)
            if past_wall(deadline):
                raise WallReached()

        geometric_kw = {**geometric_kw, "callback": _each_step}
    steps = int(geometric_kw["maxsteps"])
    batches = 1 + (int(retries) if policy == "continue" else 0)
    for batch in range(1, batches + 1):
        try:
            converged, mol = kernel(mf, assert_convergence=True,
                                    **geometric_kw)
        except WallReached:
            # THE WALL (`engines/pyscf.md` § 3.9): the geometry reached is
            # kept as every step's is; the run ends normally, unconverged,
            # and the next launch continues from it.
            print("WARNING: stopped before the time limit (the job's time limit less "
                  "its slack): the geometry reached is kept"
                  + ("; launch this stage again to continue from it"
                     if keep is not None and resumable else ""))
            return last.get("mol", mf.mol), False
        if converged:
            return mol, True
        if batch < batches:
            left = batches - batch
            print(f"WARNING: {criteria_unmet_words(steps)}; continuing from "
                  f"the geometry it reached ({left} more "
                  f"batch{'' if left == 1 else 'es'} of {steps})")
            mf = mf.reset(mol)
    if policy == "proceed":
        print(f"WARNING: {criteria_unmet_words(steps)}; on_nonconvergence = "
              f"proceed keeps the geometry it reached")
        return mol, False
    # THE WAY ON, as `status` and `launch` say it: a prepared stage is not
    # prepared again, so a setting changes from the state saved before its
    # prep (`job-system.md` § 5.0).
    change = ("geom_max_steps or geom_continue_retries" if policy == "continue"
              else "geom_max_steps, or on_nonconvergence = continue")
    back = (f"to change {change}, go back to the state saved before this "
            f"stage's prep and prep it anew")
    raise RuntimeError(
        f"{criteria_unmet_words(steps * batches)} (on_nonconvergence = "
        f"{policy}).  "
        + (f"The geometry it reached is kept: launch this stage again to "
           f"continue from it -- or, {back}."
           if keep is not None and resumable else
           f"Nothing continues from it: {back}."))


__all__ = ["criteria_unmet_words", "past_wall", "policy_of", "relax",
           "stop_if_past_wall", "wall_deadline", "WallReached"]


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.runtime_info",)
