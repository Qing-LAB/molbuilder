"""Batched test runner + LIVE progress reader.

Runs the pytest suite in one of four batches -- ``none2e`` (every non-e2e
test: unit / JS / node), ``field`` (the field tests, on the record
``MOLBUILDER_FIELD_RECORD`` names), ``e2e`` (the ``*_e2e.py`` files: a real
browser or a real engine, slow) and ``all`` -- or any targeted set, spread
over the machine's cores, with ``tools.progress_plugin`` streaming every result
to ``.test-progress/<batch>.jsonl`` as it happens, so ``status`` can report
live at any moment (no buffered-until-exit blindness).

Usage
-----
    # launch a batch (run it in the BACKGROUND from the shell / harness):
    "${CONDA_PREFIX:?}/bin/python" tools/testrun.py run none2e         # all non-e2e tests
    "${CONDA_PREFIX:?}/bin/python" tools/testrun.py run e2e            # all *_e2e.py
    "${CONDA_PREFIX:?}/bin/python" tools/testrun.py run all            # everything, one file
    "${CONDA_PREFIX:?}/bin/python" tools/testrun.py run e2e tests/test_molbuilder_e2e.py   # a part of it,
                                                                   # recorded as a part
    "${CONDA_PREFIX:?}/bin/python" tools/testrun.py run tests/test_a.py tests/test_b.py     # a targeted set
    "${CONDA_PREFIX:?}/bin/python" tools/testrun.py run none2e --workers 1                   # one process
    "${CONDA_PREFIX:?}/bin/python" tools/testrun.py run lf             # rerun ONLY last-run failures (any batch)

    # read progress LIVE, any time, from another shell:
    "${CONDA_PREFIX:?}/bin/python" tools/testrun.py status             # summarise every batch
    "${CONDA_PREFIX:?}/bin/python" tools/testrun.py status e2e         # one batch
    "${CONDA_PREFIX:?}/bin/python" tools/testrun.py status --fails     # also print each failed id + reason
    "${CONDA_PREFIX:?}/bin/python" tools/testrun.py failed e2e         # bare failed node-ids (feed back to pytest)

Design notes
------------
* Progress files live under ``<repo>/.test-progress/`` (git-ignored) so ANY
  session retrieves them at a stable path -- no job-specific tmp.
* ``failed`` prints node-ids you can pass straight back to pytest to rerun only
  the failures -- the fix-the-whole-batch-then-verify loop, no full reruns.
* A run is spread over ``--workers`` pytest-xdist processes
  (``docs/process/testing.md`` § 6.1a): a file whose tests share a fixture
  wider than one test, and every e2e file, runs whole in one worker; every
  file holding an ``engine`` test shares one worker, so no two computations
  overlap; every other test runs on whichever worker is free.
  ``tests/conftest.py`` names the groups; this passes ``--dist loadgroup`` so
  the scheduler honours them.  ``lf`` runs in one process, and only when the
  last-failed list names a test file.
"""
import argparse
import importlib.util
import json
import os
import fcntl
import hashlib
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROGRESS_DIR = os.path.join(REPO, ".test-progress")


#: WHAT MAKES A TEST FILE A BROWSER OR ENGINE TEST -- the slow batch's
#: (`testing.md` § 0, tier 3): the end of its name.  The batches below select
#: by it, and `tests/conftest.py`'s collection hook marks such a file's tests
#: ``e2e`` and keeps the file whole (§ 6.1a).
E2E_FILE = "_e2e.py"

#: What the progress plugin puts after a test's id for a failure in its
#: teardown (`tools/progress_plugin.py`): a record apart from the same test's
#: call, which ``ran`` does not count again.
TEARDOWN = " [teardown]"


# Batch -> pytest target selection.  ``none2e`` excludes e2e FILES (their test
# names don't reliably contain "e2e", so -k is wrong -- ignore by glob).
BATCHES = {
    "none2e": ["tests/", f"--ignore-glob=*{E2E_FILE}"],
    "e2e":    ["tests/", "-o", f"python_files=*{E2E_FILE}"],  # those files only
    # THE FIELD TESTS: a record probed on the target machine, named by
    # MOLBUILDER_FIELD_RECORD (`testing.md` § 0, tier 2) -- collected only
    # then (`tests/conftest.py`).
    "field":  ["tests/field/"],
    "all":    ["tests/"],
}


def code_now(repo=None):
    """Which code the checkout holds: a digest of every file git would keep,
    names and bytes, ``None`` where git cannot list them.  A run's numbers are
    about the code it ran on, and a commit changes no byte.  git's settings are
    left out, because a run's and a shell's are not the same (the suite moves
    ``HOME``)."""
    repo = repo or REPO
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull,
           "GIT_CONFIG_SYSTEM": os.devnull}
    try:
        listed = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard",
             "-z"], cwd=repo, env=env, capture_output=True, timeout=60,
            check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    digest = hashlib.sha1()
    for name in sorted(set(listed.split(b"\0")) - {b""}):
        path = os.path.join(repo, os.fsdecode(name))
        if os.path.islink(path):
            digest.update(name + os.fsencode(os.readlink(path)))
        elif os.path.isfile(path):
            digest.update(name)
            with open(path, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    digest.update(block)
    return digest.hexdigest()


def _default_workers():
    """A quarter of the cores, at most 8 (`testing.md` § 6.1a says why)."""
    return min(8, max(1, (os.cpu_count() or 1) // 4))


def _progress_path(batch):
    return os.path.join(PROGRESS_DIR, f"{batch}.jsonl")


def _lock_path(batch):
    return os.path.join(PROGRESS_DIR, f"{batch}.lock")


def _acquire_batch_lock(batch):
    """Take an exclusive lock for this batch, or return None if held.

    ``flock`` on a lock file, which is the whole mechanism: the kernel releases
    it when this process exits -- normally, on Ctrl-C, or on SIGKILL -- so there
    is no stale state to detect and nothing to clean up.  The returned handle
    must stay open for the run's lifetime (keep it in a local).

    Deliberately NOT a pid file: that needs liveness probing, /proc reading to
    survive pid reuse, and deleting files we inferred were stale -- inference
    plus deletion, to solve a problem the kernel already solves.  The lock file
    itself is left in place; it holds no state.

    The pid inside is advisory only, so a refusal can name who holds it.
    """
    os.makedirs(PROGRESS_DIR, exist_ok=True)
    fh = open(_lock_path(batch), "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:                     # held by another run
        fh.close()
        return None
    fh.seek(0)
    fh.truncate()
    fh.write(str(os.getpid()))
    fh.flush()
    return fh


def _lock_holder(batch):
    """Best-effort pid of the run holding the lock, or None.  Informational
    only -- never used to decide anything."""
    try:
        text = open(_lock_path(batch)).read().strip()
        return int(text) if text else None
    except (OSError, ValueError):
        return None


def _read_events(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a half-written last line during a live read -- skip it
    return out


#: A run that has not written a record in this long is not running.  The
#: plugin writes one per test and flushes it, so silence is the signal.
#: Generous by a wide margin -- the slowest single test here is well under a
#: minute -- because calling a live run dead is the worse error.
_SILENCE_MEANS_DEAD = 30 * 60


def _writer_is_alive(start_rec, path=None):
    """Is the run that wrote this `start` record still going?

    Without this a file whose run was killed reads as ``running`` for ever --
    `.test-progress/all.jsonl` sat that way for a day.

    **THE PID ALONE CANNOT ANSWER IT.**  It is absent from any file written
    before the plugin recorded one, and "unknown counts as alive" then means
    a dead run is reported as in flight indefinitely: `all.jsonl` was still
    claiming ``running`` on 2026-09-22 off a record written on 2026-09-11.
    A live pid does not settle it either, because the number comes back round
    to another process eventually.  Neither is cosmetic -- the standing rule
    is not to edit the tree while a run is going, so a phantom run suppresses
    real work, and a phantom silence invites an edit into a live one.

    So the file's own clock decides, and the pid only rules a run OUT.  The
    plugin writes and flushes a record per test, so a progress file that has
    not changed in :data:`_SILENCE_MEANS_DEAD` belongs to a run that is not
    writing any more, whatever the pid says.  With no path to stat, the old
    benefit of the doubt stands.
    """
    pid = start_rec.get("pid")
    if isinstance(pid, int):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False         # settled: that process is gone
        except (PermissionError, OSError):
            pass                 # tells us nothing -- fall through to the clock
    if path is None:
        return True
    try:
        quiet_for = time.time() - os.path.getmtime(path)
    except OSError:
        return True
    return quiet_for < _SILENCE_MEANS_DEAD


def _summarise(batch, path):
    """What the progress file actually supports saying.

    **A count is only a result when the file is one complete run.**  This
    function used to count whatever records were present and label the batch
    ``done`` if a ``done`` record existed anywhere, which on 2026-09-12
    reported the TAIL of a finished run -- a file a second pytest had truncated
    under it -- as a run that stopped after 4947 of 9081 tests.  Nothing in the
    output said the file was unreadable, so the number was believed and ~4000
    tests were recorded as "not executing" when they had all run.

    Three states replace that, and none of them prints a pass count:

    ``unusable``     no ``start`` record (the file was truncated under a run
                     that was still writing), or no ``collected`` record, so
                     there is nothing to compare ``ran`` against.
    ``interleaved``  records from more than one run inside one generation.
    ``partial``      a ``done`` record, but fewer tests ran than were
                     collected -- a real early stop, which IS worth knowing
                     and is exactly what must not be called ``done``.

    Only records from the LAST ``start`` are considered: a new run appends a
    generation rather than destroying the old one, so the newest is the one
    being asked about.
    """
    ev = _read_events(path)
    if not ev:
        return {"batch": batch, "state": "no-data", "path": path}

    starts = [i for i, e in enumerate(ev) if e["event"] == "start"]
    if not starts:
        return {"batch": batch, "state": "unusable", "path": path,
                "why": "no `start` record -- the file was truncated under a "
                       "run that was still writing it, so what is left is a "
                       "fragment, not a run"}
    gen = ev[starts[-1]:]
    run_id = gen[0].get("run")
    strays = {e.get("run") for e in gen} - {run_id}
    start_t = gen[0]["time"]
    collected = next((e["n"] for e in gen if e["event"] == "collected"), None)
    done = next((e for e in gen if e["event"] == "done"), None)
    tests = [e for e in gen if e["event"] == "test"]
    # A test record, or a file that failed to collect: each a result, and a
    # collection failure is a failure -- it explains the exit code.
    results = [e for e in gen if e["event"] in ("test", "collect")]
    last_t = max((e["time"] for e in gen), default=start_t)
    counts = {"passed": 0, "failed": 0, "skipped": 0, "xfailed": 0}
    for e in results:
        counts[e["outcome"]] = counts.get(e["outcome"], 0) + 1
    # `ran` COUNTS TESTS, NOT RECORDS.  A teardown failure is an extra record
    # against a test that already has a CALL record; so is a worker that died
    # in a test's teardown, after its call was recorded -- xdist reports that
    # test again, as crashed.  Counting records let `ran` reach `collected`
    # while the dead worker's next test never ran, and the run read `done`.
    # Each still counts as a failure, because it is one.
    ran = len({e["nodeid"] for e in tests
               if not e["nodeid"].endswith(TEARDOWN)})

    if strays:
        state = "interleaved"
        why = (f"records from {len(strays) + 1} runs share this generation "
               f"({ran} test records cannot be attributed)")
    elif collected is None:
        state = "unusable"
        why = ("no `collected` record -- collection never finished, so there "
               "is no total to compare against")
    elif done and ran < collected:
        state = "partial"
        why = (f"the run stopped after {ran} of {collected} collected tests "
               f"(exit {done['exitstatus']}); this is NOT a suite result")
    elif done and done["exitstatus"] != 0 and counts["failed"] == 0:
        # THE EXIT CODE IS EVIDENCE TOO, AND IT OUTRANKS THE COUNTS.
        # pytest exits non-zero for things that never become a test record:
        # a session-scoped fixture raising in teardown (the conftest canaries
        # that guard the config dir, the checkout and the conda envs), an
        # internal error, a plugin error.  Printing `FAIL 0` there reported a
        # fired canary as a clean suite on 2026-09-22.  `status` now refuses
        # to call it done -- the discrepancy IS the finding.
        state = "unexplained"
        why = (f"pytest exited {done['exitstatus']} but no test was recorded "
               f"as failed. Something outside a test's call failed -- most "
               f"likely a session-scoped fixture raising in teardown (the "
               f"`the_suite_leaves_your_*_alone` canaries in "
               f"`tests/conftest.py`), an internal error, or a plugin error. "
               f"This is NOT green: read the runner's own stdout.")
    elif done:
        state = "done"
        why = None
    elif _writer_is_alive(gen[0], path):
        state = "running"
        why = None
    else:
        state = "abandoned"
        why = (f"no `done` record and the run's process is gone -- it was "
               f"killed or crashed after {ran} tests; the counts below are "
               f"a fragment")

    return {
        "batch": batch,
        "state": state,
        "why": why,
        "run": run_id,
        "exitstatus": done["exitstatus"] if done else None,
        "collected": collected,
        "ran": ran,
        "remaining": (collected - ran) if collected is not None else None,
        "passed": counts["passed"],
        "failed": counts["failed"],
        "skipped": counts["skipped"],
        "xfailed": counts["xfailed"],
        # WHY EACH WAS NOT RUN, or was expected to fail: counted by reason.
        "not_run": Counter(e.get("reason") or "no reason given" for e in results
                           if e["outcome"] in ("skipped", "xfailed")),
        "elapsed": round((last_t - start_t), 1),
        "ran_at": start_t,
        "code": gen[0].get("code"),
        "asked": gen[0].get("asked") or [],
        "failed_ids": [(e["nodeid"], e.get("reason", "")) for e in results
                       if e["outcome"] == "failed"],
        "path": path,
    }


def _last_failed_names_a_file():
    """Does pytest's last-failed list name a test file in this tree?

    When it names none -- empty after a green run, or holding only what no
    test is (``gw1``: xdist's own report of workers that disagreed, the id of
    a file since deleted) -- pytest's ``--last-failed`` selects nothing it
    knows and runs EVERY test instead.  ``run lf`` asks first.
    """
    path = os.path.join(REPO, ".pytest_cache", "v", "cache", "lastfailed")
    try:
        with open(path) as fh:
            ids = json.load(fh)
    except (OSError, ValueError):
        return False
    return any(os.path.isfile(os.path.join(REPO, nid.split("::", 1)[0]))
               for nid in ids)


def cmd_run(args):
    os.makedirs(PROGRESS_DIR, exist_ok=True)
    extra = args.targets
    workers = args.workers
    if args.batch == "lf":
        if not _last_failed_names_a_file():
            print("[testrun] lf: the last-failed list names no test file "
                  "here -- nothing to rerun.", flush=True)
            return 0
        sel = ["tests/", "--last-failed", "--last-failed-no-failures", "none"]
        batch_file = "lf"
        # One process: the failures are picked by id as the tests are
        # collected, and in a worker every id carries its group.
        workers = 1
    elif args.batch in BATCHES:
        if args.batch == "field" and not os.environ.get(
                "MOLBUILDER_FIELD_RECORD"):
            print("[testrun] field: name the record probed on the target "
                  "machine -- MOLBUILDER_FIELD_RECORD=<record> "
                  "(docs/process/testing.md § 0, tier 2)", file=sys.stderr)
            return 2
        # A PART OF A BATCH IS NOT THE BATCH: its file is the targeted set's,
        # or `status` would call twelve tests the e2e batch.
        sel = list(BATCHES[args.batch]) if not extra else list(extra)
        batch_file = args.batch if not extra else "custom"
    else:
        # treat the batch token as an explicit target path
        sel = [args.batch] + list(extra)
        batch_file = "custom"
    prog = _progress_path(batch_file)
    if workers > 1 and importlib.util.find_spec("xdist") is None:
        print("[testrun] REFUSING: spreading the run needs pytest-xdist, which "
              "this env does not have.", file=sys.stderr)
        from molbuilder.envs.hints import fix_cmd
        print('[testrun]   install what the env declares: '
              + fix_cmd('repair', 'molbuilder'), file=sys.stderr)
        print("[testrun]   or run in one process: --workers 1", file=sys.stderr)
        return 2

    # One run per batch.  Two runs of the same batch append to one progress
    # file, and the interleaved events make `status` nonsense -- more tests
    # "ran" than were collected, the two runs' failures mixed, and the first
    # run's "done" reported while the second is still going.  That cost real
    # debugging time on 2026-07-29.  (Different batches are fine and intended:
    # separate files, separate locks.)
    lock = _acquire_batch_lock(batch_file)
    if lock is None:
        holder = _lock_holder(batch_file)
        who = f" (pid {holder})" if holder else ""
        if not args.force:
            print(f"[testrun] REFUSING: batch {batch_file!r} is already "
                  f"running{who}.", file=sys.stderr)
            print('[testrun]   watch it: "${CONDA_PREFIX:?}/bin/python" '
                  f"tools/testrun.py status {batch_file}", file=sys.stderr)
            print(f"[testrun] Two runs of one batch share {prog} and make the "
                  f"counts meaningless.  Pass --force to run anyway.",
                  file=sys.stderr)
            return 2
        print(f"[testrun] --force: second {batch_file} run alongside the one "
              f"already going{who}; both write {prog}, so `status "
              f"{batch_file}` interleaves them until the older exits.",
              file=sys.stderr)

    cmd = [sys.executable, "-m", "pytest", *sel,
           "-p", "tools.progress_plugin", f"--progress-file={prog}",
           "-q", "-rf", "--tb=line"]
    if workers > 1:
        # A WORKER THAT DIES ENDS THE RUN: the groups the live workers hold
        # finish, and none is handed out again.  A replacement is wrong when
        # the dead worker had finished groups: xdist 3.8.0 hands those back
        # as work, the replacement is given one with nothing left in it, and
        # the run waits for ever (measured 2026-09-30, `testing.md` § 6.1a).
        cmd += ["-n", str(workers), "--dist", "loadgroup",
                "--max-worker-restart", "0"]
    print(f"[testrun] batch={batch_file}  workers={workers}  progress={prog}",
          flush=True)
    print("[testrun] " + " ".join(cmd), flush=True)
    # cache provider ON (default) so `run lf` works.
    #
    # ``lock`` stays in scope until this returns -- that is what holds it for
    # the run's duration; the kernel drops it however we exit.  On the --force
    # path it is None (the first run still holds it), so a THIRD run sees the
    # batch as free and is allowed too.  That is the honest consequence of
    # --force: it means "I accept an interleaved progress file", and pretending
    # to serialise the forced runs against each other would be a half-guarantee
    # worse than none.
    return subprocess.call(cmd, cwd=REPO)


def cmd_status(args):
    """Print each batch's state.  Non-zero when any batch cannot be trusted.

    A number that reads like a result is printed ONLY for ``done``; everything
    else leads with what is wrong with the file, because the failure this guards
    against was a believable-looking count.  So is a true count of other code:
    a ``done`` from a week ago says so, or it reads as today's.
    """
    batches = [args.batch] if args.batch else _known_batches()
    if not batches:
        print("no progress files under .test-progress/ yet")
        return 0
    untrustworthy = False
    code = code_now()
    for b in batches:
        s = _summarise(b, _progress_path(b))
        if s["state"] == "no-data":
            print(f"[{b}] no data")
            continue
        if s["state"] in ("unusable", "interleaved", "abandoned"):
            untrustworthy = True
            print(f"[{b}] {s['state'].upper()} -- not a suite result")
            print(f"      {s['why']}")
            if s["state"] == "abandoned":
                print(f"      ran {s['ran']}/{s['collected']}  "
                      f"pass {s['passed']}  FAIL {s['failed']}  "
                      f"skip {s['skipped']}  xfail {s['xfailed']}")
            print(f"      {s['path']}")
            if args.fails and s.get("failed_ids"):
                print(f"      ({len(s['failed_ids'])} failure records are "
                      f"still real; ids below)")
                for nid, reason in s["failed_ids"]:
                    print(f"    FAIL {nid}")
                    if reason:
                        print(f"         -> {reason}")
            continue
        loud = s["state"] in ("partial", "unexplained")
        # ONLY A FINISHED RUN'S COUNTS CAN READ AS A RESULT, so only they are
        # held to the code they ran on.
        done_on = None
        if s["state"] == "done":
            done_on = ("unknown" if s["code"] is None or code is None
                       else "other" if s["code"] != code else None)
        label = ("done, ON OTHER CODE" if done_on == "other"
                 else "done, ON CODE NOT KNOWN" if done_on == "unknown"
                 else s["state"].upper() if loud else s["state"])
        head = (f"[{b}] {label}"
                + (f" (exit {s['exitstatus']})" if s['exitstatus'] is not None else "")
                + f" | {s['ran']}/{s['collected']} ran"
                + f" | pass {s['passed']}  FAIL {s['failed']}  skip {s['skipped']}"
                + (f"  xfail {s['xfailed']}" if s["xfailed"] else "")
                + f" | {s['elapsed']}s"
                + f" | ran {datetime.fromtimestamp(s['ran_at']):%Y-%m-%d %H:%M}")
        print(head)
        if loud:
            untrustworthy = True
            print(f"      {s['why']}")
        if done_on:
            untrustworthy = True
            print("      the checkout has changed since this run: its numbers "
                  "are not about the code here" if done_on == "other" else
                  "      this cannot say which code the run was of, so its "
                  "numbers may not be about the code here")
        if b == "custom" and s["asked"]:
            print(f"      a part, not the suite: {' '.join(s['asked'][:6])}"
                  + (f" and {len(s['asked']) - 6} more"
                     if len(s["asked"]) > 6 else ""))
        for reason, n in s["not_run"].most_common():
            print(f"      not run or expected to fail, {n}: {reason}")
        if args.fails and s["failed_ids"]:
            for nid, reason in s["failed_ids"]:
                print(f"    FAIL {nid}")
                if reason:
                    print(f"         -> {reason}")
    return 1 if untrustworthy else 0


def cmd_failed(args):
    b = args.batch or "e2e"
    s = _summarise(b, _progress_path(b))
    for nid, _reason in s.get("failed_ids", []):
        print(nid)
    return 0


def _known_batches():
    if not os.path.isdir(PROGRESS_DIR):
        return []
    return sorted(f[:-6] for f in os.listdir(PROGRESS_DIR) if f.endswith(".jsonl"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)

    pr = sub.add_parser("run", help="launch a batch with live progress")
    pr.add_argument("batch",
                    help="none2e | field | e2e | all | lf | <target path>")
    pr.add_argument("targets", nargs="*", help="explicit pytest targets/args")
    pr.add_argument("--force", action="store_true",
                    help="run even if this batch is already running "
                         "(their progress files will interleave)")
    pr.add_argument("--workers", type=int, default=_default_workers(),
                    help="processes to spread the run over (default: a "
                         "quarter of the cores, at most 8; 1 = one "
                         "process; lf always runs in one)")
    pr.set_defaults(func=cmd_run)

    ps = sub.add_parser("status", help="summarise live progress")
    ps.add_argument("batch", nargs="?", help="one batch, or all if omitted")
    ps.add_argument("--fails", action="store_true", help="list failed ids + reasons")
    ps.set_defaults(func=cmd_status)

    pf = sub.add_parser("failed", help="print bare failed node-ids for a batch")
    pf.add_argument("batch", nargs="?", help="batch name (default e2e)")
    pf.set_defaults(func=cmd_failed)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
