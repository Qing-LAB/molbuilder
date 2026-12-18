"""`job-request.json` carries what this calculation asks the scheduler for.

**Why the key exists.** Five Sol jobs (62039301-05, 2026-08-23) died against
limits nobody chose: a per-GPU memory default, and a wall the framework
invented.  The two numbers had no home that travelled with the calculation,
so the Task-setup tab could not set them and `prep` could not learn them --
every launch had to be told again, and a launch that forgot was a launch
that guessed.

`allocation` is that home (`job_request.Allocation`): the queue, the wall, the
memory, spelled as a person types them.
"""
from __future__ import annotations


import pytest

from molbuilder.job_request import Allocation, from_dict
from support.road import one_stage_h2, request_with


@pytest.fixture
def h2(tmp_path, monkeypatch):
    """`support.road.one_stage_h2`: ``h2.task``, ``h2.request``."""
    return one_stage_h2(tmp_path, monkeypatch)


# --------------------------------------------------------------------- #
#  the shape on disk                                                     #
# --------------------------------------------------------------------- #

def test_the_three_asks_round_trip(h2):
    t = request_with(h2, allocation={"domain": "htc", "time": "4h",
                                     "mem": "128G"})
    # "4h" is what a person types; the record holds SLURM's spelling,
    # normalised on the way in (job_request.Allocation, 2026-08-24).
    assert t.allocation == Allocation(
        domain="htc", time="0-04:00:00", mem="128G")
    assert from_dict(t.to_dict(), h2.task).allocation == t.allocation


def test_absent_is_a_state_and_writes_no_key(h2):
    """A description that asks for nothing must round-trip BYTE-identical --
    otherwise a file that asks for nothing changes on first save, and
    "unstated" acquires a second spelling on disk (submission.md S1)."""
    t = request_with(h2)
    assert not t.allocation
    assert "allocation" not in t.to_dict()


def test_a_partial_ask_writes_only_what_was_said(h2):
    """Stating the queue is not stating the memory.  Each field is absent on
    its own, so an unstated one cannot be read back as a chosen empty."""
    t = request_with(h2, allocation={"domain": "htc"})
    assert t.to_dict()["allocation"] == {"domain": "htc"}


def test_the_record_holds_ONE_SPELLING_AND_IT_IS_SLURMS(h2):
    """User, 2026-08-24: *"your record should set unified time format while
    it is the UI that can do some translation for human readability/input"*.

    The two vocabularies DISAGREE -- `04:30` is four minutes thirty to SLURM
    and four and a half hours to a person -- so the file holds one.

    A person still types `"0.5T"`; it is normalised at the door."""
    t = request_with(h2, allocation={"time": "7-00:00:00", "mem": "0.5T"})
    assert t.to_dict()["allocation"] == {"time": "7-00:00:00", "mem": "512G"}


def test_a_human_spelling_is_accepted_at_the_door_and_normalised(h2):
    """A hand-edited file is a human edge too, so the reader takes what a
    person would type -- and returns the record's spelling."""
    t = request_with(h2, allocation={"time": "4h", "mem": "80GB"})
    assert t.to_dict()["allocation"] == {"time": "0-04:00:00", "mem": "80G"}


def test_a_launch_shape_here_is_sent_to_the_block_that_owns_it(h2):
    """`stages.md` § 6.8d: ranks, threads and GPUs are the run card's
    (`execution`, one value) and a benchmark's axes (`bench`, several).  This
    block is the SCHEDULER's ask.

    The refusal has to say that, because it is not a typo: `mpi_np` is a real
    setting in the wrong block, and "unknown key" alone sends a person
    looking for a spelling mistake they did not make.  Refused to an acting
    verb, said to a reader (`execution/job-contracts.md` § 6.1b) -- in the
    same words."""
    from molbuilder import persist
    for value in ([4, 8], 8):
        with pytest.warns(UserWarning) as notes:
            request_with(h2, allocation={"mpi_np": value})
        assert any("run card" in str(n.message) and "`execution`"
                   in str(n.message) for n in notes), notes
        with persist.acting("prep"), pytest.raises(Exception) as e:
            request_with(h2, allocation={"mpi_np": value})
        said = str(e.value)
        assert "run card" in said and "`execution`" in said, said

    # and a real typo still gets the near-miss, not the lecture
    with persist.acting("prep"), pytest.raises(Exception) as e:
        request_with(h2, allocation={"tyme": "4h"})
    assert "did you mean 'time'" in str(e.value) and "bench" not in str(e.value)


class TestTheRunsConditionIsOneValueEach:
    """`stages.md` § 6.8d.  `bench` and `execution` are one vocabulary at two
    arities, so the ARITY is what tells them apart -- and a list in the wrong
    one has to say which block it belongs in, because "invalid" would send a
    person hunting for a typo instead of to the other lane."""

    def test_a_list_is_refused_and_names_the_block_it_belongs_in(self, h2):
        with pytest.raises(Exception) as e:
            request_with(h2, execution={"mpi_np": [4, 8]})
        assert "ONE value" in str(e.value) and "bench" in str(e.value), e.value

    def test_a_single_point_list_is_refused_too(self, h2):
        """A one-item list is still `bench`'s shape.  Accepting it would make
        two spellings of one thing, and the next reader would have to check
        both."""
        with pytest.raises(Exception) as e:
            request_with(h2, execution={"mpi_np": [8]})
        assert "ONE value" in str(e.value)

    def test_a_scalar_is_what_it_takes(self, h2):
        t = request_with(h2, execution={"mpi_np": 8,
                                        "diag_algorithm": "ELPA-2STAGE"})
        assert t.execution == {"mpi_np": 8, "diag_algorithm": "ELPA-2STAGE"}
        assert t.to_dict()["execution"] == t.execution

    def test_a_name_that_is_not_an_execution_setting_is_refused(self, h2):
        """Membership is the catalogue's, checked where the vocabulary is
        (`validation/task.py`) -- the same split `bench` makes.  A physics
        value here would otherwise ride to prep and land in a deck as
        something nobody can read back."""
        from molbuilder.validation.task import preflight
        found = [i for i in preflight(
                     h2.task,
                     request=request_with(h2, execution={"mesh_cutoff": 400}))
                 if "execution" in (i.where or "")]
        assert found, "a physics value passed as a run condition"
        assert "not an execution setting" in found[0].message
        # and it says where it DOES belong, rather than only that it is wrong
        assert "template" in found[0].message

    def test_the_two_LANE_ASKS_are_admitted_and_mem_is_not(self, h2):
        """`stages.md` § 6.8e -- the membership door, both directions.

        `time` and `domain` are not catalogue items (no engine has an opinion
        about a wall clock or a queue) and are admitted by name, because a
        BENCH and a RUN want different ones: a trial's steps are cut so it
        wants minutes; the run wants days.

        `mem` is refused, and that is the load-bearing half.  A trial and a
        run compute the same system with the same basis and hold about the
        same amount, so a second home for it would be a second place to look
        and no new answer -- and two places to write one value is how a run
        ends up asking for something nobody typed."""
        from molbuilder.validation.task import preflight

        def _bad(block):
            return [i for i in preflight(
                        h2.task, request=request_with(h2, execution=block))
                    if "execution" in (i.where or "")]

        assert not _bad({"time": "2-00:00:00"}), "a run may state its wall"
        assert not _bad({"domain": "public"}), "a run may state its queue"

        found = _bad({"mem": "256G"})
        assert found, "`mem` was admitted to `execution` -- it has one home"
        assert "not an execution setting" in found[0].message

    def test_absent_writes_no_key(self, h2):
        """Absent-is-a-state: a description that runs at the wrapper's own
        policy round-trips without gaining a block."""
        assert "execution" not in request_with(h2).to_dict()


def test_a_number_is_refused_with_the_spelling_it_wants(h2):
    """`{"mem": 128}` is ambiguous -- 128 what? -- so it is refused rather
    than guessed at."""
    with pytest.raises(Exception) as e:
        request_with(h2, allocation={"mem": 128})
    assert "mem" in str(e.value)


def test_an_unreadable_ask_names_its_field(h2):
    """A wall no spelling reads is refused at the door, naming the field --
    never baked into a job for launch to refuse later (Sol, 2026-08-24)."""
    with pytest.raises(Exception) as e:
        request_with(h2, allocation={"time": "banana"})
    assert "allocation.time" in str(e.value)


def test_an_empty_object_is_refused_as_a_second_spelling_of_absent(h2):
    with pytest.raises(Exception) as e:
        request_with(h2, allocation={})
    assert "allocation" in str(e.value)


def test_a_queue_this_machine_never_heard_of_is_ACCEPTED(h2):
    """Shape only.  A description written for Sol is opened on a laptop, and
    refusing it there for naming `htc` would refuse a file that is perfectly
    correct where it is going."""
    asked = request_with(h2, allocation={"domain": "no-such-queue"})
    assert asked.allocation.domain == "no-such-queue"


# What prep does with it -- a flag wins FIELD by field, an unstated one
# leaving the file's answer standing -- is held through prep itself: the
# launch table's "a prep flag states what the description does not"
# (`launch_values.toml`) and the launch door's `--time 10m` sent as
# `-t 0-00:10:00` (`test_launch_door.py`).


# --------------------------------------------------------------------- #
#  the benchmark's own queue and time limit (`job-request.md` § 3.4a)    #
# --------------------------------------------------------------------- #

def test_the_benchmarks_own_queue_and_time_limit_round_trip(h2):
    """`job-request.md` § 3.4a: `bench_allocation` holds the benchmark's own
    queue and time limit, read as a run card's are -- the time limit typed
    as a person types it and held in SLURM's spelling -- beside the
    calculation's `allocation`, which it leaves as it was."""
    t = request_with(h2, allocation={"domain": "public", "time": "7-00:00:00",
                                     "mem": "128G"},
                     bench_allocation={"domain": "htc", "time": "1h"})
    assert t.bench_allocation == Allocation(domain="htc", time="0-01:00:00")
    assert t.allocation == Allocation(domain="public", time="7-00:00:00",
                                      mem="128G")
    assert t.to_dict()["bench_allocation"] == {"domain": "htc",
                                               "time": "0-01:00:00"}
    assert from_dict(t.to_dict(), h2.task).bench_allocation \
        == t.bench_allocation


@pytest.mark.parametrize("key", ["mem", "gpu_binding"])
def test_the_benchmarks_memory_and_binding_are_the_calculations(h2, key):
    """`job-request.md` § 3.4a: memory and the GPU binding do not differ
    between measuring and running, so `bench_allocation` holds neither -- a
    key of `allocation` here is said to a reader and refused to an acting
    verb, in the same words, naming `allocation` (`job-contracts.md`
    § 6.1b)."""
    from molbuilder import persist
    value = {"mem": "64G", "gpu_binding": False}[key]
    with pytest.warns(UserWarning) as notes:
        request_with(h2, bench_allocation={"time": "1h", key: value})
    assert any("bench_allocation" in str(n.message)
               and "the calculation's (`allocation`)" in str(n.message)
               for n in notes), [str(n.message) for n in notes]
    with persist.acting("prep"), pytest.raises(Exception) as e:
        request_with(h2, bench_allocation={"time": "1h", key: value})
    said = str(e.value)
    assert "bench_allocation" in said and key in said \
        and "the calculation's (`allocation`)" in said, said
