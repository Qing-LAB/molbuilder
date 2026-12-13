"""`job-request.json` carries WHEN a calculation should say something.

**Why the key exists.** The monitor has carried a notifier hook since it was
written, and `job-contracts.md` calls it *"the deliberate customization
point… why nobody has to be at the cluster. A run that ends at 3am can say
so."*  What it never had was a cadence anyone would want or a place to set
one: the hook fired on every changed sample, so a webhook configured against
it would have sent a message every ten seconds for the length of a run.

`notify` is where the answer lives (`job_request.Notify`): fire when an SCF cycle
converges, fire every N hours, or neither.  Finish is not settable — a run
ending always reports, which is the reason the hook exists at all.

**What is deliberately NOT here: the destination and its credential.**  This
file travels — to a cluster, into a handoff bundle, to whoever is handed the
calculation.  A policy is safe to carry; a token is not.  The URL and its
secret live in **`config_dir()/notify`**, mode `0600`, on the machine that
runs the job, and the split is what keeps the rest of the record shareable
(`web/this-machine.md`, which owns that file; `run-reports.md` § 3 owns its
format).
"""
from __future__ import annotations

import pytest

from molbuilder.job_request import Notify, from_dict
from support.road import one_stage_h2, request_with


@pytest.fixture
def h2(tmp_path, monkeypatch):
    """`support.road.one_stage_h2`: ``h2.task``, ``h2.request``."""
    return one_stage_h2(tmp_path, monkeypatch)


def _block(**stated) -> dict:
    """A notify block WHOLE, as every description writes one
    (`run-reports.md` § 3.0): its four values, ``null`` for
    never, ``["*"]`` for every channel and every field, with ``stated``
    over them."""
    return {"on_scf_converged": False, "every_hours": None,
            "channels": ["*"], "report": ["*"], **stated}


# --------------------------------------------------------------------- #
#  the shape on disk                                                     #
# --------------------------------------------------------------------- #

def test_both_triggers_round_trip(h2):
    t = request_with(h2, notify=_block(on_scf_converged=True, every_hours=6))
    assert t.notify == Notify(on_scf_converged=True, every_hours=6.0)
    assert from_dict(t.to_dict(), h2.task).notify == t.notify


def test_the_triggers_are_independent_not_a_choice(h2):
    """They combine with OR — checkboxes, not a picker.  Either alone is a
    valid policy, and so is both."""
    scf_only = request_with(h2, notify=_block(on_scf_converged=True))
    assert scf_only.notify.on_scf_converged
    assert scf_only.notify.every_hours is None

    clock_only = request_with(h2, notify=_block(every_hours=2))
    assert clock_only.notify.every_hours == 2.0
    assert not clock_only.notify.on_scf_converged

    for t in (scf_only, clock_only):
        assert from_dict(t.to_dict(), h2.task).notify == t.notify


def test_absent_is_a_state_and_writes_no_key(h2):
    """A description that reports on nothing must round-trip BYTE-identical,
    or a file that asks for nothing changes on first save and
    "off" acquires a second spelling on disk."""
    t = request_with(h2)
    assert t.notify is None
    assert "notify" not in t.to_dict()


def test_a_block_with_every_trigger_off_is_still_a_block(h2):
    """A block reports the start and the end at least (`run-reports.md`
    § 2) -- so one whose triggers are all off is a block, kept and written
    whole, never read as no block."""
    t = request_with(h2, notify=_block())
    assert t.notify is not None
    assert t.to_dict()["notify"] == _block()


def test_a_block_that_leaves_a_key_out_is_refused_naming_it(h2):
    """A block states all four -- otherwise an explicit choice and a key
    left out are the same bytes."""
    with pytest.raises(ValueError, match="'every_hours', 'channels', "
                                         "'report'"):
        request_with(h2, notify={"on_scf_converged": True})


# --------------------------------------------------------------------- #
#  what it refuses, and why each refusal is worth its line                #
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("bad,expect", [
    ({"on_scf_converged": "yes"}, "true or false"),
    ({"on_scf_converged": 1},     "true or false"),
    ({"every_hours": "6h"},       "number of HOURS"),
    ({"every_hours": "6"},        "number of HOURS"),
    ({"every_hours": True},       "number of HOURS"),
])
def test_a_value_of_the_wrong_type_is_refused_by_name(bad, expect, h2):
    """Not coerced.  A record exists so a person can read it and know what
    their job will do; `"true"` accepted as a boolean makes a file that
    reads one way and behaves another.

    ``True`` is refused for ``every_hours`` specifically because Python
    would otherwise take it as 1 -- notify every hour, from a value that
    was meant as a checkbox.
    """
    with pytest.raises(ValueError, match=expect):
        request_with(h2, notify=_block(**bad))


@pytest.mark.parametrize("hours", [-2, 0])
def test_a_period_that_is_not_positive_is_refused(hours, h2):
    """There is no reading of "every minus two hours" or "every 0 hours",
    and a timer armed with either fires on every pass -- the noise this
    block exists to stop.  Never is ``null`` (W57 R10)."""
    with pytest.raises(ValueError, match="positive number of hours"):
        request_with(h2, notify=_block(every_hours=hours))


def test_an_empty_block_is_refused_rather_than_read_as_off(h2):
    """No block already means no notification.  Accepting `{}` as a second
    way to say it is how one state grows two spellings."""
    with pytest.raises(ValueError, match="non-empty object"):
        request_with(h2, notify={})


def test_a_misspelled_trigger_is_refused_with_the_near_miss(h2):
    """§ 6.1 rule 1 -- an unknown key is never ignored: refused to an acting
    verb, said to a reader (`execution/job-contracts.md` § 6.1b).  Ignored,
    a typo is a calculation that silently reports nothing while its file
    appears to ask for reports."""
    from molbuilder import persist
    with pytest.warns(UserWarning) as said:
        request_with(h2, notify={**_block(), "on_scf_convrged": True})
    assert any("on_scf_convrged" in str(n.message) and "on_scf_converged"
               in str(n.message) for n in said), said
    with persist.acting("prep"), pytest.raises(ValueError,
                                         match="on_scf_converged"):
        request_with(h2, notify={**_block(), "on_scf_convrged": True})


# --------------------------------------------------------------------- #
#  which channels -- every, none, or these                               #
# --------------------------------------------------------------------- #

def test_names_round_trip_and_are_deduplicated(h2):
    """A name is a label the person chose on the machine that runs the job.
    It grants nothing, so it may travel where an address may not."""
    t = request_with(h2, notify=_block(channels=["slack", "lab", "slack"]))
    assert t.notify.channels == ("slack", "lab")
    assert from_dict(t.to_dict(), h2.task).notify == t.notify


def test_every_channel_is_written_as_a_star(h2):
    """*Every channel the running machine has* is written ``["*"]`` and read
    back as every channel (``None``)."""
    t = request_with(h2, notify=_block(on_scf_converged=True))
    assert t.notify.channels is None
    assert t.to_dict()["notify"]["channels"] == ["*"]
    assert from_dict(t.to_dict(), h2.task).notify == t.notify


def test_an_EMPTY_list_survives_the_round_trip(h2):
    """`[]` and `["*"]` are two INTENTIONS: send this calculation nowhere,
    versus send it everywhere the running machine can reach
    (`run-reports.md` § 3.0).  Read as the other, it would send reports to
    every channel the person had just unticked, from a description that
    says so in as many words.
    """
    t = request_with(h2, notify=_block(channels=[]))
    assert t.notify.channels == ()
    assert t.to_dict()["notify"]["channels"] == []
    assert from_dict(t.to_dict(), h2.task).notify.channels == ()


@pytest.mark.parametrize("bad,why", [
    ("slack",          "a bare string, not a list"),
    ([3],              "not a name"),
    (["*", "slack"],   "every channel stands alone, never beside names"),
    (["has space"],    "would not survive the monitor's command line"),
    (["a/b"],          "a slash means a different thing in a path"),
    ({"slack": True},  "an object, not a list"),
])
def test_a_channel_list_that_could_not_travel_is_refused(bad, why, h2):
    """A name is written into this file, read back out of it, and rendered
    into the monitor's command line.  Anything outside the rule would mean
    one thing here and another in the shell."""
    with pytest.raises(ValueError):
        request_with(h2, notify=_block(channels=bad))


def test_the_destination_is_not_a_field_here(h2):
    """The credential must have no home in this record.  A URL or a token
    key would be accepted-and-ignored without the allowlist, which is the
    worst outcome: it looks configured and sends nothing, and the secret
    travels anyway.  An acting verb refuses it (`execution/job-contracts.md`
    § 6.1b)."""
    from molbuilder import persist
    for secret_ish in ("url", "webhook", "token", "notify_url"):
        with persist.acting("prep"), pytest.raises(ValueError, match="unknown key"):
            request_with(h2, notify={**_block(on_scf_converged=True),
                                     secret_ish: "x"})


def test_finish_is_not_settable(h2):
    """A run ending always reports.  Offering a switch for it would let
    someone turn off the one message the hook exists to deliver.  An acting
    verb refuses the key (`execution/job-contracts.md` § 6.1b)."""
    from molbuilder import persist
    with persist.acting("prep"), pytest.raises(ValueError, match="unknown key"):
        request_with(h2, notify={"on_finish": False})


# --------------------------------------------------------------------- #
#  WHAT each report carries (`job-request.md` § 3.5)                          #
#                                                                        #
#  `notify` says WHEN and TO WHOM; `report` says WHAT IS IN IT.          #
# --------------------------------------------------------------------- #

def test_a_field_selection_survives_the_round_trip(h2):
    """**The defect this closes.** `task.of` parsed `notify.report` and
    `to_dict` did not write it, so a description carrying a selection lost
    it the first time anything read and wrote the file -- which the task-setup
    tab does on every save.  No error anywhere; the ticks simply were not
    there when you came back.
    """
    t = request_with(h2, notify=_block(every_hours=6, channels=["lab"],
                                       report=["energy", "n_iters"]))
    assert t.notify.report == ("energy", "n_iters")
    assert t.to_dict()["notify"]["report"] == ["energy", "n_iters"], (
        "the selection was parsed and then not written: "
        + repr(t.to_dict()["notify"]))
    assert from_dict(t.to_dict(), h2.task).notify == t.notify


def test_EVERY_field_is_a_star_and_an_EMPTY_LIST_is_the_summary_alone(h2):
    """Two states, both written (§ 6.9): ``["*"]`` is *everything the
    monitor could determine*, ``[]`` the name, the state and the summary
    line with no field grid.
    """
    every = request_with(h2, notify=_block(every_hours=1))
    assert every.notify.report is None
    assert every.to_dict()["notify"]["report"] == ["*"]

    empty = request_with(h2, notify=_block(every_hours=1, report=[]))
    assert empty.notify.report == ()
    assert empty.to_dict()["notify"]["report"] == [], (
        "the empty list was dropped, so 'the summary line alone' came back "
        "meaning 'every field'")
    assert from_dict(empty.to_dict(), h2.task).notify.report == ()


@pytest.mark.parametrize("bad,why", [
    ("energy",              "a bare string, not a list"),
    ({"energy": True},      "an object, not a list"),
    (["wall_time"],         "a plausible name that is not a report field"),
    (["name"],              "the name is always sent and is not settable"),
    (["job_id"],            "nor is the job id"),
])
def test_a_field_that_is_not_a_report_field_is_refused_by_name(bad, why, h2):
    """One vocabulary (§ 6.9): what you tick, what travels, and what a
    listener parses are the same words, so a name outside them is refused
    at save rather than silently producing a report without it.

    `name` and `job_id` are in this list on purpose: they ARE in every
    report, and that is precisely why they are not selectable -- a report you
    cannot attribute to a job is a notification you have to go and look up.
    """
    with pytest.raises(ValueError):
        request_with(h2, notify=_block(report=bad))


def test_the_refusal_names_the_fields_that_do_exist(h2):
    """A refusal that does not say what IS allowed makes the person guess."""
    from molbuilder.report_fields import NAMES
    with pytest.raises(ValueError) as exc:
        request_with(h2, notify=_block(report=["nonsense"]))
    said = str(exc.value)
    for item in NAMES:
        assert item in said, (
            f"the refusal does not name {item!r}, so the reader cannot tell "
            f"what to write instead: {said}")


def test_a_repeated_field_is_kept_once_and_in_order(h2):
    """The same rule the channel names follow -- a list is a set with an
    order, and a duplicate is a slip rather than a second request."""
    t = request_with(h2, notify=_block(report=["energy", "n_iters", "energy"]))
    assert t.notify.report == ("energy", "n_iters")
