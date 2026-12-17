"""What a stage builds on: the kinds whose rungs take their inputs from
their own kind -- never from a run a person names -- refuse ``--from`` and
``--cold`` before anything is written (`docs/execution/job-system.md`
§ 5.4).

PREVENTS: a transport rung's gather and a named run's carry written into one
attempt (taken until 2026-10-05); a vibration's one stage started from a
`freq` run's `.XV`, a displaced geometry, or "cold" at a first launch that
has nothing to start cold from (`engines/vibration.md` § 5.11, part 6).
"""
from __future__ import annotations

import pytest

from support.junction import bridged_chain
from support.road import described, road_tree


def _transport(tmp_path, monkeypatch):
    """A transport calculation described on the road's bridged chain."""
    junction = {**bridged_chain(), "info": {"calculation": {"contract": {}}}}
    return described(road_tree(tmp_path, monkeypatch, structure=junction),
                     calculation="transport", name="T")


def _vibration(tmp_path, monkeypatch):
    """A SIESTA vibration of the road's H2, described."""
    return described(road_tree(tmp_path, monkeypatch),
                     calculation="vibration", name="V")


@pytest.mark.parametrize("task, stage, words", [
    (_transport, "device", "takes its inputs from the stages upstream"),
    (_vibration, "freq", "builds on the calculation's structure"),
], ids=["a transport rung", "a SIESTA vibration's one stage"])
def test_a_linked_stage_takes_no_from_or_cold(tmp_path, monkeypatch, task,
                                              stage, words):
    """A linked kind's inputs are its kind's -- a transport rung's gathered
    from the rungs upstream, a vibration's one stage built on the
    calculation's structure, its phases joined inside its run -- so
    ``--from`` and ``--cold`` name nothing it can take: refused by the one
    hand-over door, naming why, before anything is written.

    Asked of the calculation the road described, as prep and launch ask
    the hand-over door, before the calculation's own files are read."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.continuation import continuation_answer
    calc = open_calculation(task(tmp_path, monkeypatch))
    for asked in ({"from_attempt": "01_seed/run-0"}, {"cold": True}):
        got, refused = continuation_answer(calc, stage, **asked)
        assert got is None and refused and words in refused, refused
