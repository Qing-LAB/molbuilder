"""Unit tests for ``lib/results/file-picker.js`` driven via node.

What stays here is the picker's own logic on what a presenter answers: how
entries are bucketed into headings and the headings ordered, and an entry's
label.  The presenters are the page's own -- the registry and the result
presenters `results.html` loads, each claiming a file by the server's
answer about it (`presenters.md` § 2: its ``parser``, its ``role``, the
folder's engine words and noun); the entries are listed files as the picker
builds them, names and times no line here reads inside.

What the picker makes of a real run folder's listing -- the files it lists,
newest first, the path whole; a run as one entry, its master absorbing its
parts; the heading built from the folder's answer -- is asked of runs made
in the pass: `test_the_viewers_follow_a_real_run_e2e.py`.
"""
from __future__ import annotations

import json

from support.node_esm import LIB, run_node


MODULE = LIB / "results" / "file-picker.js"
# Loaded before the picker, as `results.html` loads it: the one "ago".
TIME_AGO = LIB / "time-ago.js"
# THE PAGE'S PRESENTERS, in `results.html`'s order: the registry, the
# factory two of them are built by, and the result presenters a plain
# script carries (the bench sweep, the displacement sweep, the trajectory).
PRESENTERS = [LIB / "inspectors" / "registry.js",
              LIB / "inspectors" / "_partial_inspector_factory.js",
              LIB / "inspectors" / "bench-summary.js",
              LIB / "inspectors" / "fc-sweep.js",
              LIB / "inspectors" / "trajectory.js"]


def _run(snippet: str) -> object:
    """``snippet`` against the picker as `results.html` loads it -- the one
    "ago" first (`support.node_esm.run_node`)."""
    return run_node([TIME_AGO, MODULE], snippet)


def _grouped(entries) -> list:
    """``entries`` -- listed files, each its name, path, time and the
    server's reading of it -- bucketed by the picker over the page's own
    registry (`pickResult`): ``[{label, names}]`` in the menu's order."""
    return run_node([TIME_AGO, *PRESENTERS, MODULE], f"""
        const reg = window.molbuilder.inspectors;
        const groups = window.molbuilder.resultsFilePicker.groupResultFiles(
            {json.dumps(entries)}, reg.pickResult);
        console.log(JSON.stringify(groups.map((g) => ({{
            label: g.label, names: g.entries.map((e) => e.name) }}))));
    """)


def _siesta_out(name, mtime):
    """A SIESTA relaxation's output, as the folder answer reads it."""
    return {"path": f"/p/{name}", "name": name, "mtime": mtime,
            "role": ".out", "parser": "siesta", "engine": "siesta",
            "engine_words": "SIESTA", "noun": "optimization"}


def _job_set(mtime):
    """A sweep's ``job-set.json``, as the folder answer reads it."""
    return {"path": "/p/bench/job-set.json", "name": "job-set.json",
            "mtime": mtime, "role": None, "parser": "job-set-sweep"}


class TestGroupResultFiles:
    """Listed files bucketed by their presenter's ``resultCategory`` into
    ``[{label, entries}]``.  Group order = newest entry's mtime descending
    (so the group holding the user's most-recent run floats to top).
    Entries inside each group preserve input order (caller feeds newest-
    first, so no per-group resort needed)."""

    def test_buckets_by_category(self):
        """Each entry's heading is its presenter's (`pickResult`), from the
        server's answer about it: a SIESTA run's output under the engine's
        words and the calculation's noun, a sweep under the bench's."""
        assert _grouped([_siesta_out("a.out", 300), _job_set(200),
                         _siesta_out("c.out", 100)]) == [
            {"label": "SIESTA optimization", "names": ["a.out", "c.out"]},
            {"label": "Benchmark sweeps", "names": ["job-set.json"]},
        ]

    def test_groups_sorted_by_newest_entry(self):
        """Group with the newest file overall comes first regardless
        of insertion order in the input list."""
        out = _grouped([_job_set(100), _siesta_out("new.out", 999)])
        assert [g["label"] for g in out] == ["SIESTA optimization",
                                             "Benchmark sweeps"]

    def test_falls_back_to_display_name(self):
        """A presenter without ``resultCategory`` is headed by its
        ``displayName`` (`presenters.md` § 2: it defaults so).  A STAND-IN,
        registered through the registry's own `register`: every presenter
        the page ships names its heading, so none of them reaches the
        default."""
        out = run_node([TIME_AGO, PRESENTERS[0], MODULE], """
            const reg = window.molbuilder.inspectors;
            reg.register({ name: "i", displayName: "Fallback label",
                           isResult: true, match: () => true,
                           mount: () => ({ dispose() {} }) });
            const groups = window.molbuilder.resultsFilePicker.groupResultFiles(
                [{path: "/p/x.foo", name: "x.foo", mtime: 100}], reg.pickResult);
            console.log(JSON.stringify(groups.map((g) => g.label)));
        """)
        assert out == ["Fallback label"]

    def test_empty_input_returns_empty(self):
        assert _grouped([]) == []


class TestLabelForResult:

    def test_with_mtime(self):
        out = _run(
            "const now = Date.now()/1000;\n"
            "const r = window.molbuilder.resultsFilePicker._labelForResult({"
            "  name: 'job.out', mtime: now - 300"
            "});\n"
            "console.log(JSON.stringify(r));"
        )
        assert out == "job.out (5m ago)"
