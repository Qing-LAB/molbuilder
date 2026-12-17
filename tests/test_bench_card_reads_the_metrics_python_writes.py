"""The Bench card draws every figure the instrument parser measures, each in
its own piece of the usage line, a memory figure in the server's words.

`util_csv_metrics` writes a metrics dict; it crosses to the browser as JSON,
the memory figures beside it in words (`summarize.metrics_words`), and
`bench-summary.js::_usageLine` reads them back.  A key renamed at one end
and not the other makes the card simply stop showing it — no error, no
failing test, just a shorter line that still looks right; a memory figure
worded by the page would be a second spelling of a size.

That is the write-then-read shape this project keeps getting caught by, so
it gets the same treatment as the rest: the REAL function runs, on the REAL
keys the REAL parser produces, and the assertion is on what a person sees.

Contract: `docs/web/bench-summary.md` § 3 (*what it used*: each figure, a
memory figure in `units.size_words`, the one spelling of a size).
"""
from __future__ import annotations

import json

import pytest

from support.node_esm import LIB, lifted, run_node

pytestmark = pytest.mark.module

CARD = LIB / "inspectors" / "bench-summary.js"


def _usage_line(trial: dict) -> str:
    """The card's usage line for ``trial``: its two private functions
    lifted out of the shipped file (`support.node_esm.lifted`) and run under node
    -- a pure formatter, no page around it."""
    def fn(name):
        return lifted(CARD, f"    function {name}(", "\n    function ")
    return run_node([], f"{fn('_num')}\n{fn('_usageLine')}\n"
                    f"console.log(JSON.stringify("
                    f"_usageLine({json.dumps(trial)})));")


def _real_trial() -> dict:
    """A trial as the bench route sends it: what the MONITOR writes, the
    samples through `util_csv_metrics` and then `utilisation`, the resolver
    `summarize.parse_point` hands them to -- and the memory figures in words
    as the route composes them (`summarize.metrics_words`).

    Both halves come from the shipped code: `monitor._util_csv_header` and
    `monitor._util_csv_row` compose the file, `util_csv_metrics` reads it:
    columns typed by hand here could leave the GPU keys silently absent.

    Epochs ASCENDING, as the monitor stamps them: the means are
    time-weighted, so a row out of order contributes a negative interval.
    """
    from molbuilder.jobset.summarize import metrics_words
    from molbuilder.monitor import UtilSample, _util_csv_header, _util_csv_row
    from molbuilder.parse.instruments import utilisation
    from molbuilder.parse.instruments.util_csv import util_csv_metrics

    samples = [
        UtilSample(epoch=1000.0, cpu_pct=50.0, mem_gb=3.4, gpus=[(0, 60.0, 40.0, 7.5)]),
        UtilSample(epoch=1200.0, cpu_pct=90.0, mem_gb=4.2, gpus=[(0, 80.0, 55.0, 8.0)]),
        UtilSample(epoch=1400.0, cpu_pct=90.0, mem_gb=4.2, gpus=[(0, 80.0, 55.0, 8.0)]),
    ]
    csv = "\n".join([_util_csv_header(1)]
                    + [_util_csv_row(s, 1) for s in samples]) + "\n"
    metrics = utilisation({}, util_csv_metrics(csv))
    return {"metrics": metrics, "metrics_words": metrics_words(metrics)}


def test_the_card_draws_each_measured_figure_in_its_own_piece():
    """Each key the parser emits reaches the card as its own piece of the
    line, in the contract's words -- the peak and the accelerator's peak in
    the one spelling of a size (GB, the figures binary), the shares in
    whole per cent, the monitored time in seconds -- or the card drops it,
    or words it a second way, silently."""
    from molbuilder.units import size_words
    trial = _real_trial()
    m = trial["metrics"]
    assert {"mem_peak_gb", "cpu_mean_pct", "gpu_sm_mean_pct",
            "gpu_vram_peak_gb", "monitored_elapsed_s"} <= set(m), (
        f"the parser produced {sorted(m)} -- the fixture is wrong, not the "
        f"card")

    pieces = _usage_line(trial).split(" · ")

    gib = 1024 ** 3
    assert pieces == [
        f"peak {size_words(m['mem_peak_gb'] * gib)}",
        f"cpu {m['cpu_mean_pct']:.0f}%",
        f"gpu {m['gpu_sm_mean_pct']:.0f}%",
        f"vram {size_words(m['gpu_vram_peak_gb'] * gib)}",
        f"{m['monitored_elapsed_s']:.0f} s",
    ], pieces
