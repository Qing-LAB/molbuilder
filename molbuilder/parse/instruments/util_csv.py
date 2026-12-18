"""``<base>.util.csv`` — the monitor's raw utilisation samples.

Peak RSS, the sampled window (``monitored_elapsed_s``), mean CPU%,
per-GPU mean SM% (max
across GPUs) and peak VRAM.

**Change-gated, not every tick.** A row lands only when a metric moves
by ≥ 10% or a 300 s keepalive elapses, so these means are a
reconstruction from a biased subset. The `.monitor.log`'s
`[UTIL-SUMMARY]` states means over EVERY tick and is the better basis
where it exists — `parse.md` § 5a's sibling upgrade, resolved by the
caller, not by either file reading the other. The csv is the one that is
always there: a trial the scheduler killed has a csv and no summary, and
that is the trial a benchmark most needs to read.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from molbuilder import monitor_log as _ML
from molbuilder.parse.base import FileParser
from molbuilder.parse.types import InstrumentResult
from molbuilder.runfiles import ROLE_UTIL_CSV, role_of

from ._helpers import build_instrument_result


def _time_weighted(series: List[Tuple[float, float]]) -> Optional[float]:
    """The mean of a ``(epoch, value)`` series over TIME, not over samples.

    Takes PAIRS, not two parallel lists, and that is the point: a value and
    the instant it was read cannot be separated, so a column with a hole
    cannot borrow its neighbour's clock: with two parallel lists, a single
    ``[N/A]`` from ``nvidia-smi`` (MIG instances and some drivers report it)
    would shorten one column and shift every later reading onto the wrong
    interval.

    ``util.csv`` is CHANGE-GATED: the monitor writes a row only when a
    metric moves >= its threshold, or when a 300 s keepalive elapses.  The
    rows are therefore deliberately NOT uniformly spaced, and an ordinary
    ``sum/len`` over them weights a one-second startup transient exactly as
    heavily as five minutes of steady state.

    Measured on the Au-BDT-Au sweep (2026-08-25): a 316 s CPU trial logged
    five rows, one of which covered 300 s of it.  The unweighted mean read
    **31.5%**; the true time-weighted figure is **40.3%** -- a 28% relative
    error, in the direction that makes a healthy run look idle.  Dense
    trials (30+ rows) were within ~1 point, which is exactly why this went
    unnoticed: it is worst on the shortest runs.

    Each sample is held to weigh the interval until the NEXT sample; the
    last has no successor and so contributes nothing, which is correct --
    it marks the end of the window rather than a span within it.  Falls
    back to the plain mean when the samples share one instant (``span <=
    0``), which is a real reading taken too fast to separate.

    **An EMPTY series is ``None``, never ``0.0``.**  A column whose rows
    all lack a usable ``epoch`` has not been measured, and 0.0 is a
    reading -- one that says the machine sat idle -- and a fabricated
    number where the absence of one belongs is forbidden pattern #9
    (`model/parse.md` § 7).  Callers
    omit the metric rather than store the ``None`` -- an absent key
    reads as "not measured", which is what happened.
    """
    if not series:
        return None
    if len(series) < 2:
        return series[0][1]
    span = series[-1][0] - series[0][0]
    if span <= 0:
        return sum(v for _, v in series) / len(series)
    total = 0.0
    for (t0, v0), (t1, _) in zip(series, series[1:]):
        total += v0 * (t1 - t0)
    return total / span


def _rows(csv_text: str) -> Tuple[List[str], List[Dict[str, float]]]:
    """The file's header and its rows, ROW BY ROW, so a value never loses
    its timestamp: each row ``{header: float}`` holding only the cells that
    parse -- a blank or non-numeric cell (the ``iso`` column, a GPU's
    ``[N/A]``) simply ABSENT from that row rather than dropped into a
    shorter list where it would silently take a later row's place.
    ``([], [])`` for a file with no row under its header."""
    lines = [ln for ln in csv_text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return [], []
    header = [h.strip() for h in lines[0].split(",")]
    rows: List[Dict[str, float]] = []
    for row in lines[1:]:
        cells = row.split(",")
        rec: Dict[str, float] = {}
        for i, h in enumerate(header):
            if i < len(cells) and cells[i].strip():
                try:
                    v = float(cells[i])
                except ValueError:
                    continue
                if math.isfinite(v):
                    rec[h] = v
        if rec:
            rows.append(rec)
    return header, rows


def util_csv_series(csv_text: str) -> Dict[str, Any]:
    """THE RUN'S SAMPLES AS ONE SERIES, for the Run panel's Load chart
    (`web/results.md` § 3a; `model/parse.md` § 5c): ``{wall_clock_s,
    columns}`` -- each sample's epoch, and each of the file's own columns
    as the monitor declares them (`monitor_log`'s ``CSV_*``), its epoch and
    its ISO time aside, as the list of its samples' values in that order, a
    blank cell ``None``.  A row with no epoch has no place on the time axis
    and is left out.  The samples are CHANGE-GATED (the module's note): each
    holds until the next, which is how they are drawn."""
    header, rows = _rows(csv_text)
    timed = [r for r in rows if _ML.CSV_EPOCH in r]
    names = [h for h in header if h not in (_ML.CSV_EPOCH, _ML.CSV_ISO)]
    return {"wall_clock_s": [r[_ML.CSV_EPOCH] for r in timed],
            "columns": {h: [r.get(h) for r in timed] for h in names}}


def util_csv_metrics(csv_text: str) -> Dict[str, float]:
    """One reader for the monitor's raw samples (``util.csv``): the
    largest sample of the job's memory, the sampled window
    (``monitored_elapsed_s``), mean CPU%, per-GPU mean SM% (max across
    GPUs) and peak VRAM.

    Returns only the keys it could derive — an empty dict for an empty
    or headerless file — so a caller can fold the result straight into a
    point's metrics.  Keys: ``mem_peak_sampled_gb``,
    ``monitored_elapsed_s``, ``cpu_mean_pct``, ``gpu_sm_mean_pct``,
    ``gpu_vram_peak_gb``.  The job's memory PEAK is `utilisation`'s to
    state: the kernel's own counter where there is one outranks the
    largest sample.

    **The name ends in ``elapsed_s`` because P-T1 says the suffix IS the
    contract** (`model/parse.md` § 2a): a time field ends in
    ``wall_clock_s`` and renders as a date, or ``elapsed_s`` and renders
    as a duration.  Plain ``elapsed_s`` would be wrong too: the rule reads it as *seconds since the run began*, and
    this window starts after the job does and ends when the MONITOR
    stops.  The prefix says which window, so the suffix can keep its
    promise.

    **It is the MONITORED WINDOW, not the job's wall time**.
    It is last written row − first, and both ends are anchored only when
    the monitor reaches its terminal branch: the first sample is always
    written, and the last is force-written there.  A trial the scheduler
    KILLS never reaches it, so the series ends at the last CHANGED row —
    up to a keepalive (300 s) short, and further if the metrics had gone
    flat.  **The tell is free**: that same branch writes
    ``[UTIL-SUMMARY]``, so a monitor log without one is a log whose
    ``monitored_elapsed_s`` is a lower bound.

    **Not the door for a point's metrics --
    :func:`molbuilder.parse.instruments.utilisation.utilisation` is.**
    This reads the samples; that one decides between these numbers and the
    monitor's own, which are better where they exist (user ruling,
    2026-09-03).  Calling this directly for a metric is how the summary stops
    being read again.

    **The means are TIME-WEIGHTED because the series is change-gated.**
    ``util.csv`` holds a row only when a metric moved ≥ 10% or a
    keepalive elapsed, so a row stands for the interval until the next
    one and a plain average over rows would weight a long steady stretch
    the same as a brief spike.  That also makes these means a
    RECONSTRUCTION: the monitor's own ``[UTIL-SUMMARY]`` averages every
    tick and is exact, but is absent whenever a trial did not reach the
    monitor's terminal branch, which is what
    :func:`molbuilder.parse.instruments.monitor.monitor_metrics` reads.
    """
    header, rows = _rows(csv_text)
    if not rows:
        return {}

    def _values(h: str) -> List[float]:
        return [r[h] for r in rows if h in r]

    def _series(h: str) -> List[Tuple[float, float]]:
        """The column paired with its own epochs, holes excluded."""
        return [(r[_ML.CSV_EPOCH], r[h]) for r in rows
                if h in r and _ML.CSV_EPOCH in r]

    cols: Dict[str, List[float]] = {h: _values(h) for h in header}
    out: Dict[str, float] = {}
    epochs = cols.get(_ML.CSV_EPOCH) or []
    if cols.get(_ML.CSV_MEM):
        # The job's OWN memory: the monitor reads its cgroup
        # (`monitor._read_mem_used_gb`), so this is the calculation rather
        # than the machine.
        #
        # Still the max of a sampled series, so it is bounded below by the
        # true peak; the kernel's own counter, where the monitor states one,
        # is exact, and `utilisation` prefers it.
        out["mem_peak_sampled_gb"] = max(cols[_ML.CSV_MEM])
    if len(epochs) >= 2 and epochs[-1] > epochs[0]:
        out["monitored_elapsed_s"] = round(epochs[-1] - epochs[0], 1)
    cpu_mean = _time_weighted(_series(_ML.CSV_CPU))
    if cpu_mean is not None:
        out["cpu_mean_pct"] = round(cpu_mean, 1)
    sm_means = [m for m in (_time_weighted(_series(h)) for h, v in cols.items()
                            if _ML.CSV_GPU_SM_READ.fullmatch(h) and v)
                if m is not None]
    if sm_means:
        out["gpu_sm_mean_pct"] = round(max(sm_means), 1)
    vram_peaks = [max(v) for h, v in cols.items()
                  if _ML.CSV_GPU_VRAM_READ.fullmatch(h) and v]
    if vram_peaks:
        out["gpu_vram_peak_gb"] = round(max(vram_peaks), 2)
    return out

class UtilCsvFileParser(FileParser):
    """The wrapper monitor's sample table."""

    name   = "util-csv"
    label  = f"wrapper utilisation samples ({ROLE_UTIL_CSV})"
    hint   = f"files ending in {ROLE_UTIL_CSV}"
    output = InstrumentResult

    @classmethod
    def can_parse(cls, path: Path) -> bool:
        return role_of(path.name) == ROLE_UTIL_CSV and path.is_file()

    @classmethod
    def parse(cls, path: Path) -> InstrumentResult:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        return build_instrument_result(metrics=util_csv_metrics(text),
                                       parser_name=cls.name, source=path)
