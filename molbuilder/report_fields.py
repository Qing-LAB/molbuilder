"""What a run report may carry -- the ONE declaration (`execution/job-request.md`
§ 3.5, `execution/run-reports.md` § 4.1a).

Each field in the report's own wire name, with the words the Task-setup card
offers it by, the chat card's label and unit, and WHICH RUNS CAN STATE IT: a
field is offered for a calculation only when a run of its engine and kind
writes what the field is read from (`run-reports.md` § 2.3).  A description
(`task.py`), the wrapper, the monitor, the listener and the Task-setup card
all read this table; none keeps a list.

**Stdlib only, and it travels beside every job** (`runwrap.members`):
the monitor reads it there, as `config_dir` travels -- and so does the units
table it spells a card's units by (`units`, stdlib alone).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

# TWO WAYS, because this module travels beside the job (see the header).
try:                                        # inside molbuilder
    from .units import UNIT_ON_A_PAGE
except ImportError:                         # beside the job
    from units import UNIT_ON_A_PAGE  # type: ignore[no-redef]

#: AN ENERGY'S, A FORCE'S, A SECOND'S AND A SHARE'S UNITS AS A CARD SAYS THEM
#: after the number and a space -- the units table's (`units.UNIT_ON_A_PAGE`),
#: the one spelling every page and line shows, the monitor's status line
#: among them.
_EV, _EV_PER_ANG, _S, _PERCENT = (" " + UNIT_ON_A_PAGE[u] for u in (
    "eV", "eV/angstrom", "s", "%"))


@dataclass(frozen=True)
class ReportField:
    """One field a report may carry."""
    #: The report's own name for it -- on the wire, in `job-request.json`'s
    #: ``notify.report``, in the listener's record: one word everywhere.
    name: str
    #: What the Task-setup card offers it as.
    offered_as: str
    #: The chat card's label for it, and its unit.
    card: str
    unit: str = ""
    #: A length of time, in seconds -- said in words (:func:`span_words`),
    #: never with a unit.
    span: bool = False
    #: A share in per cent, said as the engine prints it (:func:`pct_words`).
    percent: bool = False
    #: The engines whose runs state it; empty is every engine.
    engines: Tuple[str, ...] = ()
    #: The calculation kinds that have it; empty is every kind.
    calculations: Tuple[str, ...] = ()
    #: Stated by a run of points alone -- every pair the kind table gives a
    #: run of points (`kind_table.run_of_points`), asked on this machine
    #: (:meth:`applies`); the job, which holds no table, never asks.
    runs_points: bool = False
    #: WHICH PART OF THE RUN IT BELONGS TO (`run-reports.md` § 2.8):
    #: ``"scf"`` for an SCF's own facts, said as ended once another part of
    #: the run is underway (:meth:`ended`); ``"run"`` for the rest.
    part: str = "run"

    def ended(self, part_underway: Optional[str]) -> bool:
        """Has the part this field belongs to ended?  -- another part of the
        run underway, as the reading pass names it (``None`` while the SCF
        speaks, and once the run has ended); a fact of the run as a whole
        never ends."""
        return (self.part != "run" and part_underway is not None
                and part_underway != self.part)

    def applies(self, engine: Optional[str],
                calculation: Optional[str]) -> bool:
        """Can a run of this engine and calculation state it?  ``None`` for
        either narrows nothing; a field a run of points alone states asks
        the pair's record (the kind table, read on this machine only)."""
        if self.runs_points and engine is not None and calculation is not None:
            from .kind_table import run_of_points
            if run_of_points(calculation, engine) is None:
                return False
        return ((not self.engines or engine is None
                 or engine in self.engines)
                and (not self.calculations or calculation is None
                     or calculation in self.calculations))

    def said(self, value) -> str:
        """``value`` as a card shows it: a length of time by the span rule,
        a share as the engine prints it, else the number and its unit."""
        if self.span:
            return span_words(value)
        if self.percent:
            return pct_words(value) + self.unit
        return f"{value}{self.unit}"


#: THE FIELDS, in the order a report shows them.  Each is read by the
#: framework reader `run-reports.md` § 2.3 names, and ``engines`` /
#: ``calculations`` say which runs write what it reads.
FIELDS: Tuple[ReportField, ...] = (
    # THE RUN'S CLOCK -- a member of a run of points' too: the run's,
    # from its first call (`run-reports.md` § 2.8).
    ReportField("elapsed_s", "How long it has been running", "elapsed",
                span=True),
    # A MEMBER'S OWN POINT'S CLOCK -- a SIESTA vibration's calls and a
    # transport sweep's points report as one run (§ 2.4); the card says it
    # in the kind's word for one, the report's ``call_unit``.
    ReportField("call_elapsed_s",
                "How long this call or point has been running",
                "this {unit}", span=True, runs_points=True),
    # THE PACE (§ 2.8): the run's units of work -- an engine's steps, or a
    # run of points' calls or points -- finished, left where the run states
    # how many there are, the mean a finished one took, and what the left
    # need at it.
    ReportField("units_done",
                "How many of its steps, calls or points are finished",
                "finished"),
    ReportField("units_left", "How many of its calls or points are left",
                "to go", runs_points=True),
    ReportField("unit_s", "How long one step, call or point takes",
                "each took", span=True),
    ReportField("left_at_pace_s",
                "How long the calls or points left need at that pace",
                "at that pace", span=True, runs_points=True),
    ReportField("n_iters", "SCF iterations", "SCF iters", part="scf"),
    ReportField("energy", "The last energy", "energy", _EV),
    # The step the ENGINE began, in its own numbering: a relaxation's move, a
    # force-constant run's displacement.  A transport rung is a single point
    # and states none.
    ReportField("geom_step", "Which step it is on", "step",
                calculations=("optimization", "vibration")),
    # The largest force on a free atom -- one the run does not hold -- as the
    # run states it --
    # what a relaxation converges on; a force-constant run's displaced
    # geometries and a transport rung's single points state one too, but a
    # TranSIESTA device, which computes none (`run-reports.md` § 2.7).
    ReportField("max_force", "The largest force", "max force", _EV_PER_ANG),
    # Every atom's, only when it is the larger -- a held atom carries it.
    ReportField("max_force_held", "The largest force on a held atom",
                "held atoms' force", _EV_PER_ANG, engines=("siesta",)),
    # Each engine's stamped SCF rows, timed by one rule (`run-reports.md`
    # § 2.3, `scf_timing_rows.timing_of`): the SIESTA wrapper's tee, a PySCF
    # deck's progress log.
    ReportField("per_iter_s", "Seconds per SCF iteration", "per iter", _S,
                part="scf"),
    # THE ENGINE'S OWN ESTIMATE (`run-reports.md` § 4.1a): of the spin pass
    # underway, the share TBtrans says is done and the time it says is left,
    # read by the output's reading pass -- the transport calculation's
    # transmission; which pass it is, the summary line says.
    ReportField("done_pct", "How much is done", "done", _PERCENT, percent=True,
                engines=("siesta",), calculations=("transport",)),
    ReportField("eta_s", "How long it says is left", "left", span=True,
                engines=("siesta",), calculations=("transport",)),
)


def span_words(seconds: float) -> str:
    """A length of time as every page says one (`web/ui-contract.md` § 4,
    `lib/time-ago.js`'s ``timeSpan``): each unit until one and a half of the
    next -- 90 s, 90 min, 36 h -- then days; ``12s``, ``5m``, ``6h``,
    ``6d``.  The same rule in Python: the monitor's, beside the job where
    the page's helper cannot reach, and every sentence the server composes
    for a page (`tbtrans.loop_words`)."""
    s = max(0.0, float(seconds))
    for size, unit, below in ((1.0, "s", 90.0), (60.0, "m", 5400.0),
                              (3600.0, "h", 129600.0)):
        if s < below:
            return f"{int(s / size + 0.5)}{unit}"
    return f"{int(s / 86400.0 + 0.5)}d"


def pct_words(value: float) -> str:
    """A share in per cent as an engine prints it -- TBtrans to two
    decimals (``f7.2``) -- its trailing zeros dropped: ``40``, ``10.01``."""
    return f"{round(float(value), 2):g}"

#: Every field's name, in order -- the vocabulary a name is checked against.
NAMES: Tuple[str, ...] = tuple(f.name for f in FIELDS)
#: Each field by its name -- what a layout's order is resolved through
#: (`report_cards`).
BY_NAME: Dict[str, ReportField] = {f.name: f for f in FIELDS}


def _named_by_the_tables() -> None:
    """THE KINDS AND ENGINES A FIELD NAMES ARE THE TABLES'
    (`execution/architecture.md` § 3.3): checked once, where a field is
    asked on this machine -- the job, which holds no table, never asks -- a
    name neither the kind table nor the engine table holds refused naming
    the field."""
    global _CHECKED
    if _CHECKED:
        return
    from .engine_table import engines
    from .kind_table import KindTableError, kinds
    known_kinds, known_engines = set(kinds()), set(engines())
    for f in FIELDS:
        stray = ([k for k in f.calculations if k not in known_kinds]
                 + [e for e in f.engines if e not in known_engines])
        if stray:
            raise KindTableError(
                f"report_fields.py {f.name}: names {', '.join(stray)}, which "
                f"neither the kind table nor the engine table holds")
    _CHECKED = True


_CHECKED = False


def for_run(engine: Optional[str] = None,
            calculation: Optional[str] = None) -> Tuple[ReportField, ...]:
    """The fields a run of this engine and calculation can state, in order."""
    _named_by_the_tables()
    return tuple(f for f in FIELDS if f.applies(engine, calculation))


def refusal(name: str, engine: Optional[str] = None,
            calculation: Optional[str] = None) -> Optional[str]:
    """Why ``name`` cannot be asked of such a run, in words -- or ``None``
    when it can.  The one sentence a description, a flag and a route give."""
    _named_by_the_tables()
    field = BY_NAME.get(name)
    if field is None:
        return (f"{name!r} is not a report field. The fields are "
                f"{', '.join(NAMES)} -- the report's own names"
                f", not labels. The calculation's name "
                f"and job id are always sent and are not on the list")
    if not field.applies(engine, calculation):
        where = " ".join(w for w in (engine, calculation) if w)
        can = ", ".join(f.name for f in for_run(engine, calculation))
        return (f"{name!r} is never reported for a {where} run -- nothing "
                f"such a run writes states it. It can carry "
                f"{can}")
    return None


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.units",)
