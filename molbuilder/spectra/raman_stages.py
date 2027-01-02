"""THE RAMAN OF A SIESTA VIBRATION ACROSS ITS STAGES -- each mode's strength
from the stage with the finest cutoff that computed it
(`engines/vibration-raman.md` § 4, item 5).

MODULE  spectra.raman_stages (floor 6, beside `spectra.displacement_sweep`;
        on the host, molbuilder installed)
ROLE    :func:`raman_stages` -- a composition of the doors that answer each
        part, no reader of its own: each stage's newest result
        (`displacement_sweep.stage_results`), its Raman at the laser
        (`raman.raman_view_of`), its cutoff and its three cuts with the gap
        they were read against (`raman.run_cutoff_ev`,
        `raman.cut_estimate`), the run its force constants were computed in
        (`runpoints.taken_from`), and the merged column judged by the one
        judgement (`raman.judged_raman`); :func:`raman_stages_of` -- the
        table for a result on disk, where its run is one the table merges;
        :func:`refining` -- a calculation's *Refine Raman* stages, and
        :func:`why_no_refinement`, why it has none; :func:`merges_of` --
        the one merge rule; :func:`weights_of` -- each stage's weights,
        states and places for the page's weight columns (part 0.2);
        :func:`write_raman_stages` -- the table as a file, its one writer,
        at :func:`raman_stages_path`, its record :func:`raman_stages_record`,
        and :func:`raman_stages_text`, the record printed (part 0.1, item 7)
USED-BY the Spectra page's load door, its weights route and its table
        route (`web/blueprints/spectra.py`), `postprocess.raman_stages` and
        `postprocess.write_raman_stages`, the vibration's summary
        (`spectra.vibration_sum`), the export's sentence (`spectra.export`,
        :func:`refining` and :func:`raman_stages_path`)

**Merged only where the force constants are one call.**  A *Refine Raman*
stage takes the first stage's force-constant call over, so its modes are the
first stage's; a mode's strength is then read from the stage with the finest
cutoff that computed it -- the later stage where two share one -- the others
kept beside it, and the merged column judged once: each mode's share of its
strongest real mode and its verdict at the share asked.  A stage whose force
constants were not computed in the run the first stage's shown run took
them from -- one launched ``--cold``, one that took them from an older run,
a displacement sweep's -- is listed by its own run, not merged, and says
so.  Each stage's run keeps its own result and data file; the table is
a view of them (`engines/vibration-raman.md` § 4, *What it does not do*).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from .raman import CutEstimate, RamanView


@dataclass(frozen=True)
class StageRaman:
    """ONE STAGE'S RAMAN, at the table's laser."""
    stage: str
    #: its newest run, from the calculation's root
    run: str
    #: the run its force constants were computed in, from the calculation's
    #: root, where its run took them over -- ``None`` where it computed its
    #: own
    force_constants_from: Optional[str]
    #: whether its modes are the first stage's shown run's -- read into the
    #: table's modes
    merged: bool
    #: why it is listed apart, in a sentence; ``""`` where merged (and of the
    #: first stage)
    apart: str
    #: what its run computed to (`raman.run_cutoff_ev`), eV; ``None`` with
    #: no Raman
    cutoff_ev: Optional[float] = None
    view: Optional[RamanView] = None
    #: its three cuts and the gap they were read against
    #: (`raman.cut_estimate`), a move given for each mode the column it is
    #: read into marks active
    cuts: Optional[CutEstimate] = None
    #: why it has no Raman, in the view's words; ``""`` where it has one
    said: str = ""
    #: ITS RUN'S STATE AND ITS DETAIL where that run is not *complete* --
    #: still going, or failed, holding its result
    #: (`continuation.RunResult.state_not_complete`); ``None`` for a run that
    #: finished
    state: Optional[str] = None
    detail: Optional[str] = None

    def to_wire(self) -> Dict[str, Any]:
        from ..parse.dirs.job import its_run_words
        from ..units import energy_words
        from .raman import width_words
        return {"stage": self.stage, "run": self.run,
                "force_constants_from": self.force_constants_from,
                "merged": self.merged, "apart": self.apart,
                "cutoff_ev": self.cutoff_ev,
                "cutoff_words": (energy_words(self.cutoff_ev)
                                 if self.cutoff_ev is not None else None),
                "said": self.said,
                "step_words": (self.view.step_words if self.view is not None
                               else None),
                # ITS WIDTHS, as its view was broadened, in numbers and in
                # the view's words -- a stage may set its own Optical
                # resolution (`engines/vibration-raman.md` § 4, item 3), so the
                # page's note and the write-up name each stage's.
                "broaden_ev": (self.view.broaden_ev if self.view is not None
                               else None),
                "run_broaden_ev": (self.view.run_broaden_ev
                                   if self.view is not None else None),
                "broaden_words": (width_words(self.view.broaden_ev)
                                  if self.view is not None else None),
                "run_broaden_words": (width_words(self.view.run_broaden_ev)
                                      if self.view is not None else None),
                "cuts": (self.cuts.to_wire() if self.cuts is not None
                         else None),
                # ITS RUN'S STATE, where not *complete* (`running-a-job.md`
                # § 4.2), and said beside the stage by the one wording
                # (`job.its_run_words`), which the page draws.
                **({"state": self.state, "detail": self.detail,
                    "its_run_words": its_run_words(self.state, self.detail)}
                   if self.state is not None else {})}


@dataclass(frozen=True)
class ModeAcrossStages:
    """ONE MODE ACROSS THE MERGED STAGES: the row of the stage with
    the finest cutoff that computed it -- its strengths, words, state and
    verdict, in the one-result view's shape (`raman.RamanView.to_wire`'s
    modes), so a reader of a view reads it alike -- that stage and its
    cutoff, and every other merged stage's beside; where no merged stage
    computed it, the latest stage's row, its words saying why."""
    index_1based: int
    #: the stage its row is from, and that stage's cutoff -- ``None`` where
    #: no merged stage computed it
    stage: Optional[str]
    cutoff_ev: Optional[float]
    #: the row, as that stage's view serves it
    row: Dict[str, Any]
    #: every other merged stage that did not leave it out: ``{stage, cutoff_ev,
    #: strength_laser_a4_amu, strength_laser_a4_amu_words, state, why}``
    others: Tuple[Dict[str, Any], ...] = ()

    @property
    def strength_laser_a4_amu(self) -> Optional[float]:
        return self.row.get("strength_laser_a4_amu")

    def to_wire(self) -> Dict[str, Any]:
        return {**self.row, "stage": self.stage, "cutoff_ev": self.cutoff_ev,
                "others": [dict(o) for o in self.others]}


#: WHAT EACH MERGED STAGE MAY SET OF ITS OWN THAT A PAGE NAMES -- the step its
#: modes were pushed by and the width its spectra were broadened to (a
#: *Refine Raman* stage may set its own Raman step and Optical resolution,
#: `engines/vibration-raman.md` § 4, item 3): each said once where every merged
#: stage shares it, stage by stage where they differ (:func:`said_alike`).
STAGE_OWN_KEYS = ("step_words", "broaden_ev", "broaden_words",
                  "run_broaden_words")


def merged_with_view(stages: Iterable[Mapping[str, Any]]
                     ) -> List[Mapping[str, Any]]:
    """THE STAGES THE COLUMN IS READ FROM, as the table's wire states them:
    each merged stage a view was read for -- the one list the write-up's
    sentence (`methods.raman_view_sentence`) and :func:`said_alike` ask."""
    return [s for s in stages
            if s.get("merged") and s.get("broaden_ev") is not None]


def said_alike(stages: Iterable[Mapping[str, Any]], key: str) -> Any:
    """``key`` -- one of :data:`STAGE_OWN_KEYS` -- as every merged stage
    with a view says it, where they all say it alike; ``None`` where they
    differ, or none has a view: then each stage's is said apart."""
    said = {s[key] for s in merged_with_view(stages)}
    return said.pop() if len(said) == 1 else None


@dataclass(frozen=True)
class RamanStages:
    """What :func:`raman_stages` answers."""
    laser_nm: float
    first: str
    stages: Tuple[StageRaman, ...]
    modes: Tuple[ModeAcrossStages, ...]
    #: the cut the merged column was judged by (`activity.ChannelCut.stated`)
    #: and whether its strengths hold a band -- the table's own, as a view
    #: states its own
    cut: Dict[str, Any] = field(default_factory=dict)
    band: Optional[Dict[str, Any]] = None
    #: a stage with no result yet, or one that failed -- ``{stage, state,
    #: detail}`` (`displacement_sweep.stage_results`), served with its
    #: ``words``, the sweep's (`displacement_sweep.row_words`)
    pending: Tuple[Dict[str, Any], ...] = ()
    failed: Tuple[Dict[str, Any], ...] = ()

    def merges(self, run: str) -> bool:
        """Whether the run ``run`` -- from the calculation's root -- is one
        the table merges: the first stage's shown run, or a refinement's
        whose force constants are that run's."""
        return any(s.merged and s.run == run for s in self.stages)

    def to_wire(self) -> Dict[str, Any]:
        from .displacement_sweep import row_words
        stages = [s.to_wire() for s in self.stages]
        return {"laser_nm": self.laser_nm, "first": self.first,
                "stages": stages,
                # THE STEP AND THE WIDTH ONCE, where the merged stages share
                # them (``None`` where they differ); and each merged stage's,
                # by its name -- what a page names in one place, or stage by
                # stage (`web/spectra.md` § 3.3).
                "alike": {k: said_alike(stages, k) for k in STAGE_OWN_KEYS},
                "each": {k: {s["stage"]: s[k]
                             for s in merged_with_view(stages)}
                         for k in STAGE_OWN_KEYS},
                "modes": [m.to_wire() for m in self.modes],
                "cut": dict(self.cut),
                "band": None if self.band is None else dict(self.band),
                "pending": [{**p, "words": row_words(p)}
                            for p in self.pending],
                "failed": [{**f, "words": row_words(f)}
                           for f in self.failed]}


def refining(calc) -> Tuple[str, ...]:
    """THE CALCULATION'S *REFINE RAMAN* STAGES, in ladder order -- its later
    stages that compute no force constants of their own
    (`displacement_sweep.sweep_stages`, the one rule): ``()`` for a
    calculation with none, whose Raman is its one result's."""
    from .displacement_sweep import sweep_stages
    own = set(sweep_stages(calc))
    return tuple(s.name for s in calc.task.stages[1:] if s.name not in own)


def why_no_refinement(calc) -> Optional[str]:
    """Why ``calc`` -- a vibration calculation -- has no table across its
    stages, in the sentence a writer of the table refuses with, or ``None``
    when it has a *Refine Raman* stage (:func:`refining`;
    `engines/vibration-raman.md` § 3.1, item 7): the twin of
    `displacement_sweep.why_no_sweep`.  THE ONE RULE, asked by the vibration's
    summary (its ``laser_nm`` option and its ``why_none``),
    `postprocess.write_raman_stages` and, through :func:`raman_stages_of`, the
    page's table route."""
    if refining(calc):
        return None
    return ("this vibration has no Refine Raman stage, so no table across "
            "its stages: describe a later stage with Refine Raman on, prep "
            "and launch it, then write the table")


@dataclass(frozen=True)
class StageMerge:
    """WHETHER A STAGE MERGES WITH THE FIRST -- one force-constant call --
    by the run it is judged by (:func:`merges_of`): that run below the
    calculation (``None`` for a stage not launched), the run its force
    constants were taken over from (``None`` where its run computed its own,
    or none ran), whether it merges, and why not."""
    run: Optional[str]
    force_constants_from: Optional[str]
    merged: bool
    apart: str = ""


def merges_of(calc, runs: Optional[Mapping[str, Optional[Path]]] = None
              ) -> Dict[str, StageMerge]:
    """THE ONE MERGE RULE (`engines/vibration-raman.md` § 4, item 5, § 3.2):
    each stage of ``calc``, in ladder order, judged by the run ``runs`` gives
    it -- the merged table hands each stage's newest result's run
    (:func:`raman_stages`) -- else by its newest launched run: merged where its
    force constants are the first stage's judged run's, wherever each took them
    from (`runpoints.taken_from`, one hop); a stage not launched merged where
    it is a *Refine Raman* stage, whose launch takes the first stage's over
    (:func:`refining`), else apart.  The page's weight columns
    (:func:`weights_of`) and the table ask it alike."""
    from ..jobset.ledger import rel_to
    from ..jobset.materialize import newest_launched
    from ..paths import run_folder_of
    from ..runpoints import taken_from
    from ..siesta.vibration_phases import FC, Call
    base = Path(calc.base).resolve()
    names = [st.name for st in calc.task.stages]
    first = names[0]
    refines = set(refining(calc))

    def judged(name: str) -> Optional[Path]:
        if runs is not None:
            return runs.get(name)
        return newest_launched(calc.home(name).dir)

    def fc_origin(attempt: Path) -> Optional[str]:
        # WHERE ITS FORCE CONSTANTS WERE COMPUTED, where its run took them
        # over: the run its `fc` call was taken over from, one hop, the run
        # that computed them (`runpoints.taken_from`, `runs-of-points.md`
        # § 2.3) -- ``None`` where its run computed its own.
        origin = taken_from(attempt, Call(FC, FC).rel)
        return run_folder_of(origin).as_posix() if origin else None

    attempts = {name: judged(name) for name in names}
    run_of = {name: (rel_to(base, a) if a is not None else None)
              for name, a in attempts.items()}
    origin_of = {name: (fc_origin(a) if a is not None else None)
                 for name, a in attempts.items()}
    first_fc_run = origin_of[first] or run_of[first]
    out: Dict[str, StageMerge] = {}
    for name in names:
        run, origin = run_of[name], origin_of[name]
        # MERGED WHERE THE FORCE CONSTANTS ARE ONE CALL: the first stage's
        # judged run's, wherever each stage's run took them from
        # (`engines/vibration-raman.md` § 3).
        if name == first or (run is not None
                             and (origin or run) == first_fc_run) \
                or (run is None and name in refines):
            out[name] = StageMerge(run, origin, True)
        elif run is None or origin is None:
            out[name] = StageMerge(run, origin, False, (
                f"its run computed its own force constants, so its modes "
                f"are not `{first}`'s -- listed by its own run"))
        else:
            shown = (f"`{first}`'s shown here in {first_fc_run}"
                     if first_fc_run else f"`{first}` shows no result yet")
            out[name] = StageMerge(run, origin, False, (
                f"its force constants were computed in {origin}, {shown} -- "
                f"listed by its own run"))
    return out


def raman_stages(calc, *, laser_nm: float,
                 broaden_ev: Optional[float] = None,
                 activity_share: Optional[float] = None,
                 results=None, shown=None) -> RamanStages:
    """THE CALCULATION ``calc``'S RAMAN ACROSS ITS STAGES at ``laser_nm``,
    broadened to ``broaden_ev`` -- each run's own width when ``None`` --
    each stage's verdicts at ``activity_share`` (`raman.raman_view`): each
    stage's newest result read as the sweep reads it
    (`displacement_sweep.stage_results`), its Raman by the one-result view
    (`raman.raman_view_of`) and its cutoff (`raman.run_cutoff_ev`) from its
    optical data file's bytes read once; a later stage merged where its
    force constants were computed in the run the first stage's shown run's
    were (`runpoints.taken_from`, one hop), else listed apart and said why;
    each computed mode's row from the merged stage with the finest cutoff
    that computed it, the later one where two share a cutoff; the merged
    column judged once (`raman.judged_raman`), its cut and band the
    table's; then each stage's three cuts and the molecule's gap they were
    read against (`raman.cut_estimate`), a merged stage's moves given for
    the modes the merged column marks active (`engines/vibration-raman.md` § 4,
    item 5).  ``results`` the stages' results its caller read once
    (`displacement_sweep.StageResults`), read here where none is handed;
    ``shown`` the run the load shows (`displacement_sweep.Shown`), its Raman
    view taken for its stage where it is that stage's result, never
    composed again (`web/spectra.md` § 7)."""
    from ..runpoints import LEFT_OUT
    from ..siesta.vibration_phases import side_states
    from .displacement_sweep import stage_results
    from .optical_data import read_optical_data
    from .raman import (RamanError, cut_estimate, judged_raman,
                        optical_data_of, raman_view_of, run_cutoff_ev)
    names = [s.name for s in calc.task.stages]
    first = names[0]
    loaded, pending, failed, _each = (results if results is not None
                                      else stage_results(calc, names))

    # EACH STAGE JUDGED BY ITS NEWEST RESULT'S RUN, by the one merge rule
    # (:func:`merges_of`): a stage with no result is no row here.
    newest = {name: got.run for name, got, _r in loaded}
    merges = merges_of(calc, runs={name: newest.get(name) for name in names})
    runs = {name: merges[name].run for name in newest}
    first_result = next((r for n, _g, r in loaded if n == first), None)
    # EACH STAGE'S RAMAN: where its modes are, its view, its cutoff, and
    # the result, optical data and call states its cuts are read from below
    # -- with its run's state where not *complete*; each call's state as
    # its run's calls answer it, from the run's one reading.
    read: List[tuple] = []
    for name, got, result in loaded:
        spectrum = got.path
        origin = merges[name].force_constants_from
        merged, apart = merges[name].merged, merges[name].apart
        state = got.state_not_complete
        states = side_states(got.reading.rows if got.reading is not None
                             else ())
        try:
            data = optical_data_of(spectrum, result, run_state=got.state)
            raw = data.read_bytes()
            view = (shown.view if shown is not None and shown.view is not None
                    and Path(shown.path).resolve()
                    == Path(spectrum).resolve() else
                    raman_view_of(spectrum, result=result, laser_nm=laser_nm,
                                  broaden_ev=broaden_ev,
                                  activity_share=activity_share,
                                  optical_bytes=raw, states=states,
                                  run_state=got.state))
            optical = read_optical_data(data, data=raw)
            cutoff = run_cutoff_ev(optical)
        except (RamanError, ValueError, OSError) as exc:
            read.append((StageRaman(stage=name, run=runs[name],
                                    force_constants_from=origin, merged=False,
                                    apart=apart, said=str(exc),  # why none
                                    **state),
                         None, None, None))
            continue
        read.append((StageRaman(stage=name, run=runs[name],
                                force_constants_from=origin, merged=merged,
                                apart=apart, cutoff_ev=cutoff, view=view,
                                **state),
                     result, optical, states))
    # EACH MODE OF THE MERGED STAGES, its row from the finest cutoff
    # that computed it -- the later stage on a tie -- the others beside; one
    # no merged stage computed, the latest stage's row, its words why.
    order = {n: k for k, n in enumerate(names)}
    merged_stages = [s for s, _r, _o, _st in read if s.merged]
    wire = {s.stage: {m["index_1based"]: m for m in s.view.to_wire()["modes"]}
            for s in merged_stages}
    chosen: List[tuple] = []
    for k in sorted({i for rows in wire.values() for i in rows}):
        rows = [(s, wire[s.stage][k]) for s in merged_stages
                if k in wire[s.stage]]
        computed = [(s, m) for s, m in rows
                    if m.get("strength_laser_a4_amu") is not None]
        best = (max(computed, key=lambda sm: (sm[0].cutoff_ev,
                                               order[sm[0].stage]))
                if computed else rows[-1])
        others = tuple({"stage": s.stage, "cutoff_ev": s.cutoff_ev,
                        "strength_laser_a4_amu": m.get(
                            "strength_laser_a4_amu"),
                        "strength_laser_a4_amu_words": m.get(
                            "strength_laser_a4_amu_words"),
                        "state": m.get("state"), "why": m.get("why")}
                       # A STAGE THAT LEFT THE MODE OUT says nothing of it
                       # beside another's (`engines/vibration-raman.md` § 3):
                       # it never tried.
                       for s, m in rows if s is not best[0]
                       and m.get("state") != LEFT_OUT)
        chosen.append((k, best[0] if computed else None, dict(best[1]),
                       others))
    # THE MERGED COLUMN JUDGED ONCE, by the one judgement a view judges its
    # own by (`raman.judged_raman`): each mode's share of the strongest real
    # mode of the column and its verdict at the share asked -- the cut
    # stated and the cut judged by one (`engines/vibration-raman.md` § 4, item
    # 5; the person, 2026-12-15).
    j = judged_raman(first_result,
                     {k: row.get("strength_laser_a4_amu")
                      for k, _s, row, _o in chosen}, activity_share)
    modes = tuple(ModeAcrossStages(
        index_1based=k, stage=s.stage if s is not None else None,
        cutoff_ev=s.cutoff_ev if s is not None else None,
        row={**row, "relative": j.relative[k], "raman_active": j.active[k]},
        others=others)
        for k, s, row, others in chosen)
    # EACH STAGE CUT LOWER, a merged stage's moves for the modes the merged
    # column marks active (the person, 2026-12-15), one listed apart by its
    # own view's verdicts.
    stages = tuple(
        s if s.view is None else replace(s, cuts=cut_estimate(
            result, optical, s.view, active=j.active if s.merged else None,
            states=states))
        for s, result, optical, states in read)
    return RamanStages(
        laser_nm=float(laser_nm), first=first, stages=stages, modes=modes,
        cut=j.cut, band=j.band, pending=tuple(pending), failed=tuple(failed))


def raman_stages_of(calc, result_path, *, laser_nm: float,
                    broaden_ev: Optional[float] = None,
                    activity_share: Optional[float] = None,
                    results=None, shown=None) -> Optional[RamanStages]:
    """THE TABLE ACROSS THE STAGES FOR THE RESULT AT ``result_path`` -- the
    Spectra page's question (`web/spectra.md` § 3.3): :func:`raman_stages`
    of ``calc``, the calculation the result lies in that its caller opened
    (A16), at the laser asked, where it holds a *Refine Raman* stage
    (:func:`why_no_refinement`) and the result's run is one the table
    merges (:meth:`RamanStages.merges`); else ``None`` -- a run listed
    apart, which keeps its own view.  Asked by the load door and the
    table route alike -- the load handing what it read once, ``results``
    and ``shown`` (:func:`raman_stages`).  A table that cannot be composed
    is refused as its door refuses it."""
    from ..calcdirs import where
    from ..jobset.ledger import rel_to
    if why_no_refinement(calc) is not None:
        return None
    run = where(Path(result_path).resolve().parent).run_folder
    if run is None:
        return None
    table = raman_stages(calc, laser_nm=laser_nm, broaden_ev=broaden_ev,
                         activity_share=activity_share, results=results,
                         shown=shown)
    return (table if table.merges(rel_to(Path(calc.base).resolve(), run))
            else None)


def raman_stages_path(calc) -> Path:
    """The table's file, at ``calc``'s root -- its one spelling, composed
    through the run-file grammar (`runfiles.compose`)."""
    from ..runfiles import ROLE_RAMAN_STAGES, compose
    return Path(calc.base) / compose(calc.task.label, ROLE_RAMAN_STAGES)


def raman_stages_record(calc, table: RamanStages) -> Dict[str, Any]:
    """THE TABLE AS ITS FILE HOLDS IT -- ``table`` as it is served
    (:meth:`RamanStages.to_wire`) under its schema, ``calc``'s label, when
    it was composed (`runrecord.stamp`) and by which molbuilder
    (`persist.written_by`): the one composition of the record, which
    :func:`write_raman_stages` writes and the summary prints
    (:func:`raman_stages_text`; `engines/vibration-raman.md` § 3.2, *the table
    as a file*)."""
    from ..parse.sidecars.raman_stages import RAMAN_STAGES_SCHEMA
    from ..persist import written_by
    from ..runrecord import stamp
    return {"schema": RAMAN_STAGES_SCHEMA, "label": calc.task.label,
            "generated_at": stamp(), **written_by(), **table.to_wire()}


def write_raman_stages(calc, table: RamanStages) -> Path:
    """THE TABLE AS A FILE -- ``table``, composed by its caller from the runs
    of ``calc`` as they stand, written to ``<label>.raman-stages.json`` at
    the calculation's root (`engines/vibration-raman.md` § 3.1, item 7; part
    0.2, *the table as a file*): the one writer, asked by the vibration's
    summary, the page's table route and `postprocess.write_raman_stages` -- its
    record :func:`raman_stages_record`, written whole -- a unique temporary
    file renamed over it (`persist.write_json`) -- so a reader sees the file
    before or after, never half of one.  Answers its path."""
    from ..persist import write_json
    out = raman_stages_path(calc)
    write_json(out, raman_stages_record(calc, table))
    return out


def raman_stages_text(record: Mapping[str, Any]) -> str:
    """The table as a file, printed -- in the words it is served with: each
    stage (its run and, where not *complete*, its run's state, merged or
    listed apart and why, its cutoff), the table's cut, then each mode (its
    wavenumber to 0.1 cm⁻¹, as the sweep prints one, the merged strength in
    its served words -- its state where it has none -- and the stage it is
    from, *Raman-active* where the cut marks it), then the stages pending or
    failed, in the sweep's row words (`engines/vibration-raman.md` § 3.2)."""
    from ..units import UNIT_ON_A_PAGE
    from ..parse.dirs.job import its_run_words
    from .raman import ACTIVE_WORD, UNIT_WORDS
    lines = [f"Raman across the stages -- {record['label']}, at "
             f"{record['laser_nm']:g} {UNIT_ON_A_PAGE['nm']}"]
    for s in record["stages"]:
        lines.append(
            f"  {s['stage']}: {s['run']}"
            + (its_run_words(s['state'], s.get('detail'))
               if s.get("state") else "")
            + (f", spectra to {s['cutoff_words']}"
               if s.get("cutoff_words") else "")
            + (f", smoothed by {s['broaden_words']} "
               f"{UNIT_ON_A_PAGE['eV']}"
               if s.get("broaden_words") else "")
            + (f" -- {s['apart']}" if s.get("apart") else "")
            + (f" -- {s['said']}" if s.get("said") else ""))
    cut = (record.get("cut") or {}).get("words")
    if cut:
        lines.append(f"  {cut}")
    lines.append(f"  {'mode':>4}  {UNIT_ON_A_PAGE['cm-1']:>8}  "
                 f"{f'strength ({UNIT_WORDS})':>20}  from")
    for m in record["modes"]:
        strength = m.get("strength_laser_a4_amu_words")
        lines.append(
            f"  {m['index_1based']:>4}  {m['frequency_cm1']:>8.1f}  "
            + f"{strength or m.get('state') or '':>20}"
            + f"  {m.get('stage') or ''}"
            + (f"  {ACTIVE_WORD}" if m.get("raman_active") else ""))
    for p in list(record.get("pending") or ()) + list(
            record.get("failed") or ()):
        lines.append(f"  {p['stage']}: {p['words']}")
    return "\n".join(lines)


def weights_of(calc, path, *, run_of_points=None, results=None
               ) -> Optional[Dict[str, Any]]:
    """EACH STAGE'S WEIGHTS, FOR THE RESULT AT ``path`` -- or any folder of
    its run, as the other weight doors take it -- in ``calc``, the
    calculation it lies in, opened once by the caller (A16): the Spectra
    page's weight columns (`web/spectra.md` § 3.4; `engines/vibration-raman.md`
    § 3.2, *the weights served*): ``{stages: [...]}``, one for each stage that
    plans optical calls and whose modes are the result's -- its own stage, and,
    where the shown run is one the merged table reads (its stage's newest
    attempt, `materialize.latest_attempt`, the run the table reads a stage's
    result from, of a stage merged by :func:`merges_of`), every stage merged,
    in ladder order -- each ``{stage, file, run, live, modes, said}``: its
    `raman-order` below the calculation, its newest launched run's name
    (``None`` for none) and whether that run is live, and each mode's weight,
    where from, *Raman for* weight, state and place
    (`siesta.vibration_phases.mode_queue`) over the stage's points
    (`continuation.stage_rows`) -- what it will run where its run has not
    planned them; a stage with none -- a refinement not prepared yet among them
    -- ``modes: []`` and ``said`` why.  ``run_of_points`` the shown run's
    (`runstatus.run_reading`'s `RunReading`), handed on to its stage so that
    run is read once; ``results`` the stages' results the load read once
    (`displacement_sweep.StageResults`): each stage's newest run's reading
    handed to its points where that run is launched -- the run its points
    are read from -- and a stage's source's entry handed to what is to come
    (`continuation.stage_rows`' ``source``; `web/spectra.md` § 7).
    ``None`` for a result in no stage of ``calc``, or whose stage plans no
    optical call."""
    from ..calcdirs import where
    from ..jobset.continuation import stage_rows
    from ..jobset.ledger import rel_to
    from ..jobset.materialize import latest_attempt
    from ..parse.dirs.job import LIVE_STATES
    from ..runfiles import RAMAN_ORDER_FILE
    from ..siesta.vibration_phases import OPTICAL, mode_queue
    folder = Path(path).resolve()
    at = where(folder if folder.is_dir() else folder.parent)
    home = next((h for h in calc.homes()
                 if at.stage is not None and h.dir.name == at.stage), None)
    if home is None:
        return None
    own = home.name
    merges = merges_of(calc)
    newest = latest_attempt(home.dir)
    read_by_the_table = (
        own in merges and merges[own].merged and at.run_folder is not None
        and newest is not None
        and Path(newest).resolve() == Path(at.run_folder).resolve())
    candidates = ([st.name for st in calc.task.stages
                   if merges[st.name].merged]
                  if read_by_the_table else [own])
    base = Path(calc.base).resolve()
    stages = []
    from ..jobset.continuation import source_stage
    each = results.each if results is not None else {}
    for name in candidates:
        mine = run_of_points is not None and run_of_points.stage == name
        # ITS NEWEST RUN'S READING, where the load read it and that run is
        # launched -- the run its points are read from.
        held = each.get(name)
        held = (held.got if held is not None and held.got.reading is not None
                and held.got.reading.state != "pending" else None)
        src = source_stage(calc, name)
        got = stage_rows(calc, name,
                         run=(run_of_points.run if mine
                              else held.run if held is not None else None),
                         reading=(run_of_points.reading if mine
                                  else held.reading if held is not None
                                  else None),
                         source=each.get(src) if src is not None else None)
        job = calc.job(name)
        column = {
            "stage": name,
            "file": rel_to(base, calc.home(name).dir / RAMAN_ORDER_FILE),
            "run": got.run.name if got.run is not None else None,
            "live": bool(got.reading is not None
                         and got.reading.state in LIVE_STATES)}
        # A REFINEMENT MERGED AND NOT PREPARED YET: its head says so.
        if job is None and name != own:
            stages.append({**column, "modes": [], "said": (
                f"{name} is not prepared yet -- prepare it to see what it "
                f"will run")})
            continue
        # A STAGE THAT PLANS OPTICAL CALLS: its points list them, or its
        # job's phases name them -- the result's own stage first.
        if not (any(r.get("phase") == OPTICAL for r in got.points)
                or (job is not None and OPTICAL in (job.phases or ()))):
            if name == own:
                return None
            continue
        modes = mode_queue(got.points)
        stages.append({**column, "modes": modes, "said": None if modes else (
            f"{name} lists no optical call yet -- its modes come with its "
            f"force constants")})
    return {"stages": stages}


__all__ = ["ModeAcrossStages", "RamanStages", "StageMerge", "StageRaman",
           "merges_of", "raman_stages", "raman_stages_of",
           "raman_stages_path", "raman_stages_record", "raman_stages_text",
           "refining", "weights_of", "why_no_refinement",
           "write_raman_stages"]
