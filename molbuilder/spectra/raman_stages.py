"""THE RAMAN OF A SIESTA VIBRATION ACROSS ITS STAGES -- each mode's strength
from the stage with the finest cutoff that computed it (`engines/vibration.md`
§ 5.12, item 5).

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
        :func:`refining` -- a calculation's *Refine Raman* stages
USED-BY the Spectra page's load door (`web/blueprints/spectra.py`),
        `postprocess.raman_stages`, the export's sentence (`spectra.export`,
        :func:`refining`)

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
a view of them (§ 5.12, *What it does not do*).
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

    def to_wire(self) -> Dict[str, Any]:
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
                # resolution (§ 5.12, item 3), so the page's note and the
                # write-up name each stage's.
                "broaden_ev": (self.view.broaden_ev if self.view is not None
                               else None),
                "run_broaden_ev": (self.view.run_broaden_ev
                                   if self.view is not None else None),
                "broaden_words": (width_words(self.view.broaden_ev)
                                  if self.view is not None else None),
                "run_broaden_words": (width_words(self.view.run_broaden_ev)
                                      if self.view is not None else None),
                "cuts": (self.cuts.to_wire() if self.cuts is not None
                         else None)}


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
#: `engines/vibration.md` § 5.12, item 3): each said once where every merged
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


def raman_stages(calc, *, laser_nm: float,
                 broaden_ev: Optional[float] = None,
                 activity_share: Optional[float] = None) -> RamanStages:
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
    the modes the merged column marks active (§ 5.12, item 5)."""
    from ..jobset.ledger import rel_to
    from ..paths import run_folder_of
    from ..runpoints import LEFT_OUT, taken_from
    from ..siesta.vibration_phases import FC, Call
    from .displacement_sweep import stage_results
    from .optical_data import read_optical_data
    from .raman import (RamanError, cut_estimate, judged_raman,
                        optical_data_of, raman_view_of, run_cutoff_ev)
    base = Path(calc.base).resolve()
    names = [s.name for s in calc.task.stages]
    first = names[0]
    loaded, pending, failed = stage_results(calc, names)

    def fc_origin(attempt: Path) -> Optional[str]:
        # WHERE ITS FORCE CONSTANTS WERE COMPUTED, where its run took them
        # over: the run its `fc` call was taken over from, one hop, the run
        # that computed them (`runpoints.taken_from`, `runs-of-points.md`
        # § 2.3) -- ``None`` where its run computed its own.
        origin = taken_from(attempt, Call(FC, FC).rel)
        return run_folder_of(origin).as_posix() if origin else None

    runs = {name: rel_to(base, attempt) for name, attempt, _p, _r in loaded}
    origins = {name: fc_origin(attempt) for name, attempt, _p, _r in loaded}
    first_result = next((r for n, _a, _p, r in loaded if n == first), None)
    first_fc_run = origins.get(first) or runs.get(first)
    # EACH STAGE'S RAMAN: where its modes are, its view, its cutoff, and
    # the result and optical data its cuts are read from below.
    read: List[tuple] = []
    for name, attempt, spectrum, result in loaded:
        origin = origins[name]
        # MERGED WHERE THE FORCE CONSTANTS ARE ONE CALL: the first stage's
        # shown run's, wherever each stage's run took them from (§ 5.12).
        if name == first or (origin or runs[name]) == first_fc_run:
            merged, apart = True, ""
        elif origin is None:
            merged, apart = False, (
                f"its run computed its own force constants, so its modes "
                f"are not `{first}`'s -- listed by its own run")
        else:
            shown = (f"`{first}`'s shown here in {first_fc_run}"
                     if first_fc_run else f"`{first}` shows no result yet")
            merged, apart = False, (
                f"its force constants were computed in {origin}, {shown} -- "
                f"listed by its own run")
        try:
            data = optical_data_of(spectrum, result)
            raw = data.read_bytes()
            view = raman_view_of(spectrum, result=result, laser_nm=laser_nm,
                                 broaden_ev=broaden_ev,
                                 activity_share=activity_share,
                                 optical_bytes=raw)
            optical = read_optical_data(data, data=raw)
            cutoff = run_cutoff_ev(optical)
        except (RamanError, ValueError, OSError) as exc:
            read.append((StageRaman(stage=name, run=runs[name],
                                    force_constants_from=origin, merged=False,
                                    apart=apart, said=str(exc)),  # why none
                         None, None))
            continue
        read.append((StageRaman(stage=name, run=runs[name],
                                force_constants_from=origin, merged=merged,
                                apart=apart, cutoff_ev=cutoff, view=view),
                     result, optical))
    # EACH MODE OF THE MERGED STAGES, its row from the finest cutoff
    # that computed it -- the later stage on a tie -- the others beside; one
    # no merged stage computed, the latest stage's row, its words why.
    order = {n: k for k, n in enumerate(names)}
    merged_stages = [s for s, _r, _o in read if s.merged]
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
                       # beside another's (`engines/vibration.md` § 5.12,
                       # part 0): it never tried.
                       for s, m in rows if s is not best[0]
                       and m.get("state") != LEFT_OUT)
        chosen.append((k, best[0] if computed else None, dict(best[1]),
                       others))
    # THE MERGED COLUMN JUDGED ONCE, by the one judgement a view judges its
    # own by (`raman.judged_raman`): each mode's share of the strongest real
    # mode of the column and its verdict at the share asked -- the cut
    # stated and the cut judged by one (`engines/vibration.md` § 5.12, item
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
            result, optical, s.view, active=j.active if s.merged else None))
        for s, result, optical in read)
    return RamanStages(
        laser_nm=float(laser_nm), first=first, stages=stages, modes=modes,
        cut=j.cut, band=j.band, pending=tuple(pending), failed=tuple(failed))


def raman_stages_of(result_path, *, laser_nm: float,
                    broaden_ev: Optional[float] = None,
                    activity_share: Optional[float] = None
                    ) -> Optional[RamanStages]:
    """THE TABLE ACROSS THE STAGES FOR THE RESULT AT ``result_path`` -- the
    Spectra page's question (`web/spectra.md` § 3.3): :func:`raman_stages`
    of the calculation it lies in, at the laser asked, where that
    calculation holds a *Refine Raman* stage (:func:`refining`) and the
    result's run is one the table merges (:meth:`RamanStages.merges`); else
    ``None`` -- a result in no calculation among them, or a run listed apart,
    which keeps its own view.  A calculation whose records do not read, or
    a table that cannot be composed, is refused as its door refuses it."""
    from ..calcdirs import where
    from ..calculation import NotACalculation, at
    from ..jobset.ledger import rel_to
    try:
        calc = at(result_path)
    except NotACalculation:
        return None
    if not refining(calc):
        return None
    run = where(Path(result_path).resolve().parent).run_folder
    if run is None:
        return None
    table = raman_stages(calc, laser_nm=laser_nm, broaden_ev=broaden_ev,
                         activity_share=activity_share)
    return (table if table.merges(rel_to(Path(calc.base).resolve(), run))
            else None)


__all__ = ["ModeAcrossStages", "RamanStages", "StageRaman", "raman_stages",
           "raman_stages_of", "refining"]
