"""The transport composite's five stages — `engines/transport.md`
§ 1 and § 2a.11.

This module holds two facts and the renders that follow from them:

* **The ladder** (:data:`TRANSPORT_STAGES`): the five stages in
  dependency order -- the kind's roles, read from the kind table, which
  owns them; fixed by design, not configurable -- every description holds
  all five (its part's ``stages``).
* **The per-rung bags, as stages** (:func:`stages_for_transport`).  Which
  rung READS an override is the catalogue's ``stages`` declaration, asked
  through the one door every kind's description check and ``resolve`` ask
  (``template.why_not_in``, `engines/template.md` § 6.4) -- what puts
  a person's T(E) window into the deck ``tbtrans`` runs rather than the one
  ``siesta`` runs.

**NOTHING IN THIS MODULE RENDERS A DECK.**  All five rungs go
through the framework's own pipeline — ``siesta.input.spec_for`` with
``calculation="transport"`` -> :mod:`molbuilder.transport.deck`, whose
``shape_of`` answers the four deck shapes — which is what lets the
template's items reach them; the electronic contract is resolved by
``transport.rung.resolve_transport`` from the calculation's own template.

The cited relaxation DEFAULTS the electronic description at ``jobset
init``; it does not seal it (§ 2a.7).  The shared-contract invariant holds
because ONE value shared by five rungs cannot disagree with itself.

The launch half's facts also live here: the ladder's DAG (§ 1, § 6.1)
(:func:`stage_inputs`, read by prep's gather and the done-door), the
continuation rows (:func:`warm_declaration` — the seed's ``.DM``, the
device's ``.TSDE``), and the sweep's points (:func:`sweep_points`,
:func:`point_folders`, :func:`points_in`; their folder names are the
codec's one spelling, ``task.bias_token``).  A point is a frame and a
voltage (:class:`Point`; `engines/transport.md` § 2a.9 *Both axes*): the
description's, at a prep (:func:`described_points`); once prepared, the ones prep
wrote (`jobset.points.rung_points_of`).  Every reader of a rung's points asks
these doors and none asks which axis varies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..structure import frame_words
from ..identity import COMPUTES_SCF
from ..kind_table import KindTableError, kind as _kind, rung_label
from ..paths import frame_token

#: The composite's fixed ladder (§ 1) -- the five stages in
#: dependency order.  ``molbuilder describe`` writes exactly these into
#: ``task.json``; `prep` names its rungs from the same tuple.  They are the
#: kind's rung ROLES too, so their one home is the kind table
#: (`execution/architecture.md` § 3.3, `engines/template.md` § 6.4).
TRANSPORT_STAGES = _kind("transport").role_names

#: THE RUNGS BY WHAT THEY ARE, asked of their roles -- a role renamed in
#: the kind table is renamed everywhere.  The leads are the roles
#: that name a lead, left then right; the junction's own SCF rungs are the
#: roles that are no lead and compute an SCF, in the ladder's order: the
#: seed, whose density the device starts from, then the device (§ 1).  The
#: transmission is the rung that reads the window (`window.window_rung`).
LEAD_RUNGS = tuple(_kind("transport").leads)
_JUNCTION_SCF = tuple(r.name for r in _kind("transport").roles
                      if not r.lead and r.computes == COMPUTES_SCF)
if len(LEAD_RUNGS) != 2 or len(_JUNCTION_SCF) != 2:
    raise KindTableError(
        f"the transport ladder is two leads and two SCF rungs of the "
        f"junction, the seed then the device; the kind table's roles give "
        f"leads {', '.join(LEAD_RUNGS) or 'none'} and SCF rungs "
        f"{', '.join(_JUNCTION_SCF) or 'none'}")
SEED_RUNG, DEVICE_RUNG = _JUNCTION_SCF

#: **WHICH FACT EACH RUNG ANSWERS WITH** — a column, because the five rungs
#: do not answer the same question and reading them as if they did is a
#: defect with a visible face; each role's own fact in the kind table
#: (``computes``, `execution/architecture.md` § 3.3).
#:
#: * ``"scf"`` — did the SCF converge, and at what energy.  The seed hands the
#:   device a density; the device hands TBtrans a Hamiltonian; a lead hands
#:   the device its Hamiltonian and its Fermi level, the reference the whole
#:   junction is measured against (§ 2a.13).
#: * ``"product"`` — **not an SCF at all.**  TBtrans runs none: there is
#:   nothing to converge and no total energy, and its result is the
#:   transmission the record already carries in its own ``points`` blocks.
STAGE_FACT = {r.name: r.computes for r in _kind("transport").roles}


#: How close two voltages are when they are one point's, in V: a voltage is
#: typed to a few decimals and read back as written, so any difference
#: beyond float noise is another voltage.
SAME_VOLTS_V = 1e-9


def _engine() -> str:
    """THE ENGINE every run of a transport calculation is -- its kind's one
    (`kind_table`): the seed, the leads and the device SIESTA
    (TranSIESTA), the transmission its TBtrans."""
    from ..kind_table import kind
    one, = kind("transport").engines
    return one


#: The engine, by the kind table's name for it.
ENGINE: str = _engine()


def same_volts(a: float, b: float) -> bool:
    """``a`` and ``b`` are one voltage -- THE rule a reader asks when it
    finds a voltage it was given along the axis (the record, its average,
    the data file).  Points joined by the values one door gave both sides
    (the prepared points, `jobset.points.rung_points_of`) carry the same
    floats and are joined by them."""
    return abs(float(a) - float(b)) < SAME_VOLTS_V


def voltages_once(volts, same=same_volts) -> List[float]:
    """``volts`` in their order, each voltage once by ``same`` -- the one
    rule, :func:`same_volts`, unless a caller hands its own in: the one
    listing of a calculation's voltages along an axis, the data file's and
    the frames' average's."""
    out: List[float] = []
    for v in volts:
        if not any(same(v, u) for u in out):
            out.append(float(v))
    return out


# --------------------------------------------------------------------- #
#  Where a rung's attempts are (`engines/transport.md` § 2a.11; plan    #
#  § 5w K10)                                                            #
# --------------------------------------------------------------------- #

def per_point_rungs() -> frozenset:
    """The rungs a bias sweep runs once per point: the `stages` of the role
    items the bias list answers point by point (`template.per_point_items`,
    their ``per_point_from``) -- the device and the transmission, declared
    once, in the catalogue."""
    from ..template import per_point_items
    return frozenset(rung for it in per_point_items().values()
                     for rung in it.stages)


def sweep_points(task, stage: str) -> Tuple[float, ...]:
    """The voltages the description gives ``stage``, as a sweep -- what
    a prep writes; once prepared, the rung runs at the points prep wrote
    (`jobset.points.rung_points_of`) -- the bias list
    -- the list its item is answered from -- for a rung the bias item names
    (:func:`per_point_rungs`: the device, the transmission) when the
    calculation states ``low_bias_approximation: false``; ``()`` for every
    other rung, a single bias, and the low-bias approximation, under which
    the device and the transmission each run once, at 0 V
    (`engines/transport.md` § 2a.10, § 2a.11)."""
    if getattr(task, "low_bias_approximation", None) is not False:
        return ()
    # THE LIST THE RUNG'S ITEM IS ANSWERED FROM, point by point: the field
    # its ``per_point_from`` names (`template.per_point_items`).
    from ..template import per_point_items
    for it in per_point_items().values():
        if stage in it.stages:
            got = tuple(getattr(task, it.per_point_from, ()) or ())
            return got if len(got) > 1 else ()
    return ()


@dataclass(frozen=True)
class Point:
    """One point of a rung that runs per point (`engines/transport.md`
    § 2a.9 *Both axes*, § 2a.11): a frame of the cited set and a voltage,
    each ``None`` when that axis does not vary for the calculation -- and
    its folder below the stage or a run, a level for each axis that varies:
    ``f001/v0.2``, ``f001``, ``v0.2``."""
    frame: Optional[int] = None
    volts: Optional[float] = None
    #: How many frames the set holds -- said in the point's words, never
    #: part of which point it is.
    of: Optional[int] = field(default=None, compare=False)

    @property
    def rel(self) -> str:
        from ..task import bias_token
        return "/".join(
            ([frame_token(self.frame)] if self.frame is not None else [])
            + ([bias_token(self.volts)] if self.volts is not None else []))

    @property
    def prepared(self) -> str:
        """Its prepared folder below the stage -- its own, holding its deck
        and run script (`execution/runs-of-points.md` § 1.1)."""
        return self.rel

    @property
    def round(self) -> str:
        """Its round in words -- the voltage it runs at: every frame's point
        at one voltage is one round (`engines/transport.md` § 2a.11)."""
        from ..units import volts_words
        return volts_words(self.bias_v)

    def facts(self) -> Dict[str, object]:
        """What the point is, as its entry in the run's index keeps it
        (`execution/runs-of-points.md` § 2.3, ``facts``)."""
        return {"frame": self.frame, "of": self.of, "volts": self.volts,
                "bias_v": self.bias_v,
                "frame_words": (frame_words(self.frame, self.of)
                                if self.frame is not None else None)}

    @classmethod
    def from_entry(cls, entry) -> "Point":
        """The point an entry of the run's index is."""
        f = entry.get("facts") or {}
        return cls(frame=f.get("frame"), volts=f.get("volts"), of=f.get("of"))

    @classmethod
    def of_folder(cls, rel: str, *, of: Optional[int]) -> "Optional[Point]":
        """The point a folder below its stage or run is -- ``f001/v0.2``,
        ``f001``, ``v0.2`` -- the reader of :attr:`rel` (`paths.
        frame_index`, `task.token_volts`); ``of`` how many frames the set
        holds.  ``None`` for a path that is no point's."""
        from ..paths import frame_index
        from ..task import token_volts
        frame = volts = None
        for level in str(rel).split("/"):
            if frame is None and volts is None and \
                    frame_index(level) is not None:
                frame = frame_index(level)
            elif volts is None and token_volts(level) is not None:
                volts = token_volts(level)
            else:
                return None
        if frame is None and volts is None:
            return None
        return cls(frame=frame, volts=volts,
                   of=of if frame is not None else None)

    @property
    def to_run(self) -> str:
        """THE WAY FROM THE POINT'S FOLDER UP TO ITS RUN'S, as a deck in
        the point names a file in the run's scratch folder
        (`engines/transport.md` § 2a.11, *What a run's points share*):
        ``..`` per level the point
        has -- ``../..`` for ``f001/v0.2`` -- and ``.`` for a point with no
        level, which is the run itself."""
        return "/".join([".."] * len(self.rel.split("/"))) if self.rel else "."

    @property
    def bias_v(self) -> float:
        """The voltage the point runs at: its own, or 0 V on a calculation
        that sweeps no bias (`engines/transport.md` § 2a.10)."""
        return 0.0 if self.volts is None else float(self.volts)

    def words(self) -> str:
        """The point as a message names it, in full: ``frame 2 of 3
        · 0.2 V`` (`structure.frame_words`) -- the voltage said where the
        axis does not vary too, the 0 V it runs at; its folder
        ``f001/v0.2``."""
        return " · ".join(
            ([frame_words(self.frame, self.of)] if self.frame is not None
             else []) + [self.round])

    def to_wire(self) -> Dict[str, object]:
        """THE POINT ON THE WIRE -- one form, for every answer that names a
        point (prep's, the run list's, the record's): its frame's index, how
        many frames the set holds, the voltage it runs at."""
        return {"frame": self.frame, "of": self.of, "bias_v": self.bias_v}


def described_points(task, stage: str, *, frames: int) -> Tuple[Point, ...]:
    """THE POINTS THE DESCRIPTION GIVES ``stage`` -- what a prep writes a
    deck for, and what a prepared rung's points are compared with
    (`transport.points`; once prepared, every reader asks the ones prep
    wrote, `jobset.points.rung_points_of`; `engines/transport.md` § 2a.11):
    for a
    rung that runs per point (:func:`per_point_rungs`: the device, the
    transmission), each of the cited set's ``frames`` when it holds more than
    one, and each voltage of a self-consistent sweep (:func:`sweep_points`),
    frames outer -- each frame's voltages one chain; ``()`` for a rung that
    varies over neither, which runs once."""
    volts = sweep_points(task, stage)
    fs = (tuple(range(int(frames)))
          if int(frames) > 1 and stage in per_point_rungs() else ())
    if not volts and not fs:
        return ()
    return tuple(Point(frame=f, volts=v, of=int(frames) if fs else None)
                 for f in (fs or (None,)) for v in (volts or (None,)))


def point_folders(stage_dir, points) -> List[Tuple[Path, Point]]:
    """Each of ``points``' PREPARED folder below the stage's folder
    ``stage_dir`` -- ``[(<stage>/<point>, Point)]``, each holding that
    point's deck and run script, what every run of the stage copies --
    ``[]`` for a rung that runs once (`engines/transport.md` § 2a.11).
    ``points`` the caller's: the description's at a prep
    (:func:`described_points`), the prepared ones after (`transport.points`)."""
    from ..calcdirs import prepared_folder
    return [(prepared_folder(stage_dir, pt.prepared), pt) for pt in points]


def points_in(points, run) -> List[Tuple[Path, Point]]:
    """A run's points -- ``[(run-<n>/<point>, Point)]`` -- or ``[]`` for a
    run of a rung that runs once (`engines/transport.md` § 2a.11): of the
    rung's prepared ``points`` (`transport.points`), those it HOLDS, each
    opened at its launch."""
    from ..calcdirs import RunPlace
    place = RunPlace.of(run)
    return [(place.point(pt.rel), pt) for pt in points
            if place.point(pt.rel).is_dir()]


def point_key(pt) -> Tuple[int, float]:
    """A point as matched across two calculations, or a rung and the one
    downstream of it: its frame and its voltage -- a rung that runs once
    (``None``, its one point the run itself, as the gather names it),
    frame 0 and 0 V."""
    return (0, 0.0) if pt is None else (pt.frame or 0, float(pt.volts or 0.0))


def run_folder_at(theirs, run: Path, pt, *, rung: str, downstream: bool
                  ) -> Optional[Path]:
    """THE FOLDER ``run`` HOLDS AT THE POINT ``pt`` -- a frame and a
    voltage, matched as such (:func:`point_key`) among ``theirs``, the
    prepared points of ``rung``, the rung ``run`` is of
    (`transport.points`) -- THE ONE ANSWER, asked by the gather and the
    reuse decision (`engines/transport.md` § 2a.11, § 2a.16): for a rung of
    points, its point's folder at the same frame and voltage; for a rung
    that ran once, the run itself at its own one point, frame 0 at 0 V, as
    ``pt`` ``None`` is -- and to whichever point of a rung ``downstream``
    asks where what it hands on holds no bias: a rung a sweep does not run
    per point (:func:`per_point_rungs` -- the seed, the leads).  A device
    that ran once holds one voltage's Hamiltonian, never another's (each
    transmission point reads its own device point's, § 2a.10).  ``None``
    when it holds no such point."""
    from ..calcdirs import RunPlace
    if not theirs:
        return (run if point_key(pt) == (0, 0.0)
                or (downstream and rung not in per_point_rungs()) else None)
    match = {point_key(q): q for q in theirs}.get(point_key(pt))
    return (RunPlace.of(run).point(match.rel) if match is not None
            else None)


def stage_inputs(stage: str, task_label: str):
    """The ladder's DAG (§ 1, § 6.1), as data: ``[(upstream stage, filename)]`` this
    stage CONSUMES from the concluded attempts of the stages before it.

    The filenames are derived from the SystemLabel rules the renderers
    already fixed — the seed and device share the task's label, each
    electrode's label IS its ``.TSHS`` stem (`kind_table.rung_label`, one
    spelling) —
    so producer and consumer cannot disagree about a name.

    The seed's density starts the device's SCF (user, 2026-10-12: every
    ladder keeps its seed); the electrode and device rows are the physics
    (the self-energies, and the converged H the transmission reads).
    """
    from ..runfiles import SIESTA_DM, SIESTA_TS_HSX, SIESTA_TSHS, compose
    elec = [(s, compose(rung_label(task_label, s), SIESTA_TSHS))
            for s in _kind("transport").leads]
    from .window import window_rung
    if stage == DEVICE_RUNG:
        return [(SEED_RUNG, compose(task_label, SIESTA_DM))] + elec
    if stage == window_rung():
        # TBtrans reads the device's converged H -- which SIESTA 5.x
        # writes as <label>.TS.HSX (the sparse container that replaced
        # the 4.x device .TSHS; measured live 2026-08-29 on 5.4.2) --
        # plus the electrode .TSHS the TS.Elec blocks in the (shared)
        # deck text reference.  The .TSDE is NOT consumed: the TS.HSX
        # already carries the bias point's converged potential.
        return [(DEVICE_RUNG, compose(task_label, SIESTA_TS_HSX))] + elec
    return []


def inputs_of(task, stage: str):
    """:func:`stage_inputs` for ``task``'s ladder."""
    return stage_inputs(stage, task.label)


def hands_on(stage: str, task_label: str, base_dir) -> list:
    """What a point of ``stage`` hands to the next point's start -- the
    calculation's ``along`` row (`warm-files.toml` [transport]), of the
    files this rung itself declares (:func:`warm_declaration`: the device's
    ``.TSDE``; the transmission declares none) -- ``[]`` for a rung that
    does not run per point, the seed and the leads
    (`engines/transport.md` § 2a.11).  The one answer the walk hands
    on by and :func:`products_of` asks a point to hold."""
    if stage not in per_point_rungs():
        return []
    from ..runfiles import compose
    from ..warmfiles import warm_list
    own = {w.name for w in warm_declaration(stage, task_label, base_dir)}
    # THE CALCULATION'S OWN LIST, handed in as the vocabulary its suffixes
    # are declared in (`runfiles.declared`): a row it adds for a new engine
    # build is composed too.
    along = tuple(warm_list(ENGINE, "transport", base_dir).along)
    return [f for f in (compose(task_label, suf, roles=along)
                        for suf in along)
            if f in own]


def products_of(stage: str, task_label: str, *, base_dir=None) -> list:
    """What a run of ``stage`` must hold to be DONE: every file a rung
    downstream takes from it (:func:`stage_inputs`, the DAG, read the other
    way) -- for the transmission, which nothing downstream reads, its own
    deliverable: the ``.TBT.nc``, or a polarized point's ``.TBT_UP.nc`` and
    ``.TBT_DN.nc`` both, as TBtrans names its channels
    (`runfiles.TBTRANS_NC`'s ``tbt``; one entry of alternative sets, which
    `continuation.done` reads) -- and, with ``base_dir``, what a point
    hands to the next point: the calculation's ``along`` row, of the files
    this rung itself declares (the device's ``.TSDE``; the transmission
    declares none).  The products a point must hold (:func:`must_hold`,
    which adds a shared point's ``shared/``) and the gather reads
    (`engines/transport.md` § 2a.11) -- here and nowhere else."""
    from ..runfiles import (SPIN_NON_POLARIZED, SPIN_POLARIZED,
                            TBT_CHANNEL_TAGS, TBT_SPIN_CHANNELS, TBTRANS_NC,
                            compose)
    from .window import window_rung
    if stage == window_rung():
        def ncs(spin):
            return tuple(compose(task_label, TBTRANS_NC,
                                 tbt=TBT_CHANNEL_TAGS[c])
                         for c in TBT_SPIN_CHANNELS[spin])
        # ALTERNATIVE SETS, one per spin, the non-polarized first.
        out = [(ncs(SPIN_NON_POLARIZED), ncs(SPIN_POLARIZED))]
    else:
        out = sorted({fn for downstream in TRANSPORT_STAGES
                      for up, fn in stage_inputs(downstream, task_label)
                      if up == stage})
    # WHAT A POINT HANDS TO THE NEXT POINT is a per-point rung's alone: the
    # seed has no points, and its restart state is its own `.DM` (§ 2a.15).
    if base_dir is not None:
        out += [f for f in hands_on(stage, task_label, base_dir)
                if f not in out]
    return out


def must_hold(stage: str, task_label: str, folder, *, base_dir,
              deck_text: Optional[str] = None) -> list:
    """WHAT A POINT OF ``stage`` IN ``folder`` MUST HOLD TO BE DONE, each
    with the words its absence is said in (`execution/runs-of-points.md`
    § 1.3): its rung's products (:func:`products_of`), and, a transmission
    point that shares energies with a finished calculation's point -- its
    deck records the sharing -- its ``shared/`` with its ``.copied-from``
    (`engines/transport.md` § 2a.16).  The deck is the one in ``folder``,
    or ``deck_text``, a prepared deck's no run holds yet -- launch writing a
    run's index."""
    from ..parse.engines._run_ending import product_words
    from ..runfiles import COPIED_FROM_FILE
    from ..runrecord import copied_from_path
    from .energies import SHARED_DIR, Contours, sharing_of
    out = [(p, product_words(p))
           for p in products_of(stage, task_label, base_dir=base_dir)]
    if (Contours.of_deck(deck_text) if deck_text is not None
            else sharing_of(Path(folder))) is not None:
        out.append((copied_from_path(SHARED_DIR).as_posix(),
                    f"the energies it shares ({SHARED_DIR}/ holds no "
                    f"{COPIED_FROM_FILE})"))
    return out


def warm_declaration(stage: str, task_label: str, base_dir=None):
    """What a transport rung takes from a run of itself it CONTINUES --
    `launch` opening its next run after a stop -- the § 4.2a vocabulary's
    carry rows for the transport type over ``[base]``, on the stages where
    continuing means anything, the seed and the device (`warm-files.toml`:
    the ``.XV`` and ``.DM`` every SIESTA run carries, and [transport]'s
    ``.TSDE``, the NEGF density, read under ``DM.UseSaveDM``, which the
    device deck writes ``.true.``).  A rung takes no
    ``--from`` at prep (`continuation.cannot_be_named`).

    The electrode single-points and the transmission post-processing
    declare NOTHING — re-running them is cheaper than reasoning about a
    half-finished copy: launched again, one runs from its deck alone
    (`continuation.relaunch`).
    """
    if stage not in (SEED_RUNG, DEVICE_RUNG):
        return []
    from ..jobset.model import warm_declaration
    return warm_declaration(ENGINE, task_label, "transport", base_dir)


def engine_tabs() -> List[Dict[str, object]]:
    """The transport tab's engine strip, one entry per engine molbuilder
    knows (`engine_table.engines`), those that run a transport calculation
    first (its parts in the kind table): its name, its word here,
    whether it runs one, and, for one that does not, why -- the disabled
    tab's title (§ 3.8.8)."""
    from ..engine_table import engines
    rec = _kind("transport")
    return [{"name": e, "label": rec.engine_label(e), "runs": e in rec.engines,
             "why": rec.why_not_on(e)}
            for e in sorted(engines(), key=lambda e: e not in rec.engines)]


def rung_notes() -> Dict[str, str]:
    """What each rung computes and hands on -- the ONE-LINE NOTE a surface
    puts beside the rung's name (`engines/transport.md` § 2a.3 "the results
    that propagate", § 6.1; the tab strip of § 3.8.2a), each number it
    names asked of its home: the lead's k-point count along z (the
    catalogue's ``electrode_kz``) and the transmission grid's factor
    (`kmesh.TRANSMISSION_PER_SCF`).  The index a surface shows is the
    rung's position in TRANSPORT_STAGES, one-based."""
    from ..kmesh import TRANSMISSION_PER_SCF as _TBT_FACTOR
    from ..template import catalogue, default_of, one
    from .window import window_rung
    _LEAD_KZ = default_of(one(catalogue(), "electrode_kz", engine=ENGINE),
                          "transport")
    left, right = LEAD_RUNGS
    seed = ("A closed periodic SCF of the whole junction.  It writes the "
            "density the device starts from -- a starting guess only: it "
            "spares the device iterations and changes no result.  "
            "k-points: the shared k-point grid in the electrode plane "
            "(x, y), and one k-point along z, because the cell is long "
            "along z and the device only starts from this density.")
    left_lead = ("The left lead as a bulk crystal.  It writes the "
                 "Hamiltonian, overlap and Fermi level the device builds "
                 "the left self-energy from, and the device takes them "
                 "as given.  k-points: the shared k-point grid in the "
                 "electrode plane (x, y), which must be the device's, "
                 f"and many k-points along z (the lead's own count, "
                 f"{_LEAD_KZ} unless set), because the lead's "
                 "Hamiltonian and Fermi level depend on them.")
    right_lead = ("The right lead, likewise, on the same k-points as the "
                  "left.  Two lead runs even when the leads are "
                  "identical, so the record stays auditable and the "
                  "Results tab compares their Fermi levels.")
    device = ("The open-boundary NEGF SCF of the junction between the two "
              "leads, at the bias.  It writes the converged Hamiltonian "
              "the transmission reads -- one per bias point.  k-points: "
              "the shared k-point grid in the electrode plane (x, y), and "
              "one k-point along z, where the leads' self-energies stand "
              "in for everything beyond the cell.")
    transmission = ("T(E) over the energy window, from that Hamiltonian.  "
                    "tbtrans runs no SCF, so this tab has no SCF settings: "
                    "the ones behind this T(E) are the device's and the "
                    "two leads', on their tabs, and T(E) is only as "
                    "converged as those runs.  k-points: its own "
                    "transmission k-point grid in the electrode plane "
                    "(x, y), finer than the shared one -- "
                    f"{_TBT_FACTOR} times it unless you set it -- because "
                    "T(E) changes more "
                    "sharply from one k-point to the next than the density "
                    "does; and one k-point along z.  Nothing consumes its "
                    "output, so changing the window or the grid re-runs "
                    "the transmission alone, never an NEGF cycle.")
    return {SEED_RUNG: seed, left: left_lead, right: right_lead,
            DEVICE_RUNG: device, window_rung(): transmission}


def stages_for_transport(engine: str, bags=None):
    """The composite's rungs as ``Stage`` objects -- the ladder a new
    description starts from (`jobset.ladder.fresh_stages`, the pair's
    ``ladder``) -- each carrying the overrides that are ITS OWN: *bags*
    maps a rung name to that rung's mapping, and a rung not named gets an
    empty bag.

    The kind's one describe's (`transport.describe`), over the one ladder
    door every describe asks (`fresh_stages`).  A rung this ladder does not
    have is refused by name.

    **Ownership is not decided here.**  The per-rung form asks the question
    per rung (`engines/transport.md` § 3.8.2a), so a bag arrives already
    placed, and the description's own check and ``resolve`` refuse a value
    on a rung that does not read it (``template.why_not_in``).
    """
    from ..jobset.ladder import fresh_stages
    from ..task import Stage

    rungs = [st.name for st in fresh_stages("transport", engine)]
    bags = dict(bags or {})
    unknown = sorted(set(bags) - set(rungs))
    if unknown:
        raise ValueError(
            f"no such stage {', '.join(map(repr, unknown))} -- a transport "
            f"ladder's stages are {', '.join(rungs)}.")
    return [Stage(name=n, overrides=dict(bags.get(n) or {})) for n in rungs]
