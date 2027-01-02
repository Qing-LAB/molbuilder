"""The calculation kinds -- ``data/kind_table.toml`` read, once, into one
:class:`CalculationKind` per table, each with its part on every engine it
runs on (`execution/architecture.md` § 3.3).

**What differs between kinds is a field here, never a branch** (A18): a
kind's name as a person reads it, its rungs' roles and what each computes --
a kind with roles has a linked ladder, one without an independent one
(`job-system.md` § 5.4), and a role that is a lead names the region it
is cut from -- the results it gives, what its description
carries beyond every kind's fields, the charge it fixes, why it takes no
benchmark, the tab that hands it over or where it describes itself, its
topic -- the folder a new project lays down for it -- whether its deck
relaxes the structure, what its root opens and what a rung's folder opens
where that is not a run's own result, its science checks (a part) and the
module that exports its results and what that export asks (its typed
rows), the labels its regions are with what each is for, the checks its
description takes (a part), the kind its citation
is a run of, and the code the shared doors ask of a kind that cites or
extends -- its description's parts;
and on each engine it runs on, the
engine's own name for it, how its stages play
its roles (its rungs, every one in order, where a stage's role is its
name), the ladder a new description starts from, the tiers it is offered
where they are its own, what relaxes the
structure first, a stage older versions wrote that it no longer holds, and
its run of points (its record, `execution/runs-of-points.md` § 2.1), the
order its decks list atoms in, and the code parts the pair names -- its own
tiers, its run of points' declaration, its rung's builder, the inputs its rungs take and
their gather, what `summarize task` adds up, its monitor plugins and the
facts of its result (`execution/monitor-plugins.md` § 3, § 5), and what a
scratch folder's status line reads.  The engines a kind
runs on are its parts -- no second list says which engine runs which kind
-- and each is the engine table's (`engine_table`).

Floor 1 (`execution/architecture.md` § 2.1): data, read once; it imports no
kind and no engine.  A part that is code is named ``module:NAME`` and
resolved by the floor it lives on, through :func:`part`.
"""
from __future__ import annotations

import importlib
import re
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Tuple

from . import data_dir
from .identity import (COMPUTES_PRODUCT, COMPUTES_SCF, electrode_hs_stem,
                       stage_key)
from .persist import unknown_keys
from .units import finite_number_in_text, given_words

if TYPE_CHECKING:
    from .run_plugins import Entry

#: The file, beside the parameter catalogue.
TABLE_FILE = data_dir() / "kind_table.toml"

#: What a rung computes: an SCF, or a product that runs none.  Each is also
#: a named set of roles a catalogue item's ``stages`` may cite
#: (`engines/template.md` § 6.4; :func:`role_set`) -- ``"scf"``, every rung
#: that runs an SCF.
COMPUTES = (COMPUTES_SCF, COMPUTES_PRODUCT)

#: The fields a description may carry beyond every kind's -- each a
#: kind's to carry (``description.carries``): the electrode rename, the
#: voltages -- stated whenever carried -- the finished calculation it
#: extends.
DESCRIPTION_FIELDS = ("swap_electrodes", "bias", "reuses")

#: What a calculation's root opens where that is not one of its runs'
#: results (``root_opens``): its description, through which its report is
#: opened -- composed on read from the folder (`web/results.md` § 0.1).
ROOT_OPENS = ("description",)

#: What a rung's run folder opens where that is not the run's own result
#: (a role's ``opens``): its calculation's report, at the point the folder
#: is (`web/results.md` § 0.1) -- a rung whose engine writes no file a
#: viewer reads on its own.
ROLE_OPENS = ("report",)

_KIND_KEYS = ("noun", "topic", "roles", "results", "description",
              "charge", "no_benchmark", "handover", "relaxes",
              "holds_for_spectrum",
              "root_opens", "validator", "export", "export_asks",
              "export_doc", "regions",
              "description_checks", "on")
_PART_KEYS = ("words", "stage_roles", "points", "rung",
              "inputs", "gather", "continues", "phases", "carried",
              "own_job", "sum", "retired", "ladder",
              "presets", "relaxation", "atom_order", "scratch_status",
              "plugins", "result_facts", "result_line", "no_result")

#: THE TABLE THAT IS NO KIND: what every run has, whatever its kind -- its
#: ``plugins`` (`execution/monitor-plugins.md` § 3).
EVERY_RUN = "every_run"
#: What a plugin's entry states, and what it must.
_PLUGIN_KEYS = ("run", "when", "every", "timeout")
_PLUGIN_NEEDS = ("run", "when", "timeout")
#: How an entry states a time: a whole number of seconds, minutes or hours.
_SPAN = re.compile(r"([1-9][0-9]*)([smh])")
_SPAN_S = {"s": 1, "m": 60, "h": 3600}

#: The parts a pair may name, each ``module:NAME`` (:func:`part_of`) --
#: ``points`` its run of points' declaration (:attr:`RunOfPoints.declaration`).
PART_REFS = ("points", "rung", "inputs", "gather", "continues", "phases",
             "carried", "own_job", "sum",
             "scratch_status", "presets",
             "result_facts", "result_line", "no_result")

#: The parts a kind's description may name for the shared doors that ask of
#: a kind that cites or extends (:func:`description_part`): the limits of
#: extending a finished calculation, the frames its citation holds, how it
#: is described from its citation or the calculation it extends, and the reuse
#: of the calculation it extends -- each ``module:NAME``, or a module named
#: whole where :data:`WHOLE_MODULE_PARTS` says so.
DESCRIPTION_PARTS = ("extension", "cited_frames", "describe", "reuse")
#: THE DOORS A ``reuse`` PART PROVIDES, asked of the module it names: by
#: prep (``decide``, ``copy_in``) and launch (``takes_over``,
#: ``take_into``, ``shared_into``, ``carry_shared``).
REUSE_DOORS = ("decide", "copy_in", "takes_over", "take_into",
               "shared_into", "carry_shared")
#: THE DOORS A ``describe`` PART PROVIDES, asked by the command line's
#: `molbuilder describe`: the describe itself, what it does not take, and
#: its refusal.
DESCRIBE_DOORS = ("describe", "not_taken", "NotDescribed")
#: THE DOORS AN ``export`` PART PROVIDES, asked by the one composition
#: every way to an export takes (`calculation_export.asked_export`): the
#: export itself and the name it writes -- what it asks beyond the form is
#: the kind's declared data, its ``export_asks`` (`model/datafiles.md`
#: § 5a).
EXPORT_DOORS = ("export", "name_of")
#: THE TYPES AN EXPORT'S ASK TAKES: a number, or a flag set or not.
EXPORT_ASK_TYPES = ("number", "flag")
#: THE KEYWORDS EVERY KIND'S ``export`` TAKES BY NAME beside its asks: the
#: ``folder`` it was asked at, and ``spell`` -- how its caller writes an
#: ask's name, which its refusals and what it says spell it by (``laser_nm``
#: in a script, ``--laser-nm`` on the command line).  Its ``name_of`` takes
#: the ``folder`` too: the name is the export's of that folder.
EXPORT_KEYWORDS = ("folder", "spell")
#: THE KEYS OF THE ONE EXPORT ROUTE'S OWN, `GET /api/export`'s: the
#: ``path`` it is asked at and the ``format`` -- every other key of its
#: request an ask's name.
EXPORT_ROUTE_KEYS = ("path", "format")
#: THE NAMES NO ASK TAKES: a surface's own -- the route's
#: (:data:`EXPORT_ROUTE_KEYS`), the command's ``--to`` and ``--bundle``, a
#: script's ``calculation``, ``to`` and ``fmt`` (`postprocess.export`) --
#: and the export door's own keywords (:data:`EXPORT_KEYWORDS`).
EXPORT_ASK_RESERVED = (EXPORT_ROUTE_KEYS + ("to", "bundle", "calculation",
                                            "fmt") + EXPORT_KEYWORDS)
#: THE PARTS NAMED AS A MODULE WHOLE -- a description's ``describe`` and
#: ``reuse``, a kind's ``export`` -- each with the doors it provides: read
#: as the table loads (named whole, never ``module:NAME``) and as the part
#: resolves (every door there, :func:`description_part`,
#: :func:`export_of`); every other part is ``module:NAME``.
WHOLE_MODULE_PARTS = {"describe": DESCRIBE_DOORS, "reuse": REUSE_DOORS,
                      "export": EXPORT_DOORS}

#: A RUN OF POINTS' RECORD (`execution/runs-of-points.md` § 2.1): whether its
#: points share ONE wall or are told EACH their own.
WALL_ONE, WALL_EACH = "one", "each"
WALLS = (WALL_ONE, WALL_EACH)
#: The moments a kind's own steps run at, around a point's engine
#: (`runs-of-points.md` § 1.2): before it, after it, and the kind's pick
#: before each point of a container -- a kind that names ``pick`` picks
#: (*The kind's pick*), and names its ``queue``, the rule its pick runs
#: (:attr:`RunOfPoints.queue`).
STEP_MOMENTS = ("before", "after", "pick")
_POINTS_KEYS = ("declaration", "unit", "finished", "wall", "count",
                "outcome", "queue", "steps")
#: The record's keys a kind may leave out: ``steps``, for a kind that works
#: not between its points; ``queue``, for a kind that does not pick.
_POINTS_OPTIONAL = ("queue", "steps")


class KindTableError(ValueError):
    """The kind table does not say what a kind must, a kind or an engine
    named that it does not hold, or a part that does not resolve -- said
    with the record and the key."""


@dataclass(frozen=True)
class Role:
    """One rung's role: what the rung does, named by its kind, and what it
    computes (:data:`COMPUTES`)."""
    name: str
    computes: str
    #: The region of the junction a LEAD is cut from -- its files are on
    #: that region's name (:func:`rung_label`) and it samples the transport
    #: axis with its own count -- or ``None``: the rung is no lead
    #: (`execution/architecture.md` § 3.3).
    lead: Optional[str] = None
    #: What the rung's run folder opens where that is not the run's own
    #: result (:data:`ROLE_OPENS`) -- or ``None``: its own result.
    opens: Optional[str] = None
    #: A LEAD's label, what it is for -- the sentence the label palette shows
    #: beside it -- or ``None`` for a role that is no lead.
    about: Optional[str] = None


@dataclass(frozen=True)
class Region:
    """A label besides the leads that a kind reads on its structure's atoms
    (``regions``) -- a transport junction's ``bridge`` -- and what it is
    for, the sentence the label palette shows beside it."""
    name: str
    about: str


@dataclass(frozen=True)
class Retired:
    """A stage older versions wrote that a pair no longer holds beside its
    others: its name, the role it played, the version that retired it, and
    why -- the description's check refuses one still holding it, saying
    where it went: its overrides set on the others, on Task setup."""
    stage: str
    role: str
    since: str
    why: str

    def held_beside_others(self, names) -> Optional[str]:
        """THE NAME, among a description's stage ``names``, OF THIS STAGE
        held beside others -- matched as every reader matches a stage's
        name (`identity.stage_key`) -- or ``None``: what the description's
        check refuses at acting and its reading says (`task.family`)."""
        names = [str(n) for n in names]
        if len(names) < 2:
            return None
        return next((n for n in names
                     if stage_key(n) == stage_key(self.stage)), None)


@dataclass(frozen=True)
class Result:
    """One result a kind gives (`engines/template.md` § 6.2a): its key --
    what an item's ``result`` names -- and the card's title and the one
    line under it, saying what it gives and what it costs."""
    key: str
    title: str
    line: str


@dataclass(frozen=True)
class Description:
    """What a kind's description carries beyond every kind's fields."""
    #: The slot it cites instead of holding a structure -- its structure IS
    #: that citation, and its identity is the citation -- or ``None``: it
    #: holds a structure.
    cites: Optional[str] = None
    #: The fields only it may state (:data:`DESCRIPTION_FIELDS`).
    carries: Tuple[str, ...] = ()
    #: The kind of run its citation is -- an optimization, whose order rule
    #: judges the cited deck -- or ``None``: it cites nothing.
    cited_kind: Optional[str] = None
    #: Its parts for the shared doors (:data:`DESCRIPTION_PARTS`), by key --
    #: each ``module:NAME``, or a module named whole
    #: (:data:`WHOLE_MODULE_PARTS`).
    parts: Mapping[str, str] = None  # type: ignore[assignment]


@dataclass(frozen=True)
class ExportAsk:
    """ONE THING A KIND'S EXPORT ASKS BEYOND ITS FORM (`model/datafiles.md`
    § 5a) -- its ``name`` (the request's key, the command line's
    ``--name``), its ``type`` (:data:`EXPORT_ASK_TYPES`) and the ``words`` a
    person reads beside it; a number's ``box``, the words of the page's box
    that holds its value -- the box's label, which the page reads from here,
    ``…`` where the box stands among them; a flag's ``form``, the one form
    it is asked with, and its ``button``, the words of the page's button
    that asks it."""
    name: str
    type: str
    words: str
    box: Optional[str] = None
    form: Optional[str] = None
    button: Optional[str] = None


@dataclass(frozen=True)
class FixedCharge:
    """The charge a kind fixes, and why."""
    value: int
    why: str


@dataclass(frozen=True)
class RunOfPoints:
    """A PAIR'S RUN OF POINTS, as the kind table states it
    (`execution/runs-of-points.md` § 2.1): what never changes for the pair
    -- the floor-4 part that declares its points, what one point is called,
    when its run is finished, its wall, its words and, where it picks, what
    is to come (parts of floor 1 that travel beside the job) and its own
    steps around a point's engine."""
    #: ``module:NAME`` of its declaration (`jobset.points.PointsOf`).
    declaration: str
    #: What one point is called in a person's words -- *point*, *call*.
    unit: str
    #: When the run is finished: every point ``done``, or every point
    #: ``ran`` (`runpoints.DONE`, `runpoints.RAN`).
    finished: str
    #: Whether its points share ``one`` wall or are told ``each`` their own
    #: (:data:`WALLS`).
    wall: str
    #: ``module:NAME`` of the count's words, ``(rows, facts) -> str``.
    count: str
    #: ``module:NAME`` of a round's outcome, ``(index, rows, round, run_dir,
    #: names) -> Optional[str]``.
    outcome: str
    #: ``module:NAME`` of WHAT IS TO COME in a picking kind's containers,
    #: ``(rows, facts, stage_dir) -> runpoints.Queue`` -- the rule its pick
    #: runs, composed from the stage's files as they are now wherever what
    #: is to come is said (`runs-of-points.md` § 1.2, *The kind's pick*,
    #: rule 4): on the job through `runpoints.rows_and_queue`, on this
    #: machine resolved by :func:`part`.  ``None`` for a kind that does not
    #: pick.
    queue: Optional[str] = None
    #: Its own steps, each a verb of the job's bundle, by moment
    #: (:data:`STEP_MOMENTS`) -- ``{}`` for a kind that works not between
    #: its points.
    steps: Mapping[str, str] = None  # type: ignore[assignment]


@dataclass(frozen=True)
class KindOnEngine:
    """A kind's part on one engine: what the pair decides."""
    kind: str
    engine: str
    #: The engine's own name for the kind, where it has one -- *TranSIESTA*.
    words: Optional[str] = None
    #: How its stages play the kind's roles: ``"own"``, its stages its rungs
    #: -- every role, in order, a stage's role its name; ``"every"``, each
    #: stage every role; or the roles each stage plays -- ``None`` for a
    #: kind without roles.
    stage_roles: Any = None
    #: The stages it fixes, in order -- its rungs, where ``stage_roles`` is
    #: ``"own"`` -- or ``None``.
    stages: Optional[Tuple[str, ...]] = None
    #: The ladder a new description starts from, each stage with no
    #: overrides -- its fixed stages, else as it lists them (a vibration's
    #: one stage, ``freq``, which a person may add to) -- or ``None``: its
    #: engine's ladder (the engine table's ``presets``).
    ladder: Optional[Tuple[str, ...]] = None
    #: ``module:NAME`` of its own tiers, ``{tier: {item: value}}`` in the
    #: engine table's ``presets`` shape -- the settings its science grades
    #: where they are not its engine's ladder's (a SIESTA vibration's
    #: optical cutoff) -- or ``None``.  Read through one door,
    #: `jobset.ladder.tiers_of` (`execution/architecture.md` § 3.3).
    presets: Optional[str] = None
    #: Its run of points (:class:`RunOfPoints`), or ``None`` for a pair
    #: whose every rung runs once.
    run_of_points: Optional[RunOfPoints] = None
    #: ``module:NAME`` of its rung's builder (the conductor's), or ``None``.
    rung: Optional[str] = None
    #: For a kind whose rungs take inputs: ``module:NAME`` of
    #: ``(task, stage) -> [(stage upstream, file)]``, which rung hands which
    #: file (floor 3, `jobset.ladder`) -- ``None`` where a stage builds on
    #: no other.
    inputs: Optional[str] = None
    #: With ``inputs``: ``module:NAME`` of the gather that takes them at a
    #: rung's first launch (the ready door's, `jobset.ready`).
    gather: Optional[str] = None
    #: ``module:NAME`` of ``(stages, stage) -> Optional[str]``, the stage a
    #: stage of a linked kind continues from -- ``stages`` ``[(name, the
    #: phases it runs, the phases it takes over)]`` in ladder order (floor
    #: 3, `jobset.ladder`) -- or ``None`` where none continues from another
    #: (a displacement sweep's later stage and a *Refine Raman* stage, the
    #: first, `engines/vibration.md` § 5.9, `engines/vibration-raman.md` § 3).
    continues: Optional[str] = None
    #: With ``continues``: ``module:NAME`` of ``(resolved config) -> the
    #: phases it runs, by name`` -- what a prepared job records
    #: (`model.Job.phases`).
    phases: Optional[str] = None
    #: With ``continues``: ``module:NAME`` of ``(resolved config) -> the
    #: phases it takes over from the stage it continues from, by name`` --
    #: what a prepared job records (`model.Job.carried`).
    carried: Optional[str] = None
    #: ``module:NAME`` of ``(resolved config) -> why the stage is a job of
    #: its own, or None`` -- a stage the default grouping puts in no group
    #: above it (`jobset.group.why_not_join`; `job-request.md` § 3.3): a
    #: *Refine Raman* stage, launched, read and stopped alone
    #: (`engines/vibration-raman.md` § 3).  ``None`` where every stage may
    #: join.
    own_job: Optional[str] = None
    #: ``module:NAME`` of what ``summarize task`` adds up for it -- a
    #: `jobset.summarize.TaskSum` (floor 6) -- or ``None``: its stages each
    #: write their own result.
    sum: Optional[str] = None
    #: A stage older versions wrote that it no longer holds, or ``None``.
    retired: Optional[Retired] = None
    #: What relaxes the structure first, in a person's words, where the
    #: pair relaxes before it measures -- a vibration's -- or ``None``.
    relaxation: Optional[str] = None
    #: The order its decks list atoms in, where it is not the structure's
    #: own -- a word of `atom_permutation.SORT_KEY_NAMES` -- or ``None``: the
    #: user order (:func:`atom_order`).
    atom_order: Optional[str] = None
    #: ``module:NAME`` of the line Status shows about a rung's scratch
    #: folder, for a pair whose rung keeps one, or ``None``.
    scratch_status: Optional[str] = None
    #: ITS OWN MONITOR PLUGINS (`run_plugins.Entry`;
    #: `execution/monitor-plugins.md` § 3), in the table's order -- ``()``
    #: for a pair whose engine writes its own result.  A pair that declares
    #: one refuses at launch its jobs prepared before the release that
    #: brought it (`calculation.Calculation.older_prep`).
    plugins: "Tuple[Entry, ...]" = ()
    #: ``module:NAME`` of THE FACTS OF ITS RESULT -- ``(run, names, reading)
    #: -> Optional[dict]``, numbers and names, ``run`` the run's folder,
    #: ``names`` its stage's (`runfiles.RunNames`), ``reading`` a call that
    #: answers the run's output as the monitor reads it (`monitor.JobStatus`)
    #: -- a part that travels with the job (`execution/monitor-plugins.md`
    #: § 5), asked by the ``summary`` plugin -- or ``None``: it has none.
    result_facts: Optional[str] = None
    #: ``module:NAME`` of the line its stage's ladder row says of its
    #: result -- ``(calc, got, facts) -> Optional[str]``, ``got`` the stage's
    #: newest run's `continuation.RunResult` and ``facts`` those its summary
    #: holds (`web/results.md` § 2.4) -- or ``None``: its row says none.
    result_line: Optional[str] = None
    #: ``module:NAME`` of why its stage's newest run holds no result --
    #: ``(calc, got) -> Optional[str]``, the sentence the stage's folder and
    #: its ladder row say (`web/results.md` § 0.1, § 2.4), ``None`` where
    #: the run holds its result -- or ``None``.
    no_result: Optional[str] = None

    @property
    def points(self) -> Optional[str]:
        """``module:NAME`` of its run of points' declaration (floor 4), or
        ``None`` for a pair whose every rung runs once."""
        return (self.run_of_points.declaration
                if self.run_of_points is not None else None)


@dataclass(frozen=True)
class CalculationKind:
    """One kind of calculation, as the kind table states it."""
    name: str
    #: Its name as a person reads it -- *transport calculation*.
    noun: str
    #: The folder every new project lays down for its calculations --
    #: a project's run topics are the kinds' (`job-contracts.md` § 2.5).
    topic: str
    #: Its rungs' roles -- a kind with roles has a LINKED ladder, each
    #: stage building on what its kind says; one without, an INDEPENDENT
    #: one, each stage continuing from the one before (`job-system.md`
    #: § 5.4).
    roles: Tuple[Role, ...] = ()
    results: Tuple[Result, ...] = ()
    #: What its description carries beyond every kind's fields.
    description: Description = Description()
    #: The charge it fixes, with why, or ``None``: its charge is resolved
    #: (`electronic_state`).
    charge: Optional[FixedCharge] = None
    #: Why it takes no benchmark, or ``None``: it takes one where its
    #: engine has a benchmark lane.
    no_benchmark: Optional[str] = None
    #: The tab that hands it over to Task setup, by its key in
    #: `web/tabs.py` -- or ``None``: it describes on its own tab, nothing
    #: awaiting.
    handover: Optional[str] = None
    #: Whether its deck relaxes the structure -- an optimization's -- which
    #: the progress log seeded for its run states as its targets.
    relaxes: bool = False
    #: Whether it holds the spectrum's own label, ``frozen_for_spectrum``, with
    #: ``frozen_atoms`` -- a vibration's: what shared code hands the structure's
    #: one read of the atoms held (``Structure.held_atoms(for_spectrum=...)``,
    #: `model/structure-annotations.md` § 2).
    holds_for_spectrum: bool = False
    #: What its root opens where that is not one of its runs' results
    #: (:data:`ROOT_OPENS`), or ``None``.
    root_opens: Optional[str] = None
    #: ``module:NAME`` of its science checks, where it has its own -- run by
    #: the settings gate on every deck of it (`validation.validate`) -- or
    #: ``None``: its engine's checks are its science.
    validator: Optional[str] = None
    #: The module that exports its results -- ``export(calc, fmt, *,
    #: folder, spell, **asks)``, ``name_of(calc, fmt, *, folder,
    #: **asks)`` -- or ``None``: it exports nothing (:func:`export_of`).
    export: Optional[str] = None
    #: What its export asks beyond the form, a row each (:class:`ExportAsk`).
    export_asks: Tuple["ExportAsk", ...] = ()
    #: The document that says how to read its export in Python -- a path
    #: below ``docs/``, the page's *How to read these in Python*.
    export_doc: Optional[str] = None
    #: The labels besides its leads that it reads on its structure's atoms,
    #: each with its sentence (:class:`Region`), in order.
    regions: Tuple[Region, ...] = ()
    #: ``module:NAME`` of its description's own checks before any deck --
    #: ``(task, ladder) -> [Issue]``, run by `validation.task.preflight` --
    #: or ``None``.
    description_checks: Optional[str] = None
    #: Its part on each engine it runs on, by the engine's name.
    parts: Mapping[str, KindOnEngine] = None  # type: ignore[assignment]

    def role(self, name: str) -> Optional[Role]:
        """Its role called ``name``, or ``None``: it has none of that
        name."""
        return next((r for r in self.roles if r.name == name), None)

    def opens_report(self, name: str) -> bool:
        """Whether a run folder of its rung ``name`` opens its calculation's
        report -- the role's ``opens`` (:data:`ROLE_OPENS`): a rung whose
        engine writes no file a viewer reads on its own, its result the
        report at the point the folder is (`web/results.md` § 0.1)."""
        role = self.role(name)
        return role is not None and role.opens == ROLE_OPENS[0]

    @property
    def role_names(self) -> Tuple[str, ...]:
        """Its rungs' roles, in order; ``()`` for a kind without roles,
        every rung of which reads every item it carries."""
        return tuple(r.name for r in self.roles)

    @property
    def engines(self) -> Tuple[str, ...]:
        """The engines it runs on -- its parts."""
        return tuple(self.parts)

    @property
    def leads(self) -> Dict[str, str]:
        """Its leads, each role's name to the region it is cut from, in
        order; ``{}`` for a kind without leads -- one that is open along
        the transport axis on no rung (`engines/siesta.md` § 6.1)."""
        return {r.name: r.lead for r in self.roles if r.lead}

    @property
    def labels(self) -> Tuple[Tuple[str, str], ...]:
        """THE LABELS IT READS on its structure's atoms, each with what it is
        for: its leads' regions, then its other ``regions``, in order -- the
        label palette's names and sentences (`web/molview.md`)."""
        return (tuple((r.lead, r.about) for r in self.roles if r.lead)
                + tuple((g.name, g.about) for g in self.regions))

    @property
    def label_tail(self) -> int:
        """How much longer than the calculation's label its longest
        lead's stem is (:func:`rung_label`) -- what the label's cap budgets
        (`identity.normalise_id`); 0 for a kind without leads."""
        return max((len(electrode_hs_stem("", region).encode("utf-8"))
                    for region in self.leads.values()), default=0)

    @property
    def with_article(self) -> str:
        """Its name with its article, as a sentence says it -- *an
        optimization*, *a transport calculation*."""
        return f"{'an' if self.noun[:1] in 'aeiou' else 'a'} {self.noun}"

    def cited_run(self, before: Optional[str] = None) -> str:
        """THE RUN ITS CITATION IS, in words -- *an optimization's run* --
        from the kind its description cites (``Description.cited_kind``):
        the one spelling every refusal, help line and page line that names
        the cited run reads (`engines/transport.md` § 3.1).  ``before``, the
        words a sentence says before the kind where it has its own (*a
        finished*, *another*); else the kind's article.  A kind that cites
        nothing is refused."""
        if self.description.cited_kind is None:
            raise KindTableError(f"{self.with_article} cites no run")
        cited = kind(self.description.cited_kind)
        return (f"{cited.with_article}'s run" if before is None
                else f"{before} {cited.noun}'s run")

    def citation_said(self) -> str:
        """WHAT ITS CITATION NAMES, the two kinds `engines/transport.md`
        § 3.1 states, in words -- *the folder of a finished optimization's
        run, or a structure pair's .xyz that records its optimization* --
        the one phrase every refusal, help line and page line that says
        what to cite reads; the run in it :meth:`cited_run`'s.  A kind that
        cites nothing is refused."""
        from .runfiles import PAIRED_SUFFIX
        run = self.cited_run("a finished")
        return (f"the folder of {run}, or a structure pair's {PAIRED_SUFFIX} "
                f"that records its {kind(self.description.cited_kind).noun}")

    def engine_label(self, engine: str) -> str:
        """``engine``'s name for this kind: its part's own (*TranSIESTA*),
        else the engine's (`engine_table`), for one it does not run on --
        what an engine tab is named (`engines/transport-tab.md` § 9)."""
        from .engine_table import engine as _engine
        got = self.parts.get(str(engine))
        return got.words if got is not None and got.words else \
            _engine(engine).words

    def why_not_on(self, engine: str) -> Optional[str]:
        """Why it cannot be described on ``engine``, or ``None`` when it
        can -- the one sentence a disabled engine tab and every door that
        refuses the engine say (`engines/transport-tab.md` § 9)."""
        from .engine_table import engines
        if str(engine) in self.parts:
            return None
        ships = " and ".join(self.engine_label(e) for e in self.engines)
        if engine not in engines():
            return (f"{engine!r} is no engine molbuilder knows; {self.topic} "
                    f"ships on {ships}")
        return (f"no {self.engine_label(engine)} {self.topic} backend is "
                f"built yet; {self.topic} ships on {ships}")

    def on(self, engine: str) -> KindOnEngine:
        """Its part on ``engine``, or :class:`KindTableError` naming the
        engines it runs on."""
        got = self.parts.get(str(engine))
        if got is None:
            raise KindTableError(
                f"{self.with_article} does not run on {engine!r} -- it runs "
                f"on {', '.join(self.engines)} ({TABLE_FILE.name})")
        return got


def _refuse(where: str, why: str) -> None:
    raise KindTableError(f"{TABLE_FILE.name} {where}: {why}")


def _run_of_points(where: str, body: object) -> RunOfPoints:
    """A pair's run of points read and checked (`runs-of-points.md`
    § 2.1): every key it must state, each value one of its words; a part's
    resolving is the floor's that asks it."""
    if not isinstance(body, dict):
        _refuse(where, "is not a table")
    said = unknown_keys(body, _POINTS_KEYS)
    if said:
        _refuse(where, said)
    missing = [k for k in _POINTS_KEYS
               if k not in _POINTS_OPTIONAL and k not in body]
    if missing:
        _refuse(where, f"no {', '.join(missing)} -- a run of points states "
                       f"each")
    from .runpoints import DONE, RAN       # the job's own words, asked here
    for key, words in (("finished", (DONE, RAN)), ("wall", WALLS)):
        if body[key] not in words:
            _refuse(where, f"{key} is {body[key]!r} -- one of "
                           f"{', '.join(words)}")
    for key in ("declaration", "count", "outcome", "queue"):
        if key in body and ":" not in str(body[key]):
            _refuse(where, f"{key} is {body[key]!r} -- a part is "
                           f"\"module:NAME\"")
    steps = body.get("steps") or {}
    if not isinstance(steps, dict):
        _refuse(where, f"steps is {steps!r} -- a table of its moments, "
                       f"{', '.join(STEP_MOMENTS)}")
    odd = sorted(set(steps) - set(STEP_MOMENTS))
    if odd:
        _refuse(where, f"steps names {', '.join(odd)} -- its moments are "
                       f"{', '.join(STEP_MOMENTS)}")
    if "pick" in steps and "queue" not in body:
        _refuse(where, "steps names a pick and no queue -- a kind that "
                       "picks names what is to come, the rule its pick runs")
    if "queue" in body and "pick" not in steps:
        _refuse(where, "queue is named and steps names no pick -- what is "
                       "to come is a picking kind's")
    return RunOfPoints(declaration=str(body["declaration"]),
                       unit=str(body["unit"]), finished=body["finished"],
                       wall=body["wall"], count=str(body["count"]),
                       outcome=str(body["outcome"]),
                       queue=(str(body["queue"]) if "queue" in body
                              else None),
                       steps={k: str(v) for k, v in steps.items()})


def _span(where: str, key: str, value: object) -> int:
    """A time an entry states -- ``30s``, ``5m``, ``1h`` -- in seconds."""
    m = _SPAN.fullmatch(value) if isinstance(value, str) else None
    if m is None:
        _refuse(where, f"{key} is {value!r} -- a whole number of seconds, "
                       f"minutes or hours: 30s, 5m, 1h")
    return int(m.group(1)) * _SPAN_S[m.group(2)]


def _plugins(where: str, body: object) -> "Tuple[Entry, ...]":
    """A table's plugins read and checked (`execution/monitor-plugins.md`
    § 3), each refusal naming its entry; a part's resolving is prep's."""
    from .run_plugins import EVENTS, Entry  # the framework's own
    if not isinstance(body, dict) or not all(
            isinstance(e, dict) for e in body.values()):
        _refuse(where, "plugins is a table, one entry for each plugin")
    out = []
    for name, entry in body.items():
        at = f"{where[:-1]}.plugins.{name}]"
        said = unknown_keys(entry, _PLUGIN_KEYS)
        if said:
            _refuse(at, said)
        missing = [k for k in _PLUGIN_NEEDS if k not in entry]
        if missing:
            _refuse(at, f"no {', '.join(missing)} -- a plugin states each")
        if not (isinstance(entry["run"], str) and ":" in entry["run"]):
            _refuse(at, f"run is {entry['run']!r} -- a part is "
                        f"\"module:NAME\"")
        when = entry["when"]
        odd = ([w for w in when if w not in EVENTS]
               if isinstance(when, list) else [when])
        if odd or not when:
            _refuse(at, f"when names {', '.join(map(repr, odd)) or 'none'} "
                        f"-- a list of the events {', '.join(EVENTS)}")
        out.append(Entry(
            name=name, run=entry["run"], when=tuple(when),
            timeout=_span(at, "timeout", entry["timeout"]),
            every=(_span(at, "every", entry["every"]) if "every" in entry
                   else None)))
    return tuple(out)


def _part(kind: str, engine: str, body: object,
          roles: Tuple[str, ...]) -> KindOnEngine:
    where = f"[{kind}.on.{engine}]"
    if not isinstance(body, dict):
        _refuse(where, "is not a table")
    said = unknown_keys(body, _PART_KEYS)
    if said:
        _refuse(where, said)
    sr = body.get("stage_roles")
    if roles and sr is None:
        _refuse(where, "no stage_roles -- how its stages play the kind's "
                       "roles: \"own\", \"every\" or a list of roles")
    if sr is not None and not roles:
        _refuse(where, "stage_roles on a kind without roles")
    if isinstance(sr, list):
        bad = [r for r in sr if r not in roles]
        if bad or not sr:
            _refuse(where, f"stage_roles names {bad or 'no role'} -- the "
                           f"kind's roles are {', '.join(roles)}")
        sr = tuple(sr)
    elif sr is not None and sr not in ("own", "every"):
        _refuse(where, f"stage_roles {sr!r} is \"own\", \"every\" or a "
                       f"list of roles")
    # THE STAGES IT FIXES: its rungs where its stages play their own roles,
    # read off the roles -- and so the ladder a new description starts from;
    # else the ladder as the pair lists it, where it lists one (a
    # vibration's one stage), each a new description's, with no overrides.
    stages = tuple(roles) if sr == "own" else None
    ladder = body.get("ladder")
    if ladder is not None:
        if sr == "own":
            _refuse(where, "ladder on a pair whose stage_roles is \"own\" "
                           "-- its stages are the kind's roles, read off them")
        if (not isinstance(ladder, list) or not ladder
                or not all(isinstance(x, str) and x for x in ladder)):
            _refuse(where, "ladder is a list of stage names")
        ladder = tuple(ladder)
    else:
        ladder = stages
    if ("inputs" in body) != ("gather" in body):
        _refuse(where, "a stage's inputs and the gather that takes them come "
                       "together")
    if "inputs" in body and not roles:
        _refuse(where, "inputs on a kind without roles -- its stages "
                       "continue from the one before")
    if "continues" in body and not roles:
        _refuse(where, "continues on a kind without roles -- its stages "
                       "continue from the one before")
    if not ("continues" in body) == ("phases" in body) == (
            "carried" in body):
        _refuse(where, "the stage a stage continues from, the phases it "
                       "runs and the phases it takes over come together")
    retired = body.get("retired")
    if retired is not None:
        if (not isinstance(retired, dict)
                or set(retired) != {"stage", "role", "since", "why"}
                or not all(isinstance(v, str) and v
                           for v in retired.values())):
            _refuse(where, "retired is {stage, role, since, why} -- the "
                           "stage, the role it played, the version that "
                           "retired it and why")
        if retired["role"] not in roles:
            _refuse(where, f"retired names role {retired['role']!r} -- the "
                           f"kind's roles are {', '.join(roles) or 'none'}")
        retired = Retired(**retired)
    relaxation = body.get("relaxation")
    if relaxation is not None and not (isinstance(relaxation, str)
                                       and relaxation):
        _refuse(where, "relaxation is a sentence -- what relaxes the "
                       "structure first")
    from .atom_permutation import SORT_KEY_NAMES
    atom_order = body.get("atom_order")
    if atom_order is not None and atom_order not in SORT_KEY_NAMES:
        _refuse(where, f"atom_order is {atom_order!r} -- one of "
                       f"{', '.join(SORT_KEY_NAMES)} (atom_permutation)")
    for key in PART_REFS:
        if key == "points" or key not in body:
            continue                    # `points` is a table, checked below
        if not (isinstance(body[key], str) and ":" in body[key]):
            _refuse(where, f"{key} is {body[key]!r} -- a part is "
                           f"\"module:NAME\"")
    points = body.get("points")
    return KindOnEngine(kind=kind, engine=engine, words=body.get("words"),
                        stage_roles=sr,
                        stages=stages, ladder=ladder,
                        presets=body.get("presets"),
                        run_of_points=(_run_of_points(f"[{kind}.on.{engine}"
                                                      f".points]", points)
                                       if points is not None else None),
                        rung=body.get("rung"),
                        inputs=body.get("inputs"), gather=body.get("gather"),
                        continues=body.get("continues"),
                        phases=body.get("phases"),
                        carried=body.get("carried"),
                        own_job=body.get("own_job"),
                        sum=body.get("sum"), retired=retired,
                        relaxation=relaxation, atom_order=atom_order,
                        scratch_status=body.get("scratch_status"),
                        plugins=_plugins(where, body.get("plugins") or {}),
                        result_facts=body.get("result_facts"),
                        result_line=body.get("result_line"),
                        no_result=body.get("no_result"))


def _kind(name: str, body: object, engines: Tuple[str, ...]
          ) -> CalculationKind:
    where = f"[{name}]"
    if not isinstance(body, dict):
        _refuse(where, "is not a table")
    said = unknown_keys(body, _KIND_KEYS)
    if said:
        _refuse(where, said)
    if not body.get("noun"):
        _refuse(where, "no noun -- its name as a person reads it")
    if not (isinstance(body.get("topic"), str) and body["topic"]):
        _refuse(where, "no topic -- the folder a new project lays down "
                       "for it")
    for key in ("roles", "results"):
        if not isinstance(body.get(key, []), list) or not all(
                isinstance(r, dict) for r in body.get(key, [])):
            _refuse(where, f"{key} is a list of tables")
    if not isinstance(body.get("on", {}), dict):
        _refuse(where, "on is a table, one part per engine")
    roles = []
    for r in body.get("roles", ()):
        if (not {"name", "computes"} <= set(r)
                <= {"name", "computes", "lead", "about", "opens"}
                or r["computes"] not in COMPUTES
                or ("lead" in r and not (isinstance(r["lead"], str)
                                         and r["lead"]))
                or ("lead" in r) != ("about" in r)
                or ("about" in r and not (isinstance(r["about"], str)
                                          and r["about"]))
                or ("opens" in r and r["opens"] not in ROLE_OPENS)):
            _refuse(where, f"a role is {{name, computes}}, a lead's region "
                           f"with what its label is for (lead, about) and "
                           f"what its folder opens -- computes one of "
                           f"{', '.join(COMPUTES)}, opens one of "
                           f"{', '.join(ROLE_OPENS)} -- got {r!r}")
        roles.append(Role(name=str(r["name"]), computes=str(r["computes"]),
                          lead=r.get("lead"), opens=r.get("opens"),
                          about=r.get("about")))
    regions = []
    raw_regions = body.get("regions", [])
    if not isinstance(raw_regions, list):
        _refuse(where, "regions is a list of {name, about}")
    for g in raw_regions:
        if (not isinstance(g, dict) or set(g) != {"name", "about"}
                or not all(isinstance(v, str) and v for v in g.values())):
            _refuse(where, f"a region is {{name, about}} -- the label and "
                           f"what it is for -- got {g!r}")
        regions.append(Region(name=g["name"], about=g["about"]))
    results = []
    for r in body.get("results", ()):
        if set(r) != {"key", "title", "line"}:
            _refuse(where, f"a result is {{key, title, line}} -- got {r!r}")
        results.append(Result(key=str(r["key"]), title=str(r["title"]),
                              line=str(r["line"])))
    for key, named in (("roles", [r.name for r in roles]),
                       ("results", [r.key for r in results]),
                       ("labels", [r.lead for r in roles if r.lead]
                        + [g.name for g in regions])):
        twice = sorted({n for n in named if named.count(n) > 1})
        if twice:
            _refuse(where, f"{key} names {', '.join(twice)} twice")
    desc = body.get("description", {})
    if not isinstance(desc, dict):
        _refuse(where, f"description is a table of cites, carries, "
                       f"cited_kind and its parts "
                       f"({', '.join(DESCRIPTION_PARTS)})")
    said = unknown_keys(desc, ("cites", "carries", "cited_kind",
                               *DESCRIPTION_PARTS))
    if said:
        _refuse(where, f"description: {said}")
    carries = desc.get("carries", [])
    if (not isinstance(carries, list)
            or set(carries) - set(DESCRIPTION_FIELDS)):
        _refuse(where, f"description.carries is a list of "
                       f"{', '.join(DESCRIPTION_FIELDS)}")
    if "cites" in desc and not (isinstance(desc["cites"], str)
                                and desc["cites"]):
        _refuse(where, "description.cites is the slot's name")
    # WHAT A CITATION IS, AND THE DOORS OF A KIND THAT CITES OR EXTENDS, come
    # with what makes them asked: a citation with a cited slot, the
    # extension and the reuse with a carried `reuses`.
    for key, needs, has in (
            ("cited_kind", "cites", "cites" in desc),
            ("cited_frames", "cites", "cites" in desc),
            ("describe", "cites or carries reuses",
             "cites" in desc or "reuses" in carries),
            ("extension", "carries reuses", "reuses" in carries),
            ("reuse", "carries reuses", "reuses" in carries)):
        if key in desc and not has:
            _refuse(where, f"description.{key} on a kind whose description "
                           f"does not state {needs}")
        if key in desc and not (isinstance(desc[key], str) and desc[key]):
            _refuse(where, f"description.{key} is a name")
    # A KIND THAT CITES OR CARRIES `reuses` NAMES WHAT ANSWERS FOR IT --
    # the doors that read a citation's frames, or extend a finished
    # calculation, ask the part, never a module by name.
    for needs, has, keys in (("cites", "cites" in desc,
                              ("cited_frames", "describe")),
                             ("carries reuses", "reuses" in carries,
                              ("extension", "reuse", "describe"))):
        for key in (keys if has else ()):
            if key not in desc:
                _refuse(where, f"description {needs} and names no {key} "
                               f"part")
    for key in DESCRIPTION_PARTS:
        if key not in desc:
            continue
        whole = key in WHOLE_MODULE_PARTS
        if (":" in str(desc[key])) == whole:
            _refuse(where, f"description.{key} is {desc[key]!r} -- "
                           + (f"a {key} part is a module, named whole"
                              if whole else "a part is \"module:NAME\""))
    charge = body.get("charge")
    if charge is not None and not (
            isinstance(charge, dict) and set(charge) == {"value", "why"}
            and isinstance(charge["value"], int)
            and not isinstance(charge["value"], bool)):
        _refuse(where, "charge is {value, why} -- the charge it fixes, a "
                       "whole number, and why")
    for key, what, ok in (
            ("no_benchmark", "a sentence", bool),
            ("handover", "the tab's name", bool),
            ("validator", "a part, \"module:NAME\"", lambda v: ":" in v),
            ("export", "a module, named whole", lambda v: ":" not in v),
            ("description_checks", "a part, \"module:NAME\"",
             lambda v: ":" in v)):
        if key in body and not (isinstance(body[key], str) and body[key]
                                and ok(body[key])):
            _refuse(where, f"{key} is {what}")
    if not isinstance(body.get("relaxes", False), bool):
        _refuse(where, "relaxes is true or false")
    if not isinstance(body.get("holds_for_spectrum", False), bool):
        _refuse(where, "holds_for_spectrum is true or false")
    if body.get("root_opens", ROOT_OPENS[0]) not in ROOT_OPENS:
        _refuse(where, f"root_opens is one of {', '.join(ROOT_OPENS)}")
    asks = body.get("export_asks") or {}
    for key in ("export_asks", "export_doc"):
        if body.get(key) and not body.get("export"):
            _refuse(where, f"{key} with no export -- it is its kind's "
                           f"export's")
    doc = body.get("export_doc")
    for ask, row in asks.items():
        if ask in EXPORT_ASK_RESERVED:
            _refuse(where, f"export_asks.{ask} is a surface's own name "
                           f"({', '.join(EXPORT_ASK_RESERVED)})")
        # A FLAG IS A BUTTON OF ITS OWN on the page, asking the one form
        # it goes with; a number is the value the page shows, in a box.
        keys = ({"type", "words", "form", "button"}
                if isinstance(row, dict) and row.get("type") == "flag"
                else {"type", "words", "box"})
        if not (isinstance(row, dict) and set(row) == keys
                and row["type"] in EXPORT_ASK_TYPES
                and all(isinstance(row[k], str) and row[k] for k in keys)):
            _refuse(where, f"export_asks.{ask} is {{type, words}}, a "
                           f"number's with its box, a flag's with its form "
                           f"and its button -- type one of "
                           f"{', '.join(EXPORT_ASK_TYPES)}, words the "
                           f"sentence a person reads")
    # A KIND THAT EXPORTS NAMES THE DOCUMENT that says how to read its
    # export, a path below docs/ -- the page's *How to read these in Python*.
    if body.get("export") and not doc:
        _refuse(where, "export with no export_doc -- the document that says "
                       "how to read the export")
    if doc is not None and not (
            isinstance(doc, str) and doc.endswith(".md")
            and not doc.startswith("/") and ".." not in doc.split("/")):
        _refuse(where, "export_doc is a document below docs/, its path from "
                       "there ending .md")
    on = body.get("on") or {}
    if not on:
        _refuse(where, "no part on any engine -- the engines it runs on are "
                       "its parts")
    stray = sorted(set(on) - set(engines))
    if stray:
        _refuse(where, f"a part on {', '.join(stray)}, which the engine "
                       f"table does not hold ({', '.join(engines)})")
    names = tuple(r.name for r in roles)
    parts = {e: _part(name, e, b, names) for e, b in on.items()}
    return CalculationKind(name=name, noun=str(body["noun"]),
                           topic=body["topic"],
                           roles=tuple(roles), results=tuple(results),
                           description=Description(
                               cites=desc.get("cites"),
                               carries=tuple(carries),
                               cited_kind=desc.get("cited_kind"),
                               parts={k: desc[k] for k in DESCRIPTION_PARTS
                                      if k in desc}),
                           charge=(FixedCharge(value=charge["value"],
                                               why=str(charge["why"]))
                                   if charge is not None else None),
                           no_benchmark=body.get("no_benchmark"),
                           handover=body.get("handover"),
                           relaxes=body.get("relaxes", False),
                           holds_for_spectrum=body.get("holds_for_spectrum",
                                                       False),
                           root_opens=body.get("root_opens"),
                           validator=body.get("validator"),
                           export=body.get("export"),
                           export_asks=tuple(
                               ExportAsk(name=k, **v)
                               for k, v in asks.items()),
                           export_doc=doc,
                           regions=tuple(regions),
                           description_checks=body.get("description_checks"),
                           parts=parts)


def _raw() -> Dict[str, Any]:
    """The file as it parses: its kinds and what every run has
    (:data:`EVERY_RUN`)."""
    return tomllib.loads(TABLE_FILE.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def every_run() -> "Tuple[Entry, ...]":
    """The plugins every run has, whatever its kind (:data:`EVERY_RUN`)."""
    where, body = f"[{EVERY_RUN}]", _raw().get(EVERY_RUN) or {}
    said = unknown_keys(body, ("plugins",))
    if said:
        _refuse(where, said)
    return _plugins(where, body.get("plugins") or {})


@lru_cache(maxsize=1)
def _table() -> Dict[str, CalculationKind]:
    from .engine_table import engines
    known = engines()
    table = {name: _kind(name, body, known) for name, body in _raw().items()
             if name != EVERY_RUN}
    # A CITATION'S KIND IS A KIND OF THE TABLE.
    for name, rec in table.items():
        cited = rec.description.cited_kind
        if cited is not None and cited not in table:
            _refuse(f"[{name}.description]", f"cited_kind {cited!r} is no "
                                             f"kind of the table "
                                             f"({', '.join(table)})")
    # A LEAD IS FOUND BY ITS STAGE'S NAME (:func:`lead_of`), so its name is
    # one no other kind's role has.
    for name, rec in table.items():
        for lead in rec.leads:
            also = [k for k, other in table.items() if k != name
                    and lead in other.role_names]
            if also:
                _refuse(f"[{name}]", f"lead {lead!r} is a role of "
                                     f"{', '.join(also)} too -- a lead's "
                                     f"name is its kind's alone")
    return table


def engine_tabs(name: str) -> List[Dict[str, Any]]:
    """A KIND'S ENGINE STRIP, one entry per engine molbuilder knows
    (`engine_table.engines`), those that run the kind first: its name, its
    word for this kind (:meth:`CalculationKind.engine_label`), whether it
    runs it, and, for one that does not, why -- a disabled tab's title --
    and whether it computes in free space (its record's ``free_space``,
    the door `cell.computes_in_cell` asks too): what every
    tab that describes a kind draws its strip from (`engines/transport-tab.md`
    § 9, `web/spectra.md` § 5)."""
    from .engine_table import engine as _engine, engines
    rec = kind(name)
    return [{"name": e, "label": rec.engine_label(e), "runs": e in rec.engines,
             "why": rec.why_not_on(e), "free_space": _engine(e).free_space}
            for e in sorted(engines(), key=lambda e: e not in rec.engines)]


def kinds() -> Tuple[str, ...]:
    """Every kind, in the table's order."""
    return tuple(_table())


def kind(name: str) -> CalculationKind:
    """The kind called ``name``, or :class:`KindTableError` naming the kinds
    there are."""
    table = _table()
    if str(name) not in table:
        raise KindTableError(
            f"no calculation kind {name!r} -- the kinds are "
            f"{', '.join(table)} ({TABLE_FILE.name})")
    return table[str(name)]


def pair(calculation: str, engine: str) -> Optional[KindOnEngine]:
    """``calculation``'s part on ``engine`` -- ``None`` where the table holds
    no such kind, or the kind does not run on that engine: for a reader that
    shows what a pair fixes and leaves the refusal to the description's
    reader (`task`), which asks :meth:`CalculationKind.on`."""
    got = _table().get(str(calculation))
    return got.parts.get(str(engine)) if got is not None else None


def run_of_points(calculation: str, engine: str) -> Optional[RunOfPoints]:
    """``calculation``'s run of points on ``engine`` (`execution/
    runs-of-points.md` § 2.1) -- ``None`` for a pair whose every rung runs
    once, or no such pair."""
    got = pair(calculation, engine)
    return got.run_of_points if got is not None else None


def plugins_of(calculation: str, engine: str) -> "Tuple[Entry, ...]":
    """THE MONITOR PLUGINS OF ``calculation`` ON ``engine``
    (`execution/monitor-plugins.md` § 3), in the order they run: the pair's
    own, then those every run has."""
    return kind(calculation).on(engine).plugins + every_run()


def own_structure(calculation: str, stage: Optional[str]) -> Optional[str]:
    """What a deck of ``stage`` (its name or its token) of a ``calculation``
    is when its atoms are A STRUCTURE OF ITS OWN -- a lead rung's cell, cut
    from the region its role names (`model/atom-index.md` § 4.1, *a structure
    derived from the user's*) -- in words, *a structure of its own (the
    L-electrode cell)*; ``None`` for every other deck."""
    from .identity import stage_name
    got = _table().get(str(calculation))
    region = got.leads.get(stage_name(stage)) if got is not None else None
    return (f"a structure of its own (the {region} cell)" if region
            else None)


def atom_order(calculation: str, engine: str,
               stage: Optional[str] = None) -> Optional[str]:
    """THE ORDER a deck of ``stage`` (its name or its token) of a
    ``calculation`` on ``engine`` lists atoms in -- the pair's
    ``atom_order``, a word of `atom_permutation.SORT_KEY_NAMES` -- or
    ``None``, the user order: a pair that states none, and a deck of a
    structure of its own (:func:`own_structure`).  Prep sorts by it, the
    composer too, and the run door and the working copy read from it which
    runs' decks may be in an engine's order (`model/atom-index.md` § 4.2,
    I9)."""
    got = pair(calculation, engine)
    if got is None or got.atom_order is None:
        return None
    return None if own_structure(calculation, stage) else got.atom_order


def labels() -> Tuple[Tuple[str, str], ...]:
    """Every label a kind reads on its structure's atoms, each with what it
    is for (:attr:`CalculationKind.labels`), in the table's order -- what
    the server hands MolView beside every structure, the label palette's
    (`web/molview.md`)."""
    return tuple(lab for rec in _table().values() for lab in rec.labels)


def description_part(calculation: str, key: str) -> Any:
    """THE CODE a ``calculation``'s description names under ``key``
    (:data:`DESCRIPTION_PARTS`), imported now by the floor that asks -- a
    ``module:NAME``'s object, or a module named whole
    (:data:`WHOLE_MODULE_PARTS`), refused naming each door it does not
    provide -- or ``None``: its description names none (a kind that cites
    or extends nothing)."""
    if key not in DESCRIPTION_PARTS:
        raise KindTableError(f"no description part {key!r} -- they are "
                             f"{', '.join(DESCRIPTION_PARTS)}")
    ref = kind(calculation).description.parts.get(key)
    if ref is None:
        return None
    if key not in WHOLE_MODULE_PARTS:
        return part(ref, record=f"{calculation}'s description", key=key)
    return _whole_module(ref, record=f"{calculation}'s description", key=key)


def _whole_module(ref: str, *, record: str, key: str) -> Any:
    """A PART NAMED AS A MODULE WHOLE (:data:`WHOLE_MODULE_PARTS`),
    imported now, and refused -- naming ``record`` and ``key`` -- when it
    does not import, or provides not every door its key lists."""
    doors = WHOLE_MODULE_PARTS[key]
    try:
        module = importlib.import_module(ref)
    except ImportError as exc:
        raise KindTableError(
            f"{record}'s {key}, {ref!r}, does not import: {exc}") from exc
    # A DOOR IS CODE -- a function or a class; what an export asks is its
    # kind's declared data (`export_asks`).
    lacks = [d for d in doors if not callable(getattr(module, d, None))]
    if lacks:
        raise KindTableError(
            f"{record}'s {key}, {ref!r}, provides no {', '.join(lacks)} -- "
            f"a {key} part provides {', '.join(doors)}")
    return module


def lead_of(stage: Optional[str]) -> Optional[str]:
    """The region the lead named ``stage`` is cut from, or ``None``: the
    stage is no kind's lead."""
    for rec in _table().values():
        if stage in rec.leads:
            return rec.leads[stage]
    return None


def rung_label(task_label: str, stage: Optional[str]) -> str:
    """THE LABEL A RUNG'S FILES ARE NAMED ON (`job-contracts.md` § 2.1,
    rule 2): the calculation's own for every rung but a lead's, whose files
    -- the engine's ``.TSHS``, ``.DM``, ``.XV`` and ours alike -- are on the
    region it is cut from (``<label>_L-electrode``,
    `identity.electrode_hs_stem`), which the device deck's
    ``TS.Elec.<name> HS`` line names.  Asked by the element's label
    (`resolve._label_for`), the job's names (`jobset.naming.run_names`) and
    the run door's reading of a folder (`runs._position`), so no reader
    composes a lead's name a second way.  ``stage`` is the rung's name;
    ``None`` -- no ladder -- is the label."""
    region = lead_of(stage)
    return electrode_hs_stem(task_label, region) if region else task_label


def carrying(field: str) -> Tuple[str, ...]:
    """The kinds whose description may state ``field``
    (:attr:`Description.carries`), in the table's order -- what a refusal
    of it on another kind names."""
    return tuple(k for k, rec in _table().items()
                 if field in rec.description.carries)


def role_set(name: str) -> Tuple[str, ...]:
    """The roles that compute ``name`` (:data:`COMPUTES`) -- the named set a
    catalogue item's ``stages`` cites -- across every kind, in the table's
    order; :class:`KindTableError` naming the sets for a name none is."""
    if name not in COMPUTES:
        raise KindTableError(
            f"no set of roles {name!r} -- the sets are what a stage "
            f"computes: {', '.join(COMPUTES)}")
    return tuple(r.name for k in _table().values() for r in k.roles
                 if r.computes == name)


def part_of(calculation: str, engine: str, key: str) -> Any:
    """THE CODE PART ``calculation``'s pair on ``engine`` names under
    ``key`` (:data:`PART_REFS`), imported now -- by the floor that asks,
    the one the part lives on -- or ``None`` where the pair names none, or
    there is no such pair (the description's reader refuses that)."""
    got = pair(calculation, engine)
    ref = getattr(got, key) if got is not None else None
    if ref is None:
        return None
    return part(ref, record=f"{calculation} on {engine}", key=key)


def export_asks() -> Tuple["ExportAsk", ...]:
    """EVERY KIND'S EXPORT ASKS, each name once, in the table's order --
    what `jobset export` offers as its options.  A name two kinds ask is one
    ask: two rows of it that differ are refused, naming both kinds."""
    seen: Dict[str, Tuple[str, ExportAsk]] = {}
    for name, k in _table().items():
        for row in k.export_asks:
            if row.name in seen and seen[row.name][1] != row:
                raise KindTableError(
                    f"export_asks.{row.name} differs between "
                    f"{seen[row.name][0]} and {name} -- one ask, one row")
            seen.setdefault(row.name, (name, row))
    return tuple(row for _, row in seen.values())


def export_of(calculation: str) -> Any:
    """THE MODULE THAT EXPORTS ``calculation``'s results -- its kind's
    ``export``, imported now by the floor that asks (the one composition,
    `calculation_export.asked_export`; `model/datafiles.md` § 5a).  A
    module that does not import, provides not every door
    :data:`EXPORT_DOORS` lists, or whose door takes not by name every
    keyword the composition passes it -- ``export`` every one of
    :data:`EXPORT_KEYWORDS`, ``name_of`` the ``folder`` -- and every ask
    its kind declares, is the table's defect, refused naming the kind and
    the door (:class:`KindTableError`); a kind that exports nothing is the
    person's ask, refused naming the kinds that do (``ValueError``)."""
    ref = kind(calculation).export
    if ref is None:
        exporting = [k for k in kinds() if kind(k).export]
        raise ValueError(f"a {calculation} calculation has no export -- "
                         f"{' and '.join(exporting)} calculations do")
    module = _whole_module(ref, record=calculation, key="export")
    # EVERY KEYWORD THE COMPOSITION PASSES A DOOR, AND EVERY ASK ITS KIND
    # DECLARES, A KEYWORD THE DOOR TAKES BY NAME ONLY -- the declared rows
    # and the code held to each other as the part resolves; a positional
    # parameter (``calc``, ``fmt``) is no ask's.
    import inspect
    asks = tuple(r.name for r in kind(calculation).export_asks)
    for door, passed, which in (("export", EXPORT_KEYWORDS, ""),
                                ("name_of", ("folder",), "has a name_of "
                                                          "that ")):
        taken = inspect.signature(getattr(module, door)).parameters.values()
        if any(p.kind is p.VAR_KEYWORD for p in taken):
            continue
        named = {p.name for p in taken if p.kind is p.KEYWORD_ONLY}
        lacks = [name for name in passed + asks if name not in named]
        if lacks:
            raise KindTableError(
                f"{calculation}'s export, {ref!r}, {which}takes no "
                f"{', '.join(lacks)} -- {'an' if door == 'export' else 'a'} "
                f"{door} takes {', '.join(passed)} and what its export_asks "
                f"declare")
    return module


def export_asks_of(calculation: str, given: Mapping[str, Any], *,
                   fmt: str, spell=str, named: str = "this"
                   ) -> Dict[str, Any]:
    """THE ASKS ``given`` -- each ask's name and its value, as a request, a
    command line or a script's keywords hold it -- that ``calculation``'s
    export takes, each read by its row's type (:class:`ExportAsk`,
    `model/datafiles.md` § 5a): a number given as text -- what a request and
    a command line carry -- as a finite float; a number given as a value --
    a script's keyword -- handed on as it is, the kind's own reader reading
    it by the one reading of a number (`units.finite_number`), a truth
    value refused there by name, and its meaning the kind's to judge (a
    laser's wavelength positive, `spectra.raman.read_ask`; a share between
    0 and 1, `spectra.activity.read_share`); a flag set by ``1`` (or true), not set by
    ``0`` (or false), asked with the one form its row names (``fmt`` the
    export's); an ask with no value -- absent, empty, ``None`` -- left out.
    A name no row of :func:`export_asks` has is refused first, by the one
    refusal of an unknown name (`persist.unknown_keys`), whatever its value:
    each key as ``given`` holds it, the row's name it is close to, and the
    rows' names -- what was typed and what to type, never ``spell``'s words,
    which name a known ask alone; then every ask with a value the
    calculation's kind does not take, together, naming the kinds whose
    export takes them and what ``named`` is; then a value not its type, or
    a flag asked with another form, naming the ask (``ValueError``) -- each
    ask spelled as the person wrote it (``spell``; ``str``, the row's own
    name, by default)."""
    said = unknown_keys(list(given), [row.name for row in export_asks()])
    if said:
        raise ValueError(said)
    rows = [(row, given.get(row.name)) for row in export_asks()]
    rows = [(row, value) for row, value in rows
            if not (value is None or value == ""
                    or (row.type == "flag" and value in (False, "0")))]
    takes = {r.name for r in kind(calculation).export_asks}
    stray = [row.name for row, _ in rows if row.name not in takes]
    if stray:
        asking = [kind(k).with_article for k in kinds()
                  if any(r.name in stray for r in kind(k).export_asks)]
        raise ValueError(
            f"{', '.join(spell(n) for n in stray)} "
            f"{'is' if len(stray) == 1 else 'are'} asked by the export of "
            f"{' or '.join(asking)}; {named} is "
            f"{kind(calculation).with_article}")
    out: Dict[str, Any] = {}
    for row, value in rows:
        if row.type == "flag":
            if value not in (True, "1"):
                raise ValueError(f"{spell(row.name)} is a flag, 1 or 0 -- "
                                 f"not {given_words(value)}")
            if fmt != row.form:
                raise ValueError(f"{spell(row.name)} goes with the "
                                 f"{row.form} form, not {fmt} -- export as "
                                 f"{row.form}")
            out[row.name] = True
            continue
        # A VALUE IS THE KIND'S READER'S TO READ -- a truth value is no
        # number there, never 1 (`units.finite_number`); text is read here,
        # the one number it spells (`units.finite_number_in_text`).
        if not isinstance(value, str):
            out[row.name] = value
            continue
        number = finite_number_in_text(value)
        if number is None:
            raise ValueError(f"{spell(row.name)} is a finite number, not "
                             f"{given_words(value)}")
        out[row.name] = number
    return out


def part(ref: str, *, record: str, key: str) -> Any:
    """THE OBJECT A RECORD NAMES -- ``module:NAME`` -- imported by the floor
    that asks, the one it lives on (`execution/architecture.md` § 3.3); a
    name that does not resolve refused naming the record and the key --
    resolved by the one resolver (`runpoints.part`), its cause said."""
    from .runpoints import part as resolved
    try:
        return resolved(ref)
    except ValueError as exc:
        raise KindTableError(
            f"{record}'s {key}, {ref!r}, does not resolve: "
            f"{exc.__cause__ or exc}") from exc


__all__ = ["ExportAsk", "EXPORT_ASK_TYPES", "EXPORT_KEYWORDS",
           "EXPORT_ROUTE_KEYS", "EXPORT_ASK_RESERVED",
           "export_asks", "export_asks_of", "engine_tabs",
           "TABLE_FILE", "COMPUTES", "DESCRIPTION_FIELDS", "ROOT_OPENS",
           "ROLE_OPENS", "PART_REFS", "WALL_ONE", "WALL_EACH", "WALLS", "STEP_MOMENTS",
           "RunOfPoints", "run_of_points", "plugins_of", "every_run", "EVERY_RUN", "Description", "FixedCharge", "carrying", "KindTableError", "Role", "Result",
           "Retired", "KindOnEngine", "CalculationKind", "kinds", "kind",
           "pair", "lead_of", "rung_label", "role_set", "part_of", "part",
           "export_of", "Region", "DESCRIPTION_PARTS", "DESCRIBE_DOORS", "REUSE_DOORS", "EXPORT_DOORS", "WHOLE_MODULE_PARTS", "own_structure", "atom_order", "labels", "description_part"]
