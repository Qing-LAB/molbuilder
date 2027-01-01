"""ParseResult hierarchy — frozen dataclasses returned by every parser.

Per ``docs/model/parse.md`` § 2.  Every concrete
result subclass sets a fixed ``result_kind`` discriminator that
consumers use to type-narrow.  Adding a new subclass requires a
new discriminator value + a doc update.

Forbidden by the doc:
* ``ParseResult`` subclasses are frozen; mutate via
  ``dataclasses.replace(result, ...)`` to make new copies.
* Adding a curated key list (engine_body_summary etc.) requires
  a doc + test update — silent additions break Results consumers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Frame and Structure live elsewhere; the result types reference them.
# TWO WAYS, because this module travels beside the job in ``mb_vibration.pyz``
# (as ``parse_types``, :data:`TRAVELS_AS`): a SIESTA vibration's record step
# makes its `relax` call's reading by the parser's own conversion
# (`siesta_frames.trajectory_of`).
try:                                        # inside molbuilder
    from ..frame import Frame
    from ..structure import Structure
except ImportError:                         # beside a job, in a bundle
    from frame import Frame  # type: ignore[no-redef]
    from structure import Structure  # type: ignore[no-redef]


# --------------------------------------------------------------------- #
#  Common envelope                                                      #
# --------------------------------------------------------------------- #


@dataclass(frozen=True)
class ParseWarning:
    """Level-3 fail-soft warning emitted by any parser."""
    source:   str
    line_no:  Optional[int]
    snippet:  Optional[str]
    error:    str
    category: str


#: Every result carries this.  One number, not one per sub-package.
SCHEMA_VERSION = 1


def _source_str(source) -> str:
    """An absolute path where one can be had, the raw string otherwise.

    A parser that already read the file must not then fail on describing
    WHERE it came from -- the answer is in hand and the envelope is
    decoration.

    **Catches ``RuntimeError`` as well as ``OSError``**: measured on
    python 3.12, a symlink loop makes ``resolve()`` raise ``RuntimeError``
    ("Symlink loop"), which is not an ``OSError``.
    """
    from pathlib import Path as _P
    try:
        return str(_P(source).resolve())
    except (OSError, RuntimeError):
        return str(source)


@dataclass(frozen=True)
class ParseResult:
    """Base envelope for every parse output.

    Concrete subclasses set ``result_kind`` to a fixed string for
    consumer type-narrowing (``match result.result_kind:``).
    """
    schema_version: int
    parsed_at:      str               # ISO-8601 UTC string
    parser_name:    str               # name of the parser class that produced this
    source:         str               # path str, or "<text>" with no file
    result_kind:    str = "abstract"  # discriminator; subclasses override

    @staticmethod
    def envelope(parser_name: str, source=None) -> Dict[str, Any]:
        """The four fields every result carries, spread by each builder.

        ``source`` is resolved to an absolute path; ``None`` means no
        file, and says ``"<text>"``.
        """
        import time
        try:                                # inside molbuilder
            from ..persist import utc_iso
        except ImportError:                 # beside a job, in a bundle
            from persist import utc_iso  # type: ignore[no-redef]
        return {
            "schema_version": SCHEMA_VERSION,
            "parsed_at": utc_iso(time.time()),
            "parser_name": parser_name,
            "source": "<text>" if source is None else _source_str(source),
        }


# --------------------------------------------------------------------- #
#  Concrete result types                                                #
# --------------------------------------------------------------------- #


@dataclass(frozen=True)
class TrajectoryResult(ParseResult):
    """Per-step physics from a run's file -- THE ONE RUN READING
    every trajectory parser builds (`model/parse.md` § 2), and a SIESTA
    vibration's record step beside its job too.  ``source_format`` is the
    parser's name, or the engine a progress log's ``# engine:`` header
    names; ``lattice`` the (3, 3) cell in Å the run states, or ``None``."""
    frames:        List[Frame] = field(default_factory=list)
    lattice:       Optional[np.ndarray] = None
    source_format: str = "unknown"
    #: WHAT THE FILE SAYS OF ITS RUN'S END -- `model/parse.md` § 2b,
    #: P-S1: the engine's own markers in it, one piece of the evidence the
    #: run's state is read from, never the run's state:
    #: "running"|"ended"|"stopped"|"out_of_memory"|"unknown".
    run_state:     str = "unknown"
    #: P-S2: whether the SCF met its criterion.  A REPORTED FACT, never an
    #: input to `run_state` -- not converging is normal and often
    #: deliberate (a capped benchmark, a relaxation step mid-flight).
    scf_converged: Optional[bool] = None
    error_message: Optional[str] = None
    #: WHAT STOPPED IT, as the ending reader names it (`model/parse.md`
    #: § 2b): the first fatal line's marker, or the SCF's required
    #: non-convergence; None when nothing did or the format cannot say.
    cause:         Optional[str] = None
    runtime_info:  Dict[str, Any] = field(default_factory=dict)
    parse_warnings: List[ParseWarning] = field(default_factory=list)
    result_kind:   str = "trajectory"
    #: WHOSE ORDER ITS ATOMS ARE IN (`model/atom-index.md` § 5): what the
    #: post-processing layer, which knows the run, states on the answer;
    #: ``None`` from the registry itself, which knows none.
    atom_index_map: Any = None


@dataclass(frozen=True)
class StructureResult(ParseResult):
    """Geometry from .XV / .pdb / PySCF final geometry / a structure pair.

    Carries ``cell`` beside the structure, the box the file states where it
    states one: an `.XV`'s lattice block, a pair's sidecar.  A pair's
    structure holds every frame it was saved with.
    """
    structure:      Optional[Structure] = None
    cell:           Optional[np.ndarray] = None
    source_format:  str = "unknown"
    parse_warnings: List[ParseWarning] = field(default_factory=list)
    result_kind:    str = "structure"
    #: WHOSE ORDER ITS ATOMS ARE IN, as :attr:`TrajectoryResult.atom_index_map`.
    atom_index_map: Any = None


@dataclass(frozen=True)
class SidecarResult(ParseResult):
    """Generic payload + schema tag for molbuilder JSON sidecars
    (molstruct, spectra, transport, etc.).

    ``payload`` is the validated JSON body.  ``schema`` carries
    the discriminator (e.g. ``"molstruct/v17"``) so consumers can
    type-narrow further.
    """
    payload: Dict[str, Any] = field(default_factory=dict)
    schema:  str = "unknown/v0"
    result_kind: str = "sidecar"


@dataclass(frozen=True)
class InstrumentResult(ParseResult):
    """What the WRAPPER measured about a run — `parse.md` § 5c.

    ``metrics`` is a flat dict of measured numbers, one entry per figure
    the file states.  Not a :class:`SidecarResult`: that carries a JSON
    payload plus a schema discriminator, and these are plain-text logs
    and a CSV the wrapper writes beside the deck.
    """
    metrics: Dict[str, Any] = field(default_factory=dict)
    parse_warnings: List["ParseWarning"] = field(default_factory=list)
    result_kind: str = "instrument"


@dataclass(frozen=True)
class EngineParamsResult(ParseResult):
    """What the ENGINE says it used -- `parse.md` § 5d.3.

    The run record's third column: never the deck molbuilder wrote, always
    the engine's own account.  ``params`` holds one entry per key the engine
    read, under the key normalised the way fdf matches labels (case, ``.``,
    ``_`` and ``-`` ignored): ``key`` as spelled, ``value`` as stated,
    ``number`` and ``unit`` when it is a quantity, ``default`` when nobody set
    it, and ``original`` when the engine converted the spelling it was given.
    ``blocks`` holds each ``%block`` verbatim.
    """
    params: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    blocks: Dict[str, List[str]] = field(default_factory=dict)
    parse_warnings: List["ParseWarning"] = field(default_factory=list)
    result_kind: str = "engine-params"


@dataclass(frozen=True)
class TransmissionResult(ParseResult):
    """A TBtrans data file's reading -- `parse.md` § 5e: its ``channel``
    (``unpolarized``, ``up`` or ``down``), its energies at full precision
    (``energy_ev``, eV), and the device's DOS averaged over the k-points
    with TBtrans's weights, per device orbital -- ``dos[energy][column]``,
    1/eV, ``None`` where TBtrans wrote no device DOS -- each column's
    orbital (``orbital``, the geometry's 0-based index) and atom (``atom``),
    the geometry's first orbital of each atom (``firsto``), the version of
    the file it read (``version``: its size, its modification time in ns),
    whether it was answered from the file's kept reading (``kept``), and
    its atoms' index map (``atom_index_map``, listed by engine index --
    `model/atom-index.md` § 5)."""
    channel: str = ""
    energy_ev: Tuple[float, ...] = ()
    dos: Any = None
    orbital: Tuple[int, ...] = ()
    atom: Tuple[int, ...] = ()
    firsto: Tuple[int, ...] = ()
    version: Tuple[int, int] = (0, 0)
    kept: bool = False
    atom_index_map: Any = None
    result_kind: str = "transmission"


@dataclass(frozen=True)
class DielectricResult(ParseResult):
    """An optical calculation's absorption spectrum -- `parse.md` § 5f:
    SIESTA's ``.EPSIMG``, the imaginary part of the dielectric function for
    the field its deck asked (`Optical.Vector`), as the file states it.
    ``energy_ev`` the photon energy of each row, eV, ascending; ``eps2``
    ``(spin, energy)``, dimensionless; ``spin`` the channels the columns are
    (``("unpolarized",)``, or ``("up", "down")``); ``energy_range_ev`` the
    header's range; ``f_sum`` and ``drude_wp2_ha2`` the header's f-sum rule
    and Drude plasma frequency squared (Ha²), per channel."""
    energy_ev: Any = None
    eps2: Any = None
    spin: Tuple[str, ...] = ()
    energy_range_ev: Tuple[float, float] = (0.0, 0.0)
    f_sum: Tuple[float, ...] = ()
    drude_wp2_ha2: Tuple[float, ...] = ()
    result_kind: str = "dielectric"


@dataclass(frozen=True)
class EigenvaluesResult(ParseResult):
    """An SCF's Kohn-Sham eigenvalues -- `parse.md` § 5g: SIESTA's ``.EIG``,
    as the file states them.  ``fermi_ev`` the Fermi level it states, eV;
    ``eigenvalues_ev`` ``(spin, k-point, band)``, eV; ``spin`` the channels
    the blocks are (``("unpolarized",)``, or ``("up", "down")``);
    ``homo_lumo_gap_ev`` each channel's Kohn-Sham HOMO-LUMO gap about the
    file's Fermi level, ``None`` for a channel with no state on one side
    (`siesta_eig_reader.Eig.homo_lumo_gap_ev`)."""
    fermi_ev: float = 0.0
    eigenvalues_ev: Any = None
    spin: Tuple[str, ...] = ()
    homo_lumo_gap_ev: Tuple[Optional[float], ...] = ()
    result_kind: str = "eigenvalues"


def answers_a_trajectory(parser_cls) -> bool:
    """Whether this parser's own declared ``output`` is a trajectory.

    Every route that reads ``.frames`` after detection has to ask this:
    ``/api/watch/*`` and the three trajectory CLI verbs.

    A parser declares its answer, so this asks rather than guesses.
    """
    out = getattr(parser_cls, "output", None)
    return out is not None and issubclass(out, TrajectoryResult)


def trajectory_refusal(parser_cls, subject: str) -> Optional[str]:
    """``None`` when this parser answers a trajectory (:func:`answers_a_trajectory`);
    else the sentence saying what it answers instead -- the one fact every
    trajectory surface states (the watch route, the command line's watch
    verbs), each adding its own way on.  ``subject`` names the file."""
    if answers_a_trajectory(parser_cls):
        return None
    kind = getattr(getattr(parser_cls, "output", None), "__name__",
                   "an unknown result")
    return (f"{subject} is read by the {parser_cls.name!r} parser, which "
            f"answers a {kind} -- not a trajectory.")


#: ITS NAME BESIDE A JOB (`runwrap.bundle_members`): ``types`` is the
#: standard library's.
TRAVELS_AS = "parse_types"

#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.frame",
                "molbuilder.persist",
                "molbuilder.structure")
