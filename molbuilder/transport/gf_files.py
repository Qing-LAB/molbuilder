"""THE LEADS' SURFACE GREEN'S FUNCTION FILES, AS THE STATUS VERB SAYS THEM
-- `engines/transport.md` § 2a.11, *What a run's points share*: what a
device run's scratch folder (``tsgf/``) holds, and, before the launch, the
size each lead's file will have, read from the files on disk alone: the
leads' run outputs (their orbital count) and the device's prepared deck.
One door, asked by `jobset.runstatus` for the device stage's row.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..units import size_words, volts_words

#: What the engine stores per matrix element: a complex double.
_BYTES = 16


def status_line(calc, stage: str, stage_dir, run_dir: Optional[Path],
                scratch_dir: str, *, going: bool = False) -> Optional[str]:
    """The one line of ``stage`` of ``calc`` -- the calculation the status
    verb opened -- the rung whose run keeps the scratch folder, the device
    (`engines/transport.md` § 2a.11, *Checked by the status verb*): for a
    launched run what its scratch folder holds; for a prepared stage the
    estimate, once the leads have run.  ``scratch_dir`` is the job's
    declared folder (`Job.scratch_dir`, the vocabulary's name as the stage
    was prepared); ``None`` with none."""
    if not scratch_dir:
        return None
    if run_dir is not None:
        return _holds(Path(run_dir) / scratch_dir, scratch_dir, stage,
                      Path(stage_dir), calc, going=going)
    return _estimate_line(calc, stage, Path(stage_dir), scratch_dir)


def _holds(folder: Path, scratch_dir: str, stage: str, stage_dir: Path,
           calc, *, going: bool) -> str:
    label = calc.task.label
    if not folder.is_dir():
        return f"{scratch_dir}/: not there"
    from ..warmfiles import is_scratch
    files = sorted(p for p in folder.iterdir()
                   if p.is_file() and is_scratch(p.name))
    if not files:
        decks = _decks_per_voltage(calc, stage, stage_dir)
        try:
            said = (_kept_in_memory(_reads(decks[0][1]), scratch_dir)
                    if decks else None)
        except _Unread as why:
            return f"{scratch_dir}/: empty -- {why}"
        return said or f"{scratch_dir}/: empty"
    size = sum(p.stat().st_size for p in files)
    volts = sorted({_voltage_of(p.name, label) for p in files})
    if len(files) == 2 and len(volts) == 1:
        return (f"{scratch_dir}/: the electrodes' Green's functions at "
                f"{_volts_words(volts[0])}, 2 files, {size_words(size)}")
    if len(files) == 1:
        # ONE FILE OF THE PAIR: the round's first point writing the second
        # while its run is going; a walk that stopped between the two
        # writes once it has ended.
        return (f"{scratch_dir}/: one file, {files[0].name}, {size_words(size)} "
                + ("-- the round's pair being written" if going else
                   "-- a walk that did not reach its end; yours to remove"))
    return (f"{scratch_dir}/: {len(files)} files, {size_words(size)} -- "
            f"{', '.join(p.name for p in files)}; the walk leaves one "
            f"pair at most, so these are an edit's")


def _kept_in_memory(first, scratch_dir: str) -> Optional[str]:
    """The line for a device whose decks keep the self-energies in memory
    -- the first voltage's deck (``first``, read) says for all, the decks
    agreeing -- ``None`` where they are written out of core."""
    if first.out_of_core:
        return None
    return f"{scratch_dir}/: none -- the self-energies are kept in memory"


def _volts_words(token: str) -> str:
    """A bias token as a voltage a person reads -- ``v0.2`` is *0.2 V*
    (`task.token_volts`, `units.volts_words`) -- or the token as it is, where
    it is not one."""
    from ..task import token_volts
    v = token_volts(token)
    return token if v is None else volts_words(v)


def _voltage_of(name: str, label: str) -> str:
    """The bias token of a lead's Green's functions on ``label`` -- the
    catalogue's ``bias`` field of ``<label>.<bias>.TSGF<lead>``
    (`runfiles.SIESTA_TSGF`), read back by `runfiles.parse` -- or the whole
    name for a file that is not one, so the line shows it."""
    from ..runfiles import SIESTA_TSGF, parse
    got = parse(name, label)
    if got is None or got.role != SIESTA_TSGF:
        return name
    return dict(got.fields)["bias"]


# ---- the estimate ------------------------------------------------------------

class _Deck:
    """What the estimate reads off a device deck, through the deck's own
    readers: the electronic temperature, the k-grid and its offset and the
    spin by `parse.fdf.parse_fdf_params`; TranSIESTA's keywords in their
    units (`units`).  A keyword the deck leaves out is the engine's own
    default as the catalogue states it (`siesta.engine_input.
    engine_defaults`); one with no default stated there is
    :class:`_Unread`, named."""
    def __init__(self, text: str):
        from ..parse.fdf import (SPIN_COMPONENTS, fdf_key, fdf_true,
                                 parse_fdf_params, read_fdf)
        from ..siesta.engine_input import (NEQ_LINE, NEQ_LINE_DELTA,
                                           engine_defaults)
        from ..siesta.layout import keyword
        from ..units import energy_ev
        scalars, blocks = read_fdf(text)
        defaults = engine_defaults()
        where = "the device deck"

        def said(key):
            toks = scalars.get(fdf_key(key)) or defaults.get(fdf_key(key))
            if not toks:
                raise _Unread(f"{where} states no {key}")
            return toks

        def ev(toks, key):
            return energy_ev(float(toks[0]), toks[1] if len(toks) > 1
                             else None, what=key, source=where)
        p = parse_fdf_params(text, source=where)
        # EACH KEYWORD AS THE DECK WRITER WROTE IT: what its catalogue item
        # writes (`siesta.layout.keyword`).
        out_of_core, voltage, pole, cutoff = (
            keyword(n) for n in (
                "ts_elecs_out_of_core", "bias_voltage_v", "negf_eq_pole_ev",
                "negf_neq_fermi_cutoff_kt"))
        self.out_of_core = fdf_true(said(out_of_core))
        self.volts = abs(ev(said(voltage), voltage))
        self.pole_ev = ev(said(pole), pole)
        # ITS TEMPERATURE, the deck's or SIESTA's own default -- the one
        # rule the record's current reads it by (`record.temperature_k_of`).
        from .record import temperature_k_of
        self.temperature_k = temperature_k_of(p)
        self.cutoff_kt = float(said(cutoff)[0])
        # HOW MANY SPIN COMPONENTS its Hamiltonian holds -- the factor of
        # the engine's own file estimate (`m_ts_electrode.F90`).
        if p.spin_treatment not in SPIN_COMPONENTS:
            raise _Unread(f"{where}'s Spin is no word SIESTA reads")
        self.spins = SPIN_COMPONENTS[p.spin_treatment]
        # THE BIAS WINDOW'S SPACING: the deck's line, or the one the engine
        # builds where it writes none (`engine_input.NEQ_LINE_DELTA`).
        row = next((r for r in blocks.get(NEQ_LINE) or []
                    if r and r[0].lower() == "delta"), None)
        self.delta_ev = ev(row[1:] if row else list(NEQ_LINE_DELTA),
                           "TS.Contour.nEq.line delta")
        self.grid = (list(zip(p.kgrid, p.kgrid_displacement or (0.0,) * 3))
                     if p.kgrid else [])


def _reads(deck_path: Path) -> _Deck:
    """The deck at ``deck_path``, read (:class:`_Deck`); one that does not
    read is :class:`_Unread`, in its reader's words."""
    from ..parse.fdf import read_deck
    try:
        return _Deck(read_deck(deck_path))
    except (OSError, ValueError) as exc:
        raise _Unread(f"{deck_path.name} does not read: {exc}") from None


def k_points_time_reversed(grid: List[Tuple[int, float]]) -> int:
    """How many k-points TranSIESTA computes of a Monkhorst-Pack grid with
    time reversal, the only symmetry its grid uses (`engines/transport.md`
    § 0.3, *What it costs*; `find_kgrid.F`, reached through `kpoint_t.F90`,
    `ts_kpoint_scf.F90`, handed the cell itself).
    One half of the grid is kept -- a half-space through Gamma, both its
    boundary planes -- and a point is then dropped only where its exact
    negative is already kept (`trim_kpoint_list`): points that are each
    other's negatives only across the zone's edge both stay.  5×5×1 → 13,
    4×4×1 → 11 (8 with the half-step shift); SIESTA's own reference output,
    20×20×1 → 211.  ``grid`` is each axis's count and its shift in grid
    spacings; the transport axis holds 1."""
    import itertools
    tiny = 1e-6
    counts = [max(int(n), 1) for n, _ in grid]
    shifts = [float(shift) for _, shift in grid]
    total = counts[0] * counts[1] * counts[2]
    low = [-((n - 1) // 2) for n in counts]
    high = [n // 2 for n in counts]

    def half_holds(axis: int) -> int:
        n, shift = counts[axis], shifts[axis]
        if abs(shift) < tiny:
            half = n // 2 + 1
        elif abs(shift - 0.5) < tiny:
            half = (n - 1) // 2 + 1
        else:
            half = n
        return half * total // n

    # THE AXIS HALVED: the one whose half holds the fewest points, the last
    # of equals (`find_kgrid.F`, *Select reflection plane*).
    halved = 2
    for axis in (1, 0):
        if half_holds(axis) < half_holds(halved):
            halved = axis
    low[halved] = 0
    if abs(shifts[halved] - 0.5) < tiny:
        high[halved] = (counts[halved] - 1) // 2
    kept = set()
    for index in itertools.product(*(range(lo, hi + 1)
                                     for lo, hi in zip(low, high))):
        point = []
        for i, n, shift in zip(index, counts, shifts):
            # SIESTA's own placement: (i + shift) / n, folded back where it
            # passes half the zone.
            place = i + shift
            if place > 0.5 * n + tiny:
                place -= n
            point.append(round(place / n, 9))
        if tuple(-k for k in point) not in kept:
            kept.add(tuple(point))
    return len(kept)


def energy_points(deck: _Deck) -> int:
    """The contour's energy points: the equilibrium poles, and under bias
    the second reservoir's poles and the bias window's line
    (`engines/transport.md` § 2a.11, *What it costs*)."""
    from ..siesta.engine_input import IS_VOLT_EV
    from .transiesta import pole_count
    poles = pole_count(deck.pole_ev, deck.temperature_k)
    if deck.volts <= IS_VOLT_EV:
        return poles
    return 2 * poles + line_points(
        bias_window_ev(deck.volts, deck.cutoff_kt, deck.temperature_k),
        deck.delta_ev)


def bias_window_ev(volts: float, cutoff_kt: float,
                   temperature_k: float) -> float:
    """The bias window's line's width as TranSIESTA builds it: |V| and the
    Fermi cutoff's ``cutoff_kt`` kT on each side (`m_ts_contour_neq.f90`;
    the device deck's line, `transport.deck._emit_neq_contour`)."""
    from ..constants import BOLTZMANN_EV_K
    return (abs(float(volts))
            + 2 * float(cutoff_kt) * BOLTZMANN_EV_K * float(temperature_k))


def line_points(window_ev: float, delta_ev: float) -> int:
    """The bias window's line points, as TranSIESTA counts them: the
    window over the spacing, rounded half away from zero (`nint`,
    `m_ts_io_ctype.f90`)."""
    return int(math.floor(window_ev / delta_ev + 0.5))


def file_bytes(n_orbitals: int, deck: _Deck) -> float:
    """The engine's own estimate (`m_ts_electrode.F90` `print_Elec_Green`):
    16 bytes × orbitals² × spins × k-points × (energy points + 2)."""
    return (_BYTES * n_orbitals ** 2 * deck.spins
            * k_points_time_reversed(deck.grid) * (energy_points(deck) + 2))


def estimate_from(deck_path: Path, n_orbitals: int) -> float:
    """The bytes one lead's file will have for the device deck prep wrote at
    ``deck_path`` and the lead's orbital count -- the number the status
    line says for it (:func:`status_line`).  A deck that does not read is
    :class:`_Unread`, in its reader's words."""
    return file_bytes(n_orbitals, _reads(deck_path))


def _lead_orbitals(calc) -> Dict[str, Optional[int]]:
    """Each lead's orbital count from its newest run's output (the reading
    pass's ``n_orbitals``), ``None`` where the lead has not run -- keyed by
    the lead's block name (`TS.Elecs`).  The leads are the kind table's
    (`kind_table.CalculationKind.leads`, each role to the region it is cut
    from), each region's block name TranSIESTA's (`transiesta.lead_name`)."""
    from ..jobset.materialize import latest_attempt
    from ..kind_table import kind
    from ..parse import detect
    from ..runs import run_of
    from .transiesta import lead_name
    out: Dict[str, Optional[int]] = {}
    for stage, region in kind(calc.task.calculation).leads.items():
        lead = lead_name(region)
        attempt = latest_attempt(calc.home(stage).dir)
        run = run_of(attempt) if attempt is not None else None
        output = run.stdout if run is not None else None
        if output is None:
            out[lead] = None            # the lead has not run
            continue
        try:
            n = (detect(str(output)).parse(str(output)).runtime_info
                 or {}).get("n_orbitals")
        except Exception as exc:        # noqa: BLE001 -- an output that
            raise _Unread(f"{lead}: {output.name} does not read: {exc}")
        if not n:
            raise _Unread(f"{lead}: {output.name} states no orbital count")
        out[lead] = int(n)
    return out


class _Unread(Exception):
    """A lead's run output that could not be read for its orbital count."""


def _decks_per_voltage(calc, stage: str,
                       stage_dir: Path) -> List[Tuple[float, Path]]:
    """One prepared deck of ``stage`` per voltage -- any frame's, the decks
    being the same across frames."""
    from ..jobset.points import rung_points_of
    from ..transport.stages import point_folders
    from ..runfiles import deck_role
    deck = calc.home(stage).names.name(deck_role(calc.task.engine))
    seen: Dict[float, Path] = {}
    pts = point_folders(stage_dir, rung_points_of(calc, stage))
    for d, pt in pts:
        v = pt.bias_v
        p = Path(d) / deck
        if v not in seen and p.is_file():
            seen[v] = p
    if not pts:
        p = stage_dir / deck
        if p.is_file():
            seen[0.0] = p
    return sorted(seen.items())


def _estimate_line(calc, stage: str, stage_dir: Path,
                   scratch_dir: str) -> str:
    decks = _decks_per_voltage(calc, stage, stage_dir)
    if not decks:
        return f"{scratch_dir}/: one pair at a time"
    try:
        read = [(v, path, _reads(path)) for v, path in decks]
        first = read[0][2]
        said = _kept_in_memory(first, scratch_dir)
        if said:
            return said
        orbitals = _lead_orbitals(calc)
    except _Unread as why:
        return (f"{scratch_dir}/: one pair at a time; the size cannot be "
                f"said -- {why}")
    if any(n is None for n in orbitals.values()):
        return (f"{scratch_dir}/: one pair at a time; the size is known once "
                f"the leads have run")
    same = len(set(orbitals.values())) == 1
    one = next(iter(orbitals.values()))
    sizes, energies = [], []
    for v, path, deck in read:
        energies.append(energy_points(deck))
        if same:
            sizes.append(f"{size_words(estimate_from(path, one))} a lead at "
                         f"{volts_words(v)}")
        else:
            sizes.append(", ".join(
                f"{lead} {size_words(estimate_from(path, n))}"
                for lead, n in orbitals.items()) + f" a lead at {volts_words(v)}")
    k = k_points_time_reversed(first.grid)
    orbs = (f"{one} orbitals" if same
            else ", ".join(f"{lead} {n}" for lead, n in orbitals.items())
            + " orbitals")
    return (f"{scratch_dir}/: one pair at a time, about "
            + " and ".join(sizes)
            + f" ({orbs} × {k} k-point{'s' if k != 1 else ''} × "
            + " and ".join(str(e) for e in energies)
            + " energies, with the lead's H and S)")


__all__ = ["status_line", "estimate_from", "k_points_time_reversed",
           "bias_window_ev", "line_points"]
