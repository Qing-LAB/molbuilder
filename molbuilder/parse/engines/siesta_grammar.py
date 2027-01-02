"""The SIESTA family's output lines -- ONE table, every reader.

`model/parse.md` § 5d.5.  The parser reads these patterns and each line's one
reader; so do the cheap ending scan (`_run_ending`), the benchmark reader and
the monitor, which imports this module from beside the job
(`runwrap.members`, `execution/run-reports.md` § 2.3); the
wrapper's SCF-timing tee, being shell, gets its pattern rendered from here.

And what those lines are read as: the force-constant run's step order
(:data:`FC_STEP_PATTERN`) and the charge partitions a step prints, each with
the deck line that asks for it (:data:`CHARGE_PARTITIONS`).

Every pattern is read off SIESTA 5.4.2's own writer, named beside it.  The
one older spelling kept, the 5.0 betas' ``Siesta Version``, is off that
build's own output (a BDT run's, read 2026-09-26).
The standard library and three modules of ours -- the trajectory log's keys,
the file catalogue and fdf's words for a logical -- imported as package
modules here and as flat companions beside a job (:data:`TRAVELS_WITH`): it
travels beside every job.
"""
from __future__ import annotations

import os
import re
from typing import (Any, Dict, Iterable, List, NamedTuple, Optional,
                    Tuple)

# ---- The force-constant run's steps -------------------------------------------
#: THE ORDER SIESTA DISPLACES EACH ATOM IN under ``MD.TypeOfRun FC``
#: (``Src/fc``; `engines/vibration.md` § 5.4): along x, y, z, each side -1
#: before +1 -- the force-constant run's steps after its reference step, and
#: the ``.FC`` file's rows for each displaced atom (`siesta_fc`).
FC_STEP_PATTERN = (("x", -1), ("x", 1), ("y", -1), ("y", 1),
                   ("z", -1), ("z", 1))


def fc_step_count(n_displaced: int) -> int:
    """How many steps the force-constant run takes over ``n_displaced``
    atoms: the reference step, then :data:`FC_STEP_PATTERN` for each."""
    return 1 + len(FC_STEP_PATTERN) * int(n_displaced)


class ChargePartition(NamedTuple):
    """One partition SIESTA can share a step's electrons by: ``name``, the
    word every record of the charges carries; ``keyword`` and ``value``,
    the deck's line that asks for it; ``method``, how SIESTA's output and
    the Methods paragraph name it; ``citation``, its reference's key."""
    name: str
    keyword: str
    value: str
    method: str
    citation: str


#: THE INFRARED'S CHARGES (`engines/vibration.md` § 5.3, § 5.10 ②): each
#: partition the force-constant phase asks SIESTA for at every step when
#: Compute IR is on -- written by the deck (`vibration_deck.fc_block`), read
#: back by the result's writer and the output reader, checked in the result, named in
#: the Methods paragraph; which a view is taken by when the person names
#: none is the view's (`spectra.infrared.DEFAULT_PARTITION`).
CHARGE_PARTITIONS = (
    ChargePartition("hirshfeld", "Charge.Hirshfeld", "geometry",
                    "Hirshfeld", "Hirshfeld1977"),
    ChargePartition("voronoi", "Charge.Voronoi", "geometry",
                    "Voronoi", "FonsecaGuerra2004"),
)


def charge_partition(word: str) -> ChargePartition:
    """The row :data:`CHARGE_PARTITIONS` holds for ``word`` -- the word its
    records carry or the one SIESTA prints, in any case; ``KeyError`` for a
    word no row holds."""
    for row in CHARGE_PARTITIONS:
        if word.lower() in (row.name, row.method.lower()):
            return row
    raise KeyError(word)

# ---- The SCF row, both phases ------------------------------------------------
#: SIESTA's periodic SCF and TranSIESTA's NEGF loop print one row per
#: iteration with one format (``Src/write_subs.F``: ``(a8,i4,3f16.6,3f10.6)``,
#: ``4f10.6`` under ``Spin.Fix``): the tag -- ``scf:`` or ``ts-scf:`` -- the
#: iteration, then Eharris, E_KS, FreeEng, dDmax, Ef (two under ``Spin.Fix``)
#: and dHmax, in ``write_subs.F``'s order.  Every pattern for the row is built
#: from these two strings, so the tee, the monitor, the parser and the timing
#: instrument cannot disagree about what a row is.
_NEGF_MARK = "ts-"
_ROW_TAG = "scf:"


def _either_case(word: str) -> str:
    """``scf:`` as ``[Ss][Cc][Ff]:`` -- case-blind in an ERE, which POSIX
    awk has no flag for, and the same set to Python.  The standing rule is
    that detection is immune to capitalisation (user, 2026-05-28)."""
    return "".join(f"[{c.upper()}{c.lower()}]" if c.isalpha() else c
                   for c in word)


#: The row's start as a POSIX ERE that is also a Python regex -- the wrapper's
#: awk takes them verbatim.
SCF_PREFIX_ERE = (rf"^[ \t]*({_either_case(_NEGF_MARK)})?"
                  rf"{_either_case(_ROW_TAG)}[ \t]*")
SCF_ROW_ERE = SCF_PREFIX_ERE + "[0-9]"
#: HOW THE FAMILY'S OUTPUT PRINTS ITS SCF ROWS -- ``(a row's ERE, its
#: prefix's ERE)``, what its ``.out`` row names for ``scf_rows``
#: (`runfiles.WRITTEN`): its engine prints no time per row, so the run
#: script stamps them as they print (`running-a-job.md` § 4.1).
SCF_ROWS = (SCF_ROW_ERE, SCF_PREFIX_ERE)
#: The row itself: group 1 the NEGF mark, 2 the iteration, 3 the columns.
#: :func:`scf_row` is how a reader asks it.
SCF_ROW = re.compile(SCF_PREFIX_ERE + r"([0-9]+)[ \t]+(.+)$")

#: The phases, as each cycle carries them.  The periodic SCF is SIESTA's own;
#: the NEGF loop is TranSIESTA's, which a device runs after the periodic
#: initialization (``transiesta: Initialization run using siesta``).
#: THE RESIDUALS EACH SCF ROW CARRIES, in the order every surface says and
#: draws them (`web/trajectory.md` § 3.0): ``name`` as the run says it,
#: ``key`` the row's, ``unit`` its own, ``criterion`` the key of the test that
#: bounds it in ``scf_criteria`` -- ``None`` for one the engine reports and
#: does not converge on.  ONE DECLARATION AN ENGINE: the readers' live lines
#: read it, and every run serves it with its facts (``scf_residuals``), so a
#: page draws what the run says, never a list of its own.
#: SIESTA 5 requires dDmax and dHmax together (`read_options.F90`); a
#: TranSIESTA NEGF loop adds the cell's charge error where it converges it.
SCF_RESIDUALS = (
    {"name": "dDmax", "key": "dDmax", "unit": "",   "criterion": "dDmax"},
    {"name": "dHmax", "key": "dHmax", "unit": "eV", "criterion": "dHmax"},
    {"name": "dQ",    "key": "dq",    "unit": "e",  "criterion": "dq"},
)

#: THE SCF ROW, column by column -- every key SIESTA's reader gives a row
#: (:data:`SCF_COLUMN_KEYS`' columns, the change it derives, a TranSIESTA
#: row's charge, potential and phase), each with the name every data file
#: gives it, its kind, units and words: ``(key, name, kind, units, long
#: name, definition, dtype, fill)``.  ONE DECLARATION of the columns a data
#: file holds: the engine table names it (``scf_columns``), and every file
#: holding a run's SCF rows writes them with it (`ncdata.scf_history_vars`;
#: `model/datafiles.md` § 9.0.6).
SCF_COLUMNS = (
    ("cycle", "scf_iscf", "raw", "1", "the cycle's number",
     "SIESTA's own cycle number (iscf), from 1 in each phase -- a row "
     "SIESTA printed and its reader could not read leaves its number out",
     "i4", -1),
    ("energy", "scf_energy_ev", "raw", "eV", "the cycle's energy",
     "E_KS, the Kohn-Sham energy", "f8", None),
    ("delta_E", "scf_delta_e_ev", "derived", "eV", "the energy's change",
     "E_KS minus the row before's, in the same phase; 0 at a phase's first "
     "row its reader read (the SIESTA reader's convention)", "f8", None),
    ("dDmax", "scf_ddmax", "raw", "1", "the density matrix's largest change",
     "dDmax, as SIESTA printed it", "f8", None),
    ("dHmax", "scf_dhmax_ev", "raw", "eV", "the Hamiltonian's largest change",
     "dHmax, as SIESTA printed it", "f8", None),
    ("ef", "scf_fermi_level_ev", "raw", "eV", "the cycle's Fermi level",
     "Ef, as SIESTA printed it: the one level every spin channel shares; "
     "NaN under a fixed spin (Spin.Fix), which prints each channel's own",
     "f8", None),
    ("ef_up", "scf_fermi_level_up_ev", "raw", "eV",
     "the up channel's Fermi level",
     "Ef_up, as SIESTA printed it under a fixed spin (Spin.Fix); NaN "
     "otherwise", "f8", None),
    ("ef_dn", "scf_fermi_level_down_ev", "raw", "eV",
     "the down channel's Fermi level",
     "Ef_dn, as SIESTA printed it under a fixed spin (Spin.Fix); NaN "
     "otherwise", "f8", None),
    ("dq", "scf_dq_e", "raw", "e", "the charge not conserved",
     "dQ of a TranSIESTA NEGF row's ts-q: line: every column summed less the "
     "neutral count -- the charge the open boundaries did not conserve, not "
     "a change between cycles; NaN on a periodic row", "f8", None),
    ("vha_ev", "scf_vha_ev", "raw", "eV", "the boundary Hartree potential",
     "ts-Vha, on a TranSIESTA NEGF row; NaN on a periodic row", "f8", None),
    ("phase", "scf_phase", "state", "", "the cycle's phase",
     "periodic -- every row of a run that is not a TranSIESTA device's, and "
     "a device's start -- or negf", str, None),
)

PHASE_PERIODIC = "periodic"
PHASE_NEGF = "negf"
#: EACH PHASE IN WORDS, as every surface names a phase's SCF (`web/results.md`
#: § 2.5, *One SCF plot*): the periodic start as written, TranSIESTA's loop by
#: its method's name.  Served with the run beside :data:`SCF_RESIDUALS`
#: (``scf_phase_words``), so a page names no phase of its own.
SCF_PHASE_WORDS = {PHASE_PERIODIC: "periodic", PHASE_NEGF: "NEGF"}


def rows_of_phase(history, phase: str) -> list:
    """The SCF rows of ``history`` that ``phase`` ran -- a TranSIESTA
    device's NEGF cycles (:data:`PHASE_NEGF`) apart from its periodic start
    (:data:`PHASE_PERIODIC`): the one rule the record's facts of a phase and
    a device round's milestone count by (`transport.record`,
    `transport.run_words`)."""
    return [c for c in history or () if c.get("phase") == phase]

#: The line opening each step, in SIESTA's own words and with its own number
#: (``Src/state_init.F``, ``write(6,'(t25,a,i6)')``): ``Begin <CG|Broyden|FIRE>
#: opt. move = <N>`` for a relaxation, ``Begin FC step = <N>`` for a
#: force-constant run (0 the undisplaced geometry), ``Begin MD step = <N>``.
#: Group 1 is what a step is, group 2 its number.  A single point prints
#: ``Single-point calculation`` instead, and so states no step -- a transport
#: rung is one.
STEP_BEGIN = re.compile(r"^\s*Begin\s+(.*?\S)\s*=\s*([0-9]+)\s*$",
                        re.IGNORECASE)
#: WHICH STEPS ARE GEOMETRY MOVES, by `STEP_BEGIN`'s words for them
#: (``Src/state_init.F``): an optimizer's ``opt. move`` (Broyden, FIRE, CG)
#: -- a new geometry whose energy and largest force the person judges.  The
#: monitor sends `scf_converged` for such a step only (`run-reports.md`
#: § 2.2).  Not an ``FC step``, which displaces one atom about one geometry,
#: nor a ``Server step``, whose geometry a driver outside SIESTA sets.  Nor
#: an ``MD step``: no kind of molbuilder's runs molecular dynamics, and SIESTA
#: numbers MD steps from ``MD.InitialTimeStep`` (1 by default), so a count
#: read as "N are done" would run one ahead.
MOVES_GEOMETRY = re.compile(r"opt\.\s*move", re.IGNORECASE)

#: The names row SIESTA prints above a step's rows (``write_subs.F``:
#: ``iscf  Eharris(eV)  E_KS(eV) ...``), which the parser maps columns by.
SCF_HEADER = re.compile(r"^\s*iscf\s+\S", re.IGNORECASE)


class ScfRow(NamedTuple):
    """One SCF row: its phase, its iteration, and where its columns start --
    the origin of the fixed-width read (``3f16.6`` from there)."""
    phase: str
    iscf: int
    columns_at: int


def scf_row(line: str) -> Optional[ScfRow]:
    """The row ``line`` is, or ``None``."""
    m = SCF_ROW.match(line)
    if m is None:
        return None
    return ScfRow(PHASE_NEGF if m.group(1) else PHASE_PERIODIC,
                  int(m.group(2)), m.end(2))


# ---- The SCF row's values -----------------------------------------------------
# The row's ONE value reader, the parser's (`siesta_reader`).

# Defensive separator-inserter for SIESTA's fixed-width SCF columns.
# When two adjacent columns pack so tight that no whitespace separates
# them, the naive ``split()`` captures them as one token.  Two adjacency
# cases the regex catches:
#
#   * column NEXT to a fine column -- e.g. ``-1.929956131.029438`` --
#     both values fine, fields just touched.
#   * column NEXT to an overflowed column -- e.g. ``6.401317**********``
#     -- fine value glued to a Fortran field-width overflow (the
#     all-asterisks indicator).  Without splitting here, the joint
#     token fails ``float()`` AND ``fortran_float`` (which
#     only matches all-asterisks), nuking the row.
#
# SIESTA's SCF data row uses Fortran format ``(3F16.6, 3F10.6)`` for
# closed-shell or ``(3F16.6, 4F10.6)`` for spin-polarized.  Every
# F-field ends with EXACTLY 6 decimal places: ``.NNNNNN`` is the
# canonical end-of-field signature.  Any non-whitespace character
# immediately following must be the first character of the next
# field -- a sign, a digit, an asterisk (Fortran overflow), or even
# a stray ``.`` from a value too long for its width.  Insert a
# separator there.
#
# Why the lookahead is ``\S``: unconverged early SCF iters can chain
# together arbitrarily (``45.787763-15.068303410.273625``), and the ``.6``
# signature itself IS the field boundary, so anything past it must be the
# next column.  No false positives are possible: Fortran
# F-format always ends a field at ``.NNNNNN``, never mid-value.
_SCF_TIGHT_PACK = re.compile(r"(\.\d{6})(?=\S)")

# Fortran fixed-width overflow indicator.  When a value can't fit its
# format field (e.g. ``f10.6`` for a magnitude > 999), Fortran prints
# the field as all asterisks (``**********``).  This is DISTINCT from
# the tight-pack case (where the values are fine but the columns
# touch): here the value itself was lost in the I/O layer; the SCF
# cycle is most likely diverging.  We tokenise these as NaN so the
# rest of the row's data is still recoverable -- the user CAN still
# see WHEN the divergence started (from the early healthy cycles) and
# WHICH column blew first; dropping the row entirely would erase that
# diagnostic.  Pattern: a contiguous run of 2+ asterisks (1 asterisk
# is too generic; Fortran always emits the full field width, which
# is always >= 2 for any column we care about).
_FORTRAN_OVERFLOW = re.compile(r"^\*{2,}$")


def fortran_number(tok: str) -> float:
    """A number as Fortran writes it: ``float``, with Fortran's ``D`` (or
    ``d``) exponent read as ``E`` -- THE ONE EXPONENT READER of the SIESTA
    family's files (the ``.out``'s rows, a ``.FC``, an ``.EPSIMG``, an ``.EIG``).  A
    field overflow (asterisks) is refused here like any token that is no
    number; :func:`fortran_float` reads it as NaN where a row must survive
    it."""
    return float(tok.replace("D", "E").replace("d", "e"))


def fortran_float(tok: str) -> float:
    """:func:`fortran_number` but with one Fortran-only escape hatch.

    A token of all asterisks (``**********``) is what Fortran writes
    when a value can't fit its fixed-width format field.  In that
    case the magnitude is gone but the cycle around it is still
    interesting (often diagnostic of divergence).  Return NaN so the
    caller can keep parsing the row instead of dropping it.  Every
    other unparseable token still raises ``ValueError`` -- this is
    NOT a permissive ``try: float ... except: NaN`` blanket.
    """
    if _FORTRAN_OVERFLOW.match(tok):
        return float("nan")
    return fortran_number(tok)


# Fortran field widths in the SIESTA SCF data row format.  Three
# F16.6 energy columns followed by either 3 (closed-shell) or 4
# (spin-polarized) F10.6 columns.  Used by the column-position
# fallback when whitespace recovery fails.
_SCF_ENERGY_FIELD_WIDTH = 16
_SCF_RATIO_FIELD_WIDTH  = 10
_SCF_N_ENERGY_FIELDS    = 3
# Valid total counts after the iscf integer: 3 + 3 = 6 (closed-shell),
# 3 + 4 = 7 (spin-polarized).
_SCF_VALID_VALUE_COUNTS = (6, 7)


def scf_floats_by_columns(
    line: str, data_start: int,
) -> Optional[List[float]]:
    """Recover the SCF row's floats by Fortran column position.

    SIESTA writes the SCF row using format ``(3F16.6, 3F10.6)`` for
    closed-shell or ``(3F16.6, 4F10.6)`` for spin-polarized.  Each
    F-field has a fixed character width regardless of the value's
    magnitude, so we can slice at known boundaries even when:

      * Multiple values run together with no whitespace separator
        (the leading sign / digits of the next column consume all
        of its leading-space padding -- see ``_SCF_TIGHT_PACK``
        for the pure-text recovery, this is the structural fallback)
      * A column contains a Fortran overflow indicator
        (``**********``) that ``fortran_float`` decodes as NaN
      * The whitespace recovery would mis-bind tokens (e.g. a
        future SIESTA format variant we haven't characterised yet)

    ``data_start`` must be the position in ``line`` immediately AFTER
    the iscf integer -- i.e. the first character of the first F16.6
    field, INCLUDING its leading whitespace.  Callers obtain this
    from :func:`scf_row`'s ``columns_at``.

    Returns 6 floats (closed-shell) or 7 (spin-polarized); returns
    None when the column structure is missing or a slice can't be
    parsed as a Fortran float.  The 7th-column probe is OPTIONAL --
    a clean closed-shell row that has trailing whitespace beyond
    the 6 expected columns still returns the 6 floats.
    """
    pos = data_start
    floats: List[float] = []
    # Slot 1-3: F16.6 energy columns.
    for _ in range(_SCF_N_ENERGY_FIELDS):
        chunk = line[pos:pos + _SCF_ENERGY_FIELD_WIDTH].strip()
        if not chunk:
            return None
        try:
            floats.append(fortran_float(chunk))
        except ValueError:
            return None
        pos += _SCF_ENERGY_FIELD_WIDTH
    # Slot 4-6 (and optional 7): F10.6 ratio / threshold columns.
    # The minimum is 3 (closed-shell); a 7th if present is the spin
    # Ef_dn extra field.
    for slot_idx in range(4):
        if pos >= len(line):
            break
        chunk = line[pos:pos + _SCF_RATIO_FIELD_WIDTH].strip()
        if not chunk:
            # No more data; allowed only if we already have the
            # closed-shell complement.
            break
        try:
            floats.append(fortran_float(chunk))
        except ValueError:
            if len(floats) in _SCF_VALID_VALUE_COUNTS:
                # We already had a valid set; the trailing garbage
                # is noise (could be a ``** ...`` warning glued on).
                # Accept what we have.
                break
            return None
        pos += _SCF_RATIO_FIELD_WIDTH
    if len(floats) not in _SCF_VALID_VALUE_COUNTS:
        return None
    return floats


def scf_floats(rest: str, *, line: str,
               data_start: int) -> Optional[List[float]]:
    """Tokenize the post-``scf: <iscf>`` part of an SCF line into
    floats.  Returns the list, or None if both recovery layers fail.

    Two-layer recovery:

      1. **Whitespace recovery** (the fast path).  ``_SCF_TIGHT_PACK``
         inserts a separator after each ``.NNNNNN`` six-decimal field
         when the next column begins with a sign / digit / asterisk.
         Then ``split()`` + per-token ``fortran_float``.
         Handles the common cases:
           * Tight-packed columns where Ef or dHmax filled their
             whole F10.6 widths and bumped into the next column.
           * Fortran field overflow (``**********``) tokens decoded
             as NaN so the rest of the row survives.

      2. **Column-position fallback** (the safety net).  When the
         whitespace recovery yields the wrong number of floats
         (i.e. a glue pattern the regex didn't catch),
         ``scf_floats_by_columns`` slices the line at the
         known Fortran F-format boundaries (3 × F16.6 + 3..4 ×
         F10.6) and parses each field independently, ``data_start``
         being the position in ``line`` immediately after the iscf
         integer.  This is the robust
         answer to any future format glitch we haven't characterised:
         column widths are stable across SIESTA versions back to v3.

    Returns ``None`` only when BOTH layers fail -- that's a real
    parser bug we want surfaced as a ParseWarning, not silently
    coerced into NaNs.
    """
    fixed = _SCF_TIGHT_PACK.sub(r"\1 ", rest)
    try:
        vals = [fortran_float(t) for t in fixed.split()]
    except ValueError:
        vals = None
    if vals is not None and len(vals) in _SCF_VALID_VALUE_COUNTS:
        return vals
    # Layer 2: column-position fallback.
    cols = scf_floats_by_columns(line, data_start)
    if cols is not None:
        return cols
    # Layer 1 may have produced an unusual count (e.g. 5 or 8) --
    # return None so the caller emits a ParseWarning rather than
    # passing through garbage.
    return None


# SCF column-header detection.  Real-world example lines:
#
#   v5 under Spin.Fix (each spin channel its own Fermi level):
#       iscf     Eharris(eV)        E_KS(eV)     FreeEng(eV)     dDmax     Ef_up Ef_dn(eV) dHmax(eV)
#
#   v5 otherwise (one Fermi level -- a floating polarized moment's too):
#       iscf     Eharris(eV)        E_KS(eV)     FreeEng(eV)     dDmax     Ef(eV) dHmax(eV)
#
# We detect the line by its leading ``iscf`` token (case-insensitive;
# no other SIESTA output begins with that bare word) and parse the
# column names into canonical keys.  Subsequent ``scf:`` data rows
# are mapped by name, not by position -- a future SIESTA version
# that adds / reorders columns adapts automatically.
#
# Robustness policy: all string matching here is
# case-insensitive AND tolerates the ``(unit)`` suffix being absent.
# So ``DHMAX``, ``dhmax``, ``dHmax(eV)``, and ``dhmax`` all map to
# the same canonical key.  This is the "names should be immune to
# capitalisation, small spelling differences" rule applied to the
# SCF column header.


def _normalise_column_token(tok: str) -> str:
    """Strip an optional ``(unit)`` suffix and lower-case for the
    column-key lookup.  Examples:

      ``dHmax(eV)`` -> ``dhmax``
      ``Ef_dn(eV)`` -> ``ef_dn``
      ``DDMAX``     -> ``ddmax``
    """
    return re.sub(r"\([^)]*\)$", "", tok).lower()


# Canonical-key map for SCF columns.  Lookup is via
# ``_normalise_column_token`` so a header token like ``DHmax(EV)``
# resolves to the same key as ``dHmax(eV)``.  ``None`` value =
# "valid bookkeeping column we don't extract".  Unknown tokens
# (a future SIESTA layout we haven't seen) stay as the raw
# normalised token so they STILL land in the per-cycle dict --
# downstream consumers can introspect.
#
# Canonical keys we PROMISE downstream consumers:
#   "cycle"   -- iscf
#   "energy"  -- E_KS, the energy we plot
#   "dDmax"   -- DM-mixing residual
#   "dHmax"   -- Hamiltonian-mixing residual
# Anything else is parser-driven from the header.
SCF_COLUMN_KEYS = {
    "iscf":     "cycle",
    "eharris":  None,
    "e_ks":     "energy",
    "freeeng":  None,
    "ddmax":    "dDmax",
    # KEPT, not discarded: for a TRANSPORT lead it is the one number that
    # matters.  An electrode
    # is a periodic BULK run and `engines/transport.md` says what it is for:
    # *"its E_F is the reference energy"*, the thing T(E) is measured
    # relative to and `G = G0 * T(E_F)` is evaluated at.  Changing
    # `electrode_kz` invalidates both lead stages and everything downstream
    # "because the lead's Fermi level moved".  A lead that converged tells a
    # reader almost nothing; its E_F tells them what the junction is
    # referenced to.
    #
    # They land in `Frame.scf_history` like every other column; the last
    # cycle's value is the converged one.
    "ef":       "ef",       # the one Fermi level every spin channel shares
    "ef_up":    "ef_up",    # under Spin.Fix: the up channel's own
    "ef_dn":    "ef_dn",    # under Spin.Fix: the down channel's own
    "ef_x":     None,    # non-collinear (hypothetical future)
    "ef_y":     None,
    "ef_z":     None,
    "dhmax":    "dHmax",
}


def scf_header(line: str) -> Optional[List[Optional[str]]]:
    """Tokenise a SIESTA SCF column header into a list of canonical
    keys.  ``None`` entries mark columns we ignore; ``str`` entries
    mark columns whose value will be stored in the per-cycle dict.

    Case-insensitive + ``(unit)``-suffix-tolerant per the policy
    above.  Returns ``None`` if the line doesn't look like an SCF
    header.
    """
    tokens = line.split()
    if not tokens or tokens[0].lower() != "iscf":
        return None
    return [SCF_COLUMN_KEYS.get(_normalise_column_token(t),
                                  _normalise_column_token(t))
            for t in tokens]


def cycle_from_header(
    iscf: int,
    vals: List[float],
    header: List[Optional[str]],
) -> Optional[Dict[str, Any]]:
    """Map a parsed SCF data row to a per-cycle dict using the
    column header.  Header[0] is the iscf column; the remaining
    header entries pair with ``vals`` by position.  Bookkeeping
    columns (header entry == None) are skipped.

    Returns ``None`` if the value count doesn't match the header.
    Otherwise returns a dict whose canonical keys (``cycle``,
    ``energy``, ``dDmax``, ``dHmax``) the downstream UI relies on,
    plus any extra columns SIESTA chose to emit.
    """
    expected = len(header) - 1   # minus the iscf column
    if len(vals) != expected:
        return None
    out: Dict[str, Any] = {"cycle": iscf}
    for key, val in zip(header[1:], vals):
        if key is not None:
            out[key] = val
    return out


def cycle_positional(
    iscf: int,
    vals: List[float],
) -> Optional[Dict[str, Any]]:
    """Fallback when no SCF column header was seen yet.  Dispatches
    on the value count -- 6 = one Fermi level, 7 = two under Spin.Fix --
    using the historically-known SIESTA layouts:

      6 floats:  Eharris, E_KS, FreeEng, dDmax, Ef, dHmax
      7 floats:  Eharris, E_KS, FreeEng, dDmax, Ef_up, Ef_dn, dHmax

    This is a last resort -- prefer the header-driven path.  Returns
    ``None`` on unexpected count.
    """
    if len(vals) == 6:
        return {
            "cycle":  iscf,
            "energy": vals[1],
            "dDmax":  vals[3],
            "dHmax":  vals[5],
        }
    if len(vals) == 7:
        return {
            "cycle":  iscf,
            "energy": vals[1],
            "dDmax":  vals[3],
            "dHmax":  vals[6],
        }
    return None


# ---- The blocks a step is read from ------------------------------------------------
#: ``outcoor: <title> (Ang):`` opens a coordinates block -- ``Atomic
#: coordinates``, ``Relaxed atomic coordinates``, ``Final (unrelaxed) atomic
#: coordinates`` (``Src/outcoor.f``).
COORDS_BEGIN = "outcoor:"
#: ``outcell: Unit cell vectors (Ang):`` opens the cell block.
CELL_BEGIN = "outcell: Unit cell vectors"
#: ``siesta: Atomic forces (eV/Ang):`` opens the forces block -- and opens it
#: again after the step's ``Max`` lines, each row then prefixed ``siesta:``,
#: the same forces (``Src/write_subs.F``).
FORCES_BEGIN = "siesta: Atomic forces"
#: The prefix a force row carries in that second block.
FORCE_ROW_PREFIX = re.compile(r"^\s*siesta:\s+(?=\d)", re.IGNORECASE)
#: ``Hirshfeld Atomic Populations:`` / ``Voronoi Atomic Populations:`` opens
#: a step's partial charges, printed after the step's SCF when the deck asks
#: (``Charge.Hirshfeld`` / ``Charge.Voronoi``, SIESTA 5.4.2
#: ``partial_charges.F90``): a header row, one row per atom -- its number,
#: its charge in e (valence less the electrons it holds, positive where
#: electrons left), its electrons, [its spin,] its species -- a dashed rule
#: and the total.  Group 1 is the partition, its word in lower case the name
#: every record of the charges carries (:data:`CHARGE_PARTITIONS`,
#: `engines/vibration.md` § 5.10 ②).
PARTIAL_CHARGES_BEGIN = re.compile(
    r"^\s*(" + "|".join(p.method for p in CHARGE_PARTITIONS)
    + r")\s+Atomic\s+Populations:\s*$", re.IGNORECASE)
#: A step's Kohn-Sham energy, ``siesta: E_KS(eV) = ...`` -- it sits mid-line.
E_KS_LINE = "siesta: E_KS(eV)"
#: The bare ``siesta: Etot = ...`` of the energy decomposition, never
#: ``Etot/N`` or ``Etot(eV)``, which are other rows.
ETOT_LINE = re.compile(r"^\s*siesta:\s+Etot\s*=\s*[-\d]", re.IGNORECASE)
#: Lines only a SIESTA-family output prints, in lower case, for the format
#: sniffer (`engines/siesta.py`): the banner, the system type, the blocks
#: above, and a relaxation's step openers.
SNIFF_MARKERS = (
    "welcome to siesta",
    "siesta: system type",
    FORCES_BEGIN.lower(),
    "outcoor: atomic coordinates",
    CELL_BEGIN.lower(),
    "begin cg opt", "begin md opt", "begin broyden opt", "begin fire opt",
)


# ---- The deck, as SIESTA echoes it -----------------------------------------------
#: SIESTA copies the deck it read into its output between two starred rules
#: (``Src/reinit_m.F90``: ``*** Dump of input data file ***`` and ``*** End of
#: input data file ***``) -- comments included.  NOTHING INSIDE IS THE RUN
#: SPEAKING: a marker matched there is the deck's own text.  molbuilder's decks
#: name the failures they guard against (``# 'propor: ERROR: IMAX = 0' on
#: parallel run: ...``).  PySCF's reader anchors its end lines at
#: column 0 for the same reason: PySCF echoes the deck's source too.
INPUT_ECHO_BEGIN = re.compile(r"^\*+\s*Dump of input data file\s*\*+\s*$",
                              re.IGNORECASE)
INPUT_ECHO_END = re.compile(r"^\*+\s*End of input data file\s*\*+\s*$",
                            re.IGNORECASE)


def input_echo_edge(line: str) -> Optional[bool]:
    """``True`` at the line that opens SIESTA's echo of its input, ``False``
    at the line that closes it, ``None`` for any other line -- so a reader
    walking the output knows whether the run or the deck is speaking."""
    if INPUT_ECHO_BEGIN.match(line):
        return True
    if INPUT_ECHO_END.match(line):
        return False
    return None


# ---- How a run ends -----------------------------------------------------------
#: Markers that prove the run did NOT reach its own end, in the order a reader
#: should prefer them: ``(substring, run_state)``, matched case-insensitively
#: anywhere in the line -- SIESTA prefixes them with ``node 0:`` under MPI.
#: The reading pass (`siesta_reader`) builds its fatal rules from them -- the
#: one reader of how a SIESTA run ended (`model/parse.md` § 2b).
#: ``Src/propor.f``'s refusal of a distribution with an empty table
#: (``propor: ERROR: IMAX = 0``) -- a defective pseudopotential, a rank count
#: that leaves ranks empty, or no net spin on an open-shell metal.  Named, so
#: the wrapper's hint for it asks the reader rather than grepping.
PROPOR_MARKER = "propor: error"
#: ``OUT_OF_TIME: Time is up.`` -- how SIESTA stops at its ``MaxWalltime``
#: (`siesta_forces.F90`, `siesta_move.F`, 5.4.2), its restart state saved.
OUT_OF_TIME_MARKER = "out_of_time:"
#: The line ``die`` ends with: it prints its REASON, then this
#: (``Src/siesta_handlers_m.F90``; tbtrans's ``tbt_handlers_m.F90`` alike) --
#: so the reason is the line before it.
DIE_MARKER = "stopping program from node"

FATAL_MARKERS: Tuple[Tuple[str, str], ...] = (
    # Out of memory is called out from the generic aborts because it is the
    # most common cause and the most actionable: "you ran out of memory" is
    # the one sentence that tells a user what to change.
    ("out of memory",                "out_of_memory"),
    ("oom-kill",                     "out_of_memory"),
    ("killed process",               "out_of_memory"),
    ("cannot allocate memory",       "out_of_memory"),
    ("insufficient virtual memory",  "out_of_memory"),
    ("siesta: error",                "stopped"),
    # THE WALL (`siesta_init.F` MaxWalltime; `siesta_forces.F90`,
    # `siesta_move.F`): SIESTA saves its density and geometry, warns, and
    # dies with this line -- the cause of that stop, outranking the
    # SCF_NOT_CONV warning it prints first (`running-a-job.md` § 3.6).
    (OUT_OF_TIME_MARKER,             "stopped"),
    (PROPOR_MARKER,                  "stopped"),
    (DIE_MARKER,                     "stopped"),
    ("siesta died",                  "stopped"),
    ("abnormal_termination",         "stopped"),
)

#: THE RUN DID NOT REACH ITS END -- the states the fatal markers name
#: (`model/parse.md` § 2b, P-S1: ``stopped``, ``out_of_memory``), each once.
#: Every reader that asks "did it fail?" asks this; the ending door's
#: ``CONCLUDED`` is it with ``ended``.
FAILED_STATES: Tuple[str, ...] = tuple(dict.fromkeys(
    st for _, st in FATAL_MARKERS))

#: The SCF met its criterion (``Src/scfconvergence_test.F``: ``SCF
#: Convergence by <criteria>``), and the two ways it did not: ``SCF_NOT_CONV:``,
#: the fatal form, and the softer line a relaxation can recover from.
#: Matched case-insensitively anywhere in the line.
SCF_CONVERGED_MARKER = "scf convergence by"
SCF_NOT_CONV_MARKER = "scf_not_conv"
SCF_NOT_CONVERGED_MARKER = "scf did not converge"


class OutputPart(NamedTuple):
    """A part of a SIESTA-family run that begins with a line of its own
    (`execution/run-reports.md` § 2.8): its name, the line that begins it
    (matched case-insensitively anywhere in the line), the words a reader
    says it underway in, and what is true of its output while it runs --
    ``None`` for a part that prints as it goes."""
    name: str
    begins: str
    words: str
    note: Optional[str]


#: THE PARTS OF A RUN THAT BEGIN WITH A LINE OF THEIR OWN -- what the
#: reading pass says the run is doing once one begins (`model/parse.md`
#: § 2b, ``doing``), until the SCF's next row speaks again or the run ends.
#: The SCF and a
#: TranSIESTA device's set-up are read by their own rows (:func:`scf_row`,
#: the ``ts:`` facts); a part here prints its opening line and, where its
#: ``note`` says so, nothing a reader can count until it ends.  A part met
#: in the field is a row added here, never a branch in a reader.
PARTS: Tuple[OutputPart, ...] = (
    # ``Src/optical.F``: every pair of an occupied and an empty band within
    # the photon-energy window, one at a time (`transition_rate.F`); it
    # prints its settings, then nothing until the spectrum is written.
    OutputPart("optical", begins="optical: performing optical calculation",
               words="SIESTA's optical calculation",
               note="it prints nothing until it ends"),
)


def output_part(name: Optional[str]) -> Optional[OutputPart]:
    """The row of :data:`PARTS` named ``name``, or ``None``."""
    return next((p for p in PARTS if p.name == name), None)

#: What each CAUSE means, in words a person reads -- a cause being the first
#: fatal line's marker, or :data:`SCF_NOT_CONV_MARKER` when SIESTA made the
#: SCF fatal (`_run_ending.RunEnding.cause`).  The viewer's "Reason:" line is
#: this table's, never a copy of the markers in the browser.
CAUSE_WORDS = {
    **{m: "out of memory" for m, st in FATAL_MARKERS if st == "out_of_memory"},
    "siesta: error": "an engine error",
    OUT_OF_TIME_MARKER: "its time limit (MaxWalltime): the engine stopped and "
                        "saved its restart state",
    PROPOR_MARKER: "MPI rank distribution error (propor)",
    DIE_MARKER: "a rank stopped the run",
    "siesta died": "the engine died",
    "abnormal_termination": "abnormal termination",
    SCF_NOT_CONV_MARKER: "SCF non-convergence (required to converge)",
}
#: THE CAUSES THAT ARE THE JOB'S WALL -- the engine stopped itself before the
#: wall it was told (`running-a-job.md` § 3.6), its restart state saved: what
#: the run script asks as ``out-of-time`` (`_run_ending.QUESTIONS`), whatever
#: the engine's words for it.
WALL_CAUSES: Tuple[str, ...] = (OUT_OF_TIME_MARKER,)

#: WHAT TO DO ABOUT A CAUSE, where there is more to say than its words -- the
#: run script prints it after a failure (``mb_monitor.pyz ending OUTPUT
#: advice``, `running-a-job.md` § 3.5); ``{output}`` is the run's output.
#: propor's two causes, in the order to check them, the more fundamental
#: first (`running-a-job.md` § 3.1a; the user's ruling, 2026-09-03: "we had
#: that problem because of a psml related issue, not a size issue").
ADVICE = {
    PROPOR_MARKER: (
        "SIESTA stopped with 'propor: ERROR: IMAX = 0' as it started: one of\n"
        "its per-orbital or per-rank tables came out EMPTY.  It has two\n"
        "common causes -- check them in this order, the more fundamental\n"
        "first.  Do NOT lower the rank count by reflex: that hides a\n"
        "defective pseudopotential and gives silently wrong physics.\n"
        "\n"
        "1) A DEFECTIVE OR MISMATCHED PSEUDOPOTENTIAL (check this FIRST).\n"
        "   A pseudopotential with a null Kleinman-Bylander projector (Ekb=0\n"
        "   on a whole l-channel) trips IMAX=0.  In {output} find each\n"
        "   species' 'PSML: Kleinman-Bylander projectors' table and look for\n"
        "   'rc=  0.000010   Ekb=  0.000000' rows -- a valence element\n"
        "   missing its p or d channel is broken.  Replace that .psml with a\n"
        "   vetted one (PseudoDojo; the generator version and XC of the rest\n"
        "   of your set).  Screen the whole set with molbuilder's\n"
        "   `pseudo check` on the folder holding the .psml files.\n"
        "\n"
        "2) THE MPI RANK COUNT (a legitimate tunable here).\n"
        "   With clean pseudopotentials, some rank counts leave trailing\n"
        "   ranks empty in the orbital or projector distribution, and the\n"
        "   same deck can fail at one count and pass at another: prepare the\n"
        "   stage again at another count (lower; powers of 2 are safest) --\n"
        "   the way to change a setting is the line below."),
}

#: WHAT THE FAMILY'S TABLE SAYS OF A STOP -- ``(the causes that are the
#: job's wall, {cause: the advice for it}, {cause: its words})``, what its
#: ``.out`` row names for ``stops`` (`runfiles.WRITTEN`;
#: `_run_ending.wall_causes`, `advice_of`, `cause_words`).
STOPS = (WALL_CAUSES, ADVICE, CAUSE_WORDS)

#: WHAT AN ENGINE'S STOP MESSAGE MAY MEAN, for the person reading the result
#: (`engines/transport.md` § 6.3): ``(the message's words, lower case; the
#: hint)``.  Said beside the engine's own words, never in their place: the
#: engine judged, and molbuilder says where to look (user, 2026-10-20: "don't
#: do the job of the engine").
STOP_MEANINGS: Tuple[Tuple[str, str], ...] = (
    # `ts_electrode.F90` `check_connectivity`, at the device's start.
    ("electrode connectivity is not perfect",
     "a lead's Hamiltonian reaches past its neighbouring cell, so the lead "
     "block is thinner than the reach of its orbitals and projectors, and "
     "TranSIESTA builds a lead's self-energy from neighbouring cells only; "
     "the lines above it in the output name the atoms that reach across.  "
     "Label more electrode layers on the junction (a whole stacking period "
     "more), relax it again and cite that run"),
    # `tbt_init.F90`, at the transmission's start.
    ("gamma calculation while you request transmission k-points",
     "the device ran at the Gamma point alone (kgrid 1 x 1 in the "
     "electrode plane), so its Hamiltonian was saved for that one k-point; "
     "leave tbt_k_grid blank or 1 1 1, or raise kgrid in the electrode "
     "plane and run the seed, the leads and the device again"),
)


def stop_line(raw: str) -> str:
    """A stop message as a result says it: the engine's line, its first 200
    characters, and -- where :data:`STOP_MEANINGS` knows it -- what it may
    mean."""
    low = raw.lower()
    means = next((words for said, words in STOP_MEANINGS if said in low),
                 None)
    return raw.strip()[:200] + (f" -- what it may mean: {means}" if means
                                else "")


#: WHEN ``SCF_NOT_CONV:`` IS THE CAUSE OF DEATH, SIESTA says so on the line:
#: under ``SCF.MustConverge`` it prints ``SCF_NOT_CONV: SCF did not converge
#: in maximum number of steps (required).`` and dies
#: (``Src/siesta_forces.F90`` ~608-619, ``die('ABNORMAL_TERMINATION')``);
#: without it the same line carries no ``(required)`` and the run goes on.
SCF_NOT_CONV_REQUIRED = "(required)"
#: SIESTA taking back a convergence it has just printed
#: (``Src/siesta_forces.F90``): TranSIESTA's charge still off
#: (``SCF cycle continued due to TranSiesta charge deviation``), or fewer
#: iterations than ``SCF.MinIterations``.  Until the next row, the phase has
#: not converged.
SCF_CONTINUED_MARKER = "scf cycle continued"

#: How a relaxation ended (``Src/siesta_analysis.F90``: ``outcoor(...,
#: 'Relaxed')`` when it converged, ``'Final (unrelaxed)'`` when it ran out of
#: moves), as ``outcoor``'s heading prints it -- ``outcoor: <phrase> atomic
#: coordinates (Ang):``.  A single point prints neither.  Matched
#: case-insensitively anywhere in the line.
RELAXED_MARKER = "outcoor: relaxed atomic coordinates"
UNRELAXED_MARKER = "outcoor: final (unrelaxed) atomic coordinates"


#: ``reinit: System Label: H2`` -- the SystemLabel the run read, which SIESTA
#: names its own files from (``<label>.MD.nc``, ``<label>.XV``): an output
#: of ours is named otherwise (``<label>_<token>.out``), so its own
#: line is how it names its companions (`model/parse.md` § 5.3).  Measured:
#: line 36 of both recorded H2 outputs, among the setup lines.
SYSTEM_LABEL = re.compile(r"^reinit:\s*System Label:\s*(\S+)")

#: THE ATOMS THE RUN HELD, as the output echoes them (`model/parse.md`
#: § 5.3): ``siesta: Constraint (N): pos`` and, on the line below, the
#: 1-based ranges -- ``[ 1 -- 4, 7 ]``.  SIESTA 5.4.2 heads several such
#: blocks with ``siesta: Constraints applied in the following order:`` and
#: a single one with nothing (measured: the H2 runs' one block bare, the
#: Au-BDT-Au runs' eight and eleven under the header), so the row is the
#: constraint line itself.  Matched case-insensitively.
CONSTRAINT_LINE = re.compile(
    r"^\s*siesta:\s+Constraint\s*\(\d+\)\s*:\s*pos\s*$", re.IGNORECASE)
CONSTRAINT_RANGES = re.compile(r"^\s*\[\s*(.+?)\s*\]\s*$")
CONSTRAINT_RANGE_PIECE = re.compile(r"(\d+)\s*--\s*(\d+)")


def constraint_atoms(ranges_line: str) -> "set[int]":
    """The 1-based atom numbers a ``[ ... ]`` ranges line names -- each
    ``a -- b`` whole, each bare number itself; empty for a line that is no
    ranges line."""
    m = CONSTRAINT_RANGES.match(ranges_line)
    if not m:
        return set()
    out: "set[int]" = set()
    for part in m.group(1).split(","):
        part = part.strip()
        rng = CONSTRAINT_RANGE_PIECE.search(part)
        if rng:
            start, end = int(rng.group(1)), int(rng.group(2))
            out.update(range(start, end + 1))
        elif part.isdigit():
            out.add(int(part))
    return out


# ---- The launch lines, SIESTA and TBtrans alike -------------------------------
#: ``Src/runinfo_m.F90``, which TBtrans's ``tbt_init.F90`` calls too: the
#: ranks MPI gave the run, or serial mode -- one rank, whether the build has
#: MPI (``(only 1 MPI rank)``) or not.  Multiline, so a caller holding the
#: whole text can search it.
RUNNING_ON = re.compile(r"^\s*\*\s*Running on\s+(\d+)\s+nodes? in parallel",
                        re.IGNORECASE | re.MULTILINE)
RUNNING_SERIAL = re.compile(r"^\s*\*\s*Running in serial mode",
                            re.IGNORECASE | re.MULTILINE)
#: ``Src/initparallel.F``: the process grid and the orbital distribution's
#: block size -- what the deck's ``BlockSize`` asks for, adapted by SIESTA to
#: the rank count.
PROCESS_GRID = re.compile(
    r"^\s*\*\s*ProcessorY,\s*Blocksize:\s*(\d+)\s+(\d+)", re.IGNORECASE)
#: The time of day at both ends (``Src/timestamp.f90``:
#: ``>> <what>:  dd-MON-yyyy hh:mm:ss``, printed by SIESTA's ``siesta_init.F``
#: and ``siesta_end.F`` and by TBtrans's ``tbt_init.F90`` and ``tbt_end.F90``).
RUN_START = re.compile(r"^\s*>>\s*Start of run\b[:\s]*(.*?)\s*$",
                       re.IGNORECASE)
RUN_END = re.compile(r"^\s*>>\s*End of run\b[:\s]*(.*?)\s*$", re.IGNORECASE)


def local_time(stamp: str):
    """``24-SEP-2026   9:17:29`` as a naive ISO string, or ``None``.

    NAIVE on purpose: SIESTA prints the node's local time with no zone, and
    stamping one on would be a claim the file does not make.  The month is
    ``timestamp.f90``'s own English table, so no locale is involved.
    """
    from datetime import datetime
    try:
        return datetime.strptime(" ".join(stamp.split()),
                                 "%d-%b-%Y %H:%M:%S").isoformat()
    except ValueError:
        return None


def read_launch_line(line: str, facts: dict) -> Optional[str]:
    """Record one launch line into ``facts`` -- ``n_mpi_processes``,
    ``processor_y`` and ``blocksize``, ``run_start_local``,
    ``run_end_local`` -- and return the key, or ``None`` when the line is not
    one.  Each is stated once, so the first line wins."""
    m = PROCESS_GRID.match(line)
    if m:
        facts.setdefault("processor_y", int(m.group(1)))
        facts.setdefault("blocksize", int(m.group(2)))
        return "blocksize"
    m = RUNNING_ON.match(line)
    if m:
        facts.setdefault("n_mpi_processes", int(m.group(1)))
        return "n_mpi_processes"
    if RUNNING_SERIAL.match(line):
        facts.setdefault("n_mpi_processes", 1)
        return "n_mpi_processes"
    for key, pat in (("run_start_local", RUN_START),
                     ("run_end_local", RUN_END)):
        m = pat.match(line)
        if m:
            stamp = local_time(m.group(1))
            if stamp:
                facts.setdefault(key, stamp)
            return key
    return None


# ---- The build header, SIESTA and TBtrans alike --------------------------------
#: Both programs open their ``.out`` with it (``Src/version-info-template.inc``),
#: so :func:`read_build_line` is the one reader of both.
EXECUTABLE = re.compile(r"^\s*Executable\s*:\s*(\S+)", re.IGNORECASE)
BUILD_VERSION = re.compile(r"^\s*(?:Siesta\s+)?Version\s*:\s*(\S+)",
                           re.IGNORECASE)
BUILD_ARCH = re.compile(r"^\s*Architecture\s*:\s*(.+?)\s*$", re.IGNORECASE)
BUILD_COMPILER = re.compile(r"^\s*Compiler version\s*:\s*(.+?)\s*$",
                            re.IGNORECASE)
#: ``MPI``, ``OpenMP``, both, or ``none``.
BUILD_PARALLEL = re.compile(r"^\s*Parallelisations?\s*:\s*(.+?)\s*$",
                            re.IGNORECASE)
#: One line per compiled-in component, and not always the bare name: 5.4.2
#: writes ``ELSI support. Solvers:`` and ``Native PEXSI support``.  ``ELPA`` and
#: ``FLOOK`` are older builds' spellings, kept.
BUILD_FEATURE = re.compile(
    r"^\s*(?:Native\s+)?(GEMM3M|NetCDF-4 MPI-IO|NetCDF-4|NetCDF|"
    r"METIS ordering|Lua|PEXSI|ELSI|ELPA|FLOOK|DFT-D3|Wannier90 wrapper)"
    r"\s+support\b", re.IGNORECASE)
#: Native ELPA prints no line of its own; built with GPU kernels it prints
#: `` --- ELPA GPU support: <kind>`` (measured: ``nvidia-gpu``).
BUILD_ELPA_GPU = re.compile(r"^\s*-+\s*ELPA GPU support:\s*(\S+)",
                            re.IGNORECASE)


#: The family's two programs, as the build header's ``Executable`` line
#: names them: the path it was invoked by, whose name begins with the
#: program's.
PROGRAMS = ("siesta", "tbtrans")


def program_of(lines: Iterable[str]) -> Optional[str]:
    """Which of the family's programs wrote an output -- ``siesta`` or
    ``tbtrans`` -- by the first ``Executable`` line among ``lines`` (its head;
    `model/parse.md` § 5d.2); ``None`` when they state none, or name
    another."""
    for line in lines:
        m = EXECUTABLE.match(line)
        if m:
            name = os.path.basename(m.group(1)).lower()
            return next((p for p in PROGRAMS if name.startswith(p)), None)
    return None


def read_build_line(line: str, build: dict) -> Optional[str]:
    """Record one build-header line into ``build``; return the key it set,
    or ``None`` when the line is not one.  The header states each fact once,
    so the first line wins."""
    for key, pat in (("executable", EXECUTABLE), ("version", BUILD_VERSION),
                     ("architecture", BUILD_ARCH),
                     ("compiler", BUILD_COMPILER),
                     ("elpa_gpu", BUILD_ELPA_GPU)):
        m = pat.match(line)
        if m:
            build.setdefault(key, m.group(1).strip())
            return key
    m = BUILD_PARALLEL.match(line)
    if m:
        # "MPI, OpenMP" -> ["MPI", "OPENMP"]; "none" stays one token.
        build.setdefault("parallelisations",
                         [t.strip().upper()
                          for t in re.split(r"[,\s]+", m.group(1))
                          if t.strip()])
        return "parallelisations"
    m = BUILD_FEATURE.match(line)
    if m:
        # "NetCDF-4 MPI-IO" -> "netcdf4_mpiio"; "ELSI" -> "elsi".
        key = re.sub(r"\s+", "_", m.group(1).lower().replace("-", ""))
        build[key] = True
        return key
    return None


# ---- The solver ------------------------------------------------------------------
#: ``Src/diag_option.F90``'s ``print_diag``: once SIESTA has read its options it
#: prints what it RESOLVED, as ``diag: <label>  = <value>`` -- the algorithm,
#: the ELPA GPU string, the block size, the process grid.  It is the only
#: account 5.4.2 gives of its solver: its ``Src/`` writes no ``redata:`` line
#: for the algorithm and no GPU-detected banner.  The diagonalizer's
#: block size here is its own (``Diag.BlockSize``); the orbital distribution's
#: is the launch line :data:`PROCESS_GRID`.
DIAG_LINE = re.compile(r"^\s*diag:\s*([A-Za-z][^=]*?)\s*=\s*(.+?)\s*$",
                       re.IGNORECASE)
#: The labels kept, under the names their readers use.
DIAG_FACTS = {"Algorithm": "algorithm",
              "ELPA GPU string key": "elpa_gpu",
              "Parallel block-size": "diag_blocksize",
              "Parallel distribution": "distribution",
              "Parallel over k": "parallel_over_k"}


try:
    from ..fdf import fdf_logical  # noqa: E402
except ImportError:  # pragma: no cover -- shipped flat beside the job
    from fdf import fdf_logical  # type: ignore[no-redef]  # noqa: E402


def read_diag_line(line: str, diag: dict) -> Optional[str]:
    """Record one ``diag:`` line into ``diag``; return its key, or ``None``
    when the line is not one the table keeps.  The first line wins."""
    m = DIAG_LINE.match(line)
    key = DIAG_FACTS.get(m.group(1)) if m else None
    if key is None:
        return None
    value = m.group(2)
    if key == "diag_blocksize":
        try:
            value = int(value)
        except ValueError:
            return None
    elif key == "distribution":                    # "    4 x     5" -> "4 x 5"
        value = " x ".join(t.strip() for t in value.split("x"))
    elif key == "parallel_over_k":                 # "  F" -> False
        value = fdf_logical(value)
        if value is None:
            return None
    diag.setdefault(key, value)
    return key


# ---- The pseudopotentials the run read ----------------------------------------
#: ``Src/basis_specs.f`` heads each species (``---- Processing specs for
#: species: <label>``); ``Src/ncps/src/m_ncps_reader.f`` names the file it read
#: on the line after ``Reading pseudopotential information in PSML from:``, and
#: then its ``PSML uuid``.  The file is the one the run opened, beside it.
PSML_SPECIES = re.compile(r"^-+\s*Processing specs for species:\s*(\S+)",
                          re.IGNORECASE)
PSML_FROM = re.compile(r"^\s*Reading pseudopotential information in PSML from:",
                       re.IGNORECASE)
PSML_UUID = re.compile(r"^\s*PSML uuid:\s*(\S+)", re.IGNORECASE)


def read_psml_lines(lines) -> List[dict]:
    """``[{species, file, uuid}]`` in the order SIESTA read them."""
    out: List[dict] = []
    cur, want_file = None, False
    for line in lines:
        m = PSML_SPECIES.match(line)
        if m:
            cur, want_file = {"species": m.group(1)}, False
            out.append(cur)
            continue
        if cur is None:
            continue
        if want_file:
            cur["file"], want_file = line.strip(), False
            continue
        if PSML_FROM.match(line):
            want_file = True
            continue
        m = PSML_UUID.match(line)
        if m:
            cur.setdefault("uuid", m.group(1))
    return [sp for sp in out if "file" in sp]


# ---- What the SCF must reach ----------------------------------------------------
#: ``Src/read_options.F90`` echoes each criterion as a pair -- ``redata: Require
#: <X> convergence for SCF = T|F`` and ``redata: <X> tolerance for SCF = <v>
#: [eV]`` -- and TranSIESTA states the NEGF loop's own in its start-up echo
#: (:data:`TS_CRITERIA`).  Keyed by the SCF-row column each one bounds, so a
#: plot draws a tolerance against the residual it is FOR: the H tolerance is
#: in eV and bounds dHmax, the DM one is dimensionless and bounds dDmax.
SCF_REQUIRE = re.compile(
    r"^\s*redata:\s*Require\s+(.+?)\s+convergence for SCF\s*=\s*([TF])",
    re.IGNORECASE)
SCF_TOLERANCE = re.compile(
    r"^\s*redata:\s*(.+?)\s+tolerance for SCF\s*=\s*(\S+)(?:\s+(eV))?",
    re.IGNORECASE)
#: ``redata:``'s names for a criterion -> the column it bounds.  Harris and EDM
#: bound nothing the row prints, and are recorded without a trace to draw.
SCF_CRITERION_OF = {"dm": "dDmax", "h": "dHmax", "hamiltonian": "dHmax",
                    "edm": "EDM", "harris": "Eharris",
                    "harris energy": "Eharris", "(free) energy": "FreeEng"}
#: TranSIESTA's echo labels for the NEGF loop's criteria (``m_ts_options.F90``),
#: and the one that says whether the charge must converge.
TS_CRITERIA = {"SCF DM tolerance": "dDmax",
               "SCF Hamiltonian tolerance": "dHmax",
               "SCF charge tolerance": "dq"}
TS_CHARGE_REQUIRED = "SCF converge charge"


def read_criterion_line(line: str, criteria: dict) -> Optional[str]:
    """Record one ``redata:`` criterion line into ``criteria`` --
    ``{column: {tolerance, unit, required}}`` -- and return the column, or
    ``None``."""
    m = SCF_REQUIRE.match(line)
    if m:
        col = SCF_CRITERION_OF.get(m.group(1).strip().lower())
        if col:
            criteria.setdefault(col, {})["required"] = fdf_logical(
                m.group(2))
        return col
    m = SCF_TOLERANCE.match(line)
    if m:
        col = SCF_CRITERION_OF.get(m.group(1).strip().lower())
        if col:
            try:
                criteria.setdefault(col, {})["tolerance"] = float(m.group(2))
            except ValueError:
                return None
            if m.group(3):
                criteria[col]["unit"] = m.group(3)
        return col
    return None


def negf_criteria(options: dict, periodic: dict) -> dict:
    """The NEGF loop's criteria, from TranSIESTA's echoed ``options``: its own
    tolerances, required as the periodic ones are -- TranSIESTA overrides the
    tolerance and keeps SIESTA's ``Require`` -- and the charge, required when
    the echo says it converges it."""
    out: dict = {}
    for label, col in TS_CRITERIA.items():
        text = str(options.get(label, "")).split()
        try:
            tol = float(text[0])
        except (IndexError, ValueError):
            continue
        entry = {"tolerance": tol}
        if len(text) > 1:
            entry["unit"] = text[1]
        if col == "dq":
            required = fdf_logical(options.get(TS_CHARGE_REQUIRED, ""))
            if required is not None:
                entry["required"] = required
        elif "required" in periodic.get(col, {}):
            entry["required"] = periodic[col]["required"]
        out[col] = entry
    return out


# ---- The limits a run states, and its forces ----------------------------------
#: ``Src/read_options.F90``'s echo of the limits a run is held to, under the
#: cross-engine names its convergence targets carry (the molwatch header's
#: leaves, `trajectory_log.keys`): the relaxation's force tolerance and
#: largest step, and the SCF's and the relaxation's iteration caps.  The
#: optimization cap is echoed whatever ``MD.TypeOfRun`` produced it.
# THE TARGETS' KEYS are the trajectory log's own (`trajectory_log.keys`,
# standard library only), imported as a package module here and as a flat
# companion beside a job (`runwrap.members`), the way `end_lines`
# is -- never the log's writer, which needs numpy the monitor's python may
# not have.
try:
    from ...trajectory_log import keys as _K  # noqa: E402
except ImportError:  # pragma: no cover -- shipped flat beside the job
    import keys as _K  # type: ignore[no-redef]  # noqa: E402

TARGET_LINES: Tuple[Tuple[str, "re.Pattern", type], ...] = (
    (_K.MAX_FORCE_TOL, re.compile(
        r"^\s*redata:\s+Force tolerance\s+=\s+([0-9.eE+-]+)\s+eV/Ang",
        re.IGNORECASE), float),
    (_K.MAX_SCF_ITER, re.compile(
        r"^\s*redata:\s+Max\. number of SCF Iter\s+=\s+(\d+)",
        re.IGNORECASE), int),
    (_K.MAX_DISPL, re.compile(
        r"^\s*redata:\s+Max atomic displ per move\s+=\s+([0-9.eE+-]+)\s+Ang",
        re.IGNORECASE), float),
    (_K.MAX_GEOM_ITER, re.compile(
        r"^\s*redata:\s+Maximum number of optimization moves\s+=\s+(\d+)",
        re.IGNORECASE), int),
)


def read_target_line(line: str) -> Optional[Tuple[str, Any]]:
    """``(target name, value)`` for one ``redata:`` limit line, or ``None``."""
    for key, pat, kind in TARGET_LINES:
        m = pat.match(line)
        if m:
            try:
                return key, kind(m.group(1))
            except ValueError:
                return None
    return None


#: The forces block's closing lines (``Src/write_subs.F``: ``'Max', fmax`` as
#: ``a6, f12.6`` -- the largest component over EVERY atom -- then ``'Max',
#: cfmax, '    constrained'``, over the free atoms -- those the run does not
#: hold -- which is what
#: SIESTA compares against ``MD.MaxForceTol``).  Both are printed always, the
#: same when nothing is held.  Group 1 the value, group 2 the constrained
#: mark.  A reader asks it after a forces block: ``Max`` opens other lines
#: too.
MAX_FORCE = re.compile(r"^\s*Max\s+(\S+)(\s+constrained)?\s*$",
                       re.IGNORECASE)

#: The stress after each step's forces (``Src/write_subs.F``): ``Stress
#: tensor Voigt[x,y,z,yz,xz,xy] (kbar):`` and six numbers, ``f12.2``, in that
#: order -- the total stress, its kinetic part included.
STRESS_VOIGT = re.compile(
    r"^\s*Stress tensor Voigt\[x,y,z,yz,xz,xy\]\s*\(kbar\):\s*(.+?)\s*$",
    re.IGNORECASE)
#: ...its components, named in that order.
VOIGT = ("xx", "yy", "zz", "yz", "xz", "xy")


# ---- TranSIESTA's lines --------------------------------------------------------
#: The charge report TranSIESTA prints before each NEGF row
#: (``Src/ts_charge.F90``): a header -- ``D``, then per electrode ``E<i>`` and
#: ``C<i>``, then ``B`` when there is a buffer -- and a row of numbers, both
#: behind the ``ts-q:`` prefix.  The last one or two columns are no region's
#: charge: :data:`TS_Q_TOTALS`.
TS_Q_ROW = re.compile(r"^\s*ts-q:\s+(.+?)\s*$", re.IGNORECASE)
#: ``dQ`` -- the charge off its target -- and, spin-polarized, ``Qup-Qdn``.
TS_Q_TOTALS = ("dQ", "Qup-Qdn")

#: The Hartree-potential correction TranSIESTA applies each iteration
#: (``Src/m_ts_hartree.F90``: ``'ts-Vha: ',NEGF_Vha / eV,' eV'``).  In BOTH
#: phases: ``dhscf.F`` fixes the potential for the periodic initialization
#: too (*"We require that even the SIESTA potential is 'fixed'"*), so a
#: device's periodic rows carry it as well.
TS_VHA = re.compile(r"^\s*ts-Vha:\s*(\S+)\s*eV", re.IGNORECASE)

#: TRANSIESTA COMPUTING NO FORCES (``Src/m_ts_options.F90``, printed when it
#: does not update them -- every molbuilder device: its continued-fraction
#: equilibrium contour switches them off, *"dispite the user requests"*).
#: It then sets the energy-density matrix to zero (``Src/m_transiesta.F90``),
#: which the stress is built from too (``Src/overfsm.f90``).
TS_FORCES_WRONG = re.compile(
    r"^\s*ts:\s*\*+\s*ALL FORCES AFTER TRANSIESTA HAS RUN ARE WRONG",
    re.IGNORECASE)
#: What every surface says in a force's place, for such a run.
FORCES_NOT_COMPUTED = ("TranSIESTA does not compute forces in this run (it "
                       "says they are wrong), and so not the stress either")

#: The start-up echo's frame and its lines (``Src/m_ts_options.F90``; the
#: contour part is ``Src/m_ts_contour_eq.f90``'s): a row of stars opens and
#: closes it; ``ts: <label> = <value>`` inside, sectioned by
#: ``>> Electrodes <<``, ``>> <electrode>`` and the contour banners.
TS_ECHO = re.compile(r"^\s*ts:\s", re.IGNORECASE)
TS_ECHO_FRAME = re.compile(r"^\s*ts:\s*\*{20,}\s*$", re.IGNORECASE)
TS_ECHO_LINE = re.compile(r"^\s*ts:\s+(.*?)\s+=\s+(.*?)\s*$", re.IGNORECASE)
TS_ECHO_SECTION = re.compile(r"^\s*ts:\s*>>\s*(.*?)\s*(?:<<)?\s*$",
                             re.IGNORECASE)
TS_ECHO_CONTOUR = re.compile(r"^\s*ts:\s*-{5,}\s*Contour\s*-{5,}\s*$",
                             re.IGNORECASE)
#: A contour banner lists one SEGMENT per chemical potential or contour part,
#: each with the same labels (``print_contour_eq_options``): a segment starts
#: at the line naming its chemical potential, or at ``Contour name``.
TS_ECHO_SEGMENT = re.compile(r"(chemical potential|^Contour name)$",
                             re.IGNORECASE)

#: The charge distribution TranSIESTA reports when it takes over from the
#: periodic density -- the baseline every NEGF iteration's charge is judged
#: against: ``transiesta: Charge distribution, target = <N>`` and then
#: ``<name> [<tag>] : <value>...`` rows -- one value, or with spin one per
#: channel, the ``[Q]`` row adding the total (``Src/ts_charge.F90``).
TS_CHARGE_START = re.compile(
    r"^\s*transiesta:\s*Charge distribution,\s*target\s*=\s*(\S+)",
    re.IGNORECASE)
TS_CHARGE_ROW = re.compile(r"^\s*(.+?)\s*\[(\w+)\]\s*:\s*(.+?)\s*$")

#: The electrode checks.  The principal-cell test (``Src/ts_electrode.F90``)
#: says one of three things: ``perfect!``, ``extending out with <n> elements,
#: all being zero.``, or ``extending out with <n> elements:`` and the
#: offending coupling.  The first two pass -- a coupling past the cell whose
#: elements are all zero couples nothing -- and ``ts_init.F90`` stops the run
#: on the third.  Then the surface Green's function's recursion.
TS_PRINCIPAL_CELL = re.compile(
    r"^\s*(\S+)\s+principal cell is\s+(.+?)\s*[.!:]*\s*$", re.IGNORECASE)
TS_GF_FOR = re.compile(
    r"^\s*Calculating surface Green functions for:\s*(\S+)", re.IGNORECASE)
TS_GF_MEAN_STD = re.compile(
    r"Lopez Sancho.*Mean/std iterations:\s*(\S+)\s*/\s*(\S+)", re.IGNORECASE)
TS_GF_MIN_MAX = re.compile(
    r"Lopez Sancho.*Min/Max iterations\s*:\s*(\d+)\s*/\s*(\d+)",
    re.IGNORECASE)
#: The surface Green's function's file (``Src/m_ts_electrode.F90``): its
#: estimated size before the recursion, ``Estimated file size: 49.170 GB``,
#: and ``Done creating '<file>'.`` once written -- the stretch a device
#: spends before its first NEGF row, said by `transiesta.setup_words`.
TS_GF_SIZE = re.compile(r"^\s*Estimated file size:\s*(\S+)\s*(\S+)",
                        re.IGNORECASE)
TS_GF_DONE = re.compile(r"^\s*Done creating\s+'([^']+)'", re.IGNORECASE)
#: The file found and read instead (``Src/m_ts_gf.F90`` ``do_Green``, under
#: ``GF.ReUse``): ``Using GF-file '<file>'`` -- a later frame's point at the
#: same voltage (`engines/transport.md` § 2a.11); it prints no ``Calculating``
#: and no ``Done creating`` for that lead.  The lead is the one its name
#: carries as a deck of ours names the file, ``<label>.<bias>.TSGF<lead>``
#: (`runfiles.SIESTA_TSGF`, `runfiles.fields_of`).
TS_GF_REUSED = re.compile(r"^\s*Using GF-file\s+'([^']+)'", re.IGNORECASE)

#: SIESTA's own Makov-Payne monopole term (``Src/write_subs.F``):
#: ``siesta: Emadel  = <eV>`` -- zero unless SIESTA applied it (a molecule
#: in a simple, face- or body-centred cubic cell, ``Src/madelung.f``).
EMADEL = re.compile(r"^\s*siesta:\s+Emadel\s*=\s*(\S+)", re.IGNORECASE)

#: THE ORBITAL COUNT (``Src/atomlist.f``): ``initatomlists: Number of atoms,
#: orbitals, and projectors: <na> <no> <nkb>`` -- a lead run's is what the
#: device's file estimate is built on (`engines/transport.md` § 2a.11).
ORBITAL_COUNT = re.compile(
    r"^\s*initatomlists:\s*Number of atoms, orbitals, and projectors:"
    r"\s*(\d+)\s+(\d+)\s+(\d+)", re.IGNORECASE)


def ts_charge_values(text: str) -> List[float]:
    """The numbers on a charge-distribution row: one, or one per spin
    channel (and the total, on the ``[Q]`` row); ``[]`` if any is not one."""
    out: List[float] = []
    for tok in text.split():
        try:
            out.append(float(tok))
        except ValueError:
            return []
    return out


def ts_q_line(line: str) -> Optional[Tuple[str, list]]:
    """One ``ts-q:`` line: ``("names", [D, E1, C1, ..., dQ])`` for the header,
    ``("values", [floats])`` for a row, ``None`` when the line is not one."""
    m = TS_Q_ROW.match(line)
    if not m:
        return None
    toks = m.group(1).split()
    try:
        return "values", [fortran_float(t) for t in toks]
    except ValueError:
        return "names", toks


def ts_q_row(names: Optional[List[str]],
             values: List[float]) -> Optional[Dict[str, Any]]:
    """A ``ts-q:`` row by the header's NAMES -- so a third electrode is a
    third pair of columns and not a reader change -- with the totals apart:
    ``{charges: {D, E1, C1, ...}, dq, qup_minus_qdn}``; ``None`` when the row
    does not pair with the header."""
    if not names or len(names) != len(values):
        return None
    row = dict(zip(names, values))
    dq_name, moment_name = TS_Q_TOTALS
    out: Dict[str, Any] = {}
    dq, moment = row.pop(dq_name, None), row.pop(moment_name, None)
    out["charges"] = row
    if dq is not None:
        out["dq"] = dq
    if moment is not None:
        out["qup_minus_qdn"] = moment
    return out


# ---- TBtrans (the transmission rung) -------------------------------------------
#: ``Util/TS/TBtrans/m_tbt_kpoint.F90`` states the transverse k-points and how
#: they were chosen; ``m_tbt_trik.F90`` the time each spin pass of the loop
#: took -- TBtrans runs its whole loop once per spin channel
#: (``m_tbtrans.F90``), printing ``tbt: Completed in`` and then that pass's
#: currents.
TBT_KPOINTS = re.compile(
    r"^\s*tbt:\s*Number of transport k-points\s*=\s*(\d+)", re.IGNORECASE)
TBT_KMETHOD = re.compile(r"^\s*tbt:\s*Method\s*=\s*(.+?)\.?\s*$",
                         re.IGNORECASE)
TBT_COMPLETED = re.compile(r"^\s*tbt:\s*Completed in\s+(\S+)\s*s",
                           re.IGNORECASE)
#: THE PASSES TBtrans SAYS IT WILL MAKE (``m_tbt_options.F90`` 757-769):
#: ``tbt: Calculate spin UP and DOWN``, one of them --
#: ``tbt: Calculate spin <col 53>=    UP`` -- or ``tbt: Non-polarized
#: Hamiltonian``; one pass of its loop per channel (``m_tbtrans.F90``).
TBT_SPIN = re.compile(
    r"^\s*tbt:\s*(?:Calculate spin\s+(UP and DOWN)\b"
    r"|Calculate spin\s*=\s*(UP|DOWN)\b|(Non-polarized Hamiltonian))",
    re.IGNORECASE)
#: Each pass opens its data file first (``m_tbt_save.F90`` 513, in a build
#: with NetCDF-4): ``tbt: Initializing data file: <label>.TBT_UP.nc`` -- its
#: name carrying the channel's tag, :data:`TBT_CHANNELS`.  Not the
#: projection or self-energy files, which say so.
TBT_DATA_FILE = re.compile(r"^\s*tbt:\s*Initializing data file:\s*(\S+)",
                           re.IGNORECASE)
#: TBtrans's energies (``m_tbt_contour.F90`` 551-564): under
#: ``ts:              >> TBtrans contour <<``, each contour's
#: ``ts:   <part> contour points = N``.  TranSIESTA prints the same words for
#: its own contours (``Src/m_ts_contour_neq.f90``), so only that section's
#: are TBtrans's.
TBT_CONTOUR_BEGIN = re.compile(r"^\s*ts:\s*>>\s*TBtrans contour\s*<<",
                               re.IGNORECASE)
TBT_CONTOUR_POINTS = re.compile(
    r"^\s*ts:\s*\S+\s+contour points\s*=\s*(\d+)", re.IGNORECASE)
#: TBtrans's progress (``m_tbt_trik.F90``): ``tbt: Initial ETA in S s`` once
#: a pass's first k-point and energy are done, then ``tbt: Calculated N %,
#: ETA in S s`` each time another ``TBT.Progress`` per cent of that pass's
#: k-point × energy loop is (``m_tbt_options.F90``, 5 by default) -- its own
#: estimate of the pass's time left, as of that line.
TBT_INITIAL_ETA = re.compile(
    r"^\s*tbt:\s*Initial ETA in\s+(\S+)\s*s", re.IGNORECASE)
TBT_PROGRESS = re.compile(
    r"^\s*tbt:\s*Calculated\s+(\S+)\s*%,\s*ETA in\s+(\S+)\s*s",
    re.IGNORECASE)
#: ``L -> R, V [V] / I [A]: 0.400000     V / 0.309835E-04 A`` and the ``P [W]``
#: line beside it (``m_tbt_save.F90``, one pair per electrode pair per pass):
#: the bias TBtrans itself applied -- the electrodes' chemical-potential
#: difference -- and what flowed.
TBT_CURRENT = re.compile(
    r"^\s*(\S+)\s*->\s*(\S+),\s*V \[V\] / I \[A\]:\s*(\S+)\s*V\s*/\s*(\S+)\s*A",
    re.IGNORECASE)
TBT_POWER = re.compile(
    r"^\s*(\S+)\s*->\s*(\S+),\s*V \[V\] / P \[W\]:\s*(\S+)\s*V\s*/\s*(\S+)\s*W",
    re.IGNORECASE)
#: TBTRANS'S CHANNELS, ``(channel, tag)`` -- the tag a channel's files
#: carry after the label, as the file catalogue names them
#: (`runfiles.TBT_CHANNEL_TAGS`): ``<label>.TBT.nc`` unpolarized,
#: ``<label>.TBT_UP.nc`` / ``<label>.TBT_DN.nc`` for the two channels of a
#: polarized run.
try:
    from ... import runfiles as _rf  # noqa: E402
except ImportError:  # pragma: no cover -- shipped flat beside the job
    import runfiles as _rf  # type: ignore[no-redef]  # noqa: E402
TBT_CHANNELS: Tuple[Tuple[str, str], ...] = tuple(
    _rf.TBT_CHANNEL_TAGS.items())
#: THE SPIN CHANNELS A SIESTA FILE'S SPIN COMPONENTS ARE, by their count, in
#: the family's names (:data:`TBT_CHANNELS`): one, unpolarized; two, up then
#: down -- the columns of an optical call's ``.EPSIMG`` (`Src/optical.F`,
#: ``ispin`` 1..2) and the blocks of an SCF's ``.EIG``.  Asked by both
#: files' readers and by the optical calls' record, of the deck's spin.
CHANNELS_BY_SPIN_COMPONENTS: Dict[int, Tuple[str, ...]] = {
    len(cs): cs for cs in _rf.TBT_SPIN_CHANNELS.values()}


def tbt_channels(line: str) -> Optional[Tuple[str, ...]]:
    """The passes a :data:`TBT_SPIN` line says TBtrans will make, in
    :data:`TBT_CHANNELS`' names and its order -- ``("up", "down")``, one of
    them, or ``("unpolarized",)`` -- or ``None`` when the line is not one."""
    m = TBT_SPIN.match(line)
    if m is None:
        return None
    if m.group(1):
        return _rf.TBT_SPIN_CHANNELS[_rf.SPIN_POLARIZED]
    if m.group(2):
        return ((_rf.CHANNEL_UP,) if m.group(2).upper() == "UP"
                else (_rf.CHANNEL_DOWN,))
    return _rf.TBT_SPIN_CHANNELS[_rf.SPIN_NON_POLARIZED]


def tbt_channel_of(name: str) -> Optional[str]:
    """The channel a TBtrans file's name carries -- its tag between two dots
    (:data:`TBT_CHANNELS`) -- or ``None``."""
    return next((ch for ch, tag in TBT_CHANNELS if f".{tag}." in name), None)


#: THE FERMI LEVEL A SPIN CHANNEL HAS OF ITS OWN -- an SCF row's column
#: (:data:`SCF_COLUMN_KEYS`) for each of the two polarized channels
#: (:data:`CHANNELS_BY_SPIN_COMPONENTS`).  SIESTA prints them only under ``Spin.Fix``, which holds each
#: channel's electron count, so each its own chemical potential; otherwise
#: one ``Ef`` -- the one every channel shares, a polarized run's floating
#: moment included (``Src/write_subs.F``).
_OWN_FERMI = dict(zip(CHANNELS_BY_SPIN_COMPONENTS[2], ("ef_up", "ef_dn")))


def fermi_levels(cycle: Dict[str, Any],
                 channels: Iterable[str]) -> Tuple[Optional[float], ...]:
    """The Fermi level of each spin channel in ``channels``
    (:data:`CHANNELS_BY_SPIN_COMPONENTS`' names), as the SCF row ``cycle``
    states it: a channel's own column where
    SIESTA prints one per channel, else the one level every channel shares;
    ``None`` where the row states neither."""
    return tuple(cycle[own] if (own := _OWN_FERMI.get(ch)) in cycle
                 else cycle.get("ef") for ch in channels)


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.trajectory_log.keys",
                "molbuilder.runfiles",
                "molbuilder.parse.fdf")
