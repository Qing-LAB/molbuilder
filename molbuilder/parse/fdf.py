"""SIESTA's ``.fdf`` format, read back — scalars and blocks, one reader.

**What fdf's keyword rule actually is, and why one reader is worth having.**
fdf matches a keyword case-insensitively AND ignoring ``.``, ``-`` and ``_``,
so ``SystemLabel``, ``system_label``, ``System.Label`` and ``SYSTEMLABEL`` are
one keyword.  :func:`fdf_key` is that rule.

**Why it is HERE.**  The fdf format is SIESTA's, not molbuilder's, so reading
it is `parse/`'s by `model/parse.md` § 1a — the same footing as every other
SIESTA file `parse/` reads.  *(§ 1a's rule
that "a block belongs to its grammar" governs molbuilder's OWN reserved blocks
— provenance, USER-CUSTOM, atom metadata.  A SIESTA keyword is not one of
those.)*
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple, Union

# TWO WAYS, because this reader travels: the SIESTA vibration's finish reads
# the deck with it beside the job (`runwrap.members`), where the
# package is not installed.  Stdlib and its two siblings only.
try:                                        # inside molbuilder
    from ..constants import BOHR_ANGSTROM as _BOHR_ANG
    from ..units import energy_ev, energy_ry, length_ang, temperature_k
except ImportError:                         # beside a job, in mb_vibration.pyz
    from constants import BOHR_ANGSTROM as _BOHR_ANG
    from units import energy_ev, energy_ry, length_ang, temperature_k


#: EVERY word SIESTA accepts for each electronic-state treatment, compared
#: case-blind (SIESTA 5.4.2 ``spin_subs.F90``, ``leqi``) -- what a READER of
#: any SIESTA deck must know, not only the one spelling molbuilder's writer
#: uses (`siesta/layout.SPIN_SPELLING`, among these).  A word outside them
#: stops SIESTA ("Spin: unknown flag"), so a deck carrying one never ran.
#: HERE, not beside the writer, because this reader travels (above).
SPIN_WORDS = {
    "restricted":    ("none", "non-polarized", "non-polarised", "np", "n-p"),
    "unrestricted":  ("polarized", "polarised", "collinear", "colinear", "p"),
    "non-collinear": ("non-collinear", "non-colinear", "nc", "n-c"),
    "spin-orbit":    tuple(f"{w}{tail}"
                           for w in ("spin-orbit", "s-o", "soc", "so")
                           for tail in ("", "+offsite", "+onsite")),
}

#: HOW MANY SPIN COMPONENTS each treatment's Hamiltonian holds -- SIESTA's
#: ``spin%H`` (``spin_subs.F90``), keyed by :data:`SPIN_WORDS`' treatments:
#: what an engine file's size scales with (`transport.gf_files`), and, for
#: a collinear spin, the spin channels an optical calculation writes (one,
#: or up and down); it is handed ``spin%Grid`` -- four for non-collinear
#: and spin-orbit alike -- and stops on it (``Src/optical.F``).
SPIN_COMPONENTS = {"restricted": 1, "unrestricted": 2, "non-collinear": 4,
                   "spin-orbit": 8}


def fdf_key(key: str) -> str:
    """A keyword as fdf matches it: case-blind, and blind to ``.``, ``-``
    and ``_`` -- the key :func:`read_fdf` files every keyword and block
    under."""
    return key.lower().replace(".", "").replace("-", "").replace("_", "")


def read_fdf(text: str, *, spelled_out: Optional[Dict[str, str]] = None,
             repeated: Optional[list] = None
             ) -> Tuple[Dict[str, List[str]], Dict[str, List[List[str]]]]:
    """``(scalars, blocks)`` from fdf text; first occurrence wins.

    ``spelled_out``, when a dict is passed, receives each keyword's and
    block's first spelling by its key (:func:`fdf_key`) -- the words a
    sentence for a person names it by, where the key is what is compared.
    ``repeated``, when a list is passed, receives each later occurrence, in
    the text's order, that libfdf reads past as this does -- ``(is_block, key,
    spelling, value)``, a block's rows or a keyword's tokens."""
    scalars: Dict[str, List[str]] = {}
    blocks: Dict[str, List[List[str]]] = {}
    in_block: Optional[str] = None
    block_word = ""
    rows: List[List[str]] = []
    spelled = spelled_out if spelled_out is not None else {}
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("%block"):
            name, _, included = _block_line(line)
            if included:
                # A BLOCK READ FROM A FILE BESIDE THE DECK (libfdf's
                # ``%block Label < Filename``): its rows are that file's,
                # which text alone cannot give -- a reader of the deck's
                # FILE inlines them first (:func:`read_deck`).  Never
                # swallowed as an empty block: every line after it would
                # be read as its rows, and the deck as holding no atoms.
                raise ValueError(
                    f"block {name} is read from {included}, a file beside "
                    f"the deck: read the deck through read_deck(path), "
                    f"which inlines it")
            in_block, block_word = fdf_key(name), name
            spelled.setdefault(in_block, name)
            rows = []
            continue
        if low.startswith("%endblock"):
            if in_block is not None:
                if in_block in blocks and repeated is not None:
                    repeated.append((True, in_block, block_word, rows))
                blocks.setdefault(in_block, rows)
            in_block = None
            continue
        if in_block is not None:
            rows.append(line.split())
            continue
        toks = line.split()
        if toks:
            key = fdf_key(toks[0])
            if key in scalars and repeated is not None:
                repeated.append((False, key, toks[0], toks[1:]))
            scalars.setdefault(key, toks[1:])
            spelled.setdefault(key, toks[0])
    return scalars, blocks


def _block_line(line: str) -> Tuple[str, str, str]:
    """A ``%block`` line taken apart as libfdf reads it (``fdf_read``):
    ``(label, "<", filename)`` for ``%block Label < Filename``, the file's
    name the token after ``<``; ``(label, "", "")`` for a block whose rows
    follow."""
    spec = line[len("%block"):].strip()
    label, sep, rest = spec.partition("<")
    return label.strip(), sep, (rest.split()[0] if rest.split() else "")


def inline_includes(text: str, *, beside, read=None) -> str:
    """``text`` with every ``%block Label < Filename`` replaced by the block
    as the file beside the deck gives it -- ``%block Label``, the file's
    lines, ``%endblock Label`` -- so one text holds the whole deck, as
    SIESTA reads it (libfdf ``fdf_read``: the included file's lines are the
    block's body).  ``beside`` is the deck's folder; ``read`` reads a path's
    text (a prep's plan, where the file is not on disk yet), the file
    itself by default.  A file that is not there is refused by name."""
    from pathlib import Path
    out: List[str] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if line.lower().startswith("%block"):
            label, _, included = _block_line(line)
            if included:
                path = Path(beside) / included
                try:
                    body = (read(path) if read is not None
                            else path.read_text(encoding="utf-8"))
                except FileNotFoundError:
                    raise ValueError(
                        f"block {label} is read from {included}, which is "
                        f"not beside the deck in {Path(beside)}") from None
                out.append(f"%block {label}")
                out.extend(body.splitlines())
                out.append(f"%endblock {label}")
                continue
        out.append(raw)
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def read_deck(path, *, read=None) -> str:
    """THE TEXT OF THE DECK AT ``path``, whole: its blocks read from files
    beside it inlined (:func:`inline_includes`) -- what every reader of a
    deck's file reads it through, so a deck whose coordinates lie in
    ``coordinates.fdf`` beside it reads as one that holds them.  ``read``
    reads a path's text where the files are a plan's, not yet on disk."""
    from pathlib import Path
    p = Path(path)
    text = (read(p) if read is not None
            else p.read_text(encoding="utf-8-sig", errors="replace"))
    return inline_includes(text, beside=p.parent, read=read)


def _to_float(s) -> Optional[float]:
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _ry(toks: List[str], *, what: str = "an energy",
        source: str = "the deck") -> Optional[float]:
    """A SIESTA energy scalar (``value [unit]``) in Ry.

    NO DEFAULT, because the engine has none.  Measured against the
    shipped libfdf 5.4.2: a physical value with no unit aborts the run
    -- ``fdf_physical: no unit specified for MeshCutoff`` -- so a deck
    carrying one is a deck SIESTA would not have read, and inventing a
    unit for it would put a number nobody wrote into a calculation.
    The unit words are `units.ENERGY_EV`'s; anything else raises.
    """
    if not toks:
        return None
    v = _to_float(toks[0])
    if v is None:
        return None
    return energy_ry(v, toks[1] if len(toks) > 1 else None,
                     what=what, source=source)


@dataclass
class FdfParams:
    kgrid: Optional[Tuple[int, int, int]] = None
    #: The k-grid's offset -- each row's `displ`, as the deck states it.
    kgrid_displacement: Optional[Tuple[float, float, float]] = None
    mesh_cutoff_ry: Optional[float] = None
    energy_shift_ry: Optional[float] = None
    basis_size: Optional[str] = None
    cell_ang: Optional[List[List[float]]] = None      # 3 lattice vectors
    #: The deck's own START positions in Ang, deck order — the frozen
    #: gate's baseline under the § 4.1b citation condition (form A:
    #: start = the deck's coordinates, end = the .XV).  None when the
    #: coordinate block is absent or its format cannot be converted.
    coords_ang: Optional[List[List[float]]] = None
    #: Fermi smearing in K (None when the deck leaves SIESTA's default).
    electronic_temperature_k: Optional[float] = None
    #: XC as the deck SPELLS it -- the verbatim words, for a consumer that
    #: re-emits them: the transport citation's defaults
    #: (`transport/citation_defaults.py`).
    xc_functional: Optional[str] = None
    xc_authors: Optional[str] = None
    #: THE ELECTRONIC STATE THE DECK RAN WITH, in the four items' own words
    #: (`science/chemistry-correctness.md` § 2a) -- what a hand-over carries
    #: into the next calculation (ES7).  SIESTA's defaults answer what the
    #: deck leaves out: no ``NetCharge`` is neutral, no ``Spin`` is
    #: non-polarized.  ``unpaired_electrons`` is ``None`` for a fixed moment
    #: that is not a whole number, which no count can state; both spin items
    #: are ``None`` for a ``Spin`` word SIESTA does not know -- it stops on
    #: one, so that deck never ran and says nothing.
    net_charge: int = 0
    spin_treatment: Optional[str] = "restricted"
    unpaired_electrons: Optional[Union[int, str]] = 0
    #: HOW THE DECK'S SCF CONVERGED -- the mixer and the criteria, in the
    #: catalogue's units -- what a transport calculation citing this run
    #: starts each SCF stage from (`engines/transport.md` § 3.1; TD6, the
    #: user 2026-10-09).  ``None`` where the deck states none: SIESTA's own
    #: default then ran, which a reader does not claim.  The iteration cap
    #: and must-converge are how much compute, not how it converged, and are
    #: not read.
    mixing_weight: Optional[float] = None
    pulay_history: Optional[int] = None
    dm_tolerance: Optional[float] = None
    h_tolerance_ev: Optional[float] = None
    dm_energy_tolerance_ev: Optional[float] = None
    scf_energy_converge: Optional[bool] = None
    #: THE WIDTH AN OPTICAL CALL SPREAD EACH TRANSITION BY, in Ry --
    #: ``Optical.Broaden``, a Gaussian's (`Src/optical.F`); what a Raman
    #: view composes its own width from (`spectra.raman`).  ``None`` where
    #: the deck states none.
    optical_broaden_ry: Optional[float] = None
    #: THE LARGEST GAP AN OPTICAL CALL SUMMED A PAIR OF STATES TO, in Ry --
    #: ``Optical.Energy.Maximum`` (`Src/optical.F`), the run's own cutoff:
    #: what a Raman view's spectra may be cut below (`spectra.raman`,
    #: `engines/vibration-raman.md` § 3).  ``None`` where the deck states none.
    optical_energy_max_ry: Optional[float] = None


#: fdf's words for a logical, compared case-blind -- libfdf's own
#: (``fdf.F90``, ``is_true`` / ``is_false``, SIESTA 5.4.2); any other word
#: stops SIESTA ("unexpected logical value").
FDF_TRUE_WORDS = frozenset({"yes", "true", ".true.", "t", "y"})
FDF_FALSE_WORDS = frozenset({"no", "false", ".false.", "f", "n"})


def fdf_logical(text) -> "Optional[bool]":
    """A logical as SIESTA writes one -- a deck's value or a line it prints
    (``Parallel over k = F``) -- read by fdf's words: ``True``, ``False``, or
    ``None`` for any other word.  THE ONE READING of a printed logical."""
    t = str(text).strip().lower()
    return True if t in FDF_TRUE_WORDS else False if t in FDF_FALSE_WORDS \
        else None


def fdf_true(toks) -> bool:
    """fdf's boolean of a keyword's value tokens -- the one reading every
    reader of a deck's switch asks: a keyword present with no value is
    ``.true.``."""
    return (not toks) or fdf_logical(toks[0]) is True


def _read_state(sc, p: "FdfParams") -> None:
    """The deck's electronic state -- the reverse of the writer's spelling
    (`siesta/layout.SPIN_SPELLING`), read in the four items' own words.

    Reads SIESTA 5's ``Spin <option>`` in any of the words SIESTA accepts
    (:data:`SPIN_WORDS`) and, when it is absent, the retired flags
    SIESTA still honours in its place (``SpinOrbit``, ``NonCollinearSpin``,
    ``SpinPolarized`` -- `spin_subs.F90`'s own order), and otherwise its
    default, non-polarized.  A word SIESTA does not know stops SIESTA, so
    the deck never ran: nothing is claimed for it.  ``Spin.Total`` counts
    only with ``Spin.Fix`` (``read_options.F90``); a polarized run without
    it let the moment float.
    """
    if sc.get("netcharge"):
        v = _to_float(sc["netcharge"][0])
        if v is not None:
            p.net_charge = int(round(v))
    if sc.get("spin"):
        word = sc["spin"][0].lower()
        p.spin_treatment = next((t for t, ws in SPIN_WORDS.items()
                                 if word in ws), None)
    elif "spinorbit" in sc and fdf_true(sc["spinorbit"]):
        p.spin_treatment = "spin-orbit"
    elif "noncollinearspin" in sc and fdf_true(sc["noncollinearspin"]):
        p.spin_treatment = "non-collinear"
    elif "spinpolarized" in sc and fdf_true(sc["spinpolarized"]):
        p.spin_treatment = "unrestricted"
    if p.spin_treatment is None:
        p.unpaired_electrons = None
    elif p.spin_treatment == "restricted":
        p.unpaired_electrons = 0
    elif p.spin_treatment != "unrestricted" or not (
            "spinfix" in sc and fdf_true(sc["spinfix"])):
        p.unpaired_electrons = "free"
    else:
        total = _to_float((sc.get("spintotal") or ["0"])[0])
        p.unpaired_electrons = (int(total) if total is not None
                                and float(total) == int(total) else None)


def _read_scf(sc, p: "FdfParams", source: str) -> None:
    """The deck's SCF mixer and criteria, by the keywords SIESTA 5.4.2 reads
    (``SCF.Mixer.Weight``, ``SCF.Mixer.History``, ``DM.Tolerance``,
    ``SCF.H.Tolerance``, ``DM.EnergyTolerance``, ``SCF.FreeE.Converge``) --
    the ones molbuilder's writer spells, each item's ``engine_key``.
    ``SCF.H.Tolerance`` and ``DM.EnergyTolerance`` are physical values: their
    unit is required, as SIESTA requires it, and read in eV, the catalogue's
    unit."""
    if sc.get("scfmixerweight"):
        p.mixing_weight = _to_float(sc["scfmixerweight"][0])
    if sc.get("scfmixerhistory"):
        v = _to_float(sc["scfmixerhistory"][0])
        p.pulay_history = int(v) if v is not None and v == int(v) else None
    if sc.get("dmtolerance"):
        p.dm_tolerance = _to_float(sc["dmtolerance"][0])
    toks = sc.get("scfhtolerance")
    if toks:
        v = _to_float(toks[0])
        if v is not None:
            p.h_tolerance_ev = energy_ev(
                v, toks[1] if len(toks) > 1 else None,
                what="SCF.H.Tolerance", source=source)
    toks = sc.get("dmenergytolerance")
    if toks:
        v = _to_float(toks[0])
        if v is not None:
            p.dm_energy_tolerance_ev = energy_ev(
                v, toks[1] if len(toks) > 1 else None,
                what="DM.EnergyTolerance", source=source)
    if "scffreeeconverge" in sc:
        p.scf_energy_converge = fdf_true(sc["scffreeeconverge"])


#: THE KEYWORDS A DECK'S GEOMETRY IS WRITTEN WITH, by their keys -- what
#: :func:`parse_fdf_params` reads into :attr:`FdfParams.coords_ang` and
#: :attr:`FdfParams.cell_ang`, in Å whatever format and units the deck wrote
#: them in; each atom's species is :func:`deck_atoms`'.
GEOMETRY_KEYS = frozenset({"atomiccoordinatesandatomicspecies",
                           "atomiccoordinatesformat", "latticevectors",
                           "latticeconstant"})


def parse_fdf_params(text: str, *, source: str = "the deck") -> FdfParams:
    sc, bl = read_fdf(text)
    p = FdfParams()

    if "kgridmonkhorstpack" in bl and len(bl["kgridmonkhorstpack"]) >= 3:
        try:
            rows = bl["kgridmonkhorstpack"][:3]
            p.kgrid = tuple(int(float(rows[i][i])) for i in range(3))
            # ...AND ITS OFFSET: each row's fourth value, SIESTA's `displ`,
            # optional and 0 when absent (`kpoint_t.F90`), so a cited run's
            # offset reaches the template beside its grid
            # (`engines/siesta.md` § 6.1).
            p.kgrid_displacement = tuple(
                float(rows[i][3]) if len(rows[i]) > 3 else 0.0
                for i in range(3))
        except (ValueError, IndexError):
            pass

    if "meshcutoff" in sc:
        p.mesh_cutoff_ry = _ry(sc["meshcutoff"], what="MeshCutoff", source=source)
    if "paoenergyshift" in sc:
        p.energy_shift_ry = _ry(sc["paoenergyshift"],
                                what="PAO.EnergyShift",
                                source=source)
    if "paobasissize" in sc:
        p.basis_size = sc["paobasissize"][0] if sc["paobasissize"] else None
    if "opticalbroaden" in sc:
        p.optical_broaden_ry = _ry(sc["opticalbroaden"],
                                   what="Optical.Broaden", source=source)
    if "opticalenergymaximum" in sc:
        p.optical_energy_max_ry = _ry(sc["opticalenergymaximum"],
                                      what="Optical.Energy.Maximum",
                                      source=source)

    # ElectronicTemperature is an energy-OR-temperature scalar; SIESTA
    # means the same physics by either, so `units.TEMPERATURE_K` carries
    # both vocabularies and the energy words convert through k_B.  A bare
    # value is K, which is fdf's rule.
    if "electronictemperature" in sc and sc["electronictemperature"]:
        toks = sc["electronictemperature"]
        v = _to_float(toks[0])
        if v is not None:
            # NO DEFAULT.  SIESTA tags `K` as an ENERGY word and takes
            # this keyword's default unit from its own caller, which is
            # not recoverable from the shipped binary -- so a bare value
            # is left unanswered rather than read as one guess or the
            # other, which differ by 1.6e5.  Every deck in `projects/`
            # writes the unit.
            if len(toks) > 1:
                p.electronic_temperature_k = temperature_k(
                    v, toks[1], what="ElectronicTemperature",
                    source=source)

    if sc.get("xcfunctional"):
        p.xc_functional = sc["xcfunctional"][0]
    if sc.get("xcauthors"):
        p.xc_authors = sc["xcauthors"][0]

    _read_state(sc, p)
    _read_scf(sc, p, source)

    # ----- geometry: the cell and the coordinates -----
    lat_const = 1.0
    if "latticeconstant" in sc and sc["latticeconstant"]:
        v = _to_float(sc["latticeconstant"][0])
        if v is not None:
            # Same rule: bare aborts SIESTA, so there is no default to
            # honour.  An ABSENT LatticeConstant is different and IS
            # defaulted -- to 1 Ang, which is what `lat_const` already
            # holds, measured against the binary.
            lat_const = length_ang(
                v, (sc["latticeconstant"][1]
                    if len(sc["latticeconstant"]) > 1 else None),
                what="LatticeConstant", source=source)
    if "latticevectors" in bl and len(bl["latticevectors"]) >= 3:
        try:
            vecs = [[lat_const * float(x) for x in row[:3]]
                    for row in bl["latticevectors"][:3]]
            p.cell_ang = vecs
        except (ValueError, IndexError):
            pass

    coords = bl.get("atomiccoordinatesandatomicspecies")
    if coords:
        # SIESTA's own default, measured: omit the keyword and it reports
        # "Cartesian coordinates / (in Bohr units)".
        fmt = (sc.get("atomiccoordinatesformat")
               or ["notscaledcartesianbohr"])[0].lower()
        # Full positions in Ang (the frozen gate's baseline).  Three
        # convertible formats; fractional needs the cell.  A format this
        # cannot convert leaves coords_ang None — callers say so rather
        # than guessing.
        xyz: List[List[float]] = []
        for row in coords:
            if len(row) < 3:
                xyz = []
                break
            v = [_to_float(row[0]), _to_float(row[1]), _to_float(row[2])]
            if any(x is None for x in v):
                xyz = []
                break
            xyz.append(v)          # type: ignore[arg-type]
        if xyz:
            if fmt.startswith(("frac", "scaledbylatticevectors")):
                if p.cell_ang:
                    c = p.cell_ang
                    xyz = [[sum(f[k] * c[k][d] for k in range(3))
                            for d in range(3)] for f in xyz]
                else:
                    xyz = []
            elif fmt.startswith(("bohr", "notscaledcartesianbohr")):
                xyz = [[x * _BOHR_ANG for x in f] for f in xyz]
            elif not fmt.startswith(("ang", "notscaledcartesianang")):
                xyz = []           # an unknown format is not guessed at
        if xyz:
            p.coords_ang = xyz
    return p


def system_label(text: str) -> Optional[str]:
    """The deck's ``SystemLabel``, or ``None`` when it states none.

    **The one spelling-correct reader of this keyword.**  SIESTA names its
    output and warm-restart files from it, which is what its reader -- the
    SIESTA vibration reader (`spectra/siesta_vibration.py`) -- needs.
    Through :func:`read_fdf`, so fdf's real matching rule applies:
    ``SystemLabel``, ``system_label`` and ``System.Label`` are one keyword,
    which a regex anchored on the literal word is not.

    **A surrounding pair of quotes is stripped, because SIESTA strips it.**
    ``SystemLabel "foo"`` is legal fdf and the engine then writes ``foo.DM``,
    so a reader that returned ``"foo"`` would look for files that do not
    exist.  molbuilder never emits a
    quoted label (`config/siesta.py::_validate_basename` refuses anything
    outside ``[A-Za-z0-9_-]+`` before it can reach a deck), so this only ever
    matters for a hand-edited deck -- which is exactly when a reader must
    agree with the engine rather than with the generator.

    Stripped HERE and not in :func:`read_fdf`, which returns values as
    written: its four other consumers read numbers and enumerations, and
    widening the parser for one string field would change all of them in a
    commit about something else.
    """
    got = read_fdf(text)[0].get("systemlabel")
    if not got:
        return None
    val = got[0]
    if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
        val = val[1:-1]
    return val or None


@dataclass(frozen=True)
class DeckAtoms:
    """The atoms a SIESTA deck writes, IN THE ORDER IT LISTS THEM -- the
    engine's (:func:`deck_atoms`): each one's atomic number and species
    label -- and the species it defines, in its ``ChemicalSpeciesLabel``
    order, each label with the index a coordinate row names it by
    (``species``; ``dict(atoms.species)`` the label's index).  Where the
    atoms stand is :attr:`FdfParams.coords_ang`, the one reading of the
    coordinate block's format."""
    atomic_numbers: Tuple[int, ...]
    labels: Tuple[str, ...]
    species: Tuple[Tuple[str, int], ...]


def deck_atoms(text: str) -> DeckAtoms:
    """THE ATOMS A DECK LISTS, BY THEIR SPECIES: each row of
    ``AtomicCoordinatesAndAtomicSpecies`` names, by its species index, a
    ``(Z, label)`` pair in ``ChemicalSpeciesLabel``, read through
    :func:`read_fdf` -- what a reader of a deck asks for its atoms and its
    species.  Asked by the SIESTA vibration's finish beside a job (its
    atoms; the species a call's coordinates and the result's citation name,
    read once per deck) and by every reader of what a deck wrote.  Raises
    ``ValueError`` when an atom names a species the deck does not define --
    the first; the settings gate's check of a deck being written names
    every such index (`siesta.layout.check_rules`)."""
    blocks = read_fdf(text)[1]
    rows = [row for row in blocks.get(fdf_key("ChemicalSpeciesLabel")) or ()
            if len(row) >= 3]
    species = {int(row[0]): (int(row[1]), row[2]) for row in rows}
    atoms = blocks.get(fdf_key("AtomicCoordinatesAndAtomicSpecies")) or ()
    try:
        picked = [species[int(r[3])] for r in atoms]
    except (KeyError, IndexError, ValueError):
        raise ValueError("an atom names a species ChemicalSpeciesLabel does "
                         "not define") from None
    return DeckAtoms(atomic_numbers=tuple(z for z, _ in picked),
                     labels=tuple(lab for _, lab in picked),
                     species=tuple((str(row[2]), int(row[0])) for row in rows))


#: THE FDF AS A KEYWORD READER -- what SIESTA's engine record names
#: (``keyword_reader``, `execution/architecture.md` § 3.3), so a reader of
#: an engine's keyword deck asks the record, never assumes this format:
#: ``key`` the keyword rule, ``true`` a switch's words, ``read`` a text's
#: ``(scalars, blocks)``, ``read_deck`` the deck with its includes.
KEYWORDS = SimpleNamespace(key=fdf_key, true=fdf_true, read=read_fdf,
                           read_deck=read_deck)



#: WHAT TRAVELS WITH THIS READER beside the job (`runwrap.bundle_members`):
#: the units a value converts in.
TRAVELS_WITH = ("molbuilder.constants",
                "molbuilder.units")

__all__ = ["DeckAtoms", "FdfParams", "FDF_TRUE_WORDS", "FDF_FALSE_WORDS",
           "fdf_logical",
           "GEOMETRY_KEYS", "KEYWORDS", "deck_atoms", "fdf_key", "fdf_true",
           "read_fdf", "inline_includes", "read_deck", "parse_fdf_params",
           "system_label"]
