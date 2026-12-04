"""Cross-engine chemistry helpers.

L1 module shared by SIESTA + PySCF + Spectra emitters and the
validation pass: a small library of inferences that work on a bare
``Structure`` (no explicit bond orders required) using heavy-atom
adjacency.

Its public surface -- the charge and spin facts, the hydrogens, and the
builders' shared steps (the tools they import, the one embedding and the
one conversion of a built molecule, the atoms they add, the checks' radii)
-- is listed once, in `model/chemistry.md` § 4.  The DECISION -- which
charge and spin a calculation runs with -- is `electronic_state.py`'s
(science/chemistry-correctness.md § 2a).

The chemistry rule encoded in the phosphate helpers is the standard
interpretation: one P=O double bond, the other oxygens single-bonded
to H, R-O-, or O- depending on protonation.  "Non-bridging" is
inferred purely from heavy-atom adjacency (only P as a heavy
neighbour).  Other charged groups (carboxylates, protonated amines,
quaternary ammonium nitrogens) are NOT counted.
"""

from __future__ import annotations


import math
from dataclasses import dataclass
from typing import (Dict, Iterable, List, NamedTuple, Optional, Tuple)

import numpy as np

from .cell import nearest_image
from .structure import Structure, split_species_label


class BackendUnavailable(RuntimeError):
    """What a build needs is not here: a tool this install lacks -- a
    nucleic-acid backend (`builders.backends.BACKENDS`), a Python package a
    builder imports (:data:`TOOLS`), the hydrogen engines -- or PubChem out
    of reach.  The one type every builder raises for it
    (`engines/builders.md` § 1); ``missing`` names it, when one is the
    answer, for a surface that acts on it -- the Build page answers this as
    advice, not as a server fault (`web-api.md` § 1) -- and ``env`` the env
    that holds it, where the words cannot name the command that installs it
    (``"host"``, the host env's packages, from here, below the env
    framework): the build door adds it (`builders.backends.install_command`).

    DEFINED HERE, the lowest layer that raises it (`chemistry` is L1,
    `architecture.md` § 3): `builders/` (L2) raises it for its backends and
    reaches it downward, and :func:`add_hydrogens` raises it for its engines.
    """

    def __init__(self, message: str, *, missing: Optional[str] = None,
                 env: Optional[str] = None):
        super().__init__(message)
        self.missing = missing
        self.env = env


class BuildRefused(ValueError):
    """What was asked of a builder cannot be built -- a letter its grammar
    does not take, a form no nucleic acid is built in, a Z-form sequence
    3DNA does not build, a name PubChem does not know -- said in the
    builder's own words (`engines/builders.md` § 1).  The one type every
    builder refuses with, so every surface says it one way: the build route
    as a bad request (it is a ``ValueError``), the command line in one line
    (`cli.main`'s door) -- and a fault of ours, which is none of these, is
    never mistaken for it.  Defined here beside :class:`BackendUnavailable`,
    the lowest layer the builders share."""


@dataclass(frozen=True)
class Tool:
    """A Python package a builder imports: the name a person knows it by,
    and the module that proves it is here."""
    name: str
    module: str


#: THE TOOLS A BUILDER IMPORTS, by the ``missing`` name a surface acts on
#: (`engines/builders.md` § 1): one home for each one's words, read by
#: :func:`require` and by every message naming one.  How a tool is installed
#: is the host env's recipe's, never repeated here (`envs/host-env.txt`,
#: "one list, written here and nowhere else"), and so is how a command is
#: spelled (`envs.hints`, which this module, below it, cannot reach): every
#: message says the tool is one of the host env's packages
#: (:data:`INSTALL_TOOLS`), raised with ``env="host"``, and the build door,
#: above, adds the env framework's command that installs it
#: (`builders.backends.install_command`).
TOOLS = {
    "rdkit": Tool("RDKit", "rdkit.Chem"),
    "openbabel": Tool("OpenBabel", "openbabel.openbabel"),
    "peptidebuilder": Tool("PeptideBuilder", "PeptideBuilder"),
    "pubchempy": Tool("PubChemPy", "pubchempy"),
}

#: HOW ANY OF :data:`TOOLS` IS INSTALLED, in words: one of the host env's
#: packages, which the env framework's repair installs
#: (`ops/env-framework.md` § 7).
INSTALL_TOOLS = "it is one of the host env's packages"


def require(missing: str, *, needed_for: str, module: Optional[str] = None):
    """The tool :data:`TOOLS` names ``missing``, imported -- its own module,
    or ``module`` of it -- or :class:`BackendUnavailable` naming it, what it
    is ``needed_for`` and how it is installed (:data:`INSTALL_TOOLS`): THE
    one door for a Python package a builder needs (`engines/builders.md`
    § 1)."""
    import importlib
    try:
        return importlib.import_module(module or TOOLS[missing].module)
    except ImportError as exc:
        raise BackendUnavailable(
            f"{needed_for} needs {TOOLS[missing].name}, which this install "
            f"lacks: {INSTALL_TOOLS}.",
            missing=missing, env="host") from exc


#: THE ETKDG SEED every RDKit embedding takes -- a SMILES's and an RDKit
#: nucleic acid's -- pinned for reproducibility.
ETKDG_SEED = 0xF00D


def embed_conformer(mol, seed: int = ETKDG_SEED) -> bool:
    """Embed a 3-D conformer in the RDKit molecule ``mol`` -- ETKDGv3, then a
    random-coordinates retry -- THE one embedding recipe, a SMILES's and an
    RDKit nucleic acid's.  True iff a conformer was embedded.  An RDKit
    molecule in hand is RDKit installed: its caller asked for it already
    (:func:`require`)."""
    from rdkit.Chem import AllChem
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != -1:
        return True
    params.useRandomCoords = True
    return AllChem.EmbedMolecule(mol, params) != -1


def molecules_to_structure(elements, positions, molecules, *, pdb=None,
                           title: Optional[str] = None) -> Structure:
    """An embedded molecule as a :class:`Structure` -- THE one conversion,
    an RDKit build's (:func:`rdkit_to_structure`) and an OpenBabel one's
    (`smiles._openbabel_build`): each atom its PDB record where the engine
    carries one (``pdb[i]``: name, residue number, residue name, chain -- a
    nucleotide's), else its element and number (``C1``) in residue ``MOL``
    of chain ``A``, one residue for each molecule (``molecules``: each one's
    atom indices, from 0, the engine's own split of its bonds) -- so a
    SMILES's several molecules are told apart (`engines/builders.md` § 6)."""
    from .engine_atom_index import pdb_numbering
    molecule_of = {i: k for k, atoms in enumerate(molecules) for i in atoms}
    names, rids, rnames, chains = [], [], [], []
    for i, (element, record) in enumerate(
            zip(elements, pdb or [None] * len(elements))):
        name, rid, rname, chain = record or ("", 0, "", "")
        names.append(name or f"{element}{pdb_numbering(i)}")
        rids.append(rid or molecule_of[i] + 1)
        rnames.append(rname or "MOL")
        chains.append(chain or "A")
    return Structure(elements=list(elements),
                     positions=np.asarray(positions, dtype=float),
                     atom_names=names, residue_ids=rids, residue_names=rnames,
                     chain_ids=chains, title=title or "")


def rdkit_to_structure(mol, *, title: Optional[str] = None) -> Structure:
    """An RDKit molecule's embedded conformer as a :class:`Structure`, by
    :func:`molecules_to_structure`: RDKit's own split into molecules
    (``GetMolFrags``) and each atom's PDB record where it carries one."""
    from rdkit import Chem
    conf = mol.GetConformer()
    atoms = list(mol.GetAtoms())

    def record(atom):
        info = atom.GetPDBResidueInfo()
        return ((info.GetName().strip(), info.GetResidueNumber(),
                 info.GetResidueName().strip(), info.GetChainId().strip())
                if info else None)
    return molecules_to_structure(
        [atom.GetSymbol() for atom in atoms],
        [[p.x, p.y, p.z] for p in map(conf.GetAtomPosition,
                                      range(len(atoms)))],
        Chem.GetMolFrags(mol), pdb=[record(atom) for atom in atoms],
        title=title)


# --------------------------------------------------------------------- #
#  The periodic table, Z-indexed                                        #
# --------------------------------------------------------------------- #
#
# ONE home, here: SIESTA's outputs (``parse/engines/siesta_mdnc.py``,
# ``parse/coords/siesta_xv.py``) store ``iza`` (atomic numbers), never
# symbols, so a reader must name the elements itself.
#
# ``chemistry`` is the right layer for it: it imports only
# ``structure``, so nothing gains a dependency by reaching for this.
#
# Index IS the atomic number -- position 0 is the placeholder that
# makes that true.
PERIODIC_TABLE: List[str] = [
    "",
    "H", "He",
    "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
    "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra",
    "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr",
]

def symbol_for_z(z: int) -> str:
    """The element symbol for atomic number *z*.

    Raises rather than returning a placeholder: a Z this table does not
    cover means the file names an element molbuilder cannot represent,
    and a silent ``"X"`` would flow into a Structure and be drawn,
    measured and written out as if it were real.
    """
    if not isinstance(z, (int, np.integer)) or z < 1 or z >= len(PERIODIC_TABLE):
        raise ValueError(
            f"atomic number {z!r} is outside the table this build carries "
            f"(1..{len(PERIODIC_TABLE) - 1}).  A file naming it describes an "
            f"element molbuilder has no symbol for; extend PERIODIC_TABLE "
            f"rather than letting an unnamed atom through.")
    return PERIODIC_TABLE[int(z)]


# Charged amino-acid side chains at physiological pH (7.4).  Used by
# `expected_pH7_peptide_charge()` to estimate the net charge of a
# peptide for the validator's "you built a neutral peptide but it
# would be charged at pH 7" hint.
#
# Histidine is intentionally skipped: pKa ~6 means it's roughly half-
# protonated at pH 7, and its protonation state is sequence- and
# environment-dependent (usually neutral N-tau-H tautomer in
# proteins).  Cys and Tyr have side-chain pKa > 8, so they're
# neutral at pH 7 -- not counted.
_CHARGED_RESIDUES_PH7 = {
    "ASP": -1, "GLU": -1,                       # acidic
    "LYS":  1, "ARG":  1,                       # basic
    # The methylated lysines stay cationic: the mono- and dimethyl amines
    # protonated as lysine's is, the trimethyl a quaternary ammonium, +1 at
    # any pH (`model/chemistry.md` § 1).
    "MLZ":  1, "MLY":  1, "M3L":  1,
    # The phosphorylated residues, each a phosphate monoester whose second
    # proton leaves near pH 5.8-6: -2 at pH 7.4.
    "SEP": -2, "TPO": -2, "PTR": -2,
}


# Open-shell transition metals + lanthanides.  Their ground-state
# configurations have unpaired electrons in d (or f) shells in every
# common oxidation state, so running them through a closed-shell
# (restricted) SCF typically converges to a fictitious state with
# garbage forces.  A blank spin on a structure holding one is decided
# unrestricted, at the metal's usual count (`electronic_state.recommend`),
# and a stated restricted is warned (ES9, `science/chemistry-correctness.md`
# § 2a).
#
# Source: ground-state electron configurations from NIST atomic
# spectra database.
#
# Three physical categories:
#
#   1. OPEN_D_TRANSITION_METALS — incomplete d-shell in the atomic
#      ground state AND extended phases.  Stoner criterion satisfied
#      for the 3d ferromagnets; itinerant moments for the 4d / 5d
#      analogues.  Open-shell DFT is the default expectation.
#
#   2. NOBLE_METALS_S1 — Cu, Ag, Au.  Atomic ground state is
#      nd¹⁰ (n+1)s¹ — single unpaired s electron — but in any
#      extended metallic context (cluster ≥ 4 atoms, surface, bulk,
#      junction) the s-band delocalizes and the system is closed-
#      shell singlet for even total electron count.  Stoner criterion
#      fails for noble metals: I·N(E_F) < 1, no spontaneous magnetism
#      in bulk.  Standard treatment for Au transport junctions is
#      spin-restricted DFT.
#      Refs:
#        * Taylor, Brandbyge, Stokbro, PRB 63 (2001) 245407 — the
#          original TranSIESTA Au-BDT-Au paper, spin-restricted.
#        * Ke, Baranger, Yang, JCP 122 (2005) 074704 — Au-BDT-Au NEGF.
#        * Verzijl, Thijssen, JPCC 116 (2012) 24811 — DFT+Σ Au-
#          alkanedithiol-Au benchmark, spin-restricted.
#        * Marder, "Condensed Matter Physics" Ch. 17 — Stoner
#          criterion derivation; Cu/Ag/Au listed as non-magnetic.
#      When open-shell IS the right call for noble-metal systems:
#      sub-4-atom clusters (shell-closing incomplete; Au_2 / Au_4),
#      single Au atom on insulator (Au/CeO2, Au/MgO catalysis lit.),
#      Au with magnetic 3d co-adsorbate (Au-Co, Au-Fe alloys), or
#      explicit Kondo / spin-orbit studies.  Users in those regimes
#      override via the form.
#
#   3. CLOSED_D10_METALS — Zn, Cd, Hg (always nd¹⁰ (n+1)s² in
#      common oxidation states) PLUS Pd (4d¹⁰ 5s⁰ atomic ground state
#      per NIST) AND Pt (5d⁹ 6s¹ atom but 5d¹⁰-like in metallic
#      bonding; same logic as the noble metals but conventionally
#      treated as closed-shell in catalysis surface DFT).
OPEN_D_TRANSITION_METALS = frozenset({
    # First-row 3d (incomplete d-shell)
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni",
    # Second-row 4d (Pd excluded — closed-shell atomic ground state)
    "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh",
    # Third-row 5d (Pt + Au excluded — handled below)
    "Hf", "Ta", "W",  "Re", "Os", "Ir",
    # Lanthanides (4f incomplete)
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    # Common actinides
    "Ac", "Th", "Pa", "U", "Np", "Pu",
})

NOBLE_METALS_S1 = frozenset({"Cu", "Ag", "Au"})

CLOSED_D10_METALS = frozenset({
    "Zn", "Cd", "Hg",          # ns² nd¹⁰ — always closed-shell
    "Pd",                       # 4d¹⁰ 5s⁰ atomic ground state (NIST)
    "Pt",                       # 5d⁹ 6s¹ atom; metallic Pt is
                                # conventionally closed-shell in surface
                                # DFT.  Catalysis lit. treats Pt(111)
                                # as RKS unless studying magnetism.
})

#: THE NON-METALS, with the metalloids molecules are built from -- the heavy
#: atoms an organic molecule's hydrogens are counted against.  The H/heavy
#: note's reference range is organic molecules', so a metal's atoms -- a gold
#: lead, a junction's electrodes -- are no part of its count
#: (`science/overview.md` § 4; 2026-10-13, a lead read 0/75).  What a metal
#: is, too, wherever a rule asks: an element outside this set -- the metal a
#: phosphate oxygen touches (:func:`phosphate_oxygens_on_a_metal`) and the
#: partial charges' metal bonds (:func:`estimate_partial_charges`).
NONMETALS = frozenset({
    "H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl", "Ar",
    "Ge", "As", "Se", "Br", "Kr", "Sb", "Te", "I", "Xe", "At", "Rn",
})

def resolve_element(label: str) -> str:
    """The element a species LABEL names.

    **A species label is the user's; the element is ours to derive.**
    SIESTA's ``%block ChemicalSpeciesLabel`` is ``index Z label`` and PySCF
    takes labelled atoms, so ``Au1`` / ``Au2`` -- two gold species carrying
    different basis or pseudopotential -- is ordinary input, not a typo.  We
    do not police the name.  What has to be right is the Z beside it, and
    that is what this resolves.

    **Explicit, not clever: the name is looked up VERBATIM.**  Split a
    trailing index off the label, then use what is left as the key exactly
    as written:

        ``Au1`` -> ``Au`` + index 1 -> found
        ``Au``  -> ``Au``           -> found
        ``au``  -> ``au``           -> KeyError
        ``FE``  -> ``FE``           -> KeyError

    No case correction (user ruling, 2026-09-09: *"there are so many
    misdetections associated with this"*).  Case-folding a two-letter symbol
    is how ``CA`` becomes calcium and ``CO`` becomes cobalt, and the guesses
    that follow are unfixable because nothing records that a guess happened.
    A label we cannot look up is a question for the user, not something to
    resolve on their behalf.

    This costs nothing on file input, because **the format readers have
    already decoded**: ``from_xyz`` is ``ase.io.read``, whose
    ``get_chemical_symbols()`` is canonical, and the PDB reader decodes
    columns 77-78, whose convention IS uppercase (``MG``, ``NA``, ``CL``).
    Decoding a format is not correcting a user.  What reaches here
    un-canonical is what a person typed: a UI field, or a species label they
    chose -- and there an error naming the label is the useful answer.

    Raises KeyError naming the label when the name is not an element.  **An
    element denotes Z >= 1**: ASE's table also lists ``X``, its dummy atom at
    Z = 0, which is a placeholder and not an element -- in an engine input it
    is a ghost species.

    **Callers emitting an engine input MUST let that propagate.**  A species
    with no element is not something a calculation can run, and the
    alternative -- quietly writing ``Z=0`` into ``ChemicalSpeciesLabel`` --
    is the defect this function exists to end.

    NOT for PDB atom names or residue names.  ``CA`` is an alpha carbon in
    the atom-name namespace and calcium in this one; the two share strings
    and share nothing else.  Those namespaces are carried verbatim
    (``Structure.atom_names``, ``Structure.residue_names``) and never
    reach this door.
    """
    from ase.data import atomic_numbers as _Z
    name, _index = split_species_label(label)
    if _Z.get(name, 0) >= 1:
        return name
    hint = (f"  Did you mean {name.capitalize()!r}?  Case is not corrected -- "
            f"folding two letters is how 'CA' becomes calcium."
            if name.capitalize() in _Z else "")
    origin = (f" (from species label {label!r})"
              if name != str(label).strip() else "")
    if name in _Z:
        raise KeyError(
            f"{name!r}{origin} is ASE's dummy atom (Z = 0), not an element: "
            f"a calculation needs the element behind every atom.")
    raise KeyError(f"unknown element symbol {name!r}{origin}.{hint}")


def is_atom(label: str, symbol: str) -> bool:
    """Is this species label an atom of ``symbol``?

    **The one way to ask.**  ``el == "P"`` is the wrong question the moment a
    user labels a species: ``Au1`` is gold, and a bare ``==`` says it is not.
    Comparing labels also invites the fold this module refuses -- once you
    write ``el.capitalize() == sym`` you have made ``CA`` calcium again.

        is_atom("Au1", "Au")  -> True
        is_atom("Au",  "Au")  -> True
        is_atom("au",  "Au")  -> False    (a name we cannot look up)
        is_atom("Xx",  "Au")  -> False

    ``symbol`` is an element symbol, not a label: asking whether an atom is
    ``"Au1"`` is asking about the user's naming, which is not a question this
    module answers.  A label that names no element is simply not that atom --
    ``validation.chemistry.check_species_labels`` is what reports it.
    """
    try:
        return resolve_element(label) == symbol
    except KeyError:
        return False


def atomic_number(label: str) -> int:
    """Z for a species label.  :func:`resolve_element`, then one lookup.

    The number every engine input needs beside the label the user chose.
    """
    from ase.data import atomic_numbers as _Z
    return int(_Z[resolve_element(label)])


#: Group VI (chalcogens) and group VII (halogens).  Hydrogen is written
#: BEFORE these and after everything else -- H2O, HF, HCl, H2S against
#: B2H6, SiH4, NH3 -- which is the electronegativity ordering chemical
#: formulae have always used.  `model/chemistry.md` § 3a.
_H_GOES_FIRST_WITH = frozenset(("O", "S", "Se", "Te", "Po",      # VI
                                "F", "Cl", "Br", "I", "At"))     # VII


def species_order(elements: "Iterable[str]",
                  override: "Optional[Iterable[str]]" = None) -> List[str]:
    """**THE ONE ENTRY** for "which species, in what order".

    Every emitter, every pseudopotential copy, every list of a structure's
    species asks THIS.  Nothing re-derives it: the order fixes each
    element's index in ``%block ChemicalSpeciesLabel``, that index fixes the
    orbital ordering inside ``.DM`` and ``.TSHS``, and two answers to one
    question is how files stop being readable by the next stage
    (`engines/transport.md` § 2a.13).

    *override* is the person's own answer -- the ``species_order`` catalogue
    row.  Non-empty, it is honoured VERBATIM and the rule below does not
    run; an override that omits a species the structure uses is refused
    HERE, naming it, before any deck exists -- a ``ValueError``.  Resolving
    the override here rather than at each call site is the point.

    THE DEFAULT, when nobody has said otherwise.

    THE ONE RULE, every engine (`model/chemistry.md` § 3a, decided
    2026-09-23).  The order fixes each element's index in
    ``%block ChemicalSpeciesLabel``, and that index fixes the orbital
    ordering inside SIESTA's ``.DM`` and ``.TSHS`` -- two runs that order
    species differently write files the next stage cannot read correctly
    (`engines/transport.md` § 2a.13).

    Start from atomic number, then place hydrogen the way a chemist writes
    it.  Three cases, in this order:

    1. **Carbon present** -> carbon first, then hydrogen, then the rest.
       This is the organic convention and it WINS outright: methanol is
       CH4O and acetic acid C2H4O2, never HC...
    2. **No carbon, but a group VI or VII element present** -> hydrogen
       FIRST, where its atomic number already puts it.  H2O, HF, HCl, H2S,
       and HNO3 -- hydrogen is the electropositive partner and is written
       first.
    3. **Neither** -> hydrogen goes LAST of the light elements, immediately
       after its anchor: nitrogen if present, else the lowest-Z species that
       is not hydrogen.  NH3, B2H6, SiH4.

    Ties inside the atomic-number sort keep first-seen order, so ``Au1`` and
    ``Au2`` stay distinct and stay as the file listed them.  Matching is on
    the ELEMENT a label names, never the label text, so ``H1``/``H2`` are
    both hydrogen and move together -- and they land after the LAST anchor
    label, because hydrogen belongs after the carbons as a group rather than
    between ``C1`` and ``C2``.

        {Au,C,H,S} -> C, H, S, Au        {H,O}   -> H, O
        {C,H,N,O}  -> C, H, N, O         {H,N,O} -> H, N, O
        {H,N}      -> N, H               {B,H}   -> B, H

    A person's ``species_order`` overrides this entirely; this is the
    default beneath it.
    """
    if override:
        order = list(override)
        missing = [s for s in dict.fromkeys(elements) if s not in order]
        if missing:
            raise ValueError(
                f"species_order does not list {', '.join(missing)}, which "
                f"this structure contains.  The order is honoured verbatim, "
                f"so every species has to appear in it -- or leave it unset "
                f"and the default rule orders them")
        return order
    seen: List[str] = []
    for s in elements:
        if s not in seen:
            seen.append(s)
    ordered = sorted(seen, key=atomic_number)

    hydrogens = [s for s in ordered if resolve_element(s) == "H"]
    if not hydrogens:
        return ordered
    symbols = {resolve_element(s) for s in ordered}

    if "C" in symbols:
        anchor = "C"                       # case 1 -- organic, and it wins
    elif symbols & _H_GOES_FIRST_WITH:
        return ordered                     # case 2 -- H already first by Z
    elif "N" in symbols:
        anchor = "N"                       # case 3 -- NH3
    else:
        rest = [s for s in ordered if s not in hydrogens]
        if not rest:
            return ordered                 # hydrogen alone
        anchor = resolve_element(rest[0])  # case 3 -- B2H6, SiH4

    rest = [s for s in ordered if s not in hydrogens]
    last = max(i for i, s in enumerate(rest) if resolve_element(s) == anchor)
    return rest[:last + 1] + hydrogens + rest[last + 1:]


def total_electrons(struct: Structure, charge: int = 0) -> int:
    """Sum of atomic numbers minus charge.  Used by parity checks
    (closed-shell spin=0 requires an even count; an odd total means
    spin must be at least 1).  Raises KeyError on a label that names no
    element (catches typos before PySCF does the same).
    """
    return sum(atomic_number(el) for el in struct.elements) - int(charge)


def every_label_resolves(struct: Structure) -> bool:
    """Can an electron count be taken at all?

    A check whose question needs Z asks this first and STANDS DOWN when
    the answer is no -- it does not report the bad label, because
    ``validation.chemistry.check_species_labels`` owns that finding and
    a second copy would be the same fact twice.  Standing down is not
    the same as passing: the count is unanswerable, so the check says
    nothing rather than saying nothing is wrong.

    Unlike the per-atom skip an ECP check can do, an electron count is
    over the WHOLE structure -- one unresolvable label leaves no partial
    answer -- so this is all-or-nothing by nature.
    """
    return all(names_an_element(str(el).strip()) for el in struct.elements)


def names_an_element(label: str) -> bool:
    """Does this species label name an element (:func:`resolve_element`)?"""
    try:
        resolve_element(label)
    except KeyError:
        return False
    return True


#: WHICH MASSES :func:`atomic_mass` GIVES, as a record says it -- a mode's
#: frame set states it beside the masses its coordinate is measured with
#: (`model/structure.md` § 2.2f, ``mass_source``).
MASS_SOURCE = "standard atomic weights"


def atomic_mass(element: str) -> float:
    """Standard atomic weight of ``element``, in amu.

    Reads through :func:`resolve_element`, so a species label carries:
    ``atomic_mass("Au1")`` is gold's weight, which is what a mass-weighted
    quantity over a labelled species needs.

    The same lookup :func:`total_electrons` does for atomic number, for
    the other number every engine needs: ASE ships the IUPAC standard
    atomic weights, so this is a name for a table rather than a copy of
    one.  Typing 118 masses into this file would be a second source of
    truth that no test would ever notice going stale.

    WHO NEEDS IT.  Any mass-weighted quantity: which atoms carry a
    vibrational mode (``vibration.motion_shares_of``, the readers' masses),
    reduced masses, centre of mass.  Mass is a chemistry fact and lives
    beside the other chemistry facts, not in the module that happens to
    want it first.

    NOT the isotope-resolved mass -- the standard weight is the natural
    isotopic average, which is what a Hessian is built with unless a run
    deliberately substitutes (deuteration), and PySCF's own default
    table is the same convention.  Raises KeyError on an unknown symbol,
    with the same message shape as :func:`total_electrons`.
    """
    from ase.data import atomic_masses as _M
    return float(_M[atomic_number(element)])


def check_spin_charge_parity(struct: Structure, charge: int,
                             unpaired: int) -> Optional[str]:
    """Return a human-readable error string when the (charge, 2S) pair is
    impossible for ``struct``, else None.

    Rule: 2S counts UNPAIRED electrons (= n_alpha - n_beta), so its parity
    must match the electron count's (ΣZ - charge): a closed shell (0) needs
    an even count, a doublet (1) an odd one.  PySCF raises ``RuntimeError
    ("Mol.nelectron N is odd, but spin = 0")`` at runtime on a mismatch;
    catching it before the deck is written gives a clearer message before
    anybody spends minutes on a doomed SCF.

    Engine-independent, and asked by exactly one caller: the electronic
    state's check (``validation/chemistry.check_electronic_state``), which
    applies it to a FINITE system only (ES3) -- a repeating cell's count per
    cell is not a spin.
    """
    # No type or sign check: the count arrives from the item's enum (0-10),
    # validated where the template is read -- a float or a negative 2S has no
    # way in, and a branch refusing one would be unreachable.
    # Parity IS an electron count, so it stands down on a label naming
    # no element rather than reporting it -- see `every_label_resolves`.
    if not every_label_resolves(struct):
        return None
    n_elec = total_electrons(struct, charge)
    # Electron-count sanity: over-ionised past the nucleus is impossible.
    if n_elec < 0:
        return (
            f"a charge of {charge:+d} removes more electrons than exist "
            f"(ΣZ - charge = {n_elec} < 0) -- the system has no electrons "
            f"left.  Reduce the positive charge."
        )
    # Upper bound (EXACT): 2S = n_alpha - n_beta with n_alpha + n_beta =
    # n_elec, so n_beta = (n_elec - 2S)/2 >= 0 requires 2S <= n_elec.
    # (Parity alone let 2S = 10 on H2 pass.)
    if unpaired > n_elec:
        return (
            f"the unpaired count {unpaired} exceeds the electron count "
            f"({n_elec}): use at most {n_elec}."
        )
    if (n_elec % 2) != (unpaired % 2):
        parity = "even" if n_elec % 2 == 0 else "odd"
        needs = "even" if unpaired % 2 == 0 else "odd"
        right = " or ".join(str(c) for c in (unpaired - 1, unpaired + 1)
                            if c >= 0)
        return (
            f"the electron count and the unpaired count disagree: the "
            f"electron count ({n_elec}) is {parity}, and the unpaired count "
            f"{unpaired} needs an {needs} one.  Change the charge by 1, or "
            f"the unpaired count to {right}."
        )
    return None


# Common spin-state -> (oxidation state, name) mapping for first-row
# transition metals.  Keyed by (element, spin = 2S).  Used to explain
# to the user what their (charge, spin) input
# IMPLIES about the metal centre.
#
# Source: standard ligand-field theory; ground-state d-electron counts
# from CRC handbook.  Entries are intentionally restricted to the
# COMMON oxidation states a user is likely to encounter in
# biological / coordination chemistry; rare ones (e.g. Fe(0), Fe(VI))
# are omitted to avoid noisy guesses.
_METAL_SPIN_HINTS: dict = {
    # Fe: d⁶ for Fe(II), d⁵ for Fe(III)
    ("Fe", 0): "Fe(II), low-spin (S=0, 0 unpaired) -- e.g. CO- or CN⁻-bound heme",
    ("Fe", 2): "Fe(II), intermediate-spin (S=1, 2 unpaired) -- e.g. four-coordinate porphyrins and phthalocyanines (FeTPP, FePc); uncommon elsewhere",
    ("Fe", 4): "Fe(II), high-spin (S=2, 4 unpaired) -- e.g. deoxy-heme, bis-thiolate",
    ("Fe", 1): "Fe(III), low-spin (S=1/2, 1 unpaired) -- e.g. bis-imidazole heme",
    ("Fe", 3): "Fe(III), intermediate-spin (S=3/2, 3 unpaired) -- e.g. quantum-admixed S=3/2 5-coord Fe(III) porphyrins (oxoferryl is Fe(IV), not this)",
    ("Fe", 5): "Fe(III), high-spin (S=5/2, 5 unpaired) -- e.g. met-myoglobin",
    # Mn: d⁵ for Mn(II), d⁴ for Mn(III)
    # (d⁵ is ODD -> minimum one unpaired electron; Mn(II) has NO 2S=0 state.
    #  Low-spin Mn(II) is S=1/2 = 2S=1, not 0.)
    ("Mn", 1): "Mn(II), low-spin (S=1/2, 1 unpaired) -- rare for Mn²⁺",
    ("Mn", 5): "Mn(II), high-spin (S=5/2, 5 unpaired) -- common for free Mn²⁺",
    ("Mn", 4): "Mn(III), high-spin (S=2, 4 unpaired)",
    # Co: d⁷ for Co(II), d⁶ for Co(III)
    ("Co", 1): "Co(II), low-spin (S=1/2, 1 unpaired)",
    ("Co", 3): "Co(II), high-spin (S=3/2, 3 unpaired)",
    ("Co", 0): "Co(III), low-spin (S=0, 0 unpaired) -- e.g. cobalamin/B12",
    # Cu: d⁹ for Cu(II), d¹⁰ for Cu(I)
    ("Cu", 1): "Cu(II) (S=1/2, 1 unpaired)",
    ("Cu", 0): "Cu(I), d¹⁰ closed-shell",
    # Ni: d⁸ for Ni(II)
    ("Ni", 0): "Ni(II), low-spin square-planar (S=0)",
    ("Ni", 2): "Ni(II), high-spin tetrahedral / octahedral (S=1, 2 unpaired)",
}


def explain_metal_spin(element: str, spin: int) -> Optional[str]:
    """Return a one-line description of what (element, spin) implies
    for a transition-metal centre (oxidation state + spin-state name).
    None if no hint is registered for this combination.
    """
    try:
        sym = resolve_element(element)
    except KeyError:
        return None                    # no hint for a label we cannot read
    return _METAL_SPIN_HINTS.get((sym, int(spin)))


# The full d-block (+ f-block) metal set for basis-adequacy checks: d-orbital
# coverage matters for CLOSED-shell metals (Zn/Cd/Hg d10, Pd/Pt) too, not only
# open-shell ones -- the concern is orbital coverage, orthogonal to spin state.
_ALL_TRANSITION_METALS = (OPEN_D_TRANSITION_METALS
                          | CLOSED_D10_METALS | NOBLE_METALS_S1)


def detect_transition_metals(struct: Structure) -> List[str]:
    """Every transition / f-block metal present (open- AND closed-shell), in
    first-appearance order.  For basis-adequacy: Zn/Cd/Hg/Pd/Pt need proper
    d/polarisation coverage although they carry no moment -- the concern is
    orbital coverage, orthogonal to the spin state."""
    seen: List[str] = []
    seen_set: set = set()
    for el in struct.elements:
        # The ELEMENT a label names -- so a deliberate ``Au1``/``Au2`` is
        # still gold here.  An unresolvable label is skipped, not folded:
        # ``validation.chemistry.check_species_labels`` is what reports it.
        try:
            key = resolve_element(el)
        except KeyError:
            continue
        if key in _ALL_TRANSITION_METALS and key not in seen_set:
            seen.append(key)
            seen_set.add(key)
    return seen


# --------------------------------------------------------------------- #
#  L2 — the structure's chemistry FACTS                                  #
#                                                                       #
#  What a structure is, chemically: its elements, its electron count,   #
#  the metals that bear on its spin and their usual spin states.  The   #
#  DECISION -- which charge, which spin -- is the electronic-state       #
#  class's (`molbuilder/electronic_state.py`,                            #
#  `science/chemistry-correctness.md` § 2a), which reads these facts at #
#  the calculation's own charge and periodicity.                        #
# --------------------------------------------------------------------- #


@dataclass(frozen=True)
class SpinChoice:
    """One spin state a transition metal commonly takes.

    ``spin`` is 2S, the number of unpaired electrons -- the convention of the
    ``unpaired_electrons`` item (`chemistry-correctness.md` § 2a.1).
    """
    spin:  int
    label: str   # e.g. "Fe(II), intermediate (4-coord porphyrin)"


@dataclass(frozen=True)
class MetalHint:
    """The common spin states of one metal present.

    ``common_spins`` are ordered low-spin → high-spin so a UI can show
    a sweep from "most-paired" to "most-unpaired" without sorting.
    """
    element:      str
    common_spins: List[SpinChoice]


@dataclass(frozen=True)
class ChemistryAnalysis:
    """What a structure IS, chemically -- facts, not a decision.

    The electronic-state class (`electronic_state.py`) decides the charge and
    the spin from these, at the calculation's own charge and periodicity; the
    chemistry card shows the metal hints beside its answer.
    """
    n_atoms:              int
    elements:             List[str]      # unique element symbols, sorted
    #: The metals that bear on the spin, each list sorted: the open-d
    #: transition metals (``OPEN_D_TRANSITION_METALS``) and the noble s1
    #: metals (Cu, Ag, Au), split once here so no reader filters again.
    open_d_metals:        List[str]
    noble_metals:         List[str]
    #: Both, open-d first.  [] for organics.
    metals:               List[str]
    metal_hints:          List[MetalHint]


def _metal_hint(element: str) -> MetalHint:
    """Build a MetalHint by walking spin = 0..6 and collecting every
    spin for which ``explain_metal_spin`` registers a label."""
    spins: List[SpinChoice] = []
    for s in range(0, 7):
        label = explain_metal_spin(element, s)
        if label:
            spins.append(SpinChoice(spin=s, label=label))
    return MetalHint(element=element, common_spins=spins)


def count_element(struct: Structure, symbol: str) -> int:
    """Number of atoms of the element ``symbol`` in struct.

    Counts by ELEMENT, so two gold species labelled ``Au1``/``Au2`` are two
    gold atoms, not zero.
    """
    return sum(1 for el in struct.elements if is_atom(el, symbol))


def analyze_structure(struct: Structure) -> ChemistryAnalysis:
    """The chemistry facts of ``struct``.  Pure function — no I/O, no engine
    dependence, no global state.

    EVERY LABEL MUST RESOLVE: ``resolve_element`` raises ``KeyError`` on a
    label naming no element -- by design.  Every reader of these facts goes
    on to count electrons, and a count with an unreadable atom left out is
    not a smaller answer, it is a wrong one.

    The metals come from the structure's SORTED element list, never a
    frozenset's iteration order (which CPython randomises per process), so the
    metal that decides a multi-metal structure is the same on every run.
    """
    elements_sorted = sorted({resolve_element(el) for el in struct.elements})
    open_d = [m for m in elements_sorted if m in OPEN_D_TRANSITION_METALS]
    nobles = [m for m in elements_sorted if m in NOBLE_METALS_S1]
    metals = open_d + nobles
    return ChemistryAnalysis(
        n_atoms       = struct.n_atoms,
        elements      = elements_sorted,
        open_d_metals = open_d,
        noble_metals  = nobles,
        metals        = metals,
        metal_hints   = [_metal_hint(m) for m in metals],
    )


def expected_pH7_peptide_charge(struct: Structure) -> Optional[int]:
    """Estimate net peptide charge at physiological pH (7.4).

    Returns
    -------
    int    Estimated charge from charged side chains.  Asp/Glu
           contribute -1 each; Lys/Arg and the methylated lysines (MLZ,
           MLY, M3L) +1 each; the phosphorylated residues (SEP, TPO, PTR)
           -2 each.  N- and
           C-termini cancel each other for a free peptide.  His /
           Cys / Tyr are intentionally skipped (His ambiguous; the
           others have pKa > 8).
    None   The structure doesn't look like a peptide (no recognised
           amino-acid residue names).  For nucleic acids use
           ``formal_charge_from_phosphates`` instead.

    Used by validators to surface the gap between the charge the
    calculation carries (a peptide's blank charge resolves to 0: the builder
    makes the gas-phase neutral form) and the physiological charge state the
    user often actually wants.  Never raises; never
    silently mutates the input.
    """
    # Collect one residue-name per residue id (atoms in the same
    # residue contribute to the count once, not per atom).
    seen: dict[int, str] = {}
    for rid, rname in zip(struct.residue_ids, struct.residue_names):
        if rid not in seen:
            seen[rid] = rname
    # Confirm we're looking at a peptide: at least one amino-acid residue
    # name -- a standard one, or a modified one the builder's grammar takes
    # (`residues.MODIFIED_RESIDUES`) -- must appear.
    from .residues import AA_THREE_TO_ONE, MODIFIED_RESIDUES
    aa_present = sum(1 for n in seen.values()
                     if n in AA_THREE_TO_ONE or n in MODIFIED_RESIDUES)
    if aa_present == 0:
        return None
    # Sum the side-chain contributions.
    charge = 0
    for name in seen.values():
        charge += _CHARGED_RESIDUES_PH7.get(name, 0)
    return charge


def bonded_neighbours(elements: List[str], positions: np.ndarray
                      ) -> Tuple[List[List[int]], List[List[int]]]:
    """EACH ATOM'S BONDED NEIGHBOURS, heavy and hydrogen apart -- the one
    bond rule (:func:`bonds_of`, covalent radii x 1.2; the user,
    2026-12-04: "One rule: radii × 1.2"), each atom read by its element
    (:func:`is_atom`), so ``O1`` is an oxygen.  The neighbours the phosphate
    rule, its metal reading and the quaternary ammoniums
    (`model/chemistry.md` § 1), the phosphate protonation (§ 2) and the
    AMBER builder's methylene fix (`engines/builders.md` § 5) ask; the
    partial charges walk :func:`bonds_of` itself."""
    n = len(elements)
    nb_heavy: List[List[int]] = [[] for _ in range(n)]
    nb_h:     List[List[int]] = [[] for _ in range(n)]
    hydrogen = [is_atom(el, "H") for el in elements]
    for bond in bonds_of(elements, positions):
        i, j = bond.a, bond.b
        (nb_h if hydrogen[j] else nb_heavy)[i].append(j)
        (nb_h if hydrogen[i] else nb_heavy)[j].append(i)
    return nb_heavy, nb_h


def formal_charge_from_phosphates(struct: Structure) -> int:
    """Estimate formal charge from phosphate protonation state.

    For each P atom:
        n_nb  = number of non-bridging O neighbours
        n_h   = number of those Os that already carry an H
        Of the n_nb non-bridging Os, one is the implicit P=O (no H);
        the remaining (n_nb - 1) should be -OH for a neutral phosphate.
        Missing Hs there each contribute -1 to the molecular charge:
            charge_contribution_per_P = -max(0, n_nb - 1 - n_h)

    Returns the sum across all P atoms (:func:`_phosphorus_charge`).
    Returns 0 for structures with no phosphates.
    """
    return sum(phosphate_charges(struct).values())


def phosphate_charges(struct: Structure) -> Dict[int, int]:
    """EACH DEPROTONATED PHOSPHATE'S CHARGE, ``{phosphorus: charge}``, the
    phosphorus atoms whose count is not 0 (`model/chemistry.md` § 1): what
    :func:`formal_charge_from_phosphates` sums, and what the charge's words
    count as groups."""
    elements  = struct.elements
    positions = np.asarray(struct.positions, dtype=float)
    nb_heavy, nb_h = bonded_neighbours(elements, positions)
    found = {i: _phosphorus_charge(elements, nb_heavy, nb_h, i)
             for i, el in enumerate(elements) if is_atom(el, "P")}
    return {i: q for i, q in found.items() if q}


def _non_bridging_oxygens(elements, nb_heavy, p: int) -> List[int]:
    """THE PHOSPHORUS ``p``'S NON-BRIDGING OXYGENS (`model/chemistry.md`
    § 1, step 1): each oxygen bonded to it whose only heavy neighbour it is
    -- the one test the phosphate rule, the phosphate protonation and the
    metal reading ask."""
    return [j for j in nb_heavy[p]
            if is_atom(elements[j], "O") and len(nb_heavy[j]) == 1]


def _phosphorus_charge(elements, nb_heavy, nb_h, p: int) -> int:
    """THE PHOSPHATE RULE AT ONE PHOSPHORUS (`model/chemistry.md` § 1,
    step 2): of its ``n_nb`` non-bridging oxygens one is the implicit P=O
    and the rest should carry a hydrogen; each that does not is -1 --
    ``-max(0, n_nb - 1 - n_h)``."""
    non_bridging = _non_bridging_oxygens(elements, nb_heavy, p)
    n_h = sum(1 for j in non_bridging if nb_h[j])
    return -max(0, len(non_bridging) - 1 - n_h)


def van_der_waals_radius(label: str) -> Optional[float]:
    """The van der Waals radius of the element ``label`` names, in Angstrom:
    ASE's table (``ase.data.vdw_radii``: Bondi 1964 for most of the main
    group, Mantina et al. 2009 for the rest of it -- `Bondi1964`,
    `Mantina2009`), and for an element it holds no radius for -- the
    transition metals, the lanthanides -- RDKit's (its periodic table, from
    the Blue Obelisk Data Repository, as RDKit's source states) (the user,
    2026-11-18: "RDKit's radii for the gap").  Each element one source.
    ``None`` for a label that names no element."""
    from ase.data import atomic_numbers, vdw_radii
    try:
        z = atomic_numbers[resolve_element(label)]
    except KeyError:
        return None
    r = float(vdw_radii[z]) if z < len(vdw_radii) else math.nan
    if math.isnan(r):
        from rdkit import Chem
        r = float(Chem.GetPeriodicTable().GetRvdw(z))
    return r


#: THE BOND RULE'S FACTOR (the user, 2026-11-28: "Covalent radii × 1.2";
#: `model/chemistry.md` § 4): two atoms are bonded when closer than the sum
#: of their covalent radii times this.  1.2, not 1.0: the bulk's Au-Au at
#: 2.88 Å lies beyond the radii's own sum (2.72) and is a bond.
BOND_RADII_FACTOR = 1.2


def covalent_radius(label: str) -> Optional[float]:
    """The covalent radius of the element ``label`` names, in Angstrom:
    ASE's table (``ase.data.covalent_radii``, Cordero et al. 2008 --
    `Cordero2008`), a name for a table rather than a copy of one, as
    :func:`atomic_mass` is.  ``None`` for a label that names no element."""
    from ase.data import atomic_numbers, covalent_radii
    try:
        return float(covalent_radii[atomic_numbers[resolve_element(label)]])
    except KeyError:
        return None


def _reach_of_radii(r_a, r_b):
    """THE BOND RULE'S REACH from two covalent radii (numbers or arrays of
    them): their sum times :data:`BOND_RADII_FACTOR` -- the one formula
    :func:`bond_reach` and :func:`bonds_of` ask."""
    return (r_a + r_b) * BOND_RADII_FACTOR


def bond_reach(label_a: str, label_b: str) -> Optional[float]:
    """THE BOND RULE FOR ONE PAIR OF ELEMENTS: two atoms of these are bonded
    when closer than this, Å (:func:`_reach_of_radii`); ``None`` when a
    label names no element."""
    r_a, r_b = covalent_radius(label_a), covalent_radius(label_b)
    if r_a is None or r_b is None:
        return None
    return _reach_of_radii(r_a, r_b)


class Bond(NamedTuple):
    """ONE BOND of :func:`bonds_of`: atoms ``a < b``, and ``image_ang`` the
    lattice translation of ``b``'s image the bond reaches, Å -- whole
    lattice steps, ``(0, 0, 0)`` exactly inside the cell; across its
    boundary, ``b``'s nearest image.  Its vector is ``R_a - R_b -
    image_ang``."""
    a: int
    b: int
    image_ang: Tuple[float, float, float] = (0.0, 0.0, 0.0)


def bonds_of(elements, positions, *, cell=None,
             axis_kinds=None) -> Tuple[Bond, ...]:
    """THE BOND RULE (`model/chemistry.md` § 4; the user, 2026-11-28:
    "Covalent radii × 1.2"; 2026-12-04, for the charge rules: "One rule:
    radii × 1.2") -- the bonds a vibration's bond check reads, the
    neighbours every charge rule asks (:func:`bonded_neighbours`) and the
    bonds the partial charges walk: every pair ``a < b`` of atoms closer
    than ``(r_a + r_b) * BOND_RADII_FACTOR`` -- each ``r`` the element's
    covalent radius
    (:func:`covalent_radius`) -- in order, each a :class:`Bond`.  Given a
    ``cell`` and its ``axis_kinds``, a pair's separation is taken by its
    nearest image along every axis whose kind is not ``isolated`` -- a
    periodic or transport axis's images are the structure's own, an
    isolated one's the box's (`model/structure-periodicity.md` § 2) -- by
    the one image rule (`cell.nearest_image`), one bond per pair, its
    image's translation whole lattice steps; none given, the positions as
    they stand.  Asked where a vibration's
    result is read, on the host, and handed to `vibration`, which travels
    beside a job and holds no table (`engines/vibration.md` § 5.10 ①).  A
    label that names no element is refused by name: it has no radius to
    bond by."""
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    labels = list(elements)
    if len(labels) != len(pos):
        raise ValueError(f"{len(labels)} elements for {len(pos)} positions: "
                         f"one element per atom")
    radii = []
    for label in labels:
        r = covalent_radius(label)
        if r is None:
            try:
                resolve_element(label)
            except KeyError as exc:
                raise ValueError(f"no covalent radius to bond by: "
                                 f"{exc.args[0]}") from None
        radii.append(r)
    radii = np.asarray(radii, dtype=float)
    axes = ([] if cell is None or axis_kinds is None else
            [i for i, kind in enumerate(axis_kinds) if kind != "isolated"])
    if not axes:
        # NO AXIS REPEATS: the positions as they stand, the pairs within
        # the longest reach found by a neighbour search (a k-d tree), so a
        # protein of thousands of atoms pays for its bonds, not its N^2
        # pairs -- the same bonds, in the same order.
        # An atom at no finite place bonds nothing, as the comparison of
        # every pair would find.
        finite = np.flatnonzero(np.isfinite(pos).all(axis=1))
        if len(finite) < 2:
            return ()
        from scipy.spatial import cKDTree
        pairs = cKDTree(pos[finite]).query_pairs(
            float(_reach_of_radii(radii.max(), radii.max())),
            output_type="ndarray")
        if not len(pairs):
            return ()
        a, b = finite[pairs[:, 0]], finite[pairs[:, 1]]
        keep = (np.linalg.norm(pos[a] - pos[b], axis=1)
                < _reach_of_radii(radii[a], radii[b]))
        return tuple(Bond(int(i), int(j))
                     for i, j in sorted(zip(a[keep].tolist(),
                                            b[keep].tolist())))
    apart = pos[:, None, :] - pos[None, :, :]          # R_a - R_b
    near = nearest_image(apart, cell, axes)
    reach = _reach_of_radii(radii[:, None], radii[None, :])
    a, b = np.nonzero(np.triu(np.linalg.norm(near, axis=-1) < reach, k=1))
    # THE IMAGE OF b THE BOND REACHES, IN WHOLE LATTICE STEPS: R_a - R_b -
    # image is the separation to the nearest image.  Taken as the steps the
    # wrap made, rounded, times the lattice -- never the difference itself,
    # whose fractional round trip leaves a last-digit residue an in-cell
    # bond would be read across the boundary by.
    box = np.asarray(cell, dtype=float).reshape(3, 3)
    image = np.rint((apart - near) @ np.linalg.inv(box)) @ box + 0.0
    return tuple(Bond(int(i), int(j), tuple(float(x) for x in image[i, j]))
                 for i, j in zip(a, b))


def quaternary_ammonium(struct: Structure) -> List[int]:
    """The nitrogens bonded to four carbons -- each a QUATERNARY AMMONIUM,
    +1 whatever the pH (a trimethyl-lysine's NZ, a choline's N), which a
    structure, holding no charge of its own, carries as a neutral atom.
    Bonded by the one bond rule (:func:`bonded_neighbours`, :func:`bonds_of`),
    each atom read by its element.  A blank charge does not count them --
    the net charge is theirs with any other charged group the structure
    holds -- and the electronic state's checks warn of them
    (`model/chemistry.md` § 1)."""
    elements = struct.elements
    nb_heavy, _ = bonded_neighbours(
        elements, np.asarray(struct.positions, dtype=float))
    return [n for n, el in enumerate(elements)
            if is_atom(el, "N") and len(nb_heavy[n]) == 4
            and all(is_atom(elements[j], "C") for j in nb_heavy[n])]


def phosphate_oxygens_on_a_metal(struct: Structure) -> List[Tuple[int, int]]:
    """EACH PHOSPHATE OXYGEN WHOSE METAL CHANGES THE PHOSPHATE RULE'S COUNT,
    ``(oxygen, metal)`` (`model/chemistry.md` § 1): the one bond rule
    (:func:`bonded_neighbours`) bonds an oxygen to a metal it touches (an
    element outside :data:`NONMETALS`), so the phosphate rule reads it as
    bridging
    and counts no charge for it.  Named where that lowers its phosphorus's
    count -- each oxygen bare of hydrogen that the phosphorus alone bonds
    but for the metal: a counter-ion beside a deprotonated backbone
    phosphate the common case.  A metal on an ester oxygen, on the P=O of a
    neutral phosphate or on its hydroxyl changes no count, and is none of
    these (the user, 2026-12-04, choosing "One rule: radii × 1.2": a metal
    contact a bond, said, never silent, as the question put it)."""
    elements = struct.elements
    nb_heavy, nb_h = bonded_neighbours(
        elements, np.asarray(struct.positions, dtype=float))
    metal = [resolve_element(el) not in NONMETALS for el in elements]
    apart = [[k for k in each if not metal[k]] for each in nb_heavy]
    found = []
    for p, el in enumerate(elements):
        if not is_atom(el, "P") or (
                _phosphorus_charge(elements, apart, nb_h, p)
                == _phosphorus_charge(elements, nb_heavy, nb_h, p)):
            continue
        found += [(o, m) for o in _non_bridging_oxygens(elements, apart, p)
                  if not nb_h[o] for m in nb_heavy[o] if metal[m]]
    return found


#: THE ALKALI AND ALKALINE-EARTH METALS (`model/chemistry.md` § 1): a
#: counter-ion's charge, which a blank net charge does not count -- noted,
#: never counted (the user, 2026-12-04: "Warn, don't count").
ALKALI_AND_ALKALINE_EARTH = frozenset({
    "Li", "Na", "K", "Rb", "Cs", "Fr", "Be", "Mg", "Ca", "Sr", "Ba", "Ra"})


def alkali_and_alkaline_earth_atoms(struct: Structure) -> List[int]:
    """EACH ALKALI OR ALKALINE-EARTH METAL ATOM
    (:data:`ALKALI_AND_ALKALINE_EARTH`; each atom by its element,
    :func:`resolve_element`)."""
    return [i for i, el in enumerate(struct.elements)
            if resolve_element(el) in ALKALI_AND_ALKALINE_EARTH]


def with_atoms(struct: Structure, added) -> Structure:
    """``struct`` with the atoms ``added`` -- each ``(i, element, position,
    name)``, an atom in the residue and chain of ``struct``'s atom ``i`` --
    each placed after the last atom of that residue, in the order given:
    what a builder adds to what it built (a hydroxyl's hydrogen, 3DNA's
    third phosphate oxygen), joined through the Structure's own doors
    (:meth:`Structure.concat`, :meth:`Structure.take`), which carry the
    structure's other facts."""
    if not added:
        return struct
    rid, chain = list(struct.residue_ids), list(struct.chain_ids)
    last = {(rid[k], chain[k]): k for k in range(struct.n_atoms)}
    after: Dict[int, List[int]] = {}
    for n, (i, _element, _position, _name) in enumerate(added):
        after.setdefault(last[(rid[i], chain[i])], []).append(
            struct.n_atoms + n)
    order: List[int] = []
    for k in range(struct.n_atoms):
        order += [k, *after.get(k, ())]
    return Structure.concat(
        [struct, *(Structure(elements=[element],
                             positions=np.asarray([position], dtype=float),
                             atom_names=[name], residue_ids=[rid[i]],
                             residue_names=[struct.residue_names[i]],
                             chain_ids=[chain[i]])
                   for i, element, position, name in added)],
        renumber_residues=False, title=struct.title).take(order)


def protonate_phosphate_oxygens(struct: Structure) -> Tuple[Structure, int]:
    """Neutralise the molecule by adding Hs to deprotonated phosphate Os.

    Per P atom: leaves one non-bridging O alone (the implicit P=O) and
    adds an H to every other non-bridging O that doesn't already have
    one.

    H placement: 0.96 A from O at 109.47 deg from the P-O direction,
    rotated in the plane formed by P-O and the "outward" direction
    (away from the centroid of the rest of the molecule).  This puts
    the new -OH cleanly on the outside of the structure, matching what
    a force-field optimisation would settle on.

    Returns (new_structure, n_hs_added): each H in its oxygen's residue,
    after its last atom (:func:`with_atoms`).  If no protonation
    is needed the original Structure is returned unchanged (n_hs_added = 0).
    """
    elements      = list(struct.elements)
    positions     = np.asarray(struct.positions, dtype=float)
    atom_names    = list(struct.atom_names)

    if not elements:
        return struct, 0

    nb_heavy, nb_h = bonded_neighbours(elements, positions)

    BOND_OH = 0.96
    COS_SP3 = -1.0 / 3.0
    SIN_SP3 = math.sqrt(8.0) / 3.0    # = sin(109.47 deg)

    added: List[tuple] = []

    for p_idx, el in enumerate(elements):
        if not is_atom(el, "P"):
            continue
        non_bridging = _non_bridging_oxygens(elements, nb_heavy, p_idx)
        if len(non_bridging) < 2:
            continue   # nothing to do (need >= 1 P=O + >= 1 OH)
        # Choosing the implicit P=O:
        #   * An O that already carries an H must stay as -OH; protonating
        #     it would over-saturate the phosphate.
        #   * Among the bare Os we sort by atom name for deterministic
        #     output across runs.
        # So: take the bare-O list, sorted; the first is P=O, the rest
        # become -OH.  Os that already have H are never re-touched.
        bare = sorted([j for j in non_bridging if len(nb_h[j]) == 0],
                      key=lambda j: atom_names[j])
        if not bare:
            continue   # everything already protonated -- nothing to add
        # Reserve the first bare O as the implicit P=O and protonate the rest.
        targets = bare[1:]
        if not targets:
            continue
        for o_idx in targets:
            o_pos = positions[o_idx]
            p_pos = positions[p_idx]

            u_op = p_pos - o_pos
            n_op = float(np.linalg.norm(u_op))
            if n_op < 1e-9:
                continue
            u_op_norm = u_op / n_op

            # Outward direction = (this O) minus (centroid of P's other
            # heavy neighbours).  Project away from u_op to keep the
            # tilt-plane perpendicular to the P-O bond.
            other = [k for k in nb_heavy[p_idx] if k != o_idx]
            if other:
                centroid = positions[other].mean(axis=0)
                outward  = o_pos - centroid
                perp     = outward - np.dot(outward, u_op_norm) * u_op_norm
            else:
                perp = np.zeros(3)

            n_perp = float(np.linalg.norm(perp))
            if n_perp < 1e-6:
                # Pick any unit vector perpendicular to u_op_norm.
                seed = np.array([1.0, 0.0, 0.0])
                if abs(np.dot(seed, u_op_norm)) > 0.9:
                    seed = np.array([0.0, 1.0, 0.0])
                perp = seed - np.dot(seed, u_op_norm) * u_op_norm
                n_perp = float(np.linalg.norm(perp))
            perp_norm = perp / n_perp

            h_pos = o_pos + BOND_OH * (COS_SP3 * u_op_norm + SIN_SP3 * perp_norm)

            # H name -- match common PDB conventions: HOP1, HOP2, ...
            added.append((o_idx, "H", h_pos, ("H" + atom_names[o_idx])[:4]))

    if not added:
        return struct, 0
    return with_atoms(struct, added), len(added)


# --------------------------------------------------------------------- #
#  Hydrogen addition: tool comparison + design rationale                #
#  ===================================================                  #
#                                                                       #
#  Single source of truth for adding explicit H atoms to a heavy-atom   #
#  skeleton.  Used by:                                                  #
#    - peptide.build_peptide        (PeptideBuilder emits heavy-only)   #
#    - nucleic.build_dna/build_rna  (X3DNA's `fiber` is heavy-only;     #
#                                    amber/rdkit produce H themselves   #
#                                    and skip this via the H/heavy>=0.5 #
#                                    gate in nucleic._maybe_add_hydrogens)
#                                                                       #
#  Why two engines, in this order                                       #
#  -------------------------------                                      #
#  Both OpenBabel and RDKit place H along correct sp3-tetrahedral /     #
#  sp2-planar / sp-linear vectors based on perceived bond orders.       #
#  They differ in how they handle ambiguous-valence sites (typically    #
#  exocyclic NH2 amines on nucleic acid bases and -NH3+ at peptide      #
#  N-termini):                                                          #
#                                                                       #
#  OpenBabel `OBMol.AddHydrogens()` (preferred):                        #
#    - Geometric H placement directly from each parent's hybridization  #
#      and existing neighbours.  No "give up" failure mode.             #
#    - The amino acids by OpenBabel's residue templates; a ring's       #
#      bond orders set first from its chemistry (`residues.ring_bonds`: #
#      a nucleobase's -- perceived from a 3DNA skeleton every cytosine  #
#      came out imino, 2026-10-31 -- tryptophan's and histidine's).    #
#    - Doesn't reorder atoms, so PDB indices are preserved.             #
#    - Verified: X3DNA fiber heavy-skeleton -> AddHydrogens produces    #
#      the canonical 5 O-H + 37 C-H + 8 N-H breakdown for ATGC,         #
#      matching Amber-tleap and RDKit-via-SMILES exactly.               #
#                                                                       #
#  RDKit `Chem.AddHs(mol, addCoords=True)` (fallback):                  #
#    - Bond orders from RDKit's PDB residue templates: a nucleobase's   #
#      canonical orders (measured 2026-10-31 on a 3DNA skeleton).  The  #
#      fallback's limit is the ghost-H drop below -- cytosine N4 and    #
#      guanine N2 left one H each.  Nucleic acids want OpenBabel.       #
#    - BUT for sites where the heavy-atom geometry doesn't constrain    #
#      H placement uniquely -- exocyclic -NH2 on bases (A.N6, G.N2,     #
#      C.N4), peptide N-terminal -NH3+ -- the addCoords=True flag       #
#      sometimes leaves H atoms AT THEIR PARENT'S COORDINATES (zero    #
#      distance "ghost H").  This is a known RDKit limitation when     #
#      placing H from a heavy-atom-only PDB.                            #
#    - For DNA bases this strips Watson-Crick H-bond donors (4 H short  #
#      out of 50 on an ATGC chain pre-OpenBabel -- the bug that         #
#      motivated the fallback ordering).                                #
#    - SMILES-construct path doesn't have this issue; only PDB-parse    #
#      then AddHs has it.  The rdkit nucleic backend reaches the SMILES #
#      path; build_peptide and the X3DNA path land here.                #
#                                                                       #
#  Why not AmberTools `reduce`                                          #
#    - It's the gold standard for protein protonation (His tautomers,   #
#      Asn/Gln flips), but for DNA it's not better than OpenBabel and   #
#      requires shelling out + a temp-file round trip.  We already      #
#      have AmberTools as a transitive dep for the amber-tleap          #
#      backend; using `reduce` here wouldn't add a new dep but would    #
#      make this code path harder to reason about (subprocess vs        #
#      in-process).  Sticking with OpenBabel keeps the H-placement      #
#      logic uniform across peptide and nucleic flows.                  #
#                                                                       #
#  Why _drop_overlapping_hydrogens after each engine                    #
#    - Both engines (different reasons) can produce H at zero distance  #
#      from an anchor.  RDKit: addCoords ghost-H artifact above.        #
#      OpenBabel: rare, but multiple H written at the same coord for    #
#      tautomeric or ill-defined sites.  Keeping the post-pass means    #
#      the caller never sees the broken structure; downstream           #
#      validators don't have to special-case zero-distance pairs.       #
#    - Trade-off: for the RDKit path on nucleic acid bases, the drop    #
#      ALSO removes the legitimate-but-poorly-placed Watson-Crick H,    #
#      which is why OpenBabel is preferred-first.  Re-PLACING the       #
#      ghost H (rather than dropping) would be a smarter remediation    #
#      but is substantial new code and unnecessary as long as           #
#      OpenBabel is the primary engine.                                 #
# --------------------------------------------------------------------- #


def add_hydrogens(struct: Structure) -> Structure:
    """Add explicit H atoms to ``struct`` with correct sp3 / sp2 / sp
    geometry.

    Detection chain (first installed engine wins):
      1. OpenBabel ``OBMol.AddHydrogens()`` -- preferred.  Geometric H
         placement; doesn't fail on ambiguous-valence amine sites.
      2. RDKit ``Chem.AddHs(mol, addCoords=True)`` -- fallback.  Works
         well for SMILES-constructed molecules; for PDB-parsed inputs
         (heavy-atom only) it can leave exocyclic -NH2 H at parent
         coordinates.  See module-header comment for the full caveat.
      3. Neither -- or RDKit cannot read the structure, with OpenBabel
         absent: REFUSED, with ``BackendUnavailable`` -- the door every
         builder already uses for a dependency this install lacks, which the
         Build page answers as advice rather than a server fault.  A
         warning reaches no web user (`science/validation.md` § 4.1 R5), and
         a structure with no hydrogens gives DFT the wrong electron count.

    Both engines emit a final pass through ``_drop_overlapping_hydrogens``
    to strip any H that ended up sitting on another atom (the addCoords
    ghost-H artifact and rare OpenBabel duplicates).
    """
    # ---- try OpenBabel first (no ghost-coord failure mode) ----------
    try:
        from openbabel import openbabel as ob
    except ImportError:
        ob = None

    if ob is not None:
        return _protonate_openbabel(struct, ob)

    # ---- fall back to RDKit ------------------------------------------
    try:
        from rdkit import Chem
    except ImportError:
        Chem = None  # type: ignore

    if Chem is not None:
        return _protonate_rdkit(struct, Chem)

    raise BackendUnavailable(
        f"Cannot add hydrogens: neither {TOOLS['openbabel'].name} nor "
        f"{TOOLS['rdkit'].name} is installed -- each is one of the host "
        "env's packages -- and a "
        "structure without them would give DFT the wrong electron count.  "
        "Install OpenBabel for canonical "
        "biomolecule protonation; RDKit also works for SMILES-constructed "
        "inputs but has a known ambiguous-valence ghost-coord artifact for "
        "PDB-parsed nucleic-acid bases.", missing="hydrogens", env="host")


def _protonate_openbabel(struct: Structure, ob) -> Structure:
    """Geometric H placement via OBMol.AddHydrogens().

    OpenBabel's path: PDB -> OBMol (bond orders perceived from the
    geometry; every bond between two residues but the backbone's dropped,
    :func:`_contacts_between_residues`; then a ring's set from its
    chemistry, :func:`_ring_bond_orders`) -> AddHydrogens (geometric placement
    using sp3/sp2/sp vectors and existing neighbours) -> PDB.  Round-trip preserves
    atom order; placement is robust on ambiguous-valence amines that
    bite RDKit's PDB-then-AddHs path.
    """
    obconv = ob.OBConversion()
    obconv.SetInAndOutFormats("pdb", "pdb")
    mol = ob.OBMol()
    obconv.ReadString(mol, struct.to_pdb())
    # TWO RESIDUES BOND ONLY BY THEIR BACKBONE: each contact OpenBabel took
    # for a bond (:func:`_contacts_between_residues`) dropped, each of its
    # atoms given back the hydrogens it took the place of -- its order, one
    # for a single bond -- and no other count re-derived (an aromatic carbon
    # keeps its one); kept, it takes the place of the hydrogens there
    # (AAAA,TTTG built 3 short; G[TPO]GYG 4).  The atoms stay where the
    # build put them.
    for bond in _contacts_between_residues(mol, ob, struct):
        for atom in (bond.GetBeginAtom(), bond.GetEndAtom()):
            atom.SetImplicitHCount(atom.GetImplicitHCount()
                                   + bond.GetBondOrder())
        mol.DeleteBond(bond)
    # A deleted bond clears OpenBabel's "chains perceived" mark, and the next
    # residue asked would perceive them anew -- renaming every residue by its
    # own template (DA -> A) and renumbering the second strand.  The residues
    # are the file's, read as written.
    mol.SetChainsPerceived()
    _ring_bond_orders(mol, ob)
    mol.AddHydrogens()
    out = obconv.WriteString(mol)
    return _drop_overlapping_hydrogens(
        Structure.from_pdb(out, title=struct.title)
    )


#: A PEPTIDE BOND'S ATOMS, by name -- the one link a peptide's residues
#: make; a nucleic acid's are :func:`backbone_links`'.
_PEPTIDE_BOND = {"C", "N"}


def _contacts_between_residues(mol, ob, struct: Structure) -> list:
    """TWO RESIDUES BOND ONLY BY THEIR BACKBONE (`model/chemistry.md` § 2):
    the bonds OpenBabel perceives, on ``mol`` read from ``struct``'s PDB,
    between two residues other than a peptide bond (:data:`_PEPTIDE_BOND`)
    or a nucleic acid's linked O3'-P (:func:`backbone_links`, by atom --
    OpenBabel numbers the PDB's atoms from 1, in order) -- contacts: a
    mismatched pair at the standard frame, its G's N1 1.17 Å from its A's N1
    (measured 2026-11-18); a phosphothreonine's phosphate oxygen 1.74 Å from
    a ring two residues on (measured 2026-12-04).  The one rule the
    hydrogens' placement (:func:`_protonate_openbabel`) and clash relief
    (:func:`relieve_clashes`) drop them by."""
    linked = {frozenset((link.p + 1, link.o3 + 1))
              for link in backbone_links(struct).values() if link.linked}
    found = []
    for bond in ob.OBMolBondIter(mol):
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        ra, rb = a.GetResidue(), b.GetResidue()
        if ra is None or rb is None or ra.GetIdx() == rb.GetIdx():
            continue
        names = {ra.GetAtomID(a).strip(), rb.GetAtomID(b).strip()}
        if names == _PEPTIDE_BOND or frozenset(
                (a.GetIdx(), b.GetIdx())) in linked:
            continue
        found.append(bond)
    return found


def _ring_bond_orders(mol, ob) -> None:
    """Each ring's bond orders from its chemistry -- a nucleobase's
    (`residues.NUCLEOBASE_BONDS`) and an aromatic amino acid's
    (`residues.AMINO_ACID_RING_BONDS`), by `residues.ring_bonds` -- set on
    an OpenBabel molecule read from a PDB, and its atoms' implicit hydrogens
    counted again from them, so ``AddHydrogens`` places the canonical
    tautomer's.  OpenBabel perceives the orders from the geometry, which a
    heavy-atom skeleton does not fix (the tables' notes); no other bond is
    touched."""
    from .residues import ring_bonds

    touched = set()
    for bond in ob.OBMolBondIter(mol):
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        res, other = a.GetResidue(), b.GetResidue()
        if res is None or other is None or res.GetIdx() != other.GetIdx():
            continue
        ring = ring_bonds(res.GetName())
        if ring is None:
            continue
        atoms, doubles = ring
        pair = (res.GetAtomID(a).strip(), res.GetAtomID(b).strip())
        if pair[0] not in atoms or pair[1] not in atoms:
            continue
        bond.SetBondOrder(2 if pair in doubles or pair[::-1] in doubles
                          else 1)
        bond.SetAromatic(False)
        touched.update((a.GetIdx(), b.GetIdx()))
    for idx in touched:
        atom = mol.GetAtom(idx)
        atom.SetAromatic(False)
        ob.OBAtomAssignTypicalImplicitHydrogens(atom)


def _protonate_rdkit(struct: Structure, Chem) -> Structure:
    """Fallback H placement via Chem.AddHs(mol, addCoords=True).

    Caveat (see module-header comment): for PDB-parsed inputs with
    ambiguous-valence sites (exocyclic -NH2 on bases, peptide
    N-terminal -NH3+), AddHs(addCoords=True) can leave H at parent
    coordinates.  ``_drop_overlapping_hydrogens`` removes those ghosts, and
    with them real hydrogens: a peptide's and a nucleic acid's count comes
    out short of OpenBabel's (measured 2026-11-04).  The environment ships
    OpenBabel, so the road we support does not land here.
    """
    mol = Chem.MolFromPDBBlock(struct.to_pdb(), removeHs=False, sanitize=False)
    if mol is None:
        # RDKit can choke on partial / unusual PDBs, and OpenBabel -- which
        # does not -- is not installed (it would have run first): no engine
        # here can place the hydrogens, the third case of `add_hydrogens`,
        # refused as it is.
        raise BackendUnavailable(
            "Cannot add hydrogens: RDKit could not read this structure to "
            "place them, and OpenBabel -- which can -- is not installed "
            f"({INSTALL_TOOLS}).  A structure "
            "without them would give DFT the wrong electron count.",
            missing="hydrogens", env="host")
    mol = Chem.AddHs(mol, addCoords=True)
    pdb_out = Chem.MolToPDBBlock(mol)
    return _drop_overlapping_hydrogens(
        Structure.from_pdb(pdb_out, title=struct.title)
    )


def _drop_overlapping_hydrogens(struct: Structure) -> Structure:
    """Remove H atoms that overlap (< 0.05 Å) with any other atom.

    Why 0.05 Å: a real X-H bond is always > 0.9 Å (the shortest
    physical X-H bond, H-F, is ~0.92 Å; C-H ~1.1 Å; N-H/O-H ~1.0 Å).
    A H within 0.05 Å of another atom is unambiguously a placement
    artifact -- typically a "ghost H" written at its parent atom's
    coordinates because the engine couldn't compute a real position.

    What this catches:
      * RDKit ``AddHs(addCoords=True)`` ghost H at ambiguous-valence
        sites (exocyclic -NH2 on nucleic-acid bases, peptide N-terminal
        -NH3+ extras).  The DEFINING failure mode of the RDKit fallback
        path; OpenBabel doesn't produce these.
      * Rare OpenBabel duplicates at tautomeric sites.

    What this does NOT do (and why):
      * Re-PLACE the ghost H at a sensible position.  That's the
        smarter remediation, but it requires hybridization perception
        and open-valence vector computation (new code).  Worth doing
        only if RDKit becomes the primary engine; with OpenBabel
        preferred, the drop is a safety net, not a load-bearing path.
      * Touch heavy atoms.  Only H-element atoms are candidates for
        removal; a heavy atom < 0.05 Å from another heavy atom is a
        broken structure that the validator should error on, not
        something we silently fix.

    Heavy atoms are never removed.

    H-H ghost pair handling: when two H atoms land at identical
    coordinates (rare, but possible for tautomer-ambiguous sites),
    a naive symmetric pass would mark BOTH as overlapping and drop
    them both -- removing real protons.  We track ``already_dropped``
    so once an H is flagged, it can't cause its peer to be flagged
    too.  Net effect on an H-H ghost pair: drop one, keep the other.
    """
    pos      = struct.positions
    elements = struct.elements
    n        = len(pos)
    keep     = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_atom(elements[i], "H") or not keep[i]:
            continue
        for j in range(n):
            if i == j or not keep[j]:
                continue
            if float(np.linalg.norm(pos[i] - pos[j])) < 0.05:
                keep[i] = False
                break
    if keep.all():
        return struct
    return struct.without(np.flatnonzero(~keep))


# --------------------------------------------------------------------- #
#  Steric-clash detection + relief                                      #
#                                                                        #
#  Building a duplex with a non-Watson-Crick base pair (a mismatch)     #
#  places the two bases at the standard WC frame, where they can        #
#  interpenetrate -- a topologically correct but physically unusable    #
#  starting structure (huge forces / SCF trouble if relaxed as-is).     #
#  `min_nonbonded_contact` DETECTS the overlap; `relieve_clashes`       #
#  optionally REMOVES it with a short force-field minimization.         #
# --------------------------------------------------------------------- #


def min_nonbonded_contact(struct: Structure, search_radius: float = 2.5):
    """Closest approach between atoms in DIFFERENT residues -- a steric-clash probe.

    Returns ``(distance, i, j)`` for the closest inter-residue atom pair within
    ``search_radius`` Angstrom, or ``(None, None, None)`` when the structure has no
    residue labels or no inter-residue pair inside the radius.

    Inter-residue only: within a residue, close contacts are covalent bonds (not
    clashes).  Between residues in DNA the only covalent link is the O3'-P
    backbone (~1.6 A), so any inter-residue pair well below that is an overlap --
    e.g. a mismatched base pair whose two bases interpenetrate.
    """
    P = np.asarray(struct.positions, dtype=float)
    if P.shape[0] < 2:
        return (None, None, None)
    keys = list(zip(struct.chain_ids, struct.residue_ids))
    from scipy.spatial import cKDTree
    tree = cKDTree(P)
    best = (None, None, None)
    for i, j in tree.query_pairs(r=search_radius):
        if keys[i] == keys[j]:
            continue
        d = float(np.linalg.norm(P[i] - P[j]))
        if best[0] is None or d < best[0]:
            best = (d, int(i), int(j))
    return best


# Two thresholds (Angstrom), keyed to what actually harms a downstream DFT/SIESTA
# relaxation -- not to reaching an ideal geometry (SIESTA does that):
#   CLASH_CONTACT_A  -- an inter-residue contact this close is a real steric
#     overlap (a mismatched base pair at the WC frame).  Below the tightest
#     legitimate canonical contact (~1.5 A adjacent-residue H-H) and a WC
#     H-bond (~1.8 A).
#   NEAR_COINCIDENT_A -- NEAR-COINCIDENT atoms (nuclei almost on top of each
#     other): THIS is what makes the first SCF step explode.  The opt-in relief
#     only needs to clear this line; a merely-tight contact above it, SIESTA
#     relaxes fine (user guidance 2026-07-14).
CLASH_CONTACT_A   = 1.3
NEAR_COINCIDENT_A = 1.0

#: THE LONGEST O3'-P LINK A BUILDER MAKES, Angstrom (`engines/builders.md`
#: § 2; the user, 2026-12-04: "Two questions, two words"): a P-O single bond
#: is near 1.6 Å, and 1.80 leaves room for an unrelaxed starting geometry --
#: the quality bound of the builders' self-check, not whether the two are
#: bonded (the bond rule's, :attr:`BackboneLink.linked`).
BUILT_O3P_MAX_A = 1.80

#: The 3'-oxygen's name, as the PDB spells it now and as older files did.
_O3_NAMES = ("O3'", "O3*")


@dataclass(frozen=True)
class BackboneLink:
    """One nucleotide's link to the one before it in its chain: the atom
    index of residue *r*'s P and of residue *r* - 1's O3', their distance,
    and two answers, each asked here and nowhere else (the user,
    2026-12-04: "Two questions, two words") -- whether they are LINKED,
    bonded by the bond rule (:func:`bond_reach`), and whether the link is
    STRETCHED past what a builder makes (:data:`BUILT_O3P_MAX_A`)."""
    p: int
    o3: int
    distance: float

    @property
    def bonded_within(self) -> float:
        """The bond rule's reach for a P and an O, Å -- what LINKED means."""
        return bond_reach("P", "O")

    @property
    def linked(self) -> bool:
        return self.distance < self.bonded_within

    @property
    def stretched(self) -> bool:
        return self.distance > BUILT_O3P_MAX_A


def backbone_links(struct: Structure) -> "dict":
    """Each phosphorus's link to the nucleotide before it in its chain,
    ``(chain, r) -> BackboneLink``, for every residue *r* holding a P whose
    chain holds a NUCLEOTIDE *r* - 1 (`residues.nucleobase`) with an O3' --
    a nucleotide's own P, or a 3'-phosphate cap's, the residue RDKit writes
    after the last nucleotide.  The one rule every reader of the backbone
    asks -- the check of a polymer's orientation (`validation.geometry`),
    the self-check 3DNA's and AmberTools' builds run
    (`builders.backends._common`), the bonds kept between residues when the
    hydrogens are placed and in clash relief
    (:func:`_contacts_between_residues`) -- reading ``linked`` or ``stretched``, never
    comparing a distance of its own; a phosphoserine's P follows no
    nucleotide's O3', and is no backbone."""
    from .residues import nucleobase
    p_at: dict = {}
    o3_at: dict = {}
    for i in range(struct.n_atoms):
        where = (struct.chain_ids[i], struct.residue_ids[i])
        if struct.atom_names[i] == "P":
            p_at[where] = i
        elif (struct.atom_names[i] in _O3_NAMES
              and nucleobase(struct.residue_names[i]) is not None):
            o3_at[where] = i
    return {(c, r): BackboneLink(
                p_at[c, r], o3_at[c, r - 1],
                float(np.linalg.norm(struct.positions[p_at[c, r]]
                                     - struct.positions[o3_at[c, r - 1]])))
            for (c, r) in p_at if (c, r - 1) in o3_at}


def steric_clash(struct: Structure) -> "Optional[Tuple[float, int, int]]":
    """The closest inter-residue contact (:func:`min_nonbonded_contact`) when
    it is a steric clash -- below :data:`CLASH_CONTACT_A` -- else ``None``:
    what the duplex builder relieves on request and the check after the build
    says (`validation.builders`)."""
    d, i, j = min_nonbonded_contact(struct)
    return None if d is None or d >= CLASH_CONTACT_A else (d, i, j)


def relieve_clashes(struct: Structure, steps: int = 1000) -> Structure:
    """Push apart steric overlaps with a short OpenBabel UFF minimization.

    Returns a new Structure (same atom order + count).  The GOAL is not an ideal
    geometry -- a subsequent DFT/SIESTA relaxation does that -- but to remove
    NEAR-COINCIDENT atoms that would otherwise make the first SCF step explode.

    Two robustness measures make this GENERAL (any sequence / mismatch), not tuned
    to one pair:

      1. **Bond cleanup.**  Our PDB carries no CONECT, so OpenBabel perceives bonds
         from geometry -- and perceives an OVERLAPPING pair as BONDED, which would
         pin it together and defeat the minimization.  We first DELETE every
         perceived inter-residue bond except the real O3'-P backbone link, so UFF
         sees the clashing atoms as non-bonded and repels them.  (This is also why
         the result is safe to hand downstream: no atoms left "wrongly bonded".)
      2. **Steepest-descent warm-up** then conjugate gradients: SD clears the hard
         short-range overlaps that CG alone can get stuck on.

    Raises :class:`BackendUnavailable` if OpenBabel isn't installed, and
    RuntimeError if its force field won't set up -- the caller (build_dna)
    surfaces either rather than silently no-op'ing.
    """
    ob = require("openbabel", needed_for="Clash relief")

    conv = ob.OBConversion()
    conv.SetInAndOutFormats("pdb", "pdb")
    mol = ob.OBMol()
    conv.ReadString(mol, struct.to_pdb())

    # The mis-perceived clash "bond" is what pins overlapping atoms
    # together: every contact between two residues dropped, the backbone
    # kept (:func:`_contacts_between_residues`).
    for bond in _contacts_between_residues(mol, ob, struct):
        mol.DeleteBond(bond)

    ff = ob.OBForceField.FindForceField("UFF")
    if ff is None or not ff.Setup(mol):
        raise RuntimeError(
            "OpenBabel UFF force field could not be set up for clash relief.")
    ff.SteepestDescent(max(1, steps // 2))   # clear hard short-range overlaps
    ff.ConjugateGradients(steps)             # then settle
    ff.GetCoordinates(mol)
    # THE ATOMS MOVE AND NOTHING ELSE: same order, same count, every name,
    # residue and chain the build gave them.
    return struct.replace(positions=np.array(
        [[a.GetX(), a.GetY(), a.GetZ()] for a in ob.OBMolAtomIter(mol)]))


# --------------------------------------------------------------------- #
#  Pauling electronegativity table + heuristic partial-charge estimate #
#                                                                        #
#  This is a heuristic, not a QM result.  Used by the validation pass  #
#  to estimate molecular dipoles for the "polar molecule in vacuum"    #
#  warning -- the goal is "is this molecule meaningfully polar?",     #
#  not a research-grade dipole.                                        #
# --------------------------------------------------------------------- #


#: PAULING ELECTRONEGATIVITIES, each element that has one: Pauling's scale as
#: Allred revised it (J. Inorg. Nucl. Chem. 17, 215 (1961)), as the Blue
#: Obelisk data repository tabulates it -- OpenBabel's own table, value for
#: value.  The bond rule bonds a metal to what it touches, so every element
#: a molecule, a complex or a gold contact holds is read by its own value.
#: An element with none (He, Ne, Ar, Rn, Pm, Eu, Tb, Yb, and Lr onwards) moves
#: no charge along its bonds.
_PAULING_EN = {
    "H": 2.20, "Li": 0.98, "Be": 1.57, "B": 2.04, "C": 2.55, "N": 3.04,
    "O": 3.44, "F": 3.98, "Na": 0.93, "Mg": 1.31, "Al": 1.61, "Si": 1.90,
    "P": 2.19, "S": 2.58, "Cl": 3.16, "K": 0.82, "Ca": 1.00, "Sc": 1.36,
    "Ti": 1.54, "V": 1.63, "Cr": 1.66, "Mn": 1.55, "Fe": 1.83, "Co": 1.88,
    "Ni": 1.91, "Cu": 1.90, "Zn": 1.65, "Ga": 1.81, "Ge": 2.01, "As": 2.18,
    "Se": 2.55, "Br": 2.96, "Kr": 3.00, "Rb": 0.82, "Sr": 0.95, "Y": 1.22,
    "Zr": 1.33, "Nb": 1.6, "Mo": 2.16, "Tc": 1.9, "Ru": 2.2, "Rh": 2.28,
    "Pd": 2.20, "Ag": 1.93, "Cd": 1.69, "In": 1.78, "Sn": 1.96, "Sb": 2.05,
    "Te": 2.1, "I": 2.66, "Xe": 2.6, "Cs": 0.79, "Ba": 0.89, "La": 1.10,
    "Ce": 1.12, "Pr": 1.13, "Nd": 1.14, "Sm": 1.17, "Gd": 1.20, "Dy": 1.22,
    "Ho": 1.23, "Er": 1.24, "Tm": 1.25, "Lu": 1.27, "Hf": 1.3, "Ta": 1.5,
    "W": 2.36, "Re": 1.9, "Os": 2.2, "Ir": 2.20, "Pt": 2.28, "Au": 2.54,
    "Hg": 2.00, "Tl": 1.62, "Pb": 2.33, "Bi": 2.02, "Po": 2.0, "At": 2.2,
    "Fr": 0.7, "Ra": 0.9, "Ac": 1.1, "Th": 1.3, "Pa": 1.5, "U": 1.38,
    "Np": 1.36, "Pu": 1.28, "Am": 1.3, "Cm": 1.3, "Bk": 1.3, "Cf": 1.3,
    "Es": 1.3, "Fm": 1.3, "Md": 1.3, "No": 1.3,
}


def estimate_partial_charges(struct: Structure,
                             total_charge: float = 0.0) -> np.ndarray:
    """Heuristic per-atom partial charges from electronegativity gaps.

    For each bonded pair -- by the one bond rule (:func:`bonds_of`,
    covalent radii x 1.2) -- each atom's Pauling electronegativity read by
    its element (``O1`` an oxygen; :data:`_PAULING_EN`, an element with none
    moving no charge), Pauling's ionic-character formula gives the
    fractional charge transfer of each bond.  The formula:

        ionic_fraction = 1 - exp(-0.25 * (Δχ)²)

    where Δχ is the Pauling EN difference.  The more electronegative
    atom receives a partial charge of -ionic_fraction; its partner
    receives +ionic_fraction.  Each per-bond shift is then capped at
    ±0.5 e to avoid outsize numbers on extreme pairs (H-F's is one).

    A METAL'S BONDS SHARE ONE BOND'S WORTH (the user, 2026-12-04: "Share
    one bond's worth"): the bond rule bonds a metal -- an element outside
    :data:`NONMETALS` -- to everything it touches, and a metal gives its
    charge once, not once per contact, so its bonds together move at most
    what its strongest one alone would, each scaled down alike (a bond
    between two metals by the smaller share).  A lithium fluoride keeps its
    bond's 0.5 e; a sodium over a benzene ring moves one C-Na bond's worth
    across its six.

    The result is shifted uniformly so that ``sum(q) == total_charge``,
    absorbing rounding error from any missed bonds at the edges.

    Cross-checks (measured: water and HF at their experimental bond
    lengths, methanol as the SMILES builder makes it):
        H2O    -> 1.8 D   (vs 1.85 D experimental)
        HF     -> 2.2 D   (vs 1.83 D; the 0.5 e cap)
        N2     -> 0.0 D   (vs 0)
        CO2    -> 0.0 D   (vs 0)
        CH3OH  -> 1.7 D   (vs 1.69 D)

    Not a substitute for QM partial charges.  Used by validation
    for the "polar molecule in vacuum" dipole warning, where the
    question is "is the dipole 0.5 D or 5 D?", not precise-to-decimal.
    """
    n         = struct.n_atoms
    elements  = list(struct.elements)
    q         = np.zeros(n, dtype=float)
    element = [resolve_element(el) for el in elements]
    en = [_PAULING_EN.get(el) for el in element]
    metal = [el not in NONMETALS for el in element]

    shifts: List[Tuple[int, int, float]] = []
    for bond in bonds_of(elements, np.asarray(struct.positions, dtype=float)):
        i, j = bond.a, bond.b
        if en[i] is None or en[j] is None:
            continue                # an element with no Pauling value
        delta_en = en[i] - en[j]   # positive when i is more EN
        ionic    = 1.0 - math.exp(-0.25 * delta_en * delta_en)
        # Sign: more-EN atom gets negative.  ionic is always >= 0; apply
        # the sign of delta_en so i (more EN) ends up negative when
        # delta_en > 0.
        shift    = ionic if delta_en > 0 else -ionic
        shift    = max(-0.5, min(0.5, shift))
        shifts.append((i, j, shift))

    # Each metal's share: its strongest bond's shift over all its bonds'.
    moved: Dict[int, List[float]] = {}
    for i, j, shift in shifts:
        for k in (i, j):
            if metal[k]:
                moved.setdefault(k, []).append(abs(shift))
    share = {k: (max(each) / sum(each) if sum(each) > 0 else 1.0)
             for k, each in moved.items()}
    for i, j, shift in shifts:
        shift *= min(share.get(i, 1.0), share.get(j, 1.0))
        q[i] -= shift          # more-EN atom: more negative
        q[j] += shift          # less-EN atom: more positive

    excess = q.sum() - total_charge
    if n > 0:
        q -= excess / n
    return q


def estimate_dipole_moment_debye(struct: Structure,
                                 total_charge: float = 0.0) -> float:
    """Magnitude of the heuristic molecular dipole, in Debye.

    Uses :func:`estimate_partial_charges` and computes
    ``|sum(q_i * (r_i - r_com))|`` with positions in Å and charges in
    elementary units, converting via `constants.DEBYE_E_ANGSTROM`.

    ABOUT THE CENTRE OF MASS (plan § 5q D8): an ion's dipole depends on the
    origin (`science/normal-modes.md` § 4a.5), and a deck hands the validators
    the molecule placed in its box, half a box from where it was drawn -- so
    ``sum(q_i * r_i)`` measured the box, not the molecule (formate, charge
    -1 in a 10 Å vacuum: 88.8 D placed, 1.4 D as drawn).  For a neutral
    molecule the origin cancels and this is the same number.
    """
    if struct.n_atoms == 0:
        return 0.0
    q = estimate_partial_charges(struct, total_charge)
    pos = struct.positions.astype(float)
    m = np.array([atomic_mass(e) for e in struct.elements], dtype=float)
    com = (m[:, None] * pos).sum(axis=0) / m.sum()
    p = (q[:, None] * (pos - com)).sum(axis=0)   # e·Å
    from .constants import DEBYE_E_ANGSTROM
    return float(np.linalg.norm(p) * DEBYE_E_ANGSTROM)   # -> Debye
