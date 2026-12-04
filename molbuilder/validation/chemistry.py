"""Chemistry-rule validators (engine-agnostic, callable from any engine).

The home for every check that asks a chemistry question of a structure and
a calculation, whichever engine runs it: whether each species label names an
element, THE ELECTRONIC STATE'S ONE FAMILY (:func:`check_electronic_state`
-- charge, parity, the open-shell guard, what an engine cannot run;
`science/chemistry-correctness.md` § 2a) and the peptide-protonation
advisory.  An engine's own chemistry -- a basis's coverage, a core
potential -- is its validator's (`validation/pyscf.py`).  The facts come from
``chemistry.analyze_structure`` and the state from
``electronic_state.electronic_state`` -- the same two the chemistry card and
the deck writers read -- so no surface keeps its own parallel logic.
"""

from __future__ import annotations

from typing import List

from ..issues import Issue
from ..structure import Structure


def check_species_labels(struct: Structure, *, engine: str = ""
                          ) -> List[Issue]:
    """Every species label must NAME an element -- it need not BE one.

    We do not police names.  ``Au1`` / ``Au2`` is how a user asks for two
    gold species with different basis or pseudopotential, and SIESTA's own
    ``%block ChemicalSpeciesLabel`` is ``index Z label`` precisely so that
    works.  What a calculation cannot do is run a species whose element is
    unknown, so:

      * a label naming no element is an **error** -- it blocks emission with
        a message naming the label, instead of the ``KeyError`` the emitter
        would otherwise raise from inside a render;
      * a label that resolves but is not itself a symbol is **info**: worth
        saying once which element it was read as, not worth a warning that
        nags every run of a deliberate setup.

    Contract: ``chemistry.resolve_element``, which is the only place that
    turns a label into an element.  ``engine`` names who would run them,
    said in its record's words; none, *the engine*.
    """
    from ..chemistry import resolve_element
    if engine:
        from ..engine_table import engine as _engine
        engine_label = _engine(engine).words
    else:
        engine_label = "the engine"

    issues: List[Issue] = []
    unresolved: List[str] = []
    labelled: List[str] = []
    for el in dict.fromkeys(str(e) for e in struct.elements):
        try:
            sym = resolve_element(el)
        except KeyError:
            unresolved.append(el)
            continue
        if el.strip() != sym:
            labelled.append(f"{el} -> {sym}")

    if unresolved:
        named = ", ".join(repr(u) for u in unresolved)
        issues.append(Issue(
            "error",
            (f"species label(s) {named} name no element, so {engine_label} "
             f"has no atomic number to run with.  A label is an element's "
             f"symbol, with a number after it if you like -- 'Au1' and 'Au2' "
             f"are read as gold.  Fix the element column of the structure "
             f"file, or rename the species"),
            "chemistry.species_label",
        ))
    if labelled:
        issues.append(Issue(
            "info",
            (f"species labels read as elements: {', '.join(labelled)}.  "
             f"The label is written through to the engine unchanged; the "
             f"atomic number beside it is the element's"),
            "chemistry.species_label",
        ))
    return issues


def _check_peptide_protonation(struct: Structure, charge) -> List[Issue]:
    """Hint at the gap between the peptide as built, run at charge 0, and
    its physiological charge state, for peptides with charged side
    chains.

    PeptideBuilder + AddHs builds Asp / Glu protonated and Lys / Arg as
    uncharged amines.  At pH 7 the
    charged side chains carry a net charge.  Most users don't realise
    the run is the structure as built, at charge 0.

    ``charge`` is the electronic state's resolved charge
    (``electronic_state.Resolved``).  Triggered only when the structure
    looks like a peptide, its estimated pH-7 charge is non-zero, and the
    charge that will run is 0 -- whether the phosphate rule found nothing
    (a peptide has no phosphates) or a person stated neutral: both run the
    structure as built, so both deserve to hear about the side chains.

    Severity: warn (not error).  The neutral build may be exactly
    what the user wants -- the surface emits SIESTA / PySCF input
    that runs without modification.  This warning surfaces the
    INFORMATION gap, not a bug.
    """
    from ..chemistry import expected_pH7_peptide_charge
    expected = expected_pH7_peptide_charge(struct)
    if expected is None or expected == 0 or charge.value != 0:
        return []
    return [Issue(
        "warn",
        f"peptide has charged side chains (estimated charge at "
        f"pH 7.4: {expected:+d}) but the net charge is 0 ({charge.said}); "
        f"the run is the structure as built, at charge 0 (Asp/Glu "
        f"protonated, Lys/Arg neutral).  For physiological-state runs "
        f"state net_charge = {expected}"
        + (" (and consider the basis: an anion needs diffuse functions such "
           "as aug-cc-pVDZ)" if expected < 0 else ""),
        "config.net_charge",
    )]


def _check_quaternary_ammonium(struct: Structure, state) -> List[Issue]:
    """A quaternary ammonium nitrogen in a finite system whose charge the
    person left blank (`model/chemistry.md` § 1; the user, 2026-11-18:
    "Don't count; warn"): +1 whatever the pH, which a blank charge does not
    count -- the molecule's net charge is its +1 with any other charged
    group it holds (a zwitterion's carboxylate, a counter-ion), which
    molbuilder does not read -- so it is said, naming each, and the net
    charge asked for; for a peptide, with its side chains' charge at pH 7.4
    too, the one advisory on charge (ES9).  Never decided on the person's
    behalf.  Any charge the person left blank, whatever filled it -- the
    one detection gives, or the one carried from the run the structure came
    out of (the user, 2026-11-18: "Warn on carried too"); a stated charge is
    the person's.  A repeating cell is no molecule: a four-bonded nitrogen
    there is the lattice's."""
    from ..chemistry import quaternary_ammonium
    charge = state.net_charge
    if charge.source == "stated" or not state.finite:
        return []
    found = quaternary_ammonium(struct)
    if not found:
        return []
    each = ("a quaternary ammonium nitrogen, +1" if len(found) == 1 else
            f"quaternary ammonium nitrogens, +1 each ({len(found):+d} in all)")
    return [Issue(
        "warn",
        f"{struct.atoms_named(found)}: {each}, which a blank net charge does "
        f"not count.  "
        + _the_net_charge_asked(
            struct, charge,
            f"{'its' if len(found) == 1 else 'their'} {len(found):+d} with "
            f"any other charged group the structure holds (a carboxylate, a "
            f"counter-ion)"),
        "config.net_charge",
    )]


def _check_phosphate_on_a_metal(struct: Structure, state) -> List[Issue]:
    """A metal that changes the phosphate rule's count, when that rule set
    the charge (`model/chemistry.md` § 1; the user, 2026-12-04, choosing
    "One rule: radii × 1.2": a metal contact a bond, said, never silent, as
    the question put it): the bond rule bonds a phosphate oxygen to a metal
    it touches, so the phosphate rule reads it as bridging and counts no
    charge for it -- said, naming each oxygen beside its metal (a long
    list's rest counted), and the net
    charge asked for, the phosphates' with whatever charge the metal
    carries.  A charge stated or carried from the run the structure came
    out of is not the phosphate rule's, and hears nothing; a repeating cell
    hears it as a molecule does, its charge the same rule's.  Never decided
    on the person's behalf."""
    from ..chemistry import BOND_RADII_FACTOR, phosphate_oxygens_on_a_metal
    charge = state.net_charge
    if charge.source != "detected":
        return []
    found = phosphate_oxygens_on_a_metal(struct)
    if not found:
        return []
    n_oxygens = len({o for o, _ in found})
    n_metals = len({m for _, m in found})
    # Each oxygen beside its metal; a long list is cut after six pairs, so
    # no oxygen is named without its metal.
    atoms = list(dict.fromkeys(i for pair in found for i in pair))
    shown = len(dict.fromkeys(i for pair in found[:6] for i in pair))
    return [Issue(
        "warn",
        f"{struct.atoms_named(atoms, limit=shown)}: "
        + ("a metal touches" if n_metals == 1 else
           f"{n_metals} metals touch")
        + (" a phosphate oxygen" if n_oxygens == 1 else
           f" {n_oxygens} phosphate oxygens")
        + f", within covalent radii x {BOND_RADII_FACTOR:g}, so a blank net "
        f"charge -- worked out from the phosphate groups -- counts "
        + ("that oxygen" if n_oxygens == 1 else "those oxygens")
        + " as bridging, with no charge.  "
        + _the_net_charge_asked(
            struct, charge,
            "the phosphates' with whatever charge "
            + ("the metal carries" if n_metals == 1 else "the metals carry")
            + " (a counter-ion's; none for a neutral metal's atoms)"),
        "config.net_charge",
    )]


def _the_net_charge_asked(struct: Structure, charge, whose: str) -> str:
    """THE NET CHARGE ASKED FOR, the sentence the quaternary ammonium's and
    the metal's advisories end with: the charge the run takes, its
    electrons, and the net charge asked -- ``whose``, the groups it is made
    of -- with a peptide's estimated charge at pH 7.4, its side chains with
    it, since either stands in for the peptide's own (ES9, one finding)."""
    from ..chemistry import expected_pH7_peptide_charge, total_electrons
    peptide = expected_pH7_peptide_charge(struct)
    return (f"The run takes the charge as {charge.value} ({charge.said}): "
            f"{total_electrons(struct, charge.value)} electrons.  State the "
            f"net charge -- {whose}"
            + (f"; this peptide's estimated charge at pH 7.4, its side chains "
               f"with it, is {peptide:+d}" if peptide else "")
            + ".")


def check_electronic_state(struct: Structure, cfg, *, calculation: str,
                           engine: str, state) -> List[Issue]:
    """The electronic state's findings -- ONE family, for every engine and
    every kind (`science/chemistry-correctness.md` § 2a, ES3-ES9).

    Asked once, by :func:`molbuilder.validation.validate`, of the state the
    deck will be written from (``electronic_state``).

    At most one finding per fact (ES9), and the first that holds wins:

    * **ES4 / ES5 -- what the kind does not offer, or two values that
      conflict** (errors): a treatment or a count the kind does not offer
      on this engine (the catalogue's `offered` -- a floating moment on
      PySCF, unrestricted on a PySCF vibration, non-collinear on
      transport), unpaired electrons beside restricted;
    * **ES6 and the engine's own start stops -- information**, never
      refused (the user, 2026-11-02): a fixed count where SIESTA stops on
      one (non-collinear, spin-orbit, unrestricted on transport), and a
      setting the engine stops on with this spin (its config class's
      ``spin_hint`` -- SIESTA's OMM solver with a spin it does not hold);
    * **ES3 -- parity**, for a finite system and a pinned count: said as
      information where the engine stops on it, a warning where SIESTA
      runs a restricted radical half-filled;
    * **ES9 -- a stated closed shell where the structure implies an open
      one** (the hemeC guard), and **a constrained singlet on a closed
      shell**; a stated open-shell count on an even structure is not a
      finding -- triplet O2 is exactly that, and parity cannot see it;
    * **ES8 -- a count a metal decided** warns until it is stated;
    * **ES7 -- a charge on a transport calculation** is refused: the rule
      makes the junction neutral, so a stated charge would otherwise be
      dropped without a word.

    ``state`` is the one the settings gate worked out (``validate``); the
    spin's findings stand down where it is ``None`` -- a label naming no
    element: the state is an electron count, and ``check_species_labels``
    owns that finding.
    """
    from ..kind_table import kind as _kind

    fixed = _kind(calculation).charge
    out = _charge_fixed(cfg, _kind(calculation)) if fixed is not None else []
    if state is None:
        return out
    # The charge's own advisory is a separate fact from the spin's, so it
    # rides beside whichever spin finding holds -- except on a kind that
    # fixes its charge, refused when stated (ES7): advice to state one
    # there would be advice this family refuses.
    return (out + _spin_findings(struct, state, engine, calculation)
            + _spin_hint(cfg, state)
            + (_charge_findings(struct, state) if fixed is None else []))


def _charge_findings(struct: Structure, state) -> List[Issue]:
    """The charge's advisories, at most one (ES9): a quaternary ammonium the
    blank charge does not count, when there is one, else a metal that
    changes the phosphate rule's count, else the peptide's charged side
    chains at pH 7 -- the first two end with the net charge asked, a
    peptide's estimate with it (:func:`_the_net_charge_asked`)."""
    return (_check_quaternary_ammonium(struct, state)
            or _check_phosphate_on_a_metal(struct, state)
            or _check_peptide_protonation(struct, state.net_charge))


def _spin_hint(cfg, st) -> List[Issue]:
    """A setting the engine stops on at its start with this spin -- its
    config's ``spin_hint`` (SIESTA's OMM solver with a spin it does not
    hold, `config/siesta.py`): said as information, never refused -- the
    stop is the engine's (the user, 2026-11-02)."""
    said = cfg.spin_hint(st)
    if said is None:
        return []
    item, words = said
    return [Issue("info", words, f"config.{item}")]


def _charge_fixed(cfg, kind) -> List[Issue]:
    """ES7: a kind that fixes its charge carries no other -- a transport
    calculation is neutral (the kind table's ``charge``).

    The one place that reads the STATED charge of such a config: the
    state's rule fixes it (``electronic_state._charge``), so a value in the
    template would otherwise be dropped without a word -- silently
    neutralising someone's charged junction is the defect; saying so is the
    fix -- in the record's own reason (its ``charge.why``)."""
    fixed = kind.charge
    charge = getattr(cfg, "net_charge", None)
    if charge is None or int(charge) == fixed.value:
        return []
    return [Issue(
        "error",
        f"net_charge = {int(charge):+d}, and {kind.with_article} carries "
        f"{fixed.value:+d} -- {fixed.why}.  Remove net_charge from this "
        f"calculation's template.",
        "config.net_charge")]


def _spin_findings(struct: Structure, st, engine: str,
                   calculation: str) -> List[Issue]:
    """The spin's findings, first that holds wins (see
    :func:`check_electronic_state`)."""
    from ..chemistry import check_spin_charge_parity
    from ..electronic_state import FREE, count_must_float
    from ..engine_table import engine as _engine
    from ..kind_table import kind as _kind
    from ..template import (catalogue, is_member, offered, one,
                            why_not_offered)

    words = _engine(engine).words
    t, c, q = st.spin_treatment, st.unpaired_electrons, st.net_charge
    _cat = catalogue()
    treatments = offered(one(_cat, "spin_treatment", engine=engine), engine,
                         calculation)

    def _not_offered(item, r, can):
        return [Issue(
            "error",
            f"{item} = {r.value} ({r.said}) cannot run here: "
            f"{_kind(calculation).with_article} on {words} does not offer it -- "
            f"{why_not_offered(item, r.value, engine, calculation)}.  "
            f"It offers {', '.join(map(str, can))}.",
            f"config.{item}")]

    # ES4 -- declared, not discovered: what the engine runs for the kind is
    # the catalogue's (`offered`, `engines/template.md` § 6.3a), held to the
    # RESOLVED values -- a treatment detected from the structure can be one
    # the kind cannot run (a radical's `unrestricted` on a PySCF vibration),
    # and the state's own words say where it came from.
    if not is_member(t.value, treatments):
        return _not_offered("spin_treatment", t, treatments)
    # ES5 -- restricted means closed-shell, and says so before the count's
    # own set does: a stated `restricted` with a count is a contradiction
    # first, and its way out is what the kind offers.
    if t.value == "restricted" and c.value != 0:
        ways = []
        if "restricted-open" in treatments:
            ways.append("restricted-open (spin-pure, one set of spatial "
                        "orbitals)")
        if "unrestricted" in treatments:
            floats = count_must_float(engine, calculation, "unrestricted")
            ways.append("unrestricted (the two channels relax separately"
                        + (f"; the engine stops on a fixed count here -- "
                           f"{floats} -- so left blank the count floats"
                           if floats else "") + ")")
        way = (f"State {' or '.join(ways)}." if ways else
               f"{_kind(calculation).with_article[:1].upper()}{_kind(calculation).with_article[1:]} "
               f"on {words} offers restricted alone -- "
               f"{why_not_offered('spin_treatment', 'unrestricted', engine, calculation)}"
               f" -- so the count is 0.")
        return [Issue(
            "error",
            f"restricted means every electron paired, and "
            f"unpaired_electrons = {c.value} asks for "
            f"{'a floating moment' if c.value == FREE else f'{c.value} unpaired'}. "
            f"{way}",
            "config.spin_treatment")]
    counts = offered(one(_cat, "unpaired_electrons", engine=engine), engine,
                     calculation)
    if not is_member(c.value, counts):
        return _not_offered("unpaired_electrons", c, counts)
    # ES6 -- where SIESTA stops on a fixed count, a stated one is said, as
    # information, and written as stated: the non-collinear and spin-orbit
    # treatments, and unrestricted on a transport rung (TranSIESTA).  A
    # count nobody stated already floats.
    why = count_must_float(engine, calculation, t.value)
    if why and c.value != FREE:
        return [Issue(
            "info",
            f"unpaired_electrons = {c.value} is written as stated, and the "
            f"engine stops on a fixed count here: {why}.  A blank count, or "
            f"free, floats.",
            "config.unpaired_electrons")]

    # ES3 -- parity binds a finite system with a pinned count.
    if st.finite and c.value != FREE:
        msg = check_spin_charge_parity(struct, q.value, int(c.value))
        if msg:
            # WHAT THE ENGINE DOES with an odd count under restricted spin --
            # runs it anyway, said (SIESTA), or refuses it, the parity error
            # (PySCF): its config class's rule.
            from ..electronic_state import odd_count_restricted
            runs_anyway = (odd_count_restricted(engine, st.n_electrons)
                           if t.value == "restricted" else None)
            detail = (f"  The charge is {q.value:+d} ({q.said}).")
            if runs_anyway:
                return [Issue("warn", runs_anyway + detail,
                              "config.unpaired_electrons")]
            # ...AND WHERE THE ENGINE STOPS ON IT, said as information,
            # never refused: the stop is the engine's (the user, 2026-11-02).
            return [Issue("info", msg[0].upper() + msg[1:] + detail,
                          "config.unpaired_electrons")]

    out: List[Issue] = []
    rec = st.recommended
    # ES9 -- one finding for the stated state against the structure's.
    if t.source != "detected" and t.value == "restricted" \
            and rec.spin_treatment != "restricted":
        out.append(Issue(
            "warn",
            f"The spin treatment is restricted ({t.said}), and the structure "
            f"implies {rec.spin_treatment}, 2S = {rec.unpaired_electrons}: "
            f"{rec.why}.  A closed-shell SCF on an open-shell system "
            f"converges to a fictitious state with unphysical forces.  "
            f"Leave the spin fields blank to take the structure's answer, "
            f"or state the count.",
            "config.spin_treatment"))
    elif t.source != "detected" and t.value == "unrestricted" \
            and c.value == 0 and rec.spin_treatment == "restricted":
        out.append(Issue(
            "warn",
            f"unrestricted at 2S = 0 is a constrained singlet, and this "
            f"structure is closed-shell ({rec.why}): the same answer as "
            f"restricted at twice the cost.  Keep it only for a "
            f"broken-symmetry singlet.",
            "config.spin_treatment"))
    # What a count SOMEBODY SAID means for each open-d metal present -- the
    # person's, or the run's the structure came out of -- an echo, so the
    # oxidation state it implies can be checked against the chemistry (info:
    # it labels, it does not count).  Not an implied count: a stated
    # restricted's 0 on an iron complex is ES9's finding already.
    if c.source in ("stated", "recorded") and c.value != FREE:
        from ..chemistry import explain_metal_spin
        for m in st.facts.open_d_metals:
            label = explain_metal_spin(m, int(c.value))
            if label:
                out.append(Issue(
                    "info",
                    f"{m} with 2S = {c.value}: {label}.  Confirm it against "
                    f"your experimental data (Mössbauer / UV-Vis / EPR) or the "
                    f"chemistry of the rest of the molecule (axial ligands, "
                    f"protonation).",
                    "config.unpaired_electrons"))
    # ES8 -- a metal's usual count is a guess about the coordination.
    if st.metal_driven:
        hint = next((h for h in st.facts.metal_hints
                     if h.element == rec.metal), None)
        others = ([f"{sc.spin} ({sc.label.split(' -- ')[0]})"
                   for sc in hint.common_spins] if hint else [])
        out.append(Issue(
            "warn",
            f"unpaired_electrons was left blank, so it is {c.value}: "
            f"{c.why}."
            + (f"  {rec.metal}'s common counts: {'; '.join(others)}."
               if others else ""),
            "config.unpaired_electrons"))
    return out
