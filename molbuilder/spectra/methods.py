"""A vibration's Methods paragraph -- what was done, in words a paper can
use (`engines/vibration.md` § 4.10), and the sentences added to it.

MODULE  spectra.methods (L2; it travels beside a SIESTA vibration's calls,
        `runwrap.members`, so it imports its siblings two ways)
ROLE    each composer writes only what it knows when it runs:

  * before the result exists, one composer per engine: PySCF's at `prep`
    (:func:`render_methods_md`), shipped in the script's header and copied
    into the result, its engine's own sentences handed in as
    ``fragment_md`` (`pyscf.vibration_emitters.pyscf_methods_fragment`);
    SIESTA's by the run's result writer, once the run has said its version, how
    many motions it removed and which charges it printed
    (:func:`siesta_methods_text`), with its Raman route's sentence
    (:func:`with_siesta_raman_route`);
  * at load, what only the result settles: which infrared route ran
    (:func:`with_ir_route`), and the sentence of each infrared or Raman
    view the page shows (:func:`with_infrared_view`,
    :func:`with_raman_view`) -- never written into the file.

The count PySCF's composer states is R2's, from the one derivation, equal
to the run's by construction (R6).

Citation keys appear inline as ``[KeyName]`` markers (e.g.
``[Sun2020]``).  Every key cited here must resolve against
``docs/science/references.bib``; `references.cited_keys`
gives the caller the list of keys actually used so it can render a
trailing bibliography and the ``bibliography_keys`` field of
:class:`SpectraResults` stays in sync.
"""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence

from typing import TYPE_CHECKING

try:                                        # inside molbuilder
    from ..parse.engines.siesta_grammar import (CHARGE_PARTITIONS,
                                                charge_partition)
    from .results import (ROUTE_ANALYTIC, ROUTE_CHARGES,
                          ROUTE_FINITE_DIFFERENCE, ROUTE_NONE, ROUTE_OPTICAL)
    from .selection import frequency_range_words, listed_modes
    from ..vibration import modes_words, raman_step_words
    from ..references import cited_keys
except ImportError:                         # beside a job, in a bundle
    from siesta_grammar import (  # type: ignore[no-redef]
        CHARGE_PARTITIONS, charge_partition)
    from results import (  # type: ignore[no-redef]
        ROUTE_ANALYTIC, ROUTE_CHARGES, ROUTE_FINITE_DIFFERENCE, ROUTE_NONE,
        ROUTE_OPTICAL)
    from mode_selection import (  # type: ignore[no-redef]
        frequency_range_words, listed_modes)
    from vibration import (  # type: ignore[no-redef]
        modes_words, raman_step_words)
    from references import cited_keys  # type: ignore[no-redef]
if TYPE_CHECKING:            # annotations only -- importing
    # vibration_deck at run time would cycle (it imports this), and the
    # other is named in annotations and never called: this module travels
    # beside a SIESTA vibration job (`runwrap.members`), where
    # it is not importable.
    from ..pyscf.vibration_deck import VibrationConfigView
    from ..structure import Structure


def render_methods_md(
    cfg: "VibrationConfigView",
    *,
    fragment_md: str = "",
    struct: Optional[Structure] = None,
) -> str:
    """Compose the Markdown Methods paragraph for the given config.

    Parameters
    ----------
    cfg
        The vibration deck's config view being rendered.  Drives every
        prose decision: functional / basis / dispersion / the probe's
        selection, nodes and temperature / frequency window.
    fragment_md
        The engine's own sentences, handed in by the caller that knows its
        engine (the PySCF deck passes
        :func:`molbuilder.pyscf.vibration_emitters.
        pyscf_methods_fragment`): its Hessian, its Raman sentence with
        its step, its density fitting.  Empty means none.
    struct
        The :class:`Structure` the run is of: the count clause -- how many
        atoms, free and held, how many modes and how many whole-body
        motions were projected out (R2, from the one derivation) -- and
        the count of the modes an explicit probe list names
        (`selection.listed_modes`) are said from it.  Without one there is
        no count: no count clause, and the probe's paragraph says the
        modes listed, not how many of them the run has.

    Returns
    -------
    str
        Markdown ready to drop into a manuscript draft.  Two surfaces
        carry it: the deck's own header docstring, and the Results
        panel's "Methods text" block.

        Composed before the run, so which dmu/dR route a run took cannot
        be known here -- it is settled inside the job -- and
        :func:`with_ir_route` adds that sentence at load, where the
        results are in hand.  `references.cited_keys` on the text
        gives the bibliography-key list.
    """
    parts: List[str] = []
    parts.append("## Methods\n")

    # ------------------------------------------------------------------ #
    # Paragraph 1: vibrational analysis setup (always emitted)
    # ------------------------------------------------------------------ #
    p1 = _paragraph_vibrational(cfg, struct=struct)
    parts.append(p1)

    # ------------------------------------------------------------------ #
    # Engine-specific fragment (optional)
    # ------------------------------------------------------------------ #
    if fragment_md:
        parts.append(fragment_md)

    # ------------------------------------------------------------------ #
    # Paragraph 2: per-mode electronic structure (skipped when
    # selector == "skip" -- nothing was / will be computed there).
    # ------------------------------------------------------------------ #
    if cfg.es_mode_selection != "skip":
        p2 = _paragraph_electronic_structure(cfg, struct=struct)
        parts.append(p2)

    # ------------------------------------------------------------------ #
    # Trailing bibliography (BibTeX keys, one per line).  Composed
    # from the keys present in the text we just built so a reader of
    # the emitted script has the full list inline.
    # ------------------------------------------------------------------ #
    body = "\n\n".join(parts)
    bib_keys = cited_keys(body)
    if bib_keys:
        bib_lines = ["**Bibliography** (verified in `docs/science/"
                     "references.bib`):"]
        for k in bib_keys:
            bib_lines.append(f"- `{k}`")
        body = body + "\n\n" + "\n".join(bib_lines)

    return body


def ir_route_sentence(ir_route: str,
                      fd_step_ang: Optional[float] = None) -> str:
    """The one Methods fact that cannot be known when Methods is written.

    `render_methods_md` runs in the deck composer, on the host, BEFORE
    the job exists -- and which dmu/dR route runs is a property of the
    env the deck lands in (the analytic one needs
    ``pyscf.prop.infrared``, which no PyPI release carries).  So the
    paragraph itself stays route-neutral, which is the only honest thing
    it can be, and this sentence is added later by whoever holds the
    RESULTS.

    One home for the wording, called from the load path, so the prose a
    reader copies into a paper and the provenance the viewer shows can
    never drift into two different claims.  Returns "" when there is
    nothing to say.
    """
    # THE SENTENCE NAMES ITS SUBJECT: it is placed at the paragraph's end,
    # after the probe's sentences on a probe run, where "these" would name
    # the probe's data.
    if ir_route == ROUTE_ANALYTIC:
        return ("The dipole-moment derivatives were evaluated analytically, "
                "from the coupled-perturbed self-consistent-field response "
                "also used for the force constants.")
    if ir_route == ROUTE_FINITE_DIFFERENCE:
        step = (f" (±{fd_step_ang:g} Å per Cartesian coordinate)"
                if fd_step_ang else "")
        return (f"The dipole-moment derivatives were evaluated by central "
                f"finite differences{step}.")
    return ""


def with_ir_route(methods_md: str, ir_route: str,
                  fd_step_ang: Optional[float] = None) -> str:
    """``methods_md`` with the route sentence placed in the paragraph.

    Before the bibliography, never after it: a trailing sentence under a
    reference list reads as a footnote to the references rather than as
    part of the method.
    """
    return _with_sentence(methods_md, ir_route_sentence(ir_route,
                                                         fd_step_ang))


#: HOW A RESULT'S STRENGTHS WERE OBTAINED, in the run summary's words
#: (`web/spectra.md` § 9b.3) -- a row for each route a result records
#: (`results.IR_ROUTES`, `results.RAMAN_ROUTES`), beside the Methods
#: paragraph's sentences for the same routes: one home for the wording, so
#: the summary a reader sees and the paragraph a reader copies name one
#: route.  The load door serves them (`ir_route_words`, `raman_route_words`)
#: and the page draws them.
IR_ROUTE_WORDS = {
    ROUTE_CHARGES: "from the run's charges",
    ROUTE_ANALYTIC: "computed — analytic ∂μ/∂R (no extra SCFs)",
    ROUTE_FINITE_DIFFERENCE: "computed — finite-difference dipoles",
    ROUTE_NONE: "computed — route not recorded",
}
RAMAN_ROUTE_WORDS = {
    ROUTE_OPTICAL: ("SIESTA's optical calculation at ±δQ along each mode "
                    "computed"),
    ROUTE_FINITE_DIFFERENCE: "computed — finite-difference polarizabilities",
    ROUTE_NONE: "none computed — the Methods paragraph says why",
}


def raman_route_words(raman_route: str,
                      fd_step_ang: Optional[float] = None) -> str:
    """The run summary's words for a result's Raman route
    (:data:`RAMAN_ROUTE_WORDS`), the step of its finite differences beside
    them where the result states one."""
    step = (f" (±{fd_step_ang:g} Å)"
            if raman_route == ROUTE_FINITE_DIFFERENCE and fd_step_ang is not None
            else "")
    return RAMAN_ROUTE_WORDS[raman_route] + step


def _with_sentence(methods_md: str, sentence: str) -> str:
    """``methods_md`` with ``sentence`` placed at the end of the paragraph,
    before the bibliography."""
    if not sentence or not methods_md:
        return methods_md
    marker = "\n**Bibliography**"
    if marker in methods_md:
        head, _, tail = methods_md.partition(marker)
        return f"{head.rstrip()} {sentence}\n{marker}{tail}"
    return f"{methods_md.rstrip()} {sentence}\n"


def _direction_words(view: Mapping[str, Any]) -> str:
    """The light's direction a view names, in the one wording every view
    and the page name it by (`infrared.direction_words`)."""
    # ON THE HOST ALONE, as the two view sentences that ask it: the
    # infrared's module does not travel beside a job.
    from .infrared import direction_words
    return direction_words(view["direction"])


def infrared_view_sentence(view: Mapping[str, Any]) -> str:
    """The sentence naming the infrared a page shows of a result
    (`web/spectra.md` § 3.2): the free atoms and their partition, or the
    whole system's dipole change, and how the molecule meets the light -- held, in one orientation, along the light's direction,
    three times the orientation average; or free, nothing held, the
    orientation average itself (`science/vibrational-optical-response.md`
    § 2.3)."""
    from .infrared import ORIENTATION_FREE, SOURCE_DIPOLE
    if view.get("source") == SOURCE_DIPOLE:
        # THE WHOLE SYSTEM'S DIPOLE names no partition (`web/spectra.md`
        # § 3.2) -- its view states none.
        head = ("The infrared shown is the whole system's, from the dipole "
                "change the engine computed along each mode")
    else:
        partition = charge_partition(str(view["partition"])).method
        head = (f"The infrared shown is that of {view['atoms_label']}, the "
                f"{len(view['atoms'])} atoms the vibration moved, from "
                f"their {partition} charges")
    if view.get("orientation") == ORIENTATION_FREE:
        return (f"{head}, averaged over orientations: no atom is held, so the "
                f"molecule tumbles, as a free molecule's infrared intensity "
                f"reports.")
    return (f"{head}, for light polarized along {_direction_words(view)}: "
            f"atoms are held, "
            f"so the molecule meets the light in one orientation -- three "
            f"times the orientation average a free molecule's infrared "
            f"intensity reports.")


def with_infrared_view(methods_md: str, view: Mapping[str, Any]) -> str:
    """``methods_md`` with :func:`infrared_view_sentence` placed in the
    paragraph -- composed at load, as the view is."""
    return _with_sentence(methods_md, infrared_view_sentence(view))


def _each_stage(judged: Optional[Mapping[str, Any]], words) -> Optional[str]:
    """ONE THING SAID STAGE BY STAGE -- each merged stage's ``words(stage)``,
    ``"freq: …; refine: …"`` -- where the column shown is the table across
    the stages (`spectra.raman_stages`) and its stages say it differently; a
    *Refine Raman* stage may set its own Raman step and Optical resolution
    (`engines/vibration-raman.md` § 4, item 3).  ``None`` where one wording
    holds for every stage, or no table is shown."""
    from .raman_stages import merged_with_view
    said = [(s["stage"], words(s))
            for s in merged_with_view((judged or {}).get("stages") or ())]
    if len({w for _n, w in said}) < 2:
        return None
    return "; ".join(f"{n}: {w}" for n, w in said)


def raman_view_sentence(view: Mapping[str, Any],
                        judged: Optional[Mapping[str, Any]] = None) -> str:
    """The sentence naming the Raman a page shows of a SIESTA result
    (`engines/vibration-raman.md` § 2): the route, the light's direction, the
    step each mode was pushed by, the laser, the width, that the dielectric
    function is of independent states with no local field
    (`science/vibrational-optical-response.md` § 3.3), and the cut each mode's
    verdict took with the widest gap beside it (§ 3.2b), in the words of the
    column shown -- ``judged``, where it was judged apart from ``view`` (the
    table across the stages, `spectra.raman_stages`;
    `engines/vibration-raman.md` § 4, item 5), else ``view`` itself -- or, with
    no real mode's strength to draw a cut from, that no verdict is taken.
    Where that table's stages were pushed by different steps or broadened to
    different widths, each stage's is named (:func:`_each_stage`)."""
    from .raman import width_words
    cut = (judged or view)["cut"]
    steps = _each_stage(judged, lambda s: s["step_words"])
    widths = _each_stage(
        judged, lambda s: (f"s = {s['broaden_words']} eV, the run's own "
                           f"{s['run_broaden_words']} eV"))
    step = (f"each stage's own step -- {steps}" if steps
            else view["step_words"])
    width = (f"each stage's own s -- {widths}" if widths else
             f"s = {width_words(view['broaden_ev'])} eV, the run's own s "
             f"being {width_words(view['run_broaden_ev'])} eV")
    return (f"The Raman strengths shown are R = |∂α/∂Q|², the squared "
            f"modulus of the polarizability's change along each mode for "
            f"light polarized along {_direction_words(view)} [Gillet2013]: "
            f"α from SIESTA's "
            f"dielectric function of independent states, with no local "
            f"field, at ±δQ along each mode (pushed by "
            f"{step}), complex at the laser's "
            f"{float(view['laser_nm']):g} nm "
            f"({float(view['photon_energy_ev']):.4f} eV) -- its real part by "
            f"Kramers–Kronig, its imaginary part the absorption there -- "
            f"the spectrum broadened as SIESTA's Optical.Broaden, a Gaussian "
            f"exp(-(E/s)²) of {width}. "
            f"They are strengths, not intensities: no laser-frequency or "
            f"temperature factor is applied. "
            + (f"Each mode's verdict is taken against the strongest real "
               f"mode's strength: {cut['words']}."
               if cut["cut_a4_amu"] is not None else
               f"No mode's verdict is taken: {cut['words']}."))


def siesta_raman_sentence(raman_route: str, raman=None, *,
                          imaginary_modes: Sequence[int],
                          left_out: Sequence[int] = (),
                          none_on: bool = False,
                          unplanned: bool = False) -> str:
    """The Methods paragraph's Raman sentence on SIESTA's route, by the
    route the run took and what it asked (`engines/vibration-raman.md` § 2;
    `engines/vibration-raman.md` § 3): its optical calls computed -- the
    strengths derived on request at a laser along each mode computed, the step
    they were pushed by, naming ``imaginary_modes``, the modes computed its
    rule could not take (`vibration.modes_the_step_could_not_take`), and the
    modes ``left_out``, their weight 0, as a message names modes
    (`vibration.modes_words`); ``none_on``, Raman asked and no mode on -- every
    mode's weight 0 -- so no optical calculation ran; ``unplanned``, Raman
    asked and the run's optical calls not planned yet -- a result written
    before its planning has run, never that none ran
    (`engines/vibration-siesta-run.md` § 8); Raman asked (``raman``, the
    deck's `vibration` block's) over a range that kept no mode, a run
    planned before every mode was; or none asked."""
    if raman_route == ROUTE_OPTICAL:
        step = raman_step_words(
            str(raman["step_rule"]),
            zero_point_fraction=raman["zero_point_fraction"],
            imaginary_modes=imaginary_modes)
        said = modes_words(left_out)
        left = (f" {said[:1].upper()}{said[1:]} "
                f"{'was' if len(left_out) == 1 else 'were'} left out: "
                f"{'its' if len(left_out) == 1 else 'their'} weight was 0."
                if left_out else "")
        return ("Raman strengths are derived on request, at a laser the "
                "reader names, from SIESTA's optical calculation "
                "(independent states, no local field) at ±δQ along each "
                f"mode computed, pushed by {step}.{left}")
    if unplanned:
        return ("Raman strengths were asked; the run's optical calls are "
                "not planned yet.")
    if none_on:
        return ("Raman strengths were asked; no mode was on -- every mode's "
                "weight was 0 -- so no optical calculation ran.")
    if raman is not None:
        where = frequency_range_words(raman.get("freq_min_cm1"),
                                      raman.get("freq_max_cm1"))
        return (f"Raman strengths were asked for the modes {where}; none of "
                f"the run's modes lies in that range, so no optical "
                f"calculation ran." if where else
                "Raman strengths were asked; the run reports no mode, so no "
                "optical calculation ran.")
    return "Raman strengths were not requested in this run."


def with_siesta_raman_route(methods_md: str, raman_route: str,
                            raman=None, *,
                            imaginary_modes: Sequence[int],
                            left_out: Sequence[int] = (),
                            none_on: bool = False,
                            unplanned: bool = False) -> str:
    """``methods_md`` with :func:`siesta_raman_sentence` placed in the
    paragraph."""
    return _with_sentence(methods_md,
                          siesta_raman_sentence(
                              raman_route, raman,
                              imaginary_modes=imaginary_modes,
                              left_out=left_out, none_on=none_on,
                              unplanned=unplanned))


def with_raman_view(methods_md: str, view: Mapping[str, Any],
                    judged: Optional[Mapping[str, Any]] = None) -> str:
    """``methods_md`` with :func:`raman_view_sentence` placed in the
    paragraph -- composed at load, as the view is, its cut the column's
    shown (``judged``)."""
    return _with_sentence(methods_md, raman_view_sentence(view, judged))


#: Each partition the force-constant run's charges may be taken by, as the
#: Methods paragraph names and cites it (`engines/vibration.md` § 5.10 ②;
#: `siesta_grammar.CHARGE_PARTITIONS`).
CHARGE_PARTITION_WORDS = {p.name: f"{p.method} [{p.citation}]"
                          for p in CHARGE_PARTITIONS}


def siesta_methods_text(*, displacement_bohr: float, n_free: int,
                        n_held: int, n_rigid: int, engine_version: str,
                        charge_partitions: Sequence[str] = ()) -> str:
    """The Methods paragraph for SIESTA's force-constant route
    (`engines/vibration.md` § 5.5), with the citation keys the science
    contract carries -- composed by the run's result writer once the run has said
    its version, the analysis how many motions it removed, and its output
    which partitions' charges it printed (``charge_partitions``)."""
    held = (f" {n_held} atom(s) were held fixed and no force constant was "
            f"taken with respect to them -- partial Hessian vibrational "
            f"analysis [Head1997, LiJensen2002], the block taken from the "
            f"forces of the full system [Besley2008]." if n_held else "")
    # THE REMOVED MOTIONS CITE THE MOBILE BLOCK HESSIAN WHERE ATOMS ARE HELD
    # (the user, 2026-12-02), on both engines (:func:`_paragraph_vibrational`
    # says it for PySCF): its stated concern is the global translations and
    # rotations of a partially held system (`science/references.bib`,
    # Ghysels2007).  A free system's are the standard Hessian's, cited
    # nothing here.
    removed = (f" The {n_rigid} whole-body motion(s) "
               f"{'the held geometry permits' if n_held else 'of the free system'}"
               f" were projected out before diagonalisation"
               f"{' [Ghysels2007]' if n_held else ''}."
               if n_rigid else "")
    ver = f" (SIESTA {engine_version})" if engine_version else ""
    named = [CHARGE_PARTITION_WORDS[p] for p in charge_partitions]
    # THE RAMAN SENTENCE IS THE RUN'S ROUTE'S (`with_siesta_raman_route`),
    # added once the run knows whether its optical calls were planned.
    intensities = (
        f" {' and '.join(named)} atomic charges were recorded at every "
        f"displacement, from which the free atoms' infrared is derived."
        if named else
        # A RESULT THAT KEEPS NO CHARGES IS A RUN THAT ASKED FOR NONE: one
        # that asked and printed none is refused (`siesta_vibration.
        # partial_charges_of`).
        " Infrared intensities were not requested in this run.")
    return (
        "## Methods\n\n"
        f"Harmonic force constants were obtained by central finite "
        f"differences of the analytic forces{ver}: each of the {n_free} "
        f"free atoms was displaced by ±{displacement_bohr:g} Bohr along "
        f"x, y and z (`MD.TypeOfRun FC`).{held} The resulting "
        f"{'partial ' if n_held else ''}Hessian was mass-weighted with isotope-averaged masses and "
        f"diagonalised.{removed}{intensities}"
    )


# --------------------------------------------------------------------- #
#  Internals                                                            #
# --------------------------------------------------------------------- #


#: Each dispersion choice as the literature writes it, and the papers that
#: define it: D3 itself [Grimme2010]; Becke-Johnson damping on top of it
#: [Grimme2011]; D4 [Caldeweyher2019].
_DISPERSION_PROSE = {
    "d3bj":   ("D3(BJ)", "Grimme2010, Grimme2011"),
    "d3zero": ("D3(0)", "Grimme2010"),
    "d4":     ("D4", "Caldeweyher2019"),
}


def _paragraph_vibrational(cfg: "VibrationConfigView",
                           *,
                           struct: Optional[Structure]) -> str:
    """The first paragraph, always written: the level of theory, the count
    clause and the infrared's method.  The Raman's method is the engine's
    fragment's, with its step (`engines/vibration.md` § 4.10)."""
    basis = cfg.basis
    # THE LEVEL OF THEORY AS RUN (engines/vibration.md § 4.10): the one
    # answer the deck's SCF construction asks, `is_dft`.  Hartree-Fock is
    # named with its SCF class (composed from the method and the spin
    # treatment, `pyscf/layout.scf_class`) and basis -- it has no
    # functional, whatever that item still holds.  The dispersion correction is named on either
    # method: HF takes it too, with parameters fitted for it (HF-D3(BJ)).
    if cfg.is_dft:
        fxc = cfg.functional
        # Functional-specific citation: B3LYP gets [Becke1993]; other
        # functionals would ideally cite their primary paper, but we
        # don't carry a per-functional citation map yet, so we cite
        # Becke1993 only for the B3 family.
        fxc_cite = " [Becke1993]" if fxc.upper().startswith("B3") else ""
        level = f"{fxc}/{basis}{fxc_cite}"
    else:
        level = f"Hartree-Fock ({cfg.scf_class})/{basis}"
    disp_clause = ""
    if cfg.dispersion != "none":
        name, cite = _DISPERSION_PROSE[cfg.dispersion]
        disp_clause = f" with the {name} dispersion correction [{cite}]"

    # THE COUNT CLAUSE -- and the one statement of the whole-body motions
    # projected out, citing the mobile block Hessian [Ghysels2007] where
    # atoms are held, as SIESTA's paragraph does (:func:`siesta_methods_text`)
    # -- only when there is a Structure to count from.
    atom_clause = ""
    if struct is not None:
        n_atoms = len(struct.elements)
        if n_atoms:
            n_free, n_rigid, n_modes = _modes_of(struct)
            cite = " [Ghysels2007]" if n_free < n_atoms else ""
            removed = (f" after projecting out the {n_rigid} whole-body "
                       f"motion(s) the geometry permits{cite}" if n_rigid
                       else "")
            atom_clause = (f" The system contains {n_atoms} atoms "
                           f"({n_free} free, {n_atoms - n_free} frozen "
                           f"during the Hessian), giving "
                           f"{n_modes} non-translational / non-rotational "
                           f"vibrational modes{removed}.")

    # IR.  DELIBERATELY ROUTE-NEUTRAL.  Methods text is composed at
    # EMIT time (the deck composer, before the run), and which dmu/dR route
    # runs is only settled inside the job -- the analytic one needs
    # `pyscf.prop.infrared`, a property of the env the deck lands in.
    # A sentence here claiming "analytic" would therefore be a claim
    # this code cannot keep, which is the one thing a Methods section
    # must never contain.  Both routes compute the same derivative and
    # project it the same way, so the sentence describes THAT, and the
    # route actually taken is reported beside the results
    # (`SpectraResults.ir_route`, shown in the viewer's run summary) and
    # added to this text at load (`with_ir_route`).
    ir_clause = ""
    if cfg.compute_ir:
        ir_clause = (" Infrared intensities (km mol⁻¹) were obtained "
                     "from dipole-moment derivatives with respect to "
                     "the nuclear Cartesian coordinates "
                     "[Komornicki1979], projected onto the "
                     "mass-weighted normal coordinates [Wilson1955].")

    return (f"Harmonic vibrational analysis was performed at the "
            f"{level} level{disp_clause}.{atom_clause}{ir_clause}")


def _modes_of(struct: Structure):
    """``(n_free, n_rigid, n_modes)`` of the run, PySCF's -- THE ONE COUNT
    prep's check states (`validation.spectra.modes_of`), imported here
    because this paragraph is written on this machine alone: the module
    travels for SIESTA's."""
    from ..validation.spectra import modes_of
    return modes_of(struct, "pyscf")


#: A NODE COUNT AS THE PARAGRAPH SAYS IT -- the counts offered
#: (`vibration.OFFERED_NODES`).
_COUNT_WORDS = {3: "three", 5: "five", 7: "seven"}


def _paragraph_electronic_structure(cfg: "VibrationConfigView", *,
                                    struct: Optional[Structure]) -> str:
    """The probe's paragraph: per-mode SCFs at the nodes of each mode's
    thermal state (`engines/vibration.md` § 4.8, `engines/vibration-record.md`
    § 4) -- written where a probe is asked (``cfg.es_mode_selection`` other
    than ``skip``)."""
    nodes = int(cfg.probe_nodes)
    temperature = float(cfg.probe_temperature_K)
    n_below = cfg.es_n_homo_below
    n_above = cfg.es_n_lumo_above

    sel = cfg.es_mode_selection
    if sel == "all":
        criterion = "every vibrational mode"
    elif sel == "explicit":
        # THE MODES THE LIST NAMES, as the run probes them, by the one count
        # (`selection.listed_modes`, of R2's count of the run's modes): a
        # listed number that names no mode is dropped, and a list that names
        # none says nothing was computed -- never "a set of 0 modes".  With
        # no structure to count from, the list is said as listed.
        listed = list(cfg.explicit_modes)
        n_modes = (None if struct is None or not struct.elements
                   else _modes_of(struct)[2])
        named = (listed if n_modes is None
                 else listed_modes(listed, n_modes)[0])
        if not named:
            return ("No per-mode electronic-structure data were computed: "
                    + ("the list of modes to probe names none." if not listed
                       else f"the list names {modes_words(listed)}, and the "
                            f"run has {n_modes} mode"
                            f"{'' if n_modes == 1 else 's'}."))
        criterion = (f"the user-specified {modes_words(listed)}"
                     if n_modes is None else
                     f"a user-specified set of {len(named)} "
                     f"mode{'' if len(named) == 1 else 's'}")
    else:  # pragma: no cover (filtered above)
        criterion = "the selected modes"

    window_clause = _frequency_window_clause(cfg)

    count = _COUNT_WORDS.get(nodes, str(nodes))
    para = (f"For {criterion}{window_clause}, per-mode electronic-"
            f"structure data were computed at the {count} Gauss–Hermite "
            f"nodes of each mode's thermal distribution at {temperature:g} K "
            f"[AbramowitzStegun1964] -- the geometry displaced along the "
            f"mass-weighted normal mode to each node, the middle node the "
            f"equilibrium structure"
            + (", the outer ones at ±√3 times the mode's thermal spread"
               if nodes == 3 else "")
            + f".  At each node the SCF was converged at the same level "
            f"as the equilibrium structure, and the frontier orbital "
            f"energies (HOMO-{n_below} through LUMO+{n_above}) were "
            f"recorded with each level's average over the distribution and "
            f"its shift from the equilibrium value.  This data supports "
            f"downstream electron-phonon coupling analysis for "
            f"inelastic-transport modelling [Galperin2007, "
            f"Frederiksen2007].")
    return para


def _frequency_window_clause(cfg: "VibrationConfigView") -> str:
    """Inline phrase describing the frequency window when one is in
    effect, in the one wording of a window
    (`selection.frequency_range_words`).
    Empty string when no window or selector=explicit (window is ignored
    there)."""
    if cfg.es_mode_selection == "explicit":
        return ""
    words = frequency_range_words(cfg.freq_min_cm1, cfg.freq_max_cm1)
    return f" with frequencies {words}" if words else ""


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.parse.engines.siesta_grammar",
                "molbuilder.references",
                "molbuilder.spectra.results", "molbuilder.spectra.selection",
                "molbuilder.vibration")


__all__ = ["render_methods_md"]
