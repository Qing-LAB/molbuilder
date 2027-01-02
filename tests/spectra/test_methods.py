"""Methods-section composer tests: citation-key extraction +
``render_methods_md`` and its engine fragment.

`engines/vibration.md` § 4.10.  These tests verify the Methods prose
that ships embedded in the emitted script and beside the result:

  * citation keys parse cleanly from the prose's [Foo, Bar] markers;
  * the one renderer, composed before the run, emits the configured
    method/basis/dispersion text + the structure-conditional phrasings
    ("5 fixed Au atoms"); the level of theory under Hartree-Fock is
    asserted on a prepared deck's Methods text
    (`tests/test_vibration_render_gate.py`);
  * the engine fragment, handed over as text, is composed in.

No PySCF / SCF anywhere -- prose composition only.
"""

from __future__ import annotations

import numpy as np
import pytest


from support.road import water_in_vacuum
from tests.spectra._helpers import _spectra_cfg
from molbuilder.structure import FROZEN_LABEL, Structure


# --------------------------------------------------------------------- #
#  The Methods composer (methods.py)                                    #
#                                                                       #
#  Pure prose generation; no engine I/O.                                #
# --------------------------------------------------------------------- #


class TestCitedKeys:
    """`references.cited_keys`, the one reading of how a text cites a key,
    asked by the methods text's trailing bibliography, the
    SpectraResults.bibliography_keys field and the References index: each
    form it reads, one by one."""

    def test_a_backticked_key_and_references_bib_are_citations(self):
        """The chapters' two other forms -- a backticked key, and a key
        after ``references.bib:`` -- and a key of any shape the
        bibliography holds (``DLMF``, ``vanSetten2018``); never a link's
        text."""
        from molbuilder.references import cited_keys
        text = ("see [`DLMF`], references.bib: vanSetten2018, "
                "[Head1997, LiJensen2002] and [Becke1993](http://x)")
        assert cited_keys(text) == ["DLMF", "vanSetten2018", "Head1997",
                                    "LiJensen2002"]

    def test_basic_extraction(self):
        from molbuilder.references import cited_keys
        text = "We cite [Sun2020] and also [Becke1993]."
        assert cited_keys(text) == ["Sun2020", "Becke1993"]

    def test_section_suffix_stripped(self):
        """`[Key §section]` patterns -- the §-clause is prose, the
        key alone is what resolves against references.bib."""
        from molbuilder.references import cited_keys
        text = "anharmonic-cubic mixing < 1% [Mills1972 §2.4]"
        assert cited_keys(text) == ["Mills1972"]

    def test_deduplication_preserves_first_occurrence(self):
        from molbuilder.references import cited_keys
        text = "[Sun2020] then [Becke1993] then [Sun2020] again."
        assert cited_keys(text) == ["Sun2020", "Becke1993"]

    def test_empty_or_no_citations(self):
        from molbuilder.references import cited_keys
        assert cited_keys("") == []
        assert cited_keys("no citations here") == []
        # The regex requires the first char to be a letter -- digit-
        # leading "keys" don't match (BibTeX style: AuthorYYYY).
        assert cited_keys("[123numeric] [9Sun2020]") == []
        # A purely alphabetic bracket-word like [array] DOES look like
        # a citation key structurally and will be extracted; that's
        # accepted as the cost of a permissive author key pattern.
        assert cited_keys("an [array] of words") == ["array"]

    def test_underscores_allowed_in_keys(self):
        """BibTeX keys can contain underscores -- e.g. `Sun_2020`."""
        from molbuilder.references import cited_keys
        assert cited_keys("[Foo_Bar2020]") == ["Foo_Bar2020"]

    def test_separate_brackets(self):
        """Each `[Key]` bracket pair contributes its key."""
        from molbuilder.references import cited_keys
        assert cited_keys("[Galperin2007] [Frederiksen2007]") \
            == ["Galperin2007", "Frederiksen2007"]

    def test_comma_separated_keys_in_one_bracket_split(self):
        """`[Foo, Bar]` is common physics/chem prose style.  Each
        comma-separated key contributes its key, preserving
        first-appearance order."""
        from molbuilder.references import cited_keys
        assert cited_keys("PySCF [Sun2020, Sun2018] is widely used.") \
            == ["Sun2020", "Sun2018"]

    def test_comma_separated_keys_dedupe_against_earlier(self):
        from molbuilder.references import cited_keys
        assert cited_keys(
            "[Sun2020] then [Sun2020, Sun2018]"
        ) == ["Sun2020", "Sun2018"]

    def test_three_comma_separated_keys(self):
        from molbuilder.references import cited_keys
        assert cited_keys("[A2020, B2021, C2022]") == ["A2020", "B2021", "C2022"]


class TestRenderMethodsMdPreRun:
    """The one path -- composed before the run: the prose describes what
    *will* be done with the configured knobs, in the deck's header and
    beside the result."""

    def test_minimal_config_produces_paragraph(self):
        """Default config (selector=skip, no probe) -> the one first
        paragraph, with functional + basis + dispersion mentions."""
        from molbuilder.spectra.methods import render_methods_md
        cfg = _spectra_cfg()
        md = render_methods_md(cfg)
        assert "## Methods" in md
        # Default level: B3LYP / def2-SVP / D3(BJ).
        assert "B3LYP" in md
        assert "def2-SVP" in md
        assert "D3(BJ)" in md
        # selector=skip -> NO per-mode-ES paragraph.
        assert "per-mode electronic" not in md.lower()

    @pytest.mark.parametrize("disp, name, keys", [
        ("d3bj", "D3(BJ)", "Grimme2010, Grimme2011"),
        ("d3zero", "D3(0)", "Grimme2010"),
        ("d4", "D4", "Caldeweyher2019"),
    ])
    def test_each_dispersion_is_named_and_cited_by_its_own_papers(
            self, disp, name, keys):
        """D3 is Grimme2010, Becke-Johnson damping on top of it Grimme2011,
        D4 Caldeweyher2019 (`engines/vibration.md` § 4.10) -- and every key
        the paragraph cites resolves in the one bibliography, so a
        manuscript's reference list gets entries, not dangling keys."""
        from molbuilder.references import known_keys
        from molbuilder.references import cited_keys
        from molbuilder.spectra.methods import render_methods_md
        md = render_methods_md(_spectra_cfg(dispersion=disp))
        assert f"with the {name} dispersion correction [{keys}]" in md, md
        missing = set(cited_keys(md)) - set(known_keys())
        assert not missing, missing

    def test_dispersion_none_omits_dispersion_clause(self):
        from molbuilder.spectra.methods import render_methods_md
        cfg = _spectra_cfg(dispersion="none")
        md = render_methods_md(cfg)
        assert "dispersion" not in md.lower()

    def test_compute_raman_false_omits_raman_prose(self):
        """diagnostic / Hessian-only run -> no dα/dR clause."""
        from molbuilder.spectra.methods import render_methods_md
        cfg = _spectra_cfg(compute_raman=False, compute_ir=False)
        md = render_methods_md(cfg)
        assert "Raman activities" not in md
        assert "Komornicki1979" not in md

    def test_the_raman_method_is_said_once_by_the_engines_sentence(self):
        """`engines/vibration.md` § 4.10: the engine's own fragment says the
        Raman sentence, with its step; the composer says none -- so a
        Raman run's paragraph states its method once, cited
        [Komornicki1979].  THE SILENT FAILURE: a paragraph pasted into a
        paper describing one finite difference twice, in two wordings."""
        from molbuilder.pyscf.vibration_emitters import pyscf_methods_fragment
        from molbuilder.spectra.methods import render_methods_md
        cfg = _spectra_cfg(compute_raman=True, compute_ir=False)
        assert "Raman" not in render_methods_md(cfg)
        md = render_methods_md(cfg, fragment_md=pyscf_methods_fragment(cfg))
        assert md.count("central finite differences") == 1, md
        assert "Komornicki1979" in md
        # THE PROJECTION ONTO THE NORMAL COORDINATES cited with it, on a
        # Raman run that asks no infrared too (SC2-5).
        assert "Wilson1955" in md, md

    @pytest.mark.parametrize("asked, nodes, temperature", [
        ({}, "three", "298.15 K"),
        ({"probe_nodes": 5, "probe_temperature_K": 77.0}, "five", "77 K"),
    ])
    def test_selector_all_emits_es_paragraph(self, asked, nodes, temperature):
        """`engines/vibration.md` § 4.10, `engines/vibration-record.md` § 4: the probe's paragraph
        says where it computed -- the nodes of each mode's thermal state at
        the probe's temperature, the Gauss-Hermite rule cited -- never a
        push of a length.  THE SILENT FAILURE: a Methods text naming a
        displacement the run never made."""
        from molbuilder.spectra.methods import render_methods_md
        cfg = _spectra_cfg(es_mode_selection="all", **asked)
        md = render_methods_md(cfg)
        assert "every vibrational mode" in md
        assert "Galperin2007" in md
        assert "Frederiksen2007" in md
        assert "AbramowitzStegun1964" in md
        assert f"{nodes} Gauss–Hermite nodes" in md, md
        assert f"thermal distribution at {temperature}" in md, md
        assert "Mills1972" not in md and " Å [" not in md, md

    def test_with_no_structure_an_explicit_list_is_said_as_listed(self):
        """`engines/vibration.md` § 4.10: the paragraph counts the modes a
        list names of the run's (R2) -- with no structure to count from,
        it says the modes as listed, read from the text by the one reader
        ("3, 5-7, 12" is 3, 5, 6, 7 and 12), and counts none.  THE SILENT
        FAILURE: "a user-specified set of 5 modes" for a run that may have
        one of them."""
        from molbuilder.spectra.methods import render_methods_md
        cfg = _spectra_cfg(es_mode_selection="explicit",
                            es_explicit_indices="3, 5-7, 12")
        md = render_methods_md(cfg)
        assert "For the user-specified modes 3, 5, 6, 7 and 12," in md, md
        assert "set of" not in md, md

    def test_an_explicit_list_is_counted_as_the_modes_it_names(self):
        """`engines/vibration.md` § 4.8: a listed number that names no mode
        is dropped from the selection, so the paragraph counts the modes the
        run probes -- of water's three (R2), "3, 5-7, 12" names mode 3
        alone.  THE SILENT FAILURE: a paper's Methods claiming five modes
        probed where the run's file holds one."""
        from molbuilder.spectra.methods import render_methods_md
        cfg = _spectra_cfg(es_mode_selection="explicit",
                            es_explicit_indices="3, 5-7, 12")
        md = render_methods_md(cfg, struct=water_in_vacuum())
        assert "user-specified set of 1 mode," in md, md

    def test_frequency_window_clause_both_bounds(self):
        from molbuilder.spectra.methods import render_methods_md
        cfg = _spectra_cfg(es_mode_selection="all",
                            freq_min_cm1=500.0, freq_max_cm1=2000.0)
        md = render_methods_md(cfg)
        assert "500" in md and "2000" in md
        assert "cm⁻¹" in md

    def test_frequency_window_one_sided(self):
        """A window open at its top says its one bound and no other: the
        paragraph names the number given and invents no upper bound.  THE
        SILENT FAILURE: a window open at its top rendered with a second
        number, or without the one given."""
        from molbuilder.spectra.methods import render_methods_md
        cfg = _spectra_cfg(es_mode_selection="all", freq_min_cm1=1500.0)
        md = render_methods_md(cfg)
        assert "1500" in md and "cm⁻¹" in md, md
        assert "2000" not in md and " to " not in md.split("1500", 1)[1][:12], md

    def test_frequency_window_ignored_for_explicit(self):
        """selector=explicit ignores the freq window;
        the prose shouldn't claim a window restriction that won't
        actually be enforced."""
        from molbuilder.spectra.methods import render_methods_md
        cfg = _spectra_cfg(es_mode_selection="explicit",
                            es_explicit_indices="1, 2",
                            freq_min_cm1=1000.0,
                            freq_max_cm1=2000.0)
        md = render_methods_md(cfg)
        # No "within 1000-2000 cm⁻¹" clause -- the window doesn't
        # apply to explicit selections.
        assert "1000-2000" not in md
        assert "within the 1000" not in md

    def test_non_b3_functional_omits_becke_citation(self):
        """Becke1993 is the B3-family paper; cite it only when the
        functional is in that family."""
        from molbuilder.spectra.methods import render_methods_md
        cfg = _spectra_cfg(functional="PBE0")
        md = render_methods_md(cfg)
        assert "Becke1993" not in md

    def test_bibliography_listed_at_end(self):
        from molbuilder.spectra.methods import render_methods_md
        cfg = _spectra_cfg(es_mode_selection="all")
        md = render_methods_md(cfg)
        assert "**Bibliography**" in md
        # The bibliography section appears AFTER the prose
        # (so a reader scrolling top-to-bottom hits the keys last).
        bib_pos = md.index("**Bibliography**")
        # All inline citations precede the bibliography.
        first_cite = md.index("[")
        assert first_cite < bib_pos


class TestRenderMethodsMdFragment:
    """The composer is engine-IGNORANT: the caller supplies the
    engine-specific paragraph as TEXT (``fragment_md``), and the
    composer interleaves it between the generic paragraphs.  The
    producer (the vibration deck) knows its own engine -- it passes
    :func:`molbuilder.pyscf.vibration_emitters.pyscf_methods_fragment`.
    Citation keys from the fragment flow into the trailing
    bibliography just like the generic prose's keys."""

    def test_fragment_appears_in_output(self):
        from molbuilder.spectra.methods import render_methods_md
        md = render_methods_md(_spectra_cfg(), fragment_md=(
            "The analytic Hessian was obtained via "
            "`pyscf.hessian.rks` [Sun2020]."))
        assert "pyscf.hessian.rks" in md

    def test_fragment_citations_join_bibliography(self):
        """A citation key that appears only in the fragment must
        still land in the trailing **Bibliography** list."""
        from molbuilder.spectra.methods import render_methods_md
        md = render_methods_md(_spectra_cfg(), fragment_md=(
            "Custom citation only here: [Sun2018]."))
        bib_section = md.split("**Bibliography**", 1)[1]
        assert "Sun2018" in bib_section

    def test_empty_fragment_is_omitted_whole(self):
        """No fragment means no engine paragraph and no placeholder --
        the default, and what a stripped test environment sees."""
        from molbuilder.spectra.methods import render_methods_md
        md = render_methods_md(_spectra_cfg())
        assert "pyscf.hessian" not in md

    def test_the_deck_s_real_fragment_composes(self):
        """The one production caller's fragment: PySCF named with its
        package citations, the Hessian module matched to the method
        class, Raman prose riding only when compute_raman is on."""
        from molbuilder.spectra.methods import render_methods_md
        from molbuilder.pyscf.vibration_emitters import pyscf_methods_fragment
        # Closed-shell: a PySCF vibration offers `restricted` alone
        # (`engines/template.md` § 6.3a), so the reachable class is RKS.
        cfg = _spectra_cfg(compute_raman=True)
        md = render_methods_md(cfg, fragment_md=pyscf_methods_fragment(cfg))
        assert "pyscf.hessian.rks" in md
        assert "[Sun2020, Sun2018]" in md
        assert "Komornicki1979" in md
        bib = md.split("**Bibliography**", 1)[1]
        assert "Sun2018" in bib and "Komornicki1979" in bib

class TestRenderMethodsMdWithStruct:
    """Atom-count phrasing is gated on Structure availability."""

    def test_struct_none_omits_atom_clause(self):
        from molbuilder.spectra.methods import render_methods_md
        md = render_methods_md(_spectra_cfg())
        assert "free, " not in md  # no "(N free, M held fixed)" clause
        # When struct is None, the first paragraph has no atom counts.
        assert "non-translational" not in md

    @pytest.mark.parametrize("struct,atoms,modes", [
        # Five atoms, bent, not collinear: a linear chain has five rigid
        # motions and the clause counts 3N - 6 for a bent one -- 9.
        (lambda: Structure(elements=["H"] * 5,
                           positions=np.array([[1.2 * i, 0.4 * (i % 2), 0.0]
                                               for i in range(5)])),
         "5 atoms", "9 non-translational"),
        # The road's water: 3*3 - 6 = 3.
        (water_in_vacuum, "3 atoms", "3 non-translational"),
    ], ids=["five-atoms-bent", "water"])
    def test_a_structure_gives_the_atom_clause(self, struct, atoms, modes):
        """When a Structure is provided, the prose names its atoms and the
        3N-6 mode count of a bent molecule, none held (`engines/
        vibration.md` § 4.10).  THE SILENT FAILURE: a Methods paragraph
        pasted into a paper counting atoms or modes the run did not have."""
        from molbuilder.spectra.methods import render_methods_md
        md = render_methods_md(_spectra_cfg(), struct=struct())
        assert atoms in md
        assert modes in md

    @pytest.mark.parametrize("elements,positions,held,free,frozen", [
        # 4 Au + 3 organic = 7 atoms; freeze the four Au -> 3 free.
        (["Au", "Au", "Au", "Au", "C", "H", "H"],
         [[float(i), 0.0, 0.0] for i in range(7)], [0, 1, 2, 3],
         "3 free", "4 frozen"),
        # The two Au atoms, 0 and 1, of four -> 2 free.
        (["Au", "Au", "C", "H"],
         [[0., 0., 0.], [2., 0., 0.], [4., 0., 0.], [5., 0., 0.]], [0, 1],
         "2 free", "2 frozen"),
    ], ids=["four-of-seven-held", "two-of-four-held"])
    def test_held_atoms_leave_the_free_count(self, elements, positions, held,
                                             free, frozen):
        """Frozen atoms subtract from the free count (`engines/vibration.md`
        § 4.10).  Named by INDEX -- the region store holds indices and the
        deck writes those into geomeTRIC's constraints file.  ONE STRUCTURE
        for the deck's view and its paragraph, as the deck renders them
        (`vibration_deck`: the view is built from the structure the
        paragraph is given)."""
        from molbuilder.spectra.methods import render_methods_md
        struct = Structure(elements=elements, positions=np.array(positions),
                           regions={FROZEN_LABEL: held})
        cfg = _spectra_cfg(struct=struct)
        md = render_methods_md(cfg, struct=struct)
        assert free in md
        assert frozen in md

    def test_a_linear_molecule_gets_3N_MINUS_5(self):
        """CO2 has FOUR vibrations, not three.

        A linear molecule has two rotational degrees of freedom, not three --
        spinning it about its own axis moves nothing -- so 3N-5 vibrations
        survive the projection, not 3N-6. The paragraph said 3N-6 for
        everything until 2026-09-11: for the CO2 run that produced this
        finding it claimed 3 modes while the run's own `spectra.json` listed
        4, and for any diatomic it claimed 0 while the run listed 1.

        The COMPUTATION was never wrong -- PySCF's `harmonic_analysis`
        projects "the 6 (or 5 for linear molecules)" itself. Only the prose
        was, and a Methods paragraph is written to be pasted into a paper.
        """
        from molbuilder.spectra.methods import render_methods_md
        from molbuilder.structure import Structure
        co2 = Structure(
            elements  = ["O", "C", "O"],
            positions = np.array([[-1.163, 0., 0.],
                                  [ 0.,    0., 0.],
                                  [ 1.163, 0., 0.]]),
        )
        md = render_methods_md(_spectra_cfg(), struct=co2)
        assert "4 non-translational" in md, (
            "a linear triatomic has 3N-5 = 4 vibrational modes; the Methods "
            f"paragraph says otherwise:\n{md}"
        )

        n2 = Structure(elements=["N", "N"],
                       positions=np.array([[0., 0., 0.], [1.10, 0., 0.]]))
        md2 = render_methods_md(_spectra_cfg(), struct=n2)
        assert "1 non-translational" in md2, (
            f"a diatomic has exactly one vibration:\n{md2}"
        )

    def test_the_engine_fragment_names_no_projection_COUNT(self):
        """The count belongs where the GEOMETRY is, and nowhere else.

        `pyscf_methods_fragment` is handed `cfg` alone -- it cannot tell a
        linear molecule from a bent one -- so it said "the six
        translational/rotational eigenvectors" for every system. Two places
        naming one number is how they came to disagree.
        """
        from molbuilder.pyscf.vibration_emitters import pyscf_methods_fragment
        frag = pyscf_methods_fragment(_spectra_cfg())
        assert "six" not in frag.lower(), (
            f"the fragment states a projection count it cannot know:\n{frag}"
        )


#: THE SENTENCE SAYING THE WHOLE-BODY MOTIONS WERE REMOVED, a row per engine
#: and held set (`engines/vibration.md` § 4.10, § 5.5): water, six motions
#: removed free, three with its oxygen held -- cited [Ghysels2007], the mobile
#: block Hessian, where atoms are held, nothing where none is (the user,
#: 2026-12-02), on both engines.
_PROJECTION = {
    "PySCF, the oxygen held": ("pyscf", [0], (
        "after projecting out the 3 whole-body motion(s) the geometry "
        "permits [Ghysels2007].")),
    "PySCF, nothing held": ("pyscf", [], (
        "after projecting out the 6 whole-body motion(s) the geometry "
        "permits.")),
    "SIESTA, the oxygen held": ("siesta", [0], (
        "The 3 whole-body motion(s) the held geometry permits were projected "
        "out before diagonalisation [Ghysels2007].")),
    "SIESTA, nothing held": ("siesta", [], (
        "The 6 whole-body motion(s) of the free system were projected out "
        "before diagonalisation.")),
}


@pytest.mark.parametrize("row", list(_PROJECTION))
def test_the_whole_body_projection_is_said_once_cited_where_atoms_are_held(
        row):
    """`engines/vibration.md` § 4.10 and § 5.5: each engine's paragraph
    says once that the whole-body motions were projected out -- PySCF's
    count clause, from the one derivation (R2), the engine's fragment
    repeating none of it; SIESTA's from the count its analysis removed --
    citing the mobile block Hessian [Ghysels2007] only where atoms are
    held, never the 2008 conference abstract.  THE SILENT FAILURES: a
    paragraph pasted into a paper saying one projection twice, the citation
    on one of the two; a free molecule's standard projection credited to a
    partial-Hessian paper; the two engines citing it differently."""
    from molbuilder.pyscf.vibration_emitters import pyscf_methods_fragment
    from molbuilder.spectra.methods import (render_methods_md,
                                           siesta_methods_text)
    engine, held, said = _PROJECTION[row]
    if engine == "pyscf":
        struct = water_in_vacuum().replace(
            regions={FROZEN_LABEL: held} if held else {})
        cfg = _spectra_cfg(struct=struct)
        md = render_methods_md(cfg, fragment_md=pyscf_methods_fragment(cfg),
                               struct=struct)
    else:
        md = siesta_methods_text(displacement_bohr=0.04,
                                 n_free=3 - len(held), n_held=len(held),
                                 n_rigid=3 if held else 6,
                                 engine_version="5.4.2")
    prose = md.split("**Bibliography**")[0]
    assert prose.count("projecting out" if engine == "pyscf"
                       else "projected out") == 1, prose
    assert said in prose, prose
    assert prose.count("[Ghysels2007]") == (1 if held else 0), prose
    assert "Ghysels2008" not in md, md


@pytest.mark.parametrize("route, step, said", [
    ("finite-difference", 0.005,
     "The dipole-moment derivatives were evaluated by central finite "
     "differences (±0.005 Å per Cartesian coordinate)."),
    ("analytic", None,
     "The dipole-moment derivatives were evaluated analytically, from the "
     "coupled-perturbed self-consistent-field response also used for the "
     "force constants."),
])
def test_the_infrared_routes_sentence_names_its_subject(route, step, said):
    """`engines/vibration.md` § 4.10: the load adds the route the infrared
    took at the paragraph's end -- after the probe's sentences on a probe
    run -- so the sentence names what it is about.  THE SILENT FAILURE:
    "These were evaluated by central finite differences" read after the
    probe's paragraph, about the probe's orbital energies."""
    from molbuilder.spectra.methods import render_methods_md, with_ir_route
    md = render_methods_md(_spectra_cfg(es_mode_selection="all"))
    prose = with_ir_route(md, route, step).split("\n**Bibliography**")[0]
    assert prose.rstrip().endswith("Frederiksen2007]. " + said), prose


@pytest.mark.parametrize("direction, words", [
    ("z", "z"),
    ([1.0, 1.0, 0.0], "(0.707, 0.707, 0)"),
])
def test_a_views_sentence_names_the_light_as_the_page_does(direction, words,
                                                          tmp_path):
    """`web/spectra.md` § 3.2: a light's direction is named one way
    everywhere -- its axis, else its unit vector to three decimals
    (`infrared.direction_words`) -- the Methods sentence a view adds as the
    page's own line: the carried CO₂'s infrared, its oxygen held, as the
    load door serves it (`infrared.infrared_view_of`, the view's wire
    form).  THE SILENT FAILURE: the page saying (0.707, 0.707, 0) and the
    paragraph pasted into a paper (0.707107, 0.707107, 0)."""
    from molbuilder.sidecars.spectra import read_vibration_result
    from molbuilder.spectra.infrared import infrared_view_of
    from molbuilder.spectra.methods import infrared_view_sentence
    from support.real_runs import carried
    result = read_vibration_result(carried(tmp_path, "CO2") / "01_freq"
                                   / "run-0" / "CO2.spectra.json")
    view = infrared_view_of(result, direction=direction,
                            run_state=None).to_wire()
    said = infrared_view_sentence(view)
    assert f"for light polarized along {words}: atoms are held" in said, said


def test_the_raman_sentence_names_each_stages_width_where_they_differ(
        tmp_path):
    """`engines/vibration-raman.md` § 4, items 3 and 5; `web/spectra.md` § 3.3:
    where the column shown is the table across the stages and a refinement
    broadened its spectra to another width -- or pushed its calls by another
    step -- the Methods sentence names each stage's, never the opened run's
    alone for strengths another stage computed; one wording where they
    agree.  The carried CO₂ at 633 nm read twice into the table's stage
    rows as its wire serves them (`raman_stages.StageRaman`), the second at
    twice its run's width, as a refinement that set its own Optical
    resolution is read.  THE SILENT FAILURE: a write-up stating one width
    for strengths broadened to two."""
    from molbuilder.spectra.methods import raman_view_sentence
    from molbuilder.spectra.raman import raman_view_of, width_words
    from molbuilder.spectra.raman_stages import StageRaman
    from support.real_runs import carried
    path = (carried(tmp_path, "CO2") / "01_freq" / "run-0"
            / "CO2.spectra.json")
    own = raman_view_of(path, laser_nm=633.0, states={}, run_state=None)
    wider = raman_view_of(path, laser_nm=633.0,
                          broaden_ev=2 * own.run_broaden_ev, states={},
                          run_state=None)

    def table(*views):
        return {"cut": own.to_wire()["cut"], "stages": [
            StageRaman(stage=name, run=f"0{k}_{name}/run-0",
                       force_constants_from=None, merged=True, apart="",
                       cutoff_ev=20.0, view=v).to_wire()
            for k, (name, v) in enumerate(zip(("freq", "refine"), views),
                                          start=1)]}
    view = own.to_wire()
    differ = raman_view_sentence(view, table(own, wider))
    assert (f"of each stage's own s -- freq: s = "
            f"{width_words(own.broaden_ev)} eV, the run's own "
            f"{width_words(own.run_broaden_ev)} eV; refine: s = "
            f"{width_words(wider.broaden_ev)} eV") in differ, differ
    assert f"(pushed by {own.step_words})" in differ, differ
    assert raman_view_sentence(view, table(own, own)) == \
        raman_view_sentence(view)


#: THE RUN'S RAMAN SENTENCE, a row per step (`engines/vibration-raman.md` § 2,
#: *The Methods paragraph*): the deck's `vibration` block's `raman`
#: (`engines/vibration.md` § 5.3) as the record step reads it,
#: the modes computed the step's rule could not take, and the step as the
#: sentence names it.
_RAMAN_STEP_SENTENCES = {
    "the force-constant displacement": (
        {"step_rule": "force_constant_step", "zero_point_fraction": None},
        (), "the force-constant displacement"),
    "half a zero-point amplitude": (
        {"step_rule": "zero_point_fraction", "zero_point_fraction": 0.5},
        (), "half of each mode's zero-point amplitude"),
    "an imaginary mode under the zero-point step": (
        {"step_rule": "zero_point_fraction", "zero_point_fraction": 0.5},
        (3,), "half of each mode's zero-point amplitude (mode 3, imaginary, with "
              "no zero-point amplitude: the force-constant displacement)"),
}


@pytest.mark.parametrize("row", list(_RAMAN_STEP_SENTENCES))
def test_the_runs_raman_sentence_names_the_step_as_taken(row):
    """`engines/vibration-raman.md` § 2: the Methods paragraph of a run
    whose optical calls were planned names the step they were pushed by, in
    its one wording (`vibration.raman_step_words`) -- and under the
    zero-point step the modes computed its rule could not take, given it as
    the plan step's log and the Raman view are (which modes those are is
    `vibration.modes_the_step_could_not_take`'s, pinned in
    `tests/test_vibration_mechanics.py`).  THE SILENT FAILURE: a sentence
    that drops the modes it is given, saying every mode was pushed by half
    its zero-point amplitude while an imaginary one, which has none, was pushed
    by the force constants' displacement."""
    from molbuilder.spectra.methods import siesta_raman_sentence
    raman, imaginary, step = _RAMAN_STEP_SENTENCES[row]
    raman = {"modes": "all", "freq_min_cm1": None, "freq_max_cm1": None,
             **raman}
    assert siesta_raman_sentence("optical", raman,
                                 imaginary_modes=imaginary) == (
        "Raman strengths are derived on request, at a laser the reader "
        "names, from SIESTA's optical calculation (independent states, no "
        f"local field) at ±δQ along each mode computed, pushed by {step}.")


def test_the_runs_raman_sentence_names_the_modes_left_out_or_none_on():
    """`engines/vibration-raman.md` § 3: every mode's calls are
    planned and the stage's weights choose which run -- the Methods
    sentence names the modes its weights left out, as a message names
    modes, never as pushed; and a run whose every call was left out says
    no mode was on and why -- every mode's weight was 0 -- so no optical
    calculation ran.  THE SILENT FAILURE: a paragraph that says every
    planned mode was computed."""
    from molbuilder.spectra.methods import siesta_raman_sentence
    raman = {"modes": "all", "freq_min_cm1": None, "freq_max_cm1": None,
             "step_rule": "force_constant_step", "zero_point_fraction": None}
    said = siesta_raman_sentence("optical", raman, imaginary_modes=(),
                                 left_out=(1, 4))
    assert said.endswith("pushed by the force-constant displacement. Modes "
                         "1 and 4 were left out: their weight was 0."), said
    assert siesta_raman_sentence("none", raman, imaginary_modes=(),
                                 none_on=True) == (
        "Raman strengths were asked; no mode was on -- every mode's weight "
        "was 0 -- so no optical calculation ran.")


def test_a_queued_runs_phases_it_does_not_hold_are_to_come(tmp_path):
    """A queued run's result must stand every phase it does not hold *to
    come*, none underway, or the page tells a run waiting in a queue that
    it recorded none (`engines/vibration.md` § 4.9).  The carried CO₂'s
    result, its Raman phase *empty* as a launch writes it for a run whose
    optical calls are not computed yet, read through the one door
    (`spectra.results.phases_of`) with its run *queued*."""
    from dataclasses import replace
    from molbuilder.sidecars.spectra import parse_spectra_json
    from molbuilder.spectra.results import (HELD, PHASE_COMPLETE,
                                            PHASE_EMPTY, PHASE_NOT_REQUESTED,
                                            TO_COME, UNDERWAY, phases_of)
    from support.real_runs import carried
    result = replace(parse_spectra_json(
        carried(tmp_path, "CO2") / "01_freq" / "run-0" / "CO2.spectra.json"),
        phase_raman=PHASE_EMPTY)
    phases = phases_of(result, "queued")
    assert phases.of("raman").standing == TO_COME, phases
    assert not any(p.standing == UNDERWAY for p in phases.each), phases
    assert all(p.standing == HELD for p in phases.each
               if p.flag in (PHASE_COMPLETE, PHASE_NOT_REQUESTED)), phases


# ── the HOMO rule -- ours, and it has a branch ──────────────────────────────

@pytest.mark.parametrize("mo_occ,expected,why", [
    ([2.0, 2.0, 0.0, 0.0],                    1, "restricted: 2 filled, 2 empty"),
    ([2.0],                                   0, "restricted: a single filled level"),
    ([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]],      1, "UNRESTRICTED: alpha+beta summed"),
    ([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]],      2, "unrestricted doublet: alpha goes higher"),
    ([2.0, 1.8, 0.3, 0.0],                    1, "fractional: 0.3 is not occupied"),
    ([2.0, 0.6, 0.4],                         1, "fractional: 0.6 is, 0.4 is not"),
    ([2.0, 0.0, 2.0],                         2, "unsorted occupancies: the HIGHEST index wins"),
])
def test_the_homo_is_the_highest_level_carrying_more_than_half_an_electron(
        mo_occ, expected, why):
    """SCIENCE. `homo_index` picks the highest MO with occupancy above 0.5 --
    summing spin channels first when the reference is unrestricted.

    THE FAILURE THIS CATCHES.  This index is molbuilder's, not PySCF's: PySCF
    reports occupation numbers and WE derive the HOMO from them. `web/spectra.md`
    § 3.1 has the level diagram, the HOMO-LUMO gap and the gap SHIFT all reading
    from it, with shifts of ~0.018 meV -- so an index off by one does not look
    like an error, it looks like a different answer.

    THE BRANCH IS THE POINT.  PySCF gives `mo_occ` as 1-D for RHF/RKS and as
    2-D `(alpha, beta)` for UHF/UKS. Miss the sum and every OPEN-SHELL
    calculation reports the beta channel's HOMO, or the alpha one, instead of
    the system's -- silently, and only for the open-shell half of the work.
    The two unrestricted rows are the ones that catch it.

    WHY THIS TEST CAN EXIST AT ALL.  The sidecar carries `homo_idx` WITHOUT
    the occupations it came from -- so the read side cannot check it, and
    `SpectraResults` validates only that the index is in range. The rule is a
    real function that the script imports from `mb_pyscf.pyz`, so the tests
    exercise the implementation that runs.
    """
    from molbuilder.spectra.pyscf_vibration import homo_index
    assert homo_index(mo_occ) == expected, why


def test_a_reference_with_no_occupied_levels_is_refused_not_indexed():
    """SCIENCE. No occupied MO means there is no HOMO -- refuse, rather than
    hand back an index into an empty selection.

    `np.max` of an empty array raises a bare `ValueError` about zero-size
    reduction, which reaches a person as a traceback naming numpy rather than
    their calculation. This says what is actually wrong.
    """
    from molbuilder.spectra.pyscf_vibration import homo_index
    with pytest.raises(ValueError, match="no occupied levels"):
        homo_index([0.0, 0.0, 0.0])




@pytest.mark.parametrize("node, signs, lo_node, expected", [
    ([0, 1, 2, 4, 3, 5, 6, 7], 1, 2, [0, 2, 1, 3]),
    ([0, 1, 2, 3, 4, 5, 6, 7], 1, 3, [1, 2, 3, None]),
    ([0, 1, 2, 3, 4, 5, 6, 7], [1, -1, 1, -1, -1, 1, -1, 1], 2,
     [0, 1, 2, 3]),
], ids=["two window orbitals trading places",
        "the window moved with its HOMO", "orbitals of the other sign"])
def test_each_window_orbitals_partner_is_the_one_it_overlaps_most(
        node, signs, lo_node, expected):
    """`engines/vibration-record.md` § 4, the `reordered` mark's rule:
    each window orbital's equilibrium partner is the equilibrium orbital it
    overlaps most, ``|C_0^T S C_j|``, its place in the equilibrium's window
    -- two orbitals that cross between the geometries are each other's
    partner, and a window that starts one orbital higher (its HOMO moved)
    names its partners by the equilibrium's places, ``None`` past them, and
    an orbital whose sign the solver turned is its own partner still.
    Orthonormal orbitals at one geometry, S = 1.  THE SILENT FAILURE: two
    levels crossing inside the push joined by index, their slope a
    "shift" that depends on the push, never marked."""
    from molbuilder.spectra.pyscf_vibration import orbital_match
    c0, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(8, 8)))
    got = orbital_match(c0, c0[:, node] * np.asarray(signs), np.eye(8),
                        lo_eq=2,
                        lo_node=lo_node, size=4)
    assert got == expected, got


#: A node's orbital energies, its HOMO's index, the levels asked below and
#: above, the equilibrium window's length -- and the window the probe
#: records there, with the HOMO's place in it.
_WINDOW_ROWS = [
    ([-1.0, -0.5, -0.3, 0.1, 0.4, 0.9], 2, 1, 1, 4,
     [-0.5, -0.3, 0.1, 0.4], 1, "the equilibrium's length: as it is"),
    ([-1.0, -0.5, -0.3, 0.1], 2, 1, 2, 4,
     [-0.5, -0.3, 0.1, None], 1, "cut short at the basis's top: padded"),
    ([-1.0, -0.5, -0.3, 0.1, 0.4, 0.9], 2, 1, 2, 4,
     [-0.5, -0.3, 0.1, 0.4], 1, "longer than the equilibrium's: cut"),
]


@pytest.mark.parametrize("energies, homo, below, above, size, window, "
                         "homo_in, why", _WINDOW_ROWS,
                         ids=[row[-1] for row in _WINDOW_ROWS])
def test_each_nodes_window_has_the_equilibriums_length(
        energies, homo, below, above, size, window, homo_in, why):
    """`engines/vibration.md` § 4.1, § 4.8: the probe records at each node
    the orbital window around that geometry's own HOMO -- ``below`` levels
    under it, ``above`` over the LUMO -- held to the equilibrium window's
    length, so every node's row lines up: cut to it, or, cut short at the
    basis's top, padded with null (NaN, written null).  The rule is the
    script's import (`spectra.pyscf_vibration.mo_window`, ``size``), so the
    one that runs is the one tested; a pure function, so it runs in the
    fast suite, beside the script's other imported rules above.  MUTATION
    THIS MUST FAIL AGAINST: a window padded with zeros -- a level that is
    not there read as 0 Eh."""
    from molbuilder.spectra.pyscf_vibration import mo_window
    got, place = mo_window(energies, homo, below, above, size=size)
    assert len(got) == size and place == homo_in, (why, got, place)
    for have, want in zip(got, window):
        assert (np.isnan(have) if want is None else have == want), \
            (why, list(got))
