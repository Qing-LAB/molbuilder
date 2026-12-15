"""Tests for molbuilder.validation.chemistry.

Per docs/process/testing.md (test layout mirrors source
layout).
"""

from __future__ import annotations

import numpy as np
import pytest

from molbuilder.config.pyscf import PySCFConfig
from molbuilder.structure import Structure
from molbuilder.validation import validate
from ._helpers import _peptide_struct


# --------------------------------------------------------------------- #
#  Peptide protonation: warn when neutral build vs charged side chains  #
# --------------------------------------------------------------------- #


def test_peptide_with_asp_glu_warns_on_zero_charge():
    """ARNDCEQGHI has 1 Arg(+1), 1 Asp(-1), 1 Glu(-1), 1 His (skipped),
    others neutral.  Expected pH-7 charge = -1.  cfg.net_charge = 0
    (default) should warn."""
    s = _peptide_struct(["ALA","ARG","ASN","ASP","CYS","GLU","GLN","GLY","HIS","ILE"])
    cfg = PySCFConfig()  # net_charge default = None -> auto-detect -> 0 for non-nucleic
    issues = validate(s, cfg, calculation="optimization", stated=frozenset())
    msgs = [i for i in issues if i.where == "config.net_charge"]
    assert len(msgs) == 1
    assert "(estimated -1)" in msgs[0].message
    assert msgs[0].message.endswith("State the net charge if it differs.")


@pytest.mark.parametrize("sequence, said", [
    ("A[SEP]A", "peptide side chains charged at pH 7.4 (estimated -2); the "
                "run takes the net charge as 0"),
    ("K[SEP]K", None),
], ids=["a phosphoserine, -2", "beside two lysines, 0"])
def test_a_phosphopeptide_is_noted_at_ph_7_4(sequence, said):
    """`model/chemistry.md` § 1: the pH 7.4 estimate counts a
    phosphorylated residue at -2, so a phosphoserine molbuilder builds is
    noted, its estimate reported (the user, 2026-12-04: "a simple note");
    beside two lysines it is 0, and nothing is said.  THE SILENT FAILURE:
    A[SEP]A run at 0 unsaid, K[SEP]K noted +2."""
    pytest.importorskip("PeptideBuilder")
    from molbuilder.builders import build
    msgs = [i.message for i in validate(build("peptide", sequence).structure,
                                        PySCFConfig(),
                                        calculation="optimization", stated=frozenset())
            if i.where == "config.net_charge"]
    assert len(msgs) == (1 if said else 0), msgs
    if said:
        assert said in msgs[0], msgs


def test_peptide_with_explicit_charge_no_warn():
    """When the user explicitly sets cfg.net_charge = -1, the validator
    treats them as having opted in and stays silent."""
    s = _peptide_struct(["ALA","ARG","ASP","GLU","GLY"])
    cfg = PySCFConfig(net_charge=-1)
    issues = validate(s, cfg, calculation="optimization", stated=frozenset())
    assert [i for i in issues if i.where == "config.net_charge"] == []


def test_peptide_neutral_residues_no_warn():
    """A peptide of only neutral side chains (G, A, V, L, I) has
    estimated pH-7 charge = 0.  No warning."""
    s = _peptide_struct(["GLY","ALA","VAL","LEU","ILE"])
    cfg = PySCFConfig()
    issues = validate(s, cfg, calculation="optimization", stated=frozenset())
    assert [i for i in issues if i.where == "config.net_charge"] == []


def test_non_peptide_skips_protonation_check():
    """A nucleic-acid structure (no AA residue names) shouldn't trigger
    the peptide protonation check at all -- expected_pH7_peptide_charge
    returns None for non-peptides."""
    n = 5
    pos = np.column_stack([np.arange(n) * 3.0, np.zeros(n), np.zeros(n)])
    s = Structure(elements=["C"] * n, positions=pos,
                  residue_names=["DA","DT","DG","DC","DA"],
                  residue_ids=list(range(1, n + 1)))
    cfg = PySCFConfig()
    issues = validate(s, cfg, calculation="optimization", stated=frozenset())
    assert [i for i in issues if i.where == "config.net_charge"] == []


# --------------------------------------------------------------------- #
#  The ECP hint — it ASKS, it never chooses                             #
#                                                                       #
#  No rule picks an ECP -- *"who defines heavy? there is no clear       #
#  reasoning or standard"* -- but *"you can still have the validation   #
#  function to give hints - that should be confirmed."* (user, T9).  So #
#  the number is ONLY the bound of a question, and the message prints   #
#  it so a reader can disagree.                                         #
# --------------------------------------------------------------------- #

def _pt_complex():
    return Structure(
        elements=["Pt", "C", "C", "C", "C"],
        positions=np.array([[0.0, 0, 0], [2, 0, 0], [0, 2, 0],
                            [-2, 0, 0], [0, -2, 0]]),
        vacuum=(12.0, 12.0, 12.0))


def _ecp_findings(struct, **kw):
    cfg = PySCFConfig(job_name="pt", **kw)
    return [i for i in validate(struct, cfg, calculation="optimization", stated=frozenset())
            if getattr(i, "where", "") == "config.ecp"]


def test_all_electron_heavy_atom_is_pointed_out():
    found = _ecp_findings(_pt_complex(), basis="cc-pVDZ")
    assert len(found) == 1
    msg = found[0].message
    assert "Pt" in msg and "ALL-ELECTRON" in msg
    # It must show its own criterion rather than hiding one.
    assert "Z > 36" in msg
    # And it must say how to answer it, in the field's own vocabulary.
    assert "ecp_atoms" in msg


def test_the_hint_is_a_warning_and_never_blocks():
    """A hint the user confirms.  An error would be molbuilder deciding
    that all-electron Pt is not allowed, which is not its call."""
    found = _ecp_findings(_pt_complex(), basis="cc-pVDZ")
    assert found and all(i.severity == "warn" for i in found)


def test_a_declared_ecp_covering_the_element_silences_it():
    assert _ecp_findings(_pt_complex(), basis="cc-pVDZ",
                         ecp="lanl2dz", ecp_atoms=["Pt"]) == []
    assert _ecp_findings(_pt_complex(), basis="cc-pVDZ",
                         ecp="lanl2dz", ecp_atoms=["*"]) == []


def test_a_selector_that_MISSES_the_element_still_warns():
    """The case a coarser check would let through: an ECP is declared,
    but ``["C"]`` does not cover the Pt.  A typo (``["P"]`` for
    ``["Pt"]``) reads exactly like this."""
    found = _ecp_findings(_pt_complex(), basis="cc-pVDZ",
                          ecp="lanl2dz", ecp_atoms=["C"])
    assert len(found) == 1 and "Pt" in found[0].message


def test_light_elements_are_never_mentioned():
    water = Structure(elements=["O", "H", "H"],
                      positions=np.array([[0.0, 0, 0], [0.96, 0, 0],
                                          [-0.24, 0.93, 0]]),
                      vacuum=(12.0, 12.0, 12.0))
    assert _ecp_findings(water, basis="cc-pVDZ") == []


# --------------------------------------------------------------------- #
#  ES6 on a transport rung: TranSIESTA's stop said, never refused       #
# --------------------------------------------------------------------- #


def test_a_stated_count_on_an_unrestricted_transport_rung_is_said_not_refused():
    """`science/chemistry-correctness.md` ES6 (the user, 2026-11-02: an
    engine's own stop is said, never refused): TranSIESTA stops on a fixed
    total spin, so under `unrestricted` a stated count is written as stated
    and the stop said beforehand, as information -- while a count beside
    `restricted` is two stated values that conflict, refused (ES5).  The
    failure it guards: the kind's offered set refusing the count by name, as
    an error -- the engine's own stop made ours (2.65.3's catalogue row)."""
    from molbuilder.config.siesta import SiestaConfig
    chain = Structure(elements=["H"] * 4, positions=np.array(
        [[0, 0, 0], [0, 0, 0.75], [0, 0, 3.0], [0, 0, 3.75]], float))

    def said(treatment):
        return [(i.severity, i.message) for i in validate(
            chain, SiestaConfig(system_label="J", spin_treatment=treatment,
                                unpaired_electrons=2),
            calculation="transport", stated=frozenset())
            if i.where in ("config.unpaired_electrons",
                           "config.spin_treatment")]
    (severity, message), = said("unrestricted")
    assert severity == "info", message
    assert "written as stated" in message, message
    assert [s for s, _m in said("restricted")] == ["error"]
