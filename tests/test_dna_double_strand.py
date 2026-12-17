"""DNA double-strand (item 6): notation contract + X3DNA/B-form gate + duplex.

Bare sequence -> single strand; ``ds,<seq>`` -> canonical Watson-Crick DUPLEX
(the complement is generated automatically by X3DNA fiber); two explicit
strands -> an arbitrary / mismatched duplex (X3DNA ``rebuild``).
"""
from __future__ import annotations

import pytest

from molbuilder.chemistry import BackendUnavailable, BuildRefused
from molbuilder.nucleic import build_dna, parse_dna_notation
from support import tooling


# --------------------------------------------------------------------- #
#  Notation parser (pure -- no backend)                                 #
# --------------------------------------------------------------------- #

#: WHAT THE NOTATION READS (`engines/builders.md` § 3; the direction rule
#: § 2): a bare sequence is
#: one strand; ``ds,`` (or ``DS:``) the canonical duplex; two
#: comma-separated strands an explicit one, the ``ds`` prefix optional.  Each
#: strand is read by the one grammar (`residues.parse_dna_sequence`, its own
#: rows in `tests/test_residues.py`) and given 5'->3': a strand typed 3'->5'
#: is reversed, per strand in a duplex.
_NOTATION = [
    ("ATGC", ("ss", "ATGC", None)),
    ("  atgc  ", ("ss", "ATGC", None)),
    ("ds,ATGC", ("ds", "ATGC", None)),
    ("DS:ATGC", ("ds", "ATGC", None)),
    ("5'-ATGC-3'", ("ss", "ATGC", None)),
    ("3'-ATGC-5'", ("ss", "CGTA", None)),
    ("ds,3'-ATGC-5'", ("ds", "CGTA", None)),
    ("ATGC,GCAT", ("ds", "ATGC", "GCAT")),
    ("ds,ATGC,GCAT", ("ds", "ATGC", "GCAT")),
    ("3'-ATGC-5',3'-GCAT-5'", ("ds", "CGTA", "TACG")),
    ("ATGC,3'-CGTA-5'", ("ds", "ATGC", "ATGC")),
]


@pytest.mark.parametrize("typed, read", _NOTATION,
                         ids=[t.strip() for t, _r in _NOTATION])
def test_the_notation_reads_each_strand_5_to_3(typed, read):
    """``(kind, strand, second strand)`` as the builder takes it."""
    assert parse_dna_notation(typed) == read


@pytest.mark.parametrize("typed, said", [
    ("ATGC,3'-GCAT-3'", None),
    ("ATGC,GCAT,TTTT", "exactly two"),
], ids=["a-duplex-strand-the-grammar-refuses", "three-strands"])
def test_what_the_notation_does_not_take_is_refused(typed, said):
    """Every strand goes through the one grammar, a duplex's second strand
    too, and what it does not take is refused -- never dropped and the rest
    built.  THE REGRESSION (2026-07-27): a permissive local strand reader
    silently reversed ``3'-ATGC-3'`` and kept one-sided labels, so a duplex
    strand could be built in the wrong 5'->3' order with no error.  And a
    duplex is two strands, exactly."""
    with pytest.raises(BuildRefused, match=said):
        parse_dna_notation(typed)


# --------------------------------------------------------------------- #
#  The duplex gate: a duplex on a backend that builds one                #
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("three_dna, refused, says", [
    (True,  BuildRefused,       "3DNA"),
    (False, BackendUnavailable, "x3dna.org"),
], ids=["another-backend-asked-while-3dna-is-installed", "3dna-not-installed"])
def test_a_duplex_asked_of_a_single_strand_backend(monkeypatch, three_dna,
                                                   refused, says):
    """`engines/builders.md` § 3: a duplex is built on a backend that builds
    one (each backend's ``DUPLEX``).  Asked of another while one is
    installed, the request is refused, naming it; with none installed it is
    a tool this install lacks, which the route answers as advice.  The
    silent failure (F12's review, 2026-11-18): the gate compared a backend's
    name, and told a person who picked AmberTools to install the 3DNA they
    had.  3DNA's absence is made by the one door (`support.tooling.
    make_absent`)."""
    if three_dna:
        tooling.needs_backend("threedna")
    else:
        tooling.make_absent(monkeypatch, "threedna")
    with pytest.raises(refused, match=says):
        build_dna("ds,ATGC", backend="rdkit")


# --------------------------------------------------------------------- #
#  Duplex build (needs X3DNA)                                           #
# --------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def _x3dna():
    tooling.needs_backend("threedna")


def test_two_strand_unequal_length_rejected(_x3dna):
    with pytest.raises(BuildRefused, match="equal length"):
        build_dna("ATGC,GCA", backend="threedna")


def test_two_strand_non_B_form_rejected(_x3dna):
    with pytest.raises(BuildRefused, match="B-form only"):
        build_dna("ATGC,GCAT", backend="threedna", form="A")


def test_ds_build_is_a_two_chain_duplex(_x3dna):
    seq = "ATGCATGC"
    ss = build_dna(seq)
    ds = build_dna("ds," + seq)
    # A canonical duplex is the strand PLUS its complement -> ~2x the atoms.
    assert len(ds.elements) == pytest.approx(2 * len(ss.elements), abs=20)
    assert sorted(set(ds.chain_ids)) == ["A", "B"]


def test_ds_a_form_duplex(_x3dna):
    ss = build_dna("ATGCATGC", form="A")
    ds = build_dna("ds,ATGCATGC", form="A")
    assert len(ds.elements) == pytest.approx(2 * len(ss.elements), abs=20)
    assert sorted(set(ds.chain_ids)) == ["A", "B"]


def test_ds_z_form_duplex(_x3dna):
    # Z-DNA is inherently a duplex; requires alternating poly-d(GC).
    ss = build_dna("GCGCGC", form="Z")
    ds = build_dna("ds,GCGCGC", form="Z")
    assert len(ds.elements) == pytest.approx(2 * len(ss.elements), abs=20)
    assert sorted(set(ds.chain_ids)) == ["A", "B"]


def test_ds_both_strands_get_5prime_OH_by_default(_x3dna):
    # terminal="OH" (default) strips the spurious 5'-P on BOTH strands, so the
    # duplex carries no terminal phosphate (neutral-friendly for DFT).
    ds = build_dna("ds,ATGC")           # default terminal OH
    # Count 5'-terminal phosphorus: each strand's first residue should have had
    # its P stripped, so there is one fewer P than an internal-phosphate count.
    # Simpler invariant: a P sits on every internal linkage but NOT at either 5'
    # terminus -> the duplex has (n_res - n_chains) linkage phosphates.
    p_count = sum(1 for e in ds.elements if e == "P")
    n_res = len(set(zip(ds.chain_ids, ds.residue_ids)))
    n_chains = len(set(ds.chain_ids))
    assert p_count == n_res - n_chains, (
        f"expected {n_res - n_chains} backbone P (5'-P stripped on both "
        f"strands); got {p_count}")


@pytest.mark.parametrize("sequence", ["ds,ATGC", "ATGC,GCAT"],
                         ids=["the complement", "two strands given"])
@pytest.mark.parametrize("terminal", ["5P", "PP"])
def test_a_duplex_keeps_its_5prime_phosphates_when_asked(_x3dna, sequence,
                                                         terminal):
    """`engines/builders.md`: 3DNA builds a `5P`, and a `PP` as 5'-P.  A duplex's
    strands number their residues on, and the build's check of its backbone
    took chain A's last residue for chain B's first's neighbour: every such
    duplex refused, *backbone is broken*, sending the person after a
    configuration fault there was none of.  Every residue holds its P."""
    ds = build_dna(sequence, terminal=terminal)
    assert sorted(set(ds.chain_ids)) == ["A", "B"]
    assert sum(1 for e in ds.elements if e == "P") == len(
        set(zip(ds.chain_ids, ds.residue_ids)))


# --------------------------------------------------------------------- #
#  Explicit / arbitrary two-strand duplex via X3DNA `rebuild`           #
# --------------------------------------------------------------------- #

def test_arbitrary_duplex_two_explicit_strands(_x3dna):
    # strand1,strand2 (both 5'->3', paired antiparallel) builds a 2-chain duplex.
    # GCATGCAT is the reverse-complement of ATGCATGC -> a canonical duplex, but
    # via the rebuild path (not fiber).
    ds = build_dna("ATGCATGC,GCATGCAT")
    assert sorted(set(ds.chain_ids)) == ["A", "B"]
    # 8 bp duplex -> chain A is 8 residues, chain B is 8 residues.
    per_chain = {c: len(set(r for cc, r in zip(ds.chain_ids, ds.residue_ids)
                            if cc == c)) for c in set(ds.chain_ids)}
    assert per_chain == {"A": 8, "B": 8}, per_chain


def test_arbitrary_duplex_allows_a_mismatch(_x3dna):
    # AAAA paired with TTTG -> one A-G (non-Watson-Crick) mismatch; rebuild must
    # still produce a valid two-chain duplex (a starting model to relax).
    ds = build_dna("AAAA,TTTG")
    assert sorted(set(ds.chain_ids)) == ["A", "B"]
    # 4 bp each strand.
    per_chain = {c: len(set(r for cc, r in zip(ds.chain_ids, ds.residue_ids)
                            if cc == c)) for c in set(ds.chain_ids)}
    assert per_chain == {"A": 4, "B": 4}, per_chain


def test_arbitrary_duplex_strips_5prime_P_on_both_strands(_x3dna):
    # Same 5'-OH invariant as the canonical path: (n_res - n_chains) backbone P.
    ds = build_dna("ATGC,GCAT")         # default terminal OH
    p_count = sum(1 for e in ds.elements if e == "P")
    n_res = len(set(zip(ds.chain_ids, ds.residue_ids)))
    n_chains = len(set(ds.chain_ids))
    assert p_count == n_res - n_chains, (
        f"expected {n_res - n_chains} backbone P (5'-P stripped on both "
        f"strands); got {p_count}")


# --------------------------------------------------------------------- #
#  Steric-clash handling (mismatched pairs interpenetrate at the frame) #
# --------------------------------------------------------------------- #

def test_relax_clashes_clears_near_coincidence_generally(_x3dna):
    # GENERAL (not tuned to one pair): the worst single-pair clash (G.G) AND a
    # dense multi-mismatch run must both come back with NO near-coincident atoms
    # (>= 1.0 A) after relax_clashes -- a SIESTA-relaxable starting geometry.
    # And a clash-free duplex is emitted as built, relief asked or not
    # (`engines/builders.md`: "clash-free -- emit as-is").
    import numpy as np
    from molbuilder.chemistry import min_nonbonded_contact
    clean = build_dna("ATGC,GCAT")
    assert np.allclose(build_dna("ATGC,GCAT", relax_clashes=True).positions,
                       clean.positions), "a clash-free duplex was moved"
    for notation in ("GCGCG,CGGGC",     # middle G.G mismatch (worst single pair)
                     "AAAA,AAAA"):       # every pair a purine-purine mismatch
        relaxed = build_dna(notation, relax_clashes=True)
        d, _, _ = min_nonbonded_contact(relaxed)
        assert d is not None and d >= 1.0, (
            f"{notation}: residual near-coincident contact {d} A after relief")
        # ...AND THE ATOMS MOVED, NOTHING ELSE: a relief that re-read its own
        # output renamed the atoms and renumbered the second strand's residues.
        built = build_dna(notation)
        for names in ("elements", "atom_names", "residue_names",
                      "residue_ids", "chain_ids"):
            assert getattr(relaxed, names) == getattr(built, names), names


def test_the_standard_base_templates_land_the_way_3dna_puts_them(_x3dna, tmp_path):
    """SCIENCE-ADJACENT. `_copy_standard_bases` puts exactly the files
    `rebuild -atomic` expects, as `x3dna_utils cp_std BDNA` does.

    THE FAILURE THIS CATCHES.  `rebuild` reads the standard base geometry from
    fixed filenames in its working directory.  Miss one, copy the wrong dataset,
    or drop the lowercase alias, and it either dies or builds a duplex from the
    wrong templates -- and a duplex built from the wrong base geometry still
    looks like a duplex.

    WHY WE COPY THEM OURSELVES (2026-09-09, #80).  `x3dna_utils` is 3DNA's only
    interpreted tool -- ruby now, Perl before upstream's 2.4 rewrite -- while
    `fiber`, `rebuild` and `analyze` are compiled binaries.  Its `cp_std`
    sub-command is a pure file copy (`lib/miscs.rb:373`), so shelling out cost a
    whole language runtime for four `shutil.copy` calls.  On a machine without
    ruby the EXPLICIT/MISMATCHED duplex path died with `exit 127` while the
    canonical `ds,` path kept working, because that one goes through `fiber` --
    which is why it went unnoticed: it is the comma-separated form the Modify
    tab offers, not the one most people type.

    The expectation is DERIVED FROM 3DNA'S OWN CONFIG TREE, not hard-coded: the
    dataset's templates are globbed and the required names computed from them,
    so a 3DNA release that ships a different base set is followed rather than
    contradicted.

    Contract: `web/tabs.md` (the Modify tab's DNA input); 3DNA v2.4
    `lib/miscs.rb::cp_std`.
    """
    import filecmp
    from pathlib import Path
    from molbuilder.builders.backends._threedna import (
        _copy_standard_bases, _resolve)

    root = _resolve().root
    cfg = Path(root) / "config"
    # A leftover this dataset does NOT produce -- an A-form template from a
    # previous build.  Planting `Atomic_A.pdb` proves nothing: the BDNA copy
    # overwrites it either way, which is why the clearing mutant survived the
    # first version of this test (measured 2026-09-09).  Only a file nothing
    # overwrites can show the clearing happened.
    (tmp_path / "Atomic_Z.pdb").write_text("stale, must be cleared")
    (tmp_path / "Atomic.z.pdb").write_text("stale, must be cleared")

    _copy_standard_bases(root, str(tmp_path), "BDNA")

    templates = sorted(cfg.glob("atomic/BDNA_?.pdb"))
    assert templates, "the 3DNA tree has no BDNA templates to copy"
    expected = {"Atomic.p.pdb"}
    for src in templates:
        b = src.stem[-1]
        expected |= {f"Atomic_{b}.pdb", f"Atomic.{b.lower()}.pdb"}

    assert {p.name for p in tmp_path.iterdir()} == expected, (
        "the copied set is not the one `rebuild -atomic` looks for")
    for src in templates:
        b = src.stem[-1]
        assert filecmp.cmp(src, tmp_path / f"Atomic_{b}.pdb", shallow=False), (
            f"Atomic_{b}.pdb is not byte-identical to its BDNA template")
        assert filecmp.cmp(src, tmp_path / f"Atomic.{b.lower()}.pdb",
                           shallow=False), (
            f"the lowercase alias for {b} (3DNA's modified-base spelling) "
            f"does not match its template")
    assert not (tmp_path / "Atomic_Z.pdb").exists(), (
        "a stale Atomic_*.pdb from a previous build survived; `cp_std` clears "
        "them and so must we, or `rebuild` reads geometry for a base this "
        "duplex does not contain")
    assert not (tmp_path / "Atomic.z.pdb").exists(), (
        "the lowercase stale alias survived")
