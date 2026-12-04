"""The electronic state, through the road: describe -> ``jobset prep`` -> the deck.

PINS: ``docs/science/chemistry-correctness.md`` § 2a -- one class decides a
calculation's charge and spin, a blank item is the instruction "work it out",
and every reader (the deck writers, the settings gate, the form) reads the
one answer.  Each case here prepares a real deck and asserts what it carries,
or what prep refused and why.

PREVENTS, each measured before 2026-09-28:

* a formate ion prepared at -1 told to go open-shell (the count ignored its
  charge), and a bulk gold electrode told the same (its odd count per CELL was
  read as an unpaired electron);
* a blank charge written as 0 and a person's Hartree-Fock turned into DFT by
  a form fill, and ``dft.RKS`` with a nonzero spin re-ruled by PySCF into
  ROKS without a word;
* a stage able to change the spin between rungs, the ``.DM`` carried across.

Nothing here launches an engine: prep writes the deck and stops.
"""
from __future__ import annotations

import re

import numpy as np
import pytest

from molbuilder.structure import Structure
from support.road import stage_file, water_in_vacuum


# --------------------------------------------------------------- structures

def _mol(elements, positions, vacuum=8.0, **kw):
    return Structure(elements=list(elements),
                     positions=np.asarray(positions, dtype=float),
                     vacuum=(vacuum,) * 3, **kw)


METHYL = lambda: _mol("CHHH", [[0, 0, 0], [1.08, 0, 0], [-0.54, 0.935, 0],
                               [-0.54, -0.935, 0]])                # 9 e-
FORMATE = lambda: _mol(["C", "O", "O", "H"],
                       [[0, 0, 0], [1.26, 0, 0], [-0.63, 1.09, 0],
                        [-0.55, -0.95, 0]])                        # 23 e- neutral
FE_AQUA = lambda: _mol(["Fe", "O", "H", "H"],
                       [[0, 0, 0], [2.0, 0, 0], [2.6, 0.76, 0],
                        [2.6, -0.76, 0]])                           # 36 e-
AU4 = lambda: _mol(["Au"] * 4, [[0, 0, 0], [2.8, 0, 0], [1.4, 2.42, 0],
                                [1.4, 0.81, 2.29]])
AU1 = lambda: _mol(["Au"], [[0, 0, 0]])                            # 79 e-
O2 = lambda: _mol(["O", "O"], [[0, 0, 0], [1.21, 0, 0]])           # a triplet


def _gold_lead():
    """Three gold atoms in a repeating cell: 237 electrons per cell, odd --
    the count that was read as an unpaired electron."""
    a = 2.884
    return Structure(elements=["Au"] * 3,
                     positions=np.array([[0, 0, 0], [a / 2, a * 0.866, 0],
                                         [0, 0, 2.355]]),
                     cell=np.diag([a, a * 1.732, 7.065]),
                     axis_kind=("periodic", "periodic", "periodic"))


def _hydrogen_chain():
    """One hydrogen per cell along a repeating axis: an ODD count per cell
    with no metal at all -- the detection table's last repeating row."""
    return Structure(elements=["H"], positions=np.array([[5.0, 5.0, 0.0]]),
                     cell=np.diag([10.0, 10.0, 0.9]),
                     axis_kind=("isolated", "isolated", "periodic"))


def _bcc_iron():
    a = 2.87
    return Structure(elements=["Fe", "Fe"],
                     positions=np.array([[0, 0, 0], [a / 2, a / 2, a / 2]]),
                     cell=np.diag([a, a, a]),
                     axis_kind=("periodic", "periodic", "periodic"))


def _report(dest, stage) -> str:
    return stage_file(dest, stage, ".validation.txt").read_text()


def _spin_lines(fdf: str):
    """``(Spin word, Spin.Total or None)`` as the deck writes them."""
    spin = re.search(r"^Spin\s+(\S+)", fdf, re.M)
    total = re.search(r"^Spin\.Total\s+(\S+)", fdf, re.M)
    fixed = re.search(r"^Spin\.Fix\s+\.true\.", fdf, re.M)
    assert bool(total) == bool(fixed), "Spin.Fix and Spin.Total travel together"
    return (spin.group(1) if spin else None,
            float(total.group(1)) if total else None)


# ------------------------------------------- the detection table (§ 2a.1b)

@pytest.mark.parametrize("make, spin, total", [
    (water_in_vacuum, "non-polarized", None),        # even count, no metal
    (METHYL, "polarized", 1.0),            # odd count in a molecule
    (AU4, "non-polarized", None),          # a metallic cluster, even count
    (AU1, "polarized", 1.0),               # a single atom's own doublet
    (FE_AQUA, "polarized", 2.0),           # an open-d metal's usual count
    (_gold_lead, "non-polarized", None),   # a repeating cell: not a spin
    (_bcc_iron, "polarized", None),        # a magnetic lattice: moment free
    (_hydrogen_chain, "non-polarized", None),  # repeating, no open-d: not a spin
], ids=["water", "methyl", "Au4", "Au1", "Fe-aqua", "gold-lead", "bcc-Fe",
        "H-chain"])
def test_a_blank_spin_is_decided_from_the_structure(
        prepared, make, spin, total):
    """Every spin field blank: the SIESTA deck carries the class's answer,
    written explicitly -- ``Spin`` in every state, the pin only for a count
    beside ``polarized`` -- with where it came from."""
    _dest, _stage, fdf = prepared(make(), "siesta")
    assert _spin_lines(fdf) == (spin, total), fdf
    assert re.search(r"^# Spin: \S+ \(detected: ", fdf, re.M), fdf


def test_the_charge_is_judged_at_its_own_value(prepared):
    """Formate at a stated -1 has 24 electrons: a closed shell.  At charge 0
    the count was 23 and the ion was told to go open-shell."""
    dest, stage, fdf = prepared(FORMATE(), "siesta", template=dict(net_charge=-1))
    assert _spin_lines(fdf) == ("non-polarized", None), fdf
    assert re.search(r"^NetCharge\s+-1$", fdf, re.M)
    assert "# NetCharge: -1 (stated)." in fdf
    assert "open-shell" not in _report(dest, stage)


def test_a_blank_charge_is_written_with_its_reason(prepared):
    """The deck states the charge that applies at 0 too (`template.md` § 6.6:
    nothing reaches the engine by omission), with why."""
    _d, _s, fdf = prepared(water_in_vacuum(), "siesta")
    assert re.search(r"^NetCharge\s+\+0$", fdf, re.M), fdf
    assert ("# NetCharge: +0 (detected: none of the charged groups molbuilder counts (deprotonated phosphates))."
            in fdf)


@pytest.mark.parametrize("sequence, net_charge, says", [
    ("A[M3L]A", None, "quaternary ammonium"),
    ("K[M3L]A", None, "+2"),
    ("K[M3L]A", 0, "+2"),
    ("A[M3L]A", 1, None),
], ids=["left-blank", "left-blank-peptide", "stated-0", "stated-1"])
def test_a_quaternary_ammonium_is_one_charge_finding(sequence, net_charge,
                                                     says):
    """`model/chemistry.md` § 1: a blank charge does not count a quaternary
    ammonium nitrogen -- the net charge is its +1 with any other charged
    group the structure holds -- so a finite system holding one, its charge
    left blank, is warned, naming it, the charge asked for (the user,
    2026-11-18: "Don't count; warn"), with a peptide's estimated charge at
    pH 7.4, its side chains and every methylated lysine counted; a stated 0
    hears that estimate, and a stated +1 nothing.  ONE finding per fact
    (ES9).  The silent failures: a trimethyl-lysine built by molbuilder ran
    at charge 0, 173 electrons, a radical, with nothing said; then two
    warnings for its one +1; K[M3L]A advised +1 where its charge is +2 (F12's
    reviews, 2026-11-18)."""
    pytest.importorskip("PeptideBuilder")
    from molbuilder.builders import build
    from molbuilder.config.pyscf import PySCFConfig
    from molbuilder.validation import validate
    struct = build("peptide", sequence).structure
    said = [i.message for i in validate(
                struct, PySCFConfig(net_charge=net_charge),
                calculation="optimization")
            if i.where == "config.net_charge"]
    assert len(said) == (1 if says else 0), said
    if says:
        assert says in said[0], said


#: A METAL THAT CHANGES THE PHOSPHATE RULE'S COUNT IS SAID (`model/chemistry.md`
#: § 1): each row the diester's sodiums (Å), the oxygen given a hydrogen (a
#: neutral phosphate's), the net charge stated, the charge a run's record
#: carries, whether its axes repeat -- and the phosphate rule's count, the
#: words of the one charge finding (``None``: none).
_ON_THE_DIESTER = {
    "on a bare oxygen, left blank": (
        [(0.0, 3.85, 0.0)], None, None, None, False,
        0, "atom indices 3 (O), 7 (Na): a metal touches a phosphate oxygen"),
    "a sodium on each bare oxygen": (
        [(0.0, 3.85, 0.0), (0.0, -2.03, 3.30)], None, None, None, False,
        0, "2 metals touch 2 phosphate oxygens"),
    "one sodium on both bare oxygens": (
        [(0.0, 1.243, 2.308)], None, None, None, False,
        0, "a metal touches 2 phosphate oxygens"),
    "stated": (
        [(0.0, 3.85, 0.0)], None, 0, None, False, 0, None),
    "carried from the run it came out of": (
        [(0.0, 3.85, 0.0)], None, None, 0, False, 0, None),
    "in a repeating cell": (
        [(0.0, 3.85, 0.0)], None, None, None, True,
        0, "a metal touches a phosphate oxygen"),
    "on an ester oxygen": (
        [(-1.4, 0.0, -2.35)], None, None, None, False, -1, None),
    "on a neutral phosphate's P=O": (
        [(0.0, 3.85, 0.0)], (0.0, -1.3, 2.1), None, None, False, 0, None),
}


@pytest.mark.parametrize("case", list(_ON_THE_DIESTER))
def test_a_metal_that_changes_the_phosphate_count_is_said(
        deprotonated_diester, case):
    """`model/chemistry.md` § 1 (the user, 2026-12-04, choosing "One rule:
    radii × 1.2": a metal contact a bond, said, never silent, as the
    question put it): a sodium 2.35 Å from a phosphate diester's bare oxygen
    is bonded to it, so the phosphate rule reads that oxygen as bridging and
    counts no charge for it -- said, naming the oxygen and the sodium, the
    net charge asked for, a repeating cell's as a molecule's.  A charge
    stated, or carried from the run the structure came out of, is not the
    phosphate rule's, and hears nothing; a sodium on an ester oxygen, or on
    a neutral phosphate's P=O, changes no count and is not said.  THE SILENT
    FAILURE: a DNA read with its counter-ions run at a charge none of its
    readers counted, nothing said; then a warning of a count that did not
    move, with a cause that did not happen."""
    import numpy as np
    from molbuilder.chemistry import formal_charge_from_phosphates
    from molbuilder.config.pyscf import PySCFConfig
    from molbuilder.config.siesta import SiestaConfig
    from molbuilder.structure import Structure
    from molbuilder.validation import validate
    sodiums, hydrogen, net_charge, carried, repeating, charge, said = \
        _ON_THE_DIESTER[case]
    d = deprotonated_diester
    extra = ([("H", hydrogen, "HOP2")] if hydrogen else []) + [
        ("Na", at, "NA") for at in sodiums]
    struct = Structure(
        elements=list(d.elements) + [e for e, _, _ in extra],
        positions=np.vstack([d.positions] + [at for _, at, _ in extra]),
        atom_names=list(d.atom_names) + [n for _, _, n in extra],
        **({"cell": np.eye(3) * 14.0, "axis_kind": ("periodic",) * 3}
           if repeating else {"vacuum": (12.0, 12.0, 12.0)}),
        info=({"calculation": {"contract": {"net_charge": carried},
                               "source": "relax-1"}}
              if carried is not None else {}))
    assert formal_charge_from_phosphates(struct) == charge
    config = (SiestaConfig if repeating else PySCFConfig)(net_charge=net_charge)
    words = [i.message for i in validate(struct, config,
                                         calculation="optimization")
             if i.where == "config.net_charge"]
    assert len(words) == (1 if said else 0), words
    if said:
        assert said in words[0], words


def test_a_long_list_of_metals_names_each_oxygen_beside_its_metal(
        deprotonated_diester):
    """`model/chemistry.md` § 1: seven diesters 20 Å apart, a sodium on each
    one's bare oxygen -- the first one's on both -- their charge left blank:
    one warning, counting seven metals and eight oxygens, and every oxygen
    it names beside its own sodium, a long list's rest counted.  THE SILENT FAILURE: a cut list
    naming an oxygen whose metal it left out."""
    import re
    import numpy as np
    from molbuilder.config.pyscf import PySCFConfig
    from molbuilder.structure import Structure
    from molbuilder.validation import validate
    d = deprotonated_diester
    elements, positions = [], []
    for k in range(7):
        at = np.array([0.0, 0.0, 20.0 * k])
        elements += list(d.elements) + ["Na"]
        sodium = [0.0, 1.243, 2.308] if k == 0 else [0.0, 3.85, 0.0]
        positions += list(d.positions + at) + [np.array(sodium) + at]
    struct = Structure(elements=elements, positions=np.array(positions),
                       vacuum=(12.0, 12.0, 12.0))
    words = [i.message for i in validate(struct, PySCFConfig(),
                                         calculation="optimization")
             if i.where == "config.net_charge"]
    assert len(words) == 1, words
    assert "7 metals touch 8 phosphate oxygens" in words[0], words
    named = [int(i) for i in re.findall(r"(\d+) \((?:O|Na)\)",
                                        words[0].split(":")[0])]
    each = len(d.elements) + 1
    for i in named:
        if elements[i] == "O":
            assert (i // each) * each + each - 1 in named, (i, words)


def _phosphoserine_oxygen(built, *, with_hydrogen: bool):
    """The phosphoserine's phosphorus and one of its oxygens bonded to it
    alone -- by distance, within 1.7 Å of the phosphorus and 1.7 Å of no
    other heavy atom -- with a hydrogen within 1.1 Å, or bare of one; and
    that hydrogen's index (``None`` when bare)."""
    import numpy as np
    pos = np.asarray(built.positions, dtype=float)
    heavy = [i for i, el in enumerate(built.elements) if el != "H"]
    p = next(i for i, el in enumerate(built.elements) if el == "P")
    for o in heavy:
        if built.elements[o] != "O" or np.linalg.norm(pos[o] - pos[p]) > 1.7:
            continue
        if any(np.linalg.norm(pos[o] - pos[k]) < 1.7 for k in heavy
               if k not in (o, p)):
            continue
        h = next((k for k, el in enumerate(built.elements) if el == "H"
                  and np.linalg.norm(pos[o] - pos[k]) < 1.1), None)
        if (h is not None) == with_hydrogen:
            return p, o, h
    raise AssertionError("no such oxygen on the phosphoserine")


def test_a_metal_on_a_phosphopeptide_asks_the_charge_with_its_side_chains():
    """`model/chemistry.md` § 1, ES9: a sodium on the bare oxygen of a
    phosphoserine a hydrogen short -- a phosphate the rule counts -1, the
    sodium making it 0 -- is said, the net charge asked with whatever charge
    the metal carries and the peptide's side chains at pH 7.4, +2: the one
    charge finding standing in for the peptide's.  THE SILENT FAILURE: the
    side chains' charge displaced by the metal's words."""
    pytest.importorskip("PeptideBuilder")
    import numpy as np
    from molbuilder.builders import build
    from molbuilder.config.pyscf import PySCFConfig
    from molbuilder.structure import Structure
    from molbuilder.validation import validate
    built = build("peptide", "K[SEP]K").structure
    p, o, h = _phosphoserine_oxygen(built, with_hydrogen=True)
    keep = [i for i in range(built.n_atoms) if i != h]
    away = built.positions[o] - built.positions[p]
    sodium = built.positions[o] + 2.3 * away / np.linalg.norm(away)
    struct = Structure(
        elements=[built.elements[i] for i in keep] + ["Na"],
        positions=np.vstack([built.positions[keep], sodium]),
        atom_names=[built.atom_names[i] for i in keep] + ["NA"],
        residue_ids=[built.residue_ids[i] for i in keep] + [99],
        residue_names=[built.residue_names[i] for i in keep] + ["NA"],
        chain_ids=[built.chain_ids[i] for i in keep] + ["B"])
    words = [i.message for i in validate(struct, PySCFConfig(),
                                         calculation="optimization")
             if i.where == "config.net_charge"]
    assert len(words) == 1, words
    assert ("State the net charge -- the phosphates' with whatever charge "
            "the metal carries" in words[0]), words
    assert "its side chains with it, is +2" in words[0], words


def test_a_metal_on_a_neutral_phosphate_leaves_the_peptide_said():
    """`model/chemistry.md` § 1, ES9: a sodium on the P=O of the phosphoserine
    molbuilder builds -- a neutral phosphate, its count unchanged -- leaves
    the one charge finding the peptide's, its side chains' +2 at pH 7.4.
    THE SILENT FAILURE: the side chains' charge displaced by a warning of a
    count that did not move."""
    pytest.importorskip("PeptideBuilder")
    import numpy as np
    from molbuilder.builders import build
    from molbuilder.config.pyscf import PySCFConfig
    from molbuilder.structure import Structure
    from molbuilder.validation import validate
    built = build("peptide", "K[SEP]K").structure
    p, o, _ = _phosphoserine_oxygen(built, with_hydrogen=False)
    away = built.positions[o] - built.positions[p]
    sodium = built.positions[o] + 2.3 * away / np.linalg.norm(away)
    struct = Structure(
        elements=list(built.elements) + ["Na"],
        positions=np.vstack([built.positions, sodium]),
        atom_names=list(built.atom_names) + ["NA"],
        residue_ids=list(built.residue_ids) + [99],
        residue_names=list(built.residue_names) + ["NA"],
        chain_ids=list(built.chain_ids) + ["B"])
    words = [i.message for i in validate(struct, PySCFConfig(),
                                         calculation="optimization")
             if i.where == "config.net_charge"]
    assert len(words) == 1 and "+2" in words[0] and "metal" not in words[0], \
        words


@pytest.mark.parametrize("engine, kind", [("siesta", "optimization"),
                                          ("pyscf", "optimization"),
                                          ("pyscf", "vibration")])
def test_the_charge_step_on_every_deck(prepared,
                                       deprotonated_diester, engine, kind):
    """§ 2a.1a's charge step on each deck a charge reaches: a blank takes the
    phosphate rule -- the diester's one deprotonated group, -1 -- and says
    so; a stated value wins, 0 included."""
    def deck(net_charge):
        stated = {} if net_charge is None else {"net_charge": net_charge}
        if engine == "siesta":
            return prepared(deprotonated_diester, "siesta", template=stated)[2]
        if kind == "vibration":
            stated["already_relaxed"] = True
        return prepared(deprotonated_diester, "pyscf", template=stated,
                        calculation=kind)[2]
    blank = deck(None)
    why = "detected: 1 deprotonated phosphate group"
    if kind == "vibration":
        # A stated 0 still wins -- and makes the diester a radical, which a
        # PySCF vibration does not offer (`engines/template.md` § 6.3a):
        # refused, saying the treatment was detected from the structure.
        _d, _s, said = prepared(deprotonated_diester, "pyscf", template=dict(net_charge=0, already_relaxed=True), calculation="vibration", refused=True)
        assert "spin_treatment = unrestricted (detected" in said, said
        assert "charge     = -1," in blank and why in blank
        return
    zero = deck(0)
    if engine == "siesta":
        assert re.search(r"^NetCharge\s+-1$", blank, re.M), blank
        assert f"# NetCharge: -1 ({why})." in blank
        assert re.search(r"^NetCharge\s+\+0$", zero, re.M), zero
        assert "# NetCharge: +0 (stated)." in zero
    else:
        assert "charge     = -1," in blank and why in blank
        assert "charge     = 0," in zero


def test_a_charged_molecule_is_corrected_and_a_charged_cell_is_not(
        prepared):
    """§ 2b, through prep.  A charged MOLECULE's deck says SIESTA applies the
    monopole correction itself in a cubic box (`siesta: Emadel`), and prep
    writes the script that reads it first.  A charged REPEATING cell gets no
    formula and no script -- the point-charge correction is the wrong one
    there -- and the report says its energy needs a defect-specific
    treatment.  A neutral deck gets neither.  (Both charged kinds got the
    molecule's note and script until the M6 review.)"""
    def script(dest, stage):
        return next(dest.glob(f"*_{stage}")) / "makov_payne_correction.py"

    dest, stage, fdf = prepared(FORMATE(), "siesta",
                                template=dict(net_charge=-1))
    assert "siesta: Emadel" in fdf and script(dest, stage).is_file()

    dest, stage, fdf = prepared(_gold_lead(), "siesta",
                                template=dict(net_charge=-1))
    assert "CHARGED REPEATING CELL" in fdf and "Emadel" not in fdf
    assert not script(dest, stage).exists()
    assert "defect-specific treatment" in _report(dest, stage)

    dest, stage, fdf = prepared(water_in_vacuum(), "siesta")
    assert "Makov" not in fdf and not script(dest, stage).exists()


def test_a_force_constant_runs_correction_reads_its_reference_geometry(
        prepared, real_h2_sweep, tmp_path):
    """`engines/siesta.md` § 4: the correction script prep writes beside a
    charged deck reports the structure's own energy.  Beside a vibration's
    force-constant deck that is the run's reference geometry -- its first
    step -- never its last, a displaced geometry.  The script prep wrote for
    a charged formate's force constants, run as a person runs it on a real
    force-constant output (the session's H2 sweep), beside the run's bundle.
    The silent failure (F12's review, D6): the displaced geometry's energy
    printed as the total, raw and corrected."""
    import shutil
    import subprocess
    import sys
    from molbuilder.parse import parse
    from molbuilder.runfiles import (MAKOV_PAYNE_SCRIPT, MONITOR_BUNDLE,
                                     ROLE_SIESTA_OUT)
    from molbuilder.runs import run_of
    from molbuilder.siesta.vibration_phases import FC, Call
    dest, _stage, _fdf = prepared(
        FORMATE(), "siesta", calculation="vibration",
        template=dict(net_charge=-1, already_relaxed=True))
    script = next(s for s in dest.rglob(MAKOV_PAYNE_SCRIPT)
                  if Call(FC, FC).rel in s.parent.parts)
    call = real_h2_sweep.call("freq", FC)
    out = run_of(call).file(ROLE_SIESTA_OUT)
    shutil.copy(script, tmp_path / MAKOV_PAYNE_SCRIPT)
    shutil.copy(next(real_h2_sweep.attempt("freq").rglob(MONITOR_BUNDLE)),
                tmp_path / MONITOR_BUNDLE)
    said = subprocess.run(
        [sys.executable, MAKOV_PAYNE_SCRIPT, "--out", str(out)],
        cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert said.returncode == 0, said.stderr
    raw = float(re.search(r"E_total \(raw, eV\)\s*=\s*(\S+)",
                          said.stdout).group(1))
    frames = parse(out).frames
    assert len(frames) > 1
    assert abs(raw - frames[0].energy) < 1e-5, (raw, frames[0].energy,
                                                frames[-1].energy)


def _cluster(el, n):
    """``n`` atoms of ``el`` on a line, 2.6 Å apart -- composition is what
    the detection reads; the geometry only has to be a molecule."""
    return _mol([el] * n, [[2.6 * i, 0, 0] for i in range(n)])


@pytest.mark.parametrize("make, cls, spin", [
    (lambda: _cluster("Au", 2), "dft.RKS", 0),     # below four: parity, even
    (lambda: _cluster("Au", 3), "dft.UKS", 1),     # below four: parity, odd
    (lambda: _cluster("Au", 5), "dft.UKS", 1),     # a cluster, but odd
    (lambda: _cluster("Cu", 4), "dft.RKS", 0),     # the other noble metals too
    (lambda: _cluster("Pd", 2), "dft.RKS", 0),     # closed d10: parity
    (lambda: _mol(["Au", "Au", "Au", "Au", "Fe"],
                  [[2.6 * i, 0, 0] for i in range(5)]), "dft.UKS", 2),
    (lambda: _mol(["Mn", "O"], [[0, 0, 0], [1.9, 0, 0]]), "dft.UKS", 5),
    (lambda: _mol(["Ru", "O"], [[0, 0, 0], [1.9, 0, 0]]), "dft.UKS", 2),
    (lambda: _mol(["Fe", "H"], [[0, 0, 0], [1.6, 0, 0]]), "dft.UKS", 1),
    (_hydrogen_chain, "dft.UKS", 1),
], ids=["Au2", "Au3", "Au5", "Cu4", "Pd2", "Au4+Fe", "Mn", "Ru-usual-2",
        "Fe-parity-moved", "H-chain-computed-as-a-molecule"])
def test_the_detection_table_on_pyscf(prepared, make, cls,
                                      spin):
    """The rest of § 2a.1b's rows, where PySCF writes the answer: a noble
    cluster below four atoms and a closed-d10 pair go by parity; an open-d
    metal decides even beside gold; Mn's usual count is 5, an unlisted
    open-d metal's 2; and a usual count of the wrong parity for this
    electron count (Fe-H has 27) moves by one.  And a structure that
    repeats is computed as a molecule (`cell.engine_axis_kinds`,
    `model/structure-periodicity.md` § 2.1): the hydrogen chain's odd count
    is a doublet here, where SIESTA's repeating cell is not a spin -- judged
    by the structure's axes, PySCF was handed a restricted single electron
    (the M6 review; the door since K8)."""
    _d, _s, py = prepared(make(), "pyscf")
    assert re.search(rf"^mf = {re.escape(cls)}\(mol\)$", py, re.M), py
    assert re.search(rf"^\s+spin\s+= {spin},$", py, re.M), py


# ----------------------------------------------------- PySCF's class (§ 2a.1)

@pytest.mark.parametrize("make, cfg, cls, spin", [
    (water_in_vacuum, {}, "dft.RKS", 0),
    (METHYL, {}, "dft.UKS", 1),
    (METHYL, {"method": "HF"}, "scf.UHF", 1),
    (METHYL, {"method": "HF", "spin_treatment": "restricted-open"},
     "scf.ROHF", 1),
    (O2, {"unpaired_electrons": 2}, "dft.UKS", 2),
], ids=["water", "methyl", "methyl-HF", "methyl-ROHF", "triplet-O2"])
def test_pyscf_writes_the_class_it_composed(prepared, make, cfg,
                                            cls, spin):
    """The class is composed from the method and the treatment and written
    out -- never left for PySCF to re-rule -- and ``gto.M`` pins the count."""
    _d, _s, py = prepared(make(), "pyscf", template=cfg)
    assert re.search(rf"^mf = {re.escape(cls)}\(mol\)$", py, re.M), py
    assert re.search(rf"^\s+spin\s+= {spin},$", py, re.M), py


def test_a_stated_triplet_is_not_second_guessed(prepared):
    """O2 with 2S = 2 stated: an even count the structure would call closed.
    Parity cannot see a triplet, and the person is the authority -- no
    finding (ES9)."""
    dest, stage, _py = prepared(O2(), "pyscf", template=dict(unpaired_electrons=2))
    report = _report(dest, stage)
    assert "spin_treatment" not in report and "unpaired" not in report, report


# ------------------------------------------------ the findings (ES3 - ES9)

@pytest.mark.parametrize("cfg, words", [
    ({"unpaired_electrons": "free"}, "fixes the moment"),             # ES6
    ({"spin_treatment": "restricted", "unpaired_electrons": 2},
     "restricted-open"),                                              # ES5
    ({"spin_treatment": "non-collinear"}, "cannot run here"),         # ES4
], ids=["free-on-PySCF", "restricted-with-a-count", "non-collinear"])
def test_what_pyscf_cannot_run_is_refused_by_name(prepared,
                                                  cfg, words):
    _d, _s, said = prepared(METHYL(), "pyscf", template=cfg, refused=True)
    assert words in said, said


def test_a_restricted_open_vibration_is_refused(prepared):
    """PySCF has no analytic ROHF/ROKS Hessian, and the vibration deck takes
    the analytic Hessian (§ 2a.3)."""
    _d, _s, said = prepared(METHYL(), "pyscf", template=dict(already_relaxed=True, spin_treatment="restricted-open"), calculation="vibration", refused=True)
    assert "no analytic ROHF/ROKS Hessian" in said, said


def test_a_closed_shell_stated_on_an_open_d_metal_is_warned(
        prepared):
    """The hemeC guard, now at the resolved charge: restricted on an Fe
    complex is reported once, naming what the structure implies."""
    dest, stage, _fdf = prepared(FE_AQUA(), "siesta", template=dict(spin_treatment="restricted"))
    report = _report(dest, stage)
    assert "implies unrestricted, 2S = 2" in report, report


def test_a_constrained_singlet_on_a_closed_shell_is_written_and_warned(
        prepared):
    """ES9's second finding: unrestricted at 2S = 0 on a closed-shell
    structure runs -- it is the broken-symmetry singlet's setting -- but costs
    twice restricted for the same answer otherwise.  The deck pins it and
    says so beside it; the report warns once."""
    dest, stage, fdf = prepared(water_in_vacuum(), "siesta", template=dict(spin_treatment="unrestricted", unpaired_electrons=0))
    assert _spin_lines(fdf) == ("polarized", 0.0)
    assert "constrained singlet in open-shell DFT" in fdf
    report = _report(dest, stage)
    assert report.count("constrained singlet") == 1, report


def test_a_half_stated_spin_is_completed_in_the_one_order(
        prepared):
    """§ 2a.1a with half the state stated: ``unrestricted`` on closed-shell
    water, the count blank.  The structure's own count, 0, is pinned -- a
    constrained singlet -- and said to be the structure's, not the person's."""
    _d, _s, fdf = prepared(water_in_vacuum(), "siesta", template=dict(spin_treatment="unrestricted"))
    assert _spin_lines(fdf) == ("polarized", 0.0), fdf
    assert "(2S): 0 (detected: the structure has no unpaired electron" in fdf


def test_what_siesta_stops_on_is_said_and_what_it_lacks_is_refused(
        prepared):
    """ES4 / ES6 on SIESTA: non-collinear with the count blank floats -- no
    ``Spin.Fix``, which SIESTA stops on there; with a count stated, the
    deck is written as stated and the stop is said, as information, never
    refused (the user, 2026-11-02); restricted-open, a formalism the kind
    does not offer on SIESTA, is refused by name."""
    _d, _s, fdf = prepared(water_in_vacuum(), "siesta", template=dict(spin_treatment="non-collinear"))
    assert _spin_lines(fdf) == ("non-colinear", None), fdf
    dest, stage, fdf = prepared(water_in_vacuum(), "siesta", template=dict(spin_treatment="non-collinear", unpaired_electrons=2))
    assert _spin_lines(fdf) == ("non-colinear", 2.0), fdf
    assert "the engine stops on a fixed count here" in _report(dest, stage)
    _d, _s, said = prepared(water_in_vacuum(), "siesta", template=dict(spin_treatment="restricted-open"), refused=True)
    assert "no restricted open-shell formalism" in said, said


def test_a_count_a_metal_decided_warns_until_it_is_stated(
        prepared):
    """ES8: the usual count is a guess about the coordination.  Blank, it
    warns; stated, the warning goes."""
    dest, stage, _f = prepared(FE_AQUA(), "siesta")
    assert "was left blank, so it is 2" in _report(dest, stage)
    dest, stage, _f = prepared(FE_AQUA(), "siesta", template=dict(unpaired_electrons=4))
    report = _report(dest, stage)
    assert "left blank" not in report, report
    assert "high-spin" in report, "the stated count is echoed as information"


def test_an_odd_count_under_restricted_runs_half_filled_on_siesta(
        prepared):
    """SIESTA runs a restricted radical, putting 0.5 electron in each spin on
    its highest level -- a warning there, saying so in those words; PySCF
    stops on the pair, which is said, as information, and the job prepared
    as asked (ES3; the user, 2026-11-02)."""
    dest, stage, _f = prepared(METHYL(), "siesta", template=dict(spin_treatment="restricted"))
    report = _report(dest, stage)
    assert "0.5 electron in each spin" in report, report
    # ONE finding per fact (ES9): the parity finding holds first, so the
    # stated-restricted-on-a-radical finding does not say it again.
    assert "implies unrestricted" not in report, report
    dest, stage, _f = prepared(METHYL(), "pyscf", template=dict(spin_treatment="restricted"))
    report = _report(dest, stage)
    assert "the electron count and the unpaired count disagree" in report.lower(), report


# --------------------------------------------- it belongs to the calculation

def test_a_stage_cannot_change_the_state(prepared):
    """ES1: an override of a state item on one rung is refused by name --
    every rung's warm files are a density for one electronic state."""
    _d, _s, said = prepared(water_in_vacuum(), "siesta",
                            overrides={"spin_treatment": "unrestricted"},
                            refused=True)
    assert "shared by every stage of this calculation" in said, said


# ----------------------------------------------- what the structure carries

