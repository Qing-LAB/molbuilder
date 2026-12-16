"""SIESTA's eigenvalues, ``<label>.EIG`` -- the registered parser
(`model/parse.md` § 5g).

MODULE  parse.engines.siesta_eig (floor 1)
ROLE    :class:`SiestaEigFileParser`, ``siesta-eig`` →
        :class:`~molbuilder.parse.types.EigenvaluesResult`: what the registry
        answers for an ``.EIG`` -- a person's script through
        `molbuilder.postprocess.parse`, the Results tab's file card -- read by
        the file's one reader (`siesta_eig_reader.read_eig`), the same
        function an optical call's record step reads it with beside the job
USED-BY the registry (`parse.engines.__init__`)

**Claimed by its name and its first two lines**: the Fermi level alone,
then three counts.
"""
from __future__ import annotations

from pathlib import Path

from ..base import FileParser
from ..types import EigenvaluesResult, ParseResult
from ...runfiles import ROLE_SIESTA_OUT, SIESTA_EIG, stem_before
from .siesta_eig_reader import is_eig, read_eig


class SiestaEigFileParser(FileParser):
    """An SCF's Kohn-Sham eigenvalues, per spin channel, k-point and band."""

    name = "siesta-eig"
    label = f"SIESTA's eigenvalues ({SIESTA_EIG})"
    hint = (f"the <label>{SIESTA_EIG} a SIESTA SCF writes beside its "
            f"{ROLE_SIESTA_OUT}")
    output = EigenvaluesResult

    @classmethod
    def can_parse(cls, path: Path) -> bool:
        p = Path(path)
        return (stem_before(p.name, SIESTA_EIG) is not None
                and p.is_file()
                and is_eig(p))

    @classmethod
    def parse(cls, path: Path) -> EigenvaluesResult:
        e = read_eig(path)
        return EigenvaluesResult(
            **ParseResult.envelope(cls.name, str(path)),
            fermi_ev=e.fermi_ev, eigenvalues_ev=e.eigenvalues_ev,
            spin=e.spin,
            homo_lumo_gap_ev=e.homo_lumo_gap_ev([e.fermi_ev] * len(e.spin)))


__all__ = ["SiestaEigFileParser"]
