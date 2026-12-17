"""A PySCF molecule, stood in for -- what a test hands the progress log's
writer (`trajectory_log.MolwatchEmitter`) in its place.

THE NAMED NEED (`process/testing.md` § 3b): PySCF is not in the suite's env,
and the writer asks a molecule three things alone -- its atom count
(``natm``), its coordinates in Å (``atom_coords(unit="Ang")``) and each
atom's symbol (``atom_symbol(i)``) -- so the stand-in answers those, from
what the molecule is.  The one stand-in; every test of the writer asks it.
"""
from __future__ import annotations

import numpy as np


class PySCFMolecule:
    """``elements`` at ``positions_ang`` (Å), as a PySCF ``Mole`` answers the
    writer."""

    def __init__(self, elements, positions_ang):
        self._elements = list(elements)
        self._positions = np.asarray(positions_ang, dtype=float)
        self.natm = len(self._elements)

    def atom_coords(self, unit="Bohr"):
        # The writer asks in Å; a call in any other unit is the writer
        # reading a unit it does not write.
        if unit != "Ang":
            raise AssertionError(f"unexpected unit {unit!r}")
        return self._positions

    def atom_symbol(self, i):
        return self._elements[i]
