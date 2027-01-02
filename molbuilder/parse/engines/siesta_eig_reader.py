"""SIESTA's ``<label>.EIG`` -- the Kohn-Sham eigenvalues an SCF ends with,
read (`model/parse.md` § 5g; `engines/vibration-raman.md` § 3).

MODULE  parse.engines.siesta_eig_reader (numpy and its siblings; it travels
        beside the job in ``mb_vibration.pyz``, `runwrap.members`)
ROLE    the file's one reader, :func:`read_eig`: the Fermi level and every
        eigenvalue by spin channel, k-point and band; and
        :meth:`Eig.homo_lumo_gap_ev`, the gap each channel's states leave
        about its Fermi level
USED-BY the registered parser (`parse.engines.siesta_eig`); the run's
        plugin `spectrum` (`spectra.siesta_vibration`)

THE FORMAT, as SIESTA writes it and sisl reads it
(`sisl.io.siesta.eigSileSiesta`): the Fermi level, eV, alone on the first
line; the number of bands, of spin components and of k-points on the
second; then each k-point in turn -- its index, then its eigenvalues in eV,
every band of the first spin component and then of the second, running on
over as many lines as they take, the lines after the first holding no
index.  Four or eight spin components -- a non-collinear or spin-orbit run
-- are refused by name: an optical deck molbuilder writes computes one
channel or two (`siesta_grammar.CHANNELS_BY_SPIN_COMPONENTS`).

**A file cut short is refused**: a k-point holding fewer eigenvalues than
the second line counts, or fewer k-points -- the SCF stopped while writing
it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

# TWO WAYS, because this module travels beside the job.
try:                                        # inside molbuilder
    from . import siesta_grammar as _G
    from ..errors import FileCutShort, FileUnreadable
except ImportError:                         # beside a job, in mb_vibration.pyz
    import siesta_grammar as _G  # type: ignore[no-redef]
    from errors import FileCutShort, FileUnreadable  # type: ignore[no-redef]


@dataclass(frozen=True)
class Eig:
    """What an ``.EIG`` says, eV."""
    path: str
    #: The Fermi level the file states, eV.
    fermi_ev: float
    #: Every eigenvalue, eV, ``(spin, k-point, band)`` -- each k-point's
    #: bands as the file lists them.
    eigenvalues_ev: np.ndarray
    #: The spin channels the blocks are
    #: (`siesta_grammar.CHANNELS_BY_SPIN_COMPONENTS`).
    spin: Tuple[str, ...]

    def homo_lumo_gap_ev(self, fermi_by_channel_ev: Sequence[float]
                         ) -> Tuple[Optional[float], ...]:
        """THE KOHN-SHAM HOMO-LUMO GAP OF EACH SPIN CHANNEL, eV, about that
        channel's Fermi level in ``fermi_by_channel_ev`` (one each, in
        :attr:`spin`'s order -- under ``Spin.Fix`` the two differ): the
        lowest eigenvalue above it, over every k-point, less the highest
        below it -- where an optical calculation's pairs of states begin,
        since SIESTA sums independent Kohn-Sham states
        (`engines/vibration-raman.md` § 3).  On a metal, the spacing of the
        levels at the Fermi level.  ``None`` for a channel with no state on one
        side."""
        levels = list(fermi_by_channel_ev)
        if len(levels) != len(self.spin):
            raise ValueError(
                f"{Path(self.path).name}: {len(levels)} Fermi level(s) for "
                f"its {len(self.spin)} spin channel(s) "
                f"({', '.join(self.spin)})")
        gaps: List[Optional[float]] = []
        for channel, ef in zip(self.eigenvalues_ev, levels):
            e = np.asarray(channel, dtype=float).ravel()
            above, below = e[e > float(ef)], e[e < float(ef)]
            gaps.append(float(above.min() - below.max())
                        if above.size and below.size else None)
        return tuple(gaps)


def read_eig(path) -> Eig:
    """The ``.EIG`` at ``path``, read whole -- its Fermi level, its counts,
    then every k-point's eigenvalues.  Refused by name
    (:class:`FileUnreadable`): a first or second line not shaped as SIESTA
    writes them, spin components other than one or two, a token that is no
    number, and a file cut short."""
    p = Path(path)
    name = p.name
    with open(p, encoding="utf-8", errors="replace") as fh:
        rows = [line.split() for line in fh if line.strip()]
    if len(rows) < 2 or len(rows[0]) != 1 or len(rows[1]) != 3:
        raise FileUnreadable(
            f"{name}: not a SIESTA eigenvalue file (its first line the Fermi "
            f"level alone, its second the bands, spin components and "
            f"k-points)")
    try:
        fermi = _G.fortran_number(rows[0][0])
        n_bands, n_spin, n_k = (int(t) for t in rows[1])
    except ValueError as exc:
        raise FileUnreadable(
            f"{name}: cannot read the Fermi level and the counts from its "
            f"first two lines: {exc}") from exc
    channels = _G.CHANNELS_BY_SPIN_COMPONENTS.get(n_spin)
    if channels is None:
        raise FileUnreadable(
            f"{name}: {n_spin} spin components -- a non-collinear or "
            f"spin-orbit run; an optical deck molbuilder writes computes one "
            f"channel or two")
    if n_bands < 1 or n_k < 1:
        raise FileUnreadable(
            f"{name}: {n_bands} band(s) at {n_k} k-point(s) -- no eigenvalue "
            f"to read")
    per_k = n_bands * n_spin
    values = np.empty((n_spin, n_k, n_bands), dtype=float)
    lines = iter(rows[2:])
    for k in range(n_k):
        got: List[float] = []
        first = True
        while len(got) < per_k:
            line = next(lines, None)
            if line is None:
                raise FileCutShort(
                    f"{name}: k-point {k + 1} of {n_k} holds {len(got)} of "
                    f"its {per_k} eigenvalues -- the file was cut short (the "
                    f"SCF stopped while writing it)")
            try:
                got.extend(_G.fortran_number(t)
                           for t in (line[1:] if first else line))
            except ValueError as exc:
                raise FileUnreadable(
                    f"{name}: k-point {k + 1}: an eigenvalue is no number: "
                    f"{exc}") from exc
            first = False
        if len(got) != per_k:
            raise FileUnreadable(
                f"{name}: k-point {k + 1} holds {len(got)} eigenvalues; its "
                f"second line counts {n_bands} band(s) times {n_spin} spin "
                f"component(s), {per_k}")
        values[:, k, :] = np.asarray(got).reshape(n_spin, n_bands)
    return Eig(path=str(p), fermi_ev=fermi, eigenvalues_ev=values,
               spin=channels)


def is_eig(path) -> bool:
    """Whether ``path`` begins as an ``.EIG`` does -- one number on its first
    line, three whole numbers on its second -- read from those two lines
    alone."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            first, second = fh.readline().split(), fh.readline().split()
        _G.fortran_number(first[0])
        counts = [int(t) for t in second]
    except (OSError, ValueError, IndexError):
        return False
    return len(first) == 1 and len(counts) == 3


__all__ = ["Eig", "read_eig", "is_eig"]


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.parse.engines.siesta_grammar",
                "molbuilder.parse.errors")
