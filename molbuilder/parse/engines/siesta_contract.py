"""THE SETTINGS A SIESTA DECK STATES, in the catalogue's names -- SIESTA's
reading for the recorded contract (`parse.contract.contract_of`,
`model/parse.md` § 5b): the ``.fdf`` through the shipped parameter parser
(``parse_fdf_params``), each setting the recorded contract carries
(`parse.contract.recorded_keys`).  The deck's catalogue row names it for ``contract``
(`runfiles.WRITTEN`), so the contract door picks it for a deck in SIESTA's
role.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

#: WHERE THE DECK'S READING HOLDS each recorded setting: its catalogue name
#: -> the ``FdfParams`` attribute, in the catalogue's unit (the parse
#: converts each on the way in).  WHICH settings are recorded is the
#: contract's (`parse.contract.recorded_keys`); this says only where each is.
_FDF_ATTRIBUTE = {
    "basis_size":             "basis_size",
    "pao_energy_shift":       "energy_shift_ry",
    "xc_functional":          "xc_functional",
    "xc_authors":             "xc_authors",
    "mesh_cutoff":            "mesh_cutoff_ry",
    "kgrid":                  "kgrid",
    "kgrid_displacement":     "kgrid_displacement",
    "electronic_temperature": "electronic_temperature_k",
    "net_charge":             "net_charge",
    "spin_treatment":         "spin_treatment",
    "unpaired_electrons":     "unpaired_electrons",
    "mixing_weight":          "mixing_weight",
    "pulay_history":          "pulay_history",
    "dm_tolerance":           "dm_tolerance",
    "h_tolerance":            "h_tolerance_ev",
    "dm_energy_tolerance":    "dm_energy_tolerance_ev",
    "scf_energy_converge":    "scf_energy_converge",
}


def contract_fields(deck: Path) -> Optional[Dict[str, Any]]:
    """The settings ``deck`` states, ``{catalogue name: value}`` in the
    catalogue's units -- the fields it states, and its electronic state, which
    SIESTA's defaults answer where it is silent -- or ``None`` for a deck
    that does not read, or states a unit this build cannot convert: no
    contract rather than a wrong one."""
    from ..fdf import parse_fdf_params, read_deck
    from ...units import UnknownUnit
    try:
        # THE DECK AS THE ENGINE READS IT (`read_deck`): a block read from
        # a file beside it -- a vibration call's coordinates -- inlined.
        text = read_deck(deck)
    except OSError:
        return None
    try:
        p = parse_fdf_params(text)
    except UnknownUnit:
        # No contract rather than a wrong one: recording a number this
        # build could not convert would put a value in the record that
        # the deck does not state.
        return None
    from ..contract import recorded_keys
    contract: Dict[str, Any] = {}
    for name in recorded_keys():
        value = getattr(p, _FDF_ATTRIBUTE[name])
        # THE K-POINT MESH'S counts, all three, and its offset are tuples in
        # the reading and lists in the record (`engines/siesta.md` § 6.1).
        if isinstance(value, tuple):
            value = list(value) or None
        if value is not None:
            contract[name] = value
    return contract


__all__ = ["contract_fields"]
