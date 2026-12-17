"""Shared helpers for the spectra test suite: the config a vibration deck is
prepared from, no result of a run among them.

Plain module -- import directly:

    from tests.spectra._helpers import _spectra_cfg

(Not a pytest conftest fixture because the call sites use these as
factory functions with optional arguments -- fixture indirection would
add noise without value.)
"""

from __future__ import annotations

from molbuilder.structure import Structure


def _spectra_cfg(struct: "Structure" = None, **overrides):
    """The config shape the vibration deck and the Methods fragment
    actually read at run time.

    This builds the real thing: `PySCFConfig` seen through
    `pyscf.vibration_deck.VibrationConfigView`, which is the object the emitters
    and the kind's validation both receive.  A test written against this
    cannot pass on a shape production never sees.  The structure is the
    road's water unless the test hands its own.
    """
    from molbuilder.config.pyscf import PySCFConfig
    from molbuilder.pyscf.vibration_deck import VibrationConfigView
    from support.road import water_in_vacuum

    if struct is None:
        struct = water_in_vacuum()
    return VibrationConfigView(PySCFConfig(**overrides), struct)
