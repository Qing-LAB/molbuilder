"""The vibration kind's own modules -- its result, how it is read, written,
derived and exported (`engines/vibration.md` § 6, the result file;
`web/spectra.md`, the page), each listed with what it owns in the one file
map, `engines/vibration.md` § 8.1 (a kind's own modules,
`execution/architecture.md` § 3.3).  The package re-exports nothing: each
caller imports the module that owns what it asks, so loading one module
never loads the rest (`vibration`, which the result's modules import,
imports some of these in turn).

The PySCF deck is rendered by ``molbuilder.pyscf.vibration_deck`` through
the ordinary ``spec_for`` seam; the PySCF script imports what it runs of
these -- the assembly and the thermochemistry among them -- from
``mb_pyscf.pyz`` (`engines/vibration.md` § 4.1), a SIESTA vibration's
steps run from
``mb_vibration.pyz``.

A spectra calculation is described by `PySCFConfig`; the shape the deck and
the Methods fragment read is `pyscf.vibration_deck.VibrationConfigView` --
no config of this package's own, which would be a second description of
the same calculation.
"""
