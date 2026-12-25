"""WHAT ``summarize task`` ADDS UP FOR A VIBRATION -- the summary the kind
table names for a SIESTA vibration (``sum``, `execution/architecture.md`
§ 3.3; a PySCF vibration's pair names none, its one run giving every
displacement): its force-constant stages compared, a displacement sweep
(`engines/vibration.md` § 5.9), where it has two or more; and its Raman
across the stages at a laser, the table as a file (`engines/vibration-raman.md`
§ 3.1, item 7), where it has a *Refine Raman* stage.  A calculation with
neither says why, in both rules' words
(`spectra.displacement_sweep.why_no_sweep`,
`spectra.raman_stages.why_no_refinement`).

MODULE  spectra.vibration_sum (floor 6, the kind's summary
        `jobset.summarize` adds up): the sweep's reader and writer are the
        vibration kind's (`spectra.displacement_sweep`), the table's its
        composer and writer (`spectra.raman_stages`); this declares the
        summary from them, its options each with its rule
        (`summarize.SumOption`).
"""
from __future__ import annotations

from typing import Optional

from molbuilder.spectra.displacement_sweep import (
    SweepError, collect_sweep, sweep_table_text, why_no_sweep, write_sweep)
from molbuilder.spectra.raman_stages import (
    raman_stages, raman_stages_record, raman_stages_text, why_no_refinement,
    write_raman_stages)
from molbuilder.jobset.summarize import SumError, SumOption, Summed, TaskSum
from molbuilder.runfiles import ROLE_RAMAN_STAGES

#: THE WORDS THE NEXT STEP ASKS FOR THE LASER IN, after its flag
#: (`job-system.md` § 5.3: a value only the person knows, asked for in
#: words).
_LASER_ASKED = ("your laser's wavelength in nm, for the Raman across the "
                "stages")


def _why_none(calc) -> Optional[str]:
    """Why ``calc`` has nothing to add up -- neither a displacement sweep
    nor a *Refine Raman* stage -- in both rules' sentences, or ``None``."""
    sweep, refine = why_no_sweep(calc), why_no_refinement(calc)
    if sweep is None or refine is None:
        return None
    return f"{sweep}; and {refine}"


def _run(calc, base, *, say, **typed) -> Summed:
    """The force-constant stages compared, where there are two or more, and
    the Raman across the stages at ``laser_nm``, where there is a
    refinement and a laser is given -- each composed from what has landed
    before either is written, so a refusal of either leaves both as the
    last summarize wrote them; ``tolerance_cm1`` flags a mode whose
    frequency spreads by more than it.  A refinement and no laser: the
    table not written, and the line that asks for one said -- no refusal.
    ``say`` is unused: neither says anything as it reads.  ``typed``, the
    options the person typed (:data:`SUM`'s), by name."""
    from molbuilder.jobset.commands import block, summarize_line
    from molbuilder.jobset.summarize import asked_of
    tolerance_cm1 = typed.get("tolerance_cm1")
    laser_nm = typed.get("laser_nm")
    sweep = table = None
    if why_no_sweep(calc) is None:
        try:
            sweep = collect_sweep(calc, tolerance_cm1=tolerance_cm1)
        except SweepError as e:
            raise SumError(str(e)) from None
    refines = why_no_refinement(calc) is None
    if refines and laser_nm is not None:
        try:
            table = raman_stages(calc, laser_nm=laser_nm)
        except (ValueError, OSError) as e:
            raise SumError(str(e)) from None
    texts, written, ledger = [], [], {}
    if sweep is not None:
        out = write_sweep(base, sweep)
        texts.append(sweep_table_text(sweep))
        written.append(out)
        ledger.update(sweep=str(out),
                      stages=[x["name"] for x in sweep["stages"]],
                      pending=len(sweep["pending"]),
                      failed=len(sweep["failed"]),
                      tolerance_cm1=tolerance_cm1)
    if table is not None:
        out = write_raman_stages(calc, table)
        texts.append(raman_stages_text(raman_stages_record(calc, table)))
        written.append(out)
        ledger.update(raman_stages=str(out), laser_nm=float(laser_nm))
    elif refines:
        # THE LINE THAT ASKS FOR IT, as the next step asks (`job-system.md`
        # § 5.3): it runs as printed, what was typed kept on it, the laser
        # asked for after its `#`.
        texts.append("the Raman across the stages is read at a laser: no "
                     "table written --\n"
                     + block([summarize_line(base, asked_of(calc, SUM),
                                             typed.items())]))
    return Summed(text="\n\n".join(texts), written=tuple(written),
                  ledger=ledger)


SUM = TaskSum(
    event="vibration-summary", run=_run, why_none=_why_none,
    options=(
        SumOption(
            name="tolerance_cm1", why_not=why_no_sweep,
            help="a SIESTA vibration's displacement sweep: flag every mode "
                 "whose frequency spreads by more than this across the "
                 "force-constant stages (cm^-1).  Without it nothing is "
                 "flagged -- the numbers are stated and the judgement is "
                 "yours."),
        SumOption(
            name="laser_nm", why_not=why_no_refinement, asks=_LASER_ASKED,
            help="a SIESTA vibration with Refine Raman stages: the laser's "
                 "wavelength (nm) its Raman across the stages is written "
                 f"at, into <label>{ROLE_RAMAN_STAGES}.  Without it no "
                 "table is written."),
    ))
