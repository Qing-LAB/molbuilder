"""A VIBRATION STAGE'S LINE ON THE LADDER -- the vibration pairs' ``result_line``
and ``no_result`` parts (`web/results.md` § 2.4; `execution/architecture.md`
§ 3.3; `engines/vibration-frames.md` § 1, *Where they live*).

MODULE  spectra.ladder_line (floor 6, beside `spectra.raman_stages`)
ROLE    the kind table's ``result_line`` and ``no_result`` on SIESTA and on
        PySCF, each handed the calculation and the stage's newest run's
        `continuation.RunResult`, as `continuation.stage_shown` answered
        its caller, never read again: the line the stage's ladder row says
        of its result, over the facts its run's summary holds
        (`spectra.results.result_facts`) -- *N modes* on SIESTA, whose count
        says its calls; *N modes · infrared · Raman* on PySCF -- and why it
        holds none, in the reader's own sentences
        (`vibration_frames.no_result_words`, `pyscf_no_result_words`)
USED-BY the kind table (`vibration.on.siesta`, `vibration.on.pyscf`),
        resolved by floor 6 -- the ladder's row and the stage's view
        (`jobset.runstatus.stage_line`) -- and by the readers of a named
        result (`vibration_frames`), the displacement sweep
        (`spectra.displacement_sweep.stage_results`)
"""
from __future__ import annotations

from typing import List, Optional


def _modes_said(facts) -> str:
    """*N modes*, as a row says a result's count of modes."""
    n = facts["modes"]
    return f"{n} mode{'' if n == 1 else 's'}"


def _holds_result(got) -> bool:
    """Whether the run holds its vibration result: the file it opens is one
    (`sidecars.spectra.result_role_of`, by its name) -- a run of one opens
    its output until its result is written (`model/parse.md` § 5.2)."""
    from ..sidecars.spectra import result_role_of
    return got.path is not None and result_role_of(got.path) is not None


def siesta_result_line(calc, got, facts) -> Optional[str]:
    """A SIESTA VIBRATION'S LINE (`web/results.md` § 2.4): *N modes* -- its
    count says its calls, *optical k of M done*."""
    return _modes_said(facts)


def pyscf_result_line(calc, got, facts) -> Optional[str]:
    """A PYSCF VIBRATION'S LINE (`web/results.md` § 2.4): *N modes ·
    infrared · Raman* -- the modes, and each of the two the result holds."""
    said: List[str] = [_modes_said(facts)]
    said += [words for phase, words in (("ir", "infrared"),
                                        ("raman", "Raman")) if facts[phase]]
    return " · ".join(said)


def siesta_no_result(calc, got) -> Optional[str]:
    """WHY A SIESTA VIBRATION'S RUN HOLDS NO RESULT, in the reader's own
    sentence (`vibration_frames.no_result_words`, `engines/vibration-frames.md`
    § 1): `jobset consolidate` named where its force constants are in hand
    and it is its stage's newest run -- ``None`` where it holds its result
    (:func:`_holds_result`), by the file's name, nothing read."""
    from ..vibration_frames import no_result_words
    return None if _holds_result(got) else no_result_words(calc, got)


def pyscf_no_result(calc, got) -> Optional[str]:
    """WHY A PYSCF VIBRATION'S RUN HOLDS NO RESULT, in the reader's own
    sentence (`vibration_frames.pyscf_no_result_words`): not ended, its
    script writes it as it starts -- ``None`` where it holds its result
    (:func:`_holds_result`)."""
    from ..vibration_frames import pyscf_no_result_words
    return None if _holds_result(got) else pyscf_no_result_words(calc, got)


__all__ = ["siesta_result_line", "pyscf_result_line", "siesta_no_result",
           "pyscf_no_result"]
