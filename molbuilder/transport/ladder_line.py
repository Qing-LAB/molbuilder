"""A TRANSPORT STAGE'S LINE ON THE LADDER -- its pair's ``result_line`` part
(`web/results.md` § 2.4; `execution/architecture.md` § 3.3).

MODULE  transport.ladder_line (floor 6, observe)
ROLE    :func:`result_line` -- *N SCF steps*, what the row's converged column
        does not say, for the seed and each lead, over the facts its run's
        summary holds (`transport.run_words.result_facts`); none for the
        device, whose count and report say it, and for the transmission
USED-BY the kind table (`transport.on.siesta`), resolved by floor 6
        (`jobset.runstatus.stage_line`)
"""
from __future__ import annotations

from typing import Optional

from ..calcdirs import where
from ..identity import stage_name
from .stages import DEVICE_RUNG


def result_line(calc, got, facts) -> Optional[str]:
    """*N SCF steps* -- ``None`` for the device."""
    if stage_name(where(got.run).stage) == DEVICE_RUNG:
        return None
    n = facts["scf_steps"]
    return f"{n} SCF step{'' if n == 1 else 's'}"


__all__ = ["result_line"]
