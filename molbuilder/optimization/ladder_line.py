"""AN OPTIMIZATION STAGE'S RESULT ON THE LADDER -- its pair's ``result_facts``
and ``result_line`` parts, on SIESTA and on PySCF alike (`web/results.md`
§ 2.4; `execution/architecture.md` § 3.3).

MODULE  optimization.ladder_line (standard library; travels in
        ``mb_monitor.pyz``, `runwrap.members`)
ROLE    :func:`result_facts` -- the steps done and the force aimed at, what
        the monitor has read of the run's output, the same numbers as the
        relaxation record's ``n_steps`` and ``force_tolerance_ev_ang``
        (`model/parse.md` § 5b.1); :func:`result_line` -- *N steps, forces
        below F eV/Å* over them, what the row's converged column does not
        say
USED-BY the kind table (`optimization.on.siesta`, `optimization.on.pyscf`):
        the `summary` plugin beside a job (`run_plugins.summary`) and floor 6
        (`jobset.runstatus.stage_line`)
"""
from __future__ import annotations

from typing import Any, Dict, Optional

try:                                       # inside molbuilder
    from ..units import UNIT_ON_A_PAGE
except ImportError:                        # beside a job
    from units import UNIT_ON_A_PAGE  # type: ignore[no-redef]


def result_facts(run, names, reading) -> Optional[Dict[str, Any]]:
    """The steps done and the force aimed at, off the run's output as the
    monitor reads it (``reading``, `monitor.JobStatus`) -- ``None`` where it
    states either not yet.  SIESTA says a step is done as it begins the next:
    the last one is, once the relaxation has ended."""
    st = reading()
    if st.steps_done is None or st.max_force_tol is None:
        return None
    return {"steps": int(st.steps_done) + (st.relaxed is not None),
            "force_ev_ang": float(st.max_force_tol)}


def result_line(calc, got, facts) -> Optional[str]:
    """*N steps, forces below F eV/Å*."""
    n = facts["steps"]
    return (f"{n} step{'' if n == 1 else 's'}, forces below "
            f"{facts['force_ev_ang']:g} {UNIT_ON_A_PAGE['eV/angstrom']}")


__all__ = ["result_facts", "result_line"]

#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle
#: (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.units",)
