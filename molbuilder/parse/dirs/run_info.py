"""Run-directory ``info`` composition — what a run says ABOUT itself.

``info`` is a structure's free store (`model/structure.md` § 2.2a): a dict of key -> value that DESCRIBES a
structure without being part of it.  The tab a viewer sits in is the one
that knows what describes the run it is showing (user, 2026-08-30: *"it
is always the tab it resides in that provides that information"*), and
every such tab asks the same question — **what does this run directory
say about itself?**  This is that question's one answer.

**A new metadata category is a new KEY here, listed among a run's records
in ``structure.RUN_INFO_KEYS``** -- so a deck leaves it behind and the record
history keeps it (`model/structure.md` § 2.2a).  That is the whole reason
``info`` is a free dict rather than a field per category: it rides
``installMolecule`` in and ``exportFile`` out already (`web/molview.md` § 8.4a), so a key
added here reaches the viewer, the Metadata pane and the exported
``.molstruct.json`` pair without another line changing.

**And a run a structure enters leaves these behind**
(:func:`info_without_run_records`): they describe the run the structure
came out of.  The one filter both engines' decks apply -- PySCF's sidecar
payload (`pyscf.input.sidecar_for`) and a SIESTA force-constant deck's
`vibration` block (`spectra.siesta_rung`) (`engines/vibration.md` § 6.10,
part 1).

Two keys:

* ``calculation`` — the electronic contract the run's own deck records
  (``parse.contract.contract_of``), in the catalogue's own names
  (``parse.contract.recorded_keys``: what the catalogue's citation tag
  names, and the electronic state), so a cited run or pair defaults a
  transport calculation's template.
* ``relaxation`` — what the run did to the geometry it left, read from
  the output the viewer has open, which the caller hands down
  (``parse.contract.relaxation_of``, `model/parse.md` § 5b.1): its force
  tolerance, the largest force left on the atoms it moved, the held set
  and a fingerprint of the final geometry, so a structure exported from a
  finished relaxation can be checked against its own record when it is
  stated relaxed (`engines/vibration.md` § 2.2).

Callers, each handing the output it has open:
  * ``runs.view_of`` — the view of a run every door that builds a structure
    from one asks: the Results tab's load (``/api/watch/load``, the file it
    opened), the codec's read of an engine's own structure file in a run
    (the run door's choice, ``runs.openable``), ``xv2xyz --from-run`` (the
    run's own output), the transport citation (the run door's choice).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

# THE KEYS :func:`run_info` WRITES, and where the ones that left a structure
# are kept, are the structure module's (`model/structure.md` § 2.2a).
from molbuilder.structure import RECORD_HISTORY, RUN_INFO_KEYS


def info_without_run_records(info: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """A structure's ``info`` as a run it enters keeps it: every note but
    the run records, present and past -- :data:`RUN_INFO_KEYS` describe the
    run the structure came out of, its tolerance, its force, its level of
    theory, at its coordinates; the new run's are read from its own output
    when it is exported (`model/parse.md` § 5b), and the run's view writes
    the record history again from what the run started from
    (:data:`RECORD_HISTORY`, `model/structure.md` § 2.2a).  The one filter
    both engines' decks apply (`engines/vibration.md` § 6.10, part 1)."""
    return {k: v for k, v in (info or {}).items()
            if k not in RUN_INFO_KEYS and k != RECORD_HISTORY}


def run_info(*, named, deck: Union[str, Path, None] = None,
             output: Union[str, Path, None] = None,
             traj: Any = None,
             engine: Optional[str] = None,
             run_state: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The ``info`` block a run answers for itself, or ``None``.

    Its caller hands what it is shown from, both from the run door, because
    `parse/` cannot ask the door: ``deck``, the run's own deck
    (`runs.declared(run).deck`), whose stated contract is ``calculation``
    (`contract.contract_of`); ``output``, the run output a viewer has open --
    the run door's choice for a folder, or the file a person pointed at --
    whose record is ``relaxation`` (`contract.relaxation_of`), ``traj`` its
    parse when the caller holds one -- the viewer's load -- so the file is
    not parsed again; ``engine``, which ran -- the run door's answer
    (`runs.engine_at`, `running-a-job.md` § 4.2); ``run_state``, how its
    run stands, the run door's answer asked before the output is read
    (`runs.state_of`), ``None`` for a file no run of ours holds -- the
    relaxation record's ``run_state``; ``named``, how a file is
    named in a record so it names its run -- the run door's naming: a run's
    file by `runs.Run.record_name`, one no run of ours holds by its place in
    the projects tree (`projects.address`; `model/parse.md` § 5b.1).

    ``None`` rather than ``{}`` when the run says nothing: a field that is
    absent when there is nothing to say.  A caller that wants a dict either way writes
    ``or {}``; one that hands the answer to the viewer passes it through,
    and the viewer's own load door substitutes ``{}``.

    A file that cannot be read is a run with nothing to say, not a failed
    load; a defect in a reader is not caught.
    """
    from molbuilder.parse.contract import contract_of, relaxation_of
    from molbuilder.parse.errors import ParseError

    # A FILE THAT CANNOT BE READ is a run with nothing to say; a defect in
    # a reader is not caught (`run_record`'s rule).
    unreadable = (OSError, ValueError, ParseError)
    out: Dict[str, Any] = {}
    try:
        calculation = (contract_of(deck, source=named(deck))
                       if deck is not None else None)
    except unreadable:
        calculation = None
    if calculation is not None:
        out["calculation"] = calculation
    try:
        relaxation = (relaxation_of(output, source=named(output), traj=traj,
                                    engine=engine, run_state=run_state)
                      if output else None)
    except unreadable:
        relaxation = None
    if relaxation is not None:
        out["relaxation"] = relaxation
    return out or None
