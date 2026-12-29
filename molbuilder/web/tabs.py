"""Canonical tab order — single source of truth.

The tab nav rendered by ``_app_header.html`` and the bare-``/``
landing redirect both derive from this list, so reordering the
tabs (or adding / removing one) is a single-place change.

Each entry carries:

  * ``key``   -- matches ``{% set active_tab = "<key>" %}`` in
                  each tab's page template.
  * ``path``  -- the canonical URL the tab lives at.  The route
                  itself is registered in ``app.py`` for every tab but
                  two, which their blueprints register (``spectra.py``
                  for ``spectrum-calculation``; ``results.py`` for
                  ``results``).  Order in this list is the order
                  shown in the nav; the routes themselves are
                  distributed across modules.
  * ``label`` -- the visible tab name.

The first entry is the canonical landing tab — the bare host
(``/``) 302-redirects to ``TABS[0]["path"]``.

Routes still match the ``path`` field 1:1; tests that exercise
the URLs pull paths from this list rather than hard-coding the
strings, so a reorder lands in ONE place.
"""
from __future__ import annotations

from typing import Final, List, TypedDict


class Tab(TypedDict):
    key:   str
    path:  str
    label: str


TABS: Final[List[Tab]] = [
    {"key": "molbuilder",
     "path": "/molbuilder",
     "label": "Molbuilder"},
    {"key": "structure-optimization",
     "path": "/structure-optimization",
     "label": "Structure optimization"},
    {"key": "spectrum-calculation",
     "path": "/spectrum-calculation",
     "label": "Spectrum calculation"},
    {"key": "transport-calculation",
     "path": "/transport-calculation",
     "label": "Transport calculation"},
    {"key": "task-setup",
     "path": "/task-setup",
     "label": "Task setup"},
    # AFTER TASK SETUP, WHICH PREPARES WHAT IT LAUNCHES: the jobs on the
    # machine the server runs on, and a calculation launched
    # (`web/tabs.md` § 4a).
    {"key": "jobs",
     "path": "/jobs",
     "label": "Jobs"},
    {"key": "results",
     "path": "/results",
     "label": "Results"},
    # LAST BUT ONE, beside Documents: neither is about a calculation, and
    # both are places you go once rather than every session.  Putting a
    # machine-level settings tab among the calculation tabs would suggest it
    # belonged to whichever one you had open, which is exactly the confusion
    # it was split out of (`this-machine.md` 1).
    {"key": "this-machine",
     "path": "/this-machine",
     "label": "This machine"},
    {"key": "documents",
     "path": "/documents",
     "label": "Documents"},
    # LAST.  The only tab that runs YOUR code rather than molbuilder's, and
    # the only one whose env is opt-in -- on a machine that never installs it
    # the tab is a dead end, so it sits where a dead end costs least.
    {"key": "jupyternb",
     "path": "/jupyternb",
     "label": "JupyterLab"},
]


def landing_path() -> str:
    """Return the path the bare host ``/`` redirects to.

    Always the first tab's path; computed from ``TABS`` rather than
    hard-coded so a reorder picks up the new first tab automatically.
    """
    return TABS[0]["path"]
