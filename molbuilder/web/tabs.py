"""Canonical tab order — single source of truth.

The tab line ``_app_header.html`` draws and the bare-``/`` landing
redirect both derive from this list.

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
  * ``group`` -- the group of the tab line it is shown in, its tabs
                  written together; ``None`` for a tab set apart at the
                  line's right end (`web/tabs.md` § 1).

The first entry is the canonical landing tab — the bare host
(``/``) 302-redirects to ``TABS[0]["path"]``.

Routes still match the ``path`` field 1:1.  The line's groups are the
contract's (`web/tabs.md` § 1), and its test states them as § 1 does, in a
copy of its own: a regroup is written here, in § 1 and in that copy.
"""
from __future__ import annotations

from typing import Final, List, Optional, TypedDict


class Tab(TypedDict):
    key:   str
    path:  str
    label: str
    group: Optional[str]


class Place(TypedDict):
    """One place of the tab line: a group, its name and its tabs, or a tab
    set apart (``group`` ``None``, ``tabs`` that one tab)."""
    group: Optional[str]
    tabs:  List[Tab]


TABS: Final[List[Tab]] = [
    {"key": "molbuilder",
     "path": "/molbuilder",
     "label": "Molbuilder",
     "group": "Science"},
    {"key": "structure-optimization",
     "path": "/structure-optimization",
     "label": "Structure optimization",
     "group": "Science"},
    {"key": "spectrum-calculation",
     "path": "/spectrum-calculation",
     "label": "Spectrum calculation",
     "group": "Science"},
    {"key": "transport-calculation",
     "path": "/transport-calculation",
     "label": "Transport calculation",
     "group": "Science"},
    {"key": "task-setup",
     "path": "/task-setup",
     "label": "Task setup",
     "group": "Tasks"},
    # AFTER TASK SETUP, WHICH PREPARES WHAT IT LAUNCHES: the jobs on the
    # machine the server runs on, and a calculation launched
    # (`web/tabs.md` § 4a).
    {"key": "jobs",
     "path": "/jobs",
     "label": "Jobs",
     "group": "Tasks"},
    {"key": "results",
     "path": "/results",
     "label": "Results",
     "group": "Information"},
    # LAST BUT ONE, beside Documents: neither is about a calculation, and
    # both are places you go once rather than every session.  Putting a
    # machine-level settings tab among the calculation tabs would suggest it
    # belonged to whichever one you had open, which is exactly the confusion
    # it was split out of (`this-machine.md` 1).
    {"key": "this-machine",
     "path": "/this-machine",
     "label": "This machine",
     "group": "Information"},
    {"key": "documents",
     "path": "/documents",
     "label": "Documents",
     "group": "Information"},
    # LAST, AND SET APART (no group): at the line's right end, out of the
    # menu of groups.  The only tab that runs YOUR code rather than
    # molbuilder's, and the only one whose env is opt-in -- on a machine that
    # never installs it the tab is a dead end, so it sits where a dead end
    # costs least.
    {"key": "jupyternb",
     "path": "/jupyternb",
     "label": "JupyterLab",
     "group": None},
]


def _tab_line() -> List[Place]:
    """The tab line's places, in ``TABS``' order: each group once, its tabs
    in their order; each tab of no group a place of its own."""
    places: List[Place] = []
    for tab in TABS:
        group = tab["group"]
        if group is not None and places and places[-1]["group"] == group:
            places[-1]["tabs"].append(tab)
            continue
        places.append({"group": group, "tabs": [tab]})
    return places


#: THE TAB LINE, as `_app_header.html` draws it (`web/tabs.md` § 1).
TAB_LINE: Final[List[Place]] = _tab_line()


def landing_path() -> str:
    """Return the path the bare host ``/`` redirects to.

    Always the first tab's path; computed from ``TABS`` rather than
    hard-coded so a reorder picks up the new first tab automatically.
    """
    return TABS[0]["path"]
