"""The junctions real relaxations start from (`support.real_runs`), built in
source, each the smallest that shows what its tests read; and an Au(111)
junction built the way the app builds one, for the lead checks a citation
asks (:func:`au111_junction`).
"""
from __future__ import annotations

from molbuilder.structure import FROZEN_LABEL
from molbuilder.transport.sort import (REGION_BRIDGE, REGION_BUFFER,
                                       REGION_LEFT_ELECTRODE,
                                       REGION_RIGHT_ELECTRODE)


def bridged_chain() -> dict:
    """The smallest junction a transport calculation's decks read fully: a
    hydrogen chain for leads, nine atoms each and held, as the real-junction
    test's are (`test_transport_on_a_real_junction_e2e.py`), with a bridge of
    two other elements, so a species order has something to order; a wire,
    isolated across in an 8 A box, one spacing of room along transport."""
    elements = ["H"] * 9 + ["C", "O"] + ["H"] * 9
    n = len(elements)
    regions = {REGION_LEFT_ELECTRODE: list(range(9)), REGION_BRIDGE: [9, 10],
               REGION_RIGHT_ELECTRODE: list(range(11, n))}
    regions[FROZEN_LABEL] = (regions[REGION_LEFT_ELECTRODE]
                             + regions[REGION_RIGHT_ELECTRODE])
    return {"elements": elements,
            "positions": [[4.0, 4.0, 1.1 * i] for i in range(n)],
            "regions": regions, "cell": [8.0, 8.0, 1.1 * n],
            "axis_kind": ["isolated", "isolated", "transport"]}


def uneven_chain() -> dict:
    """Hydrogen on a square lattice, stacked along transport at the spacing
    it has across, so its leads continue through the side boundaries as they
    must (`cell.transverse_vacuum`), a buffer atom past its left lead, its
    leads of eight and nine atoms and held: what a symmetric junction cannot
    tell, in the seconds hydrogen takes -- a count hardcoded for both leads, a
    buffer's anchors, the k-points across."""
    n = 22
    regions = {REGION_BUFFER: [0], REGION_LEFT_ELECTRODE: list(range(1, 9)),
               REGION_BRIDGE: list(range(9, 13)),
               REGION_RIGHT_ELECTRODE: list(range(13, n))}
    regions[FROZEN_LABEL] = (regions[REGION_LEFT_ELECTRODE]
                             + regions[REGION_RIGHT_ELECTRODE])
    return {"elements": ["H"] * n,
            "positions": [[1.0, 1.0, 2.0 * i] for i in range(n)],
            "regions": regions, "cell": [2.0, 2.0, 2.0 * n],
            "axis_kind": ["periodic", "periodic", "transport"]}


# ---- an Au(111) junction, through the slab API ------------------------ #

def au111_junction(n_layers) -> dict:
    """A junction whose leads are built the way the app builds one --
    `modify.add_slab`, one grown down from a sulfur and one up, ``n_layers``
    deep a side: the leads held, in the cell the slab API gave them, the
    transport axis closed to one layer spacing past the top lead.

    THROUGH THE REAL SLAB API, not `ase.build.fcc111` by hand (user,
    2026-09-21: *"Do you even know that we actually have a slab creation
    API for all of this?"*).  The verdicts are identical either way --
    checked -- but a fixture that hand-rolls the builder is testing a
    geometry nobody's workflow produces, and the whole subject here is
    what a real lead does at its periodic boundary."""
    import numpy as np
    from molbuilder.modify import add_slab
    from molbuilder.structure import Structure
    seed = Structure(elements=["S"], positions=np.array([[0.0, 0.0, 30.0]]))
    left = add_slab(seed, element="Au", plane="111", size=(2, 2, n_layers),
                    grow="-z")
    st = add_slab(left, element="Au", plane="111", size=(2, 2, n_layers),
                  start_z=5.0, grow="+z")
    pos = np.asarray(st.positions, dtype=float).copy()
    pos[0, 2] = 2.5                             # the sulfur, between the leads
    pos[:, 2] -= pos[:, 2].min()
    n = 4 * n_layers
    # Listed lower lead, sulfur, upper lead, as the engine reads a junction.
    order = list(range(1, n + 1)) + [0] + list(range(n + 1, 2 * n + 1))
    layers = np.unique(np.round(pos[order[:n], 2], 4))
    cell = np.asarray(st.cell, dtype=float).copy()
    cell[2] = [0.0, 0.0, float(pos[:, 2].max()) + layers[1] - layers[0]]
    return {"elements": [st.elements[i] for i in order],
            "positions": pos[order].tolist(),
            "cell": cell.tolist(),
            "axis_kind": ["periodic", "periodic", "transport"],
            "regions": {REGION_LEFT_ELECTRODE: list(range(n)),
                        REGION_BRIDGE: [n],
                        REGION_RIGHT_ELECTRODE: list(range(n + 1, 2 * n + 1)),
                        FROZEN_LABEL: [i for i in range(2 * n + 1) if i != n]}}
