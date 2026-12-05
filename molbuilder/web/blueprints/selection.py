"""Selection blueprint -- rule evaluator (L2).

The selection system is layered:

  * L1 (:mod:`molbuilder.selection`) -- pure-Python rule dataclasses
    + evaluator + its reader of JSON.  Independent of Flask, used by
    engines + tests + this blueprint.
  * **L2 (this module)** -- HTTP endpoint that turns a JSON rule
    tree into a list of selected atom indices.  Stateless:
    every request is self-contained, the server stores no per-user
    selection state.

See ``docs/web/molview.md`` for the full module
contract, including the public API surface of the store.

Endpoints
---------

``POST /api/selection/eval``
    Evaluate a rule against the workspace's atoms.

    Response::

        {
          "selected_indices": [0, 1, 2, ...],
          "count": N,
          "n_atoms_total": M
        }
"""

from __future__ import annotations

from typing import Dict

from flask import Blueprint, jsonify, request

from molbuilder.selection import (
    SelectionError, evaluate,
    from_json as rule_from_json,
)
from molbuilder.structure import Structure

# NO PATH VALIDATOR, AND NOTHING THAT READS A FILE: the browser sends the
# atoms it is looking at.
from ._shared import err

bp = Blueprint("selection", __name__)


def _struct_from_atoms(atoms: list) -> Structure:
    """Build a Structure from the workspace's IN-MEMORY atom list (the store's
    ``atoms``) so a filter evaluates against MEMORY, not the stale saved file
    (`web/molview.md` § 9.5). The filter rules are label/element/index/
    residue only -- no geometry -- so positions are placeholders. The workspace
    module (ws.*) is the single source of truth."""
    if not isinstance(atoms, list):
        raise ValueError("'atoms' must be a list")
    for i, a in enumerate(atoms):
        if not isinstance(a, dict):
            raise ValueError(f"atoms[{i}] must be an object")
        if not a.get("element"):
            raise ValueError(f"atoms[{i}] names no element")
    elements = [str(a["element"]) for a in atoms]
    n = len(elements)
    positions = [[0.0, 0.0, 0.0] for _ in range(n)]
    regions: Dict[str, list] = {}
    for i, a in enumerate(atoms):
        for label in (a.get("labels") or []):
            if isinstance(label, str) and label:
                regions.setdefault(label, []).append(i)
    # WHAT THE CALLER HOLDS, in the one spelling it sends (`model-jobs.js`):
    # `by_residue_name`, `by_atom_name` and `by_chain_id` are rule kinds
    # (`selection.py`).  An atom that states none takes `Structure`'s own
    # default for it, read off a structure built without the column -- never
    # a default typed here.
    bare = Structure(elements=elements, positions=positions)

    def column(key: str, own: list) -> list:
        return [str(a[key]) if a.get(key) else own[i]
                for i, a in enumerate(atoms)]

    return Structure(
        elements=elements,
        positions=positions,
        regions={k: sorted(set(v)) for k, v in regions.items()},
        residue_names=column("residueName", bare.residue_names),
        atom_names=column("atomName", bare.atom_names),
        chain_ids=column("chainId", bare.chain_ids),
    )


@bp.route("/api/selection/eval", methods=["POST"])
def selection_eval():
    """Evaluate a rule against the workspace and return the selected indices.

    Preferred body (Modify): ``{atoms: [...store atoms...], rule}`` -- evaluate
    against the IN-MEMORY workspace (`web/molview.md` § 9.5), so filters
    reflect unsaved edits."""
    if not request.is_json:
        return err("request body must be JSON")
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return err("request body must be a JSON object")
    # THE BROWSER SENDS THE ATOMS IT IS LOOKING AT.  MolView holds the
    # structure; a filter is answered against that, never against a file
    # -- the file on disk may not be what is on screen.
    atoms = payload.get("atoms")
    if not isinstance(atoms, list):
        return err("missing 'atoms'")
    try:
        struct = _struct_from_atoms(atoms)
    except ValueError as exc:
        return err(f"invalid 'atoms': {exc}")
    raw = payload.get("rule")
    if raw is None:
        return err("missing 'rule' in request body")
    try:
        rule = rule_from_json(raw)
    except SelectionError as exc:
        return err(f"invalid rule: {exc}")
    try:
        indices = evaluate(rule, struct)
    except SelectionError as exc:
        return err(f"evaluation failed: {exc}")
    return jsonify({
        "ok":               True,
        "selected_indices": sorted(indices),
        "count":            len(indices),
        "n_atoms_total":    len(struct.elements),
    })


