"""Selection blueprint -- rule evaluator (L3).

The selection system is layered:

  * L1 (:mod:`molbuilder.selection`) -- pure-Python rule dataclasses
    + evaluator + its reader of JSON.  Independent of Flask, used by
    engines + tests + this blueprint.
  * **L3 (this module)** -- HTTP endpoint that turns a JSON rule
    tree into a list of selected atom indices.  Stateless:
    every request is self-contained, the server stores no per-user
    selection state.

See ``docs/web/molview.md`` for the full module
contract, including the public API surface of the store.

Endpoints
---------

``POST /api/selection/eval``
    Evaluate a rule against the structure the viewer holds.

    Response::

        {
          "selected_indices": [0, 1, 2, ...],
          "count": N,
          "n_atoms_total": M
        }
"""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from molbuilder.selection import (
    SelectionError, evaluate,
    from_json as rule_from_json,
)

# NO PATH VALIDATOR, AND NOTHING THAT READS A FILE: the browser sends the
# structure it is looking at, in the envelope every edit sends.
from ._shared import err, struct_from_body

bp = Blueprint("selection", __name__)


@bp.route("/api/selection/eval", methods=["POST"])
def selection_eval():
    """Evaluate a rule against the structure the viewer holds and return the
    selected indices.

    Body: ``{structure, rule}`` -- ``structure`` the envelope every edit
    sends (`web/web-api.md` § 1), read by the one reader
    (:func:`._shared.struct_from_body`), so a filter is answered against
    what is on screen, unsaved labels and edits included
    (`web/molview.md` § 9.5)."""
    if not request.is_json:
        return err("request body must be JSON")
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return err("request body must be a JSON object")
    # THE BROWSER SENDS THE STRUCTURE IT IS LOOKING AT.  MolView holds the
    # structure; a filter is answered against that, never against a file
    # -- the file on disk may not be what is on screen.
    try:
        struct = struct_from_body(payload)
    except ValueError as exc:
        return err(str(exc))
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
