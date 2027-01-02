"""Build blueprint -- structure-construction + emitter routes.

Routes (registered with no url_prefix; each carries its own full path):

    POST /api/build/molecule        build a Structure from sequence/SMILES/name
    POST /api/build/load            load an existing XYZ / PDB into a Structure
    POST /api/build/preflight       fast validate-only path (no rendering)
    GET  /api/build/schema/<engine> form-rendering schema for the SIESTA /
                                    PySCF describing tabs (engine ∈ {siesta,
                                    pyscf}; ?calculation=vibration narrows to
                                    the kind's items)
    POST /api/structure/{analyze,periodicity}
    POST /api/task-setup/{handover,prep,save,bench-grid,prep-plan}
    GET  /api/task-setup/{folder,machines,sweepable,columns,presets}

These endpoints share a single Flask app instance with the watch
blueprint at ``molbuilder/web/blueprints/watch.py``.  Two top-level
routes stay on the app itself rather than on this blueprint:

    GET  /                     redirect to the first tab
    GET  /api/health           liveness

JSON shape:

  /api/build/molecule -- body: {"kind": "peptide|dna|rna|smiles|name",
                                "input": "<sequence-or-smiles-or-name>",
                                ...optional kind-specific knobs}
                         returns the structure answer
                         (`_shared.ok_structure_response`): {"ok": True,
                         "structure": {...}, ..., "backend_used": "...",
                         "notices": [...]}

      DNA / RNA take add_hydrogens "auto" (default), "on" or "off" --
      `engines/builders.md` § 7, the builder's to read.

  /api/build/load     -- `web-api.md` § 2's row.

  The preflight reads the structure
  through ``_shared.struct_from_body`` -- the atoms as NUMBERS with their
  facts beside them, which is what the browser holds and what every other
  structure door already takes.
"""

from __future__ import annotations

from molbuilder.persist import acting as _acting  # an acting verb (`job-contracts.md` § 6.1b)
from molbuilder.identity import BENCH, TASK, WORK_KINDS

import dataclasses

import pathlib
from datetime import datetime
from typing import Any, Dict, NamedTuple, Optional, Tuple

from ...chemistry import BackendUnavailable as _BackendUnavailable
from ...chemistry import BuildRefused as _BuildRefused
from ...issues import Issue
from flask import Blueprint, jsonify, request
from ._shared import (
    err,
    item_record as _item_record,
    stated_params as _stated_params,
    catalogue_to_form_schema as _catalogue_to_form_schema,
    cited_pair_said,
    engine_key_for as _engine_key_for,
    issues_to_json as _issues_to_json,
    ok_structure_response,
    struct_from_body as _struct_from_body,
)

from molbuilder.builders import build
from molbuilder.engine_table import (EngineTableError, config_class,
                                     engine as _engine, relabelled)
# THE MACHINE A REQUEST NAMES, by its name: the tab labels the local machine
# `(this machine)`, a label and not a name, and the server speaks one
# vocabulary (`scheduler.record.machine_name`, `machine_label`).
from molbuilder.scheduler.record import machine_name
from molbuilder.structure import Structure
from molbuilder.template import stated_config
from molbuilder.validation import validate
from molbuilder.validation.task import PreflightRefused, refuse_on_error
from .files import _existing, _resolve_within_roots, _writable, exists_answer


bp = Blueprint("build", __name__)


@bp.route("/api/structure/analyze", methods=["POST"])
def api_structure_analyze():
    """The electronic state of a structure, for exactly what a form says.

    Body (JSON)::

      "structure": {elements, positions, metadata[, info]}
      "kind":  "optimization" | "vibration" | "transport"   (stated by every tab)
      "forms": {"<engine>": {net_charge, spin_treatment,
                             unpaired_electrons, method}}      (optional)

    The structure is THE ENVELOPE the page would hand over -- the one its
    viewer holds, the same the preflight and the hand-over send -- so the
    answer is about the structure the deck will be written for, its cell,
    its axis kinds and the record of the run it came from included.

    Returns the structure's chemistry FACTS (``analyze_structure``: the atom
    count, the metals and their usual spins) and, per engine, the
    ``ElectronicState`` the class resolves for that form's own items -- each
    value with where it came from (`science/chemistry-correctness.md`
    § 2a.5).  A blank item is the instruction "work it out", so the card and
    the chip show the answer the deck will carry, not a suggestion to copy:
    this route and the deck writers and the checks read the same class, and
    cannot disagree.  With no ``forms``, each engine that runs the kind is
    answered with every item blank.
    """
    body = request.get_json(silent=True) or {}
    from ._shared import struct_from_body
    try:
        struct = struct_from_body(body)
    except (ValueError, TypeError) as exc:
        return err(f"could not restore structure: {exc}", 400)
    return _analyze_response(struct, body)


def _analyze_response(struct, body):
    """The ONE analyze answer for a structure and the forms' items."""
    from dataclasses import asdict
    from molbuilder.chemistry import analyze_structure
    from molbuilder.electronic_state import electronic_state
    from molbuilder import kind_table

    kind = body.get("kind") or ""
    if not kind:
        return _unstated(kind=kind)
    refused = _not_in_tables(calculation=kind)
    if refused is not None:
        return refused
    forms = body.get("forms")
    if forms is not None and not isinstance(forms, dict):
        return err(
            "`forms` maps an engine to its form's "
            "items",
            400)
    runs = kind_table.kind(kind).engines
    if not forms:
        forms = {engine: {} for engine in runs}
    # The facts need every label to name an element (the answer is an
    # electron count): an unknown symbol is a 400 with the parser's own
    # message, never a 500.
    try:
        facts = analyze_structure(struct)
    except KeyError as exc:
        return err(str(exc).strip("'"), 400)
    states = {}
    for engine, items in forms.items():
        # WHO RUNS WHICH KIND is the kind table's (its parts, § 2a.3):
        # a form for an engine that does not run this kind has no state to
        # ask for.
        if engine not in runs:
            return err(
                f"no {engine!r} form for a {kind} "
                f"calculation: {kind} runs on "
                f"{', '.join(runs)}",
                400)
        # The form's items become the engine's config through the ONE
        # params door -- the same coercion the preflight and the hand-over
        # use -- so a blank means exactly what it means there.
        # WHAT THE PERSON STATED, read by the one reader: a blank the
        # config fills with the catalogue's value is not chosen, and said
        # so (`web/form-schema.md` § 1.1) -- laid over the one default by
        # the one door (`template.stated_config`).
        try:
            chosen = _stated_params(config_class(engine), items or {})
        except (TypeError, ValueError) as exc:
            return err(str(exc), 400)
        cfg, _ = stated_config(config_class(engine), kind,
                               (chosen, "person"))
        states[engine] = electronic_state(struct, cfg, kind=kind,
                                          chosen=chosen).as_dict()
    return jsonify({
        "ok":          True,
        "kind":        kind,
        "n_atoms":     facts.n_atoms,
        "metals":      facts.metals,
        "metal_hints": [asdict(h) for h in facts.metal_hints],
        "state":       states,
        # EACH ENGINE'S NAME, from its one home (the engine table): the
        # card heads each state with it.
        "engine_words": {e: _engine(e).words for e in states},
    })


@bp.route("/api/build/molecule", methods=["POST"])
def api_build_molecule():
    body = request.get_json(silent=True) or {}
    kind = (body.get("kind") or "").strip().lower()
    text = (body.get("input") or "").strip()
    # WHAT THE PERSON ASKED -- every field beside the kind and the text --
    # passed as sent: the build door refuses an unknown kind and an ask the
    # kind does not take (`builders.GENERATORS`, the kind's row), the
    # builder a value it does not take; one left out keeps the builder's own
    # default.
    asked: Dict[str, Any] = {name: value for name, value in body.items()
                             if name not in ("kind", "input")}
    try:
        # THE ONE BUILD DOOR (`builders.build`): "auto" resolved once, the
        # builder run, and what the build says of what it built -- its
        # findings, answered below as notices.
        made = build(kind, text, **asked)
    except _BackendUnavailable as exc:
        # NOT A SERVER FAULT.  `web-api.md` § 1 defines 5xx as *"an I/O
        # error, an engine that fell over, a bug"* -- a tool this install
        # lacks, or PubChem out of reach, is somewhere else's, and answering
        # 500 would tell the person molbuilder crashed when it did not.  It
        # is the contract's ADVISORY case: 200 with `ok: false`, `reason` and
        # `backend` machine-readable for the page, the message the one that
        # names what is missing and how it is installed.
        return err(
            str(exc),
            200,
            reason="backend_unavailable",
            # WHAT IS MISSING (`chemistry.BackendUnavailable.missing`) --
            # none named only when no nucleic-acid backend is installed for
            # `auto`.
            backend=exc.missing or "auto")
    except _BuildRefused as exc:
        # WHAT WAS ASKED CANNOT BE BUILT -- the one type every builder refuses
        # with (a one-sided strand label, a letter its alphabet does not
        # hold, a form no nucleic acid is built in): the request's, in the
        # builder's words (`engines/builders.md` § 1).
        return err(str(exc), 400)
    except Exception as exc:
        # web-api.md § 1, *Status codes* (server fault -> 5xx): anything else
        # a builder raises -- an engine that fell over, a fault of ours -- is
        # a server fault, never the request's.
        return err(str(exc), 500)
    struct, backend_used = made.structure, made.backend

    # THE GENERATOR SIGNS ITS WORK, AND THE SIGNATURE IS SELECTABLE.
    #
    # A structure built from a SMILES string, a PubChem name or a sequence
    # comes back carrying one region over every atom, named for the text that
    # produced it.  So "select the thing I just built" is one click on a label
    # the user already recognises, and the provenance rides in the sidecar with
    # everything else instead of living only in a status line that the next
    # load erases.
    #
    # THE TRAILING `#` MARKS IT MOLBUILDER'S.  Region labels are ONE
    # namespace, shared by the user's own labels and by the ones molbuilder
    # reads -- `L-electrode` and `R-electrode` among them, the leads
    # (`transport.sort.ELECTRODE_LABELS`).  The name generator takes whatever
    # a person types, and with the `#` after it the label is never a lead
    # name, whatever was typed; and a machine-written label stays told apart
    # from a hand-written one, which is the thing a shared namespace
    # otherwise loses (`model/structure-annotations.md` § 5.1).  Measured to
    # survive both persistence paths -- the
    # `.molstruct.json` pair and the deck's ATOM-METADATA block, whose lines
    # are already `#`-prefixed comments and whose readers strip a prefix rather
    # than splitting on the character.
    struct.set_label(f"{text}#", range(struct.n_atoms))

    # The structure in its one shape (``ok_structure_response``).
    # WHAT THE BUILD SAYS OF WHAT IT BUILT -- the structure's own findings
    # and what the backend does not build (`science/validation.md` § 4.1
    # R5) -- answered as notices beside the structure.
    from molbuilder.periodicity_gate import notices_for_report
    found = notices_for_report(made.findings)
    return ok_structure_response(struct, extra={
        # WHICH BACKEND BUILT IT -- a fact of the build, which the
        # generator's status line says (`modify/structure/panel-deps.js`).
        "backend_used":      backend_used,
        **({"notices": found} if found else {}),
    })


@bp.route("/api/structure/periodicity", methods=["POST"])
def api_periodicity():
    """The unified periodicity door (structure-periodicity.md § 6.2): ONE
    entry point for the Cell-page edits — ``vacuum`` / ``axis_kind`` /
    ``cell`` / ``box_corner`` and ``block`` (``periodicity_gate.OPS``) —
    through the frame-contract gate.

    Body: ``{"structure": <envelope>, "op": <one of OPS>, "payload": ...}`` --
    THE ENVELOPE every other structure door takes (web-api.md § 1), so a caller
    holding coordinates as numbers never writes a coordinate document to ask a
    question about them (molview.md § 11.7).  ``payload`` is required (may be
    ``null``) for ``cell`` / ``box_corner``, where ``null`` means "clear it" --
    omitting the key is an error rather than a silent clear.

    Response: the structure in its one shape (``_shared.structure_answer``,
    ``web-api.md`` § 1) and ``notices`` -- the box the edit set in the
    structure's ``metadata``, the box resolved beside it, so the client reads it
    through the same translator a load's answer goes through and there is one
    shape rather than two.  ``notices`` carries the rows, in the order,
    ``web/web-api.md`` § 4's ``/api/structure/periodicity`` row gives, for the Cell
    page (molview.md § 6.8).  There is no
    "the gate changed this" marker and there should not be: clause 1 forbids the
    gate writing a resolved value back, so nothing is ever changed to mark.

    ``op`` is one of ``vacuum`` / ``axis_kind`` / ``cell`` / ``box_corner`` /
    ``block``.  The first four set one field -- ``box_corner`` the origin the
    person assigns, stored as the offset (§ 6.0); ``block`` takes the WHOLE
    cell -- ``{cell, box_corner, axis_kind, vacuum}`` -- and checks it once, which is
    the only way to describe a change to two of them atomically (§ 6.2).

    400 on: an unknown op, a missing payload for ``cell`` / ``box_corner``, a
    malformed envelope, and every contract violation the gate raises (a box
    with no volume, a periodic axis with no explicit cell)."""
    from molbuilder.periodicity_gate import apply_edit, OPS
    body = request.get_json(silent=True) or {}
    op = body.get("op")
    if op not in OPS:
        return err(f"'op' must be one of {list(OPS)}", 400)
    if op in ("cell", "box_corner") and "payload" not in body:
        # For these ops a null payload is a DESTRUCTIVE action (clear /
        # reset) -- a dropped key must not be indistinguishable from an
        # explicit clear.
        return err(
            f"op '{op}' requires an explicit "
            f"'payload' (use null to clear/reset)",
            400)
    try:
        struct = _struct_from_body(body)
        # NOT GATED ON THE INCOMING STATE.  This is the page a bad box is
        # repaired on -- the load door admits one for exactly that reason --
        # so refusing the edit because the box is still bad would leave it
        # unfixable.  The RESULT is gated, inside the edit door: a box nothing
        # can be done with is refused there (`ValueError`, 400), which is
        # what `model/structure-periodicity.md` § 8.1 (seams 3 and 4) asks
        # for.  What is otherwise true
        # of the box that now exists, its conditions, the one answer
        # builder says.
        new_struct, receipts = apply_edit(struct, op, body.get("payload"))
        # WHAT THE BOUNDARY DOES TO THE CRYSTAL -- the verdict the slab
        # build gives, on the box just set (`science/junction-cell.md` § 6.1:
        # the loop closes where `c` is set).
        from .modify import box_seam_notices
        seam = box_seam_notices(new_struct)
    except ValueError as exc:
        return err(str(exc), 400)
    except Exception as exc:  # noqa: BLE001 -- malformed envelope -> 400
        return err(str(exc), 400)
    # THE STRUCTURE IN ITS ONE SHAPE, through the one builder every door
    # answers a structure with (`_shared.ok_structure_response`): the box the
    # edit set in its `metadata` and the box resolved beside it; its `info`
    # with the mark `apply_edit` set -- a box edit outdates the recorded
    # contract, decided here once, which `model-jobs.js` takes from this
    # answer.  Receipts first (what the edit did), then what is now true:
    # the box's conditions, the seam's verdict, the geometry's advice.
    from ._shared import ok_structure_response
    return ok_structure_response(new_struct, before=struct,
                                 extra={"notices": list(receipts)},
                                 found=seam)


def _write_structure(struct: Structure, path, *, overwrite: bool):
    """THE ONE WAY A WEB DOOR PUTS A STRUCTURE ON DISK (`model/structure.md`
    § 2.4) -- the save: written as the export writes it
    (`_shared.for_writing`: the user order, the box judged; a refusal is the
    door's 400, before anyone is asked to overwrite -- the codec's name rule
    among them, `StructureCodec.refused_name`), then the one "already here"
    answer of the pair it puts down (`files.exists_answer`), then the
    codec's pair, both or neither.  Returns the response, ``{ok, path,
    notices}``."""
    from molbuilder.sidecars.molstruct import sidecar_path_for
    from molbuilder.workingcopy_structure import StructureCodec
    from ._shared import for_writing
    # THE ONE WRITE-PATH CHECK first: below the root, its folder there, a
    # created name's rule, not a folder, not a symlink.
    path = _writable(pathlib.Path(path))
    refused = StructureCodec.refused_name(path)
    if refused is not None:
        return err(refused, 400)
    struct, notices = for_writing(struct)
    taken = exists_answer([path, sidecar_path_for(path)], overwrite)
    if taken is not None:
        return taken
    try:
        StructureCodec().write(struct, path)
    except ValueError as exc:          # the codec's refusal, in its words
        return err(str(exc), 400)
    except Exception as exc:  # noqa: BLE001 -- disk / permission -> 500
        return err(f"could not write {path.name}: {exc}", 500)
    return jsonify({"ok": True, "path": str(path),
                    "notices": list(notices)})


@bp.route("/api/structure/save", methods=["POST"])
def api_structure_save():
    """FILE-ONLY save through the ONE authority (``model/structure.md`` § 2.4), the
    symmetric inverse of the file-only load below.  The browser hands the SETTLED model
    as the structure envelope (web-api.md § 1); the SERVER writes the ``<stem>.xyz`` + ``<stem>.molstruct.json``
    pair via ``StructureCodec.write``.  Python owns the pairing, the write order/atomicity,
    AND the sidecar schema -- ``write`` stamps ``schema_version`` + the ``geometry_hash`` of what it writes
    (``molstruct.to_dict``), so the pair the load door reads back is VALID.  The browser
    never authors the sidecar envelope (the drift that made a browser-written sidecar
    unloadable).  Body: ``{"path": "<project-relative .xyz>", "structure": {...},
    "overwrite": bool}``.  Returns ``{ok:true, path, notices}`` | ``{ok:false, needsOverwrite:true, replaces}``
    (409, drives the tab's overwrite dialog) | ``{ok:false, error}`` -- and the
    periodicity gate runs here exactly as on export: the same
    refusal is the same 400, the same verdicts ride ``notices``."""
    body = request.get_json(silent=True) or {}
    path = body.get("path")
    overwrite = bool(body.get("overwrite"))
    if not isinstance(path, str) or not path:
        return err("missing or invalid 'path'", 400)
    # THE STRUCTURE, not a document the browser wrote: the one-path rule
    # (molview.md § 11.7) cannot be true while a door accepts bytes.  The structure arrives as the envelope every other door
    # takes (web-api.md § 1), and the SERVER writes both files from it.
    try:
        struct = _struct_from_body(body)
    except ValueError as exc:
        return err(str(exc), 400)
    # THE ONE WRITER a web door puts a structure on disk through
    # (:func:`_write_structure`): written as the export writes it -- a save
    # and a download cannot produce different bytes, nor disagree about a
    # refusal -- the one "already here" answer, then the codec's pair.
    return _write_structure(struct, _resolve_within_roots(path),
                            overwrite=overwrite)


@bp.route("/api/structure/export", methods=["POST"])
def api_structure_export():
    """The pair a save would write -- NAMED, and returned instead of written.

    Same generator, different destination: :func:`api_structure_save` puts
    ``StructureCodec.pair`` on disk and this hands it back through
    ``StructureCodec.files``, so a structure saved into a project and the same
    structure downloaded are byte-identical BY CONSTRUCTION rather than by two
    code paths agreeing.

    That division exists because the browser cannot produce the pair itself. The
    sidecar's envelope -- ``schema_version``, and the ``geometry_hash`` pinning
    it to its geometry -- is the codec's.

    Body: the ENVELOPE (web-api.md § 1) plus an optional stem --
    ``{"structure": {...}, "name": "<stem>"}``; a frame set's frames ride
    inside the envelope (``model/structure.md`` § 2.2e).

    WHO NAMES WHAT.  ``name`` is a STEM and nothing else (``wire_frame40-120``,
    no extension), because only the caller knows what an export IS: which
    structure, which frames, chosen at which moment.  The SUFFIX is the server's,
    because it follows from the format, which ``pair()`` already decided --
    plain XYZ, a block per frame -- and a caller that appends its own is
    answering a question that has an answer.  A missing / empty / path-shaped ``name`` falls back to
    ``structure``; only the last path component is ever used, and nothing here
    touches the filesystem.

    Returns ``{ok, files: [{name, text}], frames, notices}`` -- ``frames`` the
    count the files hold -- each entry a file as it would exist on disk, under
    the name it would exist as: always the pair, the coordinates and their
    sidecar (`model/structure.md` § 2.4)."""
    from molbuilder.workingcopy_structure import StructureCodec
    body = request.get_json(silent=True) or {}
    try:
        struct = _struct_from_body(body)
    except (ValueError, TypeError) as exc:
        return err(str(exc), 400)
    # WRITTEN AS THE SAVE WRITES IT (`_shared.for_writing`): in the user order,
    # its box judged -- a cell it refuses leaves as a 400 carrying the gate's
    # sentence, not as a 500.
    from ._shared import for_writing
    struct, notices = for_writing(struct)
    # THE STEM, reduced to its last component.  This never reaches the
    # filesystem -- ``files()`` builds names in memory -- but it does reach the
    # browser as a download name, so a path-shaped one is flattened rather than
    # passed on.
    raw_name = str(body.get("name") or "").replace("\\", "/")
    stem = raw_name.rsplit("/", 1)[-1].strip()
    if not stem or stem in (".", ".."):
        stem = "structure"
    # PLAIN XYZ, whatever the stem says: `name` is a stem, and the name the
    # pair is answered under is the codec's (`StructureCodec.named`;
    # `web/web-api.md` § 1, *The export door answers named files*).
    made = StructureCodec().files(struct, stem)
    return jsonify({"ok": True,
                    "files": [{"name": path.name,
                               "text": blob.decode("utf-8")}
                              for path, blob in made],
                    "frames": struct.n_frames,
                    "notices": notices})


@bp.route("/api/structure/row", methods=["POST"])
def api_structure_row():
    """A NAMED VALUE AS A ROW IS MADE (`model/structure.md` § 2.2d), asked
    by MolView's Info page at *Apply* -- the one place a person makes a row
    in the browser (`web/molview.md` § 9.3).  Body ``{structure, name,
    value, unit?, note?, frame?}``: the structure on screen (§ 1's
    envelope) and the row, the structure's own (``frame`` null) or that
    frame's -- written through the structure's one door,
    ``Structure.set_customized``, so every rule of a named value is asked
    here, at Apply: its form, its unit said in one place (blank where the
    name carries it, a text's ``1`` not kept), a name the structure's or
    the frames', never both.  Answers ``{ok, row}``, the row in its one
    form, or the rule's refusal in its words (400).  Nothing is written to
    disk; the viewer sets the row as answered."""
    body = request.get_json(silent=True) or {}
    frame = body.get("frame")
    try:
        whole = _struct_from_body(body)
        whole.set_customized(body.get("name"), body.get("value"),
                             body.get("unit"), body.get("note"), frame=frame,
                             where="the named value")
    except ValueError as exc:
        return err(str(exc), 400)
    row = next(r for r in whole.customized_rows(frame)
               if r["name"] == body.get("name"))
    return jsonify({"ok": True, "row": row})


def _chosen_frame(whole: Structure, body: Dict[str, Any]) -> Structure:
    """The frame a load answers with -- ``StructureCodec.frame_choice``, the
    one rule (``model/structure.md`` § 2.3): frame 0 unless the body names
    ``frame`` (0-based), or the whole set with ``frames: true``.  Every
    answer also says how many frames the file holds (``n_frames``), so a tab
    can ask which (``tabs.md`` § 2)."""
    from molbuilder.workingcopy_structure import StructureCodec
    frame = body.get("frame")
    frames = body.get("frames", False)
    if not isinstance(frames, bool):
        raise ValueError("'frames' is true for the whole set, or absent")
    return StructureCodec.frame_choice(whole, frame=frame, frames=frames)


def _structure_from_text(text: str, filename: str = ""):
    """A STRUCTURE READ FROM A TEXT -- the load door's pasted text, or one
    sent with a name (`model/structure.md` § 2.3): its format by the codec's
    rule, the name's else the text's own (`StructureCodec.format_of_text`),
    read by the codec's one text read (`StructureCodec.read_document`: every
    frame, the title the file's own, never an engine record's words); atoms
    only, an XYZ text a lone file, said (`structure.lone_file`).  Returns
    ``(whole, said)``; a text that does not read raises ``ValueError`` in
    the reader's words."""
    from molbuilder.periodicity_gate import notices_for_report
    from molbuilder.workingcopy_structure import (LONE_FILE, StructureCodec,
                                                  lone_xyz_said, read_notice)
    fmt = StructureCodec.format_of_text(text, filename)
    try:
        whole = StructureCodec.read_document(text, fmt)
    except Exception as exc:                      # noqa: BLE001 -- the reader's words
        raise ValueError(f"could not parse {fmt}: {exc}") from exc
    said = (notices_for_report([read_notice(
                LONE_FILE, lone_xyz_said(filename or "The pasted text", text))])
            if fmt == "xyz" else [])
    return whole, said


@bp.route("/api/build/load", methods=["POST"])
def api_build_load():
    """Accept one of three JSON bodies:
      * {"path": "<project-relative structure file>"} -- the FILE-ONLY
        load: the SERVER reads the .xyz(/.pdb) + its paired
        .molstruct.json through StructureCodec.load (the ONE authority
        owns the file access AND the pairing).  This is how a project
        file is opened -- no raw text, no browser-side sidecar path.  A
        lone file is atoms and coordinates, said in a
        ``structure.lone_file`` notice quoting its comment line.
      * {"structure": <envelope>} -- a tab PUTTING BACK the structure it
        was showing; answered whole, no frame chosen.
      * {"text": "...", "filename": "<optional>"} -- raw-geometry IMPORT
        (a paste, or the demo's samples, with no file); atoms only, the
        format read off the filename's suffix or sniffed.  An XYZ text is a
        lone file, and says so in the same ``structure.lone_file`` notice.
    A path or a text load answers frame 0, or ``frame`` (0-based), or the
    whole set with ``frames: true``; every answer says ``n_frames``, the
    count the file holds.  Returns the same JSON shape as
    /api/build/molecule so the front end can treat the result identically.

    A path load answers the file AS IT IS -- a pair in an engine's order
    with its order record -- unless ``restore: true``, which an editor's open
    asks, and the transport report, which names its selections in the
    user order: then in the user order, the codec's ``in_user_order`` read, said in a
    ``structure.restored`` notice naming the order in its words
    (``model/atom-index.md`` § 4.2, I8).
    """
    # FILE-ONLY load through the ONE authority (``model/structure.md`` § 2.4): a project
    # ``path`` means the SERVER reads the .xyz + paired .molstruct.json via
    # StructureCodec.load -- Python owns the file access + the .xyz<->.molstruct
    # pairing, so there is NO raw-text hand-crafting and NO browser-side sidecar
    # derivation.  The answer is the structure in its one shape
    # (``ok_structure_response``, ``web-api.md`` § 1).
    from molbuilder.workingcopy_structure import (GEOMETRY_CHANGED,
                                                  ORDER_UNSTATED,
                                                  StructureCodec)
    body = request.get_json(silent=True) or {}
    path = body.get("path")
    if path:
        resolved = _existing(_resolve_within_roots(path))
        read_said: list = []
        # A PAIR WHOSE GEOMETRY CHANGED OPENS HERE, said: this is the door the
        # Molbuilder tab fixes it through (`structure-molstruct.md` § 3) --
        # and so does a run whose order nothing states, for a viewer (I9).
        # AN EDITOR HOLDS ONLY THE USER ORDER (`model/atom-index.md` § 4.2,
        # I8): its open asks for the file restored, said, and a run whose order
        # nothing states is refused it -- as the transport report's drawing
        # does, its selections named in the user order; any other viewer is
        # answered the file as it is, its order record attached.
        restore = body.get("restore") is True
        try:
            whole = StructureCodec().load(
                resolved, frames=True, said_out=read_said,
                opened=((GEOMETRY_CHANGED,) if restore
                        else (GEOMETRY_CHANGED, ORDER_UNSTATED)),
                in_user_order=restore)
        except Exception as exc:  # noqa: BLE001 -- parse/sidecar error -> 400
            return err(f"could not load {path}: {exc}", 400)
        try:
            struct = _chosen_frame(whole, body)
        except (TypeError, ValueError) as exc:
            return err(str(exc), 400)
        # The conditions for THIS structure are produced on the way out by
        # `ok_structure_response`, which validates every structure it sends.
        from molbuilder.periodicity_gate import notices_for_report
        # WHAT THE READ SAID, each notice at its level (`workingcopy_structure
        # ._READ_NOTICES`): a lone file, a changed geometry, a run whose order
        # nothing states, a structure put back in the user order.
        said = notices_for_report(read_said)
        return ok_structure_response(struct, extra={
            "n_frames": whole.n_frames,
            **({"notices": said} if said else {}),
        })

    # A STRUCTURE PUT BACK, with no file and no text behind it.  A tab that
    # showed a structure before the page was left hands the SAME envelope every
    # edit posts -- atoms as numbers, the facts beside them -- and gets the same
    # answer a file load gives, so a restored viewer is indistinguishable from a
    # freshly-loaded one.  Nothing is parsed: the one deserialiser rebuilds it,
    # and refuses a malformed envelope rather than half-building a structure.
    if isinstance(body.get("structure"), dict):
        from ._shared import struct_from_body
        # `exportFile`'s EXACT INVERSE: the envelope comes back whole -- a
        # frame set with every frame -- and asks for no frame.
        try:
            whole = struct = struct_from_body(body)
        except (ValueError, TypeError) as exc:
            return err(f"could not restore structure: {exc}", 400)
        # THE BOX CAME IN THE ENVELOPE, like everything else about these atoms,
        # and `from_dict` applied it.  Nothing more to apply.  A load APPLIES
        # rather than refuses -- a bad box is reported with the answer
        # (`ok_structure_response`) so the user can open the structure and fix
        # it in the Cell page; refusing would make it unopenable, and so
        # unfixable.
        return ok_structure_response(struct, extra={
            "n_frames": whole.n_frames,
        })

    # THE TEXT CARRIES ATOMS, AND ONLY ATOMS (plan § 5q D15).
    text = body.get("text") or ""
    filename = body.get("filename") or ""

    if not text.strip():
        return err("empty input", 400)

    # A TEXT, READ BY THE CODEC'S ONE TEXT READ (:func:`_structure_from_text`):
    # the codec's format rule; an XYZ text a lone file, said as the path
    # branch says it (`model/structure.md` § 2.3).
    try:
        whole, said = _structure_from_text(text, filename)
    except ValueError as exc:
        return err(str(exc), 400)
    try:
        struct = _chosen_frame(whole, body)
    except (TypeError, ValueError) as exc:
        return err(str(exc), 400)

    return ok_structure_response(struct, extra={
        "n_frames":      whole.n_frames,
        **({"notices": said} if said else {}),
    })


@bp.route("/api/build/schema/<engine>", methods=["GET"])
def api_build_schema(engine: str):
    """A parameter form's schema, from the catalogue
    (``_shared.catalogue_to_form_schema``; `web/form-schema.md` § 1).

    ``engine`` is ``siesta`` or ``pyscf`` -- that engine's form -- or
    ``common``: the settings one row serves on every engine of the kind,
    drawn once on a page offering the kind on several (`form-schema.md`
    § 1.3), their electronic state apart: ``?surface=state`` gives it
    alone, and ``common`` without a surface the rest.  ``?surface=own``
    narrows an engine's form to its own settings, the common ones left
    out.  Anything else is a 404 naming what is known, never a default
    response.
    """
    engine = (engine or "").strip().lower()
    # Each form's id prefix -- the ids of one page's parts never collide:
    # an engine's, its table's (`engine_table`), and the common form's.
    from molbuilder.engine_table import engines
    prefixes = {**{name: _engine(name).form_prefix for name in engines()},
                "common": "common"}
    if engine not in prefixes:
        return err(
            f"unknown form {engine!r}; expected one of "
            f"{sorted(prefixes)}",
            404)
    calculation = str(request.args.get("calculation") or "")
    if not calculation:
        return _unstated(calculation=calculation)
    refused = _not_in_tables(calculation=calculation)
    if refused:
        return refused
    surface = request.args.get("surface") or None
    if engine == "common":
        if surface not in (None, "state"):
            return err(
                f"surface {surface!r}: the common form "
                f"is its electronic state (state), or "
                f"the rest of it",
                400)
        engine_arg, surface = None, surface or "common"
    elif surface not in (None, "own"):
        return err(
            f"surface {surface!r}: an engine's form is "
            f"whole, or its own settings (own)",
            400)
    else:
        engine_arg = engine
    return jsonify({
        "ok": True,
        "schema": _catalogue_to_form_schema(engine_arg, prefixes[engine],
                                            calculation=calculation,
                                            surface=surface),
    })


def _unstated(**said):
    """A 400 naming what a request left out.  The engine and the calculation
    kind are stated by every caller -- the page states both -- and never
    supplied here."""
    missing = [k for k, v in said.items() if not v]
    return err(
        f"the request states no "
        f"{' and no '.join(missing)} -- every caller "
        f"states it; nothing is assumed",
        400)


def _not_in_tables(*, calculation: str, engine: Optional[str] = None):
    """A 400 in the tables' own sentence (`execution/architecture.md`
    § 3.3) for a kind the kind table does not hold and, with ``engine``,
    an engine the engine table does not hold or one the kind does not run
    on -- ``None`` when the tables hold them.  The route's boundary: the
    door refuses, the route says it as its own."""
    from molbuilder.kind_table import KindTableError, kind as _kind
    try:
        asked = _kind(calculation)
        if engine is not None:
            _engine(engine)
            asked.on(engine)
    except (KindTableError, EngineTableError) as exc:
        return err(str(exc), 400)
    return None


@bp.route("/api/build/preflight", methods=["POST"])
def api_build_preflight():
    """Cheap validation-only endpoint for the live UI hint panel.

    Body: the structure envelope (``structure`` per `_struct_from_body`)
    plus ``engine`` (``"siesta"``/``"pyscf"``), ``params`` (the config
    dict), ``calculation`` (the kind the validators branch on), and
    ``dest``, the sidebar's folder a Send would write into, when the tab
    names one.

    Returns ``{"ok": True, "issues": [{"severity", "message",
    "where"}, ...]}``; on bad input returns ``{"ok": False, "error":
    ...}`` with HTTP 400.

    Rationale: the build form has many knobs whose interactions
    matter (k-grid vs vacuum padding, hybrid functional vs grid
    level, charged peptide without explicit charge override, ...).
    This endpoint
    runs ``validate(struct, cfg)`` without rendering FDF / PySCF
    text -- much cheaper -- so the UI can call it on debounced form
    input and update a structured issues panel live.
    """
    body = request.get_json(silent=True) or {}
    engine = (body.get("engine") or "").strip().lower()
    params: Dict[str, Any] = body.get("params") or {}
    # The calculation KIND rides the same live check, stated by every tab:
    # validate() composes the kind's own science from it, so the Spectrum
    # tab's panel shows the SAME verdict prep's settings gate gives later --
    # the browser hears it while the person is still at the form.
    calculation = str(body.get("calculation") or "")
    if not calculation:
        return _unstated(calculation=calculation)

    refused = _not_in_tables(calculation=calculation, engine=engine)
    if refused is not None:
        return refused

    # THE STRUCTURE ARRIVES AS DATA, through the one reader every structure
    # door shares: the atoms as numbers and the facts beside them.
    try:
        struct = _struct_from_body(body)
    except (ValueError, TypeError) as exc:
        return err(str(exc), 400)
    # Preflight must see the labels + the model's periodicity truth.
    from ._shared import periodicity_checked_for_emit
    struct = periodicity_checked_for_emit(struct)

    try:
        cfg, sources = stated_config(config_class(engine), calculation,
                                     (_stated_params(config_class(engine),
                                                     params), "person"))
    except Exception as exc:
        # The "bad params" branch returns ``ok: False`` to match the
        # web-api.md envelope contract; the UI's ``!body.ok`` gate then
        # renders the issue + the user sees the parse error in the
        # issues panel.
        return err(
            f"bad parameters: {exc}",
            400,
            issues=[Issue("error", f"bad parameters: {exc}",
                          "config").to_json()])

    # THE FOLDER A SEND WOULD WRITE INTO, the sidebar's, when the tab names
    # it: SIESTA's pseudopotentials checked against it, its own files first,
    # as the hand-over checks them -- the verdict the Send gives, before the
    # click (`handover-procedure.md` § 2.2; the user, 2026-11-09).
    dest_dir = (_resolve_within_roots(str(body["dest"]))
                if body.get("dest") else None)
    return jsonify({
        "ok": True,
        "issues": _issues_to_json(
            validate(struct, cfg, calculation=calculation,
                     stated=frozenset(sources), dest_dir=dest_dir), cfg=cfg,
            calculation=calculation),
    })


# --------------------------------------------------------------------- #
#  Hand-over to Task setup                                              #
# --------------------------------------------------------------------- #

#: The hand-over file's own schema.  **Not** the description's
#: (``task.SCHEMA``), and the difference is the point: this file is
#: deliberately INCOMPLETE -- it carries what the parameter tab knows, and the
#: stages are Task setup's to settle (`engines/stages.md` § 6.5a).  A file
#: claiming the description's schema while failing its reader is worse than one that
#: says what it is; ``check_schema`` refuses a wrong artifact BY NAME, so this
#: cannot be mistaken for a description anywhere.
TASK_HANDOVER_SCHEMA = "molbuilder/task-handover@1"
#: WHAT THE HAND-OVER'S READER DECLARES OF IT (`execution/job-contracts.md`
#: § 6.1b): one version, read by the one door (:func:`_handover_record`).
from molbuilder.persist import Family as _Family  # noqa: E402
HANDOVER_FAMILY = _Family.of(TASK_HANDOVER_SCHEMA)

#: THE WAY ON FOR A HAND-OVER THAT DOES NOT READ, its family's
#: (`execution/job-contracts.md` § 6.1b): the tab that made it sends it
#: again, and the hand-over door replaces the one there whole
#: (`web/handover-procedure.md` § 2).
HANDOVER_WAY = ("hand it over again from the tab that made it, which "
                "replaces it whole")

#: What the hand-over is called on disk.  The extension is LAST on purpose --
#: `task.1st.json`, not `task.json.1st` -- so the editor's suffix map gives it
#: JSON highlighting (`lib/codemirror-load.js`), and so nothing looking for
#: `task.json` finds it.  That second half matters more than it looks:
#: `calcdirs.described` treats a `task.json` as the marker that
#: a folder "declares itself the root of one multi-directory unit of work", so
#: writing a premature one would make the folder claim to be a calculation root
#: before it is one (`checkpointing.md` L1).
from molbuilder.runfiles import TASK_HANDOVER_FILE as TASK_HANDOVER_NAME  # noqa: E402 -- the catalogue's name
from molbuilder.runfiles import (ROLE_TEMPLATE, PAIRED_SUFFIX,  # noqa: E402
                                 SIDECAR_SUFFIX)
from molbuilder.job_request import FILENAME as _JOB_REQUEST_FILENAME  # noqa: E402
from molbuilder.job_request import path_of as _job_request_path_of  # noqa: E402
from molbuilder.task import FILENAME as TASK_FILENAME  # noqa: E402
from molbuilder.task import path_of as _task_path_of  # noqa: E402

#: WHAT A HAND-OVER'S PROPOSAL IS BUILT FROM beside the run and the
#: structure it names -- the keys the hand-over route writes, each with its
#: type: a file without one does not read, its reader naming it.
_PROPOSAL_KEYS = (("calculation", str), ("engine", dict),
                  ("proposed_stages", list), ("proposed_varies", list),
                  ("proposed_groups", dict))


def _proposal(over):
    """WHAT A HAND-OVER PROPOSES (`handover-procedure.md` § 5,
    `task-setup.md` § 9a) -- ``(the description, {task, request})``.  The
    description is the hand-over completed with what Task setup adds -- the
    schema, the one layout, the ladder it proposes and what that varies --
    read by the description's one reader (`task.from_text`); its job request
    puts each stage in the group the hand-over proposes, read by the job
    request's (`job_request.from_text`); each is written in the one JSON
    spelling (`persist.json_text`), byte for byte what Save writes.  The
    two are completed here as their files state them and READ, rather than
    built of their types, so a hand-over edited by hand into what those
    readers refuse is refused as it opens, in their words -- as is one
    lacking a key the proposal is built from (:data:`_PROPOSAL_KEYS`), or
    naming a kind on an engine the kind table does not hold
    (`kind_table.kind(...).on`)."""
    from molbuilder import job_request as _jr
    from molbuilder.kind_table import kind
    from molbuilder.persist import json_text
    from molbuilder.task import LAYOUT, SCHEMA, from_text
    missing = [k for k, typ in _PROPOSAL_KEYS
               if not isinstance(over.get(k), typ)]
    if not missing and not over["engine"].get("name"):
        missing = ["engine.name"]
    if missing:
        # A KEY EVERY PROPOSAL IS BUILT FROM, missing: the hand-over does not
        # read -- its way on said where it is read (:data:`HANDOVER_WAY`,
        # `job-contracts.md` § 6.1b: a needed key missing is refused).
        raise ValueError(f"it carries no {', '.join(missing)}, which every "
                         f"proposal is built from")
    kind(over["calculation"]).on(over["engine"]["name"])
    task = from_text(json_text({
        "schema": SCHEMA, "engine": over["engine"], "shape": LAYOUT,
        "run": over.get("run"), "calculation": over["calculation"],
        "structure": over.get("structure"),
        "varies": over["proposed_varies"],
        "stages": over["proposed_stages"]}),
        said_as=f"the {TASK_FILENAME} it proposes")
    request = _jr.from_text(json_text({
        "schema": _jr.SCHEMA,
        "stages": {name: {"group": group}
                   for name, group in over["proposed_groups"].items()}}),
        task, said_as=f"the {_JOB_REQUEST_FILENAME} it proposes")
    return task, {"task": json_text(task.to_dict()),
                  "request": json_text(request.to_dict())}


@bp.route("/api/task-setup/handover", methods=["POST"])
def api_task_setup_handover():
    """RENDER AND WRITE the parameter tab's work into the folder it names
    (`dest`), every file or none (`describe.publish`, the transaction
    `molbuilder describe` and the transport describe door write through), and
    answer what it wrote (`written`) -- `web/handover-procedure.md` § 2.
    Molbuilder writes a structure file only through the codec
    (`model/structure.md` § 2.4), so the pair is never handed to the browser
    to write as bytes.  Only Python can turn a config into
    `<label>.template.toml`, because `template_with_values` narrows the
    catalogue and fills in the answers.

    Four files, and none of them is a runnable anything:

      * ``<label>.template.toml`` -- every parameter with the value in force.
        Without it there is no path from the form to a calculation at all.
      * ``task.1st.json`` -- what the tab knows about the calculation ITSELF:
        the engine, the structure it is of, and what it is called.
      * ``<label>.source.xyz`` + ``<label>.source.molstruct.json`` -- THE
        STRUCTURE, from
        ``StructureCodec``, the same generator ``/api/structure/export`` uses.
        ``molview.md`` § 11.7: the server writes every file, so the pair a
        person downloads and the pair that lands here cannot differ.

    **This is a hand-over, not a description.**  `tabs.md` forbids an in-memory
    "send to tab" hand-off, and this obeys it -- the transfer goes through disk,
    so the receiving tab reads files like every other reader and nothing depends
    on state you cannot see in the folder.  Task setup finishes the job: it
    takes the stages, and on a successful save writes the real ``task.json``
    -- the one layout stated in it (`web/task-setup.md` § 4) -- and removes
    this file.
    """
    body = request.get_json(silent=True) or {}
    engine = str(body.get("engine") or "").lower()
    # The hand-over carries the calculation KIND (handover-procedure § 6:
    # "the hand-over is a Send button on the same endpoint").  The template narrows by it, and
    # the receiving tab writes it into task.json.
    calculation = str(body.get("calculation") or "")
    if not engine or not calculation:
        return _unstated(engine=engine, calculation=calculation)
    refused = _not_in_tables(calculation=calculation, engine=engine)
    if refused:
        return refused
    from molbuilder.kind_table import kind as _kind
    _sender = _kind(calculation).handover
    if _sender is None:
        # NO HAND-OVER FOR A KIND THAT DESCRIBES ON ITS OWN TAB (the kind
        # table's ``handover``, absent; user ruling 2026-08-29 for the
        # composite): nothing is awaiting -- its stages and identity are
        # fixed by design -- so this door refuses by name.
        return err(
            f"{_kind(calculation).with_article} "
            f"describes on its own tab -- nothing is "
            f"awaiting",
            400)
    from molbuilder.web.tabs import TABS
    _sender = next(t["label"] for t in TABS if t["key"] == _sender)

    try:
        struct = _struct_from_body(body)
    except (ValueError, TypeError) as exc:
        return err(str(exc), 400)

    params: Dict[str, Any] = body.get("params") or {}
    # WHAT THE PERSON'S FORM STATED, over the one default, and
    # who set each value (`template.md` § 6.3a, § 6.6 obligation 2): the
    # one door, which reads a blank -- spaces too -- as not chosen.
    try:
        cfg, sources = stated_config(
            config_class(engine), calculation,
            (_stated_params(config_class(engine), params), "person"))
    except (ValueError, TypeError) as exc:
        return err(str(exc), 400)

    # THE ENGINE'S DATA FILES, SETTLED BEFORE ITS CALCULATION IS WRITTEN
    # (`handover-procedure.md` § 2.2, plan § 5w K20): the findings its seam
    # adds (`EngineSeam.describe_findings` -- SIESTA's pseudopotentials),
    # asked of the folder the files go into -- files already beside it
    # count -- and a refusal while one is an error, its findings for the tab
    # to put beside the field.  The sender names the folder (`dest`).
    # THE FOLDER'S RULES ARE THE SERVER'S, as the transport describe door's
    # are (`engines/transport-tab.md` § 4): a calculation lives under a topic
    # -- project / topic / its folder, three levels inside the tree
    # (`job-contracts.md` § 2.5; `describe.refuse_place`) -- and one
    # calculation per folder (`describe.refuse_described`), the two rules every
    # door that describes asks, `molbuilder describe` among them.  THE FOLDER
    # IS WHERE IT WRITES, so one is named or nothing is done.
    if not body.get("dest"):
        return err("dest: a hand-over is written into a calculation's "
                   "folder -- name it", 400)
    from molbuilder.describe import (DescribeError, refuse_place,
                                     refuse_described)
    dest_dir = _resolve_within_roots(str(body["dest"]))
    try:
        refuse_place(dest_dir)
        refuse_described(dest_dir)
    except DescribeError as exc:
        return err(str(exc), 400)
    from molbuilder.issues import calling
    from molbuilder.jobset.engines import engine_seam
    describe_findings = engine_seam(engine).describe_findings
    if describe_findings is not None:
        with calling("describe_findings", engine=engine,
                     where="the hand-over"):
            found, refusal = describe_findings(struct, cfg,
                                               calculation=calculation,
                                               dest_dir=dest_dir)
        if refusal:
            return err(
                refusal,
                400,
                findings=_issues_to_json(found, cfg=cfg,
                                         calculation=calculation))

    from molbuilder.jobset.ladder import fresh_stages
    from molbuilder.task import label_of
    from molbuilder.template import template_with_values

    # WHAT THIS CALCULATION IS CALLED — the identity the person typed, and the
    # destination folder only when they did not.
    #
    # `run-identity.md` § 4: *"The label is the SystemLabel / JOB literal.
    # There is no second name."*
    #
    # Which field carries the identity is the ENGINE's to say, and its record
    # says so (the engine table's ``identity_field``).  WHAT THE PERSON TYPED
    # into it names the calculation; the folder's name when the field was
    # left blank (the page sends a blank field as nothing; the field states
    # no default, `_shared.item_record`).
    _field = _engine(engine).identity_field
    _sent = params.get(_field)
    typed = (str(_sent).strip() if isinstance(_sent, str) and _sent.strip()
             else str(body.get("name") or ""))
    if not typed:
        # REFUSED BY NAME, never defaulted (a hand-over was called
        # "calculation" until 2026-10-19).
        return err(
            "name: the calculation has no name -- the "
            "parameter tab's identity field states it",
            400)
    # THE LADDER IT PROPOSES first -- the fresh ladder's one owner
    # (`ladder.fresh_stages`) -- and the label by the one rule the
    # description reads it by (`task.label_of`: its cap counts the ladder's
    # stage token and what a rung of the kind adds).
    proposed = fresh_stages(calculation, engine)
    try:
        label = label_of(typed, calculation=calculation,
                         stage_names=tuple(st.name for st in proposed))
    except ValueError as exc:
        return err(f"name: {exc}", 400)
    formula = str(getattr(struct, "formula", "") or "")

    # AND THE TEMPLATE CARRIES THE SAME ONE.  Choosing the label above is only
    # half of "there is no second name": the template's identity field is what
    # the ENGINE writes its files under, so if it kept the placeholder while
    # `task.json` took the folder's name, the split would simply reappear from
    # the other side.  Normalisation happens once and the result is stored
    # (§ 3 rule 1) — this is the storing.
    cfg = relabelled(engine, cfg, label)

    # AND THE CALCULATION'S OWN NAME is the person's too.
    sources[_field] = "person"
    try:
        template_text = template_with_values(cfg, engine=engine,
                                             calculation=calculation,
                                             sources=sources)
    except Exception as exc:                      # a bad value, named
        return err(str(exc), 400)

    # THE STRUCTURE ITSELF, from the one generator.  `molview.md` § 11.7: the
    # server writes every file, because a browser-authored pair drifts from the
    # server's.  So this asks
    # `StructureCodec` for the pair exactly as `/api/structure/export` does, and
    # the two are byte-identical by construction rather than by agreement.
    #
    # The STEM is ours (the calculation's label); the SUFFIXES are the codec's,
    # because the format follows from the frame count and the pairing rule has
    # one home (`model/structure.md` § 2.4).  A caller appending `.xyz` here
    # would be answering a question that already has an answer.
    from molbuilder.workingcopy_structure import StructureCodec
    from ._shared import for_writing
    # A CALCULATION'S STRUCTURE IS WRITTEN AS A SAVE WRITES IT
    # (`_shared.for_writing`): in the user order, its box judged as every
    # prep will place it -- its stated origin kept (structure-periodicity.md
    # § 6.0, *Every stated origin is kept*) -- and written as given, its
    # origin's record with it.
    struct, struct_notices = for_writing(struct, engine=engine)
    try:
        # ``<label>.source.xyz`` -- the dotted segment is the reservation
        # (`job-contracts.md` § 6.3): every identity is validated
        # dot-free, so no engine output, which stems its files on an
        # identity, can ever take this name -- `<label>.xyz` is SIESTA's own
        # (WriteCoorXmol).  The one call both
        # writers make -- `molbuilder describe` too (`StructureCodec.source_files`).
        made = StructureCodec().source_files(struct, label)
    except ValueError as exc:
        return err(str(exc), 400)
    # `source` names the COORDINATE document only -- the pair's first half,
    # as the codec answers it (`StructureCodec.source_files`), and as
    # `molbuilder describe` records it.  The sidecar beside it is found by
    # the pairing rule, which has one home (`model/structure.md` § 2.4) and
    # is the codec's -- naming it here would be a second copy of a rule this
    # file does not own.
    geometry_name = made[0][0].name

    from molbuilder.jobset.group import fresh_groups
    from molbuilder.jobset.ladder import fresh_varies
    from molbuilder.task import derive_run
    # WHAT THE HAND-OVER WAITS ON -- the key Task setup still asks: the
    # stages.  The layout is never asked: there is one, and Save writes it
    # (`web/task-setup.md` § 4).
    awaiting = "stages"
    groups = fresh_groups(proposed, engine=engine, calculation=calculation,
                          template_text=template_text)
    handover = {
        "schema":    TASK_HANDOVER_SCHEMA,
        # JSON has no comments, so the file carries a line that says what it
        # is.  It IS read by a person -- Task setup shows it in the editor --
        # and a file whose whole job is to be handed between two surfaces
        # should not need a document open beside it to be understood.
        # The SENDER is the calculation kind's tab (E-B9): both tabs post
        # through the same shared door (lib/task-handover.js).
        "_what":     f"A hand-over from the {_sender} tab, not a "
                     f"description. It carries the parameters (in the "
                     f"{ROLE_TEMPLATE} "
                     "beside it) plus what this calculation is OF. It is missing "
                     f"`{awaiting}` on purpose -- Task setup asks for it, and "
                     f"on a successful save writes the real {TASK_FILENAME} "
                     "and deletes this file. Nothing runs from it. The structure it is OF is the "
                     "file `structure.source` names in this same folder, written "
                     f"by the server's one codec: the {PAIRED_SUFFIX}, "
                     "which carries the coordinates and the cell, and the "
                     f"{SIDECAR_SUFFIX} beside it carries the region labels and frozen "
                     "atoms.",
        "engine":    {"name": engine},
        # THE ID THROUGH THE CODEC (`task.derive_run`, the one place an id is
        # made), with the proposed ladder's names, as the save derives it.
        "run":       dataclasses.asdict(derive_run(
                         typed, formula,
                         created=datetime.now().astimezone().isoformat(timespec="seconds"),
                         stage_names=tuple(st.name for st in proposed))),
        # WHAT THIS IS OF -- by NAME, pointing at files in this same folder.
        # These names come from the structure that was sent, so they cannot
        # disagree with it (`molview.md` § 9.3a).
        "structure": {"source":  geometry_name,
                      "formula": formula,
                      "atoms":   len(getattr(struct, "elements", []) or []),
                      # THE PAIR'S FINGERPRINT, which the description keeps
                      # and every prep compares (`engines/stages.md` § 6.3).
                      "fingerprint": StructureCodec.fingerprint(made)},
        # Stated rather than omitted so a reader of the file knows what it
        # is waiting on (above).
        "awaiting":  [awaiting],
    }
    # THE KIND RIDES THE HAND-OVER, every kind -- the receiving tab writes
    # it into task.json.
    handover["calculation"] = calculation
    # THE PROPOSED LADDER RIDES IT TOO: the fresh ladder's one owner
    # (`ladder.fresh_stages` -- a vibration's own, read from the box; the
    # ordinary one-stage start otherwise) -- and each stage's group, the job
    # request's, beside it, by the one numbering rule
    # (`jobset.group.fresh_groups`), as `molbuilder describe` makes them.
    # Task setup shows both as what will be written; it re-derives nothing.
    handover["proposed_stages"] = [
        {"name": st.name, "overrides": dict(st.overrides)} for st in proposed]
    handover["proposed_groups"] = {st.name: g
                                   for st, g in zip(proposed, groups)}
    # ...AND WHAT THOSE STAGES VARY, by the one rule `molbuilder describe` writes
    # with (`jobset.ladder.fresh_varies`: their overrides and the keys of the
    # calculation's tiers, `stages.md` § 1.3): its proposal's `varies`
    # (:func:`_proposal`), the page seeding no columns of its own, so the same
    # hand-over makes one description by either door.
    handover["proposed_varies"] = list(fresh_varies(proposed, calculation,
                                                    engine))

    # A hand-over already in the folder is replaced by this one -- said, so
    # the page can say it -- WHOLE: its template and the structure pair it
    # names go with it (`describe.publish`'s ``replaces``), so the folder
    # holds one hand-over's files, never a second template Task setup then
    # refuses to save beside (F12's review, I-D2).
    handover_here = (dest_dir / TASK_HANDOVER_NAME).is_file()
    replaced = _the_handover_files(dest_dir) if handover_here else ()

    # EVERY FILE OR NONE, through the one transaction (`describe.publish`):
    # the pair as the codec rendered it, the template under its door's name
    # (`template_file.template_path`), and the hand-over by the one JSON
    # writer (`persist.write_json`).
    from molbuilder.describe import publish
    from molbuilder.persist import write_bytes, write_json
    from molbuilder.template_file import template_path

    def _fill(staging) -> None:
        for path, blob in made:
            write_bytes(staging / path.name, blob)
        write_bytes(template_path(staging, label),
                    template_text.encode("utf-8"))
        write_json(staging / TASK_HANDOVER_NAME, handover)
    try:
        written = publish(dest_dir, _fill, replaces=replaced)
    except OSError as exc:
        return err(
            f"could not write into {dest_dir.name}: "
            f"{exc}",
            500)
    return jsonify({
        "ok":            True,
        "label":         label,
        "written":       [p.name for p in written],
        "handover_here": handover_here,
        "notices":       struct_notices,
        # THE DESCRIPTION'S FILE NAME, said here so the page spells none:
        # the road after the send names it (`task-handover.js`).
        "task_name":     TASK_FILENAME,
    })


def _handover_record(folder: pathlib.Path) -> Optional[dict]:
    """THE HAND-OVER IN ``folder``, read through its one reader -- by key,
    by its family (one version), its notes naming it
    (`persist.read_record`, `job-contracts.md` § 6.1b) -- ``None`` with
    none; one that does not read refused in that reader's words."""
    from molbuilder.persist import read_record
    f = folder / TASK_HANDOVER_NAME
    if not f.is_file():
        return None
    return read_record(f, HANDOVER_FAMILY)


def _the_handover_files(folder: pathlib.Path) -> Tuple[pathlib.Path, ...]:
    """The files the hand-over in ``folder`` wrote beside its record, named
    from the record: the structure pair it names (``structure.source``, its
    sidecar by the pairing rule, `molstruct.paired_sidecar`) and the
    template of that pair's label (`runfiles.stem_before`,
    `template_file.template_path`) -- never another file there.  A record
    that does not read names none (:func:`_handover_record`)."""
    from molbuilder.runfiles import ROLE_SOURCE, stem_before
    from molbuilder.sidecars.molstruct import paired_sidecar
    from molbuilder.template_file import template_path
    try:
        source = _handover_record(folder)["structure"]["source"]
    except (OSError, ValueError, KeyError, TypeError):
        return ()
    label = stem_before(source, ROLE_SOURCE) if isinstance(source, str) else None
    if not label or pathlib.Path(source).name != source:
        return ()
    geometry = folder / source
    sidecar = paired_sidecar(geometry)
    return (geometry, *((sidecar,) if sidecar is not None else ()),
            template_path(folder, label))


@bp.route("/api/task-setup/prep", methods=["POST"])
@_acting("prep")
def api_task_setup_prep():
    """Run `prep` for the groups picked -- the SAME function the terminal
    runs.

    **Why a browser may trigger this at all**, when
    `project-layout.md` § 2.2 says the deck cannot be finished in the
    browser: that section's argument is about WHOSE FACTS the deck is
    rendered from, not about which surface presses the button.  `prep`
    needs three inputs: two portable (the template, the description) and
    one the target machine's (`molbuilder.json`).  A named target's record
    supplies the machine half -- that is what `environments/<name>.json`
    IS -- so preparing FOR Sol FROM here is the case
    `preparing-for-another-machine.md` exists for, and preparing for THIS
    machine is the ordinary one.

    What this door does NOT do is submit.  `prep` writes files into the
    calculation and can be run again; `launch` spends a queue slot and
    refuses batch submission by design (one job per invocation, by hand).
    That line is the user's (2026-08-24) and it is where it is because
    the two verbs differ in what they cost to get wrong.

    ``groups`` are the description's group numbers picked, each group one
    job (`job-system.md`, *The task*) -- ``stages``, one stage, for a
    benchmark; the answer is each stage's, ``answers``, in order, and
    ``plan_id`` the plan they make together.

    ``plan: true`` is the entry's PREVIEW (`job-system.md` § 5.0): the plan,
    stopped before the save -- what it would write, the launch the header
    and the run script would carry, what the stage builds on -- or the
    refusal prep would give, with nothing saved, written or recorded.
    Nothing is prepared unseen -- the rule the launch door keeps
    (`submission.md` S4) -- and a Prep names the preview's plan
    (``plan_id``) and is refused when the plan it makes now differs.

    **Everything else is the entry's** (W55 B3, D15): the description, the
    groups, the machine, every refusal in its words.
    """
    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict):
        return err("the body is a JSON object", 400)
    # WORDS, as the page sends them: a field of another type is refused in
    # words, never a 500.
    for key in ("dest", "kind", "target", "plan_id"):
        if body.get(key) is not None and not isinstance(body.get(key), str):
            return err(f"`{key}` is a string", 400)
    dest_raw = body.get("dest")
    kind = str(body.get("kind") or "").strip()
    target = (body.get("target") or "").strip() or None
    if kind not in WORK_KINDS:
        return err(f"kind must be {' or '.join(map(repr, WORK_KINDS))}", 400)
    groups, stages = body.get("groups"), body.get("stages")
    if kind == TASK and (
            not isinstance(groups, list) or not groups
            or not all(isinstance(g, int) and not isinstance(g, bool)
                       for g in groups)):
        return err(
            "`groups` is a list of the group numbers "
            "picked",
            400)
    if kind == BENCH and (
            not isinstance(stages, list) or len(stages) != 1
            or not isinstance(stages[0], str) or not stages[0].strip()):
        return err(
            "`stages` is the one stage a benchmark "
            "measures",
            400)
    preview = bool(body.get("plan"))
    plan_id = (str(body.get("plan_id") or "").strip() or None)
    # NOTHING IS PREPARED UNSEEN (`job-system.md` § 5.0): a Prep names the
    # plan its preview showed, and the entry refuses one that differs.
    if not preview and not plan_id:
        return err(
            "a Prep names the plan its preview showed "
            "(plan_id) -- preview first"
            ".",
            400)
    if not dest_raw:
        return err("no calculation folder given", 400)
    dest = _existing(_resolve_within_roots(dest_raw), "dir")

    target = machine_name(target)

    # ---- THE ONE ENTRY (`job-system.md` § 5.0), whole ------------------- #
    # The command line's own prep: the preflight, the save, the steps, the
    # attempt, the transport carry, the launch agreement and their ledger
    # lines -- or, previewed, the same plan stopped before the save -- and
    # its answer returned whole, for the tab to show (`task-setup.md`
    # § 11.1).  The save is the entry's own and asks nothing
    # (`checkpointing.md` § 9).  IN A PROCESS OF ITS OWN
    # (`jobset.entry_process`): the code on disk, whatever this server loaded
    # when it started, and the same code for the preview and the Prep.
    from molbuilder.jobset.entry_process import (EntryProcessFailed,
                                                 EntryRefusedApart,
                                                 run_entry_apart)
    try:
        wire = run_entry_apart({"verb": "prep", "dest": str(dest), "kind": kind,
                   "groups": list(groups or ()),
                   "stage": (stages[0].strip() if kind == BENCH else None),
                   "target": target, "preview": preview,
                   "plan_id": plan_id})
    except EntryProcessFailed as exc:
        return err(str(exc), 500)
    except EntryRefusedApart as no:
        # Refused, not repaired -- the reader's own words, as the terminal
        # gives them -- WITH what the entry had found by then: the preflight's
        # notes and what the inputs said (a bench's cells left out, which a
        # refusal may point at); a refused prep wrote nothing.  A WRITE THAT
        # FAILED -- the disk, the folder -- is a fault, a 500, how far it got
        # in the ledger.  A FILE THE PREP CANNOT READ is raised past here, to
        # the edge's one answer (`web/app.py`, `job-contracts.md` § 6.1).
        return err(str(no), no.status, **no.extra)
    # THE MACHINE IT IS FOR, in the tab's word: the entry's answer -- the
    # one named, else the one the calculation's copy of its record names.
    from molbuilder.scheduler.record import machine_label
    said = wire["answers"]
    for d in said:
        if "machine" in d:
            d["machine"] = machine_label(d["machine"])
    # THE PLAN, the prep's own -- named on the answers it wrote; a pick
    # with nothing to write names none.
    return jsonify({"ok": True, "above": wire["above"], "answers": said,
                    "plan_id": next((d["plan_id"] for d in said
                                     if d.get("plan_id")), None)})


@bp.route("/api/task-setup/save", methods=["POST"])
@_acting("describe")
def api_task_setup_save():
    """Write the description and its job request a person has been reading,
    and resolve a hand-over (`execution/job-request.md` § 7).

    **The BUFFERS are the source.**  The editor is where a description and
    its job request are checked and corrected before they are written
    (`web/task-setup.md` § 9a), so this takes each text as edited -- never a
    re-serialisation of a parsed model, which would silently discard
    whatever was typed in the editor.

    **Refused rather than repaired.**  Each text goes through its shipped
    reader (`task.from_text`, `job_request.from_text` against the
    description), so a record that does not parse, names a field the schema
    does not know, or carries no stage is refused with the reason -- the
    same answer the CLI gives, from the same code.  A browser that "fixed" a
    description would be the second, drifting writer this design exists to
    avoid.

    **The hand-over resolves in one direction.**  On success `task.json` exists
    and `task.1st.json` is removed, so the next visit finds one description and
    no ambiguity about which file is current (`engines/stages.md` § 6.5a).
    Removed only AFTER the write succeeds: the reverse order loses the
    parameters if the write fails.
    """
    body = request.get_json(silent=True) or {}
    dest_raw = str(body.get("dest") or "")
    text     = body.get("text")
    request_text = body.get("request_text")
    if not dest_raw:
        return err("no destination folder given", 400)
    if not isinstance(text, str) or not text.strip():
        return err("nothing to save", 400)
    if not isinstance(request_text, str) or not request_text.strip():
        return err(
            "no job request to save beside the description -- "
            "the two are written together",
            400)

    dest = _existing(_resolve_within_roots(dest_raw), "dir")
    # A FILE CHANGED ON DISK SINCE THE PAGE READ IT IS NEVER WRITTEN OVER
    # (`web/task-setup.md` § 8): the page sends what each record was when
    # the folder answer served it, compared before anything else.
    read_as = body.get("read_as")
    if not (isinstance(read_as, dict) and {"task", "request"} <= set(read_as)):
        return err(
            "the save names no read_as -- what each record was "
            "when the page read it; a write that cannot say "
            "what it writes over is refused",
            400)
    on_disk = _read_as(dest)
    stale = [path_of(dest).name for which, path_of in _RECORDS
             if read_as.get(which) != on_disk[which]]
    if stale:
        return err(
            f"{' and '.join(stale)} changed on disk since this "
            f"page read it -- another tab's Save, a hand edit.  "
            f"Nothing was saved or "
            f"written.  Reload the page to read it as it is now; "
            f"the edits here are not kept, so copy any you want "
            f"from the editor first.",
            409)

    # The description's NAME is `task.py`'s to spell, like its bytes
    # (`task-description.md` § 6.4 -- one reader, so the two surfaces cannot
    # produce different files).
    from molbuilder import job_request as _job_request
    from molbuilder.task import from_text, write_task

    # Validate by READING both before anything lands in the calculation
    # folder: each record's one reader (`task.from_text`,
    # `job_request.from_text` against the description, A16), the same gates
    # `prep` reads through.
    try:
        task = from_text(text)
        job_req = _job_request.from_text(request_text, task)
    except Exception as exc:
        return err(str(exc), 400)

    # SAVE'S CHECKS OF THE RECORDS IN THIS FOLDER, one function the edited
    # answer asks too (`web/task-setup.md` § 2.3) -- refused on here in
    # Save's order: the template the door or its reader refuses, the
    # preflight's errors, then the first of the folder's own checks.
    judged = _save_judgement(dest, task, job_req)
    try:
        refuse_on_error(judged.issues)
    except PreflightRefused as exc:
        return err(str(exc), 400, findings=judged.findings)
    if judged.refusal is not None:
        words, status, carried = judged.refusal
        return err(words, status,
                   **({"findings": carried} if carried is not None else {}))
    prior_calc = judged.prior_calc

    # NOTHING TO SAVE (`task-setup.md` § 8; the user, 2026-10-23): the
    # records sent, each read by its reader, are the calculation's own as
    # its door read them above (`prior_calc`), whatever their spelling --
    # so a text the page holds unedited is one, as the page's own rule says
    # (`edited`) -- no state saved, nothing written, and the page keeps
    # what it shows.
    if (prior_calc is not None and prior_calc.task == task
            and prior_calc.request == job_req):
        return jsonify({
            "ok": True, "unchanged": True, "saved": None, "wrote": [],
            "said": (f"Nothing to save -- {TASK_FILENAME} and "
                     f"{_job_request.FILENAME} already hold what this page "
                     f"sends."),
            "handover_name": TASK_HANDOVER_NAME,
            "handover_here": (dest / TASK_HANDOVER_NAME).is_file(),
            "stages": [st.name for st in task.stages],
            "findings": judged.findings})

    # THE FOLDER'S STATE, SAVED FIRST -- always, by the one function prep
    # calls (`checkpointing.md` § 9; user, 2026-10-03, B10: "make this
    # consistent with B1").  A state that cannot be saved stops the write:
    # it is the one a redo restores.
    from molbuilder.checkpoint import CheckpointError, save_before
    from molbuilder.runtime_config import RuntimeConfigError
    try:
        kept = save_before(dest, "saving the description",
                           engine=task.engine)
    except (CheckpointError, RuntimeConfigError) as exc:
        return err(
            f"No state was saved, so nothing was "
            f"written: {exc}",
            409)

    try:
        write_task(dest, task)                   # atomic (persist.write_json)
        _job_request.write(dest, job_req)        # each file whole
    except OSError as exc:
        return err(f"could not write: {exc}", 500)

    # The hand-over's REMOVAL is the browser's, through
    # `projects.deleteEntry` -- moving bytes is the content-blind layer's job
    # (`projects.md` § 1), and unlinking here would bypass its guard and the
    # sidebar re-list.  Reported so the caller knows whether to.
    return jsonify({
        "ok":            True,
        "saved":         kept.said(),
        "wrote":         [TASK_FILENAME, _job_request.FILENAME],
        "handover_name": TASK_HANDOVER_NAME,
        "handover_here": (dest / TASK_HANDOVER_NAME).is_file(),
        "stages":        [st.name for st in task.stages],
        # Gate ③'s non-refusing findings (sequence warnings and the
        # fingerprint note): the save proceeded, and the reader deserves
        # what the CLI would have echoed.
        "findings":      judged.findings,
        # WHAT IT MEANS FOR WHAT HAS RUN (§ 8), said once more after the
        # write -- the page's *Before Prep* holds it while it stands.
        "ran":           list(judged.ran),
    })


class _SaveJudgement(NamedTuple):
    """What Save's checks answer of the records in a folder
    (:func:`_save_judgement`)."""
    #: The preflight's findings, every severity -- none when the template's
    #: door or its reader refuses it.
    issues: list
    #: The same, on the wire (`_issues_to_json`, the config class with them).
    findings: list
    #: Save's first refusal other than the preflight's -- ``(words, status,
    #: findings it carries or None)`` -- or ``None``.
    refusal: Optional[Tuple[str, int, Optional[list]]]
    #: The calculation the folder holds, as its door read it, or ``None``.
    prior_calc: Any
    #: The template beside the description, as read -- ``None`` when there is
    #: none, or its door or its reader refuses it.
    template_text: Optional[str] = None
    #: What the records mean for what has run, a sentence each
    #: (`ready.changed_after_run`) -- said, never a refusal.
    ran: Tuple[str, ...] = ()


def _save_judgement(dest, task, job_req) -> _SaveJudgement:
    """SAVE'S CHECKS OF ``task`` AND ``job_req`` IN THE FOLDER ``dest``
    (`web/task-setup.md` § 2.3, § 8): the save route refuses on what this
    answers, in its order, and the edited answer says all of it before the
    click -- one set of checks, so Save refuses nothing the page has not
    said.  The preflight's findings are always answered; of the folder's
    own checks, the first that refuses; and what the records mean for
    what has run (``ran``), said and never refused.  Nothing here
    writes."""
    # GATE ③ FIRES HERE TOO (G-1b): a description naming an unknown field,
    # a value outside its bounds, or a bench point that fits no item is
    # refused here rather than at prep, on the cluster.  Same function the
    # CLI runs (`validation.task.preflight`), so the two surfaces cannot
    # disagree; the template beside the description adds the sequence
    # findings when it is already there.
    from molbuilder.template_file import of as template_of
    from molbuilder.validation.task import (preflight as _task_preflight,
                                            config_class_for as _cfg_cls_for)
    # A TEMPLATE ITS DOOR OR ITS READER REFUSES -- two templates, one under
    # another calculation's name, one holding a value that decided the run
    # and does no longer (`job-contracts.md` § 6.1b) -- is a calculation
    # Save does not write over, 409 (`web/task-setup.md` § 8,
    # `web/web-api.md`), in its reader's words: Task setup never writes the
    # template, so the way on is the template's edit.  The folder answer,
    # which only reads, says the same words as a note.
    try:
        _tpl_file = template_of(dest, task.label)
    except ValueError as exc:
        return _SaveJudgement([], [], (str(exc), 409, None), None)
    if _tpl_file is not None:
        no = _read_template_file(_tpl_file)[1]
        if no is not None:
            return _SaveJudgement([], [], (no, 409, None), None)
    template_text = _tpl_file.text if _tpl_file is not None else None
    issues = _task_preflight(task, template_text=template_text,
                             request=job_req)
    # THE CONFIG CLASS RIDES WITH THE FINDINGS.  Without it `_issues_to_json`
    # omits `card` and the page has no card to put a finding on
    # (`web/ui-contract.md` § 5.1).
    findings = _issues_to_json(issues, cfg=_cfg_cls_for(task),
                               calculation=task.calculation)

    def refused(words, status, carried=None, prior_calc=None):
        return _SaveJudgement(issues, findings, (words, status, carried),
                              prior_calc, template_text)

    # ONE CALCULATION PER FOLDER (`job-contracts.md` § 2.1 Rule 1).  A folder
    # already describing a DIFFERENT calculation is not a folder this save
    # may land in: the ids say they are different calculations, and
    # overwriting one with the other orphans every warm file and output
    # already keyed to it.
    #
    # Compared by RUN ID, not by path: the id is `<label>_<formula>` and is
    # the one thing that says which calculation a folder is
    # (`run-identity.md` § 2.0a).  Re-saving the SAME calculation is the
    # ordinary case and must stay free.
    from molbuilder.calculation import NotACalculation, open as open_calc
    from molbuilder.persist import reading
    from molbuilder.task import of as task_of
    prior_calc = None
    # THE RECORDS THIS SAVE REPLACES, READ AS A DOOR THAT READS
    # (`persist.reading`): compared, never acted on -- an older
    # description's or plan's refusal is never the Save that writes it again
    # (`job-contracts.md` § 6.1b, *Acting*).
    try:
        with reading():
            prior_calc = open_calc(dest)
        prior = prior_calc.task
    except NotACalculation:
        # NOTHING DESCRIBED, a hand-over (`None`) -- a description without
        # its job request opens, read, above: the door has read it already,
        # so it reads.
        with reading():
            prior = task_of(dest)
    except (OSError, ValueError) as exc:
        # A CALCULATION ITS READERS REFUSE is not written over: their words,
        # as the folder answer gives them (`refused`).
        return refused(str(exc), 409)
    if prior is not None and prior.run.id != task.run.id:
        return refused(
            f"this folder already describes a different "
            f"calculation ({prior.run.id!r}); saving {task.run.id!r} "
            f"here would orphan its results. One calculation per folder — "
            f"pick or make another.",
            409, prior_calc=prior_calc)
    # WHAT THE DESCRIPTION MEANS FOR WHAT HAS RUN (`web/task-setup.md` § 8;
    # the user, 2026-12-08: "just be explicit to user that what could
    # broken"): each stage that has run -- launched, or copied in from a
    # finished calculation -- changed in what it computes, taken out, or
    # its group's members changed, said against what its prep recorded,
    # the comparison `status` makes (`ready.changed_after_run`) -- never a
    # refusal: Save writes it, and says it before the click and after.
    from molbuilder.runrecord import LaunchRecordError
    ran: list = []
    if prior_calc is not None:
        from molbuilder.jobset.ready import changed_after_run
        try:
            ran = changed_after_run(dataclasses.replace(
                prior_calc, task=task, request=job_req))
        except (LaunchRecordError, ValueError) as exc:
            # A LAUNCH RECORD THAT DOES NOT READ: a calculation its readers
            # refuse is not written over (§ 8), in the reader's words.
            return refused(str(exc), 409, prior_calc=prior_calc)
    return _SaveJudgement(issues, findings, None, prior_calc, template_text,
                          tuple(ran))


@bp.route("/api/task-setup/value", methods=["POST"])
def api_task_setup_value():
    """THE SETTING DOOR, FOR A PAGE (`engines/template.md` § 5.4;
    `web/web-api.md`): what was typed into a cell or a card row, read as its
    item's declared type (`template.read_text`) and judged in its home
    (`template.accepts`) -- ``{ok, value, refusal}``, the value in the
    item's spelling or the one refusal, said as a sentence.  The page keeps
    no reader and no check of its own.

    Body ``{engine, calculation, item, text, home, stage?}``: ``home`` one
    of `template.HOMES`; ``text`` what was typed -- ``""`` a blank, answered
    ``blank: true`` (nothing typed: the caller removes the row's value),
    ``null`` the row's *unset*, judged as one.  A run card's ``time`` and
    ``domain`` are read by the job request's reader, as the allocation's
    are (`job_request.read_lane_ask`)."""
    from molbuilder import template as _T
    from molbuilder.job_request import LANE_ASKS, read_lane_ask
    body = request.get_json(silent=True) or {}
    engine = str(body.get("engine") or "").lower()
    kind = str(body.get("calculation") or "")
    name = str(body.get("item") or "")
    home = str(body.get("home") or "")
    if not (engine and kind and name and home):
        return _unstated(engine=engine, calculation=kind, item=name,
                         home=home)
    refused = _not_in_tables(calculation=kind, engine=engine)
    if refused:
        return refused
    if home not in _T.HOMES:
        return err(f"home {home!r} is not one of {', '.join(_T.HOMES)}", 400)
    stage = body.get("stage") or None
    text = body.get("text")
    if isinstance(text, str) and not text.strip():
        return jsonify({"ok": True, "value": None, "blank": True,
                        "refusal": None})
    if name in LANE_ASKS and home == "run_card":
        # THE RUN'S OWN TWO ASKS, read by the job request's reader as the
        # allocation's are (`job-request.md` § 3.2a).
        try:
            return jsonify({"ok": True, "value": read_lane_ask(name, text),
                            "refusal": None})
        except ValueError as exc:
            return jsonify({"ok": True, "value": None,
                            "refusal": f"{exc}."})
    try:
        item = _T.one(_T.catalogue(), name, engine=engine)
    except (KeyError, ValueError):
        item = None
    if item is None:
        return err(f"{name!r} is not a setting of {engine}", 400)
    value, why = _T.read_text(item, text)
    why = why or _T.accepts(item, value, home, engine=engine, kind=kind,
                            stage=stage)
    if why:
        return jsonify({"ok": True, "value": None,
                        "refusal": f"{name} = {_T.shown(text)}{why}."})
    return jsonify({"ok": True, "value": value, "refusal": None})


@bp.route("/api/task-setup/sweepable", methods=["GET"])
def api_task_setup_sweepable():
    """The parameters a benchmark may sweep, for the Task-setup picker.

    **Not the form schema, and the difference is the rule.**
    ``catalogue_to_form_schema`` filters the ``staging`` group out — a
    parameter form does not ask how many ranks the scheduler granted — but
    those are exactly the knobs a benchmark measures.  So this reads the
    catalogue directly and applies § 6.8's rule instead:

      > A key must name a field the engine already declares sweepable — the
        ``execution`` category, which `template.md` § 6.2 defines as *"knobs
        that change speed and not the answer"*.

    Sweeping anything outside it means each point silently measures a
    DIFFERENT calculation, and the comparison is meaningless.

    Each item says whether it is the launch shape (``allocation``, which a
    prep flag may state too), and its homes (`template.home_of`) -- the
    Measure card offers what a benchmark row may hold.
    """
    engine = str(request.args.get("engine") or "").lower()
    kind = str(request.args.get("calculation") or "")
    if not engine or not kind:
        return _unstated(engine=engine, calculation=kind)
    refused = _not_in_tables(calculation=kind, engine=engine)
    if refused is not None:
        return refused

    from molbuilder import template as _T
    parsed = _T.catalogue()
    # THE KIND NARROWS IT, as it narrows the columns: a kind's run card
    # offers only what that kind carries (`template.md` § 6.3's sibling
    # rule).
    out = []
    for it in _T.select(parsed, engine=engine, calculation=kind):
        if not _T.is_run_setting(it):
            continue
        # THE SETTING'S ONE RECORD (`item_record`), and of a run setting
        # whether the machine answers it and where a value of it may live
        # (`template.home_of`): the Measure card offers what a benchmark row
        # may hold (`task-setup.md` § 6.2b).
        out.append({**_item_record(it, engine=engine, calculation=kind),
                    "machine_answers": it.allocation,
                    "homes": sorted(_T.home_of(it, kind))})
    # THE RUN'S OWN TWO ASKS, with their words (`job_request.LANE_ASK_ROWS`): the
    # page offers them from here and keeps no table (`task-setup.md` § 6.2b).
    from molbuilder.job_request import LANE_ASK_ROWS
    return jsonify({"ok": True, "engine": engine, "items": out,
                    "lane_asks": [dict(r) for r in LANE_ASK_ROWS]})


def _column_items(engine: str, kind: str):
    """The catalogue items that may be a COLUMN of the stage table for this
    (engine, kind) -- **the one membership rule**, read by the columns route
    (`web/task-setup.md` § 5); the tier door asks the same setting door of
    every tier it offers (`jobset.ladder.tiers_of`), so a preset can never
    offer to fill a column the table would refuse to add.

    `engines/stages.md` § 6.2: *"Any setting the description is allowed to
    hold may become a column. The ones it is not allowed to hold may not."*
    """
    from molbuilder import template as _T
    # THE membership rule, asked of the setting door rather than restated
    # here (`template.items_in`, `engines/template.md` § 5.4): a column is
    # a home a stage's override may hold -- never a run setting (the run
    # card's), an item this kind does not carry, one the rung fixes, or one
    # every stage shares.
    yield from _T.items_in("override", engine=engine, kind=kind)


@bp.route("/api/task-setup/columns", methods=["GET"])
def api_task_setup_columns():
    """Which parameters may become a column of the stage table.

    `engines/stages.md` § 6.2: *"Any setting the description is allowed to hold
    may become a column. The ones it is not allowed to hold may not."*  There is
    no separate list — § 1.2 already says a stage may name any field of the
    shared schema but a run setting, which is the rung's run card (§ 6.8d;
    the machine's answers among them, `template.md` § 7), a `shared` value
    and a `role` one.  Those rules give the set with nothing left to decide,
    and it is the same membership `prep` applies when it accepts or refuses an
    override: a column offered here is a column `prep` will take.

    **Why this is not `/api/build/schema`.**  That is the PARAMETER FORM's
    schema, and it filters the whole `staging` group out on purpose — a form
    does not ask a person how many ranks the scheduler granted
    (`form-schema.md` § 1.3).  Filtering a panel and limiting a table are
    different jobs.
    """
    engine = str(request.args.get("engine") or "").lower()
    _calc_kind = str(request.args.get("calculation") or "")
    if not engine or not _calc_kind:
        return _unstated(engine=engine, calculation=_calc_kind)
    refused = _not_in_tables(calculation=_calc_kind, engine=engine)
    if refused:
        return refused

    from molbuilder import template as _T
    out = []
    for it in _column_items(engine, _calc_kind):
        # THE SETTING'S ONE RECORD (`item_record`), and of a column the
        # keyword it writes, by the form's own writer -- the hover's, for a
        # reader of task.json (`task-setup.md` § 5).
        out.append({**_item_record(it, engine=engine, calculation=_calc_kind),
                    "engine_key": _engine_key_for(it)})
    # ...BY THE RUNG'S ROLE, and how this kind names its rungs' roles rides
    # with the columns as data (`template.stage_role_rule`, plan § 5w K4):
    # the table maps each row to its role with it and keeps no rule of its
    # own.  `null` for a kind without roles -- every rung reads every item.
    # AND THE KIND'S CARDS, in the form's order with their titles
    # (`template.cards`): the picker lists each column under the card a
    # parameter form draws it in, its record's `card` (`task-setup.md` § 5).
    return jsonify({"ok": True, "engine": engine, "items": out,
                    "roles": _T.stage_role_rule(engine, _calc_kind),
                    "cards": [{"card": c.key, "title": c.title}
                              for c in _T.cards(_calc_kind)]})


def _read_template_file(found):
    """The template file ``found`` through its reader
    (`template_file.TemplateFile.read`): ``(template, None)``, or
    ``(None, words)`` -- the reader's
    refusal, the file named -- for a template it refuses: one that does not
    parse, or one an acting verb cannot act on (`job-contracts.md` § 6.1b).
    The folder answer opens a calculation whose template is refused as
    refused, and Save refuses it (`web/task-setup.md` § 8)."""
    try:
        return found.read(), None
    except ValueError as exc:
        return None, str(exc)


def _folder_template(folder, label, *, found=None, task=None) -> dict:
    """What the folder's template answers -- the payload, not the response.

    ``found`` is the template as the calculation opened it (A16); with
    none, ``label`` is the hand-over's name and the door is asked
    (`template_file.of`) -- ``None`` for a folder that is neither, which has no
    template to show.  ``task``, a described folder's, adds
    ``shared``: every value shared by every stage of that kind, echoed
    read-only with whose it is (`task-setup.md` § 3, `engines/template.md`
    § 6.6 obligation 3).
    """
    from molbuilder.template import SOURCE_WORDS, select, shared_scope_words
    from molbuilder.template_file import of as template_of
    if found is None:
        if label is None:
            return {"ok": True, "name": None, "values": {}}
        try:
            found = template_of(folder, label)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if found is None:
            return {"ok": True, "name": None, "values": {}}

    tmpl, refusal = _read_template_file(found)
    if refusal is not None:
        # A template its reader refuses is the user's to fix, and saying which
        # file beats an empty table that looks like "nothing was sent".
        return {"ok": False, "name": found.path.name, "error": refusal}

    # Through `select` -- `engines/template.md` § 8.0 owns the rule.
    values = {it.name: it.value for it in select(tmpl) if it.is_set}
    # ...AND WHOSE EACH ONE IS, in the words every surface says it
    # (`template.SOURCE_WORDS`, `engines/template.md` § 6.6 obligation 2):
    # the hover's *"450.0 Ry -- you set this"*.  An item without one --
    # written into the file by hand -- says *not recorded*, never a guess.
    said = {it.name: SOURCE_WORDS[it.source or "unrecorded"]
            for it in select(tmpl) if it.is_set}
    # EVERY VALUE SHARED BY EVERY STAGE, read-only, with whose it is: not a
    # column of the stage table (`shared`, § 5), so the one place on this
    # page a reader sees them -- in the catalogue's category order, by each
    # one's label.  A
    # value nobody gave reads as the template has it: none, *not chosen*.
    shared = []
    if task is not None:
        engine, kind = task.engine, task.calculation
        from molbuilder.template import catalogue
        mine = {it.name: it for it in select(tmpl)}
        for it in select(catalogue(), engine=engine, calculation=kind,
                         shared=kind):
            own = mine.get(it.name)
            # THE SETTING'S ONE RECORD (`item_record`) -- a value said in
            # its words, a blank in the catalogue's (`null_label`) -- and its
            # value, whose it is, what the engine does with a blank one
            # (`not_set`): blank is resolved, never "nothing" -- and which
            # rungs it is for, when not every one reads it.
            shared.append({
                **_item_record(it, engine=engine, calculation=kind),
                "value": own.value if own is not None and own.is_set else None,
                "not_set": it.not_set,
                "said": SOURCE_WORDS[(own.source if own is not None else None)
                                     or "unrecorded"],
                "scope": shared_scope_words(it)})
    return {"ok": True, "name": found.path.name, "values": values, "said": said,
            "shared": shared}


def _folder_provenance(dest) -> dict:
    """This machine's `molbuilder.json` -- which file it is, what it supplies,
    and what is wrong with where it was read from -- for the folder card.

    THE MACHINE RECORD IS NOT HERE.  Which record answers depends on the
    machine a prep names, and at a calculation's first prep on whether its
    copy exists yet: the prep entry reads it once, at its checkpoint 4, and
    its answer -- a preview's too -- carries that table
    (`job-system.md` § 5.0)."""
    from molbuilder.runtime_config import config_provenance
    try:
        prov = config_provenance(project_dir=dest)
    except Exception as exc:                      # a malformed config
        return {"ok": False, "error": str(exc)}
    # THE WARNINGS TRAVEL WITH THE PROVENANCE.  The terminal prints `shadow` (a `molbuilder.json` sitting unread in a working
    # directory) and the config's mode finding, which `mode_warning` carries in
    # the same words (`placement.machine_config_finding`); a page that showed
    # the resolved path WITHOUT them would tell a person their config is fine
    # while the file they are editing is ignored.
    return {
        "ok": True,
        "sources": [s for s in prov.get("sources") or []
                    if s.get("scope") != "environment"],
        "effective": prov.get("effective") or {},
        "shadow": prov.get("shadow"),
        "mode_warning": prov.get("mode_warning"),
    }


def _row_kinds(job_req, bench) -> dict:
    """``{name: "chosen" | "machine" | "measured"}`` for the bench as it is
    being edited, from prep's own split of the lane."""
    from molbuilder.jobset.prep_inputs import _declared_execution_pins
    try:
        pins, axes, value_axes = _declared_execution_pins(job_req, bench)
    except Exception:                                  # noqa: BLE001
        # A description mid-edit may not read; the cells above still say.
        return {}
    return {**{n: "chosen" for n in pins}, **{n: "machine" for n in axes},
            **{n: "measured" for n in value_axes}}


@bp.route("/api/task-setup/bench-grid", methods=["POST"])
def api_task_setup_bench_grid():
    """The bench grid this description would produce, cell by cell, each
    with its fit on the target's queue -- the one picked on the page, else
    each of the record's (`task-setup.md` § 6.2a).

    **The same list the terminal prints, as data** -- served rather than
    recomputed, because a browser enumerating the grid a second way would
    be exactly the drifting second decider `generator.md` § 4.3a's rebuild
    removed.  `bench_inputs` is the one enumerator; this hands it the
    axes and collects its report.

    POST ``{dest, target?, bench, domain?}``.  ``bench`` is the axis map AS
    IT IS BEING EDITED -- the card's model, not what is saved -- so the list
    tracks the person's typing instead of the last write; ``domain`` the
    queue picked on the page, likewise -- ``""`` for none picked -- which
    the cells are fit on in place of the description's
    (`prep_inputs.bench_inputs`, ``queue``).

    400 is for a description this cannot resolve: a bad axis name, a grid
    not stated yet, an engine with no bench lane, in the reader's own words.
    """
    body = request.get_json(silent=True) or {}
    dest_raw = str(body.get("dest") or "")
    if not dest_raw:
        return err("no folder given", 400)
    dest = _existing(_resolve_within_roots(dest_raw), "dir")
    bench = body.get("bench")
    target = machine_name(body.get("target") or None)

    from molbuilder.jobset.prep_inputs import bench_inputs
    domain = body.get("domain")
    if domain is not None and not isinstance(domain, str):
        return err("domain: must be a queue's name", 400)
    rows: list = []
    from molbuilder.calculation import NotACalculation, open as open_calc
    try:
        calc = open_calc(dest).held("request")
    except (NotACalculation, OSError, ValueError) as exc:
        return err(str(exc), 400)
    try:
        # THE SAME REPORT the prep's notes print, as data: the card refreshes
        # it on every keystroke, so it asks for the rows and not the notes.
        # One function, two renderings.
        bench_inputs(calc, target, bench_override=bench, report=rows,
                     **({"queue": domain or None} if "domain" in body
                        else {}))
    except Exception as exc:                      # noqa: BLE001
        # A grid not stated yet is the usual case here, mid-edit: its rows
        # are still classed.
        return err(str(exc), 400, rows=_row_kinds(calc.request, bench))
    # EACH ROW'S CLASS, by the one rule prep splits the lane with
    # (`prep_inputs._declared_execution_pins`, `generator.md` § 4.3a): a
    # one-point non-machine entry is CHOSEN (the trials' value), a
    # launch-shape one the grid's axis, a multi-point one MEASURED.  The
    # page paints what this says and decides nothing (2026-10-19).
    return jsonify({"ok": True, "cells": rows,
                    "rows": _row_kinds(calc.request, bench)})


def _names_refused(text) -> Dict[str, str]:
    """``{name: refusal}`` -- each stage name of the description ``text``
    the rule refuses, in its words: the rule the description holds
    (`task.Stage`), asked of each name alone (`task-setup.md` § 5) -- keyed
    by the name, so a page draws it under the cell that holds it.  A text
    that does not parse names none: its reader's refusal says why."""
    import json

    from molbuilder.task import Stage
    try:
        raw = json.loads(text)
    except ValueError:
        return {}
    out: Dict[str, str] = {}
    stages = raw.get("stages") if isinstance(raw, dict) else None
    for st in stages if isinstance(stages, list) else []:
        name = st.get("name") if isinstance(st, dict) else None
        try:
            Stage(name=name)
        except ValueError as exc:
            out[str(name)] = str(exc)
    return out


@bp.route("/api/task-setup/prep-plan", methods=["POST"])
@_acting("prep")
def api_task_setup_prep_plan():
    """What a `prep` would write, stage by stage — `task-setup.md` § 7.1.

    **The names come from the producer, never from the page.**  A list
    composed in the browser would be a second answer free to disagree with
    the thing it describes.  `naming.stage_home` is the one namer (decision
    27): a stage's folder is its token.

    The allocation each stage would carry is the job request's, folded by
    the same function the prep itself resolves through -- so the row cannot
    promise a wall the run will not ask for.

    POST ``{text, request_text, dest?}`` -- the description's and its job
    request's texts AS THEY ARE BEING EDITED, not what is saved: the
    editor's, as Save sends them, each read by the reader Save reads it
    with (`task.from_text`, `job_request.from_text`), so a text Save would
    refuse -- one that does not parse among them -- is refused here in the
    same words -- and the folder, whose files hold the stages' numbers (a
    stage that has files keeps its own, W38 F4).  Nothing here writes --
    but what the status door records of a run's ending as it reads it, as
    for every reader of a run (the memory need, ``need``).

    **THE RECORDS AS EDITED, JUDGED** (`task-setup.md` § 2.3): each stage
    whose name the rule refuses (``names``, in the refusal too); what Save
    would refuse of them in this folder and the preflight's findings
    (:func:`_save_judgement`, the one set of checks Save refuses on), and
    what they mean for what has run (``ran``, `ready.changed_after_run`);
    each stage's group (:func:`_group_rows`); and each stage whose run card
    states no launch value its run needs, in prep's words (``launch``) --
    said, never refused.
    """
    body = request.get_json(silent=True) or {}
    text = body.get("text")
    request_text = body.get("request_text")
    if not isinstance(text, str):
        return err("text: must be the description's text", 400)
    if not isinstance(request_text, str):
        return err("request_text: must be the job request's text", 400)
    from molbuilder import job_request as _job_request
    from molbuilder.jobset.naming import stage_home
    from molbuilder.runfiles import manifest
    from molbuilder.task import from_text
    try:
        task = from_text(text)
        job_req = _job_request.from_text(request_text, task)
    except Exception as exc:                      # noqa: BLE001
        # A description mid-edit is often unreadable, and that is ordinary.
        # Its reader's words, Save's, so the card can say why rather than
        # going blank -- and EACH STAGE WHOSE NAME THE RULE REFUSES, by the
        # rule the description holds (`task.Stage`), so the page says it
        # under the name as typed (§ 5).
        return err(str(exc), 400, names=_names_refused(text))

    # ONE allocation for the calculation (`job-request.md` § 3.1), and the
    # run card each rung runs at (§ 3.2).  Two reads because they are two
    # questions; neither is recomputed here.
    from molbuilder.job_request import LANE_ASKS
    from molbuilder.jobset.prep_inputs import fold_allocation
    def _ask_of(stage: str) -> dict:
        # THE EFFECTIVE ASK, by the one fold prep uses (`fold_allocation`):
        # the run card's own asks over the calculation's -- one line per
        # stage, said by the server (2026-10-18; the page had printed both
        # and composed which the wrapper carries).
        chosen = {k: v for k, v in job_req.run_condition(stage).items()
                  if k in LANE_ASKS}
        res, _src = fold_allocation(None, job_req.allocation, chosen)
        return {"domain": res.domain, "time": res.time, "mem": res.mem}
    # The plan card reads the RECORDS as posted, mid-edit, with no
    # machine resolved -- so it reports the condition as WRITTEN, without
    # asking the enumerator, which needs a target.  THE FOLDER, when the page
    # names it (`dest`), is where the stages' numbers are read: a stage that
    # has files keeps its number (`naming.stage_home`, W38 F4), so the
    # plan names the folders prep will write, not the description's places.
    folder = None
    if body.get("dest"):
        folder = _resolve_within_roots(str(body["dest"]))

    # SAVE'S CHECKS OF THE RECORDS IN THIS FOLDER (:func:`_save_judgement`)
    # -- and with them THE CALCULATION THE FOLDER HOLDS, as saved: what its
    # runs held (the memory need), which of its stages run as a run of
    # points (the walk's files) and which were launched -- a folder that
    # holds none has none of it.
    judged = (_save_judgement(folder, task, job_req)
              if folder is not None and folder.is_dir() else None)
    saved = judged.prior_calc if judged is not None else None

    # THE MEMORY EACH STAGE NEEDS, measured on its runs, at the ranks its
    # card states as edited (`job-request.md` § 3.1a) -- asked by the page
    # when the folder or a rank count changes (``need``), read in the
    # calculation the folder holds: a folder that holds none has nothing
    # measured.
    needs = {}
    if body.get("need"):
        from molbuilder.jobset.memory import need as _need
        for st in task.stages:
            needs[st.name] = _need(
                saved, st.name,
                job_req.run_condition(st.name).get("mpi_np"))
    # EACH RUN'S LAUNCH VALUES, by prep's one rule on what the run card and
    # the allocation state (`placement.launch_refusal`, the run's processes
    # -- the queue, the wall and the memory are the queue card's, for the
    # machine chosen), the allocation folded as prep folds it
    # (`resolve.declared_run_shape`, `prep_inputs.fold_allocation`).
    from molbuilder.jobset.placement import launch_refusal
    from molbuilder.resolve import declared_run_shape

    from molbuilder.jobset.errors import PrepError

    def _launch_of(stage: str) -> Optional[str]:
        # A VALUE THE RUN CARD'S DOOR REFUSES (`resolve.card_values`) is the
        # preflight's finding, said in ``findings``: no launch line for it.
        try:
            res, _src = fold_allocation(None, job_req.allocation,
                                        declared_run_shape(job_req, stage))
        except (PrepError, ValueError):
            return None
        return launch_refusal(res, engine=task.engine, header=False,
                              shape=True, stage=stage)
    rows = []
    for st in task.stages:
        home = stage_home(folder, task, st.name)
        files = manifest(home.label, home.token, engine=task.engine,
                         calculation=task.calculation)
        if _runs_points(saved, st.name):
            # A RUN OF POINTS IS SENT AS ITS WALK (`execution/runs-of-points.md`
            # § 2.4, the launch folder): the walk's files, in the stage's
            # `launch/`.  The stage's own header stays listed with its row's
            # condition, which says a run of points sends the walk's.
            files = files + _walk_files(home.names.stem)
        rows.append({"stage": st.name, "dir": home.token,
                     **({"need": needs[st.name].to_wire()} if needs else {}),
                     "ask": _ask_of(st.name),
                     "launch": _launch_of(st.name),
                     # PER STAGE, because the condition is (§ 3.2): the
                     # calculation's card with this rung's laid over it.
                     "chosen": {k: v for k, v in
                                job_req.run_condition(st.name).items()
                                if k not in LANE_ASKS},
                     # AND WHAT THIS RUNG WILL BE NAMED (user, 2026-09-07).
                     # Every name comes out of the grammar (`runfiles`
                     # § 2.2a) with THIS rung's token, so the card cannot
                     # show a spelling the writers do not use -- which is
                     # the failure that module exists for.  The engine
                     # filters it: a SIESTA run is not told about `.py`.
                     # ...ON THE LABEL ITS FILES CARRY: a transport lead's
                     # own stem (`StageHome.label`, `job-contracts.md` § 2.1
                     # rule 2).  A file that lands outside the stage's
                     # folder says where -- a prep's log, at the root.
                     "files": _placed(files, ("stage", "run", "launch"))})
    bench = None
    if job_req.bench:
        # Every axis, with its points.  A row of length one is a DECISION and
        # measures one cell; the card says which is which (§ 6.2b).
        #
        # AND WHERE THE SWEEP LANDS, asked of `bench_container`, which is the
        # ONE spelling of that rule: `<NN>_<stage>/bench`.
        #
        # ONE ENTRY PER RUNG, because that is what a sweep is: `prep bench`
        # takes a stage, the container lives inside the stage it measures,
        # and each entry here is a command someone actually runs.  Joining
        # them into one cell is wrong twice -- it hides which
        # rung each belongs to, and the card's directory column is
        # `max-content` shared down the list, so a joined cell widens that
        # column for every row, which is exactly what the stylesheet says
        # must not happen ("a rung that states nothing and one that states
        # four values must not move the two columns a reader scans down").
        #
        # `rows` cannot be empty here: `stages.md` § 6.5 refuses a
        # calculation with no stages, so there is no empty case to invent a
        # location for.
        from molbuilder.paths import bench_container
        from molbuilder.jobset.prep_inputs import BENCH_CARD
        # THE BENCHMARK'S ASK, folded as `prep bench` folds it: its own queue
        # and time limit over the calculation's (`job-request.md` § 3.4a).
        asked, _src = fold_allocation(None, job_req.allocation,
                                      job_req.bench_lane(),
                                      chosen_said=BENCH_CARD)
        bench = {"axes": {k: list(v) for k, v in job_req.bench.items()},
                 "allocation": {"domain": asked.domain, "time": asked.time,
                                "mem": asked.mem},
                 "rungs": [{"stage": r["stage"],
                            "dir": bench_container(r["dir"])}
                           for r in rows]}
    # WHAT PREP WRITES FOR THE WHOLE RUN, beside the per-stage rows above
    # (user, 2026-09-07: *"we should add a card that list all the generated
    # data file from the setup ... more the ones we designed to be
    # generated"*).  These are MOLBUILDER's own records -- not the engine's
    # outputs, which belong to the run and are listed by the Results tab.
    #
    # FROM THE CATALOGUE, like the stage rows: its fixed-name rows at the
    # calculation's root that prep writes (`runfiles.fixed`).
    from molbuilder.runfiles import fixed
    bundle = _placed(fixed("calculation", when=("prep",),
                           calculation=task.calculation, engine=task.engine),
                     ("calculation",))
    # AND WHAT THE CALCULATION WRITES ONCE, beside the per-rung lists: the
    # deck's own files that carry no stage token.  The SETUP's three
    # (`.template.toml` and the source pair) are asked for by moment rather
    # than subtracted here -- the card above already lists them, with the one
    # thing this cannot say: whether they are there yet.
    # And what `summarize task` writes there from results that exist -- the
    # transport record, a sweep's comparison -- whose own line says so.
    # Each that lands elsewhere than the calculation's folder says where:
    # a vibration's result, at each run's root.
    once = _placed(manifest(task.label, None, engine=task.engine,
                            when=("prep", "run", "summarize"),
                            calculation=task.calculation), ("calculation",))
    out = {"ok": True, "stages": rows,
           "bench": bench, "bundle": bundle, "once": once,
           "warm": _warm_in_effect(task, folder),
           # THE RECORDS AS EDITED, JUDGED (§ 2.3): Save's first refusal,
           # in its words; the preflight's findings; each stage's group.
           "refusal": (judged.refusal[0] if judged is not None
                       and judged.refusal is not None else None),
           "findings": judged.findings if judged is not None else [],
           # ...AND WHAT THEY MEAN FOR WHAT HAS RUN (§ 8), said.
           "ran": list(judged.ran) if judged is not None else [],
           "groups": _group_rows(task, job_req,
                                 judged.template_text if judged else None,
                                 saved)}
    if needs:
        from molbuilder.jobset.memory import largest
        out["largest_need"] = largest(list(needs.values())).to_wire()
    return jsonify(out)


def _placed(rows, home) -> list:
    """A card group's file rows (`runfiles.manifest`), each that lands
    outside the group's own place -- ``home``, the levels its head names --
    keeping the catalogue's words for where it does (``where``); the rest
    saying nothing of it (`web/task-setup.md` § 7.2)."""
    return [dict(r, where=(r["where"] if r["level"] not in home else ""))
            for r in rows]


def _runs_points(calc, stage: str) -> bool:
    """Whether ``stage`` of the calculation as saved runs as a run of points,
    by its kind's declaration (`jobset.points.runs_points`), prepared or not;
    ``False`` with no calculation, and for a stage it does not hold or whose
    points do not read."""
    if calc is None:
        return False
    from molbuilder.jobset.errors import PrepError
    from molbuilder.jobset.points import runs_points
    try:
        return runs_points(calc, stage)
    except (OSError, ValueError, PrepError):
        return False


def _walk_files(stem: str) -> list:
    """A RUN OF POINTS' WALK, in its stage's `launch/` -- the walk script,
    its header and its log (`execution/runs-of-points.md` § 2.4, the
    launch folder): each named from the stage's folder by the one composer
    (`runfiles.GroupNames.of_points`, `.walked`) and said in the catalogue's
    words,
    its row found as every reader finds a launch group's file
    (`runfiles.row_for`)."""
    from molbuilder.runfiles import (GROUP_HEADER, GROUP_LOG,
                                     GROUP_RUN_SCRIPT, GroupNames, row_for,
                                     row_words)
    gn = GroupNames.of_points(stem)
    return [row_words(row_for(name), name)
            for name in map(gn.walked, (GROUP_RUN_SCRIPT, GROUP_HEADER,
                                        GROUP_LOG))]


def _warm_in_effect(task, folder) -> "dict | None":
    """WHICH RESTART-FILE LIST THIS CALCULATION FOLLOWS -- the one door's
    answer (`warmfiles.warm_list`, `job-contracts.md` § 4.2a): its own copy
    beside ``task.json``, or molbuilder's for its engine -- and where a
    custom copy goes, which the card says (`web/task-setup.md` § 7.2; plan
    W36 ⑧: "provide information on the task setup web ui").  ``None`` for an
    engine with no list."""
    from molbuilder.warmfiles import WarmFilesError, path_of, warm_list
    try:
        in_effect = warm_list(str(task.engine), None, folder)
    except WarmFilesError:
        return None
    return {"path": in_effect.path, "own": in_effect.own,
            "copy_to": (str(path_of(folder))
                        if folder is not None else None)}


def _folder_continue_from(calc) -> dict:
    """``{stage: choices}`` for every stage that continues from another by
    default -- what Task setup's **Continue from** offers
    (`continuation.continue_from_choices`); a stage that continues from
    nothing is absent.  Fail-soft per stage, like the folder's other parts."""
    from molbuilder.jobset.continuation import continue_from_choices
    out = {}
    for st in calc.task.stages:
        try:
            got = continue_from_choices(calc, st.name)
        except Exception as exc:                  # noqa: BLE001
            got = {"error": str(exc)}
        if got is not None:
            out[st.name] = got
    return out


def _folder_walks(calc) -> dict:
    """``{stage: words}`` -- each stage that runs as a run of points, its
    one job in prep's own words (`prep.walk_words`): the run card says
    what its wall is -- one for the whole run, or each point's, the job
    asking their sum (`execution/runs-of-points.md` § 1.2, *wall*).  A
    stage whose points do not read is left out, as the folder's other
    parts leave out what they cannot read."""
    from molbuilder.jobset.errors import PrepError
    from molbuilder.jobset.prep import walk_words
    out = {}
    for st in calc.task.stages:
        if not _runs_points(calc, st.name):
            continue
        try:
            out[st.name] = walk_words(calc, st.name)
        except (OSError, ValueError, PrepError):
            continue
    return out


def _folder_attempts(calc) -> dict:
    """How many runs of each stage were launched -- the payload
    (`materialize.runs_launched`).  A stage whose newest launch record does
    not read is left out: its count is not known."""
    from molbuilder.jobset.materialize import runs_launched
    from molbuilder.runrecord import LaunchRecordError
    stages = {}
    for st in calc.task.stages:
        try:
            stages[st.name] = {"attempts": runs_launched(
                calc.home(st.name).dir)}
        except LaunchRecordError:
            continue
    return {"stages": stages}


@bp.route("/api/task-setup/folder", methods=["GET"])
def api_task_setup_folder():
    """**What is this folder?** — Task setup's one per-directory answer.

    `web/task-setup.md` § 2.1 is the rule this exists to make keepable: *"the
    page holds no state of its own… the folder is the only link."*

    **The page is a function of (folder, engine, machine), in that
    dependency order.**  This door answers the first.  The engine's
    vocabulary (`columns` / `presets` / `sweepable`) and the machine's
    records are shared caches on their own keys and are NOT here — they do
    not change when the folder does, and folding them in would make every
    directory change refetch them.  `bench-grid` is not here either: it
    takes `{dest, target}`, so it belongs to the PAIR and is invalidated
    when either moves.

    **The answer names its subject**, and that is the half a reset list
    cannot cover.  There are two ways a page shows the wrong folder — state
    that LINGERS, and an answer that LANDS LATE — and clearing things fixes
    only the first.  `dir` is here so a consumer that has moved on can
    discard it, which is `calcdir.json`'s rule (`project-layout.md` § 1.4a)
    applied to the wire: a record names its own place and the reader checks.

    **Composed, never recomputed.**  A part that fails carries its own `error` instead
    of failing the answer: a malformed template must not cost you the
    description beside it.
    """

    dir_raw = str(request.args.get("dir") or "")
    if not dir_raw:
        return err("no folder given", 400)
    folder = _existing(_resolve_within_roots(dir_raw), "dir")

    def _read_handover():
        """The hand-over file through its one reader
        (:func:`_handover_record`) and what it proposes (:func:`_proposal`)
        -- ``(hand-over, description, {task, request})``, ``None`` each with
        none.  One that does not read, or whose proposal its readers refuse,
        is said in the reader's words, the file named once; the page
        refuses it as it opens."""
        from molbuilder.persist import file_label, named_once
        try:
            obj = _handover_record(folder)
            if obj is None:
                return None, None, None
            return (obj, *_proposal(obj))
        except Exception as exc:                  # noqa: BLE001
            # ITS WORDS, then its family's way on (`job-contracts.md`
            # § 6.1b).
            said = named_once(file_label(folder / TASK_HANDOVER_NAME),
                              exc).rstrip(".")
            return ({"error": f"{said} -- {HANDOVER_WAY}"}, None, None)

    def _described():
        """The description, through its one door (`task.of`,
        `execution/architecture.md` § 3.2, A16) -- the `Task` a
        molbuilder-written `task.json` holds, ``None`` with none, or the
        words its reader refused one with."""
        from molbuilder.task import of as task_of
        try:
            return task_of(folder)
        except Exception as exc:                  # noqa: BLE001
            return {"error": str(exc)}

    # THE CALCULATION, OPENED ONCE for every part below that reads it
    # (A16); a folder that is no calculation yet -- a hand-over, or
    # empty -- has none, and the description alone is asked for.
    from molbuilder.calculation import NotACalculation, open as open_calc
    # A CALCULATION WHOSE RECORD DOES NOT READ -- a template that is no
    # TOML, two templates -- is answered with its reader's words
    # (`refused`), which the page shows and Save refuses with; a record of
    # another version is read by key, its version said
    # (`job-contracts.md` § 6.1b).
    _calc = refused = None
    try:
        _calc = open_calc(folder)
    except NotACalculation:
        pass
    except (OSError, ValueError) as exc:
        refused = str(exc)
    if _calc is not None and _calc.template is not None:
        refused = _read_template_file(_calc.template)[1]
    elif _calc is not None:
        # A TEMPLATE THAT DID NOT READ -- the door that opened the
        # calculation said it (`calculation.open`) -- is what Save would
        # refuse with, in its reader's words.
        from molbuilder.template_file import of as _template_of
        try:
            _template_of(folder, _calc.task.label)
        except ValueError as exc:
            refused = str(exc)

    # `task.json` and the hand-over are mutually exclusive by design: a save
    # writes the first and deletes the second (`task-setup.md` § 3), so the
    # page's MODE follows from which is here rather than from a flag it has
    # to keep.
    from molbuilder.task import Task
    _task = _calc.task if _calc is not None else _described()
    described = (_task.to_dict() if hasattr(_task, "to_dict") else _task)
    # THE DESCRIPTION, OR NONE: its reader's words stay in ``described``, and
    # every part below is handed a `Task` or ``None``.
    task = _task if isinstance(_task, Task) else None
    handover, proposing, offered = ((None, None, None)
                                    if described is not None
                                    else _read_handover())

    def _requested():
        """The job request beside a description that reads, through its
        door (`job_request.of`, against that description, A16) -- its
        object, ``None`` with none, or the words its reader refused it
        with (`execution/job-request.md` § 7)."""
        if _calc is not None and _calc.request is not None:
            return _calc.request.to_dict()
        if task is None:
            return None
        from molbuilder import job_request as _job_request
        try:
            found = _job_request.of(folder, task)
        except Exception as exc:                  # noqa: BLE001
            return {"error": str(exc)}
        return None if found is None else found.to_dict()
    requested = _requested()
    # THE DESCRIPTION THE FOLDER HOLDS, or the one its hand-over proposes:
    # the label its template is named on, and what the bench is asked of.
    held = task if task is not None else proposing
    _label = held.label if held is not None else None
    # WHAT A SAVE WOULD WRITE that the folder does not hold yet, each in the
    # one JSON spelling its writer writes (`persist.json_text`): a
    # hand-over's description and job request (:func:`_proposal`); a
    # description's job request when it has none -- the one a description
    # written before 2.27.0 held (`job_request.before_its_own`), else its
    # stages numbered by the one rule a new calculation's are
    # (`describe.new_request`, as `molbuilder describe` numbers them) --
    # `execution/job-request.md` § 7, § 8.
    if proposing is not None:
        proposed = offered
    elif task is not None and requested is None:
        from molbuilder import job_request as _job_request
        from molbuilder.describe import new_request
        from molbuilder.persist import json_text, said
        # THE TEMPLATE THE CALCULATION WAS OPENED WITH, its text -- none
        # where it does not read (said where it was opened).
        beside_text = _calc.template_text if _calc is not None else None
        numbered = new_request(task, beside_text)
        try:
            carried = _job_request.before_its_own(
                folder, task, beside_text,
                {n: st.group for n, st in numbered.stages.items()})
        except ValueError as exc:
            said(f"{exc} -- Task setup proposes a new one")
            carried = None
        proposed = {"task": None, "request": json_text(
            (carried or numbered).to_dict())}
    else:
        proposed = None
    # THE STRUCTURE PAIR THE DESCRIPTION NAMES -- its geometry, and the
    # sidecar beside it by the pairing rule, which has one home
    # (`sidecars.molstruct.sidecar_path_for`, `model/structure.md` § 2.4):
    # the page names neither file itself.
    from molbuilder.sidecars.molstruct import sidecar_path_for
    _source = (held.structure.source
               if held is not None and held.structure is not None else "")
    structure_pair = ({"geometry": pathlib.Path(_source).name,
                       "sidecar": sidecar_path_for(
                           pathlib.Path(_source).name).name}
                      if _source else None)

    return jsonify({
        "ok": True,
        # THE SUBJECT.  Every folder-scoped answer says which folder it is
        # about; a consumer on another one discards it rather than painting.
        "dir": str(folder),
        "mode": ("description" if described is not None
                 else "handover" if handover is not None else "empty"),
        "description": described,
        # ITS JOB REQUEST, as its reader read it -- an object, `{error}`, or
        # null with none (a description written by hand).
        "request": requested,
        "handover": handover,
        # ...AND WHAT A SAVE WOULD WRITE that the folder does not hold yet,
        # each record's text as its writer writes it, or null.
        "proposed": proposed,
        # THE FILES' NAMES, said here so the page spells none.
        "task_name": TASK_FILENAME,
        "request_name": _JOB_REQUEST_FILENAME,
        "handover_name": TASK_HANDOVER_NAME,
        # WHICH FILES ARE HERE -- names only.  The "what gets written" card
        # asks *is the file this description names actually present*, which
        # is a fact about the folder and belongs in the folder's answer.
        "files": sorted(e.name for e in folder.iterdir() if e.is_file()),
        "structure_pair": structure_pair,
        # WHAT ITS KIND'S DESCRIPTION IS -- the slot it cites, the fields it
        # carries, its leads -- the kind table's entry (`web/task-setup.md`
        # § 3), so the page names no kind.
        "kind": _folder_kind(held.calculation if held is not None
                             else None),
        "template": _folder_template(
            folder, _label,
            found=_calc.template if _calc is not None else None, task=task),
        "provenance": _folder_provenance(folder),
        # Only a calculation has stages, so only then is there anything to
        # count.
        "attempts": (_folder_attempts(_calc) if _calc is not None
                     else {"stages": {}}),
        # EACH RUN OF POINTS' ONE JOB, in prep's words -- what its run
        # card's wall is (`web/task-setup.md` § 6.2b).
        "walks": _folder_walks(_calc) if _calc is not None else {},
        # WHAT EACH STAGE CAN CONTINUE FROM -- its default, each launched
        # run of the stage it continues from with what each was
        # (`web/task-setup.md` § 11): the launch's own answer, so the
        # Continue-from choice shows what the launch would take.
        "continue_from": (_folder_continue_from(_calc)
                          if _calc is not None else {}),
        # WHY THIS DESCRIPTION HAS NO BENCH, or null -- the prep entry's own
        # answer (`prep_inputs.bench_refusal`), so the page offers the
        # Measure step exactly where `prep bench` would take it.
        "bench_refusal": _folder_bench_refusal(held),
        # WHAT EACH RECORD WAS WHEN THIS ANSWER READ IT, for Save to compare
        # (`web/task-setup.md` § 8).
        "read_as": _read_as(folder),
        # WHAT ITS READERS REFUSE OF THE CALCULATION, or null.
        "refused": refused,
        # WHAT THE KIND FIXES of the stage table -- a transport description's
        # five rungs, in order -- by the reader's own answer
        # (the kind table), so the page offers no stage-table control
        # the reader refuses (`web/task-setup.md` § 5.3); null for every
        # other kind.
        "fixed": _folder_fixed(task),
        # AN EXTENSION'S LIMITS -- a transport calculation that reuses a
        # finished one: the rungs that run once, fixed by it, and the words
        # the page says them in (`web/task-setup.md` § 3;
        # `engines/transport-reuse.md` § 4, *Extending it*); null otherwise.
        "extension": _folder_extension(task, folder),
        # HOW A TRANSPORT DESCRIPTION TREATS ITS BIAS LIST, the
        # description's (`Task.treatment`) -- the record names the one its
        # runs were prepared with (`record.treatment_run`); null for every
        # other kind.  The "What came over" card says it in the record's
        # one wording of it, `treatment_note` (`transport/record.py`
        # TREATMENT_NOTE; `task-setup.md` § 3).
        "treatment": task.treatment if task is not None else None,
        "treatment_note": _treatment_note(task),
        # WHAT THE CITED JUNCTION'S FRAMES ARE -- the count and the rows as
        # the set stores them -- by the describe door's own helper
        # (`frame_average.answer`; `engines/transport-tab.md` § 2); null for
        # every other kind.  The "What came over" card draws them.
        **_folder_frame_set(task, folder),
        # THE MACHINE IT IS SET TO -- its first prep's, read from its copy
        # of the record, or null before that (`configuration.md` M-3): the
        # page shows it fixed rather than offering a choice that can only be
        # refused (W55 B4, D12).
        "set_to": _folder_set_to(folder),
        # WHICH STAGES ARE PREPARED AS A BENCHMARK -- each with the prep
        # entry's own sentence (`prep.prepared_already`), which the page
        # shows in place of a Prep it would refuse; a task's stages are the
        # ladder's below.
        "prepared": (_folder_prepared(_calc) if _calc is not None
                     else {"bench": {}}),
        # THE TASK'S LADDER, as `prep task` shows it before it asks: each
        # stage described, prepared or launched with the ready door's words,
        # and the groups `prep task` offers (`jobset.ready`) -- and THE
        # THE SAVED FILES' GROUPS: each group's members and where it stands
        # (`engines/stages.md` § 2; `web/task-setup.md` § 2.3, § 11) -- each
        # stage's row as edited is the edited answer's (`prep-plan`).
        **(_folder_ladder(_calc) if _calc is not None
           else {"ladder": {"stages": [], "offer": []},
                 "groups": {"groups": []}, "steps": []}),
    })


def _folder_kind(calculation) -> Optional[dict]:
    """The kind's entry as the page draws a description by it: the slot it
    ``cites`` (or null), the fields it ``carries`` and its ``leads`` (the
    regions its lead roles are cut from) -- of the kind of the description
    the folder holds or its hand-over proposes, which its reader has found
    in the table; ``None`` with neither."""
    from molbuilder.kind_table import kind
    if calculation is None:
        return None
    rec = kind(calculation)
    return {"cites": rec.description.cites,
            "carries": list(rec.description.carries),
            "leads": list(rec.leads.values())}


def _folder_fixed(task) -> Optional[dict]:
    """The stages a kind's part on its engine fixes (the kind table),
    ``{"stages"}``, as the stage table reads them; ``None`` for a pair that
    fixes none, or no description."""
    from molbuilder.kind_table import pair
    fixed = pair(task.calculation, task.engine) if task is not None else None
    return (None if fixed is None or not fixed.stages
            else {"stages": list(fixed.stages)})


def _treatment_note(task):
    """How a transport description treats its bias list, in the record's
    one wording of it (`transport/record.py` ``TREATMENT_NOTE``); None for a
    kind without a bias."""
    if task is None or task.treatment is None:
        return None
    from ...transport.record import TREATMENT_NOTE
    return TREATMENT_NOTE[task.treatment]


def _folder_extension(task, folder) -> Optional[dict]:
    """An extension's limits, for a calculation that reuses a finished one
    -- its kind's ``extension`` part's wire form, served whole (a transport
    calculation's: the rungs it keeps, what it offers, what each control
    says and the rung a fit is written into) -- or ``None``; ``{"error"}``
    when the finished calculation does not read
    (`engines/transport-reuse.md`)."""
    reuses = task.reuses if task is not None else ""
    if not reuses:
        return None
    from molbuilder.kind_table import description_part
    from molbuilder.projects import find_projects_root
    Extension = description_part(str(task.calculation), "extension")
    if Extension is None:
        return None
    try:
        return Extension.of(reuses, tree_root=find_projects_root(
            pathlib.Path(folder))).to_wire()
    except Extension.Error as exc:
        return {"error": str(exc)}


def _group_rows(task, job_req, template_text, calc) -> list:
    """EACH STAGE'S GROUP, OF THE RECORDS ``task`` AND ``job_req`` AS EDITED
    (`web/task-setup.md` § 2.3, § 5): its number; why it may not join the
    group above as the records stand -- the rule's own sentence
    (`group.why_not_join`), ``template_text`` the template beside them; and
    whether it has run, in the calculation the folder holds (``calc``,
    ``None`` when it holds none), by the one rule (`materialize.ever_launched`)
    -- then what a group given it means (``ran``, `ready.ran_in_group`), and
    for the row below it what joining its group means
    (`ready.joins_ran_group`): said beside the row, never a refusal (§ 5);
    and what it continues from (``continues``,
    `continuation.continues_said`), its *Continues from* cell."""
    from molbuilder.jobset.continuation import continues_said
    from molbuilder.jobset.errors import PrepError
    from molbuilder.jobset.group import why_not_join
    from molbuilder.jobset.materialize import ever_launched
    from molbuilder.jobset.ready import joins_ran_group, ran_in_group
    from molbuilder.persist import FileRefused
    from molbuilder.resolve import ResolveError
    from molbuilder.runrecord import LaunchRecordError

    def launched(name: str) -> bool:
        job = (calc.job(name)
               if calc is not None and calc.jobset is not None else None)
        if job is None:
            return False
        try:
            return ever_launched(calc, job)
        except LaunchRecordError:
            # A LAUNCH RECORD THAT DOES NOT READ is said in its reader's
            # words by the folder's answer and by Save, which refuses on it.
            return False

    def why_same(name: str, above: list) -> Optional[str]:
        # RECORDS MID-EDIT THE LADDER CANNOT RESOLVE -- an override the
        # engine has no setting for, a template its reader refuses -- are
        # said by the preflight's findings and by Save's refusal; the row
        # then has no sentence of its own.
        try:
            return why_not_join(task, job_req, name, above, template_text)
        except (ResolveError, ValueError, PrepError, FileRefused):
            return None

    def continues(name: str) -> list:
        # ...AND WHAT IT CONTINUES FROM: none for records mid-edit, said as
        # above; a launch record that does not read, as `launched` says.
        try:
            return continues_said(task, name, template_text=template_text,
                                  calc=calc)
        except (ResolveError, ValueError, PrepError, FileRefused,
                LaunchRecordError):
            return []

    number = [job_req.group_of(s.name) for s in task.stages]
    rows = []
    for i, st in enumerate(task.stages):
        above = [s.name for j, s in enumerate(task.stages[:i])
                 if number[j] == number[i - 1]]
        was = launched(st.name)
        # A GROUP THAT HAS RUN, said beside its row and the row below it
        # (§ 5): what a group given it, or joining it, means.
        ran = (ran_in_group(calc, st.name) if was
               else joins_ran_group(calc, rows[-1]["stage"], st.name)
               if rows and rows[-1]["launched"] else None)
        rows.append({"stage": st.name, "group": number[i], "launched": was,
                     "why_same": why_same(st.name, above) if above else None,
                     "ran": ran, "continues": continues(st.name)})
    return rows


def _folder_ladder(calc) -> dict:
    """``{"ladder": {stages, offer}, "groups": {groups}}`` -- the ready
    door's answer for every stage (`ready.ladder`) and the groups `prep
    task` offers (`ready.prep_offer`), the one `prep task` and `status`
    read; and the saved files' groups: each group's members, where it
    stands, whether it may be prepared and what it waits for (`web-api.md`)
    -- each stage's row as edited is the edited answer's
    (:func:`_group_rows`); and ``steps`` -- each group's next
    step, as `jobset status` prints it under *each group, and what is next*
    (`runstatus.jobset_status`), so the page says it whatever it last did
    (`task-setup.md` § 11).  Fail-soft, like the folder's other parts."""
    from molbuilder.jobset.errors import PrepError
    from molbuilder.jobset.ready import task_state
    from molbuilder.jobset.runstatus import ladder_view
    from molbuilder.persist import FileRefused
    try:
        state = task_state(calc)
        answers, gs = state.stages, state.groups
        # THE LADDER VIEW, once (`runstatus.ladder_view`, the Results tab's):
        # each group's next step, and each stage's runs copied in from a
        # finished calculation (`.copied-from`) -- every run, each by its
        # folder and in the ladder's words (``copied_said``: a run, never a
        # point of one; `task-setup.md` § 3: a group copied in says where
        # each run came from) -- or, a run whose record of it does not read,
        # the reader's words (``start_unread``), *copied in from* left blank.
        # No stage's line: this page shows none, so it composes none.
        ladder = ladder_view(calc, state=state, lines=False)
        copied = {s["name"]: [{"dir": r["dir"],
                               "copied_from": r["copied_from"],
                               "said": r["copied_said"] or r["start_unread"]}
                              for r in s["runs"]
                              if r["copied_said"] or r["start_unread"]]
                  for s in ladder["stages"]}
        # ...and each stage's one line about the scratch folder its run keeps
        # (`engines/transport.md` § 2a.11), as `status` says it.
        scratch = {s["name"]: s["scratch"] for s in ladder["stages"]}
        return {
            "ladder": {"stages": [{"stage": a.stage, "group": a.group,
                                   "state": a.state, "detail": a.detail,
                                   "why": a.why,
                                   "scratch": scratch.get(a.stage),
                                   "copied": copied.get(a.stage, [])}
                                  for a in answers],
                       "offer": state.prep_offer},
            "groups": {"groups": [
                {"number": g.number, "members": g.members,
                 "state": ("launched" if g.launched else
                           "prepared" if g.prepared or g.changed
                           else "not prepared"),
                 # ...IN THE WORDS EVERY SURFACE SHOWS (`GroupAnswer.said`).
                 "said": g.said,
                 "preparable": g.preparable, "why": g.why} for g in gs]},
            "steps": ladder["steps"]}
    except (OSError, ValueError, PrepError, FileRefused) as exc:
        # WHAT ITS READERS REFUSE, said on the card -- a file that does not
        # read whatever its own type (`persist.FileRefused`: the
        # calculation's copy of its machine's record among them); a defect
        # in this code is not one of them.
        return {"ladder": {"error": str(exc), "stages": [], "offer": []},
                "groups": {"error": str(exc), "groups": []},
                "steps": []}


def _folder_frame_set(task, folder) -> Dict[str, Any]:
    """``{frame_set}``: the junction's frames, as the describe door answers
    them (`frame_average.answer`: its rows as the set stores them, none
    interpreted), for a description of a kind that cites its structure (the
    kind table's ``description.cites`` -- a transport calculation's
    junction): the frames the calculation composed and ran once its first
    prep has, the cited pair as it is now before it (the kind's
    ``cited_frames`` part, `engines/transport-tab.md` § 2), its ``said`` the
    cited pair against the sha256 that prep pinned (`_shared.cited_pair_said`,
    nothing before it); ``None`` for every other kind.  A citation, or once
    composed a junction, that does not read says why, in its words -- the
    folder still opens."""
    from molbuilder.kind_table import description_part, kind as _kind
    none = {"frame_set": None}
    cites = _kind(task.calculation).description.cites if task else None
    if not cites:
        return none
    from molbuilder.projects import find_projects_root
    cited_frames = description_part(str(task.calculation), "cited_frames")
    cited_at = ((getattr(task, "slots", None) or {}).get(cites))
    if not cited_at:
        return none
    # THE CALCULATION'S OWN TREE, as prep resolves the same citation
    # (`projects.find_projects_root`), never the server's.
    tree = find_projects_root(pathlib.Path(folder))
    if tree is None:
        return {"frame_set": {
            "n_frames": None, "definition": None,
            "why": f"{folder} is in no projects tree, so its citation "
                   f"{cited_at} names nothing"}}
    # ...ITS FRAMES, by the kind's own reading of its citation (its
    # ``cited_frames`` part) -- the frames it composed and ran once its
    # first prep has -- and the pair against what its record pinned.
    frames = cited_frames(str(cited_at), tree, pathlib.Path(folder))
    if "why" not in frames:
        from molbuilder.transport.compose import read_provenance
        try:
            pinned = (read_provenance(pathlib.Path(folder)) or {}).get(
                "files")
        except ValueError as exc:
            # A COMPOSITION RECORD THAT DOES NOT READ -- an older one, another
            # schema's, a later one's -- said in its reader's words; the
            # folder still opens (`engines/transport.md` § 1.1).
            return {"frame_set": {"n_frames": None, "definition": None,
                                  "why": str(exc)}}
        frames["said"] = cited_pair_said(cited_at, tree, pinned)
    return {"frame_set": frames}


def _folder_set_to(folder):
    """The machine the calculation is set to, or ``None`` before its first
    prep -- the name its copy of the record carries, in the tab's words:
    this machine is `(this machine)` there, as every answer here says it."""
    from molbuilder.scheduler.record import (calculation_machine,
                                             machine_label)
    return machine_label(calculation_machine(folder))


def _folder_prepared(calc) -> dict:
    """``{"bench": {stage: why}}``: the stages prepared as a benchmark, and
    the prep entry's own sentence for each -- what a prep of it would
    answer, the way back in it (`job-system.md` § 5.0).  Fail-soft, like
    the folder's other parts."""
    from molbuilder.jobset.prep import prepared_already
    try:
        said = {}
        for st in calc.task.stages:
            why = prepared_already(calc, st.name)
            if why:
                said[st.name] = why
        return {"bench": said}
    except Exception as exc:                      # noqa: BLE001
        # THE SAME SHAPE, AND THE ERROR IN IT (`web-api.md`: one part
        # failing carries its own `error`).
        return {"error": str(exc), "bench": {}}


@bp.route("/api/task-setup/commands", methods=["POST"])
def api_task_setup_commands():
    """**What a person types for a group, or a stage** -- a group's prep, as
    chosen (the machine), and its
    launch (what a group of one continues from); a benchmark's lines; a
    member's launch again alone (D4) -- composed by the terminal's own
    composer (`jobset/commands.stage_lines`), so a line on the page is one
    the terminal would print and `launch` would take (`job-system.md`
    § 5.3, *what molbuilder prints, you can type*; W55 B4).

    POST ``{dest, kind, groups | stages, from?, cold?, target?, prep?}``
    -> ``{ok, lines}`` -- ``groups`` one, or several picked for one prep
    (its line alone); ``stages`` one.  A group that needs no prep has no
    prep line (`ready.GroupAnswer.needs_prep`) -- unless ``prep`` asks for a
    Prep's lines, which prepare it again.  Writes nothing.
    """
    from molbuilder.jobset.commands import stage_lines
    body = request.get_json(silent=True) or {}
    dest_raw = str(body.get("dest") or "")
    kind = body.get("kind")
    groups, stages = body.get("groups"), body.get("stages")
    picked = (isinstance(groups, list) and len(groups) >= 1
              and all(isinstance(g, int) and not isinstance(g, bool)
                      for g in groups))
    one_stage = (isinstance(stages, list) and len(stages) == 1
                 and isinstance(stages[0], str) and stages[0])
    if (not dest_raw or kind not in WORK_KINDS
            or not (picked or one_stage)
            or (kind == BENCH and not one_stage)):
        return err(
            f"dest, kind ({'|'.join(WORK_KINDS)}) and groups (group "
            "numbers) or stages (one name) are "
            "required",
            400)
    dest = _existing(_resolve_within_roots(dest_raw), "dir")
    target = machine_name(body.get("target") or None)
    prepared = False
    if picked and kind == TASK:
        from molbuilder.calculation import open as open_calc
        from molbuilder.jobset.ready import task_state
        from molbuilder.jobset.runstatus import jobset_status
        try:
            calc = open_calc(dest)
            state = task_state(calc)
            gs = [g for g in state.groups if g.number in groups]
            # A GROUP NO VERB TAKES -- its launched members changed, or a
            # sequence still going holds it -- has its next step for lines,
            # as `status` prints it (`runstatus.GroupStep`): its words, then
            # the lines that move it.
            stuck = next((g for g in gs if g.no_verb_takes), None)
            if stuck is not None:
                # ...ITS STEP FOUND BY ITS MEMBERS, never its number: a step
                # of a job prep formed carries prep's number, the page the
                # job request's (`ready`, *a group*).
                from molbuilder.identity import stage_key
                held = {stage_key(m) for m in stuck.members}
                step = next((s for s in
                             jobset_status(calc, state=state).steps
                             if {stage_key(m) for m in s.stages} == held),
                            None)
                if step is not None:
                    return jsonify({"ok": True,
                                    "lines": [step.words, *step.lines]})
        except (OSError, ValueError) as exc:
            return err(str(exc), 400)
        # A GROUP THAT NEEDS NO PREP -- the ready door's one answer -- has
        # its launch alone for lines, unless the lines asked for are a Prep's
        # (`prep`), which prepares it again.
        prepared = (len(groups) == 1 and len(gs) == 1
                    and not gs[0].needs_prep and not body.get("prep"))
        # ...ITS LAUNCH BY THE NUMBER PREP GAVE ITS JOB, the one `launch
        # task --group` reads (`JobSet.group_of`); the page names the job
        # request's...
        if prepared and calc.jobset is not None:
            groups = [calc.jobset.group_of(gs[0].members[0])]
        # ...AND A PREP NAMES EVERY GROUP IT FORMS (`GroupAnswer.prep_with`).
        if not prepared:
            groups = sorted({n for g in gs for n in g.prep_with})
    elif one_stage and kind == BENCH:
        from molbuilder.calculation import open as open_calc
        try:
            calc = open_calc(dest)
        except (OSError, ValueError) as exc:
            return err(str(exc), 400)
        prepared = stages[0] in _folder_prepared(calc).get(kind, {})
    return jsonify({"ok": True, "lines": stage_lines(
        kind, base=dest, groups=(groups if picked else ()),
        stages=(stages if one_stage and not picked else ()),
        from_attempt=(body.get("from") or None), cold=bool(body.get("cold")),
        target=target, prepared=prepared)})


#: Each record Save writes, by the key `read_as` names it with -- and where
#: its owner puts it in a folder (`task.path_of`, `job_request.path_of`).
_RECORDS = (("task", _task_path_of), ("request", _job_request_path_of))


def _read_as(folder) -> dict:
    """What each record is on disk -- ``{task, request}``, each the SHA-256
    of the file's bytes, or ``None`` when it is not there: what the folder
    answer serves and Save compares (`web/task-setup.md` § 8)."""
    from ...persist import sha256_of
    out = {}
    for which, path_of in _RECORDS:
        path = path_of(folder)
        out[which] = sha256_of(path) if path.is_file() else None
    return out


def _folder_bench_refusal(task):
    """The folder answer's ``bench_refusal``: the entry's reason this
    calculation takes no bench -- of the description the folder holds or
    its hand-over proposes (`web/task-setup.md` § 11.1) -- or ``None`` when
    there is none to ask."""
    from molbuilder.jobset.prep_inputs import bench_refusal
    if task is None:
        return None
    return bench_refusal(str(task.engine), str(task.calculation))


@bp.route("/api/task-setup/machines", methods=["GET"])
def api_task_setup_machines():
    """Which machines a calculation could be prepared FOR.

    The tab does not decide this and does not have its own rule for it:
    `preparing-for-another-machine.md` § 4 says the choice is the user's
    whenever more than one machine could be meant, and this serves the same
    list the CLI refusal names.

    Each entry is a machine record written by `jobset probe --write --name
    NAME` on the machine it describes -- MEASUREMENTS (scheduler, cores,
    reachable domains), which is why they can be trusted from here at all:
    the numbers were taken there, not guessed from this server.

    ``this_machine`` is always a candidate and is listed with the others,
    because "prepare for the box I am on" is a choice like any other and
    omitting it would make the common case look unavailable.
    """
    from molbuilder.scheduler import known_machines, choice_required

    # One list, one rule -- both live in `molbuilder.scheduler` so the
    # browser and `jobset machines` cannot disagree about which machines
    # exist, which can be read, or when a choice is required.
    machines = known_machines()
    return jsonify({"ok": True, "machines": machines,
                    "choice_required": choice_required(machines)})


@bp.route("/api/task-setup/presets", methods=["GET"])
def api_task_setup_presets():
    """The tiers this calculation is offered, for filling a stage's row --
    THE ONE DOOR's (`jobset.ladder.tiers_of`, `engines/tuning.md` § 4): a
    pair's own (a SIESTA vibration's optical cutoff), none for a pair with
    a ladder of its own and no tiers of its own (a PySCF vibration, a
    transport calculation, whose rows draw no menu), else the engine's,
    which the engine's shipped ladder is built from, so a stage filled here
    and a stage of that ladder cannot drift.  Every tier is offered
    whatever a strategy enables: the enable-mask is the ladder's business,
    not this menu's.  The door has asked the setting door of every value it
    offers, so no tier half-applies (`task-setup.md` § 9).
    """
    engine = str(request.args.get("engine") or "").lower()
    kind = str(request.args.get("calculation") or "")
    if not engine or not kind:
        return _unstated(engine=engine, calculation=kind)
    refused = _not_in_tables(calculation=kind, engine=engine)
    if refused is not None:
        return refused
    from molbuilder.jobset.ladder import tiers_of
    out = [{"tier": tier, "name": name, "values": values}
           for tier, name, values in tiers_of(kind, engine)]
    return jsonify({"ok": True, "engine": engine, "calculation": kind,
                    "presets": out})
