"""Spectra blueprint -- the Spectrum tab's page and the vibration result's
doors (`web/spectra.md` § 6).

Routes:

    GET  /spectrum-calculation          the page (rendered template).
    POST /api/spectra/load              read the <label>.spectra.json the
                                        Results tab's dropdown picked into
                                        the typed SpectraResults shape
    POST /api/spectra/frameset          a mode of the result shown, as a
                                        frame set
    POST /api/spectra/weights           a stage's weights, as the result's
                                        weight column shows them, written
    POST /api/spectra/raman-stages      the table across the stages, as the
                                        result's view shows it, written
    GET  /api/spectra/sweep             a SIESTA vibration's displacement
                                        sweep, read through its reader

The tab's describe half draws the CATALOGUE's vibration form in its parts
(the build blueprint's schema routes, `web/spectra.md` § 5) and hands the
description to Task setup (``POST /api/task-setup/handover``); the deck is
written by ``prep`` on the machine that runs it
(docs/execution/script-preparation.md).

Response shapes mirror Build's: every endpoint returns
``{"ok": True, ...}`` on success or ``{"ok": False, "error":
"<msg>"}`` on failure.

The load path is the file the Results tab's dropdown picked, ``{"path":
...}`` -- the one road a result reaches the page by (`web/spectra.md`
§ 7).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from flask import Blueprint, jsonify, render_template, request
from ._shared import err


from molbuilder.sidecars.spectra import (
    SpectraJsonError,
    SpectraJsonFieldError,
    SpectraJsonMalformedError,
    SpectraJsonNotFoundError,
    parse_spectra_json,
)
from ...spectra.methods import with_ir_route


bp = Blueprint("spectra", __name__)




# ===================================================================== #
# Page route                                                            #
# ===================================================================== #


@bp.route("/spectrum-calculation")
def spectrum_calculation_page():
    """Render the Spectrum calculation tab.

    Heavy lifting is done by API routes elsewhere; this just hands
    back the template.  On load the tab's JS draws the CATALOGUE's
    vibration form in its parts (the build blueprint's schema routes,
    `web/spectra.md` § 5) through the shared form renderer -- its engine
    strip from the tables (`kind_table.engine_tabs`), the engine that
    computes in free space selected first, as a molecule's spectrum is.
    """
    from molbuilder.kind_table import engine_tabs
    engines = engine_tabs("vibration")
    live = next(e["name"] for e in engines if e["runs"] and e["free_space"])
    return render_template("spectra.html", engines=engines, live=live)


# ===================================================================== #
# /api/spectra/load  -- parse a .spectra.json into typed results        #
# ===================================================================== #


def _page_constants():
    """The physical constants the spectrum page converts the file's numbers
    with, from their one home (`molbuilder.constants`) -- served with every
    load rather than copied into the browser (`architecture.md` § 3; user,
    2026-09-27: one source per fact).  Named by what each converts.  And
    each engine as a person reads its name, from the engine table, which the
    run summary's Engine row says a result's engine by; the share the
    marks are taken at when none is asked, from its one constant; and the
    frame counts the doors offer and the frame-set dialog's boxes by their
    labels (:data:`FRAMESET_BOXES`), which the dialog draws; and the words
    a mode's weight is said to come from (`spectra.selection`), which a
    weight cell and the CSV read (`web/spectra.md` § 3.4)."""
    from molbuilder import constants as C
    from molbuilder.engine_table import engine, engines
    from molbuilder.spectra.activity import DEFAULT_ACTIVITY_SHARE
    from molbuilder.spectra.selection import (WEIGHT_FROM_LINE,
                                              WEIGHT_FROM_RAMAN_FOR)
    from molbuilder.vibration import OFFERED_NODES
    return {
        # EACH ENGINE'S NAME, from its one home (the engine table), as the
        # build door serves the cards theirs (`build._analyze_response`).
        "engine_words": {name: engine(name).words for name in engines()},
        "hartree_ev":          C.HARTREE_EV,               # 1 Eh in eV
        "hartree_kcal_mol":    C.HARTREE_EV / C.KCAL_MOL_EV,  # 1 Eh in kcal/mol
        # the frame counts the doors offer, the default first
        # (`vibration.OFFERED_NODES`, `web/spectra.md` § 4.3)
        "frameset_nodes": list(OFFERED_NODES),
        # the frame-set dialog's boxes by their labels, which the dialog
        # draws and the routes' refusals name them by (`FRAMESET_BOXES`)
        "frameset_boxes": dict(FRAMESET_BOXES),
        # the share the marks are taken at when none is asked, which the
        # share's empty box shows greyed (`web/spectra.md` § 2.1)
        "default_activity_share": DEFAULT_ACTIVITY_SHARE,
        # where a mode's weight comes from: its line in the stage's
        # raman-order, or Raman for (`web/spectra.md` § 3.4)
        "weight_from_line": WEIGHT_FROM_LINE,
        "weight_from_raman_for": WEIGHT_FROM_RAMAN_FOR,
    }


#: THE ANIMATION'S TEMPERATURE BOX BY ITS LABEL (`web/spectra.md` § 4.1),
#: ``…`` where the box sits among the words, as an export ask's ``box``
#: (`kind_table.ExportAsk`): the words the Results tab's partial labels it
#: with (`results.partial_spectra_inspector`) and the load route names its
#: ask by (:func:`_as_the_page_names_it`).
TEMPERATURE_BOX = "Temperature … K"


#: THE FRAME-SET DIALOG'S BOXES BY THEIR LABELS (`web/spectra.md` § 4.3),
#: each by the argument the doors take its value as
#: (`vibration_frames.STATE_ASK_KEYS`): served with the page's constants
#: (``frameset_boxes``), which the dialog draws its labels from, and the
#: words the routes' refusals of the dialog's state name each box by
#: (:func:`_as_the_dialog_names_it`).
FRAMESET_BOXES = {"temperature_k": "Temperature (K)", "quanta": "Quanta n"}


def _as_the_dialog_names_it():
    """HOW THE PAGE NAMES THE FRAME-SET DIALOG'S STATE, in what the load
    route and the write route refuse of it (`web/spectra.md` § 4.3): each
    box by its label (:data:`FRAMESET_BOXES`), as the bar's boxes are named
    (`results.as_the_page_names_it`); an argument the dialog has no box for
    as the request names it."""
    from .results import as_the_page_names_it
    return as_the_page_names_it((), boxes=FRAMESET_BOXES)


def _as_the_page_names_it():
    """HOW THE PAGE NAMES WHAT THE LOAD ROUTE IS ASKED, in what it refuses
    (`web/spectra.md` § 2.1): each box by its label, as the export route
    names its asks (`results.as_the_page_names_it`) -- the bar's laser,
    width and share by their export asks' rows, the animation's temperature
    by :data:`TEMPERATURE_BOX`."""
    from molbuilder.kind_table import export_asks
    from .results import as_the_page_names_it
    return as_the_page_names_it(export_asks(),
                                boxes={"temperature_k": TEMPERATURE_BOX})


def _temperature_k(body, spell=str):
    """The temperature the tab's animation asks its thermal spreads at --
    ``temperature_k`` in the JSON body, as a float, ``None`` when the
    request names none; a value that is not one is refused with the reason
    (a 400, `web-api.md` § 2), by the rule every door shares
    (`oscillator.checked_temperature_k`), the box named as ``spell`` says."""
    raw = (body or {}).get("temperature_k")
    if raw is None or raw == "":
        return None
    from molbuilder.oscillator import checked_temperature_k
    return checked_temperature_k(raw, spell=spell)


def _vibration_of(results, path):
    """THE RESULT'S MODES AS A SCRIPT HAS THEM, built once per load
    (`SpectraResults.vibration`, its bonds by the vibration's bond rule) --
    what the frame-set readout, the probes, the element shares and the line
    under the mode box are views of; ``None`` before the result holds a
    geometry
    (``atoms_weighted``, what its `vibration` is refused on), never a caught
    refusal."""
    if results.atoms_weighted() is None:
        return None
    return results.vibration(read_path=str(path))


def _framesets(v, asked: Optional[Dict[str, Any]], chain=None):
    """EACH MODE'S READOUT FOR THE DIALOG'S STATE (`web/spectra.md` § 4.3)
    -- ``(state, {mode number: block})``: at ``asked``, the dialog's choice
    as it sent it, else at the thermal state at the record's temperature,
    the box the dialog starts at -- ``state`` said back as the dialog holds
    it; ``None`` where neither is stated or the result holds no geometry
    yet.  ``chain`` the asked choice made a chain by the doors' rule
    (`vibration_frames.read_state_ask`, read once by the load door), the
    record's thermal state made one here; each block the motion toolkit's
    readout of the mode bound to it (`vibration_frames.readout`); a choice
    the doors refuse is a ``ValueError`` (a 400).  ``v`` the result's modes
    the load built once (:func:`_vibration_of`), ``None`` for a result with
    no geometry yet."""
    from molbuilder.vibration_frames import read_state_ask, readout
    if v is None:
        return None
    state = asked
    if state is None:
        if v.record_temperature_k is None:
            return None
        state = {"temperature_k": float(v.record_temperature_k)}
        chain = read_state_ask(state)
    return state, {m.index_1based: readout(m, chain) for m in v.modes}


def _view_asked(body, key: str, read_ask) -> Optional[Dict[str, Any]]:
    """What the tab asks of a view of the result (`web/spectra.md` § 3.2,
    § 3.3, § 4.3) -- ``key`` in the JSON body, read by the one reading every
    door of that view shares (``read_ask``: `spectra.infrared.read_ask` for
    ``infrared``, `spectra.raman.read_ask` for ``raman``,
    `vibration_frames.read_state_ask` for ``frameset_state``).  ``None``
    when not asked; a malformed ask is refused with the reason (a 400)."""
    raw = (body or {}).get(key)
    if raw is None:
        return None
    return read_ask(raw)


#: BEYOND THIS DISTANCE A NEAREST NEIGHBOUR IS NO BOND -- the line under the
#: mode box says *nearest contact* instead, since calling it a bond would be
#: a claim rather than a label (`web/spectra.md` § 4.2): generous on
#: purpose, to cover the long ones molbuilder builds, Au–Au at 2.88 Å and
#: Au–S near 2.4 Å; it decides one word, not chemistry.
BOND_LIKE_ANG = 3.0


def _swing_of(m, row) -> Dict[str, Any]:
    """WHAT THE LINE UNDER THE MODE BOX SAYS OF A MODE'S SIZE
    (`web/spectra.md` § 4.2), the page multiplying by the amplitude it
    draws and setting the move against the neighbour's distance: how far
    the atom that moves most moves per unit of each pairing's
    amplitude -- ``largest_move_per_q``, Å per amu½·Å, on the canonical
    rows, and ``largest_move_per_display``, Å per Å of the size slider, on
    the display rows the page animates (``row``'s ``eigenvector_display``),
    each by the one meaning of the largest move (`vibration.largest_move`)
    -- and that atom's nearest neighbour in the result's structure
    (`vibration.most_moving_atom`): ``nearest_neighbour_ang`` and
    ``nearest_word``, *bond* within :data:`BOND_LIKE_ANG`, else *nearest
    contact*; ``None`` for a structure of one atom in no repeating box.
    Along each axis the result's engine repeats -- the axes and the box its
    vibration states (``engine_axis_kinds``, ``engine_cell_ang``), the
    bond rule's own reading (`chemistry.bonds_of`) -- an atom is taken at
    its nearest image (`cell.nearest_image`), and the atom's own copies one
    lattice step away count too (`cell.image_shifts`, the identity left
    out): the one image rule.  ``m`` the mode (`vibration.Mode`)."""
    import numpy as np
    from molbuilder.cell import image_shifts, nearest_image
    from molbuilder.vibration import largest_move, most_moving_atom
    rows = m.eigenvector_canonical_per_amu12
    atom = m.free_atom_idxs[most_moving_atom(rows)]
    positions = np.asarray(m.positions_ang, dtype=float)
    v = m.vibration
    axes = [i for i, kind in enumerate(v.engine_axis_kinds or ())
            if kind != "isolated"]
    apart = positions - positions[atom]
    if axes:
        apart = nearest_image(apart, v.engine_cell_ang, axes)
    distance = np.linalg.norm(apart, axis=1)
    # ITS OWN COPIES, where a box repeats: the shortest lattice step of the
    # one image rule's shell; none in free space.
    steps = np.linalg.norm(image_shifts(v.engine_cell_ang, axes), axis=1) \
        if axes else np.zeros(0)
    distance[atom] = steps[steps > 0.0].min() if np.any(steps > 0.0) \
        else np.inf
    near = float(distance.min()) if np.isfinite(distance.min()) else None
    return {"largest_move_per_q": largest_move(rows),
            "largest_move_per_display": largest_move(
                row["eigenvector_display"]),
            "nearest_neighbour_ang": near,
            "nearest_word": (None if near is None
                             else "bond" if near <= BOND_LIKE_ANG
                             else "nearest contact")}


def _loaded(results, run: Dict[str, Any],
            temperature_k: Optional[float] = None,
            infrared: Optional[Dict[str, Any]] = None,
            framesets=None,
            raman: Optional[Dict[str, Any]] = None, *, path, vibration=None,
            activity_share: float, run_of_points=None):
    """The one success reply for /api/spectra/load — the typed results as a
    dict, plus what only the server can work out.

    ``temperature_k`` is the animation's temperature: each mode is served
    its ``thermal_spread_amu12_ang`` at it, from the one derivation
    (`vibration.thermal_spread_of`, `web/spectra.md` § 4.1); asked for
    none, no mode carries it.  ``framesets`` is the frame-set dialog's
    readout (:func:`_framesets`): each mode is served its ``frameset`` --
    its mean number of quanta, its spread and the outermost move for each
    frame count (`vibration_frames.readout`, § 4.3) -- at the state the dialog
    asked, else at the record's temperature, ``results.frameset_state``
    the state said back; the tab holds no constant and derives nothing.
    ``vibration`` the result's modes the load built once
    (:func:`_vibration_of`) -- each probed mode's probe, the element shares
    and what the line under the mode box says of each mode (:func:`_swing_of`)
    are its views.

    ``infrared`` is what the tab asks of the result's infrared -- the
    light's direction and the partition, along z by Hirshfeld charges when
    not asked: on a SIESTA result stating its charges, the free atoms'
    view, with every load; on a PySCF result holding atoms, the stored
    dipole change along the light's direction -- ``results.infrared``, from
    the one derivation (`spectra.infrared`, `web/spectra.md` § 3.2).  A view
    the result cannot give -- a partition it does not state, no stored
    vector -- is ``results.infrared_said``, the refusal in its words, and
    the result still loads: the tab sends the person's remembered choice
    with every load, and another result need not hold it.

    ``raman`` is what the tab asks of a SIESTA result's optical calls --
    the laser and the width (`engines/vibration-raman.md` § 2):
    ``results.raman``, the view from the one derivation
    (`spectra.raman.raman_view_of`), over the optical calls' data file beside
    the result at ``path``; a view the result cannot give -- no optical route,
    a width below the run's -- ``results.raman_said``, and the result still
    loads.  Where that view is given and the result's run is one the
    calculation's table across its stages merges, ``results.raman_stages``,
    that table at the same ask (`spectra.raman_stages.raman_stages_of`;
    `engines/vibration-raman.md` § 4, item 5) -- the marks, the lane's band and
    the Methods paragraph's cut then the table's; a table that cannot be
    composed, ``results.raman_stages_said``, the result still loading.

    ``results.raman_weights``, with or without a laser: each stage's weights,
    the states and places of its newest run's modes, for the weight columns
    (`spectra.raman_stages.weights_of`; `web/spectra.md` § 3.4) -- absent
    for a result in no calculation or whose stages plan no optical call;
    weights that cannot be composed, ``results.raman_weights_said``, the
    result still loading.  ``run_of_points`` the shown run's
    (`runstatus.run_reading`), handed on with the calculation it opened, so
    the run is read and the calculation opened once (A16) -- each optical
    call's state, which the Raman step's words and the view say a call by,
    read from its rows (`siesta.vibration_phases.side_states`), never from
    the result's files (`execution/running-a-job.md` § 4.2).  Each stage's
    newest result read once (`displacement_sweep.stage_results`), the shown
    run's reading and result handed to it and its Raman view to the table,
    and that one answer handed to the weights and the table alike
    (`web/spectra.md` § 7).

    ``activity_share`` is the share of the strongest real mode's strength
    the tab asks its verdicts at (`engines/vibration.md` § 6.6, read by
    `activity.read_share`): the infrared and Raman views' marks at it, and
    each mode's ``ir_active``, ``raman_active`` and ``activity_class`` --
    THE MARKS SHOWN (`web/spectra.md` § 2.1): a view's where one is shown,
    else the mode's own at the share (`derived.activity_classes`), the class
    the two make by the one rule (`activity.marks_and_class`); the file's
    own, at the default, untouched on disk -- and ``results.activity_share``
    the share said back.

    WHY THE PAYLOAD IS NOT SIMPLY ``to_dict()``.  ``to_dict`` is the ON-DISK
    format: ``from_dict(to_dict(x)) == x``, byte-equal modulo float
    formatting, and the writer writes it -- the derived values its schema
    declares included (`engines/vibration.md` § 6.6).  A view is not one of
    them, so this wraps it: the file's own fields, unchanged save each mode's
    classes, served at the share asked, plus computed ones.

    Each probed mode is served its ``probe`` (`vibration.Probe.to_wire`):
    the record's values and every view across its nodes, which the page
    draws without arithmetic of its own (`web/spectra.md` § 3.1).

    WHAT IS ADDED, and why it cannot be computed in the browser.
    ``motion_share_by_element`` says which atoms a mode belongs to -- 91%
    carbon for a ring stretch -- and that needs atomic masses, because
    hydrogen has the largest displacement in almost every mode of an organic
    molecule while carrying almost none of the motion.  The browser has no
    masses.  Each free atom's share is the result's own (``motion_share``,
    stored, checked on read against the one derivation, `engines/vibration.md`
    § 6.6); the sums by element are the mode's own answer
    (`vibration.Mode.motion_shares`, `by="element"`).  ``swing`` is what the
    line under the mode box says of the mode's size (:func:`_swing_of`,
    `web/spectra.md` § 4.2).

    WHERE EACH PHASE STANDS, from the result and its run's state --
    ``run``, the run's answer (`runstatus.run_answer`), never none: a result
    is read only in its run (`engines/vibration-frames.md` § 1) --
    (`spectra.results.phases_of`, `engines/vibration.md` § 4.9): served
    beside ``run`` as ``phases``, which the page draws -- its dots, status
    line and every *yet* -- and asked by every sentence here that says
    *yet* (the infrared's, the Raman's), each handed the run's state.
    """
    from molbuilder.spectra.results import phases_of
    run_state = run["state"]
    payload = results.to_dict()
    # THE PAGE'S CONSTANTS RIDE WITH THE RESULTS: the reply the page already
    # fetches, so serving them costs no round trip (`_page_constants`).
    payload["constants"] = _page_constants()
    # THE HELD ATOMS AS THE READER READ THEM -- the structure's label, or a
    # file's own list before any geometry exists -- so the run summary
    # counts the reader's answer, never a rule of its own
    # (`SpectraResults.frozen_atom_idxs`, `engines/vibration.md` § 6.10).
    payload["frozen_atom_idxs"] = [int(i) for i in results.frozen_atom_idxs]
    # AND EACH HELD LABEL'S SHARE of them, from the result's structure, which
    # carries both (`engines/vibration.md` § 2.3a): words the page shows
    # beside the counts, ``None`` where the file states no structure yet.
    from molbuilder.structure import Structure
    payload["held_said"] = (
        Structure.from_dict(results.structure).held_labels_words() or None
        if results.structure is not None else None)

    # THE METHODS PARAGRAPH GAINS THE ONE FACT IT COULD NOT CARRY.  It is
    # composed in the deck composer, before the job runs, and which
    # dmu/dR route was taken is only settled inside the job -- so the
    # stored text is route-neutral by necessity.  Here the results ARE in
    # hand, so the sentence can be added, from the same home the rest of
    # the prose comes from.  Computed at load for the reason the element
    # shares are: every result already on disk gains it on open.
    if payload.get("methods_text"):
        payload["methods_text"] = with_ir_route(
            payload["methods_text"],
            payload.get("ir_route") or "",
            payload.get("ir_fd_step_ang"))

    # THE RESULT'S MODES AS A SCRIPT HAS THEM, the load's one build
    # (:func:`_vibration_of`): what the element shares, the swing and the
    # probe below are views of; none before the result holds a geometry.
    v = vibration
    # PER MODE, ITS ELEMENT SHARES -- the mode's own sums of the per-atom
    # shares the result states (`Mode.motion_shares`, `engines/vibration.md`
    # § 6.6) -- AND WHAT THE LINE UNDER THE MODE BOX SAYS OF ITS SIZE
    # (:func:`_swing_of`, `web/spectra.md` § 4.2).
    if v is not None:
        for mode in payload.get("modes") or []:
            m = v.mode(mode["index_1based"])
            if mode.get("motion_share") is not None:
                mode["motion_share_by_element"] = m.motion_shares(
                    by="element")
            mode["swing"] = _swing_of(m, mode)
    # EACH MODE'S OWN MARKS AT THE SHARE ASKED (`engines/vibration.md`
    # § 6.6): a view, the stored ones -- the default's -- untouched on
    # disk; the share said back.  The marks a view shows replace them below.
    # And each strength a mark stands beside in its words, as the page shows
    # it (`activity.words_beside`, `web/spectra.md` § 3).
    from molbuilder.spectra.activity import marks_and_class, words_beside
    from molbuilder.spectra.derived import activity_classes
    modes = payload.get("modes") or []
    for mode, classes in zip(modes, activity_classes(
            modes, activity_share=activity_share)):
        mode.update(classes)
        mode.update(words_beside(mode, ("ir_intensity_km_mol",
                                        "raman_activity_a4_amu")))
    payload["activity_share"] = activity_share
    # EACH PROBED MODE'S PROBE (`engines/vibration-record.md` § 4 and part 9,
    # item 5; `web/spectra.md` § 3.1): the record's values and the views across
    # its nodes -- the slope, g, S, the even part's share, the harmonicity, the
    # noise ratio, the gap and its shift, each bond's straight-line stretch at
    # the outer nodes -- as `postprocess.vibration`'s mode answers them; the
    # page draws them and computes nothing.
    probed = {m.index_1based for m in results.modes
              if m.electronic_structure is not None}
    if probed and v is not None:
        for mode in payload.get("modes") or []:
            if mode.get("index_1based") in probed:
                mode["probe"] = v.mode(mode["index_1based"]).probe.to_wire()
    if temperature_k is not None:
        # the temperature the animation's spreads are at, said with them
        payload["temperature_k"] = temperature_k
        from molbuilder.vibration import thermal_spread_of
        for mode in payload.get("modes") or []:
            mode["thermal_spread_amu12_ang"] = thermal_spread_of(
                mode, temperature_k)
    # THE FRAME SET'S READOUT (`web/spectra.md` § 4.3): at the state the
    # dialog asked, else at the record's temperature; neither, no mode's
    # frameset.  The state said with the numbers.
    if framesets is not None:
        state, blocks = framesets
        payload["frameset_state"] = dict(state)
        for mode in payload.get("modes") or []:
            mode["frameset"] = blocks.get(mode.get("index_1based"))
    # THE FREE ATOMS' INFRARED, where the result states its charges
    # (`web/spectra.md` § 3.2); and, for a result that carries none, why,
    # in its own facts.
    from molbuilder.spectra.infrared import (SOURCE_DIPOLE, ORIENTATION_FREE,
                                             InfraredError, infrared_absent,
                                             infrared_view_of, orientation_of,
                                             read_ask, source_of)
    from molbuilder.spectra.infrared import asked as infrared_asked
    # WHETHER THE RUN ASKED FOR ITS INFRARED, read once from the result's
    # own facts (`infrared.asked`): the page's column, CSV, sentence and
    # summary read this, never `phase_ir`.
    payload["infrared_asked"] = infrared_asked(results)
    # HOW THE RESULT'S STRENGTHS WERE OBTAINED, each route in the run
    # summary's words from the route wording's one home (`spectra.methods`):
    # the page draws them and compares no route word (`web/spectra.md`
    # § 9b.3).
    from molbuilder.spectra.methods import (IR_ROUTE_WORDS,
                                            raman_route_words,
                                            with_infrared_view)
    payload["ir_route_words"] = IR_ROUTE_WORDS[results.ir_route]
    payload["raman_route_words"] = raman_route_words(
        results.raman_route, results.raman_fd_step_ang)
    # WHERE ITS INFRARED COMES FROM, and held or free -- whether the light's
    # direction is asked at all (`web/spectra.md` § 3.2).
    source = source_of(results)
    if source is not None:
        payload["infrared_source"] = source
        payload["infrared_orientation"] = orientation_of(results)
    # ...A RESULT THAT CARRIES NONE says why, once, from its own facts and
    # its run's state (`infrared.infrared_absent`): not computed yet -- its
    # phase underway or still to come -- Compute IR off, or recorded none.
    absent = infrared_absent(results, run_state=run_state)
    if absent is not None:
        payload["infrared_absent"] = absent
    # WHAT IS ASKED -- the defaults when nothing is -- answered by the one
    # door (`infrared.infrared_view_of`) for every result with an infrared,
    # but one: a free result whose infrared is the engine's own shows the
    # file's column, the orientation average, and no choice (§ 3.2).
    asked = infrared if infrared is not None else read_ask({})
    view = None
    if source is not None and not (
            source == SOURCE_DIPOLE
            and payload["infrared_orientation"] == ORIENTATION_FREE):
        try:
            view = infrared_view_of(results, **asked,
                                    activity_share=activity_share,
                                    run_state=run_state)
        except InfraredError as exc:
            payload["infrared_said"] = str(exc)
    if view is not None:
        payload["infrared"] = view.to_wire()
        # THE WRITE-UP NAMES WHAT IS SHOWN (`web/spectra.md` § 9b.3).
        if payload.get("methods_text"):
            payload["methods_text"] = with_infrared_view(
                payload["methods_text"], payload["infrared"])
    # WHETHER ITS RAMAN IS SIESTA'S OPTICAL CALLS', and whether the run asked
    # for a Raman and computed none (`spectra.raman`): what the page's bar,
    # columns, sentence and summary read, never the route's word.
    from molbuilder.spectra.raman import (has_optical_route, none_computed,
                                          step_words_of)
    payload["raman_optical"] = has_optical_route(results)
    payload["raman_none_computed"] = none_computed(results)
    # THE CALCULATION THE RESULT LIES IN, opened once (A16) -- the run
    # door's where it read one -- for the weights and the table across the
    # stages below; one in no calculation has neither, one whose records do
    # not read is said where each would be.
    from molbuilder.calculation import NotACalculation, at
    from molbuilder.runrecord import LaunchRecordError
    from molbuilder.spectra.raman_stages import weights_of
    calc = calc_said = None
    try:
        calc = (run_of_points.calc if run_of_points is not None
                and run_of_points.calc is not None else at(path))
    except NotACalculation:
        pass
    except (ValueError, OSError, LaunchRecordError) as exc:
        calc_said = str(exc)
    # EACH STAGE'S NEWEST RESULT, READ ONCE (`web/spectra.md` § 7): the
    # shown run's reading and result handed for its stage where it is that
    # stage's newest, never read again; the weights and the table across
    # the stages below both take this one answer.
    from pathlib import Path
    from molbuilder.spectra.displacement_sweep import Shown, stage_results
    shown = Shown(run_of_points, Path(path), results)
    stages = stages_said = None
    try:
        stages = (stage_results(calc, [s.name for s in calc.task.stages],
                                shown=shown)
                  if calc is not None else None)
    except (ValueError, OSError, LaunchRecordError) as exc:
        stages_said = str(exc)
    # EACH STAGE'S WEIGHTS, with or without a laser (`web/spectra.md`
    # § 3.4): the weight columns' one door; one that cannot be composed is
    # said, the result still loading.
    try:
        if stages_said is not None:
            raise ValueError(stages_said)
        weights = (weights_of(calc, path, run_of_points=run_of_points,
                              results=stages)
                   if calc is not None else None)
    except (ValueError, OSError, LaunchRecordError) as exc:
        payload["raman_weights_said"] = str(exc)
    else:
        if calc_said is not None:
            payload["raman_weights_said"] = calc_said
        elif weights is not None:
            payload["raman_weights"] = weights
    # EACH OPTICAL CALL'S STATE AS THE RUN'S CALLS ANSWER IT, from the
    # run's one reading the load holds -- none for a result in no run of
    # points (`siesta.vibration_phases.side_states`).
    from molbuilder.siesta.vibration_phases import side_states
    states = side_states(run_of_points.reading.rows
                         if run_of_points is not None else ())
    # THE RAMAN STEP THE OPTICAL CALLS WERE PUSHED BY, in its one wording,
    # with or without a view (`spectra.raman.step_words_of`,
    # `web/spectra.md` § 3.3): the run summary says it before any laser.
    if payload["raman_optical"]:
        payload["raman_step_words"] = step_words_of(results, states)
    # THE RAMAN AT THE LASER ASKED, from the optical calls' data file beside
    # the result -- one opened from its folder (`engines/vibration-raman.md`
    # § 2).
    raman_column = None
    if raman is not None:
        from molbuilder.spectra.methods import with_raman_view
        from molbuilder.spectra.raman import raman_view_of
        from molbuilder.spectra.raman_stages import raman_stages_of
        try:
            # REFUSED BY THE VIEW'S OWN DOOR where the result's Raman is not
            # the optical route (`raman.optical_data_of`), naming the file.
            view = raman_view_of(
                path, result=results, activity_share=activity_share,
                states=states, run_state=run_state, **raman)
            payload["raman"] = view.to_wire()
        except (ValueError, OSError) as exc:
            payload["raman_said"] = str(exc)
        else:
            # THE RAMAN ACROSS THE CALCULATION'S STAGES, where it holds a
            # Refine Raman stage and the run shown is one the table merges
            # -- the first stage's shown run or a refinement's taking its
            # force constants (`engines/vibration-raman.md` § 4, item 5; the
            # person, 2026-12-15): at the laser asked, beside the one result's
            # view, by the one door (`raman_stages.raman_stages_of`); a run
            # listed apart keeps its own view.  The page draws it and computes
            # nothing; a table that cannot be composed says why
            # (`raman_stages_said`).
            try:
                if stages_said is not None:
                    raise ValueError(stages_said)
                table = (raman_stages_of(calc, path,
                                         activity_share=activity_share,
                                         results=stages,
                                         shown=shown._replace(view=view),
                                         **raman)
                         if calc is not None else None)
            except (ValueError, OSError) as exc:
                payload["raman_stages_said"] = str(exc)
            else:
                if calc_said is not None:
                    payload["raman_stages_said"] = calc_said
                elif table is not None:
                    payload["raman_stages"] = table.to_wire()
            # THE RAMAN COLUMN SHOWN, chosen once: the table's where it is
            # served, else the opened run's view -- the column whose cut the
            # write-up states (`web/spectra.md` § 9b.3) and whose verdicts
            # mark each mode (below).
            raman_column = payload.get("raman_stages") or payload["raman"]
            if payload.get("methods_text"):
                payload["methods_text"] = with_raman_view(
                    payload["methods_text"], payload["raman"],
                    judged=raman_column)
    # THE KEYS ARE THE PARAGRAPH'S, read ONCE after its last rewrite (the
    # route, the infrared view, the Raman view): a citation any of them adds
    # is in its bibliography (`references.cited_keys`).
    if payload.get("methods_text"):
        from molbuilder.references import cited_keys
        payload["bibliography_keys"] = cited_keys(payload["methods_text"])
    # EACH MODE'S MARKS AND CLASS AS SHOWN (`web/spectra.md` § 2.1, § 3): a
    # view's mark where a view is shown -- the infrared view's for every
    # mode, the Raman view's for the modes it was computed on, ``None`` for
    # one it was not -- else the mode's own, the class the two make by the
    # one rule (`activity.marks_and_class`): the rug's colours follow the
    # cells' marks.
    marking = {"ir_active": payload.get("infrared"),
               "raman_active": raman_column}
    for key, view in marking.items():
        if view is None:
            continue
        marks = {m["index_1based"]: m[key] for m in view["modes"]}
        for mode in modes:
            mode[key] = marks.get(mode["index_1based"])
    if any(view is not None for view in marking.values()):
        for mode in modes:
            mode.update(marks_and_class(mode["ir_active"],
                                        mode["raman_active"]))
    # EACH CHANNEL'S BAND IN THE FILE'S OWN VALUES (`derived.channel_bands`):
    # what the chart's lane draws by where no view stands in for the channel
    # -- a view states its own (`band`); the page judges no floor
    # (`web/spectra.md` § 3).
    from molbuilder.spectra.derived import channel_bands
    payload["bands"] = channel_bands(payload.get("modes") or [])
    # HOW THE RUN THE FILE BELONGS TO IS DOING -- the one door's answer, which
    # the viewer follows (`web/results.md` § 4.1) -- and where each phase
    # stands by it, which the page draws.
    return jsonify({"ok": True, "results": payload, "run": run,
                    "phases": phases_of(results, run_state).to_wire()})


@bp.route("/api/spectra/load", methods=["POST"])
def api_spectra_load():
    """Read the ``<label>.spectra.json`` the Results tab's dropdown picked --
    ``{"path": ...}``, the one road a result reaches the page by
    (`web/spectra.md` § 7) -- into the typed :class:`SpectraResults`,
    returned as a JSON-safe dict the UI consumes directly.

    Returns on success::

        {"ok": True, "results": <SpectraResults.to_dict() and what only
         the server works out>, "run": <runstatus.run_answer: the run the
         result belongs to, its run of points' wherever it was written>,
         "phases": <spectra.results.phases_of(results, run's state)
         .to_wire()>}

    On failure the response carries a structured error that maps
    1-to-1 to the parser's exception hierarchy so the UI can
    decide how to react:

      * SpectraJsonNotFoundError  -> 404
      * SpectraJsonMalformedError -> 400
      * SpectraJsonFieldError     -> 400, ``kind`` ``field``, as is a
                                     result whose modes do not read
      * SpectraJsonUnreadable     -> 400, ``kind`` ``parse_error`` -- a
                                     result below its floor, or stating
                                     no version, in its reader's words

    and what the tab asks that a door refuses -- a temperature, a view's
    ask, a share, the frame-set dialog's state -- 400, ``kind`` ``ask``,
    each box named by its label (:func:`_as_the_page_names_it`), and
    ``ask`` the refused value's key as the page sent it -- inside a view's
    ask the one its reader names (``laser_nm``, ``broaden_ev``,
    ``direction``, ``partition``), else the ask's own.
    """
    body = request.get_json(silent=True) or {}
    # WHAT THE TAB ASKS -- the temperatures, the views -- each by the one
    # reading its doors share, each box named as the page names it.
    # Refused, the ask's own kind (`ask`), never a file's (`field`), and
    # which value it is, by the key the page sent it as -- inside a view's
    # ask the one its reader names (its refusal's ``key``), else the ask's
    # own: the page puts back that remembered value alone, on this kind
    # alone (`web/spectra.md` § 7).
    from molbuilder.spectra import infrared as _ir, raman as _raman
    from molbuilder.spectra.activity import read_share
    from molbuilder.vibration_frames import read_state_ask
    spell = _as_the_page_names_it()
    # THE DIALOG'S CHOICE is read here, before the file is read -- its
    # chain asked of every mode; kept as sent, to be said back as the
    # dialog holds it; each of its boxes named by its label.
    dialog = _as_the_dialog_names_it()
    readers = (
        ("temperature_k", lambda: _temperature_k(body, spell)),
        ("frameset_state", lambda: _view_asked(
            body, "frameset_state",
            lambda raw: read_state_ask(raw, spell=dialog))),
        ("infrared", lambda: _view_asked(body, "infrared", _ir.read_ask)),
        ("raman", lambda: _view_asked(
            body, "raman", lambda raw: _raman.read_ask(raw, spell=spell))),
        # THE SHARE THE VERDICTS ARE TAKEN AT, the default when unsaid
        # (`activity.read_share`, `engines/vibration.md` § 6.6).
        ("activity_share", lambda: read_share(body.get("activity_share"),
                                              spell=spell)),
    )
    asked = {}
    for key, read in readers:
        try:
            asked[key] = read()
        except ValueError as exc:
            # A VIEW'S READER NAMES THE VALUE IT REFUSED (`RamanError`,
            # `InfraredError`: ``key``); the other readers read one value,
            # the ask's own.
            return err(str(exc), 400, kind="ask",
                       ask=getattr(exc, "key", None) or key)
    temperature_k, frameset_chain, infrared, raman, activity_share = (
        asked[key] for key, _read in readers)
    frameset_state = body.get("frameset_state")
    path = body.get("path")
    if not path:
        return err(
            "no path -- the result is the file the "
            "Results tab's dropdown picked",
            400)
    # THE FENCE (web-api.md § 2.1).  The parser -- correctly, being a
    # generic reader -- does a bare open(), so without it any path the
    # server process could read would have its EXISTENCE readable from
    # here, which is filesystem enumeration.  The rate limiter's
    # attack-string screen reads the URL, and this path arrives in a
    # JSON body, so nothing else stands here.
    from .files import _resolve_within_roots
    path = _resolve_within_roots(path)
    # THE RUN'S END IS READ BEFORE THE FILE'S LAST READ (`web/results.md`
    # § 4.1): the run this file belongs to is asked after the file is
    # read, and when it is no longer live the file is read again if it
    # changed in between -- so the viewer stops on the file's last state.
    # THE FILE'S VERSION by the ending reader's rule (`_run_ending.version_of`).
    # THE RESULT IN ITS RUN, by the one door every reader of a result by
    # its file asks (`vibration_frames.result_in_its_run`): one in no run
    # refused by name (`engines/vibration-frames.md` § 1) -- a file not
    # there, or not one result, refused first in the result's reader's
    # words, as the page has them -- and how its run is doing, asked there
    # once (``named.run_answer``).
    from molbuilder.jobset.runstatus import run_reading
    from molbuilder.parse.engines._run_ending import version_of
    from molbuilder.vibration_frames import result_in_its_run
    try:
        before = version_of(path)
        results = parse_spectra_json(path)
        run_of_points = run_reading(path)
        named = result_in_its_run(path, run_of_points=run_of_points)
        run = named.run_answer
        if not run["live"] and version_of(path) != before:
            results = parse_spectra_json(path)
    except SpectraJsonError as exc:
        return _err_load(exc)
    # THE RESULT'S MODES, a file's own refusal (`field`); the dialog's
    # state refused for a mode, its ask's (`ask`).
    try:
        v = _vibration_of(results, path)
    except ValueError as exc:
        return err(str(exc), 400, kind="field")
    try:
        framesets = _framesets(v, frameset_state, frameset_chain)
    except ValueError as exc:
        if frameset_state is None:
            return err(str(exc), 400, kind="field")
        return err(str(exc), 400, kind="ask", ask="frameset_state")
    return _loaded(results, run=run, temperature_k=temperature_k,
                   infrared=infrared, raman=raman, path=path,
                   framesets=framesets, vibration=v,
                   activity_share=activity_share,
                   run_of_points=run_of_points)


# ===================================================================== #
# /api/spectra/frameset                                                 #
# ===================================================================== #


#: The write door's own keys, beside the state's (`web-api.md`'s row).
_WRITE_KEYS = ("path", "mode", "nodes", "out")


@bp.route("/api/spectra/frameset", methods=["POST"])
def api_spectra_frameset():
    """A MODE'S FRAME SET, written by the page's door to the doors' frame
    set (`vibration_frames.frameset_from_result`: the result read in its
    run, the state's own rule and the motion toolkit's one writer;
    `engines/vibration-frames.md` § 1, § 4, § 5, § 6; `web/spectra.md`
    § 4.3): ``{path, mode, nodes, out}`` and the state's choice
    (``temperature_k``, ``quanta``, ``mean_quanta``, as the dialog asks
    them; made a chain by `vibration_frames.doors_chain`) -- the vibration
    result the page shows, read in its run (through its run's folder, at
    the run's root), the mode's
    number and the frame count (the doors' default when unsaid) as sent --
    each read by its door, a number that is no whole one refused there, in
    its words -- and the pair's ``.xyz``, each path inside the tree (the
    fence, `web-api.md` § 2.1), the ``.xyz`` where a file may be written
    (`files._writable`).  Answers ``{ok, path, written, frames, lines,
    holds, straight_line_stretch, said}`` (`vibration_frames.ModeFrames`),
    or the doors' refusal in their words (400)."""
    from molbuilder.persist import unknown_keys
    from molbuilder.vibration_frames import (STATE_ASK_KEYS, FrameSetError,
                                             doors_chain,
                                             frameset_from_result)
    from molbuilder.projects import projects_root
    from .files import _resolve_within_roots, _writable
    body = request.get_json(silent=True) or {}
    # A KEY THE DOOR DOES NOT TAKE IS REFUSED, never ignored -- a state
    # misspelled would write another state than the one asked.
    said = unknown_keys(body, _WRITE_KEYS + STATE_ASK_KEYS)
    if said:
        return err(said, 400)
    # THE RESULT THE PAGE SHOWS, read in its run by the page's door
    # (`vibration_frames.frameset_from_result`).
    shown = _resolve_within_roots(str(body.get("path") or ""))
    # THE PAIR'S .xyz, WHERE A FILE MAY BE WRITTEN (the files layer's one
    # write-path check).
    out = _writable(_resolve_within_roots(str(body.get("out") or "")))
    # THE MODE AND THE FRAME COUNT AS SENT, each its door's to read -- a
    # number that is no whole one, 1.7 or a truth value, is refused there,
    # never cut to one (`vibration_frames.frameset_from_result`).
    rule = {} if body.get("nodes") is None else {"nodes": body["nodes"]}
    root = projects_root()
    try:
        # THE DIALOG'S STATE, each of its boxes named by its label.
        chain = doors_chain(**{k: body.get(k) for k in STATE_ASK_KEYS},
                            spell=_as_the_dialog_names_it())
        got = frameset_from_result(shown, mode=body.get("mode"), out=out,
                                   chain=chain, **rule)
    except FrameSetError as exc:
        return err(str(exc), 400)
    return jsonify({"ok": True, **got.to_wire(root)})


# ===================================================================== #
# /api/spectra/weights                                                  #
# ===================================================================== #

_WEIGHTS_KEYS = ("path", "stage", "weights")


@bp.route("/api/spectra/weights", methods=["POST"])
def api_spectra_weights():
    """A STAGE'S WEIGHTS, WRITTEN -- *Write weights* (`web/spectra.md`
    § 3.4; `engines/vibration-raman.md` § 3.2, *the weights written*): ``{path,
    stage, weights}`` -- the result the page shows, fenced inside the tree
    (`web-api.md` § 2.1), a stage it shows a weight column for, and the column
    as shown, ``{"<mode>": weight or null}`` -- written to that stage's
    ``raman-order`` whole through the one writer
    (`siesta.vibration_phases.write_stage_weights`), the file a name the files
    layer may write (`files._writable`).  Answers ``{ok, stage, written,
    column}``: the file's absolute path -- whose folder the page announces
    (`web/projects.md` § 2) -- and the stage's column read back
    (`spectra.raman_stages.weights_of`).  Refused (400), in its words: a key
    the door does not take, a stage the result shows no column for -- one that
    lists no mode yet among them -- a mode outside its column's modes, a weight
    the writer refuses."""
    from pathlib import Path
    from molbuilder.calculation import NotACalculation, at
    from molbuilder.persist import unknown_keys
    from molbuilder.runfiles import RAMAN_ORDER_FILE
    from molbuilder.siesta.vibration_phases import write_stage_weights
    from molbuilder.spectra.raman_stages import weights_of
    from .files import _resolve_within_roots, _writable
    body = request.get_json(silent=True) or {}
    said = unknown_keys(body, _WEIGHTS_KEYS)
    if said:
        return err(said, 400)
    path = _resolve_within_roots(str(body.get("path") or ""))
    stage = str(body.get("stage") or "")
    sent = body.get("weights")
    if not isinstance(sent, dict):
        return err("weights is the column as shown: {\"<mode>\": weight "
                   "or null}", 400)
    # THE COLUMN THE PAGE SHOWS, the one door's (`weights_of`): its stage
    # and its modes are what a write may name.
    try:
        calc = at(path)
    except (NotACalculation, FileNotFoundError) as exc:
        return err(str(exc), 400)
    columns = {c["stage"]: c for c in (weights_of(calc, path) or {}).get(
        "stages", [])}
    if stage not in columns or not columns[stage]["modes"]:
        return err(f"{path.name} shows no weight column for stage "
                   f"{stage!r}" + (f": {columns[stage]['said']}"
                                   if stage in columns else ""), 400)
    modes = {int(m["index_1based"]) for m in columns[stage]["modes"]}
    try:
        weights = {int(k): v for k, v in sent.items()}
    except (TypeError, ValueError):
        return err("each weight is named by its mode's number", 400)
    outside = sorted(set(weights) - modes)
    if outside:
        return err(f"mode {outside[0]} is no mode of {stage}'s column", 400)
    stage_dir = calc.home(stage).dir
    _writable(stage_dir / RAMAN_ORDER_FILE)
    try:
        written = write_stage_weights(stage_dir, weights)
    except ValueError as exc:
        return err(str(exc), 400)
    column = next(c for c in weights_of(calc, path)["stages"]
                  if c["stage"] == stage)
    return jsonify({"ok": True, "stage": stage,
                    "written": str(Path(written).resolve()),
                    "column": column})


# ===================================================================== #
# /api/spectra/raman-stages                                             #
# ===================================================================== #

_TABLE_KEYS = ("path", "raman", "activity_share")


@bp.route("/api/spectra/raman-stages", methods=["POST"])
def api_spectra_raman_stages():
    """THE TABLE ACROSS THE STAGES, WRITTEN -- *Write the table*
    (`web/spectra.md` § 3.3; `engines/vibration-raman.md` § 3.1, item 7):
    ``{path, raman, activity_share}`` -- the result the page shows, fenced
    inside the tree (`web-api.md` § 2.1), and the bar's applied laser, width
    and share, read as the load reads them -- the table `raman_stages_of`
    composes for that result from the runs as they stand now, of the
    calculation opened once (A16), written to ``<label>.raman-stages.json`` by
    the one writer (`spectra.raman_stages.write_raman_stages`), the file a name
    the files layer may write (`files._writable`).  Answers ``{ok, written}``,
    the file's absolute path -- whose folder the page announces
    (`web/projects.md` § 2).  Refused (400), in its words: a key the door does
    not take, a laser or share its reader refuses, a result the table does not
    merge."""
    from pathlib import Path
    from molbuilder.calculation import NotACalculation, at
    from molbuilder.persist import unknown_keys
    from molbuilder.spectra import raman as _raman
    from molbuilder.spectra.activity import read_share
    from molbuilder.spectra.raman_stages import (raman_stages_of,
                                                 raman_stages_path,
                                                 write_raman_stages)
    from .files import _resolve_within_roots, _writable
    body = request.get_json(silent=True) or {}
    said = unknown_keys(body, _TABLE_KEYS)
    if said:
        return err(said, 400)
    path = _resolve_within_roots(str(body.get("path") or ""))
    try:
        asked = _raman.read_ask(body.get("raman") or {})
        share = read_share(body.get("activity_share"))
        calc = at(path)
        table = raman_stages_of(calc, path, activity_share=share, **asked)
    except (NotACalculation, FileNotFoundError, ValueError, OSError) as exc:
        return err(str(exc), 400)
    if table is None:
        return err(f"{path.name} is read alone -- no table across the "
                   f"stages to write", 400)
    _writable(raman_stages_path(calc))
    written = write_raman_stages(calc, table)
    return jsonify({"ok": True, "written": str(Path(written).resolve())})


# ===================================================================== #
# /api/spectra/sweep                                                    #
# ===================================================================== #


@bp.route("/api/spectra/sweep", methods=["GET"])
def api_spectra_sweep():
    """A SIESTA VIBRATION'S DISPLACEMENT SWEEP -- the ``<label>.fc-sweep.json``
    ``?path=`` names, fenced inside the tree (`web-api.md` § 2.1) -- read
    through its reader, the registry's ``fc-sweep-json``
    (`parse/sidecars/fc_sweep.py`), the record the Results tab's sweep page
    draws (`web/results.md` § 0.2): ``{ok, record}``, each row of a stage
    without a result -- ``pending``, ``failed`` -- served with its
    ``words``, the record's printed table's (`displacement_sweep.row_words`,
    `engines/vibration.md` § 5.9), and each stage whose run is not
    *complete* with its run's state said beside it, ``its_run_words``, by
    the one wording (`job.its_run_words`) -- each the page shows.  A record of any
    version is read by key, what its reader says of it on the answer
    (`job-contracts.md` § 6.1b); one that does not read is its reader's
    refusal, said at the edge as every file's is -- a 400 in its words,
    its way on among them (§ 6.1); a file that is no sweep's record, 400;
    a path outside the tree, 400; nothing there, 404."""
    from molbuilder.parse.dirs.job import its_run_words
    from molbuilder.parse.sidecars.fc_sweep import FcSweepRecordFileParser
    from molbuilder.spectra.displacement_sweep import row_words
    from .files import _existing, _resolve_within_roots
    path = _existing(_resolve_within_roots(
        str(request.args.get("path") or "")), "file")
    if not FcSweepRecordFileParser.can_parse(path):
        return err(f"{path.name} is no displacement sweep's record", 400)
    record = FcSweepRecordFileParser.parse(path).payload
    for row in record["pending"] + record["failed"]:
        row["words"] = row_words(row)
    for row in record["stages"]:
        if row.get("state") is not None:
            row["its_run_words"] = its_run_words(row["state"],
                                                 row.get("detail"))
    return jsonify({"ok": True, "record": record})


# ===================================================================== #
# Helpers                                                               #
# ===================================================================== #


def _err_load(exc: SpectraJsonError):
    """Map a parser exception class to the HTTP response shape.

    Returns (Flask response, status_code) -- the dispatcher decides
    HTTP code based on exception type so the UI can decide how to
    react without parsing the message string.  A result of another
    version is read by key (`execution/job-contracts.md` § 6.1b); one below
    the floor, or stating no version, is its reader's refusal in its words,
    its way on among them -- the catch-all's 400.
    """
    if isinstance(exc, SpectraJsonNotFoundError):
        return err(str(exc), 404, kind="not_found")
    if isinstance(exc, SpectraJsonMalformedError):
        return err(str(exc), 400, kind="malformed")
    if isinstance(exc, SpectraJsonFieldError):
        return err(str(exc), 400, kind="field")
    # Generic SpectraJsonError catch-all.
    return err(str(exc), 400, kind="parse_error")


__all__ = ["bp"]
