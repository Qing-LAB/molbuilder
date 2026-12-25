"""Structure + sidecar codec (``StructureCodec``).

MODULE: the standalone L2 codec for the ``<stem>.xyz`` (coordinates) +
``<stem>.molstruct.json`` (labels/annotations) file pair.  It owns FOUR things
nothing else in the system may hold a second copy of:

  1. the PAIRING RULE -- how the sidecar's name follows the geometry's;
  2. the FORMAT CHOICE -- plain ``.xyz``, a block per frame the structure holds,
     decided by the count and never asked as a separate question;
  3. the SIDECAR ENVELOPE -- ``schema_version``, the ``geometry_hash`` pinning
     it to its geometry (made on every write, compared on every read of a
     pair that states one -- structure-molstruct.md § 3), and the one
     serialisation
     (``molstruct.dumps``);
  4. the INVARIANTS -- every pair it writes has its sidecar, both-or-neither
     atomicity on write, and is in the user order, an engine's record alone
     excepted (``write(..., engine_record=True)``, model/atom-index.md § 4).
     NOT a periodicity gate on read: reading does not judge
     (structure-periodicity.md § 8.2, 2026-08-03).

SHAPE: one generator, and one adapter per destination.  :meth:`StructureCodec.pair`
is the generator; :meth:`~StructureCodec.write` puts it on disk,
:meth:`~StructureCodec.files` hands it over as bytes WITH THE NAMES THEY BELONG
UNDER, and :meth:`~StructureCodec.load` brings it back -- a file's text read by
:meth:`~StructureCodec.read_document`, the one parse a text with no file gets too.

THE RULE (model/structure.md § 2.4): *every structure-to-bytes translation goes
through this codec, and every adapter has exactly one door.*  An adapter with no
door is either RETIRED or UNBUILT, and those have opposite fixes -- which is why
the question gets asked rather than answered by counting callers.

USED BY: ``/api/structure/save`` -> ``write`` · ``/api/structure/export`` ->
``files`` · ``/api/build/load`` -> ``load`` (web/blueprints/build.py) · and
the task hand-over doors -> ``files``/``write`` · the PySCF script, from
inside its run -> ``write_moved`` (imported from ``mb_pyscf.pyz``) · the parse
registry's structure readers -> ``load`` (``parse/coords``) · the load
door's text, a paste or the demo's samples
(``web/blueprints/build._structure_from_text``) -> ``read_document`` · a cited pair against a calculation's record of it --
the transport composition (``transport.compose``), which refuses on it,
and says it on the frame-set card (``compose.pair_changed_said``) ->
:func:`pair_files_changed`.

Layer: L2 — reuses `structure` (L1) + the `sidecars.molstruct` write/read stack.
"""
from __future__ import annotations


import os
from pathlib import Path
from typing import List, NamedTuple, Optional, Sequence, Tuple

# TWO WAYS, because this module travels: the PySCF script writes every
# geometry it saves through it (`write_moved`), imported from `mb_pyscf.pyz`
# beside the job (`runwrap.members`), where the package is not
# installed.  What that call reaches imports only the standard library and
# numpy; the rest of the codec reads through the package.
try:                                        # inside molbuilder
    from .atom_permutation import LISTED_NOT_STATED, MAP_KEY, AtomIndexMap
    from .structure import (REMAPPED_NOT_EDITED, Structure, atom_count_in,
                            xyz_document)
    from .sidecars import molstruct
    from .structure_pair import GeometryChangedError
    from .persist import release, sha256_of, stage_bytes, text_of
    from . import runrecord as _runrecord
    from .runfiles import PAIRED_SUFFIX, paired_geometry_of
except ImportError:                         # beside a job, in mb_pyscf.pyz
    from atom_permutation import (  # type: ignore[no-redef]
        LISTED_NOT_STATED, MAP_KEY, AtomIndexMap)
    from structure import (  # type: ignore[no-redef]
        REMAPPED_NOT_EDITED, Structure, atom_count_in, xyz_document)
    import molstruct
    from structure_pair import GeometryChangedError
    from persist import (  # type: ignore[no-redef]
        release, sha256_of, stage_bytes, text_of)
    import runrecord as _runrecord  # type: ignore[no-redef]
    from runfiles import (  # type: ignore[no-redef]
        PAIRED_SUFFIX, paired_geometry_of)


class StructurePair(NamedTuple):
    """What a Structure looks like outside memory: the coordinate document --
    plain XYZ, a block per frame -- and the sidecar payload beside it.

    ONE shape for every consumer -- disk, bytes, wire -- so "what does this
    structure look like when it leaves" has one answer instead of one per caller.
    The name it belongs under is the codec's (:meth:`StructureCodec.named`).
    """
    document: str
    sidecar: dict


def lone_xyz_said(name: str, text: str) -> str:
    """What reading a LONE ``.xyz`` says to a person (``model/structure.md``
    § 2.3): atoms and coordinates only, and the comment line it did not read as
    metadata, quoted whole.  ``name`` is what the person knows it by -- the
    file's name, or the filename a pasted text came with -- and ``text`` its
    content.  One sentence for every door that opens one: the codec's read,
    and the load route's text.  Its comment line is the one `from_xyz` takes,
    the document read from its first line that is not blank
    (:func:`structure.xyz_document`)."""
    lines = xyz_document(text).splitlines()
    comment = lines[1].strip() if len(lines) > 1 else ""
    return (f"{name} has no .molstruct.json beside it, so only its atoms and "
            f"coordinates were read -- no cell, no labels"
            + (f"; its comment line was not read as metadata: «{comment}»"
               if comment else "")
            + ".  Set what you meant on the Molbuilder tab, its Cell and "
            "Metadata pages; saving there writes it to the .molstruct.json.")


def geometry_changed_fact(name: str) -> str:
    """The fact alone of a pair whose sidecar's geometry hash is not the
    file's (``structure-molstruct.md`` § 3) -- what a door that names its
    own way on says before it (the composed junction,
    `transport.compose.recorded_junction`)."""
    return (f"{name}'s atoms or cell are not the ones its .molstruct.json was "
            f"saved with -- the file changed after the pair was written, so "
            f"its labels and cell may sit on the wrong atoms")


def _geometry_changed_said(name: str) -> str:
    """What the read says of such a pair (:func:`geometry_changed_fact`) --
    the refusal of a door that builds from it, and the notice of the
    browser's load door -- with the way on, one sentence."""
    return (f"{geometry_changed_fact(name)}.  Open it on the Molbuilder tab, "
            f"check its labels and cell, and save it there: that writes the "
            f"pair anew.")


#: WHAT A READ SAYS TO A PERSON, each by its name and at its level -- the
#: notices a read gives in ``said_out`` (:meth:`StructureCodec.load`), and
#: every door that says one of them asks :func:`read_notice`: a lone file,
#: atoms and coordinates only (``model/structure.md`` § 2.3); a pair whose
#: geometry changed (``structure-molstruct.md`` § 3); a run whose order
#: nothing states (``model/atom-index.md`` § 4.2, I9); a structure put back in
#: the user order (I1, I8); a pair that states no atom order, read as listed by
#: user index (`model/atom-index.md` § 5.2, F4) -- which refuses nothing.
LONE_FILE = "structure.lone_file"
GEOMETRY_CHANGED = "structure.geometry_changed"
ORDER_UNSTATED = "structure.order_unstated"
RESTORED = "structure.restored"
ORDER_NOT_STATED = "structure.order_not_stated"
_READ_NOTICES = {LONE_FILE: "info", GEOMETRY_CHANGED: "warn",
                ORDER_UNSTATED: "warn", RESTORED: "info",
                ORDER_NOT_STATED: "warn"}


def _order_not_stated_said(name: str, why: str) -> str:
    """What a read says of a pair whose map states ``not_stated``, and
    ``why`` (`model/atom-index.md` § 5.2, F4)."""
    known = (f"{name} states its atom order is not known -- {why}: read in "
             f"the order listed.")
    return (f"{known} If that is the order you built it in, saving it again "
            f"on the Molbuilder tab records it; a calculation described from "
            f"it is then described again from the saved pair.")


#: WHY A PAIR SAVED FROM A VIEW OF A RUN WHOSE ORDER NOTHING STATES IS
#: `not_stated` (`model/atom-index.md` § 5.2, F4) -- its map's own sentence.
_VIEW_ORDER_UNSTATED_WHY = (
    "saved from a view of a run whose order nothing states -- its deck "
    "written before 2026-10-14: its atoms may be listed by engine index")


def pair_atom_index_map(geometry: Path, payload: dict) -> AtomIndexMap:
    """WHAT A PAIR STATES OF ITS ATOMS' ORDER (`model/atom-index.md` § 5.2, F4)
    -- the one answer for the codec's read, `atom_index` and prep: its
    sidecar's own map, read and checked by the sidecar's reader -- one written
    before version 15 has it worked out there by its family's row
    (`sidecars.molstruct.FAMILY`) -- and one that states ``not_stated`` read as
    listed by user index, F4's warning its words."""
    n = atom_count_in(payload)
    atoms = AtomIndexMap.from_dict(payload[MAP_KEY], n_atoms=n)
    if atoms.listed_by == LISTED_NOT_STATED:
        atoms = AtomIndexMap.assumed_user(
            n, _order_not_stated_said(geometry.name, atoms.said))
    return atoms


def pair_files_changed(path, pinned) -> List[str]:
    """THE PAIR'S FILES NOT AS PINNED: the names of the pair at ``path``'s
    two files -- its ``.xyz`` and its sidecar -- whose bytes are not those
    ``pinned`` (``{file name: sha256}``, a calculation's record of them)
    states: changed since, gone, or never pinned.  The one comparison every
    reader of a cited pair against its record asks -- a transport
    calculation's composition, which refuses on it, and says it on the
    frame-set card (`engines/transport.md` § 3.1, `engines/transport-tab.md`
    § 2)."""
    pinned = dict(pinned or {})
    changed: List[str] = []
    for f in (Path(path), molstruct.sidecar_path_for(Path(path))):
        try:
            same = pinned.get(f.name) == sha256_of(f)
        except OSError:
            same = False
        if not same:
            changed.append(f.name)
    return changed


#: THE ENGINE RECORD'S WORDS in its `.xyz` comment line, after the title
#: (`model/atom-index.md` § 5.5, the files table): said for a tool that reads
#: the `.xyz` alone, and never part of the title -- a structure restored from
#: the record carries its title, not these words, into a file in the user
#: order.
_ENGINE_RECORD_SAYS = " atoms listed by engine index ("


def _engine_record_comment(title: str, words: str, sidecar_name: str) -> str:
    """An engine record's `.xyz` comment line: its ``title``, then which
    index its atoms are listed by, in ``words``, and where each atom's user
    index is -- the one spelling :func:`_title_of_comment` takes back off."""
    title = (title or "").strip()
    return ((title + " --") if title else "--") + (
        f"{_ENGINE_RECORD_SAYS}{words}); each atom's user index is in "
        f"{sidecar_name}")


def _title_of_comment(line: str) -> str:
    """A `.xyz` comment line's title -- the line without an engine record's
    words (:func:`_engine_record_comment`)."""
    at = (line or "").find(" --" + _ENGINE_RECORD_SAYS)
    if at < 0 and (line or "").startswith("--" + _ENGINE_RECORD_SAYS):
        at = 0
    return line if at < 0 else line[:at]


def read_notice(where: str, message: str):
    """The notice ``where`` (one of :data:`_READ_NOTICES`) saying
    ``message``, at its level -- an ``issues.Issue``."""
    from .issues import Issue
    return Issue(_READ_NOTICES[where], message, where)


class StructureCodec:
    """``.xyz`` + ``.molstruct.json`` ⇄ :class:`~molbuilder.structure.Structure`."""

    #: THE ONE EXTENSION THIS CODEC WRITES -- the one a sidecar pairs with
    #: (`runfiles.PAIRED_SUFFIX`).  One frame or four hundred, the file is
    #: plain XYZ under ``.xyz``, a block per frame; a ``.pdb`` is read,
    #: never written (`model/structure.md` § 2.4).
    _GEOMETRY_SUFFIX = PAIRED_SUFFIX

    #: Extensions RECOGNISED on a target so they are replaced rather than
    #: appended to (:meth:`named`).  ``.extxyz`` and ``.pdb`` are here because
    #: they are names a caller might hand us, NOT ones we produce:
    #: ``named("run.extxyz")`` is ``run.xyz``, and a ``.pdb`` loaded and
    #: saved is offered its ``<stem>.xyz`` (:meth:`refused_name`).  Anything else keeps its whole name and
    #: gets the suffix appended, so ``run.v2`` becomes ``run.v2.xyz`` rather
    #: than losing the ``.v2`` a bare ``with_suffix`` would have eaten.
    _REPLACEABLE_SUFFIXES = molstruct.GEOMETRY_SUFFIXES + (".extxyz",)

    # ---- load durable -> working Structure --------------------------- #
    @classmethod
    def geometry_of(cls, path) -> Structure:
        """A FILE'S GEOMETRY ALONE: its text decoded as :meth:`load` decodes
        it (`persist.text_of`) and read by the reader its name names
        (:meth:`read_document`) -- atoms and coordinates, no sidecar
        applied.  The read of a job that continues from the geometry its
        previous start kept, which takes its labels from its own deck and
        no decision on the pair (`engines/pyscf.md` § 3)."""
        p = Path(path)
        return cls.read_document(text_of(p.read_bytes()), cls._format_named(p))

    @staticmethod
    def read_document(text: str, fmt: str) -> Structure:
        """A GEOMETRY DOCUMENT READ, the one parse this door gives a text
        (`model/structure.md` § 2.3): ``fmt`` -- :meth:`_format_named` of a
        file's name, :meth:`format_of_text` of a text -- picks the reader; every frame it holds; its title the comment line
        without an engine record's words about its order
        (:func:`_title_of_comment`, `model/atom-index.md` § 5).  Atoms only:
        what a sidecar states is :meth:`load`'s, which reads a file's text with
        this and applies its sidecar.  A text that does not read raises its
        reader's error."""
        if fmt == "pdb":
            return Structure.from_pdb(text)
        struct = Structure.from_xyz(text)
        struct.title = _title_of_comment(struct.title)
        return struct

    def load(self, source_path, *,
             frame: "int | None" = None,
             frames: bool = False,
             said_out: "list | None" = None,
             opened: "tuple | frozenset" = (),
             in_user_order: bool = False,
             a_copy: bool = False) -> Structure:
        """Read the pair back into a Structure.

        ``a_copy``: the read of a door that copies the file for a
        calculation without the person's save (`describe`'s source pair) --
        a pair that states no atom order comes back marked
        ``order_unstated``, so the copy says ``not_stated`` too; a person's
        own save from an editor records the user index (`model/atom-index.md`
        § 5.2, F4: nothing molbuilder writes claims what it does not know).

        WHICH FRAME (``model/structure.md`` § 2.3, *Which frame*): the pair is
        read whole and its sidecar applied to the whole set, then the answer is
        frame 0 -- what every caller has always had -- or frame ``frame``, or,
        with ``frames=True``, the whole set (:meth:`frame_choice`).  A
        one-frame file answers the same for all three.

        ``said_out``: a caller that passes a list gets what the read says to a
        person about this file, each a notice at its level
        (:func:`read_notice`) -- a LONE ``.xyz`` (no sidecar, not an engine's
        own file in one of our runs) is atoms and coordinates only, and its
        comment line is quoted, never read as metadata (``model/structure.md``
        § 2.3), :data:`LONE_FILE`.  Every door that opens a file for a person
        says it.

        TWO STATES ARE REFUSED, and a door that only shows the structure
        names them in ``opened`` to open it instead, said in ``said_out``:
        THE PIN COMPARED (``structure-molstruct.md`` § 3) -- a sidecar whose
        geometry hash is not the file's, its atoms or cell changed after the
        pair was written, :class:`structure_pair.GeometryChangedError`,
        :data:`GEOMETRY_CHANGED`; and AN ENGINE'S OWN FILE OF A
        RUN WHOSE ORDER NOTHING STATES -- its deck written before the order
        was recorded, for a kind that reorders (``model/atom-index.md`` § 4.2,
        I9) -- :class:`runs.OrderUnstated`, :data:`ORDER_UNSTATED`.

        ``in_user_order``: the read of an editor, a calculation's structure
        or a citation (I1, I3, I8) -- a structure in an engine's order is
        put back in the user order (``Structure.in_user_order``; an engine's own file
        through its run's view, ``runs.RunView.in_user_order``), said
        (:data:`RESTORED`) to a caller that passes ``said_out``; one whose
        order nothing states cannot be, and is refused -- and asking to
        open it as well is refused, the two contradicting each other.
        """
        src = Path(source_path)
        # Parse the SOURCE in ITS OWN format (dispatch on the extension) -- the
        # file picker accepts .xyz AND .pdb, and each needs its own parser: a
        # .pdb read as XYZ chokes on its "HEADER ..." first line.  An unknown
        # extension is an EXPLICIT error, not a silent from_xyz attempt.
        suffix = src.suffix.lower()
        if suffix not in molstruct.GEOMETRY_SUFFIXES:
            raise ValueError(
                f"StructureCodec.load: unsupported structure format "
                f"{src.suffix!r} for {src.name!r}; expected .xyz or .pdb")
        # THE FILE IS READ HERE, because this is the door that takes a path.
        # The readers below take text and nothing else (`structure.py`
        # ``_require_text``), so there is one place a structure file is opened
        # and it is the same place the sidecar is picked up.
        #
        # THE ONE DECODE of what molbuilder reads (`persist.text_of`): an
        # optional UTF-8 BOM read past, never the platform locale's guess,
        # which mojibakes any non-ASCII in the XYZ comment line or PDB
        # residue names.
        text = text_of(src.read_bytes())
        fmt = self._format_named(src)
        struct = self.read_document(text, fmt)
        if opened and said_out is None:
            raise ValueError("a read that opens what it would refuse says "
                             "so: pass said_out")
        if in_user_order and ORDER_UNSTATED in opened:
            raise ValueError("a read in the user order cannot open a run whose "
                             "order nothing states: nothing can put it in "
                             "the user order")
        restored_said = None
        sidecar_path = molstruct.paired_sidecar(src)
        if sidecar_path is not None:
            payload = molstruct.load(sidecar_path)
            # A PAIR WRITTEN BEFORE ITS GEOMETRY WAS PINNED (before version
            # 13) states none and opens unchecked -- said once, by its
            # family's row (`sidecars.molstruct.FAMILY`,
            # `structure-molstruct.md` § 3).
            if (payload["geometry_hash"] is not None
                    and payload["geometry_hash"] != molstruct.geometry_hash(
                        text, payload["cell"], payload["axis_kind"])):
                if GEOMETRY_CHANGED not in opened:
                    raise GeometryChangedError(
                        _geometry_changed_said(src.name))
                said_out.append(read_notice(GEOMETRY_CHANGED,
                                            _geometry_changed_said(src.name)))
            try:
                molstruct.apply_to_structure(struct, payload)
            except molstruct.MolstructJsonError as exc:
                # THE FILE THAT SAID IT, named (a map against its record) --
                # the refusal's own kind kept (a pairing refusal among them),
                # every one a pair that does not read, marked.
                kind = (type(exc)
                        if isinstance(exc, molstruct.MolstructUnreadable)
                        else molstruct.MolstructUnreadable)
                raise kind(f"{sidecar_path.name}: {exc}") from exc
            # WHAT THE PAIR STATES OF ITS ORDER (`model/atom-index.md` § 5.2,
            # F4): one saved from a view of a run whose order nothing states
            # says so -- read as listed by user index, and said.
            atoms = pair_atom_index_map(src, payload)
            if atoms.listed_by == LISTED_NOT_STATED:
                if said_out is not None:
                    said_out.append(read_notice(ORDER_NOT_STATED, atoms.said))
                if a_copy:
                    struct.order_unstated = True
        elif self._engine_own(src):
            # AN ENGINE'S OWN STRUCTURE FILE -- SIESTA's `<label>.xyz` in a run
            # folder -- has no sidecar, because molbuilder writes every
            # structure as a pair and the engine writes none.  It is read
            # through ITS RUN'S VIEW (`runs.view_of`), as every door that
            # builds a structure from a run reads it: the cell and axis kinds
            # that run's own deck recorded, and the engine's origin, a stated
            # 0 (`model/structure-periodicity.md` § 6.0: *"Every door that
            # makes a structure from an engine's output states it"*); the
            # labels of its deck, and the order record of a reordered run --
            # the file is in its engine's order (`model/atom-index.md` § 4.2,
            # I5); what the run says about itself, whole -- its contract from
            # its deck and its relaxation record from the output a viewer opens
            # in its folder (`runs.openable`; `model/parse.md` § 5b.1), with
            # the record history its structure starts with -- the one read of
            # the run's record a person's view of this file carries.
            from .runs import openable, run_of, view_of
            run = run_of(src)
            output, _trail = openable(run.folder)
            view = view_of(run, output=output, n_atoms=struct.n_atoms)
            if in_user_order:
                # AN EDITOR'S OR A BUILDER'S READ crosses back through the
                # run's view, refused when nothing states its order (I9).
                struct, restored_said = view.in_user_order(struct, src.name)
            else:
                if view.order_unstated:
                    if ORDER_UNSTATED not in opened:
                        view.declared.require_order()
                    said_out.append(read_notice(ORDER_UNSTATED,
                                                view.order_unstated))
                struct = view.onto(struct)
        elif fmt == "xyz" and said_out is not None:
            # A LONE FILE: nothing molbuilder knows states its metadata, so it
            # is what `from_xyz` read -- atoms and coordinates -- and the read
            # says so, quoting the comment line it did not read as metadata
            # (`model/structure.md` § 2.3).
            said_out.append(read_notice(LONE_FILE,
                                        lone_xyz_said(src.name, text)))
        if in_user_order and restored_said is None:
            # A PAIR IN AN ENGINE'S ORDER -- an engine's record -- crosses
            # back too (`model/atom-index.md` § 4.2, I1, I8).
            struct, restored_said = struct.in_user_order(src.name)
        if restored_said is not None and said_out is not None:
            # SAID to a door that tells a person what it read; a builder
            # reading a structure that is in the user order by design (I1)
            # passes no list, and its restore is a guard.
            said_out.append(read_notice(RESTORED, restored_said))
        # READING DOES NOT JUDGE (structure-periodicity.md § 8.2, decided
        # 2026-08-03).  A file whose sidecar holds an unusable box -- a box
        # with no volume, a periodic axis with no lattice -- OPENS, and what
        # is wrong with it is reported by whoever hands the structure on.
        #
        # Raising here would make such a file unopenable and therefore
        # UNFIXABLE: the Cell page is the one place the box can be corrected,
        # and it cannot be reached without the structure on screen.
        #
        # NOTHING IS LEFT UNGUARDED BY THIS.  What must not happen is a
        # CALCULATION built on an impossible box, and that is refused where it
        # belongs: `validate()` reports a box with no volume as an ERROR, and
        # every deck runs `report(validate(...))` before writing anything
        # (`script_emit.render_deck`).  So the box is stopped at
        # every door that would ACT on it, and at none that would merely show it.
        return self.frame_choice(struct, frame=frame, frames=frames)

    @staticmethod
    def frame_choice(struct: Structure, *, frame: "int | None" = None,
                     frames: bool = False) -> Structure:
        """THE rule for which frame a read answers with, for every door
        that reads a structure -- this codec's :meth:`load` and
        ``/api/build/load``: frame 0 unless asked (*"keep the default
        reading, just take frame zero"*, user 2026-10-09), frame ``frame`` --
        0-based, refused outside the set naming its count -- or with
        ``frames`` the whole set."""
        if frames and frame is not None:
            raise ValueError("ask for one frame or for the whole set, not "
                             "both")
        if frames:
            return struct
        return struct.frame_at(0 if frame is None else frame)

    @staticmethod
    def _engine_own(src: Path) -> bool:
        """Is ``src`` an engine's own structure file in one of our runs --
        the one sidecar-less file whose frame has a known source, that run's
        own deck (``model/structure.md`` § 2.4)?"""
        from .runs import about, run_of
        return run_of(src) is not None and not about(src)["ours"]

    # ---- THE ONE GENERATOR: a Structure -> the pair --------------------- #
    def pair(self, struct: Structure) -> "StructurePair":
        """A Structure as the two things that represent it: the coordinate
        document, and the sidecar payload beside it.

        A PAIR IS IN THE USER ORDER (`model/atom-index.md` § 4.2, I1): a
        remapped structure is refused, naming :meth:`Structure.restored`.  An
        engine's own record in its order has one door, :meth:`write`'s
        ``engine_record``.

        THE ONE PLACE either is produced.  :meth:`write` puts this on disk and
        :meth:`files` hands it over as named bytes (which is what the export
        route returns) -- so a structure saved to a project and the same
        structure downloaded cannot differ.

        THE SIDECAR IS ALWAYS PART OF IT, a plain molecule's with nothing to
        say included: it carries the pin, the geometry hash made over this
        document (``structure-molstruct.md`` § 3), which :meth:`load` compares.
        """
        # PLAIN XYZ, A BLOCK PER FRAME the structure holds (`model/structure.md`
        # § 2.2e), each comment line the title and nothing else: the comment
        # line is never metadata (§ 2.3), so the cell has one home, the
        # sidecar, and nothing here writes a second copy of it.
        #
        # THE SIDECAR IS BUILT ONCE.  The labels and the cell are the
        # structure's shared identity -- the same for frame 0 and frame 400 --
        # so there is one .json beside a frame set, not one per frame.  Its
        # geometry hash pins it to the document actually written.
        if struct.atom_order is not None:
            raise ValueError(f"a structure file is written in the user order: "
                             f"{REMAPPED_NOT_EDITED}")
        # THE USER'S STRUCTURE, given to no engine (`model/atom-index.md`
        # § 5.2, F2): listed by user index, the user column alone -- or, from a
        # view of a run whose order nothing states, `not_stated` (F4: nothing
        # molbuilder writes claims what it does not know).
        atoms = (AtomIndexMap.assumed_user(struct.n_atoms,
                                           _VIEW_ORDER_UNSTATED_WHY)
                 if struct.order_unstated
                 else AtomIndexMap.of_user_structure(struct.n_atoms))
        return self._pair(struct, atoms=atoms)

    def _pair(self, struct: Structure, *, atoms,
              comment: str = "") -> "StructurePair":
        """:meth:`pair`'s generator, in whatever order the structure is in --
        reached past the order's refusal by :meth:`write`'s ``engine_record``
        alone; ``atoms``, the atom index map the sidecar states, the door's
        (`model/atom-index.md` § 5.2, F2), and ``comment`` the xyz's comment
        line where the door says one."""
        document = struct.to_xyz(comment=comment)
        meta = struct.metadata_to_dict()
        # The REAL identity columns ride the sidecar (schema 8, 2026-08-20):
        # additive "extra" -- an xyz-born structure's synthesized placeholders
        # come back empty here and the sidecar is unchanged; a PDB-born
        # residue identity stops being erased by a save.
        identity = struct.identity_to_dict()
        payload = molstruct.to_dict(
            meta,
            identity       = identity,
            n_atoms_total  = struct.n_atoms,
            n_frames_total = struct.n_frames,
            geometry_hash  = molstruct.geometry_hash(
                document, meta["cell"], meta["axis_kind"]),
            info           = dict(struct.info) if struct.info else None,
            created_at     = _runrecord.stamp(),
            written_by     = release(),
            atom_index_map = atoms.to_dict(),
        )
        return StructurePair(document=document, sidecar=payload)

    @staticmethod
    def _format_named(target) -> str:
        """The container a file's name names, which the read door reads it
        as: ``pdb`` for a ``.pdb``, ``xyz`` for every other name
        (``model/structure.md`` § 2.4, *the format choice*).  :meth:`write`
        writes a ``.xyz`` alone (:meth:`refused_name`), so whatever it writes
        is read back by the XYZ reader."""
        return "pdb" if Path(target).suffix.lower() == ".pdb" else "xyz"

    @classmethod
    def format_of_text(cls, text: str, name: str = "") -> str:
        """The container a text holds: the one its ``name`` names when it
        names a structure file (:meth:`_format_named`) -- a picked file's;
        else, a text with no such name, pasted or piped in, by the
        format's own first-line rule: an XYZ's first non-blank line is its
        atom count, a positive integer; anything else is a PDB, whose header
        lines can push its first atom far into the file -- the first line
        :func:`structure.xyz_document` reads from.  A text misjudged fails in
        its reader, which says it could not parse."""
        if molstruct.is_geometry(name):
            return cls._format_named(name)
        for line in xyz_document(text).splitlines()[:1]:
            try:
                return "xyz" if int(line.strip()) > 0 else "pdb"
            except ValueError:
                return "pdb"
        return "pdb"

    @classmethod
    def named(cls, target) -> Path:
        """THE NAME A STRUCTURE IS WRITTEN UNDER, for ``target`` -- the one
        geometry molbuilder writes, ``<stem>.xyz`` (:data:`_GEOMETRY_SUFFIX`):
        a sidecar's name, the geometry it pairs with (``x.molstruct.json``
        -> ``x.xyz``, `molstruct.is_sidecar`; the name read backwards by
        `runfiles.paired_geometry_of`); a recognised extension
        replaced, any other kept and the ``.xyz`` appended."""
        target = Path(target)
        if molstruct.is_sidecar(target):
            return target.with_name(paired_geometry_of(target.name))
        if target.suffix.lower() in cls._REPLACEABLE_SUFFIXES:
            return target.with_suffix(cls._GEOMETRY_SUFFIX)
        return target.with_name(target.name + cls._GEOMETRY_SUFFIX)

    @classmethod
    def refused_name(cls, target) -> Optional[str]:
        """WHY :meth:`write` REFUSES ``target``, or ``None``: molbuilder
        writes a structure as a ``.xyz`` with its sidecar, the one geometry
        a sidecar pairs with (`molstruct.is_paired`) -- a ``.pdb`` is read,
        never written, and a name no reader opens is no structure file.
        Asked by :meth:`write`, and by a door that asks before writing (the
        structure save, before its overwrite question)."""
        target = Path(target)
        if molstruct.is_paired(target):
            return None
        return (f"{target.name}: molbuilder writes a structure as a .xyz with "
                f"its sidecar, and reads a .pdb without ever writing one.  "
                f"Name it {cls.named(target).name}.")

    # ---- the pair as NAMED bytes: <stem>.xyz + <stem>.molstruct.json -- #
    def files(self, struct: Structure, target) -> List[Tuple[Path, bytes]]:
        """The pair as bytes, WITH THE NAMES THEY BELONG UNDER -- what
        :meth:`write` writes, without writing it, and what the export door
        answers with.

        THE NAME IS THE CODEC'S (:meth:`named`), not the one the caller
        guessed.  Hand this a bare stem and it comes back named correctly; hand
        it a full ``<stem>.xyz`` and the suffix is kept, which is why comparing
        this against :meth:`write` still compares the same paths.

        Contrast :meth:`write`, which does NOT correct the name: a project save
        was given an exact path through a picker with an overwrite gate on it,
        so the bytes go exactly there.  An export was given a stem and nothing
        else.  Different questions (model/structure.md § 2.4).
        """
        target = self.named(target)
        made = self.pair(struct)
        return [(target, made.document.encode("utf-8")),
                (molstruct.sidecar_path_for(target),
                 molstruct.dumps(made.sidecar).encode("utf-8"))]

    @staticmethod
    def fingerprint(files: Sequence[Tuple[Path, bytes]]) -> str:
        """THE PAIR'S FINGERPRINT: a SHA-256 over its two files' bytes, in
        order -- :meth:`files`' answer, or the pair as it lies on disk --
        their stamps masked (`deck_record.without_stamps`, the sidecar's
        ``created_at``).  Every atom, coordinate, label, channel, named value
        and the box are in it, so any edit to the structure changes it.  The
        description records it of the structure a calculation is OF
        (:meth:`source_files`), and every prep compares it
        (`engines/stages.md` § 6.3)."""
        import hashlib

        from .deck_record import without_stamps
        digest = hashlib.sha256()
        for _path, data in files:
            digest.update(without_stamps(data))
        return digest.hexdigest()

    @classmethod
    def fingerprint_on_disk(cls, path) -> str:
        """:meth:`fingerprint` of the pair at ``path`` -- its geometry file
        and the ``.molstruct.json`` beside it, as they lie on disk."""
        geometry = Path(path)
        return cls.fingerprint([(p, p.read_bytes()) for p in (
            geometry, molstruct.sidecar_path_for(geometry))])

    def source_files(self, struct: Structure,
                     label: str) -> List[Tuple[Path, bytes]]:
        """The structure a calculation is OF, as named bytes:
        ``<label>.source.xyz`` and its sidecar -- the catalogue's name
        (`runfiles.WRITTEN`, `job-contracts.md` § 6.3), for :meth:`files` to
        give the format's suffix.  Both writers of a calculation's structure
        ask it: the hand-over and `molbuilder describe`.  Written AS GIVEN, its
        origin's record with it, and prep reads it as written
        (`jobset.rung.structure_for`)."""
        from .runfiles import ROLE_SOURCE, compose
        return self.files(struct, compose(label, ROLE_SOURCE))

    # ---- write the pair to disk, atomically -------------------------- #
    def write(self, struct: Structure, target, *,
              engine_record: bool = False) -> Path:
        """Write ``struct`` to the ``<stem>.xyz`` + ``<stem>.molstruct.json``
        pair on disk and return the geometry path.  THE paired-file door
        (``model/structure.md`` § 2.4): owns the pairing rule + the
        both-or-neither atomicity so no caller re-derives the sidecar path or
        re-implements the write order.

        The target is written VERBATIM -- unlike :meth:`files`, this does not
        correct the suffix, because the caller did not guess it: a save names an
        exact path, chosen through a picker and cleared by an overwrite gate,
        and silently writing somewhere else would make that gate a lie.  A
        target that is not a ``.xyz`` is refused by name (:meth:`refused_name`):
        a ``.pdb`` is read, never written (`model/structure.md` § 2.4).

        Both or neither (:meth:`_write_pair`): both halves rendered, then
        both staged, then both put in place -- a sidecar that cannot be
        written stops the write before anything is on disk.

        ``engine_record``: THE ONE DOOR for an engine's record in its own
        order -- the transport calculation's composed junction, written by
        the composer alone, its order record in the sidecar beside it
        (`model/atom-index.md` § 4).  Every other write is in the user
        order."""
        target = Path(target)
        refused = self.refused_name(target)
        if refused is not None:
            raise ValueError(refused)
        if engine_record:
            # AN ENGINE'S RECORD (`model/atom-index.md` § 5.2, F2): listed by
            # engine index, both columns from its order record -- and its
            # `.xyz` says so in words, for a tool that reads it alone.
            words = (struct.atom_order.words if struct.atom_order is not None
                     else "the sort moved nothing")
            made = self._pair(
                struct,
                atoms=AtomIndexMap.of_engine_record(struct.atom_order,
                                                    struct.n_atoms),
                comment=_engine_record_comment(
                    struct.title, words,
                    molstruct.sidecar_path_for(target).name))
        else:
            made = self.pair(struct)
        return self._write_pair(target, made.document, made.sidecar)

    def write_moved(self, target, elements: Sequence[str], positions,
                    sidecar: dict, *, comment: str) -> Path:
        """The pair for a structure whose atoms MOVED, written where only the
        new coordinates are at hand -- inside a PySCF run, whose script
        imports this codec from ``mb_pyscf.pyz`` (`engines/pyscf.md` § 3) and
        calls this for every geometry it saves.

        ``elements`` and ``positions`` (Å) become the document through
        :meth:`Structure.to_xyz`, the codec's own text, with ``comment`` as
        its comment line.  ``sidecar`` is the payload :meth:`pair` made for
        the structure before it moved -- its labels, cell and periodicity
        are the ones the run was given, never derived a second time -- and
        only its envelope is renewed: ``geometry_hash`` made over the new
        document, ``created_at`` the moment it is written.
        It is always written: it states the engine's origin
        (``engine_offset`` 0), which a document alone cannot.  Written
        through :meth:`write`'s own path: same order, same atomicity.
        """
        document = Structure(elements=list(elements),
                             positions=positions).to_xyz(comment=comment)
        # THE ENVELOPE IS OF THIS WRITE, renewed by the sidecar's codec: the
        # geometry hash made over the document written, with the cell the
        # payload states, and the time it was written -- `pair` stamped the
        # moment the payload was made, which for a run's geometry is render
        # time.
        # A RUN'S OWN PAIR (`model/atom-index.md` § 5.2, F2): listed by engine
        # index -- the user order, which PySCF keeps.
        payload = molstruct.renewed(
            sidecar,
            geometry_hash=molstruct.geometry_hash(
                document, sidecar["cell"], sidecar["axis_kind"]),
            atom_index_map=AtomIndexMap.of_engine_record(
                None, len(elements)).to_dict())
        return self._write_pair(Path(target), document, payload)

    @staticmethod
    def _write_pair(target: Path, document: str, sidecar: dict) -> Path:
        """Both halves to disk as one unit (`model/structure.md` § 2.4).

        BOTH RENDERED FIRST: the sidecar is serialised by its one
        serialiser (`molstruct.dumps`) before anything is written, so one
        that cannot be -- a NaN in ``info`` -- stops the write with the pair
        on disk as it was.  THEN BOTH STAGED by the one atomic writer's
        first half (`persist.stage_bytes`: a unique temp beside each,
        synced), and only then both put in place, the document first, then
        the sidecar: a failure staging either leaves the old pair, and no
        temp file is left behind.  This path runs inside jobs too
        (`write_moved`, the PySCF script's every saved geometry)."""
        target.parent.mkdir(parents=True, exist_ok=True)
        halves = [(target, document),
                  (molstruct.sidecar_path_for(target), molstruct.dumps(sidecar))]
        staged = []
        try:
            for path, text in halves:
                staged.append((stage_bytes(path, text.encode("utf-8"),
                                           sync=True), path))
            for tmp, path in staged:
                os.replace(tmp, path)
        finally:
            for tmp, _path in staged:
                if tmp.exists():
                    tmp.unlink()
        return target


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.atom_permutation",
                "molbuilder.persist",
                "molbuilder.runfiles",
                "molbuilder.runrecord",
                "molbuilder.sidecars.molstruct",
                "molbuilder.structure",
                "molbuilder.structure_pair")
