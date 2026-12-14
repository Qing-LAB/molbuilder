/* MolView — the model's helpers: load a structure in, write it out, and the
 * geometry edits. Plus the one place the server's names become this module's.
 *
 * Contract: docs/web/molview.md § 7.3 (one central file, and helpers it hands
 *           work to), § 11.1 (geometry edits go to the server), § 9.3.
 * Owns:     three jobs, each doing only its own — load, write out, edits — and
 *           the inbound/outbound translation they share.
 * Called by: model.js, the panel (ui.js: the labels offered, and the record
 *           history's key and lines, `recordHistoryOf` / `historyCleared`),
 *           the drawing (render-engine.js: `effectiveCell`) -- and the entry
 *           (index.js), which exports `geometryOf` alone: the
 *           translator's read of a structure, for a page outside MolView
 *           (§ 4). Nothing else here is reachable from outside.
 *
 * THE RULE THAT MAKES THESE HELPERS (§ 7.3): "When the central file builds a
 * helper, it hands over exactly the functions that helper is allowed to call."
 *
 * NEVER (§ 7.3):
 *   - reach out on its own. A helper calls what it was handed and nothing else.
 *   - hold the cell. It is a field of the structure (§ 6.2), so it lives with
 *     the structure and is edited through the one cell door (§ 9.3).
 */
"use strict";


/* ══ The translation — one place, both directions ════════════════════════════
 *
 * § 11.1: "On the way in, the server's payload is normalised into the shapes of
 * § 6.2 — the server's names become this module's names, in one place, so
 * nothing downstream has to know both."
 *
 * § 9.3 says outbound is the same job facing the other way and belongs in the
 * same place. That is why there is no separate door for "the facts a request
 * carries": such a door would not be a second NEED, only a second SHAPE — the
 * same facts renamed and regrouped for the wire — and shaping a payload is a
 * translation.
 *
 * This is NOT where an engine's atom numbering is dealt with. The canonical
 * identity is the 0-based index into the structure, and turning that into a
 * SIESTA or PySCF atom number happens at each engine's input writer, server-side
 * (`molbuilder/engine_atom_index.py`). Nothing that crosses this boundary is
 * ever in an engine's numbering, so there is nothing here to convert.
 */

/* THE FIRST held label's ONE name, the same name the server stores it under.
 *
 * § 6.2 says an atom's facts are its labels and its residue — there is no frozen
 * field — and § 6.6 says a reserved label costs a NAME and nothing else. Both
 * ends hold that: the label arrives in `regions` with every other label and is
 * read as every label is (`getRegions`).
 */
const FROZEN_LABEL = "frozen_atoms";

/* THE SECOND reserved held label, the server's `structure.FROZEN_FOR_SPECTRUM_LABEL`:
 * the atoms a vibration holds beyond `frozen_atoms` -- held by the vibration
 * alone (`model/structure-annotations.md` § 2). One name, here and there. */
const FROZEN_FOR_SPECTRUM_LABEL = "frozen_for_spectrum";


/* THE NAMES OFFERED BEFORE ANYONE HAS USED THEM (`web/molview.md`, *The
 * viewer does hold the SPELLINGS*).
 *
 * A predefined label is a SPELLING, not a meaning. It saves the user retyping
 * the names nearly every device structure uses, because a retyped name is
 * where `L-electrode` and `L-Electrode` become two regions that look like one.
 * MolView assigns none of them and reads meaning into none of them.
 *
 * TWO SOURCES, EACH OWNING ITS OWN: the labels a calculation kind reads -- a
 * transport calculation's leads and regions, each with what it is for --
 * arrive beside every structure the server hands over (the structure answer's
 * `labels`, the kind table's), so a rename happens there, once; these three
 * are MolView's own, offered after them.
 *
 * ONLY THE TWO HELD LABELS ARE DIFFERENT, and they are different because
 * something downstream acts on them: the atoms wearing `frozen_atoms` are held
 * still by every calculation, those wearing `frozen_for_spectrum` by a
 * vibration alone. Those are the ones a user is owed a warning about before
 * tagging atoms with one by accident, and why `offeredLabels` tones them
 * `warn` and `warn-spectrum` -- each its own, since they hold different
 * calculations' atoms -- while the others are told apart by their place in
 * the list. They appear here as the CONSTANTS, never as second literals.
 *
 * NOTHING HERE ENDS IN `#`, AND THAT IS THE POINT. A trailing `#` marks a label
 * MOLBUILDER wrote rather than a person -- today, the signature a generated
 * structure carries, naming the SMILES / sequence / lookup text that built it
 * (`CCO#`, `AG#`). These are the opposite: names offered TO a person to
 * assign by hand, and the name generator takes whatever gets typed into it;
 * with the `#` after it a generated label is never one of them. See
 * `model/structure-annotations.md` § 5.1. */
export const PREDEFINED_LABELS = [
    { name: "interface",
      description: "optional bookkeeping: atoms to find again -- the "
        + "contact atoms (e.g. the two S anchors) -- for a projected-DOS "
        + "analysis. No calculation reads it" },
    { name: FROZEN_LABEL,
      description: "these atoms are held still by every calculation" },
    { name: FROZEN_FOR_SPECTRUM_LABEL,
      description: "these atoms are held still by a vibration alone, with "
        + FROZEN_LABEL + "; a relaxation and a transport calculation leave "
        + "them free" },
];

/* EACH HELD LABEL'S OWN WARNING TONE (`web/molview.md` § 6.6) -- a word,
 * where every other offered name's tone is its place in the list. */
const HELD_TONES = { [FROZEN_LABEL]: "warn",
                     [FROZEN_FOR_SPECTRUM_LABEL]: "warn-spectrum" };

/* EVERY NAME OFFERED, in order -- the kind's labels the structure arrived
 * with (`served`, its `labelsOffered`), then MolView's own -- each `{name,
 * description, tone, served, held}`: `served` true for a calculation kind's;
 * `held` true for `frozen_atoms` and `frozen_for_spectrum`, the two labels
 * that hold atoms in a run, whoever offers them, each with its own warning
 * tone (`warn`, `warn-spectrum`); every other name a tone by its place in the
 * list (1, 2, ...).  A name offered twice keeps its first place.  The one
 * list the chooser, the filter and the chips read. */
export function offeredLabels(served) {
    served = Array.isArray(served) ? served : [];
    const out = [];
    const seen = new Set();
    for (const entry of served.map((e) => ({ ...e, served: true }))
            .concat(PREDEFINED_LABELS.map((e) => ({ ...e, served: false })))) {
        if (seen.has(entry.name)) continue;
        seen.add(entry.name);
        const held = entry.name in HELD_TONES;
        out.push({ name: entry.name, description: entry.description || "",
                   served: entry.served, held,
                   tone: held ? HELD_TONES[entry.name]
                              : out.filter((e) => !e.held).length + 1 });
    }
    return out;
}


/* A carried value, deep-copied, so the model never shares an object with
 * the answer it came from or the request it goes out in. */
function clone(v) {
    return v == null ? null : JSON.parse(JSON.stringify(v));
}

/* THE METADATA KEYS THIS MODULE HOLDS IN SHAPES OF ITS OWN (§ 6.2): the
 * labels, folded onto the atoms (`regions`); each channel's two halves
 * (`annotations`); the named values and each frame's (`customized`); and the
 * box keys, inside the periodicity block.  EVERY OTHER KEY of the structure's
 * metadata -- today its order record, `atom_order` (`model/overview.md`
 * § 2.2a) -- rides whole in `otherMetadata`, carried and never opened, so a
 * key the server adds reaches every road with no edit here.  The one list
 * both translators read. */
/* The box half of that list: Python's `structure._BOX_FIELDS`, the keys of the
 * structure's metadata that make its box.  A box key the server adds and this
 * list does not name is carried whole in `otherMetadata` -- never dropped --
 * and reaches the Cell page when it is named here. */
const BOX_METADATA_KEYS = ["cell", "engine_offset", "offset_by",
                           "axis_kind", "vacuum"];
const SHAPED_METADATA_KEYS = ["regions", "annotations", "customized",
                              ...BOX_METADATA_KEYS];

/* A STRUCTURE'S ATOMS AS THE SERVER STATES THEM -- `{elements, positions}`,
 * its elements and its frame-0 positions, copies; `null` for none -- read by
 * the translator's one read (`structureFromServer`), so frame 0 is the frame
 * the viewer installs.  For a page outside MolView that draws atoms with no
 * viewer of its own -- the Results tab's vibration view (`web/molview.md`
 * § 4; `model/structure.md` § 0.1): no page names a field of the server's
 * structure. */
export function geometryOf(structure) {
    const read = structureFromServer({ structure: structure });
    if (!read) return null;
    return { elements: read.structure.elements.slice(),
             positions: read.coordinates.frames[0].map(
                 (p) => [p[0], p[1], p[2]]) };
}

/**
 * The server's structure payload, in the shapes of § 6.2.
 *
 * Returns `{structure, coordinates}` — or null, because with nothing loaded a
 * read must return NOTHING rather than an empty structure (§ 9.3): "there is
 * nothing here" and "here is a structure with no atoms" are different answers.
 */
export function structureFromServer(payload) {
    /* THE STRUCTURE, ONCE (`web-api.md` § 1; the user, 2026-11-10: *one
     * shape, sent once*): the structure's own dict -- its atoms, their
     * identity columns, its metadata, a frame set's `frames` in place of
     * `positions` (`model/structure.md` § 2.1, § 2.2e) -- beside what the
     * server works out about it that the dict does not carry
     * (`resolved_box`, `atom_order_said`).  An answer with no structure is
     * nothing (§ 9.3); one with no atoms is a structure with no atoms, and
     * that is the caller's business -- the module carries what it is given
     * (§ 6.2), and a viewer holding one is not stuck: an install can be
     * enforced (§ 9.4). */
    const env = (payload && payload.structure
                 && typeof payload.structure === "object")
        ? payload.structure : null;
    if (!env || !Array.isArray(env.elements)) return null;
    const n = env.elements.length;
    const meta = (env.metadata && typeof env.metadata === "object")
        ? env.metadata : {};

    /* THE IDENTITY COLUMNS, folded onto each atom so one read of the
     * structure holds everything (§ 9.3): full-length, or `[]` for absent
     * (`web-api.md` § 1). */
    const column = (name) => (Array.isArray(env[name])
        && env[name].length === n) ? env[name] : null;
    const residueNames = column("residue_names");
    const atomNames    = column("atom_names");
    const residueIds   = column("residue_ids");
    const chainIds     = column("chain_ids");

    /* THE LABELS EACH ATOM CARRIES, from the one label store
     * (`metadata.regions`, label -> its atoms), in the order the answer
     * lists the store's labels.  A SET
     * per atom (§ 6.2): an index a label lists twice is one membership,
     * dropped HERE -- at the one place the server's answer becomes this
     * module's shape (§ 11.1) -- because `groupByLabel` would send it back
     * listed twice, into the sidecar and a generated input: a
     * `frozen_atoms: [0, 0]` is the same atom held still twice. */
    const labelsOf = Array.from({ length: n }, () => []);
    const regions = (meta.regions && typeof meta.regions === "object")
        ? meta.regions : {};
    for (const name of Object.keys(regions)) {
        for (const i of (Array.isArray(regions[name]) ? regions[name] : [])) {
            if (i >= 0 && i < n && !labelsOf[i].includes(name)) {
                labelsOf[i].push(name);
            }
        }
    }

    /* THE PER-ATOM CHANNELS (the metadata's `annotations` block;
     * structure.py `AtomChannel`).  Two halves that live in two places:
     * kind/color/fdf are CHANNEL-level facts and ride verbatim under
     * `channelDefs` (like periodicity — the viewer edits none of it);
     * the atom-indexed half folds onto each atom's facts, so an edit
     * remaps it with its atom instead of leaving a stale index list. */
    const chanIn = (meta.annotations && typeof meta.annotations === "object")
        ? meta.annotations : null;
    const channelDefs = {};
    const perAtomChannels = Array.from({ length: n }, () => null);
    if (chanIn) {
        for (const name of Object.keys(chanIn)) {
            const c = chanIn[name];
            if (!c || typeof c !== "object" || !c.kind) continue;
            const def = { kind: c.kind };
            if (c.color != null) def.color = c.color;
            if (c.fdf != null) def.fdf = c.fdf;
            channelDefs[name] = def;
            if (c.kind === "value") {
                for (const k of Object.keys(c.data || {})) {
                    const i = Number(k);
                    if (i >= 0 && i < n) {
                        (perAtomChannels[i] = perAtomChannels[i] || {})
                            [name] = c.data[k];
                    }
                }
            } else {            // tag | flag: a membership index list
                for (const i of (Array.isArray(c.data) ? c.data : [])) {
                    if (i >= 0 && i < n) {
                        (perAtomChannels[i] = perAtomChannels[i] || {})
                            [name] = true;
                    }
                }
            }
        }
    }

    /* The named values (§ 2.2d) and every other metadata key, whole
     * (`SHAPED_METADATA_KEYS`). */
    const custom = (meta.customized && typeof meta.customized === "object")
        ? meta.customized : null;
    const rowsCopy = (rows) => (Array.isArray(rows)
        ? rows.map((r) => Object.assign({}, r)) : []);
    const otherMetadata = {};
    for (const key of Object.keys(meta)) {
        if (!SHAPED_METADATA_KEYS.includes(key)) {
            otherMetadata[key] = clone(meta[key]);
        }
    }

    const elements = env.elements.slice();
    const annotations = elements.map((_element, i) => {
        const facts = { labels: labelsOf[i] };
        // The identity columns, per atom, so an edit carries them with their
        // atom.  The server synthesizes defaults when a format has none
        // (structure.py __post_init__: names = elements, resid 1, chain
        // "A"), so these are simply what the structure says, placeholders
        // included.
        if (residueNames && residueNames[i] != null
                && residueNames[i] !== "") {
            facts.residue = residueNames[i];
        }
        if (atomNames && atomNames[i] != null && atomNames[i] !== "") {
            facts.name = atomNames[i];
        }
        if (residueIds && residueIds[i] != null) facts.resid = residueIds[i];
        if (chainIds && chainIds[i] != null && chainIds[i] !== "") {
            facts.chain = chainIds[i];
        }
        if (perAtomChannels[i]) facts.channels = perAtomChannels[i];
        return facts;
    });

    /* THE PERIODICITY BLOCK (§ 6.2): the box keys of the structure's
     * metadata, as the person set them, and the box resolved beside them,
     * the server's (`resolved_box`) -- under the server's own field names,
     * which stay the server's the whole way through this module. */
    const periodicity = {};
    for (const key of BOX_METADATA_KEYS) {
        periodicity[key] = (key in meta) ? clone(meta[key]) : null;
    }
    Object.assign(periodicity, clone(
        (payload.resolved_box && typeof payload.resolved_box === "object")
            ? payload.resolved_box : {}));

    return {
        structure: {
            elements:    elements,
            annotations: annotations,
            periodicity: periodicity,
            /* Structure-level identity + the channel definitions, carried
             * verbatim (§ 6.2 — the viewer interprets none of it). */
            title: typeof env.title === "string" ? env.title : "",
            channelDefs: Object.keys(channelDefs).length
                ? channelDefs : null,
            /* The `info` store, carried verbatim (§ 6.2 -- the viewer
             * interprets none of it; the Metadata pane displays it and
             * the host's `data.info` doors mutate it). */
            info: (env.info && typeof env.info === "object") ? env.info : {},
            /* The structure's named values (§ 2.2d) -- part of the
             * structure, written only through `data.customized`. */
            customized: rowsCopy(custom && custom.rows),
            /* Every other metadata key, carried whole and never opened
             * (`SHAPED_METADATA_KEYS`). */
            otherMetadata: otherMetadata,
            /* THE ORDER THE ATOMS ARE IN, in the server's words -- worked
             * out there from the order record, like the resolved box
             * (`model/overview.md` § 2.2a): null in the user order.  Shown, never
             * sent back. */
            orderSaid: typeof payload.atom_order_said === "string"
                ? payload.atom_order_said : null,
            /* THE LABELS A CALCULATION KIND READS, each with what it is
             * for, served beside every structure (the answer's `labels`,
             * the kind table's) -- offered (`offeredLabels`), never sent
             * back. */
            labelsOffered: Array.isArray(payload.labels)
                ? payload.labels
                    .filter((e) => e && typeof e.name === "string")
                    .map((e) => ({ name: e.name,
                                   description: String(e.description || "") }))
                : [],
        },
        /* THE FRAMES, each with its coordinates and its rows (§ 6.1): one
         * entry per frame in every list.  One frame is the atoms' own
         * coordinates; a frame set's are the envelope's `frames`. */
        coordinates: {
            frames: (Array.isArray(env.frames) && env.frames.length
                     ? env.frames
                     : [Array.isArray(env.positions) ? env.positions : []])
                .map((f) => f.map((p) => [Number(p[0]) || 0,
                                          Number(p[1]) || 0,
                                          Number(p[2]) || 0])),
            forcesPerFrame: null,
            rowsPerFrame: (custom && Array.isArray(custom.frames)
                           && custom.frames.some((r) => r && r.length))
                ? custom.frames.map(rowsCopy) : null,
        },
        /* THE VERDICT TRAVELS WITH THE DATA. Every structure-returning route
         * leaves through the server's one exit, which validates what it is
         * about to send (structure-periodicity.md § 8.1), so the payload can
         * carry conditions about the structure beside it. Read HERE, where the
         * payload becomes this module's shape (§ 11.1), so no caller learns the
         * wire spelling and no caller can forget to look. */
        notices: Array.isArray(payload.notices) ? payload.notices : null,
    };
}

/* ══ The cell as it will actually be used ═══════════════════════════════════
 *
 * § 9.3 asks the block one question — "the cell as it will actually be used,
 * with the defaults filled in for whatever the structure left unsaid, so it
 * ALWAYS HAS AN ANSWER" — and the answer is the server's own: it sends the
 * `resolved_*` values beside the raw ones, and this reads them rather than
 * working anything out (§ 6.2: MolView interprets none of it).
 *
 * IT IS ONE FUNCTION BECAUSE THE QUESTION HAS ONE ANSWER (§ 5.2), so the Cell
 * page and the drawing describe the same structure.
 */
export function effectiveCell(periodicity) {
    const per = periodicity || {};
    return {
        cell:        per.resolved_cell        || per.cell        || null,
        // WHERE THE BOX IS DRAWN, as the server placed it (§ 6.0): never
        // worked out here.
        box_corner:  per.box_corner || null,
        axis_kind:   per.axis_kind || null,
        vacuum:      per.resolved_vacuum      || per.vacuum      || null,
        // WHAT THE BOX SAYS OF THE ATOMS, as the server judged this structure
        // (`structure-periodicity.md` § 7): its findings that atoms lie
        // outside the cell or past a face, `[]` when every atom is inside.
        outside:     per.outside || [],
    };
}


/* ══ The labels, walked once ════════════════════════════════════════════════
 *
 * An atom carries a list of the names it is tagged with. Everything that needs
 * the flipped form — `{"L-electrode": [0, 1]}` — gets it from here, and the walk
 * exists once.
 */
export function groupByLabel(annotations) {
    const out = {};
    (annotations || []).forEach((facts, i) => {
        // An atom appears at most once under a label, whatever its own list
        // says. The inbound translation already drops a repeated name, and this
        // is the belt on the other side: every outbound `regions` and every
        // answer `getRegions` gives is read from this one walk, so a count that
        // could not be right has nowhere to enter.
        for (const name of new Set(facts.labels || [])) {
            (out[name] = out[name] || []).push(i);
        }
    });
    return out;
}

/**
 * The same facts, shaped for the wire — the outbound half, and the exact
 * inverse of `structureFromServer`: handed a structure and `coordinates` in the
 * shape that one returns — `{frames, rowsPerFrame}`, the frames that leave and
 * each one's rows — it writes ONE envelope: `positions` for one frame, `frames`
 * for several, every row in `metadata.customized` (`model/structure.md`
 * § 2.1, § 2.2d).  Which frames leave is the caller's slice.
 *
 * Takes ONE read of the structure and its coordinates, so "the facts that
 * leave together were read together" (§ 9.3). That property is not something
 * a special door provides; it is what one read returning the whole structure
 * means. It matters because a request carrying current labels with stale
 * positions has the server judge a structure that is not the one on screen.
 */
export function structureForServer(structure, coordinates) {
    if (!structure) return null;
    const given = (coordinates && Array.isArray(coordinates.frames)
                   && coordinates.frames.length) ? coordinates.frames : null;
    // No frames yet is the empty canvas, not a mismatch: an empty structure
    // has no coordinates to disagree with.
    const frameList = given || (structure.elements.length ? null : [[]]);
    if (!frameList) return null;

    /* THE COUNT INVARIANT, checked before anything leaves. The coordinates and
     * the per-atom facts are lists that must index the same atoms; if any
     * frame disagrees this REFUSES rather than sending a structure whose
     * labels point at atoms that are not there (§ 9.3). */
    const count = structure.elements.length;
    if (structure.annotations.length !== count
            || frameList.some((f) => !Array.isArray(f) || f.length !== count)) {
        return null;
    }

    /* Every value below leaves COPIED (`clone`), not referenced: this is
     * handed to a caller (§ 9.3), and a body holding the master copy's own
     * arrays is a write into the structure disguised as a read. */
    const per = structure.periodicity || {};

    /* THE IDENTITY COLUMNS, unfolded from the per-atom facts back into the
     * envelope's parallel lists (`Structure.from_dict` reads them at the
     * top level).  Carried VERBATIM whenever any atom holds the fact —
     * placeholders included: whether "MOL"/chain "A" is a default is the
     * server's judgment, not this module's (§ 6.2). */
    const ann = structure.annotations;
    const column = (pick, empty) => {
        let any = false;
        const list = ann.map((f) => {
            const v = pick(f || {});
            if (v != null && v !== "") { any = true; return v; }
            return empty;
        });
        return any ? list : null;
    };
    const atomNames    = column((f) => f.name, "");
    const residueIds   = column((f) => f.resid, 0);
    const residueNames = column((f) => f.residue, "");
    const chainIds     = column((f) => f.chain, "");

    /* THE CHANNELS, rebuilt from the two halves: defs (kind/color/fdf,
     * carried verbatim) + each atom's own membership/value.  A channel
     * every atom has dropped comes out empty and is omitted — the same
     * rule the server's remap applies (structure.py _remap_annotations:
     * "channels that end up empty are dropped"). */
    const defs = structure.channelDefs || null;
    let channelsOut = null;
    if (defs) {
        for (const name of Object.keys(defs)) {
            const def = defs[name] || {};
            let data;
            if (def.kind === "value") {
                data = {};
                let n = 0;
                ann.forEach((f, i) => {
                    if (f && f.channels && name in f.channels) {
                        data[i] = f.channels[name];
                        n += 1;
                    }
                });
                if (!n) continue;
            } else {
                data = [];
                ann.forEach((f, i) => {
                    if (f && f.channels && f.channels[name]) data.push(i);
                });
                if (!data.length) continue;
            }
            const c = { kind: def.kind, data: data };
            if (def.color != null) c.color = def.color;
            if (def.fdf != null) c.fdf = def.fdf;
            (channelsOut = channelsOut || {})[name] = c;
        }
    }

    const xyz = (f) => f.map((p) => [p[0], p[1], p[2]]);
    const out = {
        elements:  structure.elements.slice(),
        // ONE KEY OR THE OTHER, as `Structure.to_dict` writes it (§ 2.1).
        ...(frameList.length > 1 ? { frames: frameList.map(xyz) }
                                 : { positions: xyz(frameList[0]) }),
        /* METADATA IS NESTED, because that is where the envelope keeps it
         * (web-api.md § 1 — the envelope IS the structure's canonical dict, and
         * `Structure.from_dict` reads the block from here). The receiver
         * refuses a stray top-level key.  Every key this module does not
         * shape goes back as it came (`SHAPED_METADATA_KEYS`); the shaped
         * ones are unfolded below. */
        metadata: {
            ...clone(structure.otherMetadata || {}),
            regions:     groupByLabel(structure.annotations),
            // THE BOX, back under the keys it came in by (`BOX_METADATA_KEYS`)
            // -- the stated offset with whose it is among them
            // (structure-periodicity.md § 6.0), as the server stated it.
            ...Object.fromEntries(BOX_METADATA_KEYS.map(
                (key) => [key, clone(per[key])])),
        },
    };
    if (structure.title) out.title = structure.title;
    if (atomNames)    out.atom_names    = atomNames;
    if (residueIds)   out.residue_ids   = residueIds;
    if (residueNames) out.residue_names = residueNames;
    if (chainIds)     out.chain_ids     = chainIds;
    if (channelsOut)  out.metadata.annotations = channelsOut;
    /* THE NAMED VALUES (§ 2.2d): the structure's rows and one set per frame
     * that leaves -- written whole, or not at all when there is no row. */
    const rowsList = (coordinates && Array.isArray(coordinates.rowsPerFrame))
        ? coordinates.rowsPerFrame : null;
    const ownRows = Array.isArray(structure.customized)
        ? structure.customized : [];
    if (ownRows.length || (rowsList && rowsList.some((r) => r && r.length))) {
        out.metadata.customized = {
            rows:   clone(ownRows),
            frames: frameList.map((_, k) =>
                clone((rowsList && rowsList[k]) || [])),
        };
    }
    /* The `info` store (structure-info-plan.md): TOP-level, beside
     * `metadata`, exactly where Structure.from_dict reads it -- what
     * the Metadata pane shows is what the pair will carry.
     *
     * COPIED like everything else here: `readData()` backs `exportFile`, so
     * a reference would let a caller editing `data.structure.info` write into
     * the live store -- past the `info.set` door and its `announceStructure()`. */
    if (structure.info && Object.keys(structure.info).length) {
        out.info = clone(structure.info);
    }
    return out;
}


/* ONE ROW of the structure's named values (`model/structure.md` § 2.2d), in
 * its one form -- its shape, as `Structure`'s `_customized_row` reads it on
 * the server: a non-empty name; a value that is a number, text or
 * true/false; a unit and a note that are text, kept only when they say
 * something.  THROWS with the reason, which the Metadata page says (§ 8.4a).
 * The unit rule -- a name that carries its unit leaves `unit` blank, any
 * other number states one -- is the server's, asked when a person makes a
 * row (`rowMade`, the Info page's Apply). */
export function customizedRow(name, value, unit, note) {
    if (typeof name !== "string" || !name) {
        throw new Error("A named value needs a name.");
    }
    const fits = typeof value === "string" || typeof value === "boolean"
        || (typeof value === "number" && Number.isFinite(value));
    if (!fits) {
        throw new Error("“" + name + "”: a value is a number, text or "
                        + "true/false.");
    }
    const row = { name: name, value: value };
    for (const [key, said] of [["unit", unit], ["note", note]]) {
        if (said == null || said === "") continue;
        if (typeof said !== "string") {
            throw new Error("“" + name + "”: the " + key + " is text.");
        }
        row[key] = said;
    }
    return row;
}


/* ══ Load a structure in (§ 9.3) ═════════════════════════════════════════════ */

/**
 * `installMolecule` — the only way a structure gets in.
 *
 * "Everything upstream converges here — whatever built or fetched the text, it
 * arrives this way. One entrance means one place the rules are checked and one
 * place the history is anchored" (§ 9.3).
 *
 * Handed: where to put a loaded structure, how to announce a change, a way to
 * record the first state, and the server's reader, `ask` (§ 7.3, § 4). It
 * reaches nothing else.
 */
export function createLoad(handed) {
    return async function installMolecule(input) {
        const body = requestBodyFor(input);
        if (!body) {
            throw new TypeError(
                "installMolecule(input): pass { text, filename } or { path }");
        }
        const payload = await postJson(handed.ask, "/api/build/load", body);
        const loaded = structureFromServer(payload);
        if (!loaded) {
            throw new Error("The server answered, but not with a structure.");
        }

        /* A TRAJECTORY ARRIVES WITH THE LOAD, not after it.
         *
         * A frame set the server opens arrives INSIDE the envelope, each
         * frame with its rows, and `structureFromServer` folded it in.  The
         * one exception is a run's own trajectory (§ 11.7): its frames come
         * from the tab's own parsed run file (§ 6.3), handed over HERE by the
         * caller, carrying forces and no rows, and they replace any frame
         * axis the envelope had.  Either way the whole structure — every
         * frame — lands in one go: § 9.3 says this is "the only way a
         * structure gets in", § 6.4 says the master copy is updated "first,
         * and COMPLETELY", and § 11.2's point 0 is anchored on the whole
         * trajectory.
         */
        if (!(Array.isArray(input.frames) && input.frames.length)
                && handed.checkFrameSet) {
            // A FILE'S FRAME SET, in the envelope: refused where it would be
            // edited (§ 9.4), before anything is installed.
            handed.checkFrameSet(loaded.coordinates.frames.length);
        }
        if (Array.isArray(input.frames) && input.frames.length) {
            if (handed.checkFrames) {
                handed.checkFrames(input.frames,
                                   loaded.structure.elements.length);
            }
            loaded.coordinates = {
                frames: input.frames.map(
                    (f) => f.map((p) => [p[0], p[1], p[2]])),
                forcesPerFrame: Array.isArray(input.forces) ? input.forces : null,
                rowsPerFrame: null,
            };
        }

        // Replace the whole model at once, then anchor a fresh history on it.
        /* THE ONLY THING KEPT ABOUT WHERE THIS CAME FROM is what an export
         * should be CALLED — "mine", no folder and no extension (§ 11.4).
         *
         * MolView tracks contents, not files. Which file is on screen is the
         * TAB's business: the tab did the file operation, the tab says "loaded
         * wire.xyz", and the tab remembers what it is showing. A viewer holding
         * a path would be a second answer to a question the tab already owns. */
        handed.put(loaded.structure, loaded.coordinates, stemOf(input),
                   /* what the read said about it (§ 6.8), from the ONE place
                    * the payload was read. */
                   loaded.notices || []);
        handed.recordFirstState();
        handed.announce();
        return loaded.structure;
    };
}

/* The name a structure came in under, without its extension — what an export
 * defaults to (§ 11.4: `wire_frame50.xyz`, not `structure_frame50.xyz`). It is
 * the one thing about the SOURCE that a viewer keeps, and it is kept because
 * there is a caller: the file a user gets back should say what it came from.
 *
 * A pasted structure has no name and that is a real answer, not a missing one —
 * the export falls back to a generic stem rather than inventing provenance. */
function stemOf(input) {
    const named = (input && (input.filename || input.path)) || "";
    const base = String(named).split(/[\\/]/).pop();
    const dot = base.lastIndexOf(".");
    const stem = dot > 0 ? base.slice(0, dot) : base;
    return stem || null;
}

function requestBodyFor(input) {
    if (!input || typeof input !== "object") return null;
    /* WHICH FRAME (`model/structure.md` § 2.3): one the caller names, or the
     * whole file -- which a read-only viewer takes and an editable one
     * refuses when it holds several (§ 9.4). */
    const which = (input.frame != null) ? { frame: input.frame }
                                        : { frames: true };
    // A project file is read BY THE SERVER, which owns file access and the
    // pairing with the sidecar — the browser sends a path and no text — in
    // the user order when the caller asks (`model/overview.md` § 2.2a).
    if (typeof input.path === "string" && input.path) {
        return Object.assign({ path: input.path },
                             input.restore === true ? { restore: true } : {},
                             which);
    }

    /* A STRUCTURE PUT BACK — `exportFile`'s exact inverse, which is what that
     * pair has always claimed to be.
     *
     * What comes out of a viewer as data can go back into one: the atoms, the
     * labels, the cell, in the same envelope every edit already posts. There is
     * no text and no file, because there was none — the caller is a TAB putting
     * back the structure it was showing before the page was left.
     *
     * It goes through this door like everything else (§ 9.3, one entrance), so
     * the same checks run and the sequence is anchored the same way. The server
     * rebuilds it through the one deserialiser rather than parsing anything. */
    if (input.structure && typeof input.structure === "object") {
        // exportFile's EXACT inverse: what was put out comes back whole, so
        // the envelope travels alone and asks for no frame.
        return { structure: input.structure };
    }
    if (typeof input.text !== "string") return null;
    return Object.assign({ text: input.text, filename: input.filename },
                         which);
}


/* ══ Write the structure out (§ 9.3) ═════════════════════════════════════════ */

/**
 * `exportFile` — the exact inverse of installMolecule.
 *
 * IT RETURNS THE STRUCTURE AS DATA AND STOPS. It is a read: the atoms, their
 * positions at THE FRAME CURRENTLY DISPLAYED (§ 6.4, § 11.3 — scrub to frame 40
 * and frame 40 is what leaves), and the facts about them. It assembles no bytes,
 * because a coordinate document is a format the server owns and a second writer
 * in the browser is a second answer to "what does this structure look like on
 * disk" (§ 11.7).
 *
 * It stays SYNCHRONOUS. The round trip that turns this into bytes belongs to
 * whoever is putting them somewhere. Making this async would buy a new "the
 * server was unreachable" failure at the moment a user expects a file, and a gap
 * between sending and answering in which the structure could change underneath.
 *
 * It is not a disk write and not the session save.
 */
export function createWriteOut(handed) {
    /**
     * @param {object} [range]  `{from, to}` — inclusive, 0-based. Omitted, or
     *   with either end missing, it falls back to THE DISPLAYED FRAME, which is
     *   what makes § 5.1 true where a user acts: scrub to frame 40, export, and
     *   frame 40 is what leaves. Out-of-range ends are resolved against what
     *   exists rather than taken on trust (§ 6.4's rule for the frame, applied
     *   to both ends of a range), and a reversed range is read the way it was
     *   plainly meant rather than refused.
     *
     * @returns {object|null} `{name, structure}` — ONE envelope, the range's
     *   frames and their rows inside it (`model/structure.md` § 2.2e).
     */
    return function exportFile(range) {
        const count = handed.frameCount();
        if (!count) return null;

        const clamp = (v) => Math.min(Math.max(0, Math.floor(v)), count - 1);
        const asked = range || {};
        const first = clamp(asked.from != null ? asked.from : handed.currentFrame());
        const last  = clamp(asked.to   != null ? asked.to   : first);
        const lo = Math.min(first, last);
        const hi = Math.max(first, last);

        /* THE RANGE IS INSIDE THE ENVELOPE: its frames, each with its rows,
         * the same shape a frame set arrives in (§ 11.7) -- so one translator
         * serves both directions. */
        const structure = handed.readData(lo, hi);
        if (!structure) return null;
        return {
            name:      handed.readSource ? handed.readSource() : null,
            structure: structure,
        };
    };
}


/* ══ The geometry edits (§ 11.1) ═════════════════════════════════════════════ */

/**
 * One small table declares each operation's shape, rather than each one being
 * hand-coded (§ 11.1). These columns drive one generic piece of code.
 *
 *   `emptySelection` — what an empty selection means for THIS operation, and
 *                      the three answers are genuinely different: act on all,
 *                      refuse, or fall back to the world origin.
 *                      Only `"refuse"` is a branch HERE -- the others let the
 *                      request through with the group key omitted, and the
 *                      SERVER decides what the absence means, because it is
 *                      the server that owns coordinates (§ 11.1).
 *   `needsExactly`   — how many atoms the op needs WHEN SOME ARE PICKED,
 *                      checked before the request goes out, so `orient` with
 *                      one atom selected never reaches the network.  It says
 *                      nothing about zero: that case belongs to
 *                      `emptySelection` alone.
 *   `checkpoint`     — WHETHER THIS OPERATION LAYS DOWN A TIMELINE POINT
 *                      (user, 2026-09-07).  A row that declares `true` records
 *                      a state when it lands, so Retract steps back exactly
 *                      one of them; a row that declares `false` only refreshes
 *                      the draft -- what would be lost if the tab closed --
 *                      and leaves the sequence where it is.
 *                      IT IS A COLUMN RATHER THAN A BLANKET RULE because
 *                      "does this deserve a point to come back to?" is a
 *                      property OF AN OPERATION, and the table is where this
 *                      module keeps those.  Written as a rule in the gate
 *                      instead, the first operation that wanted the other
 *                      answer would have to be special-cased there, which is
 *                      how the gate stops being one piece of code.
 *   `ordered`        — WHICH TRACK THE GROUP COMES FROM, and it is the whole
 *                      of § 11.6's split expressed as data.  `selection` is a
 *                      SET -- `add()` sorts, and *All* / *Invert* / a filter
 *                      produce one with no pick order at all -- so an op whose
 *                      answer depends on WHICH ATOM WAS FIRST cannot read it.
 *                      An `ordered` op reads the measurement track
 *                      instead, which is built only by clicks and promises
 *                      exactly what these ops need: a first and a second.
 *                      Set operations leave it unset -- order is meaningless
 *                      to a delete or a whole-structure rotation, and reading
 *                      an ordered track would cap them at three atoms.
 *   `wholeStructure` — THE SELECTION IS NOT SENT for this operation.  Two ops
 *                      set it, and for one reason: `slab` and `append` place
 *                      from ABSOLUTE coordinates -- a starting z, a growth
 *                      direction, an (x, y) from the world origin; a fragment
 *                      on the world origin -- so there is nothing a selection
 *                      could mean.  The details live on the rows.
 */
export const OPERATIONS = {
    translate:             { emptySelection: "all",    needsExactly: null,
                             group: "indices", checkpoint: true },
    rotate:                { emptySelection: "all",    needsExactly: null,
                             group: "indices", checkpoint: true },
    // ORDERED: the tilt direction is first -> second, so which was first is
    // the answer, not a detail of how the two were picked.
    orient:                { emptySelection: "refuse", needsExactly: 2,
                             group: "anchors", ordered: true, checkpoint: true },
    // NOT ordered, and the arity is the reason: a set of ONE has no ambiguous
    // first.  It also shares the Atom tab with Delete, which is a set gesture
    // -- turning the ruler on there to serve an op with no order problem would
    // take Delete's clicks away for nothing.
    //
    // WITH NOTHING PICKED THE ANCHOR IS THE WORLD ORIGIN (user, 2026-09-07).
    // The group key is simply omitted, which every op already does at empty
    // selection, and the route reads that absence as "measure from (0, 0, 0)".
    // Refusing was the one policy that made the FIRST atom unplaceable: on an
    // empty canvas there is no index to pick, so the op that exists to grow a
    // structure could not start one.  The origin is where `slab` already
    // places from, so the two agree about where the world begins.
    add_atom:              { emptySelection: "origin", needsExactly: 1,
                             group: "anchor_index", scalar: true,
                             checkpoint: true },
    delete:                { emptySelection: "refuse", needsExactly: null,
                             group: "indices", checkpoint: true },
    // Placed absolutely, so it reads no selection -- the one edit whose panel
    // gives the same answer with atoms picked or none (redesign plan § 3).
    slab:                  { emptySelection: "all",    needsExactly: null,
                             wholeStructure: true, group: null,
                             checkpoint: true },
    /* A LOAD IS AN EDIT (user, 2026-09-07).  Loading a file or running a
     * generator ADDS to what is open rather than replacing it, so it comes
     * through the same door every other edit does -- which is what gives it
     * the atomic apply, the notices, the cleared selection and the timeline
     * point for free.  It reads no selection: the incoming fragment is placed
     * on the world origin, so there is nothing a picked atom could mean. */
    append:                { emptySelection: "all",    needsExactly: null,
                             wholeStructure: true, group: null,
                             checkpoint: true },
};

/* WHERE A STRUCTURE KEEPS THE RUN RECORDS IT CARRIED INTO A RUN -- one key of
 * its `info`, composed by the structure module for a run's view
 * (`model/structure.md` § 2.2a, `structure.RECORD_HISTORY`); the server's
 * name and its entries' fields held here once, for the Metadata page that
 * draws the record history apart and clears its lines (§ 8.4a). */
export const RECORD_HISTORY = "record_history";

const isObject = (v) => v !== null && typeof v === "object" && !Array.isArray(v);

/** THE RECORD HISTORY A STORE HOLDS, as the Metadata page draws it: `null`
 *  when it holds none -- or its key holds something else, which the page
 *  shows as the entry it is -- else its lines, oldest first,
 *  `{record, why, leftAt, source, value}`: each entry's fields read here
 *  once, `value` the record as it was. */
export function recordHistoryOf(store) {
    const held = store ? store[RECORD_HISTORY] : null;
    if (!Array.isArray(held) || !held.length) return null;
    return held.map((e) => {
        const entry = isObject(e) ? e : {};
        const value = isObject(entry.value) ? entry.value : null;
        return { record: entry.record || null, why: entry.why || null,
                 leftAt: entry.left_at || null,
                 source: value && value.source ? value.source : null,
                 value: value };
    });
}

/** The record history of `store` with line `at` cleared -- the list the
 *  person's Clear leaves, or `null` when none is left: the key then leaves
 *  the store, as the structure module composes it (§ 2.2a). */
export function historyCleared(store, at) {
    const held = store && Array.isArray(store[RECORD_HISTORY])
        ? store[RECORD_HISTORY] : [];
    const kept = held.filter((_, i) => i !== at);
    return kept.length ? kept : null;
}

/**
 * `applyOp(name)` — post to the matching server route and apply the structure
 * that comes back, all at once.
 *
 * "If the edit does not come back, nothing happened" (§ 11.1). A request the
 * server refuses, or one that never arrives, leaves the structure exactly as it
 * was: nothing is half-applied, no history state is recorded, and the caller is
 * told. That is what lets a failed edit be a state the viewer can sit in without
 * being wrong, and it is why the model — not the caller — decides when a
 * structure has changed.
 *
 * Handed: read the atoms, apply the structure the server sends back, and the
 * server's reader, `ask` (§ 7.3, § 4).  One mutation in flight is the
 * model's gate (`model.js`), which stands in front of this door and every
 * other that changes the structure.
 */
export function createEdits(handed) {
    return async function applyOp(name, params) {
        const spec = OPERATIONS[name];
        if (!spec) throw new Error("applyOp: unknown operation '" + name + "'");

        /* NOTHING LOADED IS A STATE THE SERVER CAN ANSWER, not a reason to
         * stay silent: `slab` places from absolute coordinates and needs no
         * atoms.
         *
         * An empty structure is a structure: `Structure(elements=[])` is
         * legal, round-trips, and `add_slab` builds onto it.  Ops that DO
         * need atoms are unaffected -- with none there is nothing to delete,
         * rotate or translate, so they return the empty structure unchanged,
         * which is the honest answer to asking. */
        const structure = handed.readStructure()
            || { elements: [], annotations: [], periodicity: null };
        /* ONE LINE DECIDES THE TRACK, from the row's own declaration -- so a
         * new ordered op is a column, not a fourth place that remembers. */
        let selection = spec.ordered
            ? handed.readPicks()
            : handed.readSelection();
        if (spec.wholeStructure) selection = [];

        /* THE COUNT REQUIREMENT IS ABOUT A SELECTION THAT EXISTS, and it is
         * checked BEFORE the request goes out.  An EMPTY selection is not a
         * wrong count -- it is the case the `emptySelection` column answers,
         * and that column is the only one entitled to answer it.
         *
         * The two rows that ask for a count still refuse at zero, because that
         * is what THEIR column says: `orient` needs two atoms to have a
         * direction at all. */
        if (spec.needsExactly != null && selection.length
                && selection.length !== spec.needsExactly) {
            return null;
        }
        if (!selection.length && spec.emptySelection === "refuse") return null;

        /* THE BODY IS FLAT. The route reads its own arguments off the body root
         * -- `dx`, `indices`, `anchors`, `element` -- so nesting them under
         * `params` sends them where nothing looks.
         *
         * `group` is § 11.1's "Where it lands" column: WHERE the resolved
         * selection goes in the body. It is OMITTED
         * when the selection is empty, so the server applies its own centring
         * rather than being handed an empty list. */
        const body = Object.assign({}, params || {}, {
            // The frame on screen, with its rows -- the model's one read.
            structure: handed.readStructure() ? handed.readData()
                : structureForServer(structure, null),
        });
        if (spec.group && selection.length) {
            body[spec.group] = spec.scalar ? selection[0] : selection.slice();
        }

        /* NO CATCH HERE. A refusal is the caller's to hear (§ 6.9): it owns the
         * button that was pressed and the place to say so; "the server refused
         * your edit" and "there was nothing to do" are different answers.
         *
         * The operation name IS the server route segment (§ 11.1): the delete
         * operation is `delete`, not `deleteAtoms`. */
        const payload = await postJson(handed.ask, "/api/modify/" + name, body);
        const applied = structureFromServer(payload);
        if (!applied) {
            throw new Error("The server answered, but not with a structure.");
        }
        /* The structure AND what the server found true of it, in one handoff.
         * The check runs on every op because it lives in the return path, not
         * in the ops -- so an op that says nothing has been checked and had
         * nothing to say, which is a different thing from not being checked. */
        const adopted = handed.apply(applied.structure, applied.coordinates,
                     countChanged(structure, applied.structure),
                     applied.notices,
                     /* WHETHER THIS ONE IS WORTH COMING BACK TO -- the row's
                        own declaration, carried to the gate rather than
                        decided there. */
                     spec.checkpoint !== false);
        // Not adopted (the model's gate, § 9.4): nothing happened.
        return adopted ? applied.structure : null;
    };
}

// An operation that grows or shrinks the structure clears the selection, because
// a kept selection could point at an atom that is no longer the one it meant.
// A count-preserving transform leaves it alone.
function countChanged(before, after) {
    return before.elements.length !== after.elements.length;
}


/* ══ Resolving the cell (§ 9.3) ══════════════════════════════════════════════ */

/**
 * `commitPeriodicityOp` — the ONE way the cell changes.
 *
 * § 6.2: the cell is one fact that travels together — the vectors, the anchor,
 * how each axis is treated, how much vacuum an isolated axis gets — which is why
 * there is one door and nothing writes a part of it on its own.
 *
 * MolView interprets none of it: it sends the block and stores what comes back.
 */
export function createCellEdit(handed) {
    return async function commitPeriodicityOp(op, payload) {
        /* THE SAME STRUCTURE THE EXPORT PRODUCES, under the key every other
         * door takes. A cell edit is the server deciding what the box becomes,
         * and it decides that FROM THE WHOLE STRUCTURE — the atoms it has to
         * wrap included. So it is handed the structure as data, exactly as a
         * save is, rather than a payload shaped for this one call: the browser
         * writes no coordinate document (§ 11.7).
         */
        const structure = handed.readData();
        if (!structure) return null;
        /* NO CATCH HERE either, and this is the door it mattered most on. A cell
         * the gate cannot accept comes back 400 carrying the one sentence that
         * says what to do about it; swallowing that and answering `null` would
         * leave the Update button appearing to do nothing (§ 6.9). */
        const answer = await postJson(handed.ask, "/api/structure/periodicity", {
            structure: structure,
            op:        op,
            payload:   payload === undefined ? null : payload,
        });
        /* READ AS EVERY ANSWER IS READ: the structure in its one shape,
         * through the one translator (`structureFromServer`), which composes
         * the block § 6.2 carries -- the box the edit set and the box
         * resolved beside it -- and the `info` the edit marked; this door
         * adopts those two and nothing else of it. */
        const read = structureFromServer(answer);
        if (!read) {
            throw new Error("The server answered, but not with a cell.");
        }
        const block = read.structure.periodicity;
        /* The answer's notices ride WITH the block it describes (§ 6.8). They
         * are passed on verbatim -- the server's own words, its own levels --
         * because rewording a warning here would put a second author on it. */
        if (!handed.applyCell(block, read.notices || [], read.structure.info)) {
            return null;       // not adopted (the model's gate, § 9.4)
        }
        return block;
    };
}


/**
 * Ask the server which atoms match a filter rule (§ 9.5).
 *
 * "Filtering is a question asked of the server, not a scan done here. MolView
 * holds no matching logic" — the same boundary as § 2's: one place decides what
 * a structure means.
 */
export async function resolveFilter(structure, rule, ask) {
    if (!structure) return null;
    // Evaluated against the atoms THIS VIEWER HOLDS, not a disk read — so a
    // filter sees unsaved labels and edits. Coordinates are not sent: no rule
    // matches on position (§ 9.5), and the one that looks like it does — by atom
    // index — matches on where an atom SITS, which is its place in this list.
    const atoms = structure.elements.map((element, i) => {
        const facts = structure.annotations[i] || {};
        return {
            element:     element,
            labels:      (facts.labels || []).slice(),
            residueName: facts.residue || null,
            // `by_atom_name` and `by_chain_id` are rule kinds the vocabulary
            // offers; without these the server would default atom names to
            // element symbols and every chain to "A".  The viewer holds both
            // (`facts.name` / `facts.chain`, set from the identity columns on
            // load).
            atomName:    facts.name || null,
            chainId:     facts.chain || null,
        };
    });
    /* THIS ONE STILL SWALLOWS, on purpose and not by oversight. § 6.9 governs
     * the doors that CHANGE the structure; a filter changes nothing, so nothing
     * was lost when it failed and there is no half-done state to explain. That
     * a failed filter selects nothing, silently, is a real gap of its own — but
     * widening § 6.9 to cover reads is a decision about that section, not
     * something to slip in beside this one. */
    try {
        const payload = await postJson(ask, "/api/selection/eval", { atoms, rule });
        return Array.isArray(payload && payload.selected_indices)
            ? payload.selected_indices : null;
    } catch (_) {
        return null;
    }
}


/* A ROW AS IT IS MADE (`model/structure.md` § 2.2d; web-api.md's
 * /api/structure/row): the named value the Info page applies, asked of the
 * one rule every maker of a row asks on the server (`structure.made_row`)
 * -- its unit said in one place: blank where the name carries it, a text's
 * `1` not kept -- answered as the row in its one form, or the rule's
 * refusal thrown in its words (§ 6.9).  Nothing is written. */
export async function rowMade(ask, name, value, unit, note) {
    const answer = await postJson(ask, "/api/structure/row",
                                  { name: name, value: value,
                                    unit: unit || null, note: note || null });
    return answer.row;
}


/* ══ The one way this module talks to the server ═════════════════════════════
 *
 * § 11.1 names FIVE routes, and this file calls exactly those five: load a
 * structure, perform one geometry edit, resolve a cell, resolve a filter, make
 * a named value's row. The field-level JSON of these payloads belongs to
 * web-api.md.
 */
async function postJson(ask, route, body) {
    /* THE ONE READER (ui-contract.md § 12), HANDED IN at mount as the
     * workspace is (§ 4): a refusal, an unreadable answer and a server out of
     * reach each come back as its one sentence, thrown here so the caller
     * hears it (§ 6.9).  `mount` refuses a viewer with no door; a model
     * built directly without one says so here, at its first question. */
    if (typeof ask !== "function") {
        throw new Error("this viewer was given no way to ask the server");
    }
    const answer = await ask(route, { method: "POST", body: body });
    if (!answer.ok) throw new Error(answer.error);
    return answer.body;
}

