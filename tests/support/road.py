"""The road a test drives -- `molbuilder describe`, `prep`, `launch` -- and the one
thing a test may put beside it: a machine whose record names queues, with a
scheduler that queues nothing.  A run is made on the road or not at all: an
output copied into a stage's folder, or a conclusion written by hand, is a
run that never happened (user, 2026-10-03).

WHY THIS FILE EXISTS.  A test drives the designed workflow (user, 2026-09-23:
*"tests should be using our established jobset workflow, unless you have a
strong reason to focus on api"*).  Several files grew their own copy of the
same steps -- an `init` of H2, a stub `sbatch` -- and a copy is free to drift
from the road it imitates.  The steps live here once.

* :func:`jobset` -- the verbs, as a person types them;
* :func:`each_is_taken` -- every command an output prints, typed back as
  printed (`job-system.md` § 5.3: what molbuilder prints, you can type);
* :func:`road_tree` -- the tree a test describes in: the one door pointed,
  a held H2 in a box, or the structure a row gives, saved there
  (:func:`structure_saved`), its pseudopotentials beside it;
* :func:`described` -- THE ONE MAKER of a calculation on the road:
  `molbuilder describe` in a tree already pointed at, SIESTA's shipped
  `publishable` ladder (coarse, medium) unless told another, every block of
  its job request stated -- its run card the road's (:data:`RUN_CARD`)
  unless its caller states one;
* :func:`ladder_edited` -- a description's ladder edited through Task
  setup's Save, as the page edits it;
* :func:`set_by_the_person` -- a calculation's template items changed as a
  person changes them in the file;
* :func:`a_machine_with_queues` -- a machine record naming queues, and a
  SLURM submit, query and cancel command where the record says each is,
  off PATH, that write down every call -- where it was made and what it
  said -- the submit and the query refusing it, the cancel taking it
  without a word: the basic tests send nothing to a scheduler and assume
  nothing of its answers (user, 2026-10-06); :func:`calls_made`,
  :func:`queries_made` and :func:`cancels_made`, the calls each wrote
  down;
* :func:`sbatch_line` -- the `sbatch` line a launch showed, as its words;
* :func:`prepared_here` -- a stage prepared for this machine, its run
  script entering only what the record says (:data:`SHELL_CARRIED`);
* :func:`prepared_on_the_target` -- the field tier's: a stage prepared on
  the machine a field record describes, as its job would be sent;
* :func:`left_in_the_background` -- a launch left in the background, its
  run killed outright whatever the test met;
* :func:`typed_here` -- `molbuilder <words>` by the command line's own door
  in the test's process, what it printed and the notes it said after its
  answer apart (:class:`Typed`);
* :func:`served` and :func:`said_of` -- the web server on the tree the test
  set up, and the notes an answer of it carries;
* :func:`a_supervisor_here` -- the supervisor the gate on running code asks
  for, stood in.
"""
from __future__ import annotations

import os
import shlex
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from molbuilder.calculation import open as open_calculation
from molbuilder.envs.hints import launcher_of
from molbuilder.job_request import LANE_ASKS, TOP_KEYS
from molbuilder.pseudos import CONVENTIONAL_LIBRARY
from molbuilder.runfiles import (JOB_REQUEST_FILE, ROLE_HEADER,
                                 ROLE_RUN_SCRIPT, TASK_FILE, deck_role)
from molbuilder.structure import FROZEN_LABEL
from support.machines import SLURM


def molbuilder(*args, input=None):
    """`molbuilder <args>`, as typed -- ``input`` what the person types at
    its questions."""
    from click.testing import CliRunner

    from molbuilder.cli import cli
    return CliRunner().invoke(cli, [str(a) for a in args], input=input)


def job_lines(output: str, job: str) -> list:
    """The lines `molbuilder jobs status` says of ``job``: its own line and
    the lines under it, up to the next job's (`job-system.md` § 6.0a)."""
    lines = output.splitlines()
    at = next((i for i, ln in enumerate(lines)
               if ln.startswith(f"{job}  ")), None)
    if at is None:
        return []
    end = next((i for i in range(at + 1, len(lines))
                if lines[i] and not lines[i].startswith(" ")), len(lines))
    return lines[at:end]


def jobset(*args, input=None):
    """`molbuilder jobset <args>`, as typed -- with ``input`` as what the
    person types at its questions, when it asks any."""
    return molbuilder("jobset", *args, input=input)


#: molbuilder's command as a person types it, word for word as
#: `execution/job-system.md` § 5.3 states it: the `molbuilder` command
#: `bootstrap` puts in ``~/.local/bin``.  Every printed line to type starts
#: with it.
TYPED = 'molbuilder'

#: A CHECKOUT WHOSE PATH THE SHELL QUOTES -- a space and an apostrophe -- and
#: the launcher it names, by the launcher's own door (`envs.hints.
#: launcher_of`): a checkout cannot be moved for a test, so a row stands its
#: launcher in (monkeypatched onto `envs.hints.LAUNCHER`;
#: `ops/installation.md` § 2, the full path).
QUOTED_CHECKOUT = "/home/a b/it's/molbuilder"
QUOTED_LAUNCHER = launcher_of(QUOTED_CHECKOUT)
#: ...and the part of its path every quoting of it leaves as written: what
#: a row finds where the launcher was put.
QUOTED_CHECKOUT_SEEN = QUOTED_CHECKOUT.split("'")[0]


def printed_commands(output: str):
    """Every ``jobset`` command line an output prints, as a shell splits it
    -- a ``#`` comment cut off, as bash does -- without the program's
    words: the program as a person types it (:data:`TYPED`).  A line that
    names molbuilder through a Python (``-m molbuilder``) fails here."""
    program = shlex.split(TYPED) + ["jobset"]
    for line in output.splitlines():
        line = line.strip()
        assert " -m molbuilder " not in line, (
            f"a molbuilder command printed through a Python, not as typed "
            f"(`job-system.md` § 5.3): {line}")
        if line.startswith(TYPED + " jobset "):
            yield shlex.split(line, comments=True)[len(program):]


def each_is_taken(output: str) -> int:
    """Type back every command ``output`` prints, from where the test
    stands, and assert each is taken -- a launch only planned
    (``--dry-run``), so nothing is sent.  Returns how many there were."""
    printed = list(printed_commands(output))
    for words in printed:
        got = jobset(*words, *(["--dry-run"] if words[0] == "launch" else []))
        assert got.exit_code == 0, f"{words}: {_one_line(got)}"
    return len(printed)


#: Where the road writes its structure, under the projects tree.
STRUCTURE = "P/structure/structure.xyz"

#: THE ROAD'S STRUCTURE when a row names none: H2, its first atom held, in a
#: 10 Å box -- the smallest calculation that shows a mechanism.
H2 = {"elements": ["H", "H"],
      "positions": [[5.0, 5.0, 5.0], [5.0, 5.0, 5.741]],
      "regions": {FROZEN_LABEL: [0]},
      "cell": [10.0, 10.0, 10.0]}

#: THE ROAD'S CO2 (plan T-CO2): listed O O C, the carbon held, so the
#: held-first order a SIESTA vibration's decks are written in is a 3-cycle
#: and a restore in the wrong direction gives another answer.  Linear, in a
#: 10 Å box; one C=O a little long, so a relaxation moves.
CO2 = {"elements": ["O", "O", "C"],
       "positions": [[5.0, 5.0, 6.20], [5.0, 5.0, 3.84], [5.0, 5.0, 5.0]],
       "regions": {FROZEN_LABEL: [2]},
       "cell": [10.0, 10.0, 10.0]}

#: ITS HELD-FIRST ORDER RECORD -- the rule of `model/atom-index.md` § 3's
#: second key applied to it (the held carbon first, then the oxygens in their
#: own order): C O O, [2, 0, 1] one way and [1, 2, 0] the other.  What every
#: test of a deck, a run or a pair in that order expects.
CO2_HELD_FIRST = {"key": "held-first", "sorted_to_original": [2, 0, 1],
                  "original_to_sorted": [1, 2, 0]}
CO2_ENGINE_ELEMENTS = [CO2["elements"][i]
                       for i in CO2_HELD_FIRST["sorted_to_original"]]


def co2_in_the_persons_order(d) -> None:
    """THE USER ORDER of a SIESTA vibration's result on the road's CO2
    (`model/atom-index.md`; `engines/vibration.md` § 4.5), whatever order its
    decks ran it in: the oxygens atoms 0 and 1, the held carbon atom 2."""
    from molbuilder.structure import Structure
    assert d["structure"]["elements"] == CO2["elements"]
    assert Structure.from_dict(d["structure"]).label(FROZEN_LABEL) == [2]
    assert d["free_atom_idxs"] == [0, 1]


def each_push_along_its_mode(d, frames) -> None:
    """EVERY PUSH ALONG ITS RESULT'S OWN MODE (`engines/vibration.md`
    § 4.5, `engines/vibration-raman.md` § 2): each ended call's optical
    frame's -- one naming the run it ended in (``computed_in``), at the
    geometry it computed at -- coordinate along its mode, the mass-weighted projection
    sum_A m_A (R_A - R0_A) . L_A, is side x dQ -- so a Raman derivative's
    sign is the stated mode's, and a frame left in the engine's order moves
    the held atom and fails it."""
    import numpy as np
    import pytest
    masses = np.asarray(d["equilibrium"]["masses_amu"])
    free = d["free_atom_idxs"]
    r0 = np.asarray(next(f for f in frames if f["mode"] is None)
                    ["position_ang"])
    for f in frames:
        if (f["mode"] is None or not f["computed_in"]
                or f["position_ang"] is None):
            continue
        L = np.asarray(d["modes"][f["mode"] - 1]["eigenvector_canonical"])
        move = (np.asarray(f["position_ang"]) - r0)[free]
        q = float(np.sum(masses[free][:, None] * move * L))
        assert q == pytest.approx(f["side"] * f["dq_amu12_ang"], rel=1e-3), \
            (f["call"], q, f["side"], f["dq_amu12_ang"])


#: Water, closed shell and free, in its box.
WATER = {"elements": ["O", "H", "H"],
         "positions": [[5.0, 5.0, 5.0], [5.96, 5.0, 5.0], [4.76, 5.93, 5.0]],
         "cell": [10.0, 10.0, 10.0]}


def road_structure(s):
    """A road structure -- :data:`H2`, :data:`CO2`, a row's -- as a
    ``Structure``: its ``elements``, ``positions`` (Å), ``regions``
    (``frozen_atoms`` among them), its box's three edges or three vectors,
    ``cell`` (Å), each axis's ``axis_kind`` (isolated unless given), the
    origin a person assigned, ``engine_offset`` (none unless given), and its
    notes, ``info`` (none unless given).
    THE ONE BUILDER of the road's structures -- one a test already holds as
    a ``Structure`` (a box its vacuum sizes, an origin the Cell page's own op
    assigned), as it stands; a pair on disk, as its read door opens it."""
    from molbuilder.structure import Structure
    if isinstance(s, Structure):
        return s
    if isinstance(s, Path):
        from molbuilder.workingcopy_structure import StructureCodec
        return StructureCodec().load(s)
    return Structure(
        elements=list(s["elements"]),
        positions=np.array(s["positions"], dtype=float),
        regions={k: list(v) for k, v in s.get("regions", {}).items()},
        cell=(np.asarray(s["cell"], dtype=float) if np.ndim(s["cell"]) == 2
              else np.diag([float(a) for a in s["cell"]])),
        axis_kind=tuple(s.get("axis_kind", ["isolated"] * 3)),
        engine_offset=s.get("engine_offset"),
        info=dict(s.get("info") or {}))


def water_in_vacuum(vacuum=8.0):
    """Water drawn at the origin, its box sized by ``vacuum`` Å each way --
    a ``Structure``, closed shell, as a molecule that states no cell comes;
    a new one each call.  The road's water molecule."""
    from molbuilder.structure import Structure
    return Structure(elements=["O", "H", "H"],
                     positions=np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0],
                                         [-0.757, 0.586, 0.0]]),
                     vacuum=(vacuum, vacuum, vacuum))


def phosphate(*, protonated=(), terminal=False):
    """A phosphate as a nucleic acid's backbone holds it, a ``Structure``:
    R-O-P(O)(O)-O-R' -- C5', O5', P, OP1, OP2, O3', C3', residue DA 1 of
    chain A in 12 Å of vacuum -- or, ``terminal``, a monoester's,
    R-O-P(O)(O)(O) (OP3 in place of O3' and C3').  ``protonated``: the
    non-bridging oxygens carrying an H (``"OP1"``, ``"OP2"``), each listed
    after the backbone.  The non-bridging oxygens sit 2.6 Å apart, too far
    to read as bonded.  THE ONE PHOSPHATE a test
    builds -- the charge rule's molecule (`science/chemistry-correctness.md`
    § 2a)."""
    from molbuilder.structure import Structure
    atoms = [("C", "C5'", -2.5, 0.0, 0.0), ("O", "O5'", -1.4, 0.0, 0.0),
             ("P", "P", 0.0, 0.0, 0.0), ("O", "OP1", 0.0, 1.5, 0.0),
             ("O", "OP2", 0.0, -0.8, 1.3)]
    atoms += ([("O", "OP3", 0.0, -0.8, -1.3)] if terminal else
              [("O", "O3'", 1.4, 0.0, 0.0), ("C", "C3'", 2.5, 0.0, 0.0)])
    hydrogen = {"OP1": ("H", "HOP1", 0.45, 2.36, 0.0),
                "OP2": ("H", "HOP2", 0.30, -1.55, 1.95)}
    atoms += [hydrogen[o] for o in protonated]
    return Structure(
        elements=[a[0] for a in atoms],
        positions=np.array([a[2:] for a in atoms], dtype=float),
        atom_names=[a[1] for a in atoms], residue_ids=[1] * len(atoms),
        residue_names=["DA"] * len(atoms), chain_ids=["A"] * len(atoms),
        vacuum=(12.0, 12.0, 12.0))


def peptide(sequence: str):
    """The peptide molbuilder builds of ``sequence`` (one-letter codes,
    `peptide.build_peptide`), its hydrogens added, a ``Structure`` -- the
    builder's PeptideBuilder, the UI's optional package, skipped for,
    naming it (`process/testing.md` § 3)."""
    pytest.importorskip("PeptideBuilder")
    from molbuilder.peptide import build_peptide
    return build_peptide(sequence)


def water_with_an_assigned_origin(corner, positions=None,
                                  axis_kind=("isolated",) * 3):
    """Water in a typed 10 Å box, and the same with its origin assigned at
    ``corner`` through the Cell page's own op (`periodicity_gate.apply_edit`,
    ``box_corner``): ``(typed, assigned)``.  ``positions`` -- its atoms
    placed otherwise, as a person may place them (one pressed against
    another, say); ``axis_kind`` -- the box's kinds, a periodic cell say."""
    from molbuilder.periodicity_gate import apply_edit
    from molbuilder.structure import Structure
    at = positions if positions is not None else water_in_vacuum().positions
    typed = Structure(elements=["O", "H", "H"],
                      positions=np.array(at, dtype=float),
                      cell=np.eye(3) * 10.0, axis_kind=tuple(axis_kind))
    out, _ = apply_edit(typed, "box_corner", list(corner))
    return typed, out


def co2_in_engine_order(held=None):
    """The road's CO2 as a SIESTA vibration's decks hold it: sorted by its
    decks' order (`transport.sort.sort_by`, `kind_table.atom_order`), its
    order record on it -- its carbon held, or the atoms ``held`` names
    (an oxygen held keeps the sequence O O C)."""
    from molbuilder.kind_table import atom_order
    from molbuilder.transport.sort import sort_by
    spec = CO2 if held is None else {**CO2, "regions": {FROZEN_LABEL: held}}
    return sort_by(road_structure(spec),
                   atom_order("vibration", "siesta")).structure


def structure_saved(tree: Path, structure=None, *, frames: int = 1,
                    at: str = STRUCTURE) -> str:
    """``structure`` -- :data:`H2` unless given (:func:`road_structure`) --
    saved in the projects tree ``tree`` as a pair, through the codec, at
    ``at`` -- :data:`STRUCTURE` unless a test keeps several structures: what
    `molbuilder describe` takes, and the path it takes it by (returned).  ``frames`` > 1 saves it as a frame set, each
    frame moving its bridge (`transport.sort.REGION_BRIDGE`) and stating its
    weight, the frames' weights equal and summing to 1
    (`frameset.equal_weights`), as a frame set a transport calculation cites
    must (`model/structure.md` § 2.2f).  The structure at a place is the one
    the last call saved there; a calculation described from it holds its own
    copy."""
    from molbuilder.projects import populate_project_skeleton
    from molbuilder.workingcopy_structure import StructureCodec
    s = road_structure(H2 if structure is None else structure)
    if frames > 1:
        from molbuilder.transport.sort import REGION_BRIDGE
        moved = [s.positions.copy() for _ in range(frames)]
        for i, frame in enumerate(moved):
            frame[s.label(REGION_BRIDGE)] += 0.01 * i
        from molbuilder.frameset import equal_weights
        s = equal_weights(s.with_frames(moved))
    # THE ROAD'S PROJECT, MADE AS A PERSON MAKES ONE -- whole, by the
    # tree's one door -- the structure saved into its structure topic.
    project = tree / Path(at).parts[0]
    if not project.exists():
        populate_project_skeleton(project, project_name=project.name)
    StructureCodec().write(s, tree / at)
    return at


#: A PAIR'S KEYS ADDED SINCE A VERSION (`model/structure-molstruct.md` § 2,
#: its history): what a pair of an older version does not state.
PAIR_KEYS_SINCE = {"engine_offset": 10, "offset_by": 12, "customized": 11,
                   "n_frames_total": 11, "geometry_hash": 13,
                   "atom_order": 14, "atom_index_map": 15,
                   "species_labels": 16}


def as_version_wrote(sidecar: dict, version: int) -> dict:
    """A pair's sidecar, as this molbuilder wrote it, made the one the
    release writing ``version`` wrote: its version stated, the keys added
    since left out (:data:`PAIR_KEYS_SINCE`), and its writer stated only
    where a pair of that version states one -- none before the current
    version (`job-contracts.md` § 6.1b).  Edited in place, and returned."""
    from molbuilder.persist import WRITTEN_BY
    from molbuilder.sidecars import molstruct as msj
    sidecar["schema_version"] = version
    if version < msj.SCHEMA_VERSION:
        sidecar.pop(WRITTEN_BY, None)
    for key, since in PAIR_KEYS_SINCE.items():
        if version < since:
            sidecar.pop(key, None)
    return sidecar


def pair_of_version(pair: Path, structure, version: int) -> Path:
    """``structure`` written at ``pair`` by this molbuilder's codec, its
    sidecar then the one the release writing ``version`` wrote
    (:func:`as_version_wrote`) -- a person's file from before an upgrade,
    or after a downgrade.  ``pair``, returned."""
    import json
    from molbuilder.sidecars import molstruct as msj
    from molbuilder.workingcopy_structure import StructureCodec
    StructureCodec().write(structure, pair)
    side = msj.sidecar_path_for(pair)
    side.write_text(json.dumps(as_version_wrote(
        json.loads(side.read_text(encoding="utf-8")), version)),
        encoding="utf-8")
    return pair


def saved_by_name(tree: Path, structures: dict) -> dict:
    """``structures`` -- a name to a road row or a ``Structure`` -- each
    saved as :func:`structure_saved` saves one, at ``P/structure/<name>.xyz``
    (the name made a file name): the name to the path a tab opens it by,
    whole."""
    import re
    out, named = {}, {}
    for name, structure in structures.items():
        stem = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()
        if stem in named:
            raise ValueError(f"saved_by_name: {named[stem]!r} and {name!r} "
                             f"would both be saved as {stem}.xyz -- name "
                             "them apart")
        named[stem] = name
        out[name] = str(tree / structure_saved(
            tree, structure, at=f"P/structure/{stem}.xyz"))
    return out


def a_note_and_a_log(tree: Path) -> Path:
    """The projects tree ``tree`` with a project ``P`` holding a note,
    ``notes.txt``, and a megabyte log, ``big.log`` -- what the projects
    sidebar's page tests list, read and write; ``tree``, answered."""
    (tree / "P").mkdir()
    (tree / "P" / "notes.txt").write_text("hello\n")
    (tree / "P" / "big.log").write_text("x" * 1_000_000)
    return tree


def library_of(tree: Path) -> Path:
    """THE TREE'S PSEUDOPOTENTIAL LIBRARY -- `pseudos.CONVENTIONAL_LIBRARY`
    at the tree's root, as a person keeps it (`job-contracts.md` § 2.5a) --
    made when not there yet: the one maker every road helper asks."""
    from molbuilder.pseudos import CONVENTIONAL_LIBRARY
    lib = tree / CONVENTIONAL_LIBRARY
    lib.mkdir(exist_ok=True)
    return lib


def road_tree(tmp_path, monkeypatch, structure=None, *,
              engine: str = "siesta", frames: int = 1) -> Path:
    """THE TREE A TEST DESCRIBES IN, set up in one step: the one door
    pointed at ``tmp_path``'s projects tree (`conftest.point_the_one_door_at`),
    ``structure`` saved there (:func:`structure_saved`, ``frames`` its
    frames), for a SIESTA ``engine`` the pseudopotentials of its elements in
    the tree's library (`conftest.write_pseudos`) -- a PySCF calculation
    reads none, and its structure may hold an element the suite has no file
    for -- and the working folder beside the tree.  Returns the tree, for
    :func:`described`.  A real run's tree is set up by
    `support.real_runs.road_at`, the engine on the road."""
    from conftest import point_the_one_door_at, write_pseudos
    tree = point_the_one_door_at(tmp_path, monkeypatch.setenv)
    library = library_of(tree)
    structure_saved(tree, structure, frames=frames)
    if engine == "siesta":
        write_pseudos(library, sorted(set(road_structure(
            H2 if structure is None else structure).elements)))
    monkeypatch.chdir(tree.parent)
    return tree


#: THE ROAD'S RUN CARD, by engine: two ranks and one thread for SIESTA, one
#: thread for PySCF -- the launch shape :func:`described` states in a
#: calculation's job request unless its caller states another.  A run whose
#: shape is stated nowhere is refused at prep (`architecture.md` § 5.2).
RUN_CARD = {"siesta": {"mpi_np": 2, "omp_threads": 1},
            "pyscf": {"threads": 1}}


def described(tree: Path, bundle: "str | None" = None, *, name: str = "H2",
              calculation: str = "optimization", engine: str = "siesta",
              structure: str = STRUCTURE,
              stage_strategy: "str | None" = None, bias: str = "0",
              psml_lib: "str | None" = CONVENTIONAL_LIBRARY,
              refused: bool = False, said_too: bool = False, **blocks):
    """THE ONE MAKER OF A CALCULATION ON THE ROAD: `molbuilder describe`, in
    the projects tree ``tree`` the one door already points at, of the
    structure saved there (``structure``, the path from the projects root
    `describe` takes, :func:`structure_saved`'s by default) -- its folder
    ``bundle`` from the projects root, ``P/<its kind's topic>/<name>`` unless
    given (a second calculation in one tree takes a name or a folder of its
    own); for SIESTA, the pseudopotentials from the library ``psml_lib``
    names under the projects root -- the tree's own unless told another,
    ``None`` naming none (a calculation whose files lie beside it, or one
    that cites a run, which takes its library from that run).  Its
    ladder: a SIESTA optimization's shipped `publishable` one, unless
    ``stage_strategy`` names another (``""``: the one stage the template
    alone describes, as `describe` writes it told none); any other kind's
    own (a vibration's `freq`).  A TRANSPORT CALCULATION CITES the
    structure (`engines/transport.md` § 3.1) at ``bias`` (volts, as
    `--bias` takes them; several say `--no-low-bias-approximation`).

    THEN THE JOB REQUEST'S BLOCKS, EACH STATED: ``blocks`` as given -- the
    run card (``execution``), the allocation, the benchmark, what the
    calculation tells -- ``None`` leaving that block out; and the run card,
    unless given, the road's own (:data:`RUN_CARD`).  Returns the
    calculation's folder; with ``refused``, what `describe` said refusing;
    with ``said_too``, the folder and what `describe` said.

    THE SILENT FAILURE: a launch shape a maker states by habit -- a test
    moved from one maker of calculations to another ran on another rank
    count, and nothing it asserts said so."""
    told = (("--slot", f"junction={structure}", "--bias", bias,
             *(("--no-low-bias-approximation",) if "," in bias else ()))
            if calculation == "transport" else ("--structure", structure))
    strategy = (stage_strategy if stage_strategy is not None
                else "publishable"
                if calculation == "optimization" and engine == "siesta"
                else "")
    # THE KIND'S OWN TOPIC (the kind table's `topic`, `job-contracts.md`
    # § 2.5), where a person describes it.
    from molbuilder.kind_table import kind as _kind
    where = bundle or f"P/{_kind(calculation).topic}/{name}"
    r = molbuilder("describe", *told, "--bundle", where, "--engine", engine,
                   "--name", name, "--calculation", calculation,
                   *(("--stage-strategy", strategy) if strategy else ()),
                   *(("--psml-lib", psml_lib)
                     if engine == "siesta" and psml_lib is not None else ()))
    assert not (refused and said_too), "refused returns what was said"
    if refused:
        assert r.exit_code != 0, r.output
        return r.output
    assert r.exit_code == 0, r.output
    folder = tree / where
    request = read_request(folder)
    blocks.setdefault("execution", dict(RUN_CARD[engine]))
    for block, value in blocks.items():
        if value is None:
            request.pop(block, None)
        else:
            request[block] = value
    write_request(folder, request)
    return (folder, r.output) if said_too else folder


def prep_groups(calculation: Path, *groups, stages=(), more=(),
                target: str = "this", at_once: bool = False, taken=True):
    """The road's step that preps a calculation's groups for this machine --
    or for the machine ``target`` names -- for a test that needs it
    prepared: `jobset prep task` of each of ``groups``, in turn -- given
    ``at_once``, one prep of them all; given ``stages``, one prep of the
    groups those stages are in (:func:`group_words`) -- the words ``more``
    after.  Each answer asserted taken, the last handed back (none for no
    group); ``taken=False``, handed back as it is, for a test that reads a
    refusal.  A test whose subject is the prep command itself -- how it
    reads its words, which it refuses, what it prints as typed -- types it
    (`jobset`)."""
    calls = ([group_words(calculation, *stages)] if stages
             else [tuple(w for g in groups for w in ("--group", str(g)))]
             if at_once else [("--group", str(group)) for group in groups])
    r = None
    for words in calls:
        r = jobset("prep", "task", *words, "--bundle", calculation,
                   "--target", target, *more)
        if taken:
            assert r.exit_code == 0, r.output
    return r


def a_new_folder(tree: Path, under: str) -> str:
    """A calculation's folder nothing holds yet, from the projects root
    ``tree``: each calculation one of its own, in a tree a test describes in
    twice."""
    held = (tree / "P" / under).glob("JOB*")
    return f"P/{under}/JOB{1 + sum(1 for _ in held)}"


def fresh_calc_dir(root: Path, *, species=()) -> Path:
    """An empty folder for a calculation under the projects root ``root``
    -- the picker refuses anything outside it -- made as a person makes
    one: the project ``handover`` whole, as New project makes it
    (`projects.populate_project_skeleton`), then
    ``handover/optimization/probe_calc`` in its topic, for a hand-over or a
    Save to write into.  ``species``: the pseudopotentials a SIESTA calculation
    of them needs, beside it as a person leaves them
    (`conftest.write_pseudos`) -- the hand-over checks the folder it writes
    into (`web/handover-procedure.md` § 2.2)."""
    from molbuilder.projects import populate_project_skeleton
    project = root / "handover"
    if not project.exists():
        populate_project_skeleton(project, project_name=project.name)
    d = project / "optimization" / "probe_calc"
    d.mkdir(exist_ok=True)
    if species:
        from conftest import write_pseudos
        write_pseudos(d, list(species))
    return d


def handed_over(client, folder: Path, body: dict):
    """A hand-over SENT AS THE PAGE SENDS IT (`lib/task-handover.js`): the
    door's body with the folder it writes into (`dest`) -- the door writes
    every file or none and answers what it wrote
    (`web/handover-procedure.md` § 2) -- and what it wrote, read back from
    the folder: ``(answer, the hand-over, the template's text)``."""
    import json
    from molbuilder.runfiles import TASK_HANDOVER_FILE
    from molbuilder.template_file import template_path
    r = client.post("/api/task-setup/handover",
                    json=dict(body, dest=str(folder)))
    out = r.get_json()
    assert r.status_code == 200 and out["ok"], out
    return (out, json.loads((folder / TASK_HANDOVER_FILE).read_text()),
            template_path(folder, out["label"]).read_text())


def carried_into_runs(tree: Path, runs: int = 2, *, row=None,
                      name: str = "H2") -> list:
    """THE ROAD A STRUCTURE'S RUN RECORDS TRAVEL (`model/structure.md`
    § 2.2a): ``row`` -- :data:`H2` unless given, the structure
    :func:`road_tree` saved -- described in ``tree`` as an optimization and
    its first stage prepped, the structure its run's view gives saved in the
    tree as a person saves one from the Results tab, and a calculation
    described on that pair and prepped -- ``runs`` calculations in all, each
    on the pair the one before left.  Returns, for each, ``(its folder, its
    run, the structure its run's view gives, the path that structure was
    saved at)``: the first carries its run's record, each later one the
    records the pair it was described on carried, in its record history.
    NOT RUN: the record is the deck's, which prep writes (the suite reaches
    no engine)."""
    from molbuilder.runs import run_of, view_of
    out, at = [], STRUCTURE
    for n in range(runs):
        bundle = described(tree, name=f"{name}-{n + 1}", structure=at,
                           stage_strategy="")
        prep_groups(bundle, 1)
        run = run_of(stage_file(bundle, "coarse", deck_role("siesta")))
        came_out = view_of(run).onto(road_structure(row or H2))
        at = structure_saved(
            tree, came_out, at=f"P/structure/{name.lower()}-from-run-{n + 1}.xyz")
        out.append((bundle, run, came_out, tree / at))
    return out


def described_and_prepared(tmp_path, monkeypatch, struct, engine, *,
                           calculation="optimization", template=None,
                           overrides=None, hand_edit=None, refused=False,
                           said_too=False):
    """`molbuilder describe` of ``struct``, then `jobset prep task` of its
    first rung: ``(the calculation, that stage, the deck's text)``.  Each call
    is a calculation of its own, in a folder of its own.  An optimization's
    ladder is its engine's shipped one, a vibration's its own; ``template`` is
    what the person set in its template, ``overrides`` what its first stage
    says over that, through Task setup's Save, ``hand_edit(calculation)`` a
    file changed by hand.

    ``refused`` expects the step that refuses -- Save, for ``overrides``, else
    prep -- and returns what it said in place of the deck; ``said_too`` returns
    what prep said too, after the deck: a warning said and the deck written
    as set."""
    from molbuilder.jobset.naming import stage_home
    from molbuilder.task import of as task_of
    # AS A PAIR, through the codec: the cell, the vacuum and the frozen set
    # live in the sidecar, and a bare `.xyz` would hand prep a molecule in the
    # default box -- a different structure from the one described.
    from molbuilder.kind_table import kind as _kind
    tree = road_tree(tmp_path, monkeypatch, struct, engine=engine)
    dest = described(
        tree, a_new_folder(tree, _kind(calculation).topic), name="JOB",
        engine=engine,
        calculation=calculation,
        stage_strategy="publishable" if calculation == "optimization" else None)
    stage = task_of(dest).stages[0].name
    if template:
        set_by_the_person(dest, template)
    if hand_edit is not None:
        hand_edit(dest)
    if overrides:
        saved = save_both(dest,
                          description_with_overrides(dest, {stage: overrides}),
                          read_request(dest))
        if refused:
            assert saved.status_code == 400, saved.get_json()
            return dest, stage, saved.get_json()["error"]
        assert saved.status_code == 200, saved.get_json()
    r = prep_groups(dest, stages=(stage,), taken=False)
    assert not (refused and said_too), "refused returns what was said"
    if refused:
        assert r.exit_code != 0, r.output
        return dest, stage, r.output
    assert r.exit_code == 0, r.output
    # THE DECK BY ITS NAME, through the catalogue -- not the first file with
    # the suffix: a stage directory may hold other `.py` files than the deck
    # (a person's own scripts may).
    home = stage_home(dest, task_of(dest), stage)
    deck = home.dir / home.names.name(deck_role(engine))
    if engine == "siesta" and calculation == "vibration":
        # ONE RUN IN PHASES: each phase's deck in its folder below the
        # stage (`engines/vibration-siesta-run.md` § 2) -- the force-constant
        # phase's is the one the offset rule speaks of.
        from molbuilder.siesta.vibration_deck import FC_PART
        deck = home.dir / FC_PART / deck.name
    if engine == "siesta":
        from molbuilder.parse.fdf import read_deck
        text = read_deck(deck)
    else:
        text = deck.read_text()
    return (dest, stage, text, r.output) if said_too else (dest, stage, text)


def until(holds, *, within: float, what: str, pause=None):
    """``holds()``, within ``within`` seconds -- a run's own files read as
    it goes: what it last answered.  ``pause`` waits between looks, half a
    second by default; a browser test passes the page's own wait, so the
    page's events -- a request it routes among them -- go on meanwhile."""
    import time
    end = time.monotonic() + within
    while not (held := holds()):
        assert time.monotonic() < end, f"{what}: not within {within} s"
        (pause or (lambda: time.sleep(0.5)))()
    return held


#: WHAT THE TEST'S OWN SHELL WOULD SLIP INTO A RUN SCRIPT AHEAD OF ITS
#: RECORD: a script every non-interactive bash reads first (``BASH_ENV``),
#: and an environment already active (``CONDA_PREFIX``, which the job's
#: python is looked up under, `runwrap.env_python_check`).  A run script a
#: test starts runs without them, so it enters only what its record says.
SHELL_CARRIED = ("BASH_ENV", "CONDA_PREFIX")


def prepared_here(tmp_path, monkeypatch, activation: str,
                  name: str = "H2here", calculation: str = "optimization",
                  stage: str = "coarse", engine: str = "siesta"):
    """An H2 calculation on ``engine`` prepared for this machine
    (:func:`described`), whose record says a shell enters its
    environment with ``activation`` -- the line its run script runs once
    its session log is open, before anything else -- its ``stage``'s group
    prepared: ``(the calculation, the stage's run's folder, the stage's
    names)``.  No engine runs on this road."""
    from conftest import write_machine_record
    from molbuilder.jobset.materialize import latest_attempt
    from molbuilder.jobset.naming import stage_home
    from molbuilder.task import of as task_of
    for var in SHELL_CARRIED:
        monkeypatch.delenv(var, raising=False)
    write_machine_record(env_init={"activation": activation,
                                   "preamble": "true"})
    bundle = described(road_tree(tmp_path, monkeypatch, engine=engine),
                       engine=engine, calculation=calculation, name=name)
    prep_groups(bundle, stages=(stage,))
    home = stage_home(bundle, task_of(bundle), stage)
    return bundle, latest_attempt(home.dir), home.names


def done_files(run: Path, index, *rels) -> None:
    """Each point of ``index`` at ``rels`` stamped ended with exit 0 and the
    files it must hold left in its folder of ``run``, as its run leaves a
    point done; the caller writes the index."""
    for e in index["points"]:
        if e["rel"] in rels:
            e.update(started="t", ended="t", exit=0)
            for held, _words in e["must_hold"]:
                place = run / e["rel"] / held
                place.parent.mkdir(parents=True, exist_ok=True)
                place.write_text("x\n")


def prepared_on_the_target(tmp_path, monkeypatch, env, name: str):
    """FIELD TIER: an H2 SIESTA relaxation prepared on this machine, the
    target -- ``env``, its record as the probe wrote it, written as this
    machine's -- the queue, wall and memory its header carries stated in
    its request (`architecture.md` § 5.2: stated nowhere, prep refuses), on
    the record's first queue; its ``coarse`` group prepared: the
    calculation, its copy of the record taken (`configuration.md` M-3).
    Skipped where the record names no queue."""
    from molbuilder.scheduler import machine_scope_path, write_environment
    write_environment(env, machine_scope_path())
    if not env.domains:
        pytest.skip("a record that names no queue sends no job")
    calc = described(road_tree(tmp_path, monkeypatch, engine="siesta"),
                     name=name, calculation="optimization", engine="siesta",
                     allocation={"domain": env.domains[0].name,
                                 "time": "0-00:05:00", "mem": "1G"})
    prep_groups(calc, stages=("coarse",))
    return calc


@dataclass(frozen=True)
class Typed:
    """What `molbuilder <words>` answered in the test's process
    (:func:`typed_here`): its exit -- 0 for an answer -- and what it
    printed on each stream."""
    code: int
    out: str
    err: str

    @property
    def notes(self) -> list:
        """The notes it said after its answer, ``note: <words>`` each
        (`execution/job-contracts.md` § 6.1b)."""
        return [ln[len("note: "):] for ln in self.err.splitlines()
                if ln.startswith("note: ")]

    @property
    def printed(self) -> str:
        """Every line it printed but its notes, as one line of words."""
        return " ".join(" ".join(
            ln for ln in (self.out + "\n" + self.err).splitlines()
            if not ln.startswith("note: ")).split())

    @property
    def said(self) -> str:
        """Everything it printed, its notes among it, as one line of
        words."""
        return " ".join((self.out + "\n" + self.err).split())


def typed_here(capsys, *words) -> Typed:
    """`molbuilder <words>` as a person types it, by the command line's own
    door (`cli.main`) in the test's process -- where a test's stand-ins
    hold -- a refusal its ``Error:`` line and exit 1."""
    from molbuilder.cli import main
    capsys.readouterr()
    try:
        code = main([str(w) for w in words])
    except SystemExit as exc:
        code = exc.code
    out, err = capsys.readouterr()
    return Typed(code=code or 0, out=out, err=err)


def served():
    """The web server, on the tree the test set up -- made after it, as a
    person starts it over their tree: a test client of THE app a test serves
    (`conftest.web_client`, `app`), every one made here.  Its sections --
    sign-in, admin, rate limit -- from no file (``config={}``): the
    developer's own may turn sign-in on, and the rate limit's defaults let
    this machine's own address through (`web/rate_limit.py`), which is the
    test client's."""
    from molbuilder.web.app import create_app
    return create_app(config={}).test_client()


def a_supervisor_here(monkeypatch) -> None:
    """A `serve start` supervisor holding this server's port, stood in for
    the gate on running code (`admin.refuse_running_code`,
    `ops/access-control.md` § 2.0) -- it reads a live server's pidfile --
    the rest of the gate asked as it stands."""
    from molbuilder.web import admin
    monkeypatch.setattr(admin, "is_supervised", lambda: True)


def said_of(answer) -> list:
    """The notes a server's answer carries -- ``X-Molbuilder-Said``, a JSON
    list (`execution/job-contracts.md` § 6.1b)."""
    import json
    return json.loads(answer.headers.get("X-Molbuilder-Said") or "[]")


@contextmanager
def left_in_the_background(*words):
    """`jobset launch <words> --mode direct --yes`, left in the background
    as a person leaves it: its one job's address, the run's process group
    killed outright and reaped on the way out, whatever the test met -- no
    run outlives its test."""
    import signal
    from molbuilder.joblist import every
    r = jobset("launch", *words, "--mode", "direct", "--yes")
    jobs = every()
    try:
        assert r.exit_code == 0 and len(jobs) == 1, (r.output, jobs)
        yield jobs[0]
    finally:
        for job in jobs:
            try:
                os.killpg(job.pid, signal.SIGKILL)
                os.waitpid(job.pid, 0)
            except (ProcessLookupError, ChildProcessError):
                pass


@contextmanager
def waited_on_at_a_terminal(*words):
    """`jobset launch <words> --mode direct --foreground --yes`, waited on
    at a terminal of its own -- the real command in a process of its own,
    as every test that runs it in its own process starts it -- while the
    test asks from another: its one job's address once it is on file, the
    launch's process group killed outright and reaped on the way out --
    no run outlives its test."""
    import signal
    import subprocess
    import sys
    from molbuilder.joblist import every
    proc = subprocess.Popen(
        [sys.executable, "-m", "molbuilder.cli", "jobset", "launch",
         *map(str, words), "--mode", "direct", "--foreground", "--yes"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True, cwd=Path(__file__).resolve().parents[2])
    jobs = []
    try:
        jobs = until(every, within=60, what="the launch's address on file")
        assert len(jobs) == 1, jobs
        yield jobs[0]
    finally:
        for pid in [proc.pid] + [job.pid for job in jobs]:
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        proc.wait()


def killed_outright(job) -> None:
    """A run here's process group sent SIGKILL -- which no shell can catch
    -- and the run gone, as `molbuilder jobs` asks it."""
    import signal
    from molbuilder.joblist import going_here
    os.killpg(job.pid, signal.SIGKILL)
    until(lambda: going_here(job) is False, within=15,
          what="its process gone")


def read_request(bundle: Path) -> dict:
    """The calculation's ``job-request.json``, as it lies."""
    import json
    return json.loads((bundle / JOB_REQUEST_FILE).read_text())


def write_request(bundle: Path, request: dict) -> None:
    """The calculation's ``job-request.json``, written as a person edits it."""
    import json
    (bundle / JOB_REQUEST_FILE).write_text(json.dumps(request, indent=2))


def one_rank(bundle: Path, **card) -> None:
    """The calculation's run card: one rank, one thread -- the shape a run
    states (`architecture.md` § 5.2) -- and what else ``card`` states."""
    request = read_request(bundle)
    request["execution"] = {**request.get("execution", {}), "mpi_np": 1,
                            "omp_threads": 1, **card}
    write_request(bundle, request)


def folder_answer(client, folder: Path) -> dict:
    """Task setup's one answer about ``folder``, as the page reads it
    (`/api/task-setup/folder`, `web/task-setup.md` § 2.1)."""
    r = client.get("/api/task-setup/folder", query_string={"dir": str(folder)})
    assert r.status_code == 200, r.get_json()
    return r.get_json()


def read_as(bundle: Path, client) -> dict:
    """What each record was when the page read the folder -- the folder
    answer's ``read_as``, which Save compares (`web/task-setup.md` § 8)."""
    return folder_answer(client, bundle)["read_as"]


def declare_bench(calculation: Path, axes: dict) -> None:
    """``axes`` as the benchmark the job request declares
    (`execution/generator.md` § 4.3a)."""
    request = read_request(calculation)
    request["bench"] = axes
    write_request(calculation, request)


def one_stage_h2(tmp_path, monkeypatch):
    """The description a job request is read beside (`job-request.md`
    § 3), and the request written with it -- the road's H2 as `molbuilder
    describe` writes it (:func:`described`), the one stage its template
    alone describes, no run card: ``.task``, ``.request``."""
    from types import SimpleNamespace

    from molbuilder.task import of as task_of
    bundle = described(road_tree(tmp_path, monkeypatch), stage_strategy="",
                       execution=None)
    return SimpleNamespace(task=task_of(bundle), request=read_request(bundle))


def request_with(h2, **blocks):
    """A job request for :func:`one_stage_h2`'s description, ``blocks``
    over the request written with it, as a person adds them -- read by the
    job request's reader (`job_request.from_dict`)."""
    from molbuilder.job_request import from_dict
    return from_dict({**h2.request, **blocks}, h2.task)


def as_the_page_saves(client, folder: Path):
    """What the page saves for the hand-over in ``folder``: the description
    and the job request the folder answer proposes, each as its writer writes
    it (`web/handover-procedure.md` § 5) -- ``(task, request)``, objects a
    test edits as a person does before Save."""
    import json
    proposed = folder_answer(client, folder)["proposed"]
    return json.loads(proposed["task"]), json.loads(proposed["request"])


def save_both(bundle: Path, task: dict, request: dict, client=None):
    """``task`` and ``request`` through Task setup's Save -- the page's
    door, which writes both (`execution/job-request.md` § 7), naming what
    each record was when the page read the folder."""
    import json
    client = client or served()
    return client.post("/api/task-setup/save",
                       json={"dest": str(bundle), "text": json.dumps(task),
                             "request_text": json.dumps(request),
                             "read_as": read_as(bundle, client)})


def a_machine_with_queues(tmp_path, monkeypatch, domains,
                          **record) -> Path:
    """This machine's record names ``domains`` (`scheduler.Domain` rows) --
    and ``record``'s other fields, when given -- and a SLURM scheduler whose
    submit command, where the record says it is, writes down each call and
    REFUSES it, in molbuilder's words; its query command likewise, and its
    cancel command writes each call down and takes it, saying nothing --
    each written to a file of its own (:func:`queries_made`,
    :func:`cancels_made`).  Returns the file each submit is written to, one
    line each: ``<where it was run> | <its arguments>``.

    THE COMMAND IS THE RECORD'S, AND IT IS NOT ON PATH (`configuration.md`
    M-2, `scheduler.md` § 6a): the `sbatch` first on PATH stays the suite's
    own, which refuses in other words and writes nothing down -- so a launch
    that ran whatever PATH finds instead of what the machine's record names
    sends no call here, and says the suite's words.

    NO SCHEDULER TEXT (user, 2026-10-06: *"there should be no assumption
    what so ever about the text returned by slurm ... the whole default test
    set should never be based on fabricated text"*).  What a
    scheduler answers is read where one answers -- the field tier
    (`tests/field/`, `testing.md` § 0).  Refusing also keeps the basic suite
    from sending a real job when it runs on a cluster's login node."""
    import dataclasses
    from conftest import write_machine_record
    bin_dir = tmp_path / "scheduler-bin"
    bin_dir.mkdir()
    calls = tmp_path / "sbatch-calls.log"
    refused = ('echo "the basic tests send nothing to a scheduler -- what '
               'one answers is the field tier\'s (testing.md 0)" >&2\n'
               "exit 1\n")
    stood_in = {}
    for command, log, then in ((SLURM.submit, calls, refused),
                               (SLURM.query, _query_calls(calls), refused),
                               (SLURM.cancel, _cancel_calls(calls),
                                "exit 0\n")):
        f = stood_in[command] = bin_dir / Path(command).name
        f.write_text("#!/bin/sh\n"
                     f'echo "$(pwd) | $*" >> "{log}"\n' + then)
        f.chmod(0o755)
    write_machine_record(
        scheduler=dataclasses.replace(
            SLURM, submit=str(stood_in[SLURM.submit]),
            query=str(stood_in[SLURM.query]),
            cancel=str(stood_in[SLURM.cancel])),
        domains=list(domains), **record)
    return calls


def _cancel_calls(calls: Path) -> Path:
    """Where :func:`a_machine_with_queues`' cancel writes its calls down,
    beside its submit's ``calls``."""
    return calls.with_name("cancel-calls.log")


def _query_calls(calls: Path) -> Path:
    """Where :func:`a_machine_with_queues`' query writes its calls down,
    beside its submit's ``calls``."""
    return calls.with_name("query-calls.log")


def cancels_made(calls: Path):
    """The cancels written down so far by :func:`a_machine_with_queues`'
    cancel -- ``calls`` the file it returned -- as ``(where, argv)``."""
    return calls_made(_cancel_calls(calls))


def queries_made(calls: Path):
    """The questions written down so far by :func:`a_machine_with_queues`'
    query -- ``calls`` the file it returned -- as ``(where, argv)``."""
    return calls_made(_query_calls(calls))


def two_queues():
    """A cluster's two queues on one partition, the rows
    :func:`a_machine_with_queues` names: `debug`, 15 minutes, and `htc`,
    4 hours."""
    from molbuilder.scheduler import Domain
    return [Domain(name="debug", partition="htc", qos="debug",
                   max_time="0-00:15:00"),
            Domain(name="htc", partition="htc", qos="public",
                   max_time="0-04:00:00")]


def _submits(word: str) -> bool:
    """Whether ``word`` is the SLURM submit command a road record names --
    the scheduler table's, by its bare name or its full path, as the road's
    records name it."""
    return Path(word).name == Path(SLURM.submit).name


def sbatch_line(output: str):
    """The `sbatch` line a launch showed -- in its question, or as a dry
    run's ``WOULD run`` -- as its arguments, from its command on."""
    for ln in output.splitlines():
        words = ln.split()
        at = next((i for i, w in enumerate(words) if _submits(w)), None)
        if at is not None:
            return [w for w in words[at:] if not w.startswith("[")]
    raise AssertionError(f"no sbatch line shown:\n{output}")


def calls_made(calls: Path):
    """The `sbatch` calls written down so far, as ``(where, argv)``."""
    if not calls.is_file():
        return []
    out = []
    for line in calls.read_text().splitlines():
        where, _sep, argv = line.partition(" | ")
        out.append((Path(where), argv.split()))
    return out


# --------------------------------------------------------------------- #
#  ONE RUNNER FOR A CONTRACT'S CASE TABLE                               #
# --------------------------------------------------------------------- #
#
# A contract's cases are rows of a TOML table (`tests/data/<contract>.toml`),
# and every row runs down the road a person runs -- `molbuilder describe`, the
# description and the target's record written as the row says, `prep`,
# `launch --dry-run` -- checking the layers it names (`docs/process/testing.md`
# § 6):
#
#   1. ALLOWED OR REFUSED, in its words -- at prep (`refused`, a sentence or a
#      list of them; `said`) or at
#      launch (`launch_refused`, the same; `listing`) -- a dry run, unless
#      `launch_sends` sends it (answered `--yes`), which a row does only to
#      be refused: a launch that runs starts an engine, and a test that
#      reads what an engine wrote is an end-to-end test (plan § 5y); the
#      basic tests send nothing to a scheduler either, whose `sbatch`
#      refuses (W57 T1) -- what molbuilder put to the record's scheduler
#      (`scheduler_called`: each call its submit command was given, in order,
#      as the words each carries) -- and what the launch left
#      (`launch_writes_nothing`: every file under the calculation as it was;
#      `after_launch`: the after-prep checks below, asked again);
#   2. WHAT IS PRODUCED -- of a SIESTA vibration, the files of the call
#      `part` names (its folder: `relax`, `fc` or `optical`) -- the
#      `.sbatch` header (`header`, or
#      `header_absent`), the deck (`deck`; `deck_says`, what the engine
#      reads for each keyword it names -- a SIESTA deck through the one fdf
#      reader, `parse.fdf.read_fdf`, its comments skipped, a PySCF deck's
#      assignments at the top level as Python runs them, the last one
#      standing; `deck_reads`, what the one fdf reader's
#      `parse_fdf_params`, the reader every consumer of a deck asks, reads
#      from it, field by field; and `bench_marks`, its BENCH-MARKS block's
#      fields as `deck_record.read_bench_marks_block` reads them), the run
#      script
#      (`run_sh`), each
#      with a `_lacks` twin -- and the first three with an `_order` twin
#      (lines standing in that order) and a `_once` twin (lines standing
#      once each); the `sbatch` line launch shows (`line`,
#      `line_lacks`); a benchmark's trials (`bench_gres`, their headers'
#      `bench_header` and `bench_header_lacks`).
#
# INPUTS: `engine` (siesta | pyscf); `bias` -- a transport calculation's, as
# `--bias` takes it, its `structure` cited; `groups` -- each stage's group, in
# order, over the ones `molbuilder describe` gave; `stage_run` -- a stage's
# own run card, `{name = {...}}`; `run` -- the calculation's run card, the
# job request's `execution`, over the table's `run_base` for the engine (a
# row with `bench`: its own `run` alone); `allocation` -- the job request's
# `allocation`, over the table's `allocation_base` where the
# machine has a scheduler; `run_unset` / `allocation_unset` -- base keys a row
# takes away; `template` -- values in the template, the person's
# (`set_by_the_person`; SIESTA's over the table's `siesta_template`), a
# run setting among them onto the run card; `bench` -- the job request's `bench`, then
# `prep bench`; `bench_allocation` -- the job request's `bench_allocation`,
# the benchmark's own queue and time limit; `notify` -- the job request's
# `notify`, when the calculation
# speaks up;
# `machine_config` -- THIS machine's `molbuilder.json`; `prep` / `launch` --
# the flags typed (launch
# with `--mode submit`, unless `launch_mode` names another -- "" for none, so
# the config's `launch.mode` decides; of the stage `launch_stage` names,
# `coarse` unless it names another -- "" for none, the stage left out);
# `machine` -- "this" (this machine IS
# the target, its record
# listing `queues`), "named" (this machine is a workstation; the target is a
# record named `sol` listing `queues`), "workstation" (no queues at all) or
# "unprobed" (this machine never probed: no record at all), the table's own
# `machine` unless the row names one;
# `record` -- more fields of THIS machine's record; `queues` -- replaces the
# table's menu;
# `probe` -- the record made as a person makes it instead, by `jobset probe
# --write --yes`, once per list of flags, in order, after `machine_config`
# and over `record` when the row gives them; a `--name` among the flags names
# the target.  A probe given as a table, `{flags = [...], answers = "n\n"}`,
# runs WITHOUT `--yes` and is typed `answers` at its questions ("" is EOF);
# `probe_refused` -- the last probe is
# refused, saying each of these, and the row ends there.  A probe row's
# machine holds the `molbuilder.json` `envs init-config` leaves -- its
# `env_init` -- unless `machine_config` gives the file;
# `unwritable` / `launch_unwritable` -- the named stage's folder one
# nobody may write while the row's prep, or its launch, runs: a write that
# fails (made writable again before the row's checks); `ledger_lacks`
# (beside `ledger_holds`) -- decisions the ledger must not hold;
# `saved_first` -- the folder's state saved before anything else, as a person
# saves it (`molbuilder checkpoint init`); `before` -- the verbs a person typed
# first, each a list of words (`["prep", "task", "--group", "1"]`), the calculation
# and the target named as the row's own prep names them; `changed` -- the
# records then changed: `template`, `{name = value}`, in the template's file as a person
# changes it (no run setting); and through Task setup's Save, blocks of the
# job request (`{execution = {...}}`), and `overrides`,
# `{stage = {name = value}}`, into the description (`_road_changed`); `removed` / `added` -- the
# stages then removed, or added (`{name, at}`, `at` the place, the end when
# absent), through the same Save; `regrouped` -- each stage's group set
# anew, one number a stage, through the same Save, and `regroup_refused` --
# what Save's refusal of it says, a job request its preflight refuses, `400`,
# the row ending there; `saved_says` -- what Save, taken, says the row's
# `changed`, `removed` or `regrouped` means for what has run (its answer's
# `ran`, `web/task-setup.md` § 8), the row ending there (`_saved`), its way
# back restoring the state whose note ends with `restores_state`;
# `source_edited` --
# `{atom, line}`: the calculation's structure file edited by hand after it was
# described, its `atom`-th atom line replaced by `line`, its sidecar
# untouched; `held_edited` -- its held atoms set anew after it was
# described, written back through the codec; `source_sidecar_version` -- the
# version its structure copy's sidecar states, set as an older molbuilder
# wrote it (`_road_source_sidecar_version`); `shipped_before` -- a release,
# `"2.77.19"`: the stage's newest run made as one that release launched would
# hold it (`_road_shipped_before`); `own_warm_files` -- the calculation's own restart-file
# list, the engine's
# copied beside `task.json` with `withhold` / `add` / `resumes`
# (`_road_own_warm_files`),
# before anything is prepared; `stage` -- the
# stage (or a list of stages) the row's prep names, `coarse` unless given --
# typed as the group each is in;
# `calculation` -- the kind `molbuilder describe` describes, an optimization unless
# given; `structure` -- the structure it describes, H2 unless given
# (`road_tree`: `elements`, `positions`, `regions`, `cell`,
# `axis_kind`, `engine_offset`); `stage_strategy` -- the ladder `molbuilder describe` is told,
# `publishable` for a SIESTA optimization unless given, `""` for the one
# stage the template alone describes.
#
# AFTER PREP, whatever it answered: the folders it left (`made`, paths
# under the calculation that exist; `made_lacks`, ones that do not;
# `made_says`, `{path: lines}` -- a file it made and the lines it holds,
# read as `run_sh`'s are), the
# files it left as they were (`kept`: paths under the calculation whose
# bytes and write time are the same before and after the row's prep), every
# file the Task setup card names for a stage on disk as it names it
# (`card_written`: `{stage, moments}` each -- :func:`card_written`), the
# atoms each of its progress logs states the run holds, read back by
# the log's own reader (`progress_log_holds` -- `_road_progress_log_holds`),
# the targets they hand the Watch tab (`progress_log_targets`),
# whether each stage runs as a run of points before any prep, and the words the
# run card says it in (`points_before_prep`: `{stage = words}`, `""` for a stage
# that runs once -- :func:`points_before_prep`),
# that a stage just prepared compares clean, its points as its row holds them
# (`points_compared`, the stage -- `_road_points_compared`),
# what a person's script reads of each log's run, which has written no step
# (`steps_read`: `{elements, listed_by}` -- `_road_steps_read`),
# the files each stage's job declares it carries from a run it continues,
# as the plan states it and its reader reads it -- the declaration, which
# the launch's `warm_carry` then judges pair by pair (`plan_carries`,
# `{stage = [file, ...]}` -- `_road_plan_carries`), the
# folder's saved states, newest first
# (`saved_states`, their notes -- `{stamp}` standing for the time a note
# leads with, `2026-10-03 14:05:12`), what `status` says of the calculation
# (`status_says`, and what it does not, `status_lacks`), and the decisions
# its ledger holds (`ledger_holds` -- a decision, or a verb's, `"launch
# continues"`, or a table naming one with its facts, `{decision = "launch
# launched", time = "3h"}`);
# a prep, refused or not, says nothing of `said_lacks`, and each of
# `said_once` once; each of `noted` is among the notes it says of the files
# it read (`execution/job-contracts.md` § 6.1b: a version, a key not read --
# the command line's `note:` lines).  `both_doors`: the page's prep door on the same folder as it
# stood serves the lines the terminal printed (`_road_both_doors`:
# `preview_said`, `preview_lacks`, `preview_group_header`, `page_found_once`,
# `page_stage_found`).
# THEN, refused or not: the description saved through Task setup's Save with
# `saved`'s fields changed (`{shape = "flat"}`) -- refused, with
# `save_refused`'s words, with `save_status`, 409 unless the row says (400:
# the description's own reader refused it) -- or taken.
#
# 0 · WHAT THE PROBE RECORDS, checked before anything else: what it says
# (`probe_said`, lines any of the probes printed) and what the record it
# wrote holds (`record_says`, a table of the record's fields, nested as the
# file nests them; `record_lacks`, the fields it leaves out;
# `record_declared`, the facts its `source` says were declared -- `flag`
# among the note's parts, `configuration.md` M-1;
# `record_stamped`, its `detected_at` is the last probe's own -- M-6: the
# stamp follows the probe whatever survives; `record_found_on_path`, each
# scheduler command the record names where PATH finds it by the name the
# contract gives it -- `{submit = "sbatch"}`: the full path `shutil.which`
# answers where the probe ran).  `probe_path_lacks` -- the
# commands the probe finds NOT on PATH where it runs (`["sbatch"]`: a
# workstation, or a node whose scheduler is elsewhere), the only place PATH
# is read: discovery (`scheduler.md` § 6a).  A row about the record alone
# ends there: `ends_at = "probe"`.


def _road_target(table, case, tmp_path, monkeypatch) -> str:
    """The machine the case preps for, recorded as a probe records one --
    and the name `--target` takes for it."""
    from conftest import write_machine_record
    from molbuilder.scheduler import Domain, Topology
    if "probe" in case:
        # A MACHINE SET UP THE WAY MOLBUILDER SETS ONE UP: `envs init-config`
        # leaves `env_init` in its molbuilder.json, which the probe requires
        # (`configuration.md` § 4) -- unless the row gives the file itself.
        _write_machine_config({"machine_config": {"env_init": {
            "activation": "conda activate", "preamble": "true"}}, **case})
        if "record" in case:
            write_machine_record(**case["record"])
        if case.get("probe_path_lacks"):
            from support.machines import path_without
            monkeypatch.setenv("PATH",
                               path_without(*case["probe_path_lacks"]))
        from datetime import datetime, timezone
        said, named = [], []
        for step in case["probe"]:
            flags, answers = ((step["flags"], step.get("answers", ""))
                              if isinstance(step, dict) else (step, None))
            # The stamp is to the second, as the probe writes it.
            began = datetime.now(timezone.utc).replace(microsecond=0)
            r = jobset("probe", "--write",
                       *(["--yes"] if answers is None else []), *flags,
                       input=answers)
            if "probe_refused" in case and step is case["probe"][-1]:
                assert r.exit_code != 0, _one_line(r)
                for words in case["probe_refused"]:
                    assert words in r.output, _one_line(r)
                return "this"
            assert r.exit_code == 0, _one_line(r)
            said.append(r.output)
            if "--name" in flags:
                named.append(flags[flags.index("--name") + 1])
        target = named[-1] if named else "this"
        _road_probe_layer(case, said, target, began)
        return target
    queues = [Domain.from_row(q)
              for q in case.get("queues", table.get("queues", []))]
    record = dict(case.get("record", {}))
    where = case.get("machine", table.get("machine", "this"))
    if where == "unprobed":
        # NEVER PROBED: the record the suite writes for every test, gone.
        from molbuilder.scheduler import machine_scope_path
        Path(machine_scope_path()).unlink(missing_ok=True)
        return "this"
    if where == "this":
        a_machine_with_queues(tmp_path, monkeypatch, queues, **record)
        return "this"
    write_machine_record(**record)          # this machine: no queue at all
    if where == "workstation":
        return "this"
    write_machine_record(name="sol", scheduler=SLURM, domains=queues,
                         topology=Topology(sockets=2, cores_per_socket=24))
    return "sol"


def _road_probe_layer(case, said, target, began) -> None:
    """0 · what the probe said, and what the record it wrote holds --
    ``began``, when its last probe started."""
    import json
    from datetime import datetime
    for words in case.get("probe_said", []):
        assert any(words in out for out in said), \
            f"probe_said: {words!r} in none of: {_one_line(said[-1])}"
    from molbuilder.scheduler import machine_scope_path, named_environment_path
    path = (machine_scope_path() if target == "this"
            else named_environment_path(target))
    record = json.loads(path.read_text())
    if "record_says" in case:
        _road_holds(record, case["record_says"], "record")
    for key in case.get("record_lacks", []):
        assert key not in record, f"record.{key} is {record[key]!r}"
    for role, name in case.get("record_found_on_path", {}).items():
        import shutil
        found = shutil.which(name)
        assert found and record["scheduler"].get(role) == found, \
            (f"record.scheduler.{role} is {record['scheduler'].get(role)!r}, "
             f"not {name!r} where PATH finds it ({found!r})")
    for fact in case.get("record_declared", []):
        note = record["source"].get(fact, "")
        assert "flag" in note.split("+"), \
            f"record.source.{fact} is {note!r}: it does not say declared"
    if case.get("record_stamped"):
        stamp = record["detected_at"]
        assert stamp and datetime.fromisoformat(stamp) >= began, \
            f"record.detected_at is {stamp!r}, older than its probe ({began})"


def ladder_edited(case, bundle) -> bool:
    """The stages a person removes (``removed``) or adds (``added`` --
    ``{name, at, overrides}``, ``at`` the place, the end when absent;
    ``overrides`` what the stage sets of its own, which the description then
    varies, `engines/stages.md` § 6.2), written through Task setup's Save as
    the page writes them -- taken, what it means for what has run said
    (:func:`_saved`)."""
    import json
    task = json.loads((bundle / TASK_FILE).read_text())
    request = read_request(bundle)
    groups = {n: e["group"] for n, e in request["stages"].items()}
    gone = set(case.get("removed", ()))
    task["stages"] = [st for st in task["stages"] if st["name"] not in gone]
    for new in case.get("added", ()):
        # A NEW STAGE, A NEW GROUP, every stage below it moved one on -- as
        # the page adds one (`task-setup.md` § 5.3).
        at = new.get("at", len(task["stages"]))
        g = groups[task["stages"][at - 1]["name"]] + 1 if at else 1
        for st in task["stages"][at:]:
            groups[st["name"]] += 1
        groups[new["name"]] = g
        task["stages"].insert(at, {"name": new["name"],
                                   **({"overrides": new["overrides"]}
                                      if new.get("overrides") else {})})
        task["varies"] = sorted(set(task.get("varies") or [])
                                | set(new.get("overrides") or {}))
    # THE NUMBERS AGAIN FROM 1, each stage keeping who it shares a job with.
    seen = []
    for st in task["stages"]:
        if groups[st["name"]] not in seen:
            seen.append(groups[st["name"]])
    entries = request["stages"]
    request["stages"] = {
        st["name"]: {**{k: v for k, v in entries.get(st["name"], {}).items()
                        if k != "group"},
                     "group": seen.index(groups[st["name"]]) + 1}
        for st in task["stages"]}
    return _saved(case, bundle, task, request)


def _saved(case, bundle, task, request) -> bool:
    """Task setup's Save of ``task`` and ``request``, taken -- nothing that
    has run refuses it (`web/task-setup.md` § 8) -- ``True``; or, the row's
    ``saved_says``, what it means for what has run said (:func:`_save_says`),
    ``False``, the row ending there."""
    r = save_both(bundle, task, request)
    assert r.status_code == 200, (r.get_json() or {}).get("error")
    return _save_says(case, bundle, r)


def _save_says(case, bundle, r) -> bool:
    """The row's ``saved_says``, each said by Save's answer ``r`` of what
    the records it wrote mean for what has run (``ran``), and the way back
    restoring the state the row's ``restores_state`` names -- ``False``,
    the row ending there; ``True`` for a row that says none."""
    if "saved_says" not in case:
        return True
    said = "\n".join(r.get_json()["ran"])
    for words in case["saved_says"]:
        assert words in said, said
    if "restores_state" in case:
        _restores_by_id(case, bundle, said)
    return False


def _restores_by_id(case, bundle, text) -> None:
    """THE WAY BACK RESTORES THE STATE ITS NOTE NAMES, by its id: a
    `checkpoint restore` line of ``text`` ends with the id of the state
    whose note ends with the row's ``restores_state``."""
    from molbuilder.checkpoint import Repo
    sid = next(st.short for st in Repo(str(bundle)).states()
               if st.note.endswith(case["restores_state"]))
    assert any("molbuilder checkpoint restore" in ln
               and ln.rstrip().endswith(sid)
               for ln in text.splitlines()), text


def _road_source_edited(edit, bundle) -> None:
    """The calculation's structure file edited by hand after it was
    described: its ``atom``-th atom line (0-based) replaced by ``line``,
    the sidecar beside it untouched (`structure-molstruct.md` § 3)."""
    from molbuilder.task import of as task_of
    src = bundle / Path(task_of(bundle).structure.source).name
    lines = src.read_text().split("\n")
    lines[2 + edit["atom"]] = edit["line"]
    src.write_text("\n".join(lines))


def _road_source_sidecar_version(version, bundle) -> None:
    """The sidecar of the calculation's structure copy stating ``version``,
    the rest as its writer wrote it -- a calculation described by an older
    molbuilder (`structure-molstruct.md` § 2), whose description records
    the fingerprint of the pair it wrote (`engines/stages.md` § 6.3)."""
    import json
    from molbuilder.sidecars.molstruct import sidecar_path_for
    from molbuilder.task import FILENAME
    from molbuilder.task import of as task_of
    from molbuilder.workingcopy_structure import StructureCodec
    source = bundle / Path(task_of(bundle).structure.source).name
    sidecar = sidecar_path_for(source)
    sidecar.write_text(json.dumps({**json.loads(sidecar.read_text()),
                                   "schema_version": version}))
    task = json.loads((bundle / FILENAME).read_text())
    task["structure"]["fingerprint"] = StructureCodec.fingerprint_on_disk(
        source)
    (bundle / FILENAME).write_text(json.dumps(task, indent=2))


def _road_shipped_before(version, bundle, stage) -> None:
    """The stage's newest run as a run another molbuilder launched --
    ``version`` -- holds it: each bundle copy in it another build (its zip's
    comment set: the same members, other bytes) and each run script copy
    stamped by that release (its PROVENANCE ``generator-version``).  The
    suite runs one release, so a run of another is made so here -- the
    need: only such a run shows what a prep says of the code beside a
    launched stage's decks that changed since (`job-request.md` § 5)."""
    import re
    import zipfile
    from molbuilder.jobset.materialize import latest_attempt
    from molbuilder.jobset.naming import stage_home
    from molbuilder.task import of as task_of
    home = stage_home(bundle, task_of(bundle), stage)
    last = latest_attempt(home.dir)
    for pyz in last.rglob("*.pyz"):
        with zipfile.ZipFile(pyz, "a") as z:
            z.comment = f"molbuilder {version}".encode()
    for script in last.rglob(home.names.run_script):
        script.write_text(re.sub(r"(#\s+generator-version\s+)\S+",
                                 rf"\g<1>{version}", script.read_text()))


def _road_held_edited(held, bundle) -> None:
    """The calculation's structure, its held atoms set anew (``held``) after
    it was described, written back through the codec -- its coordinates and
    its pin unchanged."""
    from molbuilder.task import of as task_of
    from molbuilder.workingcopy_structure import StructureCodec
    src = bundle / Path(task_of(bundle).structure.source).name
    from molbuilder.structure import FROZEN_LABEL
    mine = StructureCodec().load(src)
    mine.set_label(FROZEN_LABEL, held)
    StructureCodec().write(mine, src)


def _road_regrouped(case, bundle) -> bool:
    """Each stage's group set anew -- the row's ``regrouped``, one number a
    stage, in order -- through Task setup's Save, as the page's Group
    column writes them: taken, what it means for what has run said
    (:func:`_save_says`); or refused saying each of the row's
    ``regroup_refused`` with its ``regroup_status`` -- a job request its
    own preflight refuses, `400` (`execution/job-request.md` § 3.3) --
    ``False`` then, the row ending there."""
    import json
    task = json.loads((bundle / TASK_FILE).read_text())
    request = read_request(bundle)
    for st, g in zip(task["stages"], case["regrouped"]):
        request["stages"][st["name"]]["group"] = g
    r = save_both(bundle, task, request)
    if "regroup_refused" in case:
        assert r.status_code == case["regroup_status"], r.get_json()
        for words in case["regroup_refused"]:
            assert words in r.get_json()["error"], r.get_json()["error"]
        return False
    assert r.status_code == 200, (r.get_json() or {}).get("error")
    return _save_says(case, bundle, r)


def description_with_overrides(bundle, overrides) -> dict:
    """``bundle``'s description as Task setup's Save would be handed it with
    ``overrides``, ``{stage: {name: value}}``, each name joining `varies`
    (`engines/stages.md` § 6.2)."""
    import json
    task = json.loads((bundle / TASK_FILE).read_text())
    for stage, values in overrides.items():
        st = next(s for s in task["stages"] if s["name"] == stage)
        st["overrides"] = {**st.get("overrides", {}), **values}
        task["varies"] = sorted(set(task["varies"]) | set(values))
    return task


def _road_changed(case, bundle) -> bool:
    """The records changed before the row's prep: ``changed``'s
    ``template``, ``{name: value}``, in the template's file as a person
    changes it (:func:`set_by_the_person`); then, through Task setup's Save,
    its blocks of how it runs into the job request, and its ``overrides``,
    ``{stage: {name: value}}``, into the description, each name joining
    `varies` -- taken, what it means for what has run said (:func:`_saved`)."""
    if "changed" not in case:
        return True
    saved = {k: v for k, v in case["changed"].items() if k != "template"}
    if "template" in case["changed"]:
        from molbuilder.template import run_settings
        on_card = set(case["changed"]["template"]) & set(
            run_settings(case.get("engine", "siesta")))
        # A RUN SETTING IS THE RUN CARD'S (`job-request.md` § 2): a row
        # changes it under ``changed``'s blocks, never the template's.
        assert not on_card, f"run settings under changed.template: {on_card}"
        set_by_the_person(bundle, case["changed"]["template"])
    if not saved:
        return True
    task = description_with_overrides(bundle, saved.pop("overrides", {}))
    request = read_request(bundle)
    request.update(saved)
    return _saved(case, bundle, task, request)


def _road_both_doors(case, kind, named, target, twin, bundle, printed) -> None:
    """The page's prep door on ``twin``, the folder as the terminal's prep
    found it: its preview said as what it would do (``preview_said``,
    ``preview_lacks``), then every line it serves is one the terminal printed,
    in order, none between them -- a state's id and its time apart, which are
    each prep's own (`job-system.md`, *What prep answers*); a finding of
    ``page_found_once`` is drawn once, above the stages or on one, and one of
    ``page_stage_found`` under its stage; a preview's last member holds its
    group's header lines, ``preview_group_header``, what the page shows of the
    group line for line."""
    import re
    client = served()
    pick = ({"stages": list(named)} if kind == "bench"
            else {"groups": [int(n) for n in named if n != "--group"]})
    body = dict(pick, dest=str(twin), kind=kind, target=target)

    def lines_of(answer):
        return (answer["above"]["lines"]
                + [line for a in answer["answers"] for line in a["lines"]])

    preview = client.post("/api/task-setup/prep",
                          json=dict(body, plan=True)).get_json()
    assert preview["ok"], preview
    said = "\n".join(lines_of(preview))
    for words in case.get("preview_said", []):
        assert words in said, said
    for words in case.get("preview_lacks", []):
        assert words not in said, said
    for words in case.get("preview_group_header", []):
        assert words in preview["answers"][-1]["group"]["launch"]["header"], \
            preview["answers"][-1]
    done = client.post("/api/task-setup/prep",
                       json=dict(body, plan_id=preview["plan_id"])).get_json()
    assert done["ok"], done

    def plain(line):
        return re.sub(r"(saved first: )\S+ \S+ (.*) \([0-9a-f]+\)$",
                      r"\1\2", line.replace(str(twin), str(bundle)))

    page = [plain(line) for line in lines_of(done)]
    terminal = [plain(line) for line in printed.splitlines()]
    # ...FROM THE STATE IT SAVED TO THE NEXT STEP: nothing the terminal says of
    # the prep left out of what the page is served.
    start = next((i for i, line in enumerate(terminal)
                  if line.startswith("the folder's state was")), None)
    end = next((i for i, line in enumerate(terminal) if i > (start or 0)
                and line.startswith(("next --", "each group, and what is next"))),
               None)
    assert start is not None and end is not None and (
        terminal[start:end] == page), (page, terminal)
    found = [f["message"] for f in done["above"]["findings"]]
    for a in done["answers"]:
        found += [f["message"] for f in a["findings"] + a["deck_findings"]]
    for words in case.get("page_found_once", []):
        assert sum(words in message for message in found) == 1, found
    for stage, want in case.get("page_stage_found", {}).items():
        (one,) = [a for a in done["answers"] if a["stage"] == stage]
        own = [f["message"] for f in one["findings"] + one["deck_findings"]]
        for words in want:
            assert any(words in message for message in own), (stage, own)


def _road_saved(case, bundle) -> None:
    """The description saved through Task setup's Save -- the page's door,
    which no `jobset` verb reaches -- with ``saved``'s fields changed:
    refused, saying each of ``save_refused``, or taken."""
    if "saved" not in case:
        return
    import json
    task = json.loads((bundle / TASK_FILE).read_text())
    request = read_request(bundle)
    # EACH CHANGED KEY INTO ITS RECORD: how it runs into the job request,
    # what is computed into the description (`execution/job-request.md` § 1).
    for key, value in case["saved"].items():
        (request if key in TOP_KEYS else task)[key] = value
    r = save_both(bundle, task, request)
    said = (r.get_json() or {}).get("error") or ""
    if "save_refused" not in case:
        assert r.status_code == 200, said
        return
    assert r.status_code == case.get("save_status", 409), (r.status_code,
                                                          said)
    for words in case["save_refused"]:
        assert words in said, said


def _road_own_warm_files(case, bundle) -> None:
    """The calculation's OWN restart-file list (``own_warm_files``), made as
    the shipped file says to make it (`job-contracts.md` § 4.2a): the
    engine's file copied beside ``task.json`` and edited -- ``withhold``
    takes the ``carry`` off those suffixes' rows, ``add`` appends a row
    known and not carried for each (a suffix, or ``{suffix, honoured_by}``
    for one the deck keyword ``honoured_by`` reads), ``resumes`` states its
    one section-level fact for every kind, in ``[base]``."""
    import re
    from molbuilder.task import of as task_of
    from molbuilder.warmfiles import FILENAME, warm_list
    own = case["own_warm_files"]
    engine = str(task_of(bundle).engine)
    text = Path(warm_list(engine).path).read_text()
    for suffix in own.get("withhold", []):
        row = re.compile(r'(suffix\s*=\s*"' + re.escape(suffix)
                         + r'"[^\n]*\n)carry\s*=\s*"when-continuing"[^\n]*\n')
        text, n = row.subn(r"\1", text)
        assert n == 1, f"no carried row for {suffix} to withhold"
    for row in own.get("add", []):
        row = row if isinstance(row, dict) else {"suffix": row}
        text += "\n[[base.file]]\n" + "".join(
            f'{key} = "{value}"\n' for key, value in row.items())
    if "resumes" in own:
        first = text.index("[[base.file]]")
        text = (text[:first]
                + f"[base]\nresumes = {str(own['resumes']).lower()}\n\n"
                + text[first:])
    (bundle / FILENAME).write_text(text)


def _road_plan_carries(want, bundle) -> None:
    """The files each stage's job declares it carries from a run it
    continues -- its ``warm`` files, in order, as the plan prep wrote holds
    them and the launch reads them (`jobset.model.JobSet.load`):
    ``{stage: [file, ...]}``.  Which of them a launch takes is
    `warm_carry`'s, asked at the launch (`job-contracts.md` § 4.2a)."""
    from molbuilder.jobset.model import JobSet
    plan = JobSet.of(bundle)
    jobs = {j.name: j for j in plan.jobs}
    for stage, files in want.items():
        assert stage in jobs, f"the plan holds no job {stage!r}: {sorted(jobs)}"
        assert [w.name for w in jobs[stage].warm] == files, \
            (stage, [w.name for w in jobs[stage].warm])


def _road_progress_log_holds(want, bundle) -> None:
    """The atoms each progress log the prep wrote states the run holds,
    as its own reader reads them (`model/parse.md` § 5.3)."""
    from molbuilder.parse import detect
    logs = _road_runs(bundle, "*.molwatch.log")
    assert logs, "the prep wrote no progress log"
    for log in logs:
        got = detect(log).parse(str(log)).runtime_info.get("frozen_atoms")
        assert got == list(want), (log.relative_to(bundle), got)


def _road_steps_read(want, bundle) -> None:
    """Each progress log of a run the prep opened, as a person's script reads
    it (`model/atom-index.md` § 5.4).  The prep wrote no step: `read_steps`
    refuses the log and the run's folder, where taking the log's input geometry
    for a result would answer a queued run with a last geometry and no energy.
    `parse` hands back the file's own order and says whose, and each structure
    on the answer answers for the run's order: its index, and its atoms put
    back as the person listed them.  A folder that is no run and a file that is
    not there are refused, naming what to do."""
    import numpy as np
    from molbuilder.postprocess import parse, read_steps
    from molbuilder.runs import RunStepsError, run_of
    logs = [p for p in _road_runs(bundle, "*.molwatch.log")
            if run_of(p) is not None]
    assert logs, "the prep opened no run with a progress log"
    for log in logs:
        for asked in (log, log.parent):
            with pytest.raises(RunStepsError,
                               match="holds no step its run finished"):
                read_steps(asked)
        said = parse(log)
        atoms = said.atom_index_map
        assert atoms.listed_by == want["listed_by"]
        assert atoms.stated_by == str(log)
        assert atoms.user != atoms.engine, (
            "this row is to read a run that sorted its atoms")
        struct = said.frames[0].structure
        every = list(range(atoms.n_atoms))
        assert struct.map_to_user_index(every) == atoms.map_to_user_index(every)
        mine = struct.restored()
        assert list(mine.elements) == want["elements"]
        assert np.allclose(atoms.map_rows_to_user_order(struct.positions)[0],
                           mine.positions)
        with pytest.raises(RunStepsError, match="is not there"):
            read_steps(log.parent / "no_such_file.out")
    with pytest.raises(RunStepsError, match="name one of its runs"):
        read_steps(bundle)


def points_before_prep(want, bundle) -> None:
    """Whether each stage runs as a run of points, asked of a calculation
    described and not yet prepared (`jobset.points.runs_points`), and the words
    the run card says it in (`prep.walk_words`), so its one wall is told while
    the wall is typed, never only after the first prep."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.points import runs_points
    from molbuilder.jobset.prep import walk_words
    calc = open_calculation(bundle)
    for stage, words in want.items():
        assert runs_points(calc, stage) is bool(words), stage
        if words:
            assert walk_words(calc, stage) == words


def _road_points_compared(stage, bundle) -> None:
    """What `status` compares the stage's prep against, just prepared
    (`job-system.md`, *Changed since prepared*): compared, and nothing
    differs -- its points as its row holds them (`prepared_with._points_moved`;
    a kind whose description gives no other points than prepared has none
    to compare).  A rung's points moved since are `test_transport_task.py`'s."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset import prepared_with as pw
    got = pw.changes(open_calculation(bundle, as_prepared=True), stage)
    assert got.uncompared is None and got.differences == [], got


def _road_progress_log_targets(want, bundle) -> None:
    """The targets each progress log the prep wrote hands the Watch tab, as
    its own reader reads them (`web/trajectory.md` § 3)."""
    from molbuilder.parse import detect
    logs = _road_runs(bundle, "*.molwatch.log")
    assert logs, "the prep wrote no progress log"
    for log in logs:
        got = detect(log).parse(str(log)).runtime_info.get(
            "convergence_targets") or {}
        assert got == want, (log.relative_to(bundle), got)


def _road_after_prep(case, bundle) -> None:
    """What the row's prep left, refused or not -- or, given a row's
    `after_launch`, what its launch left: the folder's saved states, newest
    first (`saved_states`), what `status` says of the calculation
    (`status_says`, and what it does not, `status_lacks`), and the decisions
    its ledger holds (`ledger_holds`)."""
    if "saved_states" in case:
        import re
        from molbuilder.checkpoint import Repo
        repo = Repo(str(bundle))
        got = [st.note for st in repo.states()] if repo.initialized else []
        want = [re.compile(re.escape(w).replace(
                    re.escape("{stamp}"),
                    r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}") + "$")
                for w in case["saved_states"]]
        assert len(got) == len(want) and all(
            w.match(g) for w, g in zip(want, got)), f"saved states: {got}"
    for where in case.get("made", []):
        assert (bundle / where).exists(), \
            f"{where} was not made: {sorted(p.name for p in bundle.iterdir())}"
    for where in case.get("made_lacks", []):
        assert not (bundle / where).exists(), f"{where} was made"
    for where, lines in case.get("made_says", {}).items():
        _road_lines({"made_says": lines}, "made_says",
                    (bundle / where).read_text())
    if "card_written" in case:
        card_written(case["card_written"], bundle)
    if "progress_log_holds" in case:
        _road_progress_log_holds(case["progress_log_holds"], bundle)
    if "steps_read" in case:
        _road_steps_read(case["steps_read"], bundle)
    if "progress_log_targets" in case:
        _road_progress_log_targets(case["progress_log_targets"], bundle)
    if "plan_carries" in case:
        _road_plan_carries(case["plan_carries"], bundle)
    if "points_compared" in case:
        _road_points_compared(case["points_compared"], bundle)
    if "status_says" in case or "status_lacks" in case:
        st = jobset("status", "--bundle", bundle)
        assert st.exit_code == 0, _one_line(st)
        for words in case.get("status_says", []):
            assert words in st.output, _one_line(st)
        for words in case.get("status_lacks", []):
            assert words not in st.output, _one_line(st)
    if "ledger_holds" in case or "ledger_lacks" in case:
        from molbuilder.jobset import ledger
        lines = ledger.read(bundle)
        # A DECISION, or a verb's decision (``launch continues``): prep and
        # launch both record what a stage continues from.
        decided = ({e["decision"] for e in lines}
                   | {f"{e['verb']} {e['decision']}" for e in lines})
        for decision in case.get("ledger_lacks", []):
            assert decision not in decided, f"the ledger holds: {decided}"
        for decision in case.get("ledger_holds", []):
            if isinstance(decision, dict):
                # A DECISION AND ITS FACTS: some line of it holds each.
                want = dict(decision)
                name = want.pop("decision")
                assert any(name in (e["decision"],
                                    f"{e['verb']} {e['decision']}")
                           and all(e.get(k) == v for k, v in want.items())
                           for e in lines), \
                    f"no {name} line holds {want}: {lines}"
                continue
            assert decision in decided, f"the ledger holds: {decided}"


def card_written(specs, bundle) -> None:
    """Every name the Task setup card gives a stage -- the catalogue's
    `manifest`, for the moments asked -- is a file in that stage's folder or
    its runs; a file the catalogue places at the calculation's level --
    the stage's pipeline log -- in the calculation's folder.  A name written
    only sometimes (`only`) is not promised; a field (`<stamp>`) stands for
    any value."""
    import fnmatch
    import re
    from molbuilder.jobset.naming import stage_home
    from molbuilder.runfiles import manifest
    from molbuilder.task import of as task_of
    task = task_of(bundle)
    for spec in specs:
        home = stage_home(bundle, task, spec["stage"])
        at_root = [p.name for p in bundle.iterdir() if p.is_file()]
        held = [p.name for p in home.dir.rglob("*") if p.is_file()]
        for row in manifest(task.label, home.token,
                            engine=task.engine, when=tuple(spec["moments"]),
                            calculation=task.calculation):
            if row["only"]:
                continue
            pattern = re.sub(r"<[a-z_]+>", "*", row["name"])
            where = at_root if row["level"] == "calculation" else held
            assert any(fnmatch.fnmatchcase(n, pattern) for n in where), (
                f"the card names {row['name']} for {spec['stage']}, and "
                f"no such file is there: {sorted(held)}")


def history_is_the_runs_own(out: Path, label: str) -> None:
    """A SIESTA run's history is its own (`job-contracts.md` § 2.2): SIESTA's
    ``<label>.MD.nc``, under SIESTA's name in the run's own folder -- the one
    its output ``out`` lies in -- as the run door finds it
    (`Run.on_label`), and the one the output's reader pairs the output with
    and upgrades its frames from (`siesta_mdnc.sibling_md_nc`, by the label
    the output prints); and it holds this run's steps alone, each row a
    step of that output in its order -- but the last, a move the run
    stopped before evaluating (`model/parse.md` § 5a: row k is the geometry
    after move k+1) -- never an earlier run's, since no hand-over copies a
    history into a new run.  A run that made no move -- relaxed at its
    first step -- writes none, and its output is paired with nothing."""
    from molbuilder.parse import parse
    from molbuilder.parse.engines.siesta_mdnc import align_to_reference
    from molbuilder.runs import run_of
    own = run_of(out.parent).on_label(".MD.nc")
    got = parse(str(out))
    if own is None:
        assert "mdnc_source" not in got.runtime_info, got.runtime_info
        return
    assert own == out.parent / f"{label}.MD.nc", (
        f"the run's history is {own}, not SIESTA's own name in the run's "
        f"folder")
    assert got.runtime_info.get("mdnc_source") == own.name, got.runtime_info
    rows = parse(str(own)).frames
    matched = [j for j in align_to_reference(got.frames, rows)
               if j is not None]
    assert matched in (list(range(len(rows))), list(range(len(rows) - 1))), (
        f"{own.name}: {len(rows)} rows, and {out.name}'s frames are "
        f"{matched} of them -- rows that are not this run's steps")


def _as_written(path: Path):
    """A file as it stands: its bytes and its write time to the
    nanosecond -- a file written again with the same bytes is still written
    again, which is what `kept` rows are about."""
    assert path.is_file(), f"{path} is not there to keep"
    return path.read_bytes(), path.stat().st_mtime_ns


def all_written(bundle: Path) -> dict:
    """Every file under the calculation, by its size and write time -- what a
    step that writes nothing leaves as it was."""
    return {str(p.relative_to(bundle)): (p.stat().st_size,
                                         p.stat().st_mtime_ns)
            for p in sorted(bundle.rglob("*")) if p.is_file()}


def _road_holds(got, want, where) -> None:
    """``want`` -- a table -- is in ``got``, key by key, nested."""
    for key, value in want.items():
        assert isinstance(got, dict) and key in got, \
            f"{where}.{key} missing from {got!r}"
        if isinstance(value, dict):
            _road_holds(got[key], value, f"{where}.{key}")
        else:
            assert got[key] == value, \
                f"{where}.{key} is {got[key]!r}, not {value!r}"


def _over_base(base, mine, unset):
    """A row's block over the table's base, less what the row takes away."""
    out = dict(base or {})
    out.update(mine or {})
    for key in unset or ():
        out.pop(key, None)
    return out


def _road_describe(table, case, tmp_path, monkeypatch) -> Path:
    """`molbuilder describe` of H2 or the case's own structure, then the
    case's template values, its job request's blocks and this machine's
    `molbuilder.json` -- a run setting among the table's or the case's
    template values stated on the calculation's run card, where it lives
    (`execution/job-request.md` § 2), and a stage's own `restart` in its
    overrides, where what it builds on is said."""
    import json
    engine = case.get("engine", "siesta")
    calculation = case.get("calculation", "optimization")
    bundle = described(road_tree(tmp_path, monkeypatch, case.get("structure"),
                                 engine=engine),
                       engine=engine, calculation=calculation,
                       stage_strategy=case.get("stage_strategy"),
                       bias=case.get("bias", "0"))
    from molbuilder.template import run_settings
    on_card = run_settings(engine)
    values = (dict(table.get("siesta_template", {}))
              if engine == "siesta" else {})
    values.update(case.get("template", {}))
    card_values = {k: v for k, v in values.items() if k in on_card}
    values = {k: v for k, v in values.items() if k not in on_card}
    if values:
        set_by_the_person(bundle, values)
    task = json.loads((bundle / TASK_FILE).read_text())
    request = read_request(bundle)
    # THE GROUPS THE ROW STATES, one number a stage, in order -- and each
    # stage's own run card, by name; what says what a stage computes
    # (`restart`) into its overrides.
    for st, g in zip(task["stages"], case.get("groups", ())):
        request["stages"][st["name"]]["group"] = g
    for st in task["stages"]:
        mine = dict(case.get("stage_run", {}).get(st["name"], {}))
        own = {k: mine.pop(k) for k in list(mine) if k not in on_card
               and k not in LANE_ASKS}
        if own:
            st["overrides"] = {**st.get("overrides", {}), **own}
            task["varies"] = sorted(set(task.get("varies") or []) | set(own))
        if mine:
            entry = request["stages"][st["name"]]
            entry["execution"] = {**entry.get("execution", {}), **mine}
    scheduled = case.get("machine", table.get("machine", "this")) \
        != "workstation"
    run = (_over_base(table.get("run_base", {}).get(engine),
                      case.get("run"), case.get("run_unset"))
           if "bench" not in case else case.get("run"))
    blocks = {
        "execution": ({**card_values, **(run or {})} or None),
        "allocation": _over_base(
            table.get("allocation_base") if scheduled else None,
            case.get("allocation"), case.get("allocation_unset")),
        "bench": case.get("bench"),
        "bench_allocation": case.get("bench_allocation"),
        "notify": case.get("notify"),
    }
    for block, value in blocks.items():
        if value:
            request[block] = value
        else:
            request.pop(block, None)   # the row states none of it
    (bundle / TASK_FILE).write_text(json.dumps(task, indent=2))
    write_request(bundle, request)
    if "probe" not in case:
        _write_machine_config(case)
    return bundle


def _write_machine_config(case) -> None:
    """THIS machine's `molbuilder.json`, as the row gives it -- written as
    it stands, so a row may hand it a section the reader refuses."""
    if "machine_config" in case:
        import json
        from molbuilder.runtime_config import machine_config_path
        from molbuilder.config_dir import ensure_private_dir
        mine = machine_config_path()
        ensure_private_dir(mine.parent)
        mine.write_text(json.dumps(case["machine_config"]))


def _deck_says(engine, text):
    """What the engine reads from a deck, keyword by keyword --
    ``({key: value}, the key a keyword is filed under)``: SIESTA's through
    the one fdf reader (`parse.fdf.read_fdf`), each value its words joined
    by one space; a PySCF deck's names and attributes assigned at the top
    level, as Python runs them -- the last assignment standing, its value a
    literal or its source."""
    if engine == "siesta":
        from molbuilder.parse.fdf import fdf_key, read_fdf
        scalars, _ = read_fdf(text)
        return {k: " ".join(v) for k, v in scalars.items()}, fdf_key
    import ast
    said = {}

    def top(body):
        for node in body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, (ast.Name, ast.Attribute)):
                        try:
                            value = ast.literal_eval(node.value)
                        except ValueError:
                            value = ast.unparse(node.value)
                        said[ast.unparse(target)] = value
            elif isinstance(node, (ast.If, ast.Try, ast.With, ast.For)):
                for part in ("body", "orelse", "finalbody"):
                    top(getattr(node, part, []))
                for handler in getattr(node, "handlers", []):
                    top(handler.body)
    top(ast.parse(text).body)
    return said, (lambda keyword: keyword)


def _road_lines(case, key, text):
    """``key``'s lines are in ``text``; ``key_lacks``'s are not;
    ``key_order``'s stand in that order -- every one of a line before the
    first of the next; ``key_once``'s stand once each -- read with runs of
    blanks as one, since a deck aligns its values in columns."""
    import re
    flat = re.sub(r"[ \t]+", " ", text)
    for line in case.get(key, []):
        assert line in flat, \
            f"{key}: {line!r} missing from: {_one_line(text)}"
    for line in case.get(f"{key}_lacks", []):
        assert line not in flat, \
            f"{key}: {line!r} present in: {_one_line(text)}"
    order = case.get(f"{key}_order", [])
    for line in order:
        assert line in flat, \
            f"{key}: {line!r} missing from: {_one_line(text)}"
    for before, after in zip(order, order[1:]):
        assert flat.rindex(before) < flat.index(after), \
            f"{key}: {before!r} stands after {after!r}"
    for line in case.get(f"{key}_once", []):
        assert flat.count(line) == 1, \
            f"{key}: {line!r} stands {flat.count(line)} times"


def _road_runs(bundle: Path, pattern: str) -> "list[Path]":
    """The files of this pattern the run's prep wrote, outside a bench."""
    return [p for p in bundle.rglob(pattern)
            if "bench" not in p.relative_to(bundle).parts]


def _the_runs(bundle: Path, pattern: str, part: "str | None" = None) -> Path:
    """The file of this name the run's prep wrote -- in the stage's
    folder and its first run, one text in both; of a SIESTA vibration,
    ``part``'s, in its call's folder (`engines/vibration-siesta-run.md`
    § 2)."""
    found = [p for p in _road_runs(bundle, pattern)
             if part is None or p.parent.name == part]
    assert found and len({p.read_text() for p in found}) == 1, found
    return found[-1]


def shelf_headers(bundle: Path, stage: str, *, side=None) -> dict:
    """The shelves of ``stage``'s prepared benchmark as its launch would
    send them -- planned by the launch verb's own planner
    (`submit.plan_launch`), nothing sent and nothing written -- each with
    the request its line sends, the header prep wrote read back by the
    header's reader (`Submission.request`): ``{shelf: its #SBATCH lines}``,
    in the order the shelves are sent; ``side`` is `--only`'s."""
    from molbuilder.jobset.naming import stage_home
    from molbuilder.jobset.model import JobSet
    from molbuilder.jobset.submit import plan_launch
    from molbuilder.paths import bench_container
    from molbuilder.task import of as task_of
    task = task_of(bundle)
    container = bundle / bench_container(stage_home(bundle, task,
                                                    stage).token)
    plan = plan_launch(open_calculation(bundle),
                       bench=(JobSet.of(container), container),
                       mode="submit", side=side, record=False,
                       told=dict(kind="bench", stage=stage, trial=None,
                                 mode="submit", flags=[]))
    return {s.name: list(s.request()) for s in plan.submissions}


@contextmanager
def _unwritable(case, key, bundle):
    """While the verb runs, the folder of the stage ``case[key]`` names is
    one nobody may write -- a write that fails -- and writable again after,
    for the row's checks; nothing when the row names none."""
    if key not in case:
        yield
        return
    from molbuilder.jobset.naming import stage_home
    from molbuilder.task import of as task_of
    folder = stage_home(bundle, task_of(bundle), case[key]).dir
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o500)
    try:
        yield
    finally:
        folder.chmod(0o700)


def stage_file(bundle: Path, stage: str, role: str,
               part: "str | None" = None, point=None) -> Path:
    """The file ``stage``'s prep wrote for ``role`` -- ``.sbatch``,
    ``.run.sh``, the deck's suffix -- by the one composer's names
    (`runfiles.RunNames`): on the calculation's label, its token; of a
    SIESTA vibration, ``part``'s call's; of a run of points, ``point``'s
    (`transport.stages.Point`), in its folder of the stage's newest run."""
    from molbuilder.jobset.naming import stage_home
    from molbuilder.task import of as task_of
    home = stage_home(bundle, task_of(bundle), stage)
    if point is not None:
        from molbuilder.jobset.materialize import latest_attempt
        return latest_attempt(home.dir) / point.rel / home.names.name(role)
    return _the_runs(bundle, home.names.name(role), part)


def the_fence_holds(bundle, folder, listed, never) -> None:
    """THE PARAMETERS BLOCK OF ``folder``'S RUN SCRIPT, run and read back
    (`deck_record.BLOCK_PARAMETERS`, its reader `read_parameters_fence`):
    its rows name the item ``listed`` and not ``never``, ``listed`` with the
    catalogue's default for the calculation -- the one default,
    `template.default_of` -- and nothing asked or used; the deck's own lines echoed
    after them, none blank or a comment, ``SystemLabel`` the calculation's
    -- and a deck edited after prep echoed as edited, since what the engine
    reads is what is echoed."""
    import re
    import subprocess
    import sys
    from molbuilder.deck_record import (BLOCK_PARAMETERS, begin_marker,
                                        end_marker, read_parameters_fence)
    from molbuilder.task import of as task_of
    from molbuilder.template import catalogue, default_of, one
    from molbuilder.runfiles import compose, find_by_role, parse
    (script,) = find_by_role(bundle / folder, ROLE_RUN_SCRIPT)
    text = script.read_text()
    begin = f'echo "{begin_marker(BLOCK_PARAMETERS)}"'
    end = f'echo "{end_marker(BLOCK_PARAMETERS)}"'
    block = text[text.index(begin):text.index(end) + len(end)]

    def run():
        return subprocess.run(
            # WHAT THE RUN SCRIPT SETS BEFORE IT -- the job's python, the
            # session log, the log line, and where its programs are: a
            # prepared point's own folder (`runs-of-points.md` § 1.2,
            # *What a planned point's folder holds*).
            ["bash", "-c", f'_mb_py="{sys.executable}"\n'
                           '_mb_programs="."\n'
                           '_runwrap_log=/dev/null\n'
                           '_log() { echo "$2" >&2; }\n' + block],
            cwd=script.parent, capture_output=True, text=True,
            check=True).stdout

    out = run()
    rows = {r["item"]: r for r in read_parameters_fence(out)}
    assert listed in rows and never not in rows, sorted(rows)
    assert rows[listed]["default"] == default_of(
        one(catalogue(), listed, engine="siesta"), task_of(bundle).calculation)
    assert {(r["asked"], r["used"]) for r in rows.values()} == {(None, None)}
    echoed = [ln for ln in out.splitlines() if ln.startswith("#   ")
              and not ln.startswith(("#   [", "#   each row"))]
    label = bundle.name
    assert re.search(rf"^#   SystemLabel\s+{label}$", out, re.M), out
    assert not [ln for ln in echoed if not ln[4:].strip()
                or ln[4:].lstrip().startswith("#")], echoed
    # AN EDIT AFTER PREP is what the engine reads, so it is what is echoed.
    deck = script.parent / compose(label, deck_role("siesta"),
                                   parse(script.name, label).stage)
    deck.write_text(re.sub(rf"^(SystemLabel\s+){label}$", r"\1edited",
                           deck.read_text(), flags=re.M))
    assert re.search(r"^#   SystemLabel\s+edited$", run(), re.M)


def _one_line(text) -> str:
    """A failure's text on ONE line: `tools/testrun.py` reports
    ``--tb=line``, which shows a message's first line and nothing else --
    and a command's first line is its config banner, never its answer.
    Handed a command's RESULT, it adds the traceback of an exception the
    command did not turn into a refusal, which its output never shows."""
    if not isinstance(text, str):
        import traceback
        r, text = text, text.output
        if r.exception is not None and not isinstance(r.exception,
                                                      SystemExit):
            text += "".join(traceback.format_exception(*r.exc_info)[-12:])
    return " ⏎ ".join(ln.strip() for ln in text.splitlines() if ln.strip())


def _named(kind: str, stage, bundle, *, verb: str = "prep") -> tuple:
    """How a row's stage is typed (`job-system.md` § 5.3): a benchmark's by
    position; a task's prep by the group each stage is in, as the
    calculation's own description numbers it (``--group``); a task's launch
    by ``--stage`` for one stage, by its group for several.  A name the
    description does not hold is typed as named, for its refusal."""
    if not stage:
        return ()
    stages = stage if isinstance(stage, list) else [stage]
    if kind == "bench":
        return tuple(stages)
    if verb == "launch" and len(stages) == 1:
        return ("--stage", stages[0])
    # THE STAGE AS EVERY VERB RESOLVES IT -- a name in any case, or `#N`,
    # the number its folder carries (`identity.resolve_stage_ref`).
    from molbuilder.identity import StageRef, resolve_stage_ref
    from molbuilder.jobset.naming import ladder_homes
    from molbuilder.task import of as task_of
    task = task_of(Path(bundle))
    refs = [StageRef(h.seq, h.name) for h in ladder_homes(Path(bundle), task)]
    groups = []
    for s in stages:
        try:
            name = resolve_stage_ref(refs, s).name
        except ValueError:
            return tuple(x for s in stages for x in ("--stage", s))
        g = read_request(Path(bundle))["stages"][name]["group"]
        if g not in groups:
            groups.append(g)
    return tuple(x for g in groups for x in ("--group", str(g)))


def group_words(bundle, *stages) -> tuple:
    """``--group N`` for the groups ``stages`` are in, as the calculation's
    own job request numbers them -- how a person names them to `prep task`
    (`job-system.md` § 5.3)."""
    return _named("task", list(stages), bundle)


def run_road_case(table, case, tmp_path, monkeypatch, *, ran=None) -> None:
    """ONE ROW of a contract's case table, down the road, every layer it
    names checked -- on the calculation it describes, or on ``ran``, a copy
    of one a real run made (`support.real_runs.copy_of`), which it starts
    from as it stands."""
    import json
    target = _road_target(table, case, tmp_path, monkeypatch)
    if case.get("ends_at") == "probe":
        return
    bundle = (ran if ran is not None
              else _road_describe(table, case, tmp_path, monkeypatch))
    if "points_before_prep" in case:
        points_before_prep(case["points_before_prep"], bundle)
    if "own_warm_files" in case:
        _road_own_warm_files(case, bundle)
    if case.get("saved_first"):
        got = molbuilder("checkpoint", "init", "-p", bundle, "-m", "set up")
        assert got.exit_code == 0, _one_line(got)
    for words in case.get("before", []):
        # A machine is named at prep; the other verbs read the one prep set.
        got = jobset(*words, "--bundle", bundle,
                     *(("--target", target) if words[0] == "prep" else ()))
        assert got.exit_code == 0, f"{words}: {_one_line(got)}"
    if not _road_changed(case, bundle):
        return
    if ("removed" in case or "added" in case) and not ladder_edited(
            case, bundle):
        return
    if "source_edited" in case:
        _road_source_edited(case["source_edited"], bundle)
    if "held_edited" in case:
        _road_held_edited(case["held_edited"], bundle)
    if "source_sidecar_version" in case:
        _road_source_sidecar_version(case["source_sidecar_version"], bundle)
    if "shipped_before" in case:
        _road_shipped_before(case["shipped_before"], bundle,
                             case.get("stage", "coarse"))
    if "regrouped" in case and not _road_regrouped(case, bundle):
        return
    kind = "bench" if "bench" in case else "task"
    kept = {where: _as_written(bundle / where)
            for where in case.get("kept", [])}
    named = _named(kind, case.get("stage", "coarse"), bundle)
    # THE SAME FOLDER FOR THE PAGE'S DOOR, as it stands before this prep.
    twin = None
    if case.get("both_doors"):
        import shutil
        twin = bundle.with_name(bundle.name + "-page")
        shutil.copytree(bundle, twin)
    # WHAT THE PREP SAID OF THE FILES IT READ -- a version, a key not read
    # (`execution/job-contracts.md` § 6.1b): the notes the command line
    # prints after its answer (`cli.main`), collected as its edge does.
    from molbuilder.persist import notes as _read_notes
    with _unwritable(case, "unwritable", bundle), _read_notes() as noted:
        r = jobset("prep", kind, *named, "--bundle", bundle,
                   "--target", target, *case.get("prep", []))
    for words in case.get("noted", []):
        assert any(words in n for n in noted), (words, noted)
    for where, was in kept.items():
        assert _as_written(bundle / where) == was, \
            f"{where} was written again by the row's prep"

    # 1 · ALLOWED OR REFUSED -- at prep, in its words
    if "refused" in case:
        # One sentence, or several of one refusal -- a row is one input, so
        # what its refusal must say is listed on it, never a second row.
        said = case["refused"]
        assert r.exit_code != 0, _one_line(r)
        for words in ([said] if isinstance(said, str) else said):
            assert words in r.output, _one_line(r)
        for words in case.get("said_lacks", []):
            assert words not in r.output, _one_line(r)
        if "restores_state" in case:
            _restores_by_id(case, bundle, r.output)
        _road_after_prep(case, bundle)
        _road_saved(case, bundle)
        return
    assert r.exit_code == 0, _one_line(r)
    for words in case.get("said", []):
        assert words in r.output, _one_line(r)
    for words in case.get("said_lacks", []):
        assert words not in r.output, _one_line(r)
    for words in case.get("said_once", []):
        assert r.output.count(words) == 1, (words, _one_line(r))
    if twin is not None:
        _road_both_doors(case, kind, named, target, twin, bundle, r.output)
    _road_after_prep(case, bundle)
    _road_saved(case, bundle)

    # 2 · WHAT IS PRODUCED -- the run's header, deck and run script
    if case.get("header_absent"):
        headers = _road_runs(bundle, "*" + ROLE_HEADER)
        assert not headers, headers
    deck = deck_role(case.get("engine", "siesta"))
    for key, role in (("header", ROLE_HEADER), ("deck", deck),
                      ("run_sh", ROLE_RUN_SCRIPT)):
        if any(k in case for k in (key, f"{key}_lacks", f"{key}_order",
                                   f"{key}_once")):
            _road_lines(case, key, stage_file(
                bundle, case.get("stage", "coarse"), role,
                case.get("part")).read_text())
    # ...and the deck as its engine reads it, keyword by keyword
    if "deck_says" in case:
        text = stage_file(bundle, case.get("stage", "coarse"),
                          deck, case.get("part")).read_text()
        said, key = _deck_says(case.get("engine", "siesta"), text)
        for keyword, want in case["deck_says"].items():
            assert key(keyword) in said, \
                f"deck_says: {keyword} is not read from: {_one_line(text)}"
            have = said[key(keyword)]
            assert (have == pytest.approx(want)
                    if isinstance(want, float) else have == want), \
                (keyword, have, want)
    # ...and the deck as its readers read it: through the one fdf reader,
    # field by field, never by its lines
    if "deck_reads" in case:
        from molbuilder.parse.fdf import parse_fdf_params
        got = parse_fdf_params(stage_file(
            bundle, case.get("stage", "coarse"), deck_role("siesta"),
            case.get("part")).read_text())
        for field, want in case["deck_reads"].items():
            have = getattr(got, field)
            assert (have == want if isinstance(want, (bool, str))
                    else have == pytest.approx(want)), (field, have, want)
    # ...and its BENCH-MARKS block as the block's reader reads it
    # (`deck_record.read_bench_marks_block`): each field the row names, with
    # what the row says of it.
    if "bench_marks" in case:
        from molbuilder.deck_record import read_bench_marks_block
        block = read_bench_marks_block(stage_file(
            bundle, case.get("stage", "coarse"), deck,
            case.get("part")).read_text())
        assert block is not None, "the deck holds no BENCH-MARKS block"
        fields = {f["name"]: f for f in block["fields"]}
        for name, want in case["bench_marks"].items():
            assert name in fields, (name, sorted(fields))
            have = {k: fields[name].get(k) for k in want}
            assert have == want, (name, have, want)
    # ...a benchmark's trials, when the row names them
    if kind == "bench" and any(k in case for k in (
            "bench_gres", "bench_header", "bench_header_lacks")):
        from molbuilder.calcdirs import plan_path
        from molbuilder.paths import bench_containers_in
        container, _stage = bench_containers_in(bundle)[0]
        plan = plan_path(bundle / container)
        asked = sorted({j["resources"]["gres"]
                        for j in json.loads(plan.read_text())["jobs"]})
        assert asked == sorted(case.get("bench_gres", asked)), asked
        headers = sorted(plan.parent.rglob("*" + ROLE_HEADER))
        assert headers or not ({"bench_header", "bench_header_lacks"}
                               & set(case)), \
            "bench_header: the benchmark wrote no .sbatch"
        for header in headers:
            _road_lines({"h": case.get("bench_header", []),
                         "h_lacks": case.get("bench_header_lacks", [])}, "h",
                        header.read_text())
    # ...and the `sbatch` line(s) launch shows -- one per shelf of a
    # benchmark -- or its refusal
    if "launch" in case:
        mode = case.get("launch_mode", "submit")
        was = all_written(bundle)
        stage_typed = case.get("launch_stage", "coarse")
        with _unwritable(case, "launch_unwritable", bundle):
            r = jobset("launch", kind,
                       *_named(kind, stage_typed or None, bundle,
                               verb="launch"),
                       "--bundle", bundle,
                       *(("--mode", mode) if mode else ()),
                       *(() if case.get("launch_sends") else ("--dry-run",)),
                       "--yes", *case["launch"])
        if "launch_refused" in case:
            said = case["launch_refused"]
            assert r.exit_code != 0, _one_line(r)
            for words in ([said] if isinstance(said, str) else said):
                assert words in r.output, _one_line(r)
        else:
            assert r.exit_code == 0, _one_line(r)
            sent = [ln for ln in r.output.splitlines()
                    if any(_submits(w) for w in ln.split())]
            # A LINE TO SHOW, unless the launch runs here or the machine's
            # record names no scheduler to send it to.
            assert sent or mode == "direct" or case.get(
                "machine", table.get("machine", "this")) == "workstation", \
                _one_line(r)
            for ln in sent:
                _road_lines(case, "line", " ".join(sbatch_line(ln)))
        for words in case.get("listing", []):
            assert words in r.output, _one_line(r)
        if "scheduler_called" in case:
            # WHAT MOLBUILDER PUT TO THE RECORD'S SCHEDULER, as its submit
            # command wrote each call down (`a_machine_with_queues`).
            made = [argv for _where, argv in
                    calls_made(tmp_path / "sbatch-calls.log")]
            want = case["scheduler_called"]
            assert len(made) == len(want) and all(
                all(w in argv for w in words)
                for argv, words in zip(made, want)), (made, want)
        if case.get("launch_writes_nothing"):
            now = all_written(bundle)
            assert now == was, sorted(set(now.items()) ^ set(was.items()))
        if "after_launch" in case:
            _road_after_prep(case["after_launch"], bundle)


def set_by_the_person(calculation: Path, values: dict) -> None:
    """Items of ``calculation``'s template changed as a person changes them
    in the file: each value of ``values``, said to be the person's
    (`engines/template.md` § 6.6), written by `template.with_values_set` --
    the template found by its door (`calculation.open`), never named here."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.engine_table import config_class
    from molbuilder.template import one, read_template, with_values_set
    calc = open_calculation(calculation)
    path = calc.template.path
    path.write_text(with_values_set(
        calc.template_text, config_class(str(calc.task.engine)),
        calculation=str(calc.task.calculation), values=values,
        source="person"))
    read = read_template(path.read_text())
    assert all(one(read, k).source == "person" for k in values), values
