"""The run-file name generator — `job-contracts.md` § 2.2a.

The rule ("one basename"; "only per-stage files carry the token") is held by
one generator that every writer and reader uses.

THESE TESTS ARE ABOUT THE GENERATOR AND NOTHING ELSE (user, 2026-09-07:
*"focus on api, and use api that is tested to generate confirmed structured
names"*).  Nothing here greps a rendered deck or scans the tree for call sites.
A name is correct because it came out of a generator whose whole parameter
space is checked — not because a regex failed to find something in some text.
That is also why this is one file rather than a check beside each writer
(*"stop scatter tests around all instances"*).
"""
from __future__ import annotations

import itertools

import pytest

from molbuilder import runfiles
from molbuilder.runfiles import (ON_THE_LABEL, RunFile, RunFileError,
                                 RunNames, canonical_role, find, find_by_role,
                                 find_on_label, compose, manifest,
                                 named_beside, parse, stem_before, tail)


def expect(label, stage, role):
    """The `RunFile` a name with these segments must read back as."""
    return RunFile(label, stage, role)

LABEL = "my-job"

#: The three segments, each with the values that matter.  `compose` is total
#: over their product, so the product is what gets tested.
LABELS = ["my-job", "job_2", "A"]
#: A transport ladder's rungs carry `_` in the NAME
#: (`02_electrode_L`) and the ordinal is two-or-more digits --
#: `runfiles.STAGE_NAME_CHARS`.  A token pattern narrower than that
#: refused every transport deck (found 2026-09-07 by the suite).
STAGES = [None, "01_coarse", "02_medium", "02_electrode_L",
          "100_final"]
ROLES = [".chk", ".out", ".py", ".run.sh", ".molwatch.log", ".pyscf.log",
         "_optimized.xyz", "_initial.xyz", "_geom_optim.xyz",
         ".XV", ".DM", ".BASIS_ENTHALPY"]
#: ...each with no field, and a role that is a family, with the field its
#: name carries (a transmission channel's digest).
ROLES_AND_FIELDS = ([(role, {}) for role in ROLES]
                    + [(runfiles.ROLE_TBT_DIGEST, {"tbt": "TBT_UP"})])


# --------------------------------------------------------------------- #
#  The generator over its whole parameter space                         #
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("label,stage,role_fields", list(itertools.product(
    LABELS, STAGES, ROLES_AND_FIELDS)))
def test_every_name_the_generator_makes_reads_back_to_its_segments(
        label, stage, role_fields):
    """THE PROPERTY, over the whole product: what `compose` builds, `parse`
    takes apart into the same three segments -- and a family's field, the
    name's ``.name`` giving back the byte-identical filename, which is what
    makes the role's template a declaration rather than a label.

    Round-tripping is the only claim that makes a name trustworthy without looking at it —
    a reader that can recover the segments never needs to know how the writer
    spelled them.
    """
    role, fields = role_fields
    name = compose(label, role, stage, **fields)
    got = parse(name, label)
    assert got is not None, f"{name!r} did not parse"
    assert (got.label, got.stage, got.role, dict(got.fields)) == (
        label, stage, role, fields)
    assert got.name == name


def test_canonical_role_maps_a_name_back_to_its_TEMPLATE():
    """A plain role must come back unchanged and must NOT become fuzzy — ``.out``
    matching ``.pyscf.out``, or ``.log`` matching ``.pyscf.log``, is the failure
    mode that would make every comparison in the module quietly approximate.
    """
    assert canonical_role(".TBT_UP.digest.nc") == (
        runfiles.ROLE_TBT_DIGEST, {"tbt": "TBT_UP"})
    # ...and an engine's file the catalogue names (`runfiles.ENGINE_FILES`):
    # a lead's Green's functions at a voltage, a channel's data file.
    assert canonical_role(".v0.2.TSGFL") == (
        runfiles.SIESTA_TSGF, {"bias": "v0.2", "lead": "L"})
    assert canonical_role(".TBT_DN.nc") == (
        runfiles.TBTRANS_NC, {"tbt": "TBT_DN"})
    for plain in (".out", ".pyscf.log", ".log", "_geom_optim.xyz", ".XV"):
        assert canonical_role(plain) == (plain, {}), plain
    # a value outside the field's shape stays foreign
    assert canonical_role(".TBT_XX.digest.nc") == (".TBT_XX.digest.nc", {})
    assert canonical_role(".x0.2.TSGFL") == (".x0.2.TSGFL", {})


@pytest.mark.parametrize("name,role,fields", [
    ("tsgf/AuBDT.v0.2.TSGFL", runfiles.SIESTA_TSGF,
     {"bias": "v0.2", "lead": "L"}),
    ("AuBDT.TSHS", runfiles.SIESTA_TSGF, None),
], ids=["a-lead-of-ours", "not-of-the-role"])
def test_a_templated_engine_name_reads_back_its_fields(name, role, fields):
    """`runfiles.fields_of`: the fields an engine's file carries, read off
    the name it prints (``Using GF-file '<path>'``) by its row's pattern.
    THE SILENT FAILURE: a lead cut from the name by hand."""
    assert runfiles.fields_of(name, role) == fields


def test_a_file_taken_over_from_another_stage_is_named_for_the_stage_it_lies_in():
    """`RunNames.restaged` over the whole product: a file of one stage's run,
    taken over into another stage's (`execution/runs-of-points.md` § 3,
    op. 3; a displacement sweep's later stage taking the first stage's
    relaxation, `engines/vibration.md` § 5.9), is named as the stage it now
    lies in names it -- its role and fields kept (a prep log's engine); a
    file on the label alone, or of a third stage, as it is.

    THE SILENT FAILURE: the call taken over keeping the first stage's
    names, so the later stage's readers find no output and no conclusion
    in it and read the call pending.  MUTATION THIS MUST FAIL AGAINST:
    ``restaged`` handing the name back as it is."""
    from molbuilder.runfiles import ROLE_PIPELINE_LOG, RunNames
    for label, stage, role in itertools.product(LABELS, STAGES, ROLES):
        name = compose(label, role, stage)
        here = RunNames(label, "03_freq_half")
        got = here.restaged(name, RunNames(label, stage or "01_freq"))
        assert got == (compose(label, role, "03_freq_half") if stage
                       else name), (name, got)
        # A THIRD STAGE'S FILE is not the source's: as it is.
        assert here.restaged(name, RunNames(label, "99_other")) == name
    src, here = RunNames(LABEL, "01_freq"), RunNames(LABEL, "03_freq_half")
    assert here.restaged(src.name(ROLE_PIPELINE_LOG, engine="siesta"),
                         src) == here.name(ROLE_PIPELINE_LOG, engine="siesta")


@pytest.mark.parametrize("stage,expected", [
    (None,        "my-job.chk"),
    ("01_coarse", "my-job_01_coarse.chk"),
])
def test_the_stage_follows_the_label_and_nothing_follows_the_stage(
        stage, expected):
    """`job-contracts.md` § 2.2a: ``<label>[_<stage>]<role>`` -- `_`
    introduces the stage, and nothing stands between it and the role: a run
    folder is one start, and the folder names the run
    (`project-layout.md` § 1.6.1)."""
    assert compose(LABEL, ".chk", stage) == expected


def test_a_role_with_underscores_is_not_mistaken_for_a_stage():
    """`_geom_optim.xyz` is a ROLE; `01_coarse` is a stage.  Splitting on `_`
    cannot tell them apart, and the call sites that tried disagreed: one read
    `my-job_01_coarse_geom_optim.xyz` as stage `01`, another as
    `01_coarse_geom`.  A stage begins with two digits, and that is what ends it.
    """
    assert parse("my-job_01_coarse_geom_optim.xyz", LABEL) == \
        expect(LABEL, "01_coarse", "_geom_optim.xyz")
    # AND WITH A STAGE NAME THAT ITSELF CARRIES `_`, which is the case the
    # separator cannot decide and the role vocabulary can.
    assert parse("my-job_02_electrode_L_geom_optim.xyz", LABEL) == \
        expect(LABEL, "02_electrode_L", "_geom_optim.xyz")
    assert parse("my-job_02_electrode_L.fdf", LABEL) == \
        expect(LABEL, "02_electrode_L", ".fdf")
    # The same trailing role with no stage in front stays a role.
    assert parse("my-job_geom_optim.xyz", LABEL) == \
        expect(LABEL, None, "_geom_optim.xyz")


def test_carried_is_the_absence_of_a_stage():
    """SIESTA's .XV/.DM and PySCF's .chk/_optimized.xyz cross rungs.  A stage
    in them would make each rung hunt for a file only its own stage wrote."""
    assert parse(compose(LABEL, ".chk"), LABEL).stage is None
    assert parse(compose(LABEL, "_optimized.xyz"), LABEL).stage is None
    assert parse(compose(LABEL, ".molwatch.log", "01_coarse"),
                 LABEL).stage == "01_coarse"


def test_another_labels_file_is_not_claimed():
    assert parse("other-job.chk", LABEL) is None
    assert parse("my-jobbish.chk", LABEL) is None


# --------------------------------------------------------------------- #
#  What the generator refuses                                           #
# --------------------------------------------------------------------- #

def test_a_role_without_its_separator_is_refused():
    with pytest.raises(RunFileError, match="must begin with"):
        compose(LABEL, "chk")


@pytest.mark.parametrize("bad", ["my job", "my.job", "", "a/b"])
def test_a_label_that_cannot_be_read_back_is_refused(bad):
    """A dot, a space or a slash makes `parse` ambiguous, so it is refused at
    COMPOSE time — where the caller still knows what it meant."""
    with pytest.raises(RunFileError, match="single"):
        compose(bad, ".chk")


@pytest.mark.parametrize("bad", ["coarse", "1_coarse", "01coarse", "01_", "",
                                 "01_a-b", "01_a.b"])
def test_a_malformed_stage_is_refused_rather_than_embedded(bad):
    with pytest.raises(RunFileError, match="NN_name"):
        compose(LABEL, ".chk", bad)


@pytest.mark.parametrize("bad", [1, 2, 0])
def test_a_stage_POSITION_cannot_become_a_name(bad):
    """A positional name silently reassigns outputs the moment the ladder grows a
    rung (§ 6.3).  Refused as a wrong TYPE, at the call."""
    with pytest.raises(RunFileError, match="POSITION is not a token"):
        compose(LABEL, ".molwatch.log", bad)


@pytest.mark.parametrize("role,fields,words", [
    (".out", {"run": 0}, "carries no field"),
    (".out", {"seg": 2}, "carries no field"),
    (runfiles.ROLE_TBT_DIGEST, {}, "needs the field"),
    (runfiles.ROLE_TBT_DIGEST, {"tbt": "TBT_XX"}, "declared shape"),
], ids=["a-try-number", "an-invented-field", "a-family-s-field-left-out",
        "a-field-of-the-wrong-shape"])
def test_a_name_whose_fields_are_not_its_role_s_is_refused(role, fields,
                                                           words):
    """A name carries what its role declares and nothing more, each field
    in its declared shape -- else `parse` could not read it back.  A try's
    number is no part of a run's names (`project-layout.md` § 1.6.1), and a
    caller inventing a field at the call site would spell a name nothing
    reads back; a family's name without its field, or with a value outside
    the field's shape, names no file of the family.  THE SILENT FAILURE: a
    ``run=`` left at a call site still composing a ``-run0`` name that no
    reader of the run finds."""
    with pytest.raises(RunFileError, match=words):
        compose(LABEL, role, "01_coarse", **fields)


#: EVERY DOOR THAT TAKES A ROLE (`job-contracts.md` § 2.2a), asked alike: a
#: folder and a role -- and what it answers for the label's file in that
#: role, the folder holding it.
DOORS = {
    "compose": (lambda d, role: compose(LABEL, role),
                lambda role: LABEL + role),
    "tail": (lambda d, role: tail(role), lambda role: role),
    "find": (lambda d, role: [p.name for p, _rf in find(d, LABEL, role=role)],
             lambda role: [LABEL + role]),
    "find_on_label": (lambda d, role: [p.name for p in
                                       find_on_label(d, LABEL, role)],
                      lambda role: [LABEL + role]),
    "stem_before": (lambda d, role: stem_before(LABEL + role, role),
                    lambda role: LABEL),
}


@pytest.mark.parametrize("role", [".out", ".XV", ".TBT_UP.nc"],
                         ids=["a-row-of-the-catalogue",
                              "an-engine-file-it-names",
                              "a-name-of-a-templated-row"])
@pytest.mark.parametrize("door", DOORS)
def test_a_declared_role_is_answered_by_every_door(door, role, tmp_path):
    """What the one check takes, every door answers for: a row of
    `runfiles.WRITTEN`, an engine's file of `runfiles.ENGINE_FILES`, a
    concrete name of a templated one (a channel's data file).  THE SILENT
    FAILURE: a door checking a narrower list than the others, refusing at
    one call a name another door wrote."""
    (tmp_path / f"{LABEL}{role}").write_text("")
    ask, answer = DOORS[door]
    assert ask(tmp_path, role) == answer(role)


@pytest.mark.parametrize("door,answer", [
    (lambda d: compose(LABEL, "_mine.txt", roles=("_mine.txt",)),
     LABEL + "_mine.txt"),
    (lambda d: tail("_mine.txt", roles=("_mine.txt",)), "_mine.txt"),
    (lambda d: [p.name for p, _rf in
                find(d, LABEL, role="_mine.txt", roles=("_mine.txt",))],
     [LABEL + "_mine.txt"]),
], ids=["compose", "tail", "find"])
def test_a_role_the_caller_hands_in_is_taken(door, answer, tmp_path):
    """The vocabulary a caller holds that neither table may -- a
    calculation's own restart-file list, handed in as ``roles``
    (`job-contracts.md` § 2.2) -- is taken by the doors that compose and
    find a name.  THE SILENT FAILURE: a file a person's own list names
    refused at the call that names it, so a newer engine's file could never
    be carried."""
    (tmp_path / f"{LABEL}_mine.txt").write_text("")
    assert door(tmp_path) == answer


@pytest.mark.parametrize("role,name", [
    (".out", "my-job_01_coarse.out"),
    (".XV", "my-job.XV"),
    (".chk", "my-job.chk"),
    ("_geom.tmp", "my-job_01_coarse_geom.tmp"),
    (".TBT_UP.nc", "my-job.TBT_UP.nc"),
], ids=["a-staged-row-of-ours", "SIESTA's-geometry", "PySCF's-checkpoint",
        "geomeTRIC's-scratch-on-the-stage", "a-name-of-a-templated-row"])
def test_a_stages_names_name_each_tables_file_as_its_row_says(role, name):
    """`RunNames.name` asks the one check, and names a file of either table
    on the stage's stem or on the label alone as its row says (``staged``).
    THE SILENT FAILURE: a deck naming an engine's file its own way beside
    the stage's names -- the restart list's answer to *named on the label
    alone?* -- which drifts from the row that states it."""
    assert RunNames(LABEL, "01_coarse").name(role) == name


@pytest.mark.parametrize("name,role,beside", [
    ("job.out", ".runtime_info.json", "job.runtime_info.json"),
    ("H2_01_coarse.molwatch.log", ".runtime_info.json",
     "H2_01_coarse.runtime_info.json"),
    ("H2_01_coarse.fdf", ".validation.txt", "H2_01_coarse.validation.txt"),
    ("H2_01_relax_geom_optim.xyz", ".runtime_info.json",
     "H2_01_relax.runtime_info.json"),
    ("H2_initial.xyz", ".parse.log", "H2.parse.log"),
    ("H2.MD.nc", ".runtime_info.json", "H2.runtime_info.json"),
    ("H2.TBT_UP.digest.nc", ".parse.log", "H2.parse.log"),
    ("H2_01_relax.out", ".spectra.json", "H2.spectra.json"),
    ("coordinates.fdf", ".validation.txt", None),
], ids=["an-output", "a-stages-progress-log", "a-deck",
        "geomeTRIC's-trajectory", "an-underscore-role-on-the-label",
        "an-engine's-file", "a-templated-role", "a-row-on-the-label-alone",
        "a-fixed-name"])
def test_the_file_beside_another_is_named_on_its_stem(name, role, beside):
    """`runfiles.named_beside`: the name of a role's file beside a file, on
    the stem the file's own role leaves -- the longest role of either table
    that ends it, an underscore one and a templated one too -- on the label
    alone where the role's row says so, or none for a fixed name.  THE SILENT FAILURE: a runtime record or a
    parse log cut at the last dot (``job.molwatch.runtime_info.json``), or
    none for geomeTRIC's trajectory or an engine's file -- a road file
    refused, its record unwritten."""
    assert named_beside(name, role) == beside


@pytest.mark.parametrize("name,label", [
    ("my-job-v2.out", LABEL),
    ("my-job_01_coarse-v2.out", LABEL),
], ids=["a-longer-label", "a-hyphen-after-the-stage"])
def test_a_hyphen_after_the_label_or_the_stage_is_no_file_of_it(name, label):
    """`-v2` after the label is part of a longer LABEL -- which is why a
    bench trial's `bdt-G1N4C6` reads as a label of its own -- and after a
    stage it is no file of that stage."""
    assert parse(name, label) is None
    assert parse("my-job-v2.out", "my-job-v2") == expect("my-job-v2", None,
                                                         ".out")


# --------------------------------------------------------------------- #
#  The catalogue, and the two views of it                               #
# --------------------------------------------------------------------- #
#
#  `WRITTEN` says what molbuilder writes; `manifest()` the concrete names
#  (the Task-setup card).


def _fields_for(a):
    """A legal value for every field this role declares, from the catalogue.

    `runfiles.FIELDS` carries an ``example`` precisely so a walker like this one
    can fill a template it does not know the shape of -- and a test below pins
    each example to its own shape, so this cannot quietly start composing an
    illegal name.
    """
    from molbuilder.runfiles import FIELDS
    return {f: FIELDS[f].example for f in a.fields}


def test_every_declared_examples_matches_its_own_shape():
    """The example is load-bearing (see `_fields_for`), so it cannot rot."""
    import re
    from molbuilder.runfiles import FIELDS
    for name, f in FIELDS.items():
        assert re.fullmatch(f.shape, f.example), (
            f"field {name!r}: example {f.example!r} does not match its own "
            f"shape {f.shape!r}")


@pytest.mark.parametrize("art", ON_THE_LABEL, ids=lambda a: a.role)
def test_a_file_that_carries_no_stage_never_grows_one(art):
    """The three that belong to the CALCULATION -- the template and the
    source pair -- are written once at the bundle root, so a stage token in
    one would claim a rung wrote it."""
    got = compose("my-job", art.role, "01_coarse" if art.staged else None,
                  **_fields_for(art))
    assert ("_01_coarse" in got) is art.staged


@pytest.mark.parametrize("engine,absent,present", [
    # The DECK each engine runs, and the file each writes its stdout to.
    # `.out` is SIESTA's: PySCF under the wrapper writes `.pyscf.log` and
    # never `.out`, so a PySCF rung's card promised a file no run produces
    # (`model/parse.md` § 5.5).  So is the timing tee's file: it reads the
    # SIESTA family's rows.  The monitor's two are EVERY engine's -- the
    # wrapper starts it from its shared part
    # (`run-reports.md` § 2.3).
    ("pyscf", (".fdf", "_01_coarse.out", "_01_coarse.scf-timing.log"),
     (".py", "_01_coarse.pyscf.log", "_01_coarse.monitor.log",
      "_01_coarse.util.csv")),
])
def test_the_manifest_tells_a_run_about_its_own_engine_only(
        engine, absent, present):
    rows = manifest(LABEL, "01_coarse", engine=engine)
    names = [r["name"] for r in rows]
    for suffix in present:
        assert any(n.endswith(suffix) for n in names), f"{engine}: no {suffix}"
    for suffix in absent:
        assert not any(n.endswith(suffix) for n in names), (
            f"{engine}: named {suffix}, which its engine does not write")
    # No engine named is a question, not a claim: answer for both.
    both = [r["name"] for r in manifest(LABEL, "01_coarse")]
    assert any(n.endswith(".py") for n in both)
    assert any(n.endswith(".fdf") for n in both)
    assert any(n.endswith("_01_coarse.out") for n in both)


def test_the_role_is_what_says_which_engine_wrote_a_file():
    """WHY THE NAME CARRIES NO ENGINE SEGMENT (user asked, 2026-09-07:
    *"engine name should be part of the name?"*).

    It already does, wherever a file is an engine's at all: the two engines'
    roles are DISJOINT, both for what they leave behind (`.XV`/`.DM` against
    `.chk`/`_optimized.xyz`) and for what molbuilder writes for them (`.fdf`
    against `.py` / `.pyscf.log` / `_geom_optim.xyz`).  A fifth segment would restate
    what the suffix already says, and a name with two sources of truth for one
    fact is what § 2.2a exists to stop.

    The rest -- the wrapper, its logs, the trajectory -- is genuinely shared:
    ONE wrapper runs both engines, so an engine token on `.run.sh` would be a
    claim about the file that is not true of it.
    """
    from molbuilder.warmfiles import warm_list
    assert not set(warm_list("siesta").suffixes) & set(warm_list("pyscf").suffixes)
    per_engine = {e: {a.role for a in ON_THE_LABEL if a.engine == e}
                  for e in ("siesta", "pyscf")}
    assert not per_engine["siesta"] & per_engine["pyscf"]
    assert per_engine["siesta"] and per_engine["pyscf"]


def test_a_carried_file_is_named_the_same_whichever_engine_reads_it_next():
    """AND WHY AN ENGINE SEGMENT WOULD BREAK SOMETHING REAL.  A carried file
    is how one rung hands the next its geometry, and the next rung may be the
    other engine (a SIESTA relaxation into a PySCF spectrum).  It is found BY
    NAME, so a name that said which engine wrote it would be invisible to the
    rung that wants it -- the same failure the stage token has, one exception
    further on.
    """
    from molbuilder.warmfiles import warm_list
    for engine in ("siesta", "pyscf"):
        for suffix in warm_list(engine).suffixes:
            name = compose(LABEL, suffix)
            assert parse(name, LABEL).stage is None, name
            assert LABEL + suffix == name, (
                f"{name!r} carries something between the label and the role; "
                f"the next rung looks for {LABEL + suffix!r}")


def test_a_relaxation_is_not_promised_a_spectrum():
    """A list that named a file the run will never write is the same fault as
    one that omits a file it does -- an answer a person cannot check against
    the folder.  `.spectra.json` is the vibration calculation's."""
    relax = {r["name"] for r in manifest(LABEL, None, engine="pyscf",
                                         calculation="optimization")}
    vib = {r["name"] for r in manifest(LABEL, None, engine="pyscf",
                                       calculation="vibration")}
    assert compose(LABEL, ".spectra.json") not in relax
    assert compose(LABEL, ".spectra.json") in vib
    # Everything a relaxation writes, a vibration writes too: the kind ADDS.
    assert relax < vib
    # And a caller that has not asked which kind is told about both, because
    # None here is "no question asked", not "the default kind".
    assert compose(LABEL, ".spectra.json") in {
        r["name"] for r in manifest(LABEL, None, engine="pyscf")}


# ══ THE READER — find ═══════════════════════════════════════════════════════

class TestTheReader:
    """`find` — `compose`'s counterpart (project-layout § 4.5)."""

    @staticmethod
    def _lay(d, names):
        for n in names:
            (d / n).write_text("")
        return d

    def test_only_our_files_come_back(self, tmp_path):
        self._lay(tmp_path, ["JOB.out", "JOB.fdf",
                             "somebody-elses.log", "OTHER.out"])
        got = [p.name for p, _ in find(tmp_path, "JOB")]
        assert got == ["JOB.fdf", "JOB.out"], got

    def test_a_role_narrows_it(self, tmp_path):
        self._lay(tmp_path, ["JOB.out", "JOB.concluded", "JOB.fdf"])
        got = [p.name for p, _ in find(tmp_path, "JOB", role=".out")]
        assert got == ["JOB.out"], got

    def test_a_directory_that_is_not_there_is_empty_not_an_error(self, tmp_path):
        assert find(tmp_path / "nope", "JOB") == []


class TestFindingARoleWithNoLabel:
    """`find_by_role` — for the caller that has a folder and no label."""

    @pytest.mark.parametrize("names,role,found", [
        (("JOB_01_c.fdf", "SOMEBODY_ELSE.fdf", "notes.txt"), ".fdf",
         ["JOB_01_c.fdf", "SOMEBODY_ELSE.fdf"]),
        (("a.TBT.digest.nc", "b.TBT_UP.digest.nc", "a.out"),
         runfiles.ROLE_TBT_DIGEST, ["a.TBT.digest.nc", "b.TBT_UP.digest.nc"]),
    ], ids=["a-plain-role", "a-family"])
    def test_it_returns_every_file_in_that_role(self, tmp_path, names, role,
                                                found):
        """Every file of the role, whoever's label it carries -- a family's
        too, its role recognisable on its own."""
        for n in names:
            (tmp_path / n).write_text("")
        assert [p.name for p in find_by_role(tmp_path, role)] == found

    def test_an_UNDERSCORE_role_is_refused_rather_than_answered(self, tmp_path):
        """`parse` states the reason: a stage NAME may contain `_` too, so an
        underscore role and a stage cannot be told apart without a label.
        Answering anyway would split `my-job_01_coarse_geom_optim.xyz` at the
        wrong place — the exact defect `parse` was written to end."""
        with pytest.raises(RunFileError) as exc:
            find_by_role(tmp_path, "_geom_optim.xyz")
        assert "without a label" in str(exc.value)
        assert "find(dir, label" in str(exc.value)

    def test_a_directory_that_is_not_there_is_empty(self, tmp_path):
        assert find_by_role(tmp_path / "nope", ".fdf") == []


def test_find_returns_files_and_not_directories(tmp_path):
    """`find`'s first line says *our FILES*, and it iterated everything.

    Found by reading the module end to end rather than by a failure: the two
    halves of one door disagreed, since `find_by_role` had always checked.
    Unreachable in today's layouts — a stage directory carries no label prefix
    — which is exactly why nothing caught it, and why the claim was worth
    making true rather than narrowing.
    """
    (tmp_path / "JOB.out").write_text("")
    (tmp_path / "JOB.concluded").mkdir()         # a directory that parses
    got = [p.name for p, _ in find(tmp_path, "JOB")]
    assert got == ["JOB.out"], got


#: The stage's names every deck of :func:`test_what_travels_beside_a_deck_is_its_engines_and_its_kinds` is named by.
_NAMES = runfiles.RunNames("h2", "01_coarse")


@pytest.mark.parametrize("engine,calculation,theirs", [
    ("pyscf", "optimization", (runfiles.PYSCF_BUNDLE,)),
    ("siesta", "optimization", (runfiles.MAKOV_PAYNE_SCRIPT,)),
    ("pyscf", "vibration", (runfiles.PYSCF_BUNDLE,)),
    ("siesta", "vibration", (runfiles.MAKOV_PAYNE_SCRIPT,
                             "h2_01_coarse.finish.sh",
                             "h2_01_coarse.pick.sh",
                             "h2_01_coarse.plan.sh",
                             runfiles.COORDINATES_FILE)),
], ids=["a-PySCF-deck", "a-SIESTA-relaxation", "a-PySCF-vibration",
        "a-SIESTA-vibration"])
def test_what_travels_beside_a_deck_is_its_engines_and_its_kinds(
        engine, calculation, theirs):
    """`job-contracts.md` § 2.2: the files a launch brings beside a deck are
    the catalogue's travelling rows, each narrowed by its own engine and
    kind -- the run script, its header and the monitor beside every deck,
    then what this engine's and this kind's runs open.  THE SILENT FAILURE:
    one hand list for every deck -- SIESTA's charge-correction script and a
    vibration call's coordinates file brought beside a PySCF script, and
    claimed as prep's own beside it."""
    names = _NAMES
    assert sorted(runfiles.beside_the_deck(engine, calculation, None,
                                           names)) == sorted(
        (names.run_script, names.header, runfiles.MONITOR_BUNDLE, *theirs))


def test_a_planned_point_gets_what_is_its_own_and_none_of_the_programs():
    """`runs-of-points.md` § 1.2, *What a planned point's folder holds*: a
    SIESTA vibration's optical call -- planned in the run's `optical/` --
    gets its run script and its coordinates beside its deck, never the
    job's programs, the scripts that run in the container, the queue header
    or the job's finish: it runs the container's one copy.  THE SILENT
    COST: about 1 MB of programs copied into each of 601 calls."""
    names = _NAMES
    assert runfiles.beside_the_deck("siesta", "vibration",
                                    runfiles.VIBRATION_BUNDLE, names,
                                    planned=True) == (
        names.run_script, runfiles.COORDINATES_FILE)
