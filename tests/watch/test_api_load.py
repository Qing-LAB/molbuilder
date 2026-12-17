"""End-to-end tests for /api/watch/load: JSON path mode + multipart upload mode.

The multipart branch is the file-picker fallback for users who click
Load without typing a path.  These tests verify both flows produce a
parseable response and that uploaded files come back tagged
``uploaded=True``.
"""

from __future__ import annotations

import io

import pytest

#: Each test stands on its own projects tree (`isolated_projects_root`):
#: the route fences a path to the projects tree (`web-api.md` § 2.1), so
#: the files a test loads lie in it.
pytestmark = pytest.mark.usefixtures("isolated_projects_root")


# --------------------------------------------------------------------- #
#  JSON path mode (live-watch)                                          #
# --------------------------------------------------------------------- #


def test_load_by_json_path_missing_file(web_client, isolated_projects_root):
    r = web_client.post("/api/watch/load",
                        json={"path": str(isolated_projects_root / "nope.out")})
    body = r.get_json()
    assert r.status_code == 404
    assert body["ok"] is False


def test_load_by_json_path_empty(web_client):
    r = web_client.post("/api/watch/load", json={"path": ""})
    body = r.get_json()
    assert r.status_code == 400
    assert body["ok"] is False


def test_a_saved_structure_is_no_runs_frames(web_client, isolated_projects_root):
    """`model/parse.md` § 4: this route shows a run's frames, so a saved
    structure -- a pair, read whole by `structure-pair` -- is refused,
    naming its reader.  THE SILENT FAILURE (to 2.69.19): it was read here by
    `xyz` alone, a run of one frame with its box and labels left behind."""
    from support.road import structure_saved
    path = isolated_projects_root / structure_saved(isolated_projects_root)
    r = web_client.post("/api/watch/load", json={"path": str(path)})
    assert r.status_code == 400, r.get_json()
    assert "'structure-pair' parser" in r.get_json()["error"], r.get_json()


# --------------------------------------------------------------------- #
#  Multipart upload mode (file-picker fallback)                         #
# --------------------------------------------------------------------- #


def test_load_by_multipart_unrecognised_format(web_client):
    """An upload that no parser claims should 400 cleanly and not
    leave a stale temp file referenced in _state."""
    fd = {
        "file": (io.BytesIO(b"junk content nothing recognises\n"),
                 "garbage.txt"),
    }
    r = web_client.post("/api/watch/load",
                        data=fd,
                        content_type="multipart/form-data")
    assert r.status_code == 400
    body = r.get_json()
    assert body["ok"] is False


def test_an_upload_answers_the_structure_once(web_client):
    """`web-api.md` § 1 and the `/api/watch/*` row: a load answers frame 0
    as the structure's envelope, the one carrier of what is said about it --
    no `atom_metadata`, `periodicity` or `info` beside it; an upload, of no
    run, says nothing of one.  THE SILENT FAILURE (to 2.69.21): the load
    sent the run's labels, box and record twice, in the envelope and in
    three blocks beside it."""
    from molbuilder.structure import Structure
    from support.road import H2, road_structure
    made = road_structure(H2)
    r = web_client.post("/api/watch/load", data={
        "file": (io.BytesIO(made.to_xyz().encode()), "h2_steps.xyz")},
        content_type="multipart/form-data")
    answer = r.get_json()
    assert r.status_code == 200, answer
    assert not {"atom_metadata", "periodicity", "info"} & set(answer), (
        sorted(answer))
    assert Structure.from_dict(answer["structure"]).elements == made.elements
    assert answer["notices"] == [], answer["notices"]


# --------------------------------------------------------------------- #
#  Directory mode (a folder molbuilder lays out)                        #
#                                                                       #
#  The loader resolves a directory path to a single file through the   #
#  run door (`model/parse.md` § 5.1-§ 5.2, job-contracts.md § 2.4).     #
#  These tests pin the route's half of it, so a regression at the      #
#  protocol boundary fails here rather than as "load failed".          #
# --------------------------------------------------------------------- #


def test_load_directory_empty_returns_chain_error(web_client,
                                                  isolated_projects_root):
    """A directory no calculation claims returns a 404 whose error message
    says why nothing opens: it holds no run of ours, so none of its files is
    opened on its own (`model/parse.md` § 5.0)."""
    r = web_client.post("/api/watch/load",
                        json={"path": str(isolated_projects_root)})
    body = r.get_json()
    assert r.status_code == 404
    assert body["ok"] is False
    # The trail says what it found: a folder no calculation claims.
    assert "not marked as part of a calculation" in body["error"], body


# --------------------------------------------------------------------- #
#  `format` names the ENGINE, not the parser that read the file         #
# --------------------------------------------------------------------- #


#: WHAT THE TRAJECTORY VIEWER SAYS OF A RUN OF EACH ENGINE -- its SCF line's
#: heading and the word its steps are counted by, `web/trajectory.md` § 4.
_VIEWER_WORDS = {"siesta": ("SIESTA DFT SCF progress", "CG/MD step"),
                 "pyscf": ("PySCF SCF progress", "Geom-opt step")}


@pytest.mark.parametrize("engine", ["siesta", "pyscf"])
def test_format_names_the_engine_not_the_parser_that_read_it(
        web_client, isolated_projects_root, engine):
    """A `.molwatch.log` is read by the parser named `molwatch` whatever
    wrote it — and the wire must still say which ENGINE ran, and carry what
    the viewer says of a run of it.

    Two different facts share one field's name if you are not careful:

        `label`  — who read it   ("molwatch unified log (.molwatch.log)")
        `format` — what ran it   ("siesta" / "pyscf")

    For an engine-native file they coincide — a SIESTA `.out` is read by
    the parser called `siesta`.  They diverge for exactly the file
    `job-contracts.md` § calls *"THE canonical trajectory, preferred by
    every reader"*.  The viewer's words for the run -- its SCF line's
    heading, the word its steps are counted by -- are the engine's record's,
    served with the file (`viewer_words`, `web/trajectory.md` § 4): the page
    branches on no engine's name, so a load that named the parser, or
    served no words, would title a SIESTA run with no engine at all.

    The engine is not inferred here from a filename: the log DECLARES it
    (`# engine: <name>`), `parse/engines/molwatch.py` reads that line into
    `source_format`, and the route now reports what the parser found.
    """
    import numpy as np

    from molbuilder.structure import Structure
    from molbuilder.trajectory_log.format import write_initial_preview

    struct = Structure(elements=["H", "H"],
                       positions=np.array([[0.0, 0.0, 0.0],
                                           [0.0, 0.0, 0.74]]))
    log = isolated_projects_root / "probe.molwatch.log"
    # THE PRODUCTION WRITER, with the engine as its own parameter -- the
    # same door SIESTA's parser-on-stdout path and the PySCF emitter use.
    write_initial_preview(struct, log, job="probe", engine=engine)

    r = web_client.post("/api/watch/load", json={"path": str(log)})
    body = r.get_json()
    assert body["ok"], body
    assert body["format"] == engine, (
        f"the wire says format={body['format']!r} for a log whose own "
        f"header declares `# engine: {engine}`.  `format` names the engine "
        f"that ran; `label` names the parser that read it -- and for a "
        f".molwatch.log the parser is always `molwatch`, which is why "
        f"reporting the parser's name here erased the distinction for "
        f"every molbuilder-generated run.")
    assert "molwatch" in body["label"].lower(), (
        f"label={body['label']!r} -- it should still name the READER, so "
        f"the two facts stay separable")
    said = body.get("viewer_words") or {}
    assert (said.get("scf_title"), said.get("step")) == _VIEWER_WORDS[engine], (
        body.get("viewer_words"))


def test_an_upload_never_asks_the_temp_directory_which_engine_ran(
        web_client, tmp_path, monkeypatch):
    """LOAD and POLL must agree about an uploaded file's engine.

    An upload has no run directory. `web-api.md`'s `/api/watch/*` row:
    *"`source_format` is the fallback and only an upload reaches it"* --
    so the load path passes `None` to `_engine_of` deliberately.  The
    POLL path passed `os.path.dirname(state["path"])`, which for an
    upload is the SYSTEM TEMP DIRECTORY: shared, and full of files
    belonging to other work.  One file then got two answers, the second
    decided by litter -- and every `*.py` / `*.fdf` / `*.run.sh` in
    `/tmp` was read on every poll to reach it.

    The `.fdf` planted below is the whole point: it makes the temp
    directory sniff as SIESTA, so a poll that asks the directory must
    disagree with the load.  Without it this test passes against the bug.
    """
    import tempfile as _tempfile

    monkeypatch.setattr(_tempfile, "tempdir", str(tmp_path))
    (tmp_path / "someone_elses_run.fdf").write_text("SystemLabel other\n")

    # Built through the production writer, not hand-typed: a log the
    # parser refuses proves nothing about which directory was asked.
    import numpy as np

    from molbuilder.structure import Structure
    from molbuilder.trajectory_log.format import write_initial_preview

    src = tmp_path / "src" / "co2.molwatch.log"
    src.parent.mkdir()
    write_initial_preview(
        Structure(elements=["O", "C", "O"],
                  positions=np.array([[0.0, 0.0, -1.16],
                                      [0.0, 0.0, 0.0],
                                      [0.0, 0.0, 1.16]]),
                  vacuum=(10.0, 10.0, 10.0)),
        src, job="co2", engine="pyscf")
    r = web_client.post("/api/watch/load",
                        data={"file": (io.BytesIO(src.read_bytes()),
                                   "co2.molwatch.log")},
                        content_type="multipart/form-data")
    load = r.get_json()
    assert load["ok"] is True, load
    assert load["uploaded"] is True

    poll = web_client.get("/api/watch/data").get_json()
    assert poll["ok"] is True, poll
    assert poll["format"] == load["format"], (
        f"the load says the engine is {load['format']!r} and the poll says "
        f"{poll['format']!r}. The poll is asking the shared temp directory, "
        f"where an unrelated '.fdf' is sitting.")


def test_a_pyscf_runs_memory_cap_is_said_as_every_size_is(
        web_client, isolated_projects_root, monkeypatch):
    """`web/trajectory.md` § 4; `web/web-api.md`, the `/api/watch/*` row:
    the memory cap a PySCF run's script set -- the ``max_memory_mb`` its
    progress log's header states -- rides the load's ``data`` in the one
    spelling of a size, the server's (``memory_cap_words``,
    `units.size_words`).  The log is written by the PySCF writer's own door
    (`trajectory_log.emitter.header_and_preview`), its runtime facts as the
    script takes them (`runtime_info.cap_threads`, then `runtime_facts`).
    THE SILENT FAILURE: the panel spelling the cap a way of its own, or
    saying none."""
    from molbuilder.runtime_info import cap_threads, runtime_facts
    from molbuilder.trajectory_log.emitter import header_and_preview
    from molbuilder.units import size_words
    for var in ("OMP_NUM_THREADS", "MB_CPUS_PER_TASK",
                "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        # Recorded first, so what `cap_threads` sets is taken away after.
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)
    facts = runtime_facts(*cap_threads(1), max_memory_mb=4000)
    log = isolated_projects_root / "H2.molwatch.log"
    log.write_text(header_and_preview(
        job="H2", engine="pyscf", generator="molbuilder",
        elements=["H", "H"], coords_ang=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
        runtime_info=facts))
    body = web_client.post("/api/watch/load",
                           json={"path": str(log)}).get_json()
    assert body["ok"], body
    assert body["data"].get("memory_cap_words") == size_words(4000 * 2 ** 20), (
        body["data"].get("runtime_info"))
