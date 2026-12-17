"""The checkpoint HTTP surface (§ 5's verbs, over the wire).

**Contract:** [`checkpointing.md`](?doc=execution/checkpointing.md) § 5 · § 7.1 ·
A4 · A5 · L3 · L4 · S1c. Envelope: [`web-api.md`](?doc=web/web-api.md) § 1.

**Why this file exists separately from the CLI's.** The same `Repo` sits under
both, so a rule proved once is proved — but a *surface* can drop a refusal, add
a parameter the contract removed, or default something that must be asked. Those
are the failures this looks for, and none of them are visible from the module.

Real filesystem, real git, no mocks.
"""
from __future__ import annotations

import pytest

BIG = b"\x01" * 5000


@pytest.fixture()
def calc(isolated_projects_root, checkpoint_config):
    """The classification is server-wide (S1c); the folder carries none.

    The folder lies in the test's own projects tree, the one door pointed at
    it (`isolated_projects_root`): since web-api.md § 2.1 every route fences a
    browser-supplied path to that tree BEFORE calling the module behind it,
    and a path outside it is refused -- the point of the fence."""
    checkpoint_config(size_limit_bytes=1024, engines={"generic": []})
    root = isolated_projects_root / "BDT_Au_relax"
    root.mkdir()
    (root / "job.fdf").write_text("SystemLabel job\n")
    return root


def _get(web_client, route, calc, **params):
    query = "&".join([f"path={calc}"] + [f"{k}={v}" for k, v in params.items()])
    return web_client.get(f"/api/checkpoint/{route}?{query}")


def _post(web_client, route, calc, **body):
    return web_client.post(f"/api/checkpoint/{route}",
                       json={"path": str(calc), **body})


@pytest.fixture()
def started(web_client, calc):
    _post(web_client, "init", calc, note="set up")
    return calc


# ------------------------------------------------------------------ #
#  The route set is the contract's verbs, and nothing retired         #
# ------------------------------------------------------------------ #


def test_there_is_no_route_that_edits_the_classification(web_client, started):
    """S1c: the classification has ONE home, and it is molbuilder.json.

    A per-folder editor is what let two folders behave differently for no
    recorded reason — and let somebody change the rules between a save and a
    restore, which is the hazard I2c is about.
    """
    assert _post(web_client, "config", started,
                 archive_globs=["*.DM"]).status_code in (404, 405)


# ------------------------------------------------------------------ #
#  state — where you stand, and what is unsaved                       #
# ------------------------------------------------------------------ #


def test_state_reports_where_the_folder_stands(web_client, started):
    body = _get(web_client, "state", started).get_json()
    assert body["ok"] and body["initialized"]
    assert body["standing_at"]["note"] == "set up"
    assert body["clean"] and body["unsaved"] == []


def test_state_names_the_three_shapes(web_client, started, calc):
    (calc / "keep.txt").write_text("a\n")
    (calc / "gone.txt").write_text("b\n")
    _post(web_client, "save", started, note="two files")
    (calc / "keep.txt").write_text("edited\n")
    (calc / "fresh.bin").write_bytes(BIG)
    (calc / "gone.txt").unlink()

    body = _get(web_client, "state", started).get_json()
    assert not body["clean"]
    assert "keep.txt" in body["changed"]
    assert "fresh.bin" in body["added"]
    assert "gone.txt" in body["deleted"]
    # ...AND WHAT IS UNSAVED, the list the panel's pill counts: every one
    # of the three shapes -- a file added or deleted is as unsaved as one
    # changed.
    assert sorted(body["unsaved"]) == ["fresh.bin", "gone.txt", "keep.txt"], \
        body["unsaved"]


def test_state_on_a_plain_folder_says_it_is_not_initialised(web_client, calc):
    body = _get(web_client, "state", calc).get_json()
    assert body["ok"] and body["initialized"] is False


def test_state_of_a_folder_not_there_is_404(web_client, isolated_projects_root):
    """A folder that is not there: 404, the one must-exist answer
    (`web-api.md` § 1's status table, `files._existing`)."""
    r = _get(web_client, "state", isolated_projects_root / "nope")
    assert r.status_code == 404
    assert "path does not exist" in r.get_json()["error"]


# ------------------------------------------------------------------ #
#  save — L3's note is required, not defaulted                        #
# ------------------------------------------------------------------ #


@pytest.mark.parametrize("body", [{}, {"note": ""}, {"note": "   "}])
def test_save_without_a_note_is_refused(web_client, started, calc, body):
    """`checkpointing.md` § 5, *Exit codes*; `web-api.md` § Status codes: a
    blank note is the person's to fix -- the owner's refusal
    (`checkpoint.InputError`), an advisory pointing at the note, the CLI's
    exit 2 -- and nothing is saved."""
    (calc / "job.XV").write_text("x\n")
    before = len(_get(web_client, "list", started).get_json()["states"])
    r = _post(web_client, "save", started, **body)
    j = r.get_json()
    assert r.status_code == 200 and j["ok"] is False, j
    assert "note" in j["error"]
    assert [i["where"] for i in j["issues"]] == ["note"], j
    assert len(_get(web_client, "list", started).get_json()["states"]) == before, \
        "a state was saved without a note"


def test_save_returns_the_state_it_made(web_client, started, calc):
    (calc / "job.XV").write_text("x\n")
    body = _post(web_client, "save", started,
                 note="stage 1 converged, 41 steps").get_json()
    assert body["ok"] and body["changed"]
    assert body["state"]["note"] == "stage 1 converged, 41 steps"
    assert body["state"]["calculation"] == "BDT_Au_relax"
    assert body["state"]["archive"], "every state names its archive (I2b)"


def test_save_says_when_nothing_changed_rather_than_inventing_a_state(
        web_client, started):
    body = _post(web_client, "save", started, note="nothing happened").get_json()
    assert body["ok"] and body["changed"] is False and body["state"] is None


# ------------------------------------------------------------------ #
#  list — § 7.1's fork must be visible over the wire                  #
# ------------------------------------------------------------------ #


def test_list_shows_a_fork_as_two_states_from_one_parent(web_client, started, calc):
    (calc / "job.XV").write_text("one\n")
    stage1 = _post(web_client, "save", started, note="stage 1").get_json()["state"]
    (calc / "job.XV").write_text("200\n")
    _post(web_client, "save", started, note="attempt A")
    _post(web_client, "restore", started, state=stage1["id"])
    (calc / "job.XV").write_text("300\n")
    _post(web_client, "save", started, note="attempt B")

    body = _get(web_client, "list", started).get_json()
    parents = [s["parent"] for s in body["states"] if s["note"].startswith("attempt")]
    assert parents == [stage1["id"], stage1["id"]], (
        "the panel cannot draw alternatives unless both name the same parent")
    # ...AND SAYS THE PARENT IN THE PARENT ROW'S OWN SHORT WORDS (web-api.md,
    # *A state crosses as*): the panel never cuts an id itself.
    shorts = [s.get("parent_short") for s in body["states"]
              if s["note"].startswith("attempt")]
    assert shorts == [stage1["short"], stage1["short"]], shorts


def test_list_carries_tags_and_where_you_stand(web_client, started, calc):
    (calc / "job.XV").write_text("x\n")
    state = _post(web_client, "save", started, note="stage 1").get_json()["state"]
    _post(web_client, "tag", started, name="stage1-good", note="trusted")
    body = _get(web_client, "list", started).get_json()
    assert body["standing_at"]["id"] == state["id"], (
        "/list and /state must name the same field the same way")
    assert [t["name"] for t in body["tags"]] == ["stage1-good"]
    assert "stage1-good" in [t for s in body["states"] for t in s["tags"]]


def test_the_command_line_and_the_page_refuse_a_folder_with_no_history_alike(
        web_client, calc):
    """`checkpoint list` in a folder with no history (ui-contract § 12.1:
    one sentence for both surfaces): the command exits 2 naming the folder
    and the command that gives it a history, and the route answers 409 in
    the same words."""
    from click.testing import CliRunner
    from molbuilder.cli import cli
    r = CliRunner().invoke(cli, ["checkpoint", "list", "-p", str(calc)])
    assert r.exit_code == 2, r.output
    assert "molbuilder checkpoint init" in r.output, r.output
    page = _get(web_client, "list", calc)
    assert page.status_code == 409, page.get_json()
    assert f"Error: {page.get_json()['error']}" in r.output, (page.get_json(),
                                                              r.output)


# ------------------------------------------------------------------ #
#  restore — A5 as an advisory, force as the way through              #
# ------------------------------------------------------------------ #


def test_restore_refuses_unsaved_work_and_names_every_file(web_client, started,
                                                           calc):
    (calc / "job.XV").write_text("saved\n")
    state = _post(web_client, "save", started, note="stage 1").get_json()["state"]
    (calc / "job.XV").write_text("unsaved\n")
    (calc / "new.bin").write_bytes(BIG)

    r = _post(web_client, "restore", started, state=state["id"])
    assert r.status_code == 200, "a refusal the user can act on is an advisory"
    body = r.get_json()
    assert body["ok"] is False
    assert "job.XV" in body["error"] and "new.bin" in body["error"]
    assert body["errors_only"], "the canonical envelope shape (web-api.md § 1)"


def test_restore_with_force_completes(web_client, started, calc):
    (calc / "job.XV").write_text("saved\n")
    state = _post(web_client, "save", started, note="stage 1").get_json()["state"]
    (calc / "job.XV").write_text("unsaved\n")
    body = _post(web_client, "restore", started,
                 state=state["id"], force=True).get_json()
    assert body["ok"] and body["state"]["id"] == state["id"]
    assert (calc / "job.XV").read_text() == "saved\n"


def test_restore_accepts_a_tag(web_client, started, calc):
    (calc / "job.XV").write_text("good\n")
    _post(web_client, "save", started, note="the geometry I trust")
    _post(web_client, "tag", started, name="stage1-good", note="trusted")
    (calc / "job.XV").write_text("elsewhere\n")
    _post(web_client, "save", started, note="elsewhere")

    assert _post(web_client, "restore", started,
                 state="stage1-good").get_json()["ok"]
    assert (calc / "job.XV").read_text() == "good\n"


def test_restore_of_an_unknown_state_is_a_404(web_client, started):
    assert _post(web_client, "restore", started,
                 state="no-such-state").status_code == 404


def test_restore_without_a_state_is_a_protocol_error(web_client, started):
    assert _post(web_client, "restore", started).status_code == 400


# ------------------------------------------------------------------ #
#  tag — L4, and the note that makes it worth having                  #
# ------------------------------------------------------------------ #


def test_a_tag_needs_a_name_and_a_note(web_client, started):
    """A blank tag name or note is the person's to fix: the owner's refusal
    in its words, an advisory (`checkpointing.md` § 5)."""
    for body, words in (({"note": "why"}, "name"), ({"name": "x"}, "note")):
        r = _post(web_client, "tag", started, **body)
        j = r.get_json()
        assert r.status_code == 200 and j["ok"] is False, j
        assert words in j["error"], j
    assert _get(web_client, "list", started).get_json()["tags"] == []


def test_nothing_tags_a_state_on_your_behalf(web_client, started, calc):
    for i in range(3):
        (calc / "job.XV").write_text(f"{i}\n")
        _post(web_client, "save", started, note=f"stage {i} converged")
    assert _get(web_client, "list", started).get_json()["tags"] == []


# ------------------------------------------------------------------ #
#  init                                                               #
# ------------------------------------------------------------------ #


def test_init_is_idempotent_and_says_so(web_client, calc):
    first = _post(web_client, "init", calc, note="set up").get_json()
    assert first["ok"] and first["already"] is False
    second = _post(web_client, "init", calc, note="set up").get_json()
    assert second["ok"] and second["already"] is True


def test_init_refuses_a_calculation_name_needing_repair(
        web_client, isolated_projects_root):
    root = isolated_projects_root / "has spaces!"
    root.mkdir()
    (root / "job.fdf").write_text("x\n")
    body = _post(web_client, "init", root, note="set up").get_json()
    assert body["ok"] is False and body["errors_only"]


def test_save_refuses_a_bad_calculation_name_as_an_advisory_not_a_fault(
        web_client, isolated_projects_root, checkpoint_config):
    """§ 15's rule, on the route where it was most recently broken.

    A save validates the calculation's name too (L3), because a folder somebody
    `git init`-ed by hand never passed through `init`'s gate. When that check
    was added, this route had no clause for it — so a name the user fixes with
    **one command** came back as HTTP 500, a *server fault*. That is exactly
    the inversion § 15 names, pointed the other way: *"a surface that cannot
    tell them apart reports 'fix your input' for a broken disk"*, and here it
    reported a broken disk for a fixable input.

    The panel renders a fault as "something went wrong" with nothing to do
    about it, so the bucket is the whole of what the user gets.
    """
    import subprocess
    checkpoint_config(size_limit_bytes=1024, engines={"generic": []})
    root = isolated_projects_root / "has spaces!"
    root.mkdir()
    (root / "job.fdf").write_text("x\n")
    subprocess.run(["git", "init", "-q", "."], cwd=root, check=True)

    r = _post(web_client, "save", root, note="stage 1 converged")
    assert r.status_code == 200, (
        "a name the user can repair is an advisory, not a server fault")
    body = r.get_json()
    assert body["ok"] is False and body["errors_only"]
    assert "--calculation" in body["error"], (
        "and the advisory has to say what to do about it")


def test_init_can_name_a_folder_that_is_already_a_git_repository(
        web_client, isolated_projects_root, checkpoint_config):
    """The panel's only way out of a refused save, and it was closed.

    A folder somebody `git init`-ed by hand cannot be saved until it has a
    calculation name (L3). This route answered `ok:true, already:true` and
    **silently dropped the `calculation` in the request** — a dead end wearing
    a success code, and the panel had no other control that could supply one.

    The `where` on the refusal is load-bearing: it is how a surface tells *this
    folder needs a name* (which a name fixes) from *this folder holds several
    calculations* (which it does not), so it is asserted rather than assumed.
    """
    import subprocess
    checkpoint_config(size_limit_bytes=1024, engines={"generic": []})
    root = isolated_projects_root / "has spaces!"
    root.mkdir()
    (root / "job.fdf").write_text("x\n")
    subprocess.run(["git", "init", "-q", "."], cwd=root, check=True)

    refused = _post(web_client, "save", root, note="stage 1").get_json()
    assert refused["ok"] is False
    assert refused["errors_only"][0]["where"] == "calculation", (
        "the panel branches on this to decide whether to ask for a name")

    no_name = _post(web_client, "init", root).get_json()
    assert no_name["ok"] is False, (
        "init without a usable name must refuse, not report success")

    named = _post(web_client, "init", root, calculation="BDT_Au_relax").get_json()
    assert named["ok"] and named["calculation"] == "BDT_Au_relax"

    saved = _post(web_client, "save", root, note="stage 1 converged").get_json()
    assert saved["ok"] and saved["state"]["calculation"] == "BDT_Au_relax", (
        "naming the folder did not actually unblock the save")


def test_init_on_a_named_folder_reports_it_and_changes_nothing(web_client, started):
    """The repair above must not disturb the ordinary idempotent case."""
    first = _get(web_client, "list", started).get_json()["states"]
    body = _post(web_client, "init", started,
                 calculation="SomethingElse").get_json()
    assert body["ok"] and body["already"] is True
    assert body["calculation"] == "BDT_Au_relax", (
        "the name is fixed at init; a later one must not rewrite it")
    after = _get(web_client, "list", started).get_json()["states"]
    assert [s["id"] for s in after] == [s["id"] for s in first], (
        "init made a second state")


def test_a_bad_limit_is_the_callers_mistake_not_the_servers(web_client, started):
    """A negative count reached git as `-n-5` and came back as a 500.

    The server reporting its own fault for a caller's typo sends whoever is
    debugging to the wrong side of the wire.
    """
    assert _get(web_client, "list", started, limit=-5).status_code == 400
    assert _get(web_client, "list", started, limit="abc").status_code == 400
    assert _get(web_client, "list", started, limit=2).status_code == 200


def test_init_refuses_a_folder_of_independent_calculations_as_an_advisory(
        web_client, isolated_projects_root):
    """L1 over the wire, and the **bucket** is the point (§ 15).

    Two refusals reach this route and they are not the same kind of thing.
    `CalculationNameError` and this one are things a **person** resolves --
    rename the folder, or point at one calculation -- so they are advisories
    the panel can render and act on.  Everything else is a fault.  *"A surface
    that cannot tell them apart reports 'fix your input' for a broken disk"*.
    """
    root = isolated_projects_root / "topic"
    (root / "run_a").mkdir(parents=True)
    (root / "run_b").mkdir()
    (root / "run_a" / "job.fdf").write_text("x\n")
    (root / "run_b" / "job.fdf").write_text("x\n")

    r = _post(web_client, "init", root, note="set up")
    body = r.get_json()
    assert r.status_code == 200, (
        "a refusal the user can act on is an advisory, not a server fault")
    assert body["ok"] is False and body["errors_only"]
    assert "run_a" in body["error"] or "calculation" in body["error"].lower(), (
        "the message must say what is wrong with the folder")


# ------------------------------------------------------------------ #
#  An archive that does not verify -- a refusal, like every file      #
# ------------------------------------------------------------------ #


#: THE ROUTES THAT READ A STATE'S ARCHIVE: where the folder stands (its
#: archive's record checked by the cheap read, I2b), and a restore to it.
_READS_THE_ARCHIVE = {
    "state": lambda web_client, calc, state: _get(web_client, "state", calc),
    "restore": lambda web_client, calc, state: _post(
        web_client, "restore", calc, state=state["id"], force=True),
}


@pytest.mark.parametrize("route", list(_READS_THE_ARCHIVE))
def test_an_archive_that_does_not_verify_is_a_refusal_at_its_routes(
        route, web_client, started, calc):
    """`job-contracts.md` § 6.1 and `web-api.md` § 1 (the user, 2026-11-27:
    *"A refusal, like the rest"*): a state's archive whose record does not
    hash to the name it is stored under -- the record modified -- is a file
    its reader cannot read, refused as a 400 in its words at every route
    that reads it, never a server's fault.  THE SILENT FAILURE: the route's
    own catch of every checkpoint error answering 500 first."""
    from molbuilder.checkpoint import MANIFEST_NAME, archive_dir
    (calc / "big.bin").write_bytes(BIG)
    state = _post(web_client, "save", started,
                  note="with an archive").get_json()["state"]
    man = archive_dir(calc, state["archive"]) / MANIFEST_NAME
    man.write_bytes(man.read_bytes().replace(b"big.bin", b"big.bio"))
    r = _READS_THE_ARCHIVE[route](web_client, calc, state)
    body = r.get_json()
    assert r.status_code == 400, body
    assert body["ok"] is False, body
    for w in (MANIFEST_NAME, "does not hash to the name it is stored under",
              "modified"):
        assert w in body["error"], (w, body)
